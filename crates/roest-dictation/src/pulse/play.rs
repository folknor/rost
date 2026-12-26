use std::num::NonZeroU32;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use tracing::warn;

use super::dispatch::{Event, Phase};
use super::wire::{self, Channel, Command, Reader, SampleSpec};
use super::{Connection, DeviceName, Target};

const PREBUFFER: Duration = Duration::from_millis(50);

impl Connection {
    /// Keep the actual route for diagnostics even when draining fails.
    pub fn play(
        mut self,
        sink: &Target,
        samples: &[f32],
        rate: u32,
        routed_sink: &mut Option<DeviceName>,
    ) -> Result<()> {
        let rate = NonZeroU32::new(rate).context("Playback needs a positive sample rate")?;
        let spec = SampleSpec::mono_float(rate.get());
        let deadline = self.setup_deadline;
        *routed_sink = None;
        let length =
            u32::try_from(std::mem::size_of_val(samples)).context("The sound is too long")?;
        let reply = self.request(deadline, Command::CreatePlaybackStream, |w| {
            w.format(spec)
                .unset()
                .string(sink.name().map(DeviceName::as_str))
                .unset() // longest queue in the server
                .bool(false) // corked
                .unset() // how much to keep in it
                .u32(spec.bytes_in(PREBUFFER)?.min(length))
                .unset() // smallest request
                .u32(0) // not synchronized with another stream
                .full_volume()
                .bools(&[false; 5])
                .bool(sink.pinned()) // end rather than move to another device
                .bools(&[false; 3]) // variable rate, muted, adjusted latency
                .properties(&[("media.name", "Wake sound")])
                // The volume above does not count, so the server uses the one it
                // remembers for røst.
                .map(|w| w.bools(&[false; 2]))
        })?;
        let mut values = Reader(&reply);
        let channel = values.channel()?;
        values.u32()?;
        let allowed = values.u32()?;
        values.u32()?; // maximum buffer length
        values.u32()?; // target buffer length
        values.u32()?; // prebuffer length
        values.u32()?; // minimum request length
        *routed_sink = values.stream_device(spec)?.map(DeviceName);
        // A filter in front of the speaker has a name of its own, and there may
        // be no name yet. A chime in another place is better than none.
        if let (Target::Named(requested), Some(actual)) = (sink, &*routed_sink)
            && requested != actual
        {
            warn!("The sound server plays the wake sound on {actual} instead of {requested}");
        }
        // Only sending and draining get the duration of the clip in addition to setup.
        let deadline =
            deadline + Duration::from_secs_f64(samples.len() as f64 / f64::from(rate.get()));
        self.send_and_drain(channel, allowed, samples, deadline)
    }

    fn send_and_drain(
        &mut self,
        channel: Channel,
        mut allowed: u32,
        samples: &[f32],
        deadline: Instant,
    ) -> Result<()> {
        let audio: Vec<u8> = samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect();
        let mut rest = audio.as_slice();
        let mut drain = None;
        loop {
            let count = requested_samples(allowed, rest.len() / size_of::<f32>())?;
            let (now, later) = rest.split_at(count * size_of::<f32>());
            if !now.is_empty() {
                self.send(deadline, &wire::audio_frame(channel, now)?)?;
                rest = later;
            }
            if rest.is_empty() && drain.is_none() {
                drain = Some(
                    self.send_command(deadline, Command::DrainPlaybackStream, |w| {
                        Ok(w.channel(channel))
                    })?,
                );
            }
            match self
                .next(deadline, Phase::Play(channel, drain))?
                .context("The sound server did not play the sound in time")?
            {
                Event::Reply(body) => return Reader(&body).finish(),
                Event::Credit(bytes) => allowed = bytes,
                Event::Audio(_) => unreachable!("playback never delivers audio"),
            }
        }
    }
}

/// Each send consumes all credit or finishes the clip. No credit carries over.
fn requested_samples(bytes: u32, remaining: usize) -> Result<usize> {
    if remaining == 0 {
        return Ok(0);
    }
    let bytes = bytes as usize;
    ensure!(
        bytes.is_multiple_of(size_of::<f32>()),
        "The sound server requested a partial sample"
    );
    Ok(remaining.min(bytes / size_of::<f32>()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_cover_only_whole_samples_left_to_play() -> Result<()> {
        assert_eq!(requested_samples(0, 5)?, 0);
        assert!(requested_samples(3, 5).is_err());
        assert!(requested_samples(u32::MAX, 5).is_err());
        assert_eq!(requested_samples(8, 5)?, 2);
        assert_eq!(requested_samples(u32::MAX - 3, 3)?, 3);
        assert_eq!(requested_samples(u32::MAX, 0)?, 0);
        Ok(())
    }
}
