use std::num::NonZeroU32;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use tracing::debug;

use super::wire::{self, Channel, Command, Message, Reader, SampleSpec};
use super::{Connection, DeviceName, SERVER_LIMIT, Target, refusal};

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
        let deadline = Instant::now() + SERVER_LIMIT;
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
        values.expect_format(spec)?;
        values.index()?; // sink index
        *routed_sink = values.string()?.map(DeviceName);
        let deadline = Instant::now()
            + SERVER_LIMIT
            + Duration::from_secs_f64(samples.len() as f64 / f64::from(rate.get()));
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
                allowed = 0;
                rest = later;
            }
            if rest.is_empty() && drain.is_none() {
                drain = Some(
                    self.send_command(deadline, Command::DrainPlaybackStream, |w| {
                        Ok(w.channel(channel))
                    })?,
                );
            }
            let message = self
                .next(deadline)?
                .context("The sound server did not play the sound in time")?;
            let Message::Command {
                command,
                sequence,
                body,
            } = message
            else {
                continue;
            };
            match command {
                Command::Reply if Some(sequence) == drain => return Ok(()),
                Command::Error if Some(sequence) == drain => return Err(refusal(&body).into()),
                Command::PlaybackStreamKilled => bail!("The sound server ended the sound"),
                Command::Request if drain.is_none() => {
                    let mut values = Reader(&body);
                    ensure!(
                        values.channel()? == channel,
                        "The sound server requested another playback channel"
                    );
                    allowed = values.u32()?;
                }
                Command::Request
                | Command::Error
                | Command::Reply
                | Command::CreatePlaybackStream
                | Command::CreateRecordStream
                | Command::Auth
                | Command::SetClientName
                | Command::DrainPlaybackStream
                | Command::GetSinkInfoList
                | Command::GetSourceInfoList
                | Command::CorkRecordStream
                | Command::RecordStreamKilled
                | Command::RecordStreamMoved
                | Command::RecordStreamSuspended
                | Command::Unknown(_) => {
                    debug!(?command, "Ignored a message from the sound server");
                }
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
