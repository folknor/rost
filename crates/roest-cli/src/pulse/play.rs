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
        let spec = SampleSpec::mono_float(rate);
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
        let allowed = values.u32()? as usize;
        values.u32()?; // maximum buffer length
        values.u32()?; // target buffer length
        values.u32()?; // prebuffer length
        values.u32()?; // minimum request length
        values.expect_format(spec)?;
        values.index()?; // sink index
        *routed_sink = values.string()?.map(DeviceName);
        let deadline = Instant::now()
            + SERVER_LIMIT
            + Duration::from_secs_f64(samples.len() as f64 / f64::from(rate));
        self.send_and_drain(channel, allowed, samples, deadline)
    }

    fn send_and_drain(
        &mut self,
        channel: Channel,
        mut allowed: usize,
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
            let (now, later) = rest.split_at(allowed.min(rest.len()));
            if !now.is_empty() {
                self.send(deadline, &wire::audio_frame(channel, now)?)?;
                allowed -= now.len();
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
                Command::Request => {
                    let mut values = Reader(&body);
                    ensure!(
                        values.channel()? == channel,
                        "The sound server requested another playback channel"
                    );
                    allowed += values.u32()? as usize;
                }
                Command::Error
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
