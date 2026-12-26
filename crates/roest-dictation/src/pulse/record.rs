use std::time::Instant;

use anyhow::{Context, Result};
use tracing::debug;

use super::dispatch::{Event, Phase};
use super::wire::{Channel, Command, Reader, SAMPLE_BYTES, SampleSpec};
use super::{Connection, Device, DeviceName, SetupError, Target};
use crate::clock::Clock;

/// Only a verified, uncorked recording can deliver samples.
pub struct Recording {
    connection: Connection,
    channel: Channel,
    partial: Vec<u8>,
}

impl std::fmt::Debug for Recording {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Recording").finish_non_exhaustive()
    }
}

pub(super) fn capture_format() -> Result<(SampleSpec, u32)> {
    let spec =
        SampleSpec::mono_float(u32::try_from(crate::SAMPLE_RATE).context("Invalid capture rate")?);
    Ok((spec, spec.bytes_in(roest::vad::Frames::ONE.duration())?))
}

impl Connection {
    /// Start on the configured source, or let the server choose a microphone.
    pub fn record(mut self, source: &Target) -> Result<(Recording, Device), SetupError> {
        let deadline = self.setup_deadline;
        let (spec, fragment) = capture_format()?;
        // Corked at first, so that nothing is heard from the wrong device.
        let reply = self.request(deadline, Command::CreateRecordStream, |w| {
            w.format(spec)
                .unset()
                .string(source.name().map(DeviceName::as_str))
                .unset() // longest queue in the server
                .bool(true) // corked
                .u32(fragment)
                // Remapping, remixing and converting are all wanted.
                .bools(&[false; 5])
                .bool(source.pinned()) // end rather than move to another device
                .bools(&[false; 2]) // variable rate, peak detection
                .bool(true) // let the fragment size decide the device's latency
                .properties(&[("media.name", "Dictation")])
                .map(|w| w.unset().bool(false)) // not one program's sound
        })?;
        let mut values = Reader(&reply);
        let channel = values.channel()?;
        values.u32()?; // the stream's index in the server
        values.u32()?; // longest queue
        let granted = values.u32()?;
        if granted != fragment {
            debug!(fragment, granted, "The sound server chose a fragment size");
        }
        let actual = values.stream_device(spec)?;
        let device = self.microphone(deadline, source, actual)?;
        let sequence = self.send_command(deadline, Command::CorkRecordStream, |w| {
            Ok(w.channel(channel).bool(false))
        })?;
        // The first audio can precede the acknowledgement.
        Reader(&self.wait_reply(deadline, Phase::Uncork(channel, sequence))?).finish()?;
        Ok((
            Recording {
                connection: self,
                channel,
                partial: Vec::new(),
            },
            device,
        ))
    }
}

impl Recording {
    pub(crate) fn clock(&self) -> &Clock {
        self.connection.clock()
    }

    #[cfg(test)]
    pub(crate) fn on_clock(mut self, clock: Clock) -> Self {
        self.connection = self.connection.on_clock(clock);
        self
    }

    /// Wait for recorded audio until `deadline` on [`Self::clock`], as mono f32.
    /// `None` means that the time is up.
    ///
    /// It is an error when the recording is over, or what comes next does not
    /// follow what came before: the stream was ended, suspended, or moved to
    /// another device. PulseAudio moves streams to a monitor when the last
    /// microphone is unplugged, and that one would be heard as if it spoke.
    pub fn next(&mut self, deadline: Instant) -> Result<Option<Vec<f32>>> {
        while let Some(Event::Audio(bytes)) = self
            .connection
            .next(deadline, Phase::Record(self.channel))?
        {
            let samples = self.decode(bytes);
            if !samples.is_empty() {
                return Ok(Some(samples));
            }
        }
        Ok(None)
    }

    fn decode(&mut self, mut bytes: Vec<u8>) -> Vec<f32> {
        // Aligned packets need no copy into a carry buffer.
        if !self.partial.is_empty() {
            bytes.splice(..0, self.partial.drain(..));
        }
        let (whole, tail) = bytes.as_chunks::<SAMPLE_BYTES>();
        self.partial.extend_from_slice(tail);
        whole.iter().copied().map(f32::from_le_bytes).collect()
    }
}
