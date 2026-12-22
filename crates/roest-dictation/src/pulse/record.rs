use std::os::unix::net::UnixStream;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use tracing::debug;

use super::wire::{Channel, Command, Message, Reader, SAMPLE_BYTES, SampleSpec};
use super::{Connection, Device, DeviceName, SERVER_LIMIT, SetupError, Target};

/// Only a verified, uncorked recording can deliver samples.
#[derive(Debug)]
pub struct Recording {
    connection: Connection,
    channel: Channel,
    partial: Vec<u8>,
}

impl Connection {
    /// Start on the configured source, or let the server choose a microphone.
    pub fn record(mut self, source: &Target) -> Result<(Recording, Device), SetupError> {
        let deadline = Instant::now() + SERVER_LIMIT;
        let spec = SampleSpec::mono_float(
            u32::try_from(crate::SAMPLE_RATE).context("Invalid capture rate")?,
        );
        let fragment = spec.bytes_in(roest::vad::Frames::ONE.duration())?;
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
        values.expect_format(spec)?;
        values.index()?; // Source index precedes the source name used for device lookup.
        let device = self.microphone(deadline, source, values.string()?)?;
        let sequence = self.send_command(deadline, Command::CorkRecordStream, |w| {
            Ok(w.channel(channel).bool(false))
        })?;
        // The first audio can precede the acknowledgement.
        self.wait_reply(deadline, sequence, |_| true)?;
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
    pub fn socket(&self) -> Result<UnixStream> {
        self.connection.socket()
    }

    /// Wait for recorded audio until `deadline`, as mono f32. `None`
    /// means that the time is up.
    ///
    /// It is an error when the recording is over, or what comes next does not
    /// follow what came before: the stream was ended, suspended, or moved to
    /// another device. PulseAudio moves streams to a monitor when the last
    /// microphone is unplugged, and that one would be heard as if it spoke.
    pub fn next(&mut self, deadline: Instant) -> Result<Option<Vec<f32>>> {
        while let Some(message) = self.connection.next(deadline)? {
            match message {
                Message::Audio { channel, bytes } => {
                    ensure!(
                        self.channel == channel,
                        "The sound server sent audio for the wrong recording channel"
                    );
                    let samples = self.decode(bytes);
                    if !samples.is_empty() {
                        return Ok(Some(samples));
                    }
                }
                Message::Command { command, body, .. } => match command {
                    Command::RecordStreamKilled => {
                        bail!("The sound server ended the recording")
                    }
                    Command::RecordStreamMoved => {
                        let mut values = Reader(&body);
                        values.channel()?;
                        values.u32()?;
                        let name = values.string()?.unwrap_or_default();
                        bail!("The sound server moved the recording to {name}")
                    }
                    Command::RecordStreamSuspended => {
                        let mut values = Reader(&body);
                        values.channel()?;
                        if values.bool()? {
                            bail!("The sound server suspended the microphone");
                        }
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
                    | Command::Request
                    | Command::PlaybackStreamKilled
                    | Command::Unknown(_) => {
                        debug!(?command, "Ignored a message from the sound server");
                    }
                },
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
