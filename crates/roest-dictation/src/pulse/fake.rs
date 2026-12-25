use std::thread::JoinHandle;

use super::discover::COOKIE_LENGTH;
use super::wire::{Channel, Command, Message, SampleSpec, Sequence, UNSET, Writer};
use super::*;
use anyhow::{Result, bail};
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::time::Instant;

pub(super) const LIMIT: Duration = Duration::from_secs(5);
pub(super) const CHANNEL: Channel = Channel(0);

/// A connection to a server that the test plays, already let in.
pub(super) fn connected<T: Send + 'static>(
    server: impl FnOnce(FakeServer) -> Result<T> + Send + 'static,
) -> Result<(Connection, JoinHandle<Result<T>>)> {
    let (ours, theirs) = UnixStream::pair()?;
    theirs.set_read_timeout(Some(LIMIT))?;
    let thread = std::thread::spawn(move || {
        let mut fake = FakeServer {
            socket: theirs,
            buffer: Vec::new(),
        };
        fake.expect(Command::Auth, |w| w.u32(35))?;
        fake.expect(Command::SetClientName, |w| w.u32(1))?;
        server(fake)
    });
    let connection = Connection::handshake(ours, &[0; COOKIE_LENGTH], Instant::now() + LIMIT)?;
    Ok((connection, thread))
}

pub fn finish<T>(thread: JoinHandle<Result<T>>) -> Result<T> {
    thread
        .join()
        .map_err(|_| anyhow::anyhow!("The fake server panicked"))?
}

pub struct FakeServer {
    socket: UnixStream,
    buffer: Vec<u8>,
}

impl FakeServer {
    /// The next message, or `None` when the client has left.
    pub(super) fn read(&mut self) -> Result<Option<Message>> {
        loop {
            if let Some(message) = wire::take_frame(&mut self.buffer)? {
                return Ok(Some(message));
            }
            let mut chunk = [0; 4096];
            match self.socket.read(&mut chunk)? {
                0 => return Ok(None),
                n => self.buffer.extend(&chunk[..n]),
            }
        }
    }

    /// Read a command that must be this one. Returns its number and values.
    pub(super) fn read_command(&mut self, expected: Command) -> Result<(Sequence, Vec<u8>)> {
        match self.read()? {
            Some(Message::Command {
                command,
                sequence,
                body,
            }) if command == expected => Ok((sequence, body)),
            other => bail!("Expected command {expected:?}, got {other:?}"),
        }
    }

    pub(super) fn expect(
        &mut self,
        command: Command,
        reply: impl FnOnce(Writer) -> Writer,
    ) -> Result<()> {
        let (sequence, _) = self.read_command(command)?;
        self.send(reply(Writer::new(Command::Reply, sequence)))
    }

    pub(super) fn send(&mut self, writer: Writer) -> Result<()> {
        self.socket.write_all(&writer.into_frame()?)?;
        Ok(())
    }

    /// Tell the client something it did not ask for.
    pub fn tell(&mut self, event: Event) -> Result<()> {
        let writer = |command| Writer::new(command, Sequence(UNSET)).channel(CHANNEL);
        self.send(match event {
            Event::Killed => writer(Command::RecordStreamKilled),
            Event::Suspended(yes) => writer(Command::RecordStreamSuspended).bool(yes),
            Event::Moved(to) => writer(Command::RecordStreamMoved).u32(7).string(Some(to)),
        })
    }

    pub fn send_audio(&mut self, samples: &[f32]) -> Result<()> {
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        self.send_bytes(&bytes)
    }

    pub fn send_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.socket.write_all(&wire::audio_frame(CHANNEL, bytes)?)?;
        Ok(())
    }

    pub(super) fn answer_devices(
        &mut self,
        command: Command,
        devices: &[(&str, &str, bool)],
    ) -> Result<()> {
        let (sequence, _) = self.read_command(command)?;
        let mut reply = Writer::new(Command::Reply, sequence);
        for (index, &(name, description, monitor)) in devices.iter().enumerate() {
            reply = device(reply, u32::try_from(index)?, name, description, monitor)?;
        }
        self.send(reply)
    }

    /// Answer `record`, with a stream that records from `actual`.
    pub(super) fn answer_record(
        &mut self,
        devices: &[(&str, &str, bool)],
        actual: Option<&str>,
        meanwhile: Option<Event>,
    ) -> Result<Vec<u8>> {
        let (sequence, body) = self.read_command(Command::CreateRecordStream)?;
        self.send(
            Writer::new(Command::Reply, sequence)
                .channel(CHANNEL)
                .u32(0)
                .u32(4 * 1024 * 1024)
                .u32(2048)
                .format(SampleSpec::mono_float(16_000))
                .u32(3)
                .string(actual)
                .bool(true),
        )?;
        if let Some(event) = meanwhile {
            self.tell(event)?;
        }
        if actual.is_some() {
            self.answer_devices(Command::GetSourceInfoList, devices)?;
        }
        Ok(body)
    }
}

#[derive(Clone, Copy)]
pub enum Event {
    Killed,
    Suspended(bool),
    Moved(&'static str),
}

fn device(w: Writer, index: u32, name: &str, text: &str, monitor: bool) -> Result<Writer> {
    Ok(w.u32(index)
        .string(Some(name))
        .string(Some(text))
        .format(SampleSpec::mono_float(48_000))
        .unset()
        .full_volume()
        .bool(false)
        .u32(if monitor { 0 } else { UNSET })
        .string(None)
        .no_time()
        .string(None)
        .u32(0)
        .properties(&[("a", "b")])?
        .no_time())
}

pub(super) const MIC: (&str, &str, bool) = ("alsa_input.mxl", "MXL 990", false);
pub(super) const MONITOR: (&str, &str, bool) =
    ("alsa_output.hdmi.monitor", "Monitor of MXL 990", true);

/// A connection that records from a microphone, and the server behind it.
pub fn recording() -> Result<(Recording, FakeServer)> {
    let (connection, server) = recording_server(|_| Ok(()))?;
    let (recording, _) = connection.record(&named(MIC.0))?;
    Ok((recording, finish(server)?))
}

/// Let the server send early audio before acknowledging the uncork.
pub fn recording_server(
    before_reply: impl FnOnce(&mut FakeServer) -> Result<()> + Send + 'static,
) -> Result<(Connection, JoinHandle<Result<FakeServer>>)> {
    connected(move |mut fake| {
        fake.answer_record(&[MIC], Some(MIC.0), None)?;
        let (sequence, _) = fake.read_command(Command::CorkRecordStream)?;
        before_reply(&mut fake)?;
        fake.send(Writer::new(Command::Reply, sequence))?;
        Ok(fake)
    })
}

pub(super) fn named(name: &str) -> Target {
    Target::Named(DeviceName(name.to_owned()))
}
