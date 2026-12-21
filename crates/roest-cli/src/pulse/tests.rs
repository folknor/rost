use std::thread::JoinHandle;

use super::device::{Listed, parse_devices};
use super::discover::COOKIE_LENGTH;
use super::wire::{Channel, Command, Message, SampleSpec, Sequence, UNSET, Writer};
use super::*;
use crate::config::DeviceChoice;
use crate::devices;
use anyhow::{Result, bail};
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::time::Instant;

const LIMIT: Duration = Duration::from_secs(5);
const CHANNEL: Channel = Channel(0);

/// A connection to a server that the test plays, already let in.
fn connected<T: Send + 'static>(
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

fn finish<T>(thread: JoinHandle<Result<T>>) -> Result<T> {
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
    fn read(&mut self) -> Result<Option<Message>> {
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
    fn read_command(&mut self, expected: Command) -> Result<(Sequence, Vec<u8>)> {
        match self.read()? {
            Some(Message::Command {
                command,
                sequence,
                body,
            }) if command == expected => Ok((sequence, body)),
            other => bail!("Expected command {expected:?}, got {other:?}"),
        }
    }

    fn expect(&mut self, command: Command, reply: impl FnOnce(Writer) -> Writer) -> Result<()> {
        let (sequence, _) = self.read_command(command)?;
        self.send(reply(Writer::new(Command::Reply, sequence)))
    }

    fn send(&mut self, writer: Writer) -> Result<()> {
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

    fn answer_devices(&mut self, command: Command, devices: &[(&str, &str, bool)]) -> Result<()> {
        let (sequence, _) = self.read_command(command)?;
        let mut reply = Writer::new(Command::Reply, sequence);
        for (index, &(name, description, monitor)) in devices.iter().enumerate() {
            reply = device(reply, u32::try_from(index)?, name, description, monitor)?;
        }
        self.send(reply)
    }

    /// Answer `record`, with a stream that records from `actual`.
    fn answer_record(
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

const MIC: (&str, &str, bool) = ("alsa_input.mxl", "MXL 990", false);
const MONITOR: (&str, &str, bool) = ("alsa_output.hdmi.monitor", "Monitor of MXL 990", true);

/// A connection that records from a microphone, and the server behind it.
pub fn recording() -> Result<(Recording, FakeServer)> {
    let (connection, server) = connected(|mut fake| {
        fake.answer_record(&[MIC], Some(MIC.0), None)?;
        fake.expect(Command::CorkRecordStream, |w| w)?;
        Ok(fake)
    })?;
    let (recording, _) = connection.record(&named(MIC.0))?;
    Ok((recording, finish(server)?))
}

fn named(name: &str) -> Target {
    Target::Named(DeviceName(name.to_owned()))
}

/// Why recording does not start.
fn refused(source: Option<&'static str>, actual: Option<&'static str>) -> Result<String> {
    let (connection, server) =
        connected(move |mut fake| fake.answer_record(&[MIC, MONITOR], actual, None))?;
    let error = connection
        .record(&source.map_or(Target::Default, named))
        .map_or_else(|e| format!("{e:#}"), |d| format!("recorded {d:?}"));
    finish(server)?;
    Ok(error)
}

/// The two lists are whole answers to GET_SOURCE_INFO_LIST at protocol version
/// 14, recorded by us from a local PulseAudio 17 and PipeWire 1.6.12 server.
/// They were not taken from any project.
#[test]
fn real_servers_lists_are_understood() -> Result<()> {
    let mic = Device {
        name: DeviceName("alsa_input.usb-MXL_990-00.analog-stereo".into()),
        description: "MXL_990_Analog_Stereo".into(),
    };
    for (list, name, description) in [
        (
            &include_bytes!("sources-pulseaudio.bin")[..],
            "speaker.monitor",
            "Monitor of Speaker",
        ),
        (
            &include_bytes!("sources-pipewire.bin")[..],
            "auto_null.monitor",
            "Monitor of Dummy Output",
        ),
    ] {
        let monitor = Device {
            name: DeviceName(name.into()),
            description: description.into(),
        };
        assert_eq!(
            parse_devices(list, Direction::Capture)?,
            [Listed::Monitor(monitor), Listed::Usable(mic.clone())]
        );
    }
    Ok(())
}

#[test]
fn only_microphones_are_selectable_and_reported() -> Result<()> {
    let (mut connection, server) =
        connected(|mut fake| fake.answer_devices(Command::GetSourceInfoList, &[MONITOR, MIC]))?;
    let error = devices::choose(
        &mut connection,
        Direction::Capture,
        &DeviceChoice::from(MONITOR.0.to_owned()),
        None,
    )
    .expect_err("even a monitor's exact name is unavailable");
    let devices::OpenError::NotFound { available, .. } = error else {
        bail!("{error}")
    };
    assert_eq!(available, "\"MXL 990\" (alsa_input.mxl)");
    finish(server)
}

#[test]
fn each_playback_chooses_again_and_prefers_the_previous_match() -> Result<()> {
    let first = ("out.a", "MXL first", true);
    let second = ("out.b.MXL", "Second", true);
    let exact = ("MXL", "Exact", true);
    let mut previous = Target::Default;
    for (devices, expected) in [
        (vec![first, second], first.0),
        (vec![second, first], first.0),
        (vec![second], second.0),
        (vec![second, exact], exact.0),
    ] {
        let (mut connection, server) =
            connected(move |mut fake| fake.answer_devices(Command::GetSinkInfoList, &devices))?;
        previous = devices::choose(
            &mut connection,
            Direction::Playback,
            &DeviceChoice::from("MXL".to_owned()),
            previous.name(),
        )?;
        assert_eq!(previous.to_string(), expected);
        finish(server)?;
    }
    Ok(())
}

#[test]
fn recording_passes_on_audio_and_reports_gaps() -> Result<()> {
    let wait = || Instant::now() + LIMIT;
    let error = |c: &mut Recording| {
        c.next(wait())
            .map_or_else(|e| format!("{e:#}"), |a| format!("{a:?}"))
    };
    for (event, expected) in [
        (Some(Event::Killed), "ended the recording"),
        (Some(Event::Suspended(true)), "suspended"),
        (
            Some(Event::Moved("speaker.monitor")),
            "moved the recording to speaker.monitor",
        ),
        (None, "closed the connection"),
    ] {
        let (mut connection, mut server) = recording()?;
        server.tell(Event::Suspended(false))?;
        server.send_audio(&[0.5])?;
        match event {
            Some(event) => server.tell(event)?,
            None => drop(server),
        }
        assert_eq!(connection.next(wait())?, Some(vec![0.5]));
        let error = error(&mut connection);
        assert!(error.contains(expected), "{error}");
    }
    Ok(())
}

#[test]
fn the_wrong_device_is_never_recorded() -> Result<()> {
    let monitor = refused(None, Some(MONITOR.0))?;
    assert!(monitor.contains("not a microphone"), "{monitor}");
    let other = refused(Some(MIC.0), Some(MONITOR.0))?;
    assert!(other.contains("instead of"), "{other}");
    let none = refused(None, None)?;
    assert!(none.contains("no device"), "{none}");
    Ok(())
}

#[test]
fn only_named_streams_are_pinned_and_capture_asks_for_one_frame() -> Result<()> {
    for source in [Target::Default, named(MIC.0)] {
        let (connection, server) = connected(|mut fake| {
            let body = fake.answer_record(&[MIC], Some(MIC.0), None)?;
            fake.expect(Command::CorkRecordStream, |w| w)?;
            Ok(body)
        })?;
        connection.record(&source)?;
        let body = finish(server)?;
        let mut values = Reader(&body);
        values.expect_format(SampleSpec::mono_float(16_000))?;
        assert_eq!(values.index()?, None);
        assert_eq!(
            values.string()?.as_deref(),
            source.name().map(DeviceName::as_str)
        );
        assert_eq!(values.index()?, None);
        assert!(values.bool()?);
        assert_eq!(
            values.u32()? as usize,
            crate::CHUNK_SAMPLES * wire::SAMPLE_BYTES
        );
        for _ in 0..5 {
            assert!(!values.bool()?);
        }
        assert_eq!(values.bool()?, matches!(source, Target::Named(_)));
    }
    Ok(())
}

/// A stream can move between the look at its device and the start.
#[test]
fn an_event_while_the_stream_is_set_up_is_not_missed() -> Result<()> {
    let (connection, server) = connected(|mut fake| {
        fake.answer_record(&[MIC], Some(MIC.0), Some(Event::Moved("speaker.monitor")))?;
        fake.expect(Command::CorkRecordStream, |w| w)?;
        fake.send_bytes(&[0; 4])?;
        Ok(fake)
    })?;
    let (mut connection, _) = connection.record(&Target::Default)?;
    assert!(connection.next(Instant::now() + LIMIT).is_err());
    finish(server)?;
    Ok(())
}

#[test]
fn a_server_that_hangs_is_given_up() -> Result<()> {
    let (mut connection, server) = connected(Ok)?;
    let fake = finish(server)?;
    let started = Instant::now();
    assert!(
        connection
            .request(
                started + Duration::from_millis(50),
                Command::GetSourceInfoList,
                Ok
            )
            .is_err()
    );
    assert!(started.elapsed() < LIMIT);
    drop(fake);
    Ok(())
}

#[test]
fn a_refusal_says_why() -> Result<()> {
    let (connection, server) = connected(|mut fake| {
        let (sequence, _) = fake.read_command(Command::CreateRecordStream)?;
        fake.send(Writer::new(Command::Error, sequence).u32(5))
    })?;
    let error = connection
        .record(&named("gone"))
        .expect_err("the selected device disappeared");
    assert_eq!(
        error.cause,
        Some(SetupCause::Refused(Refusal::NoSuchEntity))
    );
    assert!(error.to_string().contains("no such device"), "{error}");
    finish(server)
}

const PLAYBACK_SINK: &str = "test-speaker";

fn playback_reply(w: Writer) -> Writer {
    w.channel(CHANNEL)
        .u32(0)
        .u32(8)
        .u32(64)
        .u32(32)
        .u32(8)
        .u32(4)
        .format(SampleSpec::mono_float(44_100))
        .u32(1)
        .string(Some(PLAYBACK_SINK))
        .bool(false)
}

#[test]
fn playback_failure_retains_the_routed_sink() -> Result<()> {
    let (connection, server) = connected(|mut fake| {
        fake.expect(Command::CreatePlaybackStream, playback_reply)?;
        let (sequence, _) = fake.read_command(Command::DrainPlaybackStream)?;
        fake.send(Writer::new(Command::Error, sequence).u32(5))
    })?;
    let mut routed_sink = None;
    let error = connection
        .play(&Target::Default, &[], 44_100, &mut routed_sink)
        .expect_err("the server refused to drain the stream");
    assert!(error.to_string().contains("no such device"), "{error}");
    assert_eq!(
        routed_sink.as_ref().map(DeviceName::as_str),
        Some(PLAYBACK_SINK)
    );
    finish(server)
}

#[test]
fn playing_sends_only_what_is_asked_for_and_waits_for_the_end() -> Result<()> {
    let (connection, server) = connected(|mut fake| {
        fake.expect(Command::CreatePlaybackStream, playback_reply)?;
        let mut heard = Vec::new();
        let mut sizes = Vec::new();
        loop {
            match fake.read()? {
                Some(Message::Audio { bytes, .. }) => {
                    sizes.push(bytes.len());
                    heard.extend(bytes);
                    if heard.len() < 20 {
                        fake.send(
                            Writer::new(Command::Request, Sequence(UNSET))
                                .channel(CHANNEL)
                                .u32(8),
                        )?;
                    }
                }
                Some(Message::Command { sequence, .. }) => {
                    fake.send(Writer::new(Command::Reply, sequence))?;
                    return Ok((heard, sizes));
                }
                None => bail!("The client left before the sound was over"),
            }
        }
    })?;
    let samples = [0.1f32, 0.2, 0.3, 0.4, 0.5];
    connection.play(&Target::Default, &samples, 44_100, &mut None)?;
    let (heard, sizes) = finish(server)?;
    assert_eq!(sizes, [8, 8, 4]);
    assert_eq!(
        heard,
        samples
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn only_audio_after_uncorking_is_delivered() -> Result<()> {
    let (connection, server) = connected(|mut fake| {
        fake.send_audio(&[-1.0])?;
        fake.answer_record(&[MIC], Some(MIC.0), None)?;
        let (seq, _) = fake.read_command(Command::CorkRecordStream)?;
        fake.send_audio(&[0.75])?;
        fake.send(Writer::new(Command::Reply, seq))
    })?;
    let (mut recording, _) = connection.record(&Target::Default)?;
    assert_eq!(recording.next(Instant::now() + LIMIT)?, Some(vec![0.75]));
    finish(server)
}
