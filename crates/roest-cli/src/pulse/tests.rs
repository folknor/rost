use std::thread::JoinHandle;

use super::*;

const LIMIT: Duration = Duration::from_secs(5);
const CHANNEL: u32 = 0;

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
        fake.expect(command::AUTH, |w| w.u32(35))?;
        fake.expect(command::SET_CLIENT_NAME, |w| w.u32(1))?;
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
    fn read_command(&mut self, expected: u32) -> Result<(u32, Vec<u8>)> {
        match self.read()? {
            Some(Message::Command {
                command,
                sequence,
                body,
            }) if command == expected => Ok((sequence, body)),
            other => bail!("Expected command {expected}, got {other:?}"),
        }
    }

    fn expect(&mut self, command: u32, reply: impl FnOnce(Writer) -> Writer) -> Result<()> {
        let (sequence, _) = self.read_command(command)?;
        self.send(reply(Writer::new(command::REPLY, sequence)))
    }

    fn send(&mut self, writer: Writer) -> Result<()> {
        self.socket.write_all(&writer.into_frame()?)?;
        Ok(())
    }

    /// Tell the client something it did not ask for.
    pub fn tell(&mut self, event: Event) -> Result<()> {
        let writer = |command| Writer::new(command, UNSET).u32(CHANNEL);
        self.send(match event {
            Event::Killed => writer(command::RECORD_STREAM_KILLED),
            Event::Suspended(yes) => writer(command::RECORD_STREAM_SUSPENDED).bool(yes),
            Event::Moved(to) => writer(command::RECORD_STREAM_MOVED).u32(7).string(Some(to)),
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

    fn answer_devices(&mut self, command: u32, devices: &[(&str, &str, bool)]) -> Result<()> {
        let (sequence, _) = self.read_command(command)?;
        let mut reply = Writer::new(command::REPLY, sequence);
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
        let (sequence, body) = self.read_command(command::CREATE_RECORD_STREAM)?;
        self.send(
            Writer::new(command::REPLY, sequence)
                .u32(CHANNEL)
                .u32(0)
                .u32(4 * 1024 * 1024)
                .u32(2048)
                .mono_float(16_000)
                .u32(3)
                .string(actual)
                .bool(true),
        )?;
        if let Some(event) = meanwhile {
            self.tell(event)?;
        }
        if actual.is_some() {
            self.answer_devices(command::GET_SOURCE_INFO_LIST, devices)?;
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
        .mono_float(48_000)
        .u32(UNSET)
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
pub fn recording() -> Result<(Connection, FakeServer)> {
    let (mut connection, server) = connected(|mut fake| {
        fake.answer_record(&[MIC], Some(MIC.0), None)?;
        fake.expect(command::CORK_RECORD_STREAM, |w| w)?;
        Ok(fake)
    })?;
    connection.record(Some(MIC.0), 16_000)?;
    Ok((connection, finish(server)?))
}

/// Why recording does not start.
fn refused(source: Option<&'static str>, actual: Option<&'static str>) -> Result<String> {
    let (mut connection, server) =
        connected(move |mut fake| fake.answer_record(&[MIC, MONITOR], actual, None))?;
    let error = connection
        .record(source, 16_000)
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
        name: "alsa_input.usb-MXL_990-00.analog-stereo".into(),
        description: "MXL_990_Analog_Stereo".into(),
        monitor: false,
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
            name: name.into(),
            description: description.into(),
            monitor: true,
        };
        assert_eq!(
            parse_devices(list, Direction::Capture)?,
            [monitor, mic.clone()]
        );
    }
    Ok(())
}

#[test]
fn devices_are_found_by_part_of_their_name() {
    let device = |name: &str, description: &str, monitor| Device {
        name: name.into(),
        description: description.into(),
        monitor,
    };
    let devices = [
        device("out.mxl.monitor", "Monitor of MXL", true),
        device("in.usb-MXL_A", "First", false),
        device("in.b", "MXL second", false),
        device("in.b.2", "Other", false),
    ];
    let names = |wanted: &str, previous: Option<&str>| {
        let found = matching(&devices, wanted, previous);
        found.iter().map(|d| d.name.clone()).collect::<Vec<_>>()
    };
    assert_eq!(names("MXL", None), ["in.usb-MXL_A", "in.b"]);
    // The one used before stays, as long as it fits.
    assert_eq!(names("MXL", Some("in.b")), ["in.b", "in.usb-MXL_A"]);
    assert_eq!(names("MXL", Some("in.b.2")), ["in.usb-MXL_A", "in.b"]);
    // A whole internal name means only that device.
    assert_eq!(names("in.b", Some("in.b.2")), ["in.b"]);
    assert!(names("Monitor", None).is_empty());
}

#[test]
fn recording_passes_on_audio_and_reports_gaps() -> Result<()> {
    let wait = || Instant::now() + LIMIT;
    let error = |c: &mut Connection| {
        c.recorded(wait())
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
        server.send_bytes(&[1, 2, 3, 4])?;
        match event {
            Some(event) => server.tell(event)?,
            None => drop(server),
        }
        assert_eq!(connection.recorded(wait())?, Some(vec![1, 2, 3, 4]));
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

/// A stream can move between the look at its device and the start.
#[test]
fn an_event_while_the_stream_is_set_up_is_not_missed() -> Result<()> {
    let (mut connection, server) = connected(|mut fake| {
        fake.answer_record(&[MIC], Some(MIC.0), Some(Event::Moved("speaker.monitor")))?;
        fake.expect(command::CORK_RECORD_STREAM, |w| w)?;
        fake.send_bytes(&[0; 4])?;
        Ok(fake)
    })?;
    connection.record(None, 16_000)?;
    assert!(connection.recorded(Instant::now() + LIMIT).is_err());
    finish(server)?;
    Ok(())
}

#[test]
fn a_server_that_hangs_is_given_up() -> Result<()> {
    let (mut connection, server) = connected(Ok)?;
    let fake = finish(server)?;
    connection.set_deadline(Duration::from_millis(50));
    let started = Instant::now();
    assert!(connection.devices(Direction::Capture).is_err());
    assert!(started.elapsed() < LIMIT);
    drop(fake);
    Ok(())
}

#[test]
fn a_refusal_says_why() -> Result<()> {
    let (mut connection, server) = connected(|mut fake| {
        let (sequence, _) = fake.read_command(command::CREATE_RECORD_STREAM)?;
        fake.send(Writer::new(command::ERROR, sequence).u32(5))
    })?;
    let error = connection
        .record(Some("gone"), 16_000)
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
    w.u32(CHANNEL)
        .u32(0)
        .u32(8)
        .u32(64)
        .u32(32)
        .u32(8)
        .u32(4)
        .mono_float(44_100)
        .u32(1)
        .string(Some(PLAYBACK_SINK))
        .bool(false)
}

#[test]
fn playback_failure_retains_the_routed_sink() -> Result<()> {
    let (mut connection, server) = connected(|mut fake| {
        fake.expect(command::CREATE_PLAYBACK_STREAM, playback_reply)?;
        let (sequence, _) = fake.read_command(command::DRAIN_PLAYBACK_STREAM)?;
        fake.send(Writer::new(command::ERROR, sequence).u32(5))
    })?;
    let mut routed_sink = None;
    let error = connection
        .play(None, &[], 44_100, &mut routed_sink)
        .expect_err("the server refused to drain the stream");
    assert!(error.to_string().contains("no such device"), "{error}");
    assert_eq!(routed_sink.as_deref(), Some(PLAYBACK_SINK));
    finish(server)
}

#[test]
fn playing_sends_only_what_is_asked_for_and_waits_for_the_end() -> Result<()> {
    let (mut connection, server) = connected(|mut fake| {
        fake.expect(command::CREATE_PLAYBACK_STREAM, playback_reply)?;
        let mut heard = Vec::new();
        let mut sizes = Vec::new();
        loop {
            match fake.read()? {
                Some(Message::Audio { bytes, .. }) => {
                    sizes.push(bytes.len());
                    heard.extend(bytes);
                    if heard.len() < 20 {
                        fake.send(Writer::new(command::REQUEST, UNSET).u32(CHANNEL).u32(8))?;
                    }
                }
                Some(Message::Command { sequence, .. }) => {
                    fake.send(Writer::new(command::REPLY, sequence))?;
                    return Ok((heard, sizes));
                }
                None => bail!("The client left before the sound was over"),
            }
        }
    })?;
    let samples = [0.1f32, 0.2, 0.3, 0.4, 0.5];
    let audio: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    connection.play(None, &audio, 44_100, &mut None)?;
    let (mut heard, sizes) = finish(server)?;
    assert_eq!(sizes, [8, 8, 4]);
    assert_eq!(take_samples(&mut heard, 5), samples);
    Ok(())
}

#[test]
fn the_socket_is_looked_for_in_order() -> Result<()> {
    let paths = |vars: &'static [(&str, &str)]| {
        let env = |name: &str| {
            let found = vars.iter().find(|(n, _)| *n == name);
            found.map(|(_, v)| OsString::from(*v))
        };
        socket_paths(env, 1000, Some("f00")).map(|paths| {
            let text = paths.iter().map(|p| p.display().to_string());
            text.collect::<Vec<_>>()
        })
    };
    assert_eq!(
        paths(&[("XDG_RUNTIME_DIR", "/a"), ("PULSE_RUNTIME_PATH", "/b")])?,
        [
            "/b/native",
            "/a/pulse/native",
            "/run/user/1000/pulse/native",
            "/run/pulse/native"
        ]
    );
    assert_eq!(
        paths(&[
            ("XDG_RUNTIME_DIR", "/a"),
            ("PULSE_SERVER", "{f00}unix:/x {bad}unix:/z tcp:host /y")
        ])?,
        ["/x", "/y"]
    );
    let error = paths(&[("PULSE_SERVER", "tcp:private.example")])
        .expect_err("TCP-only configuration is unsupported");
    let message = error.to_string();
    assert!(message.contains("PULSE_SERVER"));
    assert!(!message.contains("private.example"));
    Ok(())
}

#[test]
fn an_explicit_cookie_read_error_preserves_its_path_and_cause() {
    let path = PathBuf::from("Cargo.toml").join("cookie");
    let error = cookie(|name| (name == "PULSE_COOKIE").then(|| path.clone().into_os_string()))
        .expect_err("cannot open a cookie inside a regular file");
    assert!(error.to_string().contains(&path.display().to_string()));
    assert!(error.downcast_ref::<std::io::Error>().is_some());
}
