use super::device::{Listed, parse_devices};
use super::discover::{COOKIE_LENGTH, Server};
use super::fake::*;
use super::wire::{Command, Message, SampleSpec, Sequence, UNSET, Writer};
use super::*;
use crate::clock::Clock;
use crate::config::DeviceChoice;
use crate::devices;
use anyhow::{Result, bail};
use std::path::Path;
use std::time::Instant;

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
    let wait = || Instant::now() + SERVER_LIMIT;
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
        assert!(error.contains(expected), "{error:#}");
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
        values.expect_format(SampleSpec::mono_float(u32::try_from(crate::SAMPLE_RATE)?))?;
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
    assert!(connection.next(Instant::now() + SERVER_LIMIT).is_err());
    finish(server)?;
    Ok(())
}

#[test]
fn a_server_that_hangs_is_given_up() -> Result<()> {
    let (mut connection, server) = connected(Ok)?;
    let fake = finish(server)?;
    let deadline = connection.setup_deadline;
    let command = Command::GetSourceInfoList;
    connection.clock = Clock::held_at(deadline - SERVER_LIMIT);
    let sequence = connection.send_command(deadline, command, Ok)?;
    connection.clock = Clock::held_at(deadline);
    let error = connection
        .wait_reply(deadline, dispatch::Phase::Setup(command, sequence))
        .expect_err("silent server");
    assert!(
        format!("{error:#}").contains("does not answer"),
        "{error:#}"
    );
    drop(fake);
    Ok(())
}

/// All three end the same way, so the causes have to tell them apart.
#[test]
fn a_failed_handshake_says_where_and_why() -> Result<()> {
    type Answer = fn(Sequence) -> Writer;
    let refused = SetupCause::Refused(Refusal::AccessDenied);
    let cases: [(Option<Answer>, &str, Option<SetupCause>); 3] = [
        (None, "does not answer", None),
        (
            Some(|seq| Writer::new(Command::Reply, seq).u32(wire::VERSION - 1)),
            "too old",
            None,
        ),
        (
            Some(|seq| Writer::new(Command::Error, seq).u32(Refusal::AccessDenied.details().0)),
            "access denied",
            Some(refused),
        ),
    ];
    for (answer, why, cause) in cases {
        let (ours, mut fake) = unauthenticated()?;
        // A silent peer must outlive login even if the client expires before
        // sending Auth. Only servers with a reply need a worker. Option::map
        // would move the silent peer into its closure and drop it.
        #[allow(clippy::manual_map)]
        let thread = if let Some(reply) = answer {
            Some(std::thread::spawn(move || {
                let (sequence, _) = fake.read_command(Command::Auth)?;
                fake.send(reply(sequence))?;
                fake.read().map(drop)
            }))
        } else {
            None
        };
        let server = Server {
            paths: Vec::new(),
            cookie: vec![0; COOKIE_LENGTH],
            cookie_paths: vec!["/first/cookie".into(), "/second/cookie".into()],
        };
        let limit = if thread.is_some() {
            SERVER_LIMIT
        } else {
            Duration::from_millis(50)
        };
        let path = Path::new("/run/pulse/native");
        let error = Connection::login(
            ours,
            path,
            &server,
            Clock::default(),
            Instant::now() + limit,
        )
        .expect_err("no server lets us in");
        assert_eq!(error.cause, cause);
        let outer = error.to_string();
        for part in [
            "handshake",
            "/run/pulse/native",
            "/first/cookie, /second/cookie",
        ] {
            assert!(outer.contains(part), "{outer}");
        }
        let whole = format!("{error:#}");
        assert!(whole.contains(why), "{whole}");
        if let Some(thread) = thread {
            finish(thread)?;
        }
    }
    Ok(())
}

#[test]
fn a_refusal_says_why() -> Result<()> {
    let (connection, server) = connected(|mut fake| {
        let (sequence, _) = fake.read_command(Command::CreateRecordStream)?;
        fake.send(Writer::new(Command::Error, sequence).u32(Refusal::NoSuchEntity.details().0))
    })?;
    let error = connection
        .record(&named("gone"))
        .expect_err("the selected device disappeared");
    assert_eq!(
        error.cause,
        Some(SetupCause::Refused(Refusal::NoSuchEntity))
    );
    assert!(format!("{error:#}").contains("no such device"), "{error:#}");
    finish(server)
}

const PLAYBACK_SINK: &str = "test-speaker";

fn playback_reply(w: Writer) -> Writer {
    playback_route(w, Some(PLAYBACK_SINK))
}

fn playback_route(w: Writer, route: Option<&str>) -> Writer {
    w.channel(CHANNEL)
        .u32(0)
        .u32(8)
        .u32(64)
        .u32(32)
        .u32(8)
        .u32(4)
        .format(SampleSpec::mono_float(44_100))
        .u32(if route.is_some() { 1 } else { UNSET })
        .string(route)
        .bool(false)
        .no_time()
}

#[test]
fn playback_failure_retains_the_routed_sink() -> Result<()> {
    let (connection, server) = connected(|mut fake| {
        fake.expect(Command::CreatePlaybackStream, playback_reply)?;
        let (sequence, _) = fake.read_command(Command::DrainPlaybackStream)?;
        fake.send(Writer::new(Command::Error, sequence).u32(Refusal::NoSuchEntity.details().0))
    })?;
    let mut routed_sink = None;
    let error = connection
        .play(&Target::Default, &[], 44_100, &mut routed_sink)
        .expect_err("the server refused to drain the stream");
    assert!(format!("{error:#}").contains("no such device"), "{error:#}");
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
    assert_eq!(
        recording.next(Instant::now() + SERVER_LIMIT)?,
        Some(vec![0.75])
    );
    finish(server)
}

#[test]
fn a_gap_cannot_complete_a_sample_even_during_uncork() -> Result<()> {
    for (byte, value, expected) in [(15, 4, "offset"), (19, 1, "flags"), (16, 128, "flags")] {
        let mut frame = wire::audio_frame(CHANNEL, &[0; 2])?;
        frame[byte] = value;
        let (mut stream, mut fake) = recording()?;
        fake.send_bytes(&[0; 2])?;
        fake.send_frame(&frame)?;
        let error = stream.next(Instant::now() + SERVER_LIMIT).expect_err("gap");
        assert!(format!("{error:#}").contains(expected), "{error:#}");

        let (connection, server) = connected(move |mut fake| {
            fake.answer_record(&[MIC], Some(MIC.0), None)?;
            fake.read_command(Command::CorkRecordStream)?;
            fake.send_bytes(&[0; 2])?;
            fake.send_frame(&frame)
        })?;
        let error = connection.record(&Target::Default).expect_err("early gap");
        assert!(format!("{error:#}").contains(expected), "{error:#}");
        finish(server)?;
    }
    Ok(())
}

#[test]
fn foreign_notifications_and_repeated_replies_leave_capture_alone() -> Result<()> {
    let (connection, server) = recording_server(|fake| {
        for command in [
            Command::RecordStreamKilled,
            Command::RecordStreamMoved,
            Command::RecordStreamSuspended,
        ] {
            fake.send(Writer::new(command, Sequence(UNSET)).channel(wire::Channel(1)))?;
        }
        fake.send_audio(&[0.25])
    })?;
    let (mut stream, _) = connection.record(&Target::Default)?;
    let mut fake = finish(server)?;
    fake.send(Writer::new(Command::Reply, Sequence(0)))?;
    fake.send(Writer::new(Command::Error, Sequence(0)))?;
    fake.send_audio(&[0.5])?;
    for sample in [0.25, 0.5] {
        assert_eq!(
            stream.next(Instant::now() + SERVER_LIMIT)?,
            Some(vec![sample])
        );
    }
    fake.send(Writer::new(Command::RecordStreamSuspended, Sequence(UNSET)).channel(CHANNEL))?;
    assert!(stream.next(Instant::now() + SERVER_LIMIT).is_err());
    Ok(())
}

#[test]
fn only_our_playback_events_and_current_drain_reply_count() -> Result<()> {
    let (connection, server) = connected(|mut fake| {
        let (create, _) = fake.read_command(Command::CreatePlaybackStream)?;
        fake.send(playback_reply(Writer::new(Command::Reply, create)))?;
        let (drain, _) = fake.read_command(Command::DrainPlaybackStream)?;
        fake.send(Writer::new(Command::Error, create).u32(Refusal::Busy.details().0))?;
        fake.send(Writer::new(Command::PlaybackStreamKilled, Sequence(UNSET)).u32(1))?;
        fake.send(
            Writer::new(Command::Request, Sequence(UNSET))
                .channel(CHANNEL)
                .u32(8),
        )?;
        fake.send(Writer::new(Command::Reply, drain))
    })?;
    connection.play(&Target::Default, &[], 44_100, &mut None)?;
    finish(server)
}

#[test]
fn playback_reports_its_own_kill_and_overflow() -> Result<()> {
    for (command, expected) in [
        (Command::PlaybackStreamKilled, "ended the sound"),
        (Command::Overflow, "overflowed"),
    ] {
        let (connection, server) = connected(move |mut fake| {
            fake.expect(Command::CreatePlaybackStream, playback_reply)?;
            fake.read_command(Command::DrainPlaybackStream)?;
            fake.send(Writer::new(command, Sequence(UNSET)).channel(CHANNEL))
        })?;
        let error = connection
            .play(&Target::Default, &[], 44_100, &mut None)
            .expect_err("playback interrupted");
        assert!(format!("{error:#}").contains(expected), "{error:#}");
        finish(server)?;
    }
    Ok(())
}

#[test]
fn pinned_playback_is_heard_wherever_the_server_routes_it() -> Result<()> {
    for route in [None, Some("another-speaker")] {
        let (connection, server) = connected(move |mut fake| {
            fake.expect(Command::CreatePlaybackStream, |w| playback_route(w, route))?;
            fake.expect(Command::DrainPlaybackStream, |w| w)
        })?;
        let mut actual = None;
        connection.play(&named(PLAYBACK_SINK), &[], 44_100, &mut actual)?;
        assert_eq!(actual.as_ref().map(DeviceName::as_str), route);
        finish(server)?;
    }
    Ok(())
}

#[test]
fn trailing_reply_data_is_rejected() -> Result<()> {
    let (connection, server) = connected(|mut fake| {
        fake.expect(Command::CreatePlaybackStream, playback_reply)?;
        fake.expect(Command::DrainPlaybackStream, |w| w.bool(false))
    })?;
    let error = connection
        .play(&Target::Default, &[], 44_100, &mut None)
        .expect_err("drain has an empty reply");
    assert!(error.to_string().contains("Trailing"), "{error}");
    finish(server)
}

#[test]
fn a_notification_before_creation_cannot_kill_a_future_stream() -> Result<()> {
    let (mut connection, server) = connected(|mut fake| {
        fake.tell(Event::Killed)?;
        fake.answer_devices(Command::GetSourceInfoList, &[MIC])?;
        fake.answer_record(&[MIC], Some(MIC.0), None)?;
        fake.expect(Command::CorkRecordStream, |w| w)?;
        fake.send_audio(&[0.25])
    })?;
    connection.devices(Direction::Capture)?;
    let (mut stream, _) = connection.record(&Target::Default)?;
    assert_eq!(
        stream.next(Instant::now() + SERVER_LIMIT)?,
        Some(vec![0.25])
    );
    finish(server)
}

#[test]
fn bare_setup_errors_keep_their_typed_source() {
    use std::error::Error;
    let refusal = Refusal::AccessDenied;
    let error = SetupError::from(anyhow::Error::new(refusal));
    assert_eq!(
        error.source().and_then(|e| e.downcast_ref::<Refusal>()),
        Some(&refusal)
    );
    let error = SetupError::from(anyhow::Error::new(std::io::Error::other("gone")));
    let wrapped = anyhow::Error::from(devices::OpenError::from(error));
    assert!(wrapped.chain().any(<dyn Error>::is::<std::io::Error>));
    assert_eq!(format!("{wrapped:#}"), "Sound server error: gone");
}

#[test]
fn device_queries_and_stream_creation_share_the_login_deadline() -> Result<()> {
    for playback in [false, true] {
        let (mut connection, server) = connected(|mut fake| {
            fake.answer_devices(Command::GetSourceInfoList, &[MIC])?;
            fake.answer_devices(Command::GetSinkInfoList, &[MIC])?;
            // No stream request can be sent once the budget is spent.
            assert!(fake.read()?.is_none());
            Ok(())
        })?;
        let end = connection.setup_deadline;
        connection.clock = Clock::held_at(end - Duration::from_secs(3));
        connection.devices(Direction::Capture)?;
        connection.clock = Clock::held_at(end - Duration::from_secs(1));
        connection.devices(Direction::Playback)?;
        connection.clock = Clock::held_at(end);
        assert!(connection.devices(Direction::Capture).is_err());
        if playback {
            assert!(
                connection
                    .play(&Target::Default, &[], 44_100, &mut None)
                    .is_err()
            );
        } else {
            assert!(connection.record(&Target::Default).is_err());
        }
        finish(server)?;
    }
    Ok(())
}

#[test]
fn queued_audio_cannot_beat_an_expired_deadline() -> Result<()> {
    let (connection, server) = recording_server(|fake| fake.send_audio(&[0.5]))?;
    let (mut recording, _) = connection.record(&Target::Default)?;
    let _fake = finish(server)?;
    assert_eq!(recording.next(Instant::now())?, None);
    assert_eq!(
        recording.next(Instant::now() + SERVER_LIMIT)?,
        Some(vec![0.5])
    );
    Ok(())
}
