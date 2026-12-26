use super::*;
use crate::pulse::fake::{Event, FakeServer, finish, recording_server};
use crate::{CHUNK_SAMPLES, env};
use roest::wav::wav_header;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, Ordering};

static NO_STOP: LazyLock<Stop> = LazyLock::new(Stop::without_driver);

fn fake_connect(
    connection: Connection,
) -> impl FnOnce(&pulse::Interrupt) -> Result<(Connection, Target), OpenError> {
    move |interrupt| {
        interrupt
            .register(connection.test_socket())
            .map_err(pulse::SetupError::from)?;
        Ok((connection, Target::Default))
    }
}

/// A stream from a microphone that the test plays.
fn stream() -> Result<(AudioStream, FakeServer)> {
    stream_with(CaptureTiming::DEFAULT, capture_time)
}

fn stream_with(
    timing: CaptureTiming,
    clock: impl Fn() -> Result<CaptureTime> + Send + 'static,
) -> Result<(AudioStream, FakeServer)> {
    let (connection, server) = recording_server(|_| Ok(()))?;
    let (capture, _) = Capture::read(fake_connect(connection), &NO_STOP, timing, clock)?;
    let stream = AudioStream {
        input: DeviceChoice::default(),
        capture: Ok(capture),
        device: Target::Default,
        dump: None,
    };
    Ok((stream, finish(server)?))
}

#[test]
fn open_error_context_renders_each_message_once() {
    let setup = pulse::SetupError::from(anyhow::anyhow!("Device disappeared"))
        .context("Failed to open the microphone");
    let error = anyhow::Error::from(AudioError::Open(setup.into()));
    assert_eq!(
        format!("{error:#}"),
        "Failed to open the microphone: Device disappeared"
    );
}

#[test]
fn a_lost_microphone_keeps_the_type_of_its_cause() {
    use std::error::Error;
    let cause = std::io::Error::from(std::io::ErrorKind::ConnectionReset);
    let text = cause.to_string();
    let error = AudioError::Lost(Arc::new(anyhow::Error::from(cause).context("Read failed")));
    let mut links = std::iter::successors(error.source(), |&link| link.source());
    assert!(links.any(<dyn Error>::is::<std::io::Error>));
    assert_eq!(
        format!("{error:#}"),
        format!("The microphone was interrupted: Read failed: {text}")
    );
    let bare = AudioError::Lost(Arc::new(anyhow::Error::from(std::io::Error::other("gone"))));
    assert!(bare.source().is_some_and(<dyn Error>::is::<std::io::Error>));
    assert_eq!(
        format!("{:#}", anyhow::Error::from(bare)),
        "The microphone was interrupted: gone"
    );
}

/// Everything until the audio ends, and why it does.
fn rest(stream: &mut AudioStream) -> (Vec<f32>, AudioError) {
    let mut samples = Vec::new();
    loop {
        match stream.recv(&NO_STOP) {
            Ok(chunk) => samples.extend(chunk),
            Err(e) => return (samples, e),
        }
    }
}

/// A sample that says where in the audio it belongs, within full scale.
fn numbered(i: usize) -> f32 {
    i as f32 / 4096.0
}

#[test]
fn a_bad_sample_ends_the_capture_and_costs_no_audio_before_it() -> Result<()> {
    let bad_samples = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        101.0,
        -32768.0,
    ];
    let whole = CHUNK_SAMPLES;
    for (bad, at) in bad_samples
        .into_iter()
        .zip([0, 1, whole - 1, whole, whole + 1, 3 * whole + 7])
    {
        // Two frames and a part of one come first. Loud samples are still audio.
        let before = 2 * whole + 100;
        let mut sent: Vec<f32> = (0..before + at).map(numbered).collect();
        sent[5] = 1.5;
        sent[6] = -100.0;
        let (mut stream, mut server) = stream()?;
        server.send_audio(&sent[..before])?;
        let last = [&sent[before..], &[bad, 0.5, 0.5]].concat();
        server.send_audio(&last)?;
        // Some of what follows can fail, once the capture has closed the connection.
        server.send_audio(&[0.5; CHUNK_SAMPLES]).ok();
        let (heard, why) = rest(&mut stream);
        assert_eq!(heard, sent, "{bad} after {at}");
        let AudioError::Lost(reason) = &why else {
            panic!("expected lost capture, got {why:#}");
        };
        let found = reason.downcast_ref::<roest::audio::NotAudio>();
        assert_eq!(found, Some(&roest::audio::NotAudio { at }));
        let text = format!("{why:#}");
        assert!(text.contains(&format!("sample {at} ")), "{text}");
    }
    Ok(())
}

#[test]
fn audio_comes_whole_whatever_the_server_cuts_it_into() -> Result<()> {
    let (mut stream, mut server) = stream()?;
    let sent: Vec<f32> = (0..2000).map(numbered).collect();
    let bytes: Vec<u8> = sent.iter().flat_map(|s| s.to_le_bytes()).collect();
    for part in bytes.chunks(777) {
        server.send_bytes(part)?;
    }
    server.tell(Event::Killed)?;
    let (heard, why) = rest(&mut stream);
    assert_eq!(heard, sent);
    let AudioError::Lost(reason) = why else {
        panic!("expected lost capture, got {why:#}");
    };
    // Repeated reads report the same terminal error.
    assert!(
        matches!(stream.recv(&NO_STOP), Err(AudioError::Lost(again)) if Arc::ptr_eq(&reason, &again))
    );
    Ok(())
}

#[test]
fn a_microphone_that_stops_without_a_word_is_lost() -> Result<()> {
    let idle = CaptureTiming::DEFAULT.idle;
    let reads = std::sync::atomic::AtomicUsize::new(0);
    let (mut stream, mut server) = stream_with(CaptureTiming::DEFAULT, move || {
        // Baseline, start and the full frame precede the gap.
        let boot = if reads.fetch_add(1, Ordering::Relaxed) < 3 {
            Duration::ZERO
        } else {
            idle
        };
        Ok(CaptureTime {
            boot,
            least_sleep: Duration::ZERO,
            most_sleep: Duration::ZERO,
        })
    })?;
    server.send_audio(&[0.5; CHUNK_SAMPLES])?;
    assert_eq!(stream.recv(&NO_STOP)?, [0.5; CHUNK_SAMPLES]);
    server.tell(Event::Suspended(false))?;
    server.send_bytes(&[])?;
    server.send_audio(&[0.25; CHUNK_SAMPLES])?;
    assert!(matches!(stream.recv(&NO_STOP), Err(AudioError::TimedOut(timeout)) if timeout == idle));
    Ok(())
}

/// No message follows the first frame, so only the deadline on the socket can end this.
#[test]
fn a_silent_socket_ends_the_capture() -> Result<()> {
    let idle = Duration::from_millis(50);
    let timing = CaptureTiming {
        idle,
        ..CaptureTiming::DEFAULT
    };
    let (mut stream, mut server) = stream_with(timing, capture_time)?;
    server.send_audio(&[0.5; CHUNK_SAMPLES])?;
    assert_eq!(stream.recv(&NO_STOP)?, [0.5; CHUNK_SAMPLES]);
    assert!(matches!(stream.recv(&NO_STOP), Err(AudioError::TimedOut(t)) if t == idle));
    Ok(())
}

#[test]
fn partial_packets_do_not_renew_the_frame_deadline() -> Result<()> {
    for (first, limit) in [(true, FIRST_AUDIO_TIMEOUT), (false, NO_AUDIO_TIMEOUT)] {
        let reads = std::sync::atomic::AtomicUsize::new(usize::from(first));
        let (mut stream, mut server) = stream_with(CaptureTiming::DEFAULT, move || {
            // Baseline, start and any warmup frame at zero. The final packet
            // comes exactly at expiry, 100 ms after the single sample.
            let boot = match reads.fetch_add(1, Ordering::Relaxed) {
                0..=2 => Duration::ZERO,
                3 => limit - Duration::from_millis(100),
                _ => limit,
            };
            Ok(CaptureTime {
                boot,
                least_sleep: Duration::ZERO,
                most_sleep: Duration::ZERO,
            })
        })?;
        if !first {
            server.send_audio(&[0.5; CHUNK_SAMPLES])?;
            assert_eq!(stream.recv(&NO_STOP)?, [0.5; CHUNK_SAMPLES]);
        }
        server.send_audio(&[0.25])?;
        server.send_audio(&[-0.5; CHUNK_SAMPLES - 1])?;
        assert_eq!(stream.recv(&NO_STOP)?, [0.25]);
        assert!(matches!(stream.recv(&NO_STOP), Err(AudioError::TimedOut(t)) if t == limit));
    }
    Ok(())
}

#[test]
fn stop_wakes_receive_between_the_first_two_samples() -> Result<()> {
    let worker = std::thread::spawn(|| -> Result<()> {
        let stop = Stop::without_driver();
        let (mut stream, mut server) = stream()?;
        server.send_audio(&[0.5])?;
        let capture = stream.capture.as_mut().expect("capture opened");
        let mut requested = false;
        let result = capture.recv_with(&stop, |_| {
            // Request stop after the empty check, before parking. The wake
            // token must survive this ordering even when the producer is idle.
            assert!(!requested, "receive waited again after stop");
            requested = true;
            stop.request();
            std::thread::park();
        });
        assert!(requested);
        assert!(matches!(result, Err(AudioError::Ended)));
        Ok(())
    });
    crate::wait_until(|| worker.is_finished());
    worker
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

#[test]
fn a_packet_queued_past_the_deadline_is_rejected() -> Result<()> {
    let reads = std::sync::atomic::AtomicUsize::new(0);
    let (mut stream, mut server) = stream_with(CaptureTiming::DEFAULT, move || {
        let boot = if reads.fetch_add(1, Ordering::Relaxed) < 2 {
            Duration::ZERO
        } else {
            FIRST_AUDIO_TIMEOUT + Duration::from_secs(1)
        };
        Ok(CaptureTime {
            boot,
            least_sleep: Duration::ZERO,
            most_sleep: Duration::ZERO,
        })
    })?;
    server.send_audio(&[0.5; CHUNK_SAMPLES])?;
    assert!(
        matches!(stream.recv(&NO_STOP), Err(AudioError::TimedOut(t)) if t == FIRST_AUDIO_TIMEOUT)
    );
    Ok(())
}

fn suspend_clock(resumed: Arc<AtomicBool>) -> impl Fn() -> Result<CaptureTime> {
    move || {
        let sleep = Duration::from_secs(u64::from(resumed.load(Ordering::SeqCst)));
        Ok(CaptureTime {
            boot: sleep,
            least_sleep: sleep,
            most_sleep: sleep,
        })
    }
}

#[test]
fn suspend_before_uncork_reply_discards_pending_audio() -> Result<()> {
    let resumed = Arc::new(AtomicBool::new(false));
    let clock = suspend_clock(Arc::clone(&resumed));
    let (connection, server) = recording_server(move |fake| {
        fake.send_audio(&[0.5; CHUNK_SAMPLES])?;
        resumed.store(true, Ordering::SeqCst);
        Ok(())
    })?;
    let (mut capture, _) = Capture::read(
        fake_connect(connection),
        &NO_STOP,
        CaptureTiming::DEFAULT,
        clock,
    )?;
    let _server = finish(server)?;
    assert!(
        matches!(capture.recv(&NO_STOP), Err(AudioError::Lost(e)) if e.to_string().contains("suspended"))
    );
    Ok(())
}

#[test]
fn short_suspend_preserves_only_the_pre_suspend_tail() -> Result<()> {
    let resumed = Arc::new(AtomicBool::new(false));
    let clock = suspend_clock(Arc::clone(&resumed));
    let (mut stream, mut server) = stream_with(CaptureTiming::DEFAULT, clock)?;
    // The first full frame confirms the packet passed the clock check.
    server.send_audio(&[0.5; CHUNK_SAMPLES + 300])?;
    assert_eq!(stream.recv(&NO_STOP)?, [0.5; CHUNK_SAMPLES]);
    resumed.store(true, Ordering::SeqCst);
    server.send_audio(&[-0.5; CHUNK_SAMPLES - 300])?;
    let (heard, why) = rest(&mut stream);
    assert_eq!(heard, [0.5; 300]);
    assert!(matches!(why, AudioError::Lost(e) if e.to_string().contains("suspended")));
    Ok(())
}

#[test]
fn a_vague_reading_is_no_suspend_and_the_next_precise_one_finds_it() -> Result<()> {
    let reads = std::sync::atomic::AtomicUsize::new(0);
    let second = Duration::from_secs(1);
    // Two readings before the audio, one with each packet.
    let (mut stream, mut server) = stream_with(CaptureTiming::DEFAULT, move || {
        let (least_sleep, most_sleep) = match reads.fetch_add(1, Ordering::Relaxed) {
            0 | 1 => (Duration::ZERO, Duration::ZERO),
            2 => (Duration::ZERO, 2 * second),
            _ => (second, second),
        };
        Ok(CaptureTime {
            boot: least_sleep,
            least_sleep,
            most_sleep,
        })
    })?;
    server.send_audio(&[0.5; CHUNK_SAMPLES])?;
    assert_eq!(stream.recv(&NO_STOP)?, [0.5; CHUNK_SAMPLES]);
    server.send_audio(&[-0.5; CHUNK_SAMPLES])?;
    assert!(
        matches!(stream.recv(&NO_STOP), Err(AudioError::Lost(e)) if e.to_string().contains("suspended"))
    );
    Ok(())
}

/// Do not let the reader make room before the producer has finished.
fn wait_for_end(stream: &AudioStream) -> Result<()> {
    let capture = stream.capture.as_ref().map_err(Clone::clone)?;
    if let Some(thread) = &capture.thread {
        crate::wait_until(|| thread.is_finished());
    }
    Ok(())
}

#[test]
fn full_queue_preserves_tail_and_reason() -> Result<()> {
    for overflow in [false, true] {
        let (mut stream, mut server) = stream()?;
        for _ in 0..CHANNEL_CHUNKS {
            server.send_audio(&[0.5; CHUNK_SAMPLES])?;
        }
        server.send_audio(&[0.25; CHUNK_SAMPLES - 1])?;
        if overflow {
            server.send_audio(&[-0.5])?;
        } else {
            server.tell(Event::Killed)?;
        }
        wait_for_end(&stream)?;
        for _ in 0..CHANNEL_CHUNKS {
            assert_eq!(stream.recv(&NO_STOP)?, [0.5; CHUNK_SAMPLES]);
        }
        assert_eq!(stream.recv(&NO_STOP)?, [0.25; CHUNK_SAMPLES - 1]);
        for _ in 0..2 {
            let error = stream.recv(&NO_STOP).expect_err("interruption");
            if overflow {
                assert!(matches!(error, AudioError::TooSlow));
            } else {
                assert!(matches!(error, AudioError::Lost(_)));
            }
        }
    }
    Ok(())
}

/// The audio before a loss is still heard, and none of what follows it.
#[test]
fn audio_lost_under_load_ends_the_capture() -> Result<()> {
    let (mut stream, mut server) = stream()?;
    for i in 0..CHANNEL_CHUNKS + 20 {
        // Fails once the capture has ended and closed the connection.
        if server.send_audio(&[numbered(i); CHUNK_SAMPLES]).is_err() {
            break;
        }
    }
    wait_for_end(&stream)?;
    let (heard, why) = rest(&mut stream);
    let expected: Vec<f32> = (0..CHANNEL_CHUNKS)
        .flat_map(|i| [numbered(i); CHUNK_SAMPLES])
        .collect();
    assert!(heard == expected, "{} samples", heard.len());
    assert!(matches!(why, AudioError::TooSlow), "{why}");
    Ok(())
}

#[test]
fn dropping_a_silent_capture_does_not_hang() -> Result<()> {
    // Only socket shutdown can complete the drop before the outer guard.
    let timing = CaptureTiming {
        first: crate::TEST_TIMEOUT * 2,
        ..CaptureTiming::DEFAULT
    };
    let (stream, server) = stream_with(timing, capture_time)?;
    let worker = std::thread::spawn(move || drop(stream));
    crate::wait_until(|| worker.is_finished());
    worker
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
    drop(server);
    Ok(())
}

#[test]
fn the_dump_is_a_wav_file_of_what_was_heard() -> Result<()> {
    let folder = crate::test_folder()?;
    let path = folder.path().join("dump.wav");
    use std::os::unix::fs::MetadataExt;
    let (mut stream, mut server) = stream()?;
    stream.enable_dump(&path);
    server.send_audio(&[1.0; CHUNK_SAMPLES])?;
    server.send_audio(&[-0.5; 10])?;
    server.tell(Event::Killed)?;
    assert_eq!(rest(&mut stream).0.len(), CHUNK_SAMPLES + 10);
    stream.stop();

    assert_eq!(std::fs::metadata(&path)?.mode() & 0o777, 0o600);
    let file = std::fs::read(&path)?;
    let samples = CHUNK_SAMPLES + 10;
    assert_eq!(file.len(), 44 + 2 * samples);
    assert_eq!(file[..44], wav_header(u32::try_from(samples)?));
    assert_eq!(roest::wav::parse(&file)?.len(), samples);
    assert_eq!(file[44..46], i16::MAX.to_le_bytes());
    assert_eq!(file[file.len() - 2..], (-16384i16).to_le_bytes());
    folder.close()?;
    Ok(())
}

/// Against a real sound server, for example one started for the purpose and
/// named in `PULSE_SERVER`. `ROST_TEST_INPUT` and `ROST_TEST_OUTPUT` choose the
/// devices, and without them the tests fail before they open one.
/// `ROST_TEST_SECONDS` is how long to listen. Gaps are printed and the
/// microphone is opened again, so that it can be unplugged meanwhile.
#[test]
#[ignore = "needs a sound server and a microphone named in ROST_TEST_INPUT"]
fn a_real_server_is_heard() -> Result<()> {
    let input = devices::test_device("ROST_TEST_INPUT")?;
    for device in devices::list_devices()? {
        eprintln!("{device}");
    }
    let seconds = env::var("ROST_TEST_SECONDS").map_or(Ok(3), |s| s.to_string_lossy().parse())?;
    let started = Instant::now();
    let mut stream = AudioStream::start(input, &NO_STOP)?;
    println!("opened in {:?}", started.elapsed());
    let mut heard = 0;
    let mut peak = 0.0f32;
    let mut recovery = Recovery::default();
    let end = started
        .checked_add(Duration::from_secs(seconds))
        .context("Test duration too long")?;
    while Instant::now() < end {
        match stream.recv(&NO_STOP) {
            Ok(chunk) => {
                recovery.heard(chunk.len());
                if heard == 0 {
                    println!("first audio after {:?}", started.elapsed());
                }
                heard += chunk.len();
                peak = chunk.iter().fold(peak, |m, s| m.max(s.abs()));
            }
            Err(e) => {
                println!("{:?}: {e:#}", started.elapsed());
                recovery.reopen(&mut stream, &NO_STOP, Some(end));
            }
        }
    }
    println!(
        "heard {:.2}s in {:?}, peak {peak:.3}",
        roest::audio::duration(heard).as_secs_f32(),
        started.elapsed()
    );
    assert!(heard > 0);
    Ok(())
}

#[test]
fn shutdown_leaves_setup_even_before_there_is_a_socket() -> Result<()> {
    let stop = Stop::without_driver();
    let requested = stop.clone();
    let (release, wait) = crossbeam_channel::bounded(1);
    let (finished, done) = crossbeam_channel::bounded(1);
    let result = Capture::read(
        move |_| {
            requested.request();
            let released = wait.recv_timeout(pulse::SERVER_LIMIT).is_ok();
            finished.send(released).ok();
            Err(pulse::SetupError::from(anyhow::anyhow!("No server")).into())
        },
        &stop,
        CaptureTiming::DEFAULT,
        capture_time,
    );
    assert!(result.is_err());
    release.send(())?;
    assert!(done.recv_timeout(crate::TEST_TIMEOUT)?);
    Ok(())
}

#[test]
fn shutdown_closes_the_socket_while_waiting_for_uncork() -> Result<()> {
    let stop = Stop::without_driver();
    let (connection, server) = pulse::fake::stalled_uncork(stop.clone())?;
    let result = Capture::read(
        fake_connect(connection),
        &stop,
        CaptureTiming::DEFAULT,
        capture_time,
    );
    assert!(result.is_err());
    finish(server)?;
    Ok(())
}
