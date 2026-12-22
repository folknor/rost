use super::*;
use crate::pulse::fake::{Event, FakeServer, recording};
use crate::{CHUNK_SAMPLES, env};
use roest::wav::wav_header;
use std::sync::atomic::{AtomicBool, Ordering};

/// A stream from a microphone that the test plays.
fn stream() -> Result<(AudioStream, FakeServer)> {
    stream_with(CaptureTiming::DEFAULT, capture_time)
}

fn stream_with(
    timing: CaptureTiming,
    clock: impl Fn() -> Result<Duration> + Send + 'static,
) -> Result<(AudioStream, FakeServer)> {
    let (connection, server) = recording()?;
    let stream = AudioStream {
        input: DeviceChoice::default(),
        capture: Ok(Capture::read(connection, timing, clock)?),
        device: Target::Default,
        dump: None,
    };
    Ok((stream, server))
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

/// Everything until the audio ends, and why it does.
fn rest(stream: &mut AudioStream) -> (Vec<f32>, AudioError) {
    let mut samples = Vec::new();
    loop {
        match stream.recv() {
            Ok(chunk) => samples.extend(chunk),
            Err(e) => return (samples, e),
        }
    }
}

#[test]
fn audio_comes_whole_whatever_the_server_cuts_it_into() -> Result<()> {
    let (mut stream, mut server) = stream()?;
    let sent: Vec<f32> = (0..2000).map(|i| i as f32).collect();
    let bytes: Vec<u8> = sent.iter().flat_map(|s| s.to_le_bytes()).collect();
    for part in bytes.chunks(777) {
        server.send_bytes(part)?;
    }
    server.tell(Event::Killed)?;
    let (heard, why) = rest(&mut stream);
    assert_eq!(heard, sent);
    let AudioError::Lost(reason) = why else {
        panic!("expected lost capture, got {why}");
    };
    // Repeated reads report the same terminal error.
    assert!(matches!(stream.recv(), Err(AudioError::Lost(again)) if Arc::ptr_eq(&reason, &again)));
    Ok(())
}

#[test]
fn a_microphone_that_stops_without_a_word_is_lost() -> Result<()> {
    let idle = Duration::from_millis(400);
    let timing = CaptureTiming {
        idle,
        ..CaptureTiming::DEFAULT
    };
    let (mut stream, mut server) = stream_with(timing, capture_time)?;
    server.send_audio(&[0.5; CHUNK_SAMPLES])?;
    assert_eq!(stream.recv()?, [0.5; CHUNK_SAMPLES]);
    let started = Instant::now();
    // Other messages are not audio, and neither are empty frames. They have to be sent
    // before the limit, so most of it is left for a busy machine that wakes this thread late.
    std::thread::sleep(idle / 4);
    server.tell(Event::Suspended(false))?;
    server.send_bytes(&[])?;
    assert!(matches!(stream.recv(), Err(AudioError::TimedOut(timeout)) if timeout == idle));
    assert!(started.elapsed() < NO_AUDIO_TIMEOUT);
    Ok(())
}

#[test]
fn a_packet_queued_across_suspend_is_rejected() -> Result<()> {
    let first_read = AtomicBool::new(true);
    let (mut stream, mut server) = stream_with(CaptureTiming::DEFAULT, move || {
        if first_read.swap(false, Ordering::Relaxed) {
            Ok(Duration::ZERO)
        } else {
            Ok(FIRST_AUDIO_TIMEOUT + Duration::from_secs(1))
        }
    })?;
    server.send_audio(&[0.5; CHUNK_SAMPLES])?;
    assert!(
        matches!(stream.recv(), Err(AudioError::TimedOut(timeout)) if timeout == FIRST_AUDIO_TIMEOUT)
    );
    Ok(())
}

/// The audio before a loss is still heard, and none of what follows it.
#[test]
fn audio_lost_under_load_ends_the_capture() -> Result<()> {
    let (mut stream, mut server) = stream()?;
    for i in 0..CHANNEL_CHUNKS + 20 {
        // Fails once the capture has ended and closed the connection.
        if server.send_audio(&[i as f32; CHUNK_SAMPLES]).is_err() {
            break;
        }
    }
    // Until the thread has ended, so that reading does not make room first.
    let capture = &stream.capture;
    while let Ok(capture) = capture.as_ref()
        && capture.ended.get().is_none()
    {
        std::thread::sleep(Duration::from_millis(5));
    }
    let (heard, why) = rest(&mut stream);
    let expected: Vec<f32> = (0..CHANNEL_CHUNKS)
        .flat_map(|i| [i as f32; CHUNK_SAMPLES])
        .collect();
    assert!(heard == expected, "{} samples", heard.len());
    assert!(matches!(why, AudioError::TooSlow), "{why}");
    Ok(())
}

#[test]
fn dropping_a_silent_capture_does_not_hang() -> Result<()> {
    let (stream, server) = stream()?;
    let started = Instant::now();
    drop(stream);
    assert!(started.elapsed() < NO_AUDIO_TIMEOUT);
    drop(server);
    Ok(())
}

#[test]
fn the_dump_is_a_wav_file_of_what_was_heard() -> Result<()> {
    let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
    let path = folder.path().join("dump.wav");
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    std::fs::write(&path, b"old dump")?;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644))?;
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
    Ok(())
}

/// Against a real sound server, for example one started for the purpose and
/// named in `PULSE_SERVER`. `ROST_TEST_INPUT` and `ROST_TEST_OUTPUT` choose the
/// devices. `ROST_TEST_SECONDS` is how long to listen. Gaps are printed and the
/// microphone is opened again, so that it can be unplugged meanwhile.
#[test]
#[ignore = "needs a sound server and a microphone"]
fn a_real_server_is_heard() -> Result<()> {
    tracing_subscriber::fmt().init();
    let env = |name: &str| env::var(name).and_then(|value| value.into_string().ok());
    let input = env("ROST_TEST_INPUT")
        .map(DeviceChoice::from)
        .unwrap_or_default();
    for device in devices::list_devices()? {
        eprintln!("{device}");
    }
    let seconds = env("ROST_TEST_SECONDS").map_or(Ok(3), |s| s.parse())?;
    let started = Instant::now();
    let mut stream = AudioStream::start(input)?;
    println!("opened in {:?}", started.elapsed());
    let mut heard = 0;
    let mut peak = 0.0f32;
    while started.elapsed() < Duration::from_secs(seconds) {
        match stream.recv() {
            Ok(chunk) => {
                if heard == 0 {
                    println!("first audio after {:?}", started.elapsed());
                }
                heard += chunk.len();
                peak = chunk.iter().fold(peak, |m, s| m.max(s.abs()));
            }
            Err(e) => {
                println!("{:?}: {e}", started.elapsed());
                while let Err(e) = stream.reopen() {
                    println!("{:?}: {e:#}", started.elapsed());
                    std::thread::sleep(Duration::from_millis(500));
                }
                println!("{:?}: open again", started.elapsed());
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
