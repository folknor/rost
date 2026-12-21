use super::*;
use crate::pulse::tests::{Event, FakeServer, recording};
use std::sync::atomic::{AtomicBool, Ordering};

/// A stream from a microphone that the test plays.
fn stream(config: &AudioConfig) -> Result<(AudioStream<'_>, FakeServer)> {
    stream_with(config, CaptureTiming::DEFAULT, capture_time)
}

fn stream_with(
    config: &AudioConfig,
    timing: CaptureTiming,
    clock: impl Fn() -> Result<Duration> + Send + 'static,
) -> Result<(AudioStream<'_>, FakeServer)> {
    let (connection, server) = recording()?;
    let stream = AudioStream {
        config,
        capture: Ok(Capture::read(connection, timing, clock)?),
        device: None,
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

fn config() -> Result<AudioConfig> {
    Ok(toml::from_str("")?)
}

fn error(stream: &mut AudioStream) -> String {
    stream
        .recv()
        .map_or_else(|e| e.to_string(), |a| format!("{} samples", a.len()))
}

/// Everything until the audio ends, and why it does.
fn rest(stream: &mut AudioStream) -> (Vec<f32>, String) {
    let mut samples = Vec::new();
    loop {
        match stream.recv() {
            Ok(chunk) => samples.extend(chunk),
            Err(e) => return (samples, e.to_string()),
        }
    }
}

#[test]
fn audio_comes_whole_whatever_the_server_cuts_it_into() -> Result<()> {
    let config = config()?;
    let (mut stream, mut server) = stream(&config)?;
    let sent: Vec<f32> = (0..2000).map(|i| i as f32).collect();
    let bytes: Vec<u8> = sent.iter().flat_map(|s| s.to_le_bytes()).collect();
    for part in bytes.chunks(777) {
        server.send_bytes(part)?;
    }
    server.tell(Event::Killed)?;
    let (heard, why) = rest(&mut stream);
    assert_eq!(heard, sent);
    assert!(why.contains("ended the recording"), "{why}");
    // And it stays that way.
    assert_eq!(error(&mut stream), why);
    Ok(())
}

#[test]
fn a_microphone_that_stops_without_a_word_is_lost() -> Result<()> {
    let config = config()?;
    let idle = Duration::from_millis(200);
    let timing = CaptureTiming {
        idle,
        ..CaptureTiming::DEFAULT
    };
    let (mut stream, mut server) = stream_with(&config, timing, capture_time)?;
    server.send_audio(&[0.5; CHUNK_SAMPLES])?;
    assert_eq!(stream.recv()?, [0.5; CHUNK_SAMPLES]);
    let started = Instant::now();
    // Other messages are not audio, and neither are empty frames.
    std::thread::sleep(idle / 2);
    server.tell(Event::Suspended(false))?;
    server.send_bytes(&[])?;
    let why = error(&mut stream);
    assert!(why.contains("No audio"), "{why}");
    assert!(started.elapsed() < NO_AUDIO_TIMEOUT);
    Ok(())
}

#[test]
fn a_packet_queued_across_suspend_is_rejected() -> Result<()> {
    let config = config()?;
    let first_read = AtomicBool::new(true);
    let (mut stream, mut server) = stream_with(&config, CaptureTiming::DEFAULT, move || {
        if first_read.swap(false, Ordering::Relaxed) {
            Ok(Duration::ZERO)
        } else {
            Ok(FIRST_AUDIO_TIMEOUT + Duration::from_secs(1))
        }
    })?;
    server.send_audio(&[0.5; CHUNK_SAMPLES])?;
    assert!(error(&mut stream).contains("No audio"));
    Ok(())
}

/// The audio before a loss is still heard, and none of what follows it.
#[test]
fn audio_lost_under_load_ends_the_capture() -> Result<()> {
    let config = config()?;
    let (mut stream, mut server) = stream(&config)?;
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
    assert!(why.contains("could not keep up"), "{why}");
    Ok(())
}

#[test]
fn dropping_a_silent_capture_does_not_hang() -> Result<()> {
    let config = config()?;
    let (stream, server) = stream(&config)?;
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
    let config = config()?;
    let (mut stream, mut server) = stream(&config)?;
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
    assert_eq!(
        file[..44],
        wav_header(u32::try_from(samples)?, roest::wav::SAMPLE_RATE)
    );
    assert_eq!(roest::wav::parse(&file)?.len(), samples);
    assert_eq!(file[44..46], i16::MAX.to_le_bytes());
    assert_eq!(file[file.len() - 2..], (-16384i16).to_le_bytes());
    Ok(())
}

#[test]
fn dump_finalizes_at_the_riff_limit() -> Result<()> {
    let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
    let path = folder.path().join("limit.wav");
    let mut dump = WavDump::create(&path)?;
    // Simulate the preceding samples without writing a multi-gigabyte fixture.
    dump.samples_written = MAX_MONO_SAMPLES - 1;
    dump.write_samples(&[1.0, -1.0]);
    assert!(dump.writer.is_none());
    dump.write_samples(&[0.0]);
    let bytes = std::fs::read(&path)?;
    assert_eq!(bytes.len(), 46);
    assert_eq!(bytes[4..8], (u32::MAX - 1).to_le_bytes());
    assert_eq!(bytes[40..44], (MAX_MONO_SAMPLES * 2).to_le_bytes());
    assert_eq!(bytes[44..], i16::MAX.to_le_bytes());
    Ok(())
}

#[test]
fn dump_recovers_complete_samples_after_a_partial_write() -> Result<()> {
    let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
    let path = folder.path().join("partial.wav");
    let mut dump = WavDump::create(&path)?;
    let writer = dump.writer.as_mut().expect("dump is open");
    writer.get_mut().write_all(&[0xff, 0x7f, 0xaa])?;
    dump.write_samples(&[-1.0]);
    dump.finalize(true);

    let bytes = std::fs::read(&path)?;
    assert_eq!(bytes.len(), 46);
    assert_eq!(bytes[..44], wav_header(1, roest::wav::SAMPLE_RATE));
    assert_eq!(bytes[44..], i16::MAX.to_le_bytes());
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
    let mut config = config()?;
    if let Some(input) = env("ROST_TEST_INPUT") {
        config.input_device = input.into();
    }
    for device in list_devices()? {
        eprintln!("{device}");
    }
    let seconds = env("ROST_TEST_SECONDS").map_or(Ok(3), |s| s.parse())?;
    let started = Instant::now();
    let mut stream = AudioStream::start(&config)?;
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
        heard as f32 / roest::wav::SAMPLE_RATE as f32,
        started.elapsed()
    );
    assert!(heard > 0);
    Ok(())
}
