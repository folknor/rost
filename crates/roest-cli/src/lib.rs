//! The `rost` program. It is a library target only so `src/main.rs` can stay a
//! call to [`run`]; this is not an API, and nothing here is meant for other crates.

#![cfg_attr(not(test), deny(clippy::print_stdout))]

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use roest::live::{Dictation, Source, Update};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::Thread;
use std::time::Duration;
use tracing::{debug, info, warn};

mod audio;
mod config;
mod devices;
mod embedding;
mod env;
mod listener;
mod live_test;
mod output;
mod playback;
mod pulse;
mod stt;
mod vad;
mod wakeword;
mod ydotool;

// Keep command results on stdout and tracing diagnostics on stderr.
#[allow(clippy::print_stdout)]
mod report {
    pub(crate) fn line(message: std::fmt::Arguments<'_>) {
        println!("{message}");
    }
}

const WAKE_PROBE_PRINT_THRESHOLD: f32 = 0.01;

// Deliver one detector frame per chunk so the listener can borrow it directly.
// The server fragment and capture queue use the same frame duration.
const CHUNK_SAMPLES: usize = roest::vad::FRAME_SAMPLES;
const SAMPLE_RATE: usize = roest::vad::SAMPLE_RATE;
const _: () = assert!(SAMPLE_RATE == roest_whisper::SAMPLE_RATE);
const _: () = assert!(SAMPLE_RATE == roest::wav::SAMPLE_RATE as usize);

fn seconds(samples: usize) -> f32 {
    samples as f32 / SAMPLE_RATE as f32
}

use config::Config;

/// Diagnostic cadence in 16 kHz audio, carrying fractional frames forward.
#[derive(Default)]
struct DiagWindow {
    samples: usize,
}

impl DiagWindow {
    const SAMPLES: usize = 3 * SAMPLE_RATE;

    fn advance(&mut self, samples: usize) -> bool {
        self.samples += samples;
        if self.samples < Self::SAMPLES {
            return false;
        }
        self.samples %= Self::SAMPLES;
        true
    }
}

/// How long to wait between attempts to open a lost microphone.
const REOPEN_INTERVAL: Duration = Duration::from_secs(2);

#[derive(Parser)]
#[command(name = "rost", about = "Røst - voice-to-keystrokes dictation")]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// List microphones and speakers
    Devices,
    /// Transcribe a 16kHz mono PCM-16 WAV file through whisper (debugging)
    Transcribe {
        /// Path to the WAV file (e.g. dump.wav from ROST_DUMP_WAV)
        path: PathBuf,
    },
    /// Feed a WAV through the wake word pipeline and print per-classification scores
    ProbeWakeword { path: PathBuf },
    /// Feed a WAV through the Silero VAD and print per-frame speech probabilities
    ProbeVad { path: PathBuf },
    /// Run a WAV through everything but the microphone and ydotool, and print
    /// each dictation in it
    ProbeDictation { path: PathBuf },
    /// Listen on the microphone and show each dictation live instead of typing it
    LiveTest {
        /// Hide the log below warnings, so only the dictations show. RUST_LOG still wins
        #[arg(short, long)]
        quiet: bool,
    },
}

fn init_tracing(default: &str) {
    use tracing_subscriber::EnvFilter;
    let filter = match env::var("RUST_LOG") {
        Some(value) => match value.to_str() {
            Some(value) => EnvFilter::try_new(value).unwrap_or_else(|e| {
                eprintln!("Invalid RUST_LOG: {e}");
                EnvFilter::new(default)
            }),
            None => {
                eprintln!("Invalid RUST_LOG: expected UTF-8");
                EnvFilter::new(default)
            }
        },
        None => EnvFilter::new(default),
    };
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();
}

#[derive(serde::Deserialize)]
struct TranscribeConfig {
    stt: config::SttConfig,
    #[serde(default)]
    vad: config::VadConfig,
}

#[derive(serde::Deserialize)]
struct VadProbeConfig {
    vad: config::VadConfig,
}

#[derive(serde::Deserialize)]
struct DictationProbeConfig {
    #[serde(flatten)]
    words: config::WakeConfig,
    vad: config::VadConfig,
    stt: config::SttConfig,
}

/// Parses the command line and runs the program.
///
/// # Errors
///
/// Whatever stopped the chosen command.
pub fn run() -> Result<()> {
    let cli = Cli::parse();
    let quiet = matches!(cli.command, Some(Command::LiveTest { quiet: true }));
    init_tracing(if quiet { "warn" } else { "info" });

    if matches!(cli.command, Some(Command::Devices)) {
        for device in devices::list_devices()? {
            report::line(format_args!("{device}"));
        }
        return Ok(());
    }
    let contents = read_config()?;

    match cli.command {
        Some(Command::Transcribe { path }) => {
            return run_transcribe(&path, &parse_config(&contents)?);
        }
        Some(Command::ProbeWakeword { path }) => {
            return run_probe_wakeword(&path, &parse_config(&contents)?);
        }
        Some(Command::ProbeVad { path }) => {
            return run_probe_vad(&path, &parse_config::<VadProbeConfig>(&contents)?.vad);
        }
        Some(Command::ProbeDictation { path }) => {
            return run_probe_dictation(&path, &parse_config(&contents)?);
        }
        Some(Command::LiveTest { .. }) => {
            return live_test::run(&parse_config(&contents)?);
        }
        Some(Command::Devices) | None => {}
    }

    let config: Config = parse_config(&contents)?;
    info!("Røst v2 starting...");

    let mut audio_stream = audio::AudioStream::start(config.audio.input_device.clone())
        .context("Failed to start audio capture")?;
    if let Some(path) = env::var("ROST_DUMP_WAV") {
        audio_stream.enable_dump(std::path::Path::new(&path));
    }
    info!("Audio capture started");

    let listener = listener::new(
        &config.vad,
        &config.wake_word,
        config.submit_word.as_ref(),
        config.cancel_word.as_ref(),
    )?;

    let wake_sound = wake_sound(&config.audio)?;

    let shutdown = Arc::new(AtomicBool::new(false));
    // Nothing shows the text before it is typed, so no previews.
    let decoders = stt::decoders(&config.stt, false).context("Failed to initialize STT")?;
    let (mut dictation, updates) = Dictation::start(
        Source::Listener(listener),
        decoders,
        stt::settings(Arc::clone(&shutdown)),
    );
    let output = output::spawn(updates, wake_sound, Arc::clone(&shutdown))?;

    set_ctrlc_handler(Arc::clone(&shutdown), std::thread::current())?;

    info!("Listening for wake word...");
    info!("Press Ctrl+C to exit");

    run_main_loop(&mut audio_stream, &mut dictation, &shutdown);

    audio_stream.stop();
    // Every dictation not typed yet is abandoned, and the output stops.
    drop(dictation);
    if output.join().is_err() {
        warn!("The output thread panicked");
    }
    info!("Røst v2 stopped.");
    Ok(())
}

fn wake_sound(audio: &config::AudioConfig) -> Result<Option<playback::AudioPlayer>> {
    let Some(path) = &audio.wake_sound else {
        return Ok(None);
    };
    let clip = playback::SoundClip::load(path).context("Failed to prepare the wake sound")?;
    Ok(Some(playback::AudioPlayer::new(
        &clip,
        audio.output_device.clone(),
        audio.sound_volume,
    )))
}

fn run_probe_vad(path: &std::path::Path, config: &config::VadConfig) -> Result<()> {
    let silero = vad::load(config)?;
    vad::synthetic_probe(&silero)?;
    let samples = roest::wav::read(path)?;
    let global_peak = samples.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    let global_rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt();
    info!(
        path = ?path,
        samples = samples.len(),
        global_peak,
        global_rms,
        "Loaded WAV"
    );
    let probs = silero.probabilities(&samples)?;
    let n = probs.len();
    let max = probs.iter().copied().fold(0.0f32, f32::max);
    let min = probs.iter().copied().fold(1.0f32, f32::min);
    let avg = if n > 0 {
        probs.iter().sum::<f32>() / n as f32
    } else {
        0.0
    };
    let max_idx = probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map_or(0, |(i, _)| i);
    let max_t = seconds(max_idx * roest::vad::FRAME_SAMPLES);
    report::line(format_args!(
        "VAD frames={n} max={max:.4}@t={max_t:.2}s min={min:.4} avg={avg:.4}"
    ));
    // Show ALL high-ish frames
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.05 {
            let t = seconds(i * roest::vad::FRAME_SAMPLES);
            report::line(format_args!("  [{i:4}] t={t:.2}s prob={p:.4}"));
        }
    }
    Ok(())
}

fn run_probe_wakeword(path: &std::path::Path, config: &config::WakeConfig) -> Result<()> {
    let samples = roest::wav::read(path)?;
    info!(
        path = ?path,
        samples = samples.len(),
        seconds = seconds(samples.len()),
        "Loaded WAV"
    );
    let mut words = wakeword::load(
        &config.wake_word,
        config.submit_word.as_ref(),
        config.cancel_word.as_ref(),
    )?;
    let mut diag = wakeword::WakeDiag::new(&words);
    let mut stats = [
        ("wake", Some((0, 0, 0.0f32))),
        ("submit", config.submit_word.as_ref().map(|_| (0, 0, 0.0))),
        ("cancel", config.cancel_word.as_ref().map(|_| (0, 0, 0.0))),
    ];

    // Scores carry their own sample position, including inside a chunk.
    for chunk in samples.chunks(CHUNK_SAMPLES) {
        words.process(chunk, |at, observation| {
            if let roest::listen::Observation::Score { role, score } = observation {
                let word = role.as_str();
                if let Some((_, Some((classifications, rises, max)))) =
                    stats.iter_mut().find(|(name, _)| *name == word)
                {
                    *classifications += 1;
                    *rises += usize::from(score.rose);
                    *max = max.max(score.confidence);
                }
                if score.rose || score.confidence > WAKE_PROBE_PRINT_THRESHOLD {
                    let t = at as f32 / SAMPLE_RATE as f32;
                    let mark = if score.rose { "  <- rose" } else { "" };
                    report::line(format_args!(
                        "  t={t:6.2}s {word} confidence = {:.4}{mark}",
                        score.confidence
                    ));
                }
            }
            // The probe never logged the failure totals of a window.
            diag.observe(observation);
        });
    }
    for (word, stats) in stats {
        if let Some((classifications, rises, max)) = stats {
            report::line(format_args!(
                "{word}: {classifications} classifications, max confidence {max:.4}, {rises} rises"
            ));
        }
    }
    Ok(())
}

/// The whole file as one dictation, cut into pieces and cleaned as røst
/// types a dictation.
fn run_transcribe(path: &std::path::Path, config: &TranscribeConfig) -> Result<()> {
    let samples = roest::wav::read(path)?;
    info!(
        path = ?path,
        samples = samples.len(),
        seconds = seconds(samples.len()),
        "Loaded WAV"
    );
    let source = Source::Whole {
        vad: vad::load(&config.vad)?.stream(),
        threshold: config.vad.speech_threshold,
    };
    let decoders = stt::decoders(&config.stt, false)?;
    let mut abandoned = None;
    stt::run_file(source, decoders, &samples, |update| match update {
        Update::Done { text, .. } => report::line(format_args!("{}", text.render(stt::GAP_MARK))),
        Update::Abandoned { reason, .. } => abandoned = Some(reason),
        _ => {}
    });
    match abandoned {
        Some(reason) => anyhow::bail!("The transcription was abandoned: {reason}"),
        None => Ok(()),
    }
}

/// Every dictation in the file, as the microphone would have brought it.
fn run_probe_dictation(path: &std::path::Path, config: &DictationProbeConfig) -> Result<()> {
    let samples = roest::wav::read(path)?;
    let listener = listener::new(
        &config.vad,
        &config.words.wake_word,
        config.words.submit_word.as_ref(),
        config.words.cancel_word.as_ref(),
    )?;
    let decoders = stt::decoders(&config.stt, false)?;
    stt::run_file(
        Source::Listener(listener),
        decoders,
        &samples,
        |update| match update {
            Update::Started { id } => report::line(format_args!("dictation {id}: wake word")),
            Update::Cut { id, range, forced } => {
                let how = if forced {
                    "without a pause"
                } else {
                    "in a pause"
                };
                report::line(format_args!(
                    "dictation {id}: cut {how} at {:.2}s",
                    seconds(range.end)
                ));
            }
            Update::Text { .. } => {}
            Update::Ended { id, reason } => {
                report::line(format_args!("dictation {id}: finished: {reason}"));
            }
            Update::Abandoned { id, reason } => {
                report::line(format_args!("dictation {id}: abandoned: {reason}"));
            }
            Update::Done { id, text, .. } => {
                for (i, piece) in text.pieces.iter().enumerate() {
                    report::line(format_args!("dictation {id}: piece {i}: {piece:?}"));
                }
                if text.has_text() {
                    let typed = text.render(stt::GAP_MARK);
                    report::line(format_args!("dictation {id}: typed: {typed:?}"));
                } else {
                    report::line(format_args!("dictation {id}: nothing to type"));
                }
            }
        },
    );
    Ok(())
}

fn read_config() -> Result<String> {
    match std::fs::read_to_string("config.toml") {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => anyhow::bail!(
            "config.toml not found in the current directory.\n\
             Create one (see README) and rerun."
        ),
        result => result.context("Failed to read config.toml"),
    }
}

fn parse_config<T: serde::de::DeserializeOwned>(contents: &str) -> Result<T> {
    toml::from_str(contents).context("Failed to parse config.toml")
}

/// The first Ctrl+C asks the main loop to stop, waking it if it is parked. The
/// second exits at once, for when the sound system hangs in a call.
fn set_ctrlc_handler(shutdown: Arc<AtomicBool>, main_thread: Thread) -> Result<()> {
    ctrlc::set_handler(move || {
        if shutdown.swap(true, Ordering::SeqCst) {
            const EXIT_INTERRUPTED: i32 = 130;
            eprintln!("Second Ctrl+C received, exiting immediately. A WAV dump may be incomplete.");
            #[allow(clippy::disallowed_methods)]
            std::process::exit(EXIT_INTERRUPTED);
        }
        main_thread.unpark();
    })
    .context("Failed to set Ctrl+C handler")
}

fn run_main_loop(
    audio_stream: &mut audio::AudioStream,
    dictation: &mut Dictation,
    shutdown: &AtomicBool,
) {
    receive_until_shutdown(
        audio_stream,
        shutdown,
        audio::AudioStream::recv,
        |audio_stream, received| match received {
            Ok(chunk) => {
                if dictation.push(&chunk).is_err() {
                    warn!(
                        "Audio comes faster than it is handled. The dictation going on is cut short"
                    );
                }
            }
            Err(e) => {
                warn!(microphone = %audio_stream.device_name(), error = %format_args!("{e:#}"), "Audio interrupted. Opening the microphone again");
                dictation.lost("the audio was interrupted");
                reopen_until_shutdown(
                    shutdown,
                    || audio_stream.reopen(),
                    || std::thread::park_timeout(REOPEN_INTERVAL),
                );
            }
        },
    );
    info!("Ctrl+C received, shutting down...");
}

/// A handler may reopen the stream. Check shutdown again before waiting for
/// its first packet, as well as after a receive returns.
fn receive_until_shutdown<S, T>(
    source: &mut S,
    shutdown: &AtomicBool,
    mut receive: impl FnMut(&mut S) -> T,
    mut handle: impl FnMut(&mut S, T),
) {
    while !shutdown.load(Ordering::SeqCst) {
        let received = receive(source);
        if shutdown.load(Ordering::SeqCst) {
            break;
        }
        handle(source, received);
    }
}

/// Keep trying to open the microphone until it works or røst is stopped.
fn reopen_until_shutdown(
    shutdown: &AtomicBool,
    mut reopen: impl FnMut() -> Result<(), devices::OpenError>,
    mut wait: impl FnMut(),
) {
    let mut last_error = None;
    while !shutdown.load(Ordering::SeqCst) {
        match reopen() {
            Ok(()) => {
                info!("The microphone is open again");
                return;
            }
            Err(e) => {
                if last_error
                    .as_ref()
                    .is_some_and(|previous| e.same_cause(previous))
                {
                    debug!("Cannot open the microphone yet: {e:#}");
                } else {
                    warn!("Cannot open the microphone yet: {e:#}");
                }
                last_error = Some(e);
            }
        }
        wait();
    }
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    #[ignore = "requires the installed wake models"]
    fn wake_probe_scores_and_times_survive_rechunking() -> Result<()> {
        let models = env::var("ROST_TEST_WAKE_MODEL_DIR").map_or_else(
            || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/wake_word"),
            PathBuf::from,
        );
        let config = config::WakeWordConfig {
            model: "hey_jarvis_v0.1".into(),
            models_dir: models
                .to_str()
                .context("model path must be UTF-8")?
                .to_owned(),
            threshold: None,
        };
        let samples: Vec<_> = (0..4 * SAMPLE_RATE)
            .map(|i| 0.5 * (i as f32 * 0.1).sin())
            .collect();
        let scores = |size| -> Result<Vec<_>> {
            let mut words = wakeword::load(&config, None, None)?;
            let mut scores = Vec::new();
            for chunk in samples.chunks(size) {
                words.process(chunk, |at, observation| {
                    if let roest::listen::Observation::Score { score, .. } = observation {
                        scores.push((at, score.confidence.to_bits(), score.rose));
                    }
                });
            }
            Ok(scores)
        };
        let captured = scores(CHUNK_SAMPLES)?;
        assert!(!captured.is_empty());
        assert_eq!(captured, scores(160)?);
        Ok(())
    }

    #[test]
    fn failed_reopen_waits_once_and_can_be_interrupted() {
        let shutdown = AtomicBool::new(false);
        let mut attempts = 0;
        reopen_until_shutdown(
            &shutdown,
            || {
                attempts += 1;
                Err(devices::OpenError::NotFound {
                    wanted: "mic".into(),
                    available: String::new(),
                })
            },
            || shutdown.store(true, Ordering::SeqCst),
        );
        assert_eq!(attempts, 1);
    }

    #[test]
    fn shutdown_during_successful_reopen_skips_next_receive() {
        let shutdown = AtomicBool::new(false);
        let mut reopened = false;
        receive_until_shutdown(
            &mut reopened,
            &shutdown,
            |reopened| {
                assert!(!*reopened, "the reopened stream has no packet");
                Err::<(), _>("microphone disconnected")
            },
            |reopened, received| {
                assert!(received.is_err());
                shutdown.store(true, Ordering::SeqCst);
                *reopened = true;
            },
        );
        assert!(reopened);
    }

    #[test]
    fn subcommands_accept_only_their_config_sections() -> Result<()> {
        parse_config::<TranscribeConfig>("[stt]\nmodel_path = 'model'")?;
        parse_config::<DictationProbeConfig>(
            "[stt]\nmodel_path = 'model'\n[vad]\n[wake_word]\nmodel = 'wake'",
        )?;
        Ok(())
    }
}
