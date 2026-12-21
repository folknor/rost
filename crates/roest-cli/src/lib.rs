//! The `rost` program. It is a library target only so `src/main.rs` can stay a
//! call to [`run`]; this is not an API, and nothing here is meant for other crates.

#![cfg_attr(not(test), deny(clippy::print_stdout))]

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use roest::live::{Dictation, Source, Update};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::Thread;
use std::time::Duration;
use tracing::{debug, info, warn};

mod audio;
mod config;
mod detect;
mod dtw;
mod embedding;
mod enroll;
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

const SAMPLE_RATE: usize = roest::vad::SAMPLE_RATE;
const _: () = assert!(SAMPLE_RATE == roest_whisper::SAMPLE_RATE);
const _: () = assert!(SAMPLE_RATE == roest::wav::SAMPLE_RATE as usize);

fn seconds(samples: usize) -> f32 {
    samples as f32 / SAMPLE_RATE as f32
}

use config::{Config, EnrollmentConfig};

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
    /// Record samples and enroll a custom wake/submit/cancel word
    Enroll {
        /// Name for this word (e.g. "wake", "submit", "cancel")
        #[arg(short, long)]
        name: String,
        /// Number of samples to record
        #[arg(short, long, default_value_t = 5)]
        samples: usize,
        /// Override wake_word.models_dir for the mel and embedding ONNX files
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },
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
    /// Listen and detect a previously enrolled word in real time
    Detect {
        /// Name of the enrolled word to detect
        #[arg(short, long)]
        name: String,
        /// Override the saved DTW distance cutoff (higher accepts more matches)
        #[arg(short, long, value_parser = detect::parse_threshold)]
        threshold: Option<f32>,
        /// Override wake_word.models_dir for the mel and embedding ONNX files
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Print continuous distance values
        #[arg(short, long)]
        verbose: bool,
    },
}

fn init_tracing(default: &str) {
    use tracing_subscriber::EnvFilter;
    let filter = match audio::env::var("RUST_LOG") {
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
struct EnrollConfig {
    #[serde(flatten)]
    enrollment: EnrollmentConfig,
    vad: Option<config::EnrollmentVadConfig>,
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
        for device in audio::list_devices()? {
            report::line(format_args!("{device}"));
        }
        return Ok(());
    }
    let contents = read_config()?;

    match cli.command {
        Some(Command::Enroll {
            name,
            samples,
            models_dir,
        }) => {
            let config: EnrollConfig = parse_config(&contents)?;
            let model_path = config
                .vad
                .map_or_else(config::default_vad_model, |vad| vad.model_path);
            return enroll::run(
                &name,
                samples,
                wake_models_dir(models_dir.as_deref(), &config.enrollment),
                &model_path,
                &config.enrollment.audio,
            );
        }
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
        Some(Command::Detect {
            name,
            threshold,
            models_dir,
            verbose,
        }) => {
            let config: EnrollmentConfig = parse_config(&contents)?;
            return detect::run(
                &name,
                threshold,
                wake_models_dir(models_dir.as_deref(), &config),
                &config.audio,
                verbose,
            );
        }
        Some(Command::Devices) | None => {}
    }

    let config: Config = parse_config(&contents)?;
    info!("Røst v2 starting...");

    let mut audio_stream =
        audio::AudioStream::start(&config.audio).context("Failed to start audio capture")?;
    if let Some(path) = audio::env::var("ROST_DUMP_WAV") {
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
    audio
        .wake_sound
        .as_ref()
        .map(|path| {
            let clip = playback::SoundClip::load(path)?;
            playback::AudioPlayer::new(&clip, &audio.output_device, audio.sound_volume)
        })
        .transpose()
        .context("Failed to prepare the wake sound")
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

    // Use 10 ms chunks so the end of a chunk is the time of its score.
    let mut fed = 0usize;
    for chunk in samples.chunks(160) {
        fed += chunk.len();
        words.process(chunk, |_, observation| {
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
                    let t = seconds(fed);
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

fn wake_models_dir<'a>(override_dir: Option<&'a Path>, config: &'a EnrollmentConfig) -> &'a Path {
    override_dir.unwrap_or_else(|| {
        config
            .wake_word
            .as_ref()
            .map_or(config::DEFAULT_MODELS_DIR, |word| word.models_dir.as_str())
            .as_ref()
    })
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
                warn!(microphone = ?audio_stream.device_name(), error = %format_args!("{e:#}"), "Audio interrupted. Opening the microphone again");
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
    mut reopen: impl FnMut() -> Result<()>,
    mut wait: impl FnMut(),
) {
    let mut last_cause = None;
    while !shutdown.load(Ordering::SeqCst) {
        match reopen() {
            Ok(()) => {
                info!("The microphone is open again");
                return;
            }
            Err(e) => {
                let cause = reopen_cause(&e);
                if cause.is_some() && cause == last_cause {
                    debug!("Cannot open the microphone yet: {e:#}");
                } else {
                    warn!("Cannot open the microphone yet: {e:#}");
                }
                last_cause = cause;
            }
        }
        wait();
    }
}

#[derive(PartialEq, Eq)]
enum ReopenCause {
    DeviceNotFound,
    ServerRefused(u32),
    Io(std::io::ErrorKind),
}

fn reopen_cause(error: &anyhow::Error) -> Option<ReopenCause> {
    for cause in error.chain() {
        if matches!(
            cause.downcast_ref::<audio::AudioError>(),
            Some(audio::AudioError::NotFound { .. })
        ) {
            return Some(ReopenCause::DeviceNotFound);
        }
        if let Some(refusal) = cause.downcast_ref::<pulse::ServerRefused>() {
            return Some(ReopenCause::ServerRefused(refusal.code));
        }
        if let Some(io) = cause.downcast_ref::<std::io::Error>() {
            return Some(ReopenCause::Io(io.kind()));
        }
    }
    // Message-only errors provide no stable class for deduplication.
    None
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn failed_reopen_waits_once_and_can_be_interrupted() {
        let shutdown = AtomicBool::new(false);
        let mut attempts = 0;
        reopen_until_shutdown(
            &shutdown,
            || {
                attempts += 1;
                anyhow::bail!("microphone unavailable");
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
        let enrollment = parse_config::<EnrollConfig>("[audio]")?;
        assert!(enrollment.vad.is_none());
        assert_eq!(
            wake_models_dir(None, &enrollment.enrollment),
            Path::new(config::DEFAULT_MODELS_DIR),
        );
        parse_config::<DictationProbeConfig>(
            "[stt]\nmodel_path = 'model'\n[vad]\n[wake_word]\nmodel = 'wake'",
        )?;
        Ok(())
    }

    #[test]
    fn enrollment_commands_default_to_configured_models() -> Result<()> {
        let config: EnrollmentConfig = toml::from_str(include_str!("../../../config.toml"))?;
        for command in ["enroll", "detect"] {
            let cli = Cli::try_parse_from(["rost", command, "--name", "wake"])?;
            let models_dir = match cli.command {
                Some(Command::Enroll { models_dir, .. } | Command::Detect { models_dir, .. }) => {
                    models_dir
                }
                _ => anyhow::bail!("expected an enrollment command"),
            };
            assert_eq!(
                wake_models_dir(models_dir.as_deref(), &config),
                Path::new(&config.wake_word.as_ref().expect("wake config").models_dir)
            );
            let override_dir = Path::new("alternate-models");
            assert_eq!(wake_models_dir(Some(override_dir), &config), override_dir);
        }
        Ok(())
    }
}
