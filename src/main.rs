use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use rost_whisper::Cancel;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::Thread;
use std::time::Duration;
use tracing::{debug, error, info, warn};

mod audio;
mod config;
mod detect;
mod dictation;
mod dtw;
mod embedding;
mod enroll;
mod listener;
mod pipeline;
mod playback;
mod pulse;
mod stt;
mod vad;
mod wakeword;
mod ydotool;

use config::Config;
use listener::{Event, Listener};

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
    /// Record samples and enroll a custom wake/submit/cancel word
    Enroll {
        /// Name for this word (e.g. "wake", "submit", "cancel")
        #[arg(short, long)]
        name: String,
        /// Number of samples to record
        #[arg(short, long, default_value_t = 5)]
        samples: usize,
        /// Path to the wake word models directory (for mel + embedding ONNX)
        #[arg(long, default_value = "./models/wake_word")]
        models_dir: String,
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
    /// Listen and detect a previously enrolled word in real time
    Detect {
        /// Name of the enrolled word to detect
        #[arg(short, long)]
        name: String,
        /// Override the saved DTW distance cutoff (higher accepts more matches)
        #[arg(short, long)]
        threshold: Option<f32>,
        /// Path to the wake word models directory (for mel + embedding ONNX)
        #[arg(long, default_value = "./models/wake_word")]
        models_dir: String,
        /// Print continuous distance values
        #[arg(short, long)]
        verbose: bool,
    },
}

/// Global interrupt counter - all pipeline stages check this for cancellation.
/// Incrementing it signals all stages to abort their current work.
/// Its value is also the id of the current dictation.
static INTERRUPT: AtomicU64 = AtomicU64::new(0);

/// Bump the interrupt counter, causing all stages to notice and abort.
/// Returns the new value.
fn interrupt() -> u64 {
    INTERRUPT.fetch_add(1, Ordering::SeqCst) + 1
}

/// Check if our expected interrupt value is still current.
fn is_interrupted(expected: u64) -> bool {
    INTERRUPT.load(Ordering::SeqCst) != expected
}

fn main() -> Result<()> {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let cli = Cli::parse();

    let config = load_config()?;

    match cli.command {
        Some(Command::Enroll {
            name,
            samples,
            models_dir,
        }) => {
            return enroll::run(
                &name,
                samples,
                std::path::Path::new(&models_dir),
                &config.vad.model_path,
                &config.audio,
            );
        }
        Some(Command::Transcribe { path }) => {
            return run_transcribe(&path, &config);
        }
        Some(Command::ProbeWakeword { path }) => {
            return run_probe_wakeword(&path, &config);
        }
        Some(Command::ProbeVad { path }) => {
            return run_probe_vad(&path, &config);
        }
        Some(Command::ProbeDictation { path }) => {
            return run_probe_dictation(&path, &config);
        }
        Some(Command::Detect {
            name,
            threshold,
            models_dir,
            verbose,
        }) => {
            return detect::run(
                &name,
                threshold,
                std::path::Path::new(&models_dir),
                &config.audio,
                verbose,
            );
        }
        None => {}
    }

    info!("Røst v2 starting...");

    audio::list_devices()?;

    let audio_stream =
        audio::AudioStream::start(&config.audio).context("Failed to start audio capture")?;
    info!("Audio capture started");

    let mut listener = Listener::new(&config)?;

    let wake_sound = config
        .audio
        .wake_sound
        .as_ref()
        .map(|path| {
            let clip = playback::SoundClip::load(path)?;
            playback::AudioPlayer::new(
                &clip,
                &config.audio.output_device,
                config.audio.sound_volume,
            )
        })
        .transpose()
        .context("Failed to prepare the wake sound")?;

    let mut session = Session {
        pipeline: init_pipeline(&config)?,
        wake_sound,
        dictation: 0,
    };

    let shutdown = Arc::new(AtomicBool::new(false));
    set_ctrlc_handler(Arc::clone(&shutdown), std::thread::current())?;

    info!("Listening for wake word...");
    info!("Press Ctrl+C to exit");

    run_main_loop(&audio_stream, &mut listener, &mut session, &shutdown);

    audio_stream.stop();
    info!("Røst v2 stopped.");
    Ok(())
}

fn run_probe_vad(path: &std::path::Path, config: &Config) -> Result<()> {
    let silero = vad::load(&config.vad)?;
    vad::synthetic_probe(&silero)?;
    let samples = read_wav_pcm16_mono_16k(path)?;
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
    let max_t = max_idx as f32 * 512.0 / 16_000.0;
    info!("VAD frames={n} max={max:.4}@t={max_t:.2}s min={min:.4} avg={avg:.4}");
    // Show ALL high-ish frames
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.05 {
            let t = i as f32 * 512.0 / 16_000.0;
            println!("  [{i:4}] t={t:.2}s prob={p:.4}");
        }
    }
    Ok(())
}

fn run_probe_wakeword(path: &std::path::Path, config: &Config) -> Result<()> {
    let samples = read_wav_pcm16_mono_16k(path)?;
    info!(
        path = ?path,
        samples = samples.len(),
        seconds = samples.len() as f32 / 16_000.0,
        "Loaded WAV"
    );
    let models_dir = std::path::Path::new(&config.wake_word.models_dir);
    let mut extractor = embedding::EmbeddingExtractor::new(models_dir)?;
    let mut detector = wakeword::WakeWordDetector::new(&config.wake_word)?;

    // Feed 10ms at a time, so that the audio fed so far is the time of each
    // score. The detector sees the same embeddings whatever the chunk size.
    let mut fed = 0usize;
    let mut classifications = 0usize;
    let mut rises = 0usize;
    let mut max_confidence = 0.0f32;
    for chunk in samples.chunks(160) {
        fed += chunk.len();
        for embedding in extractor.process(chunk)? {
            let Some(score) = detector.score(&embedding)? else {
                continue;
            };
            classifications += 1;
            max_confidence = max_confidence.max(score.confidence);
            if score.rose {
                rises += 1;
            }
            if score.rose || score.confidence > 0.01 {
                let t = fed as f32 / 16_000.0;
                let mark = if score.rose { "  <- rose" } else { "" };
                println!("  t={t:6.2}s confidence = {:.4}{mark}", score.confidence);
            }
        }
    }
    println!("Classifications: {classifications}");
    println!("MAX confidence: {max_confidence:.4}");
    // Only a rise while idle wakes røst. One phrase can dip and rise again,
    // but by then the main loop is listening.
    println!("Rises across the threshold: {rises}");
    Ok(())
}

fn run_transcribe(path: &std::path::Path, config: &Config) -> Result<()> {
    let samples = read_wav_pcm16_mono_16k(path)?;
    info!(
        path = ?path,
        samples = samples.len(),
        seconds = samples.len() as f32 / 16_000.0,
        "Loaded WAV"
    );
    let transcriber = stt::Transcriber::new(&config.stt)?;
    let text = transcriber.transcribe(&samples, Cancel::never())?;
    info!("Transcription: {text:?}");
    println!("{text}");
    Ok(())
}

fn run_probe_dictation(path: &std::path::Path, config: &Config) -> Result<()> {
    let samples = read_wav_pcm16_mono_16k(path)?;
    let mut listener = Listener::new(config)?;
    let transcriber = stt::Transcriber::new(&config.stt)?;

    let mut texts = Vec::new();
    let mut report = |event: Event, at: f32| {
        let mut transcribe = |audio: &[f32]| {
            if !audio.is_empty() {
                let text = pipeline::transcribe(audio, &transcriber, Cancel::never());
                println!("           {:.2}s: {text:?}", audio.len() as f32 / 16_000.0);
                texts.push(text);
            }
        };
        match event {
            Event::Started => println!("t={at:7.2}s wake word"),
            Event::Piece(piece) => {
                let how = if piece.forced {
                    "without a pause"
                } else {
                    "in a pause"
                };
                println!("t={at:7.2}s cut {how}");
                transcribe(&piece.audio);
            }
            Event::Finished { reason, audio } => {
                println!("t={at:7.2}s finished: {reason}");
                transcribe(&audio);
                println!("           typed: {:?}", pipeline::join(&texts));
                texts.clear();
            }
            Event::Abandoned { reason } => {
                println!("t={at:7.2}s abandoned: {reason}");
                texts.clear();
            }
        }
    };

    let mut fed = 0usize;
    for chunk in samples.chunks(160) {
        fed += chunk.len();
        listener.process(chunk, |event| {
            report(event, fed as f32 / 16_000.0);
            true
        });
    }
    if let Some(event) = listener.audio_lost("the file ended") {
        report(event, fed as f32 / 16_000.0);
    }
    Ok(())
}

/// Read a 16kHz mono PCM-16 WAV file into f32 samples in [-1.0, 1.0].
fn read_wav_pcm16_mono_16k(path: &std::path::Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("Failed to read {path:?}"))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        anyhow::bail!("Not a RIFF/WAVE file: {path:?}");
    }
    // Walk chunks looking for fmt and data.
    let mut pos = 12usize;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data: &[u8] = &[];
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(bytes.len());
        let body = &bytes[body_start..body_end];
        match id {
            b"fmt " => {
                if body.len() < 16 {
                    anyhow::bail!("fmt chunk too small");
                }
                let audio_format = u16::from_le_bytes([body[0], body[1]]);
                if audio_format != 1 {
                    anyhow::bail!("Only PCM (fmt 1) supported, got {audio_format}");
                }
                channels = u16::from_le_bytes([body[2], body[3]]);
                sample_rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                bits_per_sample = u16::from_le_bytes([body[14], body[15]]);
            }
            b"data" => {
                data = body;
            }
            _ => {}
        }
        pos = body_start + size + (size & 1);
    }
    if channels != 1 {
        anyhow::bail!("Expected mono, got {channels} channels");
    }
    if sample_rate != 16_000 {
        anyhow::bail!("Expected 16kHz, got {sample_rate} Hz");
    }
    if bits_per_sample != 16 {
        anyhow::bail!("Expected 16-bit PCM, got {bits_per_sample}");
    }
    let mut samples = Vec::with_capacity(data.len() / 2);
    let (pairs, _rest) = data.as_chunks::<2>();
    for pair in pairs {
        let s = i16::from_le_bytes(*pair);
        samples.push(f32::from(s) / f32::from(i16::MAX));
    }
    Ok(samples)
}

fn load_config() -> Result<Config> {
    let config_path = PathBuf::from("config.toml");
    if !config_path.exists() {
        anyhow::bail!(
            "config.toml not found in the current directory.\n\
             Create one (see README) and rerun. Required sections: \
             [audio], [wake_word], [vad], [stt]."
        );
    }
    let contents = std::fs::read_to_string(&config_path).context("Failed to read config.toml")?;
    toml::from_str::<Config>(&contents).context("Failed to parse config.toml")
}

fn init_pipeline(config: &Config) -> Result<pipeline::Pipeline> {
    let transcriber = stt::Transcriber::new(&config.stt).context("Failed to initialize STT")?;

    pipeline::Pipeline::new(transcriber).context("Failed to create pipeline")
}

/// The first Ctrl+C asks the main loop to stop, waking it if it is parked. The
/// second exits at once, for when the sound system hangs in a call.
fn set_ctrlc_handler(shutdown: Arc<AtomicBool>, main_thread: Thread) -> Result<()> {
    ctrlc::set_handler(move || {
        if shutdown.swap(true, Ordering::SeqCst) {
            std::process::exit(130);
        }
        // The worker runs until the process ends, and should not type meanwhile.
        interrupt();
        main_thread.unpark();
    })
    .context("Failed to set Ctrl+C handler")
}

fn run_main_loop(
    audio_stream: &audio::AudioStream,
    listener: &mut Listener,
    session: &mut Session,
    shutdown: &AtomicBool,
) {
    loop {
        let received = audio_stream.recv();
        // Checked after the wait, so that a lost microphone is not reopened.
        if shutdown.load(Ordering::SeqCst) {
            break;
        }
        match received {
            Ok(chunk) => listener.process(&chunk, |event| session.handle(event)),
            Err(e) => {
                error!("Audio interrupted: {e}. Opening the microphone again");
                if let Some(event) = listener.audio_lost("the audio was interrupted") {
                    session.handle(event);
                }
                reopen(audio_stream, shutdown);
            }
        }
    }
    info!("Ctrl+C received, shutting down...");
}

/// Keep trying to open the microphone until it works or røst is stopped.
fn reopen(audio_stream: &audio::AudioStream, shutdown: &AtomicBool) {
    let mut last_reason = String::new();
    while !shutdown.load(Ordering::SeqCst) {
        match audio_stream.reopen() {
            Ok(()) => {
                info!("The microphone is open again");
                return;
            }
            Err(e) => {
                let reason = format!("{e:#}");
                if reason == last_reason {
                    debug!("Cannot open the microphone yet: {reason}");
                } else {
                    warn!("Cannot open the microphone yet: {reason}");
                    last_reason = reason;
                }
            }
        }
        std::thread::park_timeout(REOPEN_INTERVAL);
    }
}

/// Acts on what the listener hears.
struct Session {
    pipeline: pipeline::Pipeline,
    wake_sound: Option<playback::AudioPlayer>,
    /// Id of the current dictation.
    dictation: u64,
}

impl Session {
    /// Returns `false` if the dictation had to be given up.
    fn handle(&mut self, event: Event) -> bool {
        match event {
            Event::Started => {
                info!("Wake word detected! Listening...");
                self.dictation = interrupt();
                if let Some(sound) = &mut self.wake_sound {
                    sound.play();
                }
                true
            }
            Event::Piece(piece) => {
                if piece.forced {
                    warn!("No pause to cut the dictation in, so a word may be damaged");
                }
                self.send(piece.audio, false)
            }
            Event::Finished { reason, audio } => {
                info!("Dictation finished: {reason}");
                let sent = self.send(audio, true);
                info!("Listening for wake word...");
                sent
            }
            Event::Abandoned { reason } => {
                info!("Dictation abandoned: {reason}");
                interrupt();
                info!("Listening for wake word...");
                true
            }
        }
    }

    fn send(&self, audio: Vec<f32>, last: bool) -> bool {
        let sent = self.pipeline.try_send(pipeline::Job {
            dictation: self.dictation,
            audio,
            last,
        });
        if !sent {
            error!("The transcription worker is stuck or gone. This dictation is lost");
            interrupt();
        }
        sent
    }
}
