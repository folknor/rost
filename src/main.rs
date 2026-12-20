use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use tracing::{debug, error, info, warn};

mod audio;
mod config;
mod detect;
mod dtw;
mod embedding;
mod enroll;
mod onnx_env;
mod pipeline;
mod playback;
mod resample;
mod stt;
mod vad;
mod wakeword;
mod ydotool;

use config::Config;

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
    /// Listen and detect a previously enrolled word in real time
    Detect {
        /// Name of the enrolled word to detect
        #[arg(short, long)]
        name: String,
        /// Detection threshold (lower = more sensitive)
        #[arg(short, long, default_value_t = 0.4)]
        threshold: f32,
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
static INTERRUPT: AtomicU64 = AtomicU64::new(0);

/// Bump the interrupt counter, causing all stages to notice and abort.
fn interrupt() -> u64 {
    INTERRUPT.fetch_add(1, Ordering::SeqCst) + 1
}

/// Check if our expected interrupt value is still current.
fn is_interrupted(expected: u64) -> bool {
    INTERRUPT.load(Ordering::SeqCst) != expected
}

fn main() -> Result<()> {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info,ort=warn"));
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

    let config = Arc::new(config);

    audio::list_devices()?;

    let audio_stream =
        audio::AudioStream::start(&config.audio).context("Failed to start audio capture")?;
    info!("Audio capture started");

    let mut detector = wakeword::WakeWordDetector::new(&config.wake_word)
        .context("Failed to initialize wake word detector")?;
    let mut submit_detector = config
        .submit_word
        .as_ref()
        .map(wakeword::WakeWordDetector::new)
        .transpose()
        .context("Failed to initialize submit word detector")?;
    let mut cancel_detector = config
        .cancel_word
        .as_ref()
        .map(wakeword::WakeWordDetector::new)
        .transpose()
        .context("Failed to initialize cancel word detector")?;
    let mut silero_vad = vad::SileroVad::new(&config.vad.model_path, &config.vad)
        .context("Failed to initialize Silero VAD")?;

    let wake_sound = config
        .audio
        .wake_sound
        .as_ref()
        .map(|path| playback::SoundClip::load(path))
        .transpose()
        .context("Failed to load wake sound")?;

    let main_player =
        playback::AudioPlayer::new(&config.audio.output_device, config.audio.sound_volume)
            .context("Failed to initialize main-thread audio playback")?;

    let pipeline_handle = init_pipeline(&config)?;

    let shutdown_flag = Arc::new(AtomicBool::new(false));
    {
        let flag = Arc::clone(&shutdown_flag);
        ctrlc::set_handler(move || {
            flag.store(true, Ordering::SeqCst);
        })
        .context("Failed to set Ctrl+C handler")?;
    }

    info!("Listening for wake word...");
    info!("Press Ctrl+C to exit");

    run_main_loop(
        &audio_stream,
        &pipeline_handle,
        &shutdown_flag,
        &mut detector,
        &mut submit_detector,
        &mut cancel_detector,
        &mut silero_vad,
        &wake_sound,
        &main_player,
    );

    audio_stream.stop();
    info!("Røst v2 stopped.");
    Ok(())
}

fn run_probe_vad(path: &std::path::Path, config: &Config) -> Result<()> {
    {
        let mut v = vad::SileroVad::new(&config.vad.model_path, &config.vad)?;
        v.synthetic_probe()?;
    }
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
    let mut vad = vad::SileroVad::new(&config.vad.model_path, &config.vad)?;
    let probs = vad.probe(&samples)?;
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
    let mut detector = wakeword::WakeWordDetector::new(&config.wake_word)?;
    let confidences = detector.probe(&samples)?;
    let n = confidences.len();
    let max_c = confidences.iter().copied().fold(0.0f32, f32::max);
    let avg_c = if n > 0 {
        confidences.iter().sum::<f32>() / n as f32
    } else {
        0.0
    };
    info!("Probed {n} classifications, max={max_c:.4}, avg={avg_c:.4}");
    // Print every confidence with its approximate time offset.
    // Each classification slides ~MEL_STEP*16ms after the window fills.
    for (i, c) in confidences.iter().enumerate() {
        if *c > 0.01 {
            println!("  [{i:4}] confidence = {c:.4}");
        }
    }
    println!("MAX confidence: {max_c:.4}");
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
    let transcriber = stt::Transcriber::new(&config.stt.model_path, &config.stt.language)?;
    let text = transcriber.transcribe(&samples, &config.stt)?;
    info!("Transcription: {text:?}");
    println!("{text}");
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
        warn!("Expected 16kHz, got {sample_rate} Hz; transcribing anyway");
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

fn init_pipeline(config: &Arc<Config>) -> Result<pipeline::Pipeline> {
    let transcriber = stt::Transcriber::new(&config.stt.model_path, &config.stt.language)
        .context("Failed to initialize STT")?;

    pipeline::Pipeline::new(Arc::clone(config), transcriber).context("Failed to create pipeline")
}

#[allow(
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::too_many_lines
)]
fn run_main_loop(
    audio_stream: &audio::AudioStream,
    pipeline_handle: &pipeline::Pipeline,
    shutdown_flag: &AtomicBool,
    detector: &mut wakeword::WakeWordDetector,
    submit_detector: &mut Option<wakeword::WakeWordDetector>,
    cancel_detector: &mut Option<wakeword::WakeWordDetector>,
    silero_vad: &mut vad::SileroVad,
    wake_sound: &Option<playback::SoundClip>,
    main_player: &playback::AudioPlayer,
) {
    #[derive(Debug, PartialEq)]
    enum LoopState {
        Idle,
        Listening,
    }

    let mut state = LoopState::Idle;
    let mut speech_buffer: Vec<f32> = Vec::new();

    loop {
        if shutdown_flag.load(Ordering::SeqCst) {
            info!("Ctrl+C received, shutting down...");
            pipeline_handle.send(pipeline::WorkerCommand::Shutdown);
            break;
        }

        if let Some(event) = pipeline_handle.try_recv_event() {
            match event {
                pipeline::WorkerEvent::Idle => {
                    debug!("Worker is idle");
                }
            }
        }

        match audio_stream.recv() {
            Ok(chunk) => match state {
                LoopState::Idle => match detector.process(&chunk) {
                    Ok(true) => {
                        info!("Wake word detected! Listening...");
                        interrupt();
                        if let Some(clip) = wake_sound {
                            main_player.play_sound(clip);
                        }
                        state = LoopState::Listening;
                        speech_buffer.clear();
                    }
                    Ok(false) => {}
                    Err(e) => {
                        warn!("Wake word error: {e}");
                    }
                },
                LoopState::Listening => {
                    speech_buffer.extend_from_slice(&chunk);

                    if let Some(d) = submit_detector.as_mut() {
                        match d.process(&chunk) {
                            Ok(true) => {
                                info!("Submit word detected, submitting speech");
                                send_speech(
                                    &mut speech_buffer,
                                    pipeline_handle,
                                    detector,
                                    submit_detector.as_mut(),
                                    cancel_detector.as_mut(),
                                    silero_vad,
                                );
                                state = LoopState::Idle;
                                continue;
                            }
                            Err(e) => warn!("Submit word error: {e}"),
                            _ => {}
                        }
                    }

                    if let Some(d) = cancel_detector.as_mut() {
                        match d.process(&chunk) {
                            Ok(true) => {
                                info!("Cancel word detected, discarding speech");
                                speech_buffer.clear();
                                detector.reset();
                                if let Some(d) = submit_detector.as_mut() {
                                    d.reset();
                                }
                                d.reset();
                                silero_vad.reset();
                                state = LoopState::Idle;
                                info!("Listening for wake word...");
                                continue;
                            }
                            Err(e) => warn!("Cancel word error: {e}"),
                            _ => {}
                        }
                    }

                    let vad_result = silero_vad.process(&chunk);
                    let speech_ended = matches!(vad_result, Ok(Some(false)));

                    if let Err(e) = vad_result {
                        warn!("VAD error: {e}");
                    }

                    if speech_ended {
                        send_speech(
                            &mut speech_buffer,
                            pipeline_handle,
                            detector,
                            submit_detector.as_mut(),
                            cancel_detector.as_mut(),
                            silero_vad,
                        );
                        state = LoopState::Idle;
                    }

                    if speech_buffer.len() > 16000 * 30 {
                        warn!("Speech buffer exceeded 30s, discarding");
                        speech_buffer.clear();
                        detector.reset();
                        if let Some(d) = submit_detector.as_mut() {
                            d.reset();
                        }
                        if let Some(d) = cancel_detector.as_mut() {
                            d.reset();
                        }
                        silero_vad.reset();
                        state = LoopState::Idle;
                        info!("Listening for wake word...");
                    }
                }
            },
            Err(e) => {
                error!("Audio stream error: {e}");
                break;
            }
        }
    }
}

fn send_speech(
    speech_buffer: &mut Vec<f32>,
    pipeline_handle: &pipeline::Pipeline,
    detector: &mut wakeword::WakeWordDetector,
    submit_detector: Option<&mut wakeword::WakeWordDetector>,
    cancel_detector: Option<&mut wakeword::WakeWordDetector>,
    silero_vad: &mut vad::SileroVad,
) {
    let duration = speech_buffer.len() as f32 / 16000.0;
    info!("Speech ended: {duration:.1}s");

    let buffer = std::mem::take(speech_buffer);
    if !pipeline_handle.try_send(pipeline::WorkerCommand::ProcessSpeech(buffer)) {
        tracing::warn!("Pipeline worker busy, dropping speech");
    }

    detector.reset();
    if let Some(d) = submit_detector {
        d.reset();
    }
    if let Some(d) = cancel_detector {
        d.reset();
    }
    silero_vad.reset();
    info!("Listening for wake word...");
}
