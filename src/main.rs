use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use tracing::{debug, error, info, warn};

mod audio;
mod claude;
mod commands;
mod config;
mod detect;
mod dtw;
mod embedding;
mod enroll;
mod filenames;
mod pipeline;
mod playback;
mod project_context;
mod resample;
mod state;
mod stt;
mod tts;
mod vad;
mod wakeword;

use config::Config;
use state::AppState;

#[derive(Parser)]
#[command(name = "rost", about = "Røst - voice home assistant")]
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
    tracing_subscriber::fmt::init();

    let cli = Cli::parse();

    let config = load_config()?;

    // Dispatch subcommands
    match cli.command {
        Some(Command::Enroll { name, samples, models_dir }) => {
            return enroll::run(
                &name,
                samples,
                std::path::Path::new(&models_dir),
                &config.vad.model_path,
                &config.audio,
            );
        }
        Some(Command::Detect { name, threshold, models_dir, verbose }) => {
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

    // Default: run the voice assistant
    info!("Røst v2 starting...");

    let config = Arc::new(config);

    log_initial_state();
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

    let main_player = playback::AudioPlayer::new(
        &config.audio.output_device,
        config.audio.speech_volume,
        config.audio.sound_volume,
    )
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

fn load_config() -> Result<Config> {
    let config_path = PathBuf::from("config.toml");
    if !config_path.exists() {
        anyhow::bail!(
            "config.toml not found in the current directory.\n\
             Create one (see README) and rerun. Required sections include \
             [audio], [wake_word], [vad], [stt], [tts], and [claude]."
        );
    }
    let contents =
        std::fs::read_to_string(&config_path).context("Failed to read config.toml")?;
    toml::from_str::<Config>(&contents).context("Failed to parse config.toml")
}

/// Path to the persistent state file.
const STATE_PATH: &str = "state.json";

fn log_initial_state() {
    let state_path = PathBuf::from(STATE_PATH);
    let initial_state = AppState::load(&state_path).unwrap_or_else(|e| {
        warn!("Failed to load state.json, starting fresh: {e}");
        AppState::default()
    });
    info!(
        "Mode: {}",
        match &initial_state.active_project {
            Some(p) => format!("project ({p})"),
            None => "lobby".to_string(),
        }
    );
}

fn init_pipeline(config: &Arc<Config>) -> Result<pipeline::Pipeline> {
    let state_path = PathBuf::from(STATE_PATH);
    let transcriber =
        stt::Transcriber::new(&config.stt.model_path, &config.stt.language)
            .context("Failed to initialize STT")?;
    let tts_engine = tts::Tts::new(&config.tts).context("Failed to initialize TTS engine")?;
    let player = playback::AudioPlayer::new(
        &config.audio.output_device,
        config.audio.speech_volume,
        config.audio.sound_volume,
    )
    .context("Failed to initialize audio playback")?;
    let failure_sound = config
        .audio
        .failure_sound
        .as_ref()
        .map(|path| playback::SoundClip::load(path))
        .transpose()
        .context("Failed to load failure sound")?;

    pipeline::Pipeline::new(
        Arc::clone(config),
        state_path,
        transcriber,
        tts_engine,
        player,
        failure_sound,
    )
    .context("Failed to create pipeline")
}

#[allow(clippy::too_many_arguments, clippy::cognitive_complexity, clippy::too_many_lines)]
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
                pipeline::WorkerEvent::RequestShutdown => {
                    info!("Shutdown requested by voice command");
                    break;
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

                    // Check submit word - immediately submit speech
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

                    // Check cancel word - discard speech and return to idle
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
        // Worker is still processing the previous utterance. Drop this one
        // rather than blocking the audio/wake-word loop. Bumping the interrupt
        // counter would cancel in-progress work, but the user simply spoke
        // again before the previous response finished - leave that running.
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
