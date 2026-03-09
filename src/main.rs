use anyhow::{Context, Result};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use tracing::{debug, error, info, warn};

mod audio;
mod claude;
mod commands;
mod config;
mod pipeline;
mod playback;
mod resample;
mod state;
mod stt;
mod tts;
mod vad;
mod wakeword;

use config::Config;
use state::AppState;

/// Global interrupt counter — all pipeline stages check this for cancellation.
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
    info!("Røst v2 starting...");

    // Load config
    let config_path = PathBuf::from("config.toml");
    let config = if config_path.exists() {
        let contents =
            std::fs::read_to_string(&config_path).context("Failed to read config.toml")?;
        toml::from_str::<Config>(&contents).context("Failed to parse config.toml")?
    } else {
        warn!("No config.toml found, using defaults");
        toml::from_str::<Config>("").unwrap_or_else(|_| {
            panic!("Cannot create default config — please create a config.toml");
        })
    };
    let config = Arc::new(config);

    // Load state (for initial log message; pipeline worker loads its own copy)
    let state_path = PathBuf::from("state.json");
    let initial_state = AppState::load(&state_path).unwrap_or_else(|e| {
        warn!("Failed to load state.json, starting fresh: {e}");
        AppState::default()
    });

    // List audio devices
    audio::list_devices()?;

    // Start audio capture
    let audio_stream =
        audio::AudioStream::start(&config.audio).context("Failed to start audio capture")?;

    info!("Audio capture started, entering main loop");
    info!(
        "Mode: {}",
        match &initial_state.active_project {
            Some(p) => format!("project ({p})"),
            None => "lobby".to_string(),
        }
    );
    drop(initial_state); // Pipeline worker owns the authoritative copy

    // Initialize wake word detector (stays on main thread)
    let mut detector = wakeword::WakeWordDetector::new(&config.wake_word)
        .context("Failed to initialize wake word detector")?;

    // Initialize Silero VAD (stays on main thread)
    let mut silero_vad = vad::SileroVad::new(&config.vad.model_path, &config.vad)
        .context("Failed to initialize Silero VAD")?;

    // Initialize components that move to the worker thread
    let transcriber =
        stt::Transcriber::new(&config.stt.model_path).context("Failed to initialize STT")?;
    let tts_engine = tts::Tts::new(&config.tts).context("Failed to initialize TTS engine")?;
    let player =
        playback::AudioPlayer::new().context("Failed to initialize audio playback")?;

    // Create pipeline (spawns worker thread)
    let pipeline_handle = pipeline::Pipeline::new(
        config.clone(),
        state_path,
        transcriber,
        tts_engine,
        player,
    )
    .context("Failed to create pipeline")?;

    // Graceful shutdown on Ctrl+C
    let shutdown_flag = Arc::new(AtomicBool::new(false));
    {
        let flag = shutdown_flag.clone();
        ctrlc::set_handler(move || {
            flag.store(true, Ordering::SeqCst);
        })
        .context("Failed to set Ctrl+C handler")?;
    }

    info!("Listening for wake word...");
    info!("Press Ctrl+C to exit");

    // Main loop state
    #[derive(Debug, PartialEq)]
    enum LoopState {
        /// Passively listening for wake word
        Idle,
        /// Wake word detected, capturing speech until silence
        Listening,
    }

    let mut state = LoopState::Idle;
    let mut speech_buffer: Vec<f32> = Vec::new();

    loop {
        // Check for Ctrl+C
        if shutdown_flag.load(Ordering::SeqCst) {
            info!("Ctrl+C received, shutting down...");
            pipeline_handle.send(pipeline::WorkerCommand::Shutdown);
            break;
        }

        // Check for worker events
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
                        // Interrupt any in-progress worker (cancels STT/Claude/TTS)
                        interrupt();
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

                    // Silero VAD: neural speech/silence detection
                    let vad_result = silero_vad.process(&chunk);
                    let speech_ended = matches!(vad_result, Ok(Some(false)));

                    if let Err(e) = vad_result {
                        warn!("VAD error: {e}");
                    }

                    // End of speech: send to worker for processing
                    if speech_ended {
                        let duration = speech_buffer.len() as f32 / 16000.0;
                        info!("Speech ended: {duration:.1}s");

                        // Send to worker — blocks briefly if worker is still
                        // aborting from an interrupt (bounded(1) channel)
                        pipeline_handle.send(pipeline::WorkerCommand::ProcessSpeech(
                            std::mem::take(&mut speech_buffer),
                        ));

                        detector.reset();
                        silero_vad.reset();
                        state = LoopState::Idle;
                        info!("Listening for wake word...");
                    }

                    // Safety: cap at 30 seconds of audio
                    if speech_buffer.len() > 16000 * 30 {
                        warn!("Speech buffer exceeded 30s, discarding");
                        speech_buffer.clear();
                        detector.reset();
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

    audio_stream.stop();
    info!("Røst v2 stopped.");
    Ok(())
}
