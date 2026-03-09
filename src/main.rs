use anyhow::{Context, Result};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use tracing::{debug, error, info, warn};

mod audio;
mod claude;
mod commands;
mod config;
mod playback;
mod resample;
mod state;
mod stt;
mod tts;
mod vad;
mod wakeword;

use commands::MatchResult;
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
        let contents = std::fs::read_to_string(&config_path)
            .context("Failed to read config.toml")?;
        toml::from_str::<Config>(&contents)
            .context("Failed to parse config.toml")?
    } else {
        warn!("No config.toml found, using defaults");
        toml::from_str::<Config>("").unwrap_or_else(|_| {
            // Minimal default config
            panic!("Cannot create default config — please create a config.toml");
        })
    };

    // Load runtime state
    let state_path = PathBuf::from("state.json");
    let mut app_state = AppState::load(&state_path)
        .unwrap_or_else(|e| {
            warn!("Failed to load state.json, starting fresh: {e}");
            AppState::default()
        });

    // Collect project names for command matching
    let project_names: Vec<String> = config.projects.keys().cloned().collect();

    // List audio devices
    audio::list_devices()?;

    // Start audio capture
    let audio_stream = audio::AudioStream::start(&config.audio)
        .context("Failed to start audio capture")?;

    info!("Audio capture started, entering main loop");
    info!(
        "Mode: {}",
        match &app_state.active_project {
            Some(p) => format!("project ({p})"),
            None => "lobby".to_string(),
        }
    );

    // Build tokio runtime for async Claude calls
    let rt = tokio::runtime::Runtime::new()
        .context("Failed to create tokio runtime")?;
    let claude_client = claude::Claude::new();

    // Initialize wake word detector
    let mut detector = wakeword::WakeWordDetector::new(&config.wake_word)
        .context("Failed to initialize wake word detector")?;

    // Initialize Silero VAD
    let mut silero_vad = vad::SileroVad::new(&config.vad.model_path, &config.vad)
        .context("Failed to initialize Silero VAD")?;

    // Initialize STT transcriber (loads model + warmup)
    let transcriber = stt::Transcriber::new(&config.stt.model_path)
        .context("Failed to initialize STT transcriber")?;

    // Initialize TTS engine
    let tts_engine = tts::Tts::new(&config.tts)
        .context("Failed to initialize TTS engine")?;

    // Initialize audio playback
    let player = playback::AudioPlayer::new()
        .context("Failed to initialize audio playback")?;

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

    let mut should_shutdown = false;

    loop {
        // Check for Ctrl+C
        if shutdown_flag.load(Ordering::SeqCst) {
            info!("Ctrl+C received, shutting down...");
            break;
        }

        match audio_stream.recv() {
            Ok(chunk) => {
                match state {
                    LoopState::Idle => {
                        match detector.process(&chunk) {
                            Ok(true) => {
                                info!("Wake word detected! Listening...");
                                state = LoopState::Listening;
                                // Start fresh — don't seed with pre-roll because it
                                // contains the wake word itself ("hey jarvis"), which
                                // would contaminate the STT transcription.
                                speech_buffer.clear();
                            }
                            Ok(false) => {}
                            Err(e) => {
                                warn!("Wake word error: {e}");
                            }
                        }
                    }
                    LoopState::Listening => {
                        speech_buffer.extend_from_slice(&chunk);

                        // Silero VAD: neural speech/silence detection
                        let vad_result = silero_vad.process(&chunk);
                        let speech_ended = matches!(vad_result, Ok(Some(false)));

                        if let Err(e) = vad_result {
                            warn!("VAD error: {e}");
                        }

                        // End of speech: Silero VAD detected silence after speech
                        if speech_ended {
                            let duration = speech_buffer.len() as f32 / 16000.0;
                            info!(
                                "Speech captured: {duration:.1}s ({} samples)",
                                speech_buffer.len()
                            );

                            // Transcribe speech
                            match transcriber.transcribe(&speech_buffer, &config.stt) {
                                Ok(text) if text.is_empty() => {
                                    info!("Transcription was empty, ignoring");
                                }
                                Ok(text) => {
                                    info!("Transcribed: {text:?}");

                                    // Route through command matcher / Claude
                                    match handle_utterance(
                                        &text,
                                        &config,
                                        &mut app_state,
                                        &project_names,
                                        &claude_client,
                                        &rt,
                                        &state_path,
                                    ) {
                                        Ok((Some(response), shutdown)) => {
                                            info!("Response: {response}");
                                            // Synthesize and play response
                                            match tts_engine.synthesize(&response) {
                                                Ok(samples) if !samples.is_empty() => {
                                                    player.play_blocking(
                                                        &samples,
                                                        tts_engine.sample_rate(),
                                                    );
                                                    // 300ms hangover after playback —
                                                    // prevents speaker output from
                                                    // triggering wake word detection.
                                                    std::thread::sleep(
                                                        std::time::Duration::from_millis(300),
                                                    );
                                                }
                                                Ok(_) => {}
                                                Err(e) => {
                                                    warn!("TTS failed: {e}");
                                                }
                                            }
                                            should_shutdown = shutdown;
                                        }
                                        Ok((None, shutdown)) => {
                                            should_shutdown = shutdown;
                                        }
                                        Err(e) => {
                                            error!("Error handling utterance: {e}");
                                        }
                                    }
                                }
                                Err(e) => {
                                    error!("STT failed: {e}");
                                }
                            }

                            speech_buffer.clear();
                            detector.reset();
                            silero_vad.reset();
                            state = LoopState::Idle;

                            if should_shutdown {
                                info!("Shutting down...");
                                break;
                            }

                            // Drain stale audio from the channel.
                            // During STT + Claude + TTS (potentially 5-10+ seconds),
                            // audio chunks accumulated in the bounded channel — including
                            // our own TTS playback captured by the mic. Processing these
                            // stale chunks would cause false wake word triggers.
                            let drained = audio_stream.drain();
                            if drained > 0 {
                                debug!("Drained {drained} stale audio chunks");
                            }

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
                }
            }
            Err(e) => {
                error!("Audio stream error: {e}");
                break;
            }
        }
    }

    // Save state before exit
    if let Err(e) = app_state.save(&state_path) {
        error!("Failed to save state: {e}");
    }

    audio_stream.stop();
    info!("Røst v2 stopped.");
    Ok(())
}

/// Handle a transcribed utterance: match commands or send to Claude.
/// Returns (optional response text, should_shutdown).
fn handle_utterance(
    text: &str,
    config: &Config,
    app_state: &mut AppState,
    project_names: &[String],
    claude_client: &claude::Claude,
    rt: &tokio::runtime::Runtime,
    state_path: &PathBuf,
) -> Result<(Option<String>, bool)> {
    let match_result = commands::match_command(text, config, project_names);

    match match_result {
        MatchResult::SwitchProject { name } => {
            if config.projects.contains_key(&name) {
                app_state.active_project = Some(name.clone());
                app_state.save(state_path)?;
                let msg = format!("Switched to {name}");
                info!("{msg}");
                Ok((Some(msg), false))
            } else {
                Ok((Some(format!("Unknown project: {name}")), false))
            }
        }
        MatchResult::NewSession => {
            if let Some(project) = app_state.active_project.clone() {
                app_state.clear_session(&project);
                app_state.save(state_path)?;
                info!("Cleared session for {project}");
                Ok((Some("Starting fresh session".to_string()), false))
            } else {
                Ok((Some("No active project".to_string()), false))
            }
        }
        MatchResult::Lobby => {
            app_state.active_project = None;
            app_state.save(state_path)?;
            info!("Returned to lobby");
            Ok((Some("Back in lobby".to_string()), false))
        }
        MatchResult::ListProjects => {
            let names = project_names.join(", ");
            let msg = if names.is_empty() {
                "No projects configured".to_string()
            } else {
                format!("Projects: {names}")
            };
            Ok((Some(msg), false))
        }
        MatchResult::CurrentProject => {
            let msg = match &app_state.active_project {
                Some(p) => format!("Active project: {p}"),
                None => "No active project — in lobby mode".to_string(),
            };
            Ok((Some(msg), false))
        }
        MatchResult::Shutdown => {
            info!("Shutdown requested");
            Ok((Some("Goodbye".to_string()), true))
        }
        MatchResult::Run { command, response } => {
            info!("Running command: {command}");
            let cmd = if let Some(project_name) = &app_state.active_project {
                if let Some(project_config) = config.projects.get(project_name) {
                    command.replace("{project_path}", &project_config.path)
                } else {
                    command.clone()
                }
            } else {
                command.clone()
            };

            let output = std::process::Command::new("sh")
                .arg("-c")
                .arg(&cmd)
                .output();

            match output {
                Ok(out) => {
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    if !stdout.is_empty() {
                        info!("Command output: {stdout}");
                    }
                    if !out.status.success() {
                        let stderr = String::from_utf8_lossy(&out.stderr);
                        warn!("Command failed: {stderr}");
                    }
                }
                Err(e) => {
                    error!("Failed to run command: {e}");
                }
            }

            Ok((Some(response.unwrap_or_else(|| "Done".to_string())), false))
        }
        MatchResult::NoMatch => {
            // Send to Claude
            let project_name = app_state.active_project.clone();
            let project_info = project_name.as_ref().and_then(|name| {
                config.projects.get(name).map(|cfg| (cfg, name.as_ref()))
            });

            let response = rt.block_on(claude_client.send(
                text,
                project_info,
                app_state,
                &config.claude,
            ));

            match response {
                Ok(text) => {
                    app_state.save(state_path)?;
                    Ok((Some(text), false))
                }
                Err(e) => {
                    error!("Claude error: {e}");
                    Ok((Some("Sorry, Claude encountered an error".to_string()), false))
                }
            }
        }
    }
}
