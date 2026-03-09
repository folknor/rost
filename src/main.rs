use anyhow::{Context, Result};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tracing::{error, info, warn};

mod audio;
mod claude;
mod commands;
mod config;
mod resample;
mod state;
mod stt;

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

    // Main loop: accumulate audio, process wake word, STT, dispatch
    // For now, this is a simplified loop that reads audio and prints levels.
    // Wake word detection will be added once ONNX models are downloaded.
    info!("Listening... (wake word detection not yet implemented)");
    info!("Press Ctrl+C to exit");

    // Accumulate audio for level monitoring
    let mut frame_count: u64 = 0;
    loop {
        match audio_stream.recv() {
            Ok(chunk) => {
                frame_count += 1;

                // Print audio level every ~1 second (assuming ~62 chunks/sec at 256 samples/chunk)
                if frame_count % 62 == 0 {
                    let rms = (chunk.iter().map(|s| s * s).sum::<f32>() / chunk.len() as f32).sqrt();
                    let db = 20.0 * rms.max(1e-10).log10();
                    info!("Audio level: {db:.1} dB RMS ({} samples)", chunk.len());
                }

                // TODO: Feed to wake word detector
                // TODO: When wake word detected:
                //   1. Accumulate audio with VAD
                //   2. On silence: run STT
                //   3. Match command or send to Claude
                //   4. TTS response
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
fn handle_utterance(
    text: &str,
    config: &Config,
    app_state: &mut AppState,
    project_names: &[String],
    claude_client: &claude::Claude,
    rt: &tokio::runtime::Runtime,
    state_path: &PathBuf,
) -> Result<Option<String>> {
    info!("Transcribed: {text:?}");

    let match_result = commands::match_command(text, config, project_names);

    match match_result {
        MatchResult::SwitchProject { name } => {
            if config.projects.contains_key(&name) {
                app_state.active_project = Some(name.clone());
                app_state.save(state_path)?;
                let msg = format!("Switched to {name}");
                info!("{msg}");
                Ok(Some(msg))
            } else {
                Ok(Some(format!("Unknown project: {name}")))
            }
        }
        MatchResult::NewSession => {
            if let Some(project) = app_state.active_project.clone() {
                app_state.clear_session(&project);
                app_state.save(state_path)?;
                info!("Cleared session for {project}");
                Ok(Some("Starting fresh session".to_string()))
            } else {
                Ok(Some("No active project".to_string()))
            }
        }
        MatchResult::Lobby => {
            app_state.active_project = None;
            app_state.save(state_path)?;
            info!("Returned to lobby");
            Ok(Some("Back in lobby".to_string()))
        }
        MatchResult::ListProjects => {
            let names = project_names.join(", ");
            let msg = if names.is_empty() {
                "No projects configured".to_string()
            } else {
                format!("Projects: {names}")
            };
            Ok(Some(msg))
        }
        MatchResult::CurrentProject => {
            let msg = match &app_state.active_project {
                Some(p) => format!("Active project: {p}"),
                None => "No active project — in lobby mode".to_string(),
            };
            Ok(Some(msg))
        }
        MatchResult::Shutdown => {
            info!("Shutdown requested");
            Ok(Some("Goodbye".to_string()))
            // Caller should exit after TTS
        }
        MatchResult::Run { command, response } => {
            info!("Running command: {command}");
            // Substitute {project_path} in the command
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

            Ok(Some(response.unwrap_or_else(|| "Done".to_string())))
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
                    Ok(Some(text))
                }
                Err(e) => {
                    error!("Claude error: {e}");
                    Ok(Some("Sorry, Claude encountered an error".to_string()))
                }
            }
        }
    }
}
