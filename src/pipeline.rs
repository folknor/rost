use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use anyhow::Context;
use crossbeam_channel::{Receiver, Sender};
use tracing::{debug, error, info, warn};

use crate::claude::Claude;
use crate::commands::{self, MatchResult};
use crate::config::Config;
use crate::filenames::FilenameResolver;
use crate::playback::{AudioPlayer, SoundClip};
use crate::project_context;
use crate::state::AppState;
use crate::stt::Transcriber;
use crate::tts::Tts;

/// Commands sent from main thread to worker.
pub enum WorkerCommand {
    /// Process a captured speech buffer.
    ProcessSpeech(Vec<f32>),
    /// Shut down the worker thread.
    Shutdown,
}

/// Events sent from worker back to main thread.
pub enum WorkerEvent {
    /// Worker finished processing and is ready for next command.
    Idle,
    /// Worker requests application shutdown (user said "shut down").
    RequestShutdown,
}

/// Bundles all worker-thread state into a single struct to reduce argument counts.
struct WorkerCtx {
    config: Arc<Config>,
    state_path: PathBuf,
    transcriber: Transcriber,
    tts_engine: Tts,
    player: AudioPlayer,
    is_playing: Arc<AtomicBool>,
    failure_sound: Option<SoundClip>,
    claude_client: Claude,
    app_state: AppState,
    project_names: Vec<String>,
}

/// Multi-threaded pipeline coordinator.
///
/// Main thread handles audio capture, wake word detection, and VAD.
/// Worker thread handles STT, command routing, Claude streaming, TTS, and playback.
/// Connected by bounded crossbeam channels.
///
/// The bounded(1) command channel provides natural backpressure: the main thread
/// blocks briefly on send if the worker is still processing (e.g., finishing an
/// interrupted sentence). The AtomicU64 interrupt counter causes the worker to
/// abort quickly when bumped.
pub struct Pipeline {
    cmd_tx: Sender<WorkerCommand>,
    event_rx: Receiver<WorkerEvent>,
    _worker: JoinHandle<()>,
}

impl Pipeline {
    pub fn new(
        config: Arc<Config>,
        state_path: PathBuf,
        transcriber: Transcriber,
        tts_engine: Tts,
        player: AudioPlayer,
        failure_sound: Option<SoundClip>,
    ) -> anyhow::Result<Self> {
        let (cmd_tx, cmd_rx) = crossbeam_channel::bounded(1);
        let (event_tx, event_rx) = crossbeam_channel::bounded(8);
        let is_playing = Arc::new(AtomicBool::new(false));

        let worker = std::thread::Builder::new()
            .name("pipeline-worker".into())
            .spawn(move || {
                let claude_client = Claude::new();
                let app_state =
                    AppState::load(&state_path).unwrap_or_else(|e| {
                        warn!("Worker: failed to load state, starting fresh: {e}");
                        AppState::default()
                    });
                let project_names: Vec<String> =
                    config.projects.keys().cloned().collect();

                let mut ctx = WorkerCtx {
                    config,
                    state_path,
                    transcriber,
                    tts_engine,
                    player,
                    is_playing,
                    failure_sound,
                    claude_client,
                    app_state,
                    project_names,
                };

                worker_loop(cmd_rx, &event_tx, &mut ctx);
            })
            .context("Failed to spawn pipeline worker thread")?;

        Ok(Self {
            cmd_tx,
            event_rx,
            _worker: worker,
        })
    }

    /// Send a command to the worker, blocking if the queue is full.
    /// Use this for shutdown where blocking is fine and the message must land.
    pub fn send(&self, cmd: WorkerCommand) {
        if let Err(e) = self.cmd_tx.send(cmd) {
            error!("Failed to send command to pipeline worker: {e}");
        }
    }

    /// Non-blocking send. Returns `true` if the worker accepted the command,
    /// `false` if the queue was full (worker still busy with previous work)
    /// or disconnected. The audio/main loop uses this so a still-busy worker
    /// can't stall wake-word processing.
    pub fn try_send(&self, cmd: WorkerCommand) -> bool {
        match self.cmd_tx.try_send(cmd) {
            Ok(()) => true,
            Err(crossbeam_channel::TrySendError::Full(_)) => false,
            Err(crossbeam_channel::TrySendError::Disconnected(_)) => {
                error!("Pipeline worker disconnected");
                false
            }
        }
    }

    /// Check for events from the worker (non-blocking).
    pub fn try_recv_event(&self) -> Option<WorkerEvent> {
        self.event_rx.try_recv().ok()
    }
}

/// POSIX-shell single-quote escaping. Wraps the value in single quotes and
/// escapes any embedded single quote as `'\''`. Safe to splice into `sh -c`.
fn shell_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

fn worker_loop(
    cmd_rx: Receiver<WorkerCommand>,
    event_tx: &Sender<WorkerEvent>,
    ctx: &mut WorkerCtx,
) {
    for cmd in cmd_rx {
        match cmd {
            WorkerCommand::ProcessSpeech(audio) => {
                let expected = crate::INTERRUPT.load(Ordering::SeqCst);

                let shutdown = process_speech(&audio, expected, ctx);

                ctx.is_playing.store(false, Ordering::Relaxed);

                if shutdown {
                    drop(event_tx.send(WorkerEvent::RequestShutdown));
                } else {
                    drop(event_tx.send(WorkerEvent::Idle));
                }
            }
            WorkerCommand::Shutdown => {
                break;
            }
        }
    }

    // Save state on exit
    if let Err(e) = ctx.app_state.save(&ctx.state_path) {
        error!("Worker: failed to save state: {e}");
    }
}

/// Process a captured speech buffer through the full pipeline:
/// STT → command match → Claude streaming (with sentence-by-sentence TTS) or local command.
///
/// Returns true if the application should shut down.
fn process_speech(
    audio: &[f32],
    expected: u64,
    ctx: &mut WorkerCtx,
) -> bool {
    // Check interrupt before STT
    if crate::is_interrupted(expected) {
        debug!("Interrupted before STT");
        return false;
    }

    let duration = audio.len() as f32 / 16000.0;
    info!("Speech captured: {duration:.1}s ({} samples)", audio.len());

    // Transcribe
    let text = match ctx.transcriber.transcribe(audio, &ctx.config.stt) {
        Ok(t) if t.is_empty() => {
            info!("Transcription was empty, ignoring");
            return false;
        }
        Ok(t) => {
            info!("Transcribed: {t:?}");
            t
        }
        Err(e) => {
            error!("STT failed: {e}");
            if let Some(clip) = &ctx.failure_sound {
                ctx.player.play_sound_blocking(clip, expected);
            }
            return false;
        }
    };

    // Check interrupt before routing
    if crate::is_interrupted(expected) {
        debug!("Interrupted before routing");
        return false;
    }

    // Route through command matcher
    let match_result = commands::match_command(&text, &ctx.config, &ctx.project_names);

    match match_result {
        MatchResult::NoMatch => {
            // Stream to Claude with sentence-by-sentence TTS
            handle_claude_streaming(&text, expected, ctx);
            false
        }
        MatchResult::Shutdown => {
            speak("Goodbye", &mut ctx.tts_engine, &ctx.player, &ctx.is_playing, expected);
            true
        }
        _ => {
            let result = handle_local_command(
                match_result,
                &ctx.config,
                &mut ctx.app_state,
                &ctx.project_names,
                &ctx.state_path,
            );
            match result {
                Ok(Some(response)) => {
                    speak(&response, &mut ctx.tts_engine, &ctx.player, &ctx.is_playing, expected);
                }
                Ok(None) => {}
                Err(e) => {
                    error!("Command error: {e}");
                    if let Some(clip) = &ctx.failure_sound {
                        ctx.player.play_sound_blocking(clip, expected);
                    }
                }
            }
            false
        }
    }
}

/// Stream a Claude response with sentence-by-sentence TTS.
///
/// Before sending to Claude, resolves spoken filename references against
/// the project's actual files and prepends a file listing for context.
fn handle_claude_streaming(
    text: &str,
    expected: u64,
    ctx: &mut WorkerCtx,
) {
    let project_name = ctx.app_state.active_project.clone();
    let project_info = project_name
        .as_ref()
        .and_then(|name| ctx.config.projects.get(name).map(|cfg| (cfg, name.as_str())));

    // Resolve spoken filenames and inject project context
    let enriched_text = if let Some((project_config, _)) = project_info {
        let root = std::path::Path::new(&project_config.path);
        let resolver = FilenameResolver::scan(root);
        let resolved = resolver.resolve_in_text(text);
        let context = project_context::build_context(root, &resolver);
        if resolved != text {
            info!(original = text, resolved = %resolved, "Resolved filenames in speech");
        }
        format!("{context}{resolved}")
    } else {
        text.to_string()
    };

    let result = ctx.claude_client.send_streaming(
        &enriched_text,
        project_info,
        &mut ctx.app_state,
        &ctx.config.claude,
        &mut |sentence| {
            speak(sentence, &mut ctx.tts_engine, &ctx.player, &ctx.is_playing, expected);
        },
        expected,
    );

    match result {
        Ok(response) => {
            info!("Claude response: {response}");
            if let Err(e) = ctx.app_state.save(&ctx.state_path) {
                error!("Failed to save state: {e}");
            }
        }
        Err(e) => {
            let msg = e.to_string();
            if msg.contains("Interrupted") {
                info!("Claude streaming was interrupted");
            } else {
                error!("Claude error: {e}");
                speak(
                    "Sorry, Claude encountered an error",
                    &mut ctx.tts_engine,
                    &ctx.player,
                    &ctx.is_playing,
                    expected,
                );
            }
        }
    }
}

/// Synthesize and play a text response. Checks interrupt before playing.
fn speak(
    text: &str,
    tts_engine: &mut Tts,
    player: &AudioPlayer,
    is_playing: &AtomicBool,
    expected: u64,
) {
    if crate::is_interrupted(expected) {
        return;
    }

    match tts_engine.synthesize(text) {
        Ok(samples) if !samples.is_empty() => {
            is_playing.store(true, Ordering::Relaxed);
            let finished = player.play_blocking(&samples, tts_engine.sample_rate(), expected);
            is_playing.store(false, Ordering::Relaxed);
            // Short hangover after natural playback so the mic doesn't pick up
            // a trailing echo of the speaker, but skip it on interrupt - the
            // user is trying to talk over us and shouldn't be made to wait.
            if finished {
                let deadline = std::time::Instant::now() + std::time::Duration::from_millis(300);
                while std::time::Instant::now() < deadline {
                    if crate::is_interrupted(expected) {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
            }
        }
        Ok(_) => {}
        Err(e) => {
            warn!("TTS failed: {e}");
        }
    }
}

/// Handle a local command (not Claude). Returns optional response text.
fn handle_local_command(
    match_result: MatchResult,
    config: &Config,
    app_state: &mut AppState,
    project_names: &[String],
    state_path: &std::path::Path,
) -> anyhow::Result<Option<String>> {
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
                None => "No active project - in lobby mode".to_string(),
            };
            Ok(Some(msg))
        }
        MatchResult::Run { command, response, text } => {
            info!("Running command: {command}");
            let cmd = if let Some(project_name) = &app_state.active_project {
                if let Some(project_config) = config.projects.get(project_name) {
                    command.replace("{project_path}", &shell_quote(&project_config.path))
                } else {
                    command.clone()
                }
            } else {
                command.clone()
            };
            let cmd = cmd.replace("{text}", &shell_quote(&text));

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
                    if out.status.success() {
                        Ok(Some(response.unwrap_or_else(|| "Done".to_string())))
                    } else {
                        let stderr = String::from_utf8_lossy(&out.stderr);
                        warn!("Command failed: {stderr}");
                        Ok(Some("Command failed".to_string()))
                    }
                }
                Err(e) => {
                    error!("Failed to run command: {e}");
                    Ok(Some("Failed to run command".to_string()))
                }
            }
        }
        // Shutdown and NoMatch are handled by the caller
        MatchResult::Shutdown | MatchResult::NoMatch => Ok(None),
    }
}
