use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::io::BufRead;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tracing::{debug, info, warn};

use crate::config::{ClaudeConfig, ProjectConfig};
use crate::state::AppState;

/// Streaming JSON event types from `claude -p --output-format stream-json`.
/// Each line of stdout is one of these JSON objects.
#[derive(Debug, Deserialize)]
struct StreamEvent {
    #[serde(rename = "type")]
    event_type: String,
    /// Present on "message" events (unused but part of the wire format)
    #[allow(dead_code)]
    message: Option<MessageEvent>,
    /// Present on "content_block_delta" events
    delta: Option<Delta>,
    /// Present on "result" events (final)
    result: Option<String>,
    /// Session ID - present on the final "result" event
    session_id: Option<String>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct MessageEvent {
    id: Option<String>,
    role: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Delta {
    #[serde(rename = "type")]
    #[allow(dead_code)]
    delta_type: Option<String>,
    text: Option<String>,
}

/// Cancellable watchdog that kills a process after timeout.
struct Watchdog {
    done: Arc<AtomicBool>,
}

impl Watchdog {
    fn cancel(&self) {
        self.done.store(true, Ordering::Relaxed);
    }
}

fn spawn_watchdog(child_pid: u32, timeout_secs: u64) -> Result<Watchdog> {
    let done = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&done);
    std::thread::Builder::new()
        .name("claude-watchdog".into())
        .spawn(move || {
            let deadline = std::time::Instant::now()
                + std::time::Duration::from_secs(timeout_secs);
            while std::time::Instant::now() < deadline {
                if flag.load(Ordering::Relaxed) {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
            if !flag.load(Ordering::Relaxed) {
                warn!("Claude process timed out after {timeout_secs}s, killing");
                #[cfg(unix)]
                #[allow(clippy::cast_possible_wrap)]
                unsafe {
                    libc::kill(child_pid as i32, libc::SIGTERM);
                }
            }
        })
        .context("Failed to spawn watchdog thread")?;
    Ok(Watchdog { done })
}

/// Shells out to `claude -p` for each request. No persistent state.
pub struct Claude;

impl Claude {
    pub fn new() -> Self {
        Claude
    }

    /// Send text to Claude CLI with streaming sentence-by-sentence output.
    ///
    /// Reads stdout line by line, detects sentence boundaries, and calls
    /// `on_sentence` for each complete sentence. This enables TTS to start
    /// speaking while Claude is still generating.
    pub fn send_streaming(
        &self,
        text: &str,
        project: Option<(&ProjectConfig, &str)>,
        state: &mut AppState,
        claude_config: &ClaudeConfig,
        on_sentence: &mut dyn FnMut(&str),
        expected: u64,
    ) -> Result<String> {
        let cmd = Self::build_command(text, project, state, claude_config);
        let mut child = Self::spawn(cmd)?;
        let watchdog = spawn_watchdog(child.id(), claude_config.timeout_seconds)?;

        let (full_text, session_id) =
            Self::read_stream(&mut child, &mut |s| on_sentence(s), expected)?;

        watchdog.cancel();

        // Flush remaining text from batcher handled inside read_stream
        Self::finish_child(&mut child);

        // Store session_id for future --resume calls
        if let (Some(name), Some(sid)) = (project.map(|(_, name)| name), &session_id) {
            info!(project = name, session_id = &**sid, "Stored session ID");
            state.set_session_id(name.to_string(), sid.clone());
        }

        if full_text.is_empty() {
            bail!("Claude returned an empty response");
        }

        Ok(full_text)
    }

    fn build_command(
        text: &str,
        project: Option<(&ProjectConfig, &str)>,
        state: &AppState,
        claude_config: &ClaudeConfig,
    ) -> std::process::Command {
        let mut cmd = std::process::Command::new("claude");
        cmd.arg("-p").arg(text);
        cmd.arg("--output-format").arg("stream-json");

        match project {
            None => {
                cmd.arg("--permission-mode")
                    .arg(&claude_config.lobby_permission_mode);
            }
            Some((config, project_name)) => {
                cmd.current_dir(&config.path);
                let tools = config.allowed_tools.join(",");
                cmd.arg("--allowedTools").arg(&tools);
                if let Some(session_id) = state.session_id(project_name) {
                    cmd.arg("--resume").arg(session_id);
                }
            }
        }

        cmd
    }

    fn spawn(mut cmd: std::process::Command) -> Result<std::process::Child> {
        info!(?cmd, "Spawning claude process (streaming)");
        cmd.stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .context("Failed to spawn claude CLI - is it installed and on PATH?")
    }

    fn read_stream(
        child: &mut std::process::Child,
        on_sentence: &mut dyn FnMut(&str),
        expected: u64,
    ) -> Result<(String, Option<String>)> {
        let stdout = child.stdout.take().context("No stdout pipe")?;
        let reader = std::io::BufReader::new(stdout);

        let mut batcher = crate::tts::SentenceBatcher::new();
        let mut full_text = String::new();
        let mut session_id: Option<String> = None;

        for line_result in reader.lines() {
            if crate::is_interrupted(expected) {
                info!("Claude streaming interrupted");
                drop(child.kill());
                drop(child.wait());
                bail!("Interrupted");
            }

            let line = match line_result {
                Ok(l) => l,
                Err(e) => {
                    warn!("Error reading claude stdout: {e}");
                    break;
                }
            };

            let line = line.trim();
            if line.is_empty() {
                continue;
            }

            let event: StreamEvent = match serde_json::from_str(line) {
                Ok(e) => e,
                Err(err) => {
                    debug!(line, %err, "Skipping unparseable stream event");
                    continue;
                }
            };

            Self::process_stream_event(
                &event, &mut full_text, &mut session_id, &mut batcher, on_sentence,
            );
        }

        if let Some(rest) = batcher.flush() && !crate::is_interrupted(expected) {
            on_sentence(&rest);
        }

        Ok((full_text, session_id))
    }

    fn finish_child(child: &mut std::process::Child) {
        match child.wait() {
            Ok(status) if !status.success() => {
                let stderr_output = child
                    .stderr
                    .take()
                    .and_then(|mut s| {
                        let mut buf = String::new();
                        std::io::Read::read_to_string(&mut s, &mut buf).ok()?;
                        Some(buf)
                    })
                    .unwrap_or_default();
                if !stderr_output.is_empty() {
                    warn!("claude stderr: {stderr_output}");
                }
            }
            Err(e) => warn!("Failed to wait for claude process: {e}"),
            _ => {}
        }
    }

    /// Process a single stream event during streaming, accumulating text and
    /// sending complete sentences to TTS.
    fn process_stream_event(
        event: &StreamEvent,
        full_text: &mut String,
        session_id: &mut Option<String>,
        batcher: &mut crate::tts::SentenceBatcher,
        on_sentence: &mut dyn FnMut(&str),
    ) {
        if event.event_type == "content_block_delta"
            && let Some(delta) = &event.delta
            && let Some(text) = &delta.text
        {
            full_text.push_str(text);
            for sentence in batcher.add(text) {
                on_sentence(&sentence);
            }
        }

        if event.event_type == "result" {
            if let Some(result_text) = &event.result && !result_text.is_empty() {
                // The result event carries the authoritative final text. TTS has
                // already spoken the delta-accumulated text sentence by sentence,
                // so this overwrite only affects the returned value (used for logging).
                *full_text = result_text.clone();
            }
            if event.session_id.is_some() {
                *session_id = event.session_id.clone();
            }
        }
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_stream_event_accumulates_text() {
        let mut full_text = String::new();
        let mut session_id = None;
        let mut batcher = crate::tts::SentenceBatcher::new();
        let mut sentences = Vec::new();

        let event1 = StreamEvent {
            event_type: "content_block_delta".to_string(),
            message: None,
            delta: Some(Delta {
                delta_type: Some("text_delta".to_string()),
                text: Some("Hello ".to_string()),
            }),
            result: None,
            session_id: None,
        };
        Claude::process_stream_event(&event1, &mut full_text, &mut session_id, &mut batcher, &mut |s| {
            sentences.push(s.to_string());
        });
        assert_eq!(full_text, "Hello ");

        let event2 = StreamEvent {
            event_type: "result".to_string(),
            message: None,
            delta: None,
            result: Some("Hello world!".to_string()),
            session_id: Some("sess-abc-123".to_string()),
        };
        Claude::process_stream_event(&event2, &mut full_text, &mut session_id, &mut batcher, &mut |s| {
            sentences.push(s.to_string());
        });
        assert_eq!(full_text, "Hello world!");
        assert_eq!(session_id, Some("sess-abc-123".to_string()));
    }

    #[test]
    fn process_stream_event_skips_empty_result() {
        let mut full_text = "accumulated".to_string();
        let mut session_id = None;
        let mut batcher = crate::tts::SentenceBatcher::new();

        let event = StreamEvent {
            event_type: "result".to_string(),
            message: None,
            delta: None,
            result: Some(String::new()),
            session_id: Some("s1".to_string()),
        };
        Claude::process_stream_event(&event, &mut full_text, &mut session_id, &mut batcher, &mut |_| {});
        // Empty result should not overwrite
        assert_eq!(full_text, "accumulated");
        assert_eq!(session_id, Some("s1".to_string()));
    }
}
