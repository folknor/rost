use anyhow::{Context, Result, bail};
use serde::Deserialize;
use tokio::process::Command;
use tracing::{debug, info, warn};

use crate::config::{ClaudeConfig, ProjectConfig};
use crate::state::AppState;

/// Streaming JSON event types from `claude -p --output-format stream-json`.
/// Each line of stdout is one of these JSON objects.
#[derive(Debug, Deserialize)]
struct StreamEvent {
    #[serde(rename = "type")]
    event_type: String,
    /// Present on "message" events
    message: Option<MessageEvent>,
    /// Present on "content_block_delta" events
    delta: Option<Delta>,
    /// Present on "result" events (final)
    result: Option<String>,
    /// Session ID — present on the final "result" event
    session_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct MessageEvent {
    id: Option<String>,
    role: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Delta {
    #[serde(rename = "type")]
    delta_type: Option<String>,
    text: Option<String>,
}

/// Shells out to `claude -p` for each request. No persistent state.
pub struct Claude;

impl Claude {
    pub fn new() -> Self {
        Claude
    }

    /// Send text to Claude CLI, return the full response text.
    ///
    /// - In lobby mode (`project` is `None`): uses `--permission-mode plan` (no tools).
    /// - In project mode: uses `--resume`, `--allowedTools`, and sets cwd.
    ///
    /// Updates `state` with the session_id returned by Claude.
    pub async fn send(
        &self,
        text: &str,
        project: Option<(&ProjectConfig, &str)>, // (config, project_name)
        state: &mut AppState,
        claude_config: &ClaudeConfig,
    ) -> Result<String> {
        let mut cmd = Command::new("claude");
        cmd.arg("-p").arg(text);
        cmd.arg("--output-format").arg("stream-json");

        match project {
            None => {
                // Lobby mode: read-only, no tools
                cmd.arg("--permission-mode")
                    .arg(&claude_config.lobby_permission_mode);
            }
            Some((config, project_name)) => {
                // Project mode: set cwd, allowed tools, and optionally resume
                cmd.current_dir(&config.path);

                let tools = config.allowed_tools.join(",");
                cmd.arg("--allowedTools").arg(&tools);

                if let Some(session_id) = state.session_id(project_name) {
                    cmd.arg("--resume").arg(session_id);
                }
            }
        }

        info!(?cmd, "Spawning claude process");

        let child = cmd
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .context("Failed to spawn claude CLI — is it installed and on PATH?")?;

        // Wait for completion with timeout
        let timeout = std::time::Duration::from_secs(claude_config.timeout_seconds);
        let output = match tokio::time::timeout(timeout, child.wait_with_output()).await {
            Ok(result) => result.context("claude process failed")?,
            Err(_) => {
                bail!(
                    "Claude timed out after {} seconds",
                    claude_config.timeout_seconds
                );
            }
        };

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!("claude exited with {}: {}", output.status, stderr);
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        self.parse_stream_response(&stdout, project.map(|(_, name)| name), state)
    }

    /// Parse line-by-line stream-json output from Claude.
    ///
    /// Extracts text content from assistant messages and the session_id
    /// from the final result event.
    fn parse_stream_response(
        &self,
        stdout: &str,
        project_name: Option<&str>,
        state: &mut AppState,
    ) -> Result<String> {
        let mut response_text = String::new();
        let mut session_id: Option<String> = None;

        for line in stdout.lines() {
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

            // Collect text from content_block_delta events
            if event.event_type == "content_block_delta" {
                if let Some(delta) = &event.delta {
                    if let Some(text) = &delta.text {
                        response_text.push_str(text);
                    }
                }
            }

            // The final "result" event carries the full text and session_id
            if event.event_type == "result" {
                if let Some(result_text) = &event.result {
                    // Prefer the result field if present (it's the complete text)
                    if !result_text.is_empty() {
                        response_text = result_text.clone();
                    }
                }
                if event.session_id.is_some() {
                    session_id = event.session_id.clone();
                }
            }
        }

        // Store session_id for future --resume calls
        if let (Some(name), Some(sid)) = (project_name, &session_id) {
            info!(project = name, session_id = &**sid, "Stored session ID");
            state.set_session_id(name.to_string(), sid.clone());
        }

        if response_text.is_empty() {
            warn!("Claude returned no text content");
            bail!("Claude returned an empty response");
        }

        Ok(response_text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_content_block_delta() {
        let claude = Claude::new();
        let mut state = AppState::default();

        let stdout = r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"Hello "}}
{"type":"content_block_delta","delta":{"type":"text_delta","text":"world!"}}
{"type":"result","result":"","session_id":"sess-abc-123"}"#;

        let result = claude
            .parse_stream_response(stdout, Some("test"), &mut state)
            .unwrap();
        assert_eq!(result, "Hello world!");
        assert_eq!(state.session_id("test"), Some("sess-abc-123"));
    }

    #[test]
    fn parse_result_with_full_text() {
        let claude = Claude::new();
        let mut state = AppState::default();

        let stdout = r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"partial"}}
{"type":"result","result":"Full response text","session_id":"sess-xyz"}"#;

        let result = claude
            .parse_stream_response(stdout, Some("proj"), &mut state)
            .unwrap();
        // result field takes precedence when non-empty
        assert_eq!(result, "Full response text");
    }

    #[test]
    fn parse_empty_response_is_error() {
        let claude = Claude::new();
        let mut state = AppState::default();

        let stdout = r#"{"type":"result","result":"","session_id":"sess-1"}"#;

        let result = claude.parse_stream_response(stdout, None, &mut state);
        assert!(result.is_err());
    }

    #[test]
    fn parse_lobby_mode_no_session_stored() {
        let claude = Claude::new();
        let mut state = AppState::default();

        let stdout =
            r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"Hi there"}}"#;

        // project_name is None (lobby mode) — session_id should not be stored
        let result = claude
            .parse_stream_response(stdout, None, &mut state)
            .unwrap();
        assert_eq!(result, "Hi there");
        assert!(state.sessions.is_empty());
    }

    #[test]
    fn skips_malformed_lines() {
        let claude = Claude::new();
        let mut state = AppState::default();

        let stdout = r#"not json at all
{"type":"content_block_delta","delta":{"type":"text_delta","text":"ok"}}
also garbage
{"type":"result","result":"","session_id":"s1"}"#;

        let result = claude
            .parse_stream_response(stdout, Some("p"), &mut state)
            .unwrap();
        assert_eq!(result, "ok");
    }
}
