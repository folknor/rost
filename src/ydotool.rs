use anyhow::{Context, Result};
use std::io::Write;
use std::process::{Command, Stdio};
use tracing::{debug, info};

/// Type the given text into whatever window currently has focus,
/// by invoking `ydotool type --file -` and writing the text to its stdin.
///
/// `ydotoold` must be running and the user must have permission to
/// access `/dev/uinput` (typically via the `input` group).
pub fn type_text(text: &str) -> Result<()> {
    if text.is_empty() {
        return Ok(());
    }

    debug!(chars = text.len(), "Typing via ydotool");

    let mut child = Command::new("ydotool")
        .arg("type")
        .arg("--file")
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .context("Failed to spawn ydotool (is it installed and is ydotoold running?)")?;

    if let Some(stdin) = child.stdin.as_mut() {
        stdin
            .write_all(text.as_bytes())
            .context("Failed to write text to ydotool stdin")?;
    }

    let output = child
        .wait_with_output()
        .context("Failed to wait for ydotool")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("ydotool failed: {stderr}");
    }

    info!(chars = text.len(), "Typed transcription");
    Ok(())
}
