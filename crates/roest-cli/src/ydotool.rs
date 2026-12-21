use anyhow::{Context, Result};
use std::fs::File;
use std::io::{Seek, Write};
use std::os::fd::{FromRawFd, OwnedFd};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

/// Time ydotool gets whatever the length of the text.
const BASE_LIMIT: Duration = Duration::from_secs(10);

/// Budget per byte based on the default key timing in ydotool 1.0.4.
/// A slower version can exceed this estimate and leave partial output.
const LIMIT_PER_BYTE: Duration = Duration::from_millis(80);

/// How often to check whether ydotool is done.
const POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Type the given text into whatever window currently has focus,
/// by invoking `ydotool type --file -` with the text as its stdin.
///
/// `ydotoold` must be running and the user must have permission to
/// access `/dev/uinput` (typically via the `input` group).
///
/// ydotool hangs if `ydotoold` stops reading from its socket, so it is killed
/// if it takes far longer than the text should. The text must not be typed
/// again after an error, since part of it may already have arrived.
pub fn type_text(text: &str, reaper: &mut Reaper) -> Result<()> {
    if text.is_empty() {
        return Ok(());
    }

    debug!(bytes = text.len(), "Typing via ydotool");
    let mut command = Command::new("ydotool");
    command.args(["type", "--file", "-"]);
    run(command, text, time_limit(text), reaper)?;
    info!(bytes = text.len(), "Typed transcription");
    Ok(())
}

fn time_limit(text: &str) -> Duration {
    let per_byte = LIMIT_PER_BYTE.as_secs_f64() * text.len() as f64;
    BASE_LIMIT + Duration::from_secs_f64(per_byte)
}

/// Run a command with `input` as its stdin, for at most `limit`. What it prints
/// goes where røst's own log goes: ydotool explains some errors on stdout.
fn run(mut command: Command, input: &str, limit: Duration, reaper: &mut Reaper) -> Result<()> {
    if reaper.failed
        || reaper
            .thread
            .as_ref()
            .is_some_and(|thread| !thread.is_finished())
    {
        anyhow::bail!("Previous ydotool process could not be reaped yet");
    }
    let mut stdin = memory_file(input).context("Failed to prepare the text for ydotool")?;
    let mut child = command
        .stdin(stdin.try_clone().context("Failed to share the text")?)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .context("Failed to spawn ydotool (is it installed and is ydotoold running?)")?;

    let deadline = Instant::now() + limit;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(e) => {
                abandon(child, reaper);
                return Err(e).context("Failed to wait for ydotool");
            }
        }
        if Instant::now() >= deadline {
            abandon(child, reaper);
            anyhow::bail!(
                "ydotool was not done after {:.0}s, giving up. ydotoold may hang, try restarting it",
                limit.as_secs_f32()
            );
        }
        std::thread::sleep(POLL_INTERVAL);
    };

    if !status.success() {
        anyhow::bail!("ydotool failed ({status})");
    }
    // The child shares our position in the file.
    let read = stdin.stream_position().context("Failed to check stdin")?;
    if read < input.len() as u64 {
        anyhow::bail!("ydotool read only {read} of {} bytes", input.len());
    }
    Ok(())
}

/// A file in memory, positioned at its start. Unlike with a pipe, a child that
/// reads slowly or not at all cannot block whoever provides the text.
fn memory_file(content: &str) -> std::io::Result<File> {
    // SAFETY: the name is a valid C string, and the result is checked.
    let fd = unsafe { libc::memfd_create(c"rost-text".as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: the descriptor was just created and has no other owner.
    let mut file = File::from(unsafe { OwnedFd::from_raw_fd(fd) });
    file.write_all(content.as_bytes())?;
    file.rewind()?;
    Ok(file)
}

#[derive(Default)]
pub struct Reaper {
    thread: Option<std::thread::JoinHandle<()>>,
    failed: bool,
}

/// Kill a child and leave the waiting for it to a thread, since even a killed
/// process can take its time to go away.
fn abandon(mut child: Child, state: &mut Reaper) {
    if let Err(e) = child.kill() {
        warn!("Failed to kill ydotool, so it may still type: {e}");
    }
    let reaper = std::thread::Builder::new()
        .name("ydotool-reaper".into())
        .spawn(move || {
            if let Err(e) = child.wait() {
                warn!("Failed to wait for the killed ydotool: {e}");
            }
        });
    match reaper {
        Ok(thread) => state.thread = Some(thread),
        Err(e) => {
            state.failed = true;
            warn!("Failed to start a thread to wait for ydotool: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LONG: Duration = Duration::from_secs(60);

    fn run(command: Command, input: &str, limit: Duration) -> Result<()> {
        super::run(command, input, limit, &mut Reaper::default())
    }

    fn shell(script: &str) -> Command {
        let mut command = Command::new("sh");
        command.args(["-c", script]);
        command
    }

    #[test]
    fn no_command_starts_while_the_previous_child_is_being_reaped() {
        let (release, wait) = std::sync::mpsc::channel();
        let mut reaper = Reaper {
            thread: Some(std::thread::spawn(move || {
                wait.recv().expect("release reaper");
            })),
            failed: false,
        };
        assert!(type_text("", &mut reaper).is_ok());
        let error = super::run(shell("cat >/dev/null"), "hei", LONG, &mut reaper)
            .expect_err("the previous child is still being reaped");
        assert!(error.to_string().contains("could not be reaped"));
        release.send(()).expect("reaper is waiting");
        reaper
            .thread
            .take()
            .expect("reaper thread")
            .join()
            .expect("reaper exited");
        super::run(shell("cat >/dev/null"), "hei", LONG, &mut reaper).expect("typing resumes");
    }

    #[test]
    fn the_command_gets_the_whole_text() {
        // More than a pipe holds.
        let text = "blåbær ".repeat(20_000);
        let script = format!("test $(wc -c) -eq {}", text.len());
        run(shell(&script), &text, LONG).expect("should read everything");
    }

    #[test]
    fn a_hanging_command_is_stopped() {
        // Unit tests do not get CARGO_TARGET_TMPDIR. Use an absolute path
        // under the workspace's target directory so the fixture does not depend
        // on the working directory.
        let scratch = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
        std::fs::create_dir_all(&scratch).expect("should create the scratch directory");
        let dir = tempfile::tempdir_in(scratch).expect("should create a directory");
        let survived = dir.path().join("survived");
        let mut command = shell("sleep 1; touch \"$0\"");
        command.arg(&survived);
        let error = run(command, "hei", Duration::from_millis(50)).expect_err("should time out");
        assert!(error.to_string().contains("not done"), "{error}");
        assert!(!survived.exists());
        std::thread::sleep(Duration::from_secs(2));
        assert!(!survived.exists(), "it should have been killed");
    }

    #[test]
    fn failing_or_leaving_text_unread_is_an_error() {
        let error = run(shell("cat >/dev/null; exit 2"), "hei", LONG).expect_err("should fail");
        assert!(error.to_string().contains("failed"), "{error}");
        let error = run(shell("exit 0"), "hei", LONG).expect_err("should be unread");
        assert!(error.to_string().contains("0 of 3"), "{error}");
    }

    #[test]
    fn the_limit_leaves_room_for_long_texts() {
        let text = "a".repeat(5000);
        let typing = Duration::from_millis(40) * 5000;
        assert!(time_limit(&text) > typing * 2);
    }
}
