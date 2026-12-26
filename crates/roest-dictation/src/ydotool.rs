use anyhow::Context;
use std::fmt;
use std::fs::File;
use std::io::{self, Seek, Write};
use std::os::fd::{FromRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

/// Time ydotool gets whatever the length of the text.
const BASE_LIMIT: Duration = Duration::from_secs(10);

/// Budget per byte, twice the default key timing in ydotool 1.0.4.
/// Multibyte characters get extra time.
/// A slower version can exceed this estimate and leave partial output.
/// There is no ceiling: a fixed one would cut a long text short while it is
/// being typed, and the longest recording already bounds the length.
const LIMIT_PER_BYTE: Duration = Duration::from_millis(80);

/// How often to check whether ydotool is done.
const POLL_INTERVAL: Duration = Duration::from_millis(10);

/// How long a text waits for the ydotool killed before it to go away. That
/// normally takes milliseconds, and the text would otherwise be lost to them.
const REAP_LIMIT: Duration = Duration::from_secs(1);

#[derive(Debug)]
pub enum TypeError {
    /// The user took the text back before a child started for it.
    Withdrawn,
    /// No child could be started for this text.
    NotTyped(anyhow::Error),
    Wait(io::Error),
    TimedOut(Duration),
    Failed(ExitStatus),
    CheckInput(io::Error),
    Partial {
        read: u64,
        total: usize,
    },
}

impl fmt::Display for TypeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Withdrawn => f.write_str("Interrupted before typing"),
            Self::NotTyped(error) => write!(f, "{error:#}"),
            Self::Wait(error) => write!(f, "Failed to wait for ydotool: {error}"),
            Self::TimedOut(limit) => write!(
                f,
                "ydotool was not done after {:.0}s, giving up. ydotoold may hang, try restarting it",
                limit.as_secs_f32()
            ),
            // What it printed is gone, but the same fault shows without any dictation in it.
            Self::Failed(status) => write!(
                f,
                "ydotool failed ({status}). To see why, run: printf hello | ydotool type --file -"
            ),
            Self::CheckInput(error) => write!(f, "Failed to check ydotool stdin: {error}"),
            Self::Partial { read, total } => write!(f, "ydotool read only {read} of {total} bytes"),
        }
    }
}

impl TypeError {
    /// Whether keystrokes can have been sent, so that part of the text may be there.
    pub fn may_have_typed(&self) -> bool {
        match self {
            Self::Withdrawn | Self::NotTyped(_) => false,
            Self::Wait(_)
            | Self::TimedOut(_)
            | Self::Failed(_)
            | Self::CheckInput(_)
            | Self::Partial { .. } => true,
        }
    }
}

/// What to look at while a text is prepared and typed.
pub trait Watch {
    /// Whether the user has taken back every text that is not started. Once true
    /// it stays true.
    fn withdrawn(&mut self) -> bool;

    /// Called before the last look at [`Self::withdrawn`], and now and then while
    /// a text is typed. What takes time, such as a log line, belongs here.
    fn notice(&mut self) {}
}

impl<F: FnMut() -> bool> Watch for F {
    fn withdrawn(&mut self) -> bool {
        self()
    }
}

#[derive(Default)]
pub struct Typist {
    /// Waits for a killed ydotool. Only tests read how it ended.
    reaper: Option<std::thread::JoinHandle<Option<ExitStatus>>>,
    /// Stays set: no thread could be started to wait for a killed ydotool, which takes a
    /// machine out of resources. Restarting rost clears it.
    reaper_failed: bool,
}

impl Typist {
    /// Type the given text into whatever window currently has focus,
    /// by invoking `ydotool type --file -` with the text as its stdin.
    ///
    /// `ydotoold` must be running and the user must have permission to
    /// access `/dev/uinput` (typically via the `input` group).
    ///
    /// ydotool hangs if `ydotoold` stops reading from its socket, so it is killed
    /// if it takes far longer than the text should. The text must not be typed
    /// again if the child may already have sent keystrokes.
    ///
    /// A withdrawal prevents a start, but lets a child that has started finish
    /// within that same limit. Killing it would leave half a text in the user's
    /// window, and perhaps a key held down.
    pub fn type_text(
        &mut self,
        dictation_id: u64,
        text: &str,
        watch: &mut dyn Watch,
    ) -> Result<(), TypeError> {
        if text.is_empty() {
            return Ok(());
        }

        debug!(dictation_id, bytes = text.len(), "Typing via ydotool");
        let mut command = Command::new("ydotool");
        command.args(["type", "--file", "-"]);
        self.run(
            dictation_id,
            command,
            text,
            time_limit(text),
            watch,
            Instant::now,
        )?;
        info!(
            dictation_id,
            bytes = text.len(),
            "ydotool exited successfully with stdin consumed"
        );
        Ok(())
    }

    /// Discard both streams, because even diagnostics can echo the input, and no
    /// part of them can be told to be free of it.
    fn run(
        &mut self,
        dictation_id: u64,
        mut command: Command,
        input: &str,
        limit: Duration,
        watch: &mut dyn Watch,
        mut now: impl FnMut() -> Instant,
    ) -> Result<(), TypeError> {
        if self.reaper_failed {
            return Err(TypeError::NotTyped(anyhow::anyhow!(
                "Typing disabled until rost restarts because the wait thread failed to start"
            )));
        }
        if !self.reaped_within(REAP_LIMIT) {
            return Err(TypeError::NotTyped(anyhow::anyhow!(
                "Previous ydotool process could not be reaped yet"
            )));
        }
        let mut stdin = memory_file(input)
            .context("Failed to prepare the text for ydotool")
            .map_err(TypeError::NotTyped)?;
        command
            // Ctrl+C in a terminal signals its whole foreground group. In a group
            // of its own the child is spared, and all of it can be killed at once.
            .process_group(0)
            .stdin(
                stdin
                    .try_clone()
                    .context("Failed to share the text")
                    .map_err(TypeError::NotTyped)?,
            )
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        watch.notice();
        // This check orders dispatch against a withdrawal. Once it passes, even a
        // pending spawn counts as dispatched and must never be retried. Nothing
        // that takes time belongs between the two.
        if watch.withdrawn() {
            return Err(TypeError::Withdrawn);
        }
        let mut child = command
            .spawn()
            .context("Failed to spawn ydotool (check installation and PATH)")
            .map_err(TypeError::NotTyped)?;

        let deadline = now() + limit;
        let mut told = false;
        let status = loop {
            watch.notice();
            let withdrawn = !told && watch.withdrawn();
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) => {}
                Err(e) => {
                    self.abandon(dictation_id, child);
                    return Err(TypeError::Wait(e));
                }
            }
            if withdrawn {
                told = true;
                info!(
                    dictation_id,
                    limit_seconds = limit.as_secs_f64(),
                    "Finishing the text within the original typing limit. A second Ctrl+C or SIGTERM exits immediately"
                );
            }
            if now() >= deadline {
                self.abandon(dictation_id, child);
                return Err(TypeError::TimedOut(limit));
            }
            std::thread::sleep(POLL_INTERVAL);
        };

        if !status.success() {
            return Err(TypeError::Failed(status));
        }
        // The child shares our position in the file.
        let read = stdin.stream_position().map_err(TypeError::CheckInput)?;
        if read < input.len() as u64 {
            return Err(TypeError::Partial {
                read,
                total: input.len(),
            });
        }
        Ok(())
    }

    /// Whether the last killed child is gone, waiting at most `limit` for it.
    fn reaped_within(&self, limit: Duration) -> bool {
        let Some(reaper) = &self.reaper else {
            return true;
        };
        let deadline = Instant::now() + limit;
        while !reaper.is_finished() {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(POLL_INTERVAL);
        }
        true
    }

    /// Kill a child and leave the waiting for it to a thread, since even a killed
    /// process can take its time to go away.
    fn abandon(&mut self, dictation_id: u64, mut child: Child) {
        // The unreaped leader holds its PID, also the group ID set at spawn.
        let group = libc::pid_t::try_from(child.id()).expect("Linux PID fits pid_t");
        // SAFETY: the negative PID names the private process group.
        if unsafe { libc::kill(-group, libc::SIGKILL) } != 0 {
            warn!(
                dictation_id,
                "Failed to kill ydotool group: {}",
                io::Error::last_os_error()
            );
            if let Err(e) = child.kill() {
                warn!(
                    dictation_id,
                    "Failed to kill ydotool, so it may still type: {e}"
                );
            }
        }
        let reaper = std::thread::Builder::new()
            .name("ydotool-reaper".into())
            .spawn(move || match child.wait() {
                Ok(status) => Some(status),
                Err(e) => {
                    warn!(dictation_id, "Failed to wait for the killed ydotool: {e}");
                    None
                }
            });
        match reaper {
            Ok(thread) => self.reaper = Some(thread),
            Err(e) => {
                self.reaper_failed = true;
                warn!(
                    dictation_id,
                    "Failed to start a thread to wait for ydotool: {e}"
                );
            }
        }
    }
}

fn time_limit(text: &str) -> Duration {
    let per_byte = LIMIT_PER_BYTE.as_secs_f64() * text.len() as f64;
    BASE_LIMIT + Duration::from_secs_f64(per_byte)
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

#[cfg(test)]
mod tests {
    use super::*;

    const LONG: Duration = Duration::from_secs(60);

    fn run(command: Command, input: &str, limit: Duration) -> Result<(), TypeError> {
        Typist::default().run(1, command, input, limit, &mut || false, Instant::now)
    }

    fn shell(script: &str) -> Command {
        let mut command = Command::new("sh");
        command.args(["-c", script]);
        command
    }

    #[test]
    fn a_withdrawal_during_the_last_notice_prevents_spawn() {
        #[derive(Default)]
        struct Late(bool);

        impl Watch for Late {
            fn withdrawn(&mut self) -> bool {
                self.0
            }

            fn notice(&mut self) {
                self.0 = true;
            }
        }

        let error = Typist::default()
            .run(
                1,
                shell("exit 2"),
                "hei",
                LONG,
                &mut Late::default(),
                Instant::now,
            )
            .expect_err("dispatch cancelled");
        assert!(matches!(error, TypeError::Withdrawn));
        assert!(!error.may_have_typed());
    }

    #[test]
    fn echoing_child_has_both_streams_redirected_to_null() {
        let script = "test /proc/self/fd/1 -ef /dev/null || exit 1
                      test /proc/self/fd/2 -ef /dev/null || exit 2
                      tee /dev/stderr";
        run(shell(script), "hei", LONG).expect("both streams discarded");
    }

    #[test]
    fn no_command_starts_while_the_previous_child_is_being_reaped() {
        let (release, wait) = std::sync::mpsc::channel();
        let mut typist = Typist {
            reaper: Some(std::thread::spawn(move || {
                wait.recv_timeout(LONG).expect("release reaper");
                None
            })),
            reaper_failed: false,
        };
        assert!(typist.type_text(1, "", &mut || false).is_ok());
        let error = typist
            .run(
                1,
                shell("cat >/dev/null"),
                "hei",
                LONG,
                &mut || false,
                Instant::now,
            )
            .expect_err("the previous child is still being reaped");
        assert!(matches!(error, TypeError::NotTyped(_)));
        release.send(()).expect("reaper is waiting");
        assert!(typist.reaped_within(crate::TEST_TIMEOUT));
        typist
            .reaper
            .take()
            .expect("reaper thread")
            .join()
            .expect("reaper exited");
        typist
            .run(
                1,
                shell("cat >/dev/null"),
                "hei",
                LONG,
                &mut || false,
                Instant::now,
            )
            .expect("typing resumes");
    }

    #[test]
    fn the_text_after_a_killed_child_is_typed() {
        let mut typist = Typist::default();
        let start = Instant::now();
        let mut tick = [start, start + LONG].into_iter();
        let error = typist
            .run(
                1,
                shell("exec sleep 120"),
                "hei",
                LONG,
                &mut || false,
                || tick.next().expect("deadline reached on first poll"),
            )
            .expect_err("should time out");
        assert!(matches!(error, TypeError::TimedOut(_)));
        assert!(typist.reaped_within(crate::TEST_TIMEOUT));
        typist
            .run(
                1,
                shell("cat >/dev/null"),
                "hei",
                LONG,
                &mut || false,
                Instant::now,
            )
            .expect("typing resumes after the kill");
    }

    #[test]
    fn the_command_gets_the_whole_text() {
        // More than a pipe holds.
        let text = "blåbær ".repeat(20_000);
        let script = format!("test $(wc -c) -eq {}", text.len());
        run(shell(&script), &text, LONG).expect("should read everything");
    }

    #[test]
    fn a_withdrawal_lets_a_dispatched_child_finish_within_its_limit() {
        // Not yet at the check before the start, but at every one after it.
        fn after_dispatch(checks: &mut usize) -> bool {
            *checks += 1;
            *checks > 1
        }
        let mut checks = 0;
        // The child leads a group of its own, or Ctrl+C in a terminal would reach it.
        let script = "read -r pid name state parent group rest < /proc/$$/stat
                      test \"$group\" -eq $$ || exit 3
                      cat >/dev/null";
        Typist::default()
            .run(
                1,
                shell(script),
                "hei",
                LONG,
                &mut || after_dispatch(&mut checks),
                Instant::now,
            )
            .expect("typed to the end");
        assert!(checks > 1, "looked again after dispatch");

        let start = Instant::now();
        let mut tick = [start, start + LONG].into_iter();
        let mut typist = Typist::default();
        checks = 0;
        let error = typist
            .run(
                1,
                shell("exec sleep 120"),
                "hei",
                LONG,
                &mut || after_dispatch(&mut checks),
                || tick.next().expect("deadline reached on first poll"),
            )
            .expect_err("a hung child is still bounded");
        assert!(matches!(error, TypeError::TimedOut(_)));
        assert!(typist.reaped_within(crate::TEST_TIMEOUT));
        typist.reaper.take().expect("reaper").join().expect("wait");
    }

    #[test]
    fn a_hanging_command_is_stopped() {
        use std::os::unix::process::ExitStatusExt;

        #[derive(Default)]
        struct Notices(usize);

        impl Watch for Notices {
            fn withdrawn(&mut self) -> bool {
                false
            }

            fn notice(&mut self) {
                self.0 += 1;
            }
        }

        let mut typist = Typist::default();
        let mut notices = Notices::default();
        let limit = LONG;
        let error = typist
            .run(1, shell("exec sleep 120"), "hei", limit, &mut notices, {
                let start = Instant::now();
                let mut tick = [start, start + limit].into_iter();
                move || tick.next().expect("deadline reached on first poll")
            })
            .expect_err("should time out");
        assert!(matches!(error, TypeError::TimedOut(actual) if actual == limit));
        // Once before the start and once at the only poll. A crash while the last
        // text is typed can be told of only at the polls.
        assert_eq!(notices.0, 2);
        assert!(typist.reaped_within(crate::TEST_TIMEOUT));
        let status = typist
            .reaper
            .take()
            .expect("reaper thread")
            .join()
            .expect("reaper exited")
            .expect("child was reaped");
        assert_eq!(status.signal(), Some(libc::SIGKILL));
    }

    #[test]
    fn failing_or_leaving_text_unread_is_an_error() {
        let error = run(shell("cat >/dev/null; exit 2"), "hei", LONG).expect_err("should fail");
        assert!(
            matches!(error, TypeError::Failed(status) if status.code() == Some(2)),
            "{error}"
        );
        let error = run(shell("exit 0"), "hei", LONG).expect_err("should be unread");
        assert!(
            matches!(error, TypeError::Partial { read: 0, total: 3 }),
            "{error}"
        );
    }

    #[test]
    fn the_limit_leaves_room_for_long_texts() {
        let text = "a".repeat(5000);
        assert_eq!(time_limit(&text), Duration::from_secs(410));
        let typing = Duration::from_millis(40) * 5000;
        assert!(time_limit(&text) > typing * 2);
    }
}
