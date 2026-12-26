//! The `rost` program. It is a library target only so `src/main.rs` can stay a
//! call to [`run`]; this is not an API, and nothing here is meant for other crates.

#![cfg_attr(not(test), deny(clippy::print_stdout, clippy::print_stderr))]

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::thread::Thread;

mod audio;
mod clock;
mod commands;
mod config;
mod devices;
mod env;
mod listener;
mod live_test;
mod microphone;
mod output;
mod playback;
mod pulse;
mod signals;
mod sink;
mod stt;
mod vad;
mod wakeword;
mod ydotool;

// Observers cannot return errors. Keep the first failure for the command to
// return after joining its workers. In live-test also wake the capture loop.
mod report {
    use anyhow::Context;
    use std::io::{self, Write};
    use std::sync::{Arc, OnceLock};

    static FAILURE: OnceLock<Arc<io::Error>> = OnceLock::new();
    static DISPLAY_STOP: OnceLock<super::Stop> = OnceLock::new();

    pub(super) fn stop_on_failure(stop: &super::Stop) {
        DISPLAY_STOP.get_or_init(|| stop.clone());
    }

    pub(super) fn line(message: std::fmt::Arguments<'_>) {
        write(format_args!("{message}\n"));
    }

    #[cfg(test)]
    thread_local! {
        static CAPTURE: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    }

    #[cfg(test)]
    pub(crate) fn capture(draw: impl FnOnce()) -> String {
        CAPTURE.set(Some(String::new()));
        draw();
        CAPTURE.take().expect("captured stdout")
    }

    pub(super) fn write(message: std::fmt::Arguments<'_>) {
        #[cfg(test)]
        if CAPTURE.with_borrow_mut(|out| {
            use std::fmt::Write;
            out.as_mut()
                .is_some_and(|text| text.write_fmt(message).is_ok())
        }) {
            return;
        }
        if !failed()
            && let Err(error) = send(&mut io::stdout().lock(), message)
        {
            FAILURE.get_or_init(|| Arc::new(error));
            if let Some(stop) = DISPLAY_STOP.get() {
                stop.request();
            }
        }
    }

    fn send(out: &mut impl Write, message: std::fmt::Arguments<'_>) -> io::Result<()> {
        out.write_fmt(message)?;
        out.flush()
    }

    pub(super) fn failed() -> bool {
        FAILURE.get().is_some()
    }

    pub(super) fn check() -> anyhow::Result<()> {
        match FAILURE.get() {
            Some(error) => Err(Arc::clone(error)).context("Failed to write stdout"),
            None => Ok(()),
        }
    }

    #[test]
    fn a_buffered_write_can_fail_at_flush() {
        let full = std::fs::File::options()
            .write(true)
            .open("/dev/full")
            .expect("full");
        let mut out = io::BufWriter::new(full);
        let error = send(&mut out, format_args!("preview")).expect_err("flush");
        assert_eq!(error.raw_os_error(), Some(libc::ENOSPC));
    }

    #[test]
    fn a_closed_pipe_fails_the_write() {
        let (mut writer, reader) = std::os::unix::net::UnixStream::pair().expect("socket pair");
        drop(reader);
        let error = send(&mut writer, format_args!("result\n")).expect_err("closed");
        assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
    }
}

// The server fragment and detector use the same frame duration.
const CHUNK_SAMPLES: usize = roest::vad::FRAME_SAMPLES;

use config::Config;
use roest::audio::SAMPLE_RATE;
use roest::live::{Settings, StopHandle};

/// Diagnostic cadence in 16 kHz audio, carrying fractional frames forward.
#[derive(Default)]
struct DiagWindow {
    samples: usize,
}

impl DiagWindow {
    const SAMPLES: usize = 3 * SAMPLE_RATE;

    fn advance(&mut self, samples: usize) -> bool {
        self.samples += samples;
        if self.samples < Self::SAMPLES {
            return false;
        }
        self.samples %= Self::SAMPLES;
        true
    }
}

/// Dictation for Norwegian: say the wake word, speak, and the text is typed into the focused window
///
/// Without a command, rost listens on the microphone and types until Ctrl+C.
#[derive(Parser)]
#[command(name = "rost", version)]
struct Cli {
    /// Read configuration from this file. Without it, røst reads
    /// $XDG_CONFIG_HOME/rost/config.toml, or $HOME/.config/rost/config.toml if XDG_CONFIG_HOME
    /// is not an absolute path, and only if that file does not exist ./config.toml
    #[arg(long, global = true, value_name = "FILE")]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// List microphones and speakers
    Devices,
    /// Print the text of a WAV file, all of it as one dictation without a wake word
    Transcribe {
        /// A 16 kHz mono WAV file with 16 bits per sample. `ROST_DUMP_WAV=dump.wav rost`
        /// records even cancelled speech. Gaps are unmarked and replay can differ.
        path: PathBuf,
    },
    /// Print how sure the wake word detection is through a WAV file
    ProbeWakeword {
        /// A 16 kHz mono WAV file with 16 bits per sample
        path: PathBuf,
    },
    /// Print where the speech detection finds speech in a WAV file
    ProbeVad {
        /// A 16 kHz mono WAV file with 16 bits per sample
        path: PathBuf,
    },
    /// Run a WAV file through everything but the microphone and the typing, and print
    /// each dictation in it
    ProbeDictation {
        /// A 16 kHz mono WAV file with 16 bits per sample
        path: PathBuf,
        /// Print the text of each piece and what would be typed, not only the counts
        #[arg(long)]
        show_text: bool,
    },
    /// Listen on the microphone and show each dictation live instead of typing it
    LiveTest {
        /// Hide the log below warnings, so only the dictations show. RUST_LOG still wins
        #[arg(short, long)]
        quiet: bool,
    },
}

fn init_tracing(default: &str, microphone: bool) -> Result<Option<sink::Sink<Vec<u8>>>> {
    use std::io::Write;
    use tracing_subscriber::EnvFilter;
    let filter = match env::var("RUST_LOG") {
        Some(value) => match value.to_str() {
            Some(value) => EnvFilter::try_new(value).or_else(|e| -> std::io::Result<_> {
                writeln!(std::io::stderr(), "Invalid RUST_LOG: {e}")?;
                Ok(EnvFilter::new(default))
            })?,
            None => {
                writeln!(std::io::stderr(), "Invalid RUST_LOG: expected UTF-8")?;
                EnvFilter::new(default)
            }
        },
        None => EnvFilter::new(default),
    };
    let subscriber = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .log_internal_errors(false);
    if microphone {
        let log = sink::log().context("Failed to start the log thread")?;
        subscriber.with_writer(log.writer()).init();
        Ok(Some(log))
    } else {
        subscriber.with_writer(std::io::stderr).init();
        Ok(None)
    }
}

/// Exit status for the binary. Clap uses 0 for help and version, 2 for
/// usage errors. A completed shutdown succeeds. A forced stop ends by the
/// signal itself, as `signals.rs` says, even if stderr is blocked.
pub fn run() -> std::process::ExitCode {
    finish(Cli::try_parse())
}

fn finish(parsed: std::result::Result<Cli, clap::Error>) -> std::process::ExitCode {
    use std::io::Write;
    use std::process::ExitCode;

    let cli = match parsed {
        Ok(cli) => cli,
        Err(error) => {
            let status = if error.use_stderr() { 2 } else { 0 };
            return match error.print() {
                Ok(()) => ExitCode::from(status),
                Err(_) => ExitCode::FAILURE,
            };
        }
    };
    let result = execute(&cli);
    match report::check().and(result) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            // Already failing. There is no further diagnostic sink.
            drop(writeln!(std::io::stderr(), "Error: {error:#}"));
            ExitCode::FAILURE
        }
    }
}

fn execute(cli: &Cli) -> Result<()> {
    // Made before the driver, since the signal thread needs it already.
    let driver = Settings::default();
    let stop = Stop::new(driver.stop_handle());
    signals::install(&stop)?;
    let quiet = matches!(cli.command, Some(Command::LiveTest { quiet: true }));
    let microphone = matches!(cli.command, None | Some(Command::LiveTest { .. }));
    let _log = init_tracing(if quiet { "warn" } else { "info" }, microphone)?;

    let load = || -> Result<Config> {
        let config = Config::load(cli.config.as_deref())?;
        // Name a missing section before any model or recording is read.
        config.validate_for(cli.command.as_ref())?;
        Ok(config)
    };
    match &cli.command {
        Some(Command::Transcribe { path }) => commands::transcribe::run_transcribe(path, &load()?),
        Some(Command::ProbeWakeword { path }) => {
            commands::probe::run_probe_wakeword(path, load()?.words()?)
        }
        Some(Command::ProbeVad { path }) => commands::probe::run_probe_vad(path, load()?.vad()?),
        Some(Command::ProbeDictation { path, show_text }) => {
            commands::probe::run_probe_dictation(path, *show_text, &load()?)
        }
        Some(Command::LiveTest { .. }) => live_test::run(&load()?, driver, &stop),
        Some(Command::Devices) => {
            for device in devices::list_devices()? {
                report::line(format_args!("{device}"));
                report::check()?;
            }
            Ok(())
        }
        None => commands::run(&load()?, driver, &stop),
    }
}

/// Open the microphone last. Model loading and warm-up can take seconds.
/// Drop the driver even on open failure so readers can join.
/// The listener says when the wake word can be heard, not this.
fn capture(
    input: config::DeviceChoice,
    mut dictation: microphone::Driver,
    stop: &Stop,
    dump: Option<PathBuf>,
) -> Result<()> {
    if stop.requested() {
        return Ok(());
    }
    let mut stream =
        audio::AudioStream::start(input, stop).context("Failed to start audio capture")?;
    signals::listening();
    if !stop.requested()
        && let Some(path) = dump
    {
        stream.enable_dump(&path);
    }
    microphone::listen(&mut stream, &mut dictation, stop);
    stream.stop();
    Ok(())
}

/// Asks the driver and the main loop to stop, waking the loop if it is parked. A
/// worker thread keeps one while it runs, so that a panic there also stops røst
/// from listening to dictations that nobody would show or type.
///
/// There is no other state for this than the driver's own. So a panic of the
/// driver is seen at once wherever røst looks for a stop, also before the last
/// updates are read, but does not wake the main loop by itself.
///
/// It says nothing of the finished texts that wait to be typed. Only the user
/// takes those back, see [`signals::interrupted`].
#[derive(Clone)]
struct Stop {
    driver: StopHandle,
    main: Thread,
    microphone: std::sync::Arc<pulse::Interrupt>,
}

impl Stop {
    /// Call it on the thread that runs the main loop.
    fn new(driver: StopHandle) -> Self {
        Self {
            driver,
            main: std::thread::current(),
            microphone: Default::default(),
        }
    }

    /// For a test that has no driver.
    #[cfg(test)]
    fn without_driver() -> Self {
        Self::new(Settings::default().stop_handle())
    }

    fn request(&self) {
        self.driver.stop();
        self.microphone.stop();
        self.main.unpark();
    }

    fn requested(&self) -> bool {
        self.driver.stopped()
    }
}

impl Drop for Stop {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.request();
        }
    }
}

/// A new folder for one test. Close it at the end, so that a failed cleanup is seen.
///
/// `fixtures.rs` in `roest` has the same rule for that crate, which has no `tempfile`.
#[cfg(test)]
fn test_folder() -> std::io::Result<tempfile::TempDir> {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let base = if let Some(path) = env::var("ROST_TEST_DIR") {
        PathBuf::from(path)
    } else if manifest.join("../../brokkr.toml").try_exists()? {
        manifest.join("../../target-tests")
    } else {
        // An unpacked crate has no workspace. Use the platform scratch directory.
        return tempfile::tempdir();
    };
    std::fs::create_dir_all(&base)?;
    tempfile::tempdir_in(base)
}

// An outer guard for test workers, independent of the deadlines under test.
#[cfg(test)]
const TEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);

#[cfg(test)]
fn wait_until(mut ready: impl FnMut() -> bool) {
    let deadline = std::time::Instant::now() + TEST_TIMEOUT;
    while !ready() {
        assert!(std::time::Instant::now() < deadline, "test worker stalled");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_microphone_commands_check_models_before_opening_a_device() -> Result<()> {
        let folder = crate::test_folder()?;
        let path = folder.path().join("config.toml");
        std::fs::write(
            &path,
            "[audio]
             input_device = 'nonexistent test microphone'
             [words]
             models_dir = 'missing'
             [words.wake]
             model = 'wake'
             [vad]
             [stt]
             model_path = 'missing.bin'",
        )?;
        let config = Config::load(Some(&path))?;
        let stop = Stop::without_driver();
        for result in [
            commands::run(&config, Settings::default(), &stop),
            live_test::run(&config, Settings::default(), &stop),
        ] {
            let error = result.expect_err("no models");
            assert!(
                error
                    .to_string()
                    .contains("Failed to initialize word detection"),
                "{error:#}"
            );
        }
        folder.close()?;
        Ok(())
    }

    /// The handler itself takes back what waits to be typed, however late the
    /// thread that it wakes gets to run. Here there is none.
    fn interrupt_without_a_reader() -> Result<()> {
        use std::io::Read;

        let mut wake = signals::handle()?;
        signals::listening();
        assert!(!signals::interrupted());
        // SAFETY: Send the handled signal to this test thread.
        assert_eq!(unsafe { libc::raise(libc::SIGINT) }, 0);
        assert!(signals::interrupted());
        // Cannot arm it again.
        signals::listening();
        assert!(signals::interrupted());
        wake.set_nonblocking(true)?;
        wake.read_exact(&mut [0])?;
        Ok(())
    }

    fn send_interrupt(case: &str) -> Result<()> {
        let stop = Stop::without_driver();
        signals::install(&stop)?;
        if case != "startup" {
            signals::listening();
            if case == "failed" {
                stop.driver.stop();
                assert!(!signals::interrupted());
            }
            // SAFETY: Send the installed signal to this test thread.
            assert_eq!(unsafe { libc::raise(libc::SIGINT) }, 0);
            assert!(signals::interrupted());
            wait_until(|| stop.requested());
        }
        if case == "graceful" {
            return Ok(());
        }
        let signal = if case == "failed" {
            libc::SIGINT
        } else {
            libc::SIGTERM
        };
        // SAFETY: Only this subprocess is terminated.
        unsafe { libc::raise(signal) };
        panic!("forced exit returned");
    }

    // The binary has no test target. Re-enter this library test in a fresh
    // process so handlers, tracing and forced exits cannot affect the harness.
    #[test]
    fn command_statuses() -> Result<()> {
        use std::os::unix::process::ExitStatusExt;
        use std::process::{Command, ExitCode};

        const CASE: &str = "ROST_TEST_EXIT_CASE";
        if let Some(case) = env::var(CASE) {
            let case = case.to_str().context("Expected ASCII test case")?;
            let (args, expected) = match case {
                "help" => (vec!["rost", "--help"], 0),
                "usage" => (vec!["rost", "--bad-option"], 2),
                "config" => (vec!["rost", "--config", "/dev/null/missing"], 1),
                "unread" => return interrupt_without_a_reader(),
                _ => return send_interrupt(case),
            };
            assert_eq!(finish(Cli::try_parse_from(args)), ExitCode::from(expected));
            return Ok(());
        }

        // The exit code, or the signal that a forced stop ends by.
        for (case, code, signal) in [
            ("help", Some(0), None),
            ("usage", Some(0), None),
            ("config", Some(0), None),
            ("startup", None, Some(libc::SIGTERM)),
            ("graceful", Some(0), None),
            ("unread", Some(0), None),
            ("failed", None, Some(libc::SIGINT)),
            ("mixed", None, Some(libc::SIGTERM)),
        ] {
            let child = Command::new(std::env::current_exe()?)
                .args(["--exact", "tests::command_statuses", "--nocapture"])
                .env(CASE, case)
                .current_dir(env!("CARGO_MANIFEST_DIR"))
                .output()?;
            let ended = (child.status.code(), child.status.signal());
            assert_eq!(ended, (code, signal), "{case}: {child:?}");
        }
        Ok(())
    }

    #[test]
    fn a_worker_panic_stops_listening_before_it_is_joined() {
        let stop = Stop::without_driver();
        let held = stop.clone();
        let worker = std::thread::spawn(move || {
            let _stop = held;
            panic!("worker failed");
        });
        wait_until(|| stop.requested());
        wait_until(|| worker.is_finished());
        assert!(worker.join().is_err());
    }
}
