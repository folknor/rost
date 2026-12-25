//! The `rost` program. It is a library target only so `src/main.rs` can stay a
//! call to [`run`]; this is not an API, and nothing here is meant for other crates.

#![cfg_attr(not(test), deny(clippy::print_stdout))]

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::Thread;

mod audio;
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
mod stt;
mod vad;
mod wakeword;
mod ydotool;

// Keep command results on stdout and tracing diagnostics on stderr.
#[allow(clippy::print_stdout)]
mod report {
    pub(crate) fn line(message: std::fmt::Arguments<'_>) {
        println!("{message}");
    }
}

// Deliver one detector frame per chunk so the listener can borrow it directly.
// The server fragment and capture queue use the same frame duration.
const CHUNK_SAMPLES: usize = roest::vad::FRAME_SAMPLES;

use config::Config;
use roest::audio::SAMPLE_RATE;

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
    /// Read configuration from this file instead of ~/.config/rost/config.toml
    /// or, if there is none, config.toml in the current directory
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
        /// records all microphone audio, including cancelled speech, to a new file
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

fn init_tracing(default: &str) {
    use tracing_subscriber::EnvFilter;
    let filter = match env::var("RUST_LOG") {
        Some(value) => match value.to_str() {
            Some(value) => EnvFilter::try_new(value).unwrap_or_else(|e| {
                eprintln!("Invalid RUST_LOG: {e}");
                EnvFilter::new(default)
            }),
            None => {
                eprintln!("Invalid RUST_LOG: expected UTF-8");
                EnvFilter::new(default)
            }
        },
        None => EnvFilter::new(default),
    };
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();
}

/// Parses the command line and runs the program.
///
/// # Errors
///
/// Whatever stopped the chosen command.
pub fn run() -> Result<()> {
    let cli = Cli::parse();
    let quiet = matches!(cli.command, Some(Command::LiveTest { quiet: true }));
    init_tracing(if quiet { "warn" } else { "info" });

    if matches!(cli.command, Some(Command::Devices)) {
        for device in devices::list_devices()? {
            report::line(format_args!("{device}"));
        }
        return Ok(());
    }
    let config = Config::load(cli.config.as_deref())?;
    // Name a missing section before any model or recording is read.
    config.validate_for(cli.command.as_ref())?;
    match cli.command {
        Some(Command::Transcribe { path }) => commands::transcribe::run_transcribe(&path, &config),
        Some(Command::ProbeWakeword { path }) => {
            commands::probe::run_probe_wakeword(&path, config.words()?)
        }
        Some(Command::ProbeVad { path }) => commands::probe::run_probe_vad(&path, config.vad()?),
        Some(Command::ProbeDictation { path, show_text }) => {
            commands::probe::run_probe_dictation(&path, show_text, &config)
        }
        Some(Command::LiveTest { .. }) => live_test::run(&config),
        Some(Command::Devices) => unreachable!("devices needs no config"),
        None => commands::run(&config),
    }
}

/// Open the microphone last. Model loading and warm-up can outlast the
/// capture queue. Drop the driver even on open failure so readers can join.
/// The listener says when the wake word can be heard, not this.
fn capture(
    input: config::DeviceChoice,
    mut dictation: roest::live::Dictation,
    shutdown: &AtomicBool,
    dump: Option<PathBuf>,
) -> Result<()> {
    if shutdown.load(Ordering::SeqCst) {
        return Ok(());
    }
    let mut stream = audio::AudioStream::start(input).context("Failed to start audio capture")?;
    if !shutdown.load(Ordering::SeqCst)
        && let Some(path) = dump
    {
        stream.enable_dump(&path);
    }
    microphone::listen(&mut stream, &mut dictation, shutdown);
    stream.stop();
    Ok(())
}

/// Asks the main loop to stop, waking it if it is parked. A worker thread keeps
/// one while it runs, so that a panic there also stops røst from listening to
/// dictations that nobody would show or type.
#[derive(Clone)]
struct Stop {
    shutdown: Arc<AtomicBool>,
    main: Thread,
}

impl Stop {
    /// Call it on the thread that runs the main loop.
    fn new(shutdown: Arc<AtomicBool>) -> Self {
        Self {
            shutdown,
            main: std::thread::current(),
        }
    }

    fn request(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        self.main.unpark();
    }
}

impl Drop for Stop {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.request();
        }
    }
}

/// The first Ctrl+C asks the main loop to stop. The second exits at once, for
/// when the sound system hangs in a call.
fn set_ctrlc_handler(stop: Stop) -> Result<()> {
    let mut interrupt = interrupt_handler(stop);
    ctrlc::set_handler(move || {
        if interrupt().is_break() {
            const EXIT_INTERRUPTED: i32 = 130;
            #[allow(clippy::disallowed_methods)]
            std::process::exit(EXIT_INTERRUPTED);
        }
    })
    .context("Failed to set Ctrl+C handler")
}

fn interrupt_handler(stop: Stop) -> impl FnMut() -> std::ops::ControlFlow<()> {
    use std::ops::ControlFlow;

    // Internal failures also request shutdown. Only this closure counts signals.
    let mut interrupted = false;
    move || {
        if interrupted {
            return ControlFlow::Break(());
        }
        interrupted = true;
        stop.request();
        ControlFlow::Continue(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_microphone_commands_check_models_before_opening_a_device() -> Result<()> {
        let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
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
        for result in [commands::run(&config), live_test::run(&config)] {
            let error = result.expect_err("no models");
            assert!(
                error.to_string().contains("Failed to initialize wake"),
                "{error:#}"
            );
        }
        Ok(())
    }

    #[test]
    fn only_a_second_interrupt_forces_exit() {
        for failed in [false, true] {
            let shutdown = Arc::new(AtomicBool::new(false));
            let mut interrupt = interrupt_handler(Stop::new(Arc::clone(&shutdown)));
            shutdown.store(failed, Ordering::SeqCst);
            assert!(interrupt().is_continue());
            assert!(shutdown.load(Ordering::SeqCst));
            assert!(interrupt().is_break());
        }
    }

    #[test]
    fn a_worker_panic_stops_listening_before_it_is_joined() {
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Stop::new(Arc::clone(&shutdown));
        let worker = std::thread::spawn(move || {
            let _stop = stop;
            panic!("worker failed");
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !shutdown.load(Ordering::SeqCst) && std::time::Instant::now() < deadline {
            std::thread::park_timeout(std::time::Duration::from_millis(100));
        }
        assert!(shutdown.load(Ordering::SeqCst));
        assert!(worker.join().is_err());
    }
}
