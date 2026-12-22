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
        /// records what rost hears as one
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
    match cli.command {
        Some(Command::Transcribe { path }) => commands::transcribe::run_transcribe(&path, &config),
        Some(Command::ProbeWakeword { path }) => {
            commands::probe::run_probe_wakeword(&path, config.words()?)
        }
        Some(Command::ProbeVad { path }) => commands::probe::run_probe_vad(&path, config.vad()?),
        Some(Command::ProbeDictation { path }) => {
            commands::probe::run_probe_dictation(&path, &config)
        }
        Some(Command::LiveTest { .. }) => live_test::run(&config),
        Some(Command::Devices) => unreachable!("devices needs no config"),
        None => commands::run(&config),
    }
}

/// The first Ctrl+C asks the main loop to stop, waking it if it is parked. The
/// second exits at once, for when the sound system hangs in a call.
fn set_ctrlc_handler(shutdown: Arc<AtomicBool>, main_thread: Thread) -> Result<()> {
    ctrlc::set_handler(move || {
        if shutdown.swap(true, Ordering::SeqCst) {
            const EXIT_INTERRUPTED: i32 = 130;
            eprintln!("Second Ctrl+C received, exiting immediately. A WAV dump may be incomplete.");
            #[allow(clippy::disallowed_methods)]
            std::process::exit(EXIT_INTERRUPTED);
        }
        main_thread.unpark();
    })
    .context("Failed to set Ctrl+C handler")
}
