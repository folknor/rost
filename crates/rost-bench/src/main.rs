//! What `brokkr bench` runs for this project. The benches are declared in `brokkr.d/bench.toml`.
//!
//! Each subcommand does a fixed amount of work and prints one JSON object of measurements on stdout,
//! which the bench's script stores. A recording is someone's speech, so its text must not end up
//! there, nor on stderr, which brokkr keeps as well: only a digest of it is printed.

mod digest;
mod kernel;
mod transcribe;
mod wav;

use std::time::Duration;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "rost-bench")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Load a model once and transcribe a recording several times
    Transcribe(transcribe::Args),
    /// Repeat one kernel on made-up input
    Kernel(kernel::Args),
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Transcribe(args) => transcribe::run(&args),
        Command::Kernel(args) => kernel::run(&args),
    }
}

fn micros(time: Duration) -> u64 {
    u64::try_from(time.as_micros()).unwrap_or(u64::MAX)
}
