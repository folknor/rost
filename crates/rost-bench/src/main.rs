//! What `brokkr bench` runs for this project. The benches are declared in `brokkr.d/bench.toml`.
//!
//! Each timed benchmark does a fixed amount of work and prints one JSON object of measurements on stdout,
//! which the bench's script stores. A recording is someone's speech, so its text must not end up
//! there, nor on stderr, which brokkr keeps as well: only a digest of it is printed.

mod digest;
mod encode;
mod kernel;
mod live;
mod score;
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
    /// Transcribe and score the WAV clips listed in a folder's fasit.json
    Score(score::Args),
    /// Load a model once and transcribe a recording several times
    Transcribe(transcribe::Args),
    /// Load a model once and make it ready for the first token of a recording several times
    Encode(encode::Args),
    /// Repeat one kernel on made-up input
    Kernel(kernel::Args),
    /// Replay recordings as if spoken now, and time the text shown while speaking
    Live(live::Args),
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Score(args) => score::run(&args),
        Command::Transcribe(args) => transcribe::run(&args),
        Command::Encode(args) => encode::run(&args),
        Command::Kernel(args) => kernel::run(&args),
        Command::Live(args) => live::run(&args),
    }
}

fn micros(time: Duration) -> u64 {
    u64::try_from(time.as_micros()).unwrap_or(u64::MAX)
}

fn work(counts: rost_whisper::transcript::Work) -> serde_json::Value {
    serde_json::json!({
        "windows": counts.windows,
        "overlap_frames": counts.overlap_frames,
        "fallbacks": counts.fallbacks,
        "recovery_halves": counts.recovery_halves,
        "reused_frames": counts.reused_frames,
        "computed_frames": counts.computed_frames,
    })
}
