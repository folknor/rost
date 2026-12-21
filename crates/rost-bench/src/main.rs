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
mod settings;
mod transcribe;
mod wav;

use std::time::Duration;

use anyhow::Result;
use clap::{Parser, Subcommand};
// Bump when the timed harness JSON contract changes, and update report.lua.
const REPORT_SCHEMA: u32 = 1;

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

fn work(counts: roest_whisper::transcript::Work) -> serde_json::Value {
    // The stored record deliberately names each public counter it exposes.
    let roest_whisper::transcript::Work {
        windows,
        overlap_frames,
        fallbacks,
        recovery_halves,
        recovery_failures,
        reused_frames,
        computed_frames,
    } = counts;
    serde_json::json!({
        "windows": windows,
        "overlap_frames": overlap_frames,
        "fallbacks": fallbacks,
        "recovery_halves": recovery_halves,
        "recovery_failures": recovery_failures,
        "reused_frames": reused_frames,
        "computed_frames": computed_frames,
    })
}

fn build(isa: roest_whisper::kernels::Isa) -> String {
    use roest_whisper::kernels::Level;
    // Keep the spellings used by historical records independent of Debug.
    let name = match isa.level() {
        Level::Scalar => "Scalar",
        Level::Avx => "Avx",
        Level::Avx2 => "Avx2",
    };
    format!("rost-whisper, {name}")
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    #[test]
    fn work_report_matches_lua_allowlist() {
        let lua = include_str!("../../../brokkr.d/bench_lib/report.lua");
        // Read the literal list without starting Lua or running a benchmark.
        let (_, fields) = lua
            .split_once("local work_fields = {")
            .expect("work_fields list in report.lua");
        let (fields, _) = fields.split_once('}').expect("work_fields list is closed");
        let mut allowed: Vec<_> = fields
            .trim()
            .split(',')
            .map(|field| {
                field
                    .trim()
                    .strip_prefix('"')
                    .and_then(|field| field.strip_suffix('"'))
                    .expect("expected a quoted work counter name")
            })
            .collect();
        allowed.sort_unstable();

        let report = super::work(roest_whisper::transcript::Work::default());
        let mut emitted: Vec<_> = report
            .as_object()
            .expect("work report is a JSON object")
            .keys()
            .map(String::as_str)
            .collect();
        emitted.sort_unstable();
        assert_eq!(emitted, allowed);
    }

    #[test]
    fn benchmark_inputs_are_required() {
        let cli = super::Cli::command();
        for bench in cli
            .get_subcommands()
            .filter(|bench| bench.get_name() != "score")
        {
            for arg in bench
                .get_arguments()
                .filter(|arg| arg.get_action().takes_values())
            {
                assert!(
                    arg.is_required_set(),
                    "{} --{} must be explicit",
                    bench.get_name(),
                    arg.get_id()
                );
                assert!(
                    arg.get_default_values().is_empty(),
                    "{} --{} has a default",
                    bench.get_name(),
                    arg.get_id()
                );
            }
        }
    }
}
