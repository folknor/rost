//! What `brokkr bench` runs for this project. The benches are declared in `brokkr.d/bench.toml`.
//!
//! Each timed benchmark does a fixed amount of work and prints one JSON object of measurements on stdout,
//! which the bench's script stores. A recording is someone's speech, so its text must not end up
//! there, nor on stderr, which brokkr keeps as well: only a digest of it is printed.
//!
//! The benches choose inputs, clocks and outputs. How audio becomes text is never written again here:
//! it goes through what røst itself uses, down to how the segments of whisper.cpp are joined.

#![cfg_attr(not(test), deny(clippy::print_stdout, clippy::print_stderr))]

mod cli;
mod corpus;
mod digest;
mod driver;
mod encode;
mod engine;
mod kernel;
mod live;
mod out;
#[cfg(test)]
mod release;
mod report;
mod score;
mod transcribe;
mod vad;
mod wake;
mod windows;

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
    /// Prepare a recording for decoding, or study prompt and spectrogram costs
    Encode(encode::Args),
    /// Repeat one kernel on made-up input
    Kernel(kernel::Args),
    /// Replay recordings as if spoken now, and time the text shown while speaking
    Live(live::Args),
    /// Replay a speech plan at real time and measure backlog and predicted finals
    Driver(driver::Args),
    /// Look for speech in a recording several times
    Vad(vad::Args),
    /// Listen for one wake word through a recording several times
    Wake(wake::Args),
    /// Print how parts of a recording become text, window by window
    Windows(windows::Args),
    /// Print the Lua field manifest for the reports
    Schema,
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Score(args) => score::run(&args),
        Command::Transcribe(args) => transcribe::run(&args),
        Command::Encode(args) => encode::run(&args),
        Command::Kernel(args) => kernel::run(&args),
        Command::Live(args) => live::run(&args),
        Command::Driver(args) => driver::run(&args),
        Command::Vad(args) => vad::run(&args),
        Command::Wake(args) => wake::run(&args),
        Command::Windows(args) => windows::run(&args),
        Command::Schema => {
            // The manifest ends with a line break of its own.
            out::line(format_args!("{}", report::schema()?.trim_end()))
        }
    }
}

/// The one place in this crate that says where the installed model is.
#[cfg(test)]
#[allow(clippy::disallowed_methods)] // Only tests read it.
fn test_model() -> std::path::PathBuf {
    let model = std::env::var_os("ROST_TEST_STT_MODEL_DIR")
        .filter(|value| !value.is_empty())
        .map_or_else(
            || std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/stt"),
            std::path::PathBuf::from,
        )
        .join("nb-whisper-small-q5_0.bin");
    assert!(
        model.is_file(),
        "missing {model:?}, set ROST_TEST_STT_MODEL_DIR"
    );
    model
}

/// The same for the installed speech detector.
#[cfg(test)]
#[allow(clippy::disallowed_methods)] // Only tests read it.
fn test_detector() -> std::path::PathBuf {
    std::env::var_os("ROST_TEST_VAD_MODEL_DIR")
        .filter(|value| !value.is_empty())
        .map_or_else(
            || std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/vad"),
            std::path::PathBuf::from,
        )
        .join("silero_vad.onnx")
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    #[test]
    fn live_json_conflicts_with_showing_text() {
        use clap::{Parser, error::ErrorKind};

        let parsed = super::Cli::try_parse_from([
            "rost-bench",
            "live",
            "--model",
            "model.bin",
            "--silero",
            "vad.onnx",
            "--recording",
            "recording.wav",
            "--threads",
            "1",
            "--slowdown",
            "1",
            "--preview-margin",
            "100",
            "--preview-wait",
            "8",
            "--passes",
            "1",
            "--json",
            "--show-text",
        ]);
        assert_eq!(
            parsed.err().expect("conflicting flags").kind(),
            ErrorKind::ArgumentConflict
        );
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
                // Existing scripts omit the diagnostics flag on old harnesses. Previews
                // were always on before the live flag. The studies opt in explicitly.
                if matches!(
                    (bench.get_name(), arg.get_id().as_str()),
                    ("live", "previews")
                        | ("encode" | "transcribe" | "kernel", "diagnostics")
                        | ("encode" | "transcribe", "isa")
                        | ("encode", "prefill" | "spectrogram")
                ) {
                    continue;
                }
                assert!(
                    arg.is_required_set()
                        // Only synthetic prompts may omit the recording.
                        || (bench.get_name(), arg.get_id().as_str()) == ("encode", "recording")
                        || (bench.get_name() == "transcribe"
                            && matches!(
                                arg.get_id().as_str(),
                                "prompt" | "encoder_weights" | "audio_cache"
                            )),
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
