use std::num::{NonZeroU16, NonZeroU32};
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use roest::transcribe::policy;
use roest_whisper::{AudioContext, BeamWidth, Positions};

use crate::cli::{Cache, Switch, Weights, Window};
use crate::engine::{self, Run};
use crate::report::{self, micros};
use crate::wav;

#[derive(clap::Args)]
pub struct Args {
    #[arg(long)]
    engine: Engine,
    #[arg(long)]
    model: PathBuf,
    /// A 16 kHz mono PCM-16 WAV file
    #[arg(long)]
    recording: PathBuf,
    /// Beams to search with. 1 is greedy decoding
    #[arg(long)]
    beam: BeamWidth,
    #[arg(long)]
    threads: NonZeroU16,
    /// Whether to decode a bad window again at higher temperatures
    #[arg(long)]
    fallback: Switch,
    /// How many times to transcribe the recording
    #[arg(long)]
    passes: NonZeroU32,
    /// The audio context of every window
    #[arg(long)]
    context: ContextMode,
    /// Positions of silence after the audio with `--context fit`
    #[arg(long)]
    margin: Positions,
    /// Text the model reads before the speech. Only for this crate's engine
    #[arg(long, required_if_eq("engine", "rost"))]
    prompt: Option<String>,
    /// The form of the encoder's weights. Only for this crate's engine
    #[arg(long, required_if_eq("engine", "rost"))]
    encoder_weights: Option<Weights>,
    /// Audio key and value storage. Only for this crate's engine
    #[arg(long, required_if_eq("engine", "rost"))]
    audio_cache: Option<Cache>,
    /// Print the text and nothing else, for comparing two engines by eye
    #[arg(long)]
    show_text: bool,
}

/// How many positions a window encodes.
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ContextMode {
    /// Fit once to the entire recording, even for later windows.
    Fit,
    /// The model's full 30 s.
    Full,
    /// Always run both fitted and full context in one pass. Only for rost.
    FitThenFull,
}

impl ContextMode {
    fn window(self) -> Window {
        match self {
            Self::Fit | Self::FitThenFull => Window::Fit,
            Self::Full => Window::Full,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Engine {
    #[value(name = "whisper.cpp")]
    WhisperCpp,
    Rost,
}

pub fn run(args: &Args) -> Result<()> {
    let (config, prompt) = match args.engine {
        Engine::WhisperCpp => {
            ensure!(
                args.prompt.is_none()
                    && args.encoder_weights.is_none()
                    && args.audio_cache.is_none(),
                "whisper.cpp takes no --prompt, --encoder-weights or --audio-cache"
            );
            ensure!(
                args.context != ContextMode::FitThenFull,
                "whisper.cpp has no retry at the full context here"
            );
            (None, String::new())
        }
        Engine::Rost => (
            Some(engine::rost::Settings {
                audio_cache: args.audio_cache.context("rost requires --audio-cache")?,
                encoder_weights: args
                    .encoder_weights
                    .context("rost requires --encoder-weights")?,
                retry_full: args.context == ContextMode::FitThenFull,
            }),
            args.prompt.clone().context("rost requires --prompt")?,
        ),
    };
    let run = Run {
        model: &args.model,
        threads: args.threads,
        passes: args.passes,
    };
    let samples = wav::read(&args.recording)?;
    let length = args.context.window().fixed(args.margin, samples.len());
    let options = policy::Policy {
        language: policy::LANGUAGE,
        beam: args.beam,
        prompt,
        fallback: args.fallback.into(),
        audio_context: AudioContext::Fixed(length),
    }
    .options();
    let outcome = match config {
        Some(config) => engine::rost::transcribe(&run, &samples, config, options)?,
        None => engine::whisper_cpp::transcribe(&run, &samples, &options)?,
    };
    let text = outcome.text.as_ref().context("no passes")?;
    if args.show_text {
        println!("{text}");
        return Ok(());
    }
    let passes: Vec<u64> = outcome.passes.iter().copied().map(micros).collect();
    let report = report::Transcribe {
        report_schema: report::SPEECH_SCHEMA,
        engine: args
            .engine
            .to_possible_value()
            .map(|v| v.get_name().to_owned())
            .context("unknown engine")?,
        build: outcome.build,
        audio_cache: args
            .audio_cache
            .and_then(|cache| cache.to_possible_value())
            .map(|v| v.get_name().to_owned()),
        threads_requested: usize::from(args.threads.get()),
        threads_used: outcome.threads_used,
        beam: args.beam.get(),
        fallback: args.fallback == Switch::On,
        audio_context: length.positions().get(),
        samples: samples.len(),
        load_us: micros(outcome.load),
        best_pass_us: passes.iter().copied().min().context("no passes")?,
        pass_us: passes,
        work: outcome.work.map(Into::into),
        text: report::Verdict::of(text),
    };
    report::print(&report)
}
