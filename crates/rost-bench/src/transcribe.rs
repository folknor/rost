use std::num::{NonZeroU16, NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use rost_whisper::kernels::Format;
use rost_whisper::{
    AudioContext, Cancel, EngineOptions, Language, SAMPLES_PER_FRAME, Search, TranscribeOptions,
    WeightFormat,
};
use serde_json::json;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use crate::digest::digest;
use crate::{micros, wav};

// The settings below are røst's. Every engine gets the same ones.
const LANGUAGE: &str = "no";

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
    beam: NonZeroU16,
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
    context: Window,
    /// Positions of silence after the audio with `--context fit`. røst gives 100
    #[arg(long)]
    margin: u16,
    /// Text the model reads before the speech. Only for this crate's engine
    #[arg(long)]
    prompt: String,
    /// The form of the encoder's weights. Only for this crate's engine
    #[arg(long)]
    encoder_weights: Weights,
    /// Print the text and nothing else, for comparing two engines by eye
    #[arg(long)]
    show_text: bool,
}

/// How many positions a window encodes.
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Window {
    /// What the audio covers, plus the margin, as røst does.
    Fit,
    /// The model's full 30 s.
    Full,
    /// Fit, then the same audio again at the full context, as røst does with a text too long for
    /// its audio. One pass is both.
    FitThenFull,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Weights {
    AsStored,
    F32,
}

impl Weights {
    pub fn format(self) -> WeightFormat {
        match self {
            Self::AsStored => WeightFormat::AsStored,
            Self::F32 => WeightFormat::F32,
        }
    }
}

/// røst's context for audio of `frames` mel frames, with `margin` positions of silence after it.
pub fn fit(margin: u16) -> AudioContext {
    AudioContext::Fit {
        margin: margin.into(),
        minimum: 0,
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Engine {
    #[value(name = "whisper.cpp")]
    WhisperCpp,
    Rost,
    /// Røst with bfloat16 audio caches
    RostBf16,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Switch {
    On,
    Off,
}

struct Outcome {
    load: Duration,
    /// Each from a fresh state to the finished text.
    passes: Vec<Duration>,
    /// What each pass heard, before any of røst's filters.
    text: Option<String>,
    threads: usize,
    work: Option<rost_whisper::transcript::Work>,
    audio_context: usize,
    /// Which build of the engine this is, and the instructions it uses.
    build: String,
}

pub fn run(args: &Args) -> Result<()> {
    let samples = wav::read(&args.recording)?;
    if matches!(args.engine, Engine::WhisperCpp) {
        ensure!(
            args.prompt.is_empty() && args.encoder_weights == Weights::AsStored,
            "whisper.cpp takes no prompt or weight form here"
        );
        ensure!(
            args.context != Window::FitThenFull,
            "whisper.cpp has no retry at the full context here"
        );
    }
    let outcome = match args.engine {
        Engine::WhisperCpp => whisper_cpp(args, &samples)?,
        Engine::Rost => rost(args, &samples, Format::F32)?,
        Engine::RostBf16 => rost(args, &samples, Format::Bf16)?,
    };
    let text = outcome.text.as_ref().context("no passes")?;
    if args.show_text {
        println!("{text}");
        return Ok(());
    }
    let passes: Vec<u64> = outcome.passes.iter().copied().map(micros).collect();
    let report = json!({
        "engine": args.engine.to_possible_value().map(|v| v.get_name().to_owned()),
        "build": outcome.build,
        "threads": outcome.threads,
        "beam": args.beam,
        "fallback": args.fallback == Switch::On,
        "audio_context": outcome.audio_context,
        "samples": samples.len(),
        "load_us": micros(outcome.load),
        "best_pass_us": passes.iter().min(),
        "pass_us": passes,
        "work": outcome.work.map(crate::work),
        "text": if text.is_empty() { "no text".to_owned() } else { digest(text.bytes()) },
    });
    println!("{report}");
    Ok(())
}

/// The positions every window of the recording gets. whisper.cpp has one number for all of them, so
/// the engine does not fit its own to what is left after the first window.
fn audio_context(window: Window, margin: u16, samples: usize, full: usize) -> Result<usize> {
    Ok(match window {
        Window::Full => full,
        Window::Fit | Window::FitThenFull => {
            fit(margin).positions(samples / SAMPLES_PER_FRAME, full)?
        }
    })
}

fn rost(args: &Args, samples: &[f32], audio_cache: Format) -> Result<Outcome> {
    let start = Instant::now();
    let options = EngineOptions {
        audio_cache,
        encoder_weights: args.encoder_weights.format(),
        threads: Some(NonZeroUsize::from(args.threads)),
        ..EngineOptions::default()
    };
    let engine = rost_whisper::Engine::load(&args.model, &options)?;
    let load = start.elapsed();

    let full = engine.model().dims.audio_context;
    let audio_context = audio_context(args.context, args.margin, samples.len(), full)?;
    let mut options = TranscribeOptions {
        search: match args.beam.get() {
            1 => Search::Greedy,
            beams => Search::Beam {
                width: beams.into(),
            },
        },
        audio_context: AudioContext::Positions(audio_context),
        suppress_non_speech: true,
        prompt: args.prompt.clone(),
        ..TranscribeOptions::new(LANGUAGE.parse::<Language>()?)
    };
    if args.fallback == Switch::Off {
        options.fallback_temperatures.clear();
    }
    let retry = TranscribeOptions {
        audio_context: AudioContext::Positions(full),
        ..options.clone()
    };
    let mut outcome = Outcome {
        load,
        passes: Vec::new(),
        text: None,
        threads: engine.compute().threads(),
        work: None,
        audio_context,
        build: crate::build(engine.compute().isa()),
    };
    for _ in 0..args.passes.get() {
        let start = Instant::now();
        let first = engine.transcribe(samples, &options, Cancel::never())?;
        let mut text = first.text();
        let mut work = first.work;
        if args.context == Window::FitThenFull {
            let second = engine.transcribe(samples, &retry, Cancel::never())?;
            text.push('\n');
            text.push_str(&second.text());
            work += second.work;
        }
        outcome.passes.push(start.elapsed());
        ensure!(
            *outcome.work.get_or_insert(work) == work,
            "work changed between passes"
        );
        ensure!(
            outcome.text.get_or_insert_with(|| text.clone()) == &text,
            "the passes gave different texts"
        );
    }
    Ok(outcome)
}

fn whisper_cpp(args: &Args, samples: &[f32]) -> Result<Outcome> {
    // Without this whisper.cpp logs to stderr.
    whisper_rs::install_logging_hooks();
    let start = Instant::now();
    let context = load(&args.model)?;
    let load = start.elapsed();

    let audio_context = audio_context(
        args.context,
        args.margin,
        samples.len(),
        usize::try_from(context.n_audio_ctx())?,
    )?;
    let mut outcome = Outcome {
        load,
        passes: Vec::new(),
        text: None,
        // whisper.cpp exposes the configured thread count through FullParams only.
        threads: args.threads.get().into(),
        work: None,
        audio_context,
        build: format!(
            "whisper.cpp {}, {}",
            whisper_rs::WHISPER_CPP_VERSION,
            whisper_rs::print_system_info().trim()
        ),
    };
    let mut params = FullParams::new(match args.beam.get() {
        1 => SamplingStrategy::Greedy { best_of: 1 },
        beams => SamplingStrategy::BeamSearch {
            beam_size: beams.into(),
            patience: -1.0,
        },
    });
    params.set_n_threads(args.threads.get().into());
    params.set_language(Some(LANGUAGE));
    params.set_audio_ctx(i32::try_from(audio_context)?);
    params.set_no_context(true);
    params.set_suppress_nst(true);
    if args.fallback == Switch::Off {
        params.set_temperature_inc(0.0);
    }
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    for _ in 0..args.passes.get() {
        let start = Instant::now();
        let mut state = context.create_state()?;
        state.full(params.clone(), samples)?;
        let mut text = String::new();
        for i in 0..state.full_n_segments() {
            let segment = state.get_segment(i).context("a segment is missing")?;
            text.push_str(&segment.to_str_lossy()?);
        }
        outcome.passes.push(start.elapsed());
        let text = text.trim();
        ensure!(
            outcome.text.get_or_insert_with(|| text.to_owned()) == text,
            "the passes gave different texts"
        );
    }
    Ok(outcome)
}

fn load(path: &Path) -> Result<WhisperContext> {
    WhisperContext::new_with_params(path, WhisperContextParameters::default())
        .with_context(|| format!("cannot load {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::{SAMPLES_PER_FRAME, Window, audio_context};

    #[test]
    fn fitted_context_counts_only_complete_frames() {
        let samples = 308 * SAMPLES_PER_FRAME;
        for window in [Window::Fit, Window::FitThenFull] {
            let positions = |samples| audio_context(window, 100, samples, 1500).expect("context");
            assert_eq!(positions(samples + 112), 254);
            assert_eq!(positions(samples + SAMPLES_PER_FRAME), 255);
            assert_eq!(positions(3000 * SAMPLES_PER_FRAME), 1500);
        }
    }
}
