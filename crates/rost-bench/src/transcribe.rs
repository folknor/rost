use std::num::{NonZeroU16, NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use rost_whisper::kernels::Format;
use rost_whisper::{
    AudioContext, Cancel, EngineOptions, Language, SAMPLES_PER_FRAME, Search, TranscribeOptions,
};
use serde_json::json;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use crate::digest::digest;
use crate::{micros, wav};

// The settings below are røst's. Every engine gets the same ones.
const LANGUAGE: &str = "no";
const CONTEXT: AudioContext = AudioContext::Fit {
    margin: 100,
    minimum: 0,
};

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
    /// Print the text and nothing else, for comparing two engines by eye
    #[arg(long)]
    show_text: bool,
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
    texts: Vec<String>,
    audio_context: usize,
    /// Which build of the engine this is, and the instructions it uses.
    build: String,
}

pub fn run(args: &Args) -> Result<()> {
    let samples = wav::read(&args.recording)?;
    let outcome = match args.engine {
        Engine::WhisperCpp => whisper_cpp(args, &samples)?,
        Engine::Rost => rost(args, &samples, Format::F32)?,
        Engine::RostBf16 => rost(args, &samples, Format::Bf16)?,
    };
    let text = outcome.texts.first().context("no passes")?;
    // Every pass starts afresh with fixed seeds, so there is no reason for it to differ.
    ensure!(
        outcome.texts.iter().all(|t| t == text),
        "the passes gave different texts"
    );
    if args.show_text {
        println!("{text}");
        return Ok(());
    }
    let passes: Vec<u64> = outcome.passes.iter().copied().map(micros).collect();
    let report = json!({
        "engine": args.engine.to_possible_value().map(|v| v.get_name().to_owned()),
        "build": outcome.build,
        "threads": args.threads,
        "beam": args.beam,
        "fallback": args.fallback == Switch::On,
        "audio_context": outcome.audio_context,
        "samples": samples.len(),
        "load_us": micros(outcome.load),
        "best_pass_us": passes.iter().min(),
        "pass_us": passes,
        "text": if text.is_empty() { "no text".to_owned() } else { digest(text.bytes()) },
    });
    println!("{report}");
    Ok(())
}

/// The positions every window of the recording gets. whisper.cpp has one number for all of them, so
/// the engine does not fit its own to what is left after the first window.
fn audio_context(samples: &[f32], full: usize) -> Result<usize> {
    Ok(CONTEXT.positions(samples.len().div_ceil(SAMPLES_PER_FRAME), full)?)
}

fn rost(args: &Args, samples: &[f32], audio_cache: Format) -> Result<Outcome> {
    let start = Instant::now();
    let options = EngineOptions {
        audio_cache,
        threads: Some(NonZeroUsize::from(args.threads)),
        ..EngineOptions::default()
    };
    let engine = rost_whisper::Engine::load(&args.model, &options)?;
    let load = start.elapsed();

    let audio_context = audio_context(samples, engine.model().dims.audio_context)?;
    let mut options = TranscribeOptions {
        search: match args.beam.get() {
            1 => Search::Greedy,
            beams => Search::Beam {
                width: beams.into(),
            },
        },
        audio_context: AudioContext::Positions(audio_context),
        suppress_non_speech: true,
        ..TranscribeOptions::new(LANGUAGE.parse::<Language>()?)
    };
    if args.fallback == Switch::Off {
        options.fallback_temperatures.clear();
    }
    let mut outcome = Outcome {
        load,
        passes: Vec::new(),
        texts: Vec::new(),
        audio_context,
        build: format!("rost-whisper, {:?}", engine.compute().isa().level()),
    };
    for _ in 0..args.passes.get() {
        let start = Instant::now();
        let text = engine
            .transcribe(samples, &options, Cancel::never())?
            .text();
        outcome.passes.push(start.elapsed());
        outcome.texts.push(text);
    }
    Ok(outcome)
}

fn whisper_cpp(args: &Args, samples: &[f32]) -> Result<Outcome> {
    // Without this whisper.cpp logs to stderr.
    whisper_rs::install_logging_hooks();
    let start = Instant::now();
    let context = load(&args.model)?;
    let load = start.elapsed();

    let audio_context = audio_context(samples, usize::try_from(context.n_audio_ctx())?)?;
    let mut outcome = Outcome {
        load,
        passes: Vec::new(),
        texts: Vec::new(),
        audio_context,
        build: format!(
            "whisper.cpp {}, {}",
            whisper_rs::WHISPER_CPP_VERSION,
            whisper_rs::print_system_info().trim()
        ),
    };
    for _ in 0..args.passes.get() {
        let start = Instant::now();
        let mut state = context.create_state()?;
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
        state.full(params, samples)?;
        let mut text = String::new();
        for i in 0..state.full_n_segments() {
            let segment = state.get_segment(i).context("a segment is missing")?;
            text.push_str(&segment.to_str_lossy()?);
        }
        outcome.passes.push(start.elapsed());
        outcome.texts.push(text.trim().to_owned());
    }
    Ok(outcome)
}

fn load(path: &Path) -> Result<WhisperContext> {
    WhisperContext::new_with_params(path, WhisperContextParameters::default())
        .with_context(|| format!("cannot load {}", path.display()))
}
