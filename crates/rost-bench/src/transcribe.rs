use std::num::{NonZeroU8, NonZeroU16, NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use roest::transcribe::policy;
use roest_whisper::{AudioContext, Cancel, EngineOptions, Search, TranscribeOptions};
use serde_json::json;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use crate::digest::digest;
use crate::settings::{self, Cache, Switch, Weights, Window};
use crate::{micros, wav};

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
    #[arg(long, value_parser = settings::beam)]
    beam: NonZeroU8,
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
    /// Røst with bfloat16 audio caches
    RostBf16,
}

struct Outcome {
    load: Duration,
    /// Each from a fresh state to the finished text.
    passes: Vec<Duration>,
    /// What each pass heard, before any of røst's filters.
    text: Option<String>,
    threads: usize,
    work: Option<roest_whisper::transcript::Work>,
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
            args.context != ContextMode::FitThenFull,
            "whisper.cpp has no retry at the full context here"
        );
    }
    let options = settings::options(
        policy::LANGUAGE,
        args.beam,
        args.prompt.clone(),
        args.fallback,
        args.context.window().context(args.margin),
    );
    let outcome = match args.engine {
        Engine::WhisperCpp => whisper_cpp(args, &samples, &options)?,
        Engine::Rost => rost(args, &samples, Cache::F32, options)?,
        Engine::RostBf16 => rost(args, &samples, Cache::Bf16, options)?,
    };
    let text = outcome.text.as_ref().context("no passes")?;
    if args.show_text {
        println!("{text}");
        return Ok(());
    }
    let passes: Vec<u64> = outcome.passes.iter().copied().map(micros).collect();
    let report = json!({
        "report_schema": crate::REPORT_SCHEMA,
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

fn rost(
    args: &Args,
    samples: &[f32],
    audio_cache: Cache,
    mut options: TranscribeOptions,
) -> Result<Outcome> {
    let start = Instant::now();
    let load_options = EngineOptions {
        audio_cache: audio_cache.into(),
        encoder_weights: args.encoder_weights.into(),
        threads: Some(NonZeroUsize::from(args.threads)),
        ..EngineOptions::default()
    };
    let engine = roest_whisper::Engine::load(&args.model, &load_options)?;
    let load = start.elapsed();

    let full = engine.model().dims.audio_context;
    let audio_context = settings::positions(options.audio_context, samples.len(), full)?;
    options.audio_context = AudioContext::Positions(audio_context);
    // In fit-then-full, time both calls regardless of the text. Only the app filters the first
    // result and decides whether it warrants another attempt.
    let retry = (args.context == ContextMode::FitThenFull)
        .then(|| engine.prepare_options(policy::full_context_retry(&options)))
        .transpose()?;
    let options = engine.prepare_options(options)?;
    let mut outcome = Outcome {
        load,
        passes: Vec::new(),
        text: None,
        threads: engine.compute().threads(),
        work: None,
        audio_context,
        build: crate::build(engine.compute().isa()),
    };
    for pass in 1..=args.passes.get() {
        let start = Instant::now();
        let first = engine
            .transcribe(samples, &options, Cancel::never())?
            .transcript;
        let mut text = first.text();
        let mut work = first.work;
        if let Some(retry) = &retry {
            let second = engine
                .transcribe(samples, retry, Cancel::never())?
                .transcript;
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
            "pass {pass} produced different text than pass 1"
        );
    }
    Ok(outcome)
}

fn whisper_cpp(args: &Args, samples: &[f32], options: &TranscribeOptions) -> Result<Outcome> {
    // Without this whisper.cpp logs to stderr.
    whisper_rs::install_logging_hooks();
    let start = Instant::now();
    let context = load(&args.model)?;
    let load = start.elapsed();

    let audio_context = settings::positions(
        options.audio_context,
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
    let mut params = FullParams::new(match options.search {
        Search::Greedy => SamplingStrategy::Greedy { best_of: 1 },
        Search::Beam { width } => SamplingStrategy::BeamSearch {
            beam_size: width.try_into()?,
            patience: -1.0,
        },
    });
    params.set_n_threads(args.threads.get().into());
    params.set_language(Some(options.language.code()));
    params.set_audio_ctx(i32::try_from(audio_context)?);
    params.set_no_context(true);
    params.set_suppress_nst(options.suppress_non_speech);
    if options.fallback_temperatures.is_empty() {
        params.set_temperature_inc(0.0);
    }
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    for pass in 1..=args.passes.get() {
        let start = Instant::now();
        let mut state = context
            .create_state()
            .with_context(|| format!("pass {pass}: cannot create whisper.cpp state"))?;
        state
            .full(params.clone(), samples)
            .with_context(|| format!("pass {pass}: whisper.cpp transcription failed"))?;
        let mut text = String::new();
        for i in 0..state.full_n_segments() {
            let segment = state.get_segment(i).context("a segment is missing")?;
            text.push_str(&segment.to_str_lossy()?);
        }
        outcome.passes.push(start.elapsed());
        let text = text.trim();
        ensure!(
            outcome.text.get_or_insert_with(|| text.to_owned()) == text,
            "pass {pass} produced different text than pass 1"
        );
    }
    Ok(outcome)
}

fn load(path: &Path) -> Result<WhisperContext> {
    WhisperContext::new_with_params(path, WhisperContextParameters::default())
        .with_context(|| format!("cannot load {}", path.display()))
}
