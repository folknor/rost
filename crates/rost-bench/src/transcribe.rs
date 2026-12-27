use std::num::{NonZeroU16, NonZeroU32};
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::ValueEnum;
use roest::transcribe::policy;
use roest::wav;
use roest_whisper::{AudioContext, BeamWidth, ContextLength, Positions, Prompt, TranscribeOptions};

use crate::cli::{self, Cache, Switch, Weights, Window};
use crate::engine::{self, Run};
use crate::out::say;
use crate::report::{self, micros};

#[derive(clap::Args)]
pub struct Args {
    /// Override CPU detection, including score reductions
    #[arg(long, value_parser = crate::kernel::level())]
    isa: Option<roest_whisper::KernelLevel>,
    /// Record bands and projections, or also time cancellation checks with trace
    #[arg(long, value_enum, default_value = "off")]
    diagnostics: cli::Diagnostics,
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
    /// Fit and full fix the context across windows. This skips the rost engine pause search
    /// before a short tail, which the second call of fit-then-full has. Use live for the program
    /// window policy.
    #[arg(long)]
    context: ContextMode,
    /// Positions of silence after the audio with `--context fit`
    #[arg(long, value_parser = cli::margin)]
    margin: Positions,
    /// Text the model reads before the speech, empty for none. Only for this crate's engine
    #[arg(long, required_if_eq("engine", "rost"))]
    prompt: Option<String>,
    /// The form of the encoder's weights. Only for this crate's engine
    #[arg(long, required_if_eq("engine", "rost"))]
    encoder_weights: Option<Weights>,
    /// Audio key and value storage. Only for this crate's engine
    #[arg(long, required_if_eq("engine", "rost"))]
    audio_cache: Option<Cache>,
    /// Print the text and nothing else, for comparing two engines by eye. This makes one pass,
    /// whatever --passes says. By default, stored digests link equal transcripts across runs
    /// and let readers check guesses. Brokkr also stores the prompt in clear text.
    #[arg(long)]
    show_text: bool,
}

/// How many positions a window encodes. A window and a flag for the second call would also have
/// a spelling for full and then full. Only [`Args::calls`] takes a mode apart.
#[derive(Clone, Copy, ValueEnum)]
enum ContextMode {
    /// Fit once to the entire recording, even for later windows.
    Fit,
    /// The model's full 30 s.
    Full,
    /// Always run both fitted and full context in one pass. Only for rost.
    FitThenFull,
}

/// The calls of the engine that make up one pass.
struct Calls {
    /// The context of the first, for every window.
    length: ContextLength,
    first: TranscribeOptions,
    second: Option<TranscribeOptions>,
}

impl Args {
    fn calls(&self, prompt: Option<Prompt>, samples: usize) -> Calls {
        let (window, then_full) = match self.context {
            ContextMode::Fit => (Window::Fit, false),
            ContextMode::Full => (Window::Full, false),
            ContextMode::FitThenFull => (Window::Fit, true),
        };
        let length = window.fixed(self.margin, samples);
        let first = policy::Policy {
            language: policy::LANGUAGE,
            beam: self.beam,
            prompt,
            fallback: self.fallback.into(),
            audio_context: AudioContext::Fixed(length),
        }
        .options();
        // Two transcriptions from nothing, also when the fitted context is already the full one,
        // so that the mode always means the same work. `Cleaner` shares the spectrogram between
        // its two, and takes over windows that are the same.
        let second = then_full.then(|| TranscribeOptions {
            audio_context: AudioContext::Full,
            ..first.clone()
        });
        Calls {
            length,
            first,
            second,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Engine {
    #[cfg(feature = "comparison")]
    #[value(name = "whisper.cpp")]
    WhisperCpp,
    Rost,
}

pub fn run(args: &Args) -> Result<()> {
    let run = Run {
        model: &args.model,
        threads: args.threads,
        // One is enough to read the text. That the passes agree is for the benchmark to check.
        passes: if args.show_text {
            NonZeroU32::MIN
        } else {
            args.passes
        },
    };
    let samples = wav::read(&args.recording)?;
    let (length, outcome) = match args.engine {
        #[cfg(feature = "comparison")]
        Engine::WhisperCpp => {
            use anyhow::ensure;

            // An empty prompt is refused too, as a flag that means nothing here.
            ensure!(
                args.isa.is_none()
                    && args.diagnostics == cli::Diagnostics::Off
                    && args.prompt.is_none()
                    && args.encoder_weights.is_none()
                    && args.audio_cache.is_none(),
                "whisper.cpp takes no --isa, --diagnostics, --prompt, --encoder-weights or --audio-cache"
            );
            let calls = args.calls(None, samples.len());
            ensure!(
                calls.second.is_none(),
                "whisper.cpp has no retry at the full context here"
            );
            let outcome = engine::whisper_cpp::transcribe(&run, &samples, &calls.first)?;
            (calls.length, outcome)
        }
        Engine::Rost => {
            let settings = engine::rost::Settings {
                isa: args.isa,
                diagnostics: args.diagnostics,
                audio_cache: args.audio_cache.context("rost requires --audio-cache")?,
                encoder_weights: args
                    .encoder_weights
                    .context("rost requires --encoder-weights")?,
            };
            let prompt = args.prompt.as_deref().context("rost requires --prompt")?;
            let prompt = roest::transcribe::raw_prompt(prompt)?;
            let calls = args.calls(prompt, samples.len());
            let outcome =
                engine::rost::transcribe(&run, &samples, settings, calls.first, calls.second)?;
            (calls.length, outcome)
        }
    };
    let text = outcome.text.as_ref().context("no passes")?;
    if args.show_text {
        say!("{text}")?;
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
        context: match args.context {
            ContextMode::Fit => "fit",
            ContextMode::Full => "full",
            ContextMode::FitThenFull => "fit-then-full",
        },
        margin: args.margin.get(),
        encoder_weights: args
            .encoder_weights
            .map(|w| crate::encode::weight_name(w.into())),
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
    let mode = match args.engine {
        Engine::Rost => "fixed-context",
        #[cfg(feature = "comparison")]
        Engine::WhisperCpp => "fixed-context-fresh-state",
    };
    cli::print(mode, &report, args.diagnostics, &outcome.traces)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use roest_whisper::{
        AverageLogProb, Cancel, Engine, EngineOptions, Entropy, KernelLevel, Recovery,
    };

    use super::*;

    /// `counting` is in the corpus to time the retries at higher temperatures. That holds only as
    /// long as the engine takes its text for a loop, and not by a hair: the recording it replaced
    /// was so near the threshold that a change of 1 in 32768 in the samples ended the retries.
    /// The bench itself does not fail when they end. An engine that is no longer fooled is no
    /// error, but then the retries need another recording.
    #[test]
    #[ignore = "needs models/stt/nb-whisper-small-q5_0.bin, which is not in the repository"]
    fn counting_is_decoded_again_by_a_clear_margin() {
        const MARGIN: f32 = 0.3;
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let samples = wav::read(&root.join("brokkr.d/speech/counting.wav")).expect("a recording");
        // The defaults of the bench, which a test in cli.rs keeps equal to the policy's.
        let options = policy::Policy {
            audio_context: AudioContext::Fixed(
                Window::Fit.fixed(policy::CONTEXT_MARGIN, samples.len()),
            ),
            ..Default::default()
        }
        .options();
        // Only the entropy can reject a text here, and it has to be this much lower. A beam that
        // is no loop goes before those that are, so all of them were.
        let mut strict = options.clone();
        let entropy = options.thresholds.entropy.get() - MARGIN;
        strict.thresholds.entropy = Entropy::new(entropy).expect("a threshold");
        strict.thresholds.avg_logprob = AverageLogProb::NEVER_SUSPECT;

        let best = KernelLevel::detect();
        for level in KernelLevel::ALL.into_iter().take_while(|&l| l <= best) {
            let engine = Engine::load(
                &crate::test_model(),
                &EngineOptions {
                    level: Some(level),
                    ..EngineOptions::default()
                },
            )
            .expect("a model");
            let windows = |options: &TranscribeOptions| {
                let options = engine.prepare_options(options.clone()).expect("options");
                let report = engine.transcribe(&samples, &options, Cancel::never());
                report.expect("a transcription").windows
            };
            let [window] = windows(&options)[..] else {
                panic!("{level:?}: more than one window");
            };
            assert_eq!(window.recovery, Recovery::NotAttempted, "{level:?}");
            assert!(window.fallbacks > 0, "{level:?}: the first text passed");
            // The lower threshold also applies to the retries, so what comes after the first
            // text may differ.
            let first = windows(&strict)[0];
            assert!(first.winning_temperature > 0.0, "{level:?}: too near");
        }
    }
}
