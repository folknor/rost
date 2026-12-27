use std::num::NonZeroUsize;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use roest_whisper::{Cancel, EngineOptions, TranscribeOptions};

use super::{Outcome, Run};
use crate::cli::{Cache, Diagnostics, Weights};

#[derive(Clone, Copy)]
pub struct Settings {
    pub isa: Option<roest_whisper::KernelLevel>,
    pub diagnostics: Diagnostics,
    pub audio_cache: Cache,
    pub encoder_weights: Weights,
}

/// Each pass makes the call with `first`, and then the one with `second` if there is one. Both are
/// timed whatever the text. Deciding from the first whether to make the second is for
/// `roest::transcribe::Cleaner`, which this does not run.
pub fn transcribe(
    args: &Run<'_>,
    samples: &[f32],
    config: Settings,
    first: TranscribeOptions,
    second: Option<TranscribeOptions>,
) -> Result<Outcome> {
    let start = Instant::now();
    let load_options = EngineOptions {
        level: config.isa,
        audio_cache: config.audio_cache.into(),
        encoder_weights: config.encoder_weights.into(),
        threads: Some(NonZeroUsize::from(args.threads)),
        ..EngineOptions::default()
    };
    let engine = roest_whisper::Engine::load(args.model, &load_options)?;
    let load = start.elapsed();

    let first = engine.prepare_options(first)?;
    let second = second
        .map(|options| engine.prepare_options(options))
        .transpose()?;
    let mut outcome = Outcome {
        traces: Vec::new(),
        load,
        passes: Vec::new(),
        text: None,
        threads_used: Some(engine.threads()),
        work: None,
        build: crate::report::build(&engine),
    };
    let mut transcribe = |options: &roest_whisper::PreparedOptions| {
        if config.diagnostics == Diagnostics::Off {
            return engine.transcribe(samples, options, Cancel::never());
        }
        let (report, trace) =
            roest_whisper::bench::observe(config.diagnostics == Diagnostics::Trace, |cancel| {
                engine.transcribe(samples, options, cancel)
            });
        outcome.traces.push(trace);
        report
    };
    for pass in 1..=args.passes.get() {
        let start = Instant::now();
        let report = transcribe(&first).with_context(|| format!("pass {pass} failed"))?;
        let mut text = report.transcript.text();
        let mut work = report.work();
        if let Some(second) = &second {
            let report = transcribe(second)
                .with_context(|| format!("the full-context call of pass {pass} failed"))?;
            text.push('\n');
            text.push_str(&report.transcript.text());
            work += report.work();
        }
        outcome.passes.push(start.elapsed());
        ensure!(
            *outcome.work.get_or_insert(work) == work,
            "pass {pass} took different work than pass 1"
        );
        ensure!(
            outcome.text.get_or_insert_with(|| text.clone()) == &text,
            "pass {pass} produced different text than pass 1"
        );
    }
    Ok(outcome)
}
