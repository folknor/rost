use std::num::NonZeroUsize;
use std::time::Instant;

use anyhow::{Result, ensure};
use roest::transcribe::policy;
use roest_whisper::{AudioContext, Cancel, EngineOptions, TranscribeOptions};

use super::{Outcome, Run};
use crate::cli::{self, Cache, Weights};

#[derive(Clone, Copy)]
pub struct Settings<'a> {
    pub audio_cache: Cache,
    pub prompt: &'a str,
    pub encoder_weights: Weights,
    pub retry_full: bool,
}

pub fn transcribe(
    args: &Run<'_>,
    samples: &[f32],
    config: Settings<'_>,
    mut options: TranscribeOptions,
) -> Result<Outcome> {
    options.prompt = config.prompt.to_owned();
    let start = Instant::now();
    let load_options = EngineOptions {
        audio_cache: config.audio_cache.into(),
        encoder_weights: config.encoder_weights.into(),
        threads: Some(NonZeroUsize::from(args.threads)),
        ..EngineOptions::default()
    };
    let engine = roest_whisper::Engine::load(args.model, &load_options)?;
    let load = start.elapsed();

    let full = engine.model().dims.audio_context;
    let audio_context = cli::positions(options.audio_context, samples.len(), full)?;
    options.audio_context = AudioContext::Positions(audio_context);
    // In fit-then-full, time both calls regardless of the text. Only the app filters the first
    // result and decides whether it warrants another attempt.
    let retry = config
        .retry_full
        .then(|| engine.prepare_options(policy::full_context_retry(&options)))
        .transpose()?;
    let options = engine.prepare_options(options)?;
    let mut outcome = Outcome {
        load,
        passes: Vec::new(),
        text: None,
        threads_used: Some(engine.compute().threads()),
        work: None,
        audio_context,
        build: crate::report::build(engine.compute().isa()),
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
