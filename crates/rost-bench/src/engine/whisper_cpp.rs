use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use roest_whisper::{
    AudioContext, BeamWidth, Thresholds, Timing, TranscribeOptions, WINDOW_POSITIONS, transcript,
};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use super::{Outcome, Run};

pub fn transcribe(args: &Run<'_>, samples: &[f32], options: &TranscribeOptions) -> Result<Outcome> {
    let params = parameters(options, args.threads.get().into())?;
    // Without this whisper.cpp logs to stderr.
    whisper_rs::install_logging_hooks();
    let start = Instant::now();
    let context = load(args.model)?;
    let load = start.elapsed();

    ensure!(
        usize::try_from(context.n_audio_ctx())? == WINDOW_POSITIONS.get(),
        "whisper.cpp comparison requires a standard 30 s audio window"
    );
    let mut outcome = Outcome {
        traces: Vec::new(),
        load,
        passes: Vec::new(),
        text: None,
        // whisper.cpp exposes the configured thread count through FullParams only.
        threads_used: None,
        work: None,
        build: format!(
            "whisper.cpp {}, {}",
            whisper_rs::WHISPER_CPP_VERSION,
            whisper_rs::print_system_info().trim()
        ),
    };
    for pass in 1..=args.passes.get() {
        let start = Instant::now();
        let mut state = context
            .create_state()
            .with_context(|| format!("pass {pass}: cannot create whisper.cpp state"))?;
        state
            .full(params.clone(), samples)
            .with_context(|| format!("pass {pass}: whisper.cpp transcription failed"))?;
        let segments = (0..state.full_n_segments())
            .map(|i| state.get_segment(i).context("a segment is missing"))
            .collect::<Result<Vec<_>>>()?;
        let texts = segments
            .iter()
            .map(|segment| Ok(segment.to_str_lossy()?))
            .collect::<Result<Vec<_>>>()?;
        // The rule rost's own text follows, so that the digests of the two can be compared.
        let text = transcript::join(texts);
        outcome.passes.push(start.elapsed());
        ensure!(
            *outcome.text.get_or_insert_with(|| text.clone()) == text,
            "pass {pass} produced different text than pass 1"
        );
    }
    Ok(outcome)
}

fn load(path: &Path) -> Result<WhisperContext> {
    WhisperContext::new_with_params(path, WhisperContextParameters::default())
        .with_context(|| format!("cannot load {}", path.display()))
}

fn parameters(options: &TranscribeOptions, threads: i32) -> Result<FullParams<'static, 'static>> {
    let TranscribeOptions {
        language,
        prompt,
        beam,
        audio_context,
        timing,
        suppress_non_speech,
        stop_on_repetition,
        fallback,
        thresholds:
            Thresholds {
                avg_logprob,
                no_speech_prob,
                entropy,
            },
    } = options;
    ensure!(prompt.is_none(), "whisper.cpp comparison takes no prompt");
    ensure!(
        timing.max_tokens().is_none(),
        "whisper.cpp has a per-segment token limit"
    );
    // Whisper.cpp uses native window advancement and entropy-based stopping.
    // This comparison keeps both engines' native behavior for these policies.
    ensure!(
        *timing == Timing::Recover && *stop_on_repetition,
        "whisper.cpp comparison requires the default recovery and repetition policies"
    );
    // Whisper.cpp takes only a fixed increment up to 1.0. Spell out the ladder it
    // reproduces so changes to the Rust defaults cannot silently time different retries.
    let increment = match fallback.as_slice() {
        [] => 0.0,
        [a, b, c, d, e]
            if [*a, *b, *c, *d, *e].map(f32::to_bits)
                == [0.2, 0.4, 0.6, 0.8, 1.0].map(f32::to_bits) =>
        {
            0.2
        }
        _ => anyhow::bail!("whisper.cpp comparison supports the 0.2 through 1.0 ladder"),
    };
    let mut params = FullParams::new(if *beam == BeamWidth::GREEDY {
        SamplingStrategy::Greedy { best_of: 1 }
    } else {
        SamplingStrategy::BeamSearch {
            beam_size: beam.get().into(),
            patience: -1.0,
        }
    });
    let AudioContext::Fixed(length) = audio_context else {
        anyhow::bail!("whisper.cpp comparison needs one fixed window size");
    };
    params.set_audio_ctx(i32::try_from(length.positions().get())?);
    // whisper.cpp hands this to ggml's BLAS backend too, which gives it to OpenBLAS.
    params.set_n_threads(threads);
    params.set_language(Some(language.code()));
    params.set_no_context(true);
    params.set_no_timestamps(!timing.timestamps());
    params.set_suppress_nst(*suppress_non_speech);
    params.set_temperature(0.0);
    params.set_temperature_inc(increment);
    params.set_logprob_thold(avg_logprob.get());
    params.set_no_speech_thold(no_speech_prob.get());
    params.set_entropy_thold(entropy.get());
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    Ok(params)
}

#[cfg(test)]
mod tests {
    use super::*;
    use roest::transcribe::policy;
    use roest_whisper::{SAMPLE_RATE, TemperatureLadder};

    #[test]
    fn comparison_accepts_the_current_policy_with_or_without_fallback() {
        let mut options = policy::Policy {
            audio_context: AudioContext::Fixed(
                crate::cli::Window::Fit.fixed(policy::CONTEXT_MARGIN, SAMPLE_RATE),
            ),
            ..Default::default()
        }
        .options();
        assert!(parameters(&options, 1).is_ok());
        options.fallback = TemperatureLadder::OFF;
        assert!(parameters(&options, 1).is_ok());
    }

    #[test]
    fn comparison_refuses_unsupported_policy_changes() {
        let defaults = TranscribeOptions::new(policy::LANGUAGE);
        for (options, field) in [
            (
                TranscribeOptions {
                    prompt: roest_whisper::Prompt::new("Oslo"),
                    ..defaults.clone()
                },
                "prompt",
            ),
            (
                TranscribeOptions {
                    timing: Timing::Timed {
                        max_tokens: std::num::NonZeroUsize::new(32),
                    },
                    ..defaults.clone()
                },
                "token limit",
            ),
            (
                TranscribeOptions {
                    timing: Timing::Timed { max_tokens: None },
                    ..defaults.clone()
                },
                "recovery",
            ),
            (
                TranscribeOptions {
                    stop_on_repetition: false,
                    ..defaults.clone()
                },
                "repetition",
            ),
            (
                TranscribeOptions {
                    fallback: TemperatureLadder::new(vec![0.3]).expect("temperature"),
                    ..defaults
                },
                "ladder",
            ),
        ] {
            let Err(error) = parameters(&options, 1) else {
                panic!("accepted unsupported {field}");
            };
            assert!(error.to_string().contains(field), "{error}");
        }
    }
}
