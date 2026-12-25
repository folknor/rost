use anyhow::{Result, ensure};
use roest::audio::duration;
use roest::listen::{Roles, WordObservation};
use roest::live::{Source, Update};
use roest::vad::Frames;
use tracing::info;

use crate::{CHUNK_SAMPLES, config, listener, report, stt, vad, wakeword};

const WAKE_PROBE_PRINT_THRESHOLD: f32 = 0.01;

fn rms(samples: &[f32]) -> f64 {
    let energy = samples.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>();
    (energy / samples.len() as f64).sqrt()
}

fn mean(values: &[f32]) -> f64 {
    values.iter().copied().map(f64::from).sum::<f64>() / values.len() as f64
}

pub(crate) fn run_probe_vad(path: &std::path::Path, config: &config::VadConfig) -> Result<()> {
    let silero = vad::load(config)?;
    vad::synthetic_probe(&silero)?;
    let samples = roest::wav::read(path)?;
    let global_peak = samples.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    let global_rms = rms(&samples);
    info!(
        path = ?path,
        samples = samples.len(),
        global_peak,
        global_rms,
        "Loaded WAV"
    );
    let probs = silero.probabilities(&samples)?;
    let n = probs.len();
    let max = probs.iter().copied().fold(0.0f32, f32::max);
    let min = probs.iter().copied().fold(1.0f32, f32::min);
    let avg = mean(&probs);
    let max_idx = probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map_or(0, |(i, _)| i);
    let max_t = Frames::new(max_idx).duration().as_secs_f32();
    report::line(format_args!(
        "VAD frames={n} max={max:.4}@t={max_t:.2}s min={min:.4} avg={avg:.4}"
    ));
    // Show ALL high-ish frames
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.05 {
            let t = Frames::new(i).duration().as_secs_f32();
            report::line(format_args!("  [{i:4}] t={t:.2}s prob={p:.4}"));
        }
    }
    Ok(())
}

pub(crate) fn run_probe_wakeword(
    path: &std::path::Path,
    config: &config::WordsConfig,
) -> Result<()> {
    let samples = roest::wav::read(path)?;
    info!(
        path = ?path,
        samples = samples.len(),
        seconds = duration(samples.len()).as_secs_f32(),
        "Loaded WAV"
    );
    let mut words = wakeword::load(config)?;
    // Only it logs why an inference failed. The summary has just the counts.
    let mut diag = wakeword::WakeDiag::new(&words);
    let mut front_end_failures = 0usize;
    let mut stats = words.map(|_| wakeword::Stats::default());

    // Scores carry their own sample position, including inside a chunk.
    for chunk in samples.chunks(CHUNK_SAMPLES) {
        words.process(chunk, |_, observation| {
            for (at, role, score) in observation.scores() {
                let word = role.as_str();
                if score.rose || score.confidence.get() > WAKE_PROBE_PRINT_THRESHOLD {
                    let t = at.time().as_secs_f32();
                    let mark = if score.rose { "  <- rose" } else { "" };
                    report::line(format_args!(
                        "  t={t:6.2}s {word} confidence = {:.4}{mark}",
                        score.confidence.get()
                    ));
                }
            }
            match observation {
                WordObservation::Chunk {
                    classifications: Err(_),
                    ..
                } => front_end_failures += 1,
                WordObservation::Chunk {
                    classifications: Ok(results),
                    ..
                } => {
                    for result in results {
                        if let Some(stats) = stats.get_mut(result.role) {
                            stats.count(result);
                        }
                    }
                }
                WordObservation::Reset => {}
            }
            if let Some(faults) = diag.observe(observation) {
                faults.log();
            }
        });
    }
    wake_summary(front_end_failures, stats)
}

fn wake_summary(front_end_failures: usize, stats: Roles<Option<wakeword::Stats>>) -> Result<()> {
    report::line(format_args!("Front end failures: {front_end_failures}"));
    let mut missing = Vec::new();
    for (role, stats) in stats {
        let Some(stats) = stats else { continue };
        let word = role.as_str();
        report::line(format_args!("{word}: {stats}"));
        if stats.classifications == 0 {
            // A word is first scored when its window is full.
            let why = if front_end_failures + stats.failures > 0 {
                "inference failed"
            } else {
                "the recording is too short"
            };
            missing.push(format!("{word} ({why})"));
        }
    }
    ensure!(missing.is_empty(), "No score for {}", missing.join(", "));
    Ok(())
}

/// Every dictation in the file, as the microphone would have brought it.
pub(crate) fn run_probe_dictation(path: &std::path::Path, config: &config::Config) -> Result<()> {
    let samples = roest::wav::read(path)?;
    let listener = listener::new(&config.listen()?)?;
    let decoders = stt::decoders(config.stt()?, false)?;
    stt::run_file(
        Source::Listener(listener),
        decoders,
        &samples,
        |update| match update {
            Update::Started { id } => report::line(format_args!("dictation {id}: wake word")),
            Update::Cut { id, range, forced } => {
                let how = if forced {
                    "without a pause"
                } else {
                    "in a pause"
                };
                report::line(format_args!(
                    "dictation {id}: cut {how} at {:.2}s",
                    duration(range.end).as_secs_f32()
                ));
            }
            Update::Text { .. } => {}
            Update::Ended { id, reason } => {
                report::line(format_args!("dictation {id}: finished: {reason}"));
            }
            Update::Abandoned { id, reason } => {
                report::line(format_args!("dictation {id}: abandoned: {reason}"));
            }
            Update::Done { id, text, .. } => {
                for (i, piece) in text.pieces.iter().enumerate() {
                    report::line(format_args!("dictation {id}: piece {i}: {piece:?}"));
                }
                if text.has_text() {
                    let typed = text.render(stt::GAP_MARK);
                    report::line(format_args!("dictation {id}: typed: {typed:?}"));
                } else {
                    report::line(format_args!("dictation {id}: nothing to type"));
                }
            }
        },
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_configured_word_needs_a_score_even_if_another_succeeded() {
        let mut stats = Roles {
            wake: Some(wakeword::Stats {
                classifications: 1,
                ..Default::default()
            }),
            ..Roles::default()
        };
        assert!(wake_summary(1, stats).is_ok());
        stats.submit = Some(wakeword::Stats {
            failures: 1,
            ..Default::default()
        });
        let error = wake_summary(0, stats).expect_err("no submit score");
        assert_eq!(error.to_string(), "No score for submit (inference failed)");
        stats.submit = Some(wakeword::Stats::default());
        let error = wake_summary(0, stats).expect_err("no submit score");
        assert_eq!(
            error.to_string(),
            "No score for submit (the recording is too short)"
        );
    }

    #[test]
    fn full_scale_beyond_the_single_precision_integer_limit() {
        let values = vec![1.0; (1 << 24) + 512];
        assert_eq!(rms(&values).to_bits(), 1.0_f64.to_bits());
        assert_eq!(mean(&values).to_bits(), 1.0_f64.to_bits());
    }
}
