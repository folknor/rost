use anyhow::Result;
use roest::audio::duration;
use roest::live::{Source, Update};
use roest::vad::Frames;
use tracing::info;

use crate::{CHUNK_SAMPLES, config, listener, report, stt, vad, wakeword};

const WAKE_PROBE_PRINT_THRESHOLD: f32 = 0.01;

pub(crate) fn run_probe_vad(path: &std::path::Path, config: &config::VadConfig) -> Result<()> {
    let silero = vad::load(config)?;
    vad::synthetic_probe(&silero)?;
    let samples = roest::wav::read(path)?;
    let global_peak = samples.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    let global_rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt();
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
    let avg = if n > 0 {
        probs.iter().sum::<f32>() / n as f32
    } else {
        0.0
    };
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
    config: &config::WakeConfig<'_>,
) -> Result<()> {
    let samples = roest::wav::read(path)?;
    info!(
        path = ?path,
        samples = samples.len(),
        seconds = duration(samples.len()).as_secs_f32(),
        "Loaded WAV"
    );
    let mut words = wakeword::load(config)?;
    let mut diag = wakeword::WakeDiag::new(&words);
    let mut stats = words.map(|_| wakeword::Stats::default());

    // Scores carry their own sample position, including inside a chunk.
    for chunk in samples.chunks(CHUNK_SAMPLES) {
        words.process(chunk, |_, observation| {
            for (at, role, score) in observation.scores() {
                let word = role.as_str();
                if let Some(stats) = stats.get_mut(role) {
                    stats.add(score);
                }
                if score.rose || score.confidence.get() > WAKE_PROBE_PRINT_THRESHOLD {
                    let t = at.time().as_secs_f32();
                    let mark = if score.rose { "  <- rose" } else { "" };
                    report::line(format_args!(
                        "  t={t:6.2}s {word} confidence = {:.4}{mark}",
                        score.confidence.get()
                    ));
                }
            }
            // The probe never logged the failure totals of a window.
            diag.observe(observation);
        });
    }
    for (role, stats) in stats {
        let word = role.as_str();
        if let Some(wakeword::Stats {
            classifications,
            rises,
            max,
        }) = stats
        {
            report::line(format_args!(
                "{word}: {classifications} classifications, max confidence {max:.4}, {rises} rises"
            ));
        }
    }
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
    use crate::{SAMPLE_RATE, env};
    use std::path::PathBuf;

    #[test]
    #[ignore = "requires the installed wake models"]
    fn wake_probe_scores_and_times_survive_rechunking() -> Result<()> {
        let models = env::var("ROST_TEST_WAKE_MODEL_DIR").map_or_else(
            || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/wake_word"),
            PathBuf::from,
        );
        let config = config::WakeWordConfig {
            model: "hey_jarvis_v0.1".into(),
            models_dir: models,
            threshold: None,
        };
        let samples: Vec<_> = (0..4 * SAMPLE_RATE)
            .map(|i| 0.5 * (i as f32 * 0.1).sin())
            .collect();
        let scores = |size| -> Result<Vec<_>> {
            let mut words = wakeword::load(&config::WakeConfig {
                wake: &config,
                submit: None,
                cancel: None,
            })?;
            let mut scores = Vec::new();
            for chunk in samples.chunks(size) {
                words.process(chunk, |_, observation| {
                    for (at, _, score) in observation.scores() {
                        scores.push((at, score.confidence.get().to_bits(), score.rose));
                    }
                });
            }
            Ok(scores)
        };
        let captured = scores(CHUNK_SAMPLES)?;
        assert!(!captured.is_empty());
        assert_eq!(captured, scores(160)?);
        Ok(())
    }
}
