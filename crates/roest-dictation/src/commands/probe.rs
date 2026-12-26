use anyhow::{Result, ensure};
use roest::audio::duration;
use roest::listen::{Roles, WordObservation};
use roest::live::{Dropped, Kept, Snapshot, Source};
use roest::transcribe::{FinalText, PieceText};
use roest::vad::Frames;

use super::Presentation;
use crate::{CHUNK_SAMPLES, config, listener, report, stt, vad, wakeword};

// Keep weak signals visible even below the configured decision thresholds.
const VAD_PRINT_THRESHOLD: f32 = 0.05;
const WAKE_PROBE_PRINT_THRESHOLD: f32 = 0.01;

#[derive(Default)]
struct Level {
    peak: f32,
    energy: f64,
    count: usize,
}

impl Level {
    fn add(&mut self, samples: &[f32]) {
        for &sample in samples {
            self.peak = self.peak.max(sample.abs());
            self.energy += f64::from(sample).powi(2);
        }
        self.count += samples.len();
    }

    fn rms(&self) -> f64 {
        (self.energy / self.count as f64).sqrt()
    }
}

fn mean(values: &[f32]) -> f64 {
    values.iter().copied().map(f64::from).sum::<f64>() / values.len() as f64
}

pub(crate) fn run_probe_vad(path: &std::path::Path, config: &config::VadConfig) -> Result<()> {
    let silero = vad::load(config)?;
    vad::synthetic_probe(&silero)?;
    let mut reader = super::open_wav(path)?;
    let count = reader.remaining();
    let mut stream = silero.stream();
    let mut probs = Vec::with_capacity(count.div_ceil(CHUNK_SAMPLES));
    let mut level = Level::default();
    while reader.remaining() != 0 {
        // Only the last frame can be short. Its padding is for Silero alone.
        let mut frame = [0.0; CHUNK_SAMPLES];
        let n = reader.read_samples(&mut frame)?;
        level.add(&frame[..n]);
        probs.push(stream.push(&frame)?.get());
    }
    report::line(format_args!(
        "Audio peak={:.4} rms={:.4}",
        level.peak,
        level.rms()
    ));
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
        "VAD frames={n} max={max:.4}@frame_start={max_t:.3}s min={min:.4} avg={avg:.4}"
    ));
    report::check()?;
    for (i, &p) in probs.iter().enumerate() {
        if let Some(line) = vad_line(i, p, config.speech_threshold)? {
            report::line(format_args!("{line}"));
            report::check()?;
        }
    }
    Ok(())
}

fn vad_line(i: usize, p: f32, threshold: roest::vad::Threshold) -> Result<Option<String>> {
    let score = roest::Probability::new(p)
        .ok_or_else(|| anyhow::anyhow!("Invalid VAD score at frame {i}"))?;
    let verdict = threshold.verdict(roest::vad::Score::Heard(score));
    Ok(
        (p > VAD_PRINT_THRESHOLD || verdict == roest::vad::Verdict::Speech).then(|| {
            let t = Frames::new(i).duration().as_secs_f32();
            format!("  [{i:4}] frame_start={t:.3}s prob={p:.4} {verdict:?}")
        }),
    )
}

fn wake_line(at: std::time::Duration, word: &str, score: roest::wake::Score) -> Option<String> {
    let confidence = score.confidence.get();
    (score.rose || confidence > WAKE_PROBE_PRINT_THRESHOLD).then(|| {
        let t = at.as_secs_f32();
        let mark = if score.rose { "  <- rose" } else { "" };
        format!("  embedding_end={t:.3}s {word} confidence = {confidence:.4}{mark}")
    })
}

pub(crate) fn run_probe_wakeword(
    path: &std::path::Path,
    config: &config::WordsConfig,
) -> Result<()> {
    let mut reader = super::open_wav(path)?;
    let mut words = wakeword::load(config)?;
    // Only it logs why an inference failed. The summary has just the counts.
    let mut diag = wakeword::WakeDiag::new(&words);
    let mut front_end_failures = 0usize;
    let mut stats = words.map(|_| wakeword::Stats::default());

    // Scores carry their own sample position, including inside a chunk.
    while reader.remaining() != 0 {
        let mut frame = [0.0; CHUNK_SAMPLES];
        let n = reader.read_samples(&mut frame)?;
        let chunk = &frame[..n];
        words.process(chunk, |_, observation| {
            for (at, role, score) in observation.scores() {
                let word = role.as_str();
                if let Some(line) = wake_line(at.time(), word, score) {
                    report::line(format_args!("{line}"));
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
        report::check()?;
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

/// How a finished dictation is reported. What was said is only in it if asked
/// for, since the output of a probe is easily pasted somewhere.
fn finished(id: u64, text: &FinalText, show_text: bool) -> Vec<String> {
    if !show_text {
        let mut lines = vec![format!("dictation {id}: {} pieces", text.pieces.len())];
        lines.extend(
            text.failures()
                .map(|(i, error)| format!("dictation {id}: piece {i} failed: {error}")),
        );
        return lines;
    }
    let mut lines: Vec<_> = text
        .pieces
        .iter()
        .enumerate()
        .map(|(i, piece)| match piece {
            PieceText::Text(text) => format!("dictation {id}: piece {i}: Text({text:?})"),
            PieceText::Failed(error) => format!("dictation {id}: piece {i}: Failed({error:?})"),
        })
        .collect();
    lines.push(if let Some(typed) = super::to_type(text) {
        format!("dictation {id}: typed: {typed:?}")
    } else {
        format!("dictation {id}: nothing to type")
    });
    lines
}

/// Every dictation in the file, as the microphone would have brought it.
pub(crate) fn run_probe_dictation(
    path: &std::path::Path,
    show_text: bool,
    config: &config::Config,
) -> Result<()> {
    let reader = super::open_wav(path)?;
    // Nobody waits here to be told that the wake word can be heard.
    let (listener, _) = listener::new(&config.listen()?, || {})?;
    let decoders = stt::decoders(config.stt()?, false)?;
    let mut probe = Probe { show_text };
    stt::run_file(Source::Listener(listener), decoders, reader, |update| {
        probe.handle(&update);
    })
}

pub(super) struct Probe {
    pub(super) show_text: bool,
}

impl Presentation for Probe {
    fn started(&mut self, id: u64) {
        report::line(format_args!("dictation {id}: wake word"));
    }

    fn cut(&mut self, id: u64, end: usize, forced: bool) {
        let how = super::cut(forced);
        report::line(format_args!(
            "dictation {id}: cut {how} at dictation offset {:.3}s",
            duration(end).as_secs_f32()
        ));
    }

    fn ended(&mut self, id: u64, reason: Kept, _length: std::time::Duration) {
        report::line(format_args!("dictation {id}: finished: {reason}"));
    }

    fn abandoned(&mut self, id: u64, reason: Dropped) {
        report::line(format_args!("dictation {id}: abandoned: {reason}"));
    }

    fn done(&mut self, id: u64, text: &FinalText, _shown: Option<&Snapshot>) {
        for line in finished(id, text, self.show_text) {
            report::line(format_args!("{line}"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_lines_include_low_threshold_detections_without_logging() -> Result<()> {
        let threshold = roest::vad::Threshold::new(0.02)?;
        assert_eq!(vad_line(1, 0.01, threshold)?, None);
        assert_eq!(
            vad_line(1, 0.02, threshold)?.as_deref(),
            Some("  [   1] frame_start=0.032s prob=0.0200 Speech")
        );
        let score = roest::wake::Score {
            confidence: roest::Probability::new(0.005).expect("valid score"),
            rose: true,
        };
        assert_eq!(
            wake_line(std::time::Duration::from_millis(80), "wake", score).as_deref(),
            Some("  embedding_end=0.080s wake confidence = 0.0050  <- rose")
        );
        Ok(())
    }

    #[test]
    fn what_was_said_is_reported_only_when_asked_for() {
        use roest::roest_whisper::{Error, Frames};

        const MARKER: &str = "SPEECH_MARKER";
        let failure = PieceText::Failed(std::sync::Arc::new(Error::Scores {
            window_start: Frames::ZERO,
            step: 7,
            row: 2,
        }));
        for pieces in [
            vec![],
            vec![PieceText::Text(String::new())],
            vec![failure.clone()],
        ] {
            let empty = FinalText { pieces };
            assert_eq!(super::super::to_type(&empty), None);
            let lines = finished(3, &empty, true);
            assert_eq!(
                lines.last().expect("summary"),
                "dictation 3: nothing to type"
            );
        }
        let text = FinalText {
            pieces: vec![PieceText::Text(MARKER.into()), failure],
        };
        let hidden = finished(3, &text, false);
        assert_eq!(hidden[0], "dictation 3: 2 pieces");
        assert!(hidden[1].contains("piece 1 failed") && hidden[1].contains("step 7"));
        assert!(!hidden.concat().contains(MARKER));
        let shown = finished(3, &text, true);
        assert_eq!(shown.len(), 3);
        assert!(shown[0].contains(MARKER));
        assert_eq!(shown[2], format!("dictation 3: typed: \"{MARKER} [...]\""));
    }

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
        let mut level = Level::default();
        for chunk in values.chunks(CHUNK_SAMPLES) {
            level.add(chunk);
        }
        assert_eq!(level.rms().to_bits(), 1.0_f64.to_bits());
        assert_eq!(mean(&values).to_bits(), 1.0_f64.to_bits());
    }
}
