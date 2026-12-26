use anyhow::Result;
use roest::vad::{FRAME_SAMPLES, Silero};
use tracing::{debug, info};

use crate::config::VadConfig;

/// The `VAD diag` line: statistics of the frames scored in each window.
pub struct VadDiag {
    max_prob: f32,
    min_prob: f32,
    frames: usize,
    failures: usize,
    window: crate::DiagWindow,
}

impl Default for VadDiag {
    fn default() -> Self {
        Self {
            max_prob: 0.0,
            min_prob: 1.0,
            frames: 0,
            failures: 0,
            window: crate::DiagWindow::default(),
        }
    }
}

impl VadDiag {
    /// Count one frame, with its probability if the VAD scored it.
    pub fn frame(&mut self, probability: Option<f32>) {
        if let Some(prob) = probability {
            self.frames += 1;
            self.max_prob = self.max_prob.max(prob);
            self.min_prob = self.min_prob.min(prob);
        } else {
            self.failures += 1;
        }
        if self.window.advance(FRAME_SAMPLES) {
            self.flush();
        }
    }

    pub fn flush(&mut self) {
        let attempts = self.frames + self.failures;
        if attempts == 0 {
            return;
        }
        debug!(
            max_prob = (self.frames > 0).then_some(self.max_prob),
            min_prob = (self.frames > 0).then_some(self.min_prob),
            frames = self.frames,
            attempts,
            failed_frames = self.failures,
            window_samples = attempts * FRAME_SAMPLES,
            "VAD diag"
        );
        self.max_prob = 0.0;
        self.min_prob = 1.0;
        self.frames = 0;
        self.failures = 0;
    }
}

impl Drop for VadDiag {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Load the Silero VAD model file.
pub fn load(config: &VadConfig) -> Result<Silero> {
    let model_path = &config.model_path;
    info!(path = %roest::diagnostic::path(model_path), "Loading Silero VAD model");
    let silero = Silero::load(model_path)?;
    info!(file_fingerprint = %silero.file_fingerprint(), "Silero VAD loaded");
    Ok(silero)
}

/// Run a few synthetic frames (silence, sine, noise) for sanity checking.
pub fn synthetic_probe(silero: &Silero) -> Result<()> {
    const FRAMES: usize = 30;
    let silence = [0.0f32; FRAME_SAMPLES];
    let sine = std::array::from_fn(|i| {
        (2.0 * std::f32::consts::PI * 440.0 * (i as f32 / crate::SAMPLE_RATE as f32)).sin() * 0.5
    });
    let noise = std::array::from_fn(|i| {
        let x = (i as f32 * 12.9898).sin() * 43758.547;
        (x - x.floor()) * 0.6 - 0.3
    });
    for (label, frame) in [("silence", &silence), ("sine440", &sine), ("noise", &noise)] {
        let probabilities = silero.probabilities(&frame.repeat(FRAMES))?;
        let line = synthetic_line(label, &probabilities, FRAMES)?;
        crate::report::line(format_args!("{line}"));
        crate::report::check()?;
    }
    Ok(())
}

fn synthetic_line(label: &str, probabilities: &[f32], frames: usize) -> Result<String> {
    let Some(last) = probabilities
        .last()
        .filter(|_| probabilities.len() == frames)
    else {
        anyhow::bail!(
            "Expected {frames} scores for {label}, got {}",
            probabilities.len()
        );
    };
    Ok(format!(
        "Synthetic VAD {label} frames={frames} last={last:.4}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_output_requires_the_last_score() -> Result<()> {
        assert_eq!(
            synthetic_line("silence", &[0.5, 0.0], 2)?,
            "Synthetic VAD silence frames=2 last=0.0000"
        );
        assert!(synthetic_line("silence", &[], 2).is_err());
        assert!(synthetic_line("silence", &[0.5], 2).is_err());
        Ok(())
    }

    #[test]
    fn frame_statistics_are_debug_only() {
        let report = || {
            let mut diag = VadDiag::default();
            diag.frame(None);
            diag.frame(Some(0.5));
        };
        assert!(crate::sink::capture(tracing::Level::INFO, report).is_empty());
        let log = crate::sink::capture(tracing::Level::DEBUG, report);
        assert!(
            log.contains("VAD diag") && log.contains("failed_frames=1"),
            "{log}"
        );
    }

    #[test]
    fn failed_windows_close_and_partial_frames_are_counted_once() {
        let mut diag = VadDiag::default();
        for _ in 0..93 {
            diag.frame(None);
        }
        assert_eq!(diag.failures, 93);
        diag.frame(None);
        assert_eq!(diag.failures, 0);
        diag.frame(Some(0.5));
        diag.flush();
        assert_eq!(diag.frames, 0);
    }
}
