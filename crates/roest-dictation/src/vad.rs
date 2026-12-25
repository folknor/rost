use anyhow::Result;
use roest::vad::{FRAME_SAMPLES, Silero};
use tracing::info;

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
        info!(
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
    info!(path = %model_path.display(), "Loading Silero VAD model");
    let silero = Silero::load(model_path)?;
    let file_fingerprint = silero.file_fingerprint();
    info!(file_fingerprint = %format_args!("{file_fingerprint:016x}"), "Silero VAD loaded");
    Ok(silero)
}

/// Run a few synthetic frames (silence, sine, noise) for sanity checking.
pub fn synthetic_probe(silero: &Silero) -> Result<()> {
    let silence = [0.0f32; FRAME_SAMPLES];
    let sine = std::array::from_fn(|i| {
        (2.0 * std::f32::consts::PI * 440.0 * (i as f32 / crate::SAMPLE_RATE as f32)).sin() * 0.5
    });
    let noise = std::array::from_fn(|i| {
        let x = (i as f32 * 12.9898).sin() * 43758.547;
        (x - x.floor()) * 0.6 - 0.3
    });
    for (label, frame) in [("silence", &silence), ("sine440", &sine), ("noise", &noise)] {
        let probabilities = silero.probabilities(&frame.repeat(30))?;
        let last = probabilities.last().copied().unwrap_or_default();
        info!(
            label,
            probability = last,
            frames = 30,
            "Synthetic VAD probe"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
