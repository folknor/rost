use anyhow::{Context, Result};
use rost_vad::{FRAME_SAMPLES, Silero, Stream};
use tracing::info;

use crate::config::VadConfig;

/// Voice activity detection on live audio, with some statistics in the log.
///
/// What the probabilities mean for a recording is up to `Endpointer`.
pub struct SileroVad {
    stream: Stream,
    /// Diagnostics: rolling stats since last info log.
    diag_max_prob: f32,
    diag_min_prob: f32,
    diag_frames: u32,
    diag_window: crate::DiagWindow,
}

/// Load the Silero VAD model file.
pub fn load(config: &VadConfig) -> Result<Silero> {
    let model_path = &config.model_path;
    info!("Loading Silero VAD model from {model_path}");
    let bytes = std::fs::read(model_path)
        .with_context(|| format!("Cannot read Silero VAD model {model_path}"))?;
    let silero =
        Silero::from_bytes(&bytes).with_context(|| format!("Cannot use {model_path} for VAD"))?;
    let file_fingerprint = rost_onnx::fnv1a(bytes);
    info!(file_fingerprint = %format_args!("{file_fingerprint:016x}"), "Silero VAD loaded");
    Ok(silero)
}

impl SileroVad {
    pub fn new(config: &VadConfig) -> Result<Self> {
        Ok(Self {
            stream: load(config)?.stream(),
            diag_max_prob: 0.0,
            diag_min_prob: 1.0,
            diag_frames: 0,
            diag_window: crate::DiagWindow::default(),
        })
    }

    /// Returns the probability (0.0-1.0) that the next frame is speech.
    ///
    /// Error recovery follows the contract of [`Stream::push`].
    pub fn process(&mut self, frame: &[f32; FRAME_SAMPLES]) -> rost_vad::Result<f32> {
        let result = self.stream.push(frame);
        if let Ok(prob) = result {
            self.diag_frames += 1;
            self.diag_max_prob = self.diag_max_prob.max(prob);
            self.diag_min_prob = self.diag_min_prob.min(prob);
        }
        if self.diag_window.advance(FRAME_SAMPLES) && self.diag_frames != 0 {
            info!(
                max_prob = self.diag_max_prob,
                min_prob = self.diag_min_prob,
                frames = self.diag_frames,
                window_samples = crate::DiagWindow::SAMPLES,
                "VAD diag"
            );
            self.diag_max_prob = 0.0;
            self.diag_min_prob = 1.0;
            self.diag_frames = 0;
        }
        result
    }

    /// Forget all earlier audio.
    pub fn reset(&mut self) {
        self.stream.reset();
        self.diag_window = crate::DiagWindow::default();
        self.diag_frames = 0;
        self.diag_min_prob = 1.0;
        self.diag_max_prob = 0.0;
    }
}

/// Run a few synthetic frames (silence, sine, noise) for sanity checking.
pub fn synthetic_probe(silero: &Silero) -> Result<()> {
    let silence = [0.0f32; FRAME_SAMPLES];
    let sine = std::array::from_fn(|i| {
        (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.5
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
