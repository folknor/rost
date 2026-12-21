use std::path::Path;
use std::time::{Duration, Instant};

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
    diag_last_log: Instant,
}

/// Load the Silero VAD model file.
pub fn load(config: &VadConfig) -> Result<Silero> {
    let model_path = &config.model_path;
    info!("Loading Silero VAD model from {model_path}");
    // Read errors already carry the path. Model validation errors lack it.
    let silero = match Silero::load(Path::new(model_path)) {
        Err(error @ rost_vad::Error::Io { .. }) => return Err(error.into()),
        result => result.with_context(|| format!("Cannot use {model_path} for VAD"))?,
    };
    info!("Silero VAD loaded");
    Ok(silero)
}

impl SileroVad {
    pub fn new(config: &VadConfig) -> Result<Self> {
        Ok(Self {
            stream: load(config)?.stream(),
            diag_max_prob: 0.0,
            diag_min_prob: 1.0,
            diag_frames: 0,
            diag_last_log: Instant::now(),
        })
    }

    /// Returns the probability (0.0-1.0) that the next frame is speech.
    ///
    /// Error recovery follows the contract of [`Stream::push`].
    pub fn process(&mut self, frame: &[f32; FRAME_SAMPLES]) -> rost_vad::Result<f32> {
        let prob = self.stream.push(frame)?;

        self.diag_frames += 1;
        self.diag_max_prob = self.diag_max_prob.max(prob);
        self.diag_min_prob = self.diag_min_prob.min(prob);
        if self.diag_last_log.elapsed() >= Duration::from_secs(3) {
            info!(
                max_prob = self.diag_max_prob,
                min_prob = self.diag_min_prob,
                frames = self.diag_frames,
                "VAD diag (3s window)"
            );
            self.diag_max_prob = 0.0;
            self.diag_min_prob = 1.0;
            self.diag_frames = 0;
            self.diag_last_log = Instant::now();
        }
        Ok(prob)
    }

    /// Forget all earlier audio.
    pub fn reset(&mut self) {
        self.stream.reset();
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
        info!("synthetic {label}: prob after 30 frames = {last:.4}");
    }
    Ok(())
}
