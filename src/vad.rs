use anyhow::{Context, Result};
use roest::vad::{FRAME_SAMPLES, Silero, Stream};
use tracing::info;

use crate::config::VadConfig;

/// Voice activity detection on live audio, with some statistics in the log.
///
/// What the probabilities mean for a recording is up to `Endpointer`.
pub struct SileroVad {
    stream: Stream,
    diag: VadDiag,
}

/// The `VAD diag` line: statistics of the frames scored in each window.
pub struct VadDiag {
    max_prob: f32,
    min_prob: f32,
    frames: u32,
    window: crate::DiagWindow,
}

impl Default for VadDiag {
    fn default() -> Self {
        Self {
            max_prob: 0.0,
            min_prob: 1.0,
            frames: 0,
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
        }
        if self.window.advance(FRAME_SAMPLES) && self.frames != 0 {
            info!(
                max_prob = self.max_prob,
                min_prob = self.min_prob,
                frames = self.frames,
                window_samples = crate::DiagWindow::SAMPLES,
                "VAD diag"
            );
            self.max_prob = 0.0;
            self.min_prob = 1.0;
            self.frames = 0;
        }
    }
}

/// Load the Silero VAD model file.
pub fn load(config: &VadConfig) -> Result<Silero> {
    let model_path = &config.model_path;
    info!("Loading Silero VAD model from {model_path}");
    let bytes = std::fs::read(model_path)
        .with_context(|| format!("Cannot read Silero VAD model {model_path}"))?;
    let silero =
        Silero::from_bytes(&bytes).with_context(|| format!("Cannot use {model_path} for VAD"))?;
    let file_fingerprint = roest::fnv1a(bytes);
    info!(file_fingerprint = %format_args!("{file_fingerprint:016x}"), "Silero VAD loaded");
    Ok(silero)
}

impl SileroVad {
    pub fn new(config: &VadConfig) -> Result<Self> {
        Ok(Self {
            stream: load(config)?.stream(),
            diag: VadDiag::default(),
        })
    }

    /// Returns the probability (0.0-1.0) that the next frame is speech.
    ///
    /// Error recovery follows the contract of [`Stream::push`].
    pub fn process(&mut self, frame: &[f32; FRAME_SAMPLES]) -> roest::vad::Result<f32> {
        let result = self.stream.push(frame);
        self.diag.frame(result.as_ref().ok().copied());
        result
    }

    /// Forget all earlier audio.
    pub fn reset(&mut self) {
        self.stream.reset();
        self.diag = VadDiag::default();
    }
}

/// Run a few synthetic frames (silence, sine, noise) for sanity checking.
pub fn synthetic_probe(silero: &Silero) -> Result<()> {
    let silence = [0.0f32; FRAME_SAMPLES];
    let sine = std::array::from_fn(|i| {
        (2.0 * std::f32::consts::PI * 440.0 * crate::seconds(i)).sin() * 0.5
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
