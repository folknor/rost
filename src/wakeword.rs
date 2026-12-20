use std::path::Path;

use anyhow::{Result, bail};
use ort::session::Session;
use ort::value::{Tensor, ValueType};
use tracing::{info, warn};

use crate::config::{Config, WakeWordConfig};
use crate::embedding::{EMBEDDING_DIM, Embedding, EmbeddingExtractor, load_session};

/// Which words were newly heard in a chunk of audio.
#[derive(Debug, Default, Clone, Copy)]
pub struct Heard {
    pub wake: bool,
    pub submit: bool,
    pub cancel: bool,
}

/// The wake, submit and cancel detectors, fed by one shared extractor.
///
/// All audio goes through here, whatever state the caller is in, and nothing
/// is reset between states. Filling an empty extractor and classifier window
/// takes about 2s, so a reset at each transition would make the next words
/// inaudible. The caller acts only on the words that matter in its state and
/// ignores the rest.
///
/// A word is heard when its score rises across the threshold. Hence a score
/// that was already high when the caller changed state does not count in the
/// new state. This does not exclude a phrase spoken just before the change
/// whose score first rises, or dips and rises again, just after it.
pub struct WakeWords {
    extractor: EmbeddingExtractor,
    wake: WakeWordDetector,
    submit: Option<WakeWordDetector>,
    cancel: Option<WakeWordDetector>,
}

impl WakeWords {
    pub fn new(config: &Config) -> Result<Self> {
        let load =
            |word: &Option<WakeWordConfig>| word.as_ref().map(WakeWordDetector::new).transpose();
        Ok(Self {
            extractor: EmbeddingExtractor::new(Path::new(&config.wake_word.models_dir))?,
            wake: WakeWordDetector::new(&config.wake_word)?,
            submit: load(&config.submit_word)?,
            cancel: load(&config.cancel_word)?,
        })
    }

    /// Forget all audio, for when the next does not follow the last, such as
    /// after losing the microphone. Not for changes of state, see above.
    pub fn reset(&mut self) {
        self.extractor.reset();
        self.wake.reset();
        for d in [&mut self.submit, &mut self.cancel].into_iter().flatten() {
            d.reset();
        }
    }

    /// Feed audio samples (16kHz mono f32) to every detector.
    ///
    /// Inference errors are logged. They clear whatever would otherwise span
    /// the gap, and count as nothing heard.
    pub fn process(&mut self, audio: &[f32]) -> Heard {
        let embeddings = match self.extractor.process(audio) {
            Ok(embeddings) => embeddings,
            Err(e) => {
                warn!("Wake word front end error: {e}");
                self.reset();
                return Heard::default();
            }
        };
        let peak = audio.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        let hear = |d: &mut WakeWordDetector| d.process(&embeddings, peak);
        Heard {
            wake: hear(&mut self.wake),
            submit: self.submit.as_mut().is_some_and(hear),
            cancel: self.cancel.as_mut().is_some_and(hear),
        }
    }
}

/// A classifier score, and whether it is the first of a run at or above the threshold.
#[derive(Debug, Clone, Copy)]
pub struct Score {
    pub confidence: f32,
    pub rose: bool,
}

/// Finds the moments a score goes from below the threshold to at or above it.
/// A high first score counts as a rise: it is the first evidence available.
#[derive(Default)]
struct RisingEdge {
    above: bool,
}

impl RisingEdge {
    fn update(&mut self, score: f32, threshold: f32) -> bool {
        let was_above = std::mem::replace(&mut self.above, score >= threshold);
        self.above && !was_above
    }
}

/// Stage 3 of the openWakeWord pipeline: a per-word ONNX classifier over the
/// latest embeddings from an `EmbeddingExtractor`.
pub struct WakeWordDetector {
    model: String,
    classifier: Session,
    /// Number of consecutive embeddings the classifier expects.
    classifier_window: usize,
    threshold: f32,
    embedding_buffer: Vec<f32>,
    edge: RisingEdge,
    /// Diagnostics: rolling stats since last info log.
    diag_max_conf: f32,
    diag_max_abs_audio: f32,
    diag_classifications: u32,
    diag_last_log: std::time::Instant,
}

impl WakeWordDetector {
    pub fn new(config: &WakeWordConfig) -> Result<Self> {
        let classifier_path = Path::new(&config.models_dir).join(format!("{}.onnx", config.model));
        let classifier = load_session(&classifier_path)?;

        // Derive classifier window from the model's input shape [1, N, 96].
        let classifier_window = classifier
            .inputs()
            .first()
            .and_then(|input| match input.dtype() {
                ValueType::Tensor { shape, .. } => {
                    shape.get(1).and_then(|&d| usize::try_from(d).ok())
                }
                _ => None,
            })
            .unwrap_or(16); // fallback: standard openWakeWord classifiers use 16

        info!(
            classifier_window,
            threshold = config.threshold,
            model = &*config.model,
            "Wake word detector loaded"
        );

        Ok(Self {
            model: config.model.clone(),
            classifier,
            classifier_window,
            threshold: config.threshold,
            embedding_buffer: Vec::with_capacity((classifier_window + 1) * EMBEDDING_DIM),
            edge: RisingEdge::default(),
            diag_max_conf: 0.0,
            diag_max_abs_audio: 0.0,
            diag_classifications: 0,
            diag_last_log: std::time::Instant::now(),
        })
    }

    /// Score every new embedding. Returns `true` if the score rose across the
    /// threshold at any of them.
    fn process(&mut self, embeddings: &[Embedding], audio_peak: f32) -> bool {
        self.diag_max_abs_audio = self.diag_max_abs_audio.max(audio_peak);
        let mut heard = false;

        for emb in embeddings {
            match self.score(emb) {
                Ok(Some(score)) => {
                    self.diag_classifications += 1;
                    self.diag_max_conf = self.diag_max_conf.max(score.confidence);
                    if score.rose {
                        info!(
                            model = &*self.model,
                            confidence = score.confidence,
                            "Score rose across threshold"
                        );
                        heard = true;
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    warn!("Classifier error in {}: {e}", self.model);
                    self.reset();
                }
            }
        }

        if self.diag_last_log.elapsed() >= std::time::Duration::from_secs(3) {
            info!(
                model = &*self.model,
                max_confidence = self.diag_max_conf,
                max_audio_peak = self.diag_max_abs_audio,
                classifications = self.diag_classifications,
                threshold = self.threshold,
                "Wake word diag (3s window)"
            );
            self.diag_max_conf = 0.0;
            self.diag_max_abs_audio = 0.0;
            self.diag_classifications = 0;
            self.diag_last_log = std::time::Instant::now();
        }

        heard
    }

    /// Add the next embedding and classify the latest window. `None` until
    /// the window is full.
    pub fn score(&mut self, embedding: &Embedding) -> Result<Option<Score>> {
        self.embedding_buffer.extend_from_slice(embedding);
        let window_len = self.classifier_window * EMBEDDING_DIM;
        let Some(excess) = self.embedding_buffer.len().checked_sub(window_len) else {
            return Ok(None);
        };
        self.embedding_buffer.drain(..excess);

        let confidence = self.classify()?;
        let rose = self.edge.update(confidence, self.threshold);
        Ok(Some(Score { confidence, rose }))
    }

    /// Forget all embeddings, for when the next one does not follow the last.
    fn reset(&mut self) {
        self.embedding_buffer.clear();
        self.edge = RisingEdge::default();
    }

    /// Run the classifier. Input [1, N, 96], output confidence.
    fn classify(&mut self) -> Result<f32> {
        let input_tensor = Tensor::from_array((
            [1usize, self.classifier_window, EMBEDDING_DIM],
            self.embedding_buffer.clone().into_boxed_slice(),
        ))
        .map_err(|e| anyhow::anyhow!("Failed to create classifier input tensor: {e}"))?;

        let outputs = self
            .classifier
            .run(ort::inputs![input_tensor])
            .map_err(|e| anyhow::anyhow!("Classifier inference failed: {e}"))?;

        let view = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract classifier tensor: {e}"))?;

        if view.is_empty() {
            bail!("Classifier returned no score");
        }
        Ok(view.iter().copied().fold(0.0f32, f32::max))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_fires_once_per_run_above_threshold() {
        let mut edge = RisingEdge::default();
        let scores = [0.1, 0.5, 0.9, 0.6, 0.4, 0.8, 0.8];
        let rises: Vec<bool> = scores.iter().map(|&s| edge.update(s, 0.5)).collect();
        assert_eq!(rises, [false, true, false, false, false, true, false]);
    }

    #[test]
    fn edge_fires_on_a_high_first_score() {
        assert!(RisingEdge::default().update(0.9, 0.5));
    }
}
