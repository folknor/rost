#![deny(clippy::print_stdout)]

use std::path::Path;

use anyhow::{Context, Result};
use roest::wake::Classifier;
use serde::Deserialize;
use tracing::{debug, info, warn};

use crate::config::{Probability, WakeWordConfig};
use crate::embedding::{EMBEDDING_DIM, Embedding, EmbeddingExtractor};

/// Which words were newly heard in a chunk of audio.
#[derive(Debug, Default, Clone, Copy)]
pub struct Heard {
    pub wake: bool,
    pub submit: bool,
    pub cancel: bool,
    pub faults: Option<WakeFaults>,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct WakeFaults {
    pub front_end: u32,
    pub wake: u32,
    pub submit: u32,
    pub cancel: u32,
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
    diag_window: crate::DiagWindow,
    diag_peak: f32,
    front_end_failed: bool,
    front_end_failures: u32,
}

impl WakeWords {
    pub fn new(
        wake: &WakeWordConfig,
        submit: Option<&WakeWordConfig>,
        cancel: Option<&WakeWordConfig>,
    ) -> Result<Self> {
        let load = |word: Option<&WakeWordConfig>| word.map(WakeWordDetector::new).transpose();
        Ok(Self {
            extractor: EmbeddingExtractor::new(Path::new(&wake.models_dir))?,
            wake: WakeWordDetector::new(wake)?,
            submit: load(submit)?,
            cancel: load(cancel)?,
            diag_window: crate::DiagWindow::default(),
            diag_peak: 0.0,
            front_end_failed: false,
            front_end_failures: 0,
        })
    }

    /// Forget all audio, for when the next does not follow the last, such as
    /// after losing the microphone. Not for changes of state, see above.
    pub fn reset(&mut self) {
        self.extractor.reset();
        self.diag_window = crate::DiagWindow::default();
        self.diag_peak = 0.0;
        self.front_end_failed = false;
        self.front_end_failures = 0;
        for detector in std::iter::once(&mut self.wake)
            .chain(self.submit.as_mut())
            .chain(self.cancel.as_mut())
        {
            detector.clear_diagnostics();
            detector.failed = false;
        }
        self.reset_classifiers();
    }

    fn reset_classifiers(&mut self) {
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
        self.observe_scores(audio, |_, _| {})
    }

    /// Report each classifier score with its wake, submit or cancel role.
    pub fn observe_scores(
        &mut self,
        audio: &[f32],
        mut observe: impl FnMut(&'static str, Score),
    ) -> Heard {
        let embeddings = match self.extractor.process(audio) {
            Ok(embeddings) => {
                self.front_end_failed = false;
                embeddings
            }
            Err(e) => {
                self.front_end_failures += 1;
                if !std::mem::replace(&mut self.front_end_failed, true) {
                    warn!(error = %format_args!("{e:#}"), "Wake word front end error");
                }
                self.reset_classifiers();
                Vec::new()
            }
        };
        self.diag_peak = audio.iter().fold(self.diag_peak, |m, &s| m.max(s.abs()));
        let mut hear = |name, d: &mut WakeWordDetector| {
            d.process(&embeddings, name, |score| observe(name, score))
        };
        let mut heard = Heard {
            wake: hear("wake", &mut self.wake),
            submit: self.submit.as_mut().is_some_and(|d| hear("submit", d)),
            cancel: self.cancel.as_mut().is_some_and(|d| hear("cancel", d)),
            faults: None,
        };
        if self.diag_window.advance(audio.len()) {
            let peak = std::mem::take(&mut self.diag_peak);
            let faults = WakeFaults {
                front_end: std::mem::take(&mut self.front_end_failures),
                wake: self.wake.log_diagnostics("wake", peak),
                submit: self
                    .submit
                    .as_mut()
                    .map_or(0, |d| d.log_diagnostics("submit", peak)),
                cancel: self
                    .cancel
                    .as_mut()
                    .map_or(0, |d| d.log_diagnostics("cancel", peak)),
            };
            if faults.front_end + faults.wake + faults.submit + faults.cancel > 0 {
                heard.faults = Some(faults);
            }
        }
        heard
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
struct WakeWordDetector {
    model: String,
    classifier: Classifier,
    /// Number of consecutive embeddings the classifier expects.
    classifier_window: usize,
    threshold: f32,
    embedding_buffer: Vec<f32>,
    edge: RisingEdge,
    /// Diagnostics: rolling stats since last info log.
    diag_max_conf: f32,
    diag_classifications: u32,
    diag_failures: u32,
    frames_seen: usize,
    failed: bool,
}

// OpenWakeWord sidecars can also contain metadata unrelated to the cutoff.
#[derive(Default, Deserialize)]
struct ClassifierManifest {
    probability_cutoff: Option<Probability>,
}

fn classifier_threshold(classifier_path: &Path, configured: Option<Probability>) -> Result<f32> {
    let path = classifier_path.with_extension("json");
    let contents = match std::fs::read(&path) {
        Ok(contents) => contents,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(ClassifierManifest::default().threshold(configured, &path));
        }
        Err(err) => return Err(err).with_context(|| format!("Cannot read {}", path.display())),
    };
    let manifest: ClassifierManifest = serde_json::from_slice(&contents)
        .with_context(|| format!("Cannot parse {}", path.display()))?;
    Ok(manifest.threshold(configured, &path))
}

impl ClassifierManifest {
    fn threshold(&self, configured: Option<Probability>, path: &Path) -> f32 {
        if let Some(cutoff) = self.probability_cutoff {
            if let Some(configured) = configured
                && configured != cutoff
            {
                warn!(
                    manifest = %path.display(),
                    configured_threshold = configured.get(),
                    probability_cutoff = cutoff.get(),
                    "Manifest cutoff overrides configured word threshold"
                );
            }
            return cutoff.get();
        }
        configured.map_or(0.5, Probability::get)
    }
}

impl WakeWordDetector {
    fn new(config: &WakeWordConfig) -> Result<Self> {
        let classifier_path = Path::new(&config.models_dir).join(format!("{}.onnx", config.model));
        let file = std::fs::read(&classifier_path)
            .with_context(|| format!("Cannot read {}", classifier_path.display()))?;
        let classifier = Classifier::read(&file)
            .with_context(|| format!("Cannot load {}", classifier_path.display()))?;
        let classifier_window = classifier.window();
        let threshold = classifier_threshold(&classifier_path, config.threshold)?;

        info!(
            classifier_window,
            threshold,
            model = &*config.model,
            "Wake word detector loaded"
        );

        Ok(Self {
            model: config.model.clone(),
            classifier,
            classifier_window,
            threshold,
            embedding_buffer: Vec::with_capacity((classifier_window + 1) * EMBEDDING_DIM),
            edge: RisingEdge::default(),
            diag_max_conf: 0.0,
            diag_classifications: 0,
            diag_failures: 0,
            frames_seen: 0,
            failed: false,
        })
    }

    /// Score every new embedding. Returns `true` if the score rose across the
    /// threshold at any of them.
    fn process(
        &mut self,
        embeddings: &[Embedding],
        role: &str,
        mut observe: impl FnMut(Score),
    ) -> bool {
        let mut heard = false;

        for emb in embeddings {
            match self.score(emb) {
                Ok(Some(score)) => {
                    self.failed = false;
                    observe(score);
                    self.diag_classifications += 1;
                    self.diag_max_conf = self.diag_max_conf.max(score.confidence);
                    if score.rose {
                        debug!(
                            role,
                            model = &*self.model,
                            confidence = score.confidence,
                            "Score rose across threshold"
                        );
                        heard = true;
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    self.diag_failures += 1;
                    // The other classifiers still have valid embeddings.
                    if !std::mem::replace(&mut self.failed, true) {
                        warn!(role, model = %self.model, error = %format_args!("{e:#}"), "Classifier error");
                    }
                    self.reset();
                }
            }
        }

        heard
    }

    fn log_diagnostics(&mut self, role: &str, peak: f32) -> u32 {
        debug!(
            role,
            model = %self.model,
            max_confidence = self.diag_max_conf,
            max_audio_peak = peak,
            classifications = self.diag_classifications,
            threshold = self.threshold,
            window_samples = crate::DiagWindow::SAMPLES,
            "Wake word diag"
        );
        let failures = self.diag_failures;
        self.clear_diagnostics();
        failures
    }

    fn clear_diagnostics(&mut self) {
        self.diag_max_conf = 0.0;
        self.diag_classifications = 0;
        self.diag_failures = 0;
    }

    /// Add the next embedding and classify the latest window. `None` until
    /// the window is full.
    fn score(&mut self, embedding: &Embedding) -> Result<Option<Score>> {
        self.frames_seen += 1;
        self.embedding_buffer.extend_from_slice(embedding);
        let window_len = self.classifier_window * EMBEDDING_DIM;
        let Some(excess) = self.embedding_buffer.len().checked_sub(window_len) else {
            return Ok(None);
        };
        self.embedding_buffer.drain(..excess);

        let confidence = self
            .classifier
            .score(&self.embedding_buffer)
            .with_context(|| {
                let first_frame = self.frames_seen - self.classifier_window;
                format!("Classifier window starts at embedding frame {first_frame} since reset")
            })?;
        let rose = self.edge.update(confidence, self.threshold);
        Ok(Some(Score { confidence, rose }))
    }

    /// Forget all embeddings, for when the next one does not follow the last.
    fn reset(&mut self) {
        self.frames_seen = 0;
        self.embedding_buffer.clear();
        self.edge = RisingEdge::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_cutoff_overrides_only_when_present() {
        let config: WakeWordConfig =
            toml::from_str("model = 'word'\nthreshold = 0.7").expect("word config");
        let manifest: ClassifierManifest =
            serde_json::from_str(r#"{"probability_cutoff":0.65,"model_name":"word"}"#)
                .expect("manifest");
        let path = Path::new("word.json");
        assert_eq!(manifest.threshold(config.threshold, path), 0.65);
        assert_eq!(manifest.threshold(None, path), 0.65);
        let empty = ClassifierManifest::default();
        assert_eq!(empty.threshold(config.threshold, path), 0.7);
        assert_eq!(empty.threshold(None, path), 0.5);
    }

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
