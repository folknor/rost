#![deny(clippy::print_stdout)]

//! The wake, submit and cancel words from the config, and their diagnostics in
//! the log.

use std::path::Path;

use anyhow::{Context, Result};
use roest::listen::{Observation, Role, WakeWords, Word};
use serde::Deserialize;
use tracing::{debug, info, warn};

use crate::config::{Probability, WakeWordConfig};

/// Load the shared models from the wake word's directory, then each word.
pub fn load(
    wake: &WakeWordConfig,
    submit: Option<&WakeWordConfig>,
    cancel: Option<&WakeWordConfig>,
) -> Result<WakeWords> {
    let extractor = crate::embedding::load(Path::new(&wake.models_dir))?;
    let wake = word(wake)?;
    let submit = submit.map(word).transpose()?;
    let cancel = cancel.map(word).transpose()?;
    Ok(WakeWords::new(extractor, wake, submit, cancel))
}

fn word(config: &WakeWordConfig) -> Result<Word> {
    let classifier_path = Path::new(&config.models_dir).join(format!("{}.onnx", config.model));
    let file = std::fs::read(&classifier_path)
        .with_context(|| format!("Cannot read {}", classifier_path.display()))?;
    let classifier = roest::wake::Classifier::read(&file)
        .with_context(|| format!("Cannot load {}", classifier_path.display()))?;
    let threshold = classifier_threshold(&classifier_path, config.threshold)?;
    // The threshold is a Probability, so always in range.
    let word = Word::new(config.model.clone(), classifier, threshold)?;

    info!(
        classifier_window = word.window(),
        threshold,
        model = &*config.model,
        "Wake word detector loaded"
    );
    Ok(word)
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

/// Inference failures in one diagnostic window.
#[derive(Debug, Default, Clone, Copy)]
pub struct WakeFaults {
    pub front_end: u32,
    pub wake: u32,
    pub submit: u32,
    pub cancel: u32,
}

/// Rolling stats of one word since its last `Wake word diag` line.
struct WordDiag {
    model: String,
    threshold: f32,
    max_conf: f32,
    classifications: u32,
    failures: u32,
    failed: bool,
}

impl WordDiag {
    fn log(&mut self, role: &str, peak: f32) -> u32 {
        debug!(
            role,
            model = %self.model,
            max_confidence = self.max_conf,
            max_audio_peak = peak,
            classifications = self.classifications,
            threshold = self.threshold,
            window_samples = crate::DiagWindow::SAMPLES,
            "Wake word diag"
        );
        let failures = self.failures;
        self.clear();
        failures
    }

    fn clear(&mut self) {
        self.max_conf = 0.0;
        self.classifications = 0;
        self.failures = 0;
    }
}

const ROLES: [Role; 3] = [Role::Wake, Role::Submit, Role::Cancel];

/// What the wake words observe, in the log: a `Wake word diag` line per word
/// every `DiagWindow` of audio, and the first of each run of failures.
pub struct WakeDiag {
    /// In the order of `ROLES`.
    words: [Option<WordDiag>; 3],
    window: crate::DiagWindow,
    peak: f32,
    front_end_failed: bool,
    /// Whether the front end failed on the audio not yet `Fed`.
    front_end_failed_now: bool,
    front_end_failures: u32,
}

impl WakeDiag {
    pub fn new(words: &WakeWords) -> Self {
        Self {
            words: ROLES.map(|role| {
                words.word(role).map(|word| WordDiag {
                    model: word.name().to_owned(),
                    threshold: word.threshold(),
                    max_conf: 0.0,
                    classifications: 0,
                    failures: 0,
                    failed: false,
                })
            }),
            window: crate::DiagWindow::default(),
            peak: 0.0,
            front_end_failed: false,
            front_end_failed_now: false,
            front_end_failures: 0,
        }
    }

    fn word(&mut self, role: Role) -> Option<&mut WordDiag> {
        let index = ROLES.iter().position(|&r| r == role)?;
        self.words[index].as_mut()
    }

    /// Log what deserves it. At the end of a diagnostic window, returns its
    /// failures if there were any.
    pub fn observe(&mut self, observation: Observation<'_>) -> Option<WakeFaults> {
        match observation {
            Observation::FrontEndFailed(e) => {
                self.front_end_failures += 1;
                self.front_end_failed_now = true;
                if !std::mem::replace(&mut self.front_end_failed, true) {
                    warn!(error = %format_args!("{e:#}"), "Wake word front end error");
                }
            }
            Observation::Score { role, score } => {
                let word = self.word(role)?;
                word.failed = false;
                word.classifications += 1;
                word.max_conf = word.max_conf.max(score.confidence);
                if score.rose {
                    debug!(
                        role = role.as_str(),
                        model = &*word.model,
                        confidence = score.confidence,
                        "Score rose across threshold"
                    );
                }
            }
            Observation::ClassifierFailed { role, error } => {
                let word = self.word(role)?;
                word.failures += 1;
                if !std::mem::replace(&mut word.failed, true) {
                    warn!(role = role.as_str(), model = %word.model, error = %format_args!("{error:#}"), "Classifier error");
                }
            }
            Observation::Fed { samples, peak } => return self.fed(samples, peak),
            Observation::Reset => self.reset(),
            _ => {}
        }
        None
    }

    fn fed(&mut self, samples: usize, peak: f32) -> Option<WakeFaults> {
        if !std::mem::take(&mut self.front_end_failed_now) {
            self.front_end_failed = false;
        }
        self.peak = self.peak.max(peak);
        if !self.window.advance(samples) {
            return None;
        }
        let peak = std::mem::take(&mut self.peak);
        let mut failures = [0; 3];
        for ((role, word), failures) in ROLES.iter().zip(&mut self.words).zip(&mut failures) {
            if let Some(word) = word {
                *failures = word.log(role.as_str(), peak);
            }
        }
        let [wake, submit, cancel] = failures;
        let faults = WakeFaults {
            front_end: std::mem::take(&mut self.front_end_failures),
            wake,
            submit,
            cancel,
        };
        (faults.front_end + faults.wake + faults.submit + faults.cancel > 0).then_some(faults)
    }

    fn reset(&mut self) {
        self.window = crate::DiagWindow::default();
        self.peak = 0.0;
        self.front_end_failed = false;
        self.front_end_failed_now = false;
        self.front_end_failures = 0;
        for word in self.words.iter_mut().flatten() {
            word.clear();
            word.failed = false;
        }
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
}
