#![deny(clippy::print_stdout)]

//! The configured words and their diagnostics.

use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};
use roest::Probability;
use roest::diagnostic;
use roest::listen::{Classification, Role, Roles, WakeWords, Word, WordObservation};
use roest::wake::{Classifier, FrontEnd, ThresholdSource};
use serde::{Deserialize, Deserializer};
use tracing::{debug, info, warn};

use crate::config::{WordConfig, WordsConfig};

pub fn load(config: &WordsConfig) -> Result<WakeWords> {
    info!(path = %diagnostic::path(&config.models_dir), "Loading embedding models");
    let front_end = FrontEnd::load(&config.models_dir)?;
    let mut seen = BTreeMap::new();
    let words = config.classifiers().try_map(|role, word| {
        let path = word.path_in(&config.models_dir);
        if let Some(previous) = repeated_model(&mut seen, role, &path) {
            // Cancel wins over submit, so this pair would throw away every
            // dictation that the user asks to keep. Other pairs can make sense,
            // such as one word that both starts and ends a dictation.
            ensure!(
                (previous, role) != (Role::Submit, Role::Cancel),
                "[words.submit] and [words.cancel] use the same classifier, so submitting would \
                 always throw the dictation away"
            );
            warn!(
                role = role.as_str(),
                previous_role = previous.as_str(),
                path = %diagnostic::path(&path),
                "Two roles use the same classifier"
            );
        }
        load_classifier(role.as_str(), word, &path).with_context(|| {
            format!(
                "Failed to load [words.{}] from {}",
                role.as_str(),
                diagnostic::path(&path)
            )
        })
    })?;
    Ok(WakeWords::new(front_end, words))
}

fn repeated_model(
    seen: &mut BTreeMap<std::path::PathBuf, Role>,
    role: Role,
    path: &std::path::Path,
) -> Option<Role> {
    let identity = path.canonicalize().unwrap_or_else(|_| path.to_owned());
    seen.insert(identity, role)
}

fn load_classifier(role: &str, config: &WordConfig, path: &std::path::Path) -> Result<Word> {
    let classifier = Classifier::load(path)?;
    let (source, manifest) = ThresholdSource::load(path, config.threshold, manifest_cutoff)?;
    if let ThresholdSource::Manifest(cutoff) = source
        && let Some(configured) = config.threshold
        && configured != cutoff
    {
        warn!(
            role,
            manifest = %diagnostic::path(&manifest),
            configured_threshold = configured.get(),
            probability_cutoff = cutoff.get(),
            "Manifest cutoff overrides configured word threshold"
        );
    }
    let word = Word::new(config.model.clone(), classifier, source.value());
    info!(
        role,
        classifier_window = word.window(),
        threshold = word.threshold().get(),
        threshold_source = match source {
            ThresholdSource::Manifest(_) => "manifest",
            ThresholdSource::Configured(_) => "config",
            ThresholdSource::Default => "default",
        },
        manifest = %diagnostic::path(&manifest),
        model = &*config.model,
        path = %diagnostic::path(path),
        "Word detector loaded"
    );
    Ok(word)
}

pub(crate) fn probability<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<Option<Probability>, D::Error> {
    crate::config::unit_interval(d).map(Probability::new)
}

/// The cutoff at the top level of a classifier's JSON file.
///
/// Files published with community models hold other things too: author, model
/// name, and the settings of a microWakeWord model of the same name, whose own
/// cutoff is nested and does not apply to this classifier. All of that is
/// ignored. A cutoff that is there but unusable is an error, and so is a field
/// that looks like a misspelled one, or the configured threshold would be used
/// without a word.
fn manifest_cutoff(bytes: &[u8]) -> serde_json::Result<Option<Probability>> {
    #[derive(Deserialize)]
    struct Manifest {
        #[serde(default, deserialize_with = "probability")]
        probability_cutoff: Option<Probability>,
        #[serde(flatten)]
        others: BTreeMap<String, serde::de::IgnoredAny>,
    }
    let manifest: Manifest = serde_json::from_slice(bytes)?;
    let misspelled = |name: &&String| {
        let name = name.to_lowercase();
        name.starts_with("prob") || name.contains("cutoff") || name.contains("cut_off")
    };
    if let Some(name) = manifest.others.keys().find(misspelled) {
        return Err(serde::de::Error::custom(format!(
            "unknown field {name:?}, expected \"probability_cutoff\""
        )));
    }
    Ok(manifest.probability_cutoff)
}

#[derive(Clone, Copy, Default)]
pub struct Stats {
    pub classifications: usize,
    pub rises: usize,
    pub max: f32,
    pub failures: usize,
}

impl Stats {
    /// Count one attempt to classify, whether it gave a score or failed.
    pub fn count(&mut self, classification: &Classification) {
        match &classification.result {
            Ok(score) => {
                self.classifications += 1;
                self.rises += usize::from(score.rose);
                self.max = self.max.max(score.confidence.get());
            }
            Err(_) => self.failures += 1,
        }
    }
}

impl std::fmt::Display for Stats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} classifications, {} failures, {} rises",
            self.classifications, self.failures, self.rises
        )?;
        if self.classifications > 0 {
            write!(f, ", max confidence {:.4}", self.max)?;
        }
        Ok(())
    }
}

/// Inference failures in one diagnostic window.
pub struct WakeFaults {
    pub window_samples: usize,
    pub front_end: usize,
    pub words: Roles<usize>,
}

struct WordDiag {
    model: String,
    threshold: Probability,
    stats: Stats,
    failed: bool,
}

impl WordDiag {
    fn observe(&mut self, classification: &Classification) {
        let role = classification.role.as_str();
        self.stats.count(classification);
        match &classification.result {
            Ok(score) => {
                self.failed = false;
                if score.rose {
                    debug!(role, model = %self.model, confidence = score.confidence.get(), "Score rose across threshold");
                }
            }
            Err(error) => {
                if !std::mem::replace(&mut self.failed, true) {
                    warn!(role, model = %self.model, error = %format_args!("{error:#}"), "Classifier error");
                }
            }
        }
    }

    fn log(&mut self, role: &str, peak: f32, window_samples: usize) -> usize {
        debug!(
            role,
            model = %self.model,
            max_confidence = (self.stats.classifications > 0).then_some(self.stats.max),
            attempts = self.stats.classifications + self.stats.failures,
            failures = self.stats.failures,
            max_audio_peak = peak,
            classifications = self.stats.classifications,
            rises = self.stats.rises,
            threshold = self.threshold.get(),
            window_samples,
            "Word detector diag"
        );
        std::mem::take(&mut self.stats).failures
    }
}

/// One diagnostic line per word every window, and the first of each run of failures.
#[derive(Default)]
pub struct WakeDiag {
    words: Roles<Option<WordDiag>>,
    window: crate::DiagWindow,
    peak: f32,
    front_end_failed: bool,
    front_end_failures: usize,
    chunks: usize,
    window_samples: usize,
}

impl WakeDiag {
    pub fn new(words: &WakeWords) -> Self {
        Self {
            words: words.map(|word| WordDiag {
                model: word.name().to_owned(),
                threshold: word.threshold(),
                stats: Stats::default(),
                failed: false,
            }),
            // All of them by name: nothing can be moved out of a default that
            // logs when it is dropped.
            window: crate::DiagWindow::default(),
            peak: 0.0,
            front_end_failed: false,
            front_end_failures: 0,
            chunks: 0,
            window_samples: 0,
        }
    }

    /// At the end of a diagnostic window, return its failures if there were any.
    pub fn observe(&mut self, observation: WordObservation<'_>) -> Option<WakeFaults> {
        let (samples, peak, classifications) = match observation {
            WordObservation::Reset => {
                let faults = self.flush();
                self.reset();
                return faults;
            }
            WordObservation::Chunk {
                samples,
                peak,
                classifications,
            } => (samples, peak, classifications),
        };
        self.chunks += 1;
        self.window_samples += samples;
        match classifications {
            Err(e) => {
                self.front_end_failures += 1;
                if !std::mem::replace(&mut self.front_end_failed, true) {
                    warn!(error = %format_args!("{e:#}"), "Wake word front end error");
                }
            }
            Ok(results) => {
                // One call can give several observations. The sound between two bad
                // samples is no recovery, only a window that filled up again is.
                if !results.is_empty() {
                    self.front_end_failed = false;
                }
                for result in results {
                    if let Some(word) = self.words.get_mut(result.role) {
                        word.observe(result);
                    }
                }
            }
        }
        self.peak = self.peak.max(peak);
        if !self.window.advance(samples) {
            return None;
        }
        self.flush()
    }

    fn flush(&mut self) -> Option<WakeFaults> {
        if self.chunks == 0 {
            return None;
        }
        let window_samples = std::mem::take(&mut self.window_samples);
        let chunks = std::mem::take(&mut self.chunks);
        debug!(
            window_samples,
            chunks,
            front_end_failures = self.front_end_failures,
            "Wake word front end diag"
        );
        let peak = std::mem::take(&mut self.peak);
        let words = self.words.each_mut().map(|role, word| {
            word.as_mut()
                .map_or(0, |word| word.log(role.as_str(), peak, window_samples))
        });
        let front_end = std::mem::take(&mut self.front_end_failures);
        (front_end > 0 || words.into_iter().any(|(_, n)| n > 0)).then_some(WakeFaults {
            window_samples,
            front_end,
            words,
        })
    }

    fn reset(&mut self) {
        self.window = crate::DiagWindow::default();
        self.front_end_failed = false;
        for (_, word) in self.words.each_mut() {
            if let Some(word) = word {
                word.failed = false;
            }
        }
    }
}

impl Drop for WakeDiag {
    fn drop(&mut self) {
        if let Some(faults) = self.flush() {
            faults.log();
        }
    }
}

impl WakeFaults {
    pub fn log(self) {
        warn!(
            front_end_failures = self.front_end,
            wake_failures = self.words.wake,
            submit_failures = self.words.submit,
            cancel_failures = self.words.cancel,
            window_samples = self.window_samples,
            "Wake word inference failures in diagnostic window"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_models_include_relative_aliases() -> Result<()> {
        let folder = crate::test_folder()?;
        let path = folder.path().join("word.onnx");
        std::fs::write(&path, [])?;
        let mut seen = BTreeMap::new();
        assert_eq!(repeated_model(&mut seen, Role::Wake, &path), None);
        let alias = folder.path().join("./word.onnx");
        assert_eq!(
            repeated_model(&mut seen, Role::Submit, &alias),
            Some(Role::Wake)
        );
        assert_eq!(
            repeated_model(&mut seen, Role::Cancel, &path),
            Some(Role::Submit)
        );
        folder.close()?;
        Ok(())
    }

    #[test]
    fn each_chunk_accounts_for_its_own_failures() {
        let mut diag = WakeDiag::default();
        diag.words.cancel = Some(WordDiag {
            model: "cancel".into(),
            threshold: ThresholdSource::Default.value(),
            stats: Stats::default(),
            failed: false,
        });
        let error = || roest::wake::Error::from(std::io::Error::other("model"));
        assert!(
            diag.observe(WordObservation::Chunk {
                samples: 1,
                peak: 0.0,
                classifications: Err(&error()),
            })
            .is_none()
        );
        // Sound that gives no score yet does not end the run of failures.
        diag.observe(WordObservation::Chunk {
            samples: 0,
            peak: 0.0,
            classifications: Ok(&[]),
        });
        assert!(diag.front_end_failed);
        let faults = diag
            .observe(WordObservation::Chunk {
                samples: crate::DiagWindow::SAMPLES - 1,
                peak: 0.5,
                classifications: Ok(&[Classification {
                    role: Role::Cancel,
                    at: roest::audio::StreamPosition::new(1280),
                    result: Err(error()),
                }]),
            })
            .expect("both failures");
        assert!(!diag.front_end_failed);
        assert_eq!(faults.front_end, 1);
        assert_eq!(
            faults.words,
            Roles {
                cancel: 1,
                ..Roles::default()
            }
        );
        diag.observe(WordObservation::Chunk {
            samples: 128,
            peak: 0.0,
            classifications: Err(&error()),
        });
        let tail = diag
            .observe(WordObservation::Reset)
            .expect("partial window");
        assert_eq!(tail.window_samples, 128);
        assert_eq!(tail.front_end, 1);
        assert!(diag.flush().is_none());
        assert!(!diag.words.cancel.as_ref().expect("cancel").failed);
    }

    #[test]
    fn sidecar_path_precedence_and_errors() -> Result<()> {
        let folder = crate::test_folder()?;
        let model = folder.path().join("word.v2.onnx");
        let path = folder.path().join("word.v2.json");
        let configured = Probability::new(0.7).expect("configured");
        let load = |setting| ThresholdSource::load(&model, setting, manifest_cutoff);
        assert_eq!(load(None)?, (ThresholdSource::Default, path.clone()));
        // The second is as community models have it. Its cutoff is for another model.
        let community = r#"{"type": "micro", "wake_word": "word", "author": "someone",
            "model": "./word.tflite", "version": 1,
            "micro": {"probability_cutoff": 0.9, "sliding_window_average_size": 10}}"#;
        for json in ["{}", community] {
            std::fs::write(&path, json)?;
            assert_eq!(
                load(Some(configured))?,
                (ThresholdSource::Configured(configured), path.clone())
            );
        }
        for cutoff in [0.0, 0.65, 1.0] {
            let json = serde_json::json!({"probability_cutoff": cutoff, "model_name": "word"});
            std::fs::write(&path, json.to_string())?;
            let expected = ThresholdSource::Manifest(Probability::new(cutoff).expect("cutoff"));
            assert_eq!(load(Some(configured))?, (expected, path.clone()));
        }
        for invalid in [
            "{",
            r#"{"probabilty_cutoff":0.2}"#,
            r#"{"Cutoff":0.2, "author":"someone"}"#,
            r#"{"probability_cutoff":null}"#,
            r#"{"probability_cutoff":1.00000001}"#,
            r#"{"probability_cutoff":-1e-50}"#,
            r#"{"probability_cutoff":0,"probability_cutoff":1}"#,
        ] {
            std::fs::write(&path, invalid)?;
            let error = load(Some(configured)).expect_err(invalid);
            assert!(error.to_string().contains("word.v2.json"));
        }
        folder.close()?;
        Ok(())
    }
}
