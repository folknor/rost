#![deny(clippy::print_stdout)]

//! The configured words and their diagnostics.

use anyhow::Result;
use roest::Probability;
use roest::listen::{Classification, Roles, WakeWords, Word, WordObservation, Words};
use roest::wake::{Classifier, FrontEnd, ThresholdSource};
use serde::{Deserialize, Deserializer};
use tracing::{debug, info, warn};

use crate::config::{WordConfig, WordsConfig};

pub fn load(config: &WordsConfig) -> Result<WakeWords> {
    info!(path = %config.models_dir.display(), "Loading embedding models");
    let front_end = FrontEnd::load(&config.models_dir)?;
    let load_word = |word| load_classifier(word, &config.models_dir);
    let words = Words {
        wake: load_word(&config.wake)?,
        submit: config.submit.as_ref().map(load_word).transpose()?,
        cancel: config.cancel.as_ref().map(load_word).transpose()?,
    };
    Ok(WakeWords::new(front_end, words))
}

fn load_classifier(config: &WordConfig, models_dir: &std::path::Path) -> Result<Word> {
    let path = config.path_in(models_dir);
    let classifier = Classifier::load(&path)?;
    let source = ThresholdSource::load(&path, config.threshold, manifest_cutoff)?;
    if let ThresholdSource::Manifest(cutoff) = source
        && let Some(configured) = config.threshold
        && configured != cutoff
    {
        warn!(
            manifest = %path.with_extension("json").display(),
            configured_threshold = configured.get(),
            probability_cutoff = cutoff.get(),
            "Manifest cutoff overrides configured word threshold"
        );
    }
    let word = Word::new(config.model.clone(), classifier, source.value());
    info!(
        classifier_window = word.window(),
        threshold = word.threshold().get(),
        model = &*config.model,
        path = %path.display(),
        "Wake word detector loaded"
    );
    Ok(word)
}

pub(crate) fn probability<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<Option<Probability>, D::Error> {
    Option::<f32>::deserialize(d)?
        .map(|p| {
            Probability::new(p)
                .ok_or_else(|| serde::de::Error::custom("expected a value between 0 and 1"))
        })
        .transpose()
}

fn manifest_cutoff(bytes: &[u8]) -> serde_json::Result<Option<Probability>> {
    // Sidecars can also contain metadata unrelated to the cutoff.
    #[derive(Deserialize)]
    struct Manifest {
        #[serde(default, deserialize_with = "probability")]
        probability_cutoff: Option<Probability>,
    }
    Ok(serde_json::from_slice::<Manifest>(bytes)?.probability_cutoff)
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
            threshold = self.threshold.get(),
            window_samples,
            "Wake word diag"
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
                self.front_end_failed = false;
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
    fn each_chunk_accounts_for_its_own_failures() {
        use roest::listen::Role;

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
    fn manifest_metadata_is_optional_and_cutoffs_are_checked() {
        let p = manifest_cutoff(br#"{"probability_cutoff":0.65,"model_name":"word"}"#)
            .expect("manifest");
        assert_eq!(p, Probability::new(0.65));
        assert_eq!(manifest_cutoff(b"{}").expect("empty manifest"), None);
        assert!(manifest_cutoff(br#"{"probability_cutoff":1.01}"#).is_err());
    }
}
