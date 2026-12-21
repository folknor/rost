use crate::error::{Context, Result, ensure};
use crate::listen::embedding::{EMBEDDING_DIM, Embedding, EmbeddingExtractor};
use crate::listen::{Observation, Role};
use crate::wake::Classifier;

/// Which words were newly heard in a chunk of audio.
#[derive(Debug, Default, Clone, Copy)]
pub struct Heard {
    pub wake: bool,
    pub submit: bool,
    pub cancel: bool,
}

/// One openWakeWord classifier and the score at which its word is heard.
pub struct Word {
    name: String,
    classifier: Classifier,
    threshold: f32,
}

impl Word {
    /// Load a classifier from the contents of its ONNX file. `name` is only
    /// for diagnostics. `threshold` is between 0 and 1.
    pub fn from_bytes(name: impl Into<String>, classifier: &[u8], threshold: f32) -> Result<Self> {
        Self::new(name, Classifier::read(classifier)?, threshold)
    }

    /// Use a classifier already read, for a caller that needs its errors
    /// before it knows the threshold.
    pub fn new(name: impl Into<String>, classifier: Classifier, threshold: f32) -> Result<Self> {
        ensure!(
            (0.0..=1.0).contains(&threshold),
            "word threshold {threshold} is not between 0 and 1"
        );
        Ok(Self {
            name: name.into(),
            classifier,
            threshold,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Number of consecutive embeddings the classifier scores at a time.
    pub fn window(&self) -> usize {
        self.classifier.window()
    }

    pub fn threshold(&self) -> f32 {
        self.threshold
    }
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
    wake: Detector,
    submit: Option<Detector>,
    cancel: Option<Detector>,
    /// Samples given to [`Self::process`].
    fed: u64,
    /// [`Self::reset`] ran, and the observer has not been told yet.
    was_reset: bool,
}

impl WakeWords {
    pub fn new(
        extractor: EmbeddingExtractor,
        wake: Word,
        submit: Option<Word>,
        cancel: Option<Word>,
    ) -> Self {
        Self {
            extractor,
            wake: Detector::new(wake),
            submit: submit.map(Detector::new),
            cancel: cancel.map(Detector::new),
            fed: 0,
            was_reset: false,
        }
    }

    /// The word for a role, if there is one.
    pub fn word(&self, role: Role) -> Option<&Word> {
        match role {
            Role::Wake => Some(&self.wake.word),
            Role::Submit => self.submit.as_ref().map(|d| &d.word),
            Role::Cancel => self.cancel.as_ref().map(|d| &d.word),
        }
    }

    /// Forget all audio, for when the next does not follow the last, such as
    /// after losing the microphone. Not for changes of state, see above. The
    /// next call to [`Self::process`] reports [`Observation::Reset`] first.
    pub fn reset(&mut self) {
        self.extractor.reset();
        self.reset_classifiers();
        self.was_reset = true;
    }

    /// The caller has reported the reset itself.
    #[cfg(feature = "live")]
    pub(crate) fn reset_reported(&mut self) {
        self.was_reset = false;
    }

    fn reset_classifiers(&mut self) {
        self.wake.reset();
        for d in [&mut self.submit, &mut self.cancel].into_iter().flatten() {
            d.reset();
        }
    }

    /// Feed audio samples (16kHz mono f32) to every detector, and report
    /// each score and failure to `observe`, with the samples fed so far.
    ///
    /// An inference error clears whatever would otherwise span the gap, and
    /// counts as nothing heard.
    pub fn process(
        &mut self,
        audio: &[f32],
        mut observe: impl FnMut(u64, Observation<'_>),
    ) -> Heard {
        self.fed += audio.len() as u64;
        self.hear(audio, self.fed, &mut observe)
    }

    /// Report each classifier score with its wake, submit or cancel role.
    pub fn observe_scores(&mut self, audio: &[f32], mut observe: impl FnMut(Role, Score)) -> Heard {
        self.process(audio, |_, observation| {
            if let Observation::Score { role, score } = observation {
                observe(role, score);
            }
        })
    }

    /// [`Self::process`] with the position given by the caller.
    pub(crate) fn hear(
        &mut self,
        audio: &[f32],
        at: u64,
        observe: &mut impl FnMut(u64, Observation<'_>),
    ) -> Heard {
        if std::mem::take(&mut self.was_reset) {
            observe(at - audio.len() as u64, Observation::Reset);
        }
        let embeddings: Vec<(u64, Embedding)> = match self.extractor.process_timed(audio) {
            Ok(embeddings) => embeddings
                .into_iter()
                .map(|(after, embedding)| (at - after as u64, embedding))
                .collect(),
            Err(e) => {
                observe(at, Observation::FrontEndFailed(&e));
                self.reset_classifiers();
                Vec::new()
            }
        };
        let mut hear = |role, d: &mut Detector| d.process(&embeddings, role, &mut *observe);
        let heard = Heard {
            wake: hear(Role::Wake, &mut self.wake),
            submit: self.submit.as_mut().is_some_and(|d| hear(Role::Submit, d)),
            cancel: self.cancel.as_mut().is_some_and(|d| hear(Role::Cancel, d)),
        };
        let peak = audio.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        observe(
            at,
            Observation::Fed {
                samples: audio.len(),
                peak,
            },
        );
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
struct Detector {
    word: Word,
    /// Number of consecutive embeddings the classifier expects.
    classifier_window: usize,
    embedding_buffer: Vec<f32>,
    edge: RisingEdge,
    frames_seen: usize,
}

impl Detector {
    fn new(word: Word) -> Self {
        let classifier_window = word.window();
        Self {
            word,
            classifier_window,
            embedding_buffer: Vec::with_capacity((classifier_window + 1) * EMBEDDING_DIM),
            edge: RisingEdge::default(),
            frames_seen: 0,
        }
    }

    /// Score every new embedding. Returns `true` if the score rose across the
    /// threshold at any of them.
    fn process(
        &mut self,
        embeddings: &[(u64, Embedding)],
        role: Role,
        observe: &mut impl FnMut(u64, Observation<'_>),
    ) -> bool {
        let mut heard = false;

        for &(at, ref emb) in embeddings {
            match self.score(emb) {
                Ok(Some(score)) => {
                    observe(at, Observation::Score { role, score });
                    heard |= score.rose;
                }
                Ok(None) => {}
                Err(error) => {
                    // The other classifiers still have valid embeddings.
                    observe(
                        at,
                        Observation::ClassifierFailed {
                            role,
                            error: &error,
                        },
                    );
                    self.reset();
                }
            }
        }

        heard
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
            .word
            .classifier
            .score(&self.embedding_buffer)
            .with_context(|| {
                let first_frame = self.frames_seen - self.classifier_window;
                format!("Classifier window starts at embedding frame {first_frame} since reset")
            })?;
        let rose = self.edge.update(confidence, self.word.threshold);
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
