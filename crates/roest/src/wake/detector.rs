use super::error::{Context, Result};
use super::{Classifier, Embedding};
use crate::Probability;

/// One openWakeWord classifier and the score at which its word is heard.
pub struct Word {
    name: String,
    classifier: Classifier,
    threshold: Probability,
}

impl Word {
    /// Load a classifier from the contents of its ONNX file. `name` is only
    /// for diagnostics. `threshold` is between 0 and 1.
    pub fn from_bytes(
        name: impl Into<String>,
        classifier: &[u8],
        threshold: Probability,
    ) -> Result<Self> {
        Ok(Self::new(name, Classifier::read(classifier)?, threshold))
    }

    /// Use a classifier already read.
    pub fn new(name: impl Into<String>, classifier: Classifier, threshold: Probability) -> Self {
        Self {
            name: name.into(),
            classifier,
            threshold,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Number of consecutive embeddings the classifier scores at a time.
    pub fn window(&self) -> usize {
        self.classifier.window()
    }

    pub fn threshold(&self) -> Probability {
        self.threshold
    }
}

/// A classifier score, and whether it is the first of a run at or above the threshold.
#[derive(Debug, Clone, Copy)]
pub struct Score {
    pub confidence: Probability,
    pub rose: bool,
}

/// Finds the moments a score goes from below the threshold to at or above it.
/// The first high score at startup or after a reset counts as a rise.
/// Only successful scores update the edge. A failure is no evidence of a dip.
#[derive(Default)]
struct RisingEdge {
    above: bool,
}

impl RisingEdge {
    fn update(&mut self, above: bool) -> bool {
        let was_above = std::mem::replace(&mut self.above, above);
        self.above && !was_above
    }
}

/// Track one word across consecutive embeddings from a [`super::FrontEnd`].
pub struct Detector {
    word: Word,
    window: Vec<Embedding>,
    edge: RisingEdge,
    first_frame: usize,
    identical: usize,
    constant_score: Option<Probability>,
}

impl Detector {
    pub fn new(word: Word) -> Self {
        Self {
            window: Vec::with_capacity(word.window()),
            word,
            edge: RisingEdge::default(),
            first_frame: 0,
            identical: 0,
            constant_score: None,
        }
    }

    pub fn word(&self) -> &Word {
        &self.word
    }

    /// Add the next embedding and score the latest window once full.
    /// A failed classification calls [`Self::clear_window`]. The next score
    /// is compared with the last successful one.
    pub fn push(&mut self, embedding: &Embedding) -> Result<Option<Score>> {
        let Some(confidence) = self.advance(embedding)? else {
            return Ok(None);
        };
        let rose = self.edge.update(confidence >= self.word.threshold);
        Ok(Some(Score { confidence, rose }))
    }

    fn advance(&mut self, embedding: &Embedding) -> Result<Option<Probability>> {
        let size = self.word.window();
        // Only a full window of identical embeddings is unchanged by
        // another copy. Compare bits, including the signs of zeros.
        if self.window.last().is_some_and(|last| {
            last.iter()
                .zip(embedding)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        }) {
            if let Some(confidence) = self.constant_score {
                self.first_frame += 1;
                return Ok(Some(confidence));
            }
            self.identical += 1;
        } else {
            self.identical = 1;
            self.constant_score = None;
        }
        if self.window.len() == size {
            // A 16-frame word shifts 5760 bytes every 80 ms. Keeping this
            // contiguous lets each word refill independently after failure
            // and gives the dense layer one slice without a second copy.
            self.window.remove(0);
            self.first_frame += 1;
        }
        self.window.push(*embedding);
        if self.window.len() < size {
            return Ok(None);
        }

        let confidence = self
            .word
            .classifier
            .score(&self.window)
            .with_context(|| {
                format!(
                    "Classifier window starts at embedding frame {} since the window was cleared",
                    self.first_frame
                )
            })
            .inspect_err(|_| self.clear_window())?;
        if self.identical == size {
            self.constant_score = Some(confidence);
        }
        Ok(Some(confidence))
    }

    /// Score embeddings that are not the next of the stream, and leave the
    /// stream's own window and state as they are.
    #[cfg(feature = "live")]
    pub(crate) fn score_apart(&mut self, window: &[Embedding]) -> Result<Probability> {
        self.word.classifier.score(window)
    }

    /// Discard the embeddings after an inference error. A word already at
    /// or above threshold must score below it before it can rise again. So a
    /// word that is really repeated is missed if the dip between fell entirely
    /// within the failure. We prefer that to a cancel word heard while idle
    /// firing again during a dictation and discarding it.
    pub fn clear_window(&mut self) {
        self.first_frame = 0;
        self.identical = 0;
        self.constant_score = None;
        self.window.clear();
    }

    /// Start a new stream after losing audio. A high first score counts as a rise.
    pub fn reset(&mut self) {
        self.clear_window();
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
        let rises: Vec<bool> = scores.iter().map(|&s| edge.update(s >= 0.5)).collect();
        assert_eq!(rises, [false, true, false, false, false, true, false]);
    }

    #[test]
    fn edge_fires_on_a_high_first_score() {
        assert!(RisingEdge::default().update(true));
    }
}
