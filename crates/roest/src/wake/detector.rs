use super::{Classifier, Embedding};
use crate::error::{Context, Result, ensure};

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

/// Track one word across consecutive embeddings from a [`super::FrontEnd`].
pub struct Detector {
    word: Word,
    window: Vec<Embedding>,
    edge: RisingEdge,
    first_frame: usize,
}

impl Detector {
    pub fn new(word: Word) -> Self {
        Self {
            window: Vec::with_capacity(word.window()),
            word,
            edge: RisingEdge::default(),
            first_frame: 0,
        }
    }

    pub fn word(&self) -> &Word {
        &self.word
    }

    /// Add the next embedding and score the latest window once full.
    /// A failed classification clears only this detector's history.
    pub fn push(&mut self, embedding: &Embedding) -> Result<Option<Score>> {
        let size = self.word.window();
        if self.window.len() == size {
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
            .score(self.window.as_flattened())
            .with_context(|| {
                format!(
                    "Classifier window starts at embedding frame {} since reset",
                    self.first_frame
                )
            })
            .inspect_err(|_| self.reset())?;
        let rose = self.edge.update(confidence, self.word.threshold);
        Ok(Some(Score { confidence, rose }))
    }

    /// Forget all embeddings, for when the next one does not follow the last.
    pub fn reset(&mut self) {
        self.first_frame = 0;
        self.window.clear();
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
