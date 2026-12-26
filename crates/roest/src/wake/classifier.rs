//! One classifier per word. The optional verifier sees the same embeddings
//! and replaces the first score when that score reaches the model's cutoff.
//! The user's detection threshold only applies to the returned score.

mod read;

use super::error::{Context, Result, ensure};
use crate::Probability;
use crate::wake::{DIM, Embedding};

pub struct Classifier {
    first: Network,
    verifier: Option<(Probability, Network)>,
}

struct Network {
    hidden: [Hidden; 2],
    output: Dense,
}

// A panel holds adjacent outputs for every input, with a short last
// panel when needed. Packing happens once, when reading the model.
const PANEL: usize = 32;

struct Dense {
    weights: Vec<f32>,
    bias: Vec<f32>,
}

struct Hidden {
    dense: Dense,
    gain: Vec<f32>,
    offset: Vec<f32>,
    epsilon: f32,
    values: Vec<f32>,
}

impl Classifier {
    /// How many consecutive embeddings this word needs.
    pub fn window(&self) -> usize {
        self.first.inputs() / DIM
    }

    /// Classify one window, oldest embedding first. If the model has a
    /// verifier, its score replaces the first score at or above the model's
    /// cutoff. Switching branches can itself take the returned score across
    /// the user's detection threshold.
    pub fn score(&mut self, input: &[Embedding]) -> Result<Probability> {
        let expected = self.window();
        ensure!(
            input.len() == expected,
            "incorrect classifier window length: got {} embeddings, expected {expected}",
            input.len()
        );
        let input = input.as_flattened();
        let score = self.first.run(input)?;
        if let Some((threshold, verifier)) = &mut self.verifier
            && score >= *threshold
        {
            return verifier.run(input);
        }
        Ok(score)
    }
}

impl Network {
    fn inputs(&self) -> usize {
        let dense = &self.hidden[0].dense;
        dense.weights.len() / dense.bias.len()
    }

    fn run(&mut self, input: &[f32]) -> Result<Probability> {
        let [first, second] = &mut self.hidden;
        let values = second.run(first.run(input)?)?;
        let mut logit = [self.output.bias[0]];
        accumulate(&mut logit, values, &self.output.weights);
        ensure!(logit[0].is_finite(), "non-finite classifier output");
        Probability::new(1.0 / (1.0 + (-logit[0]).exp())).context("invalid classifier probability")
    }
}

impl Hidden {
    fn run(&mut self, input: &[f32]) -> Result<&[f32]> {
        let y = &mut self.values;
        y.copy_from_slice(&self.dense.bias);
        accumulate(y, input, &self.dense.weights);
        let n = y.len() as f32;
        let mean = y.iter().sum::<f32>() / n;
        let variance = y.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        ensure!(variance.is_finite(), "non-finite layer variance");
        let scale = (variance + self.epsilon).sqrt().recip();
        for ((v, gain), offset) in y.iter_mut().zip(&self.gain).zip(&self.offset) {
            *v = ((*v - mean) * scale * gain + offset).max(0.0);
        }
        Ok(y)
    }
}

fn accumulate(output: &mut [f32], input: &[f32], weights: &[f32]) {
    debug_assert_eq!(weights.len(), input.len() * output.len());
    for (panel, weights) in output
        .chunks_mut(PANEL)
        .zip(weights.chunks(PANEL * input.len()))
    {
        // Keep the bias and running sums local across all inputs. Only
        // different outputs are independent. Never reassociate the sum.
        if let Some(full) = panel.first_chunk_mut::<PANEL>() {
            let mut sums = *full;
            for (&x, row) in input.iter().zip(weights.as_chunks::<PANEL>().0) {
                for (sum, &w) in sums.iter_mut().zip(row) {
                    *sum += w * x;
                }
            }
            *full = sums;
        } else {
            for (&x, row) in input.iter().zip(weights.chunks_exact(panel.len())) {
                for (y, &w) in panel.iter_mut().zip(row) {
                    *y += w * x;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wake::{Detector, Word};

    // Pass the first input through both layers. Input 0 gives a logit of
    // bias and input 1 gives a logit close to bias + weight.
    fn network(window: usize, weight: f32, bias: f32) -> Network {
        let hidden = |inputs| {
            let mut weights = vec![0.0; inputs * 2];
            weights[0] = 1.0;
            Hidden {
                dense: Dense {
                    weights,
                    bias: vec![0.0; 2],
                },
                gain: vec![1.0; 2],
                offset: vec![0.0; 2],
                epsilon: 1e-5,
                values: vec![0.0; 2],
            }
        };
        Network {
            hidden: [hidden(window * DIM), hidden(2)],
            output: Dense {
                weights: vec![weight, 0.0],
                bias: vec![bias],
            },
        }
    }

    #[test]
    fn word_classifier_error_clears_the_window_but_keeps_a_held_score() {
        // The older of the two embeddings sets the score. Zero reaches
        // the threshold exactly and one falls below it.
        let classifier = Classifier {
            first: network(2, -1.0, 0.0),
            verifier: None,
        };
        let threshold = Probability::new(0.5).expect("half");
        let mut detector = Detector::new(Word::new("test", classifier, threshold));
        let mut push = |x| detector.push(&[x; DIM]).map(|score| score.map(|s| s.rose));
        assert_eq!(push(0.0).expect("warming"), None);
        assert_eq!(push(0.0).expect("first high"), Some(true));
        assert_eq!(push(0.0).expect("identical window"), Some(false));
        assert!(push(f32::NAN).is_err());
        assert_eq!(push(0.0).expect("refilling"), None);
        assert_eq!(push(1.0).expect("still high"), Some(false));
        assert_eq!(push(0.0).expect("low"), Some(false));
        assert!(push(f32::NAN).is_err());
        assert_eq!(push(0.0).expect("refilling"), None);
        assert_eq!(push(0.0).expect("new high"), Some(true));
        assert_eq!(push(0.0).expect("held"), Some(false));
        detector.reset();
        assert!(detector.push(&[0.0; DIM]).expect("empty").is_none());
        assert!(
            detector
                .push(&[0.0; DIM])
                .expect("refilled")
                .expect("score")
                .rose
        );
    }

    #[test]
    fn word_verifier_replaces_the_score_at_the_boundary() {
        let mut c = Classifier {
            first: network(1, -0.1, 0.0),
            verifier: Some((Probability::new(0.5).expect("half"), network(1, 0.0, -3.0))),
        };
        assert_eq!(c.window(), 1);
        assert!(c.score(&[]).is_err());
        assert!(c.score(&[[f32::NAN; DIM]]).is_err());

        // Both first scores exceed 0.4. Only the one at 0.5 is verified.
        let threshold = Probability::new(0.4).expect("threshold");
        let mut detector = Detector::new(Word::new("test", c, threshold));
        let mut score = |x| detector.push(&[x; DIM]).expect("valid").expect("full");
        let verified = score(0.0);
        assert!(verified.confidence.get() < 0.05 && !verified.rose);
        let original = score(1.0);
        assert!((0.47..0.5).contains(&original.confidence.get()) && original.rose);
        assert!(!score(1.0).rose);
    }
}
