//! One classifier per word. The optional verifier sees the same embeddings
//! and replaces the first score when that score reaches the model's cutoff.
//! The user's detection threshold only applies to the returned score.

mod read;

use crate::Probability;
use crate::error::{Context, Result, ensure};
use crate::wake::{DIM, Embedding, accumulate};

pub struct Classifier {
    first: Network,
    verifier: Option<(Probability, Network)>,
}

struct Network {
    hidden: [Hidden; 2],
    output: Dense,
}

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

    /// Classify one window, oldest embedding first.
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

#[cfg(test)]
mod tests {
    use super::*;

    fn constant(logit: f32) -> Network {
        let hidden = |inputs| Hidden {
            dense: Dense {
                weights: vec![0.0; inputs],
                bias: vec![0.0],
            },
            gain: vec![1.0],
            offset: vec![0.0],
            epsilon: 1e-5,
            values: vec![0.0],
        };
        Network {
            hidden: [hidden(DIM), hidden(1)],
            output: Dense {
                weights: vec![0.0],
                bias: vec![logit],
            },
        }
    }

    #[test]
    fn verifier_replaces_the_score_at_the_boundary() {
        let mut c = Classifier {
            first: constant(0.0),
            verifier: Some((Probability::new(0.5).expect("half"), constant(-3.0))),
        };
        let input = [[0.0; DIM]];
        assert_eq!(c.window(), 1);
        assert!(c.score(&[]).is_err());
        assert!(c.score(&input).expect("verified").get() < 0.05);
        c.first = constant(-0.1);
        assert!((0.47..0.5).contains(&c.score(&input).expect("original").get()));
        assert!(c.score(&[[f32::NAN; DIM]]).is_err());
    }
}
