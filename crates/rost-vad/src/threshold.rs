use crate::{Error, Result};

/// What a probability of speech is taken to mean.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Threshold(f32);

impl Threshold {
    /// Must be above 0, where everything is speech, and at most 1, above which nothing is.
    pub fn new(speech: f32) -> Result<Self> {
        if speech > 0.0 && speech <= 1.0 {
            Ok(Self(speech))
        } else {
            Err(Error::Options(format!(
                "the speech threshold is {speech}, but must be above 0 and at most 1"
            )))
        }
    }

    pub fn is_speech(self, probability: f32) -> bool {
        probability >= self.0
    }

    /// Whether it is clear that nobody speaks. A probability can be neither this nor speech: soft
    /// beginnings and ends of words are often in between.
    pub fn is_quiet(self, probability: f32) -> bool {
        // Keep this margin tied to the speech threshold so low thresholds still admit quiet.
        // Silero's own code also ends speech 0.15 below where it starts.
        probability < (self.0 - 0.15).max(self.0 / 2.0)
    }

    /// Whether the detector reported a clearly quiet frame. Missing scores are unknown.
    pub fn is_known_quiet(self, probability: Option<f32>) -> bool {
        probability.is_some_and(|p| self.is_quiet(p))
    }
}

impl Default for Threshold {
    /// The 0.5 that Silero's own code uses.
    fn default() -> Self {
        Self(0.5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_sorts_probabilities() {
        let half = Threshold::default();
        assert!(half.is_speech(0.5) && !half.is_speech(0.499));
        assert!(half.is_quiet(0.349) && !half.is_quiet(0.351));
        // Something can be quiet however low the threshold is.
        let low = Threshold::new(0.1).expect("a threshold");
        assert!(low.is_quiet(0.049) && !low.is_quiet(0.051));
    }

    #[test]
    fn useless_thresholds_are_refused() {
        for bad in [0.0, -0.5, 1.01, f32::NAN, f32::INFINITY] {
            assert!(Threshold::new(bad).is_err(), "{bad}");
        }
        assert!(Threshold::new(1.0).is_ok());
    }
}
