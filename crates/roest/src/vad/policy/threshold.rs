use crate::vad::{OptionError, Score};

/// Evidence from a single frame, relative to the speech threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Speech,
    /// Below the speech threshold but too close to it to cut a word safely.
    Unsure,
    Quiet,
    /// The detector failed. This counts as neither speech nor silence.
    Unknown,
}

/// What a probability of speech is taken to mean.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Threshold(f32);

impl Threshold {
    /// Must be above 0, where everything is speech, and at most 1, above which nothing is.
    pub fn new(speech: f32) -> Result<Self, OptionError> {
        if speech > 0.0 && speech <= 1.0 {
            Ok(Self(speech))
        } else {
            Err(OptionError::Threshold(speech))
        }
    }

    pub fn verdict(self, score: Score) -> Verdict {
        let Score::Heard(probability) = score else {
            return Verdict::Unknown;
        };
        // Silero ends speech 0.15 below where it starts. Limit the margin
        // so even a low speech threshold admits quiet.
        if probability.get() >= self.0 {
            Verdict::Speech
        } else if probability.get() < self.0 - 0.15 || 2.0 * probability.get() < self.0 {
            Verdict::Quiet
        } else {
            Verdict::Unsure
        }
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
        assert_eq!(half.verdict(Score::heard(0.5)), Verdict::Speech);
        assert_eq!(half.verdict(Score::heard(0.499)), Verdict::Unsure);
        assert_eq!(half.verdict(Score::heard(0.35)), Verdict::Unsure);
        assert_eq!(half.verdict(Score::heard(0.349)), Verdict::Quiet);
        assert_eq!(half.verdict(Score::Failed), Verdict::Unknown);
        let low = Threshold::new(0.1).expect("a threshold");
        assert_eq!(low.verdict(Score::heard(0.049)), Verdict::Quiet);
        assert_eq!(low.verdict(Score::heard(0.05)), Verdict::Unsure);
    }

    #[test]
    fn zero_is_quiet_even_at_the_smallest_threshold() {
        let tiny = Threshold::new(f32::from_bits(1)).expect("a threshold");
        assert_eq!(tiny.verdict(Score::heard(0.0)), Verdict::Quiet);
    }

    #[test]
    fn useless_thresholds_are_refused() {
        for bad in [0.0, -0.5, 1.01, f32::NAN, f32::INFINITY] {
            assert!(Threshold::new(bad).is_err(), "{bad}");
        }
        assert!(Threshold::new(1.0).is_ok());
    }
}
