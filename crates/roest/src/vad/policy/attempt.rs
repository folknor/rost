use std::time::Duration;

use crate::vad::Frames;

/// Time without speech that is still part of one attempt to speak. After a longer gap the
/// evidence starts over, so that separate clicks do not add up to speech.
/// Use the same gap for clip grouping and live speech qualification.
const MAX_ATTEMPT_GAP: Frames = Frames::floor(Duration::from_millis(320));

/// Counts the speech in one attempt to speak.
#[derive(Clone, Copy, Debug)]
pub(super) struct Attempt {
    minimum: Frames,
    speech: Frames,
    gap: Frames,
}

impl Attempt {
    pub fn new(minimum: Frames) -> Self {
        Self {
            minimum,
            speech: Frames::ZERO,
            gap: Frames::ZERO,
        }
    }

    pub fn qualifies(self) -> bool {
        self.speech >= self.minimum
    }

    /// Adds the next frame.
    pub fn push(&mut self, is_speech: bool) {
        if is_speech {
            self.speech += Frames::ONE;
            self.gap = Frames::ZERO;
        } else if self.speech != Frames::ZERO {
            self.gap += Frames::ONE;
            if self.gap > MAX_ATTEMPT_GAP {
                self.speech = Frames::ZERO;
            }
        }
    }

    /// The speech in the attempt under way. Zero if there is none.
    pub fn speech(self) -> Frames {
        self.speech
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_only_counts_against_active_speech() {
        let mut attempt = Attempt::new(Frames::ONE);
        attempt.push(true);
        for _ in 0..=MAX_ATTEMPT_GAP.get() {
            attempt.push(false);
        }
        assert_eq!(attempt.speech(), Frames::ZERO);
        let gap = attempt.gap;
        attempt.push(false);
        assert_eq!(attempt.gap, gap);
    }
}
