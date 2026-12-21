/// Frames without speech that are still part of one attempt to speak. After a longer gap the
/// evidence starts over, so that separate clicks do not add up to speech.
/// Use the same gap for clip grouping and live speech qualification.
const MAX_GAP: usize = 10;

/// Counts the speech in one attempt to speak.
#[derive(Clone, Copy, Debug)]
pub(super) struct Attempt {
    minimum: usize,
    speech: usize,
    gap: usize,
}

impl Attempt {
    pub fn new(minimum: usize) -> Self {
        Self {
            minimum,
            speech: 0,
            gap: 0,
        }
    }

    pub fn qualifies(self) -> bool {
        self.speech >= self.minimum
    }

    /// Adds the next frame.
    pub fn push(&mut self, is_speech: bool) {
        if is_speech {
            self.speech += 1;
            self.gap = 0;
        } else {
            self.gap += 1;
            if self.gap > MAX_GAP {
                self.speech = 0;
            }
        }
    }

    /// The frames of speech in the attempt under way. 0 if there is none.
    pub fn speech(self) -> usize {
        self.speech
    }
}
