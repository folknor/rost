//! Policy shared by the dictation listener and live text. All offsets here
//! count whole detector frames from the start of the current piece.

use rost_vad::{Cut, FRAME_SAMPLES, SAMPLE_RATE, Threshold, cut_point};

/// A piece is cut when it reaches this many frames, the most whisper takes
/// without losing the silence that `stt` gives it after the audio.
pub const PIECE_FRAMES: usize = (28 * SAMPLE_RATE) / FRAME_SAMPLES;

/// No cut comes earlier than this in a piece (10s), since whisper does better
/// with more to go on.
pub const MIN_PIECE_FRAMES: usize = 10 * SAMPLE_RATE / FRAME_SAMPLES;

/// The fewest quiet frames (320ms) that set the submit word apart from what was
/// said before it. A phrase like "Hey Jarvis" can have a pause of 260ms inside.
const MIN_WORD_GAP: usize = 10;

/// The submit word begins at most this long (2s) before it is heard, since that
/// is how much audio an openWakeWord classifier looks at.
const MAX_WORD_FRAMES: usize = 2 * SAMPLE_RATE / FRAME_SAMPLES;

pub struct Boundary {
    pub threshold: Threshold,
    pub probabilities: Vec<Option<f32>>,
    // Quiet frames immediately before this piece. The recording starts after a long pause.
    quiet_before: usize,
}

impl Boundary {
    pub fn new(threshold: Threshold) -> Self {
        Self {
            threshold,
            probabilities: Vec::new(),
            quiet_before: MIN_WORD_GAP,
        }
    }

    pub fn is_quiet(&self, probability: Option<f32>) -> bool {
        probability.is_some_and(|p| self.threshold.is_quiet(p))
    }

    pub fn is_speech(&self, probability: Option<f32>) -> bool {
        probability.is_some_and(|p| self.threshold.is_speech(p))
    }

    pub fn quiet(&self) -> bool {
        self.probabilities.iter().all(|&p| self.is_quiet(p))
    }

    pub fn proposed_cut(&self) -> Cut {
        cut_point(&self.probabilities, self.threshold, MIN_PIECE_FRAMES)
    }

    /// Drain the cut frames and remember any pause that straddled the cut.
    pub fn cut(&mut self) -> (Cut, bool) {
        let cut = self.proposed_cut();
        self.quiet_before = self.probabilities[..cut.at]
            .iter()
            .rev()
            .take_while(|&&p| self.is_quiet(p))
            .count();
        self.probabilities.drain(..cut.at);
        (cut, self.quiet_before == cut.at)
    }

    /// `None` also if there is no speech after the last clear pause. A softly
    /// spoken word may look like that, and what comes before was dictated.
    pub fn last_word_start(&self) -> Option<usize> {
        let mut start = self.probabilities.len();
        let mut gap = 0;
        let mut has_speech = false;
        for (i, &p) in self.probabilities.iter().enumerate().rev() {
            if self.is_quiet(p) {
                gap += 1;
            } else {
                gap = 0;
                start = i;
                has_speech |= self.is_speech(p);
            }
            if gap == MIN_WORD_GAP {
                break;
            }
        }
        if gap == start {
            // Quiet all the way back to the last cut.
            gap += self.quiet_before;
        }
        let short_enough = self.probabilities.len() - start <= MAX_WORD_FRAMES;
        (has_speech && gap >= MIN_WORD_GAP && short_enough).then_some(start)
    }
}
