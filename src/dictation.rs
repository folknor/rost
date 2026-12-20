use rost_vad::{End, Endpointer, FRAME_SAMPLES, Threshold, cut_point};

use crate::config::VadConfig;
use crate::stt::LONGEST_CLIP;

/// The longest dictation, in seconds. Without a limit, a noise that the VAD
/// takes for speech would keep røst from ever hearing the wake word again.
const MAX_SECONDS: u32 = 300;

/// A piece is cut when it reaches this many frames, the most whisper takes
/// without losing the silence that `stt` gives it after the audio.
const PIECE_FRAMES: usize = LONGEST_CLIP / FRAME_SAMPLES;

/// No cut comes earlier than this in a piece (10s), since whisper does better
/// with more to go on.
const MIN_PIECE_FRAMES: usize = 10 * 16_000 / FRAME_SAMPLES;

/// The fewest quiet frames (320ms) that set the submit word apart from what was
/// said before it. A phrase like "Hey Jarvis" can have a pause of 260ms inside.
const MIN_WORD_GAP: usize = 10;

/// The submit word begins at most this long (2s) before it is heard, since that
/// is how much audio an openWakeWord classifier looks at.
const MAX_WORD_FRAMES: usize = 2 * 16_000 / FRAME_SAMPLES;

/// A piece of a dictation that is still going on.
pub struct Piece {
    pub audio: Vec<f32>,
    /// There was no pause to cut in, so the cut may go through a word.
    pub forced: bool,
}

/// The recording between the wake word and the end of the dictation.
///
/// Whisper can lose sentences when it gets more than its window of 30s at once,
/// so a long dictation is cut into pieces that fit, at pauses if there are any.
pub struct Dictation {
    endpointer: Endpointer,
    threshold: Threshold,
    /// What has not been cut off yet, and the probability of each of its
    /// frames. `None` where the VAD failed.
    audio: Vec<f32>,
    probabilities: Vec<Option<f32>>,
    /// Quiet frames just before those. The start of the dictation counts as a
    /// long pause.
    quiet_before: usize,
}

impl Dictation {
    pub fn new(config: &VadConfig) -> Self {
        Self {
            endpointer: Endpointer::new(&config.endpoint(MAX_SECONDS)),
            threshold: config.speech_threshold,
            audio: Vec::new(),
            probabilities: Vec::new(),
            quiet_before: MIN_WORD_GAP,
        }
    }

    /// Add one frame. Unless that ends the dictation, call `cut` next.
    pub fn push(&mut self, frame: &[f32], probability: Option<f32>) -> Option<End> {
        debug_assert_eq!(frame.len(), FRAME_SAMPLES);
        self.audio.extend_from_slice(frame);
        self.probabilities.push(probability);
        self.endpointer.push(probability)
    }

    /// Whether anything in the dictation has counted as speech.
    pub fn has_speech(&self) -> bool {
        self.endpointer.qualified()
    }

    /// Cut off a piece if there is enough audio for one. Discard wholly
    /// quiet pieces just as in `finish`, while keeping the recording open.
    pub fn cut(&mut self) -> Option<Piece> {
        if self.probabilities.len() < PIECE_FRAMES {
            return None;
        }
        let cut = cut_point(&self.probabilities, self.threshold, MIN_PIECE_FRAMES);
        let quiet = self.probabilities[..cut.at]
            .iter()
            .rev()
            .take_while(|&&p| self.is_quiet(p))
            .count();
        self.quiet_before = quiet;
        self.probabilities.drain(..cut.at);
        let audio = self.audio.drain(..cut.at * FRAME_SAMPLES);
        if quiet == cut.at {
            return None;
        }
        Some(Piece {
            audio: audio.collect(),
            forced: !cut.in_pause,
        })
    }

    /// Remove the submit word, which has just been heard, from the end.
    ///
    /// Its score says only roughly where it ends, so it is taken to be all that
    /// was said after the last clear pause. Without such a pause, or if that is
    /// too long for one word, nothing is removed and this returns `false`:
    /// typing the word is better than losing what was dictated. The same goes
    /// for the rare word that `cut` has already divided.
    pub fn remove_last_word(&mut self) -> bool {
        let Some(start) = self.last_word_start() else {
            return false;
        };
        self.probabilities.truncate(start);
        self.audio.truncate(start * FRAME_SAMPLES);
        true
    }

    /// `None` also if there is no speech after the last clear pause. A softly
    /// spoken word may look like that, and what comes before was dictated.
    fn last_word_start(&self) -> Option<usize> {
        let mut start = self.probabilities.len();
        let mut gap = 0;
        let mut has_speech = false;
        for (i, &p) in self.probabilities.iter().enumerate().rev() {
            if self.is_quiet(p) {
                gap += 1;
            } else {
                gap = 0;
                start = i;
                has_speech |= p.is_some_and(|p| self.threshold.is_speech(p));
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

    /// End the dictation. Returns the audio not yet cut off, with `tail` (less
    /// than a frame) after it, or nothing if every whole frame is quiet, since
    /// whisper tends to make up text for silence. The tail does not count: it
    /// is too short for whisper to find words in.
    pub fn finish(mut self, tail: &[f32]) -> Vec<f32> {
        if self.probabilities.iter().all(|&p| self.is_quiet(p)) {
            return Vec::new();
        }
        self.audio.extend_from_slice(tail);
        self.audio
    }

    fn is_quiet(&self, probability: Option<f32>) -> bool {
        probability.is_some_and(|p| self.threshold.is_quiet(p))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEECH: Option<f32> = Some(0.9);
    const QUIET: Option<f32> = Some(0.1);

    fn dictation() -> Dictation {
        Dictation::new(&VadConfig {
            model_path: String::new(),
            speech_threshold: Threshold::default(),
            silence_duration_ms: 2000,
            min_speech_duration_ms: 250,
            no_speech_timeout_ms: 5000,
        })
    }

    /// Feed one probability per frame. Every sample holds its frame's number.
    fn feed(dictation: &mut Dictation, probabilities: &[Option<f32>]) -> Vec<Piece> {
        let mut pieces = Vec::new();
        for (i, &p) in probabilities.iter().enumerate() {
            assert_eq!(dictation.push(&[i as f32; FRAME_SAMPLES], p), None);
            pieces.extend(dictation.cut());
        }
        pieces
    }

    #[test]
    fn a_piece_is_as_long_as_whisper_takes() {
        assert_eq!(PIECE_FRAMES, 875);
        assert_eq!(PIECE_FRAMES * FRAME_SAMPLES, LONGEST_CLIP);
    }

    #[test]
    fn cuts_in_the_longest_late_pause_and_loses_nothing() {
        let mut probabilities = vec![SPEECH; 1000];
        probabilities[100..150].fill(QUIET); // longest, but too early
        probabilities[400..420].fill(QUIET);
        probabilities[600..610].fill(QUIET);
        let mut dictation = dictation();
        let pieces = feed(&mut dictation, &probabilities);

        assert_eq!(pieces.len(), 1);
        assert!(!pieces[0].forced);
        assert_eq!(pieces[0].audio.len(), 410 * FRAME_SAMPLES);

        let mut all = pieces[0].audio.clone();
        all.extend(dictation.finish(&[1000.0; 5]));
        let expected: Vec<f32> = (0..1000 * FRAME_SAMPLES + 5)
            .map(|i| (i / FRAME_SAMPLES) as f32)
            .collect();
        assert!(all == expected);
    }

    #[test]
    fn without_a_pause_it_cuts_where_speech_is_least_likely() {
        let mut probabilities = vec![SPEECH; PIECE_FRAMES];
        probabilities[500] = Some(0.2); // one frame is not a pause
        let pieces = feed(&mut dictation(), &probabilities);
        assert!(pieces[0].forced);
        assert_eq!(pieces[0].audio.len(), 501 * FRAME_SAMPLES);
    }

    #[test]
    fn failed_frames_are_kept_and_are_not_a_pause() {
        let mut probabilities = vec![SPEECH; PIECE_FRAMES];
        probabilities[400..450].fill(None);
        probabilities[600..605].fill(QUIET);
        let pieces = feed(&mut dictation(), &probabilities);
        assert_eq!(pieces[0].audio.len(), 602 * FRAME_SAMPLES);

        let mut dictation = dictation();
        feed(&mut dictation, &[QUIET, None, QUIET]);
        assert_eq!(dictation.finish(&[]).len(), 3 * FRAME_SAMPLES);
    }

    /// How many frames are left of these after removing the submit word.
    fn left_of(parts: &[(Option<f32>, usize)]) -> Option<usize> {
        let mut dictation = dictation();
        let frames: Vec<_> = parts
            .iter()
            .flat_map(|&(p, n)| std::iter::repeat_n(p, n))
            .collect();
        feed(&mut dictation, &frames);
        let removed = dictation.remove_last_word();
        removed.then_some(dictation.audio.len() / FRAME_SAMPLES)
    }

    #[test]
    fn the_submit_word_is_what_follows_the_last_clear_pause() {
        let said = [(SPEECH, 50), (QUIET, 10)];
        let left = |word: &[(Option<f32>, usize)]| left_of(&[&said, word].concat());
        assert_eq!(left(&[(SPEECH, 30)]), Some(60));
        // Heard a little after it ended, with a breath or a fault in between.
        assert_eq!(left(&[(SPEECH, 30), (QUIET, 8), (None, 1)]), Some(60));
        assert_eq!(left(&[(SPEECH, 30), (QUIET, 8), (Some(0.4), 1)]), Some(60));
        // A short pause can be inside the word.
        assert_eq!(left(&[(SPEECH, 12), (QUIET, 8), (SPEECH, 20)]), Some(60));
        // Too long for one word.
        assert_eq!(left(&[(SPEECH, 62)]), Some(60));
        assert_eq!(left(&[(SPEECH, 63)]), None);
    }

    #[test]
    fn without_a_clear_pause_the_submit_word_stays() {
        assert_eq!(left_of(&[(SPEECH, 50), (QUIET, 9), (SPEECH, 30)]), None);
        assert_eq!(left_of(&[(SPEECH, 50), (None, 20), (SPEECH, 30)]), None);
        assert_eq!(left_of(&[(QUIET, 20)]), None);
        // A word too soft for the VAD, after something dictated.
        let soft = [(SPEECH, 20), (QUIET, 10), (Some(0.4), 20)];
        assert_eq!(left_of(&soft), None);
    }

    #[test]
    fn the_submit_word_can_be_all_there_is() {
        assert_eq!(left_of(&[(SPEECH, 30)]), Some(0));
        assert_eq!(left_of(&[(QUIET, 5), (SPEECH, 30)]), Some(5));
    }

    #[test]
    fn a_pause_that_was_cut_in_two_still_counts() {
        let word_after = |pause: usize| {
            let mut probabilities = vec![SPEECH; PIECE_FRAMES + 10];
            probabilities[PIECE_FRAMES - 20 - pause..PIECE_FRAMES - 20].fill(QUIET);
            let mut dictation = dictation();
            assert_eq!(feed(&mut dictation, &probabilities).len(), 1);
            dictation.remove_last_word()
        };
        assert!(word_after(10));
        assert!(!word_after(9));

        // Cut in the middle of speech.
        let mut dictation = dictation();
        let mut probabilities = vec![SPEECH; PIECE_FRAMES];
        probabilities[PIECE_FRAMES - 30] = Some(0.6);
        assert!(feed(&mut dictation, &probabilities)[0].forced);
        assert!(!dictation.remove_last_word());
    }

    #[test]
    fn quiet_cuts_are_discarded_while_waiting_for_speech() {
        let mut dictation = Dictation::new(&VadConfig {
            model_path: String::new(),
            speech_threshold: Threshold::default(),
            silence_duration_ms: 2000,
            min_speech_duration_ms: 250,
            no_speech_timeout_ms: 90_000,
        });
        assert!(feed(&mut dictation, &[QUIET; PIECE_FRAMES * 2]).is_empty());
        assert!(dictation.audio.len() < LONGEST_CLIP);
        assert!(!dictation.has_speech());
        assert!(feed(&mut dictation, &[SPEECH; 10]).is_empty());
        assert!(dictation.has_speech());
        assert!(!dictation.finish(&[]).is_empty());
    }

    #[test]
    fn a_quiet_rest_is_dropped() {
        let mut dictation = dictation();
        feed(&mut dictation, &[QUIET; 50]);
        assert!(dictation.finish(&[0.0; 5]).is_empty());
    }
}
