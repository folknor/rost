//! Cut whole detector frames. Sample ranges index the audio still in the buffer.

use std::ops::Range;

use crate::vad::{Cut, FRAME_SAMPLES, SAMPLE_RATE, Threshold, cut_point};

/// Whole detector frames that fit with the default Whisper margin. A final
/// incomplete frame can follow them and use a little of the margin.
pub const PIECE_FRAMES: usize = crate::live::policy::LONGEST_CLIP / FRAME_SAMPLES;

const _: () = assert!(SAMPLE_RATE == roest_whisper::SAMPLE_RATE);
const _: () = assert!(MIN_PIECE_FRAMES <= PIECE_FRAMES);

/// No cut comes earlier than this in a piece (10s), since whisper does better
/// with more to go on.
pub const MIN_PIECE_FRAMES: usize = 10 * SAMPLE_RATE / FRAME_SAMPLES;

/// The fewest quiet frames that set the submit word apart from what was
/// said before it. A phrase like "Hey Jarvis" can have a pause of 260ms inside.
const MIN_WORD_GAP: usize = 10;

/// Maximum post-pause audio we are willing to discard as a submit word.
/// Classifier windows depend on the model, and a score rise does not locate
/// the start of the word. This two-second limit protects dictated speech.
const MAX_WORD_FRAMES: usize = 2 * SAMPLE_RATE / FRAME_SAMPLES;

/// A non-quiet piece of a recording that is still going on.
pub struct AudioPiece {
    /// Mono samples at 16 kHz.
    pub audio: Vec<f32>,
    /// There was no pause to cut in, so the cut may go through a word.
    pub forced: bool,
}

pub(super) struct Sealed {
    pub range: Range<usize>,
    pub quiet: bool,
    pub forced: bool,
}

/// Piece boundaries for callers that already have a detector.
///
/// Supply each whole frame with its score. If the recording continues, call
/// [`Self::take_piece`] after each frame. At the end, use [`Self::into_audio`]
/// for the remainder, optionally after [`Self::remove_last_word`].
pub struct Boundary {
    threshold: Threshold,
    probabilities: Vec<Option<f32>>,
    audio: Vec<f32>,
    // Start of the scored frames in audio. Live keeps the prefix for pending jobs.
    open: usize,
    ended: bool,
    // Quiet frames immediately before this piece. The recording starts after a long pause.
    quiet_before: usize,
}

impl Boundary {
    /// Start a recording with the detector's speech threshold.
    pub fn new(threshold: Threshold) -> Self {
        Self {
            threshold,
            probabilities: Vec::new(),
            audio: Vec::new(),
            open: 0,
            ended: false,
            quiet_before: MIN_WORD_GAP,
        }
    }

    /// Add one 16 kHz mono frame. Pass `None` if the detector failed.
    /// Panics if a full piece is still waiting for [`Self::take_piece`].
    pub fn push_frame(&mut self, frame: &[f32; FRAME_SAMPLES], probability: Option<f32>) {
        assert!(!self.ended, "audio after the end");
        assert!(self.frames() < PIECE_FRAMES, "cut the full piece first");
        self.audio.extend_from_slice(frame);
        self.probabilities.push(probability);
        self.check_alignment();
    }

    /// Whole frames in the growing piece.
    pub fn frames(&self) -> usize {
        self.probabilities.len()
    }

    fn check_alignment(&self) {
        debug_assert_eq!(self.audio.len() - self.open, self.frames() * FRAME_SAMPLES);
    }

    pub(super) fn audio(&self) -> &[f32] {
        &self.audio
    }

    pub(super) fn open(&self) -> usize {
        self.open
    }

    pub(super) fn ended(&self) -> bool {
        self.ended
    }

    pub(super) fn probabilities(&self) -> &[Option<f32>] {
        &self.probabilities
    }

    pub(super) fn threshold(&self) -> Threshold {
        self.threshold
    }

    pub(super) fn is_quiet(&self, probability: Option<f32>) -> bool {
        self.threshold.is_known_quiet(probability)
    }

    pub(super) fn is_speech(&self, probability: Option<f32>) -> bool {
        probability.is_some_and(|p| self.threshold.is_speech(p))
    }

    pub(super) fn proposed_cut(&self) -> Cut {
        cut_point(&self.probabilities, self.threshold, MIN_PIECE_FRAMES)
    }

    /// Cut a full piece and release its samples. Returns nothing if the
    /// piece is still growing or the cut audio was entirely quiet.
    pub fn take_piece(&mut self) -> Option<AudioPiece> {
        let piece = self.cut()?;
        let audio = self.audio.drain(..self.open);
        self.open = 0;
        let result = (!piece.quiet).then(|| AudioPiece {
            audio: audio.collect(),
            forced: piece.forced,
        });
        self.check_alignment();
        result
    }

    /// Retain the audio for jobs and remember any pause that straddled the cut.
    pub(super) fn cut(&mut self) -> Option<Sealed> {
        if self.frames() < PIECE_FRAMES {
            return None;
        }
        let cut = self.proposed_cut();
        self.quiet_before = self.probabilities[..cut.at]
            .iter()
            .rev()
            .take_while(|&&p| self.is_quiet(p))
            .count();
        self.probabilities.drain(..cut.at);
        let start = self.open;
        self.open += cut.at * FRAME_SAMPLES;
        self.check_alignment();
        Some(Sealed {
            range: start..self.open,
            quiet: self.quiet_before == cut.at,
            forced: !cut.in_pause,
        })
    }

    /// Return the remaining audio with a final incomplete frame. Discard
    /// both if every whole frame is quiet. Panics for a tail of a frame or more.
    pub fn into_audio(mut self, tail: &[f32]) -> Vec<f32> {
        if self.finish(tail).quiet {
            Vec::new()
        } else {
            self.audio
        }
    }

    pub(super) fn finish(&mut self, tail: &[f32]) -> Sealed {
        assert!(!self.ended, "already finished");
        assert!(tail.len() < FRAME_SAMPLES, "tail contains a whole frame");
        // A tail alone is too short to transcribe. It only extends an audible piece.
        let quiet = self.probabilities.iter().all(|&p| self.is_quiet(p));
        self.audio.extend_from_slice(tail);
        let range = self.open..self.audio.len();
        self.open = range.end;
        self.probabilities.clear();
        self.ended = true;
        self.check_alignment();
        Sealed {
            range,
            quiet,
            forced: false,
        }
    }

    /// Remove a short submit word after a clear pause. Keep the audio and
    /// return false if the word is uncertain or would cross a previous cut.
    pub fn remove_last_word(&mut self) -> bool {
        let Some(start) = self.last_word_start() else {
            return false;
        };
        self.probabilities.truncate(start);
        self.audio.truncate(self.open + start * FRAME_SAMPLES);
        self.check_alignment();
        true
    }

    /// `None` also if there is no speech after the last clear pause. A softly
    /// spoken word may look like that, and what comes before was dictated.
    pub(super) fn last_word_start(&self) -> Option<usize> {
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
