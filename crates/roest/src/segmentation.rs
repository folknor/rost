//! Piece boundaries shared by the listener's recording and the live text.
//!
//! Only the open piece has scores. Audio stays available for outstanding
//! jobs, so all ranges given to the text count samples from the very start.

use std::ops::Range;

use crate::transcribe::policy::LONGEST_CLIP;
use crate::vad::{Cut, FRAME_SAMPLES, SAMPLE_RATE, Threshold, cut_point};

/// Whole detector frames that leave the default margin of silence in
/// Whisper's window. A final partial frame can use a little of the margin.
pub(crate) const PIECE_FRAMES: usize = LONGEST_CLIP / FRAME_SAMPLES;

const _: () = assert!(MIN_PIECE_FRAMES <= PIECE_FRAMES);

/// No cut comes earlier than this in a piece (10s), since whisper does better
/// with more to go on.
const MIN_PIECE_FRAMES: usize = 10 * SAMPLE_RATE / FRAME_SAMPLES;

/// The fewest quiet frames that set the submit word apart from what was
/// said before it. A phrase like "Hey Jarvis" can have a pause of 260ms inside.
const MIN_WORD_GAP: usize = 10;

/// Maximum post-pause audio we are willing to discard as a submit word.
/// Classifier windows depend on the model, and a score rise does not locate
/// the start of the word. This two-second limit protects dictated speech.
const MAX_WORD_FRAMES: usize = 2 * SAMPLE_RATE / FRAME_SAMPLES;

/// A piece cut off a recording, or its last piece.
pub(crate) struct Sealed {
    pub range: Range<usize>,
    pub kind: Seal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Seal {
    /// Every whole frame is clearly quiet, so it gets no text.
    Quiet,
    Pause,
    /// There was no pause to cut in, so the cut may go through a word.
    Forced,
    End,
}

impl Sealed {
    /// Only audible cuts have a piece event.
    pub(crate) fn cut_forced(&self) -> Option<bool> {
        match self.kind {
            Seal::Quiet | Seal::End => None,
            Seal::Pause => Some(false),
            Seal::Forced => Some(true),
        }
    }
}

/// The listener feeds and seals pieces. The live text reads only the audio
/// and the sample ranges eligible for a preview or a speculative final.
pub(crate) struct Boundary {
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
    pub(crate) fn new(threshold: Threshold) -> Self {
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
    pub(crate) fn push_frame(&mut self, frame: &[f32; FRAME_SAMPLES], probability: Option<f32>) {
        assert!(!self.ended, "audio after the end");
        self.audio.extend_from_slice(frame);
        self.probabilities.push(probability);
        self.check_alignment();
    }

    /// Whole frames in the growing piece.
    fn frames(&self) -> usize {
        self.probabilities.len()
    }

    fn check_alignment(&self) {
        debug_assert_eq!(self.audio.len() - self.open, self.frames() * FRAME_SAMPLES);
    }

    pub(crate) fn audio(&self) -> &[f32] {
        &self.audio
    }

    pub(crate) fn open(&self) -> usize {
        self.open
    }

    pub(crate) fn ended(&self) -> bool {
        self.ended
    }

    fn frame_of(&self, sample: usize) -> usize {
        (sample - self.open) / FRAME_SAMPLES
    }

    fn sample_of(&self, frame: usize) -> usize {
        self.open + frame * FRAME_SAMPLES
    }

    /// A final keeps even uncertain speech and detector failures. Only
    /// known quiet frames can be skipped or counted toward a pause.
    fn audible(&self, frames: Range<usize>) -> bool {
        self.probabilities[frames]
            .iter()
            .any(|&p| !self.threshold.is_known_quiet(p))
    }

    /// A preview needs positive evidence of speech. So does a submit word.
    fn first_speech(&self, frames: Range<usize>) -> Option<usize> {
        let start = frames.start;
        self.probabilities[frames]
            .iter()
            .position(|p| p.is_some_and(|p| self.threshold.is_speech(p)))
            .map(|at| start + at)
    }

    /// Speech in the open piece still missing from the replacement display.
    pub(crate) fn has_speech(&self, samples: &Range<usize>) -> bool {
        let start = self.open.max(samples.start);
        start < samples.end
            && self
                .first_speech(self.frame_of(start)..self.frame_of(samples.end))
                .is_some()
    }

    fn proposed_cut(&self) -> Cut {
        cut_point(&self.probabilities, self.threshold, MIN_PIECE_FRAMES)
    }

    /// Only speculate on an end already in the audio. Ordinary trailing
    /// silence is part of the final, so predicting its length is unsafe.
    pub(crate) fn candidate(&self, submit: bool) -> Option<Range<usize>> {
        const CUT_HEAD_START: usize = 2 * SAMPLE_RATE / FRAME_SAMPLES;
        let word = if submit { self.last_word_start() } else { None };
        let at = word.or_else(|| {
            if self.frames() < PIECE_FRAMES - CUT_HEAD_START {
                return None;
            }
            let at = self.proposed_cut().at;
            // The midpoint of a growing pause moves every other frame.
            // A full piece has already been cut before we get here.
            self.audible(at..self.frames()).then_some(at)
        })?;
        self.audible(0..at).then(|| self.open..self.sample_of(at))
    }

    /// Refresh the last preview window, rolling over at a pause after
    /// 6 seconds or unconditionally after 8. Bound each decode to 10 seconds
    /// when the worker is catching up. Convert the previous sample range
    /// to whole frames in the open piece and return an absolute sample range.
    pub(crate) fn preview(&self, previous: &Range<usize>) -> Option<Range<usize>> {
        const PREFER: usize = (6 * SAMPLE_RATE).div_ceil(FRAME_SAMPLES);
        const ROLL: usize = 8 * SAMPLE_RATE / FRAME_SAMPLES;
        const LIMIT: usize = 10 * SAMPLE_RATE / FRAME_SAMPLES;
        const PAUSE: usize = 3;
        const LEAD_IN: usize = 10;
        const MINIMUM: usize = 4;

        let through = self.frame_of(previous.end.max(self.open));
        if through == self.frames() {
            return None;
        }
        let from = self.frame_of(previous.start.max(self.open));
        let length = through - from;
        let roll = length >= ROLL || (length >= PREFER && !self.audible(through - PAUSE..through));
        let mut start = if roll { through } else { from };
        // Skip long silence but leave a little lead-in for soft beginnings.
        let first = self.first_speech(start..self.frames())?;
        if first - start >= ROLL {
            start = first.saturating_sub(LEAD_IN).max(start);
        }
        let mut end = self.frames();
        if end - start > LIMIT {
            let window = &self.probabilities[start..start + LIMIT];
            end = start + cut_point(window, self.threshold, ROLL).at;
        }
        // Below the minimum the engine has too little audio to give text.
        (end > through && end - start >= MINIMUM)
            .then(|| self.sample_of(start)..self.sample_of(end))
    }

    /// Cut a full piece, keeping its audio for jobs, and remember any pause
    /// that straddled the cut. Nothing while the piece is still growing.
    pub(crate) fn cut(&mut self) -> Option<Sealed> {
        if self.frames() < PIECE_FRAMES {
            return None;
        }
        let cut = self.proposed_cut();
        let quiet = !self.audible(0..cut.at);
        self.quiet_before = self.probabilities[..cut.at]
            .iter()
            .rev()
            .take_while(|&&p| self.threshold.is_known_quiet(p))
            .count();
        self.probabilities.drain(..cut.at);
        let start = self.open;
        self.open = self.sample_of(cut.at);
        self.check_alignment();
        Some(Sealed {
            range: start..self.open,
            kind: if quiet {
                Seal::Quiet
            } else if cut.in_pause {
                Seal::Pause
            } else {
                Seal::Forced
            },
        })
    }

    /// Seal the rest with a final incomplete frame. It is quiet if every
    /// whole frame is. Panics for a tail of a frame or more.
    pub(crate) fn finish(&mut self, tail: &[f32]) -> Sealed {
        assert!(!self.ended, "already finished");
        assert!(tail.len() < FRAME_SAMPLES, "tail contains a whole frame");
        // A tail alone is too short to transcribe. It only extends an audible piece.
        let quiet = !self.audible(0..self.frames());
        self.audio.extend_from_slice(tail);
        let range = self.open..self.audio.len();
        self.open = range.end;
        self.probabilities.clear();
        self.ended = true;
        self.check_alignment();
        Sealed {
            range,
            kind: if quiet { Seal::Quiet } else { Seal::End },
        }
    }

    /// Remove a short submit word after a clear pause. Keep the audio and
    /// return false if the word is uncertain or would cross a previous cut.
    pub(crate) fn remove_last_word(&mut self) -> bool {
        let Some(start) = self.last_word_start() else {
            return false;
        };
        self.probabilities.truncate(start);
        self.audio.truncate(self.sample_of(start));
        self.check_alignment();
        true
    }

    /// `None` also if there is no speech after the last clear pause. A softly
    /// spoken word may look like that, and what comes before was dictated.
    fn last_word_start(&self) -> Option<usize> {
        let mut start = self.frames();
        let mut gap = 0;
        for (i, &p) in self.probabilities.iter().enumerate().rev() {
            if self.threshold.is_known_quiet(p) {
                gap += 1;
            } else {
                gap = 0;
                start = i;
            }
            if gap == MIN_WORD_GAP {
                break;
            }
        }
        if gap == start {
            // Quiet all the way back to the last cut.
            gap += self.quiet_before;
        }
        let short_enough = self.frames() - start <= MAX_WORD_FRAMES;
        (gap >= MIN_WORD_GAP && short_enough && self.first_speech(start..self.frames()).is_some())
            .then_some(start)
    }
}
