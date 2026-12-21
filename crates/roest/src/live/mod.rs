//! Text while someone speaks, and the text at the end.
//!
//! [`Dictation`] is the one way in: it takes 16 kHz mono audio from a [`Source`], a listener or
//! a whole file, and gives [`Update`]s. Every consumer runs it, the program that types as much as
//! one that shows: while someone speaks, [`Update::Text`] gives a [`Snapshot`] in two parts, words
//! that will not change any more and words that still may; at the end, [`Update::Done`] gives the
//! [`FinalText`] and the snapshot last given before the end, since the two can differ.
//!
//! What the final text is:
//!
//! - Once a piece reaches the 28 s of Whisper's window less its margin, it is cut at the longest
//!   pause leaving at least 10 s before it, or after the frame least like speech, on the frame
//!   that filled it once nothing about that frame ends the dictation. Pieces do not overlap and
//!   are transcribed on their own, with no text from another piece, and their texts are joined.
//! - A clearly quiet recording can skip the call, and removing a submit word can shorten the
//!   audio sent to it.
//! - A piece is left out if every whole frame of it is clearly quiet. A frame the detector failed on
//!   is not quiet. Less than a frame at the very end goes with the last piece.
//! - Each piece is cleaned by [`filter::Cleaner`]. A piece whose final failed is
//!   [`PieceText::Failed`], which [`FinalText::render`] marks.
//!
//! What is shown while someone speaks:
//!
//! - Committed: the texts of the pieces already cut off and transcribed. They never change.
//! - Tentative: previews of the growing piece. The display keeps earlier preview text while
//!   updating a short tail. Fast guesses may wait for a second reading, up to the
//!   first result covering another eight frames. All of it can change at the final decode.
//!   When a cut falls inside that text, the display holds it until the cut and the
//!   remaining speech have replacement text or the recording ends.
//! - Nothing is shown before the detector has heard speech. That does not decide the final text.
//! - Without previews ([`Decoders::new`]), only committed text is shown. The final text is the same.

// Without the listener nothing drives the text.
#![cfg_attr(not(feature = "listen"), allow(dead_code))]

use std::ops::Range;

use crate::vad::{FRAME_SAMPLES, FrameBuffer, SAMPLE_RATE};
#[cfg(test)]
use crate::vad::{Stream, Threshold};
#[cfg(test)]
use roest_whisper::Transcript;

#[cfg(feature = "listen")]
mod dictation;
pub mod filter;
mod job;
#[cfg(feature = "listen")]
mod listener;
pub mod policy;
mod preview;
#[cfg(test)]
mod tests;
mod text;

use crate::segmentation::{Boundary, PIECE_FRAMES};

const _: () = assert!(SAMPLE_RATE == roest_whisper::SAMPLE_RATE);
const _: () = assert!(PIECE_FRAMES * FRAME_SAMPLES == policy::LONGEST_CLIP);
#[cfg(feature = "listen")]
pub use dictation::{
    CONSUMER_LAG, Decoders, Diagnostic, Dictation, JobOutcome, OVERFLOW, Overflow, SHUTDOWN,
    Settings, Source, Update, Updates,
};
pub(crate) use job::Job;
#[cfg(feature = "listen")]
use listener::{ListenerEvent, LiveListener};
use text::TextState;
pub use text::{FinalText, PieceText};

/// One recording divided into pieces, and the text of each. The listener
/// feeds and cuts the recording; a test can also feed one itself.
pub(crate) struct Live {
    #[cfg(test)]
    detector: Option<Stream>,
    boundary: Boundary,
    /// Samples waiting for a complete detector frame.
    partial: FrameBuffer,
    text: TextState,
}

/// The text so far.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    /// Text that will not change any more.
    pub committed: String,
    /// The sample range of the newest piece contributing committed text.
    pub committed_range: Option<Range<usize>>,
    /// Where in `committed` each piece whose final failed belongs, as byte
    /// offsets in order. Consecutive failures repeat an offset.
    pub gaps: Vec<usize>,
    /// Text that may still change. It follows `committed`.
    pub tentative: String,
    /// The samples, from the start of the recording, that `tentative` was transcribed from.
    pub tentative_range: Option<Range<usize>>,
    /// Samples received, excluding any submit word removed at the end.
    pub received: usize,
    /// The recording has ended and every piece has its text, so `committed` is the final text.
    pub done: bool,
}

impl Snapshot {
    /// `committed` with `mark` in each gap, joined like the texts of pieces.
    /// Never panics: offsets out of order, past the end or inside a character
    /// are moved to the nearest place that is not.
    pub fn committed_with(&self, mark: &str) -> String {
        let mut with = String::new();
        let mut from = 0;
        for &at in &self.gaps {
            // Past the end goes to the end, before the last gap to that gap,
            // and inside a character to its start. `from` is a boundary.
            let mut at = at.clamp(from, self.committed.len());
            while !self.committed.is_char_boundary(at) {
                at -= 1;
            }
            join(&mut with, after(&self.committed[from..at], from));
            join(&mut with, mark);
            from = at;
        }
        join(&mut with, after(&self.committed[from..], from));
        with
    }
}

/// The committed text from offset `from` on, without the space that joined
/// it to the text before.
fn after(part: &str, from: usize) -> &str {
    if from > 0 {
        part.strip_prefix(' ').unwrap_or(part)
    } else {
        part
    }
}

impl Live {
    /// A recording that the listener has ended, with its text so far.
    #[cfg(feature = "listen")]
    fn ended(boundary: Boundary, text: TextState) -> Self {
        debug_assert!(boundary.ended());
        Self {
            #[cfg(test)]
            detector: None,
            boundary,
            partial: FrameBuffer::default(),
            text,
        }
    }

    pub fn job(&mut self) -> Option<Job> {
        self.text.job(&self.boundary)
    }

    pub fn snapshot(&self) -> Snapshot {
        let received = self.boundary.audio().len() + self.partial.tail().len();
        self.text.snapshot(&self.boundary, received)
    }
}

/// A recording a test feeds itself, to try the text's rules without a
/// listener. It cuts a full piece when the next frame arrives.
#[cfg(test)]
impl Live {
    /// `detector` hears the audio from its start. Without one, no frame is taken for speech or
    /// silence, so nothing is shown before the end.
    pub fn new(detector: Option<Stream>, threshold: Threshold) -> Self {
        Self {
            detector,
            boundary: Boundary::new(threshold),
            partial: FrameBuffer::default(),
            text: TextState::new(false),
        }
    }

    /// Prepare for a possible [`Self::end_before_submit`] after a clear pause.
    #[must_use]
    pub fn with_submit_word(mut self) -> Self {
        self.text.with_submit_word();
        self
    }

    /// Adds audio. A full piece stays open until the next whole frame,
    /// so ending at exactly [`PIECE_FRAMES`] still gives one piece.
    /// Audio that arrives after the recording has ended is ignored.
    pub fn push(&mut self, mut samples: &[f32]) {
        if self.boundary.ended() {
            return;
        }
        let mut partial = std::mem::take(&mut self.partial);
        while let Some(frame) = partial.next(&mut samples) {
            self.frame(frame);
        }
        self.partial = partial;
    }

    fn frame(&mut self, frame: &[f32; FRAME_SAMPLES]) {
        let probability = self.detector.as_mut().and_then(|d| d.push(frame).ok());
        self.judged(frame, probability);
    }

    /// Standalone, a full piece is cut when the next frame arrives, before
    /// that frame is added.
    fn judged(&mut self, frame: &[f32; FRAME_SAMPLES], probability: Option<f32>) {
        if let Some(piece) = self.boundary.cut() {
            self.text.cut(piece);
        }
        self.boundary.push_frame(frame, probability);
        self.text.prepare(&self.boundary);
    }

    /// Finish with all the samples received, including trailing silence.
    pub fn end(&mut self) {
        if self.boundary.ended() {
            return;
        }
        let piece = self.boundary.finish(self.partial.tail());
        self.partial.clear();
        self.text.end(piece);
    }

    /// End after a submit detection. Remove only a short last word clearly
    /// separated from the dictation, and report whether it was removed.
    /// As in the listener, never undo a piece cut to remove a split word.
    pub fn end_before_submit(&mut self) -> bool {
        if self.boundary.ended() {
            return false;
        }
        let removed = self.boundary.remove_last_word();
        if removed {
            self.partial.clear();
            self.text.word_removed();
        }
        self.end();
        removed
    }

    /// Accept only a result for the request still outstanding. A worker may
    /// finish just before a cancellation and deliver its answer afterwards.
    pub fn apply(&mut self, job: &Job, transcript: &Transcript) {
        self.text.apply(job, transcript);
    }

    /// The final text of a piece. Ignored for a request no longer
    /// outstanding. Given a preview, it releases the request as
    /// [`Self::abandon`] does, since a preview has no final text.
    pub fn apply_final(&mut self, job: &Job, text: String) {
        self.text.apply_final(job, text);
    }

    /// Give up a job, which is handed out again if still needed, with no
    /// limit. Unlike [`Self::retry`], it never fails a piece.
    pub fn abandon(&mut self, job: &Job) {
        self.text.release(job);
    }

    /// The final text, once [`Snapshot::done`]. Pieces whose final failed
    /// are left out; [`Snapshot::committed_with`] marks them.
    pub fn text(&self) -> Option<String> {
        let snapshot = self.snapshot();
        snapshot.done.then_some(snapshot.committed)
    }

    /// The pieces cut off so far, in samples.
    pub fn pieces(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.text.pieces()
    }
}

/// Joins the texts of two pieces with one space.
fn join(text: &mut String, more: &str) {
    if more.is_empty() {
        return;
    }
    if !text.is_empty() {
        text.push(' ');
    }
    text.push_str(more);
}
