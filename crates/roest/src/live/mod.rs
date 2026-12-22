//! Text while someone speaks, and the text at the end.
//!
//! [`Dictation`] is the one way in: it takes 16 kHz mono audio from a [`Source`], a listener or
//! a whole file, and gives [`Update`]s. Every consumer runs it, the program that types as much as
//! one that shows: while someone speaks, [`Update::Text`] gives a [`Snapshot`] in two parts, words
//! that will not change any more and words that still may.
//!
//! [`Update::Ended`] means recording has stopped. Every dictation that starts ends exactly once,
//! with [`Update::Done`] or [`Update::Abandoned`]. `Done` gives the
//! [`FinalText`](crate::transcribe::FinalText) and the last snapshot shown, if any. The two can differ.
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
//! - Each piece is cleaned by [`Cleaner`](crate::transcribe::Cleaner). A piece whose final failed is
//!   [`PieceText::Failed`](crate::transcribe::PieceText::Failed), which
//!   [`FinalText::render`](crate::transcribe::FinalText::render) marks.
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

use std::ops::Range;

mod dictation;
mod inputs;
mod job;
mod listener;
mod piece;
mod preview;
#[cfg(test)]
mod tests;
mod text;

use crate::segmentation::Boundary;
use crate::transcribe::join;

pub use crate::listen::{DictationId, Dropped, Kept, Lost};
pub use dictation::{
    Decoders, Diagnostic, Dictation, JobOutcome, Overflow, Settings, Source, Update, Updates,
};
use job::Job;
use listener::{ListenerEvent, LiveListener};
use text::TextState;

/// A recording that has ended, with jobs possibly still in flight.
struct Live {
    boundary: Boundary,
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
    /// Sample span from the first to the last preview window contributing text,
    /// relative to the recording. Windows may skip silence between them.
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
    fn ended(boundary: Boundary, text: TextState) -> Self {
        debug_assert!(boundary.ended());
        Self { boundary, text }
    }

    pub fn job(&mut self) -> Option<Job> {
        self.text.job(&self.boundary)
    }
}

#[cfg(test)]
impl Live {
    pub fn snapshot(&self) -> Snapshot {
        let received = self.boundary.audio().len();
        self.text.snapshot(&self.boundary, received)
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
