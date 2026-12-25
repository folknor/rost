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
//! A driver thread panic sets [`Settings::shutdown`], abandons open dictations and closes the
//! updates. [`Dictation::push`] returns [`PushError::Stopped`]. Joining or dropping the driver
//! propagates the panic.
//!
//! What the final text is:
//!
//! - If the frame that fills a 28 s piece does not end the dictation, the listener cuts at the
//!   midpoint of the longest eligible pause, or after the frame least like speech. If that
//!   leaves fewer than four detector frames, it repeats the search without the last four.
//!   This leaves enough audio for a decode even if input stops immediately. The earliest
//!   cut is 312 detector frames (10 s rounded down). These limits stay fixed across decoder
//!   settings so every consumer transcribes the same non-overlapping pieces. Each piece is
//!   transcribed on its own and the texts are joined.
//! - A clearly quiet recording can skip the call, and removing a submit word can shorten the
//!   audio sent to it.
//! - A piece is left out if every whole frame of it is clearly quiet. A frame the detector failed on
//!   is not quiet. Less than a frame at the very end goes with the last piece.
//!   An audible final shorter than 110 ms is padded with silence to 110 ms for decoding.
//! - Each piece is cleaned by [`Cleaner`](crate::transcribe::Cleaner). A piece whose final failed is
//!   [`PieceText::Failed`](crate::transcribe::PieceText::Failed), which
//!   [`FinalText::render`](crate::transcribe::FinalText::render) marks.
//!   [`FinalText::failures`](crate::transcribe::FinalText::failures) gives the cause of each gap.
//!
//! What is shown while someone speaks:
//!
//! - Committed: the texts of the pieces already cut off and transcribed. They never change.
//! - Tentative: previews of the growing piece. The display keeps earlier preview text while
//!   updating a short tail. After about 6 s the next preview can start fresh at a pause.
//!   After 8 s it starts fresh even without a pause. A worker catching up decodes at most
//!   10 s per preview. Fast guesses may wait for a second reading, by default up to
//!   the first result covering another eight frames. See [`PreviewPolicy`].
//!   A preview that fails is not repeated on the same audio. The next one covers more, or
//!   goes on after it if the worker is catching up. Its words are then missing until the piece is final.
//!   All of it can change at the final decode.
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

use crate::transcribe::join;

pub use crate::listen::{DictationId, Dropped, Kept, Lost};
pub use dictation::{
    Decoders, Diagnostic, Dictation, JobOutcome, PreviewPolicy, PushError, Settings, Source,
    Update, Updates,
};
use job::Job;
use listener::{ListenerEvent, LiveListener};
use text::TextState;

/// The text of a dictation while it is spoken. [`Update::Done`] has the final text.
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
