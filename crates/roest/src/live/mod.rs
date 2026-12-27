//! Text while someone speaks, and the text at the end.
//!
//! [`Dictation`] is the one way in: it takes 16 kHz mono audio from a [`Source`], a listener or
//! a whole file, and gives [`Update`]s. Every consumer runs it, the program that types as much as
//! one that shows: while someone speaks, [`Update::Text`] gives a [`Snapshot`] in two parts, words
//! that will not change any more and words that still may. For audio that is all there already,
//! [`Dictation::run`] feeds and reads in one call.
//!
//! Read the updates at any pace. The driver never waits for one to be read, and a slow reader
//! misses only texts that a newer one of the same dictation has replaced. All else waits for it,
//! until it drops its [`Updates`], which stops the driver.
//!
//! [`Update::Ended`] means recording has stopped. Every dictation that starts ends exactly once,
//! with [`Update::Done`] or [`Update::Abandoned`]. `Done` gives the
//! [`FinalText`](crate::transcribe::FinalText) and the last snapshot shown, if any. The two can differ.
//!
//! A [`StopHandle`] stops the driver at once from any thread. A panic of a driver thread stops it
//! too, which [`StopHandle::stopped`] tells. Either way open dictations are abandoned, the
//! updates close and [`Dictation::push`] returns [`PushError::Stopped`]. Joining or dropping the
//! driver from outside its threads propagates the panic. From a listener observer or
//! [`Settings::notes`], either operation stops the driver without waiting. These callbacks must
//! never wait for the driver, including through [`Dictation::feed`] or [`Updates::recv`].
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
//! - The last piece is transcribed up to 1.2 s (37 detector frames) after its last sound, however
//!   the dictation ends. Anything counts as sound in which the detector finds even a trace of speech. So the final
//!   can begin in a pause that may turn out to be the end, before the listener or the caller knows
//!   that it is, and is ready sooner. If someone speaks on it is stopped, though with a submit word
//!   only once what is said is too long for the word, unless its range is where a cut may fall. One
//!   that is done by then is kept for that. Whether it began early never changes the text.
//! - A piece is left out if every whole frame of it is clearly quiet, even if some have traces
//!   of speech. Traces affect where to trim a piece that qualifies for transcription.
//!   A detector failure counts as sound. Less than a frame at the very end goes with the last piece,
//!   unless that ends in 1.2 s of silence.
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
//!   Once a preview has heard three frames of unbroken silence, further silence
//!   alone does not refresh it. A preview that fails is not repeated on the same audio.
//!   The next one covers more, or goes on after it if the worker is catching up.
//!   Each skipped window leaves an offset in [`Snapshot::tentative_gaps`] until
//!   a new result replaces that part of the text, and [`Snapshot::tentative_with`]
//!   marks it. The gap is known when the next window starts, so it can show from the update
//!   after that. At either kind of rollover the display keeps the visible guess and discards
//!   unconfirmed corrections. In a pause of 1.2 s the last guess is shown without waiting, since
//!   more silence gives no other. A successful final search for that pause replaces
//!   the previews as tentative text. If speech resumes, previews continue after it.
//!   All of it can change when the piece ends.
//!   At a cut, whole windows to its right can be reused. Speech between the cut
//!   and those windows gets a preview of its own if it fits, with a gap on failure.
//!   Otherwise previews start over. The display holds the old text until the cut
//!   and remaining speech have replacements or the recording ends.
//! - Nothing is shown before the detector has heard speech. That does not decide the final text.
//! - Without previews ([`Decoders::new`]), only committed text is shown. The final text is the same.

use std::ops::Range;
use std::sync::Arc;

#[doc(hidden)]
pub mod bench;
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
    StopHandle, Update, Updates,
};
use job::Job;
pub use job::{JobInfo, Phase};
use listener::{ListenerEvent, LiveListener};
use text::TextState;

/// The text of a dictation while it is spoken. [`Update::Done`] has the final text.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Snapshot {
    /// Text that will not change any more. All views until it grows share it.
    pub committed: Arc<str>,
    /// The sample range of the newest piece contributing committed text.
    pub committed_range: Option<Range<usize>>,
    /// Where in `committed` each piece whose final failed belongs, as byte
    /// offsets in order. Consecutive failures repeat an offset.
    pub gaps: Arc<[usize]>,
    /// Text that may still change. It follows `committed`.
    pub tentative: String,
    /// Where in `tentative` words are missing because their preview failed, as
    /// byte offsets in order. The final text is not affected by these.
    pub tentative_gaps: Vec<usize>,
    /// Sample span from the first to the last tentative result contributing text or
    /// a gap, relative to the recording. Windows may skip silence between them.
    pub tentative_range: Option<Range<usize>>,
}

/// The lengths of the texts, never what was said.
impl std::fmt::Debug for Snapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Snapshot")
            .field("committed_bytes", &self.committed.len())
            .field("committed_range", &self.committed_range)
            .field("gaps", &self.gaps)
            .field("tentative_bytes", &self.tentative.len())
            .field("tentative_gaps", &self.tentative_gaps)
            .field("tentative_range", &self.tentative_range)
            .finish()
    }
}

impl Snapshot {
    // The screen starts blank. Coverage alone does not change what it shows.
    fn changed_from(&self, previous: Option<&Self>) -> bool {
        // Comparing two of the same `Arc` does not read the text.
        type Visible<'a> = (&'a Arc<str>, &'a Arc<[usize]>, &'a str, &'a [usize]);
        fn visible(view: &Snapshot) -> Visible<'_> {
            (
                &view.committed,
                &view.gaps,
                &view.tentative,
                &view.tentative_gaps,
            )
        }
        visible(self) != visible(previous.unwrap_or(&Self::default()))
    }

    /// `committed` with `mark` in each gap, joined like the texts of pieces.
    /// Never panics: offsets out of order, past the end or inside a character
    /// are moved to the nearest place that is not.
    pub fn committed_with(&self, mark: &str) -> String {
        marked(&self.committed, &self.gaps, mark)
    }

    /// `tentative` with `mark` in each gap, like [`Self::committed_with`].
    pub fn tentative_with(&self, mark: &str) -> String {
        marked(&self.tentative, &self.tentative_gaps, mark)
    }
}

fn marked(text: &str, gaps: &[usize], mark: &str) -> String {
    let mut with = String::new();
    let mut from = 0;
    for &at in gaps {
        // Past the end goes to the end, before the last gap to that gap,
        // and inside a character to its start. `from` is a boundary.
        let mut at = at.clamp(from, text.len());
        while !text.is_char_boundary(at) {
            at -= 1;
        }
        join(&mut with, after(&text[from..at], from));
        join(&mut with, mark);
        from = at;
    }
    join(&mut with, after(&text[from..], from));
    with
}

/// The text from offset `from` on, without the space that joined it to the
/// text before.
fn after(part: &str, from: usize) -> &str {
    if from > 0 {
        part.strip_prefix(' ').unwrap_or(part)
    } else {
        part
    }
}
