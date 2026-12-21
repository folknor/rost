//! Text while someone speaks.
//!
//! [`Live`] takes 16 kHz mono audio as it arrives and hands out [`Job`]s: transcriptions of the
//! audio so far, which the caller runs on [`roest_whisper::Engine`] on a thread of its own, without
//! holding `Live`, and hands back with [`Live::apply`]. [`Live::snapshot`] gives the text so far in
//! two parts: words that will not change any more, and words that still may.
//! Callers with their own detector can use [`Boundary`] for just the audio pieces.
//! [`LiveListener`] gives the same text for each dictation of a [`crate::listen::Listener`],
//! read from the listener's own recording.
//!
//! What the final text is:
//!
//! - Once a piece reaches [`PIECE_FRAMES`], it is cut at the longest pause leaving at least
//!   [`MIN_PIECE_FRAMES`] before it, or after the frame least like speech. `Live` cuts when
//!   the next whole frame arrives. `LiveListener` cuts where the listener does, on the frame
//!   that filled the piece once nothing about that frame ends the dictation.
//!   That is the rule røst types by. Pieces do not overlap and are transcribed on their own, with no
//!   text from another piece, and their texts are joined.
//! - A recording of up to [`PIECE_FRAMES`] whole frames needs at most one final call.
//!   A clearly quiet recording can skip the call, and removing a submit word can shorten
//!   the audio sent to it.
//! - A piece is left out if every whole frame of it is clearly quiet. A frame the detector failed on
//!   is not quiet. Less than a frame at the very end goes with the last piece.
//! - A piece whose final failed leaves a gap, which [`Snapshot::gaps`] locates.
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
//!
//! Prepare final options once with [`Engine::prepare_options`] and previews with
//! [`Job::prepare_preview`]. Pass both to [`Job::run`]. Use the same engine and options
//! for all final jobs. Only previews may use a smaller model. Pushing audio or ending can cancel a job.
//! Hand each job back once: with its result, with [`Live::fail_final`] if it failed for good, or
//! with [`Live::retry`] if it was interrupted and may run again. A completed preview never counts
//! as final. A final run before its piece is cut counts only once the cut matches it.
//!
//! [`Live::apply`] passes text on as the model wrote it, repetitions and all.
//! For the text røst types, run finals through [`filter::Cleaner`] and give
//! the result to [`Live::apply_final`].

use std::ops::Range;

use crate::vad::{FRAME_SAMPLES, FrameBuffer, SAMPLE_RATE, Stream, Threshold};
use roest_whisper::{Cancel, Engine, PreparedOptions, Result, Transcript};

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

pub use crate::segmentation::{AudioPiece, Boundary, MIN_PIECE_FRAMES, PIECE_FRAMES};

const _: () = assert!(SAMPLE_RATE == roest_whisper::SAMPLE_RATE);
const _: () = assert!(PIECE_FRAMES * FRAME_SAMPLES == policy::LONGEST_CLIP);
#[cfg(feature = "listen")]
pub use dictation::{
    CONSUMER_LAG, Decoders, Diagnostic, Dictation, JobOutcome, OVERFLOW, Overflow, SHUTDOWN,
    Settings, Source, Update, Updates,
};
pub use job::Job;
#[cfg(feature = "listen")]
pub use listener::{Finished, ListenerEvent, LiveListener};
use text::TextState;
pub use text::{FinalText, PieceText};

/// A detector or scheduling decision, with offsets in samples from recording start.
#[derive(Debug)]
pub enum Event {
    DetectorFailed { at: usize, error: crate::vad::Error },
    Cut { range: Range<usize>, forced: bool },
    QuietDiscarded { range: Range<usize> },
    JobCancelled { range: Range<usize>, preview: bool },
}

/// Audio that is arriving, divided into pieces, and the text of each.
pub struct Live {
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
    /// `detector` hears the audio from its start. Without one, no frame is taken for speech or
    /// silence, so nothing is shown before the end. Recordings shorter than one
    /// frame do not produce a transcription. Longer recordings keep all samples.
    pub fn new(detector: Option<Stream>, threshold: Threshold) -> Self {
        Self {
            detector,
            boundary: Boundary::new(threshold),
            partial: FrameBuffer::default(),
            text: TextState::new(false),
        }
    }

    /// A recording that the listener has ended, with its text so far.
    #[cfg(feature = "listen")]
    fn ended(boundary: Boundary, text: TextState) -> Self {
        debug_assert!(boundary.ended());
        Self {
            detector: None,
            boundary,
            partial: FrameBuffer::default(),
            text,
        }
    }

    /// Report detector and scheduling decisions synchronously to the caller.
    #[must_use]
    pub fn with_observer(mut self, observer: fn(Event)) -> Self {
        self.text.observer = Some(observer);
        self
    }

    /// Prepare for a possible [`Self::end_before_submit`] after a clear pause.
    /// Leave this off if the caller has no submit word.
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
        let probability = match self.detector.as_mut().map(|d| d.push(frame)) {
            Some(Ok(probability)) => Some(probability),
            Some(Err(error)) => {
                if let Some(observer) = self.text.observer {
                    observer(Event::DetectorFailed {
                        at: self.boundary.audio().len(),
                        error,
                    });
                }
                None
            }
            None => None,
        };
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

    /// Cut pieces and possible finals take priority over a fresh preview.
    pub fn job(&mut self) -> Option<Job> {
        self.text.job(&self.boundary)
    }

    /// Accept only a result for the request still outstanding. A worker may
    /// finish just before a cancellation and deliver its answer afterwards.
    pub fn apply(&mut self, job: &Job, transcript: &Transcript) {
        self.text.apply(job, transcript);
    }

    /// A preview's result, shown as `text`, which the caller decided from
    /// it, such as with [`filter::preview_text`]. Given a final, the same as
    /// [`Self::apply_final`].
    pub fn apply_preview(&mut self, job: &Job, transcript: &Transcript, text: String) {
        self.text.apply_preview(job, transcript, text);
    }

    /// The final text of a piece, as the caller decided it from the job's
    /// result. Ignored for a request no longer outstanding. Given a preview,
    /// it releases the request as [`Self::abandon`] does, since a preview has
    /// no final text.
    pub fn apply_final(&mut self, job: &Job, text: String) {
        self.text.apply_final(job, text);
    }

    /// A final failed for good. Its piece gets no text, which leaves a gap in
    /// [`Snapshot::gaps`]. A final run before its piece was cut never fails
    /// the piece: it is run again once the piece is cut, whether the cut
    /// came before the failure or after it. For a preview, the same as
    /// [`Self::abandon`].
    pub fn fail_final(&mut self, job: &Job) {
        self.text.fail_final(job);
    }

    /// Give up an interrupted job. It is handed out again if still needed. The
    /// final of a cut piece retried too often fails as with
    /// [`Self::fail_final`]. Retrying a final run before its cut does not count.
    pub fn retry(&mut self, job: &Job) {
        self.text.retry(job);
    }

    /// Give up a job, which is handed out again if still needed, with no
    /// limit. Unlike [`Self::retry`], it never fails a piece.
    pub fn abandon(&mut self, job: &Job) {
        self.text.release(job);
    }

    pub fn snapshot(&self) -> Snapshot {
        let received = self.boundary.audio().len() + self.partial.tail().len();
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

/// Transcribes a whole recording as [`Live`] would in the end, one piece after the other.
pub fn transcribe(
    engine: &Engine,
    options: &PreparedOptions,
    detector: Option<Stream>,
    threshold: Threshold,
    samples: &[f32],
    cancel: Cancel<'_>,
) -> Result<String> {
    transcribe_with(detector, threshold, samples, cancel, |job| {
        Ok(job.run_final(engine, options, cancel)?.transcript.text())
    })
}

/// As [`transcribe`], with each piece cleaned by `cleaner` as røst types it.
pub fn transcribe_clean(
    engine: &Engine,
    options: &PreparedOptions,
    cleaner: &filter::Cleaner,
    detector: Option<Stream>,
    threshold: Threshold,
    samples: &[f32],
    cancel: Cancel<'_>,
) -> Result<String> {
    transcribe_with(detector, threshold, samples, cancel, |job| {
        cleaner
            .final_text(job, engine, options, cancel, &mut |_| {})
            .map(|(text, _)| text)
    })
}

fn transcribe_with(
    detector: Option<Stream>,
    threshold: Threshold,
    samples: &[f32],
    cancel: Cancel<'_>,
    mut final_text: impl FnMut(&Job) -> Result<String>,
) -> Result<String> {
    let mut live = Live::new(detector, threshold);
    live.push(samples);
    // End before requesting any jobs. Whole-recording callers such as score
    // only run finals, so their chosen margin applies to every decode.
    live.end();
    while let Some(job) = live.job() {
        cancel.check()?;
        let text = final_text(&job)?;
        live.apply_final(&job, text);
    }
    Ok(live.text().unwrap_or_default())
}
