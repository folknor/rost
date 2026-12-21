//! Text while someone speaks.
//!
//! [`Live`] takes 16 kHz mono audio as it arrives and hands out [`Job`]s: transcriptions of the
//! audio so far, which the caller runs on [`rost_whisper::Engine`] on a thread of its own, without
//! holding `Live`, and hands back with [`Live::apply`]. [`Live::snapshot`] gives the text so far in
//! two parts: words that will not change any more, and words that still may.
//! Callers with their own detector can use [`Boundary`] for just the audio pieces.
//!
//! What the final text is:
//!
//! - Once a piece reaches [`PIECE_FRAMES`], the next whole frame triggers a cut at the
//!   longest pause leaving at least [`MIN_PIECE_FRAMES`] before it, or after the frame
//!   least like speech.
//!   That is the rule røst types by. Pieces do not overlap and are transcribed on their own, with no
//!   text from another piece, and their texts are joined.
//! - A recording of up to [`PIECE_FRAMES`] whole frames needs at most one final call.
//!   A clearly quiet recording can skip the call, and removing a submit word can shorten
//!   the audio sent to it.
//! - A piece is left out if every whole frame of it is clearly quiet. A frame the detector failed on
//!   is not quiet. Less than a frame at the very end goes with the last piece.
//!
//! What is shown while someone speaks:
//!
//! - Committed: the texts of the pieces already cut off and transcribed. They never change.
//! - Tentative: previews of the growing piece. The display keeps earlier preview text while
//!   updating a short tail. Fast guesses may wait for a second reading, up to the
//!   first result covering another 256 ms. All of it can change at the final decode.
//!   When a cut falls inside that text, the display holds it until the cut and the
//!   remaining speech have replacement text or the recording ends.
//! - Nothing is shown before the detector has heard speech. That does not decide the final text.
//!
//! Prepare final options once with [`Engine::prepare_options`] and previews with
//! [`Job::prepare_preview`]. Pass both to [`Job::run`]. Use the same engine and options
//! for all final jobs. Only previews may use a smaller model. Pushing audio or ending can cancel a job. Pass interrupted jobs back with
//! [`Live::abandon`]. A completed preview never counts as final.
//!
//! Text is passed on as the model wrote it, repetitions and all.

use std::ops::Range;

use rost_vad::{FRAME_SAMPLES, SAMPLE_RATE, Stream, Threshold};
use rost_whisper::{Cancel, Engine, PreparedOptions, Result, Transcript};

mod boundary;
mod job;
pub mod policy;
mod preview;
#[cfg(test)]
mod tests;

use boundary::Sealed;
pub use boundary::{AudioPiece, Boundary, MIN_PIECE_FRAMES, PIECE_FRAMES};
pub use job::Job;
use job::Pending;
use preview::Preview;

/// A detector or scheduling decision, with offsets in samples from recording start.
#[derive(Debug)]
pub enum Event {
    DetectorFailed { at: usize, error: rost_vad::Error },
    Cut { range: Range<usize>, forced: bool },
    QuietDiscarded { range: Range<usize> },
    JobCancelled { range: Range<usize>, preview: bool },
}

/// Audio that is arriving, divided into pieces, and the text of each.
pub struct Live {
    detector: Option<Stream>,
    boundary: Boundary,
    /// Samples waiting for a complete detector frame.
    partial: Vec<f32>,
    inputs: job::Inputs,
    pieces: Vec<Piece>,
    preview: Preview,
    /// Leave the last visible text on screen while replacing it at a cut.
    held: Option<(Range<usize>, String)>,
    /// A possible upcoming cut or submit boundary, never published on a guess.
    candidate: Option<Piece>,
    submit: bool,
    observer: Option<fn(Event)>,
}

struct Piece {
    range: Range<usize>,
    text: Option<String>,
    pending: Option<Pending>,
}

impl Piece {
    fn new(range: Range<usize>) -> Self {
        Self {
            range,
            text: None,
            pending: None,
        }
    }

    fn matches(&self, job: &Job) -> bool {
        self.pending.as_ref().is_some_and(|p| p.matches(job))
    }
}

/// The text so far.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    /// Text that will not change any more.
    pub committed: String,
    /// The sample range of the newest piece contributing committed text.
    pub committed_range: Option<Range<usize>>,
    /// Text that may still change. It follows `committed`.
    pub tentative: String,
    /// The samples, from the start of the recording, that `tentative` was transcribed from.
    pub tentative_range: Option<Range<usize>>,
    /// Samples received, excluding any submit word removed at the end.
    pub received: usize,
    /// The recording has ended and every piece has its text, so `committed` is the final text.
    pub done: bool,
}

impl Live {
    /// `detector` hears the audio from its start. Without one, no frame is taken for speech or
    /// silence, so nothing is shown before the end. Recordings shorter than one
    /// frame do not produce a transcription. Longer recordings keep all samples.
    pub fn new(detector: Option<Stream>, threshold: Threshold) -> Self {
        Self {
            detector,
            boundary: Boundary::new(threshold),
            partial: Vec::new(),
            inputs: job::Inputs::default(),
            pieces: Vec::new(),
            preview: Preview::default(),
            held: None,
            candidate: None,
            submit: false,
            observer: None,
        }
    }

    /// Report detector and scheduling decisions synchronously to the caller.
    #[must_use]
    pub fn with_observer(mut self, observer: fn(Event)) -> Self {
        self.observer = Some(observer);
        self
    }

    fn cancel_preview(&mut self) {
        if let Some(pending) = self.preview.pending.take()
            && let Some(observer) = self.observer
        {
            let range = pending.1.clone();
            drop(pending);
            observer(Event::JobCancelled {
                range,
                preview: true,
            });
        }
    }

    fn discard_candidate(&self, candidate: Option<Piece>) {
        if let Some(Piece {
            pending: Some(pending),
            range,
            ..
        }) = candidate
            && let Some(observer) = self.observer
        {
            drop(pending);
            observer(Event::JobCancelled {
                range,
                preview: false,
            });
        }
    }

    /// Prepare for a possible [`Self::end_before_submit`] after a clear pause.
    /// Leave this off if the caller has no submit word.
    #[must_use]
    pub fn with_submit_word(mut self) -> Self {
        self.submit = true;
        self
    }

    /// Adds audio. A full piece stays open until the next whole frame,
    /// so ending at exactly [`PIECE_FRAMES`] still gives one piece.
    /// Audio that arrives after the recording has ended is ignored.
    pub fn push(&mut self, mut samples: &[f32]) {
        if self.boundary.ended() {
            return;
        }
        if !self.partial.is_empty() {
            let need = FRAME_SAMPLES - self.partial.len();
            if samples.len() < need {
                self.partial.extend_from_slice(samples);
                return;
            }
            let mut partial = std::mem::take(&mut self.partial);
            partial.extend_from_slice(&samples[..need]);
            self.frame(partial.as_slice().try_into().expect("a whole frame"));
            partial.clear();
            self.partial = partial;
            samples = &samples[need..];
        }
        let (frames, rest) = samples.as_chunks::<FRAME_SAMPLES>();
        for frame in frames {
            self.frame(frame);
        }
        self.partial.extend_from_slice(rest);
    }

    fn frame(&mut self, frame: &[f32; FRAME_SAMPLES]) {
        let probability = match self.detector.as_mut().map(|d| d.push(frame)) {
            Some(Ok(probability)) => Some(probability),
            Some(Err(error)) => {
                if let Some(observer) = self.observer {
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

    // A forced boundary can split a word. The final contract calls for
    // independent non-overlapping pieces even when a whole long decode
    // would choose other words. On npsc-long at beam 5, small had 16
    // word errors either way and medium had 15 whole, 17 in pieces.
    // One clip cannot justify changing the cut or stitching the texts.
    fn judged(&mut self, frame: &[f32; FRAME_SAMPLES], probability: Option<f32>) {
        if let Some(piece) = self.boundary.cut() {
            if let Some(observer) = self.observer {
                observer(Event::Cut {
                    range: piece.range.clone(),
                    forced: piece.forced,
                });
            }
            self.held = self
                .preview
                .shown(piece.range.start)
                .filter(|(r, _)| r.end > piece.range.end);
            self.cancel_preview();
            self.preview = Preview::default();
            self.seal(piece);
        }
        self.boundary.push_frame(frame, probability);
        self.prepare();
    }

    /// Only an already known sample can be a candidate end. Ordinary silence
    /// adds real samples right up to end(), so trimming or predicting a silent
    /// tail would change the transcription. Near the piece limit, get a head start on the
    /// likely cut. A longer pause can still move it.
    fn prepare(&mut self) {
        let frames = self.boundary.probabilities();
        let open = self.boundary.open();
        let submit = if self.submit {
            self.boundary.last_word_start()
        } else {
            None
        };
        let at = submit.or_else(|| {
            if frames.len() < PIECE_FRAMES - 2 * SAMPLE_RATE / FRAME_SAMPLES {
                return None;
            }
            let cut = self.boundary.proposed_cut();
            // The midpoint of a pause still growing would change every
            // other frame. Wait until it has ended or the piece is full.
            (frames.len() == PIECE_FRAMES
                || frames[cut.at..].iter().any(|&p| !self.boundary.is_quiet(p)))
            .then_some(cut.at)
        });
        let range = at
            .filter(|&at| frames[..at].iter().any(|&p| !self.boundary.is_quiet(p)))
            .map(|at| open..open + at * FRAME_SAMPLES);
        if self.candidate.as_ref().map(|p| &p.range) != range.as_ref() {
            let old = std::mem::replace(&mut self.candidate, range.map(Piece::new));
            self.discard_candidate(old);
            if self.candidate.is_some() {
                self.cancel_preview();
            }
        }
    }

    fn seal(&mut self, Sealed { range, quiet, .. }: Sealed) {
        let candidate = self.candidate.take();
        if quiet {
            self.discard_candidate(candidate);
            if !range.is_empty()
                && let Some(observer) = self.observer
            {
                observer(Event::QuietDiscarded { range });
            }
        } else if candidate.as_ref().is_some_and(|piece| piece.range == range) {
            self.pieces.extend(candidate);
        } else {
            self.discard_candidate(candidate);
            self.pieces.push(Piece::new(range));
        }
    }

    /// Finish with all the samples received, including trailing silence.
    pub fn end(&mut self) {
        if self.boundary.ended() {
            return;
        }
        let piece = self.boundary.finish(&self.partial);
        self.partial.clear();
        if !piece.quiet
            && let Some(shown) = self.preview.shown(piece.range.start)
        {
            self.held = Some(shown);
        }
        self.cancel_preview();
        self.preview = Preview::default();
        self.seal(piece);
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
            self.cancel_preview();
            self.preview = Preview::default();
            self.held = None;
        }
        self.end();
        removed
    }

    /// Cut pieces and possible finals take priority over a fresh preview.
    pub fn job(&mut self) -> Option<Job> {
        for piece in self.pieces.iter_mut().chain(&mut self.candidate) {
            if piece.text.is_none() && piece.pending.is_none() {
                return Some(Job::request(
                    &mut piece.pending,
                    &mut self.inputs.piece,
                    self.boundary.audio(),
                    piece.range.clone(),
                    false,
                ));
            }
        }
        if self.boundary.ended() {
            return None;
        }
        self.preview.job(&mut self.inputs, &self.boundary)
    }

    /// Accept only a result for the request still outstanding. A worker may
    /// finish just before a cancellation and deliver its answer afterwards.
    pub fn apply(&mut self, job: &Job, transcript: &Transcript) {
        if job.is_preview() {
            self.preview.apply(job, transcript);
        } else if let Some(piece) = self
            .pieces
            .iter_mut()
            .chain(&mut self.candidate)
            .find(|piece| piece.matches(job))
        {
            piece.text = Some(transcript.text());
            piece.pending = None;
        }
    }

    /// Give up a failed or interrupted job. Retry it only if still needed.
    pub fn abandon(&mut self, job: &Job) {
        if self
            .preview
            .pending
            .as_ref()
            .is_some_and(|p| p.matches(job))
        {
            self.preview.pending = None;
        } else if let Some(piece) = self
            .pieces
            .iter_mut()
            .chain(&mut self.candidate)
            .find(|piece| piece.matches(job))
        {
            piece.pending = None;
        }
    }

    pub fn snapshot(&self) -> Snapshot {
        let mut committed = String::new();
        let mut committed_range = None;
        let mut pending = None;
        for piece in &self.pieces {
            // Publish a cut that would take words off the screen together
            // with its replacement preview. Keep what was already visible
            // meanwhile, never accepting another result across the cut.
            if !self.boundary.ended()
                && self.held.as_ref().is_some_and(|(r, _)| {
                    r.start == piece.range.start && self.preview.missing(r.end, &self.boundary)
                })
            {
                pending = Some(piece.range.start);
                break;
            }
            let Some(text) = &piece.text else {
                pending = Some(piece.range.start);
                break;
            };
            if !text.is_empty() {
                join(&mut committed, text);
                committed_range = Some(piece.range.clone());
            }
        }
        let shown = match pending {
            Some(start) => self.held.clone().filter(|(range, _)| range.start == start),
            None => self.preview.shown(self.boundary.open()),
        };
        let (tentative_range, tentative) = match shown {
            Some((range, text)) => (Some(range), text),
            None => (None, String::new()),
        };
        Snapshot {
            committed,
            committed_range,
            tentative,
            tentative_range,
            received: self.boundary.audio().len() + self.partial.len(),
            done: self.boundary.ended() && pending.is_none(),
        }
    }

    /// The final text, once [`Snapshot::done`].
    pub fn text(&self) -> Option<String> {
        let snapshot = self.snapshot();
        snapshot.done.then_some(snapshot.committed)
    }

    /// The pieces cut off so far, in samples.
    pub fn pieces(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.pieces.iter().map(|p| p.range.clone())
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
    let mut live = Live::new(detector, threshold);
    live.push(samples);
    // End before requesting any jobs. Whole-recording callers such as score
    // only run finals, so their chosen margin applies to every decode.
    live.end();
    while let Some(job) = live.job() {
        cancel.check()?;
        let report = job.run_final(engine, options, cancel)?;
        live.apply(&job, &report.transcript);
    }
    Ok(live.text().unwrap_or_default())
}
