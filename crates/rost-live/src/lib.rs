//! Text while someone speaks.
//!
//! [`Live`] takes 16 kHz mono audio as it arrives and hands out [`Job`]s: transcriptions of the
//! audio so far, which the caller runs on [`rost_whisper::Engine`] on a thread of its own, without
//! holding `Live`, and hands back with [`Live::apply`]. [`Live::snapshot`] gives the text so far in
//! two parts: words that will not change any more, and words that still may.
//!
//! What the final text is:
//!
//! - The recording is divided into pieces only when what is not divided yet reaches 28 s, at the
//!   longest pause that leaves at least 10 s before it, or else after the frame least like speech.
//!   That is the rule røst types by. Pieces do not overlap and are transcribed on their own, with no
//!   text from another piece, and their texts are joined.
//! - So a recording of up to 28 s is transcribed in one call on all of it, and its final text is
//!   exactly what that call gives, with the same options.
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
//! Use the same engine and options for all final jobs. Only [`Job::is_preview`] jobs may use a
//! smaller model. Pushing audio or ending can cancel a job. Pass interrupted jobs back with
//! [`Live::abandon`]. A completed preview never counts as final.
//!
//! Text is passed on as the model wrote it, repetitions and all.

use std::ops::Range;

use rost_vad::{FRAME_SAMPLES, SAMPLE_RATE, Stream, Threshold};
use rost_whisper::{Cancel, Engine, Result, TranscribeOptions, Transcript};

mod boundary;
mod job;
mod preview;
#[cfg(test)]
mod tests;

use boundary::Boundary;
pub use boundary::{MIN_PIECE_FRAMES, PIECE_FRAMES};
pub use job::Job;
use job::Pending;
use preview::Preview;

/// Audio that is arriving, divided into pieces, and the text of each.
pub struct Live {
    detector: Option<Stream>,
    boundary: Boundary,
    audio: Vec<f32>,
    inputs: job::Inputs,
    /// Start of the growing piece in samples.
    open: usize,
    pieces: Vec<Piece>,
    preview: Preview,
    /// Leave the last visible text on screen while replacing it at a cut.
    held: Option<(Range<usize>, String)>,
    /// A possible upcoming cut or submit boundary, never published on a guess.
    candidate: Option<Piece>,
    submit: bool,
    ended: bool,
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
    /// Text that may still change. It follows `committed`.
    pub tentative: String,
    /// The samples, from the start of the recording, that `tentative` was transcribed from.
    pub tentative_range: Option<Range<usize>>,
    /// Samples received.
    pub received: usize,
    /// The recording has ended and every piece has its text, so `committed` is the final text.
    pub done: bool,
}

impl Live {
    /// `detector` hears the audio from its start. Without one, no frame is taken for speech or
    /// silence, so nothing is left out and nothing is shown before the end.
    pub fn new(detector: Option<Stream>, threshold: Threshold) -> Self {
        Self {
            detector,
            boundary: Boundary::new(threshold),
            audio: Vec::new(),
            inputs: job::Inputs::default(),
            open: 0,
            pieces: Vec::new(),
            preview: Preview::default(),
            held: None,
            candidate: None,
            submit: false,
            ended: false,
        }
    }

    /// Prepare for a possible [`Self::end_before_submit`] after a clear pause.
    /// Leave this off if the caller has no submit word.
    #[must_use]
    pub fn with_submit_word(mut self) -> Self {
        self.submit = true;
        self
    }

    /// Adds audio. Cuts off a piece when the growing one is full and more audio comes, so that a
    /// recording that ends at exactly 28 s is still one piece.
    pub fn push(&mut self, samples: &[f32]) {
        assert!(samples.is_empty() || !self.ended, "audio after the end");
        for &sample in samples {
            self.audio.push(sample);
            if self.audio.len() - self.open
                == (self.boundary.probabilities.len() + 1) * FRAME_SAMPLES
            {
                self.frame_done();
            }
        }
    }

    /// The last whole frame has arrived.
    fn frame_done(&mut self) {
        let end = self.audio.len();
        let frame: &[f32; FRAME_SAMPLES] = self.audio[end - FRAME_SAMPLES..]
            .try_into()
            .expect("a whole frame");
        let probability = self.detector.as_mut().and_then(|d| d.push(frame).ok());
        self.judged(probability);
    }

    fn judged(&mut self, probability: Option<f32>) {
        if self.boundary.probabilities.len() == PIECE_FRAMES {
            self.cut();
        }
        self.boundary.probabilities.push(probability);
        self.prepare();
    }

    /// Only an already known sample can be a candidate end. Ordinary silence
    /// adds real samples right up to end(), so trimming or predicting a silent
    /// tail would change the transcription. Near 28 s, get a head start on the
    /// likely cut. A longer pause can still move it.
    fn prepare(&mut self) {
        let frames = &self.boundary.probabilities;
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
            .map(|at| self.open..self.open + at * FRAME_SAMPLES);
        if self.candidate.as_ref().map(|p| &p.range) != range.as_ref() {
            self.candidate = range.map(Piece::new);
            if self.candidate.is_some() {
                self.preview.pending = None;
            }
        }
    }

    fn seal(&mut self, end: usize, quiet: bool) {
        let range = self.open..end;
        let candidate = self.candidate.take();
        if !quiet {
            // Transfer an in-flight request too. Dropping a different
            // candidate cancels it, even if its answer is on the way.
            let piece = candidate
                .filter(|p| p.range == range)
                .unwrap_or_else(|| Piece::new(range));
            self.pieces.push(piece);
        }
        self.open = end;
    }

    fn cut(&mut self) {
        // A forced boundary can split a word. The final contract calls for
        // independent non-overlapping pieces even when a whole long decode
        // would choose other words. On npsc-long at beam 5, small had 16
        // word errors either way and medium had 15 whole, 17 in pieces.
        // One clip cannot justify changing the cut or stitching the texts.
        let (cut, quiet) = self.boundary.cut();
        let end = self.open + cut.at * FRAME_SAMPLES;
        self.held = self.preview.shown(self.open).filter(|(r, _)| r.end > end);
        self.preview = Preview::default();
        self.seal(end, quiet);
    }

    /// Finish with all the samples received, including trailing silence.
    pub fn end(&mut self) {
        if self.ended {
            return;
        }
        self.ended = true;
        let quiet = self.boundary.quiet();
        if !quiet && let Some(shown) = self.preview.shown(self.open) {
            self.held = Some(shown);
        }
        self.preview = Preview::default();
        self.seal(self.audio.len(), quiet);
    }

    /// End after a submit detection. Remove only a short last word clearly
    /// separated from the dictation, and report whether it was removed.
    /// As in the listener, never undo a piece cut to remove a split word.
    pub fn end_before_submit(&mut self) -> bool {
        if self.ended {
            return false;
        }
        let start = self.boundary.last_word_start();
        if let Some(at) = start {
            self.boundary.probabilities.truncate(at);
            self.audio.truncate(self.open + at * FRAME_SAMPLES);
            self.preview = Preview::default();
            self.held = None;
        }
        self.end();
        start.is_some()
    }

    /// Cut pieces and possible finals take priority over a fresh preview.
    pub fn job(&mut self) -> Option<Job> {
        for piece in self.pieces.iter_mut().chain(&mut self.candidate) {
            if piece.text.is_none() && piece.pending.is_none() {
                return Some(Job::request(
                    &mut piece.pending,
                    &mut self.inputs.piece,
                    &self.audio,
                    piece.range.clone(),
                    false,
                ));
            }
        }
        if self.ended {
            return None;
        }
        self.preview
            .job(self.open, &self.audio, &mut self.inputs, &self.boundary)
    }

    /// Accept only a result for the request still outstanding. A worker may
    /// finish just before a cancellation and deliver its answer afterwards.
    pub fn apply(&mut self, job: &Job, transcript: &Transcript) {
        if job.is_preview() {
            self.preview.apply(job, transcript.text());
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
        let mut pending = None;
        for piece in &self.pieces {
            // Publish a cut that would take words off the screen together
            // with its replacement preview. Keep what was already visible
            // meanwhile, never accepting another result across the cut.
            if !self.ended
                && self.held.as_ref().is_some_and(|(r, _)| {
                    r.start == piece.range.start
                        && self.preview.missing(self.open, r.end, &self.boundary)
                })
            {
                pending = Some(piece.range.start);
                break;
            }
            let Some(text) = &piece.text else {
                pending = Some(piece.range.start);
                break;
            };
            join(&mut committed, text);
        }
        let shown = match pending {
            Some(start) => self.held.clone().filter(|(range, _)| range.start == start),
            None => self.preview.shown(self.open),
        };
        let (tentative_range, tentative) = match shown {
            Some((range, text)) => (Some(range), text),
            None => (None, String::new()),
        };
        Snapshot {
            committed,
            tentative,
            tentative_range,
            received: self.audio.len(),
            done: self.ended && pending.is_none(),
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
    options: &TranscribeOptions,
    detector: Option<Stream>,
    threshold: Threshold,
    samples: &[f32],
    cancel: Cancel<'_>,
) -> Result<String> {
    let mut live = Live::new(detector, threshold);
    live.push(samples);
    live.end();
    while let Some(job) = live.job() {
        let transcript = job.run(engine, options, cancel)?;
        live.apply(&job, &transcript);
    }
    Ok(live.text().unwrap_or_default())
}
