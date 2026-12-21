use std::ops::Range;

use roest_whisper::Transcript;

use crate::live::job::{Inputs, Job, Pending};
use crate::live::preview::Preview;
use crate::live::{Event, PIECE_FRAMES, Snapshot, join};
use crate::segmentation::{Boundary, Sealed};
use crate::vad::{FRAME_SAMPLES, SAMPLE_RATE};

/// Attempts at the final of a cut piece that [`TextState::retry`] gives
/// again before the piece counts as failed, so that a final that always
/// fails cannot run for ever.
pub(super) const RETRIES: u8 = 2;

/// The text of one recording, read from a [`Boundary`] that someone else
/// feeds and cuts. Standalone [`crate::live::Live`] owns its boundary, while
/// in listener mode the listener does.
pub(super) struct TextState {
    inputs: Inputs,
    pieces: Vec<Piece>,
    preview: Preview,
    /// Leave the last visible text on screen while replacing it at a cut.
    held: Option<(Range<usize>, String)>,
    /// A possible upcoming cut or submit boundary, never published on a guess.
    candidate: Option<Piece>,
    submit: bool,
    /// Hand out preview jobs. Without them the final text is the same: the
    /// pieces and their speculative finals do not depend on previews.
    previews: bool,
    pub observer: Option<fn(Event)>,
}

/// The text of one piece of a finished recording.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PieceText {
    Text(String),
    /// The final of the piece failed for good.
    Failed,
}

/// The final text of a recording, piece by piece.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FinalText {
    pub pieces: Vec<PieceText>,
}

impl FinalText {
    /// Whether any piece has text. A recording whose every piece failed or
    /// came back empty has nothing to type.
    pub fn has_text(&self) -> bool {
        self.pieces
            .iter()
            .any(|piece| matches!(piece, PieceText::Text(text) if !text.is_empty()))
    }

    /// The texts joined with one space, with `mark` where a piece failed.
    pub fn render(&self, mark: &str) -> String {
        let mut text = String::new();
        for piece in &self.pieces {
            match piece {
                PieceText::Text(piece) => join(&mut text, piece),
                PieceText::Failed => join(&mut text, mark),
            }
        }
        text
    }
}

struct Piece {
    range: Range<usize>,
    outcome: Outcome,
    pending: Option<Pending>,
    /// The request pending was made before the piece was cut. Its failure
    /// never counts against the piece, even once the piece is cut.
    speculative: bool,
    /// A speculative final failed: wait for the cut before asking again.
    hold: bool,
    retries: u8,
}

enum Outcome {
    Wanted,
    Text(String),
    /// No text will come. Only a cut piece fails.
    Failed,
}

impl Piece {
    fn new(range: Range<usize>) -> Self {
        Self {
            range,
            outcome: Outcome::Wanted,
            pending: None,
            speculative: false,
            hold: false,
            retries: 0,
        }
    }

    /// Give up the request pending, which may be asked for again.
    fn release(&mut self) {
        self.pending = None;
        self.speculative = false;
    }

    fn matches(&self, job: &Job) -> bool {
        self.pending.as_ref().is_some_and(|p| p.matches(job))
    }
}

impl TextState {
    pub fn new(submit: bool) -> Self {
        Self {
            inputs: Inputs::default(),
            pieces: Vec::new(),
            preview: Preview::default(),
            held: None,
            candidate: None,
            submit,
            previews: true,
            observer: None,
        }
    }

    pub fn with_submit_word(&mut self) {
        self.submit = true;
    }

    pub fn without_previews(&mut self) {
        self.previews = false;
    }

    /// The text of every piece, in order. Meaningful once the snapshot is
    /// done; before that, pieces still waiting are left out.
    pub fn final_text(&self) -> FinalText {
        let pieces = self
            .pieces
            .iter()
            .filter_map(|piece| match &piece.outcome {
                Outcome::Wanted => None,
                Outcome::Text(text) => Some(PieceText::Text(text.clone())),
                Outcome::Failed => Some(PieceText::Failed),
            })
            .collect();
        FinalText { pieces }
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

    // A forced boundary can split a word. The final contract calls for
    // independent non-overlapping pieces even when a whole long decode
    // would choose other words. On npsc-long at beam 5, small had 16
    // word errors either way and medium had 15 whole, 17 in pieces.
    // One clip cannot justify changing the cut or stitching the texts.
    /// A full piece was cut off the boundary.
    pub fn cut(&mut self, piece: Sealed) {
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

    /// Only an already known sample can be a candidate end. Ordinary silence
    /// adds real samples right up to end(), so trimming or predicting a silent
    /// tail would change the transcription. Near the piece limit, get a head start on the
    /// likely cut. A longer pause can still move it.
    pub fn prepare(&mut self, boundary: &Boundary) {
        let frames = boundary.probabilities();
        let open = boundary.open();
        let submit = if self.submit {
            boundary.last_word_start()
        } else {
            None
        };
        let at = submit.or_else(|| {
            if frames.len() < PIECE_FRAMES - 2 * SAMPLE_RATE / FRAME_SAMPLES {
                return None;
            }
            let cut = boundary.proposed_cut();
            // The midpoint of a pause still growing would change every
            // other frame. Wait until it has ended or the piece is full.
            (frames.len() == PIECE_FRAMES
                || frames[cut.at..].iter().any(|&p| !boundary.is_quiet(p)))
            .then_some(cut.at)
        });
        let range = at
            .filter(|&at| frames[..at].iter().any(|&p| !boundary.is_quiet(p)))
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
            // A request still pending keeps its speculative mark.
            self.pieces.extend(candidate.map(|mut piece| {
                piece.hold = false;
                piece
            }));
        } else {
            self.discard_candidate(candidate);
            self.pieces.push(Piece::new(range));
        }
    }

    /// The recording ended with `piece`.
    pub fn end(&mut self, piece: Sealed) {
        if !piece.quiet
            && let Some(shown) = self.preview.shown(piece.range.start)
        {
            self.held = Some(shown);
        }
        self.cancel_preview();
        self.preview = Preview::default();
        self.seal(piece);
    }

    /// A submit word was removed from the end, and with it what was shown of it.
    pub fn word_removed(&mut self) {
        self.cancel_preview();
        self.preview = Preview::default();
        self.held = None;
    }

    /// Cut pieces and possible finals take priority over a fresh preview.
    pub fn job(&mut self, boundary: &Boundary) -> Option<Job> {
        let cut = self.pieces.iter_mut().map(|piece| (piece, false));
        let candidate = self.candidate.iter_mut().filter(|piece| !piece.hold);
        for (piece, speculative) in cut.chain(candidate.map(|piece| (piece, true))) {
            if matches!(piece.outcome, Outcome::Wanted) && piece.pending.is_none() {
                piece.speculative = speculative;
                return Some(Job::request(
                    &mut piece.pending,
                    &mut self.inputs.piece,
                    boundary.audio(),
                    piece.range.clone(),
                    false,
                ));
            }
        }
        if boundary.ended() || !self.previews {
            return None;
        }
        self.preview.job(&mut self.inputs, boundary)
    }

    /// Whether `job` is a request still outstanding here.
    #[cfg_attr(not(feature = "listen"), allow(dead_code))]
    pub fn owns(&self, job: &Job) -> bool {
        self.preview
            .pending
            .as_ref()
            .is_some_and(|p| p.matches(job))
            || self.piece(job).is_some()
    }

    #[cfg_attr(not(feature = "listen"), allow(dead_code))]
    fn piece(&self, job: &Job) -> Option<&Piece> {
        self.pieces
            .iter()
            .chain(&self.candidate)
            .find(|piece| piece.matches(job))
    }

    fn piece_mut(&mut self, job: &Job) -> Option<&mut Piece> {
        self.pieces
            .iter_mut()
            .chain(&mut self.candidate)
            .find(|piece| piece.matches(job))
    }

    pub fn apply(&mut self, job: &Job, transcript: &Transcript) {
        if job.is_preview() {
            self.preview.apply(job, transcript, transcript.text());
        } else {
            self.apply_final(job, transcript.text());
        }
    }

    /// A preview's result, shown as `text`. Given a final, the same as
    /// [`Self::apply_final`] with `text`.
    pub fn apply_preview(&mut self, job: &Job, transcript: &Transcript, text: String) {
        if job.is_preview() {
            self.preview.apply(job, transcript, text);
        } else {
            self.apply_final(job, text);
        }
    }

    /// A preview's request is released, as by [`Self::release`], since a
    /// preview has no final text.
    pub fn apply_final(&mut self, job: &Job, text: String) {
        if job.is_preview() {
            self.release(job);
        } else if let Some(piece) = self.piece_mut(job) {
            piece.outcome = Outcome::Text(text);
            piece.release();
        }
    }

    /// A speculative final that fails leaves its piece wanted: once cut, the
    /// piece is asked for again, whether the cut came before the failure or
    /// after it.
    pub fn fail_final(&mut self, job: &Job) {
        if job.is_preview() {
            self.release(job);
        } else if let Some(piece) = self.piece_mut(job) {
            if piece.speculative {
                piece.hold = true;
            } else {
                piece.outcome = Outcome::Failed;
            }
            piece.release();
        }
    }

    /// Counts against a cut piece, unless the request was speculative.
    pub fn retry(&mut self, job: &Job) {
        if let Some(piece) = self.piece_mut(job)
            && !piece.speculative
        {
            piece.retries += 1;
            if piece.retries > RETRIES {
                piece.outcome = Outcome::Failed;
            }
        }
        self.release(job);
    }

    /// Give up a request with no limit and no failure.
    pub fn release(&mut self, job: &Job) {
        if self
            .preview
            .pending
            .as_ref()
            .is_some_and(|p| p.matches(job))
        {
            self.preview.pending = None;
        } else if let Some(piece) = self.piece_mut(job) {
            piece.release();
        }
    }

    /// `received` counts the samples that are not part of a whole frame yet.
    pub fn snapshot(&self, boundary: &Boundary, received: usize) -> Snapshot {
        let mut committed = String::new();
        let mut committed_range = None;
        let mut gaps = Vec::new();
        let mut pending = None;
        for piece in &self.pieces {
            // Publish a cut that would take words off the screen together
            // with its replacement preview. Keep what was already visible
            // meanwhile, never accepting another result across the cut.
            if !boundary.ended()
                && self.held.as_ref().is_some_and(|(r, _)| {
                    r.start == piece.range.start && self.preview.missing(r.end, boundary)
                })
            {
                pending = Some(piece.range.start);
                break;
            }
            match &piece.outcome {
                Outcome::Wanted => {
                    pending = Some(piece.range.start);
                    break;
                }
                Outcome::Text(text) => {
                    if !text.is_empty() {
                        join(&mut committed, text);
                        committed_range = Some(piece.range.clone());
                    }
                }
                Outcome::Failed => gaps.push(committed.len()),
            }
        }
        let shown = match pending {
            Some(start) => self.held.clone().filter(|(range, _)| range.start == start),
            None => self.preview.shown(boundary.open()),
        };
        let (tentative_range, tentative) = match shown {
            Some((range, text)) => (Some(range), text),
            None => (None, String::new()),
        };
        Snapshot {
            committed,
            committed_range,
            gaps,
            tentative,
            tentative_range,
            received,
            done: boundary.ended() && pending.is_none(),
        }
    }

    pub fn pieces(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.pieces.iter().map(|p| p.range.clone())
    }
}
