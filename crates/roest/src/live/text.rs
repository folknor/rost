#[cfg(test)]
use std::ops::Range;

use super::Snapshot;
use super::inputs::Inputs;
use super::job::{Job, JobInfo, Phase, Reply};
use super::piece::Piece;
use super::preview::Preview;
use crate::listen::DictationId;
use crate::segmentation::{Boundary, Seal, Sealed};
use crate::transcribe::{FinalText, PieceText, join};
use crate::vad::Frames;

/// The text of one recording, read from a [`Boundary`] that the listener
/// feeds and cuts.
pub(super) struct TextState {
    id: DictationId,
    inputs: Inputs,
    pieces: Vec<Piece>,
    preview: Preview,
    /// A possible upcoming cut or submit boundary, never published on a guess.
    candidate: Option<Piece>,
    submit: bool,
    /// None disables preview jobs. Piece cuts and speculation are independent.
    preview_wait: Option<Frames>,
}

impl TextState {
    pub fn new(id: DictationId, submit: bool, preview_wait: Option<Frames>) -> Self {
        Self {
            id,
            inputs: Inputs::default(),
            pieces: Vec::new(),
            preview: Preview::default(),
            candidate: None,
            submit,
            preview_wait,
        }
    }

    #[cfg(test)]
    pub fn with_submit_word(&mut self) {
        self.submit = true;
    }

    /// Of the pieces so far. More can come until the recording ends.
    pub fn has_all_results(&self) -> bool {
        self.pieces.iter().all(|piece| piece.result().is_some())
    }

    /// Called only after the finished recording has been taken from the queue.
    pub fn into_final_text(self) -> FinalText {
        let pieces = self.pieces.into_iter().map(Piece::into_result).collect();
        FinalText { pieces }
    }

    /// Apply the cut before considering candidates in the remaining audio.
    pub fn continued(&mut self, boundary: &Boundary, cut: Option<Sealed>) {
        if let Some(piece) = cut {
            self.seal(piece);
        }
        let range = boundary.candidate(self.submit);
        if self.candidate.as_ref().map(|p| &p.range) != range.as_ref() {
            // Dropping the old candidate revokes its request.
            self.candidate = range.map(Piece::new);
            if self.candidate.is_some() {
                self.preview.revoke();
            }
        }
    }

    // A forced boundary can split a word. The final contract calls for
    // independent non-overlapping pieces even when a whole long decode
    // would choose other words. On npsc-long at beam 5, small had 16
    // word errors either way and medium had 15 whole, 17 in pieces.
    // One clip cannot justify changing the cut or stitching the texts.
    fn seal(&mut self, Sealed { range, kind }: Sealed) {
        self.preview = Preview::default();
        // Dropping a discarded candidate revokes its request.
        let candidate = self.candidate.take();
        if kind == Seal::Quiet {
            return;
        }
        let piece = match candidate {
            Some(piece) if piece.range == range => piece.confirm(),
            _ => Piece::new(range),
        };
        self.pieces.push(piece);
    }

    /// The recording ended with `piece`. Nothing is shown from here on but
    /// the final text. The driver has kept what it showed last.
    pub fn end(&mut self, piece: Sealed) {
        self.seal(piece);
    }

    /// Cut pieces and possible finals take priority over a fresh preview.
    pub fn job(&mut self, boundary: &Boundary) -> Option<Job> {
        // A quiet cut leaves no piece, so this is the index in the final text.
        let open = self.pieces.len();
        let about = |piece, phase| JobInfo {
            dictation: self.id,
            piece,
            phase,
        };
        let sealed = self.pieces.iter_mut().map(|piece| (piece, Phase::Final));
        let candidate = self.candidate.iter_mut();
        let wanted = sealed.chain(candidate.map(|piece| (piece, Phase::Speculative)));
        for (index, (piece, phase)) in wanted.enumerate() {
            let job = piece.job(about(index, phase), &mut self.inputs, boundary.audio());
            if job.is_some() {
                return job;
            }
        }
        if boundary.ended() || self.preview_wait.is_none() {
            return None;
        }
        self.preview
            .job(about(open, Phase::Preview), &mut self.inputs, boundary)
    }

    /// Deliver an answer only to its original request. A revoked job
    /// finds no match, even if the same audio has been requested again.
    pub fn complete<'a>(mut states: impl Iterator<Item = &'a mut Self>, reply: Reply) {
        match reply {
            Reply::Preview(request, result) => {
                if let Some(state) = states.find(|state| state.preview.matches(&request)) {
                    // The driver has reported the cause of a failure.
                    state.preview.complete(
                        request.range,
                        result.ok().map(|cleaned| cleaned.text),
                        state.preview_wait.expect("previews enabled"),
                    );
                }
            }
            Reply::Final(request, result) => {
                if let Some(piece) = states
                    .flat_map(|state| state.pieces.iter_mut().chain(&mut state.candidate))
                    .find(|piece| piece.matches(&request))
                {
                    piece.complete(result.map(|cleaned| cleaned.text));
                }
            }
        }
    }

    /// What to show while the recording goes on.
    pub fn snapshot(&self, boundary: &Boundary, previous: Option<&Snapshot>) -> Snapshot {
        debug_assert!(!boundary.ended());
        // Uncertain frames and detector failures warrant a final even
        // when no frame has yet qualified the recording for display.
        if !boundary.heard_speech() {
            return Snapshot::default();
        }
        // Several cuts can pass before the worker catches up. Only the
        // published snapshot tells us what needs replacing. A quiet cut
        // leaves no piece, but can still reset the preview over speech.
        let held = previous.and_then(|view| Some((view, view.tentative_range.as_ref()?.end)));
        if let Some((view, end)) = held
            && self.preview.missing(end, boundary)
        {
            return view.clone();
        }
        let mut next = Snapshot::default();
        for piece in &self.pieces {
            match piece.result() {
                None => {
                    if let Some((view, end)) = held
                        && piece.range.start < end
                    {
                        return view.clone();
                    }
                    return next;
                }
                Some(PieceText::Text(text)) => {
                    if !text.is_empty() {
                        join(&mut next.committed, text);
                        next.committed_range = Some(piece.range.clone());
                    }
                }
                Some(PieceText::Failed(_)) => next.gaps.push(next.committed.len()),
            }
        }
        if let Some((range, text, gaps)) = self.preview.shown() {
            next.tentative_range = Some(range);
            next.tentative = text;
            next.tentative_gaps = gaps;
        }
        next
    }

    #[cfg(test)]
    pub fn pieces(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.pieces.iter().map(|p| p.range.clone())
    }
}
