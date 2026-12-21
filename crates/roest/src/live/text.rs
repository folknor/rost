#[cfg(test)]
use std::ops::Range;

use super::Snapshot;
use super::inputs::Inputs;
use super::job::{Job, Reply};
use super::piece::Piece;
use super::preview::{Preview, Shown};
use crate::segmentation::{Boundary, Seal, Sealed};
use crate::transcribe::{FinalText, PieceText, join};

/// The text of one recording, read from a [`Boundary`] that the listener
/// feeds and cuts.
pub(super) struct TextState {
    inputs: Inputs,
    pieces: Vec<Piece>,
    preview: Preview,
    /// Leave the last visible text on screen while replacing it at a cut.
    held: Option<Shown>,
    /// A possible upcoming cut or submit boundary, never published on a guess.
    candidate: Option<Piece>,
    submit: bool,
    /// Hand out preview jobs. Without them the final text is the same: the
    /// pieces and their speculative finals do not depend on previews.
    previews: bool,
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
        }
    }

    #[cfg(test)]
    pub fn with_submit_word(&mut self) {
        self.submit = true;
    }

    pub fn without_previews(&mut self) {
        self.previews = false;
    }

    pub fn is_done(&self, boundary: &Boundary) -> bool {
        boundary.ended() && self.pieces.iter().all(|piece| piece.result().is_some())
    }

    /// Called only after the finished recording has been taken from the queue.
    pub fn into_final_text(self) -> FinalText {
        let pieces = self.pieces.into_iter().map(Piece::into_result).collect();
        FinalText { pieces }
    }

    // A forced boundary can split a word. The final contract calls for
    // independent non-overlapping pieces even when a whole long decode
    // would choose other words. On npsc-long at beam 5, small had 16
    // word errors either way and medium had 15 whole, 17 in pieces.
    // One clip cannot justify changing the cut or stitching the texts.
    /// A full piece was cut off the boundary.
    fn cut(&mut self, piece: Sealed) {
        self.held = self
            .preview
            .shown(piece.range.start)
            .filter(|shown| shown.range.end > piece.range.end);
        self.preview = Preview::default();
        self.seal(piece);
    }

    /// Apply the cut before considering candidates in the remaining audio.
    pub fn continued(&mut self, boundary: &Boundary, cut: Option<Sealed>) {
        if let Some(piece) = cut {
            self.cut(piece);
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

    fn seal(&mut self, Sealed { range, kind }: Sealed) {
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

    /// The recording ended with `piece`.
    pub fn end(&mut self, piece: Sealed, word_removed: bool) {
        if word_removed {
            // Nothing shown of the submit word may survive its removal.
            self.held = None;
        } else if piece.kind != Seal::Quiet
            && let Some(shown) = self.preview.shown(piece.range.start)
        {
            self.held = Some(shown);
        }
        self.preview = Preview::default();
        self.seal(piece);
    }

    /// Cut pieces and possible finals take priority over a fresh preview.
    pub fn job(&mut self, boundary: &Boundary) -> Option<Job> {
        if let Some(job) = self
            .pieces
            .iter_mut()
            .chain(&mut self.candidate)
            .find_map(|piece| piece.job(&mut self.inputs, boundary.audio()))
        {
            return Some(job);
        }
        if boundary.ended() || !self.previews {
            return None;
        }
        self.preview.job(&mut self.inputs, boundary)
    }

    /// Deliver an answer only to its original request. A revoked job
    /// finds no match, even if the same audio has been requested again.
    pub fn complete<'a>(mut states: impl Iterator<Item = &'a mut Self>, reply: Reply) {
        match reply {
            Reply::Preview(request, result) => {
                if let Some(state) = states.find(|state| state.preview.matches(&request)) {
                    state
                        .preview
                        .complete(request.range, result.ok().map(|(guess, _)| guess));
                }
            }
            Reply::Final(request, result) => {
                if let Some(piece) = states
                    .flat_map(|state| state.pieces.iter_mut().chain(&mut state.candidate))
                    .find(|piece| piece.matches(&request))
                {
                    piece.complete(result.ok().map(|(text, _)| text));
                }
            }
        }
    }

    /// `received` counts the samples that are not part of a whole frame yet.
    pub fn snapshot(&self, boundary: &Boundary, received: usize) -> Snapshot {
        let mut committed = String::new();
        let mut committed_range = None;
        let mut gaps = Vec::new();
        let mut pending = None;
        // A quiet cut has no stored piece. Its preview still covers
        // speech in the open piece until the replacement catches up.
        let held = self
            .held
            .as_ref()
            .filter(|held| !boundary.ended() && self.preview.missing(held.range.end, boundary));
        for piece in &self.pieces {
            // Publish a cut together with its replacement preview.
            if held.is_some_and(|held| held.piece_start == piece.range.start) {
                pending = Some(piece.range.start);
                break;
            }
            match piece.result() {
                None => {
                    pending = Some(piece.range.start);
                    break;
                }
                Some(PieceText::Text(text)) => {
                    if !text.is_empty() {
                        join(&mut committed, text);
                        committed_range = Some(piece.range.clone());
                    }
                }
                Some(PieceText::Failed) => gaps.push(committed.len()),
            }
        }
        let shown = match pending {
            Some(start) => self
                .held
                .as_ref()
                .filter(|held| held.piece_start == start)
                .cloned(),
            None => held
                .cloned()
                .or_else(|| self.preview.shown(boundary.open())),
        };
        let (tentative_range, tentative) = match shown {
            Some(shown) => (Some(shown.range), shown.text),
            None => (None, String::new()),
        };
        Snapshot {
            committed,
            committed_range,
            gaps,
            tentative,
            tentative_range,
            received,
            done: self.is_done(boundary),
        }
    }

    #[cfg(test)]
    pub fn pieces(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.pieces.iter().map(|p| p.range.clone())
    }
}
