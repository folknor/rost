use std::ops::Range;
use std::sync::Arc;

use super::inputs::Inputs;
use super::job::{Job, JobInfo, Pending, Request};
use crate::transcribe::PieceText;

/// A final search can start on a predicted boundary. Its result only
/// becomes publishable when the listener confirms that exact range.
pub(super) struct Piece {
    pub range: Range<usize>,
    state: State,
}

enum State {
    Wanted,
    Running(Pending),
    /// The cut confirmed a prediction while the search was running.
    Confirmed(Pending),
    Done(PieceText),
}

impl Piece {
    pub fn new(range: Range<usize>) -> Self {
        Self {
            range,
            state: State::Wanted,
        }
    }

    /// A prediction gets one search. On failure it stays done until the
    /// cut, then gets the same final attempt as a piece we never predicted.
    pub fn confirm(mut self) -> Self {
        self.state = match self.state {
            State::Running(pending) => State::Confirmed(pending),
            State::Done(PieceText::Failed(_)) => State::Wanted,
            other => other,
        };
        self
    }

    pub fn wanted(&self) -> bool {
        matches!(self.state, State::Wanted)
    }

    /// Cancels a search that is running for a prediction. It can be asked for again.
    pub fn withdraw(&mut self) {
        if let State::Running(_) = self.state {
            self.state = State::Wanted;
        }
    }

    pub fn job(&mut self, about: JobInfo, inputs: &mut Inputs, audio: &[f32]) -> Option<Job> {
        if !self.wanted() {
            return None;
        }
        let clip = inputs.piece(audio, &self.range);
        let (pending, request) = Request::new(about, self.range.clone(), clip);
        self.state = State::Running(pending);
        Some(Job::Final(request))
    }

    pub fn matches(&self, request: &Request) -> bool {
        match &self.state {
            State::Running(pending) | State::Confirmed(pending) => pending.matches(request),
            _ => false,
        }
    }

    /// A final that was asked for after the cut is not tried again if it fails. Decoding is
    /// deterministic, so the same audio would fail the same way. The text gets a gap mark. One
    /// that was asked for as a prediction gets the attempt that [`Self::confirm`] promises.
    pub fn complete(&mut self, text: Result<String, Arc<roest_whisper::Error>>) {
        let next = match &mut self.state {
            State::Confirmed(pending) => {
                pending.complete();
                text.map_or(State::Wanted, |text| State::Done(PieceText::Text(text)))
            }
            State::Running(pending) => {
                pending.complete();
                State::Done(match text {
                    Ok(text) => PieceText::Text(text),
                    Err(error) => PieceText::Failed(error),
                })
            }
            _ => unreachable!("only a pending request matches"),
        };
        self.state = next;
    }

    pub fn into_result(self) -> PieceText {
        let State::Done(result) = self.state else {
            unreachable!("only finished recordings give final text")
        };
        result
    }

    pub fn result(&self) -> Option<&PieceText> {
        match &self.state {
            State::Done(result) => Some(result),
            _ => None,
        }
    }
}
