use std::ops::Range;
use std::sync::Arc;

use roest_whisper::GrowingClip;

use super::bench::Bench;
use super::job::{Job, JobInfo, Pending, Request};
use crate::transcribe::PieceText;

/// A final search can start on a predicted boundary. It can supply tentative
/// text in a pause, and becomes final only when the listener confirms that exact range.
pub(super) struct Piece {
    pub range: Range<usize>,
    pub tracked: Option<super::bench::Tracked>,
    state: State,
}

enum State {
    Wanted,
    Frozen(Arc<GrowingClip>),
    Running(Pending),
    /// The cut confirmed a prediction while the search was running.
    Confirmed(Pending, Arc<GrowingClip>),
    Done(PieceText),
}

impl Piece {
    pub fn new(range: Range<usize>) -> Self {
        Self {
            range,
            tracked: None,
            state: State::Wanted,
        }
    }

    /// A prediction gets one search. On failure it stays done until the
    /// cut, then gets the same final attempt as a piece we never predicted.
    pub fn confirm(mut self, clip: impl FnOnce() -> Arc<GrowingClip>) -> Self {
        self.state = match self.state {
            State::Running(pending) => State::Confirmed(pending, clip()),
            State::Wanted | State::Done(PieceText::Failed(_)) => State::Frozen(clip()),
            done @ State::Done(_) => done,
            State::Confirmed(..) | State::Frozen(_) => unreachable!("already sealed"),
        };
        self
    }

    pub fn wanted(&self) -> bool {
        matches!(self.state, State::Wanted)
    }

    /// Cancels a search that is running for a prediction. It can be asked for again.
    pub fn withdraw(&mut self) {
        if let State::Running(_) = self.state {
            self.tracked = None;
            self.state = State::Wanted;
        }
    }

    pub fn job(&mut self, about: JobInfo, bench: &Bench) -> Option<Job> {
        let State::Frozen(clip) = &self.state else {
            return None;
        };
        Some(self.start(about, Arc::clone(clip), bench))
    }

    pub fn predict(
        &mut self,
        about: JobInfo,
        bench: &Bench,
        clip: impl FnOnce() -> Arc<GrowingClip>,
    ) -> Option<Job> {
        self.wanted().then(|| self.start(about, clip(), bench))
    }

    fn start(&mut self, about: JobInfo, clip: Arc<GrowingClip>, bench: &Bench) -> Job {
        let (pending, request) = Request::new(about, self.range.clone(), clip);
        self.tracked = bench.track(request.serial);
        self.state = State::Running(pending);
        Job::Final(request)
    }

    pub fn matches(&self, request: &Request) -> bool {
        match &self.state {
            State::Running(pending) | State::Confirmed(pending, _) => pending.matches(request),
            _ => false,
        }
    }

    /// A final that was asked for after the cut is not tried again if it fails. Decoding is
    /// deterministic, so the same audio would fail the same way. The text gets a gap mark. One
    /// that was asked for as a prediction gets the attempt that [`Self::confirm`] promises.
    pub fn complete(&mut self, text: Result<String, Arc<roest_whisper::Error>>) {
        let next = match &mut self.state {
            State::Confirmed(pending, clip) => {
                pending.complete();
                text.map_or_else(
                    |_| State::Frozen(Arc::clone(clip)),
                    |text| State::Done(PieceText::Text(text)),
                )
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
