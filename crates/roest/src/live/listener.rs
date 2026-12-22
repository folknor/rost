use std::collections::VecDeque;
use std::ops::Range;

use super::job::Reply;
use crate::listen::{DictationId, Dropped, Kept, Listener, Listening, Lost, RecordingHook};
use crate::live::{Job, Snapshot, TextState};
use crate::segmentation::{Boundary, Sealed};
use crate::transcribe::FinalText;

/// Events can span several dictations in a single call with audio.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ListenerEvent {
    Started {
        id: DictationId,
    },
    Piece {
        id: DictationId,
        range: Range<usize>,
        forced: bool,
    },
    Finished {
        id: DictationId,
        reason: Kept,
    },
    Abandoned {
        id: DictationId,
        reason: Dropped,
    },
}

/// A dictation whose recording has ended, and whose text may still be coming.
pub struct Finished {
    pub dictation_id: DictationId,
    boundary: Boundary,
    text: TextState,
}

impl Finished {
    fn new(dictation_id: DictationId, boundary: Boundary, text: TextState) -> Self {
        debug_assert!(boundary.ended());
        Self {
            dictation_id,
            boundary,
            text,
        }
    }

    fn job(&mut self) -> Option<Job> {
        self.text.job(&self.boundary)
    }

    /// No more pieces come, so the text is final once all have theirs.
    fn is_done(&self) -> bool {
        self.text.has_all_results()
    }

    pub fn into_final_text(self) -> FinalText {
        self.text.into_final_text()
    }
}

/// The active text lives with its recording. Finished texts keep their jobs
/// and wait in order while the next dictation can already be under way.
pub struct LiveListener {
    listener: Listening<TextState>,
    sessions: Sessions,
}

impl LiveListener {
    pub fn new(listener: Listener) -> Self {
        let submit = listener.submit;
        Self {
            listener: Listening::new(listener),
            sessions: Sessions {
                submit,
                previews: true,
                finished: VecDeque::new(),
            },
        }
    }

    /// Refusing an event drops the dictation and revokes its jobs.
    pub fn process(&mut self, audio: &[f32], handle: impl FnMut(ListenerEvent) -> bool) {
        self.listener.process(
            audio,
            &mut Driver {
                sessions: &mut self.sessions,
                handle,
            },
        );
    }

    #[must_use]
    pub fn without_previews(mut self) -> Self {
        self.sessions.previews = false;
        self
    }

    pub fn audio_lost(&mut self, reason: Lost) -> Option<ListenerEvent> {
        let mut out = None;
        self.listener.lost(
            reason,
            &mut Driver {
                sessions: &mut self.sessions,
                handle: |event| {
                    out = Some(event);
                    true
                },
            },
        );
        out
    }

    pub fn active(&self) -> Option<DictationId> {
        self.listener.active()
    }

    pub fn cancel(&mut self, id: DictationId) -> bool {
        if self.listener.cancel(id) {
            return true;
        }
        let before = self.sessions.finished.len();
        self.sessions.finished.retain(|f| f.dictation_id != id);
        self.sessions.finished.len() != before
    }

    pub fn snapshot(&self) -> Option<Snapshot> {
        let (text, boundary) = self.listener.recording()?;
        Some(text.snapshot(boundary))
    }

    pub fn job(&mut self) -> Option<Job> {
        if let Some(job) = self.sessions.finished.iter_mut().find_map(Finished::job) {
            return Some(job);
        }
        let (text, boundary) = self.listener.recording_mut()?;
        text.job(boundary)
    }

    pub fn complete(&mut self, reply: Reply) {
        let states = self
            .sessions
            .finished
            .iter_mut()
            .map(|f| &mut f.text)
            .chain(self.listener.recording_mut().map(|(text, _)| text));
        TextState::complete(states, reply);
    }

    pub fn is_empty(&self) -> bool {
        self.active().is_none() && self.sessions.finished.is_empty()
    }

    pub fn finished(&self) -> impl Iterator<Item = &Finished> {
        self.sessions.finished.iter()
    }

    /// A later dictation waits even if its own text is done.
    pub fn pop_finished(&mut self) -> Option<Finished> {
        self.sessions.finished.pop_front_if(|f| f.is_done())
    }
}

struct Sessions {
    submit: bool,
    previews: bool,
    finished: VecDeque<Finished>,
}

struct Driver<'a, F> {
    sessions: &'a mut Sessions,
    handle: F,
}

impl<F: FnMut(ListenerEvent) -> bool> RecordingHook for Driver<'_, F> {
    type State = TextState;

    fn started(&mut self, id: DictationId) -> Option<TextState> {
        if !(self.handle)(ListenerEvent::Started { id }) {
            return None;
        }
        let mut text = TextState::new(self.sessions.submit);
        if !self.sessions.previews {
            text.without_previews();
        }
        Some(text)
    }

    fn continued(
        &mut self,
        id: DictationId,
        text: &mut TextState,
        boundary: &Boundary,
        cut: Option<Sealed>,
    ) -> bool {
        // Quiet cuts advance the text without producing a piece event.
        let event = cut.as_ref().and_then(|piece| {
            Some(ListenerEvent::Piece {
                id,
                range: piece.range.clone(),
                forced: piece.cut_forced()?,
            })
        });
        text.continued(boundary, cut);
        event.is_none_or(&mut self.handle)
    }

    fn finished(
        &mut self,
        id: DictationId,
        mut text: TextState,
        boundary: Boundary,
        rest: Sealed,
        reason: Kept,
    ) {
        text.end(rest);
        if (self.handle)(ListenerEvent::Finished { id, reason }) {
            let finished = Finished::new(id, boundary, text);
            self.sessions.finished.push_back(finished);
        }
    }

    fn abandoned(&mut self, id: DictationId, reason: Dropped) {
        (self.handle)(ListenerEvent::Abandoned { id, reason });
    }
}

#[cfg(test)]
mod tests;
