use std::collections::VecDeque;
use std::ops::Range;
use std::time::Duration;

use super::job::Reply;
use crate::audio::Sample;
use crate::listen::{DictationId, Dropped, Kept, Listener, Listening, Lost, RecordingHook};
use crate::live::{Job, Snapshot, TextState};
use crate::segmentation::{Boundary, Sealed};
use crate::transcribe::FinalText;
use crate::vad::Frames;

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
        length: Duration,
    },
    Abandoned {
        id: DictationId,
        reason: Dropped,
    },
}

/// A dictation whose recording has ended, and whose text may still be coming.
pub struct Finished {
    pub dictation_id: DictationId,
    text: TextState,
}

impl Finished {
    fn job(&mut self) -> Option<Job> {
        self.text.certain_job()
    }

    /// No more pieces come, so the text is final once all have theirs.
    fn is_done(&self) -> bool {
        self.text.has_all_results()
    }

    /// The final text, and what was last shown.
    pub fn into_text(self) -> (FinalText, Option<Snapshot>) {
        self.text.into_text()
    }
}

/// The active text lives with its recording. Finished texts keep their jobs
/// and wait in order while the next dictation can already be under way.
pub struct LiveListener {
    listener: Listening<TextState>,
    sessions: Sessions,
}

impl LiveListener {
    pub fn new(listener: Listener, preview_wait: Option<Frames>) -> Self {
        let submit = listener.submit;
        Self {
            listener: Listening::new(listener),
            sessions: Sessions {
                bench: Default::default(),
                submit,
                preview_wait,
                finished: VecDeque::new(),
            },
        }
    }

    pub fn with_bench(mut self, bench: super::bench::Bench) -> Self {
        self.sessions.bench = bench;
        self
    }

    pub fn process(&mut self, audio: &[Sample], handle: impl FnMut(ListenerEvent)) {
        self.listener.process(
            audio,
            &mut Driver {
                sessions: &mut self.sessions,
                handle,
            },
        );
    }

    pub fn audio_lost(&mut self, reason: Lost) -> Option<ListenerEvent> {
        let mut out = None;
        self.listener.lost(
            reason,
            &mut Driver {
                sessions: &mut self.sessions,
                handle: |event| {
                    out = Some(event);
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

    /// The text of the dictation going on, if it is not what was last given.
    pub fn changed_text(&mut self) -> Option<(DictationId, Snapshot)> {
        let id = self.active()?;
        let (text, boundary) = self.listener.recording_mut()?;
        Some((id, text.changed(boundary)?))
    }

    /// Even an empty ending waiting behind another takes space in the queue.
    pub fn waiting(&mut self, minimum: usize) -> usize {
        let active = self
            .listener
            .recording_mut()
            .map_or(0, |(text, _)| text.waiting());
        active
            + self
                .sessions
                .finished
                .iter()
                .map(|f| f.text.waiting().max(minimum))
                .sum::<usize>()
    }

    /// The next final that is needed whatever is said next.
    pub fn certain_job(&mut self) -> Option<Job> {
        if let Some(job) = self.sessions.finished.iter_mut().find_map(Finished::job) {
            return Some(job);
        }
        self.listener.recording_mut()?.0.certain_job()
    }

    /// The next job of any kind.
    pub fn job(&mut self) -> Option<Job> {
        self.certain_job().or_else(|| {
            let (text, boundary) = self.listener.recording_mut()?;
            text.guess(boundary)
        })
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

    #[cfg(test)]
    pub fn finished(&self) -> impl Iterator<Item = &Finished> {
        self.sessions.finished.iter()
    }

    /// A later dictation waits even if its own text is done.
    pub fn pop_finished(&mut self) -> Option<Finished> {
        self.sessions.finished.pop_front_if(|f| f.is_done())
    }
}

struct Sessions {
    bench: super::bench::Bench,
    submit: bool,
    preview_wait: Option<Frames>,
    finished: VecDeque<Finished>,
}

struct Driver<'a, F> {
    sessions: &'a mut Sessions,
    handle: F,
}

impl<F: FnMut(ListenerEvent)> RecordingHook for Driver<'_, F> {
    type State = TextState;

    fn started(&mut self, id: DictationId) -> TextState {
        (self.handle)(ListenerEvent::Started { id });
        TextState::new(id, self.sessions.submit, self.sessions.preview_wait)
            .with_bench(self.sessions.bench.clone())
    }

    fn continued(
        &mut self,
        id: DictationId,
        text: &mut TextState,
        boundary: &Boundary,
        cut: Option<Sealed>,
        silence_left: Option<Frames>,
    ) {
        // Quiet cuts advance the text without producing a piece event.
        let event = cut.as_ref().and_then(|piece| {
            Some(ListenerEvent::Piece {
                id,
                range: piece.range.clone(),
                forced: piece.cut_forced()?,
            })
        });
        text.continued(boundary, cut, silence_left);
        if let Some(event) = event {
            (self.handle)(event);
        }
    }

    fn finished(
        &mut self,
        id: DictationId,
        mut text: TextState,
        boundary: Boundary,
        rest: Sealed,
        reason: Kept,
        length: Duration,
    ) {
        text.end(&boundary, rest);
        (self.handle)(ListenerEvent::Finished { id, reason, length });
        let finished = Finished {
            dictation_id: id,
            text,
        };
        self.sessions.finished.push_back(finished);
    }

    fn abandoned(&mut self, id: DictationId, reason: Dropped) {
        (self.handle)(ListenerEvent::Abandoned { id, reason });
    }
}

#[cfg(test)]
mod tests;
