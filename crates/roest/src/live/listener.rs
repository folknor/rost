use std::collections::VecDeque;
use std::ops::Range;

use super::job::Reply;
use crate::listen::{self, Listener, RecordingHook};
use crate::live::{Job, Live, Snapshot, TextState};
use crate::segmentation::{Boundary, Sealed};
use crate::transcribe::FinalText;

/// What happened in the audio, as [`listen::Event`] but with sample ranges
/// in place of audio. The text is read from the [`LiveListener`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ListenerEvent {
    /// The wake word was heard and a dictation began.
    Started { dictation_id: u64 },
    /// A piece of the dictation was cut off. It goes on.
    Piece { range: Range<usize>, forced: bool },
    /// The dictation is over. Its text waits in [`LiveListener::finished`].
    Finished {
        dictation_id: u64,
        reason: &'static str,
    },
    /// The dictation is over, and every job of it is revoked.
    Abandoned { reason: &'static str },
}

/// A dictation that is over, whose text may still be coming.
pub struct Finished {
    pub dictation_id: u64,
    /// The recording and its text. It takes no more audio.
    pub live: Live,
}

impl Finished {
    /// The text of each piece, once [`Snapshot::done`].
    pub fn into_final_text(self) -> FinalText {
        self.live.text.into_final_text()
    }
}

/// A [`Listener`] with the text of each dictation while it is spoken.
///
/// The text follows the listener's own recording: its VAD scores, its cuts,
/// and the submit word it takes off. Pieces are cut where the listener cuts
/// them, so the text gets the pieces the listener's caller gets, with sample
/// ranges from the start of the dictation.
///
/// Hand out jobs with [`Self::job`] and return them with [`Self::complete`] between
/// calls with audio. A dictation that ends moves to [`Self::finished`] with
/// its jobs still outstanding, while a new one can start. Take them in the
/// order they ended with [`Self::pop_finished`].
pub struct LiveListener {
    listener: Listener,
    sessions: Sessions,
}

impl LiveListener {
    /// Panics if `listener` is in the middle of a dictation, whose text
    /// started before this could follow it.
    pub fn new(listener: Listener) -> Self {
        assert!(
            listener.recording().is_none(),
            "the listener is in the middle of a dictation"
        );
        let submit = listener.has_submit_word();
        Self {
            listener,
            sessions: Sessions::new(submit),
        }
    }

    /// Feed audio samples (16kHz mono f32). If
    /// `handle` returns `false`, the current dictation is dropped and its jobs
    /// revoked, and a dictation whose end is refused does not reach
    /// [`Self::finished`].
    pub fn process(&mut self, audio: &[f32], handle: impl FnMut(ListenerEvent) -> bool) {
        let mut driver = Driver::new(&mut self.sessions, handle);
        self.listener.process_with(audio, &mut driver);
    }

    /// Hand out no preview jobs. The final text stays the same.
    #[must_use]
    pub fn without_previews(mut self) -> Self {
        self.sessions.previews = false;
        self
    }

    /// The audio stopped, and what comes next does not follow it.
    pub fn audio_lost(&mut self, reason: &'static str) -> Option<ListenerEvent> {
        let mut out = None;
        let mut driver = Driver::new(&mut self.sessions, |event| {
            out = Some(event);
            true
        });
        if let Some(event) = self.listener.audio_lost_with(reason, &mut driver) {
            driver.event(event);
        }
        out
    }

    /// No more audio comes, as [`Listener::end_of_input_with`].
    pub fn end_of_input(&mut self) -> Option<ListenerEvent> {
        let mut out = None;
        let mut driver = Driver::new(&mut self.sessions, |event| {
            out = Some(event);
            true
        });
        if let Some(event) = self.listener.end_of_input_with(&mut driver) {
            driver.event(event);
        }
        out
    }

    /// The id of the dictation going on, if any.
    pub fn active(&self) -> Option<u64> {
        self.sessions.active.as_ref().map(|a| a.dictation_id)
    }

    /// Drop dictation `id`, going on or finished, and revoke its jobs.
    /// Returns whether there was one.
    pub fn cancel(&mut self, id: u64) -> bool {
        if self.active() == Some(id) {
            self.sessions.active = None;
            self.listener.drop_recording();
            return true;
        }
        let before = self.sessions.finished.len();
        self.sessions.finished.retain(|f| f.dictation_id != id);
        self.sessions.finished.len() != before
    }

    /// The text of the dictation going on, if any.
    pub fn snapshot(&self) -> Option<Snapshot> {
        self.sessions
            .snapshot(self.listener.recording(), self.listener.waiting_samples())
    }

    /// The next job, for dictations that are over first, in the order they
    /// ended, then for the one going on.
    pub fn job(&mut self) -> Option<Job> {
        self.sessions.job(self.listener.recording())
    }

    pub fn complete(&mut self, reply: Reply) {
        self.sessions.complete(reply);
    }

    pub fn is_empty(&self) -> bool {
        self.sessions.active.is_none() && self.sessions.finished.is_empty()
    }

    /// Dictations that are over, in the order they ended.
    pub fn finished(&self) -> impl Iterator<Item = &Finished> {
        self.sessions.finished.iter()
    }

    /// The dictation that ended first, once all its text is there. A later
    /// one waits for it even if its own text is done.
    pub fn pop_finished(&mut self) -> Option<Finished> {
        self.sessions.pop_finished()
    }
}

struct Active {
    dictation_id: u64,
    text: TextState,
}

/// The text of every dictation not yet taken by the caller.
struct Sessions {
    submit: bool,
    previews: bool,
    active: Option<Active>,
    finished: VecDeque<Finished>,
}

impl Sessions {
    fn new(submit: bool) -> Self {
        Self {
            submit,
            previews: true,
            active: None,
            finished: VecDeque::new(),
        }
    }

    fn text(&self) -> TextState {
        let mut text = TextState::new(self.submit);
        if !self.previews {
            text.without_previews();
        }
        text
    }

    fn snapshot(&self, recording: Option<&Boundary>, waiting: usize) -> Option<Snapshot> {
        let (active, boundary) = self.active.as_ref().zip(recording)?;
        let received = boundary.audio().len() + waiting;
        Some(active.text.snapshot(boundary, received))
    }

    fn job(&mut self, recording: Option<&Boundary>) -> Option<Job> {
        if let Some(job) = self.finished.iter_mut().find_map(|f| f.live.job()) {
            return Some(job);
        }
        let (active, boundary) = self.active.as_mut().zip(recording)?;
        active.text.job(boundary)
    }

    fn complete(&mut self, reply: Reply) {
        let states = self
            .finished
            .iter_mut()
            .map(|f| &mut f.live.text)
            .chain(self.active.as_mut().map(|a| &mut a.text));
        TextState::complete(states, reply);
    }

    fn pop_finished(&mut self) -> Option<Finished> {
        let live = &self.finished.front()?.live;
        if live.text.is_done(&live.boundary) {
            self.finished.pop_front()
        } else {
            None
        }
    }
}

/// Moves the text of a dictation along with the listener's recording.
struct Driver<'a, F> {
    sessions: &'a mut Sessions,
    handle: F,
    /// The piece cut on this frame, until its event.
    cut: Option<(Range<usize>, bool)>,
    /// The dictation that ended on this frame, until its event.
    ended: Option<(u64, Live)>,
}

impl<'a, F: FnMut(ListenerEvent) -> bool> Driver<'a, F> {
    fn new(sessions: &'a mut Sessions, handle: F) -> Self {
        Self {
            sessions,
            handle,
            cut: None,
            ended: None,
        }
    }
}

impl<F: FnMut(ListenerEvent) -> bool> RecordingHook for Driver<'_, F> {
    fn continued(&mut self, boundary: &Boundary, cut: Option<Sealed>) {
        // The listener's recording and the active text start and stop together.
        let active = self.sessions.active.as_mut().expect("an active dictation");
        self.cut = cut.as_ref().and_then(|piece| {
            piece
                .cut_forced()
                .map(|forced| (piece.range.clone(), forced))
        });
        active.text.continued(boundary, cut);
    }

    fn finished(&mut self, boundary: Boundary, rest: Sealed, word_removed: bool) {
        let Active {
            dictation_id,
            mut text,
        } = self.sessions.active.take().expect("an active dictation");
        text.end(rest, word_removed);
        self.ended = Some((dictation_id, Live::ended(boundary, text)));
    }

    fn event(&mut self, event: listen::Event) -> bool {
        match event {
            listen::Event::Started { dictation_id } => {
                self.sessions.active = Some(Active {
                    dictation_id,
                    text: self.sessions.text(),
                });
                let accepted = (self.handle)(ListenerEvent::Started { dictation_id });
                if !accepted {
                    self.sessions.active = None;
                }
                accepted
            }
            listen::Event::Piece => {
                let (range, forced) = self.cut.take().expect("a piece was cut");
                let accepted = (self.handle)(ListenerEvent::Piece { range, forced });
                if !accepted {
                    self.sessions.active = None;
                }
                accepted
            }
            listen::Event::Finished { reason, .. } => {
                let (dictation_id, live) = self.ended.take().expect("a dictation ended");
                let accepted = (self.handle)(ListenerEvent::Finished {
                    dictation_id,
                    reason,
                });
                if accepted {
                    self.sessions
                        .finished
                        .push_back(Finished { dictation_id, live });
                }
                accepted
            }
            listen::Event::Abandoned { reason } => {
                self.sessions.active = None;
                (self.handle)(ListenerEvent::Abandoned { reason })
            }
        }
    }
}

#[cfg(test)]
mod tests;
