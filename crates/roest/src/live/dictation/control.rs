//! What reaches one driver beside its input: stops, cancels and finished jobs. None of them waits
//! behind audio. They share one mutex with the owner's decision to send an update.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::Message;
use super::worker::Completion;
use crate::listen::DictationId;

/// Stops one driver from any thread, also before it starts. Get it from
/// [`Settings::stop_handle`](super::Settings::stop_handle). All clones are for the same driver,
/// and no two drivers share one.
#[derive(Clone)]
pub struct StopHandle(Arc<Control>);

impl StopHandle {
    pub(super) fn new(control: &Arc<Control>) -> Self {
        Self(Arc::clone(control))
    }

    /// Stop at once, and wake the driver to do so. It waits neither for the driver's threads nor
    /// for a caller's code.
    ///
    /// Once this returns, the only updates still sent are [`Abandoned`](super::Update::Abandoned)
    /// for the dictations that had started. Updates sent before can still be read. The
    /// transcription going on is cancelled. Callbacks can still come from the audio or the
    /// transcription being handled.
    pub fn stop(&self) {
        self.0.stop();
    }

    /// Whether the driver was told to stop: by a handle, by dropping the
    /// [`Dictation`](super::Dictation) or its updates, by `Break` in [`Dictation::run`](super::Dictation::run),
    /// or by a panic of one of its threads. Stays false when the driver ends by itself after the
    /// end of the input. True as soon as someone asks, when an update can still be on its way.
    /// Only once [`Self::stop`] has returned is none sent any more, other than `Abandoned`.
    pub fn stopped(&self) -> bool {
        self.0.stopped()
    }
}

#[derive(Default)]
pub struct Control {
    /// Set before `decisions` is locked, so that whoever only looks at it sees it at once.
    stopped: AtomicBool,
    /// Only the owner changes this, once per message after settling jobs.
    pub backed_up: AtomicBool,
    decisions: Mutex<Decisions>,
}

/// Locked while the owner decides on an update and sends it. Never while audio is handled, a
/// text is put together or a caller's code runs, which may itself stop the driver.
#[derive(Default)]
pub struct Decisions {
    /// Stays here until the dictation has its ending, so that a panic loses none. A set, so
    /// that asking again takes no more room.
    pub cancels: BTreeSet<DictationId>,
    /// The finished job, until the owner takes it. The worker has one job at a time.
    reply: Option<Completion>,
    /// A [`Message::Look`] is in the mailbox, which there is never more than one of. Only
    /// receiving it clears this. The owner often finds what it announced before that, between
    /// two frames of audio, and must then leave this alone: the message still takes its room.
    announced: bool,
    /// Whom to wake, while there is a driver.
    wake: Option<Wake>,
    /// Nothing is owed an ending any more, so nothing is kept.
    over: bool,
}

struct Wake {
    owner: SyncSender<Message>,
    feeder: SyncSender<()>,
}

impl Decisions {
    /// Make the owner look here, also if no audio comes.
    fn announce(&mut self) {
        if let Some(wake) = &self.wake
            && !self.announced
        {
            self.announced = true;
            super::send(&wake.owner, Message::Look);
        }
    }

    fn announce_stop(&mut self) {
        self.announce();
        if let Some(wake) = &self.wake {
            // Full means that a wake already waits.
            wake.feeder.try_send(()).ok();
        }
    }
}

impl Control {
    pub fn decide(&self) -> MutexGuard<'_, Decisions> {
        self.decisions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub fn stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    /// Every call takes the lock, not only the first: an update that was decided on before the
    /// flag was set is then sent before this returns.
    pub fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        self.decide().announce_stop();
    }

    /// From here on these two are woken. A stop that came before wakes them now.
    pub fn attach(&self, owner: SyncSender<Message>, feeder: SyncSender<()>) {
        let mut decisions = self.decide();
        decisions.wake = Some(Wake { owner, feeder });
        if self.stopped() {
            decisions.announce_stop();
        }
    }

    /// The driver is over. A handle can be kept for long after it.
    pub fn detach(&self) {
        let over = Decisions {
            over: true,
            ..Decisions::default()
        };
        // What was left is dropped once the lock is free.
        let _left = std::mem::replace(&mut *self.decide(), over);
    }

    pub fn cancel(&self, id: DictationId) {
        let mut decisions = self.decide();
        if !decisions.over {
            decisions.cancels.insert(id);
            decisions.announce();
        }
    }

    /// From the worker, which gets no other job until the owner has taken this one.
    pub fn complete(&self, completion: Completion) {
        let mut decisions = self.decide();
        if !decisions.over {
            debug_assert!(decisions.reply.is_none(), "one job at a time");
            decisions.reply = Some(completion);
            decisions.announce();
        }
    }

    /// The owner got the [`Message::Look`]. It must look after this, not before: what comes from
    /// here on is announced again.
    pub fn look_received(&self) {
        self.decide().announced = false;
    }

    pub fn take_reply(&self) -> Option<Completion> {
        self.decide().reply.take()
    }
}
