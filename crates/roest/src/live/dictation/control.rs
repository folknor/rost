//! What one driver is asked from outside its input: to stop, and to cancel a dictation.
//! Both take part in the owner's decision to send an update, through one mutex.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::Message;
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
    /// [`Dictation`](super::Dictation), by `Break` in [`Dictation::run`](super::Dictation::run),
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
    decisions: Mutex<Decisions>,
    /// A [`Message::Cancel`] is on its way, which there is never more than one of.
    announced: AtomicBool,
}

/// Locked while the owner decides on an update and sends it. Never while audio is handled, a
/// text is put together or a caller's code runs.
#[derive(Default)]
pub struct Decisions {
    /// Stays here until the dictation has its ending, so that a panic loses none. A set, so
    /// that asking again takes no more room.
    pub cancels: BTreeSet<DictationId>,
    /// Taken by the first stop, which is thus the only one to send [`Message::Shutdown`].
    wake: Option<Wake>,
    /// Nothing is owed an ending any more, so no cancel is kept.
    over: bool,
}

struct Wake {
    owner: SyncSender<Message>,
    feeder: SyncSender<()>,
}

impl Wake {
    fn send(self) {
        super::send(&self.owner, Message::Shutdown);
        // Full means that a wake already waits.
        self.feeder.try_send(()).ok();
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
        let mut decisions = self.decide();
        if let Some(wake) = decisions.wake.take() {
            wake.send();
        }
    }

    /// From here on a stop wakes these two. One that came before does so now.
    pub fn attach(&self, owner: SyncSender<Message>, feeder: SyncSender<()>) {
        let wake = Wake { owner, feeder };
        let mut decisions = self.decide();
        if self.stopped() {
            wake.send();
        } else {
            decisions.wake = Some(wake);
        }
    }

    /// The driver is over. A handle can be kept for long after it.
    pub fn detach(&self) {
        *self.decide() = Decisions {
            over: true,
            ..Decisions::default()
        };
    }

    pub fn cancel(&self, id: DictationId, owner: &SyncSender<Message>) {
        let mut decisions = self.decide();
        if decisions.over {
            return;
        }
        decisions.cancels.insert(id);
        drop(decisions);
        // The owner clears this before it looks, so whoever finds it set has
        // added its cancel in time to be seen.
        if !self.announced.swap(true, Ordering::SeqCst) {
            super::send(owner, Message::Cancel);
        }
    }

    pub fn cancel_received(&self) {
        self.announced.store(false, Ordering::SeqCst);
    }
}
