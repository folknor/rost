//! Sleeping until another thread has changed something.

use super::lock;
use std::sync::atomic::{AtomicUsize, Ordering, fence};
use std::sync::{Condvar, Mutex, PoisonError};

/// Where threads sleep that wait for the same thing. Whoever changes that thing calls [`wake`]
/// afterwards, which costs no lock while nobody sleeps.
///
/// Parking the thread itself instead would swallow wakeups that the program around the engine
/// sends to a thread that calls it.
///
/// [`wake`]: Self::wake
#[derive(Default)]
pub(super) struct Parking {
    waiting: AtomicUsize,
    lock: Mutex<()>,
    bell: Condvar,
}

impl Parking {
    /// Returns once `ready` is true. It must stay true until this thread has seen it, or no longer
    /// matter to it, and has to acquire what it needs itself.
    pub(super) fn wait_until(&self, ready: impl Fn() -> bool) {
        let mut guard = lock(&self.lock);
        self.waiting.fetch_add(1, Ordering::Relaxed);
        // Pairs with the fence in `wake`. Of the two, the later one makes its thread see what the
        // other wrote before its own: either `ready` sees the change, or `wake` sees this thread.
        fence(Ordering::SeqCst);
        while !ready() {
            guard = self
                .bell
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
        self.waiting.fetch_sub(1, Ordering::Relaxed);
    }

    /// Wakes everyone, after a change that can make their `ready` true.
    pub(super) fn wake(&self) {
        fence(Ordering::SeqCst);
        if self.waiting.load(Ordering::Relaxed) > 0 {
            // A thread that has not seen the change holds this lock until it sleeps.
            drop(lock(&self.lock));
            self.bell.notify_all();
        }
    }

    #[cfg(test)]
    pub(super) fn waiting(&self) -> usize {
        self.waiting.load(Ordering::SeqCst)
    }
}
