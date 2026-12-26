//! The updates on their way to the consumer, however slowly it reads them.

use std::collections::VecDeque;
use std::sync::mpsc::{RecvTimeoutError, TryRecvError};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use super::{Control, Update};

pub fn outbox(control: Arc<Control>) -> (Outbox, Updates) {
    let shared = Arc::new(Shared::default());
    (Outbox(Arc::clone(&shared)), Updates(shared, control))
}

/// Never full, and never the reason to lose a dictation. A reader that falls behind misses texts
/// that a newer one of the same dictation has replaced, and nothing else. What waits for it is
/// thus the starts, cuts, endings and final texts that it has not read, and one text for each
/// dictation, however often that changed.
pub struct Outbox(Arc<Shared>);

/// The updates, in order. The stream ends when the driver stops.
///
/// Read them at any pace. Of the texts of one dictation at most one waits, the newest: see
/// [`Update::Text`]. Every other update waits until it is read.
///
/// Each update has the time when it was sent, which [`Self::recv_sent`] gives. Time them by
/// that and not by when they are read, which can be much later.
///
/// Dropping this receiver stops a driver that is still running.
pub struct Updates(Arc<Shared>, Arc<Control>);

#[derive(Default)]
struct Shared {
    /// Held only to add or take an update. The owner takes it while it holds the lock of the
    /// decisions, never the other way around.
    queue: Mutex<Queue>,
    changed: Condvar,
}

#[derive(Default)]
struct Queue {
    /// With the time each was added.
    updates: VecDeque<(Instant, Update)>,
    /// Where in `updates` the newest text is, if it still waits.
    text: Option<usize>,
    /// Nothing more comes.
    closed: bool,
    /// Nobody reads any more.
    hung_up: bool,
}

impl Queue {
    /// Returns the text that this one replaces. The new one goes last, so that it never comes
    /// before an update that was sent before it, and with a time of its own.
    fn add(&mut self, update: Update) -> Option<(Instant, Update)> {
        let mut replaced = None;
        if let Update::Text { id, .. } = &update {
            // Only the dictation going on gets texts. The last one of an earlier dictation
            // stays, since its `Done` names it.
            if let Some(at) = self.text.take()
                && matches!(self.updates.get(at), Some((_, Update::Text { id: old, .. })) if old == id)
            {
                replaced = self.updates.remove(at);
            }
            self.text = Some(self.updates.len());
        }
        self.updates.push_back((Instant::now(), update));
        replaced
    }

    fn take(&mut self) -> Option<(Instant, Update)> {
        let update = self.updates.pop_front()?;
        self.text = self.text.and_then(|at| at.checked_sub(1));
        Some(update)
    }

    fn waits(&self) -> bool {
        self.updates.is_empty() && !self.closed
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Outbox {
    pub fn send(&self, update: Update) {
        let mut queue = self.0.lock();
        // A consumer that hung up wants nothing more.
        if queue.hung_up {
            return;
        }
        let replaced = queue.add(update);
        drop(queue);
        self.0.changed.notify_one();
        drop(replaced);
    }
}

impl Drop for Outbox {
    fn drop(&mut self) {
        self.0.lock().closed = true;
        self.0.changed.notify_all();
    }
}

impl Updates {
    /// The next update, `None` once the driver has stopped.
    pub fn recv(&self) -> Option<Update> {
        self.recv_sent(None).ok().map(|(_, update)| update)
    }

    pub fn recv_timeout(&self, timeout: Duration) -> Result<Update, RecvTimeoutError> {
        self.recv_sent(Some(timeout)).map(|(_, update)| update)
    }

    /// The next update and when the driver sent it. Without a timeout it waits until there is one
    /// or the driver has stopped, and never fails with [`RecvTimeoutError::Timeout`].
    ///
    /// These are times of the driver's work, not of the speech. A driver that catches up on audio
    /// that waited handles it faster than it was spoken. How long a recording was is in
    /// [`Update::Ended`].
    pub fn recv_sent(
        &self,
        timeout: Option<Duration>,
    ) -> Result<(Instant, Update), RecvTimeoutError> {
        let (queue, changed) = (self.0.lock(), &self.0.changed);
        let mut queue = match timeout {
            None => changed
                .wait_while(queue, |queue| queue.waits())
                .unwrap_or_else(PoisonError::into_inner),
            Some(timeout) => {
                changed
                    .wait_timeout_while(queue, timeout, |queue| queue.waits())
                    .unwrap_or_else(PoisonError::into_inner)
                    .0
            }
        };
        queue.take().ok_or(if queue.closed {
            RecvTimeoutError::Disconnected
        } else {
            RecvTimeoutError::Timeout
        })
    }

    pub fn try_recv(&self) -> Result<Update, TryRecvError> {
        let mut queue = self.0.lock();
        let next = queue.take().map(|(_, update)| update);
        next.ok_or(if queue.closed {
            TryRecvError::Disconnected
        } else {
            TryRecvError::Empty
        })
    }
}

impl Iterator for &Updates {
    type Item = Update;

    fn next(&mut self) -> Option<Update> {
        self.recv()
    }
}

impl Drop for Updates {
    fn drop(&mut self) {
        let mut queue = self.0.lock();
        queue.hung_up = true;
        queue.text = None;
        let unread = std::mem::take(&mut queue.updates);
        let running = !queue.closed;
        drop(queue);
        // The owner takes the decision lock before the queue lock.
        if running {
            self.1.stop();
        }
        drop(unread);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::listen::{DictationId, Dropped, Kept};
    use crate::live::Snapshot;
    use crate::transcribe::FinalText;

    fn text(id: DictationId, words: &str) -> Update {
        Update::Text {
            id,
            view: Snapshot {
                tentative: words.into(),
                ..Snapshot::default()
            },
        }
    }

    fn ended(id: DictationId) -> Update {
        Update::Ended {
            id,
            reason: Kept::Silence,
            length: Duration::ZERO,
        }
    }

    /// Each update in a word, with the text of those that have one.
    fn unread(updates: &Updates) -> Vec<String> {
        std::iter::from_fn(|| updates.try_recv().ok())
            .map(|update| match update {
                Update::Started { .. } => "started".into(),
                Update::Text { view, .. } => view.tentative,
                Update::Cut { .. } => "cut".into(),
                Update::Ended { .. } => "ended".into(),
                Update::Done { .. } => "done".into(),
                Update::Abandoned { .. } => "abandoned".into(),
            })
            .collect()
    }

    #[test]
    fn a_late_reader_misses_only_texts_that_were_replaced() {
        let (outbox, updates) = outbox(Arc::default());
        let first = DictationId::first();
        let second = DictationId::first();
        outbox.send(Update::Started { id: first });
        outbox.send(text(first, "a"));
        outbox.send(text(first, "a b"));
        outbox.send(Update::Cut {
            id: first,
            range: 0..1,
            forced: false,
        });
        // It has seen the cut, so it must not come before it.
        outbox.send(text(first, "a b c"));
        outbox.send(ended(first));
        outbox.send(Update::Started { id: second });
        outbox.send(text(second, "x"));
        outbox.send(Update::Done {
            id: first,
            text: FinalText::default(),
            shown: None,
        });
        outbox.send(text(second, "x y"));
        assert_eq!(
            unread(&updates),
            ["started", "cut", "a b c", "ended", "started", "done", "x y"]
        );

        // A text that was read is not replaced, and neither is what has taken its place.
        outbox.send(text(second, "1"));
        outbox.send(ended(first));
        assert!(matches!(updates.try_recv(), Ok(Update::Text { .. })));
        outbox.send(text(second, "2"));
        assert_eq!(unread(&updates), ["ended", "2"]);
        outbox.send(ended(first));
        outbox.send(text(second, "3"));
        assert!(matches!(updates.try_recv(), Ok(Update::Ended { .. })));
        outbox.send(text(second, "4"));
        assert_eq!(unread(&updates), ["4"]);
    }

    #[test]
    fn an_update_has_the_time_it_was_sent_however_late_it_is_read() {
        // A coarse clock shows the same time for a while.
        let tick = || {
            let before = Instant::now();
            loop {
                let now = Instant::now();
                if now > before {
                    return now;
                }
            }
        };
        let (outbox, updates) = outbox(Arc::default());
        let id = DictationId::first();
        outbox.send(text(id, "a"));
        let replacing = tick();
        outbox.send(ended(id));
        outbox.send(text(id, "a b"));
        let sent = Instant::now();
        drop(outbox);
        tick();
        let (first, update) = updates.recv_sent(None).expect("the end");
        assert!(matches!(update, Update::Ended { .. }));
        // The time of the text is that of the newest, not of the one it replaced.
        let (second, update) = updates.recv_sent(Some(Duration::ZERO)).expect("the text");
        assert!(matches!(update, Update::Text { .. }));
        assert!(replacing <= first && first <= second && second <= sent);
        assert_eq!(
            updates.recv_sent(None).err(),
            Some(RecvTimeoutError::Disconnected)
        );
    }

    #[test]
    fn what_waits_is_read_before_the_end_which_wakes_every_reader() {
        let (sender, updates) = outbox(Arc::default());
        let id = DictationId::first();
        assert_eq!(updates.try_recv().err(), Some(TryRecvError::Empty));
        assert_eq!(
            updates.recv_timeout(Duration::ZERO).err(),
            Some(RecvTimeoutError::Timeout)
        );
        sender.send(ended(id));
        // Also without any time left to wait.
        assert!(updates.recv_timeout(Duration::ZERO).is_ok());
        // Each update is read before the next is sent, so that the readers wait for it, and all
        // of them for the end.
        let (read, was_read) = std::sync::mpsc::sync_channel(1);
        std::thread::scope(|scope| {
            let sender = sender;
            for _ in 0..3 {
                scope.spawn(|| (&updates).for_each(|_| read.send(()).expect("test")));
            }
            for _ in 0..20 {
                sender.send(ended(id));
                was_read
                    .recv_timeout(Duration::from_secs(5))
                    .expect("a reader that wakes");
            }
        });
        assert_eq!(updates.try_recv().err(), Some(TryRecvError::Disconnected));
        assert_eq!(
            updates.recv_timeout(Duration::MAX).err(),
            Some(RecvTimeoutError::Disconnected)
        );

        let (sender, updates) = outbox(Arc::default());
        sender.send(ended(id));
        drop(updates);
        sender.send(Update::Abandoned {
            id,
            reason: Dropped::Cancelled,
        });
        assert!(sender.0.lock().updates.is_empty());
    }
}
