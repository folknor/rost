//! Private contract with rost-bench, subject to change without notice.
//! No scheduling decision depends on the event stream.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};

#[derive(Clone, Default)]
pub struct Bench {
    pub disable_ends: bool,
    events: Option<Events>,
}

#[derive(Clone)]
struct Events {
    sender: SyncSender<Event>,
    lost: Arc<AtomicBool>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Event {
    /// Every seal including quiet pieces. Waiting includes the running final.
    Seal {
        through: usize,
        waiting: usize,
        last: bool,
    },
    /// Exclusive sample position where the driver's pause began or ended.
    Pause { through: usize, paused: bool },
    /// A predicted final changed the tentative display.
    Shown(usize),
    /// The owner resolved a piece with this request, speculative or ordinary.
    Committed(usize),
    /// The owner gave up this request. Its worker may still return success.
    Discarded(usize),
}

impl Bench {
    pub fn observe(&mut self, capacity: usize) -> (Receiver<Event>, Arc<AtomicBool>) {
        let (sender, receiver) = mpsc::sync_channel(capacity);
        let lost = Arc::default();
        self.events = Some(Events {
            sender,
            lost: Arc::clone(&lost),
        });
        (receiver, lost)
    }

    pub(super) fn send(&self, event: Event) {
        if let Some(events) = &self.events
            && events.sender.try_send(event).is_err()
        {
            events.lost.store(true, Ordering::Relaxed);
        }
    }

    pub(super) fn track(&self, serial: usize) -> Option<Tracked> {
        self.events.as_ref()?;
        Some(Tracked {
            serial,
            bench: self.clone(),
            committed: false,
        })
    }
}

/// Follows a request through confirmation, withdrawal, replacement and abandonment.
pub(super) struct Tracked {
    pub serial: usize,
    bench: Bench,
    committed: bool,
}

impl Tracked {
    pub fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for Tracked {
    fn drop(&mut self) {
        self.bench.send(if self.committed {
            Event::Committed(self.serial)
        } else {
            Event::Discarded(self.serial)
        });
    }
}
