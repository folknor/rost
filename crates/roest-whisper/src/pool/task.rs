//! A borrowed loop shared with workers until they have all checked out.
//!
//! The pool publishes one job per dispatch. For a region that job is
//! `Region::worker` throughout, while the region publishes successive jobs
//! of its own. Each slot has one publisher and its own completion barrier.

use super::{IN_TASK, Task, lock};
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::thread;

struct Job<'a> {
    count: usize,
    task: &'a Task<'a>,
}

#[derive(Default)]
pub(super) struct Published(AtomicPtr<()>);

impl Published {
    /// Under the scheduler's exclusive turn, `run` signals the workers and
    /// does the caller's part. Always join the readers before returning
    /// either the result or a panic. A caller panic takes precedence.
    pub(super) fn publish<R>(
        &self,
        count: usize,
        task: &Task<'_>,
        run: impl FnOnce() -> R,
        join: impl FnOnce() -> Option<Payload>,
    ) -> thread::Result<R> {
        let job = Job { count, task };
        // The scheduler's release and acquire operations order access to
        // the pointer. It is stale between jobs and must not be read then.
        self.0.store(
            std::ptr::from_ref(&job).cast_mut().cast(),
            Ordering::Relaxed,
        );
        let result = catch_unwind(AssertUnwindSafe(run));
        if let Some(panic) = join() {
            if result.is_ok() {
                return Err(panic);
            }
            // A losing payload may itself panic on drop. Leak it to keep
            // the original caller panic, as for competing worker panics.
            std::mem::forget(panic);
        }
        result
    }

    /// # Safety
    /// The worker must have acquired the publisher's signal and must
    /// acknowledge completion only after this call returns.
    pub(super) unsafe fn with_job<R>(&self, run: impl FnOnce(usize, &Task<'_>) -> R) -> R {
        let ptr = self.0.load(Ordering::Relaxed).cast::<Job<'_>>();
        // SAFETY: the signaling protocol keeps the publisher's stack job
        // and its Sync task alive and immutable throughout this call.
        // The callback cannot take the borrow out of this scope.
        let job = unsafe { &*ptr };
        run(job.count, job.task)
    }
}

/// Tasks nested in another task run inline, including on the caller.
pub(super) fn enter_task() -> impl Drop {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            IN_TASK.set(self.0);
        }
    }
    Restore(IN_TASK.replace(true))
}

type Payload = Box<dyn Any + Send>;

#[derive(Default)]
pub(super) struct PanicSlot(Mutex<Option<Payload>>);

impl PanicSlot {
    pub(super) fn record(&self, payload: Payload) {
        let mut first = lock(&self.0);
        if first.is_none() {
            *first = Some(payload);
        } else {
            // Dropping it could panic again before the worker signals completion.
            std::mem::forget(payload);
        }
    }

    pub(super) fn take(&self) -> Option<Payload> {
        lock(&self.0).take()
    }
}
