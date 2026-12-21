//! One owner publishes successive phases. Each worker writes only its
//! own completion line. The caller can scatter cache rows, check for
//! cancellation and borrow new data between barriers.

use super::*;

thread_local! {
    // Compared by address only. A region never migrates to another thread.
    static OWNER: Cell<*const Pool> = const { Cell::new(std::ptr::null()) };
}

#[repr(align(64))]
struct Signal(AtomicUsize);

const STOP: usize = 2;
const FAILED: usize = 4;

pub(super) struct Region {
    start: Signal,
    job: UnsafeCell<Job>,
    done: Vec<Signal>,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

// SAFETY: only the owner publishes a Sync task, between barriers. See phase.
unsafe impl Sync for Region {}
// SAFETY: moving an unused pool moves no live tasks.
unsafe impl Send for Region {}

impl Pool {
    pub(crate) fn in_region(&self) -> bool {
        std::ptr::eq(OWNER.get(), self)
    }

    pub(crate) fn region<R>(&self, body: impl FnOnce() -> R) -> R {
        if self.workers.is_empty() || IN_TASK.get() || !OWNER.get().is_null() {
            return body();
        }
        let region = &self.region;
        self.dispatch(self.workers.len(), &|i| region.worker(i), true, || {
            OWNER.set(self);
            let result = catch_unwind(AssertUnwindSafe(body));
            OWNER.set(std::ptr::null());
            region.start.0.store(STOP, Ordering::Release);
            result.unwrap_or_else(|panic| resume_unwind(panic))
        })
    }
}

impl Region {
    pub(super) fn new(workers: usize) -> Self {
        Self {
            start: Signal(AtomicUsize::new(0)),
            job: UnsafeCell::new(Job {
                task: &|_| {},
                count: 0,
            }),
            done: (0..workers).map(|_| Signal(AtomicUsize::new(0))).collect(),
            panic: Mutex::new(None),
        }
    }

    pub(super) fn reset(&self) {
        self.start.0.store(0, Ordering::Relaxed);
        for line in &self.done {
            line.0.store(0, Ordering::Relaxed);
        }
    }

    fn range(&self, id: usize, count: usize, task: &Task<'_>) {
        let threads = self.done.len() + 1;
        let (size, extra) = (count / threads, count % threads);
        let first = id * size + id.min(extra);
        (first..first + size + usize::from(id < extra)).for_each(task);
    }

    fn worker(&self, id: usize) {
        let mut last = 0;
        loop {
            let sense = changed(&self.start, last);
            if sense == STOP {
                return;
            }
            // SAFETY: acquiring start sees the job and its borrows. The
            // owner cannot change or release either until we signal done.
            let Job { task, count } = unsafe { *self.job.get() };
            // SAFETY: as above. No reference survives the release below.
            let task = unsafe { &*task };
            let result = catch_unwind(AssertUnwindSafe(|| self.range(id, count, task)));
            let mut signal = sense;
            if let Err(payload) = result {
                let mut panic = lock(&self.panic);
                if panic.is_none() {
                    *panic = Some(payload);
                } else {
                    std::mem::forget(payload);
                }
                signal |= FAILED;
            }
            self.done[id].0.store(signal, Ordering::Release);
            last = sense;
        }
    }

    pub(super) fn phase(&self, count: usize, task: &Task<'_>) {
        if count <= 1 {
            IN_TASK.set(true);
            let result = catch_unwind(AssertUnwindSafe(|| (0..count).for_each(task)));
            IN_TASK.set(false);
            return result.unwrap_or_else(|panic| resume_unwind(panic));
        }
        let last = self.start.0.load(Ordering::Relaxed);
        // SAFETY: only the owner gets here, nested tasks run inline. All
        // workers acknowledged the previous phase. Publish this borrowed
        // task only until every worker has acknowledged this one, even
        // when either the caller or a worker panics.
        unsafe {
            *self.job.get() = Job {
                task: std::mem::transmute::<*const Task<'_>, *const Task<'static>>(task),
                count,
            };
        }
        IN_TASK.set(true);
        self.start.0.store(last ^ 1, Ordering::Release);
        let result = catch_unwind(AssertUnwindSafe(|| {
            self.range(self.done.len(), count, task);
        }));
        let mut failed = false;
        for line in &self.done {
            failed |= changed(line, last) & FAILED != 0;
        }
        IN_TASK.set(false);
        if failed {
            let panic = lock(&self.panic).take().expect("a failed worker");
            if result.is_ok() {
                resume_unwind(panic);
            }
            std::mem::forget(panic);
        }
        if let Err(panic) = result {
            resume_unwind(panic);
        }
    }
}

const YIELD_AFTER_SPINS: usize = 4096;

fn changed(line: &Signal, last: usize) -> usize {
    let mut spins = 0;
    loop {
        let value = line.0.load(Ordering::Acquire);
        if value & !FAILED != last {
            return value;
        }
        // Give a preempted peer a turn even on an oversubscribed host.
        if spins == YIELD_AFTER_SPINS {
            thread::yield_now();
            spins = 0;
        }
        spins += 1;
        std::hint::spin_loop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phases_cover_ranges_and_nested_tasks_stay_inline() {
        let pool = Pool::new(NonZeroUsize::new(5).expect("five")).expect("pool");
        thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    for n in 1..20 {
                        pool.region(|| {
                            let mut values = vec![0; n];
                            for _ in 0..25 {
                                pool.for_each_chunk(&mut values, 1, &|i, value| {
                                    let here = thread::current().id();
                                    pool.run(3, &|_| assert_eq!(thread::current().id(), here));
                                    value[0] += i + 1;
                                });
                            }
                            assert!(values.iter().enumerate().all(|(i, x)| *x == (i + 1) * 25));
                        });
                    }
                });
            }
        });
    }

    #[test]
    fn a_panic_on_either_side_releases_the_team() {
        let pool = Pool::new(NonZeroUsize::new(3).expect("three")).expect("pool");
        for bad in 0..3 {
            assert!(
                catch_unwind(AssertUnwindSafe(|| {
                    pool.region(|| pool.run(3, &|i| assert_ne!(i, bad)));
                }))
                .is_err()
            );
            pool.region(|| pool.run(3, &|_| {}));
        }
    }
}
