//! One owner publishes successive phases. Each worker writes only its
//! own completion line. The caller can scatter cache rows and borrow new
//! data between barriers. It holds the turn and the workers spin all that
//! time, so code from outside the engine has to run between regions.

use super::*;

thread_local! {
    // Compared by address only. A region never migrates to another thread.
    static OWNER: Cell<*const Pool> = const { Cell::new(std::ptr::null()) };
}

pub(super) fn owned() -> bool {
    !OWNER.get().is_null()
}

// A cache line of its own, so that a thread spinning on one signal is not
// disturbed by writes to another. The attribute takes only a literal.
#[repr(align(64))]
struct Signal(AtomicUsize);

const _: () = assert!(align_of::<Signal>() == 64 && size_of::<Signal>() == 64);

const STOP: usize = 2;
const FAILED: usize = 4;

pub(super) struct Region {
    start: Signal,
    job: Published,
    done: Vec<Signal>,
    panic: PanicSlot,
}

impl Pool {
    pub(crate) fn in_region(&self) -> bool {
        std::ptr::eq(OWNER.get(), self)
    }

    /// Runs `body` on this thread, with every loop of it on the same team.
    ///
    /// The bound is not for the threads, as `body` never leaves this one. It refuses a body that
    /// captures a [`crate::Cancel`], whose question to the caller must not be asked in here.
    pub(crate) fn region<R>(&self, body: impl FnOnce() -> R + Send) -> R {
        if self.workers.is_empty() || IN_TASK.get() || owned() {
            return body();
        }
        let region = &self.region;
        self.dispatch(region.done.len(), &|i| region.worker(i), true, || {
            OWNER.set(self);
            let result = catch_unwind(AssertUnwindSafe(body));
            OWNER.set(std::ptr::null());
            region.start.0.store(STOP, Ordering::Release);
            result.unwrap_or_else(|panic| resume_unwind(panic))
        })
    }
}

impl Region {
    pub(super) fn new() -> Self {
        Self {
            start: Signal(AtomicUsize::new(0)),
            job: Published::default(),
            done: Vec::new(),
            panic: PanicSlot::default(),
        }
    }

    pub(super) fn add_worker(&mut self) {
        self.done.push(Signal(AtomicUsize::new(0)));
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
            // Already inside the outer dispatch's task.
            let result = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: we acquired start above and the owner waits
                // for our release to done before the phase can end.
                unsafe { self.job.with_job(|count, task| self.range(id, count, task)) };
            }));
            let mut signal = sense;
            if let Err(payload) = result {
                self.panic.record(payload);
                signal |= FAILED;
            }
            self.done[id].0.store(signal, Ordering::Release);
            last = sense;
        }
    }

    pub(super) fn phase(&self, count: usize, task: &Task<'_>) {
        let _task = enter_task();
        let last = self.start.0.load(Ordering::Relaxed);
        let result = self.job.publish(
            count,
            task,
            || {
                self.start.0.store(last ^ 1, Ordering::Release);
                self.range(self.done.len(), count, task);
            },
            || {
                let mut failed = false;
                for line in &self.done {
                    failed |= changed(line, last) & FAILED != 0;
                }
                failed.then(|| self.panic.take().expect("a failed worker"))
            },
        );
        result.unwrap_or_else(|panic| resume_unwind(panic));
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
    fn a_failed_phase_can_be_followed_by_another_borrow_in_the_same_region() {
        let pool = Pool::new(NonZeroUsize::new(3).expect("three")).expect("pool");
        pool.region(|| {
            let mut data = [0; 3];
            let result = catch_unwind(AssertUnwindSafe(|| {
                pool.for_each_chunk(&mut data, 1, &|i, chunk| {
                    chunk[0] = i;
                    std::panic::panic_any(i);
                });
            }));
            let panic = result.expect_err("every thread panicked");
            assert_eq!(panic.downcast_ref::<usize>(), Some(&2));
            assert!(!IN_TASK.get());
            pool.for_each_chunk(&mut data, 1, &|_, chunk| chunk[0] += 1);
            assert_eq!(data, [1, 2, 3]);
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
