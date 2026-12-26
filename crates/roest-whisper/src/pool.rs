//! A thread pool for many short parallel loops.
//!
//! Ordinary loops hand out work dynamically. Their tasks can be bands, which start loops of their own
//! that idle threads help with. A decoder step can instead
//! keep its workers inside a region and give each a static range per phase.
//! Between jobs workers spin briefly and then sleep without a timeout.
//!
//! What makes it sound to lend a loop to other threads is argued in `loan`, and what makes it sound to
//! cut data between them in `split`. From the rest of the pool they need no more than that its locks
//! lock.

mod loan;
mod parking;
mod split;

pub(crate) use loan::held;
use loan::{Lender, Waits};
pub use split::Tile;
use std::num::NonZeroUsize;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};

use crate::error::{Error, Result};

/// A poisoned lock of the pool is still good. What they guard is nothing, or a slot that is
/// written in one step.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Threads that share the work of a loop with the thread that calls it.
pub struct Pool {
    lender: Lender,
    workers: Vec<JoinHandle<()>>,
}

impl Pool {
    /// A pool of `threads` threads, the caller of each loop counted as one.
    pub fn new(threads: NonZeroUsize) -> Result<Self> {
        Self::with_waits(threads, Waits::default())
    }

    fn with_waits(threads: NonZeroUsize, waits: Waits) -> Result<Self> {
        let requested = threads.get();
        // A limit beyond usize cannot be passed.
        if requested - 1 > usize::try_from(Lender::MOST).unwrap_or(usize::MAX) {
            return Err(Error::Threads {
                requested,
                worker: 0,
                source: std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("the pool supports at most {} workers", Lender::MOST),
                ),
            });
        }
        let mut pool = Self {
            lender: Lender::new(waits),
            workers: Vec::new(),
        };
        for i in 1..requested {
            let worker = pool.lender.add_worker();
            let thread = thread::Builder::new()
                .name(format!("whisper-{i}"))
                .spawn(move || worker.run())
                .map_err(|source| Error::Threads {
                    requested,
                    worker: i,
                    source,
                })?;
            pool.workers.push(thread);
        }
        pool.lender.complete();
        Ok(pool)
    }

    /// How many threads a loop that starts here can count on: all of the pool, or one inside a task and
    /// in a region of another pool. There loops run in place, but for those of a band, which others
    /// help with if they have nothing else to do. Every thread of a loop gets the same answer, so they
    /// plan nested work alike.
    pub fn threads(&self) -> usize {
        self.lender.threads()
    }

    /// Whether a loop of several tasks that starts here gives each thread one range, as a phase of a
    /// region.
    pub(crate) fn in_region(&self) -> bool {
        self.lender.in_region()
    }

    /// A loop over plain numbers. The engine only has loops over data, see `split`.
    #[cfg(test)]
    pub(crate) fn run(&self, count: usize, task: &loan::Task<'_>) {
        self.lender.run(count, task);
    }

    /// Runs `body` on this thread, with its loops on a team that stays together. The caller can
    /// scatter cache rows and borrow new data between loops. It holds the turn and reserves the workers all
    /// that time, so code from outside the engine has to run between regions. Inside a task or another
    /// region this only calls `body`.
    ///
    /// The bound is not for the threads, as `body` never leaves this one. It refuses a body that
    /// captures a [`crate::Cancel`], whose question to the caller must not be asked in here.
    pub(crate) fn region<R>(&self, body: impl FnOnce() -> R + Send) -> R {
        self.lender.region(body)
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.lender.dismiss();
        for worker in self.workers.drain(..) {
            // A worker ends no other way than when dismissed, so there is nothing to report.
            drop(worker.join());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    pub(super) fn wait_until(ready: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !ready() {
            assert!(Instant::now() < deadline, "pool failed to make progress");
            thread::yield_now();
        }
    }

    // Each instance is used for one round only.
    pub(super) fn barrier(parties: usize) -> impl Fn() + Sync {
        let arrived = AtomicUsize::new(0);
        move || {
            arrived.fetch_add(1, Ordering::AcqRel);
            wait_until(|| arrived.load(Ordering::Acquire) == parties);
        }
    }

    pub(super) fn pool(threads: usize) -> Pool {
        Pool::new(NonZeroUsize::new(threads).expect("not zero")).expect("threads start")
    }

    /// Its threads sleep whenever they have nothing to do. By the usual waits they hardly ever do
    /// so between loops that follow each other, and then the race between going to sleep and being
    /// woken is hardly ever run.
    fn drowsy_pool(threads: usize) -> Pool {
        let threads = NonZeroUsize::new(threads).expect("not zero");
        let waits = Waits {
            hard: Duration::ZERO,
            idle: Duration::ZERO,
        };
        Pool::with_waits(threads, waits).expect("threads start")
    }

    /// Until this many workers sleep or are just about to, which is all that a lost wake takes.
    fn wait_for_sleepers(pool: &Pool, count: usize) {
        wait_until(|| pool.lender.asleep() == count);
    }

    /// Runs a loop and checks that every index came exactly once.
    fn check(pool: &Pool, count: usize) {
        let hits: Vec<AtomicUsize> = (0..count).map(|_| AtomicUsize::new(0)).collect();
        pool.run(count, &|i| {
            hits[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn too_many_workers_are_rejected_before_starting_any() {
        let overflow = usize::try_from(Lender::MOST).expect("worker count fits usize") + 2;
        for count in [overflow, usize::MAX] {
            let threads = NonZeroUsize::new(count).expect("positive");
            assert!(matches!(
                Pool::new(threads),
                Err(Error::Threads { requested, worker: 0, source })
                    if requested == count && source.kind() == std::io::ErrorKind::InvalidInput
            ));
        }
    }

    #[test]
    fn every_index_runs_once() {
        for threads in [1, 2, 5] {
            for pool in [pool(threads), drowsy_pool(threads)] {
                assert_eq!(pool.threads(), threads);
                for round in 0..2000 {
                    check(&pool, round % 23);
                }
                for _ in 0..100 {
                    pool.region(|| (0..23).for_each(|count| check(&pool, count)));
                }
            }
        }
    }

    #[test]
    fn sleeping_workers_come_back() {
        for (pool, rounds) in [(pool(4), 5), (drowsy_pool(4), 500)] {
            for _ in 0..rounds {
                check(&pool, 100);
                // Wait until all three workers go to sleep, then see that each takes part again:
                // the tasks below only end once four threads are in one.
                wait_for_sleepers(&pool, 3);
                let barrier = barrier(4);
                pool.run(4, &|_| {
                    barrier();
                });
                wait_for_sleepers(&pool, 3);
                pool.region(|| check(&pool, 100));
            }
            // Dropping the pool wakes them too, or it would wait for them here.
            wait_for_sleepers(&pool, 3);
        }
    }

    #[test]
    fn a_panic_reaches_the_caller_and_the_pool_survives() {
        let pool = pool(4);
        for bad in [0, 50, 99] {
            let result = catch_unwind(AssertUnwindSafe(|| {
                pool.run(100, &|i| assert!(i != bad, "task {i}"));
            }));
            let payload = result.expect_err("a task panicked");
            let message = payload.downcast_ref::<String>().expect("a message");
            assert_eq!(*message, format!("task {bad}"));
            assert!(!held());
            check(&pool, 100);
        }
    }

    #[test]
    fn payloads_that_panic_when_dropped_do_no_harm() {
        struct Bomb;
        impl Drop for Bomb {
            fn drop(&mut self) {
                panic!("dropped");
            }
        }
        let pool = pool(4);
        for _ in 0..50 {
            let barrier = barrier(4);
            let result = catch_unwind(AssertUnwindSafe(|| {
                pool.run(4, &|_| {
                    barrier();
                    std::panic::panic_any(Bomb);
                });
            }));
            let payload = result.expect_err("every task panicked");
            assert!(payload.is::<Bomb>());
            std::mem::forget(payload);
            check(&pool, 100);
        }
    }

    #[test]
    fn region_owners_run_each_others_loops_inline() {
        let a = pool(2);
        let b = pool(2);
        let ready = barrier(2);
        let run = |outer: &Pool, inner: &Pool| {
            outer.region(|| {
                let here = thread::current().id();
                ready();
                inner.region(|| {
                    assert_eq!((outer.threads(), inner.threads()), (2, 1));
                    let mut data = [0; 2];
                    inner.for_each_chunk(&mut data, 1, &|i, chunk| {
                        assert_eq!(thread::current().id(), here);
                        assert_eq!(outer.threads(), 1);
                        chunk[0] = i + 1;
                    });
                    assert_eq!(data, [1, 2]);
                });
                check(outer, 10);
            });
        };
        thread::scope(|scope| {
            scope.spawn(|| run(&a, &b));
            run(&b, &a);
        });
    }

    #[test]
    fn nested_loops_run_in_place() {
        let inner = pool(3);
        for (threads, count) in [(3, 10), (3, 1), (1, 10)] {
            let outer = pool(threads);
            let total = AtomicUsize::new(0);
            outer.run(count, &|_| {
                assert!(held());
                for pool in [&outer, &inner] {
                    let here = thread::current().id();
                    pool.run(10, &|_| {
                        assert_eq!(thread::current().id(), here);
                        total.fetch_add(1, Ordering::Relaxed);
                    });
                }
            });
            assert_eq!(total.load(Ordering::Relaxed), count * 20);
            assert!(!held());
        }
    }

    #[test]
    fn callers_take_turns() {
        let pool = pool(3);
        thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| (0..500).for_each(|n| check(&pool, n % 17)));
            }
        });
    }

    #[test]
    fn phases_cover_ranges_and_nested_tasks_stay_inline() {
        let pool = pool(5);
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

    /// The data is plain, so nothing but the pool orders the writes of one loop before the reads of the
    /// next, whichever thread does them.
    #[test]
    fn bands_and_their_loops_cover_the_data_in_order() {
        const WIDTH: usize = 40;
        // Depends on the place, on the step and on another place that another thread may have written.
        let next = |before: &[usize], step: usize, at: usize| {
            3 * before[(7 * at + step) % WIDTH] + before[at] + at
        };
        for threads in [1, 2, 5] {
            for pool in [pool(threads), drowsy_pool(threads)] {
                for round in 0..300 {
                    let count = 1 + round % 9;
                    let mut data: Vec<usize> = (0..count * WIDTH).map(|i| i + round).collect();
                    let mut expected = data.clone();
                    for band in expected.chunks_mut(WIDTH) {
                        for step in 0..4 {
                            let before = band.to_vec();
                            for (at, x) in band.iter_mut().enumerate() {
                                *x = next(&before, step, at);
                            }
                        }
                    }
                    let mut bands: Vec<_> = data.chunks_mut(WIDTH).collect();
                    pool.for_each_band(&mut bands, &|band| {
                        for step in 0..4 {
                            let before = band.to_vec();
                            pool.for_each_chunk(band, 3, &|i, chunk| {
                                for (j, x) in chunk.iter_mut().enumerate() {
                                    *x = next(&before, step, 3 * i + j);
                                }
                            });
                        }
                    });
                    assert_eq!(data, expected);
                }
                pool.for_each_band(&mut [(); 0], &|()| panic!("no bands"));
            }
        }
    }

    #[test]
    fn a_failed_phase_can_be_followed_by_another_borrow_in_the_same_region() {
        let pool = pool(3);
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
            assert!(pool.in_region());
            pool.for_each_chunk(&mut data, 1, &|_, chunk| chunk[0] += 1);
            assert_eq!(data, [1, 2, 3]);
        });
    }

    #[test]
    fn a_panic_on_either_side_releases_the_team() {
        let pool = pool(3);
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
