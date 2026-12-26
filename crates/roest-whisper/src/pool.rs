//! A thread pool for many short parallel loops.
//!
//! Ordinary loops hand out work dynamically. A decoder step can instead
//! keep its workers inside a region and give each a static range per phase.
//! Between jobs workers spin briefly and then sleep without a timeout.

mod region;
mod task;
use region::Region;
use std::cell::Cell;
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use task::{PanicSlot, Published, enter_task};

use crate::error::{Error, Result};

/// How long an idle worker keeps looking for work before it sleeps. Long enough to cover what the
/// decoder does on one thread between two steps.
const SPIN: Duration = Duration::from_millis(2);

/// How long it, or a caller waiting for the last worker, does so without yielding its core.
const SPIN_HARD: Duration = Duration::from_micros(50);

// These waits bridge work on the same pool. Tune them together against worker
// wake latency and idle CPU use before exposing independent caller controls.

type Task<'a> = dyn Fn(usize) + Sync + 'a;

// Targets without 64-bit atomics get half the bits for each part. The number comes round again
// after 65,536 loops there, which costs speed at most. It only tells a worker which loop it has
// already done, so a match makes it sit out one ordinary loop, and the caller does that work. No
// borrow depends on it: a worker joins by exchanging the word as it stands, which only succeeds
// while a loop is open, and reads the job after that.
#[cfg(target_has_atomic = "64")]
use std::sync::atomic::AtomicU64 as AtomicWord;
#[cfg(target_has_atomic = "64")]
type Bits = u64;
#[cfg(not(target_has_atomic = "64"))]
use std::sync::atomic::AtomicU32 as AtomicWord;
#[cfg(not(target_has_atomic = "64"))]
type Bits = u32;

/// The state of the current loop in one word, so that joining it and finding it open is one step:
/// the loop number in the upper half, the open and region bits, then the
/// number of workers inside. Only workers join, so Pool::new bounds that count.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Word(Bits);

impl Word {
    const HALF: u32 = Bits::BITS / 2;
    const OPEN: Bits = 1 << (Self::HALF - 1);
    // Every worker is needed even if the last job it saw was exactly
    // a full cycle of jobs ago and the number has wrapped.
    const REGION: Bits = 1 << (Self::HALF - 2);
    const INSIDE: Bits = Self::REGION - 1;

    fn number(self) -> Bits {
        self.0 >> Self::HALF
    }

    fn is_open(self) -> bool {
        self.0 & Self::OPEN != 0
    }

    fn inside(self) -> Bits {
        self.0 & Self::INSIDE
    }

    fn next_open(self) -> Self {
        Self((self.number() + 1) << Self::HALF | Self::OPEN)
    }

    /// Whether a worker that last joined loop `last` should join.
    fn wants(self, last: Bits) -> bool {
        self.is_open() && (self.number() != last || self.0 & Self::REGION != 0)
    }
}

struct Shared {
    word: AtomicWord,
    job: Published,
    /// The next index of the loop to hand out.
    next: AtomicUsize,
    /// The first worker panic, used only if the caller did not panic.
    panic: PanicSlot,
    /// For the caller, to wait until the workers inside have left. Parking it instead would swallow
    /// wakeups that the program around it sends to its thread.
    leave: Mutex<()>,
    left: Condvar,
    shutdown: AtomicBool,
    sleepers: AtomicUsize,
    sleep: Mutex<()>,
    wake: Condvar,
}

thread_local! {
    /// Set while this thread runs tasks, of any pool.
    static IN_TASK: Cell<bool> = const { Cell::new(false) };
}

/// Whether this thread runs a task or owns a region, of any pool. Others may then be waiting for
/// it, so it must not run code that could wait for them in turn.
pub(crate) fn held() -> bool {
    IN_TASK.get() || region::owned()
}

/// Nothing that can panic runs under the pool's own locks, so a poisoned one is still good.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Shared {
    fn word(&self, order: Ordering) -> Word {
        Word(self.word.load(order))
    }

    /// Runs tasks until none are left. A panic ends the loop early.
    fn work(&self, count: usize, task: &Task<'_>) -> thread::Result<()> {
        let _task = enter_task();
        let result = catch_unwind(AssertUnwindSafe(|| {
            loop {
                let index = self.next.fetch_add(1, Ordering::Relaxed);
                if index >= count {
                    break;
                }
                task(index);
            }
        }));
        if result.is_err() {
            self.next.store(count, Ordering::Relaxed);
        }
        result
    }

    /// Joins the loop of `word` if it is still open, and helps to finish it.
    fn join(&self, word: Word) -> bool {
        // The SeqCst store that opened the loop comes before this in the word's order, so the job
        // written before it is visible.
        let joined =
            self.word
                .compare_exchange(word.0, word.0 + 1, Ordering::Acquire, Ordering::Relaxed);
        if joined.is_err() {
            return false;
        }
        // SAFETY: the acquire above joined the loop. `close` waits until
        // we leave below before the caller can end the publication.
        let result = unsafe { self.job.with_job(|count, task| self.work(count, task)) };
        if let Err(payload) = result {
            self.panic.record(payload);
        }
        let before = Word(self.word.fetch_sub(1, Ordering::AcqRel));
        if !before.is_open() && before.inside() == 1 {
            // The caller may be waiting for exactly this. If it has not seen it yet, it holds this
            // lock until it waits.
            drop(lock(&self.leave));
            self.left.notify_all();
        }
        true
    }

    fn worker(&self) {
        let mut last = 0;
        let mut idle_since = None;
        while !self.shutdown.load(Ordering::Relaxed) {
            let word = self.word(Ordering::Relaxed);
            if word.wants(last) {
                if self.join(word) {
                    last = word.number();
                    idle_since = None;
                }
                continue;
            }
            for _ in 0..32 {
                std::hint::spin_loop();
            }
            let idle = idle_since.get_or_insert_with(Instant::now).elapsed();
            if idle > SPIN {
                self.sleep_until_wanted(last);
                idle_since = None;
            } else if idle > SPIN_HARD {
                thread::yield_now();
            }
        }
    }

    fn sleep_until_wanted(&self, last: Bits) {
        let mut guard = lock(&self.sleep);
        // Either the caller that opens a loop sees this thread among the sleepers and takes the lock
        // to wake it, or the load below sees the open loop. Both sides are SeqCst for that.
        self.sleepers.fetch_add(1, Ordering::SeqCst);
        while !self.shutdown.load(Ordering::Relaxed) && !self.word(Ordering::SeqCst).wants(last) {
            guard = self
                .wake
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
        self.sleepers.fetch_sub(1, Ordering::Relaxed);
    }

    /// Admit workers only once the job and its first index are visible.
    fn open(&self, region: bool) {
        self.next.store(0, Ordering::Relaxed);
        let open = self.word(Ordering::Acquire).next_open();
        self.word.store(
            open.0 | if region { Word::REGION } else { 0 },
            Ordering::SeqCst,
        );
        if self.sleepers.load(Ordering::SeqCst) > 0 {
            // A sleeper that has not seen the open loop holds this lock until it waits.
            drop(lock(&self.sleep));
            self.wake.notify_all();
        }
    }

    /// Lets no more workers into the loop, and waits for those inside to leave.
    fn close(&self) {
        self.word.fetch_and(!Word::OPEN, Ordering::Relaxed);
        let busy = || self.word(Ordering::Acquire).inside() != 0;
        let mut waiting_since = None;
        while busy() {
            if waiting_since.get_or_insert_with(Instant::now).elapsed() > SPIN_HARD {
                let mut guard = lock(&self.leave);
                while busy() {
                    guard = self
                        .left
                        .wait(guard)
                        .unwrap_or_else(PoisonError::into_inner);
                }
                return;
            }
            std::hint::spin_loop();
        }
    }
}

/// Threads that share the work of a loop with the thread that calls it.
pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// Held for the length of a loop: callers on different threads take turns.
    turn: Mutex<()>,
    region: Region,
}

impl Pool {
    /// A pool of `threads` threads, the caller of each loop counted as one.
    pub fn new(threads: NonZeroUsize) -> Result<Self> {
        let requested = threads.get();
        // A limit beyond usize cannot be passed.
        if requested - 1 > usize::try_from(Word::INSIDE).unwrap_or(usize::MAX) {
            return Err(Error::Threads {
                requested,
                worker: 0,
                source: std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("the pool supports at most {} workers", Word::INSIDE),
                ),
            });
        }
        let shared = Arc::new(Shared {
            word: AtomicWord::new(0),
            job: Published::default(),
            next: AtomicUsize::new(0),
            panic: PanicSlot::default(),
            leave: Mutex::new(()),
            left: Condvar::new(),
            shutdown: AtomicBool::new(false),
            sleepers: AtomicUsize::new(0),
            sleep: Mutex::new(()),
            wake: Condvar::new(),
        });
        let mut pool = Self {
            shared,
            workers: Vec::new(),
            turn: Mutex::new(()),
            region: Region::new(),
        };
        for i in 1..requested {
            let shared = Arc::clone(&pool.shared);
            let worker = thread::Builder::new()
                .name(format!("whisper-{i}"))
                .spawn(move || shared.worker())
                .map_err(|source| Error::Threads {
                    requested,
                    worker: i,
                    source,
                })?;
            pool.workers.push(worker);
            pool.region.add_worker();
        }
        Ok(pool)
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Calls `task` with every number below `count`, spread over the threads, and returns when all
    /// calls have.
    ///
    /// If a task panics, the caller resumes the panic once all borrows have
    /// returned. The caller's panic wins over any worker panic. Inside a
    /// task, a nested loop runs on the current thread.
    pub fn run(&self, count: usize, task: &Task<'_>) {
        // A thread that holds the turn of one pool never waits for that of another,
        // whose holder could be waiting for the first.
        if count <= 1
            || self.workers.is_empty()
            || IN_TASK.get()
            || (region::owned() && !self.in_region())
        {
            let _task = enter_task();
            (0..count).for_each(task);
            return;
        }
        // Each thread takes one index too many to learn that none are left, which must not wrap.
        assert!(count <= usize::MAX / 2, "too many tasks");
        if self.in_region() {
            self.region.phase(count, task);
            return;
        }
        self.dispatch(count, task, false, || {
            if let Err(payload) = self.shared.work(count, task) {
                resume_unwind(payload);
            }
        });
    }

    fn dispatch<R>(
        &self,
        count: usize,
        task: &Task<'_>,
        region: bool,
        caller: impl FnOnce() -> R,
    ) -> R {
        let turn = lock(&self.turn);
        if region {
            self.region.reset();
        }
        let shared = &*self.shared;
        let result = shared.job.publish(
            count,
            task,
            || {
                shared.open(region);
                caller()
            },
            || {
                shared.close();
                shared.panic.take()
            },
        );
        drop(turn);
        result.unwrap_or_else(|panic| resume_unwind(panic))
    }

    /// Cuts `data` into pieces of `size`, the last one possibly shorter, and calls `task` with the
    /// number and the contents of each, spread over the threads.
    pub fn for_each_chunk<T: Send>(
        &self,
        data: &mut [T],
        size: usize,
        task: &(dyn Fn(usize, &mut [T]) + Sync),
    ) {
        assert!(size > 0);
        let len = data.len();
        let base = Base(data.as_mut_ptr());
        self.run(len.div_ceil(size), &|i| {
            let start = i * size;
            // SAFETY: each `i` comes once and gives a range of its own inside `data`, which stays
            // borrowed until `run` returns.
            let chunk = unsafe {
                std::slice::from_raw_parts_mut(base.get().add(start), size.min(len - start))
            };
            task(i, chunk);
        });
    }

    /// Cuts `data`, rows of `width` values, into tiles of `size` rows and columns, the last ones
    /// possibly smaller. Calls `task` with the first row, the first column and the contents of each,
    /// spread over the threads.
    pub fn for_each_tile<T: Send>(
        &self,
        data: &mut [T],
        width: usize,
        (rows, cols): (usize, usize),
        task: &(dyn Fn(usize, usize, &mut Tile<'_, T>) + Sync),
    ) {
        assert!(width > 0 && rows > 0 && cols > 0 && data.len().is_multiple_of(width));
        let count = data.len() / width;
        let across = width.div_ceil(cols);
        let base = Base(data.as_mut_ptr());
        self.run(count.div_ceil(rows) * across, &|i| {
            let (row, col) = (i / across * rows, i % across * cols);
            let mut tile = Tile {
                // SAFETY: row `row` and column `col` are inside `data`, which stays borrowed until
                // `run` returns. Each `i` comes once and gives a tile of its own.
                start: unsafe { base.get().add(row * width + col) },
                width,
                rows: rows.min(count - row),
                cols: cols.min(width - col),
                data: PhantomData,
            };
            task(row, col, &mut tile);
        });
    }
}

/// The start of data that tasks take different pieces of.
struct Base<T>(*mut T);

// SAFETY: every task takes a different piece, so this only moves `T`s between threads.
unsafe impl<T: Send> Sync for Base<T> {}

impl<T> Base<T> {
    fn get(&self) -> *mut T {
        self.0
    }
}

/// Some columns of some rows. Neighbouring tiles lie between its rows in memory, so there is no
/// slice of all of it.
pub struct Tile<'a, T> {
    start: *mut T,
    width: usize,
    rows: usize,
    cols: usize,
    data: PhantomData<&'a mut [T]>,
}

impl<'a, T> Tile<'a, T> {
    pub(crate) fn dense(data: &'a mut [T], width: usize) -> Self {
        assert!(width > 0 && data.len().is_multiple_of(width));
        Self {
            start: data.as_mut_ptr(),
            width,
            rows: data.len() / width,
            cols: width,
            data: PhantomData,
        }
    }
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn row(&mut self, i: usize) -> &mut [T] {
        assert!(i < self.rows);
        // SAFETY: the tile lies inside the data, has these columns to itself, and is borrowed for as
        // long as the slice.
        unsafe { std::slice::from_raw_parts_mut(self.start.add(i * self.width), self.cols) }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        {
            let _guard = lock(&self.shared.sleep);
            self.shared.shutdown.store(true, Ordering::Relaxed);
        }
        self.shared.wake.notify_all();
        for worker in self.workers.drain(..) {
            // Workers catch what tasks panic with, so there is nothing to report.
            drop(worker.join());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait_until(ready: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !ready() {
            assert!(Instant::now() < deadline, "pool failed to make progress");
            thread::yield_now();
        }
    }

    // Each instance is used for one round only.
    fn barrier(parties: usize) -> impl Fn() + Sync {
        let arrived = AtomicUsize::new(0);
        move || {
            arrived.fetch_add(1, Ordering::AcqRel);
            wait_until(|| arrived.load(Ordering::Acquire) == parties);
        }
    }

    fn pool(threads: usize) -> Pool {
        Pool::new(NonZeroUsize::new(threads).expect("not zero")).expect("threads start")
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
    fn regions_still_need_workers_after_wrap() {
        let wrapped = Word(Bits::MAX).next_open();
        assert_eq!(wrapped.number(), 0);
        assert_eq!(wrapped.inside(), 0);
        assert!(!wrapped.wants(0));
        assert!(Word(wrapped.0 | Word::REGION).wants(0));
    }

    #[test]
    fn too_many_workers_are_rejected_before_starting_any() {
        let overflow = usize::try_from(Word::INSIDE).expect("worker count fits usize") + 2;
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
            let pool = pool(threads);
            assert_eq!(pool.threads(), threads);
            for round in 0..2000 {
                check(&pool, round % 23);
            }
        }
    }

    #[test]
    fn sleeping_workers_come_back() {
        let pool = pool(4);
        for _ in 0..5 {
            check(&pool, 100);
            // Wait until all three workers sleep, then see that each of them takes part again:
            // the tasks below only end once four threads are in one.
            wait_until(|| pool.shared.sleepers.load(Ordering::SeqCst) == 3);
            let barrier = barrier(4);
            pool.run(4, &|_| {
                barrier();
            });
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
            assert!(!IN_TASK.get());
            check(&pool, 100);
        }
    }

    #[test]
    fn a_caller_waits_for_a_worker_to_leave_and_keeps_its_own_wakeups() {
        let pool = pool(2);
        let caller = thread::current().id();
        let done = AtomicBool::new(false);
        let barrier = barrier(2);
        thread::current().unpark();
        pool.run(2, &|_| {
            barrier();
            if thread::current().id() != caller {
                // Keep the worker inside until the caller starts waiting for it, and then past
                // the time it spins. If it is slower than this, the test only checks less.
                wait_until(|| !pool.shared.word(Ordering::Acquire).is_open());
                thread::sleep(Duration::from_millis(20));
                done.store(true, Ordering::Relaxed);
            }
        });
        assert!(done.load(Ordering::Relaxed));
        // Returns at once unless the wakeup from before the loop is gone. Only then does it take
        // the whole limit, which is far longer than a busy machine delays a thread.
        let limit = Duration::from_secs(10);
        let before = Instant::now();
        thread::park_timeout(limit);
        assert!(before.elapsed() < limit, "the pool took the wakeup");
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
    fn the_callers_panic_wins_even_when_the_worker_panics_first() {
        let pool = pool(2);
        let caller = thread::current().id();
        let barrier = barrier(2);
        let result = catch_unwind(AssertUnwindSafe(|| {
            pool.run(2, &|_| {
                barrier();
                if thread::current().id() != caller {
                    panic!("worker");
                }
                // The worker records its panic before leaving the loop.
                wait_until(|| pool.shared.word(Ordering::Acquire).inside() == 0);
                panic!("caller");
            });
        }));
        let payload = result.expect_err("both panicked");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"caller"));
        check(&pool, 10);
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
                    let mut data = [0; 2];
                    inner.for_each_chunk(&mut data, 1, &|i, chunk| {
                        assert_eq!(thread::current().id(), here);
                        assert!(IN_TASK.get());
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
                assert!(IN_TASK.get());
                for pool in [&outer, &inner] {
                    let here = thread::current().id();
                    pool.run(10, &|_| {
                        assert_eq!(thread::current().id(), here);
                        total.fetch_add(1, Ordering::Relaxed);
                    });
                }
            });
            assert_eq!(total.load(Ordering::Relaxed), count * 20);
            assert!(!IN_TASK.get());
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
    fn chunks_cover_the_data() {
        let pool = pool(3);
        let mut data = vec![0usize; 103];
        pool.for_each_chunk(&mut data, 10, &|i, chunk| {
            assert_eq!(chunk.len(), if i == 10 { 3 } else { 10 });
            chunk.fill(i);
        });
        assert!(data.iter().enumerate().all(|(at, &i)| i == at / 10));
        pool.for_each_chunk(&mut data[..0], 10, &|_, _| panic!("no chunks"));
    }

    #[test]
    fn tiles_cover_the_data() {
        let pool = pool(3);
        for (size, tiles) in [((2, 4), 9), ((5, 3), 4), ((9, 99), 1), ((1, 10), 5)] {
            let mut data = vec![(0, 0, 0); 5 * 10];
            let seen = AtomicUsize::new(0);
            pool.for_each_tile(&mut data, 10, size, &|row, col, tile| {
                seen.fetch_add(1, Ordering::Relaxed);
                for i in 0..tile.rows() {
                    assert_eq!(tile.row(i).len(), tile.cols());
                    for (j, value) in tile.row(i).iter_mut().enumerate() {
                        *value = (row + i, col + j, value.2 + 1);
                    }
                }
            });
            assert_eq!(seen.into_inner(), tiles);
            for (at, &value) in data.iter().enumerate() {
                assert_eq!(value, (at / 10, at % 10, 1));
            }
        }
    }
}
