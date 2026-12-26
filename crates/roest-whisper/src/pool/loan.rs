//! Lends a borrowed loop to the workers, and gets it back from all of them.
//!
//! A loop lives on the stack of the thread that starts it, and borrows what it works on. Workers
//! reach it through one pointer, so that thread must not go on, by returning or by unwinding, while
//! a worker can still read it. When that is over is decided in this file alone. There are two ways to
//! lend:
//!
//! - An ordinary loop is open to any worker that comes in time. A worker joins by exchanging the
//!   word, which only succeeds while the loop is open, and counts itself in with the same step.
//!   [`Shared::shut`] closes the word to newcomers, and [`Shared::drain`] waits until the count is
//!   back to zero.
//! - A phase of a region needs every worker. The region itself lends nothing: it only makes the
//!   workers join and stay, each with its own part of every phase. A phase starts when `start`
//!   changes, and the lender waits after its own part until every worker has written its own line in
//!   `done`. A worker that is late for the region finds the first phase still waiting for it.
//!
//! In both, the lender writes the pointer before its signal, which the worker acquires before it
//! reads. The worker is done reading before it acknowledges, which the lender acquires. On the
//! worker's side the second half is in the types: the job can only be reached through [`Borrowed`],
//! and dropping that is what acknowledges. The first half is for the two places that make one. On the
//! lender's side both are in [`Lender::lend`].
//!
//! A [`Worker`] is one thread's right to one number and one line. It is used up by running it, so no
//! two threads can do the same part or acknowledge for each other.
//!
//! Only one job is lent at a time. The turn keeps other threads away, and [`Place`] makes loops that
//! this thread starts inside one run in place, without lending.

use super::lock;
use super::parking::Parking;
use std::any::Any;
use std::cell::Cell;
use std::mem;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// How long an idle worker keeps looking for work before it sleeps. Meant to cover what the
/// decoder does on one thread between two steps.
const SPIN: Duration = Duration::from_millis(2);

/// How long it, or a caller waiting for the last worker, does so without yielding its core.
const SPIN_HARD: Duration = Duration::from_micros(50);

/// How long threads keep looking for what they wait for outside a phase. What ends a wait, and
/// so what makes it safe, never depends on it. Zero means to sleep at once.
///
/// These waits bridge work on the same pool. Tune them together against worker wake latency and
/// idle CPU use before giving programs a say.
#[derive(Clone, Copy)]
pub(super) struct Waits {
    /// See [`SPIN_HARD`].
    pub(super) hard: Duration,
    /// See [`SPIN`].
    pub(super) idle: Duration,
}

impl Default for Waits {
    fn default() -> Self {
        Self {
            hard: SPIN_HARD,
            idle: SPIN,
        }
    }
}

/// Between two phases a thread never sleeps, so this counts and reads no clock.
const YIELD_AFTER_SPINS: usize = 4096;

pub(super) type Task<'a> = dyn Fn(usize) + Sync + 'a;

type Payload = Box<dyn Any + Send>;

// Targets without 64-bit atomics get half the bits for each part. The number comes round again
// after 65,536 loops there, which costs speed at most. It only tells a worker which loop it has
// already done, so a match makes it sit out one ordinary loop, and the others do that work. No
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
/// number of workers inside. Only workers join, and `Lender::add_worker` makes no more than fit.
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

    fn is_region(self) -> bool {
        self.0 & Self::REGION != 0
    }

    fn inside(self) -> Bits {
        self.0 & Self::INSIDE
    }

    fn next_open(self, region: bool) -> Self {
        let region = if region { Self::REGION } else { 0 };
        Self((self.number() + 1) << Self::HALF | Self::OPEN | region)
    }

    /// Whether a worker that last joined loop `last` should join.
    fn wants(self, last: Bits) -> bool {
        self.is_open() && (self.number() != last || self.is_region())
    }
}

// Usually a cache line of its own, so that a thread spinning on one signal is
// not disturbed by writes to another. The attribute takes only a literal.
#[repr(align(64))]
#[derive(Default)]
struct Signal(AtomicUsize);

const _: () = assert!(align_of::<Signal>() == 64 && size_of::<Signal>() == 64);

/// Phases alternate between 0 and 1. A lender never gets two phases ahead of a worker, whose line it
/// needs in between.
const STOP: usize = 2;
const FAILED: usize = 4;

/// What `line` holds once it is no longer `last`, whether or not that failed.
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

/// What a thread is in the middle of. There is one for all pools, since a thread that holds one
/// must not wait for another, whose holder could be waiting for the first.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    Outside,
    /// In a region of this pool, between phases. Compared by address only.
    Owner(*const Shared),
    /// In a task, or in the pool's own code around one. Loops run in place.
    Task,
}

thread_local! {
    static PLACE: Cell<Place> = const { Cell::new(Place::Outside) };
}

/// Whether this thread runs a task or owns a region, of any pool, or is about to or just done.
/// Others may then be waiting for it, so it must not run code that could wait for them in turn.
pub(crate) fn held() -> bool {
    PLACE.get() != Place::Outside
}

/// Puts this thread back in the place where it was. The pointer in `Place` keeps it on this thread.
struct Restore(Place);

fn enter(place: Place) -> Restore {
    Restore(PLACE.replace(place))
}

impl Drop for Restore {
    fn drop(&mut self) {
        PLACE.set(self.0);
    }
}

/// Ends the process unless it is forgotten. It stands where going on would leave a worker with a
/// job that is gone, or a region without one of its workers.
struct Abort;

impl Drop for Abort {
    fn drop(&mut self) {
        std::process::abort();
    }
}

/// How the threads divide the indices of a loop.
#[derive(Clone, Copy)]
enum Cut {
    /// Each takes the next one when it is free.
    Taken,
    /// Each has one range, by its number among this many threads.
    Even(usize),
}

struct Job<'a> {
    count: usize,
    cut: Cut,
    task: &'a Task<'a>,
}

impl Job<'_> {
    /// The part of thread `id`. This is all that divides indices between threads: `next` never gives
    /// a number below `count` twice, and the ranges of different threads do not overlap. A panic makes
    /// the others stop early if they take indices, but only by moving `next` to the end.
    fn work(&self, id: usize, next: &AtomicUsize) -> thread::Result<()> {
        let _task = enter(Place::Task);
        let result = catch_unwind(AssertUnwindSafe(|| match self.cut {
            Cut::Taken => loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                if index >= self.count {
                    break;
                }
                (self.task)(index);
            },
            Cut::Even(threads) => {
                let (size, extra) = (self.count / threads, self.count % threads);
                let first = id * size + id.min(extra);
                (first..first + size + usize::from(id < extra)).for_each(self.task);
            }
        }));
        if result.is_err() {
            next.store(self.count, Ordering::Relaxed);
        }
        result
    }
}

#[derive(Default)]
struct PanicSlot(Mutex<Option<Payload>>);

impl PanicSlot {
    fn record(&self, payload: Payload) {
        let mut first = lock(&self.0);
        if first.is_none() {
            *first = Some(payload);
        } else {
            // Dropping it could panic again before the worker acknowledges.
            mem::forget(payload);
        }
    }

    fn take(&self) -> Option<Payload> {
        lock(&self.0).take()
    }
}

struct Shared {
    word: AtomicWord,
    /// Points to the [`Job`] that is lent. It is stale at other times and must not be read then.
    job: AtomicPtr<()>,
    /// The next index of an ordinary loop to hand out.
    next: AtomicUsize,
    /// Changes when a phase starts or the region ends.
    start: Signal,
    /// The first worker panic, used only if the caller did not panic.
    panic: PanicSlot,
    /// For workers without work.
    idle: Parking,
    /// For the caller, until the workers inside have left.
    leaving: Parking,
    waits: Waits,
    shutdown: AtomicBool,
}

impl Shared {
    fn word(&self, order: Ordering) -> Word {
        Word(self.word.load(order))
    }

    /// Lets workers in. What they need must be written before.
    fn open(&self, region: bool) {
        let open = self.word(Ordering::Relaxed).next_open(region);
        self.word.store(open.0, Ordering::Release);
        self.idle.wake();
    }

    /// Joins the loop or region that is open now, if the word is as in `word`.
    fn join(&self, word: Word) -> Option<Member<'_>> {
        // The word can have changed since `open` by others that joined and left. Those are all
        // read-modify-writes, so this still acquires what was written before the loop was opened.
        self.word
            .compare_exchange(word.0, word.0 + 1, Ordering::Acquire, Ordering::Relaxed)
            .ok()?;
        Some(Member { shared: self, word })
    }

    /// Lets no more workers in. Joining changes the same word, so each worker is either counted in
    /// it by now or stays out. A store instead of this could lose the count.
    fn shut(&self) {
        self.word.fetch_and(!Word::OPEN, Ordering::Relaxed);
    }

    /// Waits until the workers inside have left. Also when none are, this has to acquire what those
    /// that were there have written.
    fn drain(&self) {
        let empty = || self.word(Ordering::Acquire).inside() == 0;
        let mut waiting_since = None;
        // Only this condition ends it. `Parking` just saves the processor time.
        while !empty() {
            if waiting_since.get_or_insert_with(Instant::now).elapsed() >= self.waits.hard {
                self.leaving.wait_until(empty);
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

/// A worker counted in the word. It leaves when this is dropped.
struct Member<'a> {
    shared: &'a Shared,
    word: Word,
}

impl Drop for Member<'_> {
    fn drop(&mut self) {
        let before = Word(self.shared.word.fetch_sub(1, Ordering::AcqRel));
        if !before.is_open() && before.inside() == 1 {
            self.shared.leaving.wake();
        }
    }
}

/// The line of a worker in a phase. It gets `value` when this is dropped.
struct Done<'a> {
    line: &'a Signal,
    value: usize,
}

impl Drop for Done<'_> {
    fn drop(&mut self) {
        self.line.0.store(self.value, Ordering::Release);
    }
}

/// The job that is lent, for a worker that has acquired the lender's signal and has not yet
/// acknowledged. The lender waits for that, which happens when `until` is dropped with this. Whatever
/// the lender should find has to be written before.
struct Borrowed<'a, A> {
    shared: &'a Shared,
    until: A,
}

impl<A> Borrowed<'_, A> {
    fn job(&self) -> &Job<'_> {
        let job = self.shared.job.load(Ordering::Relaxed).cast::<Job<'_>>();
        // SAFETY: only two places make a `Borrowed`: `Worker::take_part` after joining an ordinary
        // loop, and `Worker::phases` after seeing a new phase. Both have then acquired the signal that
        // `Lender::lend` gives once the pointer is stored. `lend` keeps the job and its task alive and
        // unchanged until it acquires the acknowledgement of this worker. That is its own line, which
        // no other thread writes, or its share of the count, which only its `Member` takes back. Both
        // happen when `self` is dropped, which is borrowed here.
        unsafe { &*job }
    }
}

/// The side of a thread that waits for loops of others.
pub(super) struct Worker {
    shared: Arc<Shared>,
    /// Its number in every region.
    id: usize,
    done: Arc<Signal>,
}

impl Worker {
    /// Works until the lender dismisses it. Regions wait for each of their workers, so none may end
    /// in any other way.
    ///
    /// This has to consume the worker. Two threads that ran it would do the same part of a phase, and
    /// one would acknowledge while the other still reads the job.
    pub(super) fn run(self) {
        let armed = Abort;
        let shared = &*self.shared;
        let mut last = 0;
        let mut idle_since = None;
        while !shared.shutdown.load(Ordering::Relaxed) {
            let word = shared.word(Ordering::Relaxed);
            if word.wants(last) {
                if let Some(member) = shared.join(word) {
                    self.take_part(member);
                    last = word.number();
                    idle_since = None;
                }
                continue;
            }
            for _ in 0..32 {
                std::hint::spin_loop();
            }
            let idle = idle_since.get_or_insert_with(Instant::now).elapsed();
            if idle >= shared.waits.idle {
                shared.idle.wait_until(|| {
                    shared.shutdown.load(Ordering::Relaxed)
                        || shared.word(Ordering::Relaxed).wants(last)
                });
                idle_since = None;
            } else if idle >= shared.waits.hard {
                thread::yield_now();
            }
        }
        mem::forget(armed);
    }

    fn take_part(&self, member: Member<'_>) {
        if member.word.is_region() {
            self.phases(&member);
            return;
        }
        let loan = Borrowed {
            shared: member.shared,
            until: member,
        };
        if let Err(payload) = loan.job().work(self.id, &self.shared.next) {
            self.shared.panic.record(payload);
        }
    }

    /// All phases of the region it is a member of.
    fn phases(&self, member: &Member<'_>) {
        let shared = member.shared;
        // Not read from `start`: the first phase can have begun already.
        let mut last = 0;
        loop {
            let sense = changed(&shared.start, last);
            if sense == STOP {
                return;
            }
            let mut loan = Borrowed {
                shared,
                until: Done {
                    line: &self.done,
                    value: sense,
                },
            };
            if let Err(payload) = loan.job().work(self.id, &shared.next) {
                shared.panic.record(payload);
                loan.until.value |= FAILED;
            }
            drop(loan);
            last = sense;
        }
    }
}

/// How a loop that starts here and now would run.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Spread {
    /// On this thread alone.
    InPlace,
    /// Open to all workers.
    Loop,
    /// As a phase of the region that this thread owns.
    Phase,
}

/// The side of the threads that start loops.
pub(super) struct Lender {
    shared: Arc<Shared>,
    /// One line for each worker.
    done: Vec<Arc<Signal>>,
    /// Held for the length of a loop or region: callers on different threads take turns.
    turn: Mutex<()>,
}

impl Lender {
    /// How many workers there can be.
    pub(super) const MOST: Bits = Word::INSIDE;

    pub(super) fn new(waits: Waits) -> Self {
        Self {
            shared: Arc::new(Shared {
                word: AtomicWord::new(0),
                job: AtomicPtr::default(),
                next: AtomicUsize::new(0),
                start: Signal::default(),
                panic: PanicSlot::default(),
                idle: Parking::default(),
                leaving: Parking::default(),
                waits,
                shutdown: AtomicBool::new(false),
            }),
            done: Vec::new(),
            turn: Mutex::new(()),
        }
    }

    /// Another worker, for a thread that must then [`Worker::run`] it.
    pub(super) fn add_worker(&mut self) -> Worker {
        // One more could carry the count in the word into the bits above.
        assert!(
            Bits::try_from(self.done.len()).is_ok_and(|count| count < Self::MOST),
            "too many workers"
        );
        let done = Arc::new(Signal::default());
        self.done.push(Arc::clone(&done));
        Worker {
            shared: Arc::clone(&self.shared),
            id: self.done.len() - 1,
            done,
        }
    }

    /// Lets the workers end.
    pub(super) fn dismiss(&self) {
        self.shared.shutdown.store(true, Ordering::Relaxed);
        self.shared.idle.wake();
    }

    /// The one place that decides, so that whoever plans a loop and whoever runs it agree, on every
    /// thread of a phase.
    fn spread(&self) -> Spread {
        match PLACE.get() {
            _ if self.done.is_empty() => Spread::InPlace,
            Place::Outside => Spread::Loop,
            Place::Owner(owned) if std::ptr::eq(owned, Arc::as_ptr(&self.shared)) => Spread::Phase,
            Place::Owner(_) | Place::Task => Spread::InPlace,
        }
    }

    pub(super) fn in_region(&self) -> bool {
        self.spread() == Spread::Phase
    }

    pub(super) fn threads(&self) -> usize {
        match self.spread() {
            Spread::InPlace => 1,
            Spread::Loop | Spread::Phase => self.done.len() + 1,
        }
    }

    /// Calls `task` with every number below `count`. Each number goes to one call at most, also when
    /// another call panics, and no call is running any more when this returns or unwinds.
    ///
    /// If it returns, all calls were made. It resumes the panic of a task, the caller's before any
    /// worker's.
    pub(super) fn run(&self, count: usize, task: &Task<'_>) {
        let spread = if count <= 1 {
            Spread::InPlace
        } else {
            self.spread()
        };
        let result = match spread {
            Spread::InPlace => {
                let _task = enter(Place::Task);
                (0..count).for_each(task);
                return;
            }
            Spread::Loop => self.open_loop(count, task),
            Spread::Phase => self.phase(count, task),
        };
        if let Err(payload) = result {
            resume_unwind(payload);
        }
    }

    fn open_loop(&self, count: usize, task: &Task<'_>) -> thread::Result<()> {
        // Each thread joins at most once, and takes at most one index too many to learn that none are
        // left. That must not wrap.
        assert!(count <= usize::MAX / 2, "too many tasks");
        let shared = &*self.shared;
        let _turn = lock(&self.turn);
        shared.next.store(0, Ordering::Relaxed);
        let job = Job {
            count,
            cut: Cut::Taken,
            task,
        };
        self.lend(
            &job,
            || shared.open(false),
            || {
                shared.shut();
                shared.drain();
                shared.panic.take()
            },
        )
    }

    /// Only [`Self::run`] calls this, on the thread that owns the region and outside any task.
    fn phase(&self, count: usize, task: &Task<'_>) -> thread::Result<()> {
        let shared = &*self.shared;
        let start = &shared.start.0;
        let last = start.load(Ordering::Relaxed);
        let job = Job {
            count,
            cut: Cut::Even(self.done.len() + 1),
            task,
        };
        self.lend(
            &job,
            || start.store(last ^ 1, Ordering::Release),
            || {
                // Wait for every line. The first failure must not end this early, as `any` would:
                // the other workers can still be reading the job.
                let mut failed = false;
                for line in &self.done {
                    failed |= changed(line, last) & FAILED != 0;
                }
                failed.then(|| shared.panic.take().expect("a failed worker"))
            },
        )
    }

    /// Lends `job` to the workers that `signal` lets at it, and does the caller's part. `drain`
    /// returns once each of them has acknowledged, with the panic of one if there was any. The
    /// caller's panic wins over any worker's.
    fn lend(
        &self,
        job: &Job<'_>,
        signal: impl FnOnce(),
        drain: impl FnOnce() -> Option<Payload>,
    ) -> thread::Result<()> {
        // For all of it and not only the caller's part. If something in here panicked, the program's
        // panic hook would run before `armed` ends the process, and could start a loop.
        let _task = enter(Place::Task);
        let shared = &*self.shared;
        let armed = Abort;
        shared
            .job
            .store(std::ptr::from_ref(job).cast_mut().cast(), Ordering::Relaxed);
        signal();
        let result = job.work(self.done.len(), &shared.next);
        let theirs = drain();
        mem::forget(armed);
        match (result, theirs) {
            (Ok(()), Some(payload)) => Err(payload),
            (result, payload) => {
                // A losing payload may itself panic on drop. Leak it, as for competing workers.
                mem::forget(payload);
                result
            }
        }
    }

    /// Runs `body` on this thread, with its loops of two tasks or more as phases on all workers. If
    /// there are none or this thread already holds a pool, it only runs `body`, whose loops then go as
    /// they would without this.
    pub(super) fn region<R>(&self, body: impl FnOnce() -> R) -> R {
        if self.spread() != Spread::Loop {
            return body();
        }
        let shared = &*self.shared;
        let turn = lock(&self.turn);
        let task = enter(Place::Task);
        // Nothing is lent here, but the next loop would overwrite the count of workers inside if this
        // one were left before they are out, and they would take its signals for this region's.
        let armed = Abort;
        shared.start.0.store(0, Ordering::Relaxed);
        for line in &self.done {
            line.0.store(0, Ordering::Relaxed);
        }
        shared.open(true);
        let result = {
            let _owner = enter(Place::Owner(Arc::as_ptr(&self.shared)));
            catch_unwind(AssertUnwindSafe(body))
        };
        // In this order a worker that sees the end also sees that it cannot join again. Those that
        // have not come yet stay out, and no phase has needed them.
        shared.shut();
        shared.start.0.store(STOP, Ordering::Release);
        shared.drain();
        mem::forget(armed);
        drop(task);
        drop(turn);
        result.unwrap_or_else(|panic| resume_unwind(panic))
    }

    /// How many workers sleep or are just about to.
    #[cfg(test)]
    pub(super) fn asleep(&self) -> usize {
        self.shared.idle.waiting()
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{barrier, wait_until};
    use super::*;

    /// Runs `test` with a team of its own, which it can look into.
    fn with_team(workers: usize, test: impl FnOnce(&Lender)) {
        let mut lender = Lender::new(Waits::default());
        let team = (0..workers).map(|_| lender.add_worker()).collect();
        run_team(&lender, team, || test(&lender));
    }

    fn run_team(lender: &Lender, team: Vec<Worker>, test: impl FnOnce()) {
        /// The scope waits for the workers, so they have to end also when the test panics.
        struct Dismiss<'a>(&'a Lender);
        impl Drop for Dismiss<'_> {
            fn drop(&mut self) {
                self.0.dismiss();
            }
        }
        thread::scope(|scope| {
            let _dismiss = Dismiss(lender);
            for worker in team {
                scope.spawn(move || worker.run());
            }
            test();
        });
    }

    fn payload(work: impl FnOnce()) -> Payload {
        catch_unwind(AssertUnwindSafe(work)).expect_err("a task panicked")
    }

    #[test]
    fn regions_still_need_workers_after_wrap() {
        let wrapped = Word(Bits::MAX).next_open(false);
        assert_eq!(wrapped.number(), 0);
        assert_eq!(wrapped.inside(), 0);
        assert!(!wrapped.wants(0));
        assert!(Word(Bits::MAX).next_open(true).wants(0));
    }

    #[test]
    fn a_worker_that_is_too_late_stays_out() {
        // No thread runs the worker, so it is late for everything.
        let mut lender = Lender::new(Waits::default());
        let worker = lender.add_worker();
        let shared = &*lender.shared;
        let seen = Mutex::new(None);
        let look = || *lock(&seen) = Some(shared.word(Ordering::Relaxed));
        let late = |region: bool| {
            let word = lock(&seen).take().expect("a word");
            assert!(word.is_open() && word.is_region() == region);
            assert!(shared.join(word).is_none());
            assert!(!held());
        };
        lender.region(look);
        late(true);
        lender.run(2, &|_| look());
        late(false);
        // It still takes part in the next region, which needs it.
        run_team(&lender, vec![worker], || {
            lender.region(|| {
                let barrier = barrier(2);
                lender.run(2, &|_| barrier());
            });
        });
    }

    #[test]
    fn a_worker_does_not_join_a_region_twice() {
        const ROUNDS: usize = 500;
        let mut lender = Lender::new(Waits::default());
        let worker = lender.add_worker();
        let shared = &*lender.shared;
        let still_open = thread::scope(|scope| {
            let team = scope.spawn(move || {
                let mut still_open = 0;
                // One round for each region, so that a second time in one would also hang below.
                for _ in 0..ROUNDS {
                    let member = loop {
                        let word = shared.word(Ordering::Relaxed);
                        if let Some(member) = word.wants(0).then(|| shared.join(word)).flatten() {
                            break member;
                        }
                        thread::yield_now();
                    };
                    let joined = member.word;
                    worker.take_part(member);
                    let word = shared.word(Ordering::Relaxed);
                    still_open += usize::from(word.is_open() && word.number() == joined.number());
                }
                still_open
            });
            for _ in 0..ROUNDS {
                lender.region(|| lender.run(2, &|_| {}));
            }
            team.join().expect("the worker")
        });
        assert_eq!(still_open, 0);
    }

    #[test]
    fn a_phase_waits_for_all_workers_after_the_first_failure() {
        with_team(2, |lender| {
            for phases in 0..3 {
                let left = AtomicBool::new(false);
                lender.region(|| {
                    for _ in 0..phases {
                        lender.run(3, &|_| {});
                    }
                    let payload = payload(|| {
                        lender.run(3, &|id| match id {
                            0 => std::panic::panic_any("first"),
                            1 => {
                                let line = &lender.done[0].0;
                                wait_until(|| line.load(Ordering::Acquire) & FAILED != 0);
                                // Usually long enough for the caller to go on, if it did. Nothing
                                // can be waited for instead, since it must not happen.
                                thread::sleep(Duration::from_millis(20));
                                left.store(true, Ordering::Relaxed);
                            }
                            _ => {}
                        });
                    });
                    assert!(left.load(Ordering::Relaxed));
                    assert_eq!(payload.downcast_ref::<&str>(), Some(&"first"));
                    // Nothing of it is left for the next phase, which borrows something else.
                    let hits = AtomicUsize::new(0);
                    lender.run(9, &|_| {
                        hits.fetch_add(1, Ordering::Relaxed);
                    });
                    assert_eq!(hits.into_inner(), 9);
                });
            }
        });
    }

    #[test]
    fn workers_keep_their_part_in_every_region() {
        with_team(4, |lender| {
            let ids: [Mutex<Option<thread::ThreadId>>; 5] = Default::default();
            for _ in 0..50 {
                lender.region(|| {
                    lender.run(5, &|part| {
                        let here = thread::current().id();
                        assert_eq!(*lock(&ids[part]).get_or_insert(here), here);
                    });
                });
            }
            let ids = ids.map(|id| lock(&id).expect("every part has a thread"));
            for (i, id) in ids.iter().enumerate() {
                assert!(!ids[..i].contains(id));
            }
        });
    }

    #[test]
    fn every_thread_of_a_loop_plans_alike() {
        with_team(2, |lender| {
            let plan = || (lender.threads(), lender.in_region(), held());
            let in_task = || {
                let barrier = barrier(3);
                lender.run(3, &|_| {
                    barrier();
                    assert_eq!(plan(), (1, false, true));
                });
            };
            assert_eq!(plan(), (3, false, false));
            in_task();
            lender.region(|| {
                assert_eq!(plan(), (3, true, true));
                in_task();
                drop(payload(|| lender.run(3, &|_| panic!("in a phase"))));
                assert_eq!(plan(), (3, true, true));
            });
            drop(payload(|| lender.region(|| panic!("in a region"))));
            drop(payload(|| lender.run(3, &|_| panic!("in a loop"))));
            assert_eq!(plan(), (3, false, false));
        });
    }

    #[test]
    fn a_caller_waits_for_a_worker_to_leave_and_keeps_its_own_wakeups() {
        with_team(1, |lender| {
            let caller = thread::current().id();
            let done = AtomicBool::new(false);
            let barrier = barrier(2);
            thread::current().unpark();
            lender.run(2, &|_| {
                barrier();
                if thread::current().id() != caller {
                    // Until the caller is done spinning and about to sleep.
                    wait_until(|| lender.shared.leaving.waiting() == 1);
                    done.store(true, Ordering::Relaxed);
                }
            });
            assert!(done.load(Ordering::Relaxed));
            // Returns at once if the wakeup from before the loop is still there. Without it this
            // usually takes the whole limit, which is far longer than a busy machine delays a thread.
            let limit = Duration::from_secs(10);
            let before = Instant::now();
            thread::park_timeout(limit);
            assert!(before.elapsed() < limit, "the pool took the wakeup");
        });
    }

    #[test]
    fn the_callers_panic_wins_even_when_the_worker_panics_first() {
        with_team(1, |lender| {
            let caller = thread::current().id();
            let barrier = barrier(2);
            let payload = payload(|| {
                lender.run(2, &|_| {
                    barrier();
                    if thread::current().id() != caller {
                        std::panic::panic_any("worker");
                    }
                    // The worker records its panic before leaving the loop.
                    wait_until(|| lender.shared.word(Ordering::Acquire).inside() == 0);
                    std::panic::panic_any("caller");
                });
            });
            assert_eq!(payload.downcast_ref::<&str>(), Some(&"caller"));
            assert!(lender.shared.panic.take().is_none());
        });
    }
}
