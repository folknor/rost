//! Lends a borrowed loop to other threads, and gets it back from all of them.
//!
//! A loop lives on the stack of the thread that starts it, and borrows what it works on. Others
//! reach it through one pointer, on a [`Board`], so that thread must not go on, by returning or by
//! unwinding, while one of them can still read it. When that is over is decided in this file alone.
//! There are two ways to lend:
//!
//! - An ordinary loop is open to any thread that comes in time. One joins by exchanging the word of the
//!   board, which only succeeds while the loop is open, and counts itself in with the same step.
//!   [`Board::shut`] closes the word to newcomers, and [`Board::drain`] waits until the count is
//!   back to zero.
//! - A phase of a region needs every worker. The region itself lends nothing: it only makes the
//!   workers join and stay, each with its own part of every phase. A phase starts when `start`
//!   changes, and the lender waits after its own part until every worker has written its own line in
//!   `done`. A worker that is late for the region finds the first phase still waiting for it.
//!
//! In both, the lender writes the pointer before its signal, which the other thread acquires before it
//! reads. That thread is done reading before it acknowledges, which the lender acquires. On its
//! side the second half is in the types: the job can only be reached through [`Borrowed`],
//! and dropping that is what acknowledges. The first half is for the places that make one. On the
//! lender's side both are in [`Lender::lend`].
//!
//! Whoever joins may read the word long before, and the board can have been used again in between. That
//! does no harm: the exchange only succeeds on a word that is open now, it acquires what the lender of
//! now has written, and the pointer is read after it. All changes to a word from its opening to the
//! next are read-modify-writes, so the lender acquires what each member did, also of those that left
//! before the word was closed.
//!
//! # Loops inside loops
//!
//! Regions and loops that start outside any other use the outer board, one at a time. The turn keeps
//! other threads away. What a task of such a loop starts runs in place, with one exception: the tasks
//! of [`Lender::run_bands`] are bands. Each thread has a board of its own, and the loops that a band
//! starts are ordinary loops on the board of the thread that runs the band. Threads that find no more
//! bands join those until no band is left, see [`Shared::help`]. So a pool can lend one loop
//! on every board at the same time.
//!
//! A board holds one loop at a time because its thread starts another only between the loops of its
//! band. [`Place`] says so: it is [`Place::Band`] there, and [`Place::Task`] from before a loop is
//! published until it is drained, on its lender as on whoever helps. Those who help never lend, so they
//! wait for nobody. For as long as they look for work the outer loop goes on: each worker stays a member
//! of it, and the caller is its lender.
//!
//! A [`Worker`] is one thread's right to one number and one line. It is used up by running it, so no
//! two threads can do the same part or acknowledge for each other.

use super::lock;
use super::parking::Parking;
use std::any::Any;
use std::cell::Cell;
use std::mem;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

/// How long an idle worker keeps looking for work before it sleeps. Meant to cover what the
/// decoder does on one thread between two steps. A 400 us gap already costs a wake under
/// load. A longer wait spends CPU on every burst, see "Waiting in the thread pool" in
/// reference/performance.md.
const SPIN: Duration = Duration::from_micros(250);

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

/// Keep the clock out of short phases and the search for another band to help.
const PARK_AFTER_SPINS: usize = 4096;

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
/// number of threads inside. Those are all but the lender at most, so as many as there are workers, and
/// `Lender::add_worker` makes no more than fit.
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

/// The owner publishes starts to everyone. Each worker signals only the owner.
/// In either direction the next change needs an answer first, so a waiter
/// cannot miss it, even when asleep. STOP lasts until the region drains.
#[repr(align(64))]
#[derive(Default)]
struct Phase {
    value: AtomicUsize,
    sleeping: Parking,
}

impl Phase {
    fn publish(&self, value: usize) {
        self.value.store(value, Ordering::Release);
        self.sleeping.wake();
    }

    fn changed(&self, last: usize) -> usize {
        let read = || self.value.load(Ordering::Acquire);
        for _ in 0..PARK_AFTER_SPINS {
            let value = read();
            if value & !FAILED != last {
                return value;
            }
            std::hint::spin_loop();
        }
        self.sleeping.wait_until(|| read() & !FAILED != last);
        read()
    }
}

/// What a thread is in the middle of. There is one for all pools, since a thread that holds one
/// must not wait for another, whose holder could be waiting for the first.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    Outside,
    /// In a region of this pool, between phases. Compared by address only.
    Owner(*const Shared),
    /// In a band of this pool, between the loops of that band, on the thread with this number.
    Band(*const Shared, usize),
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
    /// As `Taken`, and the tasks are bands: the loops that each starts are open to threads that find
    /// no more of them.
    Bands,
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
    ///
    /// Only for the lender of `board` and those who have borrowed this job from it.
    fn work(&self, id: usize, shared: &Shared, board: &Board) -> thread::Result<()> {
        let bands = matches!(self.cut, Cut::Bands);
        let _task = enter(if bands {
            Place::Band(shared, id)
        } else {
            Place::Task
        });
        let result = catch_unwind(AssertUnwindSafe(|| match self.cut {
            Cut::Taken | Cut::Bands => loop {
                let index = board.next.0.fetch_add(1, Ordering::Relaxed);
                if index >= self.count {
                    // Spares others coming for nothing. Bands stay open, since who comes now can
                    // still help inside them.
                    if !bands {
                        board.shut();
                    }
                    break;
                }
                (self.task)(index);
                if bands {
                    shared.finish_bands(1);
                }
            },
            Cut::Even(threads) => {
                let (size, extra) = (self.count / threads, self.count % threads);
                let first = id * size + id.min(extra);
                (first..first + size + usize::from(id < extra)).for_each(self.task);
            }
        }));
        if result.is_err() {
            let taken = board.next.0.swap(self.count, Ordering::Relaxed);
            if bands {
                // This one, and those that nobody has taken or will. Another thread that fails
                // finds `next` at the end already.
                let left = 1 + self.count.saturating_sub(taken);
                shared.finish_bands(left);
            }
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

/// Where a loop is lent to whoever comes in time.
#[repr(align(64))]
#[derive(Default)]
struct Board {
    word: AtomicWord,
    /// Points to the [`Job`] that is lent. It is stale at other times and must not be read then.
    job: AtomicPtr<()>,
    /// The first panic of another thread than the lender, used only if the lender did not panic.
    panic: PanicSlot,
    /// For the lender, until the others inside have left.
    leaving: Parking,
    /// The next index to hand out, on a line of its own.
    next: Signal,
}

impl Board {
    fn word(&self, order: Ordering) -> Word {
        Word(self.word.load(order))
    }

    /// Lets others in. What they need must be written before.
    fn open(&self, region: bool) {
        let open = self.word(Ordering::Relaxed).next_open(region);
        self.word.store(open.0, Ordering::Release);
    }

    /// Joins the loop or region that is open now, if the word is as in `word`.
    fn join(&self, word: Word) -> Option<Member<'_>> {
        if !word.is_open() {
            return None;
        }
        // The word can have changed since `open` by others that joined and left. Those are all
        // read-modify-writes, so this still acquires what was written before the loop was opened.
        self.word
            .compare_exchange(word.0, word.0 + 1, Ordering::Acquire, Ordering::Relaxed)
            .ok()?;
        Some(Member { board: self, word })
    }

    /// Lets no more in. Joining changes the same word, so each thread is either counted in it by now or
    /// stays out. A store instead of this could lose the count.
    ///
    /// Only for the lender and members: anyone else could shut a later loop.
    fn shut(&self) {
        self.word.fetch_and(!Word::OPEN, Ordering::Relaxed);
    }

    /// Waits until the others inside have left. Also when none are, this has to acquire what those
    /// that were there have written.
    fn drain(&self, waits: Waits) {
        let empty = || self.word(Ordering::Acquire).inside() == 0;
        let mut waiting_since = None;
        // Only this condition ends it. `Parking` just saves the processor time.
        while !empty() {
            if waiting_since.get_or_insert_with(Instant::now).elapsed() >= waits.hard {
                self.leaving.wait_until(empty);
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

struct Shared {
    /// For loops and regions that start outside any other.
    outer: Board,
    /// One for each thread, by its number, for the loops of its bands. The caller has the last one.
    boards: OnceLock<Box<[Board]>>,
    /// Bands of the current loop that have not ended. It only tells threads whether to go on looking for
    /// work, and orders nothing. What bands have written is acquired with the outer word, and what
    /// keeps a job alive is the word of its board.
    bands: Signal,
    helpers: Parking,
    /// Changes when a phase starts or the region ends.
    start: Phase,
    /// For workers without work.
    idle: Parking,
    waits: Waits,
    shutdown: AtomicBool,
}

impl Shared {
    fn boards(&self) -> &[Board] {
        self.boards.get().expect("all workers are there")
    }

    /// Includes bands skipped after a panic. The last one releases every helper.
    fn finish_bands(&self, count: usize) {
        if self.bands.0.fetch_sub(count, Ordering::Relaxed) == count {
            self.helpers.wake();
        }
    }

    /// Works on the loops that bands have open, until no band is left. For threads of a loop of bands
    /// that have found no more of them.
    ///
    /// A loop that closes before a sleeper sees it no longer needs help.
    /// Each new opening wakes sleepers, as does the end of the last band.
    fn help(&self, id: usize) {
        let _task = enter(Place::Task);
        let boards = self.boards();
        let mut at = id;
        let mut spins = 0;
        while self.bands.0.load(Ordering::Relaxed) != 0 {
            // On from the last one, so that several threads do not all choose the same.
            at = (at + 1) % boards.len();
            let board = &boards[at];
            let word = board.word(Ordering::Relaxed);
            if let Some(member) = board.join(word) {
                let loan = Borrowed::by(member);
                if let Err(payload) = loan.job().work(id, self, board) {
                    // For the band, whose thread takes it before it goes on.
                    board.panic.record(payload);
                }
                spins = 0;
                continue;
            }
            if spins == PARK_AFTER_SPINS {
                self.helpers.wait_until(|| {
                    self.bands.0.load(Ordering::Relaxed) == 0
                        || boards
                            .iter()
                            .any(|board| board.word(Ordering::Relaxed).is_open())
                });
                spins = 0;
            }
            spins += 1;
            std::hint::spin_loop();
        }
    }
}

/// A thread counted in the word of a board. It leaves when this is dropped.
struct Member<'a> {
    board: &'a Board,
    word: Word,
}

impl Drop for Member<'_> {
    fn drop(&mut self) {
        let before = Word(self.board.word.fetch_sub(1, Ordering::AcqRel));
        if !before.is_open() && before.inside() == 1 {
            self.board.leaving.wake();
        }
    }
}

/// The line of a worker in a phase. It gets `value` when this is dropped.
struct Done<'a> {
    line: &'a Phase,
    value: usize,
}

impl Drop for Done<'_> {
    fn drop(&mut self) {
        self.line.publish(self.value);
    }
}

/// The job that is lent, for a thread that has acquired the lender's signal and has not yet
/// acknowledged. The lender waits for that, which happens when `until` is dropped with this. Whatever
/// the lender should find has to be written before.
struct Borrowed<'a, A> {
    board: &'a Board,
    until: A,
}

impl<'a> Borrowed<'a, Member<'a>> {
    /// The ordinary loop that `member` has joined.
    fn by(member: Member<'a>) -> Self {
        Self {
            board: member.board,
            until: member,
        }
    }
}

impl<A> Borrowed<'_, A> {
    fn job(&self) -> &Job<'_> {
        let job = self.board.job.load(Ordering::Relaxed).cast::<Job<'_>>();
        // SAFETY: `Borrowed::by` makes one after joining an ordinary loop on this board, and
        // `Worker::phases` after seeing a new phase. Both have then acquired the signal that
        // `Lender::lend` gives once the pointer is stored. `lend` keeps the job and its task alive and
        // unchanged until it acquires the acknowledgement of this thread. That is its own line, which
        // no other thread writes, or its share of the count on this board, which only its `Member`
        // takes back. Both happen when `self` is dropped, which is borrowed here.
        unsafe { &*job }
    }
}

/// The side of a thread that waits for loops of others.
pub(super) struct Worker {
    shared: Arc<Shared>,
    /// Its number in every region.
    id: usize,
    done: Arc<Phase>,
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
            let word = shared.outer.word(Ordering::Relaxed);
            if word.wants(last) {
                if let Some(member) = shared.outer.join(word) {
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
                        || shared.outer.word(Ordering::Relaxed).wants(last)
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
        let shared = &*self.shared;
        let board = member.board;
        let loan = Borrowed::by(member);
        let job = loan.job();
        if let Err(payload) = job.work(self.id, shared, board) {
            board.panic.record(payload);
        }
        if matches!(job.cut, Cut::Bands) {
            shared.help(self.id);
        }
    }

    /// All phases of the region it is a member of.
    fn phases(&self, member: &Member<'_>) {
        let shared = &*self.shared;
        let board = member.board;
        // Not read from `start`: the first phase can have begun already.
        let mut last = 0;
        loop {
            let sense = shared.start.changed(last);
            if sense == STOP {
                return;
            }
            let mut loan = Borrowed {
                board,
                until: Done {
                    line: &self.done,
                    value: sense,
                },
            };
            if let Err(payload) = loan.job().work(self.id, shared, board) {
                board.panic.record(payload);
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
    /// Open to threads that find no more bands, on the board of this thread.
    Band(usize),
}

/// The side of the threads that start loops.
pub(super) struct Lender {
    shared: Arc<Shared>,
    /// One line for each worker.
    done: Vec<Arc<Phase>>,
    /// Held for the length of a loop or region: callers on different threads take turns.
    turn: Mutex<()>,
}

impl Lender {
    /// How many workers there can be.
    pub(super) const MOST: Bits = Word::INSIDE;

    pub(super) fn new(waits: Waits) -> Self {
        Self {
            shared: Arc::new(Shared {
                outer: Board::default(),
                boards: OnceLock::new(),
                bands: Signal::default(),
                helpers: Parking::default(),
                start: Phase::default(),
                idle: Parking::default(),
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
        let done = Arc::new(Phase::default());
        self.done.push(Arc::clone(&done));
        Worker {
            shared: Arc::clone(&self.shared),
            id: self.done.len() - 1,
            done,
        }
    }

    /// Makes the boards, once all workers have been added. Only bands need it.
    pub(super) fn complete(&self) {
        let boards = (0..=self.done.len()).map(|_| Board::default()).collect();
        assert!(self.shared.boards.set(boards).is_ok(), "completed twice");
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
            Place::Band(owned, id) if std::ptr::eq(owned, Arc::as_ptr(&self.shared)) => {
                Spread::Band(id)
            }
            Place::Owner(_) | Place::Band(..) | Place::Task => Spread::InPlace,
        }
    }

    pub(super) fn in_region(&self) -> bool {
        self.spread() == Spread::Phase
    }

    pub(super) fn threads(&self) -> usize {
        match self.spread() {
            Spread::InPlace | Spread::Band(_) => 1,
            Spread::Loop | Spread::Phase => self.done.len() + 1,
        }
    }

    /// Calls `task` with every number below `count`. Each number goes to one call at most, also when
    /// another call panics, and no call is running any more when this returns or unwinds.
    ///
    /// If it returns, all calls were made. It resumes the panic of a task, the caller's before any
    /// other thread's.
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
            Spread::Loop => self.open_loop(count, Cut::Taken, task),
            Spread::Band(id) => self.share(id, count, task),
            Spread::Phase => self.phase(count, task),
        };
        if let Err(payload) = result {
            resume_unwind(payload);
        }
    }

    /// As [`Self::run`], for tasks that start loops themselves, one after another. Those are open to
    /// threads that find no more tasks, so there can be fewer tasks than threads, and a slow thread
    /// does not keep the others waiting for all of its task.
    ///
    /// The panic of a thread that helps goes to the task it helped, and from there it is that task's.
    pub(super) fn run_bands(&self, count: usize, task: &Task<'_>) {
        if count == 0 || self.spread() != Spread::Loop {
            return self.run(count, task);
        }
        // Also one task alone is lent, for the others to help with.
        if let Err(payload) = self.open_loop(count, Cut::Bands, task) {
            resume_unwind(payload);
        }
    }

    fn open_loop(&self, count: usize, cut: Cut, task: &Task<'_>) -> thread::Result<()> {
        // Each thread joins at most once, and takes at most one index too many to learn that none are
        // left. That must not wrap.
        assert!(count <= usize::MAX / 2, "too many tasks");
        let shared = &*self.shared;
        let board = &shared.outer;
        let id = self.done.len();
        let _turn = lock(&self.turn);
        let bands = matches!(cut, Cut::Bands);
        if bands {
            shared.bands.0.store(count, Ordering::Relaxed);
        }
        self.lend(
            board,
            id,
            &Job { count, cut, task },
            || {
                board.open(false);
                shared.idle.wake();
            },
            || {
                if bands {
                    shared.help(id);
                }
                board.shut();
                board.drain(shared.waits);
                board.panic.take()
            },
        )
    }

    /// Only [`Self::run`] calls this, on the thread with number `id`, which runs a band and is between
    /// the loops of that.
    fn share(&self, id: usize, count: usize, task: &Task<'_>) -> thread::Result<()> {
        assert!(count <= usize::MAX / 2, "too many tasks");
        let shared = &*self.shared;
        let board = &shared.boards()[id];
        let cut = Cut::Taken;
        self.lend(
            board,
            id,
            &Job { count, cut, task },
            || {
                board.open(false);
                shared.helpers.wake();
            },
            || {
                board.shut();
                board.drain(shared.waits);
                board.panic.take()
            },
        )
    }

    /// Only [`Self::run`] calls this, on the thread that owns the region and outside any task.
    fn phase(&self, count: usize, task: &Task<'_>) -> thread::Result<()> {
        let shared = &*self.shared;
        let last = shared.start.value.load(Ordering::Relaxed);
        // Fix the readers before lending. Inside the drain closure threads() is one, since
        // lend has entered Place::Task. Using it there could release a job still being read.
        // Even an empty range reads the job. A smaller team would have to exclude workers
        // before they borrow it. Six instead of twelve slowed short steps on a 5900X.
        let readers = self.done.as_slice();
        let job = Job {
            count,
            cut: Cut::Even(readers.len() + 1),
            task,
        };
        self.lend(
            &shared.outer,
            readers.len(),
            &job,
            || shared.start.publish(last ^ 1),
            || {
                // Wait for every line. The first failure must not end this early, as `any` would:
                // the other workers can still be reading the job.
                let mut failed = false;
                for line in readers {
                    failed |= line.changed(last) & FAILED != 0;
                }
                failed.then(|| shared.outer.panic.take().expect("a failed worker"))
            },
        )
    }

    /// Lends `job` on `board` to the threads that `signal` lets at it, and does the part of this one,
    /// whose number is `id`. `drain` returns once each of them has acknowledged, with the panic of one
    /// if there was any. The panic of this thread wins over any other.
    ///
    /// Nothing may be lent on `board`, which is so for whoever has the turn, and for a thread between
    /// the loops of its band.
    fn lend(
        &self,
        board: &Board,
        id: usize,
        job: &Job<'_>,
        signal: impl FnOnce(),
        drain: impl FnOnce() -> Option<Payload>,
    ) -> thread::Result<()> {
        // For all of it and not only the caller's part. If something in here panicked, the program's
        // panic hook would run before `armed` ends the process, and could start a loop.
        let _task = enter(Place::Task);
        let shared = &*self.shared;
        let armed = Abort;
        board.next.0.store(0, Ordering::Relaxed);
        board
            .job
            .store(std::ptr::from_ref(job).cast_mut().cast(), Ordering::Relaxed);
        signal();
        let result = job.work(id, shared, board);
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
        shared.start.value.store(0, Ordering::Relaxed);
        for line in &self.done {
            line.value.store(0, Ordering::Relaxed);
        }
        shared.outer.open(true);
        shared.idle.wake();
        let result = {
            let _owner = enter(Place::Owner(Arc::as_ptr(&self.shared)));
            catch_unwind(AssertUnwindSafe(body))
        };
        // In this order a worker that sees the end also sees that it cannot join again. Those that
        // have not come yet stay out, and no phase has needed them.
        shared.outer.shut();
        shared.start.publish(STOP);
        shared.outer.drain(shared.waits);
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
        lender.complete();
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
        // Joining does not depend on the number.
        let board = Board::default();
        let last = Bits::MAX << Word::HALF;
        board.word.store(last, Ordering::Relaxed);
        board.open(false);
        let word = board.word(Ordering::Relaxed);
        assert_eq!(word.number(), 0);
        assert!(board.join(Word(last)).is_none());
        let member = board.join(word).expect("open");
        assert_eq!(board.word(Ordering::Relaxed).inside(), 1);
        drop(member);
        assert_eq!(board.word(Ordering::Relaxed).inside(), 0);
    }

    #[test]
    fn a_worker_that_is_too_late_stays_out() {
        // No thread runs the worker, so it is late for everything.
        let mut lender = Lender::new(Waits::default());
        let worker = lender.add_worker();
        let shared = &*lender.shared;
        let seen = Mutex::new(None);
        let look = || *lock(&seen) = Some(shared.outer.word(Ordering::Relaxed));
        let late = |region: bool| {
            let word = lock(&seen).take().expect("a word");
            assert!(word.is_open() && word.is_region() == region);
            assert!(shared.outer.join(word).is_none());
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
                        let word = shared.outer.word(Ordering::Relaxed);
                        if let Some(member) =
                            word.wants(0).then(|| shared.outer.join(word)).flatten()
                        {
                            break member;
                        }
                        thread::yield_now();
                    };
                    let joined = member.word;
                    worker.take_part(member);
                    let word = shared.outer.word(Ordering::Relaxed);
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
                                let line = &lender.done[0].value;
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
    fn sleeping_through_a_phase_and_region_end() {
        with_team(2, |lender| {
            let parked = || wait_until(|| lender.shared.start.sleeping.waiting() == 2);
            lender.region(|| {
                parked();
                // The owner must be able to sleep even on a failed worker's line.
                let failure = payload(|| {
                    lender.run(3, &|id| {
                        if id == 0 {
                            wait_until(|| lender.done[0].sleeping.waiting() == 1);
                            std::panic::panic_any("late");
                        }
                    });
                });
                assert_eq!(failure.downcast_ref::<&str>(), Some(&"late"));
                parked();
                lender.run(3, &|_| {});
                parked();
            });
            assert_idle(lender);
        });
    }

    #[test]
    fn sleeping_helpers_wake_for_a_loop_and_for_a_failed_band() {
        with_team(2, |lender| {
            let parked = || wait_until(|| lender.shared.helpers.waiting() == 2);
            let failure = payload(|| {
                lender.run_bands(1, &|_| {
                    parked();
                    let all = barrier(3);
                    lender.run(3, &|_| all());
                    parked();
                    std::panic::panic_any("last band");
                });
            });
            assert_eq!(failure.downcast_ref::<&str>(), Some(&"last band"));
            assert_idle(lender);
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
                    wait_until(|| lender.shared.outer.leaving.waiting() == 1);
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
                    wait_until(|| lender.shared.outer.word(Ordering::Acquire).inside() == 0);
                    std::panic::panic_any("caller");
                });
            });
            assert_eq!(payload.downcast_ref::<&str>(), Some(&"caller"));
            assert!(lender.shared.outer.panic.take().is_none());
        });
    }

    /// That nothing is left on any board, and that the next loops of every kind work.
    fn assert_idle(lender: &Lender) {
        let shared = &*lender.shared;
        assert!(!held());
        assert_eq!(shared.bands.0.load(Ordering::Relaxed), 0);
        for board in shared.boards().iter().chain([&shared.outer]) {
            let word = board.word(Ordering::Acquire);
            assert!(!word.is_open() && word.inside() == 0);
            assert!(board.panic.take().is_none());
        }
        let threads = lender.threads();
        let all = barrier(threads);
        lender.run_bands(1, &|_| lender.run(threads, &|_| all()));
        let all = barrier(threads);
        lender.run(threads, &|_| all());
        let all = barrier(threads);
        lender.region(|| lender.run(threads, &|_| all()));
    }

    #[test]
    fn all_threads_help_with_the_loops_of_one_band() {
        with_team(3, |lender| {
            for _ in 0..50 {
                let calls = AtomicUsize::new(0);
                lender.run_bands(1, &|band| {
                    assert_eq!(band, 0);
                    for round in 1..4 {
                        // Only four different threads get past this.
                        let all = barrier(4);
                        lender.run(4, &|_| {
                            all();
                            calls.fetch_add(1, Ordering::Relaxed);
                        });
                        assert_eq!(calls.load(Ordering::Relaxed), 4 * round);
                    }
                });
                assert_eq!(calls.into_inner(), 12);
            }
            assert_idle(lender);
        });
    }

    #[test]
    fn the_caller_helps_with_the_band_of_a_worker() {
        with_team(3, |lender| {
            let caller = thread::current().id();
            // Every thread has a band. The caller ends its own, and so do all but one of the workers.
            let everyone = barrier(4);
            let chosen = AtomicBool::new(false);
            let helped = AtomicBool::new(false);
            lender.run_bands(4, &|_| {
                everyone();
                if thread::current().id() == caller || chosen.swap(true, Ordering::Relaxed) {
                    return;
                }
                let all = barrier(4);
                lender.run(4, &|_| {
                    all();
                    if thread::current().id() == caller {
                        helped.store(true, Ordering::Relaxed);
                    }
                });
            });
            assert!(helped.into_inner());
            assert_idle(lender);
        });
    }

    #[test]
    fn two_bands_lend_at_the_same_time() {
        with_team(2, |lender| {
            let both = barrier(2);
            // Passed by both bands and the third thread, each in the first task it gets. So both loops are
            // open then, whichever of them that thread has come to.
            let all = barrier(3);
            let seen = Mutex::new(Vec::new());
            let sums = [AtomicUsize::new(0), AtomicUsize::new(0)];
            lender.run_bands(2, &|band| {
                both();
                lender.run(20, &|i| {
                    let here = thread::current().id();
                    let first = {
                        let mut seen = lock(&seen);
                        let first = !seen.contains(&here);
                        seen.push(here);
                        first
                    };
                    if first {
                        all();
                    }
                    sums[band].fetch_add(i + 1, Ordering::Relaxed);
                });
                assert_eq!(sums[band].load(Ordering::Relaxed), 210);
            });
            assert_idle(lender);
        });
    }

    #[test]
    fn a_worker_that_comes_after_another_found_no_band_still_helps() {
        let mut lender = Lender::new(Waits::default());
        let [early, late] = [(); 2].map(|()| lender.add_worker());
        lender.complete();
        let next = &lender.shared.outer.next.0;
        thread::scope(|scope| {
            let late = Mutex::new(Some(late));
            let (scope, late) = (scope, &late);
            // This thread has the band if nobody else runs yet.
            let start = |worker: Worker| {
                scope.spawn(move || worker.run());
            };
            let early = Mutex::new(Some(early));
            let result = catch_unwind(AssertUnwindSafe(|| {
                lender.run_bands(1, &|_| {
                    assert_eq!(next.load(Ordering::Relaxed), 1);
                    start(lock(&early).take().expect("once"));
                    wait_until(|| next.load(Ordering::Relaxed) == 2);
                    start(lock(late).take().expect("once"));
                    let all = barrier(3);
                    lender.run(3, &|_| all());
                });
            }));
            lender.dismiss();
            result.unwrap_or_else(|panic| resume_unwind(panic));
        });
    }

    #[test]
    fn who_is_too_late_for_a_loop_of_a_band_stays_out() {
        // No thread runs the worker, so the caller has every band, and its board is the last one.
        let mut lender = Lender::new(Waits::default());
        drop(lender.add_worker());
        lender.complete();
        let board = &lender.shared.boards()[1];
        lender.run_bands(1, &|_| {
            let mut old = None;
            for _ in 0..3 {
                let seen = Mutex::new(None);
                lender.run(2, &|i| {
                    let word = board.word(Ordering::Relaxed);
                    assert!(word.is_open());
                    *lock(&seen) = Some(word);
                    // Nor does a word from before open this one, though the loop is open.
                    assert!(old.is_none_or(|old| board.join(old).is_none()));
                    if i == 0 {
                        // Someone who comes in time has to be waited for.
                        let member = board.join(word).expect("in time");
                        assert_eq!(board.word(Ordering::Relaxed).inside(), 1);
                        drop(member);
                    }
                });
                let word = lock(&seen).take().expect("a word");
                assert!(board.join(word).is_none());
                old = Some(word);
            }
        });
        assert_eq!(board.word(Ordering::Relaxed).inside(), 0);
    }

    #[test]
    fn a_band_waits_until_who_helps_has_left() {
        let zero = Duration::ZERO;
        let asleep = Waits {
            hard: zero,
            idle: zero,
        };
        for waits in [Waits::default(), asleep] {
            let mut lender = Lender::new(waits);
            let worker = lender.add_worker();
            lender.complete();
            let boards = lender.shared.boards();
            run_team(&lender, vec![worker], || {
                for _ in 0..20 {
                    lender.run_bands(1, &|_| {
                        let owner = thread::current().id();
                        let both = barrier(2);
                        let left = AtomicBool::new(false);
                        lender.run(2, &|_| {
                            both();
                            if thread::current().id() != owner {
                                // Until the band's thread has done its part and is about to sleep.
                                let waiting = |board: &Board| board.leaving.waiting() == 1;
                                wait_until(|| boards.iter().any(waiting));
                                left.store(true, Ordering::Relaxed);
                            }
                        });
                        assert!(left.load(Ordering::Relaxed));
                    });
                }
                assert_idle(&lender);
            });
        }
    }

    #[test]
    fn a_panic_of_who_helps_ends_the_band_it_helped() {
        with_team(2, |lender| {
            for _ in 0..50 {
                let went_on = AtomicBool::new(false);
                let payload = payload(|| {
                    lender.run_bands(1, &|_| {
                        let owner = thread::current().id();
                        let all = barrier(3);
                        lender.run(3, &|_| {
                            all();
                            if thread::current().id() != owner {
                                std::panic::panic_any("helper");
                            }
                        });
                        went_on.store(true, Ordering::Relaxed);
                    });
                });
                assert_eq!(payload.downcast_ref::<&str>(), Some(&"helper"));
                assert!(!went_on.into_inner());
                assert_idle(lender);
            }
        });
    }

    #[test]
    fn the_panic_of_a_band_wins_over_those_that_help_it() {
        with_team(2, |lender| {
            let payload = payload(|| {
                lender.run_bands(1, &|_| {
                    let owner = thread::current().id();
                    let all = barrier(3);
                    lender.run(3, &|_| {
                        all();
                        let band = thread::current().id() == owner;
                        std::panic::panic_any(if band { "band" } else { "helper" });
                    });
                });
            });
            assert_eq!(payload.downcast_ref::<&str>(), Some(&"band"));
            assert_idle(lender);
        });
    }

    /// At every point of a band, with bands left that nobody will start, and with one or all failing.
    #[test]
    fn failing_bands_leave_nobody_waiting() {
        with_team(3, |lender| {
            for point in 0..3 {
                for all in [false, true] {
                    for bands in [1, 4, 40] {
                        let started = AtomicUsize::new(0);
                        // So that all threads have a band before the first one fails.
                        let everyone = barrier(4);
                        let payload = payload(|| {
                            lender.run_bands(bands, &|band| {
                                started.fetch_add(1, Ordering::Relaxed);
                                if bands >= 4 && band < 4 {
                                    everyone();
                                }
                                for step in 0..3 {
                                    if step == point && (all || band == 0) {
                                        std::panic::panic_any("band");
                                    }
                                    lender.run(5, &|_| {});
                                }
                            });
                        });
                        assert_eq!(payload.downcast_ref::<&str>(), Some(&"band"));
                        let started = started.into_inner();
                        assert!(started <= bands && (!all || started == bands.min(4)));
                        assert_idle(lender);
                    }
                }
            }
        });
    }

    #[test]
    fn a_band_fails_while_another_has_help() {
        with_team(3, |lender| {
            for _ in 0..50 {
                let left = &lender.shared.bands.0;
                let bands = barrier(3);
                let done = AtomicBool::new(false);
                let payload = payload(|| {
                    lender.run_bands(30, &|band| match band {
                        // It gets help only once nobody finds bands any more, which this sees to.
                        0 => {
                            bands();
                            std::panic::panic_any("early");
                        }
                        1 => {
                            bands();
                            wait_until(|| {
                                lender
                                    .shared
                                    .boards()
                                    .iter()
                                    .any(|board| board.word(Ordering::Relaxed).inside() > 0)
                            });
                            std::panic::panic_any("during");
                        }
                        2 => {
                            bands();
                            let both = barrier(2);
                            lender.run(2, &|_| {
                                both();
                                // The others have failed, and what this loop borrows is still here.
                                wait_until(|| left.load(Ordering::Relaxed) == 1);
                            });
                            done.store(true, Ordering::Relaxed);
                        }
                        _ => {}
                    });
                });
                let text = payload.downcast_ref::<&str>().expect("a text");
                assert!(["early", "during"].contains(text));
                assert!(done.into_inner());
                assert_idle(lender);
            }
        });
    }

    #[test]
    fn a_band_can_go_on_after_a_loop_of_its_own_failed() {
        with_team(3, |lender| {
            lender.run_bands(1, &|_| {
                for _ in 0..20 {
                    let all = barrier(4);
                    let failed = payload(|| {
                        lender.run(8, &|i| {
                            if i < 4 {
                                all();
                            }
                            assert!(i != 2, "in a loop");
                        });
                    });
                    assert_eq!(failed.downcast_ref::<&str>(), Some(&"in a loop"));
                    // It is lent again, and not run in place.
                    let all = barrier(4);
                    lender.run(4, &|_| all());
                }
            });
            assert_idle(lender);
        });
    }

    #[test]
    fn only_the_loops_right_inside_a_band_are_lent() {
        with_team(2, |lender| {
            let plan = || (lender.threads(), lender.in_region(), held());
            let in_place = |lender: &Lender| {
                let here = thread::current().id();
                lender.run(8, &|_| assert_eq!(thread::current().id(), here));
            };
            with_team(1, |other| {
                lender.run_bands(1, &|_| {
                    // Nothing can count on help, so this is what a plan has to assume.
                    assert_eq!(plan(), (1, false, true));
                    in_place(other);
                    other.run_bands(2, &|_| in_place(other));
                    lender.region(|| assert_eq!(plan(), (1, false, true)));
                    let all = barrier(3);
                    lender.run(3, &|_| {
                        all();
                        assert_eq!(plan(), (1, false, true));
                        // Neither the band's thread nor one that helps it lends from in here.
                        in_place(lender);
                        lender.run_bands(2, &|_| in_place(lender));
                    });
                });
                // Bands in a region or in a task are ordinary tasks there.
                lender.region(|| {
                    lender.run_bands(4, &|_| in_place(lender));
                    lender.run(3, &|_| lender.run_bands(4, &|_| in_place(lender)));
                });
                assert_idle(lender);
                assert_idle(other);
            });
        });
    }
}
