//! Who computes next when several runs share an engine.
//!
//! A run computes in stretches, each from one question to its caller to the next, and only one run
//! computes at a time. At every question it gives up its place, asks with nothing held, and waits for
//! the next stretch. So the thread that waits keeps everything a run has done on its stack, and no
//! part of the engine has to know how to stop halfway and go on.
//!
//! - Urgent runs go first, then the run that has waited longest.
//! - Urgent work can be ahead of what normal runs got by [`ALLOWANCE`] and no more. After that both
//!   get half, so urgent runs that never end cannot keep a normal one from ending. What counts is how
//!   long each had the engine while a normal run waited, and it is kept for the engine, since a
//!   caller can give up one run and start another.
//! - Between two stretches of an urgent run normal ones wait up to [`GRACE`] for its caller to answer.
//!   If that takes longer they go on. The answer can depend on one of them, and nobody waits for
//!   ever for a caller.
//! - Whoever waits still asks its caller every [`POLL`], and keeps its place meanwhile.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::cancel::{Cancel, Priority, Run};
use crate::error::Result;

const ALLOWANCE: Duration = Duration::from_secs(1);
const GRACE: Duration = Duration::from_millis(1);
const POLL: Duration = Duration::from_millis(10);

#[derive(Default)]
pub(super) struct Turns {
    table: Mutex<Table>,
    /// Someone may compute now who could not before.
    changed: Condvar,
}

#[derive(Default)]
struct Table {
    runs: Vec<Entry>,
    /// For runs and for places in the queue, never used twice.
    next_number: u64,
    /// The run that computes.
    working: Option<u64>,
    /// How far urgent work is ahead, up to `counted`. Beyond the allowance if a stretch went past
    /// it, which normal runs then get back.
    ahead: Duration,
    counted: Option<Instant>,
    /// Until when normal runs hold back for the urgent one that computed last.
    grace: Option<Instant>,
}

struct Entry {
    run: u64,
    priority: Priority,
    /// Since when it waits, by number. None while it computes, and while it asks its caller after that.
    place: Option<u64>,
    /// It asks its caller while it waits. It keeps its place, but others go before it: the answer
    /// can depend on them.
    away: bool,
}

impl Table {
    fn number(&mut self) -> u64 {
        self.next_number += 1;
        self.next_number
    }

    fn entry(&mut self, run: u64) -> &mut Entry {
        let entry = self.runs.iter_mut().find(|entry| entry.run == run);
        entry.expect("registered until it is dropped")
    }

    fn someone_waits(&self) -> bool {
        self.runs.iter().any(|entry| entry.place.is_some())
    }

    /// Before anything changes that `ahead` depends on.
    fn count(&mut self, now: Instant) {
        let before = self.counted.replace(now);
        let Some(working) = self.working else { return };
        let took = before.map_or(Duration::ZERO, |before| {
            now.saturating_duration_since(before)
        });
        if self.entry(working).priority == Priority::Normal {
            self.ahead = self.ahead.saturating_sub(took);
        } else if self
            .runs
            .iter()
            .any(|entry| entry.priority == Priority::Normal && entry.place.is_some() && !entry.away)
        {
            self.ahead += took;
        }
    }

    /// Whose stretch is next, if one can begin now.
    fn next(&self, now: Instant) -> Option<u64> {
        if self.working.is_some() {
            return None;
        }
        let first = |priority| {
            self.runs
                .iter()
                .filter(|entry| entry.priority == priority && !entry.away)
                .filter_map(|entry| Some((entry.place?, entry.run)))
                .min()
                .map(|(_, run)| run)
        };
        let normal = first(Priority::Normal);
        if self.ahead >= ALLOWANCE && normal.is_some() {
            return normal;
        }
        first(Priority::Urgent)
            .or_else(|| normal.filter(|_| self.grace.is_none_or(|end| end <= now)))
    }

    fn begin(&mut self, run: u64, now: Instant) {
        self.count(now);
        self.entry(run).place = None;
        self.working = Some(run);
        self.grace = None;
    }

    /// Ends the stretch of `run`, if it has one.
    fn stop(&mut self, run: u64, now: Instant) {
        self.count(now);
        if self.working == Some(run) {
            self.working = None;
        }
    }
}

/// A run that is registered, and computes but while it asks or waits in [`Self::pass`].
pub(super) struct Turn<'a> {
    turns: &'a Turns,
    cancel: Cancel<'a>,
    run: u64,
}

impl Turns {
    fn lock(&self) -> MutexGuard<'_, Table> {
        self.table.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// How many there are, whatever they do.
    #[cfg(test)]
    pub fn runs(&self) -> usize {
        self.lock().runs.len()
    }

    /// Waits for the first stretch. An error if the caller wants to stop meanwhile.
    pub fn enter<'a>(&'a self, Run { cancel, priority }: Run<'a>) -> Result<Turn<'a>> {
        let mut table = self.lock();
        // Work before this did not keep it waiting.
        table.count(Instant::now());
        let run = table.number();
        let place = Some(table.number());
        table.runs.push(Entry {
            run,
            priority,
            place,
            away: false,
        });
        let turn = Turn {
            turns: self,
            cancel,
            run,
        };
        turn.wait(table)?;
        Ok(turn)
    }
}

impl Turn<'_> {
    /// Between two stretches: ask the caller, and let others go first.
    pub fn pass(&self) -> Result<()> {
        let mut table = self.turns.lock();
        if table.runs.len() == 1 && !self.cancel.asks() {
            return Ok(());
        }
        let now = Instant::now();
        table.stop(self.run, now);
        if table.entry(self.run).priority == Priority::Urgent {
            table.grace = Some(now + GRACE);
        }
        self.tell(&table);
        drop(table);
        self.cancel.check()?;
        let mut table = self.turns.lock();
        table.count(Instant::now());
        let place = table.number();
        table.entry(self.run).place = Some(place);
        self.wait(table)
    }

    /// Everyone looks for itself, since not all of those who wait can go.
    fn tell(&self, table: &Table) {
        if table.someone_waits() {
            self.turns.changed.notify_all();
        }
    }

    fn wait<'t>(&'t self, mut table: MutexGuard<'t, Table>) -> Result<()> {
        // Fixed, or news from others would put it off again and again.
        let mut ask_at = self.cancel.asks().then(|| Instant::now() + POLL);
        loop {
            let now = Instant::now();
            if table.next(now) == Some(self.run) {
                table.begin(self.run, now);
                return Ok(());
            }
            if ask_at.is_some_and(|at| at <= now) {
                // Time that it could not have used is not owed to it.
                table.count(now);
                table.entry(self.run).away = true;
                drop(table);
                self.cancel.check()?;
                table = self.turns.lock();
                table.count(Instant::now());
                table.entry(self.run).away = false;
                ask_at = Some(Instant::now() + POLL);
                continue;
            }
            // The end of the grace is announced by nobody.
            let grace = table.grace.filter(|&end| end > now);
            table = match ask_at.into_iter().chain(grace).min() {
                Some(until) => {
                    let limit = until.saturating_duration_since(now);
                    let woken = self.turns.changed.wait_timeout(table, limit);
                    woken.unwrap_or_else(PoisonError::into_inner).0
                }
                None => {
                    let woken = self.turns.changed.wait(table);
                    woken.unwrap_or_else(PoisonError::into_inner)
                }
            };
        }
    }
}

impl Drop for Turn<'_> {
    /// Also when a caller's question or the work itself panics.
    fn drop(&mut self) {
        let mut table = self.turns.lock();
        table.stop(self.run, Instant::now());
        table.runs.retain(|entry| entry.run != self.run);
        self.tell(&table);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    const MS: Duration = Duration::from_millis(1);

    /// A table with these runs waiting in this order, numbered from 1.
    fn waiting(priorities: &[Priority], now: Instant) -> Table {
        let mut table = Table::default();
        table.count(now);
        for (i, &priority) in (1..).zip(priorities) {
            table.runs.push(Entry {
                run: i,
                priority,
                place: Some(i),
                away: false,
            });
        }
        table.next_number = 100;
        table
    }

    /// One stretch of `run`, which then waits again.
    fn work(table: &mut Table, run: u64, now: &mut Instant, took: Duration) {
        assert_eq!(table.next(*now), Some(run));
        table.begin(run, *now);
        assert_eq!(table.next(*now), None);
        *now += took;
        table.stop(run, *now);
        let place = table.number();
        table.entry(run).place = Some(place);
    }

    use Priority::{Normal, Urgent};

    #[test]
    fn urgent_runs_go_first_and_equals_take_turns() {
        let mut now = Instant::now();
        let mut table = waiting(&[Normal, Normal, Urgent, Urgent], now);
        for run in [3, 4, 3, 4] {
            work(&mut table, run, &mut now, MS);
        }
        table.runs.retain(|entry| entry.priority == Normal);
        for run in [1, 2, 1, 2] {
            work(&mut table, run, &mut now, MS);
        }
    }

    #[test]
    fn urgent_work_without_end_leaves_half_to_the_others() {
        let mut now = Instant::now();
        let mut table = waiting(&[Normal, Urgent], now);
        let (short, long) = (7 * MS, 20 * MS);
        let mut had = [Duration::ZERO; 2];
        for _ in 0..1000 {
            let run = table.next(now).expect("two wait");
            let took = if run == 1 { long } else { short };
            work(&mut table, run, &mut now, took);
            had[usize::try_from(run).expect("small") - 1] += took;
        }
        let [normal, urgent] = had;
        // Whatever the stretches are, all that urgent work gets beyond the others is the allowance.
        assert!(urgent - normal <= ALLOWANCE + short, "{had:?}");
        assert!(urgent - normal >= ALLOWANCE - long, "{had:?}");
    }

    #[test]
    fn urgent_work_owes_nothing_for_time_that_nobody_waited() {
        let mut now = Instant::now();
        let mut table = waiting(&[Urgent], now);
        work(&mut table, 1, &mut now, 5 * ALLOWANCE);
        assert_eq!(table.ahead, Duration::ZERO);
        // One that comes in the middle of a stretch has waited for the rest of it.
        table.begin(1, now);
        now += 30 * MS;
        table.count(now);
        table
            .runs
            .extend(waiting(&[Normal, Normal], now).runs.pop());
        now += 12 * MS;
        table.stop(1, now);
        assert_eq!(table.ahead, 12 * MS);
        // Normal work pays that back, and saves nothing up.
        work(&mut table, 2, &mut now, 5 * MS);
        assert_eq!(table.ahead, 7 * MS);
        work(&mut table, 2, &mut now, 50 * MS);
        assert_eq!(table.ahead, Duration::ZERO);
    }

    #[test]
    fn who_asks_while_it_waits_is_passed_over_and_keeps_its_place() {
        let mut now = Instant::now();
        let mut table = waiting(&[Normal, Normal], now);
        table.entry(1).away = true;
        work(&mut table, 2, &mut now, MS);
        table.entry(1).away = false;
        work(&mut table, 1, &mut now, MS);
    }

    #[test]
    fn who_is_away_is_owed_nothing_for_that_time() {
        let mut now = Instant::now();
        let mut table = waiting(&[Normal, Urgent], now);
        table.entry(1).away = true;
        work(&mut table, 2, &mut now, 5 * ALLOWANCE);
        table.entry(1).away = false;
        assert_eq!(table.ahead, Duration::ZERO);
        // So it has to let the next urgent stretch go first.
        work(&mut table, 2, &mut now, MS);
        assert_eq!(table.ahead, MS);
    }

    #[test]
    fn the_grace_after_an_urgent_stretch_ends_and_is_not_for_those_who_are_owed() {
        let now = Instant::now();
        let mut table = waiting(&[Normal], now);
        table.grace = Some(now + GRACE);
        assert_eq!(table.next(now), None);
        assert_eq!(table.next(now + GRACE), Some(1));
        table.ahead = ALLOWANCE;
        assert_eq!(table.next(now), Some(1));
        // It is for one gap only.
        table.begin(1, now);
        assert!(table.grace.is_none());
    }

    fn run(priority: Priority, cancel: Cancel<'_>) -> Run<'_> {
        Run { cancel, priority }
    }

    /// Until this many runs are there and none of them computes.
    fn wait_for(turns: &Turns, waiting: usize) {
        let deadline = Instant::now() + Duration::from_secs(20);
        while turns
            .lock()
            .runs
            .iter()
            .filter(|e| e.place.is_some())
            .count()
            != waiting
        {
            assert!(Instant::now() < deadline, "nobody waits");
            thread::yield_now();
        }
    }

    #[test]
    fn only_one_computes_at_a_time() {
        let turns = Turns::default();
        let inside = AtomicUsize::new(0);
        thread::scope(|scope| {
            for i in 0..6 {
                let (turns, inside) = (&turns, &inside);
                scope.spawn(move || {
                    let never = || false;
                    let cancel = if i % 2 == 0 {
                        Cancel::never()
                    } else {
                        Cancel::when(&never)
                    };
                    let priority = if i < 2 { Urgent } else { Normal };
                    for _ in 0..20 {
                        let turn = turns.enter(run(priority, cancel)).expect("a turn");
                        for _ in 0..50 {
                            assert_eq!(inside.fetch_add(1, Ordering::SeqCst), 0);
                            thread::yield_now();
                            inside.fetch_sub(1, Ordering::SeqCst);
                            turn.pass().expect("another");
                        }
                    }
                });
            }
        });
        let table = turns.lock();
        assert!(table.runs.is_empty() && table.working.is_none());
    }

    #[test]
    fn a_run_can_be_stopped_while_it_waits() {
        let turns = Turns::default();
        let stop = std::sync::atomic::AtomicBool::new(false);
        let urgent = turns.enter(run(Urgent, Cancel::never())).expect("free");
        thread::scope(|scope| {
            let (turns, stop) = (&turns, &stop);
            let (send, stopped) = std::sync::mpsc::sync_channel(1);
            scope.spawn(move || {
                let asked = || stop.load(Ordering::SeqCst);
                let result = turns.enter(run(Normal, Cancel::when(&asked)));
                send.send(result.is_err()).expect("somebody listens");
            });
            wait_for(turns, 1);
            stop.store(true, Ordering::SeqCst);
            // The other still computes. It ends here also if nobody asked, or the scope would wait.
            let stopped = stopped.recv_timeout(Duration::from_secs(20));
            drop(urgent);
            assert_eq!(stopped, Ok(true));
        });
        assert!(turns.lock().runs.is_empty());
    }

    /// On the thread that asks and on another, whichever of the two is urgent.
    #[test]
    fn a_question_can_wait_for_another_run() {
        let turns = Turns::default();
        for (outer, inner) in [(Urgent, Normal), (Normal, Urgent), (Urgent, Urgent)] {
            let other = || {
                let turn = turns.enter(run(inner, Cancel::never())).expect("a turn");
                turn.pass().expect("another");
            };
            let asked = || {
                other();
                thread::scope(|scope| {
                    scope.spawn(other);
                });
                false
            };
            let turn = turns.enter(run(outer, Cancel::when(&asked))).expect("free");
            for _ in 0..5 {
                turn.pass().expect("not stopped");
            }
        }
    }

    #[test]
    fn a_panic_gives_the_turn_back() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        let turns = Turns::default();
        for asks in [false, true] {
            let asked = || panic!("the caller");
            let result = catch_unwind(AssertUnwindSafe(|| {
                let turn = turns
                    .enter(run(Urgent, Cancel::when(&asked)))
                    .expect("free");
                if asks {
                    turn.pass().ok();
                }
                panic!("the work");
            }));
            assert!(result.is_err());
            let turn = turns.enter(run(Normal, Cancel::never())).expect("free");
            turn.pass().expect("alone");
        }
    }
}
