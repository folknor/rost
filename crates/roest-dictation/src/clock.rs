//! What time it is, and letting time pass. The program reads the time and sleeps in this file alone,
//! so that whatever decides by the time can be tested on a clock that the test moves.
//!
//! Three waits are elsewhere on purpose. A socket gets its limit from the kernel, a channel is woken
//! by an event, and `sink::settle` runs in a signal handler, which is given no clock.

use std::time::{Duration, Instant};

use anyhow::{Context, Result};

/// The machine's clock. It stands still while the machine is suspended.
///
/// In a test it can be one that is held, see [`Clock::held_at`].
#[derive(Clone, Debug, Default)]
pub(crate) struct Clock {
    #[cfg(test)]
    held: Option<std::sync::Arc<std::sync::Mutex<Reading>>>,
}

/// How long the machine has been suspended since it started. The truth is
/// always between the two, and a delay while reading only moves them apart.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Asleep {
    pub least: Duration,
    pub most: Duration,
}

/// One look at the clock, with what it says about suspends until then.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Reading {
    pub now: Instant,
    pub asleep: Asleep,
}

impl Clock {
    pub fn now(&self) -> Instant {
        #[cfg(test)]
        if let Some(held) = self.held() {
            return held.now;
        }
        Instant::now()
    }

    /// Fails on a system without the clocks that tell of a suspend.
    pub fn read(&self) -> Result<Reading> {
        #[cfg(test)]
        if let Some(held) = self.held() {
            return Ok(*held);
        }
        let asleep = Asleep::measure()?;
        // Last, so that the time spent on measuring counts too.
        Ok(Reading {
            now: Instant::now(),
            asleep,
        })
    }

    /// Look every `interval` until there is something to find, or until `limit`
    /// is over. What is there at the last look counts, however late that is.
    pub fn poll<T>(
        &self,
        limit: Duration,
        interval: Duration,
        mut look: impl FnMut() -> Option<T>,
    ) -> Option<T> {
        let deadline = self.now() + limit;
        loop {
            let found = look();
            if found.is_some() || self.now() >= deadline {
                return found;
            }
            #[cfg(test)]
            if self.held.is_some() {
                self.advance(interval);
                continue;
            }
            std::thread::sleep(interval);
        }
    }

    /// Park until `deadline`, or until `woken` is true, which whoever makes it so
    /// follows up with an unpark. Any other unpark, such as one that was still
    /// pending, does not end the wait.
    pub fn park_until(&self, deadline: Instant, woken: impl Fn() -> bool) {
        while !woken() {
            let left = deadline.saturating_duration_since(self.now());
            if left.is_zero() {
                return;
            }
            #[cfg(test)]
            if self.held.is_some() {
                self.advance(left);
                continue;
            }
            park(left);
        }
    }
}

/// Park until another thread unparks this one, or for about `limit`. It can also
/// return for no reason. For a wait that no clock decides, where the limit is only
/// there in case a wake is lost.
pub(crate) fn park(limit: Duration) {
    std::thread::park_timeout(limit);
}

impl Asleep {
    /// The most precise of up to three attempts. If the machine is so busy that all
    /// three are vague, the caller gets a wide answer rather than none.
    fn measure() -> Result<Self> {
        // Well below one 16 kHz sample period, even across two readings.
        const PRECISE: Duration = Duration::from_micros(10);

        let mut best = Self::attempt()?;
        for _ in 0..2 {
            if best.doubt() <= PRECISE {
                break;
            }
            let again = Self::attempt()?;
            if again.doubt() < best.doubt() {
                best = again;
            }
        }
        Ok(best)
    }

    /// Boot time goes on during a suspend and monotonic time does not, so the time
    /// asleep is the one minus the other. They cannot be read at once. The boot time
    /// is therefore read between two readings of the other.
    fn attempt() -> Result<Self> {
        let before = clock_time(libc::CLOCK_MONOTONIC)?;
        let boot = clock_time(libc::CLOCK_BOOTTIME)?;
        let after = clock_time(libc::CLOCK_MONOTONIC)?;
        Ok(Self {
            least: boot.saturating_sub(after),
            most: boot.saturating_sub(before),
        })
    }

    fn doubt(self) -> Duration {
        self.most.saturating_sub(self.least)
    }
}

fn clock_time(id: libc::clockid_t) -> Result<Duration> {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: time is valid writable storage for the clock reading.
    if unsafe { libc::clock_gettime(id, &mut time) } != 0 {
        return Err(std::io::Error::last_os_error()).context("Read the Linux capture clock");
    }
    Ok(Duration::new(
        u64::try_from(time.tv_sec)?,
        u32::try_from(time.tv_nsec)?,
    ))
}

#[cfg(test)]
impl Clock {
    /// A clock that stands still at `now` until the test moves it. Its clones are
    /// the same clock. [`Self::poll`] and [`Self::park_until`] move it on instead of
    /// waiting.
    ///
    /// It holds nothing else back. A socket, a child process and another thread take
    /// the time they take, and a read from a silent socket on a clock that nobody
    /// moves never ends.
    pub fn held_at(now: Instant) -> Self {
        let reading = Reading {
            now,
            asleep: Asleep::default(),
        };
        Self {
            held: Some(std::sync::Arc::new(std::sync::Mutex::new(reading))),
        }
    }

    pub fn held_now() -> Self {
        Self::held_at(Instant::now())
    }

    fn held(&self) -> Option<std::sync::MutexGuard<'_, Reading>> {
        let held = self.held.as_ref()?;
        Some(held.lock().expect("no test panics while it moves a clock"))
    }

    pub fn advance(&self, time: Duration) {
        self.held().expect("a clock that is held").now += time;
    }

    /// What the next readings say about suspends.
    pub fn set_asleep(&self, least: Duration, most: Duration) {
        self.held().expect("a clock that is held").asleep = Asleep { least, most };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECOND: Duration = Duration::from_secs(1);

    #[test]
    fn a_poll_takes_what_it_finds_at_the_last_look() {
        for (there_at, looks, found) in [(0, 1, true), (3, 4, true), (4, 4, false)] {
            let clock = Clock::held_now();
            let start = clock.now();
            let mut count = 0;
            let result = clock.poll(3 * SECOND, SECOND, || {
                count += 1;
                (clock.now() >= start + there_at * SECOND).then_some(())
            });
            assert_eq!((count, result.is_some()), (looks, found), "{there_at}");
        }
    }

    #[test]
    fn parking_ends_at_the_deadline_or_when_woken() {
        let clock = Clock::held_now();
        let start = clock.now();
        clock.park_until(start, || false);
        clock.park_until(start + SECOND, || true);
        assert_eq!(clock.now(), start);
        clock.park_until(start + SECOND, || false);
        assert_eq!(clock.now(), start + SECOND);
        clock.park_until(start, || false);
        assert_eq!(clock.now(), start + SECOND);
    }

    #[test]
    fn a_pending_unpark_does_not_end_the_wait() {
        let clock = Clock::default();
        let deadline = clock.now() + Duration::from_millis(20);
        std::thread::current().unpark();
        clock.park_until(deadline, || false);
        assert!(clock.now() >= deadline);
    }

    #[test]
    fn the_machine_tells_how_long_it_has_slept() -> Result<()> {
        let clock = Clock::default();
        let before = clock.now();
        let (first, second) = (clock.read()?, clock.read()?);
        assert!(before <= first.now && first.now <= second.now);
        for asleep in [first.asleep, second.asleep] {
            assert!(asleep.least <= asleep.most);
        }
        // It never gets less, also if the machine is suspended right here.
        assert!(first.asleep.least <= second.asleep.most);
        Ok(())
    }
}
