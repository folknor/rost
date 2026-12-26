//! Recovery starts only after a successful open. Invalid environment settings
//! fail the initial lookup, which is cached on success. A missing microphone,
//! refused login or unreadable cookie can all change while we are running.

use super::*;
use tracing::{debug, warn};

const FIRST_PAUSE: Duration = Duration::from_secs(2);
const MAX_PAUSE: Duration = Duration::from_secs(16);

/// Only a microphone that opens and then gives no lasting sound is tried less
/// and less often. While there is none to open, asking the server again is
/// cheap, and whoever plugs one in should not have to wait.
///
/// One second of continuous audio resets the backoff. An open followed by
/// silence, a partial frame or a few good frames still counts as flapping.
pub(crate) struct Recovery {
    pause: Duration,
    samples: usize,
    awaiting_return: bool,
    last: Option<OpenError>,
}

impl Default for Recovery {
    fn default() -> Self {
        Self {
            pause: FIRST_PAUSE,
            samples: 0,
            awaiting_return: false,
            last: None,
        }
    }
}

impl Recovery {
    pub(crate) fn heard(&mut self, samples: usize) {
        if self.pause.is_zero() || samples != crate::CHUNK_SAMPLES {
            return;
        }
        if self.awaiting_return {
            self.awaiting_return = false;
            info!("The microphone is delivering audio again");
        }
        self.samples += samples;
        if self.samples >= crate::SAMPLE_RATE {
            self.pause = Duration::ZERO;
            self.last = None;
        }
    }

    pub(crate) fn reopen(
        &mut self,
        stream: &mut AudioStream,
        shutdown: &AtomicBool,
        until: Option<Instant>,
    ) {
        self.retry(
            shutdown,
            || stream.reopen(shutdown),
            |pause| {
                // A wake from the last frame may still be pending.
                let end = Instant::now() + pause;
                let deadline = until.map_or(end, |limit| limit.min(end));
                while !shutdown.load(Ordering::SeqCst) {
                    let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    std::thread::park_timeout(left);
                }
                until.is_none_or(|limit| Instant::now() < limit)
            },
        );
    }

    fn retry(
        &mut self,
        shutdown: &AtomicBool,
        mut reopen: impl FnMut() -> Result<(), OpenError>,
        mut wait: impl FnMut(Duration) -> bool,
    ) {
        self.samples = 0;
        self.awaiting_return = true;
        // Failed opens neither lengthen the backoff nor wait it out again.
        let mut pause = self.pause;
        while !shutdown.load(Ordering::SeqCst) && wait(pause) {
            if shutdown.load(Ordering::SeqCst) {
                return;
            }
            let Err(error) = reopen() else {
                self.pause = (self.pause * 2).clamp(FIRST_PAUSE, MAX_PAUSE);
                return;
            };
            pause = FIRST_PAUSE;
            if shutdown.load(Ordering::SeqCst) {
                return;
            }
            if self
                .last
                .as_ref()
                .is_some_and(|last| repeated(&error, last))
            {
                debug!("Cannot open the microphone yet: {error:#}");
            } else {
                warn!("Cannot open the microphone yet: {error:#}");
            }
            self.last = Some(error);
        }
    }
}

// A category alone can hide a new device or a different failing operation.
// For unclassified failures the full diagnostic is all we have.
fn repeated(error: &OpenError, last: &OpenError) -> bool {
    let unknown = |e: &OpenError| matches!(e, OpenError::Setup(s) if s.cause.is_none());
    (error.same_cause(last) || (unknown(error) && unknown(last)))
        && format!("{error:#}") == format!("{last:#}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flapping_opens_back_off_until_audio_lasts() {
        let mut recovery = Recovery::default();
        let shutdown = AtomicBool::new(false);
        for seconds in [2, 4, 8, 16, 16] {
            recovery.heard(crate::CHUNK_SAMPLES);
            recovery.heard(1);
            assert_eq!(recovery.pause, Duration::from_secs(seconds));
            recovery.retry(&shutdown, || Ok(()), |_| true);
        }
        for _ in 0..crate::SAMPLE_RATE.div_ceil(crate::CHUNK_SAMPLES) {
            recovery.heard(crate::CHUNK_SAMPLES);
        }
        assert_eq!(recovery.pause, Duration::ZERO);
        recovery.retry(&shutdown, || Ok(()), |_| true);
        assert_eq!(recovery.pause, FIRST_PAUSE);
    }

    #[test]
    fn a_missing_microphone_is_asked_for_steadily_until_stop_or_the_time_limit() {
        for stop in [false, true] {
            let shutdown = AtomicBool::new(false);
            let mut attempts = 0;
            let mut waits = Vec::new();
            Recovery::default().retry(
                &shutdown,
                || {
                    attempts += 1;
                    Err(OpenError::NotFound {
                        wanted: "mic".into(),
                        available: String::new(),
                    })
                },
                |pause| {
                    waits.push(pause.as_secs());
                    if waits.len() == 5 {
                        shutdown.store(stop, Ordering::SeqCst);
                        return stop;
                    }
                    true
                },
            );
            assert_eq!(waits, [2; 5]);
            assert_eq!(attempts, 4);
        }
    }

    #[test]
    fn a_working_microphone_is_tried_at_once_and_then_every_two_seconds() {
        let shutdown = AtomicBool::new(false);
        let mut recovery = Recovery::default();
        for _ in 0..crate::SAMPLE_RATE.div_ceil(crate::CHUNK_SAMPLES) {
            recovery.heard(crate::CHUNK_SAMPLES);
        }
        let mut waits = Vec::new();
        let mut attempts = 0;
        recovery.retry(
            &shutdown,
            || {
                attempts += 1;
                if attempts < 4 {
                    return Err(OpenError::NotFound {
                        wanted: "mic".into(),
                        available: String::new(),
                    });
                }
                Ok(())
            },
            |pause| {
                waits.push(pause.as_secs());
                true
            },
        );
        assert_eq!(waits, [0, 2, 2, 2]);
    }

    #[test]
    fn a_flapping_microphone_that_goes_away_is_asked_for_every_two_seconds() {
        let shutdown = AtomicBool::new(false);
        let mut recovery = Recovery::default();
        for _ in 0..3 {
            recovery.retry(&shutdown, || Ok(()), |_| true);
        }
        let mut waits = Vec::new();
        let mut attempts = 0;
        recovery.retry(
            &shutdown,
            || {
                attempts += 1;
                if attempts < 3 {
                    return Err(OpenError::NotFound {
                        wanted: "mic".into(),
                        available: String::new(),
                    });
                }
                Ok(())
            },
            |pause| {
                waits.push(pause.as_secs());
                true
            },
        );
        assert_eq!(waits, [16, 2, 2]);
        // It has still given no lasting sound.
        assert_eq!(recovery.pause, MAX_PAUSE);
    }

    #[test]
    fn repeated_unknown_errors_are_quiet_but_changed_details_are_reported() {
        let unknown = || OpenError::from(pulse::SetupError::from(anyhow::anyhow!("bad reply")));
        assert!(repeated(&unknown(), &unknown()));
        let missing = |name: &str| OpenError::NotFound {
            wanted: "mic".into(),
            available: name.to_owned(),
        };
        assert!(!repeated(&missing("a"), &missing("b")));
    }
}
