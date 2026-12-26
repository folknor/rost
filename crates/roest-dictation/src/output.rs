//! What røst does with the dictations: the wake sound when one starts, the
//! log, and the final text typed into the focused window, one dictation after
//! the other in the order they ended.

use std::thread::Builder;

use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender, TrySendError};
use roest::live::{Dropped, Kept, Snapshot, Updates};
use roest::transcribe::FinalText;
use tracing::{debug, error, info, warn};

use crate::Stop;
use crate::commands::Presentation;
use crate::playback::AudioPlayer;
use crate::ydotool::{TypeError, Typist, Watch};

// ydotool needs some 40 ms per character, so several short dictations can end
// while one long one is typed, for minutes. No text is thrown away for having
// waited: whoever spoke it is waiting for it, and gets the texts in order. The
// limits are only there for a ydotool that hangs, and far above any speech.
// Together they keep the waiting text below 4 MiB.
const WAITING: usize = 64;
const MAX_BYTES: usize = 64 * 1024;

struct Pending {
    id: u64,
    text: Box<str>,
}

/// Run `listen`, which owns the driver, and read `updates` until the driver
/// stops. Typing runs on a thread of its own, so that a wake sound never waits
/// for the text of an earlier dictation. Live-test has a loop of its own, since
/// it draws the updates that this one ignores and types nothing.
///
/// Returns only when røst has tried to type every text that waited, but for those
/// that the user took back, as `withdrawn` says. A panic of `listen`, such as that
/// of the driver it drops, goes on here, but only after that: the texts were
/// finished before it, and nothing else has them.
pub fn run(
    updates: Updates,
    wake_sound: Option<AudioPlayer>,
    stop: &Stop,
    withdrawn: impl Fn() -> bool + Send,
    listen: impl FnOnce() -> Result<()>,
) -> Result<()> {
    supervise(
        |name| Ok(Builder::new().name(name.into())),
        stop,
        move |texts, stop| {
            let mut typist = Typist::default();
            type_all(texts, stop, withdrawn, |pending, watch| {
                typist.type_text(pending.id, &pending.text, watch)
            });
        },
        move |typing| {
            let mut output = Output {
                typing,
                wake_sound,
                disconnected: false,
            };
            for update in &updates {
                output.handle(&update);
                if output.disconnected {
                    break;
                }
            }
        },
        listen,
    )
}

struct Output {
    typing: Sender<Pending>,
    wake_sound: Option<AudioPlayer>,
    disconnected: bool,
}

impl Presentation for Output {
    fn started(&mut self, id: u64) {
        info!(dictation_id = id, "Wake word detected! Listening...");
        if let Some(sound) = &mut self.wake_sound {
            sound.play();
        }
    }

    fn cut(&mut self, id: u64, _end: usize, forced: bool) {
        debug!(dictation_id = id, forced, "Cut a piece off the dictation");
    }

    fn ended(&mut self, id: u64, reason: Kept, _length: std::time::Duration) {
        info!(dictation_id = id, %reason, "Dictation finished");
    }

    fn abandoned(&mut self, _id: u64, _reason: Dropped) {}

    fn done(&mut self, id: u64, text: &FinalText, _shown: Option<&Snapshot>) {
        let failed = crate::stt::log_failures(id, text);
        let Some(text) = crate::commands::to_type(text) else {
            if !failed {
                info!(dictation_id = id, "Transcription was empty, ignoring");
            }
            return;
        };
        if text.len() > MAX_BYTES {
            error!(
                dictation_id = id,
                bytes = text.len(),
                "Dictation too large, not typed"
            );
            return;
        }
        let pending = Pending {
            id,
            text: text.into_boxed_str(),
        };
        match self.typing.try_send(pending) {
            Ok(()) => info!(dictation_id = id, "Dictation queued for typing"),
            Err(TrySendError::Full(_)) => {
                error!(dictation_id = id, "Typing queue full, dictation not typed");
            }
            Err(TrySendError::Disconnected(_)) => {
                self.disconnected = true;
                error!(
                    dictation_id = id,
                    "Typist disconnected, dictation not typed"
                );
            }
        }
    }
}

/// Owns how long the two threads live: the end of `listen` ends the updates, the
/// end of `output` closes the queue, and that ends the typist. The scope waits
/// for both threads also when `listen` panics or a thread cannot start.
fn supervise(
    builder: impl Fn(&str) -> std::io::Result<Builder>,
    stop: &Stop,
    type_texts: impl FnOnce(&Receiver<Pending>, &Stop) + Send,
    output: impl FnOnce(Sender<Pending>) + Send,
    listen: impl FnOnce() -> Result<()>,
) -> Result<()> {
    std::thread::scope(|scope| {
        // Made in here, so that the only sender goes with the output thread, or
        // with the attempt to start it. The typist would otherwise never end.
        let (typing, texts) = typing_queue();
        // Each thread owns a stop. If it panics, even while nothing waits to be
        // typed, røst stops listening, and `listen` returns.
        let owned = stop.clone();
        let typist = builder("typist")
            .and_then(|b| {
                b.spawn_scoped(scope, move || {
                    let stop = owned;
                    type_texts(&texts, &stop);
                })
            })
            .context("Failed to spawn the typing thread")?;
        let owned = stop.clone();
        let output = builder("output")
            .and_then(|b| {
                b.spawn_scoped(scope, move || {
                    let stop = owned;
                    output(typing);
                    // The typist is gone, or the driver ended, perhaps by a panic
                    // while the main loop is parked.
                    stop.request();
                })
            })
            .context("Failed to spawn the output thread")?;
        let result = listen();
        // Both before either result, or the scope panics for the other one.
        let (output, typist) = (output.join(), typist.join());
        output.map_err(|_| anyhow::anyhow!("The output thread panicked"))?;
        typist.map_err(|_| anyhow::anyhow!("The typing thread panicked"))?;
        result
    })
}

fn typing_queue() -> (Sender<Pending>, Receiver<Pending>) {
    crossbeam_channel::bounded(WAITING)
}

/// What the typist looks at beside the texts. A stop alone withdraws nothing: it
/// also comes from a crash, and what waits was finished before that. Only the
/// user takes texts back.
struct Waiting<'a, W> {
    stop: &'a Stop,
    withdrawn: W,
    told: bool,
}

impl<W: Fn() -> bool> Watch for Waiting<'_, W> {
    fn withdrawn(&mut self) -> bool {
        (self.withdrawn)()
    }

    fn notice(&mut self) {
        // The stop first: a user's interrupt is known before the stop it causes.
        if !self.told && self.stop.requested() && !self.withdrawn() {
            self.told = true;
            warn!(
                "Røst no longer listens, but types the texts that are finished before it ends. Keep the window focused. Ctrl+C or SIGTERM drops those not started"
            );
        }
    }
}

fn type_all(
    texts: &Receiver<Pending>,
    stop: &Stop,
    withdrawn: impl Fn() -> bool,
    mut type_text: impl FnMut(&Pending, &mut dyn Watch) -> Result<(), TypeError>,
) {
    let mut watch = Waiting {
        stop,
        withdrawn,
        told: false,
    };
    // Keep reading after a withdrawal. The output takes a queue without a reader
    // to mean that this thread died.
    for pending in texts {
        let typed = if watch.withdrawn() {
            Err(TypeError::Withdrawn)
        } else {
            type_text(&pending, &mut watch)
        };
        match typed {
            Ok(()) => {}
            Err(e @ TypeError::Withdrawn) => info!(dictation_id = pending.id, "{e}"),
            Err(e) => typing_failed(pending.id, &e),
        }
    }
}

fn typing_failed(dictation_id: u64, error: &TypeError) {
    error!(
        dictation_id,
        %error,
        may_have_typed = error.may_have_typed(),
        "Failed to type the dictation"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_completed_dictations_enter_the_typing_queue_in_order() {
        let (typing, texts) = typing_queue();
        let mut output = Output {
            typing,
            wake_sound: None,
            disconnected: false,
        };
        let log = crate::sink::capture(tracing::Level::INFO, || {
            crate::commands::overlap(&mut output);
        });
        assert!(!log.contains("draft") && !log.contains("latest"));
        let queued: Vec<_> = texts.try_iter().map(|item| (item.id, item.text)).collect();
        assert_eq!(
            queued,
            [
                (1, Box::<str>::from("first")),
                (3, Box::<str>::from("latest"))
            ]
        );
    }

    fn named(name: &str) -> std::io::Result<Builder> {
        Ok(Builder::new().name(name.into()))
    }

    fn queue_three(typing: &Sender<Pending>) {
        for id in 1..=3 {
            let text = "a".into();
            assert!(typing.try_send(Pending { id, text }).is_ok());
        }
    }

    /// Type three texts that wait after `stop`, and return those that were typed
    /// and the log. The user takes back what waits while text `last` is typed.
    fn typed_until(stop: &Stop, last: u64) -> (Vec<u64>, String) {
        let (typing, texts) = typing_queue();
        queue_three(&typing);
        drop(typing);
        let withdrawn = std::cell::Cell::new(last == 0);
        let mut typed = Vec::new();
        let log = crate::sink::capture(tracing::Level::INFO, || {
            type_all(
                &texts,
                stop,
                || withdrawn.get(),
                |pending, watch| {
                    watch.notice();
                    typed.push(pending.id);
                    withdrawn.set(pending.id == last);
                    watch.notice();
                    Ok(())
                },
            );
        });
        (typed, log)
    }

    #[test]
    fn only_the_user_takes_back_what_waits() {
        const NOTICE: &str = "no longer listens";
        const DROPPED: &str = "Interrupted before typing";
        let stop = Stop::without_driver();
        let (typed, log) = typed_until(&stop, 9);
        assert_eq!((typed, log.as_str()), (vec![1, 2, 3], ""));

        // The driver stopped by itself.
        stop.driver.stop();
        let (typed, log) = typed_until(&stop, 9);
        assert_eq!(typed, [1, 2, 3]);
        assert_eq!(log.matches(NOTICE).count(), 1, "{log}");
        assert!(log.contains("WARN") && !log.contains(DROPPED), "{log}");

        // Then came Ctrl+C, while the first of them was being typed.
        let (typed, log) = typed_until(&stop, 1);
        assert_eq!(typed, [1]);
        assert_eq!(log.matches(DROPPED).count(), 2, "{log}");
        assert!(log.contains("dictation_id=2") && log.contains("dictation_id=3"));

        let (typed, log) = typed_until(&stop, 0);
        assert!(typed.is_empty() && !log.contains(NOTICE), "{log}");
        assert_eq!(log.matches(DROPPED).count(), 3, "{log}");
    }

    /// Tells the typist when it is dropped, and whether that was by a panic.
    struct Unwinding(Sender<bool>);

    impl Drop for Unwinding {
        fn drop(&mut self) {
            self.0.try_send(std::thread::panicking()).ok();
        }
    }

    #[test]
    fn a_crash_of_the_driver_goes_on_only_when_what_waits_is_typed() {
        for typist_panics in [false, true] {
            let stop = Stop::without_driver();
            let (queued, all_queued) = crossbeam_channel::bounded(1);
            let (crash, crashed) = crossbeam_channel::bounded(1);
            let (typed, was_typed) = crossbeam_channel::bounded(WAITING);
            let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                supervise(
                    named,
                    &stop,
                    |texts, stop| {
                        // Types nothing before the main thread unwinds.
                        assert_eq!(crashed.recv_timeout(crate::TEST_TIMEOUT), Ok(true));
                        type_all(
                            texts,
                            stop,
                            || false,
                            |pending, _| {
                                typed.try_send(pending.id).expect("test");
                                Ok(())
                            },
                        );
                        assert!(!typist_panics, "the typist fails too");
                    },
                    |typing| {
                        queue_three(&typing);
                        queued.send(()).expect("test");
                    },
                    || {
                        let _crash = Unwinding(crash);
                        all_queued.recv_timeout(crate::TEST_TIMEOUT).expect("texts");
                        stop.driver.stop();
                        // As dropping the driver does.
                        std::panic::resume_unwind(Box::new("driver"));
                    },
                )
            }))
            .expect_err("the panic of the driver");
            assert_eq!(panic.downcast_ref::<&str>(), Some(&"driver"));
            assert_eq!(was_typed.try_iter().collect::<Vec<_>>(), [1, 2, 3]);
        }
    }

    // While nothing waits to be typed, nobody else would notice.
    #[test]
    fn a_thread_that_panics_ends_the_listening_and_is_named() {
        for (typing_fails, output_fails, role) in [
            (true, false, "typing"),
            (false, true, "output"),
            (true, true, "output"),
        ] {
            let stop = Stop::without_driver();
            let (listening, heard) = crossbeam_channel::bounded::<()>(0);
            // Checked at the end, since a panic here would pass for the one that is meant.
            let (waited, waits) = crossbeam_channel::bounded(2);
            let wait_for_listening = || {
                let ended = heard.recv_timeout(crate::TEST_TIMEOUT);
                let listening = ended == Err(crossbeam_channel::RecvTimeoutError::Disconnected);
                waited.try_send(listening).ok();
            };
            let error = supervise(
                named,
                &stop,
                |texts, _| {
                    wait_for_listening();
                    assert!(!typing_fails, "typist fails");
                    texts.iter().for_each(drop);
                },
                |_typing| {
                    wait_for_listening();
                    assert!(!output_fails, "output fails");
                    crate::wait_until(|| stop.requested());
                },
                || {
                    drop(listening);
                    crate::wait_until(|| stop.requested());
                    Ok(())
                },
            )
            .expect_err("a thread panicked");
            assert!(error.to_string().contains(role), "{error}");
            assert_eq!(waits.try_iter().collect::<Vec<_>>(), [true, true]);
        }
    }

    #[test]
    fn warnings_keep_the_number_even_without_info_spans() {
        let log = crate::sink::capture(tracing::Level::WARN, || {
            typing_failed(17, &TypeError::NotTyped(anyhow::anyhow!("offline")));
            typing_failed(18, &TypeError::Partial { read: 1, total: 2 });
        });
        let lines: Vec<_> = log.lines().collect();
        assert_eq!(lines.len(), 2, "{log}");
        assert!(lines[0].contains("dictation_id=17") && lines[0].contains("may_have_typed=false"));
        assert!(lines[1].contains("dictation_id=18") && lines[1].contains("may_have_typed=true"));
    }

    #[test]
    fn a_failed_start_joins_any_typist_before_returning() {
        for (fail, role) in [("typist", "typing"), ("output", "output")] {
            let (done, finished) = crossbeam_channel::bounded(1);
            let error = supervise(
                |name| {
                    if name == fail {
                        return Err(std::io::Error::other("no threads left"));
                    }
                    named(name)
                },
                &Stop::without_driver(),
                move |texts, _| {
                    assert!(matches!(
                        texts.recv_timeout(crate::TEST_TIMEOUT),
                        Err(crossbeam_channel::RecvTimeoutError::Disconnected)
                    ));
                    done.send(()).expect("test is waiting");
                },
                |_| panic!("output cannot run"),
                || panic!("nobody would type"),
            )
            .expect_err("spawn failure");
            assert!(error.to_string().contains(role));
            assert_eq!(error.root_cause().to_string(), "no threads left");
            assert_eq!(finished.try_recv().is_ok(), fail == "output");
        }
    }

    #[test]
    fn a_full_queue_keeps_the_texts_that_wait() {
        let (sender, receiver) = typing_queue();
        let pending = |id| Pending {
            id,
            text: "a".into(),
        };
        for id in 1..=WAITING as u64 {
            assert!(sender.try_send(pending(id)).is_ok());
        }
        assert!(matches!(
            sender.try_send(pending(99)),
            Err(TrySendError::Full(_))
        ));
        for id in 1..=WAITING as u64 {
            assert_eq!(receiver.try_recv().expect("in order").id, id);
        }
    }
}
