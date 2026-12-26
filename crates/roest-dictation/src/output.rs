//! What røst does with the dictations: the wake sound when one starts, the
//! log, and the final text typed into the focused window, one dictation after
//! the other in the order they ended.

use std::thread::JoinHandle;

use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender, TrySendError};
use roest::live::{Dropped, Kept, Snapshot, Updates};
use roest::transcribe::FinalText;
use tracing::{debug, error, info};

use crate::Stop;
use crate::commands::Presentation;
use crate::playback::AudioPlayer;
use crate::ydotool::{TypeError, Typist};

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

/// Read `updates` until the driver stops. Typing runs on a thread of its own,
/// so that a wake sound never waits for the text of an earlier dictation.
/// Live-test has a loop of its own, since it draws the updates that this one
/// ignores and types nothing. Both stop the microphone if they panic.
pub fn spawn(
    updates: Updates,
    wake_sound: Option<AudioPlayer>,
    stop: Stop,
) -> Result<JoinHandle<Result<()>>> {
    let typing_stop = stop.clone();
    spawn_pair(
        |name| Ok(std::thread::Builder::new().name(name.into())),
        move |texts| {
            // Owned here, so that a panic drops it.
            let stop = typing_stop;
            typist(&texts, &stop);
        },
        move |typing, typist| {
            let mut output = Output {
                typing,
                wake_sound,
                disconnected: false,
            };
            // Bound after the output, so that a panic stops røst before the queue
            // to the typist closes and before the sound is stopped.
            let output_stop = stop;
            for update in &updates {
                output.handle(&update);
                if output.disconnected {
                    break;
                }
            }
            // The typist is gone, or the driver ended, perhaps by a panic while the
            // main loop is parked.
            output_stop.request();
            drop(output.typing);
            typist
                .join()
                .map_err(|_| anyhow::anyhow!("The typing thread panicked"))?;
            drop(output.wake_sound);
            Ok(())
        },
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

    fn ended(&mut self, id: u64, reason: Kept) {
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

fn spawn_pair(
    builder: impl Fn(&str) -> std::io::Result<std::thread::Builder>,
    type_texts: impl FnOnce(Receiver<Pending>) + Send + 'static,
    output: impl FnOnce(Sender<Pending>, JoinHandle<()>) -> Result<()> + Send + 'static,
) -> Result<JoinHandle<Result<()>>> {
    let (typing, texts) = typing_queue();
    let typist = builder("typist")
        .and_then(|b| b.spawn(move || type_texts(texts)))
        .context("Failed to spawn the typing thread")?;
    // Keep the join handle here until the output thread can take it.
    // A failed spawn drops the only sender of texts, letting the typist exit.
    let (handoff, handle) = crossbeam_channel::bounded(1);
    let started = builder("output").and_then(|b| {
        b.spawn(move || output(typing, handle.recv().context("Missing typist handle")?))
    });
    match started {
        Ok(thread) => {
            handoff
                .send(typist)
                .map_err(|_| anyhow::anyhow!("The output thread ended before it began"))?;
            Ok(thread)
        }
        Err(e) => {
            typist.join().ok();
            Err(e).context("Failed to spawn the output thread")
        }
    }
}

fn typing_queue() -> (Sender<Pending>, Receiver<Pending>) {
    crossbeam_channel::bounded(WAITING)
}

fn typist(texts: &Receiver<Pending>, stop: &Stop) {
    let mut typist = Typist::default();
    for Pending { id, text } in texts {
        // Keep reading after shutdown. A closed channel means that this thread died.
        if stop.requested() {
            info!(dictation_id = id, "Interrupted before typing");
            continue;
        }
        if let Err(e) = typist.type_text(id, &text, stop) {
            if stop.requested() && matches!(e, TypeError::NotTyped(_)) {
                info!(dictation_id = id, "Interrupted before typing");
                continue;
            }
            typing_failed(id, &e);
        }
    }
}

fn typing_failed(dictation_id: u64, error: &TypeError) {
    error!(
        dictation_id,
        %error,
        may_have_typed = !matches!(error, TypeError::NotTyped(_)),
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

    #[test]
    fn nothing_that_waits_is_typed_after_the_driver_stopped_by_itself() {
        let (typing, texts) = typing_queue();
        let stop = Stop::without_driver();
        stop.driver.stop();
        let pending = Pending {
            id: 4,
            text: "a".into(),
        };
        assert!(typing.try_send(pending).is_ok());
        drop(typing);
        let log = crate::sink::capture(tracing::Level::INFO, || typist(&texts, &stop));
        assert!(
            log.contains("Interrupted before typing") && log.contains("dictation_id=4"),
            "{log}"
        );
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
            let error = spawn_pair(
                |name| {
                    if name == fail {
                        return Err(std::io::Error::other("no threads left"));
                    }
                    Ok(std::thread::Builder::new())
                },
                move |texts| {
                    assert!(matches!(
                        texts.recv_timeout(crate::TEST_TIMEOUT),
                        Err(crossbeam_channel::RecvTimeoutError::Disconnected)
                    ));
                    done.send(()).expect("test is waiting");
                },
                |_, _| panic!("output cannot run"),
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
