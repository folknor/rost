//! What røst does with the dictations: the wake sound when one starts, the
//! log, and the final text typed into the focused window, one dictation after
//! the other in the order they ended.

use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender, TrySendError};
use roest::live::{Update, Updates};
use tracing::{debug, error, info};

use crate::Stop;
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
    mut wake_sound: Option<AudioPlayer>,
    stop: Stop,
) -> Result<JoinHandle<Result<()>>> {
    let typing_stop = stop.clone();
    spawn_pair(
        |name| Ok(std::thread::Builder::new().name(name.into())),
        move |texts| {
            // Take all of it, not only the flag, so that a panic drops it here.
            let stop = typing_stop;
            typist(&texts, &stop.shutdown);
        },
        move |typing, typist| {
            for update in &updates {
                match update {
                    Update::Started { id } => {
                        info!(dictation_id = id.get(), "Wake word detected! Listening...");
                        if let Some(sound) = &mut wake_sound {
                            sound.play();
                        }
                    }
                    Update::Cut { id, forced, .. } => {
                        debug!(
                            dictation_id = id.get(),
                            forced, "Cut a piece off the dictation"
                        );
                    }
                    Update::Text { .. } => {}
                    // An ending can come from a lost microphone and a late
                    // abandonment can belong to a previous dictation. Neither
                    // says that the wake detector is ready.
                    Update::Ended { id, reason } => {
                        info!(dictation_id = id.get(), %reason, "Dictation finished");
                    }
                    Update::Abandoned { id, reason } => {
                        info!(dictation_id = id.get(), %reason, "Dictation abandoned");
                    }
                    Update::Done { id, text, .. } => {
                        let failed = crate::stt::log_failures(id.get(), &text);
                        if let Some(text) = crate::commands::to_type(&text) {
                            let pending = Pending {
                                id: id.get(),
                                text: text.into_boxed_str(),
                            };
                            if pending.text.len() > MAX_BYTES {
                                error!(
                                    dictation_id = id.get(),
                                    bytes = pending.text.len(),
                                    "Dictation too large, not typed"
                                );
                                continue;
                            }
                            match typing.try_send(pending) {
                                Ok(()) => {
                                    info!(dictation_id = id.get(), "Dictation queued for typing");
                                }
                                Err(TrySendError::Full(_)) => {
                                    error!(
                                        dictation_id = id.get(),
                                        "Typing queue full, dictation not typed"
                                    );
                                }
                                Err(TrySendError::Disconnected(_)) => {
                                    stop.request();
                                    error!(
                                        dictation_id = id.get(),
                                        "Typist disconnected, dictation not typed"
                                    );
                                    break;
                                }
                            }
                        } else if !failed {
                            info!(dictation_id = id.get(), "Transcription was empty, ignoring");
                        }
                    }
                }
            }
            drop(typing);
            typist
                .join()
                .map_err(|_| anyhow::anyhow!("The typing thread panicked"))?;
            drop(wake_sound);
            Ok(())
        },
    )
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

fn typist(texts: &Receiver<Pending>, shutdown: &AtomicBool) {
    let mut typist = Typist::default();
    for Pending { id, text } in texts {
        let span = tracing::info_span!("dictation", dictation_id = id);
        let _entered = span.enter();
        // Keep reading after shutdown. A closed channel means that this thread died.
        if shutdown.load(Ordering::SeqCst) {
            info!("Interrupted before typing");
            continue;
        }
        if let Err(e) = typist.type_text(&text, shutdown) {
            if shutdown.load(Ordering::SeqCst) && matches!(e, TypeError::NotTyped(_)) {
                info!("Interrupted before typing");
                continue;
            }
            error!(error = %e, may_have_typed = !matches!(e, TypeError::NotTyped(_)), "Failed to type the dictation");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
                    assert!(texts.recv().is_err());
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
            assert_eq!(receiver.recv().expect("in order").id, id);
        }
    }
}
