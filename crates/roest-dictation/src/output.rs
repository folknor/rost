//! What røst does with the dictations: the wake sound when one starts, the
//! log, and the final text typed into the focused window, one dictation after
//! the other in the order they ended.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use anyhow::{Context, Result};
use crossbeam_channel::Receiver;
use roest::live::{DictationId, Dropped, Update, Updates};
use tracing::{debug, error, info};

use crate::playback::AudioPlayer;
use crate::stt::GAP_MARK;
use crate::ydotool::{TypeError, Typist};

/// Read `updates` until the driver stops. Typing runs on a thread of its own,
/// so that a wake sound never waits for the text of an earlier dictation.
/// Live-test drains available updates between microphone reads for previews,
/// then drains finals at end of input. Sharing an update loop would couple
/// those terminal redraws to the production worker lifecycle.
pub fn spawn(
    updates: Updates,
    mut wake_sound: Option<AudioPlayer>,
    shutdown: Arc<AtomicBool>,
) -> Result<JoinHandle<()>> {
    let (typing, texts) = crossbeam_channel::unbounded::<(DictationId, String)>();
    let typist = std::thread::Builder::new()
        .name("typist".into())
        .spawn(move || typist(&texts, &shutdown))
        .context("Failed to spawn the typing thread")?;
    std::thread::Builder::new()
        .name("output".into())
        .spawn(move || {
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
                    Update::Ended { id, reason } => {
                        info!(dictation_id = id.get(), %reason, "Dictation finished");
                        info!("Listening for wake word...");
                    }
                    Update::Abandoned { id, reason } => {
                        info!(dictation_id = id.get(), %reason, "Dictation abandoned");
                        if !matches!(
                            reason,
                            Dropped::Shutdown | Dropped::OwnerDied | Dropped::WorkerDied
                        ) {
                            info!("Listening for wake word...");
                        }
                    }
                    Update::Done { id, text, .. } => {
                        let failed = crate::stt::log_failures(id.get(), &text);
                        if text.has_text() {
                            info!(dictation_id = id.get(), "Dictation queued for typing");
                            // The typist lives until this sender goes.
                            typing.send((id, text.render(GAP_MARK))).ok();
                        } else if !failed {
                            info!(dictation_id = id.get(), "Transcription was empty, ignoring");
                        }
                    }
                }
            }
            drop(typing);
            if typist.join().is_err() {
                error!("The typing thread panicked");
            }
            drop(wake_sound);
        })
        .context("Failed to spawn the output thread")
}

fn typist(texts: &Receiver<(DictationId, String)>, shutdown: &AtomicBool) {
    let mut typist = Typist::default();
    for (id, text) in texts {
        let span = tracing::info_span!("dictation", dictation_id = id.get());
        let _entered = span.enter();
        // The last chance to take the text back. Once dispatched, ydotool may
        // continue typing even after røst exits.
        if shutdown.load(Ordering::SeqCst) {
            debug!("Interrupted before typing");
            continue;
        }
        if let Err(e) = typist.type_text(&text) {
            error!(error = %e, may_have_typed = !matches!(e, TypeError::NotTyped(_)), "Failed to type the dictation");
        }
    }
}
