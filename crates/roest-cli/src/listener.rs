//! The listener of `roest::listen`, built from the config, with what it
//! observes in the log.

use std::time::Duration;

use anyhow::{Context, Result};
use roest::listen::{Dropped, Kept, Observation, WakeWords};
use tracing::{info, warn};

pub use roest::listen::Listener;

use crate::config::ListenConfig;
use crate::vad::VadDiag;
use crate::wakeword::WakeDiag;

/// The longest dictation. Without a limit, a noise that the VAD
/// takes for speech would keep røst from ever hearing the wake word again.
const MAX_DICTATION: Duration = Duration::from_secs(300);

/// Load the words and the VAD. Whisper can lose sentences when it gets more
/// than its window of 30s at once, so a long dictation is cut into pieces that
/// fit, at pauses if there are any.
pub fn new(config: &ListenConfig<'_>) -> Result<Listener> {
    let words = crate::wakeword::load(&config.words)
        .context("Failed to initialize wake, submit and cancel word detection")?;
    let vad = crate::vad::load(config.vad)
        .context("Failed to initialize Silero VAD")?
        .stream();
    let mut diag = ListenerDiag::new(&words);
    Ok(
        Listener::new(words, vad, config.vad.endpoint(MAX_DICTATION))
            .with_observer(move |_, observation| diag.observe(observation)),
    )
}

/// The log lines of a listener.
struct ListenerDiag {
    words: WakeDiag,
    vad: VadDiag,
    /// Frames of this dictation that the VAD failed on.
    vad_failures: usize,
}

impl ListenerDiag {
    fn new(words: &WakeWords) -> Self {
        Self {
            words: WakeDiag::new(words),
            vad: VadDiag::default(),
            vad_failures: 0,
        }
    }

    fn observe(&mut self, observation: Observation<'_>) {
        match observation {
            Observation::RecordingStarted { .. } => {
                self.vad = VadDiag::default();
                self.vad_failures = 0;
            }
            Observation::Vad {
                result: Ok(probability),
                ..
            } => self.vad.frame(Some(probability.get())),
            Observation::Vad { id, result: Err(e) } => {
                self.vad.frame(None);
                self.vad_failures += 1;
                if self.vad_failures == 1 {
                    warn!(dictation_id = id.get(), failed_frames = self.vad_failures, error = %format_args!("{e:#}"), "VAD frame failed");
                }
            }
            Observation::RecordingEnded {
                id,
                outcome: Ok(Kept::VadFault) | Err(Dropped::VadFault),
            } => warn!(
                dictation_id = id.get(),
                failed_frames = self.vad_failures,
                "VAD fault ended recording"
            ),
            Observation::ForcedCut { id } => {
                warn!(
                    dictation_id = id.get(),
                    "No pause to cut the dictation in, so a word may be damaged"
                );
            }
            Observation::RecordingEnded {
                id,
                outcome: Ok(Kept::SubmitWord { removed: false }),
            } => {
                info!(
                    dictation_id = id.get(),
                    "No clear pause before the submit word, so it may be typed too"
                );
            }
            Observation::RecordingEnded { .. } => {}
            Observation::Words(observation) => {
                if let Some(faults) = self.words.observe(observation) {
                    warn!(
                        front_end_failures = faults.front_end,
                        wake_failures = faults.words.wake,
                        submit_failures = faults.words.submit,
                        cancel_failures = faults.words.cancel,
                        window_samples = crate::DiagWindow::SAMPLES,
                        "Wake word inference failures in diagnostic window"
                    );
                }
            }
        }
    }
}
