//! The listener of `roest::listen`, built from the config, with what it
//! observes in the log.

use anyhow::{Context, Result};
use roest::listen::{Observation, WakeWords};
use tracing::{info, warn};

pub use roest::listen::{Event, Listener};

use crate::config::{VadConfig, WakeWordConfig};
use crate::vad::VadDiag;
use crate::wakeword::WakeDiag;

/// The longest dictation, in seconds. Without a limit, a noise that the VAD
/// takes for speech would keep røst from ever hearing the wake word again.
pub(crate) const MAX_SECONDS: u32 = 300;

/// Load the words and the VAD. Whisper can lose sentences when it gets more
/// than its window of 30s at once, so a long dictation is cut into pieces that
/// fit, at pauses if there are any.
pub fn new(
    config: &VadConfig,
    wake: &WakeWordConfig,
    submit: Option<&WakeWordConfig>,
    cancel: Option<&WakeWordConfig>,
) -> Result<Listener> {
    let words = crate::wakeword::load(wake, submit, cancel)
        .context("Failed to initialize wake, submit and cancel word detection")?;
    let vad = crate::vad::load(config)
        .context("Failed to initialize Silero VAD")?
        .stream();
    let mut diag = ListenerDiag::new(&words);
    Ok(Listener::new(words, vad, config.endpoint(MAX_SECONDS))
        .with_observer(move |_, observation| diag.observe(observation)))
}

/// The log lines of a listener.
struct ListenerDiag {
    words: WakeDiag,
    vad: VadDiag,
    dictation_id: u64,
    /// Frames of this dictation that the VAD failed on.
    vad_failures: usize,
}

impl ListenerDiag {
    fn new(words: &WakeWords) -> Self {
        Self {
            words: WakeDiag::new(words),
            vad: VadDiag::default(),
            dictation_id: 0,
            vad_failures: 0,
        }
    }

    fn observe(&mut self, observation: Observation<'_>) {
        match observation {
            Observation::RecordingStarted { dictation_id } => {
                self.vad = VadDiag::default();
                self.vad_failures = 0;
                self.dictation_id = dictation_id;
            }
            Observation::Vad { probability } => self.vad.frame(Some(probability)),
            Observation::VadFailed(e) => {
                self.vad.frame(None);
                self.vad_failures += 1;
                if self.vad_failures == 1 {
                    warn!(dictation_id = self.dictation_id, failed_frames = self.vad_failures, error = %format_args!("{e:#}"), "VAD frame failed");
                }
            }
            Observation::VadFault => warn!(
                dictation_id = self.dictation_id,
                failed_frames = self.vad_failures,
                "VAD fault ended recording"
            ),
            Observation::ForcedCut => {
                warn!("No pause to cut the dictation in, so a word may be damaged");
            }
            Observation::SubmitWithoutPause => {
                info!("No clear pause before the submit word, so it may be typed too");
            }
            observation => {
                if let Some(faults) = self.words.observe(observation) {
                    warn!(
                        front_end_failures = faults.front_end,
                        wake_failures = faults.wake,
                        submit_failures = faults.submit,
                        cancel_failures = faults.cancel,
                        window_samples = crate::DiagWindow::SAMPLES,
                        "Wake word inference failures in diagnostic window"
                    );
                }
            }
        }
    }
}
