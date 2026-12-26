//! The listener of `roest::listen`, built from the config, with what it
//! observes in the log.

use anyhow::{Context, Result};
use roest::listen::{Dropped, Kept, Observation, Role, WakeWords, WordObservation};
use tracing::{info, warn};

pub use roest::listen::Listener;

use crate::config::ListenConfig;
use crate::vad::VadDiag;
use crate::wakeword::WakeDiag;

/// Load the words and the VAD. Whisper can lose sentences when it gets more
/// than its window of 30s at once, so a long dictation is cut into pieces that
/// fit, at pauses if there are any.
///
/// `ready` is called on the driver's thread each time the wake word can be
/// heard: after the start, and again after audio was lost.
pub fn new(config: &ListenConfig<'_>, ready: impl FnMut() + Send + 'static) -> Result<Listener> {
    let words =
        crate::wakeword::load(config.words).context("Failed to initialize word detection")?;
    let vad = crate::vad::load(config.vad)
        .context("Failed to initialize Silero VAD")?
        .stream();
    let endpoint = config.vad.endpoint().effective();
    info!(
        min_speech_ms = endpoint.min_speech.as_millis(),
        silence_ms = endpoint.silence.as_millis(),
        no_speech_timeout_ms = endpoint.no_speech_timeout.as_millis(),
        max_ms = endpoint.max.as_millis(),
        "Effective recording times"
    );
    let mut diag = ListenerDiag::new(&words);
    let mut readiness = Readiness::new(ready);
    Ok(
        Listener::new(words, vad, endpoint).with_observer(move |_, observation| {
            if let Observation::Words(words) = observation {
                readiness.observe(words);
            }
            diag.observe(observation);
        }),
    )
}

/// The detector needs about two seconds of audio before its first score. An
/// open microphone says nothing about that, so wait for the score itself.
struct Readiness<F> {
    ready: F,
    announced: bool,
}

impl<F: FnMut()> Readiness<F> {
    fn new(ready: F) -> Self {
        Self {
            ready,
            announced: false,
        }
    }

    fn observe(&mut self, words: WordObservation<'_>) {
        if matches!(words, WordObservation::Reset) {
            self.announced = false;
        } else if !self.announced && words.scores().any(|(_, role, _)| role == Role::Wake) {
            self.announced = true;
            (self.ready)();
        }
    }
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
        if matches!(observation, Observation::RecordingEnded { .. }) {
            self.vad.flush();
        }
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
                    faults.log();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roest::Probability;
    use roest::audio::StreamPosition;
    use roest::listen::{Classification, Score};

    #[test]
    fn ready_follows_the_first_wake_score_after_each_start_and_reset() {
        let mut count = 0;
        let mut readiness = Readiness::new(|| count += 1);
        let result = |role, result| {
            [Classification {
                at: StreamPosition::START,
                role,
                result,
            }]
        };
        let score = |role| {
            let confidence = Probability::new(0.0).expect("a probability");
            result(
                role,
                Ok(Score {
                    confidence,
                    rose: false,
                }),
            )
        };
        let failure = || roest::wake::Error::from(std::io::Error::other("model"));
        fn hear(readiness: &mut Readiness<impl FnMut()>, heard: &[Classification]) {
            readiness.observe(WordObservation::Chunk {
                samples: 512,
                peak: 0.0,
                classifications: Ok(heard),
            });
        }
        // Nothing yet, only another word, and an attempt that failed.
        hear(&mut readiness, &[]);
        hear(&mut readiness, &score(Role::Submit));
        hear(&mut readiness, &result(Role::Wake, Err(failure())));
        assert!(!readiness.announced);
        hear(&mut readiness, &score(Role::Wake));
        hear(&mut readiness, &score(Role::Wake));
        assert!(readiness.announced);
        readiness.observe(WordObservation::Reset);
        assert!(!readiness.announced);
        hear(&mut readiness, &[]);
        hear(&mut readiness, &score(Role::Wake));
        assert_eq!(count, 2);
    }
}
