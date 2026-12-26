//! The listener of `roest::listen`, built from the config, with what it
//! observes in the log.

use anyhow::{Context, Result};
use roest::audio::{StreamPosition, duration};
use roest::listen::{Dropped, Kept, Listener, Observation, Role, SubmitWord, WordObservation};
use tracing::{info, warn};

use crate::config::{ListenConfig, VadConfig};
use crate::microphone::Idle;
use crate::vad::VadDiag;
use crate::wakeword::WakeDiag;

/// Load the words and the VAD. Whisper can lose sentences when it gets more
/// than its window of 30s at once, so a long dictation is cut into pieces that
/// fit, at pauses if there are any.
///
/// `ready` is called on the driver's thread each time the wake word can be
/// heard: after the start, and again after audio was lost.
pub fn new(
    config: &ListenConfig<'_>,
    ready: impl FnMut() + Send + 'static,
) -> Result<(Listener, Idle)> {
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
    let mut diag = ListenerDiag::new(Some(WakeDiag::new(&words)));
    let mut readiness = Readiness::new(ready);
    let idle = Idle::default();
    let decisions = idle.clone();
    let mut recording = false;
    Ok((
        Listener::new(words, vad, endpoint).with_observer(move |at, observation| {
            match observation {
                Observation::RecordingStarted { .. } => recording = true,
                Observation::RecordingEnded { .. } => recording = false,
                Observation::Words(words) => {
                    readiness.observe(words);
                    if !recording {
                        decisions.observe(words);
                    }
                }
                _ => {}
            }
            diag.observe(at, observation);
        }),
        idle,
    ))
}

/// All of a file as one dictation, without a wake word, with the same log
/// lines about speech detection as a dictation from the microphone.
pub fn whole(config: &VadConfig) -> Result<Listener> {
    let vad = crate::vad::load(config)?.stream();
    let mut diag = ListenerDiag::new(None);
    Ok(Listener::open_ended(vad, config.speech_threshold)
        .with_observer(move |at, observation| diag.observe(at, observation)))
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
    /// None for a file, which has no words to listen for.
    words: Option<WakeDiag>,
    vad: VadDiag,
    /// Frames of this dictation that the VAD failed on.
    vad_failures: usize,
}

impl ListenerDiag {
    fn new(words: Option<WakeDiag>) -> Self {
        Self {
            words,
            vad: VadDiag::default(),
            vad_failures: 0,
        }
    }

    fn observe(&mut self, at: StreamPosition, observation: Observation<'_>) {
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
            Observation::Vad { id, result: Err(e) } => self.vad_failed(id.get(), at, &e),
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
            Observation::SubmitWord { id, word } => submit_word(id.get(), word),
            Observation::RecordingEnded { id, .. } => self.recording_ended(id.get()),
            Observation::Words(observation) => {
                if let Some(words) = &mut self.words
                    && let Some(faults) = words.observe(observation)
                {
                    faults.log();
                }
            }
        }
    }

    /// Faults come in rows. Warn of the first and count the rest.
    fn vad_failed(&mut self, dictation_id: u64, at: StreamPosition, error: &dyn std::fmt::Display) {
        self.vad.frame(None);
        self.vad_failures += 1;
        if self.vad_failures == 1 {
            let at_s = at.time().as_secs_f32();
            warn!(dictation_id, at_s, %error, "VAD frame failed");
        }
    }

    fn recording_ended(&self, dictation_id: u64) {
        if self.vad_failures > 1 {
            warn!(
                dictation_id,
                failed_frames = self.vad_failures,
                "Speech detection failed in parts of the recording"
            );
        }
    }
}

/// Say what a submit word took with it, since that is not in the text, or why it is.
fn submit_word(dictation_id: u64, word: SubmitWord) {
    match word {
        SubmitWord::Removed { start, end } => info!(
            dictation_id,
            from_s = duration(start).as_secs_f32(),
            to_s = duration(end).as_secs_f32(),
            "The end of the recording was taken for the submit word and left out"
        ),
        SubmitWord::Kept(why) => info!(
            dictation_id,
            %why,
            "The submit word stays in the recording, so it may be typed too"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roest::Probability;
    use roest::listen::{Classification, Score};

    #[test]
    fn faults_in_speech_detection_warn_once_and_are_counted_at_the_end() {
        let mut diag = ListenerDiag::new(None);
        let log = crate::sink::capture(tracing::Level::WARN, || {
            diag.vad_failed(1, StreamPosition::START + crate::SAMPLE_RATE, &"broken");
            diag.vad_failed(1, StreamPosition::START, &"broken");
            diag.recording_ended(1);
        });
        let lines: Vec<_> = log.lines().collect();
        assert_eq!(lines.len(), 2, "{log}");
        assert!(lines[0].contains("dictation_id=1") && lines[0].contains("at_s=1"));
        assert!(lines[1].contains("failed_frames=2"));
    }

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
