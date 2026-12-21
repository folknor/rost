use crate::listen::{Observation, Role};
use crate::wake::{Detector, FrontEnd, Score, Word};

/// Which words were newly heard in a chunk of audio.
#[derive(Debug, Default, Clone, Copy)]
pub struct Heard {
    pub wake: bool,
    pub submit: bool,
    pub cancel: bool,
}

/// The wake, submit and cancel detectors, fed by one shared front end.
///
/// All audio goes through here, whatever state the caller is in, and nothing
/// is reset between states. Filling an empty front end and classifier window
/// takes about 2s, so a reset at each transition would make the next words
/// inaudible. The caller acts only on the words that matter in its state and
/// ignores the rest.
///
/// A word is heard when its score rises across the threshold. Hence a score
/// that was already high when the caller changed state does not count in the
/// new state. This does not exclude a phrase spoken just before the change
/// whose score first rises, or dips and rises again, just after it.
pub struct WakeWords {
    pub(super) detectors: Detectors,
    /// The standalone stream's clock. A listener takes just the detectors
    /// since its input also includes partial frames discarded at gaps.
    fed: u64,
}

impl WakeWords {
    pub fn new(
        front_end: FrontEnd,
        wake: Word,
        submit: Option<Word>,
        cancel: Option<Word>,
    ) -> Self {
        Self {
            detectors: Detectors {
                front_end,
                wake: Detector::new(wake),
                submit: submit.map(Detector::new),
                cancel: cancel.map(Detector::new),
                pending_reset: false,
            },
            fed: 0,
        }
    }

    /// The word for a role, if there is one.
    pub fn word(&self, role: Role) -> Option<&Word> {
        self.detectors.word(role)
    }

    /// Forget all audio, for when the next does not follow the last, such as
    /// after losing the microphone. Not for changes of state, see above. The
    /// next call to [`Self::process`] reports [`Observation::Reset`] first.
    pub fn reset(&mut self) {
        self.detectors.reset();
        self.detectors.pending_reset = true;
    }

    /// Feed audio samples (16kHz mono f32) to every detector, and report
    /// each score and failure to `observe`, with the samples fed so far.
    ///
    /// An inference error clears whatever would otherwise span the gap, and
    /// counts as nothing heard.
    pub fn process(&mut self, audio: &[f32], observe: impl FnMut(u64, Observation<'_>)) -> Heard {
        self.fed += audio.len() as u64;
        self.detectors.hear(audio, self.fed, observe)
    }

    /// Report each classifier score with its wake, submit or cancel role.
    pub fn observe_scores(&mut self, audio: &[f32], mut observe: impl FnMut(Role, Score)) -> Heard {
        self.process(audio, |_, observation| {
            if let Observation::Score { role, score } = observation {
                observe(role, score);
            }
        })
    }
}

/// Detection state shared by the standalone and listener paths. The caller
/// supplies the end position of each chunk on its own input clock.
pub(super) struct Detectors {
    front_end: FrontEnd,
    wake: Detector,
    submit: Option<Detector>,
    cancel: Option<Detector>,
    pending_reset: bool,
}

impl Detectors {
    pub(super) fn word(&self, role: Role) -> Option<&Word> {
        match role {
            Role::Wake => Some(self.wake.word()),
            Role::Submit => self.submit.as_ref().map(Detector::word),
            Role::Cancel => self.cancel.as_ref().map(Detector::word),
        }
    }

    pub(super) fn reset(&mut self) {
        self.front_end.reset();
        self.reset_classifiers();
        self.pending_reset = false;
    }

    fn reset_classifiers(&mut self) {
        self.wake.reset();
        for d in [&mut self.submit, &mut self.cancel].into_iter().flatten() {
            d.reset();
        }
    }

    pub(super) fn hear(
        &mut self,
        audio: &[f32],
        at: u64,
        mut observe: impl FnMut(u64, Observation<'_>),
    ) -> Heard {
        let start = at - audio.len() as u64;
        if std::mem::take(&mut self.pending_reset) {
            observe(start, Observation::Reset);
        }
        let embeddings = match self.front_end.process(audio) {
            Ok(embeddings) => embeddings,
            Err(e) => {
                observe(at, Observation::FrontEndFailed(&e));
                self.reset_classifiers();
                Vec::new()
            }
        };
        let mut hear = |role, detector: &mut Detector| {
            let mut heard = false;
            for (end, embedding) in &embeddings {
                let position = start + *end as u64;
                match detector.push(embedding) {
                    Ok(Some(score)) => {
                        observe(position, Observation::Score { role, score });
                        heard |= score.rose;
                    }
                    Ok(None) => {}
                    Err(error) => observe(
                        position,
                        Observation::ClassifierFailed {
                            role,
                            error: &error,
                        },
                    ),
                }
            }
            heard
        };
        let heard = Heard {
            wake: hear(Role::Wake, &mut self.wake),
            submit: self.submit.as_mut().is_some_and(|d| hear(Role::Submit, d)),
            cancel: self.cancel.as_mut().is_some_and(|d| hear(Role::Cancel, d)),
        };
        let peak = audio.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        observe(
            at,
            Observation::Fed {
                samples: audio.len(),
                peak,
            },
        );
        heard
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wake::{HOP, fixtures};

    #[test]
    #[ignore = "requires the openWakeWord v0.5.1 files"]
    fn word_scores_follow_the_callers_clock_across_resets() {
        let dir = fixtures::model_dir();
        let Some(front_end) = fixtures::front_end(&dir) else {
            return;
        };
        let Some(bytes) = fixtures::model(&dir, fixtures::JARVIS) else {
            return;
        };
        let word = Word::from_bytes("jarvis", &bytes, 0.0).expect("classifier");
        let first = FrontEnd::FIRST_EMBEDDING_SAMPLES + (word.window() - 1) * HOP;
        let audio = vec![0.0; first + HOP + 13];
        let mut words = WakeWords::new(front_end, word, None, None);

        words.process(&audio[..7], |_, _| {});
        words.reset();
        let mut events = Vec::new();
        let heard = words.process(&audio, |at, event| match event {
            Observation::Reset => events.push((at, "reset")),
            Observation::Score { score, .. } => {
                events.push((at, if score.rose { "rise" } else { "held" }));
            }
            Observation::Fed { .. } => events.push((at, "fed")),
            _ => panic!("{event:?}"),
        });
        assert!(heard.wake);
        assert_eq!(
            events,
            [
                (7, "reset"),
                ((7 + first) as u64, "rise"),
                ((7 + first + HOP) as u64, "held"),
                ((7 + audio.len()) as u64, "fed"),
            ]
        );

        // The listener reports a loss immediately. Its clock also counts
        // any partial frame discarded at the gap.
        let mut detectors = words.detectors;
        detectors.reset();
        let mut at = 123;
        let mut scores = Vec::new();
        for chunk in audio.chunks(crate::vad::FRAME_SAMPLES) {
            at += chunk.len() as u64;
            detectors.hear(chunk, at, |position, event| match event {
                Observation::Score { .. } => scores.push(position),
                Observation::Fed { .. } => assert_eq!(position, at),
                _ => panic!("{event:?}"),
            });
        }
        assert_eq!(scores, [123 + first as u64, 123 + (first + HOP) as u64]);
    }
}
