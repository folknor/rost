use crate::audio::StreamPosition;
use crate::listen::{Classification, Role, Roles, WordObservation, Words};
use crate::wake::{Detector, FrontEnd, Score, Word};

/// Which words were newly heard in a chunk of audio.
pub type Heard = Roles<bool>;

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
    fed: StreamPosition,
}

impl WakeWords {
    pub fn new(front_end: FrontEnd, words: Words) -> Self {
        Self {
            detectors: Detectors {
                front_end,
                words: words.by_role().map(|_, word| word.map(Detector::new)),
                classifications: Vec::new(),
                pending_reset: false,
            },
            fed: StreamPosition::START,
        }
    }

    /// The word for a role, if there is one.
    pub fn word(&self, role: Role) -> Option<&Word> {
        self.detectors.words.get(role).as_ref().map(Detector::word)
    }

    /// Build a value for each configured word.
    pub fn map<T>(&self, mut f: impl FnMut(&Word) -> T) -> Roles<Option<T>> {
        self.detectors
            .words
            .each_ref()
            .map(|_, detector| detector.as_ref().map(Detector::word).map(&mut f))
    }

    /// Forget all audio, for when the next does not follow the last, such as
    /// after losing the microphone. A high first score counts as a rise. The
    /// next call to [`Self::process`] reports [`WordObservation::Reset`] first.
    pub fn reset(&mut self) {
        self.detectors.reset();
        self.detectors.pending_reset = true;
    }

    /// Feed audio samples (16kHz mono f32) to every detector, and report
    /// each score and failure to `observe`, with the samples fed so far.
    ///
    /// A classifier error clears its window. A front end error clears all
    /// windows. Each word keeps its last successful threshold state, so a
    /// held word cannot fire again just because inference resumed.
    pub fn process(
        &mut self,
        audio: &[f32],
        observe: impl FnMut(StreamPosition, WordObservation<'_>),
    ) -> Heard {
        self.fed += audio.len();
        self.detectors.hear(audio, self.fed, observe)
    }

    /// Report each classifier score with its wake, submit or cancel role.
    pub fn observe_scores(&mut self, audio: &[f32], mut observe: impl FnMut(Role, Score)) -> Heard {
        self.process(audio, |_, observation| {
            for (_, role, score) in observation.scores() {
                observe(role, score);
            }
        })
    }
}

/// Detection state shared by the standalone and listener paths. The caller
/// supplies the end position of each chunk on its own input clock.
pub(super) struct Detectors {
    front_end: FrontEnd,
    words: Roles<Option<Detector>>,
    classifications: Vec<Classification>,
    pending_reset: bool,
}

impl Detectors {
    pub(super) fn reset(&mut self) {
        self.front_end.reset();
        self.for_each_detector(Detector::reset);
        self.pending_reset = false;
    }

    fn for_each_detector(&mut self, mut f: impl FnMut(&mut Detector)) {
        for (_, detector) in self.words.each_mut() {
            if let Some(detector) = detector {
                f(detector);
            }
        }
    }

    pub(super) fn hear(
        &mut self,
        audio: &[f32],
        at: StreamPosition,
        mut observe: impl FnMut(StreamPosition, WordObservation<'_>),
    ) -> Heard {
        let start = at.before(audio.len());
        if std::mem::take(&mut self.pending_reset) {
            observe(start, WordObservation::Reset);
        }
        self.classifications.clear();
        let mut heard = Heard::default();
        let results = self.front_end.process(audio);
        let classifications = match &results {
            Ok(embeddings) => {
                for (end, embedding) in embeddings {
                    for (role, detector) in self.words.each_mut() {
                        let Some(detector) = detector else { continue };
                        let result = match detector.push(embedding) {
                            Ok(None) => continue,
                            Ok(Some(score)) => {
                                *heard.get_mut(role) |= score.rose;
                                Ok(score)
                            }
                            Err(error) => Err(error),
                        };
                        self.classifications.push(Classification {
                            at: start + *end,
                            role,
                            result,
                        });
                    }
                }
                Ok(self.classifications.as_slice())
            }
            Err(error) => {
                self.for_each_detector(Detector::clear_window);
                Err(error)
            }
        };
        let peak = audio.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        observe(
            at,
            WordObservation::Chunk {
                samples: audio.len(),
                peak,
                classifications,
            },
        );
        heard
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wake::{HOP, fixtures};

    /// Hey Jarvis, with a threshold that every score reaches, so that exactly
    /// the first after a reset rises. Also gives the samples up to that one.
    fn jarvis() -> Option<(WakeWords, usize)> {
        let dir = fixtures::model_dir();
        let front_end = fixtures::front_end(&dir)?;
        let bytes = fixtures::model(&dir, fixtures::JARVIS)?;
        // Only missing files may skip a test.
        let Some(threshold) = crate::Probability::new(0.0) else {
            panic!("zero is a probability");
        };
        let word = Word::from_bytes("jarvis", &bytes, threshold).expect("classifier");
        let first = FrontEnd::FIRST_EMBEDDING_SAMPLES + (word.window() - 1) * HOP;
        Some((WakeWords::new(front_end, Words::wake_only(word)), first))
    }

    #[test]
    #[ignore = "requires the openWakeWord v0.5.1 files"]
    fn word_held_across_a_front_end_error_only_rises_again_after_reset() {
        let Some((mut words, first)) = jarvis() else {
            return;
        };
        let audio = vec![0.0; first];
        assert!(words.process(&audio, |_, _| {}).wake);
        let mut failed = false;
        let heard = words.process(&[f32::NAN], |_, event| {
            failed = matches!(
                event,
                WordObservation::Chunk {
                    classifications: Err(_),
                    ..
                }
            );
        });
        assert!(failed && !heard.wake);

        let mut rises = Vec::new();
        let heard = words.observe_scores(&audio, |_, score| rises.push(score.rose));
        assert_eq!(rises, [false]);
        assert!(!heard.wake);

        words.reset();
        assert!(words.process(&audio, |_, _| {}).wake);
    }

    #[test]
    #[ignore = "requires the openWakeWord v0.5.1 files"]
    fn word_scores_do_not_depend_on_how_the_audio_is_cut() {
        let audio: Vec<_> = (0..4 * crate::audio::SAMPLE_RATE)
            .map(|i| 0.5 * (i as f32 * 0.1).sin())
            .collect();
        let mut one_way = None;
        // Smaller than a hop, as captured, across several hops, and all at once.
        for size in [160, crate::vad::FRAME_SAMPLES, 2003, audio.len()] {
            let Some((mut words, first)) = jarvis() else {
                return;
            };
            let (mut times, mut rises, mut scores) = (Vec::new(), Vec::new(), Vec::new());
            for chunk in audio.chunks(size) {
                words.process(chunk, |_, event| {
                    let WordObservation::Chunk {
                        classifications, ..
                    } = event
                    else {
                        panic!("nothing was reset");
                    };
                    for found in classifications.expect("embeddings") {
                        assert_eq!(found.role, Role::Wake);
                        let score = found.result.as_ref().expect("a score");
                        times.push(found.at);
                        rises.push(score.rose);
                        scores.push(score.confidence.get().to_bits());
                    }
                });
            }
            let expected: Vec<_> = (first..=audio.len())
                .step_by(HOP)
                .map(|n| StreamPosition::START + n)
                .collect();
            assert_eq!((first, expected.len()), (32_480, 25));
            assert_eq!(times, expected, "{size}");
            assert!(rises[0] && !rises[1..].contains(&true), "{size}");
            assert_eq!(
                one_way.get_or_insert_with(|| scores.clone()),
                &scores,
                "{size}"
            );
        }
    }

    #[test]
    #[ignore = "requires the openWakeWord v0.5.1 files"]
    fn word_scores_follow_the_callers_clock_across_resets() {
        let Some((mut words, first)) = jarvis() else {
            return;
        };
        let audio = vec![0.0; first + HOP + 13];

        words.process(&audio[..7], |_, _| {});
        words.reset();
        let mut events = Vec::new();
        let heard = words.process(&audio, |at, event| match event {
            WordObservation::Reset => events.push((at, "reset")),
            WordObservation::Chunk { .. } => {
                for (pos, role, score) in event.scores() {
                    assert_eq!(role, Role::Wake);
                    events.push((pos, if score.rose { "rise" } else { "held" }));
                }
                events.push((at, "fed"));
            }
        });
        assert!(heard.wake);
        let at = |samples| StreamPosition::START + samples;
        assert_eq!(
            events,
            [
                (at(7), "reset"),
                (at(7 + first), "rise"),
                (at(7 + first + HOP), "held"),
                (at(7 + audio.len()), "fed"),
            ]
        );

        // The listener reports a loss immediately. Its clock also counts
        // any partial frame discarded at the gap.
        let mut detectors = words.detectors;
        detectors.reset();
        let mut at = StreamPosition::new(123);
        let mut scores = Vec::new();
        for chunk in audio.chunks(crate::vad::FRAME_SAMPLES) {
            at += chunk.len();
            detectors.hear(chunk, at, |position, event| {
                assert_eq!(position, at);
                scores.extend(event.scores().map(|(pos, _, _)| pos));
            });
        }
        assert_eq!(
            scores,
            [123 + first, 123 + first + HOP].map(|n| StreamPosition::START + n)
        );
    }
}
