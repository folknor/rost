use crate::audio::StreamPosition;
use crate::listen::{Classification, Role, Roles, WordObservation, Words};
#[cfg(feature = "live")]
use crate::listen::{WordKept, recording::LastSaid};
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
    detectors: Detectors,
    /// The standalone stream's clock. A listener takes just the detectors
    /// and supplies its own input clock.
    fed: StreamPosition,
}

impl WakeWords {
    #[cfg(any(feature = "live", test))]
    pub(super) fn into_fresh_detectors(mut self) -> Detectors {
        self.detectors.reset();
        self.detectors
    }

    pub fn new(front_end: FrontEnd, words: Words) -> Self {
        Self {
            detectors: Detectors {
                front_end,
                words: words.by_role().map(|_, word| word.map(Detector::new)),
                classifications: Vec::new(),
                pending_reset: false,
                #[cfg(feature = "live")]
                after_submit: None,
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
    /// Each nonempty call is split at hop ends and invalid samples. The
    /// next sample after a front end failure starts a fresh front end window.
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
    /// Samples of the last call after the embedding that the submit word was
    /// heard in, if it was. The front end can have moved on or failed since.
    #[cfg(feature = "live")]
    after_submit: Option<usize>,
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

    fn classify(
        &mut self,
        at: StreamPosition,
        embedding: &crate::wake::Embedding,
        heard: &mut Heard,
    ) {
        for (role, detector) in self.words.each_mut() {
            let Some(detector) = detector else { continue };
            let Some(result) = detector.push(embedding).transpose() else {
                continue;
            };
            if let Ok(score) = &result {
                *heard.get_mut(role) |= score.rose;
            }
            self.classifications
                .push(Classification { at, role, result });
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
        let mut heard = Heard::default();
        #[cfg(feature = "live")]
        {
            self.after_submit = None;
        }
        let mut offset = 0;
        while offset < audio.len() {
            let (used, result) = self.front_end.next_hop(&audio[offset..]);
            let chunk = &audio[offset..offset + used];
            offset += used;
            let end = start + offset;
            self.classifications.clear();
            let classifications = match result {
                Ok(embedding) => {
                    if let Some(embedding) = embedding {
                        #[cfg(feature = "live")]
                        let before = heard.submit;
                        self.classify(end, &embedding, &mut heard);
                        #[cfg(feature = "live")]
                        if heard.submit && !before {
                            self.after_submit = Some(audio.len() - offset);
                        }
                    }
                    Ok(self.classifications.as_slice())
                }
                Err(ref error) => {
                    self.for_each_detector(Detector::clear_window);
                    Err(error)
                }
            };
            let peak = chunk.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
            observe(
                end,
                WordObservation::Chunk {
                    samples: used,
                    peak,
                    classifications,
                },
            );
        }
        heard
    }

    /// Whether the submit word heard in the last call is all there is in what
    /// was last said, which ends with the audio of that call.
    #[cfg(feature = "live")]
    pub(super) fn submit_alone(&mut self, said: &LastSaid) -> Result<(), WordKept> {
        let (Some(after), Some(submit)) = (self.after_submit, &mut self.words.submit) else {
            return Err(WordKept::CheckFailed);
        };
        // The classifier had not seen those samples when it heard the word.
        let through = said.audio.len().saturating_sub(after);
        super::masked::word_alone(&self.front_end, submit, &said.audio[..through], said.start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wake::{HOP, fixtures};

    /// Hey Jarvis, with a threshold that every score reaches, so that exactly
    /// the first after a reset rises. Also gives the samples up to that one.
    fn jarvis() -> (WakeWords, usize) {
        let dir = fixtures::model_dir();
        let front_end = fixtures::front_end(&dir);
        let bytes = fixtures::model(&dir, fixtures::JARVIS);
        let Some(threshold) = crate::Probability::new(0.0) else {
            panic!("zero is a probability");
        };
        let word = Word::from_bytes("jarvis", &bytes, threshold).expect("classifier");
        let first = FrontEnd::FIRST_EMBEDDING_SAMPLES + (word.window() - 1) * HOP;
        (WakeWords::new(front_end, Words::wake_only(word)), first)
    }

    #[test]
    #[ignore = "requires the openWakeWord v0.5.1 files"]
    fn word_held_across_a_front_end_error_only_rises_again_after_reset() {
        let (mut words, first) = jarvis();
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
    fn word_faults_preserve_both_sides_of_a_gap() {
        let (mut words, first) = jarvis();
        let mut audio = vec![0.0; first * 2 + 1];
        audio[first] = f32::NAN;
        let mut base = StreamPosition::START;
        for size in [audio.len(), first, crate::vad::FRAME_SAMPLES] {
            words.reset();
            let mut events = Vec::new();
            let mut fed = 0;
            let mut rose = false;
            for chunk in audio.chunks(size) {
                let heard = words.process(chunk, |at, event| {
                    let WordObservation::Chunk {
                        samples,
                        classifications,
                        ..
                    } = event
                    else {
                        return;
                    };
                    fed += samples;
                    assert_eq!(at, base + fed);
                    if classifications.is_err() {
                        events.push((fed, "failure"));
                    }
                    for (_, _, score) in event.scores() {
                        events.push((fed, if score.rose { "rise" } else { "held" }));
                    }
                });
                rose |= heard.wake;
            }
            base += audio.len();
            assert!(rose);
            assert_eq!(
                events,
                [
                    (first, "rise"),
                    (first + 1, "failure"),
                    (audio.len(), "held")
                ]
            );
        }
    }

    #[cfg(feature = "live")]
    #[test]
    #[ignore = "requires the openWakeWord v0.5.1 files"]
    fn a_submit_word_is_checked_up_to_where_it_was_heard() {
        let (words, first) = jarvis();
        let mut detectors = words.detectors;
        detectors.words.submit = detectors.words.wake.take();
        // The bad sample comes after the word in the same call.
        let mut audio = vec![0.0; first + 10];
        audio.push(f32::NAN);
        assert!(
            detectors
                .hear(&audio, StreamPosition::new(0) + audio.len(), |_, _| {})
                .submit
        );
        assert_eq!(detectors.after_submit, Some(audio.len() - first));
        let said = LastSaid {
            audio: audio[first - 20 * crate::vad::FRAME_SAMPLES..].to_vec(),
            start: 0,
        };
        // Everything reaches this threshold, so the word is also heard without its beginning.
        assert_eq!(
            detectors.submit_alone(&said),
            Err(WordKept::HeardWithoutBeginning)
        );
        // Nothing was heard in the next call.
        detectors.hear(&[0.0], StreamPosition::new(0) + audio.len() + 1, |_, _| {});
        assert_eq!(detectors.submit_alone(&said), Err(WordKept::CheckFailed));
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
            let (mut words, first) = jarvis();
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
        let (mut words, first) = jarvis();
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
                if at == StreamPosition::START + (7 + audio.len()) {
                    events.push((at, "fed"));
                }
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
        // the partial frame fed just before the reset.
        let mut detectors = words.into_fresh_detectors();
        let mut at = StreamPosition::new(123);
        let mut scores = Vec::new();
        for chunk in audio.chunks(crate::vad::FRAME_SAMPLES) {
            at += chunk.len();
            detectors.hear(chunk, at, |position, event| {
                assert!(position <= at);
                scores.extend(event.scores().map(|(pos, _, _)| pos));
            });
        }
        assert_eq!(
            scores,
            [123 + first, 123 + first + HOP].map(|n| StreamPosition::START + n)
        );
    }
}
