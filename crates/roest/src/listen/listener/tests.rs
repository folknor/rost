use super::*;
use crate::audio::{duration, samples};

const WAKE: Heard = Heard {
    wake: true,
    submit: false,
    cancel: false,
};
const SPEECH: Score = Score::heard(0.9);
const QUIET: Score = Score::heard(0.1);

#[derive(Default)]
struct Log {
    starts: Vec<u64>,
    ids: Vec<DictationId>,
    kept_samples: Vec<usize>,
    lengths: Vec<Duration>,
    ends: Vec<(u64, Result<Kept, Dropped>)>,
}

impl RecordingHook for Log {
    type State = DictationId;

    fn started(&mut self, id: DictationId) -> DictationId {
        self.starts.push(id.get());
        self.ids.push(id);
        id
    }

    fn continued(
        &mut self,
        id: DictationId,
        state: &mut DictationId,
        _: &Boundary,
        _: Option<Sealed>,
        _: Option<Frames>,
    ) {
        assert_eq!(*state, id);
    }

    fn finished(
        &mut self,
        id: DictationId,
        state: DictationId,
        boundary: Boundary,
        _: Sealed,
        reason: Kept,
        length: Duration,
    ) {
        assert_eq!(state, id);
        self.lengths.push(length);
        self.kept_samples.push(boundary.audio().len());
        self.ends.push((id.get(), Ok(reason)));
    }

    fn abandoned(&mut self, id: DictationId, reason: Dropped) {
        self.ends.push((id.get(), Err(reason)));
    }
}

fn endpoint() -> EndpointOptions {
    EndpointOptions {
        threshold: Threshold::default(),
        silence: Frames::ONE.duration(),
        min_speech: Frames::ONE.duration(),
        no_speech_timeout: Duration::from_secs(5),
        max: Duration::from_secs(10),
    }
}

#[test]
fn simultaneous_words_take_precedence_over_the_endpoint() {
    let cancel = Heard {
        cancel: true,
        submit: true,
        wake: true,
    };
    let submit = Heard {
        cancel: false,
        ..cancel
    };
    let mut input = [
        (WAKE, QUIET),
        (WAKE, SPEECH),
        (cancel, QUIET),
        (WAKE, QUIET),
        (submit, QUIET),
    ]
    .into_iter();
    let listener = Listener::scripted(move || input.next().expect("frame"), endpoint());
    let mut log = Log::default();
    let mut listening = Listening::new(listener);
    listening.process(&samples(&[0.0; 5 * FRAME_SAMPLES]), &mut log);
    assert_eq!(log.starts, [1, 2]);
    assert_eq!(
        log.ends,
        [
            (1, Err(Dropped::CancelWord)),
            (2, Ok(Kept::SubmitWord { removed: false }))
        ]
    );
    // From the end of the wake frame, although all of the audio came at once.
    assert_eq!(log.lengths, [Frames::ONE.duration()]);
    assert!(listening.active().is_none());
}

#[test]
fn faults_and_audio_loss_keep_only_qualified_speech_after_a_wake() {
    for qualified in [false, true] {
        for fault in [false, true] {
            let mut scores = [
                (WAKE, QUIET),
                (Heard::default(), if qualified { SPEECH } else { QUIET }),
            ]
            .into_iter();
            let listener = Listener::scripted(
                move || scores.next().unwrap_or((Heard::default(), Score::Failed)),
                endpoint(),
            );
            let mut listening = Listening::new(listener);
            let mut log = Log::default();
            let frames = if fault { 70 } else { 2 };
            listening.process(&samples(&vec![0.0; frames * FRAME_SAMPLES]), &mut log);
            listening.lost(Lost::Interrupted, &mut log);
            let expected = match (qualified, fault) {
                (true, true) => Ok(Kept::VadFault),
                (false, true) => Err(Dropped::VadFault),
                (true, false) => Ok(Kept::AudioLost(Lost::Interrupted)),
                (false, false) => Err(Dropped::AudioLost(Lost::Interrupted)),
            };
            assert_eq!(log.ends, [(1, expected)]);
        }
    }
}

#[test]
fn whole_input_starts_on_the_first_sample_and_keeps_a_partial_frame_once() {
    let listener = Listener::from_source(
        Mode::Whole(Threshold::default()),
        || panic!("no whole frame"),
        false,
    );
    let mut listening = Listening::new(listener);
    let mut log = Log::default();
    listening.process(&[], &mut log);
    assert!(log.starts.is_empty());
    listening.process(&samples(&[0.2; 5]), &mut log);
    assert!(listening.active().is_some());
    listening.lost(Lost::EndOfInput, &mut log);
    listening.lost(Lost::EndOfInput, &mut log);
    assert_eq!(log.starts, [1]);
    assert_eq!(log.kept_samples, [5]);
    assert_eq!(log.lengths, [duration(5)]);
    assert_eq!(log.ends, [(1, Ok(Kept::AudioLost(Lost::EndOfInput)))]);
}

/// The sixteenth embedding ends 224 samples into a VAD frame.
const RISE: usize = crate::wake::FrontEnd::FIRST_EMBEDDING_SAMPLES + 15 * crate::wake::HOP;

/// A wake one embedding earlier leaves a recording of two whole frames.
const JUST_BEFORE_RISE: usize = RISE - crate::wake::HOP;

#[test]
#[ignore = "requires the openWakeWord v0.5.1 files and Silero VAD"]
fn word_scores_follow_the_hop_but_recording_waits_for_the_frame() {
    use crate::listen::Words;
    use crate::wake::{HOP, Word, fixtures};

    // All three rise together and stay high, even across changes of state.
    let dir = fixtures::model_dir();
    let bytes = fixtures::model(&dir, fixtures::JARVIS);
    let threshold = crate::Probability::new(0.0).expect("zero");
    let word = || Word::from_bytes("jarvis", &bytes, threshold).expect("classifier");
    let words = Words {
        wake: word(),
        submit: Some(word()),
        cancel: Some(word()),
    };
    let words = WakeWords::new(fixtures::front_end(&dir), words);
    let vad = crate::fixtures::model_dir("ROST_TEST_VAD_MODEL_DIR", "vad");
    let vad = crate::vad::Silero::load(&vad.join("silero_vad.onnx")).expect("vad");
    let (send, scores) = std::sync::mpsc::channel();
    let listener = Listener::new(words, vad.stream(), endpoint()).with_observer(move |_, event| {
        if let Observation::Words(chunk) = event {
            for (at, role, score) in chunk.scores() {
                send.send((at, role, score.rose)).expect("receiver");
            }
        }
    });
    let mut listening = Listening::new(listener);
    let mut log = Log::default();
    let silence = samples(&vec![0.0; (RISE + 2 * HOP).next_multiple_of(FRAME_SAMPLES)]);

    // All eight mel windows fit, but the hop is one sample short.
    listening.process(&silence[..RISE - 1], &mut log);
    listening.lost(Lost::Interrupted, &mut log);
    assert!(scores.try_iter().next().is_none());
    let base = StreamPosition::START + (RISE - 1);
    let mut fed = 0;
    for hop in 0..3 {
        let end = RISE + hop * HOP;
        let frame = end.next_multiple_of(FRAME_SAMPLES);
        listening.process(&silence[fed..end], &mut log);
        if hop == 0 {
            assert!(log.starts.is_empty());
        }
        listening.process(&silence[end..frame], &mut log);
        fed = frame;
        assert_eq!(log.starts, [1]);
        let roles = [Role::Wake, Role::Submit, Role::Cancel];
        assert_eq!(
            scores.try_iter().collect::<Vec<_>>(),
            roles.map(|role| (base + end, role, hop == 0))
        );
        if hop == 1 {
            assert!(listening.cancel(log.ids[0]));
        }
    }
    assert!(log.ends.is_empty());
}

struct LastWord {
    wake_at: Option<usize>,
    word: Heard,
    samples: usize,
    expected: usize,
    alone: Result<(), WordKept>,
}

impl FrameSource for LastWord {
    fn words(&mut self, audio: &[Sample], at: StreamPosition, _: &mut Observer) -> Heard {
        assert!(!audio.is_empty());
        let half = 0.5_f32.to_bits();
        assert!(audio.iter().all(|s| s.get().to_bits() == half));
        let start = self.samples;
        self.samples += audio.len();
        assert_eq!(at, StreamPosition::START + self.samples);
        let span = start + 1..=self.samples;
        // The word rises on the last embedding of the whole stream.
        let rise = self.expected - (self.expected - RISE) % crate::wake::HOP;
        if span.contains(&rise) {
            self.word
        } else if self.wake_at.is_some_and(|at| span.contains(&at)) {
            WAKE
        } else {
            Heard::default()
        }
    }

    fn frame(
        &mut self,
        frame: &Frame,
        at: StreamPosition,
        _: Option<DictationId>,
        observe: &mut Observer,
    ) -> (Heard, Score) {
        (self.words(frame, at, observe), SPEECH)
    }

    fn submit_alone(&mut self, said: &LastSaid) -> Result<(), WordKept> {
        // Before the reset, and with all the audio there was.
        assert_eq!((self.samples, said.start), (self.expected, 0));
        self.alone
    }

    fn reset(&mut self) {
        assert_eq!(self.samples, self.expected);
        // No word can be checked any more.
        self.expected = 0;
    }
}

fn last_word(wake_at: Option<usize>, word: Heard, samples: usize, reason: Lost) -> Log {
    last_word_checked(wake_at, word, samples, reason, Ok(()))
}

fn last_word_checked(
    wake_at: Option<usize>,
    word: Heard,
    len: usize,
    reason: Lost,
    alone: Result<(), WordKept>,
) -> Log {
    let source = LastWord {
        wake_at,
        word,
        samples: 0,
        expected: len,
        alone,
    };
    let listener = Listener::from_source(Mode::Wake(endpoint()), source, true);
    let mut listening = Listening::new(listener);
    let mut log = Log::default();
    for chunk in samples(&vec![0.5; len]).chunks(160) {
        listening.process(chunk, &mut log);
    }
    if len.is_multiple_of(FRAME_SAMPLES) {
        assert_eq!(log.ends.len(), 1);
    }
    listening.lost(reason, &mut log);
    assert!(listening.active().is_none());
    log
}

#[test]
fn cancel_in_the_last_embedding_wins_with_or_without_a_full_frame() {
    let both = Heard {
        cancel: true,
        submit: true,
        ..WAKE
    };
    for reason in [Lost::EndOfInput, Lost::Interrupted, Lost::Overflow] {
        for samples in [RISE, RISE.next_multiple_of(FRAME_SAMPLES)] {
            let log = last_word(Some(JUST_BEFORE_RISE), both, samples, reason);
            assert_eq!(log.ends, [(1, Err(Dropped::CancelWord))]);
            assert!(log.kept_samples.is_empty());
        }
    }
}

#[test]
fn submit_in_the_tail_keeps_the_tail_only_if_the_word_stays() {
    let submit = Heard {
        submit: true,
        ..Heard::default()
    };
    // Short speech can be the entire word. Long uninterrupted speech stays.
    // One embedding after RISE there is more than a submit word may remove.
    let long = RISE + crate::wake::HOP;
    let short = RISE - JUST_BEFORE_RISE.next_multiple_of(FRAME_SAMPLES);
    let dictated = Err(WordKept::HeardWithoutBeginning);
    for (wake, samples, alone, removed, kept) in [
        (JUST_BEFORE_RISE, RISE, Ok(()), true, 0),
        (JUST_BEFORE_RISE, RISE, dictated, false, short),
        (FRAME_SAMPLES, long, Ok(()), false, long - FRAME_SAMPLES),
    ] {
        let log = last_word_checked(Some(wake), submit, samples, Lost::EndOfInput, alone);
        assert_eq!(log.ends, [(1, Ok(Kept::SubmitWord { removed }))]);
        assert_eq!(log.kept_samples, [kept]);
        // The length is of all that was listened to, also what was removed.
        let recorded = samples - wake.next_multiple_of(FRAME_SAMPLES);
        assert_eq!(log.lengths, [duration(recorded)]);
    }
}

#[test]
fn a_submit_word_is_reported_between_the_reset_and_the_end() {
    use std::sync::{Arc, Mutex};

    let source = LastWord {
        wake_at: Some(JUST_BEFORE_RISE),
        word: Heard {
            submit: true,
            ..Heard::default()
        },
        samples: 0,
        expected: RISE,
        alone: Ok(()),
    };
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let listener = Listener::from_source(Mode::Wake(endpoint()), source, true).with_observer(
        move |at, observation| {
            sink.lock()
                .expect("seen")
                .push(format!("{at} {observation:?}"));
        },
    );
    let mut listening = Listening::new(listener);
    let mut log = Log::default();
    listening.process(&samples(&vec![0.5; RISE]), &mut log);
    listening.lost(Lost::EndOfInput, &mut log);

    let end = RISE - JUST_BEFORE_RISE.next_multiple_of(FRAME_SAMPLES);
    let last = |text: &str| format!("{RISE} {text}");
    let seen = seen.lock().expect("seen");
    assert_eq!(
        seen[1..],
        [
            last("Words(Reset)"),
            last(&format!(
                "SubmitWord {{ id: {id:?}, word: Removed {{ start: 0, end: {end} }} }}",
                id = log.ids[0]
            )),
            last(&format!(
                "RecordingEnded {{ id: {:?}, outcome: Ok(SubmitWord {{ removed: true }}) }}",
                log.ids[0]
            )),
        ]
    );
}

#[test]
fn a_wake_in_the_tail_does_not_start_an_empty_recording() {
    let log = last_word(None, WAKE, RISE, Lost::Interrupted);
    assert!(log.starts.is_empty());
    assert!(log.ends.is_empty());
}

#[test]
fn commands_and_limit_use_the_last_whole_frame_before_loss() {
    for qualified in [false, true] {
        let score = if qualified { SPEECH } else { QUIET };
        let submit = Heard {
            submit: true,
            ..Heard::default()
        };
        let cancel = Heard {
            cancel: true,
            ..submit
        };
        let limit = if qualified {
            Ok(Kept::Limit)
        } else {
            Err(Dropped::NoSpeech)
        };
        // One frame of speech is less than the policy asks for, but submit asks for it.
        for (heard, expected) in [
            (Heard::default(), limit),
            (submit, Ok(Kept::SubmitWord { removed: true })),
            (cancel, Err(Dropped::CancelWord)),
        ] {
            let mut policy = endpoint();
            policy.max = Frames::new(2).duration();
            policy.min_speech = policy.max;
            let mut input = [(WAKE, QUIET), (Heard::default(), SPEECH), (heard, score)].into_iter();
            let listener = Listener::scripted(move || input.next().expect("frame"), policy);
            let mut listening = Listening::new(listener);
            let mut log = Log::default();
            listening.process(&samples(&[0.0; 3 * FRAME_SAMPLES]), &mut log);
            listening.lost(Lost::Interrupted, &mut log);
            assert_eq!(log.ends, [(1, expected)]);
        }
    }
}

#[test]
fn cancellation_is_local_to_each_listener() {
    let start = || {
        let listener = Listener::scripted(|| (WAKE, QUIET), endpoint());
        let mut listening = Listening::new(listener);
        listening.process(&samples(&[0.0; FRAME_SAMPLES]), &mut Log::default());
        let id = listening.active().expect("recording");
        (listening, id)
    };
    let (mut first, a) = start();
    let (mut second, b) = start();
    assert_eq!((a.get(), b.get()), (1, 1));
    assert!(!second.cancel(a));
    assert!(!first.cancel(b));
    assert!(first.cancel(a));
    assert!(second.cancel(b));
}
