use std::time::Duration;

use super::*;
use crate::vad::Frames;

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
    kept_samples: Vec<usize>,
    ends: Vec<(u64, Result<Kept, Dropped>)>,
}

impl RecordingHook for Log {
    type State = DictationId;

    fn started(&mut self, id: DictationId) -> Option<DictationId> {
        self.starts.push(id.get());
        Some(id)
    }

    fn continued(
        &mut self,
        id: DictationId,
        state: &mut DictationId,
        _: &Boundary,
        _: Option<Sealed>,
    ) -> bool {
        assert_eq!(*state, id);
        true
    }

    fn finished(
        &mut self,
        id: DictationId,
        state: DictationId,
        boundary: Boundary,
        _: Sealed,
        reason: Kept,
    ) {
        assert_eq!(state, id);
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
    listening.process(&[0.0; 5 * FRAME_SAMPLES], &mut log);
    assert_eq!(log.starts, [1, 2]);
    assert_eq!(
        log.ends,
        [
            (1, Err(Dropped::CancelWord)),
            (2, Ok(Kept::SubmitWord { removed: false }))
        ]
    );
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
            listening.process(&vec![0.0; frames * FRAME_SAMPLES], &mut log);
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
    listening.process(&[0.2; 5], &mut log);
    assert_eq!(listening.recording().expect("recording").2, 5);
    listening.lost(Lost::EndOfInput, &mut log);
    listening.lost(Lost::EndOfInput, &mut log);
    assert_eq!(log.starts, [1]);
    assert_eq!(log.kept_samples, [5]);
    assert_eq!(log.ends, [(1, Ok(Kept::AudioLost(Lost::EndOfInput)))]);
}
