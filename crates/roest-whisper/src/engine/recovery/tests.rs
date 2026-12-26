use super::*;
use crate::SAMPLES_PER_FRAME;

fn piece(frames: usize, text: &str) -> DecodedWindow {
    DecodedWindow {
        report: Default::default(),
        segments: vec![WindowSegment {
            start: Frames::ZERO,
            end: Frames::new(frames),
            text: text.to_owned(),
            avg_logprob: -0.25,
            no_speech_prob: 0.0,
        }],
        tokens: Vec::new(),
        advance: Frames::new(frames),
    }
}

/// The text of the whole of [`audio`], which ends at the frame `end`.
fn original(end: usize, text: &str) -> DecodedWindow {
    DecodedWindow {
        advance: Frames::new(1200),
        ..piece(end, text)
    }
}

fn audio() -> Vec<f32> {
    (0..1200)
        .flat_map(|i| {
            let level = if (590..610).contains(&i) {
                0.0
            } else if i % 50 < 25 {
                0.1
            } else {
                0.01
            };
            [level; SAMPLES_PER_FRAME]
        })
        .collect()
}

/// A window over 12 s of a clip that begins at the frame `start`.
fn window(start: usize) -> Window {
    Window {
        start: Frames::new(start),
        length: 600.try_into().expect("length"),
        remaining: Frames::new(1200),
    }
}

const HALVES: Split = Split {
    left: Frames::new(600),
    right: Frames::new(600),
};

#[test]
fn a_quieter_dip_without_activity_on_the_left_cannot_hide_a_pause() {
    for (length, first, second) in [(3025_usize, 2020, 2500), (1200, 410, 700)] {
        let samples: Vec<f32> = (0..length)
            .flat_map(|i| {
                let level = if (first - 10..first + 10).contains(&i) {
                    0.0
                } else if (second - 10..second + 10).contains(&i) {
                    0.001
                } else if i < first || i.is_multiple_of(2) {
                    1.0
                } else {
                    0.01
                };
                [level; SAMPLES_PER_FRAME]
            })
            .collect();
        let power = Power::new(&samples);
        assert_eq!(
            power.quietest(first..=second, true),
            Some(Frames::new(first))
        );
        if length == 3025 {
            assert_eq!(
                power.quietest(2000..=2600, false),
                Some(Frames::new(second))
            );
        } else {
            let split = Split::find(&original(300, " test"), window(0), &samples);
            assert_eq!(split.map(|s| s.left), Some(Frames::new(second)));
        }
    }
}

#[test]
fn a_split_covers_what_was_heard_on_the_clock_of_the_clip() {
    let decoded = original(300, " one two");
    let samples = [vec![0.0; 70 * SAMPLES_PER_FRAME], audio()].concat();
    let split = Split::find(&decoded, window(70), &samples).expect("a split");
    assert_eq!(split, HALVES);
    let frames = |range: Range<Frames>| range.start.get()..range.end.get();
    assert_eq!(
        split.parts(Frames::new(70)).map(frames),
        [70..670, 670..1270]
    );
}

#[test]
fn recovery_ends_at_the_planned_boundary_even_with_full_context() {
    let start = Frames::from_secs(1);
    let span = Frames::from_secs(24);
    let middle = start + Frames::from_secs(12);
    let end = start + span;
    let mut samples = vec![0.; start.samples()];
    samples.extend(audio());
    samples.extend(audio());
    let half = Frames::new(10);
    samples[(middle - half).samples()..(middle + half).samples()].fill(0.);
    samples.resize(end.samples() + Frames::new(625).samples(), 0.);
    let window = Window::new(start, crate::AudioContext::Full, span);
    let mut decoded = original(300, " test");
    decoded.advance = span;
    for extra in [0., 1.] {
        samples[end.samples()..].fill(extra);
        let split = Split::find(&decoded, window, &samples).expect("a split");
        assert_eq!(split.parts(start), [start..middle, middle..end]);
    }
}

#[test]
fn keeps_both_pieces_on_one_clock_even_when_the_original_was_the_suffix() {
    let mut decoded = original(300, " six seven");
    decoded.report.fallbacks = 1;
    let mut left = piece(600, " one two three");
    left.report.fallbacks = 2;
    let mut right = piece(600, " four five six seven");
    right.report.fallbacks = 4;
    HALVES
        .settle(&mut decoded, Ok([left, right]))
        .expect("two pieces");
    assert_eq!(decoded.report.recovery, Recovery::Accepted);
    assert_eq!(decoded.report.fallbacks, 7);
    // Only the text is replaced, not how far the clip moves on.
    assert_eq!(decoded.advance, Frames::new(1200));
    let segments = decoded.segments;
    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0].text, " one two three");
    assert_eq!(segments[0].end, Frames::from_secs(6));
    assert_eq!(segments[1].text, " four five six seven");
    assert_eq!(segments[1].start, Frames::from_secs(6));
    assert_eq!(segments[1].end, Frames::from_secs(12));
}

#[test]
fn needs_a_long_gap_and_activity_after_the_last_segment() {
    let mut quiet = audio();
    quiet[500 * SAMPLES_PER_FRAME..].fill(0.0);
    let mut faint = audio();
    for x in &mut faint[500 * SAMPLES_PER_FRAME..] {
        *x *= 0.001;
    }
    for (end, samples) in [
        (901, audio()),
        (500, quiet),
        (500, faint),
        (300, vec![0.01; 1200 * SAMPLES_PER_FRAME]),
        (300, vec![0.; 1200 * SAMPLES_PER_FRAME]),
    ] {
        let decoded = original(end, " test");
        assert_eq!(Split::find(&decoded, window(0), &samples), None);
    }
    let mut empty = original(300, " test");
    empty.segments.clear();
    assert_eq!(Split::find(&empty, window(0), &audio()), None);
}

#[test]
fn a_full_span_from_the_cut_does_not_prove_the_search_finished() {
    use crate::vocab::{SpecialTokens, Vocab};

    let special = SpecialTokens::for_vocab_size(51_865).expect("multilingual");
    let vocab = Vocab::scripted(vec![b" x".to_vec(), b"x".to_vec()], special);
    let window = Window::new(HALVES.left, crate::AudioContext::Full, HALVES.right);
    let open = special.timestamp_begin;
    let close = open + 300;
    let mut repeated = vec![open];
    repeated.extend([1; 32]);
    let reject = Recovery::UncredibleHalf;
    for (stop, mut tokens, expected) in [
        (StopReason::Repetition, repeated, reject),
        (StopReason::ContextLimit, vec![open, 0], reject),
        (StopReason::ContextLimit, vec![open, 0, close], reject),
        (StopReason::TokenLimit, vec![open, 0], reject),
        (StopReason::EndToken, vec![open, 0], Recovery::Accepted),
        (
            StopReason::ClipEnd,
            vec![open, 0, close],
            Recovery::Accepted,
        ),
    ] {
        let (segments, advance) =
            crate::decoding::cut(&tokens, &vocab, window, |start, end, text| WindowSegment {
                start,
                end,
                text,
                avg_logprob: -0.25,
                no_speech_prob: 0.0,
            });
        assert_eq!(segments[0].end, HALVES.right);
        assert_eq!(advance, HALVES.right);
        if stop == StopReason::EndToken {
            tokens.push(special.end_of_text);
        }
        let right = DecodedWindow {
            report: crate::WindowReport {
                stop,
                ..Default::default()
            },
            segments,
            tokens,
            advance,
        };
        let mut decoded = original(300, " a b");
        // The repeated token has no leading space. Keep it a fifth word so the
        // word count alone would accept this replacement.
        let left = piece(600, " a b c d ");
        let replacement = [left.segments.as_slice(), right.segments.as_slice()].concat();
        assert_eq!(
            recovers(&decoded.segments, &replacement),
            Recovery::Accepted
        );
        HALVES
            .settle(&mut decoded, Ok([left, right]))
            .expect("pair");
        assert_eq!(decoded.report.recovery, expected, "{stop:?}");
        if expected == Recovery::UncredibleHalf {
            assert_eq!(text(&decoded.segments), "a b");
        }
    }
}

#[test]
fn rejects_a_partial_uncertain_or_runaway_piece() {
    let before = original(300, " one two");
    for bad in 0..5 {
        let mut decoded = before.clone();
        let mut left = piece(600, " one two three");
        left.report.fallbacks = 3;
        let mut part = piece(600, " four five six");
        match bad {
            0 => part.segments.clear(),
            1 => part.advance = Frames::new(599),
            2 => part.segments[0].avg_logprob = -0.6,
            3 => part.segments[0].end = Frames::from_secs(1),
            _ => part.segments[0].text = " other".repeat(32),
        }
        HALVES
            .settle(&mut decoded, Ok([left, part]))
            .expect("original");
        assert_eq!(decoded.segments, before.segments);
        assert_eq!(decoded.report.recovery, Recovery::UncredibleHalf);
        assert_eq!(decoded.report.fallbacks, 3);
    }
}

#[test]
fn requires_agreement_and_rejects_a_copied_passage() {
    let original = piece(300, " One, two!").segments;
    let accepts = |text| recovers(&original, &piece(1200, text).segments) == Recovery::Accepted;
    assert!(accepts(" one two three four five"));
    assert!(!accepts(" one two three four"));
    assert!(!accepts(" a b c d e f"));
    assert!(!accepts(
        " one two three four five six seven eight ONE two three four five six seven eight"
    ));
}

#[test]
fn a_word_split_over_two_segments_counts_once() {
    let original = piece(300, " one two").segments;
    let joined = |second| {
        let parts = [" one two three four", second].map(|text| piece(600, text).segments);
        recovers(&original, &parts.concat())
    };
    assert_eq!(joined(" five"), Recovery::Accepted);
    assert_eq!(joined("teen"), Recovery::InsufficientNewWords);
}

#[test]
fn extra_words_cannot_pay_for_a_lost_phrase() {
    let original = piece(300, " a b c d e f g").segments;
    let accepts = |text| recovers(&original, &piece(1200, text).segments) == Recovery::Accepted;
    assert!(accepts(" a b c d e h i j k l"));
    assert!(!accepts(" a b c d h i j k l m"));
    assert!(!accepts(" g f e d c b a h i j"));
    assert!(!accepts(" ab cd ef g h i j k l m"));
}

#[test]
fn cancellation_during_recovery_reaches_the_caller() {
    let mut decoded = original(300, " one two");
    for error in [
        PairError::Left(Error::Cancelled),
        PairError::Right(Error::Cancelled),
        PairError::Shared(Error::Cancelled),
    ] {
        let result = HALVES.settle(&mut decoded, Err(error));
        assert!(matches!(result, Err(Error::Cancelled)));
        assert_eq!(decoded, original(300, " one two"));
    }
}

#[test]
fn an_unexpected_error_keeps_the_original_too() {
    let options = || Error::Options(crate::error::OptionError::WrongEngine);
    for (error, cause) in [
        (PairError::Left(options()), "options"),
        (PairError::Right(options()), "options"),
        (PairError::Shared(options()), "options"),
        (PairError::Shared(Error::NonFiniteAudio), "scores"),
    ] {
        let mut decoded = original(300, " one two");
        let mut expected = decoded.clone();
        expected.report.recovery = Recovery::Unexpected { cause };
        HALVES
            .settle(&mut decoded, Err(error))
            .expect("original survives");
        assert_eq!(decoded, expected);
    }
}

#[test]
fn a_left_projection_failure_keeps_the_original() {
    let mut decoded = original(300, " one two");
    let mut expected = decoded.clone();
    expected.report.recovery = Recovery::ProjectionFailed { right_half: false };
    HALVES
        .settle(
            &mut decoded,
            Err(PairError::Left(Error::NonFiniteProjection)),
        )
        .expect("original survives");
    assert_eq!(decoded, expected);
}

#[test]
fn failed_recovery_keeps_the_original_and_reports_the_failure() {
    let mut before = original(300, " one two");
    let mut decoded = before.clone();
    let error = Error::SamplingScores {
        window_start: HALVES.left,
        step: 3,
        row: 0,
        attempt: 4,
        temperature: 0.5,
    };
    HALVES
        .settle(&mut decoded, Err(PairError::Right(error)))
        .expect("original survives");
    before.report.recovery = Recovery::SamplingFailed {
        right_half: true,
        window_start: HALVES.left,
        step: 3,
        row: 0,
        attempt: 4,
        temperature: 0.5,
    };
    assert_eq!(decoded, before);
    let report = crate::TranscriptionReport {
        windows: vec![decoded.report],
        transcript: Default::default(),
        mel: Default::default(),
    };
    let work = report.work();
    assert_eq!(work.recovery_failures, 1);
    assert_eq!(work.recovery_halves, 0);
}

#[test]
fn an_opening_at_the_clip_end_leaves_the_same_gap_as_the_end_token() {
    use crate::vocab::{SpecialTokens, Vocab};

    let special = SpecialTokens::for_vocab_size(51_865).expect("multilingual");
    let vocab = Vocab::scripted(vec![b" a".to_vec()], special);
    let open = special.timestamp_begin;
    for stop in [StopReason::EndToken, StopReason::ClipEnd] {
        let mut tokens = vec![open, 0, open + 150];
        if stop == StopReason::ClipEnd {
            tokens.push(open + 600);
        }
        let mut decoded = original(300, " a");
        decoded.report.stop = stop;
        (decoded.segments, decoded.advance) =
            crate::decoding::cut(&tokens, &vocab, window(0), |start, end, text| {
                WindowSegment {
                    start,
                    end,
                    text,
                    avg_logprob: -0.25,
                    no_speech_prob: 0.0,
                }
            });
        assert_eq!(Split::find(&decoded, window(0), &audio()), Some(HALVES));
    }
}

#[test]
fn a_partial_advance_or_a_forced_stop_cannot_trigger_recovery() {
    for (advance, stop) in [
        (1199, crate::StopReason::EndToken),
        (1200, crate::StopReason::ContextLimit),
    ] {
        let mut decoded = original(300, " test");
        decoded.advance = Frames::new(advance);
        decoded.report.stop = stop;
        assert_eq!(Split::find(&decoded, window(0), &audio()), None);
    }
}
