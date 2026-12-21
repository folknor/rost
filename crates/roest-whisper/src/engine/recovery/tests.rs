use std::time::Duration;

use super::*;

fn piece(frames: usize, text: &str) -> DecodedWindow {
    DecodedWindow {
        report: Default::default(),
        segments: vec![Segment {
            start: Duration::ZERO,
            end: frame_time(frames),
            text: text.to_owned(),
            avg_logprob: -0.25,
            no_speech_prob: 0.0,
        }],
        tokens: Vec::new(),
        advance: frames,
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

#[test]
fn keeps_both_pieces_on_one_clock_even_when_the_original_was_the_suffix() {
    let mut original = piece(300, " six seven").segments;
    split(
        &mut original,
        &audio(),
        &mut Work::default(),
        |left, right| {
            assert_eq!((left, right), (600, 600));
            Ok((
                piece(left, " one two three"),
                piece(right, " four five six seven"),
                0,
            ))
        },
    )
    .expect("two pieces");
    assert_eq!(original.len(), 2);
    assert_eq!(original[0].text, " one two three");
    assert_eq!(original[0].end, Duration::from_secs(6));
    assert_eq!(original[1].text, " four five six seven");
    assert_eq!(original[1].start, Duration::from_secs(6));
    assert_eq!(original[1].end, Duration::from_secs(12));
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
        split(
            &mut piece(end, " test").segments,
            &samples,
            &mut Work::default(),
            |_, _| panic!("unexpected retry"),
        )
        .expect("unchanged");
    }
    split(&mut Vec::new(), &audio(), &mut Work::default(), |_, _| {
        panic!("empty window")
    })
    .expect("no speech");
}

#[test]
fn rejects_a_partial_uncertain_or_runaway_piece() {
    let original = piece(300, " one two").segments;
    for bad in 0..5 {
        let mut result = original.clone();
        split(
            &mut result,
            &audio(),
            &mut Work::default(),
            |left, frames| {
                let mut part = piece(frames, " four five six");
                match bad {
                    0 => part.segments.clear(),
                    1 => part.advance -= 1,
                    2 => part.segments[0].avg_logprob = -0.6,
                    3 => part.segments[0].end = Duration::from_secs(1),
                    _ => part.segments[0].text = " other".repeat(32),
                }
                Ok((piece(left, " one two three"), part, 0))
            },
        )
        .expect("original");
        assert_eq!(result, original);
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
    let mut original = piece(300, " one two").segments;
    let result = split(&mut original, &audio(), &mut Work::default(), |_, _| {
        Err(Error::Cancelled)
    });
    assert!(matches!(result, Err(Error::Cancelled)));
    assert_eq!(original, piece(300, " one two").segments);
}

#[test]
fn failed_recovery_keeps_the_original_and_counts_the_failure() {
    let before = piece(300, " one two").segments;
    let mut original = before.clone();
    let mut work = Work::default();
    split(&mut original, &audio(), &mut work, |_, _| {
        Err(Error::Model("invalid scores".to_owned()))
    })
    .expect("original survives");
    assert_eq!(original, before);
    assert_eq!(work.recovery_failures, 1);
    assert_eq!(work.recovery_halves, 0);
}

#[test]
fn only_a_full_advance_at_the_end_token_can_trigger_recovery() {
    let window = Window {
        start: 0,
        encoded: 1200,
        remaining: 1200,
    };
    for (advance, stop) in [
        (1199, crate::StopReason::EndToken),
        (1200, crate::StopReason::ContextLimit),
    ] {
        let mut decoded = piece(300, " test");
        decoded.advance = advance;
        decoded.report.stop = stop;
        let outcome = retry(
            &mut decoded,
            window,
            &audio(),
            &mut Work::default(),
            |_, _| panic!("unexpected retry"),
        )
        .expect("no retry");
        assert_eq!(outcome, Recovery::NotAttempted);
    }
}
