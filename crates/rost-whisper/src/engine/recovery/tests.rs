use super::*;
use crate::error::Error;

fn piece(frames: usize, text: &str) -> DecodedWindow {
    DecodedWindow {
        segments: vec![Segment {
            start: Duration::ZERO,
            end: Duration::from_millis(frames as u64 * 10),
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
    let mut calls = Vec::new();
    retry(&mut original, &audio(), |first, frames| {
        calls.push((first, frames));
        Ok(piece(
            frames,
            if first == 0 {
                " one two three"
            } else {
                " four five six seven"
            },
        ))
    })
    .expect("two pieces");
    assert_eq!(calls, [(0, 600), (600, 600)]);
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
        retry(&mut piece(end, " test").segments, &samples, |_, _| {
            panic!("unexpected retry")
        })
        .expect("unchanged");
    }
    retry(&mut Vec::new(), &audio(), |_, _| panic!("empty window")).expect("no speech");
}

#[test]
fn rejects_a_partial_uncertain_or_runaway_piece() {
    let original = piece(300, " one two").segments;
    for bad in 0..5 {
        let mut result = original.clone();
        retry(&mut result, &audio(), |first, frames| {
            if first == 0 {
                return Ok(piece(frames, " one two three"));
            }
            let mut part = piece(frames, " four five six");
            match bad {
                0 => part.segments.clear(),
                1 => part.advance -= 1,
                2 => part.segments[0].avg_logprob = -0.6,
                3 => part.segments[0].end = Duration::from_secs(1),
                _ => part.segments[0].text = " other".repeat(32),
            }
            Ok(part)
        })
        .expect("original");
        assert_eq!(result, original);
    }
}

#[test]
fn requires_agreement_and_rejects_a_copied_passage() {
    let original = piece(300, " One, two!").segments;
    let accepts = |text| recovers(&original, &piece(1200, text).segments);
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
    let accepts = |text| recovers(&original, &piece(1200, text).segments);
    assert!(accepts(" a b c d e h i j k l"));
    assert!(!accepts(" a b c d h i j k l m"));
    assert!(!accepts(" g f e d c b a h i j"));
    assert!(!accepts(" ab cd ef g h i j k l m"));
}

#[test]
fn cancellation_during_recovery_reaches_the_caller() {
    let mut original = piece(300, " one two").segments;
    let result = retry(&mut original, &audio(), |first, frames| {
        if first == 0 {
            Ok(piece(frames, " one two three"))
        } else {
            Err(Error::Cancelled)
        }
    });
    assert!(matches!(result, Err(Error::Cancelled)));
    assert_eq!(original, piece(300, " one two").segments);
}
