use std::time::Duration;

use super::*;
use crate::segmentation::Seal;
use crate::vad::Frames;

/// Frames in a full piece, to index scripted scores with.
const PIECE_FRAMES: usize = crate::segmentation::PIECE_FRAMES.get();
const SPEECH: Score = Score::heard(0.9);
const QUIET: Score = Score::heard(0.1);

fn recording() -> Recording {
    Recording::endpointed(&EndpointOptions {
        // Longer than any pause fed here.
        silence: Duration::from_secs(2),
        ..EndpointOptions::default()
    })
}

/// Feed one probability per frame, cutting as the listener does. Every
/// sample holds its frame's number.
/// Return the pieces that are not quiet.
fn feed(recording: &mut Recording, probabilities: &[Score]) -> Vec<Sealed> {
    let mut pieces = Vec::new();
    for (i, &p) in probabilities.iter().enumerate() {
        let Progress::Continued(cut) =
            recording.push(&[i as f32; FRAME_SAMPLES], p, Heard::default())
        else {
            panic!("unexpected end");
        };
        pieces.extend(cut.filter(|cut| cut.cut_forced().is_some()));
    }
    pieces
}

#[test]
fn cuts_in_the_longest_late_pause_and_loses_nothing() {
    let mut probabilities = vec![SPEECH; 1000];
    probabilities[100..150].fill(QUIET); // longest, but too early
    probabilities[400..420].fill(QUIET);
    probabilities[600..610].fill(QUIET);
    let mut recording = recording();
    let pieces = feed(&mut recording, &probabilities);

    assert_eq!(pieces.len(), 1);
    assert_eq!(pieces[0].kind, Seal::Pause);
    assert_eq!(pieces[0].range, 0..410 * FRAME_SAMPLES);

    let (boundary, rest) = recording.finish(&[1000.0; 5]);
    assert_eq!(rest.kind, Seal::End);
    assert_eq!(rest.range, 410 * FRAME_SAMPLES..1000 * FRAME_SAMPLES + 5);
    let expected: Vec<f32> = (0..1000 * FRAME_SAMPLES + 5)
        .map(|i| (i / FRAME_SAMPLES) as f32)
        .collect();
    assert!(boundary.audio() == expected);
}

#[test]
fn without_a_pause_it_cuts_where_speech_is_least_likely() {
    let mut probabilities = vec![SPEECH; PIECE_FRAMES];
    probabilities[500] = Score::heard(0.2); // one frame is not a pause
    let pieces = feed(&mut recording(), &probabilities);
    assert_eq!(pieces[0].kind, Seal::Forced);
    assert_eq!(pieces[0].range.len(), 501 * FRAME_SAMPLES);
}

#[test]
fn failed_frames_are_kept_and_are_not_a_pause() {
    let mut probabilities = vec![SPEECH; PIECE_FRAMES];
    probabilities[400..450].fill(Score::Failed);
    probabilities[600..605].fill(QUIET);
    let pieces = feed(&mut recording(), &probabilities);
    assert_eq!(pieces[0].range.len(), 602 * FRAME_SAMPLES);

    let mut recording = recording();
    feed(&mut recording, &[QUIET, Score::Failed, QUIET]);
    let (_, rest) = recording.finish(&[]);
    assert_eq!(rest.kind, Seal::End);
    assert_eq!(rest.range.len(), 3 * FRAME_SAMPLES);
}

/// How many frames are left of these after removing the submit word.
fn left_of(parts: &[(Score, usize)]) -> Option<usize> {
    let mut recording = recording();
    let frames: Vec<_> = parts
        .iter()
        .flat_map(|&(p, n)| std::iter::repeat_n(p, n))
        .collect();
    feed(&mut recording, &frames);
    let removed = recording.boundary.remove_last_word();
    removed.then_some(recording.boundary.audio().len() / FRAME_SAMPLES)
}

#[test]
fn the_submit_word_is_what_follows_the_last_clear_pause() {
    let said = [(SPEECH, 50), (QUIET, 10)];
    let left = |word: &[(Score, usize)]| left_of(&[&said, word].concat());
    assert_eq!(left(&[(SPEECH, 30)]), Some(60));
    // Heard a little after it ended, with a breath or a fault in between.
    assert_eq!(
        left(&[(SPEECH, 30), (QUIET, 8), (Score::Failed, 1)]),
        Some(60)
    );
    assert_eq!(
        left(&[(SPEECH, 30), (QUIET, 8), (Score::heard(0.4), 1)]),
        Some(60)
    );
    // A short pause can be inside the word.
    assert_eq!(left(&[(SPEECH, 12), (QUIET, 8), (SPEECH, 20)]), Some(60));
    // Too long for one word.
    assert_eq!(left(&[(SPEECH, 62)]), Some(60));
    assert_eq!(left(&[(SPEECH, 63)]), None);
}

#[test]
fn without_a_clear_pause_the_submit_word_stays() {
    assert_eq!(left_of(&[(SPEECH, 50), (QUIET, 9), (SPEECH, 30)]), None);
    assert_eq!(
        left_of(&[(SPEECH, 50), (Score::Failed, 20), (SPEECH, 30)]),
        None
    );
    assert_eq!(left_of(&[(QUIET, 20)]), None);
    // A word too soft for the VAD, after something dictated.
    let soft = [(SPEECH, 20), (QUIET, 10), (Score::heard(0.4), 20)];
    assert_eq!(left_of(&soft), None);
}

#[test]
fn the_submit_word_can_be_all_there_is() {
    assert_eq!(left_of(&[(SPEECH, 30)]), Some(0));
    assert_eq!(left_of(&[(QUIET, 5), (SPEECH, 30)]), Some(5));
}

/// The end of a recording by a submit word, with a scripted check, and the
/// audio checked, from the quiet before what may go.
fn submitted(
    recording: &mut Recording,
    tail: &[f32],
    verdict: Result<(), WordKept>,
) -> (SubmitWord, Option<(Vec<f32>, usize)>) {
    let submit = Heard {
        submit: true,
        ..Heard::default()
    };
    let mut checked = None;
    let outcome = recording.command(submit, tail, |said| {
        checked = Some((said.audio.clone(), said.start));
        verdict
    });
    let word = recording.submit_word().expect("submitted");
    let removed = matches!(word, SubmitWord::Removed { .. });
    assert_eq!(outcome, Some(Ok(Kept::SubmitWord { removed })));
    (word, checked)
}

#[test]
fn the_same_scores_lose_a_lone_word_and_keep_a_dictated_one() {
    // With the pause in one piece, and with a cut in the middle of it. The run
    // is all that was said, or follows something.
    let early = vec![SPEECH; 40];
    let later = [vec![SPEECH; 50], vec![QUIET; 10], vec![SPEECH; 30]].concat();
    let mut across = vec![SPEECH; PIECE_FRAMES + 10];
    across[PIECE_FRAMES - 30..PIECE_FRAMES - 20].fill(QUIET);
    // Six quiet frames before it are heard too, if there are any. The first
    // of them is on the other side of the cut.
    for (scores, start, open, lead_in) in [
        (early, 0, 0, 0),
        (later, 60, 0, 6),
        (across, PIECE_FRAMES - 20, PIECE_FRAMES - 25, 6),
    ] {
        let start = start * FRAME_SAMPLES;
        let end = scores.len() * FRAME_SAMPLES + 7;
        let tail = [scores.len() as f32; 7];
        for verdict in [
            Ok(()),
            Err(WordKept::HeardWithoutBeginning),
            Err(WordKept::CheckFailed),
        ] {
            let mut recording = recording();
            feed(&mut recording, &scores);
            assert_eq!(recording.boundary.open(), open * FRAME_SAMPLES);
            recording.release_cut();
            assert_eq!(
                recording.boundary.audio().len(),
                (scores.len() - open.saturating_sub(WORD_LEAD_IN.get())) * FRAME_SAMPLES
            );
            let (word, checked) = submitted(&mut recording, &tail, verdict);
            // The check hears all that would go, with the unfinished frame.
            let (audio, said) = checked.expect("a check");
            assert_eq!(said, lead_in * FRAME_SAMPLES);
            let expected: Vec<_> = (start - said..end)
                .map(|i| (i / FRAME_SAMPLES) as f32)
                .collect();
            assert!(audio == expected);
            let left = recording.boundary.len();
            match verdict {
                Ok(()) => {
                    assert_eq!(word, SubmitWord::Removed { start, end });
                    assert_eq!(left, start);
                }
                Err(why) => {
                    assert_eq!(word, SubmitWord::Kept(why));
                    assert_eq!(left, scores.len() * FRAME_SAMPLES);
                }
            }
        }
    }
}

#[test]
fn a_check_can_only_refuse_what_the_pauses_propose() {
    for (scores, why) in [
        (vec![SPEECH; 63], WordKept::NoPause),
        (
            [vec![SPEECH; 50], vec![QUIET; 9], vec![SPEECH; 30]].concat(),
            WordKept::NoPause,
        ),
        // Heard long after it was said, or too soft for the VAD.
        (
            [vec![SPEECH; 20], vec![QUIET; 10]].concat(),
            WordKept::NoSpeech,
        ),
        (vec![QUIET; 20], WordKept::NoSpeech),
    ] {
        let mut recording = recording();
        feed(&mut recording, &scores);
        let (word, checked) = submitted(&mut recording, &[], Ok(()));
        assert_eq!(word, SubmitWord::Kept(why));
        assert!(checked.is_none());
        assert_eq!(
            recording.boundary.audio().len(),
            scores.len() * FRAME_SAMPLES
        );
    }

    // Cancel wins, and nothing is checked.
    let mut recording = recording();
    feed(&mut recording, &[SPEECH; 30]);
    let both = Heard {
        submit: true,
        cancel: true,
        ..Heard::default()
    };
    let outcome = recording.command(both, &[], |_| panic!("checked"));
    assert_eq!(outcome, Some(Err(Dropped::CancelWord)));
    assert_eq!(recording.submit_word(), None);
}

#[test]
fn a_pause_that_was_cut_in_two_still_counts() {
    let word_after = |pause: usize| {
        let mut probabilities = vec![SPEECH; PIECE_FRAMES + 10];
        probabilities[PIECE_FRAMES - 20 - pause..PIECE_FRAMES - 20].fill(QUIET);
        let mut recording = recording();
        assert_eq!(feed(&mut recording, &probabilities).len(), 1);
        recording.boundary.remove_last_word()
    };
    assert!(word_after(10));
    assert!(!word_after(9));

    // Cut in the middle of speech.
    let mut recording = recording();
    let mut probabilities = vec![SPEECH; PIECE_FRAMES];
    probabilities[PIECE_FRAMES - 30] = Score::heard(0.6);
    assert_eq!(feed(&mut recording, &probabilities)[0].kind, Seal::Forced);
    assert!(!recording.boundary.remove_last_word());
}

#[test]
fn quiet_cuts_are_discarded_while_waiting_for_speech() {
    let mut recording = Recording::endpointed(&EndpointOptions {
        no_speech_timeout: Duration::from_secs(90),
        ..EndpointOptions::default()
    });
    assert!(feed(&mut recording, &[QUIET; PIECE_FRAMES * 2]).is_empty());
    assert!(recording.boundary.open() > 0);
    assert!(!recording.qualified());
    assert!(feed(&mut recording, &[SPEECH; 10]).is_empty());
    assert!(recording.qualified());
    assert_eq!(recording.finish(&[]).1.kind, Seal::End);
}

#[test]
fn continuous_speech_ends_at_the_injected_limit() {
    for limit in [31, PIECE_FRAMES] {
        let mut recording = Recording::endpointed(&EndpointOptions {
            max: Frames::new(limit).duration(),
            ..EndpointOptions::default()
        });
        assert!(feed(&mut recording, &vec![SPEECH; limit - 1]).is_empty());
        assert!(matches!(
            recording.push(&[0.0; FRAME_SAMPLES], SPEECH, Heard::default()),
            Progress::Ended(Ok(Kept::Limit))
        ));
        assert_eq!(recording.finish(&[]).1.range, 0..limit * FRAME_SAMPLES);
    }
}

#[test]
fn a_quiet_rest_is_dropped() {
    let mut recording = recording();
    feed(&mut recording, &[QUIET; 50]);
    assert_eq!(recording.finish(&[0.0; 5]).1.kind, Seal::Quiet);
}

#[test]
fn without_endpoint_options_only_the_caller_ends_it() {
    let mut recording = Recording::open_ended(Threshold::default());
    let pieces = feed(&mut recording, &[Score::Failed; PIECE_FRAMES]);
    assert_eq!(pieces.len(), 1);
    // Four frames stay behind, enough for a decode of their own.
    let cut = (PIECE_FRAMES - 4) * FRAME_SAMPLES;
    assert_eq!(cut, 871 * FRAME_SAMPLES);
    assert_eq!(pieces[0].range, 0..cut);
    assert!(!recording.qualified());
    let (_, rest) = recording.finish(&[]);
    assert_eq!(rest.kind, Seal::End);
    assert_eq!(rest.range, cut..PIECE_FRAMES * FRAME_SAMPLES);
}

#[test]
fn one_threshold_decides_speech_and_quiet_for_the_whole_recording() {
    let mut recording = Recording::endpointed(&EndpointOptions {
        threshold: Threshold::new(0.8).expect("threshold"),
        ..EndpointOptions::default()
    });
    feed(&mut recording, &[Score::heard(0.6); 20]);
    assert!(!recording.qualified());
    assert!(recording.boundary.preview(&(0..0)).is_none());
    assert_eq!(recording.finish(&[]).1.kind, Seal::Quiet);
}
