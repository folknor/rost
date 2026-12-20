use std::time::Duration;

use rost_whisper::Segment;

use super::*;

const SPEECH: Option<f32> = Some(0.9);
const QUIET: Option<f32> = Some(0.1);

impl Live {
    /// Adds a frame with the probability given, and samples that hold its number.
    fn push_frames(&mut self, probabilities: &[Option<f32>]) {
        for &p in probabilities {
            let number = (self.audio.len() / FRAME_SAMPLES) as f32;
            self.audio.extend([number; FRAME_SAMPLES]);
            self.judged(p);
        }
    }
}

fn live() -> Live {
    Live::new(None, Threshold::default())
}

/// What a scripted model writes: where the job starts and ends, in frames.
fn said(range: &Range<usize>) -> Transcript {
    Transcript {
        segments: vec![Segment {
            start: Duration::ZERO,
            end: Duration::ZERO,
            text: format!(
                " {}-{}",
                range.start / FRAME_SAMPLES,
                range.end / FRAME_SAMPLES
            ),
            no_speech_prob: 0.0,
            avg_logprob: 0.0,
        }],
    }
}

/// Runs every job there is.
fn run_all(live: &mut Live) -> Vec<Range<usize>> {
    let mut ran = Vec::new();
    while let Some(job) = live.job() {
        assert_eq!(job.samples().len(), job.range.len());
        live.apply(&job.range, &said(&job.range));
        ran.push(job.range);
    }
    ran
}

fn frames(range: &Range<usize>) -> (usize, usize) {
    (range.start / FRAME_SAMPLES, range.end / FRAME_SAMPLES)
}

#[test]
fn a_short_recording_is_one_transcription_reused_at_the_end() {
    let mut live = live();
    live.push_frames(&[QUIET; 5]);
    // Nothing is shown before speech.
    assert!(live.job().is_none());
    live.push_frames(&[SPEECH; 20]);
    let ran = run_all(&mut live);
    assert_eq!(ran.iter().map(frames).collect::<Vec<_>>(), [(0, 25)]);
    let snapshot = live.snapshot();
    assert_eq!(
        (snapshot.committed.as_str(), snapshot.tentative.as_str()),
        ("", "0-25")
    );
    assert!(!snapshot.done);
    // Nothing new, nothing to do.
    assert!(live.job().is_none());
    live.end();
    assert!(live.job().is_none());
    assert_eq!(live.text().as_deref(), Some("0-25"));
}

#[test]
fn audio_after_the_last_transcription_is_transcribed_at_the_end() {
    let mut live = live();
    live.push_frames(&[SPEECH; 20]);
    run_all(&mut live);
    live.push_frames(&[QUIET; 3]);
    live.audio.extend([0.5; 100]);
    live.end();
    // Shown until the final text comes.
    assert_eq!(live.snapshot().tentative, "0-20");
    let ran = run_all(&mut live);
    assert_eq!(ran, std::slice::from_ref(&(0..23 * FRAME_SAMPLES + 100)));
    let snapshot = live.snapshot();
    assert!(snapshot.done);
    assert_eq!(
        (snapshot.committed.as_str(), snapshot.tentative.as_str()),
        ("0-23", "")
    );
}

#[test]
fn a_running_job_for_exactly_the_last_piece_is_waited_for() {
    let mut live = live();
    live.push_frames(&[SPEECH; 20]);
    let job = live.job().expect("a job");
    live.end();
    assert!(live.job().is_none());
    live.apply(&job.range, &said(&job.range));
    assert_eq!(live.text().as_deref(), Some("0-20"));

    // One that fails is handed out again.
    let mut live = Live::new(None, Threshold::default());
    live.push_frames(&[SPEECH; 20]);
    let job = live.job().expect("a job");
    live.end();
    live.abandon(&job.range);
    assert_eq!(run_all(&mut live), [job.range]);
}

#[test]
fn twenty_eight_seconds_ending_there_are_one_piece() {
    let mut live = live();
    live.push_frames(&vec![SPEECH; PIECE_FRAMES]);
    live.end();
    let all = 0..PIECE_FRAMES * FRAME_SAMPLES;
    assert_eq!(run_all(&mut live), std::slice::from_ref(&all));
}

#[test]
fn a_full_piece_is_cut_at_its_longest_late_pause_and_committed() {
    let mut probabilities = vec![SPEECH; PIECE_FRAMES + 1];
    probabilities[100..150].fill(QUIET); // too early
    probabilities[400..420].fill(QUIET);
    let mut live = live();
    live.push_frames(&probabilities[..PIECE_FRAMES]);
    run_all(&mut live);
    assert_eq!(live.snapshot().tentative, format!("0-{PIECE_FRAMES}"));
    live.push_frames(&probabilities[PIECE_FRAMES..]);
    // The old text is gone, the cut piece comes first.
    let snapshot = live.snapshot();
    assert_eq!(
        (snapshot.committed.as_str(), snapshot.tentative.as_str()),
        ("", "")
    );
    let ran = run_all(&mut live);
    assert_eq!(
        ran.iter().map(frames).collect::<Vec<_>>(),
        [(0, 410), (410, PIECE_FRAMES + 1)]
    );
    let snapshot = live.snapshot();
    assert_eq!(snapshot.committed, "0-410");
    assert_eq!(snapshot.tentative, format!("410-{}", PIECE_FRAMES + 1));
    live.end();
    // The last transcription covered all of the rest.
    assert!(run_all(&mut live).is_empty());
    assert_eq!(live.text(), Some(format!("0-410 410-{}", PIECE_FRAMES + 1)));
}

#[test]
fn old_results_do_not_come_back() {
    let mut live = live();
    live.push_frames(&[SPEECH; 20]);
    let early = live.job().expect("a job");
    live.push_frames(&[SPEECH; 5]);
    let late = live.job().expect("a job");
    live.apply(&late.range, &said(&late.range));
    live.apply(&early.range, &said(&early.range));
    assert_eq!(live.snapshot().tentative, "0-25");

    // Nor one from before a cut.
    let mut live = Live::new(None, Threshold::default());
    live.push_frames(&vec![SPEECH; PIECE_FRAMES]);
    let before = live.job().expect("a job");
    live.push_frames(&[SPEECH]);
    live.apply(&before.range, &said(&before.range));
    assert_eq!(live.snapshot().tentative, "");
}

#[test]
fn quiet_pieces_are_left_out_and_failed_frames_are_not_quiet() {
    let mut live = live();
    live.push_frames(&vec![QUIET; PIECE_FRAMES + 1]);
    live.push_frames(&[QUIET; 10]);
    live.end();
    assert!(run_all(&mut live).is_empty());
    assert_eq!(live.text().as_deref(), Some(""));

    // Failed frames are kept, but show nothing while speaking.
    let mut live = Live::new(None, Threshold::default());
    live.push_frames(&[QUIET, None, QUIET]);
    assert!(live.job().is_none());
    live.end();
    let all = 0..3 * FRAME_SAMPLES;
    assert_eq!(run_all(&mut live), std::slice::from_ref(&all));
}

#[test]
fn a_cut_piece_waits_for_its_text_before_later_text_is_shown() {
    let mut live = live();
    live.push_frames(&vec![SPEECH; PIECE_FRAMES + 1]);
    let piece = live.job().expect("the cut piece");
    let rest = live.job().expect("the rest");
    live.apply(&rest.range, &said(&rest.range));
    let snapshot = live.snapshot();
    assert_eq!(
        (snapshot.committed.as_str(), snapshot.tentative.as_str()),
        ("", "")
    );
    live.apply(&piece.range, &said(&piece.range));
    let snapshot = live.snapshot();
    assert!(!snapshot.committed.is_empty() && !snapshot.tentative.is_empty());
}

#[test]
fn audio_pushed_in_any_parts_is_divided_the_same() {
    let samples: Vec<f32> = (0..FRAME_SAMPLES * 10 + 7).map(|i| i as f32).collect();
    let mut whole = live();
    whole.push(&samples);
    let mut parts = live();
    for part in samples.chunks(333) {
        parts.push(part);
    }
    assert_eq!(whole.audio, parts.audio);
    assert_eq!(whole.probabilities.len(), 10);
    assert_eq!(parts.probabilities.len(), 10);
}
