use std::sync::Arc;
use std::time::Duration;

use roest_whisper::{Segment, Transcript};

use super::*;
use crate::audio::SAMPLE_RATE;
use crate::listen::{Heard, Kept, Progress, Recording};
use crate::vad::{FRAME_SAMPLES, FrameBuffer, Score, Threshold};

/// Frames in a full piece, to index scripted scores with.
const PIECE_FRAMES: usize = crate::segmentation::PIECE_FRAMES.get();
/// Silent frames that are kept at the end.
const KEPT: usize = crate::segmentation::KEPT_SILENCE.get();
const SPEECH: Score = Score::heard(0.9);
const QUIET: Score = Score::heard(0.05);
/// Quiet, but not so much that it goes unheard.
const TRACE: Score = Score::heard(0.1);

fn dictation() -> DictationId {
    DictationId::first()
}

/// Three units are called frames or positions: 32 ms here, 10 and 20 ms in the engine.
#[test]
fn detector_boundaries_on_the_whisper_grids() {
    let detector = crate::vad::Frames::ONE;
    assert_eq!(detector.duration(), Duration::from_millis(32));
    let mel = roest_whisper::Frames::whole_in(detector.samples());
    assert_eq!(mel.get(), 3);
    assert_eq!(detector.samples() - mel.samples(), 32);
    let aligned = crate::vad::Frames::new(5);
    let positions = roest_whisper::Positions::new(8);
    assert_eq!(aligned.samples(), positions.samples());
    assert_eq!(aligned.duration(), positions.frames().duration());
}

/// Feed the listener's open-ended recording with scripted scores.
struct Script {
    recording: Recording,
    partial: FrameBuffer,
    text: TextState,
    /// What a listener says that the endpoint still needs.
    silence_left: Option<crate::vad::Frames>,
}

fn live() -> Script {
    Script {
        recording: Recording::open_ended(Threshold::default()),
        partial: FrameBuffer::default(),
        text: TextState::new(dictation(), false, Some(PreviewPolicy::default().agreement)),
        silence_left: None,
    }
}

impl Script {
    fn with_submit_word(mut self) -> Self {
        self.text.with_submit_word();
        self
    }

    fn frame(&mut self, frame: &[f32; FRAME_SAMPLES], score: Score) {
        let Progress::Continued(cut) = self.recording.push(frame, score, Heard::default()) else {
            panic!("unexpected end");
        };
        self.text
            .continued(self.recording.boundary(), cut, self.silence_left);
    }

    fn push_frames(&mut self, probabilities: &[Score]) {
        for &p in probabilities {
            let number = (self.recording.boundary().audio().len() / FRAME_SAMPLES) as f32;
            self.frame(&[number; FRAME_SAMPLES], p);
        }
    }

    fn push(&mut self, mut samples: &[f32]) {
        let mut partial = std::mem::take(&mut self.partial);
        while let Some(frame) = partial.next(&mut samples) {
            self.frame(frame, Score::Failed);
        }
        self.partial = partial;
    }

    fn submit(&mut self) -> bool {
        let heard = Heard {
            submit: true,
            ..Heard::default()
        };
        let Progress::Ended(Ok(Kept::SubmitWord {
            removed: word_removed,
        })) = self.recording.push(&[0.0; FRAME_SAMPLES], SPEECH, heard)
        else {
            panic!("submit must end the recording");
        };
        self.end();
        word_removed
    }

    fn end(&mut self) {
        let piece = self.recording.seal_rest(self.partial.tail());
        self.partial.clear();
        self.text.end(self.recording.boundary(), piece);
    }

    fn job(&mut self) -> Option<Job> {
        let boundary = self.recording.boundary();
        self.text
            .certain_job()
            .or_else(|| self.text.guess(boundary))
    }

    fn snapshot(&mut self) -> Snapshot {
        self.text.changed(self.recording.boundary());
        self.text.shown()
    }

    fn apply(&mut self, job: &Job, transcript: &Transcript) {
        TextState::complete(
            std::iter::once(&mut self.text),
            job.answer(transcript.text()),
        );
    }

    fn fail(&mut self, job: &Job) {
        TextState::complete(std::iter::once(&mut self.text), job.failed());
    }

    /// The final text once it is all there, which takes it.
    fn text(&mut self) -> Option<String> {
        let done = self.recording.boundary().ended() && self.text.has_all_results();
        done.then(|| {
            std::mem::replace(&mut self.text, TextState::new(dictation(), false, None))
                .into_text()
                .0
                .render("[?]")
        })
    }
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
fn run_all(live: &mut Script) -> Vec<Range<usize>> {
    let mut ran = Vec::new();
    while let Some(job) = live.job() {
        assert_eq!(job.samples().len(), job.range().len());
        live.apply(&job, &said(&job.range()));
        ran.push(job.range());
    }
    ran
}

fn frames(range: &Range<usize>) -> (usize, usize) {
    (range.start / FRAME_SAMPLES, range.end / FRAME_SAMPLES)
}

#[test]
fn even_an_exact_preview_is_replaced_by_a_full_decode() {
    let mut live = live();
    live.push_frames(&[QUIET; 5]);
    // Nothing is shown before speech.
    assert!(live.job().is_none());
    live.push_frames(&[SPEECH; 20]);
    let ran = run_all(&mut live);
    assert_eq!(ran.iter().map(frames).collect::<Vec<_>>(), [(0, 25)]);
    let snapshot = live.snapshot();
    assert_eq!(
        (&*snapshot.committed, snapshot.tentative.as_str()),
        ("", "0-25")
    );
    // Nothing new, nothing to do.
    assert!(live.job().is_none());
    live.end();
    let final_job = live.job().expect("full transcription");
    assert!(!final_job.is_preview());
    let mut final_text = said(&final_job.range());
    final_text.segments[0].text = "Hei hei hei".to_owned();
    live.apply(&final_job, &final_text);
    assert_eq!(live.text().as_deref(), Some("Hei hei hei"));
}

#[test]
fn audio_after_the_last_transcription_is_transcribed_at_the_end() {
    let mut live = live();
    live.push_frames(&[SPEECH; 20]);
    run_all(&mut live);
    live.push_frames(&[QUIET; 3]);
    live.push(&[0.5; 100]);
    live.end();
    let ran = run_all(&mut live);
    assert_eq!(ran, std::slice::from_ref(&(0..23 * FRAME_SAMPLES + 100)));
    assert_eq!(live.text().as_deref(), Some("0-23"));
}

#[test]
fn a_late_preview_cannot_complete_or_requeue_the_same_range() {
    let mut live = live();
    live.push_frames(&[SPEECH; 20]);
    let preview = live.job().expect("a preview");
    live.end();
    assert!(preview.cancelled());
    let final_job = live.job().expect("the final");
    assert_eq!(preview.range(), final_job.range());
    live.apply(&preview, &said(&preview.range()));
    live.fail(&preview);
    assert!(live.text().is_none());
    assert!(live.job().is_none());
    live.apply(&final_job, &said(&final_job.range()));
    assert_eq!(live.text().as_deref(), Some("0-20"));
}

#[test]
fn piece_uses_every_whole_frame_that_leaves_the_margin() {
    let limit = crate::transcribe::policy::LONGEST_CLIP;
    assert!(PIECE_FRAMES * FRAME_SAMPLES <= limit);
    assert!((PIECE_FRAMES + 1) * FRAME_SAMPLES > limit);
}

#[test]
fn the_filling_frame_seals_a_piece_even_at_end_of_input() {
    let mut live = live();
    live.push_frames(&vec![SPEECH; PIECE_FRAMES]);
    let cut = live.text.pieces().next().expect("cut on the filling frame");
    live.end();
    assert_eq!(
        run_all(&mut live),
        [cut.clone(), cut.end..PIECE_FRAMES * FRAME_SAMPLES]
    );
}

#[test]
fn a_full_piece_is_cut_at_its_longest_late_pause_and_committed() {
    let mut probabilities = vec![SPEECH; PIECE_FRAMES];
    probabilities[100..150].fill(QUIET); // too early
    probabilities[400..420].fill(QUIET);
    let mut live = live();
    live.push_frames(&probabilities[..PIECE_FRAMES - 1]);
    let candidate = live.job().expect("likely cut");
    assert!(!candidate.is_preview());
    assert_eq!(frames(&candidate.range()), (0, 410));
    live.apply(&candidate, &said(&candidate.range()));
    run_all(&mut live);
    let shown = live.snapshot();
    assert!(shown.committed.is_empty());
    assert!(!shown.tentative.is_empty());
    live.push_frames(&probabilities[PIECE_FRAMES - 1..]);
    // Keep the previous preview until there is a replacement to show.
    assert_eq!(live.snapshot().tentative, shown.tentative);
    let rest = live.job().expect("the rest");
    assert!(rest.is_preview());
    assert_eq!(frames(&rest.range()), (410, 502));
    live.apply(&rest, &said(&rest.range()));
    // Both windows on the right survive. No need to hear all 465 frames again.
    assert_eq!(live.snapshot().tentative, "410-502 502-753 753-874");
    run_all(&mut live);
    assert_eq!(&*live.snapshot().committed, "0-410");
    live.end();
    assert_eq!(
        run_all(&mut live).iter().map(frames).collect::<Vec<_>>(),
        [(410, PIECE_FRAMES)]
    );
    assert_eq!(live.text(), Some(format!("0-410 410-{PIECE_FRAMES}")));
}

#[test]
fn an_unbeatable_pause_does_not_commit_a_short_recording() {
    let mut live = live();
    let mut scores = [SPEECH; PIECE_FRAMES - 19];
    scores[400..420].fill(QUIET);
    live.push_frames(&scores);
    // Even if every remaining frame were quiet, 19 could not tie 20.
    let prediction = live.job().expect("predicted cut");
    assert_eq!(frames(&prediction.range()), (0, 410));
    live.apply(&prediction, &said(&prediction.range()));
    live.end();
    let ran = run_all(&mut live);
    assert_eq!(
        ran.iter().map(frames).collect::<Vec<_>>(),
        [(0, scores.len())]
    );
    assert_eq!(live.text(), Some(format!("0-{}", scores.len())));
}

#[test]
fn a_job_says_what_it_is_for() {
    let mut live = live();
    live.push_frames(&vec![SPEECH; PIECE_FRAMES - 1]);
    let mut told = Vec::new();
    let mut take = |live: &mut Script| {
        let job = live.job().expect("a job");
        let about = job.request().about;
        told.push((about.piece, about.phase));
        job
    };
    let guess = take(&mut live);
    live.fail(&guess);
    take(&mut live);
    live.push_frames(&[SPEECH]);
    // Asked again, now that the cut is known.
    let cut = take(&mut live);
    assert_eq!(cut.range(), guess.range());
    take(&mut live);
    live.end();
    take(&mut live);
    assert_eq!(
        told,
        [
            (0, Phase::Speculative),
            (0, Phase::Preview),
            (0, Phase::Final),
            (1, Phase::Preview),
            (1, Phase::Final),
        ]
    );
}

#[test]
fn a_new_longer_pause_cancels_a_predicted_cut() {
    let mut live = live();
    let mut probabilities = vec![SPEECH; PIECE_FRAMES - 50];
    probabilities[400..410].fill(QUIET);
    live.push_frames(&probabilities);
    let old = live.job().expect("likely cut");
    assert_eq!(frames(&old.range()), (0, 405));
    live.push_frames(&[QUIET; 20]);
    assert!(old.cancelled());
    live.push_frames(&[SPEECH; 31]);
    live.apply(&old, &said(&old.range()));
    live.end();
    let ran = run_all(&mut live);
    assert_eq!(frames(&ran[0]), (0, PIECE_FRAMES - 40));
}

#[test]
fn a_cut_interrupts_previews_but_keeps_a_matching_final_in_flight() {
    let mut live = live();
    live.push_frames(&vec![SPEECH; PIECE_FRAMES - 1]);
    let exact = live.job().expect("candidate");
    let preview = live.job().expect("preview");
    assert!(preview.is_preview());
    live.push_frames(&[SPEECH]);
    assert!(preview.cancelled());
    assert!(!exact.cancelled());
    live.apply(&preview, &said(&preview.range()));
    assert_eq!(live.snapshot().tentative, "");
    live.apply(&exact, &said(&exact.range()));
    assert_eq!(*live.snapshot().committed, *said(&exact.range()).text());
}

#[test]
fn previews_cover_speech_in_order_with_bounded_work() {
    let mut live = live();
    live.push_frames(&[SPEECH; 780]);
    let ran = run_all(&mut live);
    assert!(ran.len() >= 3);
    assert!(ran.iter().all(|r| r.len() <= 10 * SAMPLE_RATE));
    assert!(ran.windows(2).all(|pair| pair[0].end == pair[1].start));
    let snapshot = live.snapshot();
    assert_eq!(snapshot.tentative_range, Some(0..780 * FRAME_SAMPLES));
    assert_eq!(snapshot.tentative.split_whitespace().count(), ran.len());
    live.push_frames(&[SPEECH; 5]);
    let job = live.job().expect("next preview");
    assert!(job.range().start > 0 && job.range().end == 785 * FRAME_SAMPLES);
    live.fail(&job);
    assert!(live.job().is_none());
    live.push_frames(&[SPEECH]);
    let retry = live.job().expect("longer preview");
    live.apply(&job, &said(&job.range()));
    assert_eq!(live.snapshot().tentative, snapshot.tentative);
    live.apply(&retry, &said(&retry.range()));
    assert_eq!(retry.range().start, 780 * FRAME_SAMPLES);
    assert_ne!(live.snapshot().tentative, snapshot.tentative);
    live.end();
    let whole = 0..786 * FRAME_SAMPLES;
    assert_eq!(run_all(&mut live), [whole]);
}

#[test]
fn a_roll_keeps_only_the_confirmed_display_even_if_the_next_window_is_blank() {
    for pause in [true, false] {
        for blank in [false, true] {
            let mut live = live();
            if pause {
                live.push_frames(&[SPEECH; 187]);
                live.push_frames(&[QUIET; 2]);
            } else {
                live.push_frames(&[SPEECH; 249]);
            }
            run_all(&mut live);
            let before = live.snapshot();
            live.push_frames(&[if pause { QUIET } else { SPEECH }]);
            run_all(&mut live);
            assert_eq!(live.snapshot(), before);
            live.push_frames(&[SPEECH; 4]);
            let next = live.job().expect("new window");
            let mut result = said(&next.range());
            if blank {
                result.segments.clear();
            }
            let mut expected = before.tentative;
            crate::transcribe::join(&mut expected, &result.text());
            live.apply(&next, &result);
            assert_eq!(live.snapshot().tentative, expected);
        }
    }
}

#[test]
fn a_blank_roll_keeps_the_prefix_timestamp() {
    let mut live = live();
    live.push_frames(&[SPEECH; 260]);
    run_all(&mut live);
    let before = live.snapshot();
    assert!(!before.tentative.is_empty());

    live.push_frames(&[SPEECH; 16]);
    let job = live.job().expect("rolled preview");
    assert_eq!(job.range().start, 260 * FRAME_SAMPLES);
    let mut blank = said(&job.range());
    blank.segments.clear();
    live.apply(&job, &blank);

    let after = live.snapshot();
    assert_eq!(after.tentative, before.tentative);
    assert_eq!(after.tentative_range, before.tentative_range);
}

#[test]
fn an_empty_first_window_does_not_extend_the_next_preview() {
    let mut live = live();
    live.push_frames(&[SPEECH; 260]);
    let first = live.job().expect("first preview");
    let mut blank = said(&first.range());
    blank.segments.clear();
    live.apply(&first, &blank);
    assert!(live.snapshot().tentative_range.is_none());

    live.push_frames(&[SPEECH; 16]);
    let next = live.job().expect("rolled preview");
    live.apply(&next, &said(&next.range()));
    assert_eq!(live.snapshot().tentative_range, Some(next.range()));
}

#[test]
fn silence_longer_than_a_preview_does_not_hide_new_speech() {
    let mut live = live();
    live.push_frames(&[QUIET; 500]);
    assert!(live.job().is_none());
    live.push_frames(&[SPEECH; 10]);
    let job = live.job().expect("speech");
    assert_eq!(frames(&job.range()), (490, 510));
    live.apply(&job, &said(&job.range()));
    assert_eq!(live.snapshot().tentative_range, Some(job.range()));
}

#[test]
fn a_held_preview_belongs_to_its_piece_even_when_it_skipped_the_start() {
    let mut live = live();
    live.push_frames(&[QUIET; 300]);
    live.push_frames(&[SPEECH; 300]);
    live.push_frames(&[QUIET; 20]);
    live.push_frames(&[SPEECH; 100]);
    run_all(&mut live);
    let expected = Some(290 * FRAME_SAMPLES..720 * FRAME_SAMPLES);
    assert_eq!(live.snapshot().tentative_range, expected);

    live.push_frames(&[SPEECH; PIECE_FRAMES - 720]);
    let cut = live.job().expect("audible cut");
    assert_eq!(frames(&cut.range()), (0, 610));
    assert_eq!(live.snapshot().tentative_range, expected);
    live.apply(&cut, &said(&cut.range()));
    assert_eq!(live.snapshot().tentative_range, expected);
    run_all(&mut live);
    assert_eq!(*live.snapshot().committed, *said(&cut.range()).text());
    assert_eq!(
        live.snapshot().tentative_range,
        Some(610 * FRAME_SAMPLES..PIECE_FRAMES * FRAME_SAMPLES)
    );
}

#[test]
fn submit_candidates_are_used_only_at_the_exact_submit_boundary() {
    for submit in [false, true] {
        let mut live = live().with_submit_word();
        live.push_frames(&[SPEECH; 50]);
        live.push_frames(&[QUIET; KEPT]);
        let preview = live.job().expect("preview");
        assert!(preview.is_preview());
        let candidate = live.job().expect("possible end");
        assert_eq!(frames(&candidate.range()), (0, 50 + KEPT));
        assert!(!candidate.is_preview());
        // It may begin too softly for the detector to be sure.
        live.push_frames(&[Score::heard(0.4), Score::Failed]);
        live.push_frames(&[SPEECH; 10]);
        assert!(!preview.cancelled() && !candidate.cancelled());
        if submit {
            assert!(live.submit());
            assert!(!candidate.cancelled());
            live.apply(&candidate, &said(&candidate.range()));
            assert_eq!(live.text(), Some(format!("0-{}", 50 + KEPT)));
        } else {
            live.end();
            assert!(candidate.cancelled());
            live.apply(&candidate, &said(&candidate.range()));
            run_all(&mut live);
            assert_eq!(live.text(), Some(format!("0-{}", 62 + KEPT)));
        }
    }
}

#[test]
fn a_shorter_gap_can_end_before_a_submit_word_too() {
    let mut live = live().with_submit_word();
    live.push_frames(&[SPEECH; 50]);
    live.push_frames(&[QUIET; 10]);
    let preview = live.job().expect("preview");
    assert!(preview.is_preview());
    // Nothing is certain to be a gap before something follows it.
    assert!(live.job().is_none());
    live.push_frames(&[SPEECH]);
    // It is short, and what it shows is no less true for a gap in the speech.
    assert!(!preview.cancelled());
    let candidate = live.job().expect("possible submit");
    assert_eq!(frames(&candidate.range()), (0, 60));
    live.push_frames(&[SPEECH; 11]);
    assert!(live.submit());
    assert!(!candidate.cancelled());
    live.apply(&candidate, &said(&candidate.range()));
    assert_eq!(live.text().as_deref(), Some("0-60"));
}

#[test]
fn a_pause_is_transcribed_before_anyone_knows_that_it_is_the_end() {
    let end = 50 + KEPT;
    for previews in [None, Some(PreviewPolicy::default().agreement)] {
        for submit in [false, true] {
            let mut live = live();
            live.text = TextState::new(dictation(), submit, previews);
            live.push_frames(&[SPEECH; 50]);
            live.push_frames(&[QUIET; KEPT - 1]);
            assert!(run_all(&mut live).len() == usize::from(previews.is_some()));
            live.push_frames(&[QUIET]);
            let guess = live.job().expect("the possible end");
            assert_eq!(guess.request().about.phase, Phase::Speculative);
            assert_eq!(frames(&guess.range()), (0, end));
            // Neither more quiet nor less than a frame at the end changes it, and there
            // is nothing new to show.
            live.push_frames(&[QUIET; 100]);
            live.push(&[0.5; FRAME_SAMPLES - 1]);
            assert!(live.job().is_none());
            assert!(live.snapshot().committed.is_empty());
            live.end();
            assert!(!guess.cancelled());
            live.apply(&guess, &said(&guess.range()));
            assert!(live.job().is_none());
            assert_eq!(live.text(), Some(format!("0-{end}")));
        }
    }
}

#[test]
fn the_text_does_not_depend_on_whether_a_pause_was_transcribed_in_time() {
    let end = (50 + KEPT) * FRAME_SAMPLES;
    for (quiet, tail, end) in [
        (KEPT - 1, 0, end - FRAME_SAMPLES),
        (KEPT - 1, 7, end - FRAME_SAMPLES + 7),
        (KEPT, 0, end),
        (KEPT, 7, end),
        (KEPT + 51, 7, end),
    ] {
        let mut live = live();
        live.push_frames(&[SPEECH; 50]);
        live.push_frames(&vec![QUIET; quiet]);
        live.push(&vec![0.5; tail]);
        live.end();
        assert_eq!(run_all(&mut live), std::slice::from_ref(&(0..end)));
    }
}

#[test]
fn even_a_trace_of_speech_ends_a_pause() {
    for sound in [SPEECH, Score::heard(0.4), TRACE, Score::Failed] {
        let mut live = live();
        live.push_frames(&[SPEECH; 50]);
        live.push_frames(&[QUIET; 40]);
        assert!(live.job().expect("preview").is_preview());
        let old = live.job().expect("the possible end");
        live.push_frames(&[sound]);
        assert!(old.cancelled());
        live.push_frames(&[QUIET; 40]);
        live.end();
        let last = live.job().expect("final").range();
        assert_eq!(frames(&last), (0, 91 + KEPT));
    }
}

#[test]
fn a_possible_submit_word_keeps_the_final_before_it_for_as_long_as_a_word() {
    let mut live = live().with_submit_word();
    live.push_frames(&[SPEECH; 50]);
    live.push_frames(&[QUIET; KEPT]);
    assert!(live.job().expect("preview").is_preview());
    let before = live.job().expect("the possible end");
    live.push_frames(&[SPEECH; 62]);
    assert!(!before.cancelled());
    live.push_frames(&[SPEECH]);
    assert!(before.cancelled());
}

#[test]
fn a_trace_in_the_gap_before_a_submit_word_is_kept_with_what_was_said() {
    for gap in [
        [vec![QUIET; 40], vec![TRACE], vec![QUIET; 5]].concat(),
        [vec![QUIET; 5], vec![TRACE], vec![QUIET; 40]].concat(),
    ] {
        let trace = 50 + gap.iter().position(|&p| p == TRACE).expect("a trace") + 1;
        for submit in [false, true] {
            let mut live = live().with_submit_word();
            live.push_frames(&[SPEECH; 50]);
            live.push_frames(&gap);
            live.push_frames(&[SPEECH; 10]);
            let end = if submit {
                assert!(live.submit());
                96.min(trace + KEPT)
            } else {
                live.end();
                106
            };
            let last = run_all(&mut live).pop().expect("final");
            assert_eq!(frames(&last), (0, end));
        }
    }
}

#[test]
fn a_noise_starts_no_final_before_the_end() {
    let mut live = live();
    live.push_frames(&[Score::heard(0.4); 20]);
    live.push_frames(&[QUIET; 40]);
    assert!(live.job().is_none());
    live.end();
    let last = live.job().expect("final").range();
    assert_eq!(frames(&last), (0, 20 + KEPT));
}

#[test]
fn a_piece_that_fills_up_in_a_pause_is_cut_where_it_always_was() {
    let live = |before: &[Score], speech: usize| {
        let mut live = live();
        live.push_frames(before);
        live.push_frames(&vec![SPEECH; speech]);
        live.push_frames(&vec![QUIET; PIECE_FRAMES - before.len() - speech - 1]);
        assert!(live.job().expect("preview").is_preview());
        let guess = live.job().expect("the possible end");
        assert_eq!(frames(&guess.range()), (0, before.len() + speech + KEPT));
        live.push_frames(&[QUIET]);
        assert!(guess.cancelled());
        live
    };
    let cut = |live: &Script| live.recording.boundary().open() / FRAME_SAMPLES;
    // In the middle of this pause, and what is left of it is quiet.
    let mut only = live(&[], PIECE_FRAMES - 60);
    assert_eq!(cut(&only), PIECE_FRAMES - 30);
    only.end();
    run_all(&mut only);
    assert_eq!(only.text(), Some(format!("0-{}", PIECE_FRAMES - 30)));
    // In a longer one further back.
    let earlier = [vec![SPEECH; 400], vec![QUIET; 50]].concat();
    assert_eq!(cut(&live(&earlier, PIECE_FRAMES - 450 - 45)), 425);
}

#[test]
fn a_pause_shows_the_correction_that_no_later_guess_can_confirm() {
    let answer = |live: &mut Script, text: &str| {
        let job = live.job().expect("preview");
        assert!(job.is_preview());
        let mut result = said(&job.range());
        result.segments[0].text = text.to_owned();
        live.apply(&job, &result);
    };
    let shown = |live: &mut Script| {
        let shown = live.snapshot();
        let range = shown.tentative_range.expect("visible");
        (shown.tentative, frames(&range).1)
    };
    let mut live = live();
    live.push_frames(&[SPEECH; 186]);
    answer(&mut live, "vi såg");
    live.push_frames(&[QUIET; 5]);
    answer(&mut live, "vi så");
    live.push_frames(&[QUIET; KEPT - 6]);
    // The window is so long that the next one starts in the pause, without speech.
    assert!(live.job().is_none());
    assert_eq!(shown(&mut live), ("vi såg".into(), 186));
    live.push_frames(&[QUIET]);
    // What is shown covers what was heard, not all of the pause.
    let first = 191;
    assert_eq!(shown(&mut live), ("vi så".into(), first));

    // No text is a correction too.
    live.push_frames(&[SPEECH; 50]);
    answer(&mut live, "og");
    live.push_frames(&[QUIET; 3]);
    answer(&mut live, "");
    live.push_frames(&[QUIET; KEPT - 4]);
    assert_eq!(shown(&mut live).0, "vi så og");
    live.push_frames(&[QUIET]);
    assert_eq!(shown(&mut live), ("vi så".into(), first));
}

#[test]
fn a_preview_goes_before_the_final_of_a_pause_only_for_words_no_preview_has_heard() {
    for (heard, fails) in [(true, false), (false, false), (false, true)] {
        let mut live = live();
        live.push_frames(&[SPEECH; 50]);
        if heard {
            live.push_frames(&[QUIET]);
        }
        let running = live.job().expect("preview");
        live.push_frames(&[SPEECH; 5][..usize::from(!heard) * 5]);
        live.push_frames(&[QUIET; KEPT]);
        // It may be what shows the last words.
        assert!(!running.cancelled());
        live.apply(&running, &said(&running.range()));
        if !heard {
            let preview = live.job().expect("the last words");
            assert!(preview.is_preview());
            assert_eq!(frames(&preview.range()), (0, 55 + KEPT));
            if fails {
                live.fail(&preview);
            } else {
                live.apply(&preview, &said(&preview.range()));
            }
        }
        assert!(!live.job().expect("the possible end").is_preview());
        assert!(live.job().is_none());
    }
}

#[test]
fn a_slow_worker_shows_one_window_and_then_begins_the_final_of_a_pause() {
    let mut live = live();
    live.push_frames(&[SPEECH; 700]);
    live.push_frames(&[QUIET; KEPT]);
    let phases: Vec<_> = std::iter::from_fn(|| {
        let job = live.job()?;
        live.apply(&job, &said(&job.range()));
        Some(job.request().about.phase)
    })
    .collect();
    assert_eq!(phases, [Phase::Preview, Phase::Speculative]);
    let snapshot = live.snapshot();
    assert_eq!(snapshot.tentative, "0-737");
    assert!(snapshot.committed.is_empty());
    assert_eq!(snapshot.tentative_range, Some(0..737 * FRAME_SAMPLES));
}

#[test]
fn a_gap_before_the_cut_does_not_lose_the_predicted_cut() {
    let mut live = live().with_submit_word();
    live.push_frames(&[SPEECH; 400]);
    live.push_frames(&[QUIET; 20]);
    live.push_frames(&[SPEECH; PIECE_FRAMES - 420 - 50]);
    let cut = live.job().expect("the likely cut");
    assert_eq!(frames(&cut.range()), (0, 410));
    live.push_frames(&[QUIET; 10]);
    live.push_frames(&[SPEECH; 5]);
    // The submit word may have begun, but the search for the cut goes on.
    assert!(!cut.cancelled());
    live.apply(&cut, &said(&cut.range()));
    assert!(live.job().expect("the screen has its turn").is_preview());
    let end = live.job().expect("the possible end");
    assert_eq!(frames(&end.range()), (0, PIECE_FRAMES - 40));
    live.push_frames(&[SPEECH; 35]);
    assert!(end.cancelled());
    // The piece is cut and has its text already.
    assert_eq!(&*live.snapshot().committed, "0-410");
    assert_eq!(live.job().expect("the rest").request().about.piece, 1);
}

#[test]
fn a_cut_goes_before_a_possible_submit_word() {
    let mut live = live().with_submit_word();
    live.push_frames(&[SPEECH; 400]);
    live.push_frames(&[QUIET; 20]);
    live.push_frames(&[SPEECH; PIECE_FRAMES - 420 - 50]);
    live.push_frames(&[QUIET; 10]);
    live.push_frames(&[SPEECH; 5]);
    let ends = [(); 3].map(|()| {
        let job = live.job().expect("a job");
        (job.is_preview(), frames(&job.range()).1)
    });
    assert_eq!(ends[0], (false, 410));
    assert!(ends[1].0);
    assert_eq!(ends[2], (false, PIECE_FRAMES - 40));
}

/// The middle of a pause of 74 frames is where its silence is long enough for an end.
#[test]
fn the_final_of_a_pause_that_was_not_the_end_can_be_that_of_the_cut() {
    for fails in [false, true] {
        let mut live = live();
        live.push_frames(&[SPEECH; 600]);
        live.push_frames(&[QUIET; 2 * KEPT]);
        assert!(live.job().expect("preview").is_preview());
        let end = live.job().expect("the possible end");
        assert_eq!(frames(&end.range()), (0, 600 + KEPT));
        if fails {
            live.fail(&end);
        } else {
            live.apply(&end, &said(&end.range()));
        }
        live.push_frames(&[SPEECH; PIECE_FRAMES - 600 - 2 * KEPT - 1]);
        // Neither the text nor the failure is asked for again on a guess.
        while let Some(job) = live.job() {
            assert!(job.is_preview());
            live.apply(&job, &said(&job.range()));
        }
        live.push_frames(&[SPEECH]);
        let cut = live.text.pieces().next().expect("cut");
        assert_eq!(cut, end.range());
        let next = live.job().expect("a job");
        // Only the cut makes a failure worth another try.
        assert_eq!(next.is_preview(), !fails);
        if fails {
            assert_eq!(next.range(), cut);
        } else {
            assert_eq!(&*live.snapshot().committed, "0-637");
        }
    }
}

#[test]
fn one_range_that_can_be_the_end_and_the_cut_is_searched_once() {
    let mut live = live().with_submit_word();
    live.push_frames(&[SPEECH; 740]);
    live.push_frames(&[QUIET; 2 * KEPT]);
    live.push_frames(&[SPEECH; 2]);
    let finals = std::iter::from_fn(|| live.job()).filter(|job| !job.is_preview());
    let finals: Vec<_> = finals.map(|job| frames(&job.range())).collect();
    assert_eq!(finals, [(0, 740 + KEPT)]);
}

#[test]
fn only_an_end_that_comes_before_the_cut_interrupts_its_search() {
    // The silence that is left once the pause can be the end.
    let left = 62 - KEPT;
    // How far the piece is then, so that it fills up just after the end, with it or just before.
    for (short, interrupts) in [(left + 1, true), (left, true), (left - 1, false)] {
        let mut live = live();
        live.push_frames(&[SPEECH; 400]);
        live.push_frames(&[QUIET; 60]);
        live.push_frames(&vec![SPEECH; PIECE_FRAMES - 460 - KEPT - short]);
        live.silence_left = Some(crate::vad::Frames::new(left + 1));
        live.push_frames(&[QUIET; KEPT - 1]);
        let cut = live.job().expect("the likely cut");
        assert_eq!(frames(&cut.range()), (0, 430));
        assert!(live.job().expect("preview").is_preview());
        live.silence_left = Some(crate::vad::Frames::new(left));
        live.push_frames(&[QUIET]);
        assert_eq!(cut.cancelled(), interrupts, "{short} frames short");
        let next = live.job().expect("the possible end");
        assert_eq!(frames(&next.range()), (0, PIECE_FRAMES - short));
        // An answer to what was interrupted comes too late, and it can be asked for again.
        live.apply(&cut, &said(&cut.range()));
        let again = live.job().map(|job| frames(&job.range()));
        assert_eq!(again, interrupts.then_some((0, 430)));
    }
}

/// The piece fills up one frame before the silence would end the recording.
#[test]
fn one_preview_goes_before_both_finals_of_a_pause() {
    let mut live = live();
    live.push_frames(&[SPEECH; 400]);
    live.push_frames(&[QUIET; 60]);
    live.push_frames(&[SPEECH; PIECE_FRAMES - 460 - KEPT - 24]);
    live.silence_left = Some(crate::vad::Frames::new(25));
    live.push_frames(&[QUIET; KEPT]);
    let jobs = [(); 3].map(|()| {
        let job = live.job().expect("a job");
        live.apply(&job, &said(&job.range()));
        (!job.is_preview()).then(|| frames(&job.range()).1)
    });
    assert_eq!(jobs, [None, Some(430), Some(PIECE_FRAMES - 24)]);
    assert!(live.job().is_none());
    assert_eq!(live.snapshot().tentative, "0-851");
}

#[test]
fn a_preview_that_ran_anyway_is_not_owed_again() {
    let mut live = live();
    live.push_frames(&[SPEECH; 780]);
    live.push_frames(&[QUIET; KEPT]);
    let phases = [(); 3].map(|()| {
        let job = live.job().expect("a job");
        if job.is_preview() {
            live.apply(&job, &said(&job.range()));
        } else {
            // A failed search leaves catch-up to the previews.
            live.fail(&job);
        }
        job.request().about.phase
    });
    assert_eq!(phases, [Phase::Preview, Phase::Speculative, Phase::Preview]);
    live.push_frames(&[SPEECH]);
    let cut = live.job().expect("the likely cut");
    assert!(!cut.is_preview());
    assert_eq!(frames(&cut.range()), (0, 780 + KEPT / 2));
}

#[test]
fn speech_with_many_gaps_cannot_keep_previews_from_starting() {
    let mut live = live().with_submit_word();
    live.push_frames(&[SPEECH; 50]);
    let first = live.job().expect("preview");
    live.apply(&first, &said(&first.range()));
    let mut previews = 0;
    for _ in 0..6 {
        // The owner makes no guess before the chunk is over, and then another end is possible.
        live.push_frames(&[QUIET; 10]);
        live.push_frames(&[SPEECH; 12]);
        let job = live.job().expect("a job");
        if job.is_preview() {
            previews += 1;
            live.apply(&job, &said(&job.range()));
        }
    }
    assert_eq!(previews, 3);
}

#[test]
fn quiet_pieces_are_left_out_even_with_traces_on_both_sides_of_a_cut() {
    for score in [QUIET, TRACE, Score::heard(0.349)] {
        let mut live = live();
        live.push_frames(&[score; PIECE_FRAMES]);
        assert!(live.recording.boundary().open() > 0);
        assert!(live.job().is_none());
        live.end();
        assert!(run_all(&mut live).is_empty());
        assert_eq!(live.text().as_deref(), Some(""));
    }
}

#[test]
fn uncertain_or_failed_frames_warrant_a_final_but_no_preview() {
    for score in [Score::heard(0.4), Score::Failed] {
        let mut live = live();
        live.push_frames(&[score; 20]);
        assert!(live.job().is_none());
        live.end();
        let all = 0..20 * FRAME_SAMPLES;
        assert_eq!(run_all(&mut live), std::slice::from_ref(&all));
    }
}

#[test]
fn a_cut_before_speech_is_kept_for_the_final_and_shown_only_after_speech() {
    for score in [Score::heard(0.35), Score::Failed] {
        for previews in [None, Some(PreviewPolicy::default().agreement)] {
            for speech in [false, true] {
                let mut live = live();
                live.text = TextState::new(dictation(), false, previews);
                live.push_frames(&[score; PIECE_FRAMES]);
                let cut = live.job().expect("audible cut");
                assert!(!cut.is_preview());
                live.apply(&cut, &said(&cut.range()));
                assert_eq!(live.snapshot(), Snapshot::default());
                if speech {
                    live.push_frames(&[SPEECH]);
                    assert_eq!(live.snapshot().committed_range, Some(cut.range()));
                }
                live.end();
                let rest = live.job().expect("audible rest");
                live.apply(&rest, &said(&rest.range()));
                let expected = format!(
                    "{} {}",
                    said(&cut.range()).text(),
                    said(&rest.range()).text()
                );
                assert_eq!(live.text(), Some(expected));
            }
        }
    }
}

#[test]
fn a_preview_rolls_at_six_seconds_only_after_a_clear_pause() {
    for (len, last, expected_start) in [
        (187, QUIET, 0),
        (188, QUIET, 188),
        (188, Score::Failed, 0),
        (188, Score::heard(0.4), 0),
    ] {
        let mut live = live();
        live.push_frames(&vec![SPEECH; len - 3]);
        live.push_frames(&[QUIET, QUIET, last]);
        run_all(&mut live);
        live.push_frames(&[SPEECH; 5]);
        let job = live.job().expect("new speech");
        assert_eq!(frames(&job.range()), (expected_start, len + 5));
    }
}

#[test]
fn a_cut_piece_waits_for_its_text_before_later_text_is_shown() {
    let mut live = live();
    live.push_frames(&vec![SPEECH; PIECE_FRAMES + 1]);
    let piece = live.job().expect("the cut piece");
    let rest = live.job().expect("the rest");
    live.apply(&rest, &said(&rest.range()));
    let snapshot = live.snapshot();
    assert_eq!(
        (&*snapshot.committed, snapshot.tentative.as_str()),
        ("", "")
    );
    live.apply(&piece, &said(&piece.range()));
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
    for mut live in [whole, parts] {
        assert_eq!(live.recording.boundary().audio().len(), 10 * FRAME_SAMPLES);
        live.end();
        assert_eq!(live.job().expect("whole recording").samples(), samples);
    }
}

#[test]
fn a_partial_frame_after_a_cut_extends_the_rest() {
    let mut live = live();
    live.push_frames(&vec![SPEECH; PIECE_FRAMES]);
    live.push(&[0.25; FRAME_SAMPLES - 1]);
    let cut = live.text.pieces().next().expect("already cut");
    live.end();
    let len = (PIECE_FRAMES + 1) * FRAME_SAMPLES - 1;
    assert_eq!(run_all(&mut live), [cut.clone(), cut.end..len]);
}

#[test]
fn even_the_latest_cut_leaves_a_window_and_keeps_the_partial_frame() {
    for remaining in 0..=4 {
        let mut scores = [SPEECH; PIECE_FRAMES];
        scores[PIECE_FRAMES - 5] = Score::heard(0.8);
        scores[PIECE_FRAMES - 1 - remaining] = Score::heard(0.7);
        let mut live = live();
        live.push_frames(&scores);
        let tail = [0.25; FRAME_SAMPLES - 1];
        live.push(&tail);
        live.end();
        let cut = live.job().expect("cut");
        let rest = live.job().expect("rest");
        let at = (PIECE_FRAMES - 4) * FRAME_SAMPLES;
        assert_eq!(cut.range(), 0..at);
        assert_eq!(rest.range(), at..PIECE_FRAMES * FRAME_SAMPLES + tail.len());
        assert!(rest.samples().ends_with(&tail));
    }
}

#[test]
#[ignore = "needs models/stt/nb-whisper-small-q5_0.bin"]
fn short_audible_finals_start_a_whisper_window() {
    use roest_whisper::{Cancel, Engine, EngineOptions};

    use crate::transcribe::{Cleaner, policy::Policy};

    let model = crate::fixtures::model_dir("ROST_TEST_STT_MODEL_DIR", "stt")
        .join("nb-whisper-small-q5_0.bin");
    let engine = Engine::load(&model, &EngineOptions::default()).expect("model");
    let cleaner = Cleaner::new(&engine, Policy::default().options()).expect("options");
    for frames in [1, 2, 3, PIECE_FRAMES] {
        let mut live = live();
        if frames == PIECE_FRAMES {
            let mut scores = [SPEECH; PIECE_FRAMES];
            scores[PIECE_FRAMES - 5] = Score::heard(0.8);
            scores[PIECE_FRAMES - 4] = Score::heard(0.7);
            for score in scores {
                live.frame(&[0.1; FRAME_SAMPLES], score);
            }
            let cut = live.job().expect("cut");
            live.apply(&cut, &said(&cut.range()));
        } else {
            for _ in 0..frames {
                live.frame(&[0.1; FRAME_SAMPLES], SPEECH);
            }
        }
        live.end();
        let Job::Final(request) = live.job().expect("audible final") else {
            panic!("unexpected preview");
        };
        assert_eq!(request.range.len(), frames.min(4) * FRAME_SAMPLES);
        let cleaned = cleaner
            .transcribe_growing(
                &engine,
                &request.clip,
                request.range.len(),
                Cancel::never(),
                &mut |_| {},
            )
            .expect("decode");
        assert!(cleaned.work.windows > 0);
    }
}

#[test]
fn a_second_possible_submit_word_supersedes_the_first() {
    let mut live = live().with_submit_word();
    live.push_frames(&[SPEECH; 50]);
    live.push_frames(&[QUIET; 10]);
    live.push_frames(&[SPEECH; 20]);
    let old = live.job().expect("possible submit");
    live.push_frames(&[QUIET; 10]);
    assert!(old.cancelled());
    live.push_frames(&[SPEECH; 15]);
    assert!(live.job().expect("the screen has its turn").is_preview());
    let new = live.job().expect("later possible submit");
    live.apply(&new, &said(&new.range()));
    live.apply(&old, &said(&old.range()));
    assert!(live.submit());
    assert_eq!(live.text().as_deref(), Some("0-90"));
}

#[test]
fn an_uncertain_submit_keeps_all_the_audio() {
    let mut live = live().with_submit_word();
    live.push_frames(&[SPEECH; 50]);
    live.push_frames(&[QUIET; 9]);
    live.push_frames(&[SPEECH; 19]);
    assert!(!live.submit());
    run_all(&mut live);
    assert_eq!(live.text().as_deref(), Some("0-79"));
}

#[test]
fn a_preview_from_another_recording_cannot_supply_even_an_identical_range() {
    let (mut first, mut second) = (live(), live());
    first.push_frames(&[SPEECH; 20]);
    second.push_frames(&[SPEECH; 20]);
    let job = first.job().expect("first");
    let other = second.job().expect("second");
    assert_eq!(job.range(), other.range());
    second.apply(&job, &said(&job.range()));
    assert!(second.snapshot().tentative.is_empty());
    assert!(!other.cancelled());
    drop(first);
    assert!(job.cancelled());
}

#[test]
fn agreement_changes_only_when_corrections_appear() {
    use crate::vad::Frames;

    for (wait, shown) in [
        (None, ["", "", ""]),
        (Some(Frames::ZERO), ["0-4", "0-5", "0-6"]),
        (Some(Frames::new(2)), ["0-4", "0-4", "0-6"]),
        (Some(Frames::new(usize::MAX)), ["0-4", "0-4", "0-4"]),
    ] {
        let mut live = live();
        live.text = TextState::new(dictation(), false, wait);
        for (count, expected) in [4, 1, 1].into_iter().zip(shown) {
            live.push_frames(&vec![SPEECH; count]);
            assert_eq!(run_all(&mut live).len(), usize::from(wait.is_some()));
            assert_eq!(live.snapshot().tentative, expected);
        }
        live.end();
        run_all(&mut live);
        assert_eq!(live.text().as_deref(), Some("0-6"));
    }
}

#[test]
fn a_fast_revision_waits_for_a_whole_word_and_never_becomes_final() {
    let mut live = live();
    let update = |live: &mut Script, count, text: &str| {
        live.push_frames(&vec![SPEECH; count]);
        let job = live.job().expect("preview");
        let mut result = said(&job.range());
        result.segments[0].text = text.to_owned();
        live.apply(&job, &result);
        let snapshot = live.snapshot();
        assert!(snapshot.committed.is_empty());
        (
            snapshot.tentative,
            frames(&snapshot.tentative_range.expect("visible")).1,
        )
    };
    assert_eq!(update(&mut live, 10, "vi"), ("vi".into(), 10));
    assert_eq!(update(&mut live, 1, "vi så"), ("vi".into(), 10));
    assert_eq!(update(&mut live, 1, "vi såg"), ("vi".into(), 10));
    assert_eq!(update(&mut live, 1, "vi såg to"), ("vi såg".into(), 12));
    assert_eq!(update(&mut live, 1, "vi såg to"), ("vi såg to".into(), 13));
    assert_eq!(update(&mut live, 8, "ny ny"), ("ny ny".into(), 22));
    assert_eq!(update(&mut live, 1, "x"), ("ny ny".into(), 22));
    live.end();
    assert!(live.text().is_none());
    run_all(&mut live);
    assert_eq!(live.text().as_deref(), Some("0-23"));
}

#[test]
fn previews_of_one_window_share_the_clip_that_remembers_them() {
    let clip = |job: Job| {
        let (Job::Preview(request) | Job::Final(request)) = job;
        Arc::as_ptr(&request.clip)
    };
    let mut live = live();
    live.push_frames(&[SPEECH; 8]);
    let first = live.job().expect("preview");
    let start = first.range().start;
    live.apply(&first, &said(&first.range()));
    // The worker is done with a job before the next one is made.
    let kept = clip(first);
    live.push_frames(&[SPEECH; 250]);
    let next = live.job().expect("same window");
    assert_eq!(next.range().start, start);
    live.apply(&next, &said(&next.range()));
    assert_eq!(clip(next), kept);
    live.push_frames(&[SPEECH; 8]);
    let rolled = live.job().expect("another window");
    assert!(rolled.is_preview());
    assert_ne!(rolled.range().start, start);
    assert_ne!(clip(rolled), kept);
}

#[test]
fn a_recording_shorter_than_one_frame_has_no_job_without_a_detector() {
    let mut live = live();
    live.push(&[0.25; FRAME_SAMPLES - 1]);
    live.end();
    assert!(live.job().is_none());
    assert_eq!(live.text().as_deref(), Some(""));
}

#[test]
fn a_quiet_cut_keeps_the_preview_until_the_remaining_speech_is_replaced() {
    // A preview without words covers the speech as well.
    for blank in [false, true] {
        let mut live = live();
        live.push_frames(&[QUIET; 640]);
        live.push_frames(&[SPEECH; PIECE_FRAMES - 641]);
        run_all(&mut live);
        let before = live.snapshot();
        assert!(!before.tentative.is_empty());

        live.push_frames(&[SPEECH]);
        assert_eq!(live.recording.boundary().open(), 320 * FRAME_SAMPLES);
        assert!(live.text.pieces().next().is_none());
        let held = live.snapshot();
        assert_eq!(held.tentative, before.tentative);
        assert_eq!(held.tentative_range, before.tentative_range);

        // The growing window survived the quiet cut, agreement wait included.
        live.push_frames(&[SPEECH; 7]);
        let replacement = live.job().expect("the speech after the quiet cut");
        assert!(replacement.is_preview());
        let mut result = said(&replacement.range());
        if blank {
            result.segments.clear();
        }
        live.apply(&replacement, &result);
        assert_eq!(live.snapshot().tentative, result.text());
        live.end();
        let speech = 320 * FRAME_SAMPLES..(PIECE_FRAMES + 7) * FRAME_SAMPLES;
        assert_eq!(run_all(&mut live), std::slice::from_ref(&speech));
    }
}

#[test]
fn completing_a_request_does_not_revoke_it() {
    let mut live = live();
    live.push_frames(&[SPEECH; 20]);
    let preview = live.job().expect("preview");
    live.apply(&preview, &said(&preview.range()));
    live.end();
    let piece = live.job().expect("final");
    live.apply(&piece, &said(&piece.range()));
    drop(live);
    assert!(!preview.cancelled());
    assert!(!piece.cancelled());
}

#[test]
fn a_second_cut_cannot_publish_a_partial_replacement() {
    let mut live = live();
    live.push_frames(&[SPEECH; 800]);
    run_all(&mut live);
    let published = live.snapshot();
    assert_eq!(published.tentative_range, Some(0..800 * FRAME_SAMPLES));

    live.push_frames(&[SPEECH; PIECE_FRAMES - 800]);
    let first = live.job().expect("first cut");
    live.apply(&first, &said(&first.range()));
    let partial = live.job().expect("part of the remaining speech");
    assert!(partial.is_preview());
    assert!(partial.range().end < 800 * FRAME_SAMPLES);
    assert_eq!(live.snapshot(), published);

    live.push_frames(&vec![SPEECH; first.range().len() / FRAME_SAMPLES]);
    assert!(partial.cancelled());
    live.apply(&partial, &said(&partial.range()));
    let second = live.job().expect("second cut");
    assert!(!second.is_preview());
    assert_eq!(live.snapshot(), published);
    live.apply(&second, &said(&second.range()));
    assert_eq!(live.snapshot(), published);
    run_all(&mut live);
    let replacement = live.snapshot();
    assert_eq!(replacement.committed_range, Some(second.range()));
    let range = replacement.tentative_range.expect("remaining speech");
    assert_eq!(range.start, second.range().end);
}

#[test]
fn a_failed_catch_up_window_is_passed_over_and_never_repeated() {
    let mut live = live();
    live.push_frames(&[SPEECH; 500]);
    let preview = live.job().expect("bounded preview");
    live.push_frames(&[SPEECH; 10]);
    live.fail(&preview);
    let next = live.job().expect("the speech after it");
    // No words of our own in the text, only where some are missing.
    let gap = live.snapshot();
    assert_eq!(
        (gap.tentative.as_str(), &gap.tentative_gaps[..]),
        ("", &[0][..])
    );
    assert_eq!(gap.tentative_with("[?]"), "[?]");
    assert!(gap.changed_from(None));
    assert_eq!(next.range(), preview.range().end..510 * FRAME_SAMPLES);
    // This one ends with the audio, so it waits for more. Neither comes back.
    live.fail(&next);
    assert!(live.job().is_none());
    live.push_frames(&[SPEECH]);
    let longer = live.job().expect("a longer window");
    assert_eq!(longer.range(), next.range().start..511 * FRAME_SAMPLES);
    live.apply(&longer, &said(&longer.range()));
    let shown = live.snapshot();
    let words = said(&longer.range()).text();
    assert_eq!(shown.tentative, words);
    assert_eq!(shown.tentative_with("[?]"), format!("[?] {words}"));
    assert_eq!(shown.tentative_range, Some(0..longer.range().end));
    live.push_frames(&[SPEECH; PIECE_FRAMES - 511]);
    let cut = live.job().expect("cut takes priority");
    assert!(!cut.is_preview());
    live.apply(&cut, &said(&cut.range()));
    // The cut falls inside the shown text, so the display holds it, gap and all,
    // until the speech after the cut has text of its own.
    assert!(cut.range().end < longer.range().end);
    assert_eq!(live.snapshot(), shown);
    let replacement = live.job().expect("new piece");
    assert!(replacement.is_preview());
    live.apply(&replacement, &said(&replacement.range()));
    let replaced = live.snapshot();
    assert_eq!(replaced.tentative, said(&replacement.range()).text());
    assert!(replaced.tentative_gaps.is_empty());
}

#[test]
fn a_view_is_given_once_and_keeps_the_audio_it_was_given_for() {
    let mut live = live();
    let changed = |live: &mut Script| live.text.changed(live.recording.boundary());
    live.push_frames(&[SPEECH; PIECE_FRAMES]);
    assert!(changed(&mut live).is_none());
    run_all(&mut live);
    let first = changed(&mut live).expect("committed and tentative text");
    assert!(!first.committed.is_empty() && !first.tentative.is_empty());
    live.push_frames(&[SPEECH; 5]);
    assert!(changed(&mut live).is_none());
    let window = live.job().expect("a new window");
    live.apply(&window, &said(&window.range()));
    let second = changed(&mut live).expect("a longer preview");
    assert!(Arc::ptr_eq(&first.committed, &second.committed));
    // The same words for more audio. The reader is told nothing, so what it has
    // seen still ends where it did.
    live.push_frames(&[SPEECH; 9]);
    let longer = live.job().expect("the same window");
    assert_eq!(longer.range().start, window.range().start);
    assert!(longer.range().end > window.range().end);
    live.apply(&longer, &said(&window.range()));
    assert!(changed(&mut live).is_none());
    live.end();
    run_all(&mut live);
    let (_, shown) = live.text.into_text();
    assert_eq!(shown, Some(second));
}

#[test]
fn two_quiet_cuts_keep_the_published_speech_without_any_final_jobs() {
    let mut live = live();
    live.push_frames(&[QUIET; 640]);
    live.push_frames(&[SPEECH; PIECE_FRAMES - 641]);
    run_all(&mut live);
    let published = live.snapshot();
    assert!(!published.tentative.is_empty());

    live.push_frames(&[SPEECH; 321]);
    assert_eq!(live.recording.boundary().open(), 633 * FRAME_SAMPLES);
    assert!(live.text.pieces().next().is_none());
    assert_eq!(live.snapshot(), published);
    run_all(&mut live);
    assert_ne!(live.snapshot(), published);
}

#[test]
fn a_pause_replaces_the_guess_and_new_speech_keeps_the_correction() {
    for previews in [None, Some(PreviewPolicy::default().agreement)] {
        let mut live = live();
        live.text = TextState::new(dictation(), false, previews);
        live.push_frames(&[SPEECH; 50]);
        run_all(&mut live);
        let before = live.snapshot();
        live.push_frames(&[QUIET; KEPT]);
        let pause = live.job().expect("possible end");
        assert_eq!(pause.request().about.phase, Phase::Speculative);
        let mut correction = said(&pause.range());
        correction.segments[0].text = "ja".into();
        live.apply(&pause, &correction);
        let fixed = live.snapshot();
        assert!(fixed.committed.is_empty());
        if previews.is_some() {
            assert_eq!(before.tentative, "0-50");
            assert_eq!(fixed.tentative, "ja");
            assert_eq!(fixed.tentative_range, Some(pause.range()));
        } else {
            assert_eq!(fixed, Snapshot::default());
        }
        live.push_frames(&[SPEECH; 20]);
        assert_eq!(live.snapshot(), fixed);
        if previews.is_some() {
            let next = live.job().expect("new words");
            assert_eq!(next.range().start, pause.range().end);
            live.apply(&next, &correction);
            assert_eq!(live.snapshot().tentative, "ja ja");
        }
        let shown = live.text.shown();
        live.end();
        let whole = 0..(70 + KEPT) * FRAME_SAMPLES;
        assert_eq!(run_all(&mut live), [whole]);
        let (done, last) = live.text.into_text();
        assert_eq!(last, previews.map(|_| shown));
        assert_eq!(done.render("[?]"), "0-107");
    }
}

#[test]
fn a_submit_prediction_that_finishes_after_speech_resumes_stays_hidden() {
    let mut live = live().with_submit_word();
    live.push_frames(&[SPEECH; 50]);
    run_all(&mut live);
    let before = live.snapshot();
    live.push_frames(&[QUIET; KEPT]);
    let pause = live.job().expect("possible end");
    live.push_frames(&[SPEECH; 6]);
    assert!(!pause.cancelled());
    live.apply(&pause, &said(&pause.range()));
    assert_eq!(live.snapshot(), before);
    assert_eq!(live.job().expect("continued preview").range().start, 0);
}

#[test]
fn silence_stops_refreshes_until_even_a_trace_of_speech() {
    let mut live = live();
    live.push_frames(&[SPEECH; 120]);
    run_all(&mut live);
    let mut jobs = Vec::new();
    for _ in 1..KEPT {
        live.push_frames(&[QUIET]);
        jobs.extend(run_all(&mut live));
    }
    assert_eq!(
        jobs.iter().map(frames).collect::<Vec<_>>(),
        [(0, 121), (0, 122), (0, 123)]
    );
    live.push_frames(&[TRACE]);
    let whole = 0..(120 + KEPT) * FRAME_SAMPLES;
    assert_eq!(run_all(&mut live), [whole]);
}

#[test]
fn a_cut_and_repair_keep_the_growing_preview_clip() {
    let mut live = live();
    live.push_frames(&[SPEECH; 780]);
    run_all(&mut live);
    live.push_frames(&[SPEECH; 10]);
    let tail = live.job().expect("rolled preview");
    assert_eq!(frames(&tail.range()), (780, 790));
    let clip = Arc::as_ptr(&tail.request().clip);
    live.apply(&tail, &said(&tail.range()));
    drop(tail);

    live.push_frames(&[SPEECH; PIECE_FRAMES - 790]);
    for expected in [(0, 313), (313, 502)] {
        let job = live.job().expect("cut then repair");
        assert_eq!(frames(&job.range()), expected);
        live.apply(&job, &said(&job.range()));
    }
    let longer = live.job().expect("continued preview");
    assert_eq!(frames(&longer.range()), (780, PIECE_FRAMES));
    assert_eq!(Arc::as_ptr(&longer.request().clip), clip);
}

#[test]
fn a_failed_repair_marks_only_the_missing_speech_before_the_surviving_window() {
    let mut live = live();
    live.push_frames(&[SPEECH; 800]);
    run_all(&mut live);
    let before = live.snapshot();
    live.push_frames(&[SPEECH; PIECE_FRAMES - 800]);
    let cut = live.job().expect("cut");
    live.apply(&cut, &said(&cut.range()));
    assert_eq!(live.snapshot(), before);
    let repair = live.job().expect("repair");
    assert_eq!(frames(&repair.range()), (313, 502));
    live.fail(&repair);
    let view = live.snapshot();
    assert_eq!(&*view.committed, "0-313");
    assert_eq!(view.tentative_with("[?]"), "[?] 502-800");
    assert_eq!(
        view.tentative_range,
        Some(cut.range().end..800 * FRAME_SAMPLES)
    );
    assert_eq!(
        live.job().expect("new speech").range().start,
        800 * FRAME_SAMPLES
    );
}

#[test]
fn an_old_hole_does_not_delay_the_final_in_a_pause() {
    let mut live = live();
    live.push_frames(&[SPEECH; 400]);
    live.push_frames(&[QUIET; 60]);
    live.push_frames(&[SPEECH; PIECE_FRAMES - 460 - KEPT]);
    run_all(&mut live);
    let before = live.snapshot();
    live.push_frames(&[QUIET; KEPT]);
    assert_eq!(live.snapshot(), before);
    let end = live.job().expect("the whole rest");
    assert_eq!(end.request().about.phase, Phase::Speculative);
    assert_eq!(frames(&end.range()), (430, PIECE_FRAMES));
    live.apply(&end, &said(&end.range()));
    let view = live.snapshot();
    assert_eq!(&*view.committed, "0-430");
    assert_eq!(view.tentative, "430-875");
    assert!(live.job().is_none());
}

mod observations {
    use super::*;
    use crate::live::bench::{Bench, Event};

    fn observed(disable: bool) -> (Script, std::sync::mpsc::Receiver<Event>) {
        let mut bench = Bench::default();
        let (events, _) = bench.observe(64);
        bench.disable_ends = disable;
        let mut script = live();
        script.text = script.text.with_bench(bench);
        (script, events)
    }

    #[test]
    fn disabling_ends_keeps_the_pause_preview_trim_final_and_cut_guess() {
        let (mut live, events) = observed(true);
        live.push_frames(&[SPEECH; 50]);
        live.push_frames(&[QUIET; KEPT + 10]);
        assert!(
            events
                .try_iter()
                .any(|e| matches!(e, Event::Pause { paused: true, .. }))
        );
        let preview = live.job().expect("tail");
        assert!(preview.is_preview());
        live.apply(&preview, &said(&preview.range()));
        assert!(live.job().is_none());
        live.end();
        let job = live.job().expect("ordinary final");
        assert_eq!(job.request().about.phase, Phase::Final);
        assert_eq!(frames(&job.range()), (0, 50 + KEPT));

        let (mut live, _events) = observed(true);
        let mut scores = [SPEECH; PIECE_FRAMES - 19];
        scores[400..420].fill(QUIET);
        live.push_frames(&scores);
        let cut = live.job().expect("cut prediction");
        assert_eq!(cut.request().about.phase, Phase::Speculative);
        assert_eq!(frames(&cut.range()), (0, 410));
    }

    #[test]
    fn a_shown_prediction_can_be_discarded_or_committed_at_a_later_cut() {
        for reused in [false, true] {
            let (mut live, events) = observed(false);
            live.push_frames(&[SPEECH; 600]);
            live.push_frames(&[QUIET; 2 * KEPT]);
            assert!(live.job().expect("preview").is_preview());
            let job = live.job().expect("end");
            let id = job.request().serial;
            live.apply(&job, &said(&job.range()));
            assert!(!live.snapshot().tentative.is_empty());
            assert!(events.try_iter().any(|e| e == Event::Shown(id)));
            if reused {
                live.push_frames(&[SPEECH; PIECE_FRAMES - 600 - 2 * KEPT]);
            } else {
                live.push_frames(&[SPEECH; 10]);
                live.end();
            }
            let events: Vec<_> = events.try_iter().collect();
            assert_eq!(events.contains(&Event::Committed(id)), reused);
            assert_eq!(events.contains(&Event::Discarded(id)), !reused);
        }
    }

    #[test]
    fn a_withdrawn_cut_and_its_replacement_have_distinct_identities() {
        let (mut live, events) = observed(false);
        let left = 62 - KEPT;
        live.push_frames(&[SPEECH; 400]);
        live.push_frames(&[QUIET; 60]);
        live.push_frames(&[SPEECH; PIECE_FRAMES - 460 - 62]);
        live.push_frames(&[QUIET; KEPT - 1]);
        let cut = live.job().expect("cut");
        assert!(live.job().expect("preview").is_preview());
        live.silence_left = Some(crate::vad::Frames::new(left));
        live.push_frames(&[QUIET]);
        assert!(cut.cancelled());
        let end = live.job().expect("end");
        let next = live.job().expect("replacement cut");
        assert_eq!(cut.range(), next.range());
        assert_ne!(cut.request().serial, next.request().serial);
        live.apply(&cut, &said(&cut.range()));
        live.apply(&end, &said(&end.range()));
        live.end();
        let events: Vec<_> = events.try_iter().collect();
        assert!(events.contains(&Event::Discarded(cut.request().serial)));
        assert!(events.contains(&Event::Discarded(next.request().serial)));
        assert!(events.contains(&Event::Committed(end.request().serial)));
    }
}
