use std::time::Duration;

use super::*;
use crate::audio::samples;
use crate::listen::Heard;
use crate::live::PreviewPolicy;
use crate::vad::{EndpointOptions, FRAME_SAMPLES, Score, Threshold};

/// Frames in a full piece, to index scripted scores with.
const PIECE_FRAMES: usize = crate::segmentation::PIECE_FRAMES.get();
/// Silent frames that are kept at the end.
const KEPT: usize = crate::segmentation::KEPT_SILENCE.get();
const SPEECH: Score = Score::heard(0.9);
const QUIET: Score = Score::heard(0.05);

fn endpoint() -> EndpointOptions {
    EndpointOptions {
        threshold: Threshold::default(),
        silence: Duration::from_secs(2),
        min_speech: Duration::from_millis(250),
        no_speech_timeout: Duration::from_secs(90),
        max: Duration::from_secs(300),
    }
}

const SUBMIT: Heard = Heard {
    wake: false,
    submit: true,
    cancel: false,
};

const CANCEL: Heard = Heard {
    wake: false,
    submit: false,
    cancel: true,
};

/// Frame numbers, as in the samples of every frame.
fn frames(range: &Range<usize>) -> String {
    format!(
        "{}-{}",
        range.start / FRAME_SAMPLES,
        range.end / FRAME_SAMPLES
    )
}

/// The sample that stands for the number of a frame. Even a long recording stays within full scale.
fn numbered(frame: usize) -> f32 {
    frame as f32 / 4096.0
}

/// The final text, with failed pieces marked.
fn final_text(finished: Finished) -> String {
    finished.into_text().0.render("[?]")
}

/// Exercise the production frame assembly, state transitions and text together.
struct Script {
    live: LiveListener,
    scores: std::sync::mpsc::Sender<(Heard, Score)>,
    events: Vec<ListenerEvent>,
    frames: usize,
}

impl Script {
    fn new() -> Self {
        let (scores, read) = std::sync::mpsc::channel();
        let listener = Listener::scripted(
            move || read.try_recv().expect("one score per frame"),
            endpoint(),
        );
        Self {
            live: LiveListener::new(listener, Some(PreviewPolicy::default().agreement)),
            scores,
            events: Vec::new(),
            frames: 0,
        }
    }

    fn wake(&mut self) {
        assert!(self.live.active().is_none());
        self.frame(
            Score::Failed,
            Heard {
                wake: true,
                ..Heard::default()
            },
        );
        self.frames = 0;
    }

    fn frame(&mut self, score: Score, heard: Heard) {
        self.scores.send((heard, score)).expect("listener");
        self.live
            .process(&samples(&[numbered(self.frames); FRAME_SAMPLES]), |event| {
                self.events.push(event);
            });
        self.frames += 1;
    }

    fn feed(&mut self, probabilities: &[Score]) {
        for &p in probabilities {
            self.frame(p, Heard::default());
        }
    }

    fn lost(&mut self, tail: usize) {
        let tail = samples(&vec![numbered(self.frames); tail]);
        self.live.process(&tail, |_| panic!("partial frame"));
        self.events.extend(self.live.audio_lost(Lost::Interrupted));
    }

    /// Run every job there is, each final giving the frames it covers.
    fn run_all(&mut self) {
        while let Some(job) = self.live.job() {
            if job.is_preview() {
                self.live.complete(job.failed());
                assert!(self.live.job().is_none());
                break;
            }
            // Every sample holds the number of its frame.
            let expected: Vec<f32> = job.range().map(|i| numbered(i / FRAME_SAMPLES)).collect();
            assert_eq!(job.samples(), expected);
            let text = frames(&job.range());
            self.live.complete(job.answer(text));
        }
    }

    fn piece_events(&self) -> Vec<Range<usize>> {
        self.events
            .iter()
            .filter_map(|event| match event {
                ListenerEvent::Piece { range, .. } => Some(range.clone()),
                _ => None,
            })
            .collect()
    }
}

#[test]
fn many_cuts_leave_only_the_open_piece_and_the_submit_lookback() {
    let mut script = Script::new();
    script.wake();
    for _ in 0..4 {
        script.feed(&[SPEECH; PIECE_FRAMES]);
        let (_, boundary) = script.live.listener.recording_mut().expect("recording");
        assert_eq!(boundary.len(), script.frames * FRAME_SAMPLES);
        assert!(boundary.audio().len() <= (PIECE_FRAMES + 6) * FRAME_SAMPLES);
        assert_eq!(
            script.live.waiting(1),
            script.piece_events().last().expect("cut").end
        );
    }
    script.lost(7);
    script.run_all();
    assert!(script.live.pop_finished().is_some());
    assert_eq!(script.live.waiting(1), 0);
}

enum Ending {
    /// The submit word is heard in the last frame.
    Submit,
    /// The audio is lost after the last frame, with a tail this long.
    Lost(usize),
}

fn heard(i: usize, probabilities: &[Score], ending: &Ending) -> Heard {
    match ending {
        Ending::Submit if i + 1 == probabilities.len() => SUBMIT,
        _ => Heard::default(),
    }
}

/// The pieces of the live text, and the script that made them.
fn live_ranges(probabilities: &[Score], ending: &Ending) -> (Vec<Range<usize>>, Script) {
    let mut script = Script::new();
    script.wake();
    for (i, &p) in probabilities.iter().enumerate() {
        script.frame(p, heard(i, probabilities, ending));
    }
    if let Ending::Lost(tail) = *ending {
        script.lost(tail);
    }
    assert!(script.live.active().is_none());
    script.run_all();
    let finished = script.live.pop_finished().expect("all text there");
    assert_eq!(finished.dictation_id.get(), 1);
    let pieces = finished.text.pieces().collect();
    (pieces, script)
}

fn pause_at_400(len: usize) -> Vec<Score> {
    let mut probabilities = vec![SPEECH; len];
    probabilities[400..420].fill(QUIET);
    probabilities
}

#[test]
fn audio_lost_right_after_a_full_piece_gives_two_pieces() {
    for tail in [0, 7] {
        let probabilities = pause_at_400(PIECE_FRAMES);
        let ending = Ending::Lost(tail);
        let expected = [
            0..410 * FRAME_SAMPLES,
            410 * FRAME_SAMPLES..PIECE_FRAMES * FRAME_SAMPLES + tail,
        ];
        let (live, script) = live_ranges(&probabilities, &ending);
        assert_eq!(live, expected);
        assert_eq!(script.piece_events(), expected[..1]);
    }
}

#[test]
fn a_submit_word_on_the_frame_that_fills_the_piece_ends_before_the_cut() {
    let mut probabilities = vec![SPEECH; PIECE_FRAMES];
    probabilities[PIECE_FRAMES - 30..PIECE_FRAMES - 20].fill(QUIET);
    let (live, script) = live_ranges(&probabilities, &Ending::Submit);
    assert_eq!(live, vec![0..(PIECE_FRAMES - 20) * FRAME_SAMPLES]);
    assert!(script.piece_events().is_empty());
}

#[test]
fn a_submit_word_on_the_frame_after_the_cut_ends_the_rest() {
    let mut probabilities = vec![SPEECH; PIECE_FRAMES + 1];
    probabilities[PIECE_FRAMES - 30..PIECE_FRAMES - 20].fill(QUIET);
    let (live, script) = live_ranges(&probabilities, &Ending::Submit);
    assert_eq!(script.piece_events(), live[..1]);
    // The cut is in the middle of the pause. The word goes, and with it the
    // rest of the pause, which is quiet.
    assert_eq!(live, vec![0..(PIECE_FRAMES - 25) * FRAME_SAMPLES]);
}

#[test]
fn cancelling_after_a_piece_revokes_the_pending_final() {
    let probabilities = pause_at_400(PIECE_FRAMES);
    let mut script = Script::new();
    script.wake();
    script.feed(&probabilities[..PIECE_FRAMES - 1]);
    let candidate = script.live.job().expect("the likely cut");
    assert!(!candidate.is_preview());
    assert_eq!(frames(&candidate.range()), "0-410");
    script.feed(&probabilities[PIECE_FRAMES - 1..]);
    assert_eq!(script.piece_events(), vec![0..410 * FRAME_SAMPLES]);
    let id = script.live.active().expect("active after the cut");
    assert!(script.live.cancel(id));
    assert!(script.live.active().is_none());
    assert!(candidate.cancelled());
    script.live.complete(candidate.answer("late".into()));
    assert!(script.live.changed_text().is_none());
    assert!(script.live.job().is_none());
    // No more audio of it reaches anything, and the next wake starts afresh.
    script.feed(&[SPEECH]);
    script.wake();
    script.feed(&[SPEECH; 20]);
    let preview = script.live.job().expect("a new dictation");
    assert_eq!(frames(&preview.range()), "0-20");
    assert!(script.live.finished().next().is_none());
}

#[test]
fn an_outstanding_final_survives_the_end_and_a_new_wake() {
    let mut script = Script::new();
    script.wake();
    script.feed(&[SPEECH; 50]);
    script.feed(&[QUIET; 12]);
    script.feed(&[SPEECH; 10]);
    // Asked for while the dictation goes on, at the possible submit word.
    let first = script.live.job().expect("a speculative final of the first");
    assert!(!first.is_preview());
    assert_eq!(frames(&first.range()), "0-62");
    script.frame(SPEECH, SUBMIT);
    assert!(matches!(
        script.events.last(),
        Some(ListenerEvent::Finished {
            id,
            reason: Kept::SubmitWord { removed: true },
            ..
        }) if id.get() == 1
    ));
    assert!(!first.cancelled());
    assert!(script.live.job().is_none());

    script.wake();
    script.feed(&[SPEECH; 20]);
    let second = script.live.job().expect("a preview of the second");
    assert!(second.is_preview());
    assert!(!first.cancelled());
    assert!(script.live.pop_finished().is_none());

    script.live.complete(first.answer("one".into()));
    let finished = script.live.pop_finished().expect("the first is done");
    assert_eq!(finished.dictation_id.get(), 1);
    assert_eq!(final_text(finished), "one");
    assert!(!second.cancelled());
    assert!(script.live.active().is_some());
}

#[test]
fn the_final_of_a_pause_is_the_text_when_the_silence_wait_is_over() {
    // Also if the last frames are only unsure, which the endpoint counts as silence too.
    for last in [QUIET, Score::heard(0.4)] {
        let mut script = Script::new();
        script.wake();
        script.feed(&[SPEECH; 50]);
        script.feed(&[QUIET; KEPT]);
        assert!(script.live.job().expect("a preview").is_preview());
        let guess = script.live.job().expect("the possible end");
        assert_eq!(frames(&guess.range()), format!("0-{}", 50 + KEPT));
        script.live.complete(guess.answer("done".into()));
        script.feed(&[QUIET; 61 - KEPT]);
        assert!(script.live.active().is_some());
        assert!(script.live.pop_finished().is_none());
        script.feed(&[last]);
        assert!(matches!(
            script.events.last(),
            Some(ListenerEvent::Finished {
                reason: Kept::Silence,
                ..
            })
        ));
        if last == QUIET {
            assert!(script.live.job().is_none());
        } else {
            let all = script.live.job().expect("all of it");
            assert_eq!(frames(&all.range()), "0-112");
            script.live.complete(all.answer("again".into()));
        }
        let finished = script.live.pop_finished().expect("done");
        let expected = if last == QUIET { "done" } else { "again" };
        assert_eq!(final_text(finished), expected);
    }
}

#[test]
fn cancelling_a_finished_id_leaves_the_active_recording_alone() {
    let mut script = Script::new();
    script.wake();
    let first = script.live.active().expect("first");
    script.feed(&[SPEECH; 20]);
    script.lost(0);
    let job = script.live.job().expect("first final");
    script.wake();
    let second = script.live.active().expect("second");
    assert_ne!(first, second);
    assert!(script.live.cancel(first));
    assert!(job.cancelled());
    assert!(!script.live.cancel(first));
    assert_eq!(script.live.active(), Some(second));
    assert!(script.live.cancel(second));
    assert!(script.live.is_empty());
}

#[test]
fn finished_dictations_are_taken_in_the_order_they_ended() {
    let mut script = Script::new();
    for _ in 0..2 {
        script.wake();
        // Dictated speech, a clear pause, then the submit word, which goes.
        script.feed(&[SPEECH; 30]);
        script.feed(&[QUIET; 12]);
        script.feed(&[SPEECH; 10]);
        script.frame(SPEECH, SUBMIT);
    }
    let first = script.live.job().expect("first");
    let second = script.live.job().expect("second");
    script.live.complete(second.answer("two".into()));
    assert!(script.live.pop_finished().is_none());
    script.live.complete(first.answer("one".into()));
    let ids: Vec<_> = std::iter::from_fn(|| script.live.pop_finished())
        .map(|f| f.dictation_id.get())
        .collect();
    assert_eq!(ids, [1, 2]);
}

#[test]
fn abandoning_revokes_every_job_and_rejects_late_results() {
    let mut script = Script::new();
    script.wake();
    script.feed(&pause_at_400(PIECE_FRAMES));
    let sealed_id = script.live.active().expect("first recording");
    let sealed = script.live.job().expect("the final of the cut piece");
    assert_eq!(frames(&sealed.range()), "0-410");
    script.feed(&[SPEECH; 30]);
    script.feed(&[QUIET; 12]);
    script.feed(&[SPEECH; 10]);
    let speculative = script
        .live
        .job()
        .expect("a final at the possible submit word");
    assert!(!speculative.is_preview());
    assert_eq!(frames(&speculative.range()), "410-917");
    let preview = script.live.job().expect("a preview");
    assert!(preview.is_preview());
    script.frame(SPEECH, CANCEL);
    assert_eq!(
        script.events.last(),
        Some(&ListenerEvent::Abandoned {
            id: sealed_id,
            reason: Dropped::CancelWord
        })
    );
    let jobs = [sealed, speculative, preview];
    assert!(jobs.iter().all(Job::cancelled));
    assert!(script.live.changed_text().is_none());
    assert!(script.live.job().is_none());

    // The results come late, while another dictation goes on.
    script.wake();
    script.feed(&[SPEECH; 20]);
    for job in &jobs {
        script.live.complete(job.answer("late".into()));
    }
    assert!(script.live.changed_text().is_none());
    assert!(script.live.pop_finished().is_none());
}

#[test]
fn a_failed_speculative_final_is_asked_again_whenever_it_fails() {
    for fail_before_the_cut in [true, false] {
        let probabilities = pause_at_400(PIECE_FRAMES);
        let mut script = Script::new();
        script.wake();
        script.feed(&probabilities[..PIECE_FRAMES - 1]);
        let candidate = script.live.job().expect("the likely cut");
        assert!(!candidate.is_preview());
        if fail_before_the_cut {
            script.live.complete(candidate.failed());
            // Not asked again before the cut.
            assert!(script.live.job().is_none_or(|job| job.is_preview()));
        }
        script.feed(&probabilities[PIECE_FRAMES - 1..]);
        assert_eq!(script.piece_events(), vec![0..410 * FRAME_SAMPLES]);
        if !fail_before_the_cut {
            assert!(!candidate.cancelled());
            script.live.complete(candidate.failed());
        }
        let again = script.live.job().expect("the cut piece once more");
        assert!(!again.is_preview());
        assert_eq!(again.range(), candidate.range());
        let text = frames(&again.range());
        script.live.complete(again.answer(text));
        script.lost(0);
        script.run_all();
        let finished = script.live.pop_finished().expect("done");
        assert_eq!(final_text(finished), format!("0-410 410-{PIECE_FRAMES}"));
    }
}

#[test]
fn a_failed_preview_waits_for_changed_audio_and_does_not_block_the_final() {
    let mut script = Script::new();
    script.wake();
    script.feed(&[SPEECH; 20]);
    let preview = script.live.job().expect("a preview");
    assert!(preview.is_preview());
    script.live.complete(preview.failed());
    assert!(!preview.cancelled());
    assert!(script.live.changed_text().is_none());
    assert!(script.live.job().is_none());
    script.feed(&[SPEECH]);
    let next = script.live.job().expect("a longer preview");
    assert!(next.is_preview());
    assert!(next.range().end > preview.range().end);
    script.live.complete(next.failed());
    assert!(script.live.job().is_none());
    script.lost(0);
    let final_job = script.live.job().expect("final on the same audio");
    assert!(!final_job.is_preview());
    assert_eq!(final_job.range(), next.range());
}

#[test]
fn a_failed_final_leaves_a_gap_and_completes_the_text() {
    let mut script = Script::new();
    script.wake();
    script.feed(&pause_at_400(PIECE_FRAMES + 50));
    script.lost(0);
    let first = script.live.job().expect("the first piece");
    let second = script.live.job().expect("the second piece");
    script.live.complete(first.failed());
    assert!(script.live.pop_finished().is_none());
    script.live.complete(second.answer("b".into()));
    assert!(!first.cancelled());
    assert!(script.live.job().is_none());
    let finished = script
        .live
        .pop_finished()
        .expect("done despite the failure");
    assert_eq!(final_text(finished), "[?] b");
}

#[test]
fn a_failed_piece_is_a_gap_in_the_live_text_where_the_final_text_has_it() {
    let mut script = Script::new();
    script.wake();
    let mut shown = Snapshot::default();
    let pieces = [
        (None, "[...]"),
        (Some("a"), "[...] a"),
        (None, "[...] a [...]"),
        (None, "[...] a [...] [...]"),
    ];
    for (cuts, (said, expected)) in pieces.into_iter().enumerate() {
        for _ in 0..PIECE_FRAMES {
            if script.piece_events().len() == cuts {
                script.feed(&[SPEECH]);
            }
        }
        assert_eq!(script.piece_events().len(), cuts + 1);
        let piece = script.live.job().expect("the cut piece");
        assert!(!piece.is_preview());
        let reply = said.map_or_else(|| piece.failed(), |text| piece.answer(text.into()));
        script.live.complete(reply);
        (_, shown) = script.live.changed_text().expect("a new text");
        assert_eq!(shown.committed_with("[...]"), expected);
        assert!(script.live.changed_text().is_none());
    }
    assert_eq!((&*shown.committed, &shown.gaps[..]), ("a", &[0, 1, 1][..]));
    script.lost(0);
    let rest = script.live.job().expect("the rest");
    script.live.complete(rest.answer("b".into()));
    let finished = script.live.pop_finished().expect("done");
    let shown = shown.committed_with("[?]");
    assert_eq!(final_text(finished), format!("{shown} b"));
}

#[test]
fn gaps_are_marked_where_the_pieces_were() {
    let snapshot = |committed: &str, gaps: &[usize]| Snapshot {
        committed: committed.into(),
        gaps: gaps.into(),
        ..Snapshot::default()
    };
    assert_eq!(snapshot("a b", &[1]).committed_with("_"), "a _ b");
    assert_eq!(snapshot("a b", &[1, 1]).committed_with("_"), "a _ _ b");
    assert_eq!(snapshot("a b", &[3]).committed_with("_"), "a b _");
    assert_eq!(snapshot("", &[0, 0]).committed_with("_"), "_ _");
    assert_eq!(snapshot("a b", &[]).committed_with("_"), "a b");
    // Offsets that cannot be right do not panic.
    assert_eq!(snapshot("a b", &[9]).committed_with("_"), "a b _");
    assert_eq!(snapshot("a b", &[3, 1]).committed_with("_"), "a b _ _");
    assert_eq!(snapshot("\u{e6}", &[1]).committed_with("_"), "_ \u{e6}");
}

#[test]
fn the_live_text_commits_the_pieces_the_listener_cuts() {
    let mut probabilities = vec![QUIET; PIECE_FRAMES + 40];
    let mut speech = vec![SPEECH; 2 * PIECE_FRAMES];
    speech[400..420].fill(QUIET);
    speech[700..705].fill(Score::Failed);
    speech[1050..1070].fill(QUIET);
    speech[1300..1340].fill(Score::heard(0.4));
    speech[1720..1730].fill(QUIET);
    probabilities.extend(speech);
    probabilities.extend([QUIET; 10]);
    probabilities.extend([SPEECH; 20]);
    for ending in [Ending::Submit, Ending::Lost(100)] {
        let (live, script) = live_ranges(&probabilities, &ending);
        assert!(live.len() >= 3);
        // The pieces follow each other, and all but the last are the cuts.
        assert!(live.windows(2).all(|w| w[0].end <= w[1].start));
        let cut = script.piece_events();
        assert_eq!(cut, live[..live.len() - 1]);
    }
}

#[test]
fn the_public_loop_divides_chunked_audio_and_keeps_the_tail_at_a_loss() {
    const TAIL: usize = 100;
    let wake = Heard {
        wake: true,
        submit: false,
        cancel: false,
    };
    // The wake frame, then the dictation.
    let mut scores = vec![(wake, Score::Failed)];
    let spoken = PIECE_FRAMES + 30;
    scores.extend(
        pause_at_400(spoken)
            .into_iter()
            .map(|p| (Heard::default(), p)),
    );
    let mut next = 0;
    let script = move || {
        let score = scores[next];
        next += 1;
        score
    };
    let mut live = LiveListener::new(
        Listener::scripted(script, endpoint()),
        Some(PreviewPolicy::default().agreement),
    );

    // Every sample holds the number of its frame, the wake frame being 0.
    let audio: Vec<f32> = (0..(1 + spoken) * FRAME_SAMPLES + TAIL)
        .map(|i| numbered(i / FRAME_SAMPLES))
        .collect();
    let mut events = Vec::new();
    for chunk in samples(&audio).chunks(333) {
        live.process(chunk, |event| events.push(event));
    }
    let id = live.active().expect("first dictation");
    assert_eq!(id.get(), 1);
    let cut = 0..410 * FRAME_SAMPLES;
    assert_eq!(
        events,
        [
            ListenerEvent::Started { id },
            ListenerEvent::Piece {
                id,
                range: cut.clone(),
                forced: false
            }
        ]
    );

    assert_eq!(
        live.audio_lost(Lost::Interrupted),
        Some(ListenerEvent::Finished {
            id,
            reason: Kept::AudioLost(Lost::Interrupted),
            length: crate::audio::duration(spoken * FRAME_SAMPLES + TAIL),
        })
    );
    assert!(live.changed_text().is_none());
    let rest = cut.end..spoken * FRAME_SAMPLES + TAIL;
    let recording = &audio[FRAME_SAMPLES..];
    for range in [cut, rest] {
        let job = live.job().expect("a final");
        assert_eq!(job.range(), range);
        assert_eq!(job.samples(), &recording[range.clone()]);
        live.complete(job.answer(frames(&range)));
    }
    assert!(live.job().is_none());
    let finished = live.pop_finished().expect("done");
    assert_eq!(final_text(finished), format!("0-410 410-{spoken}"));
}
