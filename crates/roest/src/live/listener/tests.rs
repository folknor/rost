use super::*;
use crate::listen::{Heard, Observation, Script as Scores, lose, record};
use crate::live::PIECE_FRAMES;
use crate::segmentation::Recording;
use crate::vad::{EndpointOptions, FRAME_SAMPLES, Threshold};

const SPEECH: Option<f32> = Some(0.9);
const QUIET: Option<f32> = Some(0.1);

fn ignore(_: Observation<'_>) {}

fn endpoint() -> EndpointOptions {
    EndpointOptions {
        threshold: Threshold::default(),
        silence_ms: 2000,
        min_speech_ms: 250,
        no_speech_timeout_ms: 90_000,
        max_ms: 300_000,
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

/// The listener's part of each dictation, with scripted words and scores,
/// driving the text as `LiveListener` does. Every sample holds the number
/// of its frame in the dictation.
struct Script {
    sessions: Sessions,
    recording: Option<Recording>,
    events: Vec<ListenerEvent>,
    refuse_pieces: bool,
    dictations: u64,
    frames: usize,
}

/// A driver over the script's sessions that records events.
macro_rules! driver {
    ($script:expr) => {{
        let refuse = $script.refuse_pieces;
        let events = &mut $script.events;
        Driver::new(&mut $script.sessions, move |event: ListenerEvent| {
            let accepted = !(refuse && matches!(event, ListenerEvent::Piece { .. }));
            events.push(event);
            accepted
        })
    }};
}

impl Script {
    fn new() -> Self {
        Self {
            sessions: Sessions::new(true),
            recording: None,
            events: Vec::new(),
            refuse_pieces: false,
            dictations: 0,
            frames: 0,
        }
    }

    fn wake(&mut self) {
        assert!(self.recording.is_none());
        self.dictations += 1;
        self.frames = 0;
        let mut driver = driver!(self);
        self.recording = Some(Recording::new(Threshold::default(), Some(&endpoint())));
        let started = listen::Event::Started {
            dictation_id: self.dictations,
        };
        if !driver.event(started) {
            self.recording = None;
        }
    }

    fn frame(&mut self, probability: Option<f32>, heard: Heard) {
        let mut driver = driver!(self);
        let Some(recording) = self.recording.take() else {
            return;
        };
        let frame = [self.frames as f32; FRAME_SAMPLES];
        self.frames += 1;
        let (recording, event) = record(
            recording,
            &frame,
            probability,
            heard,
            &mut driver,
            &mut ignore,
        );
        self.recording = recording;
        if let Some(event) = event
            && !driver.event(event)
        {
            self.recording = None;
        }
    }

    fn feed(&mut self, probabilities: &[Option<f32>]) {
        for &p in probabilities {
            self.frame(p, Heard::default());
        }
    }

    fn lost(&mut self, tail: usize) {
        let mut driver = driver!(self);
        let Some(recording) = self.recording.take() else {
            return;
        };
        let event = lose(
            recording,
            &vec![self.frames as f32; tail],
            "lost",
            &mut driver,
        );
        driver.event(event);
    }

    fn job(&mut self) -> Option<Job> {
        self.sessions
            .job(self.recording.as_ref().map(Recording::boundary))
    }

    fn snapshot(&self) -> Option<Snapshot> {
        self.sessions
            .snapshot(self.recording.as_ref().map(Recording::boundary), 0)
    }

    /// Run every job there is, each final giving the frames it covers.
    fn run_all(&mut self) {
        while let Some(job) = self.job() {
            if job.is_preview() {
                self.sessions.with(&job, |text| text.retry(&job));
                // Previews of the dictation going on would never end.
                break;
            }
            // Every sample holds the number of its frame.
            let expected: Vec<f32> = job.range().map(|i| (i / FRAME_SAMPLES) as f32).collect();
            assert_eq!(job.samples(), expected);
            let text = frames(&job.range());
            self.sessions
                .with(&job, |state| state.apply_final(&job, text));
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

enum Ending {
    /// The submit word is heard in the last frame.
    Submit,
    /// The audio is lost after the last frame, with a tail this long.
    Lost(usize),
}

/// The listener without live text.
struct FinalOnly;

impl RecordingHook for FinalOnly {
    const RETAIN: bool = false;

    fn event(&mut self, _: listen::Event) -> bool {
        true
    }
}

/// The range of the audio at the end of a dictation, from where the kept
/// audio begins.
fn rest(kept: usize, event: listen::Event) -> Option<Range<usize>> {
    match event {
        listen::Event::Finished { audio, .. } => {
            (!audio.is_empty()).then(|| kept..kept + audio.len())
        }
        _ => panic!("the dictation was abandoned"),
    }
}

fn heard(i: usize, probabilities: &[Option<f32>], ending: &Ending) -> Heard {
    match ending {
        Ending::Submit if i + 1 == probabilities.len() => SUBMIT,
        _ => Heard::default(),
    }
}

/// Pieces as the listener's own caller gets them. A cut drains its piece, so
/// the piece runs from where the kept audio began to where it begins now.
fn final_ranges(probabilities: &[Option<f32>], ending: &Ending) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut kept = 0;
    let mut recording = Some(Recording::new(Threshold::default(), Some(&endpoint())));
    for (i, &p) in probabilities.iter().enumerate() {
        let frame = [i as f32; FRAME_SAMPLES];
        let heard = heard(i, probabilities, ending);
        let going_on = recording.take().expect("going on");
        let (next, event) = record(going_on, &frame, p, heard, &mut FinalOnly, &mut ignore);
        match &next {
            Some(going_on) => {
                let now = (i + 1) * FRAME_SAMPLES - going_on.boundary().audio().len();
                if let Some(listen::Event::Piece(piece)) = event {
                    assert_eq!(piece.audio.len(), now - kept);
                    ranges.push(kept..now);
                }
                kept = now;
            }
            None => ranges.extend(rest(kept, event.expect("an end"))),
        }
        recording = next;
    }
    if let Ending::Lost(tail) = *ending {
        let tail = vec![0.0; tail];
        let going_on = recording.take().expect("going on");
        ranges.extend(rest(kept, lose(going_on, &tail, "lost", &mut FinalOnly)));
    }
    assert!(recording.is_none());
    ranges
}

/// The pieces of the live text, and the script that made them.
fn live_ranges(probabilities: &[Option<f32>], ending: &Ending) -> (Vec<Range<usize>>, Script) {
    let mut script = Script::new();
    script.wake();
    for (i, &p) in probabilities.iter().enumerate() {
        script.frame(p, heard(i, probabilities, ending));
    }
    if let Ending::Lost(tail) = *ending {
        script.lost(tail);
    }
    assert!(script.recording.is_none());
    script.run_all();
    let finished = script.sessions.pop_finished().expect("all text there");
    assert_eq!(finished.dictation_id, 1);
    let pieces = finished.live.pieces().collect();
    (pieces, script)
}

fn pause_at_400(len: usize) -> Vec<Option<f32>> {
    let mut probabilities = vec![SPEECH; len];
    probabilities[400..420].fill(QUIET);
    probabilities
}

#[test]
fn audio_lost_right_after_a_full_piece_gives_two_pieces() {
    for tail in [0, 7] {
        let probabilities = pause_at_400(PIECE_FRAMES);
        let ending = Ending::Lost(tail);
        let expected = final_ranges(&probabilities, &ending);
        assert_eq!(
            expected,
            [
                0..410 * FRAME_SAMPLES,
                410 * FRAME_SAMPLES..PIECE_FRAMES * FRAME_SAMPLES + tail
            ]
        );
        let (live, script) = live_ranges(&probabilities, &ending);
        assert_eq!(live, expected);
        assert_eq!(script.piece_events(), expected[..1]);
    }
}

#[test]
fn a_submit_word_on_the_frame_that_fills_the_piece_ends_before_the_cut() {
    let mut probabilities = vec![SPEECH; PIECE_FRAMES];
    probabilities[PIECE_FRAMES - 30..PIECE_FRAMES - 20].fill(QUIET);
    let expected = final_ranges(&probabilities, &Ending::Submit);
    assert_eq!(expected, vec![0..(PIECE_FRAMES - 20) * FRAME_SAMPLES]);
    let (live, script) = live_ranges(&probabilities, &Ending::Submit);
    assert_eq!(live, expected);
    assert!(script.piece_events().is_empty());
}

#[test]
fn a_submit_word_on_the_frame_after_the_cut_ends_the_rest() {
    let mut probabilities = vec![SPEECH; PIECE_FRAMES + 1];
    probabilities[PIECE_FRAMES - 30..PIECE_FRAMES - 20].fill(QUIET);
    let expected = final_ranges(&probabilities, &Ending::Submit);
    let (live, script) = live_ranges(&probabilities, &Ending::Submit);
    assert_eq!(live, expected);
    assert_eq!(script.piece_events(), expected[..1]);
    // The cut is in the middle of the pause. The word goes, and with it the
    // rest of the pause, which is quiet.
    assert_eq!(live, vec![0..(PIECE_FRAMES - 25) * FRAME_SAMPLES]);
}

#[test]
fn a_refused_piece_drops_the_dictation_before_the_next_frame() {
    let probabilities = pause_at_400(PIECE_FRAMES);
    let mut script = Script::new();
    script.refuse_pieces = true;
    script.wake();
    script.feed(&probabilities[..PIECE_FRAMES - 1]);
    let candidate = script.job().expect("the likely cut");
    assert!(!candidate.is_preview());
    assert_eq!(frames(&candidate.range()), "0-410");
    script.feed(&probabilities[PIECE_FRAMES - 1..]);
    assert_eq!(script.piece_events(), vec![0..410 * FRAME_SAMPLES]);
    assert!(script.recording.is_none());
    assert!(candidate.cancelled());
    script.sessions.with(&candidate, |text| {
        text.apply_final(&candidate, "late".into());
    });
    assert!(script.snapshot().is_none());
    assert!(script.job().is_none());
    // No more audio of it reaches anything, and the next wake starts afresh.
    script.feed(&[SPEECH]);
    script.refuse_pieces = false;
    script.wake();
    script.feed(&[SPEECH; 20]);
    let snapshot = script.snapshot().expect("a new dictation");
    assert_eq!(snapshot.received, 20 * FRAME_SAMPLES);
    assert!(script.sessions.finished.is_empty());
}

#[test]
fn an_outstanding_final_survives_the_end_and_a_new_wake() {
    let mut script = Script::new();
    script.wake();
    script.feed(&[SPEECH; 50]);
    script.feed(&[QUIET; 12]);
    script.feed(&[SPEECH; 10]);
    // Asked for while the dictation goes on, at the possible submit word.
    let first = script.job().expect("a speculative final of the first");
    assert!(!first.is_preview());
    assert_eq!(frames(&first.range()), "0-62");
    script.frame(SPEECH, SUBMIT);
    assert!(matches!(
        script.events.last(),
        Some(ListenerEvent::Finished {
            dictation_id: 1,
            reason: "submit word"
        })
    ));
    assert!(!first.cancelled());
    assert!(script.job().is_none());

    script.wake();
    script.feed(&[SPEECH; 20]);
    let second = script.job().expect("a preview of the second");
    assert!(second.is_preview());
    assert!(!first.cancelled());
    assert!(script.sessions.pop_finished().is_none());

    script
        .sessions
        .with(&first, |text| text.apply_final(&first, "one".into()));
    let finished = script.sessions.pop_finished().expect("the first is done");
    assert_eq!(finished.dictation_id, 1);
    assert_eq!(finished.live.text().as_deref(), Some("one"));
    assert!(!second.cancelled());
    assert!(script.snapshot().is_some());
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
    let first = script.job().expect("first");
    let second = script.job().expect("second");
    script
        .sessions
        .with(&second, |text| text.apply_final(&second, "two".into()));
    assert!(script.sessions.pop_finished().is_none());
    script
        .sessions
        .with(&first, |text| text.apply_final(&first, "one".into()));
    let ids: Vec<_> = std::iter::from_fn(|| script.sessions.pop_finished())
        .map(|f| f.dictation_id)
        .collect();
    assert_eq!(ids, [1, 2]);
}

#[test]
fn abandoning_revokes_every_job_and_rejects_late_results() {
    let mut script = Script::new();
    script.wake();
    script.feed(&pause_at_400(PIECE_FRAMES));
    let sealed = script.job().expect("the final of the cut piece");
    assert_eq!(frames(&sealed.range()), "0-410");
    script.feed(&[SPEECH; 30]);
    script.feed(&[QUIET; 12]);
    script.feed(&[SPEECH; 10]);
    let speculative = script.job().expect("a final at the possible submit word");
    assert!(!speculative.is_preview());
    assert_eq!(frames(&speculative.range()), "410-917");
    let preview = script.job().expect("a preview");
    assert!(preview.is_preview());
    script.frame(SPEECH, CANCEL);
    assert_eq!(
        script.events.last(),
        Some(&ListenerEvent::Abandoned {
            reason: "cancel word"
        })
    );
    let jobs = [sealed, speculative, preview];
    assert!(jobs.iter().all(Job::cancelled));
    assert!(script.snapshot().is_none());
    assert!(script.job().is_none());

    // The results come late, while another dictation goes on.
    script.wake();
    script.feed(&[SPEECH; 20]);
    for job in &jobs {
        script
            .sessions
            .with(job, |_| panic!("an abandoned job found its text"));
    }
    let snapshot = script.snapshot().expect("the new dictation");
    assert!(snapshot.committed.is_empty());
    assert!(script.sessions.pop_finished().is_none());
}

#[test]
fn a_failed_speculative_final_is_asked_again_whenever_it_fails() {
    for fail_before_the_cut in [true, false] {
        let probabilities = pause_at_400(PIECE_FRAMES);
        let mut script = Script::new();
        script.wake();
        script.feed(&probabilities[..PIECE_FRAMES - 1]);
        let candidate = script.job().expect("the likely cut");
        assert!(!candidate.is_preview());
        if fail_before_the_cut {
            script
                .sessions
                .with(&candidate, |text| text.fail_final(&candidate));
            // Not asked again before the cut.
            assert!(script.job().is_none_or(|job| job.is_preview()));
        }
        script.feed(&probabilities[PIECE_FRAMES - 1..]);
        assert_eq!(script.piece_events(), vec![0..410 * FRAME_SAMPLES]);
        if !fail_before_the_cut {
            assert!(!candidate.cancelled());
            script
                .sessions
                .with(&candidate, |text| text.fail_final(&candidate));
        }
        let again = script.job().expect("the cut piece once more");
        assert!(!again.is_preview());
        assert_eq!(again.range(), candidate.range());
        let text = frames(&again.range());
        script
            .sessions
            .with(&again, |state| state.apply_final(&again, text));
        script.lost(0);
        script.run_all();
        let finished = script.sessions.pop_finished().expect("done");
        let snapshot = finished.live.snapshot();
        assert!(snapshot.gaps.is_empty());
        assert_eq!(snapshot.committed, format!("0-410 410-{PIECE_FRAMES}"));
    }
}

#[test]
fn abandon_gives_a_final_back_without_limit_or_gap() {
    let mut live = Live::new(None, Threshold::default());
    live.push(&[0.25; 20 * FRAME_SAMPLES]);
    live.end();
    for _ in 0..10 {
        let job = live.job().expect("asked again");
        live.abandon(&job);
    }
    let job = live.job().expect("asked again");
    live.apply_final(&job, "hei".into());
    let snapshot = live.snapshot();
    assert!(snapshot.done && snapshot.gaps.is_empty());
    assert_eq!(snapshot.committed, "hei");
}

#[test]
fn a_preview_given_as_final_is_released() {
    let mut script = Script::new();
    script.wake();
    script.feed(&[SPEECH; 20]);
    let preview = script.job().expect("a preview");
    assert!(preview.is_preview());
    script
        .sessions
        .with(&preview, |text| text.apply_final(&preview, "no".into()));
    assert!(script.snapshot().expect("going on").tentative.is_empty());
    let again = script.job().expect("the preview once more");
    assert_eq!(again.range(), preview.range());
}

#[test]
fn a_failed_final_leaves_a_gap_and_completes_the_text() {
    let mut script = Script::new();
    script.wake();
    script.feed(&pause_at_400(PIECE_FRAMES + 50));
    script.lost(0);
    let first = script.job().expect("the first piece");
    let second = script.job().expect("the second piece");
    script.sessions.with(&first, |text| text.fail_final(&first));
    assert!(script.sessions.pop_finished().is_none());
    script
        .sessions
        .with(&second, |text| text.apply_final(&second, "b".into()));
    let finished = script
        .sessions
        .pop_finished()
        .expect("done despite the failure");
    let snapshot = finished.live.snapshot();
    assert!(snapshot.done);
    assert_eq!(snapshot.gaps, [0]);
    assert_eq!(snapshot.committed_with("[?]"), "[?] b");
    assert_eq!(finished.live.text().as_deref(), Some("b"));
}

#[test]
fn a_final_retried_too_often_fails() {
    let mut script = Script::new();
    script.wake();
    script.feed(&[SPEECH; 30]);
    script.lost(0);
    for _ in 0..=crate::live::text::RETRIES {
        let job = script.job().expect("another attempt");
        script.sessions.with(&job, |text| text.retry(&job));
    }
    assert!(script.job().is_none());
    let finished = script.sessions.pop_finished().expect("given up");
    assert_eq!(finished.live.snapshot().gaps, [0]);
}

#[test]
fn gaps_are_marked_where_the_pieces_were() {
    let snapshot = |committed: &str, gaps: &[usize]| Snapshot {
        committed: committed.into(),
        gaps: gaps.to_vec(),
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
    speech[700..705].fill(None);
    speech[1050..1070].fill(QUIET);
    speech[1300..1340].fill(Some(0.4));
    speech[1720..1730].fill(QUIET);
    probabilities.extend(speech);
    probabilities.extend([QUIET; 10]);
    probabilities.extend([SPEECH; 20]);
    for ending in [Ending::Submit, Ending::Lost(100)] {
        let expected = final_ranges(&probabilities, &ending);
        assert!(expected.len() >= 3);
        let (live, script) = live_ranges(&probabilities, &ending);
        assert_eq!(live, expected);
        let cut = script.piece_events();
        assert_eq!(cut, expected[..cut.len()]);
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
    let mut scores = vec![(wake, None)];
    let spoken = PIECE_FRAMES + 30;
    scores.extend(
        pause_at_400(spoken)
            .into_iter()
            .map(|p| (Heard::default(), p)),
    );
    let mut next = 0;
    let script: Scores = Box::new(move |_| {
        let score = scores[next];
        next += 1;
        score
    });
    let mut live = LiveListener::new(Listener::scripted(script, endpoint()));

    // Every sample holds the number of its frame, the wake frame being 0.
    let audio: Vec<f32> = (0..(1 + spoken) * FRAME_SAMPLES + TAIL)
        .map(|i| (i / FRAME_SAMPLES) as f32)
        .collect();
    let mut events = Vec::new();
    for chunk in audio.chunks(333) {
        live.process(chunk, |event| {
            events.push(event);
            true
        });
    }
    let cut = 0..410 * FRAME_SAMPLES;
    assert_eq!(
        events,
        [
            ListenerEvent::Started { dictation_id: 1 },
            ListenerEvent::Piece {
                range: cut.clone(),
                forced: false
            }
        ]
    );
    let snapshot = live.snapshot().expect("going on");
    assert_eq!(snapshot.received, spoken * FRAME_SAMPLES + TAIL);

    assert_eq!(
        live.audio_lost("lost"),
        Some(ListenerEvent::Finished {
            dictation_id: 1,
            reason: "lost"
        })
    );
    assert!(live.snapshot().is_none());
    let rest = cut.end..spoken * FRAME_SAMPLES + TAIL;
    let recording = &audio[FRAME_SAMPLES..];
    for range in [cut, rest] {
        let job = live.job().expect("a final");
        assert_eq!(job.range(), range);
        assert_eq!(job.samples(), &recording[range.clone()]);
        live.apply_final(&job, frames(&range));
    }
    assert!(live.job().is_none());
    let finished = live.pop_finished().expect("done");
    assert_eq!(finished.live.text(), Some(format!("0-410 410-{spoken}")));
}

#[test]
#[should_panic(expected = "in the middle of a dictation")]
fn a_listener_already_recording_is_refused() {
    let wake = Heard {
        wake: true,
        submit: false,
        cancel: false,
    };
    let script: Scores = Box::new(move |_| (wake, Some(0.9)));
    let mut listener = Listener::scripted(script, endpoint());
    listener.process(&[0.0; FRAME_SAMPLES], |_| true);
    let _ = LiveListener::new(listener);
}
