//! Piece boundaries shared by the listener's recording and the live text.
//!
//! Only the open piece has scores. Samples before it can be released once
//! the text has taken its cut. Ranges always count from the recording start.

use std::ops::Range;
use std::time::Duration;

use crate::transcribe::policy::{LONGEST_CLIP, SHORTEST_CLIP};
use crate::vad::policy::{CutSearch, MIN_PAUSE};
use crate::vad::{Cut, FRAME_SAMPLES, Frames, Score, Threshold, Verdict, cut_point};

/// The whole detector frames that leave the default margin of silence in
/// Whisper's window. A partial tail only follows a piece below this limit.
pub(crate) const PIECE_FRAMES: Frames = Frames::whole_in(LONGEST_CLIP);

/// Leave enough whole frames for a window even if input stops at the cut.
const MIN_WINDOW: Frames = Frames::new(SHORTEST_CLIP.div_ceil(FRAME_SAMPLES));

/// No cut comes earlier than this in a piece, since whisper does better
/// with more to go on.
const MIN_PIECE_FRAMES: Frames = Frames::floor(Duration::from_secs(10));

// A closed pause guaranteed to win with more than 62 frames left would
// have to outlast the default silence endpoint. Even then the recording
// can end short of a cut. Earlier guesses competed with more later pauses
// in the recordings (reference/whisper-omissions.md).
const CUT_HEAD_START: Frames = Frames::floor(Duration::from_secs(2));

// Round up before accepting a pause, down for the two upper bounds.
// A preview can roll well before a piece is sealed.
const PREFER: Frames = Frames::ceil(Duration::from_secs(6));
const ROLL: Frames = Frames::floor(Duration::from_secs(8));
const LIMIT: Frames = Frames::floor(Duration::from_secs(10));
const LEAD_IN: Frames = Frames::floor(Duration::from_millis(320));

// The search starts at MIN_PIECE_FRAMES and leaves at least MIN_WINDOW.
// Preview subtraction needs a whole pause, and a catch-up cut at ROLL
// must advance past any previous window that did not already roll.
const _: () = {
    assert!(MIN_WINDOW.get() > 0 && MIN_WINDOW.get() <= MIN_PIECE_FRAMES.get());
    assert!(MIN_PIECE_FRAMES.get() + MIN_WINDOW.get() <= PIECE_FRAMES.get());
    assert!(CUT_HEAD_START.get() + MIN_PIECE_FRAMES.get() < PIECE_FRAMES.get());
    assert!(MIN_PAUSE.get() > 0 && MIN_PAUSE.get() <= PREFER.get());
    assert!(MIN_WINDOW.get() <= PREFER.get() && PREFER.get() <= ROLL.get());
    assert!(LEAD_IN.get() <= ROLL.get() && ROLL.get() <= LIMIT.get());
    assert!(LIMIT.get() <= PIECE_FRAMES.get());
};

/// How much of the silence after the last sound of a dictation is transcribed. From here on a pause can
/// be the end, so the final can start long before the end is certain. What follows is left out however
/// the dictation ends, so that the text does not depend on that or on when the final was started.
// The measurements are in reference/whisper-omissions.md.
pub(crate) const KEPT_SILENCE: Frames = Frames::floor(Duration::from_millis(1200));

/// From this score on a frame has a trace of speech, though it can be clearly quiet.
/// Keep it when trimming an audible piece. Whisper can hear soft words in context.
// In the room sound later than that after the last word of 32 recordings, 2 of 351 frames got this
// score. It is a property of the network and does not follow the speech threshold.
const TRACE: f32 = 0.1;

/// The shortest quiet that sets the submit word apart from what was
/// said before it. A phrase like "Hey Jarvis" can have a pause of 260ms inside.
const MIN_WORD_GAP: Frames = Frames::floor(Duration::from_millis(320));

/// Most post-pause audio, in whole frames, that is even proposed as a submit
/// word. A score rise does not say where the word began, so this bounds what
/// can be lost if the listener's check takes dictated speech for the word.
const MAX_WORD_FRAMES: Frames = Frames::floor(Duration::from_secs(2));

/// Why the pauses in a recording do not set a submit word apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoWord {
    /// None close enough to the end.
    Pause,
    /// There is a pause, but no clear speech after it.
    Speech,
}

/// A piece cut off a recording, or its last piece.
pub(crate) struct Sealed {
    /// In samples, from the start of the recording.
    pub range: Range<usize>,
    pub kind: Seal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Seal {
    /// Every whole frame is clearly quiet, so it gets no text.
    Quiet,
    Pause,
    /// There was no pause to cut in, so the cut may go through a word.
    Forced,
    End,
}

impl Sealed {
    /// Only audible cuts have a piece event.
    pub(crate) fn cut_forced(&self) -> Option<bool> {
        match self.kind {
            Seal::Quiet | Seal::End => None,
            Seal::Pause => Some(false),
            Seal::Forced => Some(true),
        }
    }
}

/// Frames count from the start of the open piece, samples from the start of
/// the recording. Only this type knows where the piece starts, so only it
/// converts between the two.
///
/// The listener feeds and seals pieces. The live text reads only the audio
/// and the sample ranges eligible for a preview or a speculative final.
pub(crate) struct Boundary {
    threshold: Threshold,
    heard_speech: bool,
    scores: Vec<Score>,
    summary: Summary,
    audio: Vec<f32>,
    // Absolute positions of the first retained sample and the first scored frame.
    base: usize,
    open: usize,
    state: State,
    // Quiet immediately before this piece. The recording starts after a long pause.
    quiet_before: Frames,
}

#[derive(PartialEq, Eq)]
enum State {
    Recording,
    // A preview may still have the discarded samples at these offsets.
    // Only finish with an empty tail from here.
    Trimmed,
    Ended,
}

/// Facts queried on every frame. Only a cut or submit changes the
/// coordinates or takes frames back, so replay the remainder then.
#[derive(Default)]
struct Summary {
    first_speech: Option<Frames>,
    first_sound: Option<Frames>,
    last_sound: Frames,
    silence: Frames,
    // End of the latest qualifying gap and the end after trimming silence there.
    gap: Option<(Frames, Frames)>,
    search: CutSearch,
    limited: Option<Cut>,
}

const LATEST: Frames = Frames::new(PIECE_FRAMES.get() - MIN_WINDOW.get());

impl Summary {
    fn push(&mut self, at: Frames, score: Score, verdict: Verdict, before: Frames) {
        let end = at + Frames::ONE;
        if verdict == Verdict::Speech {
            self.first_speech.get_or_insert(at);
        }
        if verdict != Verdict::Quiet {
            self.first_sound.get_or_insert(at);
            self.last_sound = end;
        }
        if verdict == Verdict::Quiet && matches!(score, Score::Heard(p) if p.get() < TRACE) {
            self.silence += Frames::ONE;
        } else {
            self.silence = Frames::ZERO;
        }
        let quiet = end - self.last_sound;
        if quiet >= MIN_WORD_GAP || (quiet == end && before + end >= MIN_WORD_GAP) {
            self.gap = Some((end, self.heard_until(end)));
        }

        self.search.push(at, score, verdict, MIN_PIECE_FRAMES);
        // A pause can cross the latest cut and still win by its midpoint.
        // Keep the shorter search only for a winner beyond that limit.
        if end == LATEST {
            self.limited = Some(self.search.best(end));
        }
    }

    fn heard_until(&self, end: Frames) -> Frames {
        end - self.silence + self.silence.min(KEPT_SILENCE)
    }
}

impl Boundary {
    fn rebuild(&mut self) {
        self.summary = Summary::default();
        for (i, &score) in self.scores.iter().enumerate() {
            self.summary.push(
                Frames::new(i),
                score,
                self.threshold.verdict(score),
                self.quiet_before,
            );
        }
    }

    /// Start a recording with the detector's speech threshold.
    pub(crate) fn new(threshold: Threshold) -> Self {
        Self {
            threshold,
            heard_speech: false,
            scores: Vec::new(),
            summary: Summary::default(),
            audio: Vec::new(),
            base: 0,
            open: 0,
            state: State::Recording,
            quiet_before: MIN_WORD_GAP,
        }
    }

    fn append(&mut self, samples: &[f32]) {
        assert!(self.state == State::Recording, "audio after the end");
        self.audio.extend_from_slice(samples);
    }

    /// Add one 16 kHz mono frame.
    pub(crate) fn push_frame(&mut self, frame: &[f32; FRAME_SAMPLES], score: Score) {
        self.append(frame);
        let verdict = self.threshold.verdict(score);
        self.heard_speech |= verdict == Verdict::Speech;
        self.summary
            .push(self.frames(), score, verdict, self.quiet_before);
        self.scores.push(score);
        self.check_alignment();
    }

    /// Speech anywhere in the recording, including pieces already cut.
    pub(crate) fn heard_speech(&self) -> bool {
        self.heard_speech
    }

    /// Whole frames in the growing piece.
    fn frames(&self) -> Frames {
        Frames::new(self.scores.len())
    }

    fn scores(&self, frames: Range<Frames>) -> &[Score] {
        &self.scores[frames.start.get()..frames.end.get()]
    }

    fn check_alignment(&self) {
        debug_assert_eq!(self.len() - self.open, self.frames().samples());
    }

    pub(crate) fn len(&self) -> usize {
        self.base + self.audio.len()
    }

    pub(crate) fn samples(&self, range: Range<usize>) -> &[f32] {
        &self.audio[range.start - self.base..range.end - self.base]
    }

    /// After a cut only a submit check can listen behind the open piece.
    pub(crate) fn release_cut(&mut self, lookback: Frames) {
        let keep = self.open.saturating_sub(lookback.samples());
        self.audio.drain(..keep - self.base);
        self.base = keep;
    }

    #[cfg(test)]
    pub(crate) fn audio(&self) -> &[f32] {
        &self.audio
    }

    pub(crate) fn open(&self) -> usize {
        self.open
    }

    pub(crate) fn ended(&self) -> bool {
        self.state == State::Ended
    }

    fn frame_of(&self, sample: usize) -> Frames {
        Frames::whole_in(sample - self.open)
    }

    fn sample_of(&self, frame: Frames) -> usize {
        self.open + frame.samples()
    }

    /// A final keeps even uncertain speech and detector failures. At a cut and at
    /// the end, traces in quiet frames alone cannot qualify a piece. Both models wrote words
    /// on room sound alone when tried that way (reference/whisper-omissions.md).
    fn audible(&self, frames: Range<Frames>) -> bool {
        self.scores(frames)
            .iter()
            .any(|&p| self.threshold.verdict(p) != Verdict::Quiet)
    }

    /// A preview needs positive evidence of speech. So does a submit word.
    fn first_speech(&self, frames: Range<Frames>) -> Option<Frames> {
        let start = frames.start;
        self.scores(frames)
            .iter()
            .position(|&p| self.threshold.verdict(p) == Verdict::Speech)
            .map(|at| start + Frames::new(at))
    }

    /// Speech in the open piece still missing from the replacement display.
    pub(crate) fn has_speech(&self, samples: &Range<usize>) -> bool {
        let start = self.open.max(samples.start);
        start < samples.end
            && self
                .first_speech(self.frame_of(start)..self.frame_of(samples.end))
                .is_some()
    }

    pub(crate) fn paused(&self) -> bool {
        self.summary.silence >= KEPT_SILENCE
    }

    fn proposed_cut(&self) -> Cut {
        let cut = self.summary.search.best(self.frames());
        if cut.at <= LATEST {
            cut
        } else {
            self.summary.limited.expect("past the latest cut")
        }
    }

    /// How many more frames fill the open piece, so that it is cut.
    pub(crate) fn frames_left(&self) -> Frames {
        PIECE_FRAMES - self.frames()
    }

    /// The open piece if the dictation may turn out to end where it is now. In a pause it
    /// does. With a submit word that stands after the pause too, as long as what follows
    /// can be the word, and a shorter pause can then be the end as well.
    ///
    /// A piece that fills up in a pause is cut in the middle of it, so what was begun
    /// for an end there is usually dropped. The cut does not move to save that work, since
    /// where it falls also decides what the next cut can choose.
    pub(crate) fn possible_end(&self, submit: bool) -> Option<Range<usize>> {
        let at = if self.paused() {
            self.summary.heard_until(self.frames())
        } else if submit {
            let (start, heard) = self.after_last_gap()?;
            if start == self.frames() {
                return None;
            }
            heard
        } else {
            return None;
        };
        (self.summary.first_speech? < at).then(|| self.open..self.sample_of(at))
    }

    /// The piece that a cut would leave if the pauses stay as they are, once the cut is near.
    pub(crate) fn possible_cut(&self) -> Option<Range<usize>> {
        if self.frames_left() > CUT_HEAD_START {
            return None;
        }
        let at = self.proposed_cut().at;
        // The midpoint of a growing pause moves every other frame.
        // A full piece has already been cut before we get here.
        (self.summary.first_sound? < at && at < self.summary.last_sound)
            .then(|| self.open..self.sample_of(at))
    }

    /// Can the speech left between two fixed boundaries stand alone?
    pub(crate) fn fits_preview(range: &Range<usize>) -> bool {
        (MIN_WINDOW.samples()..=LIMIT.samples()).contains(&range.len())
    }

    /// Refresh the last preview window, rolling over at a pause after
    /// 6 seconds or unconditionally after 8. Bound each decode to 10 seconds
    /// when the worker is catching up. Convert the previous sample range
    /// to whole frames in the open piece and return an absolute sample range.
    /// In a pause, silence alone gives no new preview.
    pub(crate) fn preview(&self, previous: &Range<usize>) -> Option<Range<usize>> {
        let through = self.frame_of(previous.end.max(self.open));
        let mut end = self.summary.heard_until(self.frames());
        let last_sound = self.frames() - self.summary.silence;
        // Once a preview has heard a clear pause, more silence is
        // unlikely to help. Even a trace starts the clock again.
        if through >= end
            || through >= last_sound + MIN_PAUSE
            || (self.paused() && through >= last_sound)
        {
            return None;
        }
        let from = self.frame_of(previous.start.max(self.open));
        let length = through - from;
        let roll =
            length >= ROLL || (length >= PREFER && !self.audible(through - MIN_PAUSE..through));
        let mut start = if roll { through } else { from };
        // Skip long silence but leave a little lead-in for soft beginnings.
        let first = self.first_speech(start..end)?;
        if first - start >= ROLL {
            start = first - LEAD_IN;
        }
        if end - start > LIMIT {
            let window = self.scores(start..start + LIMIT);
            end = start + cut_point(window, self.threshold, ROLL).at;
        }
        // Below the minimum the engine has too little audio to give text.
        (end > through && end - start >= MIN_WINDOW)
            .then(|| self.sample_of(start)..self.sample_of(end))
    }

    /// Cut a full piece, keeping its audio for jobs, and remember any pause
    /// that straddled the cut. Nothing while the piece is still growing.
    /// Cutting at the first long pause changed which words survived even
    /// with a further two seconds of audio to start the next piece. Keep
    /// one context until the window fills (reference/whisper-omissions.md).
    pub(crate) fn cut(&mut self) -> Option<Sealed> {
        if self.frames() < PIECE_FRAMES {
            return None;
        }
        let cut = self.proposed_cut();
        let quiet = self.summary.first_sound.is_none_or(|first| first >= cut.at);
        let quiet_before = self
            .scores(Frames::ZERO..cut.at)
            .iter()
            .rev()
            .take_while(|&&p| self.threshold.verdict(p) == Verdict::Quiet)
            .count();
        self.quiet_before = Frames::new(quiet_before);
        self.scores.drain(..cut.at.get());
        self.rebuild();
        let start = self.open;
        self.open = self.sample_of(cut.at);
        self.check_alignment();
        Some(Sealed {
            range: start..self.open,
            kind: if quiet {
                Seal::Quiet
            } else if cut.in_pause {
                Seal::Pause
            } else {
                Seal::Forced
            },
        })
    }

    /// Seal the rest. As at a cut, it takes an audible piece to get text.
    /// Only then do traces count toward how much to keep. The piece ends
    /// `KEPT_SILENCE` after the last sound, or with a final incomplete frame if there
    /// is less silence than that. An incomplete frame after so much silence is too
    /// short for a word. Panics for a tail of a frame or more, or any tail after
    /// removing a submit word.
    pub(crate) fn finish(&mut self, tail: &[f32]) -> Sealed {
        assert!(!self.ended(), "already finished");
        assert!(tail.len() < FRAME_SAMPLES, "tail contains a whole frame");
        // A tail alone is too short to transcribe. It only extends an audible piece.
        let quiet = self.summary.first_sound.is_none();
        let pause = self
            .paused()
            .then(|| self.summary.heard_until(self.frames()));
        if !tail.is_empty() {
            self.append(tail);
        }
        let end = pause.map_or(self.len(), |end| self.sample_of(end));
        let range = self.open..end;
        self.open = self.len();
        self.scores.clear();
        self.rebuild();
        self.state = State::Ended;
        self.check_alignment();
        Sealed {
            range,
            kind: if quiet { Seal::Quiet } else { Seal::End },
        }
    }

    /// Where a submit word that ends here can have begun, in samples: the
    /// first sound after the last clear pause. Something else may have been said
    /// between that and the word. The frames before it, back through a pause
    /// that a cut has divided, are quiet.
    ///
    /// A removable word already under way when a piece fills has its gap
    /// in the cut search. Even if quiet from frame zero, its midpoint is
    /// at least (875 - 62) / 2 frames in. Its ten or more frames beat any
    /// pause inside the word (another ten would itself be the last gap).
    /// So the cut can divide the gap, but cannot seal part of that word.
    /// A policy that cuts at shorter pauses would need this check again.
    pub(crate) fn last_word(&self) -> Result<usize, NoWord> {
        self.last_word_start().map(|start| self.sample_of(start))
    }

    /// Remove a submit word, from where [`Self::last_word`] says it began. No
    /// new samples can follow, even in the final partial frame.
    pub(crate) fn remove_from(&mut self, start: usize) {
        assert_eq!(Ok(start), self.last_word(), "not the word proposed");
        self.scores.truncate(self.frame_of(start).get());
        self.rebuild();
        self.audio.truncate(start - self.base);
        self.state = State::Trimmed;
        self.check_alignment();
    }

    /// Remove the word if the pauses alone set one apart.
    #[cfg(test)]
    pub(crate) fn remove_last_word(&mut self) -> bool {
        let word = self.last_word();
        if let Ok(start) = word {
            self.remove_from(start);
        }
        word.is_ok()
    }

    /// Fail also if there is no speech after the last clear pause. A softly
    /// spoken word may look like that, and what comes before was dictated. So
    /// may a word heard long after it was said.
    fn last_word_start(&self) -> Result<Frames, NoWord> {
        let (start, _) = self.after_last_gap().ok_or(NoWord::Pause)?;
        self.first_speech(start..self.frames())
            .map(|_| start)
            .ok_or(NoWord::Speech)
    }

    /// End of the last qualifying gap and the trimmed end there.
    /// Quiet before the piece can set apart even a word at frame zero.
    fn after_last_gap(&self) -> Option<(Frames, Frames)> {
        let gap = self.summary.gap.or_else(|| {
            (self.quiet_before >= MIN_WORD_GAP).then_some((Frames::ZERO, Frames::ZERO))
        })?;
        (self.frames() - gap.0 <= MAX_WORD_FRAMES).then_some(gap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spoken(frames: usize) -> Boundary {
        let mut boundary = Boundary::new(Threshold::default());
        for _ in 0..frames {
            boundary.push_frame(&[0.0; FRAME_SAMPLES], Score::heard(0.9));
        }
        boundary
    }

    #[test]
    fn preview_rolls_at_a_pause_or_at_the_hard_limit() {
        for (through, quiet, rolls) in [
            (187, 3, false),
            (188, 2, false),
            (188, 3, true),
            (189, 4, true),
            (249, 0, false),
            (250, 0, true),
            (251, 0, true),
        ] {
            let mut boundary = spoken(through + 4);
            boundary.scores[through - quiet..through].fill(Score::heard(0.1));
            boundary.rebuild();
            let end = through * FRAME_SAMPLES;
            let preview = boundary.preview(&(0..end)).expect("speech");
            assert_eq!(preview.start, if rolls { end } else { 0 });
        }
    }

    #[test]
    fn preview_needs_a_window_and_cuts_only_past_its_limit() {
        for (frames, end) in [
            (3, None),
            (4, Some(4)),
            (5, Some(5)),
            (311, Some(311)),
            (312, Some(312)),
            (313, Some(251)),
        ] {
            let preview = spoken(frames).preview(&(0..0));
            assert_eq!(preview.map(|range| range.end / FRAME_SAMPLES), end);
        }
    }

    #[test]
    fn only_pause_midpoints_between_the_piece_limits_count() {
        for middle in [311, 312, 313, 870, 871, 872] {
            let mut boundary = spoken(875);
            boundary.scores[middle - 1..=middle + 1].fill(Score::heard(0.1));
            boundary.rebuild();
            let cut = boundary.proposed_cut();
            assert!((312..=871).contains(&cut.at.get()));
            if (312..=871).contains(&middle) {
                assert!(cut.in_pause);
                assert_eq!(cut.at.get(), middle);
            } else {
                assert!(!cut.in_pause);
            }
        }
    }

    #[test]
    fn speculation_and_sealing_have_separate_boundaries() {
        let mut boundary = spoken(812);
        for frames in 812..=875 {
            if frames != 812 {
                boundary.push_frame(&[0.0; FRAME_SAMPLES], Score::heard(0.9));
            }
            assert_eq!(boundary.possible_cut().is_some(), frames >= 813);
            assert_eq!(boundary.cut().is_some(), frames == 875);
        }
    }

    #[test]
    fn a_growing_pause_can_move_the_winner_past_the_latest_cut() {
        let mut boundary = spoken(LATEST.get() - 1);
        for _ in 0..5 {
            boundary.push_frame(&[0.0; FRAME_SAMPLES], Score::heard(0.0));
            let full = cut_point(&boundary.scores, boundary.threshold, MIN_PIECE_FRAMES);
            let expected = if full.at > LATEST {
                cut_point(
                    &boundary.scores[..LATEST.get()],
                    boundary.threshold,
                    MIN_PIECE_FRAMES,
                )
            } else {
                full
            };
            assert_eq!(boundary.proposed_cut(), expected);
        }
    }

    fn trimmed() -> Boundary {
        let mut boundary = Boundary::new(Threshold::default());
        boundary.push_frame(&[1.0; FRAME_SAMPLES], Score::heard(0.9));
        assert!(boundary.remove_last_word());
        boundary
    }

    #[test]
    fn a_word_is_cut_from_ten_quiet_frames_on() {
        // Longer than a word can be, so that it does not count as one with the pause in it.
        const SAID: usize = MAX_WORD_FRAMES.get();
        for (gap, cut) in [(9, false), (10, true), (11, true)] {
            let mut boundary = Boundary::new(Threshold::default());
            for (score, count) in [(0.9, SAID), (0.1, gap), (0.9, 5)] {
                for _ in 0..count {
                    boundary.push_frame(&[0.0; FRAME_SAMPLES], Score::heard(score));
                }
            }
            assert_eq!(boundary.remove_last_word(), cut, "{gap} quiet frames");
            // The quiet before the word stays.
            let left = SAID + gap + if cut { 0 } else { 5 };
            assert_eq!(boundary.audio().len(), left * FRAME_SAMPLES);
        }
    }

    #[test]
    fn a_cut_leaves_even_the_longest_submit_word_removable() {
        let full = PIECE_FRAMES.get();
        let start = full + 1 - MAX_WORD_FRAMES.get();
        for gap in [MIN_WORD_GAP.get(), start] {
            let mut boundary = spoken(full);
            boundary.scores[start - gap..start].fill(Score::heard(0.0));
            // A pause inside the word, just too short to set a new word apart.
            boundary.scores[start + 10..start + 19].fill(Score::heard(0.0));
            boundary.rebuild();
            let cut = boundary.cut().expect("full piece");
            assert!(cut.range.end <= start * FRAME_SAMPLES);
            boundary.release_cut(Frames::ZERO);
            boundary.push_frame(&[0.0; FRAME_SAMPLES], Score::heard(0.9));
            assert_eq!(boundary.last_word(), Ok(start * FRAME_SAMPLES));
            assert!(boundary.remove_last_word());
            assert_eq!(boundary.len(), start * FRAME_SAMPLES);
        }
    }

    #[test]
    #[should_panic(expected = "audio after the end")]
    fn a_frame_cannot_replace_a_removed_word() {
        trimmed().push_frame(&[0.0; FRAME_SAMPLES], Score::Failed);
    }

    #[test]
    #[should_panic(expected = "audio after the end")]
    fn a_partial_frame_cannot_replace_a_removed_word() {
        trimmed().finish(&[0.0]);
    }
}
