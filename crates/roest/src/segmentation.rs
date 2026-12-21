//! One recording divided into pieces, for the listener and the live text alike.
//!
//! [`Boundary`] cuts whole detector frames. Sample ranges index the audio still
//! in the buffer. [`Recording`] adds the end of a recording. Neither seals a
//! piece on its own: each entry point decides when. The listener cuts a full
//! piece on the frame that filled it, and live text read from the listener's
//! recording follows those cuts. Standalone live text cuts when the next frame
//! arrives.

use std::ops::Range;

use crate::vad::{
    Cut, End, EndpointOptions, Endpointer, FRAME_SAMPLES, SAMPLE_RATE, Threshold, cut_point,
};

/// Whole detector frames that fit in 28 s, Whisper's 30 s window less its
/// default margin of silence (`live::policy::LONGEST_CLIP`, checked there). A
/// final incomplete frame can follow them and use a little of the margin.
pub const PIECE_FRAMES: usize = 28 * SAMPLE_RATE / FRAME_SAMPLES;

const _: () = assert!(MIN_PIECE_FRAMES <= PIECE_FRAMES);

/// No cut comes earlier than this in a piece (10s), since whisper does better
/// with more to go on.
pub const MIN_PIECE_FRAMES: usize = 10 * SAMPLE_RATE / FRAME_SAMPLES;

/// The fewest quiet frames that set the submit word apart from what was
/// said before it. A phrase like "Hey Jarvis" can have a pause of 260ms inside.
const MIN_WORD_GAP: usize = 10;

/// Maximum post-pause audio we are willing to discard as a submit word.
/// Classifier windows depend on the model, and a score rise does not locate
/// the start of the word. This two-second limit protects dictated speech.
const MAX_WORD_FRAMES: usize = 2 * SAMPLE_RATE / FRAME_SAMPLES;

/// A non-quiet piece of a recording that is still going on.
pub struct AudioPiece {
    /// Mono samples at 16 kHz.
    pub audio: Vec<f32>,
    /// There was no pause to cut in, so the cut may go through a word.
    pub forced: bool,
}

pub(crate) struct Sealed {
    pub range: Range<usize>,
    pub quiet: bool,
    pub forced: bool,
}

/// Piece boundaries for callers that already have a detector.
///
/// Supply each whole frame with its score. If the recording continues, call
/// [`Self::take_piece`] after each frame. At the end, use [`Self::into_audio`]
/// for the remainder, optionally after [`Self::remove_last_word`].
pub struct Boundary {
    threshold: Threshold,
    probabilities: Vec<Option<f32>>,
    audio: Vec<f32>,
    // Start of the scored frames in audio. Live keeps the prefix for pending jobs.
    open: usize,
    ended: bool,
    // Quiet frames immediately before this piece. The recording starts after a long pause.
    quiet_before: usize,
}

impl Boundary {
    /// Start a recording with the detector's speech threshold.
    pub fn new(threshold: Threshold) -> Self {
        Self {
            threshold,
            probabilities: Vec::new(),
            audio: Vec::new(),
            open: 0,
            ended: false,
            quiet_before: MIN_WORD_GAP,
        }
    }

    /// Add one 16 kHz mono frame. Pass `None` if the detector failed.
    /// Panics if a full piece is still waiting for [`Self::take_piece`].
    pub fn push_frame(&mut self, frame: &[f32; FRAME_SAMPLES], probability: Option<f32>) {
        assert!(!self.ended, "audio after the end");
        assert!(self.frames() < PIECE_FRAMES, "cut the full piece first");
        self.audio.extend_from_slice(frame);
        self.probabilities.push(probability);
        self.check_alignment();
    }

    /// Whole frames in the growing piece.
    pub fn frames(&self) -> usize {
        self.probabilities.len()
    }

    fn check_alignment(&self) {
        debug_assert_eq!(self.audio.len() - self.open, self.frames() * FRAME_SAMPLES);
    }

    pub(crate) fn audio(&self) -> &[f32] {
        &self.audio
    }

    pub(crate) fn open(&self) -> usize {
        self.open
    }

    pub(crate) fn ended(&self) -> bool {
        self.ended
    }

    pub(crate) fn probabilities(&self) -> &[Option<f32>] {
        &self.probabilities
    }

    pub(crate) fn threshold(&self) -> Threshold {
        self.threshold
    }

    pub(crate) fn is_quiet(&self, probability: Option<f32>) -> bool {
        self.threshold.is_known_quiet(probability)
    }

    pub(crate) fn is_speech(&self, probability: Option<f32>) -> bool {
        probability.is_some_and(|p| self.threshold.is_speech(p))
    }

    pub(crate) fn proposed_cut(&self) -> Cut {
        cut_point(&self.probabilities, self.threshold, MIN_PIECE_FRAMES)
    }

    /// Cut a full piece and release its samples. Returns nothing if the
    /// piece is still growing or the cut audio was entirely quiet.
    pub fn take_piece(&mut self) -> Option<AudioPiece> {
        let piece = self.cut()?;
        let audio = self.audio.drain(..self.open);
        self.open = 0;
        let result = (!piece.quiet).then(|| AudioPiece {
            audio: audio.collect(),
            forced: piece.forced,
        });
        self.check_alignment();
        result
    }

    /// Retain the audio for jobs and remember any pause that straddled the cut.
    pub(crate) fn cut(&mut self) -> Option<Sealed> {
        if self.frames() < PIECE_FRAMES {
            return None;
        }
        let cut = self.proposed_cut();
        self.quiet_before = self.probabilities[..cut.at]
            .iter()
            .rev()
            .take_while(|&&p| self.is_quiet(p))
            .count();
        self.probabilities.drain(..cut.at);
        let start = self.open;
        self.open += cut.at * FRAME_SAMPLES;
        self.check_alignment();
        Some(Sealed {
            range: start..self.open,
            quiet: self.quiet_before == cut.at,
            forced: !cut.in_pause,
        })
    }

    /// Return the remaining audio with a final incomplete frame. Discard
    /// both if every whole frame is quiet. Panics for a tail of a frame or more.
    pub fn into_audio(mut self, tail: &[f32]) -> Vec<f32> {
        if self.finish(tail).quiet {
            Vec::new()
        } else {
            self.audio
        }
    }

    pub(crate) fn finish(&mut self, tail: &[f32]) -> Sealed {
        assert!(!self.ended, "already finished");
        assert!(tail.len() < FRAME_SAMPLES, "tail contains a whole frame");
        // A tail alone is too short to transcribe. It only extends an audible piece.
        let quiet = self.probabilities.iter().all(|&p| self.is_quiet(p));
        self.audio.extend_from_slice(tail);
        let range = self.open..self.audio.len();
        self.open = range.end;
        self.probabilities.clear();
        self.ended = true;
        self.check_alignment();
        Sealed {
            range,
            quiet,
            forced: false,
        }
    }

    /// Remove a short submit word after a clear pause. Keep the audio and
    /// return false if the word is uncertain or would cross a previous cut.
    pub fn remove_last_word(&mut self) -> bool {
        let Some(start) = self.last_word_start() else {
            return false;
        };
        self.probabilities.truncate(start);
        self.audio.truncate(self.open + start * FRAME_SAMPLES);
        self.check_alignment();
        true
    }

    /// `None` also if there is no speech after the last clear pause. A softly
    /// spoken word may look like that, and what comes before was dictated.
    pub(crate) fn last_word_start(&self) -> Option<usize> {
        let mut start = self.probabilities.len();
        let mut gap = 0;
        let mut has_speech = false;
        for (i, &p) in self.probabilities.iter().enumerate().rev() {
            if self.is_quiet(p) {
                gap += 1;
            } else {
                gap = 0;
                start = i;
                has_speech |= self.is_speech(p);
            }
            if gap == MIN_WORD_GAP {
                break;
            }
        }
        if gap == start {
            // Quiet all the way back to the last cut.
            gap += self.quiet_before;
        }
        let short_enough = self.probabilities.len() - start <= MAX_WORD_FRAMES;
        (has_speech && gap >= MIN_WORD_GAP && short_enough).then_some(start)
    }
}

/// A recording: its pieces, and, with endpoint options, when it is over.
///
/// Feed whole scored frames with [`Self::push`]. A full piece must be cut
/// before the next frame: [`Self::take_piece`] after the frame that filled it,
/// once nothing about that frame ends the recording, as the listener does.
/// The partial frame at the end is the caller's, handed to [`Self::finish`].
pub struct Recording {
    boundary: Boundary,
    endpointer: Option<Endpointer>,
}

impl Recording {
    /// `endpoint` is `None` for a recording whose end the caller decides.
    pub fn new(threshold: Threshold, endpoint: Option<&EndpointOptions>) -> Self {
        Self {
            boundary: Boundary::new(threshold),
            endpointer: endpoint.map(Endpointer::new),
        }
    }

    /// Add one frame with its score, `None` if the detector failed, and say
    /// whether the endpoint options end the recording with it.
    pub fn push(&mut self, frame: &[f32; FRAME_SAMPLES], probability: Option<f32>) -> Option<End> {
        self.boundary.push_frame(frame, probability);
        self.endpointer.as_mut()?.push(probability)
    }

    /// Whether anything in the recording has counted as speech. Always false
    /// without endpoint options.
    pub fn has_speech(&self) -> bool {
        self.endpointer.as_ref().is_some_and(Endpointer::qualified)
    }

    /// Cut off a full piece and release its samples. Quiet pieces are
    /// discarded just as in `finish`, while the recording stays open.
    pub fn take_piece(&mut self) -> Option<AudioPiece> {
        self.boundary.take_piece()
    }

    /// Remove the submit word, just heard, from the end. See
    /// [`Boundary::remove_last_word`].
    pub fn remove_last_word(&mut self) -> bool {
        self.boundary.remove_last_word()
    }

    /// End the recording. Returns the audio not yet cut off with `tail`, less
    /// than a frame, after it, or nothing if every whole frame is quiet.
    pub fn finish(self, tail: &[f32]) -> Vec<f32> {
        self.boundary.into_audio(tail)
    }

    /// Cut a full piece and keep its samples, so that ranges stay indices
    /// from the start of the recording.
    pub(crate) fn cut(&mut self) -> Option<Sealed> {
        self.boundary.cut()
    }

    pub(crate) fn boundary(&self) -> &Boundary {
        &self.boundary
    }

    pub(crate) fn into_boundary(self) -> Boundary {
        self.boundary
    }

    #[cfg(test)]
    pub(crate) fn frames(&self) -> usize {
        self.boundary.frames()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEECH: Option<f32> = Some(0.9);
    const QUIET: Option<f32> = Some(0.1);
    const MAX_SECONDS: u32 = 300;

    fn options(no_speech_timeout_ms: u32, max_seconds: u32) -> EndpointOptions {
        EndpointOptions {
            threshold: Threshold::default(),
            silence_ms: 2000,
            min_speech_ms: 250,
            no_speech_timeout_ms,
            max_ms: max_seconds * 1000,
        }
    }

    fn recording() -> Recording {
        limited_recording(MAX_SECONDS)
    }

    fn limited_recording(max_seconds: u32) -> Recording {
        Recording::new(Threshold::default(), Some(&options(5000, max_seconds)))
    }

    /// Feed one probability per frame, cutting as the listener does. Every
    /// sample holds its frame's number.
    fn feed(recording: &mut Recording, probabilities: &[Option<f32>]) -> Vec<AudioPiece> {
        let mut pieces = Vec::new();
        for (i, &p) in probabilities.iter().enumerate() {
            assert_eq!(recording.push(&[i as f32; FRAME_SAMPLES], p), None);
            pieces.extend(recording.take_piece());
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
        assert!(!pieces[0].forced);
        assert_eq!(pieces[0].audio.len(), 410 * FRAME_SAMPLES);

        let mut all = pieces[0].audio.clone();
        all.extend(recording.finish(&[1000.0; 5]));
        let expected: Vec<f32> = (0..1000 * FRAME_SAMPLES + 5)
            .map(|i| (i / FRAME_SAMPLES) as f32)
            .collect();
        assert!(all == expected);
    }

    #[test]
    fn without_a_pause_it_cuts_where_speech_is_least_likely() {
        let mut probabilities = vec![SPEECH; PIECE_FRAMES];
        probabilities[500] = Some(0.2); // one frame is not a pause
        let pieces = feed(&mut recording(), &probabilities);
        assert!(pieces[0].forced);
        assert_eq!(pieces[0].audio.len(), 501 * FRAME_SAMPLES);
    }

    #[test]
    fn failed_frames_are_kept_and_are_not_a_pause() {
        let mut probabilities = vec![SPEECH; PIECE_FRAMES];
        probabilities[400..450].fill(None);
        probabilities[600..605].fill(QUIET);
        let pieces = feed(&mut recording(), &probabilities);
        assert_eq!(pieces[0].audio.len(), 602 * FRAME_SAMPLES);

        let mut recording = recording();
        feed(&mut recording, &[QUIET, None, QUIET]);
        assert_eq!(recording.finish(&[]).len(), 3 * FRAME_SAMPLES);
    }

    /// How many frames are left of these after removing the submit word.
    fn left_of(parts: &[(Option<f32>, usize)]) -> Option<usize> {
        let mut recording = recording();
        let frames: Vec<_> = parts
            .iter()
            .flat_map(|&(p, n)| std::iter::repeat_n(p, n))
            .collect();
        feed(&mut recording, &frames);
        let removed = recording.remove_last_word();
        removed.then_some(recording.frames())
    }

    #[test]
    fn the_submit_word_is_what_follows_the_last_clear_pause() {
        let said = [(SPEECH, 50), (QUIET, 10)];
        let left = |word: &[(Option<f32>, usize)]| left_of(&[&said, word].concat());
        assert_eq!(left(&[(SPEECH, 30)]), Some(60));
        // Heard a little after it ended, with a breath or a fault in between.
        assert_eq!(left(&[(SPEECH, 30), (QUIET, 8), (None, 1)]), Some(60));
        assert_eq!(left(&[(SPEECH, 30), (QUIET, 8), (Some(0.4), 1)]), Some(60));
        // A short pause can be inside the word.
        assert_eq!(left(&[(SPEECH, 12), (QUIET, 8), (SPEECH, 20)]), Some(60));
        // Too long for one word.
        assert_eq!(left(&[(SPEECH, 62)]), Some(60));
        assert_eq!(left(&[(SPEECH, 63)]), None);
    }

    #[test]
    fn without_a_clear_pause_the_submit_word_stays() {
        assert_eq!(left_of(&[(SPEECH, 50), (QUIET, 9), (SPEECH, 30)]), None);
        assert_eq!(left_of(&[(SPEECH, 50), (None, 20), (SPEECH, 30)]), None);
        assert_eq!(left_of(&[(QUIET, 20)]), None);
        // A word too soft for the VAD, after something dictated.
        let soft = [(SPEECH, 20), (QUIET, 10), (Some(0.4), 20)];
        assert_eq!(left_of(&soft), None);
    }

    #[test]
    fn the_submit_word_can_be_all_there_is() {
        assert_eq!(left_of(&[(SPEECH, 30)]), Some(0));
        assert_eq!(left_of(&[(QUIET, 5), (SPEECH, 30)]), Some(5));
    }

    #[test]
    fn a_pause_that_was_cut_in_two_still_counts() {
        let word_after = |pause: usize| {
            let mut probabilities = vec![SPEECH; PIECE_FRAMES + 10];
            probabilities[PIECE_FRAMES - 20 - pause..PIECE_FRAMES - 20].fill(QUIET);
            let mut recording = recording();
            assert_eq!(feed(&mut recording, &probabilities).len(), 1);
            recording.remove_last_word()
        };
        assert!(word_after(10));
        assert!(!word_after(9));

        // Cut in the middle of speech.
        let mut recording = recording();
        let mut probabilities = vec![SPEECH; PIECE_FRAMES];
        probabilities[PIECE_FRAMES - 30] = Some(0.6);
        assert!(feed(&mut recording, &probabilities)[0].forced);
        assert!(!recording.remove_last_word());
    }

    #[test]
    fn quiet_cuts_are_discarded_while_waiting_for_speech() {
        let mut recording =
            Recording::new(Threshold::default(), Some(&options(90_000, MAX_SECONDS)));
        assert!(feed(&mut recording, &[QUIET; PIECE_FRAMES * 2]).is_empty());
        assert!(recording.frames() < PIECE_FRAMES);
        assert!(!recording.has_speech());
        assert!(feed(&mut recording, &[SPEECH; 10]).is_empty());
        assert!(recording.has_speech());
        assert!(!recording.finish(&[]).is_empty());
    }

    #[test]
    fn continuous_speech_ends_at_the_injected_limit() {
        let mut recording = limited_recording(1);
        let frame = [0.0; FRAME_SAMPLES];
        let frames = SAMPLE_RATE / FRAME_SAMPLES;
        for _ in 1..frames {
            assert_eq!(recording.push(&frame, SPEECH), None);
        }
        assert_eq!(recording.push(&frame, SPEECH), Some(End::Limit));
    }

    #[test]
    fn a_quiet_rest_is_dropped() {
        let mut recording = recording();
        feed(&mut recording, &[QUIET; 50]);
        assert!(recording.finish(&[0.0; 5]).is_empty());
    }

    #[test]
    fn without_endpoint_options_only_the_caller_ends_it() {
        let mut recording = Recording::new(Threshold::default(), None);
        let frame = [0.0; FRAME_SAMPLES];
        for _ in 0..PIECE_FRAMES {
            assert_eq!(recording.push(&frame, None), None);
        }
        assert!(!recording.has_speech());
        assert_eq!(recording.finish(&[]).len(), PIECE_FRAMES * FRAME_SAMPLES);
    }
}
