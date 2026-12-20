//! Text while someone speaks.
//!
//! [`Live`] takes 16 kHz mono audio as it arrives and hands out [`Job`]s: transcriptions of the
//! audio so far, which the caller runs on [`rost_whisper::Engine`] on a thread of its own, without
//! holding `Live`, and hands back with [`Live::apply`]. [`Live::snapshot`] gives the text so far in
//! two parts: words that will not change any more, and words that still may.
//!
//! What the final text is:
//!
//! - The recording is divided into pieces only when what is not divided yet reaches 28 s, at the
//!   longest pause that leaves at least 10 s before it, or else after the frame least like speech.
//!   That is the rule røst types by. Pieces do not overlap and are transcribed on their own, with no
//!   text from another piece, and their texts are joined.
//! - So a recording of up to 28 s is transcribed in one call on all of it, and its final text is
//!   exactly what that call gives, with the same options.
//! - A piece is left out if every whole frame of it is clearly quiet. A frame the detector failed on
//!   is not quiet. Less than a frame at the very end goes with the last piece.
//!
//! What is shown while someone speaks:
//!
//! - Committed: the texts of the pieces already cut off and transcribed. They never change.
//! - Tentative: the last transcription of the piece still growing. It may change with every job, and
//!   it disappears when its piece is cut, until the rest after the cut is transcribed again.
//! - Nothing is shown for a growing piece before the detector has heard speech in it, since the
//!   model writes words for silence. That does not decide what the final text is.
//!
//! Jobs come in order of need: a piece cut off and not transcribed yet first, then the growing
//! piece if it has more audio than when it was last transcribed. A caller that runs one job after
//! the other, and pushes all audio that arrived before asking for the next, shows text that is
//! about one transcription old. The last transcription of the growing piece is reused for the final
//! text if it covered exactly the audio of the last piece.
//!
//! Text is passed on as the model wrote it, repetitions and all.

use std::ops::Range;

use rost_vad::{FRAME_SAMPLES, Stream, Threshold, cut_point};
use rost_whisper::{Cancel, Engine, Result, TranscribeOptions, Transcript};

#[cfg(test)]
mod tests;

/// Frames in the longest piece: 28 s, which whisper takes without losing the silence it is given
/// after the audio.
pub const PIECE_FRAMES: usize = 28 * 16_000 / FRAME_SAMPLES;

/// No cut comes earlier than this in a piece (10 s), since whisper does better with more to go on.
pub const MIN_PIECE_FRAMES: usize = 10 * 16_000 / FRAME_SAMPLES;

/// Audio that is arriving, divided into pieces, and the text of each.
pub struct Live {
    detector: Option<Stream>,
    threshold: Threshold,
    /// All audio received, from the start of the recording.
    audio: Vec<f32>,
    /// One per whole frame of `audio` from `open`, `None` where the detector failed.
    probabilities: Vec<Option<f32>>,
    /// Where the growing piece starts, in samples.
    open: usize,
    /// Whether the growing piece has a frame of speech in it.
    heard: bool,
    pieces: Vec<Piece>,
    /// The last transcription of the growing piece, and the samples it covered.
    tentative: Option<(Range<usize>, String)>,
    /// The longest range of the growing piece a job was handed out for.
    asked: usize,
    ended: bool,
}

/// A piece that has been cut off.
struct Piece {
    range: Range<usize>,
    text: Option<String>,
    /// Handed out as a job and not applied yet.
    asked: bool,
}

/// A transcription the caller should run.
pub struct Job {
    /// Samples from the start of the recording.
    pub range: Range<usize>,
    samples: Vec<f32>,
}

impl Job {
    /// The samples to transcribe.
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// Transcribes them. Use the same options for every job of a recording: a result is reused for
    /// the final text when it covers the same samples.
    pub fn run(
        &self,
        engine: &Engine,
        options: &TranscribeOptions,
        cancel: Cancel<'_>,
    ) -> Result<Transcript> {
        engine.transcribe(&self.samples, options, cancel)
    }
}

/// The text so far.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    /// Text that will not change any more.
    pub committed: String,
    /// Text that may still change. It follows `committed`.
    pub tentative: String,
    /// The samples, from the start of the recording, that `tentative` was transcribed from.
    pub tentative_range: Option<Range<usize>>,
    /// Samples received.
    pub received: usize,
    /// The recording has ended and every piece has its text, so `committed` is the final text.
    pub done: bool,
}

impl Live {
    /// `detector` hears the audio from its start. Without one, no frame is taken for speech or
    /// silence, so nothing is left out and nothing is shown before the end.
    pub fn new(detector: Option<Stream>, threshold: Threshold) -> Self {
        Self {
            detector,
            threshold,
            audio: Vec::new(),
            probabilities: Vec::new(),
            open: 0,
            heard: false,
            pieces: Vec::new(),
            tentative: None,
            asked: 0,
            ended: false,
        }
    }

    /// Adds audio. Cuts off a piece when the growing one is full and more audio comes, so that a
    /// recording that ends at exactly 28 s is still one piece.
    pub fn push(&mut self, samples: &[f32]) {
        assert!(samples.is_empty() || !self.ended, "audio after the end");
        for &sample in samples {
            self.audio.push(sample);
            if self.audio.len() - self.open == (self.probabilities.len() + 1) * FRAME_SAMPLES {
                self.frame_done();
            }
        }
    }

    /// The last whole frame has arrived.
    fn frame_done(&mut self) {
        let end = self.audio.len();
        let frame: &[f32; FRAME_SAMPLES] = self.audio[end - FRAME_SAMPLES..]
            .try_into()
            .expect("a whole frame");
        let probability = self.detector.as_mut().and_then(|d| d.push(frame).ok());
        self.judged(probability);
    }

    /// The frame that just arrived has this probability of speech.
    fn judged(&mut self, probability: Option<f32>) {
        if self.probabilities.len() == PIECE_FRAMES {
            self.cut();
        }
        self.heard |= probability.is_some_and(|p| self.threshold.is_speech(p));
        self.probabilities.push(probability);
    }

    fn is_quiet(&self, probability: Option<f32>) -> bool {
        probability.is_some_and(|p| self.threshold.is_quiet(p))
    }

    /// Cuts the full growing piece, before the frame that just arrived.
    fn cut(&mut self) {
        let cut = cut_point(&self.probabilities, self.threshold, MIN_PIECE_FRAMES);
        let quiet = self.probabilities[..cut.at]
            .iter()
            .all(|&p| self.is_quiet(p));
        let end = self.open + cut.at * FRAME_SAMPLES;
        if !quiet {
            self.pieces.push(Piece {
                range: self.open..end,
                text: None,
                asked: false,
            });
        }
        self.probabilities.drain(..cut.at);
        self.open = end;
        let threshold = self.threshold;
        self.heard = self
            .probabilities
            .iter()
            .any(|p| p.is_some_and(|p| threshold.is_speech(p)));
        self.tentative = None;
        self.asked = 0;
    }

    /// The recording is over. What has not been cut off becomes the last piece, unless every whole
    /// frame of it is quiet. The last transcription of the growing piece is its text if it covered
    /// exactly that.
    pub fn end(&mut self) {
        if self.ended {
            return;
        }
        self.ended = true;
        let range = self.open..self.audio.len();
        if self.probabilities.iter().all(|&p| self.is_quiet(p)) {
            self.tentative = None;
            return;
        }
        let text = match &self.tentative {
            Some((covered, text)) if *covered == range => Some(text.clone()),
            _ => None,
        };
        if text.is_some() {
            self.tentative = None;
        }
        // A job for exactly this audio may still be running. Its result will do.
        let asked = text.is_none() && self.asked == range.len();
        self.pieces.push(Piece { range, text, asked });
        self.open = self.audio.len();
        self.probabilities.clear();
    }

    /// The most urgent transcription, or `None` if there is nothing new to do.
    pub fn job(&mut self) -> Option<Job> {
        if let Some(piece) = self
            .pieces
            .iter_mut()
            .find(|p| p.text.is_none() && !p.asked)
        {
            piece.asked = true;
            let range = piece.range.clone();
            return Some(self.job_for(range));
        }
        let end = self.audio.len();
        if self.ended || !self.heard || end <= self.open + self.asked {
            return None;
        }
        self.asked = end - self.open;
        Some(self.job_for(self.open..end))
    }

    fn job_for(&self, range: Range<usize>) -> Job {
        Job {
            samples: self.audio[range.clone()].to_vec(),
            range,
        }
    }

    /// Hands back the result of a job. One for audio that has been cut off since is used only if a
    /// piece covers exactly that audio.
    pub fn apply(&mut self, range: &Range<usize>, transcript: &Transcript) {
        let text = transcript.text();
        if let Some(piece) = self.pieces.iter_mut().find(|p| p.range == *range) {
            if piece.text.is_none() {
                piece.text = Some(text);
                piece.asked = false;
            }
            if self.ended {
                // It was the growing piece, and now has its final text.
                self.tentative = None;
            }
            return;
        }
        let newer = self
            .tentative
            .as_ref()
            .is_none_or(|(covered, _)| covered.end < range.end);
        if !self.ended && range.start == self.open && newer {
            self.tentative = Some((range.clone(), text));
        }
    }

    /// A job that failed or was given up. Its piece is handed out again.
    pub fn abandon(&mut self, range: &Range<usize>) {
        if let Some(piece) = self.pieces.iter_mut().find(|p| p.range == *range) {
            piece.asked = false;
        } else if range.start == self.open {
            self.asked = self.tentative.as_ref().map_or(0, |(r, _)| r.end - r.start);
        }
    }

    pub fn snapshot(&self) -> Snapshot {
        let done_until = self
            .pieces
            .iter()
            .position(|p| p.text.is_none())
            .unwrap_or(self.pieces.len());
        let mut committed = String::new();
        for text in self.pieces[..done_until]
            .iter()
            .filter_map(|p| p.text.as_deref())
        {
            join(&mut committed, text);
        }
        // Text after a piece without its text yet would be out of order. The growing piece keeps
        // its last text after the end, until its final one comes.
        let all_done = done_until == self.pieces.len();
        let (tentative, tentative_range) = match &self.tentative {
            Some((range, text))
                if self.pieces[done_until..]
                    .iter()
                    .all(|p| p.range.start >= range.start) =>
            {
                (text.clone(), Some(range.clone()))
            }
            _ => (String::new(), None),
        };
        Snapshot {
            committed,
            tentative,
            tentative_range,
            received: self.audio.len(),
            done: self.ended && all_done,
        }
    }

    /// The final text, once [`Snapshot::done`].
    pub fn text(&self) -> Option<String> {
        let snapshot = self.snapshot();
        snapshot.done.then_some(snapshot.committed)
    }

    /// The pieces cut off so far, in samples.
    pub fn pieces(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.pieces.iter().map(|p| p.range.clone())
    }
}

/// Joins the texts of two pieces with one space.
fn join(text: &mut String, more: &str) {
    if more.is_empty() {
        return;
    }
    if !text.is_empty() {
        text.push(' ');
    }
    text.push_str(more);
}

/// Transcribes a whole recording as [`Live`] would in the end, one piece after the other.
pub fn transcribe(
    engine: &Engine,
    options: &TranscribeOptions,
    detector: Option<Stream>,
    threshold: Threshold,
    samples: &[f32],
    cancel: Cancel<'_>,
) -> Result<String> {
    let mut live = Live::new(detector, threshold);
    live.push(samples);
    live.end();
    while let Some(job) = live.job() {
        let transcript = job.run(engine, options, cancel)?;
        live.apply(&job.range, &transcript);
    }
    Ok(live.text().unwrap_or_default())
}
