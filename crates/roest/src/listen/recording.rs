//! The listener's recording. Only the listener built with live needs the
//! transcription window. Standalone word detection has no engine dependency.

use crate::listen::{Dropped, Heard, Kept, SubmitWord, WordKept};
use crate::segmentation::{Boundary, NoWord, Sealed};
use crate::vad::{End, EndpointOptions, Endpointer, FRAME_SAMPLES, Frames, Score, Threshold};

/// Quiet frames before a possible submit word that are checked with it, for
/// a beginning too soft for the VAD.
const WORD_LEAD_IN: Frames = Frames::new(6);

pub(crate) struct Recording {
    boundary: Boundary,
    endpointer: Option<Endpointer>,
    submit_word: Option<SubmitWord>,
}

/// The end of a recording that a submit word ended, for a check of whether
/// anything but the word is in what would go.
pub(super) struct LastSaid {
    /// What would go, after the quiet just before it.
    pub audio: Vec<f32>,
    /// Where in the audio that begins.
    pub start: usize,
}

pub(crate) enum Progress {
    Continued(Option<Sealed>),
    Ended(Result<Kept, Dropped>),
}

impl Recording {
    pub(crate) fn endpointed(options: &EndpointOptions) -> Self {
        Self {
            boundary: Boundary::new(options.threshold),
            endpointer: Some(Endpointer::new(options)),
            submit_word: None,
        }
    }

    pub(crate) fn open_ended(threshold: Threshold) -> Self {
        Self {
            boundary: Boundary::new(threshold),
            endpointer: None,
            submit_word: None,
        }
    }

    pub(crate) fn boundary(&self) -> &Boundary {
        &self.boundary
    }

    pub(super) fn release_cut(&mut self) {
        self.boundary.release_cut(WORD_LEAD_IN);
    }

    /// Enough speech to keep a dictation after a wake word when nobody asked for it to be kept.
    pub(crate) fn qualified(&self) -> bool {
        self.endpointer.as_ref().is_some_and(Endpointer::qualified)
    }

    /// How much more silence ends this recording, if silence can end it by now.
    pub(super) fn silence_left(&self) -> Option<Frames> {
        self.endpointer.as_ref()?.silence_left()
    }

    /// What the submit word that ended this recording took with it.
    pub(super) fn submit_word(&self) -> Option<SubmitWord> {
        self.submit_word
    }

    /// Cancel wins even when both words rise on the same embedding. Submit
    /// asks for whatever was said, so it keeps speech of any length. If there
    /// was none, the piece is quiet and has no text.
    ///
    /// To submit is one decision and to remove audio another. The pauses only
    /// propose where the word began, since speech right before it looks the
    /// same. `alone` listens to the audio, up to the end of `tail`, and can only
    /// refuse. In doubt the word stays, since a word too many does less harm
    /// than losing what was dictated.
    pub(super) fn command(
        &mut self,
        heard: Heard,
        tail: &[f32],
        alone: impl FnOnce(&LastSaid) -> Result<(), WordKept>,
    ) -> Option<Result<Kept, Dropped>> {
        if heard.cancel {
            return Some(Err(Dropped::CancelWord));
        }
        if !heard.submit {
            return None;
        }
        let word = match self.remove_word(tail, alone) {
            Ok(word) => word,
            Err(why) => SubmitWord::Kept(why),
        };
        self.submit_word = Some(word);
        Some(Ok(Kept::SubmitWord {
            removed: matches!(word, SubmitWord::Removed { .. }),
        }))
    }

    fn remove_word(
        &mut self,
        tail: &[f32],
        alone: impl FnOnce(&LastSaid) -> Result<(), WordKept>,
    ) -> Result<SubmitWord, WordKept> {
        let start = self.boundary.last_word().map_err(|why| match why {
            NoWord::Pause => WordKept::NoPause,
            NoWord::Speech => WordKept::NoSpeech,
        })?;
        let through = self.boundary.len();
        let end = through + tail.len();
        // The start of a recording counts as a pause, with nothing before it.
        // A cut leaves its audio, which can be listened to but not removed.
        let lead_in = WORD_LEAD_IN.min(Frames::whole_in(start)).samples();
        alone(&LastSaid {
            audio: [self.boundary.samples(start - lead_in..through), tail].concat(),
            start: lead_in,
        })?;
        self.boundary.remove_from(start);
        Ok(SubmitWord::Removed { start, end })
    }

    /// Take a submit word that the pauses set apart to be alone.
    #[cfg(test)]
    pub(crate) fn push(
        &mut self,
        frame: &[f32; FRAME_SAMPLES],
        score: Score,
        heard: Heard,
    ) -> Progress {
        self.advance(frame, score, heard, |_| Ok(()))
    }

    /// Decide the fate of this frame before sealing a full piece. A word
    /// wins over the endpoint, even on the frame that fills the piece.
    pub(super) fn advance(
        &mut self,
        frame: &[f32; FRAME_SAMPLES],
        score: Score,
        heard: Heard,
        alone: impl FnOnce(&LastSaid) -> Result<(), WordKept>,
    ) -> Progress {
        self.boundary.push_frame(frame, score);
        let end = self.endpointer.as_mut().and_then(|e| e.push(score));
        if let Some(command) = self.command(heard, &[], alone) {
            return Progress::Ended(command);
        }
        let outcome = match end {
            None => return Progress::Continued(self.boundary.cut()),
            Some(End::Silence) => Ok(Kept::Silence),
            Some(End::Limit) if !self.qualified() => Err(Dropped::NoSpeech),
            Some(End::Limit) => Ok(Kept::Limit),
            Some(End::Fault) if self.qualified() => Ok(Kept::VadFault),
            Some(End::Fault) => Err(Dropped::VadFault),
            Some(End::NoSpeech) => Err(Dropped::NoSpeech),
        };
        Progress::Ended(outcome)
    }

    // The live test harness keeps the recording to schedule jobs after the end.
    #[cfg(test)]
    pub(crate) fn seal_rest(&mut self, tail: &[f32]) -> Sealed {
        self.boundary.finish(tail)
    }

    pub(crate) fn finish(mut self, tail: &[f32]) -> (Boundary, Sealed) {
        let rest = self.boundary.finish(tail);
        (self.boundary, rest)
    }
}

#[cfg(test)]
mod tests;
