//! The listener's recording. Only the listener built with live needs the
//! transcription window. Standalone word detection has no engine dependency.

use crate::listen::{Dropped, Heard, Kept};
use crate::segmentation::{Boundary, Sealed};
use crate::vad::{End, EndpointOptions, Endpointer, FRAME_SAMPLES, Score, Threshold};

pub(crate) struct Recording {
    boundary: Boundary,
    endpointer: Option<Endpointer>,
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
        }
    }

    pub(crate) fn open_ended(threshold: Threshold) -> Self {
        Self {
            boundary: Boundary::new(threshold),
            endpointer: None,
        }
    }

    pub(crate) fn boundary(&self) -> &Boundary {
        &self.boundary
    }

    /// Enough speech to keep a dictation after a wake word when nobody asked for it to be kept.
    pub(crate) fn qualified(&self) -> bool {
        self.endpointer.as_ref().is_some_and(Endpointer::qualified)
    }

    /// Cancel wins even when both words rise on the same embedding. Submit
    /// asks for whatever was said, so it keeps speech of any length. If there
    /// was none, the piece is quiet and has no text.
    pub(super) fn command(&mut self, heard: Heard) -> Option<Result<Kept, Dropped>> {
        if heard.cancel {
            Some(Err(Dropped::CancelWord))
        } else if heard.submit {
            Some(Ok(Kept::SubmitWord {
                removed: self.boundary.remove_last_word(),
            }))
        } else {
            None
        }
    }

    /// Decide the fate of this frame before sealing a full piece. A word
    /// wins over the endpoint, even on the frame that fills the piece.
    pub(crate) fn push(
        &mut self,
        frame: &[f32; FRAME_SAMPLES],
        score: Score,
        heard: Heard,
    ) -> Progress {
        self.boundary.push_frame(frame, score);
        let end = self.endpointer.as_mut().and_then(|e| e.push(score));
        if let Some(command) = self.command(heard) {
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
