//! The listener's recording. Only the listener built with live needs the
//! transcription window. Standalone word detection has no engine dependency.

use crate::listen::{Heard, Observation};
use crate::segmentation::{Boundary, Sealed};
use crate::vad::{End, EndpointOptions, Endpointer, FRAME_SAMPLES, Threshold};

pub(crate) struct Recording {
    boundary: Boundary,
    endpointer: Option<Endpointer>,
}

pub(crate) enum Progress {
    Continued(Option<Sealed>),
    Finished {
        reason: &'static str,
        word_removed: bool,
    },
    Abandoned {
        reason: &'static str,
    },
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

    /// Enough speech to keep an interrupted dictation after a wake word.
    pub(crate) fn qualified(&self) -> bool {
        self.endpointer.as_ref().is_some_and(Endpointer::qualified)
    }

    /// Decide the fate of this frame before sealing a full piece. A word
    /// wins over the endpoint, even on the frame that fills the piece.
    pub(crate) fn push(
        &mut self,
        frame: &[f32; FRAME_SAMPLES],
        probability: Option<f32>,
        heard: Heard,
        observe: &mut dyn FnMut(Observation<'_>),
    ) -> Progress {
        self.boundary.push_frame(frame, probability);
        let end = self.endpointer.as_mut().and_then(|e| e.push(probability));
        if end == Some(End::Fault) {
            observe(Observation::VadFault);
        }
        if heard.cancel {
            return Progress::Abandoned {
                reason: "cancel word",
            };
        }
        if heard.submit {
            let word_removed = self.boundary.remove_last_word();
            if !word_removed {
                observe(Observation::SubmitWithoutPause);
            }
            return Progress::Finished {
                reason: "submit word",
                word_removed,
            };
        }
        let reason = match end {
            None => return Progress::Continued(self.boundary.cut()),
            Some(End::Silence) => "silence",
            Some(End::Limit) => "it reached the maximum length",
            Some(End::Fault) => {
                let reason = "the VAD keeps failing";
                if !self.qualified() {
                    return Progress::Abandoned { reason };
                }
                reason
            }
            Some(End::NoSpeech) => {
                return Progress::Abandoned {
                    reason: "no speech",
                };
            }
        };
        Progress::Finished {
            reason,
            word_removed: false,
        }
    }

    pub(crate) fn seal_rest(&mut self, tail: &[f32]) -> Sealed {
        self.boundary.finish(tail)
    }

    pub(crate) fn finish(mut self, tail: &[f32]) -> (Boundary, Sealed) {
        let rest = self.seal_rest(tail);
        (self.boundary, rest)
    }
}

#[cfg(test)]
mod tests;
