//! Finds speech in 16 kHz mono audio, in pure Rust.
//!
//! [`Silero`] is the network of Silero VAD, which gives the probability that someone speaks in each
//! frame of 32 ms. It runs on one thread and takes a small part of it, on any CPU.
//!
//! - For a whole clip, [`Silero::speech`] gives the ranges with speech in it. Whisper writes words
//!   for audio without speech, so give it those ranges only, and nothing if there are none.
//! - For audio that is still arriving, feed a [`Stream`] and let an [`Endpointer`] decide when the
//!   speaker is done. [`cut_point`] finds a place to divide a recording that gets too long.
//!
//! The [`policy`] module makes these decisions from scores alone. When
//! [`Stream::push`] fails, pass [`Score::Failed`] so the failure counts
//! toward the fault limit without creating a pause.
//!
//! Samples are floats with a full scale of 1. The module knows nothing about audio devices, speech to
//! text or any program's configuration.
//!
//! With `vad` as its only feature, this crate also builds for a browser, as `wasm32-unknown-unknown`.
//! There are no files there, so [`Silero::load`] fails: fetch the model and give it to
//! [`Silero::from_bytes`]. The tests are also run as such a module, in Node.js, and hold the
//! probabilities to the same limit as on other targets.
//!
//! Some parts are adapted from other projects. `THIRD-PARTY-NOTICES.md` in this crate lists them with
//! their copyright notices, and has to go along with every copy.

mod error;
mod file;
mod frame;
mod network;
pub mod policy;
mod silero;

pub use crate::onnx::Error as OnnxError;
pub use crate::onnx::recognize::{Fingerprint, KnownNetwork, ModelError};
pub use error::{Error, FrameError, OptionError, Result};
pub use frame::{FrameBuffer, Frames};
pub use policy::{
    ClipOptions, Cut, End, EndpointOptions, Endpointer, Threshold, Verdict, cut_point,
    speech_ranges,
};
pub use silero::{FileFingerprint, Silero, Stream};

/// A frame the detector heard, or a failure that provides no evidence either way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Score {
    Heard(crate::Probability),
    Failed,
}

#[cfg(test)]
impl Score {
    pub(crate) const fn heard(value: f32) -> Self {
        Self::Heard(crate::Probability::new(value).expect("a probability"))
    }
}

/// Samples in a frame, the unit that speech is judged in: 32 ms.
pub const FRAME_SAMPLES: usize = 512;
