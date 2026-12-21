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
//! Samples are floats with a full scale of 1. The module knows nothing about audio devices, speech to
//! text or any program's configuration.
//!
//! Some parts are adapted from other projects. `THIRD-PARTY-NOTICES.md` in this crate lists them with
//! their copyright notices, and has to go along with every copy.

mod attempt;
mod clip;
mod cut;
mod endpoint;
mod error;
mod file;
mod frame;
mod network;
mod silero;
mod threshold;

pub use crate::onnx::recognize::ModelError;
pub use clip::{ClipOptions, speech_ranges};
pub use cut::{Cut, cut_point};
pub use endpoint::{End, EndpointOptions, Endpointer};
pub use error::{Error, OptionError, Result};
pub use frame::FrameBuffer;
pub use silero::{Silero, Stream};
pub use threshold::Threshold;

/// Samples per second of the audio.
pub const SAMPLE_RATE: usize = 16_000;

/// Samples in a frame, the unit that speech is judged in.
pub const FRAME_SAMPLES: usize = 512;

const _: () = assert!((FRAME_SAMPLES * 1000).is_multiple_of(SAMPLE_RATE));

/// Milliseconds of audio in a frame.
#[allow(clippy::cast_possible_truncation)]
pub const FRAME_MS: u32 = (FRAME_SAMPLES * 1000 / SAMPLE_RATE) as u32;

/// The whole frames in a time, but at least one.
const fn frames(ms: u32) -> usize {
    let whole = whole_frames(ms);
    if whole == 0 { 1 } else { whole }
}

/// The whole frames in a time, including zero for sub-frame durations.
const fn whole_frames(ms: u32) -> usize {
    (ms / FRAME_MS) as usize
}
