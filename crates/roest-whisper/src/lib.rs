//! Whisper speech-to-text on the CPU, in pure Rust.
//!
//! The input is 16 kHz mono `f32` audio, the output text segments. The crate knows nothing about
//! audio devices, wake words, voice detection or any program's configuration.
//!
//! Each machine builds its own binary and may use `target-cpu=native`. [`kernels::Isa`] selects
//! kernels at run time based on the CPU's supported instructions.
//!
//! How a transcription flows:
//!
//! 1. [`loader`] reads a model file into a [`model::Model`]. Weights are packed by [`kernels`].
//! 2. [`mel`] turns the clip into a log-mel spectrogram.
//! 3. [`encoder`] encodes a window of it.
//! 4. [`decoder`] runs the text decoder over that window, behind [`token_model::TokenModel`].
//! 5. [`decoding`] searches for the best text through that trait.
//! 6. [`Engine`] loops over the windows of the clip.
//!
//! The modules are public so that benchmarks and comparisons can run one stage at a time. Programs
//! need only what is re-exported here.
//!
//! Some parts are adapted from other projects. `THIRD-PARTY-NOTICES.md` in this crate lists them with
//! their copyright notices, and has to go along with every copy.

#![deny(clippy::undocumented_unsafe_blocks)]

/// The example in the crate's readme, compiled as a doctest.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

pub mod beams;
pub mod cancel;
pub mod cpu;
pub mod decoder;
pub mod decoding;
pub mod encoder;
pub mod engine;
pub mod error;
pub mod kernels;
pub mod language;
pub mod layers;
pub mod loader;
pub mod mel;
pub mod model;
pub mod options;
pub mod pool;
#[cfg(test)]
mod reference;
pub mod token_model;
pub mod transcript;
pub mod units;
pub mod vocab;

pub use cancel::Cancel;
pub use engine::{Engine, EngineOptions, GrowingClip, PreparedOptions, PreparedPreview};
pub use error::{Error, ModelError, OptionError, Result};
pub use language::Language;
pub use loader::WeightFormat;
pub use options::{
    AudioContext, BeamWidth, PreviewOptions, Prompt, TemperatureLadder, Thresholds, Timing,
    TranscribeOptions,
};
pub use transcript::{
    MelWork, Recovery, Segment, StopReason, Transcript, TranscriptionReport, WindowReport, Work,
};
pub use units::{ContextLength, Frames, Positions};

/// Samples per second of the input audio.
pub const SAMPLE_RATE: usize = 16_000;

/// Samples between two mel frames: 10 ms.
const SAMPLES_PER_FRAME: usize = 160;

/// Mel frames per encoder position, which is the stride of the encoder's second convolution.
const FRAMES_PER_POSITION: usize = 2;

/// The full audio window of every supported model: 30 s.
pub const WINDOW_POSITIONS: Positions = Positions::covering(Frames::from_secs(30));

/// Plausibility ceiling for alphanumeric characters per second of speech, for
/// [`transcript::fits_speech_rate`].
const MAX_LETTERS_PER_SECOND: usize = 20;

const FRAMES_PER_SECOND: usize = SAMPLE_RATE / SAMPLES_PER_FRAME;
