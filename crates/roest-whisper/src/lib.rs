//! Whisper speech-to-text on the CPU, in pure Rust.
//!
//! The input is 16 kHz mono `f32` audio, the output text segments. The crate does not read audio
//! files, resample or detect speech. The API can change in any release before 1.0.
//!
//! Load an [`Engine`], prepare [`TranscribeOptions`] on it, and transcribe a clip or a
//! [`GrowingClip`]:
//!
//! ```no_run
//! use std::path::Path;
//!
//! use roest_whisper::{Cancel, Engine, EngineOptions, Language, TranscribeOptions};
//!
//! # fn main() -> roest_whisper::Result<()> {
//! let engine = Engine::load(Path::new("ggml-model-q5_0.bin"), &EngineOptions::default())?;
//! let options = engine.prepare_options(TranscribeOptions::new(Language::NORWEGIAN))?;
//! # let samples: Vec<f32> = Vec::new();
//! let report = engine.transcribe(&samples, &options, Cancel::never())?;
//! println!("{}", report.transcript.text());
//! # Ok(())
//! # }
//! ```
//!
//! [`Engine::load`] says which model files it takes. The readme says where to get them.
//! [`transcript`] has the rules by which segments become text, for a program that filters them first.
//!
//! Build with optimizations, or a transcription can take minutes. To have them for this crate in
//! debug builds too, set `opt-level = 3` under `[profile.dev.package.roest-whisper]` in the
//! `Cargo.toml` at the root of your workspace.
//!
//! On x86_64 the engine selects kernels at run time, see [`KernelLevel`]. Other architectures
//! use the scalar kernels. Build for the oldest CPU you intend to run on. A build with
//! `target-cpu=native` can require the build machine's instructions even in scalar code.
//!
//! The feature `bench` adds a module with single stages of the engine, for this project's own
//! benchmarks. It is not for programs, and nothing in it is kept from one version to the next.
//!
//! Some parts are adapted from other projects. `THIRD-PARTY-NOTICES.md` in this crate lists them with
//! their copyright notices, and has to go along with every copy.

// How a transcription flows:
//
// 1. `loader` reads a model file into a `model::Model`. Weights are packed by `kernels`.
// 2. `mel` turns the clip into a log-mel spectrogram.
// 3. `encoder` encodes a window of it.
// 4. `decoder` runs the text decoder over that window, behind `token_model::TokenModel`.
// 5. `decoding` searches for the best text through that trait.
// 6. `engine` loops over the windows of the clip.
//
// The modules are private, and what is public has one path: here, in `transcript` or in `bench`.

#![deny(clippy::undocumented_unsafe_blocks)]
// A type that callers meet is exported.
#![deny(unnameable_types)]
// What a program prints is its own business. Errors and reports carry what there is to say.
#![cfg_attr(not(test), deny(clippy::print_stdout, clippy::print_stderr))]

/// The examples in the crate's readme, compiled as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

mod beams;
#[cfg(feature = "bench")]
pub mod bench;
mod cancel;
mod cpu;
mod decoder;
mod decoding;
mod encoder;
mod engine;
mod error;
mod kernels;
mod language;
mod layers;
mod loader;
mod mel;
mod model;
mod options;
mod pool;
#[cfg(test)]
mod reference;
mod report;
#[cfg(any(test, feature = "bench"))]
mod stimulus;
mod token_model;
pub mod transcript;
mod units;
mod vocab;

pub use cancel::{Cancel, Priority, Run};
pub use cpu::KernelLevel;
pub use engine::{
    Attempt, Engine, EngineOptions, GrowingClip, PreparedOptions, PreparedPreview, Retry,
};
pub use error::{Error, MelFilterError, ModelError, OptionError, Result};
pub use kernels::CacheFormat;
pub use language::Language;
pub use loader::WeightFormat;
pub use options::{
    AudioContext, AverageLogProb, BeamWidth, Entropy, NoSpeechProb, PreviewOptions, Prompt,
    TemperatureLadder, Thresholds, Timing, TranscribeOptions,
};
pub use report::{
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
const _: () = assert!(SAMPLE_RATE.is_multiple_of(SAMPLES_PER_FRAME));
