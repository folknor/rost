//! Speech detection, wake words and text while someone speaks, in pure Rust.
//!
//! Each part is a module behind a Cargo feature of the same name:
//!
//! - `vad`: finds speech in audio with Silero VAD.
//! - `wake`: streaming openWakeWord inference.
//! - `listen`: wake, submit and cancel words, plus the listener when `live` is enabled.
//! - `transcribe`: transcription settings, cleaned text and piece rendering with `roest-whisper`.
//! - `live`: dictation while someone speaks, with `listen` and `transcribe`.
//! - `wav`: PCM-16 WAV for recordings and benchmarks.
//!
//! [`audio`] says what audio they all take, and is there with any of them.
//!
//! Some parts are adapted from other projects. `THIRD-PARTY-NOTICES.md` in this crate lists them with
//! their copyright notices, and has to go along with every copy.

/// The examples in the crate's readme, compiled as doctests.
#[cfg(all(doctest, feature = "live"))]
#[doc = include_str!("../README.md")]
struct Readme;

#[cfg(any(feature = "wake", feature = "wav"))]
mod error;
// With only one of its two users, the other's parts of the reader go unused.
// The default build, with both, still fails on truly dead code.
#[cfg(any(feature = "vad", feature = "wake"))]
#[cfg_attr(
    not(all(feature = "vad", feature = "wake")),
    allow(dead_code, unused_imports)
)]
mod onnx;

#[cfg(any(feature = "vad", feature = "wake"))]
mod probability;
#[cfg(any(feature = "vad", feature = "wake"))]
pub use probability::Probability;

pub mod audio;
mod digest;
pub use digest::fnv1a;

#[cfg(feature = "listen")]
pub mod listen;
#[cfg(feature = "live")]
pub mod live;
#[cfg(feature = "live")]
mod segmentation;
#[cfg(feature = "transcribe")]
pub mod transcribe;
#[cfg(feature = "vad")]
pub mod vad;
#[cfg(feature = "wake")]
pub mod wake;
#[cfg(feature = "wav")]
pub mod wav;
