//! Speech detection, wake words and text while someone speaks, in pure Rust.
//!
//! Each part is a module behind a Cargo feature of the same name:
//!
//! - `vad`: finds speech in audio with Silero VAD.
//! - `wake`: streaming openWakeWord inference.
//! - `listen`: wake word, recording and end of a dictation, with `vad` and `wake`.
//! - `live`: text while someone speaks, with `roest-whisper` and `vad`.
//! - `wav`: PCM-16 WAV for recordings and benchmarks.
//!
//! Some parts are adapted from other projects. `THIRD-PARTY-NOTICES.md` in this crate lists them with
//! their copyright notices, and has to go along with every copy.

/// The examples in the crate's readme, compiled as doctests.
#[cfg(all(doctest, feature = "listen", feature = "live"))]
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

/// FNV-1a over bytes, for reproducible fingerprints of model files.
#[cfg(any(feature = "vad", feature = "wake"))]
pub use onnx::fnv1a;

#[cfg(feature = "listen")]
pub mod listen;
#[cfg(feature = "live")]
pub mod live;
// The live text reads more of a recording than the listener does, and the
// live listener more than either.
#[cfg(feature = "vad")]
#[cfg_attr(not(all(feature = "live", feature = "listen")), allow(dead_code))]
pub mod segmentation;
#[cfg(feature = "vad")]
pub mod vad;
#[cfg(feature = "wake")]
pub mod wake;
#[cfg(feature = "wav")]
pub mod wav;
