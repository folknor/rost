//! The parts of a voice dictation program, in pure Rust: speech detection, wake words, and Whisper
//! text while someone speaks.
//!
//! Each part is a module behind a Cargo feature of the same name, all on by default:
//!
#![cfg_attr(
    feature = "vad",
    doc = "- [`vad`]: finds speech in audio with Silero VAD. Start with [`vad::Silero`]."
)]
#![cfg_attr(
    not(feature = "vad"),
    doc = "- `vad`: finds speech in audio with Silero VAD. Start with `vad::Silero`."
)]
#![cfg_attr(
    feature = "wake",
    doc = "- [`wake`]: hears words with openWakeWord models."
)]
#![cfg_attr(
    not(feature = "wake"),
    doc = "- `wake`: hears words with openWakeWord models."
)]
#![cfg_attr(
    feature = "listen",
    doc = "- [`listen`]: wake, submit and cancel words, plus the listener when `live` is enabled."
)]
#![cfg_attr(
    not(feature = "listen"),
    doc = "- `listen`: wake, submit and cancel words, plus the listener when `live` is enabled."
)]
#![cfg_attr(
    feature = "transcribe",
    doc = "- [`transcribe`]: transcription settings and cleaned text. Start with [`transcribe::Cleaner`]."
)]
#![cfg_attr(
    not(feature = "transcribe"),
    doc = "- `transcribe`: transcription settings and cleaned text. Start with `transcribe::Cleaner`."
)]
#![cfg_attr(
    feature = "live",
    doc = "- [`live`]: from audio to text while someone speaks. Start with [`live::Dictation`]."
)]
#![cfg_attr(
    not(feature = "live"),
    doc = "- `live`: from audio to text while someone speaks. Start with `live::Dictation`."
)]
#![cfg_attr(
    feature = "wav",
    doc = "- [`wav`]: reads and writes 16 kHz mono PCM-16 WAV files."
)]
#![cfg_attr(
    not(feature = "wav"),
    doc = "- `wav`: reads and writes 16 kHz mono PCM-16 WAV files."
)]
//!
//! [`audio`] says what audio they all take, 16 kHz mono, and is there with any of them. So are
//! [`input`], for files read up to a limit, and [`diagnostic`], for errors and names in one line. The crate
//! opens no microphone and has no models in it. The [readme](https://crates.io/crates/roest) says
//! which model files to download, and has an example of a clip, a file and a microphone.
//!
//! In a debug build, set `opt-level = 3` for the packages `roest` and `roest-whisper`, or live audio
//! comes faster than it is handled.
//!
//! Some parts are adapted from other projects. `THIRD-PARTY-NOTICES.md` in this crate lists them with
//! their copyright notices, and has to go along with every copy.

// What a program prints is its own business. Observers and errors carry what there is to say.
#![cfg_attr(not(test), deny(clippy::print_stdout, clippy::print_stderr))]

/// The examples in the crate's readme, compiled as doctests where every feature they use is on.
/// Gating each example instead would show, since crates.io does not hide a doctest's hidden lines.
#[cfg(all(doctest, feature = "live", feature = "wav"))]
#[doc = include_str!("../README.md")]
struct Readme;

// With only one of its two users, the other's parts of the reader go unused.
// The default build, with both, still fails on truly dead code.
#[cfg(any(feature = "vad", feature = "wake"))]
#[cfg_attr(
    not(all(feature = "vad", feature = "wake")),
    allow(dead_code, unused_imports)
)]
mod onnx;

#[cfg(any(feature = "vad", feature = "wake"))]
mod fourier;
#[cfg(any(feature = "vad", feature = "wake"))]
mod probability;
#[cfg(any(feature = "vad", feature = "wake"))]
pub use probability::Probability;

pub mod audio;
pub mod diagnostic;
mod digest;
pub mod input;
pub use digest::fnv1a;

/// The speech-to-text engine. Its types are part of this crate's API, so use them from here to
/// be sure of the same version.
#[cfg(feature = "transcribe")]
pub use roest_whisper;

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

#[cfg(all(
    test,
    any(
        feature = "wake",
        feature = "vad",
        feature = "transcribe",
        feature = "wav"
    )
))]
mod fixtures;
