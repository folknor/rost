//! The three openWakeWord networks. All weights come from the user's ONNX
//! files. Share the mel and embedding stages between all active classifiers.
//!
//! Some constants are from openWakeWord. `THIRD-PARTY-NOTICES.md` in this crate
//! has its copyright notice and says which, and has to go along with every copy.

mod classifier;
mod embedding;
mod file;
mod mel;

pub use crate::error::{Error, Result};
pub use crate::onnx::recognize::ModelError;
pub use classifier::Classifier;
pub use embedding::Encoder;
pub use mel::Mel;

/// Sample rate in Hz required by the openWakeWord mel model.
pub const SAMPLE_RATE: usize = 16_000;

/// Audio per call, including the 480 samples retained from the previous hop.
pub const SAMPLES: usize = 1760;
pub const HOP: usize = 1280;
pub const BINS: usize = 32;
pub const FRAMES: usize = 8;
pub const DIM: usize = 96;
pub type Embedding = [f32; DIM];

/// All outputs for one input are adjacent, so the compiler can vectorize
/// across independent outputs without changing the order of additions.
fn accumulate(output: &mut [f32], input: &[f32], weights: &[f32]) {
    debug_assert_eq!(weights.len(), input.len() * output.len());
    for (&x, row) in input.iter().zip(weights.chunks_exact(output.len())) {
        for (y, &w) in output.iter_mut().zip(row) {
            *y += w * x;
        }
    }
}

#[cfg(test)]
mod tests;
