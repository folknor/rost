//! The three openWakeWord networks. All weights come from the user's ONNX
//! files. Share one [`FrontEnd`] between all active classifiers.
//!
//! Some constants are from openWakeWord. `THIRD-PARTY-NOTICES.md` in this crate
//! has its copyright notice and says which, and has to go along with every copy.

mod classifier;
mod convolution;
mod detector;
mod embedding;
mod error;
mod file;
#[cfg(test)]
pub(crate) mod fixtures;
mod front_end;
mod mel;
mod threshold;

pub use crate::onnx::Error as OnnxError;
pub use crate::onnx::recognize::ModelError;
pub use classifier::Classifier;
pub use detector::{Detector, Score, Word};
pub use error::{Error, Result};
pub use front_end::{ENCODER_FILE, FrontEnd, MEL_FILE};
pub use threshold::ThresholdSource;

const WINDOW: usize = 512;
const STRIDE: usize = 160;
const FRAMES: usize = 8;
// Retain whole strides so the first window of the next hop stays on the mel grid.
const HISTORY: usize = (WINDOW - 1) / STRIDE * STRIDE;
const SAMPLES: usize = HISTORY + HOP;
const _: () = assert!((SAMPLES - WINDOW) / STRIDE + 1 == FRAMES);

/// Samples between consecutive embeddings. The first takes longer, see
/// [`FrontEnd::FIRST_EMBEDDING_SAMPLES`], so dividing a duration by this does not count them.
pub const HOP: usize = FRAMES * STRIDE;
const BINS: usize = 32;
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
