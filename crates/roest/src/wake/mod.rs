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
// The eighth window ends at 7 * 160 + 512 = 1632. The remaining 128 samples
// belong to the next hop but count towards this hop's published end. Moving
// it would admit another score just before some gaps (including a cancel).
// It would save no listener frame: 1632 and 1760 modulo 512 are 96 and 224,
// then 352 and 480 after one hop, then the same two pairs again.
const HISTORY: usize = (WINDOW - 1) / STRIDE * STRIDE;
const SAMPLES: usize = HISTORY + HOP;
const _: () = assert!((SAMPLES - WINDOW) / STRIDE + 1 == FRAMES);

/// Samples between consecutive embeddings. The first takes longer, see
/// [`FrontEnd::FIRST_EMBEDDING_SAMPLES`], so dividing a duration by this does not count them.
pub const HOP: usize = FRAMES * STRIDE;
const BINS: usize = 32;
pub const DIM: usize = 96;
pub type Embedding = [f32; DIM];

#[cfg(test)]
mod tests;
