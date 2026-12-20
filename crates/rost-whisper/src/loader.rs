//! Reads a legacy GGML Whisper file (magic `ggml`, not GGUF) into a [`Model`].
//!
//! Everything about the file format stays in here: type numbers, tensor names, axis order. What
//! comes out is checked, so the rest of the engine never meets a wrong size.

use std::path::Path;

use crate::engine::WeightFormat;
use crate::error::Result;
use crate::kernels::Isa;
use crate::model::Model;

/// Loads the model at `path`, with its matrices packed for `isa`.
///
/// A damaged, truncated or unsupported file is an [`crate::Error::Model`] that says what is wrong.
pub fn load(
    path: &Path,
    isa: Isa,
    encoder_weights: WeightFormat,
    decoder_weights: WeightFormat,
) -> Result<Model> {
    todo!(
        "read {} for {isa:?} as {encoder_weights:?} and {decoder_weights:?}",
        path.display()
    )
}
