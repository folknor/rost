//! The audio encoder.

use crate::cancel::Cancel;
use crate::error::Result;
use crate::kernels::Compute;
use crate::mel::Mel;
use crate::model::EncoderWeights;

/// The encoded window, and buffers to reuse for the next one.
#[derive(Debug, Default)]
pub struct EncoderState {
    /// Positions that were encoded, which can be fewer than the model's full audio context.
    pub positions: usize,
    /// `[positions][state]`
    pub output: Vec<f32>,
}

/// Encodes `positions` positions of `mel`, starting at mel frame `first_frame`, into `state`.
///
/// Each of the two convolutions sees one row of zeros before and after its input. For the first
/// that input is the `2 * positions` frames of [`Mel::copy_window`], for the second the first's
/// output after its GELU. The second moves two rows at a time, which leaves exactly `positions`.
///
/// On an error `state` holds no window: `positions` is 0.
pub fn encode(
    weights: &EncoderWeights,
    compute: &Compute,
    mel: &Mel,
    first_frame: usize,
    positions: usize,
    state: &mut EncoderState,
    cancel: Cancel<'_>,
) -> Result<()> {
    state.positions = 0;
    cancel.check()?;
    todo!(
        "encode {positions} positions from frame {first_frame} of {} through {} layers on {} threads",
        mel.audio_frames(),
        weights.layers.len(),
        compute.threads()
    )
}
