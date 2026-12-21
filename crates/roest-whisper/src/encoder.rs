//! The audio encoder.

#[cfg(test)]
pub(crate) mod reference;

use crate::cancel::Cancel;
use crate::error::Result;
use crate::kernels::{
    AudioCache, CacheFormat, CacheShape, Compute, Inputs, RowLayout, Rows, WindowCache,
};
use crate::layers::{self, EncoderScratch};
use crate::mel::MelSection;
use crate::model::{CONV_KERNEL, DecoderWeights, EncoderWeights};
use crate::{ContextLength, FRAMES_PER_POSITION};

/// The encoded window, and buffers to reuse for the next one.
#[derive(Debug, Default)]
pub struct EncoderState {
    /// What was encoded, which can be less than the model's full audio context. `None` if there is
    /// no window, also after an error.
    pub(crate) length: Option<ContextLength>,
    /// The mel frames, with a row of zeros at both ends.
    frames: Vec<f32>,
    /// What the first convolution makes of them, also between rows of zeros.
    convolved: Vec<f32>,
    /// Residual stream, one row per audio position.
    pub(crate) rows: Vec<f32>,
    scratch: EncoderScratch,
    /// The keys and values of one layer at a time, with room for the model's whole audio context.
    keys_values: Option<WindowCache>,
    /// The model's audio context, once a window was encoded.
    context: usize,
}

/// Reusable destinations for the encoder. The caller selects the format
/// when it takes a window, so the encoder finishes directly into the
/// caches the decoder will read, even on the first call.
#[derive(Debug, Default)]
pub(crate) struct Audio {
    inputs: Inputs,
    pub layers: Vec<AudioCache>,
}

impl EncoderState {
    pub(crate) fn finish(
        &self,
        compute: &Compute,
        weights: &DecoderWeights,
        format: CacheFormat,
        audio: &mut Audio,
        cancel: Cancel<'_>,
    ) -> Result<()> {
        cancel.check()?;
        let (heads, layers) = (weights.heads, weights.layers.len());
        let state = weights.norm.gain.len();
        let context = self.context();
        let length = self.length.expect("no encoded window");
        assert_eq!(self.rows.len(), length.positions().get() * state);
        assert_eq!(weights.audio.norm.gain.len(), state);
        let shape = CacheShape {
            heads,
            state,
            capacity: context,
        };
        let fits = |c: &AudioCache| c.fits(compute, shape, format);
        if audio.layers.len() != layers || !audio.layers.iter().all(fits) {
            audio.layers.clear();
            audio
                .layers
                .resize_with(layers, || compute.audio_cache(shape, format));
        }
        layers::audio(
            &mut audio.inputs,
            compute,
            &weights.audio,
            &self.rows,
            &mut audio.layers,
        );
        cancel.check()
    }

    /// The most positions a window of this model can have, as far as this state knows: at least
    /// those of its window.
    pub fn context(&self) -> usize {
        let encoded = self.length.map_or(0, |length| length.positions().get());
        self.context.max(encoded)
    }

    /// How much was encoded, or `None` if this holds no window.
    pub fn length(&self) -> Option<ContextLength> {
        self.length
    }
}

/// Runs the encoder layers over the first `length` of `mel`, into `state`.
/// The final norm and stacked projection run when the decoder takes this window.
///
/// Each of the two convolutions sees one row of zeros before and after its input. For the first
/// that input is the frames of `length` from [`MelSection::copy_to`], for the second the first's
/// output after its GELU. The second moves two rows at a time, which leaves one per position.
///
/// On an error `state` holds no window.
///
/// Panics if `length` is more than the model's audio context, or if the model wants another
/// number of mel bins.
pub fn encode(
    weights: &EncoderWeights,
    compute: &Compute,
    mel: MelSection<'_>,
    length: ContextLength,
    state: &mut EncoderState,
    cancel: Cancel<'_>,
) -> Result<()> {
    state.length = None;
    let positions = length.positions().get();
    let width = weights.conv2.weight.rows();
    let bins = mel.bins();
    let most = weights.positions.len() / width;
    assert!(
        positions <= most,
        "{positions} positions, where the model takes at most {most}"
    );
    assert_eq!(weights.conv1.weight.cols(), CONV_KERNEL * bins, "mel bins");
    cancel.check()?;

    let frames = length.frames().get();
    mel.copy_to(between_zeros(&mut state.frames, frames, bins));
    layers::convolve(
        compute,
        &weights.conv1,
        Rows::strided(
            &state.frames,
            RowLayout {
                count: frames,
                width: CONV_KERNEL * bins,
                stride: bins,
            },
        ),
        between_zeros(&mut state.convolved, frames, width),
    );
    state.rows.resize(positions * width, 0.0);
    let rows = &mut state.rows;
    let stride = FRAMES_PER_POSITION * width;
    layers::convolve(
        compute,
        &weights.conv2,
        Rows::strided(
            &state.convolved,
            RowLayout {
                count: positions,
                width: CONV_KERNEL * width,
                stride,
            },
        ),
        rows,
    );
    for (x, position) in rows.iter_mut().zip(&weights.positions) {
        *x += position;
    }

    state.context = most;
    let shape = CacheShape {
        heads: weights.heads,
        state: width,
        capacity: most,
    };
    let fits = |cache: &WindowCache| cache.fits(compute, shape);
    if !state.keys_values.as_ref().is_some_and(fits) {
        // Reserved, not touched: only what windows write is ever initialized.
        state.keys_values = Some(compute.window_cache(shape));
    }
    let keys_values = state.keys_values.as_mut().expect("made above");
    for layer in &weights.layers {
        cancel.check()?;
        state.scratch.self_attention(
            compute,
            &layer.attention_norm,
            &layer.attention,
            rows,
            keys_values,
        );
        state
            .scratch
            .feed_forward(compute, &layer.feed_forward_norm, &layer.feed_forward, rows);
    }

    state.length = Some(length);
    Ok(())
}

/// Makes `buffer` hold `count` rows between two rows of zeros, and returns the ones between, which
/// hold whatever was there before.
fn between_zeros(buffer: &mut Vec<f32>, count: usize, width: usize) -> &mut [f32] {
    buffer.resize((count + 2) * width, 0.0);
    let (before, rest) = buffer.split_at_mut(width);
    let (rows, after) = rest.split_at_mut(count * width);
    before.fill(0.0);
    after.fill(0.0);
    rows
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::reference::{self, AUDIO_CONTEXT, BINS, STATE, TestWeights, Tiny, compute};
    use super::*;
    use crate::error::Error;
    use crate::{Frames, mel::Mel};

    fn length(positions: usize) -> ContextLength {
        positions.try_into().expect("a context length")
    }

    /// 15 frames of sound, then silence.
    fn mel() -> Mel {
        Mel::new(
            BINS,
            Frames::new(14),
            -1.25,
            reference::noise(15 * BINS, 77),
        )
    }

    fn encoded(
        tiny: &Tiny,
        compute: &Compute,
        first: usize,
        positions: usize,
        state: &mut EncoderState,
    ) {
        let cancel = Cancel::never();
        encode(
            &tiny.encoder,
            compute,
            mel().after(Frames::new(first)),
            length(positions),
            state,
            cancel,
        )
        .expect("not cancelled");
        assert_eq!(state.length(), Some(length(positions)));
        assert_eq!(state.rows.len(), positions * STATE);
    }

    #[test]
    fn windows_of_any_length_match_the_reference() {
        let compute = compute(3);
        for (format, tolerance) in TestWeights::WITH_TOLERANCE {
            let tiny = Tiny::new(&compute, format);
            // One state for all, so that nothing of a longer window may leak into a shorter one.
            let mut state = EncoderState::default();
            let windows = [(0, AUDIO_CONTEXT), (0, 5), (4, 7), (13, 3), (0, 1), (99, 2)];
            for (first, positions) in windows {
                encoded(&tiny, &compute, first, positions, &mut state);
                let expected = tiny.encode(&mel(), first, positions);
                reference::assert_close(&state.rows, &expected, tolerance);
            }
        }
    }

    #[test]
    fn the_threads_do_not_change_a_bit() {
        for (format, _) in TestWeights::WITH_TOLERANCE {
            let run = |threads| {
                let compute = compute(threads);
                let mut state = EncoderState::default();
                encoded(&Tiny::new(&compute, format), &compute, 2, 9, &mut state);
                reference::bits(&state.rows)
            };
            assert_eq!(run(1), run(5));
        }
    }

    #[test]
    fn a_cancelled_window_is_no_window() {
        let compute = compute(2);
        let tiny = Tiny::new(&compute, TestWeights::F32);
        let mut state = EncoderState::default();
        encoded(&tiny, &compute, 0, 6, &mut state);
        let expected = reference::bits(&state.rows);
        let mut stops = 0;
        loop {
            let asked = Cell::new(0);
            let stop = || asked.replace(asked.get() + 1) == stops;
            let cancel = Cancel::when(&stop);
            let result = encode(
                &tiny.encoder,
                &compute,
                mel().after(Frames::new(3)),
                length(4),
                &mut state,
                cancel,
            );
            if result.is_ok() {
                break;
            }
            assert!(matches!(result, Err(Error::Cancelled)));
            assert_eq!(state.length(), None);
            encoded(&tiny, &compute, 0, 6, &mut state);
            assert_eq!(reference::bits(&state.rows), expected);
            stops += 1;
        }
        assert!(stops >= tiny.encoder.layers.len());
    }

    #[test]
    #[should_panic(expected = "13 positions")]
    fn more_positions_than_the_model_has_are_refused() {
        let compute = compute(1);
        let tiny = Tiny::new(&compute, TestWeights::F32);
        encoded(&tiny, &compute, 0, 13, &mut EncoderState::default());
    }
}
