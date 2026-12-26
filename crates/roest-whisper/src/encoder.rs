//! The audio encoder.

use crate::ContextLength;
use crate::cancel::Cancel;
use crate::error::{Error, Result};
use crate::kernels::{AudioCache, CacheFormat, Compute, Inputs, Rows, WindowCache};
use crate::layers::{self, EncoderScratch, WindowContext};
use crate::mel::MelSection;
use crate::model::{CONV_PAD, DecoderWeights, EncoderWeights};

/// The encoded window, and buffers to reuse for the next one.
#[derive(Default)]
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
}

impl std::fmt::Debug for EncoderState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncoderState").finish_non_exhaustive()
    }
}

/// Reusable destinations for the encoder. The caller selects the format
/// when it takes a window, so the encoder finishes directly into the
/// caches the decoder will read, even on the first call.
#[derive(Debug, Default)]
pub(crate) struct Audio {
    inputs: Inputs,
    layers: Vec<AudioCache>,
    /// Whether `layers` hold all of one window. They are written one part at a time, so after
    /// a cancellation, an error or a panic they can mix two windows.
    complete: bool,
}

impl Audio {
    /// The keys and values that decoder layer `index` reads. Panics if there is no whole window.
    pub fn layer(&self, index: usize) -> &AudioCache {
        assert!(self.complete, "no projected window");
        &self.layers[index]
    }
}

impl EncoderState {
    /// Projects the window for every decoder layer, into `audio`.
    ///
    /// On an error `audio` holds no window.
    pub(crate) fn finish(
        &self,
        compute: &Compute,
        weights: &DecoderWeights,
        format: CacheFormat,
        audio: &mut Audio,
        cancel: Cancel<'_>,
    ) -> Result<()> {
        audio.complete = false;
        cancel.check()?;
        let dims = weights.layout.dims();
        let layers = dims.text_layers;
        let state = dims.state;
        let length = self.length.expect("no encoded window");
        assert_eq!(self.rows.len(), length.positions().get() * state);
        assert_eq!(weights.audio.norm.gain.len(), state);
        let shape = weights.layout.audio_cache();
        let fits = |c: &AudioCache| c.fits(compute, shape, format);
        if audio.layers.len() != layers || !audio.layers.iter().all(fits) {
            audio.layers.clear();
            audio
                .layers
                .resize_with(layers, || compute.audio_cache(shape, format));
        }
        let window = WindowContext {
            compute,
            shape: weights.layout.block(length.positions().get()),
            cancel,
        };
        layers::audio(
            &mut audio.inputs,
            window,
            &weights.audio,
            &self.rows,
            &mut audio.layers,
        )?;
        cancel.check()?;
        audio.complete = true;
        Ok(())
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
    let dims = weights.layout.dims();
    let width = dims.state;
    let bins = dims.mel_bins;
    let most = dims.audio_context;
    assert!(
        positions <= most,
        "{positions} positions, where the model takes at most {most}"
    );
    assert_eq!(mel.bins(), bins, "mel bins");
    cancel.check()?;

    let [first, second] = weights.layout.convolutions(length);
    let frames = first.count;
    mel.copy_to(between_zeros(&mut state.frames, frames, bins));
    layers::convolve(
        compute,
        &weights.conv1,
        Rows::strided(&state.frames, first),
        between_zeros(&mut state.convolved, frames, width),
    );
    cancel.check()?;
    // Not cut any further: even this one is less work than a feed-forward product.
    state.rows.resize(positions * width, 0.0);
    let rows = &mut state.rows;
    layers::convolve(
        compute,
        &weights.conv2,
        Rows::strided(&state.convolved, second),
        rows,
    );
    for (x, position) in rows.iter_mut().zip(&weights.positions[..positions * width]) {
        *x += position;
    }

    let shape = weights.layout.window_cache();
    let fits = |cache: &WindowCache| cache.fits(compute, shape);
    if !state.keys_values.as_ref().is_some_and(fits) {
        // Reserved, not touched: only what windows write is ever initialized.
        state.keys_values = Some(compute.window_cache(shape));
    }
    let keys_values = state.keys_values.as_mut().expect("made above");
    let window = WindowContext {
        compute,
        shape: weights.layout.block(positions),
        cancel,
    };
    for layer in &weights.layers {
        cancel.check()?;
        state.scratch.self_attention(
            window,
            &layer.attention_norm,
            &layer.attention,
            rows,
            keys_values,
        )?;
        cancel.check()?;
        state
            .scratch
            .feed_forward(window, &layer.feed_forward_norm, &layer.feed_forward, rows)?;
    }

    if rows.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFiniteAudio);
    }
    state.length = Some(length);
    Ok(())
}

/// Makes `buffer` hold `count` rows between two rows of zeros, and returns the ones between, which
/// hold whatever was there before.
fn between_zeros(buffer: &mut Vec<f32>, count: usize, width: usize) -> &mut [f32] {
    buffer.resize((count + 2 * CONV_PAD) * width, 0.0);
    let (before, rest) = buffer.split_at_mut(CONV_PAD * width);
    let (rows, after) = rest.split_at_mut(count * width);
    before.fill(0.0);
    after.fill(0.0);
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{Isa, tests as kernels};
    use crate::reference::{self, AUDIO_CONTEXT, BINS, STATE, TestWeights, Tiny, compute};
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
        assert_eq!(state.length, Some(length(positions)));
        assert_eq!(state.rows.len(), positions * STATE);
    }

    #[test]
    fn windows_of_any_length_match_the_reference() {
        for isa in crate::kernels::Isa::all() {
            let compute = kernels::compute(isa, 3);
            for (format, tolerance) in TestWeights::WITH_TOLERANCE {
                let tiny = Tiny::new(&compute, format);
                // One state for all, so that nothing of a longer window may leak into a shorter one.
                let mut state = EncoderState::default();
                let windows = [(0, AUDIO_CONTEXT), (0, 5), (4, 7), (13, 3), (0, 1), (99, 2)];
                for (first, positions) in windows {
                    encoded(&tiny, &compute, first, positions, &mut state);
                    let expected = tiny.encode(first, positions);
                    reference::assert_close(&state.rows, &expected, tolerance);
                }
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
    fn an_overflowing_contraction_leaves_no_window() {
        for isa in Isa::all() {
            let compute = kernels::compute(isa, 2);
            let mut tiny = Tiny::new(&compute, TestWeights::Q5_0);
            let mut state = EncoderState::default();
            let mut audio = Audio::default();
            let cancel = Cancel::never();
            let finish = |state: &EncoderState, audio: &mut Audio| {
                state.finish(&compute, &tiny.decoder, CacheFormat::F32, audio, cancel)
            };
            encoded(&tiny, &compute, 0, AUDIO_CONTEXT, &mut state);
            finish(&state, &mut audio).expect("first window");

            // Just one hidden unit contributes. GELU(2) * MAX overflows.
            let ff = &mut tiny.encoder.layers.last_mut().expect("layer").feed_forward;
            let hidden = 4 * STATE;
            let mut weights = vec![0.0; hidden * STATE];
            ff.expand.weight = compute.matrix_f32(hidden, STATE, &weights).expect("expand");
            let bias = ff.expand.bias.as_mut().expect("expansion bias");
            bias.fill(0.0);
            bias[0] = 2.0;
            weights[0] = f32::MAX;
            ff.contract.weight = compute
                .matrix_f32(STATE, hidden, &weights)
                .expect("contract");
            let result = encode(
                &tiny.encoder,
                &compute,
                mel().after(Frames::new(0)),
                length(AUDIO_CONTEXT),
                &mut state,
                cancel,
            );
            assert!(matches!(result, Err(Error::NonFiniteAudio)));
            assert_eq!(state.length, None);

            let ff = &mut tiny.encoder.layers.last_mut().expect("layer").feed_forward;
            ff.expand.bias.as_mut().expect("bias")[0] = 0.0;
            encoded(&tiny, &compute, 0, 1, &mut state);
            finish(&state, &mut audio).expect("short retry");
            assert!(audio.layers.iter().all(|cache| cache.len() == 1));
        }
    }

    #[test]
    fn bad_projections_fail_before_handover_and_allow_a_short_retry() {
        for isa in Isa::all() {
            let compute = kernels::compute(isa, 2);
            let mut tiny = Tiny::new(&compute, TestWeights::Q5_0);
            let mut state = EncoderState::default();
            let mut audio = Audio::default();
            let finish =
                |state: &EncoderState, weights: &DecoderWeights, audio: &mut Audio, format| {
                    state.finish(&compute, weights, format, audio, Cancel::never())
                };
            for heads in [1, 4] {
                tiny.decoder.layout = crate::model::Layout::synthetic(crate::model::Dims {
                    text_heads: heads,
                    ..*tiny.decoder.layout.dims()
                });
                if heads == 4 {
                    // Also exercise the shared input and a failure in a later stack.
                    tiny.decoder.audio.stacks = vec![
                        crate::model::AudioStack {
                            layers: 1,
                            projection: kernels::quantized(&compute, 2 * STATE, STATE),
                        },
                        crate::model::AudioStack {
                            layers: 1,
                            projection: kernels::floats(&compute, 2 * STATE, STATE),
                        },
                    ];
                }
                encoded(&tiny, &compute, 0, AUDIO_CONTEXT, &mut state);
                // Only the sum of squares overflows. A zero scale would hide the failure.
                state.rows[STATE + 1] = 1e21;
                assert!(matches!(
                    finish(&state, &tiny.decoder, &mut audio, CacheFormat::F32),
                    Err(Error::NonFiniteAudio)
                ));
                encoded(&tiny, &compute, 0, AUDIO_CONTEXT, &mut state);
                let index = tiny.decoder.audio.stacks.len() - 1;
                let stack = &mut tiny.decoder.audio.stacks[index];
                let bias = stack.projection.bias.as_mut().expect("projection bias");
                let last = bias.len() - 1;
                let saved = bias[last];
                bias[last] = f32::MAX;
                finish(&state, &tiny.decoder, &mut audio, CacheFormat::F32).expect("fits f32");
                assert!(matches!(
                    finish(&state, &tiny.decoder, &mut audio, CacheFormat::Bf16),
                    Err(Error::NonFiniteAudio)
                ));
                tiny.decoder.audio.stacks[index]
                    .projection
                    .bias
                    .as_mut()
                    .expect("bias")[last] = saved;
                encoded(&tiny, &compute, 0, 1, &mut state);
                finish(&state, &tiny.decoder, &mut audio, CacheFormat::Bf16).expect("short retry");
                assert!(audio.layers.iter().all(|cache| cache.len() == 1));
            }
        }
    }

    #[test]
    fn a_cancelled_window_is_no_window() {
        let compute = compute(2);
        let tiny = Tiny::new(&compute, TestWeights::F32);
        let mut state = EncoderState::default();
        encoded(&tiny, &compute, 0, 6, &mut state);
        let expected = reference::bits(&state.rows);
        let stops = reference::stop_everywhere(|cancel| {
            let result = encode(
                &tiny.encoder,
                &compute,
                mel().after(Frames::new(3)),
                length(4),
                &mut state,
                cancel,
            );
            if result.is_ok() {
                return Ok(());
            }
            assert_eq!(state.length, None);
            encoded(&tiny, &compute, 0, 6, &mut state);
            assert_eq!(reference::bits(&state.rows), expected);
            result
        });
        // Before each convolution, then in each layer before the attention's projection, the attention,
        // its output, the expansion and the contraction.
        assert_eq!(stops, 2 + 5 * tiny.encoder.layers.len());
    }

    /// What the decoder layers read from a projected window, as attention over it.
    fn read(compute: &Compute, audio: &Audio, layers: usize) -> Vec<u32> {
        let queries = reference::noise(STATE, 78);
        let mut found = vec![0.0; STATE];
        (0..layers)
            .flat_map(|i| {
                let run = audio.layer(i).all(1);
                compute.attention(Rows::dense(&queries, STATE), &[run], &mut found);
                reference::bits(&found)
            })
            .collect()
    }

    #[test]
    fn a_cancelled_projection_is_no_window() {
        use std::cell::Cell;
        use std::panic::{AssertUnwindSafe, catch_unwind};

        const CONTEXT: usize = 40;
        let window = |positions, seed| EncoderState {
            length: Some(length(positions)),
            rows: reference::noise(positions * STATE, seed),
            ..EncoderState::default()
        };
        let (before, after) = (window(CONTEXT, 79), window(35, 80));
        for isa in Isa::all() {
            let compute = kernels::finely_cut(isa, 2);
            for heads in [1, 2, 4] {
                for mixed in [false, true] {
                    let mut tiny = Tiny::new(&compute, TestWeights::Q5_0);
                    let weights = &mut tiny.decoder;
                    weights.layout = crate::model::Layout::synthetic(crate::model::Dims {
                        audio_context: CONTEXT,
                        text_heads: heads,
                        ..*weights.layout.dims()
                    });
                    if mixed {
                        weights.audio.stacks = [kernels::quantized, kernels::floats]
                            .map(|make| crate::model::AudioStack {
                                layers: 1,
                                projection: make(&compute, 2 * STATE, STATE),
                            })
                            .into();
                    }
                    let layers = weights.layout.dims().text_layers;
                    let finish = |state: &EncoderState, audio: &mut Audio, cancel: Cancel<'_>| {
                        state.finish(&compute, weights, CacheFormat::F32, audio, cancel)
                    };
                    let mut fresh = Audio::default();
                    finish(&after, &mut fresh, Cancel::never()).expect("a window");
                    let expected = read(&compute, &fresh, layers);

                    let mut audio = Audio::default();
                    let warm = |audio: &mut Audio| {
                        finish(&before, audio, Cancel::never()).expect("the window before");
                        assert_ne!(read(&compute, audio, layers), expected);
                    };
                    let stops = reference::stop_everywhere(|cancel| {
                        warm(&mut audio);
                        let result = finish(&after, &mut audio, cancel);
                        assert_eq!(audio.complete, result.is_ok());
                        result
                    });
                    assert_eq!(read(&compute, &audio, layers), expected);
                    // First and last, and between them for each cache and each loop over two heads,
                    // or for each slice of positions of each stack.
                    let between = if matches!(isa, Isa::Vector(_)) && heads < 4 {
                        let loops = if mixed { 2 } else { heads };
                        layers + loops
                    } else {
                        3 * if mixed { 2 } else { 1 }
                    };
                    assert_eq!(stops, 2 + between, "{isa:?}, {heads} heads, mixed={mixed}");

                    warm(&mut audio);
                    let asked = Cell::new(0);
                    let panics = || {
                        asked.set(asked.get() + 1);
                        assert!(asked.get() < stops, "the last question");
                        false
                    };
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        finish(&after, &mut audio, Cancel::when(&panics))
                    }));
                    assert!(result.is_err());
                    let layer = AssertUnwindSafe(|| audio.layer(0).len());
                    assert!(catch_unwind(layer).is_err());
                    finish(&after, &mut audio, Cancel::never()).expect("a window");
                    assert_eq!(read(&compute, &audio, layers), expected);
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "13 positions")]
    fn more_positions_than_the_model_has_are_refused() {
        let compute = compute(1);
        let tiny = Tiny::new(&compute, TestWeights::F32);
        encoded(&tiny, &compute, 0, 13, &mut EncoderState::default());
    }
}
