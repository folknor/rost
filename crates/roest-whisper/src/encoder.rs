//! The audio encoder.

mod prefix;
pub(crate) use prefix::Prefix;

use crate::ContextLength;
use crate::cancel::Cancel;
use crate::error::{Error, Result};
use crate::kernels::{
    AudioCache, Buffer, CacheFormat, Compute, Inputs, Rows, WindowHeads, unwritten,
};
use crate::layers::{self, EncoderScratch, WindowContext};
use crate::mel::MelSection;
use crate::model::{CONV_PAD, Network};

/// What the encoder computes in, kept from one window to the next. After an error it can
/// hold parts of a window, so nothing reads it: what there is to read is the [`Encoded`] that
/// [`encode`] returns.
#[derive(Default)]
pub struct Storage {
    /// The mel frames, with a row of zeros at both ends.
    frames: Buffer,
    /// What the first convolution makes of them, also between rows of zeros.
    convolved: Buffer,
    /// Residual stream, one row per audio position.
    rows: Buffer,
    scratch: EncoderScratch,
    /// The queries, keys and values of one layer at a time, with room for the model's whole audio
    /// context.
    heads: Option<WindowHeads>,
}

impl std::fmt::Debug for Storage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Storage").finish_non_exhaustive()
    }
}

/// One whole window from the encoder, for the decoder of the same network.
///
/// It borrows the [`Storage`] of the encoder, so that must wait with the next window. A
/// decoder has its own copy, in the form it reads, and does not.
// What this and the other borrows of storage rule out has no `compile_fail` example. Those see the crate
// from outside, where these types are private, and a copy of them would only test the copy.
pub struct Encoded<'m, 's> {
    network: &'m Network,
    compute: &'m Compute,
    /// Can be less than the model's full audio context.
    length: ContextLength,
    /// One for each position.
    rows: &'s [f32],
}

impl std::fmt::Debug for Encoded<'_, '_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Encoded").finish_non_exhaustive()
    }
}

/// Reusable destinations for the encoder. The caller selects the format
/// when it takes a window, so the encoder finishes directly into the
/// caches the decoder will read, even on the first call. As in [`Storage`], nothing
/// but the [`Audio`] of [`Encoded::project`] says that there is a window in them.
#[derive(Debug, Default)]
pub(crate) struct AudioStorage {
    inputs: Inputs,
    layers: Vec<AudioCache>,
}

/// The keys and values of one whole window, for every decoder layer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Audio<'a>(&'a [AudioCache]);

impl<'a> Audio<'a> {
    /// Those that decoder layer `index` reads.
    pub fn layer(self, index: usize) -> &'a AudioCache {
        &self.0[index]
    }
}

impl<'m> Encoded<'m, '_> {
    pub(crate) fn network(&self) -> &'m Network {
        self.network
    }

    pub(crate) fn compute(&self) -> &'m Compute {
        self.compute
    }

    /// Projects the window for every decoder layer, into `storage`.
    pub(crate) fn project<'a>(
        &self,
        format: CacheFormat,
        storage: &'a mut AudioStorage,
        cancel: Cancel<'_>,
    ) -> Result<Audio<'a>> {
        #[cfg(feature = "bench")]
        let start = crate::bench::clock();
        cancel.check()?;
        #[cfg(feature = "bench")]
        crate::bench::stage("audio normalization");
        let Self {
            network,
            compute,
            length,
            rows,
        } = *self;
        let AudioStorage { inputs, layers } = storage;
        let layout = network.layout();
        let count = layout.dims().text_layers;
        let shape = layout.audio_cache();
        let fits = |c: &AudioCache| c.fits(compute, shape, format);
        let cold = layers.len() != count || !layers.iter().all(fits);
        if cold {
            layers.clear();
            layers.resize_with(count, || compute.audio_cache(shape, format));
        }
        let positions = length.positions().get();
        let window = WindowContext {
            compute,
            shape: layout.block(positions),
            cancel,
        };
        let mut write = AudioCache::begin(layers, positions);
        layers::audio(inputs, window, &network.decoder.audio, rows, &mut write)?;
        cancel.check()?;
        #[cfg(feature = "bench")]
        crate::bench::stage("audio publish");
        write.publish();
        #[cfg(feature = "bench")]
        crate::bench::projection(cold, start);
        Ok(Audio(layers))
    }

    /// A window that no encoder made. The rows are for as many positions as there are.
    #[cfg(any(test, feature = "bench"))]
    pub(crate) fn of_rows<'t>(
        network: &'m Network,
        compute: &'m Compute,
        rows: &'t [f32],
    ) -> Encoded<'m, 't> {
        let positions = Rows::dense(rows, network.layout().dims().state).count();
        Encoded {
            network,
            compute,
            length: positions.try_into().expect("a context length"),
            rows,
        }
    }
}

/// Runs the encoder layers over the first `length` of `mel`, in `storage`.
/// The final norm and stacked projection run when the decoder takes this window.
/// A preview can keep the convolution prefix across calls on the same engine.
///
/// Each of the two convolutions sees one row of zeros before and after its input. For the first
/// that input is the frames of `length` from [`MelSection::copy_to`], for the second the first's
/// output after its GELU. The second moves two rows at a time, which leaves one per position.
///
/// Panics if `length` is more than the model's audio context, or if the model wants another
/// number of mel bins.
pub fn encode<'m, 's>(
    network: &'m Network,
    compute: &'m Compute,
    mel: MelSection<'_>,
    length: ContextLength,
    storage: &'s mut Storage,
    prefix: Option<&mut Prefix>,
    cancel: Cancel<'_>,
) -> Result<Encoded<'m, 's>> {
    let positions = length.positions().get();
    #[cfg(feature = "bench")]
    crate::bench::window(compute, positions);
    let layout = network.layout();
    let weights = &network.encoder;
    let dims = layout.dims();
    let width = dims.state;
    let bins = dims.mel_bins;
    let most = dims.audio_context;
    assert!(
        positions <= most,
        "{positions} positions, where the model takes at most {most}"
    );
    assert_eq!(mel.bins(), bins, "mel bins");
    cancel.check()?;
    #[cfg(feature = "bench")]
    crate::bench::stage("first convolution");

    let Storage {
        frames,
        convolved,
        rows,
        scratch,
        heads,
    } = storage;
    let input = between_zeros(frames, length.frames().get(), bins);
    mel.copy_to(input);
    let short = convolution_length(input, bins, length);
    let [first, second] = layout.convolutions(short);
    let input = &input[..first.count * bins];
    let kept = prefix.as_ref().map_or(0, |p| p.matching(input, bins));
    // The first new second-layer row reads from first-layer row 2p-1.
    let skip = (2 * kept).saturating_sub(1);
    // The right pad has to move with the edge, even when silence is nonzero.
    frames[(first.count + CONV_PAD) * bins..][..CONV_PAD * bins].fill(0.0);
    layers::convolve(
        compute,
        &weights.conv1,
        Rows::strided(frames, first).slice(skip, first.count - skip),
        &mut between_zeros(convolved, first.count, width)[skip * width..],
    );
    cancel.check()?;
    #[cfg(feature = "bench")]
    crate::bench::stage("second convolution");
    rows.grow(positions * width);
    let rows = &mut rows[..positions * width];
    layers::convolve(
        compute,
        &weights.conv2,
        Rows::strided(convolved, second).slice(kept, second.count - kept),
        unwritten(&mut rows[kept * width..second.count * width]),
    );
    if let Some(prefix) = prefix {
        let input = &frames[bins..][..first.count * bins];
        prefix.finish(input, &mut rows[..second.count * width], kept * width);
    }
    add_positions(
        compute,
        rows,
        width,
        second.count,
        &weights.positions,
        convolved,
    );

    let shape = layout.window_heads();
    if !heads.as_ref().is_some_and(|h| h.fits(compute, shape)) {
        // Reserved, not touched: only what windows write is ever initialized.
        *heads = Some(compute.window_heads(shape));
    }
    let heads = heads.as_mut().expect("made above");
    let window = WindowContext {
        compute,
        shape: layout.block(positions),
        cancel,
    };
    scratch.layers(window, &weights.layers, rows, heads)?;

    if rows.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFiniteAudio);
    }
    Ok(Encoded {
        network,
        compute,
        length,
        rows,
    })
}

/// Makes `buffer` hold `count` rows between two rows of zeros, and returns the ones between, for the
/// caller to write.
fn between_zeros(buffer: &mut Buffer, count: usize, width: usize) -> &mut [f32] {
    let len = (count + 2 * CONV_PAD) * width;
    buffer.grow(len);
    let buffer = &mut buffer[..len];
    let (before, rest) = buffer.split_at_mut(CONV_PAD * width);
    let (rows, after) = rest.split_at_mut(count * width);
    before.fill(0.0);
    after.fill(0.0);
    unwritten(rows)
}

/// Output i sees mel frames 2i-2 through 2i+2. Keep the first position
/// wholly inside the constant suffix and the last one, which sees padding.
/// Removing pairs of frames between them leaves both convolutions in phase.
fn convolution_length(input: &[f32], bins: usize, length: ContextLength) -> ContextLength {
    const { assert!(CONV_PAD == 1 && crate::FRAMES_PER_POSITION == 2) };
    let last = input.last().expect("a frame").to_bits();
    let end = input
        .iter()
        .rposition(|x| x.to_bits() != last)
        .map_or(0, |i| i + 1);
    let first_constant = end.div_ceil(bins);
    let keep = (first_constant + 2).div_ceil(2) + 2;
    keep.min(length.positions().get())
        .try_into()
        .expect("within the window")
}

/// Restore the right edge and give every copy its own positional embedding.
/// Borrow one row from the first convolution, whose output has already been read.
fn add_positions(
    compute: &Compute,
    rows: &mut [f32],
    width: usize,
    count: usize,
    positions: &[f32],
    scratch: &mut [f32],
) {
    let end = count * width;
    let last = rows.len() - width;
    let repeat = &mut scratch[..width];
    if end < rows.len() {
        repeat.copy_from_slice(&rows[end - 2 * width..end - width]);
        rows.copy_within(end - width..end, last);
    }
    compute.for_blocks(rows, width, compute.product_rows(), &|first, block| {
        for (i, row) in (first..).zip(block.chunks_exact_mut(width)) {
            let at = i * width;
            let position = &positions[at..][..width];
            if at >= end - width && at < last {
                for ((x, &y), &p) in row.iter_mut().zip(repeat.iter()).zip(position) {
                    *x = y + p;
                }
            } else {
                for (x, &p) in row.iter_mut().zip(position) {
                    *x += p;
                }
            }
        }
    });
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

    fn encoded<'m, 's>(
        tiny: &'m Tiny,
        compute: &'m Compute,
        first: usize,
        positions: usize,
        storage: &'s mut Storage,
    ) -> Encoded<'m, 's> {
        let window = encode(
            &tiny.network,
            compute,
            mel().after(Frames::new(first)),
            length(positions),
            storage,
            None,
            Cancel::never(),
        )
        .expect("not cancelled");
        assert_eq!(window.length, length(positions));
        assert_eq!(window.rows.len(), positions * STATE);
        window
    }

    #[test]
    fn windows_of_any_length_match_the_reference() {
        for isa in crate::kernels::Isa::all() {
            let compute = kernels::compute(isa, 3);
            for (format, tolerance) in TestWeights::WITH_TOLERANCE {
                let tiny = Tiny::new(&compute, format);
                // One storage for all, so that nothing of a longer window may leak into a shorter one.
                let mut storage = Storage::default();
                let windows = [(0, AUDIO_CONTEXT), (0, 5), (4, 7), (13, 3), (0, 1), (99, 2)];
                for (first, positions) in windows {
                    let window = encoded(&tiny, &compute, first, positions, &mut storage);
                    let expected = tiny.encode(first, positions);
                    reference::assert_close(window.rows, &expected, tolerance);
                }
            }
        }
    }

    #[test]
    fn the_constant_suffix_starts_with_a_whole_frame_of_identical_bits() {
        let mut data = vec![0.0; 2 * BINS * AUDIO_CONTEXT];
        let kept = |data: &[f32]| convolution_length(data, BINS, length(AUDIO_CONTEXT));
        assert_eq!(kept(&data), length(3));
        data[2 * BINS] = -0.0;
        assert_eq!(kept(&data), length(5));
    }

    /// Check before attention mixes the positions. Every possible end of speech,
    /// including one between the frames of a position, and a right pad unlike silence.
    #[test]
    fn repeated_silence_matches_both_full_convolutions_bit_for_bit() {
        for isa in Isa::all() {
            let compute = kernels::finely_cut(isa, 3);
            let mut tiny = Tiny::new(&compute, TestWeights::F32);
            tiny.network.encoder.layers.clear();
            let network = &tiny.network;
            let weights = &network.encoder;
            let mut storage = Storage::default();
            let length = length(AUDIO_CONTEXT);
            let [first, second] = network.layout().convolutions(length);
            let mut frames = vec![0.0; (first.count + 2) * BINS];
            let mut convolved = vec![0.0; (first.count + 2) * STATE];
            let mut expected = vec![0.0; second.count * STATE];
            let mut prefix = Prefix::default();
            for end in (0..=first.count).rev().chain(0..=first.count) {
                let mel = Mel::new(
                    BINS,
                    Frames::new(end),
                    -1.25,
                    reference::noise(end * BINS, 18),
                );
                let input = mel.after(Frames::new(0));
                input.copy_to(&mut frames[BINS..][..first.count * BINS]);
                compute.linear(
                    &weights.conv1,
                    Rows::strided(&frames, first),
                    &mut convolved[STATE..][..first.count * STATE],
                    crate::kernels::Epilogue::Gelu,
                );
                compute.linear(
                    &weights.conv2,
                    Rows::strided(&convolved, second),
                    &mut expected,
                    crate::kernels::Epilogue::Gelu,
                );
                for (x, p) in expected.iter_mut().zip(&weights.positions) {
                    *x += p;
                }
                for reuse in [None, Some(&mut prefix)] {
                    let got = encode(
                        network,
                        &compute,
                        input,
                        length,
                        &mut storage,
                        reuse,
                        Cancel::never(),
                    )
                    .expect("a window");
                    assert_eq!(
                        reference::bits(got.rows),
                        reference::bits(&expected),
                        "{isa:?} {end}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_threads_do_not_change_a_bit() {
        for (format, _) in TestWeights::WITH_TOLERANCE {
            let run = |threads| {
                let compute = compute(threads);
                let tiny = Tiny::new(&compute, format);
                let mut storage = Storage::default();
                reference::bits(encoded(&tiny, &compute, 2, 9, &mut storage).rows)
            };
            assert_eq!(run(1), run(5));
        }
    }

    #[test]
    fn an_overflowing_contraction_leaves_no_window() {
        for isa in Isa::all() {
            let compute = kernels::compute(isa, 2);
            let mut tiny = Tiny::new(&compute, TestWeights::Q5_0);
            let mut storage = Storage::default();
            let mut audio = AudioStorage::default();
            let cancel = Cancel::never();
            encoded(&tiny, &compute, 0, AUDIO_CONTEXT, &mut storage)
                .project(CacheFormat::F32, &mut audio, cancel)
                .expect("first window");

            // Just one hidden unit contributes. GELU(2) * MAX overflows.
            let layers = &mut tiny.network.encoder.layers;
            let ff = &mut layers.last_mut().expect("layer").feed_forward;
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
                &tiny.network,
                &compute,
                mel().after(Frames::new(0)),
                length(AUDIO_CONTEXT),
                &mut storage,
                None,
                cancel,
            );
            assert!(matches!(result, Err(Error::NonFiniteAudio)));

            let layers = &mut tiny.network.encoder.layers;
            let ff = &mut layers.last_mut().expect("layer").feed_forward;
            ff.expand.bias.as_mut().expect("bias")[0] = 0.0;
            let short = encoded(&tiny, &compute, 0, 1, &mut storage)
                .project(CacheFormat::F32, &mut audio, cancel)
                .expect("short retry");
            assert!(short.0.iter().all(|cache| cache.len() == 1));
        }
    }

    #[test]
    fn bad_projections_fail_before_handover_and_allow_a_short_retry() {
        for isa in Isa::all() {
            let compute = kernels::compute(isa, 2);
            let mut tiny = Tiny::new(&compute, TestWeights::Q5_0);
            let mut storage = Storage::default();
            let mut audio = AudioStorage::default();
            let cancel = Cancel::never();
            for heads in [1, 4] {
                tiny.network.change_dims(|dims| dims.text_heads = heads);
                if heads == 4 {
                    // Also exercise the shared input and a failure in a later stack.
                    tiny.network.decoder.audio.stacks = vec![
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
                encoded(&tiny, &compute, 0, AUDIO_CONTEXT, &mut storage);
                // Only the sum of squares overflows. A zero scale would hide the failure.
                storage.rows[STATE + 1] = 1e21;
                assert!(matches!(
                    Encoded::of_rows(&tiny.network, &compute, &storage.rows).project(
                        CacheFormat::F32,
                        &mut audio,
                        cancel
                    ),
                    Err(Error::NonFiniteProjection)
                ));
                let index = tiny.network.decoder.audio.stacks.len() - 1;
                let last = |tiny: &mut Tiny, to: f32| {
                    let stack = &mut tiny.network.decoder.audio.stacks[index];
                    let bias = stack.projection.bias.as_mut().expect("projection bias");
                    std::mem::replace(bias.last_mut().expect("bias"), to)
                };
                let saved = last(&mut tiny, f32::MAX);
                let window = encoded(&tiny, &compute, 0, AUDIO_CONTEXT, &mut storage);
                window
                    .project(CacheFormat::F32, &mut audio, cancel)
                    .expect("fits f32");
                assert!(matches!(
                    window.project(CacheFormat::Bf16, &mut audio, cancel),
                    Err(Error::NonFiniteProjection)
                ));
                // Not even the layers whose own keys and values were good.
                assert!(audio.layers.iter().all(AudioCache::is_empty));
                last(&mut tiny, saved);
                let short = encoded(&tiny, &compute, 0, 1, &mut storage)
                    .project(CacheFormat::Bf16, &mut audio, cancel)
                    .expect("short retry");
                assert!(short.0.iter().all(|cache| cache.len() == 1));
            }
        }
    }

    /// Also one that is cut into two loops of bands, and stopped with only the first of them done.
    #[test]
    fn a_window_after_a_cancelled_one_is_as_if_that_had_never_been() {
        const CONTEXT: usize = 40;
        let fine = || kernels::finely_cut(Isa::detect(), 2);
        for (compute, stopped, loops) in [(compute(2), 4, 1), (fine(), CONTEXT, 2)] {
            let mut tiny = Tiny::new(&compute, TestWeights::F32);
            // Enough for two loops, which have at least a panel of keys each.
            tiny.network
                .change_dims(|dims| dims.audio_context = CONTEXT);
            tiny.network.encoder.positions = reference::noise(CONTEXT * STATE, 81);
            let lengths = [6, CONTEXT];
            let expected = lengths.map(|length| {
                reference::bits(encoded(&tiny, &compute, 0, length, &mut Storage::default()).rows)
            });
            let mut storage = Storage::default();
            for mut prefix in [None, Some(Prefix::default())] {
                for (next, expected) in lengths.into_iter().zip(&expected) {
                    let stops = reference::stop_everywhere(|cancel| {
                        let mel = mel();
                        let mut preview = |input, positions, cancel| {
                            encode(
                                &tiny.network,
                                &compute,
                                input,
                                length(positions),
                                &mut storage,
                                prefix.as_mut(),
                                cancel,
                            )
                            .map(|window| reference::bits(window.rows))
                        };
                        let result =
                            preview(mel.section(Frames::ZERO..Frames::new(7)), stopped, cancel)
                                .map(drop);
                        let after =
                            preview(mel.after(Frames::ZERO), next, Cancel::never()).expect("retry");
                        assert_eq!(&after, expected);
                        result
                    });
                    // Before each convolution and each loop of the first projection, then in each layer before
                    // the attention and before each loop after it.
                    let layers = tiny.network.encoder.layers.len();
                    assert_eq!(stops, 2 + loops + layers * (1 + loops));
                }
            }
        }
    }

    /// What the decoder layers read from a projected window, as attention over it.
    fn read(compute: &Compute, audio: Audio<'_>) -> Vec<u32> {
        let queries = reference::noise(STATE, 78);
        let mut found = vec![0.0; STATE];
        audio
            .0
            .iter()
            .flat_map(|layer| {
                let queries = Rows::dense(&queries, STATE);
                compute.attention(queries, &[layer.all(1)], &mut found);
                reference::bits(&found)
            })
            .collect()
    }

    /// However a projection ends early, no cache shows any of it. Once it has begun they do not show the
    /// window before either.
    #[test]
    fn a_projection_that_stops_shows_nothing() {
        use std::cell::Cell;
        use std::panic::{AssertUnwindSafe, catch_unwind};

        const CONTEXT: usize = 40;
        let noise = |positions, seed| reference::noise(positions * STATE, seed);
        let (before, after) = (noise(CONTEXT, 79), noise(35, 80));
        for isa in Isa::all() {
            let compute = kernels::finely_cut(isa, 2);
            for heads in [1, 2, 4] {
                for mixed in [false, true] {
                    let mut tiny = Tiny::new(&compute, TestWeights::Q5_0);
                    tiny.network.change_dims(|dims| {
                        dims.audio_context = CONTEXT;
                        dims.text_heads = heads;
                    });
                    if mixed {
                        tiny.network.decoder.audio.stacks = [kernels::quantized, kernels::floats]
                            .map(|make| crate::model::AudioStack {
                                layers: 1,
                                projection: make(&compute, 2 * STATE, STATE),
                            })
                            .into();
                    }
                    let [before, after] = [&before, &after]
                        .map(|rows| Encoded::of_rows(&tiny.network, &compute, rows));
                    let project = |window: &Encoded<'_, '_>, audio: &mut AudioStorage| {
                        let audio = window
                            .project(CacheFormat::F32, audio, Cancel::never())
                            .expect("a window");
                        read(&compute, audio)
                    };
                    let expected = project(&after, &mut AudioStorage::default());

                    let mut audio = AudioStorage::default();
                    let stops = reference::stop_everywhere(|cancel| {
                        assert_ne!(project(&before, &mut audio), expected);
                        let result = after.project(CacheFormat::F32, &mut audio, cancel);
                        if let Ok(audio) = result {
                            assert_eq!(read(&compute, audio), expected);
                            return Ok(());
                        }
                        result?;
                        Ok(())
                    });
                    // First and last, and between them for each loop over two heads,
                    // or for each slice of positions of each stack.
                    let between = if matches!(isa, Isa::Vector(_)) && heads < 4 {
                        if mixed { 2 } else { heads }
                    } else {
                        3 * if mixed { 2 } else { 1 }
                    };
                    assert_eq!(stops, 2 + between, "{isa:?}, {heads} heads, mixed={mixed}");

                    // From the second question on the old window is gone.
                    for panics in [false, true] {
                        for at in 1..stops {
                            project(&before, &mut audio);
                            let asked = Cell::new(0);
                            let question = || {
                                let last = asked.replace(asked.get() + 1) == at;
                                assert!(!(last && panics), "the caller gives up");
                                last
                            };
                            let cancel = Cancel::when(&question);
                            let result = catch_unwind(AssertUnwindSafe(|| {
                                after.project(CacheFormat::F32, &mut audio, cancel).is_err()
                            }));
                            assert_eq!(result.is_err(), panics);
                            assert!(result.unwrap_or(true));
                            assert!(audio.layers.iter().all(AudioCache::is_empty));
                        }
                    }
                    assert_eq!(project(&after, &mut audio), expected);
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "13 positions")]
    fn more_positions_than_the_model_has_are_refused() {
        let compute = compute(1);
        let tiny = Tiny::new(&compute, TestWeights::F32);
        encoded(&tiny, &compute, 0, 13, &mut Storage::default());
    }
}
