//! Keep both product inputs across layers, including quantized activations.
use crate::kernels::{
    AudioWrite, BlockShape, Compute, Epilogue, Inputs, LayerNorm, Linear, Qkv, Rows, WindowCache,
};
use crate::model::{AudioProjection, EncoderLayer, FeedForward};
use crate::{Cancel, Result};

/// What every operation over one encoder window has in common.
///
/// Each asks the caller whether to stop between its own loops, when nothing of the pool is held. After
/// an error the rows that the operation writes hold parts of a window.
#[derive(Clone, Copy)]
pub(crate) struct WindowContext<'a> {
    pub compute: &'a Compute,
    pub shape: BlockShape,
    pub cancel: Cancel<'a>,
}

/// The final norm feeds all decoder layers. The usual single stack
/// can consume blocks directly. For mixed stacks normalize once and
/// reuse quantized blocks on vector paths. Scalar products quantize per stack.
pub(crate) fn audio(
    inputs: &mut Inputs,
    window: WindowContext<'_>,
    projection: &AudioProjection,
    rows: &[f32],
    to: &mut AudioWrite<'_>,
) -> Result<()> {
    let WindowContext {
        compute,
        shape,
        cancel,
    } = window;
    let norm = &projection.norm;
    if let [stack] = projection.stacks.as_slice() {
        return inputs
            .normalize(compute, norm, shape, rows, &stack.projection)
            .audio(&mut to.next(stack.layers), cancel);
    }
    let mut shared = inputs.shared(compute, norm, shape, rows);
    for stack in &projection.stacks {
        shared
            .product(&stack.projection)
            .audio(&mut to.next(stack.layers), cancel)?;
    }
    Ok(())
}

/// The inputs of products, kept across layers and windows. The residual stream stays in f32 throughout.
#[derive(Debug, Default)]
pub struct EncoderScratch {
    /// What attention found in the whole window.
    found: Inputs,
    /// Queries, keys and values of the whole window, for the next attention.
    projected: Inputs,
    /// One for each band that is worked on at the same time. They belong to the encoder and not to
    /// threads, whose number is not bounded: any thread can call it.
    bands: Vec<BandScratch>,
}

/// A product needs its input while the next one's is written. The wider one holds the hidden activations.
#[derive(Debug, Default)]
struct BandScratch {
    narrow: Inputs,
    wide: Inputs,
}

/// Some consecutive positions on their way from one attention to the next.
struct Band<'a> {
    /// Its first position in the window.
    first: usize,
    shape: BlockShape,
    rows: &'a mut [f32],
    /// Where their queries, keys and values go, or nothing if nobody wants them.
    projected: &'a mut [f32],
    scratch: &'a mut BandScratch,
}

impl EncoderScratch {
    /// Takes `rows`, one for each position, through `layers`.
    ///
    /// Only attention looks across positions. All else, from the output projection of one attention to
    /// the queries, keys and values of the next, a thread does for a band of positions at a time.
    pub(crate) fn layers(
        &mut self,
        window: WindowContext<'_>,
        layers: &[EncoderLayer],
        rows: &mut [f32],
        cache: &mut WindowCache,
    ) -> Result<()> {
        let WindowContext {
            compute,
            shape,
            cancel,
        } = window;
        let state = shape.state;
        let width = Qkv::width(state) * shape.count;
        let Self {
            found,
            projected,
            bands,
        } = self;
        let Some(first) = layers.first() else {
            return Ok(());
        };
        let out = projected.floats(width);
        in_bands(window, bands, rows, out, |band| {
            band.project(compute, first);
        })?;
        for (i, layer) in layers.iter().enumerate() {
            let next = layers.get(i + 1);
            let Qkv {
                queries,
                keys_values,
            } = Qkv::new(projected.written(width), state);
            cancel.check()?;
            cache.store(compute, keys_values);
            cancel.check()?;
            let found = found.attend(compute, queries, cache, &layer.attention.out);
            let out = projected.floats(if next.is_some() { width } else { 0 });
            in_bands(window, bands, rows, out, |band| {
                found
                    .slice(band.first, band.shape.count)
                    .write(band.rows, Epilogue::Add);
                band.feed_forward(compute, &layer.feed_forward_norm, &layer.feed_forward);
                if let Some(next) = next {
                    band.project(compute, next);
                }
            })?;
        }
        Ok(())
    }

    /// Only what one layer does after its attention, in the same bands.
    #[cfg(any(test, feature = "bench"))]
    pub(crate) fn feed_forward(
        &mut self,
        window: WindowContext<'_>,
        norm: &LayerNorm,
        layer: &FeedForward,
        rows: &mut [f32],
    ) -> Result<()> {
        in_bands(window, &mut self.bands, rows, &mut [], |band| {
            band.feed_forward(window.compute, norm, layer);
        })
    }
}

/// Calls `task` for bands of the window, which cover it. `projected` has as much room for each position,
/// or none. The loops that `task` starts are shared with threads that find no more bands.
fn in_bands(
    window: WindowContext<'_>,
    scratch: &mut Vec<BandScratch>,
    mut rows: &mut [f32],
    mut projected: &mut [f32],
    task: impl Fn(&mut Band<'_>) + Sync,
) -> Result<()> {
    let WindowContext {
        compute,
        shape,
        cancel,
    } = window;
    let state = shape.state;
    assert_eq!(rows.len(), shape.count * state);
    let width = projected.len() / shape.count;
    assert_eq!(projected.len(), shape.count * width);
    let mut first = 0;
    for count in compute.band_loops(shape.count) {
        cancel.check()?;
        let counts = compute.bands(count);
        if scratch.len() < counts.len() {
            scratch.resize_with(counts.len(), BandScratch::default);
        }
        let mut bands: Vec<Band<'_>> = counts
            .zip(&mut *scratch)
            .map(|(count, scratch)| {
                let band = Band {
                    first,
                    shape: BlockShape { count, ..shape },
                    rows: rows.split_off_mut(..count * state).expect("its rows"),
                    projected: projected.split_off_mut(..count * width).expect("its room"),
                    scratch,
                };
                first += count;
                band
            })
            .collect();
        compute.pool().for_each_band(&mut bands, &task);
    }
    assert_eq!((first, rows.len(), projected.len()), (shape.count, 0, 0));
    Ok(())
}

impl Band<'_> {
    /// Normalizes the rows, expands them with GELU, then adds the contracted activations.
    fn feed_forward(&mut self, compute: &Compute, norm: &LayerNorm, layer: &FeedForward) {
        let FeedForward { expand, contract } = layer;
        let BandScratch { narrow, wide } = &mut *self.scratch;
        let input = narrow.normalize(compute, norm, self.shape, self.rows, expand);
        let hidden = wide.gelu(compute, &input, contract, self.shape);
        hidden.write(self.rows, Epilogue::Add);
    }

    /// Normalizes the rows and makes the queries, keys and values of `layer` from them.
    fn project(&mut self, compute: &Compute, layer: &EncoderLayer) {
        let norm = &layer.attention_norm;
        let narrow = &mut self.scratch.narrow;
        let qkv = &layer.attention.query_key_value;
        let input = narrow.normalize(compute, norm, self.shape, self.rows, qkv);
        input.write(self.projected, Epilogue::Store);
    }
}

/// Both convolutions use float weights and read overlapping windows directly.
pub(crate) fn convolve(compute: &Compute, layer: &Linear, input: Rows<'_>, out: &mut [f32]) {
    compute.window_linear(layer, input, out, Epilogue::Gelu);
}
