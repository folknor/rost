//! Keep both product inputs across layers, including quantized activations.
use super::ProductScratch;
use crate::kernels::{
    AudioWrite, BlockShape, Compute, Epilogue, Inputs, LayerNorm, Linear, Rows, WindowBand,
    WindowHeads, WindowWrite,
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
    /// One for each band that is worked on at the same time. They belong to the encoder and not to
    /// threads, whose number is not bounded: any thread can call it.
    bands: Vec<ProductScratch>,
}

/// Some consecutive positions on their way from one attention to the next.
struct Band<'a> {
    /// Its first position in the window.
    first: usize,
    shape: BlockShape,
    rows: &'a mut [f32],
    scratch: &'a mut ProductScratch,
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
        heads: &mut WindowHeads,
    ) -> Result<()> {
        let WindowContext {
            compute,
            shape,
            cancel,
        } = window;
        let count = shape.count;
        let Self { found, bands } = self;
        let Some(first) = layers.first() else {
            return Ok(());
        };
        // Saving these projections across previews would take three more rows
        // per position, with head offsets that move as the window grows. This
        // whole product took under 2% of the audio path in live replays.
        // See "Growing previews" in reference/performance.md.
        let mut to = heads.begin(count);
        in_bands(window, bands, rows, Some(&mut to), |band, to| {
            band.project(compute, first, to.expect("room for the queries"));
        })?;
        to.commit();
        for (i, layer) in layers.iter().enumerate() {
            let next = layers.get(i + 1);
            cancel.check()?;
            #[cfg(feature = "bench")]
            crate::bench::stage("encoder attention");
            let found = found.attend(compute, heads, &layer.attention.out);
            let mut to = next.map(|_| heads.begin(count));
            in_bands(window, bands, rows, to.as_mut(), |band, to| {
                found
                    .slice(band.first, band.shape.count)
                    .write(band.rows, Epilogue::Add);
                band.feed_forward(compute, &layer.feed_forward_norm, &layer.feed_forward);
                if let (Some(next), Some(to)) = (next, to) {
                    band.project(compute, next, to);
                }
            })?;
            if let Some(to) = to {
                to.commit();
            }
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
        in_bands(window, &mut self.bands, rows, None, |band, _| {
            band.feed_forward(window.compute, norm, layer);
        })
    }
}

/// Calls `task` for bands of the window, which cover it, with the same positions of `heads` if there are
/// any. The loops that `task` starts are shared with threads that find no more bands.
fn in_bands(
    window: WindowContext<'_>,
    scratch: &mut Vec<ProductScratch>,
    mut rows: &mut [f32],
    mut heads: Option<&mut WindowWrite<'_>>,
    task: impl Fn(&mut Band<'_>, Option<&mut WindowBand<'_>>) + Sync,
) -> Result<()> {
    let WindowContext {
        compute,
        shape,
        cancel,
    } = window;
    let state = shape.state;
    assert_eq!(rows.len(), shape.count * state);
    let mut first = 0;
    for count in compute.band_loops(shape.count) {
        cancel.check()?;
        #[cfg(feature = "bench")]
        crate::bench::stage("encoder band products");
        let counts = compute.bands(count);
        if scratch.len() < counts.len() {
            scratch.resize_with(counts.len(), ProductScratch::default);
        }
        let mut bands: Vec<Band<'_>> = counts
            .clone()
            .zip(&mut *scratch)
            .map(|(count, scratch)| {
                let band = Band {
                    first,
                    shape: BlockShape { count, ..shape },
                    rows: rows.split_off_mut(..count * state).expect("its rows"),
                    scratch,
                };
                first += count;
                band
            })
            .collect();
        if let Some(heads) = &mut heads {
            heads.lend(counts, |parts| {
                let mut bands: Vec<_> = bands.iter_mut().zip(parts).collect();
                let task = &|(band, to): &mut (&mut Band<'_>, &mut WindowBand<'_>)| {
                    assert_eq!(band.first, to.first());
                    task(band, Some(to));
                };
                compute.pool().for_each_band(&mut bands, task);
            });
        } else {
            let task = &|band: &mut Band<'_>| task(band, None);
            compute.pool().for_each_band(&mut bands, task);
        }
    }
    assert_eq!((first, rows.len()), (shape.count, 0));
    Ok(())
}

impl Band<'_> {
    /// Normalizes the rows, expands them with GELU, then adds the contracted activations.
    fn feed_forward(&mut self, compute: &Compute, norm: &LayerNorm, layer: &FeedForward) {
        self.scratch
            .expand_contract(compute, norm, self.shape, layer, self.rows);
    }

    /// Normalizes the rows and makes the queries, keys and values of `layer` from them.
    fn project(&mut self, compute: &Compute, layer: &EncoderLayer, to: &mut WindowBand<'_>) {
        let norm = &layer.attention_norm;
        let narrow = &mut self.scratch.narrow;
        let qkv = &layer.attention.query_key_value;
        let input = narrow.normalize(compute, norm, self.shape, self.rows, qkv);
        input.heads(to);
    }
}

/// Both convolutions use float weights and read overlapping windows directly.
pub(crate) fn convolve(compute: &Compute, layer: &Linear, input: Rows<'_>, out: &mut [f32]) {
    compute.window_linear(layer, input, out, Epilogue::Gelu);
}
