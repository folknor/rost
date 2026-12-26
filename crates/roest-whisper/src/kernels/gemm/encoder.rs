//! One product over an audio window. A task owns a strip of weight rows for every
//! position. For each slice of K, bring those weights in once and pass all positions
//! over them before advancing. Only the task's sums survive from one slice to the
//! next. Each sum follows the decoder kernel's K order, including across slices.

use super::*;
use crate::kernels::stacked::Kv;
use crate::{Cancel, Error, Result};

/// One strip is a whole quantization block. No two tasks can own part of the
/// same block, even when expand and contract use different weight formats.
const STRIP: usize = BLOCK;
// gelu_blocks below emits exactly one InputBlock per strip.
const _: () = assert!(STRIP == BLOCK && STRIP.is_multiple_of(super::super::PANEL));

/// The scalar kernel quantizes its own float rows, even for q5_0.
/// Only q5_0 panels can consume blocks directly from a producer.
#[derive(Clone, Copy)]
pub(super) enum Consumer<'a> {
    Floats(FloatWeights<'a>),
    Blocks(BlockWeights<'a>),
}

#[derive(Clone, Copy)]
pub(super) enum FloatWeights<'a> {
    Scalar(ScalarProduct<'a>),
    Panels(VectorProduct<'a>, &'a [Line]),
}

#[derive(Clone, Copy)]
pub(super) struct BlockWeights<'a> {
    product: VectorProduct<'a>,
    weights: &'a [Packed],
}

impl Compute {
    pub(super) fn consumer<'a>(&'a self, layer: &'a Linear) -> Consumer<'a> {
        match self.bind(layer) {
            Product::Scalar(p) => Consumer::Floats(FloatWeights::Scalar(p)),
            Product::Vector(p) => match p.panels {
                Panels::F32(w) => Consumer::Floats(FloatWeights::Panels(p, w.lines())),
                Panels::Q5_0(weights) => Consumer::Blocks(BlockWeights {
                    product: p,
                    weights,
                }),
            },
        }
    }
}

impl<'a> FloatWeights<'a> {
    pub(super) fn with(self, rows: Rows<'a>) -> Gemm<'a> {
        match self {
            Self::Scalar(p) => {
                assert_eq!(rows.width(), p.layer.weight.cols());
                Gemm::Scalar(p, rows)
            }
            Self::Panels(p, w) => {
                assert_eq!(rows.width(), p.layer.weight.cols());
                Gemm::Vector(VectorGemm::new(p, Pair::Floats(w, rows), rows.count()))
            }
        }
    }
}

impl<'a> BlockWeights<'a> {
    pub(super) fn isa(self) -> VectorIsa {
        self.product.isa
    }

    pub(super) fn with(self, blocks: &'a [InputBlock], width: usize) -> Gemm<'a> {
        assert_eq!(width, self.product.layer.weight.cols());
        let input = BlockRows::new(blocks, width);
        Gemm::Vector(VectorGemm::new(
            self.product,
            Pair::Blocks(self.weights, input),
            blocks.len() / input.per_row.count(),
        ))
    }
}

impl Consumer<'_> {
    /// Rows that are already there, possibly overlapping as in a convolution. Loaded convolutions
    /// have float weights. Only the tests of the kernels bring q5_0 here, to compare it with blocks
    /// that a producer wrote.
    pub(super) fn write_rows(self, input: Rows<'_>, out: &mut [f32], op: Epilogue) {
        match self {
            Self::Floats(w) => w.with(input).write(out, op),
            Self::Blocks(w) => InputBlock::with_rows(w.isa(), input, |blocks| {
                w.with(blocks, input.width()).write(out, op);
            }),
        }
    }
}

/// Pair the inputs with their weights once, before scheduling any strips.
#[must_use]
pub(crate) enum Gemm<'a> {
    Scalar(ScalarProduct<'a>, Rows<'a>),
    Vector(VectorGemm<'a>),
}

#[derive(Clone, Copy)]
enum Pair<'a> {
    Floats(&'a [Line], Rows<'a>),
    Blocks(&'a [Packed], BlockRows<'a>),
}

pub(crate) struct VectorGemm<'a> {
    pool: &'a crate::pool::Pool,
    schedule: &'static Schedule,
    isa: VectorIsa,
    layer: &'a Linear,
    pair: Pair<'a>,
    count: usize,
}

impl Gemm<'_> {
    pub(crate) fn write(&self, out: &mut [f32], op: Epilogue) {
        match self {
            Self::Scalar(product, rows) => product.linear(*rows, out, op),
            Self::Vector(product) => product.write(out, op),
        }
    }

    /// Fails if any key or value is nonfinite in its destination format, or if the caller
    /// wants to stop. Then the caches can hold a part of the window.
    pub(crate) fn audio(&self, caches: &mut [AudioCache], cancel: Cancel<'_>) -> Result<()> {
        match self {
            Self::Scalar(product, rows) => {
                let write = |first, count, out: &mut [f32]| {
                    product.linear(rows.slice(first, count), out, Epilogue::Store);
                };
                audio_rows(product.layer, rows.count(), caches, cancel, write)
            }
            Self::Vector(product) => product.audio(caches, cancel),
        }
    }
}

/// Plain scalar rows, or a head that shares a strip with another
/// head. Bound the intermediate to one cache chunk per layer. Those
/// positions are visible as soon as they are stored.
fn audio_rows(
    layer: &Linear,
    positions: usize,
    caches: &mut [AudioCache],
    cancel: Cancel<'_>,
    write: impl Fn(usize, usize, &mut [f32]),
) -> Result<()> {
    let kv = Kv(caches[0].shape().state());
    let width = kv.width() * caches.len();
    assert_eq!(layer.weight.rows(), width);
    for first in (0..positions).step_by(LINE) {
        cancel.check()?;
        let count = LINE.min(positions - first);
        let finite = buffer::with_floats(count * width, |out| {
            write(first, count, out);
            let rows = Rows::dense(out, width);
            for (layer, cache) in caches.iter_mut().enumerate() {
                let part = kv.layer(rows, layer);
                if !(0..count).all(|i| cache.format().keeps_finite(part.row(i))) {
                    return false;
                }
                cache.store(first, part);
            }
            true
        });
        if !finite {
            return Err(Error::NonFiniteAudio);
        }
    }
    Ok(())
}

impl<'a> VectorGemm<'a> {
    fn new(product: VectorProduct<'a>, pair: Pair<'a>, count: usize) -> Self {
        Self {
            pool: product.pool,
            schedule: product.schedule,
            isa: product.isa,
            layer: product.layer,
            pair,
            count,
        }
    }

    fn write(&self, out: &mut [f32], op: Epilogue) {
        let width = self.layer.weight.rows();
        assert_eq!(Some(out.len()), self.count.checked_mul(width));
        self.pool
            .for_each_tile(out, width, (self.count, STRIP), &|_, col, tile| {
                self.strip(col, |i, sums, bias| {
                    micro::finish(self.isa, sums, bias, op, tile.row(i));
                });
            });
    }

    /// One stacked product. Each task owns one head of one layer,
    /// both K and V, for the whole window. The only f32 intermediate
    /// is a strip of sums, even when the caches are bf16.
    ///
    /// It is cut into loops, with a question to the caller before each. All but the
    /// last have the same number of tasks for every thread, so that the cuts leave few
    /// threads without work. A head is the smallest task, however wide it is.
    fn audio(&self, caches: &mut [AudioCache], cancel: Cancel<'_>) -> Result<()> {
        let shape = caches[0].shape();
        let state = shape.state();
        let kv = Kv(state);
        assert_eq!(self.layer.weight.rows(), kv.width() * caches.len());
        let width = shape.head_width;
        if !width.is_multiple_of(STRIP) {
            return audio_rows(
                self.layer,
                self.count,
                caches,
                cancel,
                |first, count, out| {
                    let pair = match self.pair {
                        Pair::Floats(w, x) => Pair::Floats(w, x.slice(first, count)),
                        Pair::Blocks(w, x) => {
                            let start = x.row_start(first);
                            Pair::Blocks(
                                w,
                                BlockRows::new(&start[..count * x.per_row.count()], state),
                            )
                        }
                    };
                    Self {
                        pair,
                        count,
                        ..*self
                    }
                    .write(out, Epilogue::Store);
                },
            );
        }
        let per_thread = (self.schedule.audio_columns / width).max(1);
        let per_loop = per_thread * self.pool.threads();
        AudioCache::write_heads(caches, self.count, self.pool, per_loop, cancel, |dst| {
            let (key, value) = kv.head(shape, dst.layer, dst.head);
            for (first, is_key) in [(key, true), (value, false)] {
                for col in (0..width).step_by(STRIP) {
                    self.strip(first + col, |pos, sums, bias| {
                        let mut row = [0.0; STRIP];
                        micro::finish(self.isa, sums, bias, Epilogue::Store, &mut row);
                        dst.write(pos, col, is_key, &row);
                    });
                }
            }
        })
    }

    pub(super) fn gelu_blocks(&self, out: &mut [InputBlock]) {
        let width = self.layer.weight.rows();
        let per_row = Blocks::covering(width).count();
        assert_eq!(Some(out.len()), self.count.checked_mul(per_row));
        self.pool
            .for_each_tile(out, per_row, (self.count, 1), &|_, block, tile| {
                self.strip(block * BLOCK, |i, sums, bias| {
                    micro::gelu_blocks(self.isa, sums, bias, tile.row(i));
                });
            });
    }

    #[inline(always)]
    fn strip(&self, col: usize, mut emit: impl FnMut(usize, &[f32], Option<&[f32]>)) {
        let width = STRIP.min(self.layer.weight.rows() - col);
        let bias = self.layer.bias.as_deref().map(|b| &b[col..][..width]);
        let isa = self.isa;
        let count = self.count;
        buffer::with_floats(count * STRIP, |sums| {
            sums.fill(0.0);
            match self.pair {
                Pair::Floats(w, x) => {
                    let first = col / LINE * x.width();
                    let weights = &w[first..][..width.div_ceil(LINE) * x.width()];
                    let sums = sums.as_chunks_mut().0;
                    floats(self.schedule, isa, weights, x, sums);
                    gather(sums, count, |i, row| emit(i, &row[..width], bias));
                }
                Pair::Blocks(w, x) => {
                    let blocks_per_row = x.per_row.count();
                    let first = col / GROUP * blocks_per_row;
                    let weights = &w[first..][..width.div_ceil(GROUP) * blocks_per_row];
                    let sums = sums.as_chunks_mut().0;
                    integers(self.schedule, isa, weights, x, sums);
                    gather(sums, count, |i, row| emit(i, &row[..width], bias));
                }
            }
        });
    }
}

/// The sums are panel-major. Gather all panels of one position before
/// applying bias, residual addition or GELU and quantization.
#[inline(always)]
fn gather<const N: usize>(
    sums: &[[f32; N]],
    count: usize,
    mut emit: impl FnMut(usize, &[f32; STRIP]),
) {
    for i in 0..count {
        let mut row = [0.0; STRIP];
        for (p, to) in row.as_chunks_mut::<N>().0.iter_mut().enumerate() {
            *to = sums[p * count + i];
        }
        emit(i, &row);
    }
}

fn floats(
    schedule: &Schedule,
    isa: VectorIsa,
    weights: &[Line],
    input: Rows<'_>,
    sums: &mut [[f32; LINE]],
) {
    let cols = input.width();
    let count = input.count();
    for k in (0..cols).step_by(schedule.float_depth) {
        let depth = schedule.float_depth.min(cols - k);
        let x = input.columns(k, depth);
        for i in (0..count).step_by(schedule.encoder_rows) {
            let n = schedule.encoder_rows.min(count - i);
            let x = x.slice(i, n);
            for (w, y) in weights.chunks_exact(cols).zip(sums.chunks_exact_mut(count)) {
                micro::float_products(isa, x, &w[k..][..depth], &mut y[i..][..n]);
            }
        }
    }
}

fn integers(
    schedule: &Schedule,
    isa: VectorIsa,
    weights: &[Packed],
    input: BlockRows<'_>,
    sums: &mut [[f32; GROUP]],
) {
    let blocks_per_row = input.per_row.count();
    let count = input.data.len() / blocks_per_row;
    let panels = weights.len() / blocks_per_row;
    // Keeping the model packed saves a third of the weight traffic and space.
    // Unlike unpacking per query batch, this costs one unpack per window.
    buffer::with_groups(panels * schedule.encoder_blocks, |scratch| {
        for k in (0..blocks_per_row).step_by(schedule.encoder_blocks) {
            let depth = schedule.encoder_blocks.min(blocks_per_row - k);
            let groups = &mut scratch[..panels * depth];
            for (w, g) in weights
                .chunks_exact(blocks_per_row)
                .zip(groups.chunks_exact_mut(depth))
            {
                micro::unpack(isa, &w[k..][..depth], g);
            }
            for i in (0..count).step_by(schedule.encoder_rows) {
                let n = schedule.encoder_rows.min(count - i);
                let x = input.starting_at(i, Blocks(k));
                for (g, y) in groups.chunks_exact(depth).zip(sums.chunks_exact_mut(count)) {
                    micro::integer_products(isa, x, g, &mut y[i..][..n]);
                }
            }
        }
    });
}
