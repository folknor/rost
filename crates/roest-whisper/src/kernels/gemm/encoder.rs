//! One product over an audio window. A task owns a strip of weight rows for every
//! position. For each slice of K, bring those weights in once and pass all positions
//! over them before advancing. Only the task's sums survive from one slice to the
//! next. Each sum follows the decoder kernel's K order, including across slices.

use super::*;
use crate::kernels::micro::FLOAT_INPUTS;
use crate::kernels::stacked::Kv;

/// One strip is a whole quantization block. No two tasks can own part of the
/// same block, even when expand and contract use different weight formats.
const STRIP: usize = BLOCK;
const _: () = assert!(STRIP.is_multiple_of(GROUP) && STRIP.is_multiple_of(LINE));

/// Reuse this much input across the panels in a strip before taking more.
/// Whole register tiles, so that a full block leaves no register unused.
const POSITIONS: usize = 48;
const _: () = assert!(POSITIONS.is_multiple_of(FLOAT_INPUTS));
#[cfg(target_arch = "x86_64")]
const _: () = {
    use crate::kernels::isa::{Avx, Avx2};
    use crate::kernels::simd::Simd;

    assert!(POSITIONS.is_multiple_of(<Avx as Simd>::INTEGER_INPUTS));
    assert!(POSITIONS.is_multiple_of(<Avx2 as Simd>::INTEGER_INPUTS));
};

/// Blocks of q5_0 weights unpacked at a time, for all four panels of a strip: 18 KiB.
const BLOCKS: usize = 16;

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
    /// Already materialized rows, possibly overlapping as in a convolution.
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

    /// False if any key or value is nonfinite in its destination format.
    pub(crate) fn audio(&self, caches: &mut [AudioCache]) -> bool {
        match self {
            Self::Scalar(product, rows) => {
                audio_rows(product.layer, rows.count(), caches, |first, count, out| {
                    product.linear(rows.slice(first, count), out, Epilogue::Store);
                })
            }
            Self::Vector(product) => product.audio(caches),
        }
    }
}

/// Plain scalar rows, or a head that shares a strip with another
/// head. Bound the intermediate to one cache chunk per layer.
fn audio_rows(
    layer: &Linear,
    positions: usize,
    caches: &mut [AudioCache],
    write: impl Fn(usize, usize, &mut [f32]),
) -> bool {
    let width = layer.weight.rows();
    let kv = Kv(layer.weight.cols());
    assert_eq!(kv.layers(width), caches.len());
    for first in (0..positions).step_by(LINE) {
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
            return false;
        }
    }
    true
}

impl<'a> VectorGemm<'a> {
    fn new(product: VectorProduct<'a>, pair: Pair<'a>, count: usize) -> Self {
        Self {
            pool: product.pool,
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
    fn audio(&self, caches: &mut [AudioCache]) -> bool {
        let state = self.layer.weight.cols();
        let kv = Kv(state);
        assert_eq!(kv.layers(self.layer.weight.rows()), caches.len());
        let shape = caches[0].shape();
        let width = shape.head_width;
        if !width.is_multiple_of(STRIP) {
            return audio_rows(self.layer, self.count, caches, |first, count, out| {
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
            });
        }
        AudioCache::write_heads(caches, self.count, self.pool, |i, dst| {
            let (key, value) = kv.head(shape, i);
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
                    floats(isa, weights, x, sums);
                    gather(sums, count, |i, row| emit(i, &row[..width], bias));
                }
                Pair::Blocks(w, x) => {
                    let blocks_per_row = x.per_row.count();
                    let first = col / GROUP * blocks_per_row;
                    let weights = &w[first..][..width.div_ceil(GROUP) * blocks_per_row];
                    let sums = sums.as_chunks_mut().0;
                    integers(isa, weights, x, sums);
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

fn floats(isa: VectorIsa, weights: &[Line], input: Rows<'_>, sums: &mut [[f32; LINE]]) {
    let cols = input.width();
    let count = input.count();
    for k in (0..cols).step_by(FLOAT_DEPTH) {
        let depth = FLOAT_DEPTH.min(cols - k);
        let x = input.columns(k, depth);
        for i in (0..count).step_by(POSITIONS) {
            let n = POSITIONS.min(count - i);
            let x = x.slice(i, n);
            for (w, y) in weights.chunks_exact(cols).zip(sums.chunks_exact_mut(count)) {
                micro::float_products(isa, x, &w[k..][..depth], &mut y[i..][..n]);
            }
        }
    }
}

fn integers(isa: VectorIsa, weights: &[Packed], input: BlockRows<'_>, sums: &mut [[f32; GROUP]]) {
    let blocks_per_row = input.per_row.count();
    let count = input.data.len() / blocks_per_row;
    let panels = weights.len() / blocks_per_row;
    // Keeping the model packed saves a third of the weight traffic and space.
    // Unlike unpacking per query batch, this costs one unpack per window.
    buffer::with_groups(panels * BLOCKS, |scratch| {
        for k in (0..blocks_per_row).step_by(BLOCKS) {
            let depth = BLOCKS.min(blocks_per_row - k);
            let groups = &mut scratch[..panels * depth];
            for (w, g) in weights
                .chunks_exact(blocks_per_row)
                .zip(groups.chunks_exact_mut(depth))
            {
                micro::unpack(isa, &w[k..][..depth], g);
            }
            for i in (0..count).step_by(POSITIONS) {
                let n = POSITIONS.min(count - i);
                let x = input.starting_at(i, Blocks(k));
                for (g, y) in groups.chunks_exact(depth).zip(sums.chunks_exact_mut(count)) {
                    micro::integer_products(isa, x, g, &mut y[i..][..n]);
                }
            }
        }
    });
}
