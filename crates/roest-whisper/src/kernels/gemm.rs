//! One product over an audio window. A task owns a strip of weight rows for every
//! position. For each slice of K, bring those weights in once and pass all positions
//! over them before advancing. Only the task's sums survive from one slice to the
//! next. Each sum follows the decoder kernel's K order, including across slices.

use super::buffer::{self, LINE, Line};
use super::matrix::{GROUP, Packed, Panels, Product, ScalarProduct, VectorProduct};
use super::products::InputBlock;
use super::q5_0::BLOCK;
use super::{Compute, Epilogue, KeyValues, Linear, Rows, VectorIsa, vector};

/// One strip is a whole quantization block. No two tasks can own part of the
/// same block, even when expand and contract use different weight formats.
const STRIP: usize = BLOCK;
const _: () = assert!(STRIP.is_multiple_of(GROUP) && STRIP.is_multiple_of(LINE));

/// Reuse this much input across the panels in a strip before taking more.
/// A multiple of both vector kernels' register tiles.
const POSITIONS: usize = 48;

/// A float panel is 16 KiB. Four unpacked integer panels together are 18 KiB.
const FLOAT_DEPTH: usize = 256;
const BLOCKS: usize = 16;

/// The input is in the format of its consumer. The scalar reference still
/// quantizes plain rows itself.
#[derive(Clone, Copy)]
pub(super) enum Input<'a> {
    Floats(Rows<'a>),
    Blocks(&'a [InputBlock]),
}

impl Compute {
    /// Only the quantized panel kernel consumes blocks prepared by the producer.
    pub(super) fn block_kernel(&self, layer: &Linear) -> Option<VectorIsa> {
        let product = self.vector_product(layer)?;
        matches!(product.panels, Panels::Q5_0(_)).then_some(product.isa)
    }
}

/// Pair the inputs with their weights once, before scheduling any strips.
pub(super) enum Gemm<'a> {
    Scalar(ScalarProduct<'a>, Rows<'a>),
    Vector(VectorGemm<'a>),
}

#[derive(Clone, Copy)]
enum Pair<'a> {
    Floats(&'a [Line], Rows<'a>),
    Blocks(&'a [Packed], &'a [InputBlock]),
}

pub(super) struct VectorGemm<'a> {
    pool: &'a crate::pool::Pool,
    isa: VectorIsa,
    layer: &'a Linear,
    pair: Pair<'a>,
    count: usize,
}

impl<'a> Gemm<'a> {
    pub(super) fn new(compute: &'a Compute, layer: &'a Linear, input: Input<'a>) -> Self {
        if let Input::Floats(rows) = input {
            assert_eq!(rows.width(), layer.weight.cols());
        }
        match (compute.bind(layer), input) {
            (Product::Scalar(product), Input::Floats(rows)) => Self::Scalar(product, rows),
            (Product::Scalar(_), Input::Blocks(_)) => panic!("scalar products take float rows"),
            (Product::Vector(product), input) => Self::Vector(VectorGemm::new(product, input)),
        }
    }

    pub(super) fn write(&self, out: &mut [f32], op: Epilogue) {
        match self {
            Self::Scalar(product, rows) => product.linear(*rows, out, op),
            Self::Vector(product) => product.write(out, op),
        }
    }

    pub(super) fn audio(&self, caches: &mut [KeyValues]) {
        match self {
            Self::Scalar(product, rows) => {
                audio_rows(product.layer, rows.count(), caches, |first, count, out| {
                    product.linear(rows.slice(first, count), out, Epilogue::Store);
                });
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
    caches: &mut [KeyValues],
    write: impl Fn(usize, usize, &mut [f32]),
) {
    let width = layer.weight.rows();
    let pair = 2 * layer.weight.cols();
    assert_eq!(width, caches.len() * pair);
    for first in (0..positions).step_by(LINE) {
        let count = LINE.min(positions - first);
        buffer::with_floats(count * width, |out| {
            write(first, count, out);
            let rows = Rows::dense(out, width);
            for (layer, cache) in caches.iter_mut().enumerate() {
                cache.store(first, rows.columns(layer * pair, pair));
            }
        });
    }
}

impl<'a> VectorGemm<'a> {
    fn new(product: VectorProduct<'a>, input: Input<'a>) -> Self {
        let VectorProduct {
            pool,
            isa,
            layer,
            panels,
        } = product;
        let (pair, count) = match (panels, input) {
            (Panels::F32(w), Input::Floats(x)) => (Pair::Floats(w.lines(), x), x.count()),
            (Panels::Q5_0(w), Input::Blocks(x)) => {
                let per_row = layer.weight.cols() / BLOCK;
                assert!(x.len().is_multiple_of(per_row));
                (Pair::Blocks(w, x), x.len() / per_row)
            }
            _ => panic!("input format does not match the weights"),
        };
        Self {
            pool,
            isa,
            layer,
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
                    vector::finish(self.isa, sums, bias, op, tile.row(i));
                });
            });
    }

    /// One stacked product. Each task owns one head of one layer,
    /// both K and V, for the whole window. The only f32 intermediate
    /// is a strip of sums, even when the caches are bf16.
    fn audio(&self, caches: &mut [KeyValues]) {
        let state = self.layer.weight.cols();
        let width = caches[0].width();
        let heads = caches[0].heads();
        assert_eq!(self.layer.weight.rows(), caches.len() * 2 * state);
        if !width.is_multiple_of(STRIP) {
            return audio_rows(self.layer, self.count, caches, |first, count, out| {
                let pair = match self.pair {
                    Pair::Floats(w, x) => Pair::Floats(w, x.slice(first, count)),
                    Pair::Blocks(w, x) => {
                        let stride = state / BLOCK;
                        Pair::Blocks(w, &x[first * stride..][..count * stride])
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
        let mut destinations: Vec<_> = caches
            .iter_mut()
            .flat_map(|cache| cache.audio_heads(self.count))
            .collect();
        self.pool.for_each_chunk(&mut destinations, 1, &|i, dst| {
            let first = i / heads * 2 * state + i % heads * width;
            for offset in [0, state] {
                for col in (0..width).step_by(STRIP) {
                    self.strip(first + offset + col, |pos, sums, bias| {
                        let mut row = [0.0; STRIP];
                        vector::finish(self.isa, sums, bias, Epilogue::Store, &mut row);
                        dst[0].write(pos, col, offset == 0, &row);
                    });
                }
            }
        });
        drop(destinations);
        for cache in caches {
            cache.finish(self.count);
        }
    }

    pub(super) fn gelu_blocks(&self, out: &mut [InputBlock]) {
        let width = self.layer.weight.rows();
        assert!(width.is_multiple_of(BLOCK));
        assert_eq!(Some(out.len()), self.count.checked_mul(width / BLOCK));
        self.pool
            .for_each_tile(out, width / BLOCK, (self.count, 1), &|_, block, tile| {
                self.strip(block * BLOCK, |i, sums, bias| {
                    vector::gelu_blocks(self.isa, sums, bias, tile.row(i));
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
                    let stride = self.layer.weight.cols() / BLOCK;
                    let first = col / GROUP * stride;
                    let weights = &w[first..][..width.div_ceil(GROUP) * stride];
                    let sums = sums.as_chunks_mut().0;
                    integers(isa, weights, x, stride, sums);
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
                vector::float_products(isa, x, &w[k..][..depth], &mut y[i..][..n]);
            }
        }
    }
}

fn integers(
    isa: VectorIsa,
    weights: &[Packed],
    input: &[InputBlock],
    stride: usize,
    sums: &mut [[f32; GROUP]],
) {
    let count = input.len() / stride;
    let panels = weights.len() / stride;
    // Keeping the model packed saves a third of the weight traffic and space.
    // Unlike unpacking per query batch, this costs one unpack per window.
    buffer::with_groups(panels * BLOCKS, |scratch| {
        for k in (0..stride).step_by(BLOCKS) {
            let depth = BLOCKS.min(stride - k);
            let groups = &mut scratch[..panels * depth];
            for (w, g) in weights
                .chunks_exact(stride)
                .zip(groups.chunks_exact_mut(depth))
            {
                vector::unpack(isa, &w[k..][..depth], g);
            }
            for i in (0..count).step_by(POSITIONS) {
                let n = POSITIONS.min(count - i);
                let x = &input[i * stride..];
                for (g, y) in groups.chunks_exact(depth).zip(sums.chunks_exact_mut(count)) {
                    vector::integer_products(isa, x, stride, k, g, &mut y[i..][..n]);
                }
            }
        }
    });
}
