//! One product over an audio window. A task owns a strip of weight rows for every
//! position. For each slice of K, bring those weights in once and pass all positions
//! over them before advancing. Only the task's sums survive from one slice to the
//! next. Each sum follows the decoder kernel's K order, including across slices.

use super::buffer::{self, LINE, Line};
use super::matrix::{GROUP, Packed, Weights};
use super::products::InputBlock;
use super::q5_0::BLOCK;
use super::{Compute, Epilogue, Isa, KeyValues, Linear, Rows, scalar, vector};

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

pub(super) fn takes_blocks(layer: &Linear) -> bool {
    matches!(layer.weight.weights(), Weights::Q5_0Panels(_))
}

/// The same product can finish in float rows or feed another product directly.
pub(super) struct Gemm<'a> {
    compute: &'a Compute,
    layer: &'a Linear,
    input: Input<'a>,
    count: usize,
}

impl<'a> Gemm<'a> {
    pub(super) fn new(compute: &'a Compute, layer: &'a Linear, input: Input<'a>) -> Self {
        let weight = &layer.weight;
        assert_eq!(compute.isa(), weight.isa());
        if let Some(bias) = &layer.bias {
            assert_eq!(bias.len(), weight.rows());
        }
        let count = match input {
            Input::Floats(rows) => {
                assert!(!takes_blocks(layer));
                assert_eq!(rows.width(), weight.cols());
                rows.count()
            }
            Input::Blocks(blocks) => {
                assert!(takes_blocks(layer));
                let per_row = weight.cols() / BLOCK;
                assert!(blocks.len().is_multiple_of(per_row));
                blocks.len() / per_row
            }
        };
        Self {
            compute,
            layer,
            input,
            count,
        }
    }

    pub(super) fn write(&self, out: &mut [f32], op: Epilogue) {
        let width = self.layer.weight.rows();
        assert_eq!(Some(out.len()), self.count.checked_mul(width));
        if self.compute.isa().level() == super::Level::Scalar {
            let Input::Floats(rows) = self.input else {
                unreachable!()
            };
            return scalar::linear(self.compute.pool(), self.layer, rows, out, op);
        }
        self.compute
            .pool()
            .for_each_tile(out, width, (self.count, STRIP), &|_, col, tile| {
                self.strip(col, |i, sums, bias| {
                    vector::finish(self.compute.isa(), sums, bias, op, tile.row(i));
                });
            });
    }

    /// One stacked product. Each task owns one head of one layer,
    /// both K and V, for the whole window. The only f32 intermediate
    /// is a strip of sums, even when the caches are bf16.
    pub(super) fn audio(&self, caches: &mut [KeyValues]) {
        let state = self.layer.weight.cols();
        let width = caches[0].width();
        let heads = caches[0].heads();
        assert_eq!(self.layer.weight.rows(), caches.len() * 2 * state);
        if self.compute.isa().level() == super::Level::Scalar || !width.is_multiple_of(STRIP) {
            return self.audio_rows(caches);
        }
        let mut destinations: Vec<_> = caches
            .iter_mut()
            .flat_map(|cache| cache.audio_heads(self.count))
            .collect();
        self.compute
            .pool()
            .for_each_chunk(&mut destinations, 1, &|i, dst| {
                let first = i / heads * 2 * state + i % heads * width;
                for offset in [0, state] {
                    for col in (0..width).step_by(STRIP) {
                        self.strip(first + offset + col, |pos, sums, bias| {
                            let mut row = [0.0; STRIP];
                            vector::finish(
                                self.compute.isa(),
                                sums,
                                bias,
                                Epilogue::Store,
                                &mut row,
                            );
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

    /// Plain scalar rows, or a head that shares a strip with another
    /// head. Bound the intermediate to one cache chunk per layer.
    fn audio_rows(&self, caches: &mut [KeyValues]) {
        let width = self.layer.weight.rows();
        let pair = 2 * self.layer.weight.cols();
        for first in (0..self.count).step_by(LINE) {
            let count = LINE.min(self.count - first);
            let input = match self.input {
                Input::Floats(rows) => Input::Floats(rows.slice(first, count)),
                Input::Blocks(blocks) => {
                    let stride = self.layer.weight.cols() / BLOCK;
                    Input::Blocks(&blocks[first * stride..][..count * stride])
                }
            };
            buffer::with_floats(count * width, |out| {
                Self::new(self.compute, self.layer, input).write(out, Epilogue::Store);
                let rows = Rows::dense(out, width);
                for (layer, cache) in caches.iter_mut().enumerate() {
                    cache.store(first, rows.columns(layer * pair, pair));
                }
            });
        }
    }

    pub(super) fn gelu_blocks(&self, out: &mut [InputBlock]) {
        let width = self.layer.weight.rows();
        assert!(width.is_multiple_of(BLOCK));
        assert_eq!(Some(out.len()), self.count.checked_mul(width / BLOCK));
        self.compute.pool().for_each_tile(
            out,
            width / BLOCK,
            (self.count, 1),
            &|_, block, tile| {
                self.strip(block * BLOCK, |i, sums, bias| {
                    vector::gelu_blocks(self.compute.isa(), sums, bias, tile.row(i));
                });
            },
        );
    }

    #[inline(always)]
    fn strip(&self, col: usize, mut emit: impl FnMut(usize, &[f32], Option<&[f32]>)) {
        let width = STRIP.min(self.layer.weight.rows() - col);
        let bias = self.layer.bias.as_deref().map(|b| &b[col..][..width]);
        let isa = self.compute.isa();
        let count = self.count;
        buffer::with_floats(count * STRIP, |sums| {
            sums.fill(0.0);
            match (self.layer.weight.weights(), self.input) {
                (Weights::F32Panels(w), Input::Floats(x)) => {
                    let first = col / LINE * x.width();
                    let weights = &w.lines()[first..][..width.div_ceil(LINE) * x.width()];
                    let sums = sums.as_chunks_mut().0;
                    floats(isa, weights, x, sums);
                    gather(sums, count, |i, row| emit(i, &row[..width], bias));
                }
                (Weights::Q5_0Panels(w), Input::Blocks(x)) => {
                    let stride = self.layer.weight.cols() / BLOCK;
                    let first = col / GROUP * stride;
                    let weights = &w[first..][..width.div_ceil(GROUP) * stride];
                    let sums = sums.as_chunks_mut().0;
                    integers(isa, weights, x, stride, sums);
                    gather(sums, count, |i, row| emit(i, &row[..width], bias));
                }
                _ => unreachable!("vector weights and their prepared inputs"),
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

fn floats(isa: Isa, weights: &[Line], input: Rows<'_>, sums: &mut [[f32; LINE]]) {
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
    isa: Isa,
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
