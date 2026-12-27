//! A product over an encoder band, an audio window or a wide decoder pass. A task owns a strip of
//! weight rows for some or all positions. For each slice of K, bring those weights in once and pass all
//! positions over them before advancing. Only the task's sums survive from one slice to the
//! next. Each sum follows the decoder kernel's K order, including across slices.

use super::*;
use crate::kernels::{AudioLayers, WindowBand};
use crate::{Cancel, Result};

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
    #[cfg(feature = "bench")]
    Scratch(VectorProduct<'a>, &'a [Packed], crate::bench::EncoderPanel),
    Panels(VectorProduct<'a>, &'a [Line]),
}

#[derive(Clone, Copy)]
pub(in crate::kernels) struct BlockWeights<'a> {
    pub(super) product: VectorProduct<'a>,
    pub(super) weights: IntegerPanels<'a>,
}

impl Compute {
    pub(super) fn consumer<'a>(&'a self, layer: &'a Linear) -> Consumer<'a> {
        match self.bind(layer) {
            Product::Scalar(p) => Consumer::Floats(FloatWeights::Scalar(p)),
            Product::Vector(p) => match p.panels {
                #[cfg(feature = "bench")]
                Panels::Scratch(w, tile) => Consumer::Floats(FloatWeights::Scratch(p, w, *tile)),
                Panels::F32(w) => Consumer::Floats(FloatWeights::Panels(p, w.lines())),
                Panels::Q5_0(weights) => Consumer::Blocks(BlockWeights {
                    product: p,
                    weights: IntegerPanels::Packed(weights),
                }),
                #[cfg(feature = "bench")]
                Panels::Four(w) => Consumer::Blocks(BlockWeights {
                    product: p,
                    weights: IntegerPanels::Four(w),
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
            #[cfg(feature = "bench")]
            Self::Scratch(p, w, tile) => {
                assert_eq!(rows.width(), p.layer.weight.cols());
                Gemm::Vector(VectorGemm::new(
                    p,
                    Pair::Scratch(w, rows, tile),
                    rows.count(),
                ))
            }
            Self::Panels(p, w) => {
                assert_eq!(rows.width(), p.layer.weight.cols());
                Gemm::Vector(VectorGemm::new(p, Pair::Floats(w, rows), rows.count()))
            }
        }
    }
}

impl<'a> BlockWeights<'a> {
    pub(in crate::kernels) fn isa(self) -> VectorIsa {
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
    #[cfg(feature = "bench")]
    Scratch(&'a [Packed], Rows<'a>, crate::bench::EncoderPanel),
    Floats(&'a [Line], Rows<'a>),
    Blocks(IntegerPanels<'a>, BlockRows<'a>),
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
    fn layer(&self) -> &Linear {
        match self {
            Self::Scalar(product, _) => product.layer,
            Self::Vector(product) => product.layer,
        }
    }

    /// Input rows.
    fn count(&self) -> usize {
        match self {
            Self::Scalar(_, rows) => rows.count(),
            Self::Vector(product) => product.count,
        }
    }

    /// The same weights over `count` of the input rows, from `first` on.
    pub(crate) fn slice(&self, first: usize, count: usize) -> Self {
        match self {
            Self::Scalar(product, rows) => Self::Scalar(*product, rows.slice(first, count)),
            Self::Vector(product) => Self::Vector(product.slice(first, count)),
        }
    }

    pub(crate) fn write(&self, out: &mut [f32], op: Epilogue) {
        match self {
            Self::Scalar(product, rows) => product.linear(*rows, out, op),
            Self::Vector(product) => product.write(out, op),
        }
    }

    /// Writes queries, keys and values to where attention reads them, one head after another.
    pub(crate) fn heads(&self, to: &mut WindowBand<'_>) {
        let width = self.layer().weight.rows();
        assert_eq!((self.count(), width), (to.count(), to.width()));
        match self {
            Self::Vector(product) if to.head_width().is_multiple_of(STRIP) => product.heads(to),
            // Plain rows, or heads that share a strip.
            _ => buffer::with_floats(self.count() * width, |rows| {
                self.write(rows, Epilogue::Store);
                to.write_rows(Rows::dense(rows, width));
            }),
        }
    }

    /// Writes the window into every layer of `to`, or fails if any key or value is
    /// nonfinite in its destination format, or if the caller wants to stop.
    pub(crate) fn audio(&self, to: &mut AudioLayers<'_, '_>, cancel: Cancel<'_>) -> Result<()> {
        assert_eq!(self.layer().weight.rows(), to.width());
        assert_eq!(self.count(), to.positions());
        match self {
            Self::Vector(product) if to.head_width().is_multiple_of(STRIP) => {
                product.audio(to, cancel)
            }
            _ => self.audio_rows(to, cancel),
        }
    }

    /// Plain scalar rows, or a head that shares a strip with another
    /// head. Bound the intermediate to one cache chunk per layer.
    fn audio_rows(&self, to: &mut AudioLayers<'_, '_>, cancel: Cancel<'_>) -> Result<()> {
        let width = to.width();
        let positions = to.positions();
        for first in (0..positions).step_by(LINE) {
            cancel.check()?;
            #[cfg(feature = "bench")]
            crate::bench::stage("audio projection rows");
            let count = LINE.min(positions - first);
            buffer::with_floats(count * width, |out| {
                self.slice(first, count).write(out, Epilogue::Store);
                to.append(Rows::dense(out, width))
            })?;
        }
        Ok(())
    }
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

    fn slice(&self, first: usize, count: usize) -> Self {
        let pair = match self.pair {
            #[cfg(feature = "bench")]
            Pair::Scratch(w, x, tile) => Pair::Scratch(w, x.slice(first, count), tile),
            Pair::Floats(w, x) => Pair::Floats(w, x.slice(first, count)),
            Pair::Blocks(w, x) => {
                let rows = &x.row_start(first)[..count * x.per_row.count()];
                Pair::Blocks(w, BlockRows::new(rows, self.layer.weight.cols()))
            }
        };
        Self {
            pair,
            count,
            ..*self
        }
    }

    fn write(&self, out: &mut [f32], op: Epilogue) {
        let width = self.layer.weight.rows();
        assert_eq!(Some(out.len()), self.count.checked_mul(width));
        // In the convolutions a whole window of sums can evict the inputs of the next
        // strip. Cut across positions too. Keep a band together to share weight unpacking.
        let height = match self.pair {
            Pair::Floats(..) => self.schedule.encoder_rows,
            #[cfg(feature = "bench")]
            Pair::Scratch(..) => self.count,
            Pair::Blocks(..) => self.count,
        };
        self.pool
            .for_each_tile(out, width, (height, STRIP), &|first, col, tile| {
                let part;
                let product = if tile.rows() == self.count {
                    self
                } else {
                    part = self.slice(first, tile.rows());
                    &part
                };
                product.strip(col, |i, sums, bias| {
                    micro::finish(self.isa, sums, bias, op, tile.row(i));
                });
            });
    }

    fn heads(&self, to: &mut WindowBand<'_>) {
        to.fill(self.pool, |to| {
            self.strip(to.source(), |position, sums, bias| {
                let mut row = [0.0; STRIP];
                micro::finish(self.isa, sums, bias, Epilogue::Store, &mut row);
                to.write(position, &row);
            });
        });
    }

    /// One stacked product. Each task owns one head of one layer,
    /// both K and V, for the whole window. The only f32 scratch
    /// storage it needs beyond the strip of sums is one panel of finished rows.
    ///
    /// It is cut into loops, with a question to the caller before each. All but the
    /// last have the same number of tasks for every thread, so that the cuts leave few
    /// threads without work. A head is the smallest task, however wide it is.
    fn audio(&self, to: &mut AudioLayers<'_, '_>, cancel: Cancel<'_>) -> Result<()> {
        let per_thread = (self.schedule.audio_columns / to.head_width()).max(1);
        let per_loop = per_thread * self.pool.threads();
        to.fill(self.pool, per_loop, cancel, |to| {
            self.strip(to.source(), |position, sums, bias| {
                let mut row = [0.0; STRIP];
                micro::finish(self.isa, sums, bias, Epilogue::Store, &mut row);
                to.write(position, &row);
            });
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
        buffer::with_floats(count * STRIP, |sums| match self.pair {
            #[cfg(feature = "bench")]
            Pair::Scratch(w, x, tile) => {
                let sums = sums.as_chunks_mut::<LINE>().0;
                for (i, y) in sums
                    .chunks_exact_mut(count)
                    .take(width.div_ceil(LINE))
                    .enumerate()
                {
                    scratch(isa, tile, w, col + i * LINE, x, y);
                }
                gather(sums, count, |i, row| emit(i, &row[..width], bias));
            }
            Pair::Floats(w, x) => {
                let first = col / LINE * x.width();
                let weights = &w[first..][..width.div_ceil(LINE) * x.width()];
                let sums = sums.as_chunks_mut().0;
                floats(self.schedule, isa, weights, x, sums);
                gather(sums, count, |i, row| emit(i, &row[..width], bias));
            }
            #[cfg(feature = "bench")]
            Pair::Blocks(IntegerPanels::Four(w), x) => {
                let sums = sums.as_chunks_mut::<GROUP>().0;
                for (p, panel) in sums
                    .chunks_exact_mut(count)
                    .take(width.div_ceil(GROUP))
                    .enumerate()
                {
                    four(isa, w, col + p * GROUP, x, panel);
                }
                gather(sums, count, |i, row| emit(i, &row[..width], bias));
            }
            Pair::Blocks(IntegerPanels::Packed(w), x) => {
                let blocks_per_row = x.per_row.count();
                let first = col / GROUP * blocks_per_row;
                let weights = &w[first..][..width.div_ceil(GROUP) * blocks_per_row];
                let sums = sums.as_chunks_mut().0;
                integers(self.schedule, isa, weights, x, sums);
                gather(sums, count, |i, row| emit(i, &row[..width], bias));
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
                micro::float_products(isa, k == 0, x, &w[k..][..depth], &mut y[i..][..n]);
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
    let panels = weights.len() / input.per_row.count();
    // On AVX2 share each activation broadcast across two groups. An odd
    // panel count occurs only in a partial strip. Keep the single-group
    // kernel there and on AVX, where each byte dot takes two halves.
    if matches!(isa, VectorIsa::Avx2(_)) && panels.is_multiple_of(2) {
        buffer::with_pairs(panels / 2 * schedule.encoder_blocks, |scratch| {
            integer_panels::<2, _>(
                schedule,
                weights,
                input,
                sums,
                scratch,
                |[a, b], dst| micro::unpack_pair(isa, a, b, dst),
                |start, x, groups, [a, b]| micro::paired(isa, start, x, groups, a, b),
            );
        });
    } else {
        buffer::with_groups(panels * schedule.encoder_blocks, |scratch| {
            integer_panels::<1, _>(
                schedule,
                weights,
                input,
                sums,
                scratch,
                |[w], dst| micro::unpack(isa, w, dst),
                |start, x, groups, [y]| micro::integer_products(isa, start, x, groups, y),
            );
        });
    }
}

/// A scratch element covers one K block in N adjacent panels. Keep sums
/// panel-major for the same gather regardless of the tile shape.
fn integer_panels<const N: usize, G>(
    schedule: &Schedule,
    weights: &[Packed],
    input: BlockRows<'_>,
    sums: &mut [[f32; GROUP]],
    scratch: &mut [G],
    unpack: impl Fn([&[Packed]; N], &mut [G]),
    multiply: impl Fn(bool, BlockRows<'_>, &[G], [&mut [[f32; GROUP]]; N]),
) {
    let blocks = input.per_row.count();
    let count = input.data.len() / blocks;
    let sets = weights.len() / (N * blocks);
    for k in (0..blocks).step_by(schedule.encoder_blocks) {
        let depth = schedule.encoder_blocks.min(blocks - k);
        let groups = &mut scratch[..sets * depth];
        for (w, dst) in weights
            .chunks_exact(N * blocks)
            .zip(groups.chunks_exact_mut(depth))
        {
            unpack(std::array::from_fn(|p| &w[p * blocks + k..][..depth]), dst);
        }
        for i in (0..count).step_by(schedule.encoder_rows) {
            let n = schedule.encoder_rows.min(count - i);
            let x = input.starting_at(i, Blocks(k));
            for (g, y) in groups
                .chunks_exact(depth)
                .zip(sums.chunks_exact_mut(N * count))
            {
                let mut panels = y.chunks_exact_mut(count);
                let rows = std::array::from_fn(|_| &mut panels.next().expect("N panels")[i..][..n]);
                multiply(k == 0, x, g, rows);
            }
        }
    }
}

// Keep the K slice in L1 until all positions in this band have used it.
#[cfg(feature = "bench")]
pub(super) fn scratch(
    isa: VectorIsa,
    tile: crate::bench::EncoderPanel,
    w: &[Packed],
    col: usize,
    input: Rows<'_>,
    out: &mut [[f32; LINE]],
) {
    const DEPTH: usize = 256 / BLOCK;
    let blocks = input.width() / BLOCK;
    let first = col / GROUP * blocks;
    let multiply = match tile {
        crate::bench::EncoderPanel::Scratch8 => micro::narrow,
        crate::bench::EncoderPanel::Scratch4x16 => micro::short,
        crate::bench::EncoderPanel::Scratch8x8 => micro::eight,
        _ => micro::float_products,
    };
    buffer::with_lines(DEPTH * BLOCK, |panel| {
        for k in (0..blocks).step_by(DEPTH) {
            let n = DEPTH.min(blocks - k);
            let lines = &mut panel[..n * BLOCK];
            for side in 0..2 {
                let at = first + side * blocks + k;
                if at < w.len() {
                    micro::expand(isa, &w[at..][..n], side, lines);
                } else {
                    for line in &mut *lines {
                        line.0[GROUP..].fill(0.0);
                    }
                }
            }
            multiply(isa, k == 0, input.columns(k * BLOCK, n * BLOCK), lines, out);
        }
    });
}
