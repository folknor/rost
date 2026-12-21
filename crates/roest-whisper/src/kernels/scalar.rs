//! The kernels in plain Rust. They favour being obviously right over being fast.

use super::key_values::Run;
use super::matrix::{Block, Matrix, Plain, ScalarProduct};
use super::q5_0::BLOCK;
use super::{Epilogue, LAYER_NORM_EPSILON, LayerNorm, Rows};
use crate::pool::Pool;

/// Output values per task.
const TASK: usize = 256;

impl ScalarProduct<'_> {
    pub(super) fn linear(self, input: Rows<'_>, out: &mut [f32], epilogue: Epilogue) {
        let Self {
            pool,
            layer,
            weights,
        } = self;
        let rows = layer.weight.rows();
        assert_eq!(Some(out.len()), input.count().checked_mul(rows));
        let bias = layer.bias.as_deref();
        let each = |product: &(dyn Fn(usize, usize) -> f32 + Sync), out: &mut [f32]| {
            pool.for_each_chunk(out, TASK, &|task, out| {
                for (at, out) in (task * TASK..).zip(out) {
                    let row = at % rows;
                    let value = product(row, at / rows) + bias.map_or(0.0, |bias| bias[row]);
                    match epilogue {
                        Epilogue::Store => *out = value,
                        Epilogue::Gelu => *out = gelu(value),
                        Epilogue::Add => *out += value,
                    }
                }
            });
        };
        let cols = layer.weight.cols();
        match weights {
            Plain::F32(weights) => each(
                &|row, i| dot(&weights[row * cols..][..cols], input.row(i)),
                out,
            ),
            Plain::Q5_0(blocks) => {
                let per_row = cols / BLOCK;
                let input: Vec<Block> = (0..input.count())
                    .flat_map(|i| quantize(input.row(i)))
                    .collect();
                each(
                    &|row, i| {
                        let weights = &blocks[row * per_row..][..per_row];
                        let input = &input[i * per_row..][..per_row];
                        weights
                            .iter()
                            .zip(input)
                            .map(|(w, x)| dot_block(w, x))
                            .sum()
                    },
                    out,
                );
            }
        }
    }
}

/// The activations as [`Matrix`] describes them.
pub(super) fn quantize(row: &[f32]) -> impl Iterator<Item = Block> + '_ {
    let (blocks, _) = row.as_chunks::<BLOCK>();
    blocks.iter().map(|block| {
        let largest = block.iter().fold(0.0f32, |max, x| max.max(x.abs()));
        if largest < Matrix::SMALLEST_ACTIVATION {
            return Block {
                scale: 0.0,
                weights: [0; BLOCK],
            };
        }
        let inverse = 127.0 / largest;
        // At most 127 in size, so the cast keeps every value.
        #[allow(clippy::cast_possible_truncation)]
        let weights = block.map(|x| (x * inverse).round_ties_even() as i8);
        Block {
            scale: largest / 127.0,
            weights,
        }
    })
}

fn dot_block(a: &Block, b: &Block) -> f32 {
    // At most 32 * 16 * 127, which fits in 17 bits, so the conversion is exact.
    #[allow(clippy::cast_precision_loss)]
    let sum = a
        .weights
        .iter()
        .zip(&b.weights)
        .map(|(&a, &b)| i32::from(a) * i32::from(b))
        .sum::<i32>() as f32;
    a.scale * b.scale * sum
}

/// Sums in eight lanes, which the compiler can turn into vector instructions any CPU has.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a, a_rest) = a.as_chunks::<8>();
    let (b, b_rest) = b.as_chunks::<8>();
    let mut lanes = [0.0f32; 8];
    for (a, b) in a.iter().zip(b) {
        for (lane, (a, b)) in lanes.iter_mut().zip(a.iter().zip(b)) {
            *lane += a * b;
        }
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    lanes.iter().sum::<f32>() + rest
}

pub(super) fn attention(pool: &Pool, queries: Rows<'_>, runs: &[Run<'_>], out: &mut [f32]) {
    let rows: Vec<_> = runs
        .iter()
        .flat_map(|run| (0..run.queries).map(move |i| (run, i, run.seen(i))))
        .collect();
    pool.for_each_chunk(out, queries.width(), &|i, out| {
        let (run, index, seen) = rows[i];
        let heads = run.prefix().heads();
        let width = queries.width() / heads;
        // At most a few thousand, so the conversion is exact.
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / (width as f32).sqrt();
        let query = queries.row(i);
        for (head, out) in out.chunks_exact_mut(width).enumerate() {
            let query = &query[head * width..][..width];
            let mut scores: Vec<f32> = (0..seen)
                .map(|at| dot(query, run.row(head, index, at).0) * scale)
                .collect();
            softmax(&mut scores);
            out.fill(0.0);
            for (at, score) in scores.iter().enumerate() {
                for (out, value) in out.iter_mut().zip(run.row(head, index, at).1) {
                    *out += score * value;
                }
            }
        }
    });
}

pub(super) fn layer_norm(norm: &LayerNorm, x: &[f32], out: &mut [f32]) {
    // At most a few thousand, so the conversion is exact.
    #[allow(clippy::cast_precision_loss)]
    let count = x.len() as f32;
    let mean = x.iter().sum::<f32>() / count;
    let variance = x.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / count;
    let scale = 1.0 / (variance + LAYER_NORM_EPSILON).sqrt();
    let weights = norm.gain.iter().zip(&norm.bias);
    for ((out, x), (gain, bias)) in out.iter_mut().zip(x).zip(weights) {
        *out = (x - mean) * scale * gain + bias;
    }
}

pub(super) fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for x in &mut *x {
        *x = (*x - max).exp();
        sum += *x;
    }
    for x in x {
        *x /= sum;
    }
}

pub(super) fn log_sum_exp(x: &[f32]) -> f32 {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return max;
    }
    x.iter().map(|x| (x - max).exp()).sum::<f32>().ln() + max
}

/// The error function from formula 7.1.26 of Abramowitz and Stegun, which is off by at most 1.5e-7. It
/// has only one exponential and a polynomial, so the vector kernels use it as well.
pub(super) const ERF: [f32; 5] = [
    1.061_405_4,
    -1.453_152,
    1.421_413_8,
    -0.284_496_74,
    0.254_829_6,
];
pub(super) const ERF_P: f32 = 0.327_591_1;

pub(super) fn gelu(x: f32) -> f32 {
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + ERF_P * z);
    let polynomial = ERF.iter().fold(0.0, |sum, a| sum * t + a) * t;
    // Half of 1 - erf(z): the weight of the tail on the far side of zero.
    let tail = 0.5 * polynomial * (-z * z).exp();
    if x < 0.0 { x * tail } else { x - x * tail }
}
