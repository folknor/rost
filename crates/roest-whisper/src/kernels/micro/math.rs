use super::*;

entry! {
    layer_norm => layer_norm_body(norm: &LayerNorm, x: &[f32], out: &mut [f32])
}
entry! {
    gelu => gelu_body(x: &mut [f32])
}
entry! {
    /// Multiplies the scores by `scale` and turns them into probabilities.
    softmax => softmax_body(x: &mut [f32], scale: f32)
}
entry! {
    log_sum_exp => log_sum_exp_body(x: &[f32]) -> f32
}

entry! {
    /// Word probabilities relative to the maximum of the entire row.
    relative => relative_body(x: &mut [f32], max: f32)
}
entry! {
    /// Continue the same eight sums across a vocabulary tile boundary.
    accumulate => accumulate_body(x: &[f32], lanes: &mut [f32; 8])
}

#[inline(always)]
fn relative_body<S: Simd>(s: S, x: &mut [f32], max: f32) {
    for block in x.chunks_mut(8) {
        let shifted = s.sub(load_part(s, block, f32::NEG_INFINITY), s.splat(max));
        store_part(s, exp(s, shifted), block);
    }
}

#[inline(always)]
fn accumulate_body<S: Simd>(s: S, x: &[f32], lanes: &mut [f32; 8]) {
    let mut sum = s.load(lanes);
    for block in x.chunks(8) {
        sum = s.add(sum, load_part(s, block, 0.0));
    }
    s.store(sum, lanes);
}

/// Up to eight values, and `rest` in the other places.
#[inline(always)]
pub(super) fn load_part<S: Simd>(s: S, x: &[f32], rest: f32) -> S::F {
    if let Some(x) = x.first_chunk() {
        return s.load(x);
    }
    s.load(&padded(x, rest))
}

/// Up to eight values, as many as `out` has room for.
#[inline(always)]
pub(in crate::kernels) fn store_part<S: Simd>(s: S, x: S::F, out: &mut [f32]) {
    if let Some(out) = out.first_chunk_mut() {
        s.store(x, out);
        return;
    }
    let mut all = [0.0; 8];
    s.store(x, &mut all);
    out.copy_from_slice(&all[..out.len()]);
}

#[inline(always)]
pub(in crate::kernels) fn total<S: Simd>(s: S, x: S::F) -> f32 {
    let mut all = [0.0; 8];
    s.store(x, &mut all);
    all.iter().sum()
}

#[inline(always)]
fn highest<S: Simd>(s: S, x: S::F) -> f32 {
    let mut all = [0.0; 8];
    s.store(x, &mut all);
    all.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

#[inline(always)]
pub(super) fn size_of<S: Simd>(s: S, x: S::F) -> S::F {
    s.max(x, s.sub(s.splat(0.0), x))
}

/// `e^x` for `x` up to 0. Below -87 it is 0, where `f32` soon runs out of exponents. What is not a
/// number stays so, which is how decoding finds out that a model is broken.
///
/// The polynomial and the two parts of ln 2 are those of `expf` in Cephes, see
/// `THIRD-PARTY-NOTICES.md`. Its terms are added in pairs, since a chain from one term to the next would
/// leave the CPU waiting.
#[inline(always)]
pub(in crate::kernels) fn exp<S: Simd>(s: S, x: S::F) -> S::F {
    let n = s.round(s.mul(x, s.splat(std::f32::consts::LOG2_E)));
    let r = s.mul_add(n, s.splat(-0.693_359_4), x);
    let r = s.mul_add(n, s.splat(2.121_944_4e-4), r);
    let square = s.mul(r, r);
    let pair = |a, b| s.mul_add(r, s.splat(a), s.splat(b));
    let sum = s.mul_add(
        square,
        pair(1.987_569_1e-4, 1.398_199_9e-3),
        pair(8.333_452e-3, 4.166_579_6e-2),
    );
    let sum = s.mul_add(square, sum, pair(1.666_666_5e-1, 0.5));
    let sum = s.add(s.mul_add(square, sum, r), s.splat(1.0));
    s.zero_where_less(x, s.splat(-87.0), s.mul(sum, s.power_of_two(n)))
}

/// The same formula as the scalar one.
#[inline(always)]
pub(super) fn gelu_of<S: Simd>(s: S, x: S::F) -> S::F {
    use crate::kernels::scalar::{ERF, ERF_P};
    let zero = s.splat(0.0);
    let one = s.splat(1.0);
    let size = size_of(s, x);
    let z = s.mul(size, s.splat(std::f32::consts::FRAC_1_SQRT_2));
    let t = s.div(one, s.mul_add(s.splat(ERF_P), z, one));
    let [a, b, c, d, e] = ERF.map(|a| s.splat(a));
    let sum = s.mul_add(s.mul(t, t), s.mul_add(a, t, b), s.mul_add(c, t, d));
    let sum = s.mul_add(sum, t, e);
    let bell = exp(s, s.sub(zero, s.mul(z, z)));
    let tail = s.mul(s.splat(0.5), s.mul(s.mul(sum, t), bell));
    // `x * tail` below zero and `x - x * tail` above, in one expression.
    s.sub(s.max(x, zero), s.mul(size, tail))
}

#[inline(always)]
fn gelu_body<S: Simd>(s: S, x: &mut [f32]) {
    for x in x.chunks_mut(8) {
        let y = gelu_of(s, load_part(s, x, 0.0));
        store_part(s, y, x);
    }
}

#[inline(always)]
pub(in crate::kernels) fn scale_scores<S: Simd>(s: S, x: &mut [f32], scale: f32) -> f32 {
    let scale = s.splat(scale);
    let mut max = s.splat(f32::NEG_INFINITY);
    for x in x.chunks_mut(8) {
        let scaled = s.mul(load_part(s, x, f32::NEG_INFINITY), scale);
        max = s.max(max, scaled);
        store_part(s, scaled, x);
    }
    highest(s, max)
}

#[inline(always)]
pub(in crate::kernels) fn powers<S: Simd>(s: S, x: &mut [f32], max: f32, mut sum: S::F) -> S::F {
    let max = s.splat(max);
    for x in x.chunks_mut(8) {
        let power = exp(s, s.sub(load_part(s, x, f32::NEG_INFINITY), max));
        sum = s.add(sum, power);
        store_part(s, power, x);
    }
    sum
}

#[inline(always)]
pub(in crate::kernels) fn softmax_body<S: Simd>(s: S, x: &mut [f32], scale: f32) {
    let max = scale_scores(s, x, scale);
    let sum = powers(s, x, max, s.splat(0.0));
    let inverse = s.splat(1.0 / total(s, sum));
    for x in x.chunks_mut(8) {
        let y = s.mul(load_part(s, x, 0.0), inverse);
        store_part(s, y, x);
    }
}

#[inline(always)]
fn log_sum_exp_body<S: Simd>(s: S, x: &[f32]) -> f32 {
    let mut max = s.splat(f32::NEG_INFINITY);
    for x in x.chunks(8) {
        max = s.max(max, load_part(s, x, f32::NEG_INFINITY));
    }
    let max = highest(s, max);
    if max == f32::NEG_INFINITY {
        return max;
    }
    let mut sum = s.splat(0.0);
    for x in x.chunks(8) {
        let x = load_part(s, x, f32::NEG_INFINITY);
        sum = s.add(sum, exp(s, s.sub(x, s.splat(max))));
    }
    total(s, sum).ln() + max
}

/// The sums are kept in four vectors each. One would leave the CPU waiting for every addition.
///
/// Plain loops with `f32::algebraic_add` do this too, but Rust does not promise that such a sum gives
/// the same bits each time, and results must not depend on the threads. In the kernels with an
/// exponential they are slower than vectors.
#[inline(always)]
fn layer_norm_body<S: Simd>(s: S, norm: &LayerNorm, x: &[f32], out: &mut [f32]) {
    let len = x.len();
    assert!(out.len() == len && norm.gain.len() == len && norm.bias.len() == len);
    // At most a few thousand, so the conversion is exact.
    #[allow(clippy::cast_precision_loss)]
    let count = len as f32;
    let (blocks, end) = x.as_chunks::<32>();

    let mut sums = [s.splat(0.0); 4];
    for x in blocks.iter().chain([&padded(end, 0.0)]) {
        for (sum, x) in sums.iter_mut().zip(x.as_chunks().0) {
            *sum = s.add(*sum, s.load(x));
        }
    }
    let mean = total_of_four(s, sums) / count;
    let means = s.splat(mean);
    let mut sums = [s.splat(0.0); 4];
    for x in blocks.iter().chain([&padded(end, mean)]) {
        for (sum, x) in sums.iter_mut().zip(x.as_chunks().0) {
            let x = s.sub(s.load(x), means);
            *sum = s.mul_add(x, x, *sum);
        }
    }
    let scale = s.splat(1.0 / (total_of_four(s, sums) / count + LAYER_NORM_EPSILON).sqrt());

    let finish = |x: &[f32; 8], gain: &[f32; 8], bias: &[f32; 8], out: &mut [f32; 8]| {
        let x = s.mul(s.sub(s.load(x), means), scale);
        s.store(s.mul_add(x, s.load(gain), s.load(bias)), out);
    };
    let (gains, gain) = norm.gain.as_chunks();
    let (biases, bias) = norm.bias.as_chunks();
    let (outs, out) = out.as_chunks_mut();
    let (xs, x) = x.as_chunks();
    for ((out, x), (gain, bias)) in outs.iter_mut().zip(xs).zip(gains.iter().zip(biases)) {
        finish(x, gain, bias, out);
    }
    let mut last = [0.0; 8];
    finish(
        &padded(x, 0.0),
        &padded(gain, 0.0),
        &padded(bias, 0.0),
        &mut last,
    );
    out.copy_from_slice(&last[..out.len()]);
}

/// `x`, filled up with `rest`.
#[inline(always)]
fn padded<const N: usize>(x: &[f32], rest: f32) -> [f32; N] {
    let mut all = [rest; N];
    all[..x.len()].copy_from_slice(x);
    all
}

#[inline(always)]
fn total_of_four<S: Simd>(s: S, [a, b, c, d]: [S::F; 4]) -> f32 {
    total(s, s.add(s.add(a, b), s.add(c, d)))
}
