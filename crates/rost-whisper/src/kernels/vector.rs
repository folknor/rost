//! The kernels in vector instructions, on one thread each.
//!
//! Every function is generic over the instructions, and [`entry`] compiles it once for each set. A
//! value is always calculated by the same operations in the same order, whichever other rows are in
//! the call and wherever the call starts or ends. So work can be cut up in any way without changing
//! a bit of the result.
//!
//! Matrices and caches keep [`LINE`] rows of weights, or positions, side by side. One input value is
//! multiplied with all of them at once, so there are no sums across a vector.

use super::buffer::{Half, LINE, Line};
use super::key_values::{Branches, KeyValues, Lines};
use super::matrix::{Group, Matrix, Packed};
use super::products::InputBlock;
use super::q5_0::BLOCK;
use super::simd::{Avx, Avx2, Simd};
use super::{Epilogue, Isa, LAYER_NORM_EPSILON, LayerNorm, Rows};

/// Defines a function that takes an [`Isa`] and calls `body` compiled for it.
///
/// All that `body` calls must be inlined into it. A function that is not, or a closure handed to one,
/// is compiled for the instructions of any CPU and calls every single operation. The result is right
/// but takes many times as long, and a build with `target-cpu=native` does not show it.
macro_rules! entry {
    ($(#[$doc:meta])* $name:ident => $body:ident($($arg:ident: $type:ty),*) $(-> $out:ty)?) => {
        $(#[$doc])*
        pub fn $name(isa: Isa, $($arg: $type),*) $(-> $out)? {
            #[target_feature(enable = "avx,ssse3,sse4.1")]
            fn avx(s: Avx, $($arg: $type),*) $(-> $out)? {
                $body(s, $($arg),*)
            }
            #[target_feature(enable = "avx2,fma")]
            fn avx2(s: Avx2, $($arg: $type),*) $(-> $out)? {
                $body(s, $($arg),*)
            }
            if let Some(s) = Avx2::new(isa) {
                // SAFETY: `s` proves that the CPU has AVX2 and FMA.
                unsafe { avx2(s, $($arg),*) }
            } else {
                let s = Avx::new(isa).expect("vector instructions");
                // SAFETY: `s` proves that the CPU has AVX, SSSE3 and SSE4.1.
                unsafe { avx(s, $($arg),*) }
            }
        }
    };
}

pub(super) mod flash;

entry! {
    /// Adds to `sums`, one for each input, the products of the input with the weights in `panel`, a
    /// line for each column.
    float_products => float_products_body(inputs: Rows<'_>, panel: &[Line], sums: &mut [[f32; LINE]])
}
entry! {
    /// Adds to `sums`, one for each input, the products of the input with the eight rows in
    /// `groups`. `inputs` has `stride` blocks for each input, and the groups belong to those from
    /// `skip` on.
    integer_products => integer_products_body(
        inputs: &[InputBlock], stride: usize, skip: usize, groups: &[Group], sums: &mut [[f32; 8]]
    )
}
entry! {
    /// Brings packed weights into the form that [`integer_products`] reads.
    unpack => unpack_body(packed: &[Packed], groups: &mut [Group])
}
entry! {
    /// Quantizes whole blocks as [`Matrix`] describes. Dense rows can be joined.
    quantize => quantize_body(row: &[f32], out: &mut [InputBlock])
}
entry! {
    /// Finish one whole hidden block in the form that the contraction reads.
    gelu_blocks => gelu_blocks_body(sums: &[f32], bias: Option<&[f32]>, out: &mut [InputBlock])
}
entry! {
    /// Adds the bias to `sums` and combines them with `out`.
    finish => finish_body(sums: &[f32], bias: Option<&[f32]>, epilogue: Epilogue, out: &mut [f32])
}
entry! {
    /// Attention of every query, `[queries][width]`, to the first `seen` positions in one head of
    /// `source`. Writes `[lines of a value][queries]` to the end of `scratch`, which has the size that
    /// [`attention_scratch`] gives.
    attention => attention_body(
        queries: Rows<'_>, source: &KeyValues, head: usize, seen: usize, scratch: &mut [[f32; LINE]]
    )
}
entry! {
    /// As for `attention`, with one suffix path per query after a common prefix.
    branches => branches_body(
        queries: Rows<'_>, branches: Branches<'_>, current: &KeyValues, head: usize, scratch: &mut [[f32; LINE]]
    )
}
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

/// A line of 16 values, as the kernels read it.
trait Unit: Copy {
    fn load<S: Simd>(&self, s: S) -> [S::F; 2];
}

impl Unit for Line {
    #[inline(always)]
    fn load<S: Simd>(&self, s: S) -> [S::F; 2] {
        s.load_line(self)
    }
}

impl Unit for Half {
    #[inline(always)]
    fn load<S: Simd>(&self, s: S) -> [S::F; 2] {
        s.load_half(self)
    }
}

/// Lines in memory: `segments` times `depth` of them, `step` from one to the next and `stride` from
/// one segment to the next.
#[derive(Clone, Copy)]
struct Panel<'a, U = Line> {
    data: &'a [U],
    depth: usize,
    step: usize,
    segments: usize,
    stride: usize,
}

impl<'a, U> Panel<'a, U> {
    fn dense(data: &'a [U]) -> Self {
        Self {
            data,
            depth: data.len(),
            step: 1,
            segments: 1,
            stride: 0,
        }
    }

    /// Whether it has `rows` lines, all of them inside `data`.
    fn fits(&self, rows: usize) -> bool {
        let last = |count: usize, step: usize| count.checked_sub(1)?.checked_mul(step);
        self.depth.checked_mul(self.segments) == Some(rows)
            && last(self.segments, self.stride)
                .zip(last(self.depth, self.step))
                .and_then(|(a, b)| a.checked_add(b))
                .is_some_and(|last| last < self.data.len())
    }
}

/// Adds to the sums of each input its values times the lines of `panel`.
#[inline(always)]
fn float_tiles<S: Simd, U: Unit>(
    s: S,
    inputs: Rows<'_>,
    panel: Panel<'_, U>,
    sums: &mut [[f32; LINE]],
) {
    assert_eq!(inputs.count(), sums.len());
    let mut first = 0;
    while first < sums.len() {
        let rest = &mut sums[first..];
        let count = rest.len().min(S::FLOAT_INPUTS);
        match count {
            1 => float_tile::<S, U, 1>(s, inputs, first, panel, rest),
            2 => float_tile::<S, U, 2>(s, inputs, first, panel, rest),
            3 => float_tile::<S, U, 3>(s, inputs, first, panel, rest),
            4 => float_tile::<S, U, 4>(s, inputs, first, panel, rest),
            5 => float_tile::<S, U, 5>(s, inputs, first, panel, rest),
            _ => float_tile::<S, U, 6>(s, inputs, first, panel, rest),
        }
        first += count.min(6);
    }
}

#[inline(always)]
fn float_tile<S: Simd, U: Unit, const T: usize>(
    s: S,
    inputs: Rows<'_>,
    first: usize,
    panel: Panel<'_, U>,
    sums: &mut [[f32; LINE]],
) {
    assert!(panel.fits(inputs.width()));
    let sums = sums.first_chunk_mut::<T>().expect("a sum for each input");
    let mut input = [std::ptr::null(); T];
    let mut low = [s.splat(0.0); T];
    let mut high = low;
    for t in 0..T {
        input[t] = inputs.row(first + t).as_ptr();
        let (halves, _) = sums[t].as_chunks();
        low[t] = s.load(&halves[0]);
        high[t] = s.load(&halves[1]);
    }
    let mut k = 0;
    for segment in 0..panel.segments {
        for row in 0..panel.depth {
            // SAFETY: `fits` says that this line is inside the data.
            let line = unsafe {
                panel
                    .data
                    .get_unchecked(segment * panel.stride + row * panel.step)
            };
            let [a, b] = line.load(s);
            for t in 0..T {
                // SAFETY: `k` counts the lines of the panel, as many as an input has values.
                let x = s.splat(unsafe { *input[t].add(k) });
                low[t] = s.mul_add(x, a, low[t]);
                high[t] = s.mul_add(x, b, high[t]);
            }
            k += 1;
        }
    }
    for t in 0..T {
        let (halves, _) = sums[t].as_chunks_mut();
        s.store(low[t], &mut halves[0]);
        s.store(high[t], &mut halves[1]);
    }
}

#[inline(always)]
fn float_products_body<S: Simd>(s: S, inputs: Rows<'_>, panel: &[Line], sums: &mut [[f32; LINE]]) {
    float_tiles(s, inputs, Panel::dense(panel), sums);
}

#[inline(always)]
fn integer_products_body<S: Simd>(
    s: S,
    inputs: &[InputBlock],
    stride: usize,
    skip: usize,
    groups: &[Group],
    sums: &mut [[f32; 8]],
) {
    let mut first = 0;
    while first < sums.len() {
        let rest = &mut sums[first..];
        let inputs = &inputs[first * stride + skip..];
        let count = rest.len().min(S::INTEGER_INPUTS);
        match count {
            1 => integer_tile::<S, 1>(s, inputs, stride, groups, rest),
            2 => integer_tile::<S, 2>(s, inputs, stride, groups, rest),
            3 => integer_tile::<S, 3>(s, inputs, stride, groups, rest),
            _ => integer_tile::<S, 4>(s, inputs, stride, groups, rest),
        }
        first += count.min(4);
    }
}

#[inline(always)]
fn integer_tile<S: Simd, const T: usize>(
    s: S,
    inputs: &[InputBlock],
    stride: usize,
    groups: &[Group],
    sums: &mut [[f32; 8]],
) {
    let sums = sums.first_chunk_mut::<T>().expect("a sum for each input");
    let mut input = [inputs; T];
    let mut totals = [s.splat(0.0); T];
    for t in 0..T {
        input[t] = &inputs[t * stride..][..groups.len()];
        totals[t] = s.load(&sums[t]);
    }
    for (b, group) in groups.iter().enumerate() {
        let mut wide = [s.integers(0); T];
        for half in 0..2 {
            // Each sum of a pair is at most 2 * 31 * 127, so four of them fit in 16 bits.
            let mut narrow = [s.integers(0); T];
            for quad in half * 4..half * 4 + 4 {
                let weights = s.bytes(&group.weights[quad]);
                for t in 0..T {
                    let x = s.repeat(input[t][b].values[quad]);
                    narrow[t] = s.add_16(narrow[t], s.dot_pairs(weights, x));
                }
            }
            for t in 0..T {
                wide[t] = s.add_32(wide[t], s.widen(narrow[t]));
            }
        }
        let scales = s.load(&group.scales);
        for t in 0..T {
            let x = &input[t][b];
            let exact = s.to_floats(s.sub_32(wide[t], s.integers(x.offset)));
            totals[t] = s.mul_add(exact, s.mul(scales, s.splat(x.scale)), totals[t]);
        }
    }
    for t in 0..T {
        s.store(totals[t], &mut sums[t]);
    }
}

#[inline(always)]
fn unpack_body<S: Simd>(s: S, packed: &[Packed], groups: &mut [Group]) {
    let (low_bits, fifth) = (s.integers(0x0f0f_0f0f), s.integers(0x1010_1010));
    for (packed, group) in packed.iter().zip(groups) {
        group.scales = packed.scales;
        // The fifth bits of `weights[4]` down to `weights[0]` come to bit 4 one after the other by
        // doubling, and from a copy moved down by 3 those of `weights[7]` to `weights[5]`.
        let high = s.bytes(&packed.high);
        let mut planes = [high; 8];
        planes[7] = s.shift_right_16::<3>(high);
        for i in [3, 2, 1, 0] {
            planes[i] = s.double_bytes(planes[i + 1]);
        }
        for i in [6, 5] {
            planes[i] = s.double_bytes(planes[i + 1]);
        }
        for (i, low) in packed.low.iter().enumerate() {
            let low = s.bytes(low);
            for (i, low) in [(2 * i, low), (2 * i + 1, s.shift_right_16::<4>(low))] {
                let x = s.or(s.and(low, low_bits), s.and(planes[i], fifth));
                s.store_bytes(x, &mut group.weights[i]);
            }
        }
    }
}

#[inline(always)]
fn quantize_body<S: Simd>(s: S, row: &[f32], out: &mut [InputBlock]) {
    let (blocks, rest) = row.as_chunks::<BLOCK>();
    assert!(rest.is_empty() && blocks.len() == out.len());
    for (block, out) in blocks.iter().zip(out) {
        let (parts, _) = block.as_chunks::<8>();
        let mut x = [s.splat(0.0); 4];
        let mut largest = s.splat(0.0);
        for i in 0..4 {
            x[i] = s.load(&parts[i]);
            largest = s.max(largest, size_of(s, x[i]));
        }
        let largest = highest(s, largest);
        if largest < Matrix::SMALLEST_ACTIVATION {
            *out = InputBlock::default();
            continue;
        }
        let inverse = s.splat(127.0 / largest);
        for x in &mut x {
            *x = s.mul(*x, inverse);
        }
        let bytes = s.to_bytes(x);
        let sum: i32 = bytes.iter().map(|&x| i32::from(x)).sum();
        out.scale = largest / 127.0;
        out.offset = 16 * sum;
        out.values.copy_from_slice(bytes.as_chunks().0);
    }
}

#[inline(always)]
fn gelu_blocks_body<S: Simd>(s: S, sums: &[f32], bias: Option<&[f32]>, out: &mut [InputBlock]) {
    let mut row = [0.0; BLOCK];
    finish_body(s, sums, bias, Epilogue::Gelu, &mut row);
    quantize_body(s, &row, out);
}

#[inline(always)]
fn finish_body<S: Simd>(
    s: S,
    sums: &[f32],
    bias: Option<&[f32]>,
    epilogue: Epilogue,
    out: &mut [f32],
) {
    assert!(sums.len() == out.len() && bias.is_none_or(|bias| bias.len() == out.len()));
    for at in (0..out.len()).step_by(8) {
        let end = out.len().min(at + 8);
        let mut x = load_part(s, &sums[at..end], 0.0);
        if let Some(bias) = bias {
            x = s.add(x, load_part(s, &bias[at..end], 0.0));
        }
        let out = &mut out[at..end];
        let x = match epilogue {
            Epilogue::Store => x,
            Epilogue::Gelu => gelu_of(s, x),
            Epilogue::Add => s.add(load_part(s, out, 0.0), x),
        };
        store_part(s, x, out);
    }
}

/// Up to eight values, and `rest` in the other places.
#[inline(always)]
fn load_part<S: Simd>(s: S, x: &[f32], rest: f32) -> S::F {
    if let Some(x) = x.first_chunk() {
        return s.load(x);
    }
    s.load(&padded(x, rest))
}

/// Up to eight values, as many as `out` has room for.
#[inline(always)]
fn store_part<S: Simd>(s: S, x: S::F, out: &mut [f32]) {
    if let Some(out) = out.first_chunk_mut() {
        s.store(x, out);
        return;
    }
    let mut all = [0.0; 8];
    s.store(x, &mut all);
    out.copy_from_slice(&all[..out.len()]);
}

#[inline(always)]
fn total<S: Simd>(s: S, x: S::F) -> f32 {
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
fn size_of<S: Simd>(s: S, x: S::F) -> S::F {
    s.max(x, s.sub(s.splat(0.0), x))
}

/// `e^x` for `x` up to 0. Below -87 it is 0, where `f32` soon runs out of exponents. What is not a
/// number stays so, which is how decoding finds out that a model is broken.
///
/// The polynomial and the two parts of ln 2 are those of `expf` in Cephes, see
/// `THIRD-PARTY-NOTICES.md`. Its terms are added in pairs, since a chain from one term to the next would
/// leave the CPU waiting.
#[inline(always)]
fn exp<S: Simd>(s: S, x: S::F) -> S::F {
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
fn gelu_of<S: Simd>(s: S, x: S::F) -> S::F {
    use super::scalar::{ERF, ERF_P};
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
fn scale_scores<S: Simd>(s: S, x: &mut [f32], scale: f32) -> f32 {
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
fn powers<S: Simd>(s: S, x: &mut [f32], max: f32, mut sum: S::F) -> S::F {
    let max = s.splat(max);
    for x in x.chunks_mut(8) {
        let power = exp(s, s.sub(load_part(s, x, f32::NEG_INFINITY), max));
        sum = s.add(sum, power);
        store_part(s, power, x);
    }
    sum
}

#[inline(always)]
fn softmax_body<S: Simd>(s: S, x: &mut [f32], scale: f32) {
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

/// Lines that [`attention`] needs for the scores of `count` queries, and after them for its result.
pub fn attention_scratch(source: &KeyValues, count: usize, seen: usize) -> (usize, usize) {
    let result = source.padded_width() / LINE;
    (count * seen.div_ceil(LINE), count * result)
}

#[inline(always)]
fn attention_body<S: Simd>(
    s: S,
    queries: Rows<'_>,
    source: &KeyValues,
    head: usize,
    seen: usize,
    scratch: &mut [[f32; LINE]],
) {
    // The format is settled here, so the loops below have no choice to make.
    match source.lines() {
        Lines::Floats(lines) => attention_in(s, queries, source, lines, head, seen, None, scratch),
        Lines::Halves(lines) => attention_in(s, queries, source, lines, head, seen, None, scratch),
    }
}

#[inline(always)]
fn branches_body<S: Simd>(
    s: S,
    queries: Rows<'_>,
    branches: Branches<'_>,
    current: &KeyValues,
    head: usize,
    scratch: &mut [[f32; LINE]],
) {
    let prefix = branches.prefix;
    let Lines::Floats(lines) = prefix.lines() else {
        unreachable!("text caches use f32")
    };
    attention_in(
        s,
        queries,
        prefix,
        lines,
        head,
        prefix.len(),
        Some((branches, current)),
        scratch,
    );
}

/// Score the packed positions together. Fill the remaining scores from each path
/// before softmax, then continue the weighted sum in position order. A separate
/// normalization for each piece would make rounding depend on the other beams.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn attention_in<S: Simd, U: Unit>(
    s: S,
    queries: Rows<'_>,
    source: &KeyValues,
    lines_of: &[U],
    head: usize,
    seen: usize,
    suffix: Option<(Branches<'_>, &KeyValues)>,
    scratch: &mut [[f32; LINE]],
) {
    let total = match suffix {
        Some((branches, _)) => branches.len(),
        None => seen,
    };
    let count = queries.count();
    assert!((1..=source.len()).contains(&seen));
    let (scores, sums) = scratch.split_at_mut(attention_scratch(source, count, total).0);
    // At most a few thousand, so the conversion is exact.
    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0 / (queries.width() as f32).sqrt();
    // The last panel can have positions that are not seen. They get scores, which nothing reads.
    let lines = total.div_ceil(LINE);
    let tile = &mut sums[..count];
    for line in 0..seen.div_ceil(LINE) {
        tile.fill([0.0; LINE]);
        let keys = &lines_of[source.line(head, line * LINE)..][..source.width()];
        float_tiles(s, queries, Panel::dense(keys), tile);
        for (scores, tile) in scores[line..].iter_mut().step_by(lines).zip(&*tile) {
            *scores = *tile;
        }
    }
    let scores = scores.as_flattened_mut();
    let stride = lines * LINE;
    let mut recent = seen;
    if let Some((branches, _)) = suffix {
        for block in 0..branches.panels.len() {
            let mut first = 0;
            while first < count {
                let (panel, end) = panel_group(branches, block, first, count);
                let Lines::Floats(data) = panel.lines() else {
                    unreachable!()
                };
                let keys = &data[panel.line(head, 0)..][..source.width()];
                let local = &mut tile[..end - first];
                local.fill([0.; LINE]);
                float_tiles(
                    s,
                    queries.slice(first, end - first),
                    Panel::dense(keys),
                    local,
                );
                for (i, t) in local.iter().enumerate() {
                    let at = (first + i) * stride + recent;
                    scores[at..][..LINE].copy_from_slice(t);
                }
                first = end;
            }
            recent += LINE;
        }
    }
    for (i, scores) in scores.chunks_exact_mut(stride).enumerate() {
        if let Some((branches, current)) = suffix {
            let query = queries.row(i);
            for (j, score) in scores[recent..total].iter_mut().enumerate() {
                let (key, _) = branches.row(current, head, i, recent - seen + j);
                let mut dot = 0.0;
                for (&q, &k) in query.iter().zip(key) {
                    dot = s.mul_add_scalar(q, k, dot);
                }
                *score = dot;
            }
        }
        softmax_body(s, &mut scores[..total], scale);
    }
    sums.fill([0.0; LINE]);
    sum_values(s, scores, stride, source, lines_of, head, seen, sums);
    if let Some((branches, current)) = suffix {
        sum_panels(
            s,
            branches,
            head,
            Rows::new(scores, count, total, stride),
            sums,
        );
        for (i, scores) in scores.chunks_exact(stride).enumerate() {
            for (j, &weight) in scores[recent..total].iter().enumerate() {
                let (_, value) = branches.row(current, head, i, recent - seen + j);
                for (sum, value) in sums[i..].iter_mut().step_by(count).zip(value.chunks(LINE)) {
                    let (chunks, tail) = value.as_chunks::<8>();
                    for (sum, chunk) in sum.as_chunks_mut().0.iter_mut().zip(chunks) {
                        s.store(s.mul_add(s.splat(weight), s.load(chunk), s.load(sum)), sum);
                    }
                    for (sum, &x) in sum[chunks.len() * 8..].iter_mut().zip(tail) {
                        *sum = s.mul_add_scalar(weight, x, *sum);
                    }
                }
            }
        }
    }
}

/// Continue the sums in order, one packed block per ancestry group.
#[inline(always)]
fn sum_panels<S: Simd>(
    s: S,
    branches: Branches<'_>,
    head: usize,
    scores: Rows<'_>,
    sums: &mut [[f32; LINE]],
) {
    let count = scores.count();
    for block in 0..branches.panels.len() {
        let mut first = 0;
        while first < count {
            let (panel, end) = panel_group(branches, block, first, count);
            let Lines::Floats(data) = panel.lines() else {
                unreachable!()
            };
            let weights = scores
                .slice(first, end - first)
                .columns(branches.prefix.len() + block * LINE, LINE);
            let step = panel.padded_width() / LINE;
            for (strip, out) in sums.chunks_exact_mut(count).enumerate() {
                let values = Panel {
                    data: &data[panel.line(head, 0) + panel.width() + strip..],
                    depth: LINE,
                    step,
                    segments: 1,
                    stride: 0,
                };
                float_tiles(s, weights, values, &mut out[first..end]);
            }
            first = end;
        }
    }
}

/// Adjacent paths through this panel can use one product tile.
#[inline(always)]
fn panel_group(
    branches: Branches<'_>,
    block: usize,
    first: usize,
    count: usize,
) -> (&KeyValues, usize) {
    let panel = branches.panel(first, block);
    let mut end = first + 1;
    while end < count && std::ptr::eq(branches.panel(end, block), panel) {
        end += 1;
    }
    (panel, end)
}

/// The sums of the values of `seen` positions, weighted with `scores`, which has `stride` of them for
/// each query. Accumulates into `[lines of a value][queries]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sum_values<S: Simd, U: Unit>(
    s: S,
    scores: &[f32],
    stride: usize,
    source: &KeyValues,
    lines_of: &[U],
    head: usize,
    seen: usize,
    sums: &mut [[f32; LINE]],
) {
    /// Positions whose values stay in the first-level cache while all queries go over them. Chunks of
    /// the cache can be whole pages apart, so each takes the same places in a cache with 8 ways.
    const TOGETHER: usize = 4 * LINE;

    let count = scores.len() / stride;
    let step = source.padded_width() / LINE;
    for first in (0..seen).step_by(TOGETHER) {
        let some = (seen - first).min(TOGETHER);
        let whole = some / LINE;
        // Whole chunks of the cache, then what is seen of the last one.
        let parts = [(0, LINE, whole), (whole * LINE, some % LINE, 1)];
        for (skip, depth, segments) in parts {
            if depth * segments == 0 {
                continue;
            }
            let at = first + skip;
            let scores = Rows::new(&scores[at..], count, depth * segments, stride);
            for (strip, sums) in sums.chunks_exact_mut(count).enumerate() {
                let panel = Panel {
                    data: &lines_of[source.line(head, at) + source.width() + strip..],
                    depth,
                    step,
                    segments,
                    stride: source.chunk_lines(),
                };
                float_tiles(s, scores, panel, sums);
            }
        }
    }
}
