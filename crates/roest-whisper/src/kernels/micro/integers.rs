use super::*;
use crate::kernels::matrix::GroupPair;
use crate::kernels::q5_0::{QUAD, activation_scales};

use super::math::size_of;
entry! {
    /// Accumulate from zero for the first slice, from the previous sums for later slices of
    /// `groups`. The input view starts at the first block of these groups.
    integer_products => integer_products_body(
        start: bool,
        inputs: BlockRows<'_>, groups: &[Group], sums: &mut [[f32; GROUP]]
    )
}
/// The most rows that [`packed_products`] takes.
pub(in crate::kernels) const PACKED_INPUTS: usize = 5;

entry! {
    /// Replaces `sums` by the products of a few decoder rows with a whole panel, without writing
    /// unpacked weights.
    packed_products => packed_products_body(
        inputs: &[InputBlock], panel: &[Packed], sums: &mut [[f32; GROUP]]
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
#[inline(always)]
fn integer_products_body<S: Simd>(
    s: S,
    start: bool,
    inputs: BlockRows<'_>,
    groups: &[Group],
    sums: &mut [[f32; GROUP]],
) {
    in_tiles!(sums, S::INTEGER_INPUTS, [1 2 3 4], |T, first, rest| {
        integer_tile::<S, T>(s, inputs, first, groups, rest, start);
    });
}

#[inline(always)]
fn integer_tile<S: Simd, const T: usize>(
    s: S,
    inputs: BlockRows<'_>,
    first: usize,
    groups: &[Group],
    sums: &mut [[f32; GROUP]],
    start: bool,
) {
    let sums = sums.first_chunk_mut::<T>().expect("a sum for each input");
    let mut input = [inputs.row_start(first); T];
    let mut totals = [s.splat(0.0); T];
    for t in 0..T {
        input[t] = &inputs.row_start(first + t)[..groups.len()];
        if !start {
            totals[t] = s.load(&sums[t]);
        }
    }
    for (b, group) in groups.iter().enumerate() {
        let mut narrow = [s.integers(0); T];
        for t in 0..T {
            narrow[t] = s.integers(input[t][b].correction);
        }
        for quad in 0..BLOCK / QUAD {
            let weights = s.bytes(&group.weights[quad]);
            for t in 0..T {
                let x = s.repeat(input[t][b].values[quad]);
                narrow[t] = s.add_16(narrow[t], s.dot_pairs(weights, x));
            }
        }
        let scales = s.load(&group.scales);
        for t in 0..T {
            let x = &input[t][b];
            let exact = s.to_floats(s.widen(narrow[t]));
            totals[t] = s.mul_add(exact, s.mul(scales, s.splat(x.scale)), totals[t]);
        }
    }
    for t in 0..T {
        s.store(totals[t], &mut sums[t]);
    }
}

#[inline(always)]
fn packed_products_body<S: Simd>(
    s: S,
    inputs: &[InputBlock],
    panel: &[Packed],
    sums: &mut [[f32; GROUP]],
) {
    sized!(sums.len(), PACKED_INPUTS, [1 2 3 4 5], |T| {
        packed_tile::<S, T>(s, inputs, panel, sums);
    });
}

#[inline(always)]
fn packed_tile<S: Simd, const T: usize>(
    s: S,
    inputs: &[InputBlock],
    panel: &[Packed],
    sums: &mut [[f32; GROUP]],
) {
    let mut rows = [inputs; T];
    for t in 0..T {
        rows[t] = &inputs[t * panel.len()..][..panel.len()];
    }
    let mut totals = [s.splat(0.0); T];
    for (b, packed) in panel.iter().enumerate() {
        let mut narrow = [s.integers(0); T];
        for t in 0..T {
            narrow[t] = s.integers(rows[t][b].correction);
        }
        quads(
            s,
            packed,
            #[inline(always)]
            |quad, weights| {
                for t in 0..T {
                    let x = s.repeat(rows[t][b].values[quad]);
                    narrow[t] = s.add_16(narrow[t], s.dot_pairs(weights, x));
                }
            },
        );
        let scales = s.load_f16_scales(&packed.scales);
        for t in 0..T {
            let exact = s.to_floats(s.widen(narrow[t]));
            let scale = s.mul(scales, s.splat(rows[t][b].scale));
            totals[t] = s.mul_add(exact, scale, totals[t]);
        }
    }
    for t in 0..T {
        s.store(totals[t], &mut sums[t]);
    }
}

#[inline(always)]
fn unpack_body<S: Simd>(s: S, packed: &[Packed], groups: &mut [Group]) {
    for (packed, group) in packed.iter().zip(groups) {
        s.store(s.load_f16_scales(&packed.scales), &mut group.scales);
        quads(
            s,
            packed,
            #[inline(always)]
            |i, weights| {
                s.store_bytes(weights, &mut group.weights[i]);
            },
        );
    }
}

/// Take the quads backwards so only one plane of fifth bits has to be live.
/// Integer sums are exact in either order. Floating point still follows K.
#[inline(always)]
fn quads<S: Simd>(s: S, packed: &Packed, mut take: impl FnMut(usize, S::I)) {
    let low_bits = s.integers(0x0f0f_0f0f);
    let fifth = s.integers(0x1010_1010);
    let high = s.bytes(&packed.high);
    // Spell out the four pairs. With five inputs a loop here can
    // leave the two AVX halves being split and joined every iteration.
    macro_rules! pair {
        ($i:literal, $odd:expr, $even:expr) => {{
            let low = s.bytes(&packed.low[$i]);
            let odd = s.and(s.shift_right_16::<4>(low), low_bits);
            take(2 * $i + 1, s.or(odd, s.and($odd, fifth)));
            take(2 * $i, s.or(s.and(low, low_bits), s.and($even, fifth)));
        }};
    }
    let p7 = s.shift_right_16::<3>(high);
    let p6 = s.double_bytes(p7);
    pair!(3, p7, p6);
    pair!(2, s.double_bytes(p6), high);
    let p3 = s.double_bytes(high);
    let p2 = s.double_bytes(p3);
    pair!(1, p3, p2);
    let p1 = s.double_bytes(p2);
    pair!(0, p1, s.double_bytes(p1));
}

#[inline(always)]
pub(super) fn quantize_body<S: Simd>(s: S, row: &[f32], out: &mut [InputBlock]) {
    const { assert!(BLOCK == 4 * LANES) };
    let (blocks, rest) = row.as_chunks::<BLOCK>();
    assert!(rest.is_empty() && blocks.len() == out.len());
    for (block, out) in blocks.iter().zip(out) {
        if !Matrix::finite_block(block) {
            *out = InputBlock {
                scale: f32::NAN,
                ..InputBlock::default()
            };
            continue;
        }
        let (parts, _) = block.as_chunks::<LANES>();
        let mut x = [s.splat(0.0); 4];
        let mut largest = s.splat(0.0);
        for i in 0..4 {
            x[i] = s.load(&parts[i]);
            largest = s.max(largest, size_of(s, x[i]));
        }
        let largest = s.largest(largest);
        let Some((scale, inverse)) = activation_scales(largest) else {
            *out = InputBlock::default();
            continue;
        };
        let inverse = s.splat(inverse);
        for x in &mut x {
            *x = s.mul(*x, inverse);
        }
        let (bytes, correction) = s.to_bytes(x);
        out.scale = scale;
        out.values.copy_from_slice(bytes.as_chunks().0);
        // q5_0 checks the bounds of both narrow sums, including this correction.
        out.correction = correction;
    }
}

entry! {
    /// Interleave adjacent output groups directly in the order that paired reads them.
    unpack_pair => unpack_pair_body(left: &[Packed], right: &[Packed], dst: &mut [GroupPair])
}

#[inline(always)]
fn unpack_pair_body<S: Simd>(s: S, left: &[Packed], right: &[Packed], dst: &mut [GroupPair]) {
    for ((a, b), out) in left.iter().zip(right).zip(dst) {
        for (side, p) in [a, b].into_iter().enumerate() {
            s.store(s.load_f16_scales(&p.scales), &mut out.scales[side]);
            quads(
                s,
                p,
                #[inline(always)]
                |q, x| {
                    s.store_bytes(x, &mut out.weights[q][side]);
                },
            );
        }
    }
}

entry! {
    /// Two positions by two groups. Broadcast each input quad once for both groups.
    paired => paired_body(start: bool, inputs: BlockRows<'_>, groups: &[GroupPair], a: &mut [[f32; GROUP]], b: &mut [[f32; GROUP]])
}

#[inline(always)]
fn paired_body<S: Simd>(
    s: S,
    start: bool,
    inputs: BlockRows<'_>,
    groups: &[GroupPair],
    a: &mut [[f32; GROUP]],
    b: &mut [[f32; GROUP]],
) {
    // With all eight quads visible LLVM spills the operands of the dots
    // to the stack. Hide the loop count once per panel, leaving two quads
    // together. See reference/performance.md for the cost on Zen 3.
    const PAIRS: usize = BLOCK / QUAD / 2;
    let pairs = std::hint::black_box(PAIRS);
    assert!(pairs <= PAIRS);
    assert_eq!(a.len(), b.len());
    in_tiles!(a, 2, [1 2], |T, first, rest| {
        let left = rest.first_chunk_mut::<T>().expect("a sum for each input");
        let right = b[first..].first_chunk_mut::<T>().expect("a sum for each input");
        let mut input = [inputs.row_start(first); T];
        let mut low = [s.splat(0.0); T];
        let mut high = low;
        for t in 0..T {
            input[t] = &inputs.row_start(first + t)[..groups.len()];
            if !start {
                low[t] = s.load(&left[t]);
                high[t] = s.load(&right[t]);
            }
        }
        for (k, group) in groups.iter().enumerate() {
            let mut lo = [s.integers(0); T];
            for t in 0..T {
                lo[t] = s.integers(input[t][k].correction);
            }
            let mut hi = lo;
            for j in 0..pairs {
                for q in [2 * j, 2 * j + 1] {
                    let w = s.bytes(&group.weights[q][0]);
                    let h = s.bytes(&group.weights[q][1]);
                    for t in 0..T {
                        let x = s.repeat(input[t][k].values[q]);
                        lo[t] = s.add_16(lo[t], s.dot_pairs(w, x));
                        hi[t] = s.add_16(hi[t], s.dot_pairs(h, x));
                    }
                }
            }
            for t in 0..T {
                let scale = s.splat(input[t][k].scale);
                let l = s.mul(s.load(&group.scales[0]), scale);
                let r = s.mul(s.load(&group.scales[1]), scale);
                low[t] = s.mul_add(s.to_floats(s.widen(lo[t])), l, low[t]);
                high[t] = s.mul_add(s.to_floats(s.widen(hi[t])), r, high[t]);
            }
        }
        for t in 0..T {
            s.store(low[t], &mut left[t]);
            s.store(high[t], &mut right[t]);
        }
    });
}

#[cfg(feature = "bench")]
entry! { expand => expand_body(groups:&[Packed],side:usize,lines:&mut [Line]) }

// Select one byte of each quad with a one-hot dot. Both halves of
// each pair are nonnegative and the unselected pair contributes zero.
#[cfg(feature = "bench")]
#[inline(always)]
fn expand_body<S: Simd>(s: S, groups: &[Packed], side: usize, lines: &mut [Line]) {
    for (group, lines) in groups.iter().zip(lines.as_chunks_mut::<BLOCK>().0) {
        let scales = s.load_f16_scales(&group.scales);
        quads(
            s,
            group,
            #[inline(always)]
            |q, w| {
                for i in 0..QUAD {
                    let mut mask = [0; QUAD];
                    mask[i] = 1;
                    let offset = s.to_floats(s.widen(s.dot_pairs(w, s.repeat(mask))));
                    let signed = s.sub(offset, s.splat(16.0));
                    s.store(
                        s.mul(signed, scales),
                        &mut lines[q * QUAD + i].0.as_chunks_mut::<LANES>().0[side],
                    );
                }
            },
        );
    }
}
