use super::*;

use super::math::size_of;
entry! {
    /// Adds to `sums`, one for each input, the products of the input with the eight rows in
    /// `groups`. The input view starts at the first block of these groups.
    integer_products => integer_products_body(
        inputs: BlockRows<'_>, groups: &[Group], sums: &mut [[f32; 8]]
    )
}
entry! {
    /// A whole panel for up to five decoder rows, without writing unpacked weights.
    packed_products => packed_products_body(
        inputs: &[InputBlock], panel: &[Packed], sums: &mut [[f32; 8]]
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
    inputs: BlockRows<'_>,
    groups: &[Group],
    sums: &mut [[f32; 8]],
) {
    let mut first = 0;
    while first < sums.len() {
        let rest = &mut sums[first..];

        let count = rest.len().min(S::INTEGER_INPUTS);
        match count {
            1 => integer_tile::<S, 1>(s, inputs, first, groups, rest),
            2 => integer_tile::<S, 2>(s, inputs, first, groups, rest),
            3 => integer_tile::<S, 3>(s, inputs, first, groups, rest),
            _ => integer_tile::<S, 4>(s, inputs, first, groups, rest),
        }
        first += count.min(4);
    }
}

#[inline(always)]
fn integer_tile<S: Simd, const T: usize>(
    s: S,
    inputs: BlockRows<'_>,
    first: usize,
    groups: &[Group],
    sums: &mut [[f32; 8]],
) {
    let sums = sums.first_chunk_mut::<T>().expect("a sum for each input");
    let mut input = [inputs.row_start(first); T];
    let mut totals = [s.splat(0.0); T];
    for t in 0..T {
        input[t] = &inputs.row_start(first + t)[..groups.len()];
        totals[t] = s.load(&sums[t]);
    }
    for (b, group) in groups.iter().enumerate() {
        let mut narrow = [s.integers(0); T];
        for t in 0..T {
            narrow[t] = s.integers(input[t][b].correction);
        }
        for quad in 0..8 {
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
    sums: &mut [[f32; 8]],
) {
    match sums.len() {
        1 => packed_tile::<S, 1>(s, inputs, panel, sums),
        2 => packed_tile::<S, 2>(s, inputs, panel, sums),
        3 => packed_tile::<S, 3>(s, inputs, panel, sums),
        4 => packed_tile::<S, 4>(s, inputs, panel, sums),
        5 => packed_tile::<S, 5>(s, inputs, panel, sums),
        _ => unreachable!(),
    }
}

#[inline(always)]
fn packed_tile<S: Simd, const T: usize>(
    s: S,
    inputs: &[InputBlock],
    panel: &[Packed],
    sums: &mut [[f32; 8]],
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
        let largest = s.largest(largest);
        if largest < Matrix::SMALLEST_ACTIVATION {
            *out = InputBlock::default();
            continue;
        }
        let inverse = s.splat(127.0 / largest);
        for x in &mut x {
            *x = s.mul(*x, inverse);
        }
        let (bytes, correction) = s.to_bytes(x);
        out.scale = largest / 127.0;
        out.values.copy_from_slice(bytes.as_chunks().0);
        // Each lane starts with -16 times its 16 inputs. Each dot replaces
        // two coefficients of -16 by weights in -16..=15. Even intermediate
        // sums fit i16: 16 * 16 * 127 = 32512. The pair dot itself is at
        // most 2 * 31 * 127, so it never saturates. Widen just once at the end.
        out.correction = correction;
    }
}
