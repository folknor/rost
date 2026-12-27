use std::arch::x86_64::*;

use super::super::isa::{Avx, Avx2};
use super::{BLOCK, Bf16Line, F16, LANES, Line, QUAD, Simd};

// The loads and stores move a whole register, and the aligned ones need its alignment.
const _: () = assert!(size_of::<__m128i>() == LANES * size_of::<F16>());
const _: () = assert!(size_of::<__m256i>() == QUAD * LANES);
const _: () = assert!(BLOCK == 2 * size_of::<__m128i>());
const _: () = assert!(size_of::<__m256>() == LANES * size_of::<f32>());
const _: () = assert!(align_of::<Line>() >= align_of::<__m256>());
const _: () = assert!(align_of::<Bf16Line>() >= align_of::<__m256i>());

/// Calls an intrinsic. Only for the methods of [`Avx`] and [`Avx2`].
macro_rules! cpu {
    ($call:expr) => {
        // SAFETY: a value of the type proves that the CPU has the instructions, and those that
        // access memory get a reference to as many bytes as they access. They need
        // no alignment, or say why they have it.
        unsafe { $call }
    };
}

/// What both instruction sets do with the same instructions.
macro_rules! floats {
    () => {
        type F = __m256;

        #[cfg(feature = "bench")]
        #[inline(always)]
        fn adjacent(self, x: &[u16; 16]) -> [Self::F; 2] {
            let zero = cpu!(_mm_setzero_si128());
            let mut result = [self.splat(0.0); 2];
            for (dst, half) in result.iter_mut().zip(x.as_chunks::<8>().0) {
                let words = cpu!(_mm_loadu_si128(half.as_ptr().cast()));
                let low = cpu!(_mm_unpacklo_epi16(zero, words));
                let high = cpu!(_mm_unpackhi_epi16(zero, words));
                *dst = cpu!(_mm256_castsi256_ps(self.join(low, high)));
            }
            result
        }

        #[inline(always)]
        fn splat(self, x: f32) -> __m256 {
            cpu!(_mm256_set1_ps(x))
        }

        #[inline(always)]
        fn load(self, x: &[f32; LANES]) -> __m256 {
            cpu!(_mm256_loadu_ps(x.as_ptr()))
        }

        #[inline(always)]
        fn transpose(self, r: [__m256; LANES]) -> [__m256; LANES] {
            // Interleave pairs, then fours within each half, then exchange halves.
            let mut pairs = r;
            for i in [0, 2, 4, 6] {
                pairs[i] = cpu!(_mm256_unpacklo_ps(r[i], r[i + 1]));
                pairs[i + 1] = cpu!(_mm256_unpackhi_ps(r[i], r[i + 1]));
            }
            let mut fours = pairs;
            for i in [0, 4] {
                for j in 0..2 {
                    let a = pairs[i + j];
                    let b = pairs[i + j + 2];
                    fours[i + 2 * j] = cpu!(_mm256_shuffle_ps::<0x44>(a, b));
                    fours[i + 2 * j + 1] = cpu!(_mm256_shuffle_ps::<0xee>(a, b));
                }
            }
            let mut columns = fours;
            for i in 0..4 {
                columns[i] = cpu!(_mm256_permute2f128_ps::<0x20>(fours[i], fours[i + 4]));
                columns[i + 4] = cpu!(_mm256_permute2f128_ps::<0x31>(fours[i], fours[i + 4]));
            }
            columns
        }

        #[inline(always)]
        fn load_line(self, x: &Line) -> [__m256; 2] {
            let x = x.0.as_ptr();
            // A line is aligned to 64 bytes, and these loads need 32.
            cpu!([_mm256_load_ps(x), _mm256_load_ps(x.add(LANES))])
        }

        #[inline(always)]
        fn load_f16_scales(self, bits: &[F16; LANES]) -> __m256 {
            // Put each sign in bit 31 and move the exponent and fraction
            // down three places. Multiplying by 2^(127-15) fixes the bias
            // and normalizes subnormals exactly. No F16C on Sandy Bridge.
            let h = cpu!(_mm_loadu_si128(bits.as_ptr().cast()));
            let zero = cpu!(_mm_setzero_si128());
            let lo = cpu!(_mm_unpacklo_epi16(zero, h));
            let hi = cpu!(_mm_unpackhi_epi16(zero, h));
            let signs = cpu!(_mm256_and_ps(
                _mm256_castsi256_ps(self.join(lo, hi)),
                _mm256_set1_ps(-0.0)
            ));
            let mag = self.join(cpu!(_mm_srli_epi32::<3>(lo)), cpu!(_mm_srli_epi32::<3>(hi)));
            let mag = cpu!(_mm256_and_ps(
                _mm256_castsi256_ps(mag),
                _mm256_set1_ps(f32::from_bits(0x0fff_ffff))
            ));
            self.mul(
                cpu!(_mm256_or_ps(signs, mag)),
                self.splat(f32::from_bits(239 << 23)),
            )
        }

        #[inline(always)]
        fn store(self, x: __m256, out: &mut [f32; LANES]) {
            cpu!(_mm256_storeu_ps(out.as_mut_ptr(), x));
        }

        #[inline(always)]
        fn add(self, a: __m256, b: __m256) -> __m256 {
            cpu!(_mm256_add_ps(a, b))
        }

        #[inline(always)]
        fn sub(self, a: __m256, b: __m256) -> __m256 {
            cpu!(_mm256_sub_ps(a, b))
        }

        #[inline(always)]
        fn mul(self, a: __m256, b: __m256) -> __m256 {
            cpu!(_mm256_mul_ps(a, b))
        }

        #[inline(always)]
        fn div(self, a: __m256, b: __m256) -> __m256 {
            cpu!(_mm256_div_ps(a, b))
        }

        #[inline(always)]
        fn max(self, a: __m256, b: __m256) -> __m256 {
            cpu!(_mm256_max_ps(a, b))
        }

        #[inline(always)]
        fn round(self, x: __m256) -> __m256 {
            cpu!(_mm256_round_ps::<
                { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
            >(x))
        }

        #[inline(always)]
        fn zero_where_less(self, a: __m256, b: __m256, x: __m256) -> __m256 {
            cpu!(_mm256_and_ps(_mm256_cmp_ps::<_CMP_NLT_UQ>(a, b), x))
        }

        #[inline(always)]
        fn largest(self, x: __m256) -> f32 {
            let lo = cpu!(_mm256_castps256_ps128(x));
            let hi = cpu!(_mm256_extractf128_ps::<1>(x));
            let x = cpu!(_mm_max_ps(lo, hi));
            let x = cpu!(_mm_max_ps(x, _mm_movehl_ps(x, x)));
            cpu!(_mm_cvtss_f32(_mm_max_ss(x, _mm_shuffle_ps::<0x55>(x, x))))
        }

        #[inline(always)]
        fn to_bytes(self, x: [__m256; 4]) -> ([i8; BLOCK], i32) {
            // The rounding mode is always to nearest: Rust code may not change it.
            let words = x.map(|x| {
                let (low, high) = self.halves(cpu!(_mm256_cvtps_epi32(x)));
                cpu!(_mm_packs_epi32(low, high))
            });
            let a = cpu!(_mm_packs_epi16(words[0], words[1]));
            let b = cpu!(_mm_packs_epi16(words[2], words[3]));
            let mut bytes = [0; BLOCK];
            cpu!(_mm_storeu_si128(bytes.as_mut_ptr().cast(), a));
            cpu!(_mm_storeu_si128(
                bytes.as_mut_ptr().add(BLOCK / 2).cast(),
                b
            ));
            // Sum adjacent signed bytes, keeping the two pairs
            // of each quad separate through the horizontal reduction.
            let ones = cpu!(_mm_set1_epi8(1));
            let x = cpu!(_mm_add_epi16(
                _mm_maddubs_epi16(ones, a),
                _mm_maddubs_epi16(ones, b)
            ));
            let x = cpu!(_mm_add_epi16(x, _mm_srli_si128::<8>(x)));
            let x = cpu!(_mm_add_epi16(x, _mm_srli_si128::<4>(x)));
            let x = cpu!(_mm_slli_epi16::<4>(x));
            (
                bytes,
                cpu!(_mm_cvtsi128_si32(_mm_sub_epi16(_mm_setzero_si128(), x))),
            )
        }
    };
}

// Inherent methods so even the shared helpers require a checked token.
macro_rules! avx_helpers {
    ($level:ty) => {
        impl $level {
            /// The words of a [`Bf16Line`], and the first eight values of it as floats.
            #[inline(always)]
            fn bf16_words(self, x: &Bf16Line) -> (__m256i, __m256) {
                // A `Bf16Line` is aligned to 32 bytes, as this load needs.
                let words = cpu!(_mm256_load_si256(x.0.as_ptr().cast()));
                let mask = cpu!(_mm256_castsi256_ps(_mm256_set1_epi32(
                    Bf16Line::HIGH.cast_signed()
                )));
                (words, cpu!(_mm256_and_ps(_mm256_castsi256_ps(words), mask)))
            }

            #[inline(always)]
            fn halves(self, x: __m256i) -> (__m128i, __m128i) {
                cpu!((_mm256_castsi256_si128(x), _mm256_extractf128_si256::<1>(x)))
            }

            #[inline(always)]
            fn join(self, low: __m128i, high: __m128i) -> __m256i {
                cpu!(_mm256_insertf128_si256::<1>(
                    _mm256_castsi128_si256(low),
                    high
                ))
            }
        }
    };
}
avx_helpers!(Avx);
avx_helpers!(Avx2);

impl Simd for Avx {
    const INTEGER_INPUTS: usize = 2;

    floats!();

    /// Keep the whole register for loads, masks and conversion. Only
    /// integer operations need to work on the two halves separately.
    type I = __m256i;

    #[inline(always)]
    fn load_bf16(self, x: &Bf16Line) -> [__m256; 2] {
        let (words, first) = self.bf16_words(x);
        let (low, high) = self.halves(words);
        let shift = |x| cpu!(_mm_slli_epi32::<{ Bf16Line::SHIFT }>(x));
        [
            first,
            cpu!(_mm256_castsi256_ps(self.join(shift(low), shift(high)))),
        ]
    }

    #[inline(always)]
    fn mul_add(self, a: __m256, b: __m256, c: __m256) -> __m256 {
        self.add(self.mul(a, b), c)
    }

    #[inline(always)]
    fn mul_add_scalar(self, a: f32, b: f32, c: f32) -> f32 {
        a * b + c
    }

    #[inline(always)]
    fn power_of_two(self, n: __m256) -> __m256 {
        let (low, high) = self.halves(cpu!(_mm256_cvtps_epi32(n)));
        let half = |n| cpu!(_mm_slli_epi32::<23>(_mm_add_epi32(n, _mm_set1_epi32(127))));
        let bits = self.join(half(low), half(high));
        cpu!(_mm256_castsi256_ps(bits))
    }

    #[inline(always)]
    fn bytes(self, x: &[u8; QUAD * LANES]) -> Self::I {
        cpu!(_mm256_loadu_si256(x.as_ptr().cast()))
    }

    #[inline(always)]
    fn store_bytes(self, x: Self::I, out: &mut [u8; QUAD * LANES]) {
        cpu!(_mm256_storeu_si256(out.as_mut_ptr().cast(), x));
    }

    #[inline(always)]
    fn and(self, a: Self::I, b: Self::I) -> Self::I {
        cpu!(_mm256_castps_si256(_mm256_and_ps(
            _mm256_castsi256_ps(a),
            _mm256_castsi256_ps(b)
        )))
    }

    #[inline(always)]
    fn or(self, a: Self::I, b: Self::I) -> Self::I {
        cpu!(_mm256_castps_si256(_mm256_or_ps(
            _mm256_castsi256_ps(a),
            _mm256_castsi256_ps(b)
        )))
    }

    #[inline(always)]
    fn double_bytes(self, x: Self::I) -> Self::I {
        let (a, b) = self.halves(x);
        cpu!(self.join(_mm_add_epi8(a, a), _mm_add_epi8(b, b)))
    }

    #[inline(always)]
    fn shift_right_16<const N: i32>(self, x: Self::I) -> Self::I {
        let (a, b) = self.halves(x);
        cpu!(self.join(_mm_srli_epi16::<N>(a), _mm_srli_epi16::<N>(b)))
    }

    #[inline(always)]
    fn repeat(self, x: [i8; QUAD]) -> Self::I {
        self.integers(i32::from_le_bytes(x.map(i8::cast_unsigned)))
    }

    #[inline(always)]
    fn integers(self, x: i32) -> Self::I {
        cpu!(_mm256_set1_epi32(x))
    }

    #[inline(always)]
    fn dot_pairs(self, unsigned: Self::I, signed: Self::I) -> Self::I {
        let (a, b) = self.halves(unsigned);
        let (x, y) = self.halves(signed);
        cpu!(self.join(_mm_maddubs_epi16(a, x), _mm_maddubs_epi16(b, y)))
    }

    #[inline(always)]
    fn add_16(self, a: Self::I, b: Self::I) -> Self::I {
        let (lo, hi) = self.halves(a);
        let (x, y) = self.halves(b);
        // Every prefix fits (see quantize_body). On AVX, saturating
        // adds keep LLVM from building a tree of partials that spill.
        cpu!(self.join(_mm_adds_epi16(lo, x), _mm_adds_epi16(hi, y)))
    }

    #[inline(always)]
    fn widen(self, x: Self::I) -> Self::I {
        let ones = cpu!(_mm_set1_epi16(1));
        let (a, b) = self.halves(x);
        cpu!(self.join(_mm_madd_epi16(a, ones), _mm_madd_epi16(b, ones)))
    }

    #[inline(always)]
    fn to_floats(self, x: Self::I) -> __m256 {
        cpu!(_mm256_cvtepi32_ps(x))
    }
}

impl Simd for Avx2 {
    const INTEGER_INPUTS: usize = 4;

    floats!();

    type I = __m256i;

    #[inline(always)]
    fn load_bf16(self, x: &Bf16Line) -> [__m256; 2] {
        let (words, first) = self.bf16_words(x);
        [
            first,
            cpu!(_mm256_castsi256_ps(
                _mm256_slli_epi32::<{ Bf16Line::SHIFT }>(words)
            )),
        ]
    }

    #[inline(always)]
    fn mul_add(self, a: __m256, b: __m256, c: __m256) -> __m256 {
        cpu!(_mm256_fmadd_ps(a, b, c))
    }

    #[inline(always)]
    fn mul_add_scalar(self, a: f32, b: f32, c: f32) -> f32 {
        a.mul_add(b, c)
    }

    #[inline(always)]
    fn power_of_two(self, n: __m256) -> __m256 {
        cpu!(_mm256_castsi256_ps(_mm256_slli_epi32::<23>(
            _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127))
        )))
    }

    #[inline(always)]
    fn bytes(self, x: &[u8; QUAD * LANES]) -> __m256i {
        cpu!(_mm256_loadu_si256(x.as_ptr().cast()))
    }

    #[inline(always)]
    fn store_bytes(self, x: __m256i, out: &mut [u8; QUAD * LANES]) {
        cpu!(_mm256_storeu_si256(out.as_mut_ptr().cast(), x));
    }

    #[inline(always)]
    fn and(self, a: __m256i, b: __m256i) -> __m256i {
        cpu!(_mm256_and_si256(a, b))
    }

    #[inline(always)]
    fn or(self, a: __m256i, b: __m256i) -> __m256i {
        cpu!(_mm256_or_si256(a, b))
    }

    #[inline(always)]
    fn double_bytes(self, x: __m256i) -> __m256i {
        cpu!(_mm256_add_epi8(x, x))
    }

    #[inline(always)]
    fn shift_right_16<const N: i32>(self, x: __m256i) -> __m256i {
        cpu!(_mm256_srli_epi16::<N>(x))
    }

    #[inline(always)]
    fn repeat(self, x: [i8; QUAD]) -> __m256i {
        self.integers(i32::from_le_bytes(x.map(i8::cast_unsigned)))
    }

    #[inline(always)]
    fn integers(self, x: i32) -> __m256i {
        cpu!(_mm256_set1_epi32(x))
    }

    #[inline(always)]
    fn dot_pairs(self, unsigned: __m256i, signed: __m256i) -> __m256i {
        cpu!(_mm256_maddubs_epi16(unsigned, signed))
    }

    #[inline(always)]
    fn add_16(self, a: __m256i, b: __m256i) -> __m256i {
        cpu!(_mm256_add_epi16(a, b))
    }

    #[inline(always)]
    fn widen(self, x: __m256i) -> __m256i {
        cpu!(_mm256_madd_epi16(x, _mm256_set1_epi16(1)))
    }

    #[inline(always)]
    fn to_floats(self, x: __m256i) -> __m256 {
        cpu!(_mm256_cvtepi32_ps(x))
    }
}

#[cfg(feature = "bench")]
use super::{Compact, Decoded, InputBlock};

#[cfg(feature = "bench")]
macro_rules! four_body {
    ($name:ident, $panel:ty, $scales:ident, $dot:ident) => {
        #[inline(always)]
        pub(super) fn $name<S: Simd<F = __m256>>(
            s: S,
            inputs: &[InputBlock],
            panel: &[$panel],
            sums: &mut [[f32; LANES]],
        ) {
            // Specialize the row count before traversing the K blocks.
            macro_rules! tile {
                ($n:literal, $first:expr) => {{
                    let rows: [&[InputBlock]; $n] = std::array::from_fn(|t| {
                        &inputs[($first + t) * panel.len()..][..panel.len()]
                    });
                    let mut totals = [s.splat(0.0); $n];
                    for (k, g) in panel.iter().enumerate() {
                        let lo = $dot(s, &rows, k, &g.planes[0]);
                        let hi = $dot(s, &rows, k, &g.planes[1]);
                        let scales = s.$scales(&g.scales);
                        for t in 0..$n {
                            let joined = cpu!(_mm256_insertf128_si256::<1>(
                                _mm256_castsi128_si256(lo[t]),
                                hi[t]
                            ));
                            let exact = cpu!(_mm256_cvtepi32_ps(joined));
                            let scale = s.mul(scales, s.splat(rows[t][k].scale));
                            totals[t] = s.add(s.mul(exact, scale), totals[t]);
                        }
                    }
                    for t in 0..$n {
                        s.store(totals[t], &mut sums[$first + t]);
                    }
                }};
            }
            let mut first = 0;
            while first < sums.len() {
                match sums.len() - first {
                    1 => tile!(1, first),
                    2 => tile!(2, first),
                    3 => tile!(3, first),
                    4 => tile!(4, first),
                    _ => tile!(5, first),
                }
                first += 5;
            }
        }
    };
}

#[cfg(feature = "bench")]
four_body!(compact_body, Compact, load_f16_scales, compact_dot);
#[cfg(feature = "bench")]
four_body!(decoded_body, Decoded, load, decoded_dot);

// The correction starts both sums at -16 times their own 16 inputs.
// Replacing each coefficient in turn keeps |sum| <= 16 * 16 * 127 = 32512.
// The unsigned pair dot itself is at most 2 * 31 * 127 in magnitude.
#[cfg(feature = "bench")]
#[inline(always)]
fn four_dot<S: Simd, const T: usize>(
    _s: S,
    rows: &[&[InputBlock]; T],
    k: usize,
    mut quads: impl FnMut(usize) -> __m128i,
) -> [__m128i; T] {
    let mut narrow = [cpu!(_mm_setzero_si128()); T];
    for t in 0..T {
        narrow[t] = cpu!(_mm_set1_epi32(rows[t][k].correction));
    }
    for (q, _) in rows[0][k].values.iter().enumerate() {
        let w = quads(q);
        for t in 0..T {
            let quad = rows[t][k].values[q].map(i8::cast_unsigned);
            let x = cpu!(_mm_set1_epi32(i32::from_ne_bytes(quad)));
            narrow[t] = cpu!(_mm_adds_epi16(narrow[t], _mm_maddubs_epi16(w, x)));
        }
    }
    for x in &mut narrow {
        *x = cpu!(_mm_madd_epi16(*x, _mm_set1_epi16(1)));
    }
    narrow
}

#[cfg(feature = "bench")]
#[inline(always)]
fn compact_dot<S: Simd, const T: usize>(
    s: S,
    rows: &[&[InputBlock]; T],
    k: usize,
    planes: &[[u8; 16]; 5],
) -> [__m128i; T] {
    let mut high = cpu!(_mm_loadu_si128(planes[0].as_ptr().cast()));
    let mut low = cpu!(_mm_setzero_si128());
    four_dot(
        s,
        rows,
        k,
        #[inline(always)]
        |q| {
            if q % 2 == 0 {
                low = cpu!(_mm_loadu_si128(planes[1 + q / 2].as_ptr().cast()));
            }
            let nibble = cpu!(_mm_and_si128(low, _mm_set1_epi8(15)));
            low = cpu!(_mm_srli_epi16::<4>(low));
            let fifth = cpu!(_mm_slli_epi16::<4>(_mm_and_si128(high, _mm_set1_epi8(1))));
            high = cpu!(_mm_srli_epi16::<1>(high));
            cpu!(_mm_or_si128(nibble, fifth))
        },
    )
}

#[cfg(feature = "bench")]
#[inline(always)]
fn decoded_dot<S: Simd, const T: usize>(
    s: S,
    rows: &[&[InputBlock]; T],
    k: usize,
    planes: &[[u8; 16]; 8],
) -> [__m128i; T] {
    four_dot(
        s,
        rows,
        k,
        #[inline(always)]
        |q| cpu!(_mm_loadu_si128(planes[q].as_ptr().cast())),
    )
}
