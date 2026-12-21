//! The vector instructions, behind one trait for both instruction sets.

use super::buffer::{Half, Line};

#[cfg(target_arch = "x86_64")]
pub use x86::{Avx, Avx2};

/// Operations on vectors of 256 bits. A value of an implementing type is proof that this CPU has the
/// instructions, since it can only be made from an [`super::Isa`].
///
/// Everything is inlined into functions that are compiled for those instructions. See
/// `vector::entry`.
pub trait Simd: Copy {
    /// Inputs that the float kernel takes at once: as many as the 16 registers have room for.
    const FLOAT_INPUTS: usize;
    /// The same for the integer kernel.
    const INTEGER_INPUTS: usize;

    /// Eight floats.
    type F: Copy;
    /// 32 bytes, as 8, 16 or 32-bit integers.
    type I: Copy;

    fn splat(self, x: f32) -> Self::F;
    fn load(self, x: &[f32; 8]) -> Self::F;
    /// Uses that the memory is aligned. Built for Sandy Bridge, every other 256-bit load is split.
    fn load_line(self, x: &Line) -> [Self::F; 2];
    /// The same for a line in 16 bits, widened exactly.
    fn load_half(self, x: &Half) -> [Self::F; 2];
    /// Widen eight finite IEEE binary16 scales, including signed zeros and subnormals.
    fn scales(self, bits: &[u16; 8]) -> Self::F;
    fn store(self, x: Self::F, out: &mut [f32; 8]);
    fn add(self, a: Self::F, b: Self::F) -> Self::F;
    fn sub(self, a: Self::F, b: Self::F) -> Self::F;
    fn mul(self, a: Self::F, b: Self::F) -> Self::F;
    fn div(self, a: Self::F, b: Self::F) -> Self::F;
    fn max(self, a: Self::F, b: Self::F) -> Self::F;
    /// `a * b + c`, rounded once or twice.
    fn mul_add(self, a: Self::F, b: Self::F, c: Self::F) -> Self::F;
    /// One lane, with the same rounding as `mul_add`.
    fn mul_add_scalar(self, a: f32, b: f32, c: f32) -> f32;
    /// To the nearest whole number.
    fn round(self, x: Self::F) -> Self::F;
    /// Zero where `a < b`, and `x` elsewhere, also if `a` is not a number.
    fn zero_where_less(self, a: Self::F, b: Self::F, x: Self::F) -> Self::F;
    /// `2^n` for whole `n` from -126 to 127.
    fn power_of_two(self, n: Self::F) -> Self::F;

    /// Rounds to nearest, ties to even. For values from -127 to 127.
    /// Also returns both packed pair corrections for the q5_0 dot.
    fn to_bytes(self, x: [Self::F; 4]) -> ([i8; 32], i32);
    /// Largest absolute activation in a quantization block.
    fn largest(self, x: Self::F) -> f32;
    fn bytes(self, x: &[u8; 32]) -> Self::I;
    fn store_bytes(self, x: Self::I, out: &mut [u8; 32]);
    fn and(self, a: Self::I, b: Self::I) -> Self::I;
    fn or(self, a: Self::I, b: Self::I) -> Self::I;
    /// Twice each byte, without what does not fit.
    fn double_bytes(self, x: Self::I) -> Self::I;
    /// Moves the bits of numbers of 16 bits down by `N`.
    fn shift_right_16<const N: i32>(self, x: Self::I) -> Self::I;
    /// The same four bytes eight times.
    fn repeat(self, x: [i8; 4]) -> Self::I;
    fn integers(self, x: i32) -> Self::I;
    /// Products of bytes, with neighbours added: 16 sums of 16 bits. They must fit.
    fn dot_pairs(self, unsigned: Self::I, signed: Self::I) -> Self::I;
    fn add_16(self, a: Self::I, b: Self::I) -> Self::I;
    /// Adds neighbours: 16 numbers of 16 bits become 8 of 32.
    fn widen(self, x: Self::I) -> Self::I;
    fn to_floats(self, x: Self::I) -> Self::F;
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::super::isa::{Isa, Level};
    use super::{Half, Line, Simd};

    /// AVX for floats, SSSE3 and SSE4.1 for integers.
    #[derive(Clone, Copy)]
    pub struct Avx(());

    /// AVX2 and FMA.
    #[derive(Clone, Copy)]
    pub struct Avx2(());

    impl Avx {
        pub fn new(isa: Isa) -> Option<Self> {
            (isa.level() >= Level::Avx).then_some(Self(()))
        }
    }

    impl Avx2 {
        pub fn new(isa: Isa) -> Option<Self> {
            (isa.level() >= Level::Avx2).then_some(Self(()))
        }
    }

    /// Calls an intrinsic. Only for the methods of [`Avx`] and [`Avx2`], and the functions they call.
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

            #[inline(always)]
            fn splat(self, x: f32) -> __m256 {
                cpu!(_mm256_set1_ps(x))
            }

            #[inline(always)]
            fn load(self, x: &[f32; 8]) -> __m256 {
                cpu!(_mm256_loadu_ps(x.as_ptr()))
            }

            #[inline(always)]
            fn load_line(self, x: &Line) -> [__m256; 2] {
                let x = x.0.as_ptr();
                // A line is aligned to 64 bytes, and these loads need 32.
                cpu!([_mm256_load_ps(x), _mm256_load_ps(x.add(8))])
            }

            #[inline(always)]
            fn scales(self, bits: &[u16; 8]) -> __m256 {
                // Put each sign in bit 31 and move the exponent and fraction
                // down three places. Multiplying by 2^(127-15) fixes the bias
                // and normalizes subnormals exactly. No F16C on Sandy Bridge.
                let h = cpu!(_mm_loadu_si128(bits.as_ptr().cast()));
                let zero = cpu!(_mm_setzero_si128());
                let lo = cpu!(_mm_unpacklo_epi16(zero, h));
                let hi = cpu!(_mm_unpackhi_epi16(zero, h));
                let signs = cpu!(_mm256_and_ps(
                    _mm256_castsi256_ps(join(lo, hi)),
                    _mm256_set1_ps(-0.0)
                ));
                let mag = join(cpu!(_mm_srli_epi32::<3>(lo)), cpu!(_mm_srli_epi32::<3>(hi)));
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
            fn store(self, x: __m256, out: &mut [f32; 8]) {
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
            fn to_bytes(self, x: [__m256; 4]) -> ([i8; 32], i32) {
                // The rounding mode is always to nearest: Rust code may not change it.
                let words = x.map(|x| {
                    let (low, high) = halves(cpu!(_mm256_cvtps_epi32(x)));
                    cpu!(_mm_packs_epi32(low, high))
                });
                let a = cpu!(_mm_packs_epi16(words[0], words[1]));
                let b = cpu!(_mm_packs_epi16(words[2], words[3]));
                let mut bytes = [0; 32];
                cpu!(_mm_storeu_si128(bytes.as_mut_ptr().cast(), a));
                cpu!(_mm_storeu_si128(bytes.as_mut_ptr().add(16).cast(), b));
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

    /// The words of a [`Half`], and the first eight values of it as floats.
    #[inline(always)]
    fn half_words(x: &Half) -> (__m256i, __m256) {
        // A `Half` is aligned to 32 bytes, as this load needs.
        let words = cpu!(_mm256_load_si256(x.0.as_ptr().cast()));
        let mask = cpu!(_mm256_castsi256_ps(_mm256_set1_epi32(-0x1_0000)));
        (words, cpu!(_mm256_and_ps(_mm256_castsi256_ps(words), mask)))
    }

    #[inline(always)]
    fn halves(x: __m256i) -> (__m128i, __m128i) {
        cpu!((_mm256_castsi256_si128(x), _mm256_extractf128_si256::<1>(x)))
    }

    #[inline(always)]
    fn join(low: __m128i, high: __m128i) -> __m256i {
        cpu!(_mm256_insertf128_si256::<1>(
            _mm256_castsi128_si256(low),
            high
        ))
    }

    impl Simd for Avx {
        const FLOAT_INPUTS: usize = 6;
        const INTEGER_INPUTS: usize = 2;

        floats!();

        /// Keep the whole register for loads, masks and conversion. Only
        /// integer operations need to work on the two halves separately.
        type I = __m256i;

        #[inline(always)]
        fn load_half(self, x: &Half) -> [__m256; 2] {
            let (words, first) = half_words(x);
            let (low, high) = halves(words);
            let shift = |x| cpu!(_mm_slli_epi32::<16>(x));
            [
                first,
                cpu!(_mm256_castsi256_ps(join(shift(low), shift(high)))),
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
            let (low, high) = halves(cpu!(_mm256_cvtps_epi32(n)));
            let half = |n| cpu!(_mm_slli_epi32::<23>(_mm_add_epi32(n, _mm_set1_epi32(127))));
            let bits = join(half(low), half(high));
            cpu!(_mm256_castsi256_ps(bits))
        }

        #[inline(always)]
        fn bytes(self, x: &[u8; 32]) -> Self::I {
            cpu!(_mm256_loadu_si256(x.as_ptr().cast()))
        }

        #[inline(always)]
        fn store_bytes(self, x: Self::I, out: &mut [u8; 32]) {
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
            let (a, b) = halves(x);
            cpu!(join(_mm_add_epi8(a, a), _mm_add_epi8(b, b)))
        }

        #[inline(always)]
        fn shift_right_16<const N: i32>(self, x: Self::I) -> Self::I {
            let (a, b) = halves(x);
            cpu!(join(_mm_srli_epi16::<N>(a), _mm_srli_epi16::<N>(b)))
        }

        #[inline(always)]
        fn repeat(self, x: [i8; 4]) -> Self::I {
            self.integers(i32::from_le_bytes(x.map(i8::cast_unsigned)))
        }

        #[inline(always)]
        fn integers(self, x: i32) -> Self::I {
            cpu!(_mm256_set1_epi32(x))
        }

        #[inline(always)]
        fn dot_pairs(self, unsigned: Self::I, signed: Self::I) -> Self::I {
            let (a, b) = halves(unsigned);
            let (x, y) = halves(signed);
            cpu!(join(_mm_maddubs_epi16(a, x), _mm_maddubs_epi16(b, y)))
        }

        #[inline(always)]
        fn add_16(self, a: Self::I, b: Self::I) -> Self::I {
            let (lo, hi) = halves(a);
            let (x, y) = halves(b);
            // Every prefix fits (see quantize_body). On AVX, saturating
            // adds keep LLVM from building a tree of partials that spill.
            // When the build itself targets AVX2, ordinary adds let LLVM
            // combine both halves into a single wide dot and add.
            if cfg!(target_feature = "avx2") {
                cpu!(join(_mm_add_epi16(lo, x), _mm_add_epi16(hi, y)))
            } else {
                cpu!(join(_mm_adds_epi16(lo, x), _mm_adds_epi16(hi, y)))
            }
        }

        #[inline(always)]
        fn widen(self, x: Self::I) -> Self::I {
            let ones = cpu!(_mm_set1_epi16(1));
            let (a, b) = halves(x);
            cpu!(join(_mm_madd_epi16(a, ones), _mm_madd_epi16(b, ones)))
        }

        #[inline(always)]
        fn to_floats(self, x: Self::I) -> __m256 {
            cpu!(_mm256_cvtepi32_ps(x))
        }
    }

    impl Simd for Avx2 {
        const FLOAT_INPUTS: usize = 6;
        const INTEGER_INPUTS: usize = 4;

        floats!();

        type I = __m256i;

        #[inline(always)]
        fn load_half(self, x: &Half) -> [__m256; 2] {
            let (words, first) = half_words(x);
            [
                first,
                cpu!(_mm256_castsi256_ps(_mm256_slli_epi32::<16>(words))),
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
        fn bytes(self, x: &[u8; 32]) -> __m256i {
            cpu!(_mm256_loadu_si256(x.as_ptr().cast()))
        }

        #[inline(always)]
        fn store_bytes(self, x: __m256i, out: &mut [u8; 32]) {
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
        fn repeat(self, x: [i8; 4]) -> __m256i {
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
}
