//! The vector instructions, behind one trait for both instruction sets.

use super::buffer::{Bf16Line, Line};
use super::q5_0::{BLOCK, F16, QUAD};

/// Floats in one vector.
pub(super) const LANES: usize = 8;

/// Operations on vectors of 256 bits. A value of an implementing type is proof that this CPU has the
/// instructions, since it can only be made from an [`super::Isa`].
///
/// Everything is inlined into functions that are compiled for those instructions. See
/// [`entry`].
pub trait Simd: Copy {
    /// Inputs that the integer kernel takes at once: as many as the 16 registers have room for.
    const INTEGER_INPUTS: usize;

    /// [`LANES`] floats.
    type F: Copy;
    /// 32 bytes, as 8, 16 or 32-bit integers.
    type I: Copy;

    fn splat(self, x: f32) -> Self::F;
    fn load(self, x: &[f32; LANES]) -> Self::F;
    /// Exchange rows and columns of an eight by eight square.
    fn transpose(self, rows: [Self::F; LANES]) -> [Self::F; LANES];
    /// Uses that the memory is aligned. Built for Sandy Bridge, every other 256-bit load is split.
    fn load_line(self, x: &Line) -> [Self::F; 2];
    /// Consecutive bf16 values in their original lane order.
    #[cfg(feature = "bench")]
    fn adjacent(self, x: &[u16; 16]) -> [Self::F; 2];
    /// A split line in 16 bits, widened exactly.
    fn load_bf16(self, x: &Bf16Line) -> [Self::F; 2];
    /// Widen eight finite IEEE binary16 scales, including signed zeros and subnormals.
    fn load_f16_scales(self, bits: &[F16; LANES]) -> Self::F;
    fn store(self, x: Self::F, out: &mut [f32; LANES]);
    fn add(self, a: Self::F, b: Self::F) -> Self::F;
    fn sub(self, a: Self::F, b: Self::F) -> Self::F;
    fn mul(self, a: Self::F, b: Self::F) -> Self::F;
    fn div(self, a: Self::F, b: Self::F) -> Self::F;
    /// `b` where either is not a number.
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
    fn to_bytes(self, x: [Self::F; 4]) -> ([i8; BLOCK], i32);
    /// Largest absolute activation in a quantization block.
    fn largest(self, x: Self::F) -> f32;
    fn bytes(self, x: &[u8; QUAD * LANES]) -> Self::I;
    fn store_bytes(self, x: Self::I, out: &mut [u8; QUAD * LANES]);
    fn and(self, a: Self::I, b: Self::I) -> Self::I;
    fn or(self, a: Self::I, b: Self::I) -> Self::I;
    /// Twice each byte, without what does not fit.
    fn double_bytes(self, x: Self::I) -> Self::I;
    /// Moves the bits of numbers of 16 bits down by `N`.
    fn shift_right_16<const N: i32>(self, x: Self::I) -> Self::I;
    /// The same four bytes eight times.
    fn repeat(self, x: [i8; QUAD]) -> Self::I;
    fn integers(self, x: i32) -> Self::I;
    /// Products of bytes, with neighbours added: 16 sums of 16 bits. They must fit.
    fn dot_pairs(self, unsigned: Self::I, signed: Self::I) -> Self::I;
    fn add_16(self, a: Self::I, b: Self::I) -> Self::I;
    /// Adds neighbours: 16 numbers of 16 bits become 8 of 32.
    fn widen(self, x: Self::I) -> Self::I;
    fn to_floats(self, x: Self::I) -> Self::F;
}

#[cfg(target_arch = "x86_64")]
mod x86;

/// Defines a function that takes a [`super::VectorIsa`] and calls `body` compiled for it.
///
/// All that `body` calls must be inlined into it. A function that is not, or a closure handed to one,
/// is compiled for the instructions of any CPU and calls every single operation. The result is right
/// but takes many times as long, and a build with `target-cpu=native` does not show it.
macro_rules! entry {
    (@dispatch $isa:ident $signature:tt
        $($(#[$doc:meta])* $level:ident $name:ident [$($feature:tt),+],)+
    ) => {
        match $isa {
            $(
                $crate::cpu::VectorIsa::$level(proof) =>
                    entry!(@call proof $level $name [$($feature),+] $signature),
            )+
        }
    };
    (@call $proof:ident $level:ident $kernel:ident [$($feature:tt),+]
        [$body:ident($($arg:ident: $type:ty),*) $(-> $out:ty)?]
    ) => {{
        $(#[target_feature(enable = $feature)])+
        fn $kernel(s: $crate::cpu::$level, $($arg: $type),*) $(-> $out)? {
            $body(s, $($arg),*)
        }
        // SAFETY: the proof requires every feature enabled on this entry.
        unsafe { $kernel($proof, $($arg),*) }
    }};
    ($(#[$doc:meta])* $name:ident => $body:ident($($arg:ident: $type:ty),*) $(-> $out:ty)?) => {
        $(#[$doc])*
        #[cfg(target_arch = "x86_64")]
        pub fn $name(isa: $crate::kernels::isa::VectorIsa, $($arg: $type),*) $(-> $out)? {
            $crate::cpu::vector_levels!(entry @dispatch isa [$body($($arg: $type),*) $(-> $out)?])
        }

        $(#[$doc])*
        #[cfg(not(target_arch = "x86_64"))]
        pub fn $name(_: $crate::kernels::isa::VectorIsa, $(_: $type),*) $(-> $out)? {
            unreachable!("Isa::new only issues vector tokens on x86_64")
        }
    };
}

pub(super) use entry;

#[cfg(feature = "bench")]
use super::{
    gemm::InputBlock,
    matrix::{Compact, Decoded},
};
#[cfg(all(feature = "bench", target_arch = "x86_64"))]
use x86::{compact_body, decoded_body};

#[cfg(feature = "bench")]
entry! { compact => compact_body(inputs: &[InputBlock], panel: &[Compact], sums: &mut [[f32; LANES]]) }
#[cfg(feature = "bench")]
entry! { decoded => decoded_body(inputs: &[InputBlock], panel: &[Decoded], sums: &mut [[f32; LANES]]) }
