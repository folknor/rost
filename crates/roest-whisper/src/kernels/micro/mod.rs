//! The kernels in vector instructions, on one thread each.
//!
//! Every function is generic over the instructions, and [`entry`] compiles it once for each set. A
//! value is always calculated by the same operations in the same order, whichever other rows are in
//! the call. So rows can be cut up in any way without changing a bit of the result. A sum over one
//! long row can go on from one call to the next, where a kernel says so.
//!
//! Float panels and caches keep 16 rows or positions side by side, q5_0 groups keep 8.
//! Each input multiplies all lanes at once, so products need no sums across a vector.

mod finish;
mod floats;
mod integers;
mod math;

use super::buffer::{Bf16Line, LINE, Line};
use super::gemm::{BlockRows, InputBlock};
use super::matrix::{GROUP, Group, Matrix, Packed};
use super::q5_0::BLOCK;
use super::simd::{LANES, Simd, entry};
use super::{Epilogue, LayerNorm, Rows};
pub(super) use finish::{finish, gelu_blocks};
pub(super) use floats::{
    FLOAT_INPUTS, Panel, Unit, float_products, float_tile, float_tiles, score_tiles,
};
pub(super) use integers::{
    PACKED_INPUTS, integer_products, packed_products, paired, quantize, unpack, unpack_pair,
};
#[cfg(any(test, feature = "bench"))]
pub(super) use math::gelu;
pub(super) use math::{
    add_powers, exp, highest, highest_lane, layer_norm, maximum, powers, scale_scores, softmax,
    softmax_body, softmax_scaled, store_part, total,
};

/// Runs `$tile`, compiled for each number of inputs in the list, for `$count` of them. In it the
/// number is the constant `$size`. The list has to be every number from 1 to at least `$most`, and
/// `$count` one of those.
macro_rules! sized {
    ($count:expr, $most:expr, [$($known:literal)+], |$size:ident| $tile:expr) => {
        const {
            let known = [$($known),+];
            let mut i = 0;
            while i < known.len() {
                assert!(known[i] == i + 1);
                i += 1;
            }
            assert!($most > 0 && $most <= known.len());
        }
        match $count {
            $($known => {
                const $size: usize = $known;
                $tile;
            })+
            _ => unreachable!(),
        }
    };
}

/// Goes over `$sums`, one for each input, with as many inputs at a time as the registers hold,
/// `$most`. See [`sized`] for the rest.
macro_rules! in_tiles {
    (
        $sums:ident, $most:expr, [$($known:literal)+],
        |$size:ident, $first:ident, $rest:ident| $tile:expr
    ) => {
        let mut $first = 0;
        while $first < $sums.len() {
            let $rest = &mut $sums[$first..];
            let count = $rest.len().min($most);
            sized!(count, $most, [$($known)+], |$size| $tile);
            $first += count;
        }
    };
}
use {in_tiles, sized};

#[cfg(feature = "bench")]
pub(super) use floats::{eight, narrow, short};
#[cfg(feature = "bench")]
pub(super) use integers::expand;
