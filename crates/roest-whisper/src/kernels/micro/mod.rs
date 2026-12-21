//! The kernels in vector instructions, on one thread each.
//!
//! Every function is generic over the instructions, and [`entry`] compiles it once for each set. A
//! value is always calculated by the same operations in the same order, whichever other rows are in
//! the call and wherever the call starts or ends. So work can be cut up in any way without changing
//! a bit of the result.
//!
//! Matrices and caches keep [`LINE`] rows of weights, or positions, side by side. One input value is
//! multiplied with all of them at once, so there are no sums across a vector.

mod finish;
mod floats;
mod integers;
mod math;

use super::buffer::{Bf16Line, LINE, Line};
use super::gemm::{BlockRows, InputBlock};
use super::matrix::{Group, Matrix, Packed};
use super::q5_0::BLOCK;
use super::simd::{Simd, entry};
use super::{Epilogue, LAYER_NORM_EPSILON, LayerNorm, Rows};
pub(super) use finish::{finish, gelu_blocks};
pub(super) use floats::{Panel, Unit, float_products, float_tile, float_tiles};
pub(super) use integers::{integer_products, packed_products, quantize, unpack};
pub(super) use math::{
    accumulate, exp, gelu, layer_norm, log_sum_exp, powers, relative, scale_scores, softmax,
    softmax_body, store_part, total,
};
