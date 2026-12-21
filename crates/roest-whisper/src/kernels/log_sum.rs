//! The logarithm of a sum of exponentials, over a row that may lie in several pieces.

use super::simd::LANES;
use super::{Isa, VectorIsa, micro, scalar};

impl Isa {
    /// The logarithm of the sum of `e^x`, without overflow. Negative infinity counts as nothing, and
    /// is the result if there is nothing else. If a score is positive infinity or not a number, the
    /// result is not a number.
    ///
    /// Subtracting it from every score gives log-probabilities.
    pub fn log_sum_exp(self, x: &[f32]) -> f32 {
        match self {
            Self::Scalar => scalar::log_sum_exp(x),
            Self::Vector(isa) => isa.log_sum(micro::highest(isa, x), [x]),
        }
    }
}

impl VectorIsa {
    /// [`Isa::log_sum_exp`] of `parts` joined in order, to the bit, without joining them.
    ///
    /// `max` is the highest of all their scores. A lower one is an error, since the exponential is
    /// only right up to 0. Every part but the last must fill whole vectors, so that each score is
    /// added in the lane it has in the joined row.
    pub(crate) fn log_sum<'a>(self, max: f32, parts: impl IntoIterator<Item = &'a [f32]>) -> f32 {
        let unit = log_sum_unit(max);
        let mut lanes = [0.0; LANES];
        let mut whole = true;
        for part in parts {
            assert!(whole, "only the last part may end inside a vector");
            whole = part.len().is_multiple_of(LANES);
            micro::add_powers(self, part, unit, &mut lanes);
        }
        lanes.iter().sum::<f32>().ln() + unit
    }
}

/// What the scores are taken relative to. Their maximum is negative infinity both if that is all there
/// is and if nothing is a number. Relative to a finite unit the first still sums to nothing, and the
/// second does not pass for it.
pub(super) fn log_sum_unit(max: f32) -> f32 {
    max.max(f32::MIN)
}
