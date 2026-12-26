//! The logarithm of a sum of exponentials, over a row that may lie in several pieces.

use super::simd::LANES;
use super::{Isa, VectorIsa, micro};

/// Keep the correction separate. Even in f64, adding ln(2) to a large enough
/// common score would make two tied tokens each appear certain.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LogMass {
    unit: f32,
    relative: f64,
}

impl LogMass {
    pub(crate) fn is_finite(self) -> bool {
        self.relative.is_finite()
    }

    pub(crate) fn relative_to(self, score: f32) -> f64 {
        (f64::from(self.unit) - f64::from(score)) + self.relative
    }

    pub(crate) fn log_probability(self, score: f32) -> f64 {
        -self.relative_to(score)
    }

    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn probability(self, score: f32) -> f32 {
        self.log_probability(score).exp() as f32
    }

    /// Bring both groups to the same maximum before adding their weights.
    pub(crate) fn join(self, other: Self) -> Self {
        let unit = self.unit.max(other.unit);
        Self {
            unit,
            relative: (self.relative_to(unit).exp() + other.relative_to(unit).exp()).ln(),
        }
    }

    #[cfg(test)]
    pub(crate) fn to_bits(self) -> (u32, u64) {
        (self.unit.to_bits(), self.relative.to_bits())
    }
}

impl Isa {
    /// Absolute log total for the benchmark. Use log_mass for probabilities.
    #[cfg(any(test, feature = "bench"))]
    #[allow(clippy::cast_possible_truncation)]
    pub fn log_sum_exp(self, x: &[f32]) -> f32 {
        let mass = self.log_mass(x);
        (f64::from(mass.unit) + mass.relative) as f32
    }

    /// Negative infinity contributes nothing. NaN and positive infinity invalidate the sum.
    pub(crate) fn log_mass(self, x: &[f32]) -> LogMass {
        let max = match self {
            Self::Scalar => x.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            Self::Vector(isa) => micro::highest(isa, x),
        };
        self.log_sum(max, [x])
    }

    /// [`Self::log_mass`] of `parts` joined in order, to the bit, without joining them. See
    /// [`VectorIsa::log_sum`] for what it needs of `max` and the parts.
    pub(crate) fn log_sum<'a>(
        self,
        max: f32,
        parts: impl IntoIterator<Item = &'a [f32]>,
    ) -> LogMass {
        match self {
            Self::Scalar => {
                let unit = log_sum_unit(max);
                let scores = parts.into_iter().flatten();
                let sum = scores.map(|&x| f64::from((x - unit).exp())).sum::<f64>();
                LogMass {
                    unit,
                    relative: sum.ln(),
                }
            }
            Self::Vector(isa) => isa.log_sum(max, parts),
        }
    }
}

impl VectorIsa {
    /// [`Isa::log_mass`] of `parts` joined in order, to the bit, without joining them.
    ///
    /// `max` is the highest of all their scores. A lower one is an error, since the exponential is
    /// only right up to 0. Every part but the last must fill whole vectors, so that each score is
    /// added in the lane it has in the joined row.
    pub(crate) fn log_sum<'a>(
        self,
        max: f32,
        parts: impl IntoIterator<Item = &'a [f32]>,
    ) -> LogMass {
        let unit = log_sum_unit(max);
        let mut lanes = [0.0; LANES];
        let mut whole = true;
        for part in parts {
            assert!(whole, "only the last part may end inside a vector");
            whole = part.len().is_multiple_of(LANES);
            micro::add_powers(self, part, unit, &mut lanes);
        }
        LogMass {
            unit,
            relative: lanes.iter().sum::<f64>().ln(),
        }
    }
}

/// Use a finite origin even for a fully masked row. Its sum is zero,
/// while a row of NaNs still propagates NaN through the exponentials.
fn log_sum_unit(max: f32) -> f32 {
    // Adding zero makes a negative zero positive. Which of the two a maximum returns depends on the
    // order it saw them in, and so on how a row was cut.
    max.max(f32::MIN) + 0.0
}
