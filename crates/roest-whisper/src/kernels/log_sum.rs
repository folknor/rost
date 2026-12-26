//! The logarithm of a sum of exponentials. A caller that only sees a piece of a row at a time takes
//! the [`Mass`] of each piece, and adds those up.

use super::simd::LANES;
use super::{Isa, micro};

/// The weight of some scores. It is one part of a sum, so where a row is cut into parts is part of
/// how the sum is rounded, and has to follow from the row alone.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mass {
    /// The highest score. Negative infinity if nothing is a number or all of it is masked, which the
    /// sum tells apart.
    pub(crate) max: f32,
    /// `e^(x - origin(max))` over all of them. Not a number if one of them is not, or is infinite.
    sum: f64,
}

/// Keep the correction separate. Even in f64, adding ln(2) to a large enough
/// common score would make two tied tokens each appear certain.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LogMass {
    unit: f32,
    relative: f64,
}

impl From<Mass> for LogMass {
    fn from(mass: Mass) -> Self {
        Self {
            unit: origin(mass.max),
            relative: mass.sum.ln(),
        }
    }
}

impl LogMass {
    /// Adds the parts up in their order. Nothing here is rounded to `f32`: each part comes with one
    /// rounding of its powers, and moving it to the common origin adds none that counts.
    pub(crate) fn of(parts: impl Iterator<Item = Mass> + Clone) -> Self {
        let max = parts
            .clone()
            .fold(f32::NEG_INFINITY, |max, part| max.max(part.max));
        let to = f64::from(origin(max));
        let sum = parts
            .map(|part| part.sum * (f64::from(origin(part.max)) - to).exp())
            .sum();
        Self::from(Mass { max, sum })
    }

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

    /// The mass of a row that is not cut.
    pub(crate) fn log_mass(self, x: &[f32]) -> LogMass {
        self.mass(x).into()
    }

    /// Negative infinity contributes nothing. NaN and positive infinity invalidate the sum.
    pub(crate) fn mass(self, x: &[f32]) -> Mass {
        match self {
            Self::Scalar => {
                let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let unit = origin(max);
                let sum = x.iter().map(|&x| f64::from((x - unit).exp())).sum();
                Mass { max, sum }
            }
            Self::Vector(isa) => {
                let max = micro::highest(isa, x);
                let mut lanes = [0.0; LANES];
                micro::add_powers(isa, x, origin(max), &mut lanes);
                Mass {
                    max,
                    sum: lanes.iter().sum(),
                }
            }
        }
    }
}

/// Use a finite origin even for a fully masked row. Its sum is zero,
/// while a row of NaNs still propagates NaN through the exponentials.
fn origin(max: f32) -> f32 {
    // Adding zero makes a negative zero positive. Which of the two a maximum returns depends on the
    // order it saw them in.
    max.max(f32::MIN) + 0.0
}
