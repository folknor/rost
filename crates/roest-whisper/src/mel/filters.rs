use crate::error::{Error, Result};

use super::FREQUENCIES;

/// The filter bank that comes with a model.
#[derive(Clone, Debug, PartialEq)]
pub struct MelFilters {
    pub bins: usize,
    /// Frequencies per bin: `FFT_SIZE / 2 + 1`.
    pub frequencies: usize,
    /// `[bins][frequencies]`
    pub weights: Vec<f32>,
}

impl MelFilters {
    /// Refuses a filter bank of the wrong shape, or with a weight that is negative or not finite.
    /// Whether it has as many bins as the encoder wants is for the loader to check.
    pub fn validate(&self) -> Result<()> {
        if self.bins == 0
            || self.frequencies != FREQUENCIES
            || self.bins.checked_mul(self.frequencies) != Some(self.weights.len())
        {
            return Err(Error::Model(format!(
                "{} mel filter weights for {} bins of {} frequencies",
                self.weights.len(),
                self.bins,
                self.frequencies
            )));
        }
        if let Some(weight) = self.weights.iter().find(|w| !w.is_finite() || **w < 0.0) {
            return Err(Error::Model(format!("mel filter weight {weight}")));
        }
        Ok(())
    }
}

/// The frequencies that count for one mel bin.
pub(super) struct Filter<'a> {
    first: usize,
    weights: &'a [f32],
}

impl Filter<'_> {
    pub(super) fn energy(&self, power: &[f64; FREQUENCIES]) -> f64 {
        self.weights
            .iter()
            .zip(&power[self.first..])
            .map(|(&weight, power)| f64::from(weight) * power)
            .sum()
    }
}

/// The filters without the zeros around them, which are nearly all of the matrix.
pub(super) fn sparse(filters: &MelFilters) -> Vec<Filter<'_>> {
    filters
        .weights
        .chunks_exact(filters.frequencies)
        .map(|weights| {
            let first = weights.iter().position(|&w| w > 0.0).unwrap_or(0);
            let end = weights.iter().rposition(|&w| w > 0.0).map_or(0, |i| i + 1);
            Filter {
                first,
                weights: &weights[first..end],
            }
        })
        .collect()
}
