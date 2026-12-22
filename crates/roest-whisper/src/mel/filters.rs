use crate::error::MelFilterError;

use super::FREQUENCIES;

/// The filter bank that comes with a model.
#[derive(Clone, Debug, PartialEq)]
pub struct MelFilters {
    bins: usize,
    weights: Vec<f32>,
}

impl MelFilters {
    /// Refuses a filter bank of the wrong shape, or with a weight that is negative or not finite.
    /// Whether it has as many bins as the encoder wants is for the loader to check.
    pub fn new(bins: usize, frequencies: usize, weights: Vec<f32>) -> Result<Self, MelFilterError> {
        if bins == 0
            || frequencies != FREQUENCIES
            || bins.checked_mul(frequencies) != Some(weights.len())
        {
            return Err(MelFilterError::Shape {
                bins,
                frequencies,
                weights: weights.len(),
            });
        }
        if let Some((index, &weight)) = weights
            .iter()
            .enumerate()
            .find(|(_, w)| !w.is_finite() || **w < 0.0)
        {
            return Err(MelFilterError::Weight { index, weight });
        }
        Ok(Self { bins, weights })
    }

    pub fn bins(&self) -> usize {
        self.bins
    }

    /// Flat weights in bin order, with `FFT_SIZE / 2 + 1` weights per bin.
    #[cfg(test)]
    pub fn weights(&self) -> &[f32] {
        &self.weights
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
        .as_chunks::<FREQUENCIES>()
        .0
        .iter()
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
