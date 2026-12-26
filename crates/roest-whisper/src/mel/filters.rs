use std::ops::Range;
use std::sync::Arc;

use crate::error::MelFilterError;

use super::FREQUENCIES;

/// The filter bank that comes with a model.
#[derive(Clone, Debug)]
pub struct MelFilters {
    bins: usize,
    weights: Arc<[f32]>,
    spans: Arc<[Range<usize>]>,
}

impl PartialEq for MelFilters {
    fn eq(&self, other: &Self) -> bool {
        // A cached prefix shares the model's immutable, finite weights. Two
        // separately loaded models can still have the same filter bank.
        self.bins == other.bins
            && (Arc::ptr_eq(&self.weights, &other.weights) || self.weights == other.weights)
    }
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
        // Find the nonzero spans once. Even a two-frame edge needs every bin.
        let spans = weights
            .as_chunks::<FREQUENCIES>()
            .0
            .iter()
            .map(|row| {
                let first = row.iter().position(|&w| w > 0.0).unwrap_or(0);
                let end = row.iter().rposition(|&w| w > 0.0).map_or(0, |i| i + 1);
                first..end
            })
            .collect();
        Ok(Self {
            bins,
            spans,
            weights: weights.into(),
        })
    }

    pub fn bins(&self) -> usize {
        self.bins
    }

    /// Flat weights in bin order, with `FFT_SIZE / 2 + 1` weights per bin.
    pub(crate) fn weights(&self) -> &[f32] {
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
        .zip(filters.spans.iter())
        .map(|(weights, span)| Filter {
            first: span.start,
            weights: &weights[span.clone()],
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_filters_share_weights_and_match_an_identical_reload() {
        let bank = |weight| {
            MelFilters::new(1, FREQUENCIES, vec![weight; FREQUENCIES]).expect("valid filters")
        };
        let model = bank(0.5);
        let cached = model.clone();
        assert!(Arc::ptr_eq(&model.weights, &cached.weights));
        assert_eq!(cached, bank(0.5));
        assert_ne!(cached, bank(0.25));
    }
}
