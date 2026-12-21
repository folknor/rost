#![deny(clippy::print_stdout)]

use crate::embedding::{EMBEDDING_DIM, Embedding};

pub(crate) const MAX_DISTANCE: f32 = 2.0;

pub(crate) fn valid_threshold(value: f32) -> bool {
    (0.0..=MAX_DISTANCE).contains(&value)
}

/// Cosine distance between two embedding vectors: 1.0 - cosine_similarity.
/// Returns a value in [0.0, 2.0].
fn cosine_distance(a: &[f32; EMBEDDING_DIM], b: &[f32; EMBEDDING_DIM]) -> f32 {
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for i in 0..EMBEDDING_DIM {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if !denom.is_finite() || denom < 1e-10 {
        // Zero-vector or non-finite input: treat as orthogonal. Returning NaN
        // would propagate through the cost matrix and silently kill detection
        // (every `best_dist < threshold` comparison becomes false).
        return 1.0;
    }
    let sim = dot / denom;
    if !sim.is_finite() {
        return 1.0;
    }
    1.0 - sim.clamp(-1.0, 1.0)
}

/// Compute the DTW distance between two sequences of embeddings.
/// Returns the total path cost divided by the longer sequence length.
pub fn dtw_distance(seq_a: &[[f32; EMBEDDING_DIM]], seq_b: &[[f32; EMBEDDING_DIM]]) -> f32 {
    let n = seq_a.len();
    let m = seq_b.len();
    if n == 0 || m == 0 {
        return f32::INFINITY;
    }

    // Cost matrix
    let mut cost = vec![vec![f32::INFINITY; m]; n];
    cost[0][0] = cosine_distance(&seq_a[0], &seq_b[0]);

    // First column
    for i in 1..n {
        cost[i][0] = cost[i - 1][0] + cosine_distance(&seq_a[i], &seq_b[0]);
    }
    // First row
    for j in 1..m {
        cost[0][j] = cost[0][j - 1] + cosine_distance(&seq_a[0], &seq_b[j]);
    }
    // Fill
    for i in 1..n {
        for j in 1..m {
            let d = cosine_distance(&seq_a[i], &seq_b[j]);
            cost[i][j] = d + cost[i - 1][j].min(cost[i][j - 1]).min(cost[i - 1][j - 1]);
        }
    }

    // Normalize by max(n, m), the minimum possible diagonal-heavy path length.
    // Using n + m - 1 (the longest possible path) under-weights diagonal
    // matches and makes distances incomparable across different (n, m) pairs,
    // which detect.rs relies on when sweeping query window sizes.
    let path_len = n.max(m) as f32;
    cost[n - 1][m - 1] / path_len
}

/// Allow three embeddings (240 ms) of variation in either direction.
const LENGTH_SLACK: usize = 3;

pub struct Matcher<'a> {
    templates: Vec<&'a [Embedding]>,
    min_len: usize,
    max_len: usize,
}

impl<'a> Matcher<'a> {
    pub fn new(templates: impl Iterator<Item = &'a [Embedding]>) -> Option<Self> {
        let templates: Vec<_> = templates.collect();
        let min_len = templates.iter().map(|template| template.len()).min()?;
        let max_len = templates.iter().map(|template| template.len()).max()?;
        Some(Self {
            templates,
            min_len: min_len.saturating_sub(LENGTH_SLACK).max(1),
            max_len: max_len + LENGTH_SLACK,
        })
    }

    pub fn window_capacity(&self) -> usize {
        self.max_len
    }

    /// Score the candidate suffixes ending at the latest embedding.
    pub fn distance(&self, window: &[Embedding]) -> Option<f32> {
        let end = window.len();
        let max_len = end.min(self.max_len);
        if max_len < self.min_len {
            return None;
        }

        let mut best = f32::INFINITY;
        for len in self.min_len..=max_len {
            for template in &self.templates {
                best = best.min(dtw_distance(&window[end - len..], template));
            }
        }
        Some(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_embedding(val: f32) -> [f32; EMBEDDING_DIM] {
        [val; EMBEDDING_DIM]
    }

    #[test]
    fn identical_sequences_have_zero_distance() {
        let seq = vec![
            make_embedding(1.0),
            make_embedding(2.0),
            make_embedding(3.0),
        ];
        let dist = dtw_distance(&seq, &seq);
        assert!(dist < 1e-6, "Expected ~0, got {dist}");
    }

    #[test]
    fn identical_embeddings_do_not_have_negative_distance() {
        let mut embedding = make_embedding(0.0);
        embedding[..2].fill(1.0);
        // The product of the rounded norms is slightly less than the dot product.
        assert_eq!(dtw_distance(&[embedding], &[embedding]), 0.0);
    }

    #[test]
    fn different_sequences_have_positive_distance() {
        let a = vec![make_embedding(1.0), make_embedding(2.0)];
        let b = vec![make_embedding(-1.0), make_embedding(-2.0)];
        let dist = dtw_distance(&a, &b);
        assert!(dist > 0.0, "Expected > 0, got {dist}");
    }

    #[test]
    fn best_match_picks_closest_template() -> anyhow::Result<()> {
        let query = vec![make_embedding(1.0), make_embedding(1.0)];
        let close = vec![make_embedding(1.0), make_embedding(1.1)];
        let far = vec![make_embedding(-1.0), make_embedding(-1.0)];
        let templates = [far, close];
        let matcher = Matcher::new(templates.iter().map(Vec::as_slice))
            .ok_or_else(|| anyhow::anyhow!("Missing templates"))?;
        let dist = matcher
            .distance(&query)
            .ok_or_else(|| anyhow::anyhow!("Query too short"))?;
        assert!(dist < 0.1, "Expected small distance, got {dist}");
        Ok(())
    }

    #[test]
    fn empty_sequences_return_infinity() {
        let empty: Vec<[f32; EMBEDDING_DIM]> = vec![];
        let seq = vec![make_embedding(1.0)];
        assert!(dtw_distance(&empty, &seq).is_infinite());
        assert!(dtw_distance(&seq, &empty).is_infinite());
    }
}
