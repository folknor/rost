//! Views of the stacked projections in the model. Offsets are in output
//! columns, whether a product writes dense rows or goes straight to a cache.

use super::Rows;
use super::key_values::Shape;

/// Biases and column order of the stacked projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Projection {
    Query,
    Key,
    Value,
}

impl Projection {
    pub(crate) const KV: [Self; 2] = [Self::Key, Self::Value];
    pub(crate) const QKV: [Self; 3] = [Self::Query, Self::KV[0], Self::KV[1]];

    pub(crate) fn has_bias(self) -> bool {
        self != Self::Key
    }
}

// The views below split after the first role in each stack.
const _: () = {
    assert!(matches!(
        Projection::QKV,
        [Projection::Query, Projection::Key, Projection::Value]
    ));
};

/// Self-attention projects all three matrices at once. The two views
/// retain the product's row stride so the encoder can use them in place.
pub struct Qkv<'a> {
    pub queries: Rows<'a>,
    pub keys_values: Rows<'a>,
}

impl<'a> Qkv<'a> {
    pub fn width(state: usize) -> usize {
        Projection::QKV.len() * state
    }

    pub fn new(data: &'a [f32], state: usize) -> Self {
        let rows = Rows::dense(data, Self::width(state));
        Self {
            queries: rows.columns(0, state),
            keys_values: rows.columns(state, Kv(state).width()),
        }
    }
}

/// One key followed by one value, each spanning the full state.
/// An audio projection concatenates one such pair per decoder layer.
#[derive(Clone, Copy)]
pub(crate) struct Kv(pub usize);

impl Kv {
    pub(crate) fn width(self) -> usize {
        Projection::KV.len() * self.0
    }

    pub(super) fn split(self, row: &[f32]) -> (&[f32], &[f32]) {
        assert_eq!(row.len(), self.width());
        row.split_at(self.0)
    }

    fn first(self, layer: usize) -> usize {
        layer * self.width()
    }

    pub(super) fn layer(self, rows: Rows<'_>, layer: usize) -> Rows<'_> {
        rows.columns(self.first(layer), self.width())
    }

    pub(super) fn head(self, shape: Shape, layer: usize, head: usize) -> (usize, usize) {
        assert_eq!(shape.state(), self.0);
        assert!(head < shape.heads);
        let key = self.first(layer) + head * shape.head_width;
        (key, key + self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qkv_views_keep_the_stride_and_the_order_of_each_row() {
        let data: Vec<_> = (0..12u8).map(f32::from).collect();
        let qkv = Qkv::new(&data, 2);
        for i in 0..2 {
            let expected = &data[i * 6..];
            let (key, value) = Kv(2).split(qkv.keys_values.row(i));
            assert_eq!(qkv.queries.row(i), &expected[..2]);
            assert_eq!(key, &expected[2..4]);
            assert_eq!(value, &expected[4..6]);
        }
    }
}
