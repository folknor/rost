use super::{Compute, LINE, Layout};

/// One head in a chunk holds keys as `[width][lanes]`, then values as
/// `[lanes][padded]`. Offsets within a head count elements, regardless of
/// precision. A packed key column and a value strip each occupy one line.
#[derive(Clone, Copy, Debug)]
pub(in crate::kernels) struct Shape {
    pub heads: usize,
    pub width: usize,
    pub padded: usize,
    pub(super) layout: Layout,
}

impl Layout {
    fn lanes(self) -> usize {
        match self {
            Self::Rows => 1,
            Self::Panels => LINE,
        }
    }
}

impl Shape {
    pub(super) fn new(layout: Layout, heads: usize, state: usize) -> Self {
        assert!(heads > 0 && state > 0 && state.is_multiple_of(heads));
        let width = state / heads;
        let lanes = layout.lanes();
        // Bound both halves of a chunk as if both had padding.
        assert!(
            heads
                .checked_mul(lanes)
                .and_then(|n| state.checked_add(n))
                .and_then(|n| n.checked_mul(2 * lanes))
                .is_some(),
            "a cache that cannot fit in memory"
        );
        Self {
            heads,
            width,
            padded: width.next_multiple_of(lanes),
            layout,
        }
    }

    pub(super) fn lanes(self) -> usize {
        self.layout.lanes()
    }

    pub(in crate::kernels) fn state(self) -> usize {
        self.heads * self.width
    }

    pub(in crate::kernels) fn attention_scale(self) -> f32 {
        // Model head widths are at most a few thousand.
        #[allow(clippy::cast_precision_loss)]
        let width = self.width as f32;
        1.0 / width.sqrt()
    }

    pub(super) fn part(self) -> usize {
        self.lanes() * (self.width + self.padded)
    }

    pub(super) fn chunk(self) -> usize {
        self.heads * self.part()
    }

    pub(super) fn size(self, positions: usize) -> usize {
        positions
            .div_ceil(self.lanes())
            .checked_mul(self.chunk())
            .expect("a cache that cannot fit in memory")
    }

    pub(super) fn head(self, head: usize, position: usize) -> usize {
        position / self.lanes() * self.chunk() + head * self.part()
    }

    pub(super) fn key(self, lane: usize, col: usize) -> usize {
        col * self.lanes() + lane
    }

    pub(super) fn value(self, lane: usize, col: usize) -> usize {
        self.width * self.lanes() + lane * self.padded + col
    }

    pub(super) fn row(self, data: &[f32], head: usize, position: usize) -> (&[f32], &[f32]) {
        debug_assert_eq!(self.layout, Layout::Rows);
        let at = self.head(head, position);
        data[at..][..self.part()].split_at(self.value(0, 0))
    }

    pub(super) fn part_lines(self) -> usize {
        debug_assert_eq!(self.layout, Layout::Panels);
        self.part() / LINE
    }

    pub(in crate::kernels) fn chunk_lines(self) -> usize {
        self.heads * self.part_lines()
    }

    pub(in crate::kernels) fn value_stride(self) -> usize {
        self.padded / LINE
    }

    pub(in crate::kernels) fn chunk_line(self, position: usize) -> usize {
        debug_assert!(position.is_multiple_of(LINE));
        self.head(0, position) / LINE
    }

    pub(in crate::kernels) fn key_lines(
        self,
        head: usize,
        position: usize,
    ) -> std::ops::Range<usize> {
        debug_assert!(position.is_multiple_of(LINE));
        let start = self.head(head, position) / LINE;
        start..start + self.width
    }

    pub(in crate::kernels) fn value_line(
        self,
        head: usize,
        position: usize,
        strip: usize,
    ) -> usize {
        (self.head(head, position) + self.value(position % LINE, strip * LINE)) / LINE
    }

    pub(in crate::kernels) fn accepts(self, compute: &Compute) -> bool {
        self.layout == compute.isa().layout()
    }

    pub(super) fn fits(self, compute: &Compute, heads: usize, state: usize) -> bool {
        self.accepts(compute) && self.heads == heads && self.state() == state
    }
}
