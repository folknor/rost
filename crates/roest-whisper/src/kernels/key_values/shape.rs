use super::{Compute, LINE, Layout, Lines};

/// Storage counts and offsets have the same unit in either precision.
/// Only a whole number of lines can be reserved or addressed in bf16.
#[derive(Clone, Copy)]
pub(super) struct Elements(pub usize);

impl Elements {
    pub(super) fn lines(self) -> Lines {
        debug_assert!(self.0.is_multiple_of(LINE));
        Lines(self.0 / LINE)
    }
}

/// Coordinates of one position in this cache's layout.
#[derive(Clone, Copy)]
pub(super) struct Slot {
    pub chunk: usize,
    pub lane: usize,
}

/// One head in a chunk holds keys as `[head_width][lanes]`, then values as
/// `[strip][lane][column within strip]`. Attention reads a strip across
/// successive positions, so those lines are adjacent. The scalar layout
/// has one lane and keeps the unpadded value contiguous.
#[derive(Clone, Copy, Debug)]
pub(in crate::kernels) struct Shape {
    pub heads: usize,
    pub head_width: usize,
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
        let head_width = state / heads;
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
            head_width,
            padded: head_width.next_multiple_of(lanes),
            layout,
        }
    }

    pub(super) fn lanes(self) -> usize {
        self.layout.lanes()
    }

    pub(in crate::kernels) fn state(self) -> usize {
        self.heads * self.head_width
    }

    pub(in crate::kernels) fn attention_scale(self) -> f32 {
        // Model head widths are at most a few thousand.
        #[allow(clippy::cast_precision_loss)]
        let head_width = self.head_width as f32;
        1.0 / head_width.sqrt()
    }

    pub(super) fn part(self) -> Elements {
        Elements(self.lanes() * (self.head_width + self.padded))
    }

    pub(super) fn chunk(self) -> Elements {
        Elements(self.heads * self.part().0)
    }

    pub(super) fn chunks(self, positions: usize) -> usize {
        positions.div_ceil(self.lanes())
    }

    pub(super) fn size(self, positions: usize) -> Elements {
        Elements(
            self.chunks(positions)
                .checked_mul(self.chunk().0)
                .expect("a cache that cannot fit in memory"),
        )
    }

    pub(super) fn slot(self, position: usize) -> Slot {
        Slot {
            chunk: position / self.lanes(),
            lane: position % self.lanes(),
        }
    }

    pub(super) fn head(self, head: usize, slot: Slot) -> Elements {
        Elements(slot.chunk * self.chunk().0 + head * self.part().0)
    }

    pub(super) fn key(self, lane: usize, col: usize) -> usize {
        col * self.lanes() + lane
    }

    pub(super) fn value(self, lane: usize, col: usize) -> usize {
        let line = col / LINE * self.lanes() + lane;
        self.head_width * self.lanes() + line * LINE + col % LINE
    }

    pub(super) fn row(self, data: &[f32], head: usize, position: usize) -> (&[f32], &[f32]) {
        debug_assert_eq!(self.layout, Layout::Rows);
        let at = self.head(head, self.slot(position)).0;
        data[at..][..self.part().0].split_at(self.value(0, 0))
    }

    pub(in crate::kernels) fn chunk_lines(self) -> Lines {
        self.chunk().lines()
    }

    pub(in crate::kernels) fn chunk_line(self, position: usize) -> usize {
        debug_assert!(position.is_multiple_of(LINE));
        self.head(0, self.slot(position)).lines().0
    }

    pub(in crate::kernels) fn key_lines(
        self,
        head: usize,
        position: usize,
    ) -> std::ops::Range<usize> {
        debug_assert!(position.is_multiple_of(LINE));
        let start = self.head(head, self.slot(position)).lines().0;
        start..start + self.head_width
    }

    pub(in crate::kernels) fn value_line(
        self,
        head: usize,
        position: usize,
        strip: usize,
    ) -> usize {
        let slot = self.slot(position);
        Elements(self.head(head, slot).0 + self.value(slot.lane, strip * LINE))
            .lines()
            .0
    }

    pub(in crate::kernels) fn accepts(self, compute: &Compute) -> bool {
        self.layout == compute.isa().layout()
    }

    pub(super) fn fits(self, compute: &Compute, request: super::CacheShape) -> bool {
        self.accepts(compute) && self.heads == request.heads && self.state() == request.state
    }
}
