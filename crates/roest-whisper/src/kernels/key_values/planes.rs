//! Each decoder piece streams a range of key panels, then the same positions
//! in each value strip. Separate allocations let each grow without moving
//! the others, including when appending whole rows to a partial panel.

use super::*;

#[derive(Debug)]
pub(super) struct Planes<U> {
    capacity: usize,
    keys: Vec<U>,
    values: Vec<Vec<U>>,
}

/// Bind the visible chunks when the cache publishes its view, even if
/// storage still holds a longer window.
#[derive(Clone, Copy)]
pub(in crate::kernels) struct Heads<'a, U> {
    data: &'a [Planes<U>],
    chunks: usize,
    width: usize,
}

impl<'a, U> Heads<'a, U> {
    pub(super) fn new(data: &'a [Planes<U>], shape: Shape, positions: usize) -> Self {
        Self {
            data,
            chunks: shape.chunks(positions),
            width: shape.head_width,
        }
    }

    pub(in crate::kernels) fn head(&self, head: usize) -> View<'a, U> {
        let planes = &self.data[head];
        View {
            keys: &planes.keys[..self.chunks * self.width],
            values: &planes.values,
            positions: self.chunks * LINE,
            width: self.width,
        }
    }

    #[cfg(test)]
    pub(super) fn lines(&self) -> usize {
        (0..self.data.len())
            .map(|i| {
                let head = self.head(i);
                head.keys.len() + head.positions * head.values.len()
            })
            .sum()
    }
}

#[derive(Clone, Copy)]
pub(in crate::kernels) struct View<'a, U> {
    keys: &'a [U],
    values: &'a [Vec<U>],
    positions: usize,
    width: usize,
}

impl<'a, U> View<'a, U> {
    pub(in crate::kernels) fn keys(&self, position: usize) -> &'a [U] {
        let width = self.width;
        debug_assert!(position.is_multiple_of(LINE));
        &self.keys[position / LINE * width..][..width]
    }

    pub(in crate::kernels) fn strip(&self, strip: usize) -> &'a [U] {
        &self.values[strip][..self.positions]
    }
}

pub(super) trait Store: Copy + Default {
    fn pack(row: [f32; LINE]) -> Self;
    fn put(&mut self, lane: usize, x: f32);
}

impl Store for Line {
    fn pack(row: [f32; LINE]) -> Self {
        Self(row)
    }
    fn put(&mut self, lane: usize, x: f32) {
        self.0[lane] = x;
    }
}

impl Store for Bf16Line {
    fn pack(row: [f32; LINE]) -> Self {
        Self(std::array::from_fn(|i| {
            u32::from(Bf16::from(row[i]).0) << Self::SHIFT
                | u32::from(Bf16::from(row[i + LINE / 2]).0)
        }))
    }
    fn put(&mut self, lane: usize, x: f32) {
        self.set(lane, Bf16::from(x));
    }
}

impl<U: Store> Planes<U> {
    pub(super) fn new(shape: Shape, capacity: usize) -> Self {
        Self {
            capacity: shape.chunks(capacity),
            keys: Vec::new(),
            values: Vec::new(),
        }
    }

    // The head's worker reserves the planes on first use. Only the chunks
    // needed now are initialized, even for the first short preview.
    pub(super) fn grow(&mut self, shape: Shape, positions: usize) {
        let chunks = shape.chunks(positions);
        if self.values.is_empty() {
            self.keys.reserve_exact(self.capacity * shape.head_width);
            self.values = (0..shape.padded / LINE)
                .map(|_| Vec::with_capacity(self.capacity * LINE))
                .collect();
        }
        if self.keys.len() < chunks * shape.head_width {
            for strip in &mut self.values {
                strip.resize(chunks * LINE, U::default());
            }
            self.keys.resize(chunks * shape.head_width, U::default());
        }
    }

    #[cfg(test)]
    pub(super) fn initialized(&self) -> usize {
        (self.keys.len() + self.values.iter().map(Vec::len).sum::<usize>()) * LINE
    }

    /// Scatter for unusual widths and for appends that can begin inside a panel.
    pub(super) fn row(
        &mut self,
        shape: Shape,
        position: usize,
        col: usize,
        key: bool,
        row: &[f32],
    ) {
        assert!(col + row.len() <= shape.head_width);
        if key {
            let start = position / LINE * shape.head_width + col;
            for (line, &x) in self.keys[start..][..row.len()].iter_mut().zip(row) {
                line.put(position % LINE, x);
            }
        } else {
            for (i, &x) in row.iter().enumerate() {
                self.values[(col + i) / LINE][position].put((col + i) % LINE, x);
            }
        }
    }

    /// Whole lines, including the unused lanes of the last key panel.
    #[inline(always)]
    pub(super) fn tile<const N: usize>(
        &mut self,
        shape: Shape,
        first: usize,
        col: usize,
        key: bool,
        rows: &[[f32; N]; LINE],
    ) {
        if key {
            let start = first / LINE * shape.head_width + col;
            for (i, line) in self.keys[start..][..N].iter_mut().enumerate() {
                *line = U::pack(std::array::from_fn(|lane| rows[lane][i]));
            }
        } else {
            for i in (0..N).step_by(LINE) {
                let strip = &mut self.values[(col + i) / LINE];
                for (line, row) in strip[first..][..LINE].iter_mut().zip(rows) {
                    *line = U::pack(*row[i..].first_chunk().expect("whole strip"));
                }
            }
        }
    }
}

#[cfg(feature = "bench")]
impl Store for Adjacent {
    fn pack(row: [f32; LINE]) -> Self {
        Self(row.map(|x| Bf16::from(x).0))
    }
    fn put(&mut self, lane: usize, x: f32) {
        self.0[lane] = Bf16::from(x).0;
    }
}
