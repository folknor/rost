//! A cache stores chunks of positions, one position for scalar kernels or
//! one line for vector kernels. Each chunk contains all heads in order.
//! Only the audio that the decoder reads can use reduced precision.

mod audio;
mod run;
mod shape;
#[cfg(test)]
mod tests;

pub use audio::{AudioCache, CacheFormat};
pub use run::Run;
pub(super) use run::Seen;
use shape::Elements;
pub(super) use shape::Shape;

use super::buffer::{Bf16, Bf16Line, Buffer, LINE, Line, Lines};
use super::isa::Layout;
use super::{Compute, Rows};

/// Requested capacity in positions, with `state` values split evenly across heads.
#[derive(Clone, Copy, Debug)]
pub struct CacheShape {
    pub heads: usize,
    pub state: usize,
    pub capacity: usize,
}

#[derive(Debug)]
struct Cache<S> {
    shape: Shape,
    capacity: usize,
    len: usize,
    data: S,
}

trait Storage {
    fn initialize(&mut self, elements: Elements);
}

impl Storage for Buffer {
    fn initialize(&mut self, elements: Elements) {
        self.grow(elements.0);
    }
}

impl<S: Storage> Cache<S> {
    fn new(shape: Shape, capacity: usize, reserve: impl FnOnce(Elements) -> S) -> Self {
        assert!(capacity > 0);
        // Reserve the whole cache but only initialize chunks on first use.
        Self {
            shape,
            capacity,
            len: 0,
            data: reserve(shape.size(capacity)),
        }
    }

    fn begin(&mut self, first: usize, count: usize) -> Write<'_, S> {
        assert!(first <= self.len, "positions before {first} are missing");
        assert!(count <= self.capacity - first, "the cache is full");
        self.len = first;
        let end = first + count;
        self.data.initialize(self.shape.size(end));
        Write { cache: self, end }
    }
}

/// The suffix stays invisible if a writer unwinds. Only the operation
/// that owns the entire range can publish it, once and at its original end.
#[must_use]
struct Write<'a, S> {
    cache: &'a mut Cache<S>,
    end: usize,
}

impl<S> Write<'_, S> {
    fn commit(self) {
        self.cache.len = self.end;
    }
}

impl Cache<Buffer> {
    fn store(&mut self, first: usize, rows: Rows<'_>) {
        let shape = self.shape;
        let write = self.begin(first, rows.count());
        shape.store(&mut write.cache.data[..], first, rows);
        write.commit();
    }

    fn row(&self, head: usize, position: usize) -> (&[f32], &[f32]) {
        assert!(position < self.len);
        self.shape.row(&self.data, head, position)
    }
}

/// A single head of a chunk. Both the row scatter and the stacked
/// projection use these writers, including for padded heads.
enum Head<'a> {
    Floats(&'a mut [f32]),
    Rounded(&'a mut [f32]),
    Bf16(&'a mut [Bf16Line]),
}

impl Head<'_> {
    #[inline(always)]
    fn write(&mut self, shape: Shape, lane: usize, col: usize, key: bool, row: &[f32]) {
        if key {
            self.put(shape.key(lane, col), shape.lanes(), row);
        } else if shape.layout == Layout::Rows {
            self.put(shape.value(lane, col), 1, row);
        } else {
            // A projection can start or end partway through a strip.
            let mut col = col;
            let mut rest = row;
            while !rest.is_empty() {
                let n = rest.len().min(LINE - col % LINE);
                self.put(shape.value(lane, col), 1, &rest[..n]);
                col += n;
                rest = &rest[n..];
            }
        }
    }

    #[inline(always)]
    fn put(&mut self, at: usize, step: usize, row: &[f32]) {
        match self {
            Self::Floats(data) if step == 1 => {
                data[at..][..row.len()].copy_from_slice(row);
            }
            Self::Floats(data) => {
                for (to, &x) in data[at..].iter_mut().step_by(step).zip(row) {
                    *to = x;
                }
            }
            Self::Rounded(data) => {
                for (to, &x) in data[at..].iter_mut().step_by(step).zip(row) {
                    *to = f32::from(Bf16::from(x));
                }
            }
            Self::Bf16(data) => {
                for (i, &x) in row.iter().enumerate() {
                    let index = at + i * step;
                    data[index / LINE].set(index % LINE, Bf16::from(x));
                }
            }
        }
    }

    fn pair(&mut self, shape: Shape, lane: usize, key: &[f32], value: &[f32]) {
        self.write(shape, lane, 0, true, key);
        self.write(shape, lane, 0, false, value);
    }
}

impl Shape {
    fn store(self, data: &mut [f32], first: usize, rows: Rows<'_>) {
        self.scatter(first, rows, |at, lane, key, value| {
            Head::Floats(&mut data[at.0..][..self.part().0]).pair(self, lane, key, value);
        });
    }

    fn scatter(
        self,
        first: usize,
        rows: Rows<'_>,
        mut put: impl FnMut(Elements, usize, &[f32], &[f32]),
    ) {
        let kv = super::stacked::Kv(self.state());
        for i in 0..rows.count() {
            let slot = self.slot(first + i);
            let (keys, values) = kv.split(rows.row(i));
            let heads = keys
                .chunks_exact(self.head_width)
                .zip(values.chunks_exact(self.head_width));
            for (head, (key, value)) in heads.enumerate() {
                put(self.head(head, slot), slot.lane, key, value);
            }
        }
    }
}

/// Encoder self-attention replaces the entire window in parallel.
#[derive(Debug)]
pub struct WindowCache(Cache<Buffer>);

/// A decoder prefix or a complete panel shared by surviving beams.
#[derive(Debug)]
pub struct TextCache(Cache<Buffer>);

/// One row per beam, always directly addressable, even in vector searches.
#[derive(Debug)]
pub(crate) struct StepTable(Cache<Buffer>);

impl Compute {
    /// Reserve a window for encoder self-attention.
    pub fn window_cache(&self, request: CacheShape) -> WindowCache {
        let shape = Shape::new(self.isa().layout(), request.heads, request.state);
        WindowCache(Cache::new(shape, request.capacity, |n| {
            Buffer::reserved(n.0)
        }))
    }

    /// An empty prefix for up to `capacity` positions of `state` values each.
    pub fn text_cache(&self, request: CacheShape) -> TextCache {
        let shape = Shape::new(self.isa().layout(), request.heads, request.state);
        TextCache(Cache::new(shape, request.capacity, |n| {
            Buffer::reserved(n.0)
        }))
    }
}

impl WindowCache {
    pub(crate) fn fits(&self, compute: &Compute, request: CacheShape) -> bool {
        self.0.shape.fits(compute, request) && self.0.capacity >= request.capacity
    }

    pub(super) fn shape(&self) -> Shape {
        self.0.shape
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len
    }

    pub(super) fn lines(&self) -> &[Line] {
        self.0.data.lines()
    }

    /// Replace the window. Each row is a key followed by its value.
    pub fn store(&mut self, compute: &Compute, rows: Rows<'_>) {
        let shape = self.shape();
        let write = self.0.begin(0, rows.count());
        let size = shape.size(write.end);
        let data = &mut write.cache.data;
        let chunks = &mut data[..size.0];
        compute
            .pool()
            .for_each_chunk(chunks, shape.chunk().0, &|i, chunk| {
                let first = i * shape.lanes();
                let count = shape.lanes().min(rows.count() - first);
                shape.store(chunk, 0, rows.slice(first, count));
            });
        write.commit();
    }
}

impl TextCache {
    pub(crate) fn fits(&self, compute: &Compute, request: CacheShape) -> bool {
        self.0.shape.fits(compute, request) && self.capacity() == request.capacity
    }

    pub fn capacity(&self) -> usize {
        self.0.capacity
    }

    pub fn len(&self) -> usize {
        self.0.len
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        assert!(len <= self.len());
        self.0.len = len;
    }

    /// Replace everything from `first` on. Each row is a key followed by its value.
    pub fn store(&mut self, first: usize, rows: Rows<'_>) {
        self.0.store(first, rows);
    }

    pub(super) fn shape(&self) -> Shape {
        self.0.shape
    }

    pub(super) fn lines(&self) -> &[Line] {
        self.0.data.lines()
    }

    pub(crate) fn row(&self, head: usize, position: usize) -> (&[f32], &[f32]) {
        self.0.row(head, position)
    }

    pub(crate) fn panel(&self) -> Self {
        Self(Cache::new(self.shape(), super::HISTORY, |n| {
            Buffer::reserved(n.0)
        }))
    }

    pub(crate) fn step_table(&self, beams: usize) -> StepTable {
        let shape = Shape::new(Layout::Rows, self.shape().heads, self.shape().state());
        StepTable(Cache::new(shape, beams, |n| Buffer::reserved(n.0)))
    }

    pub(crate) fn append_row(&mut self, table: &StepTable, row: usize) {
        let shape = self.shape();
        let position = self.len();
        let write = self.0.begin(position, 1);
        let data = &mut write.cache.data;
        for head in 0..shape.heads {
            let (key, value) = table.row(head, row);
            let slot = shape.slot(position);
            let at = shape.head(head, slot);
            Head::Floats(&mut data[at.0..][..shape.part().0]).pair(shape, slot.lane, key, value);
        }
        write.commit();
    }
}

impl StepTable {
    pub(crate) fn capacity(&self) -> usize {
        self.0.capacity
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len
    }

    pub(crate) fn clear(&mut self) {
        self.0.len = 0;
    }

    pub(crate) fn store(&mut self, rows: Rows<'_>) {
        self.0.store(0, rows);
    }

    pub(crate) fn row(&self, head: usize, position: usize) -> (&[f32], &[f32]) {
        self.0.row(head, position)
    }
}

/// Read-only layouts. Only the panel layout has a precision choice.
#[derive(Clone, Copy)]
pub(super) enum Source<'a> {
    Rows(&'a [f32]),
    Floats(&'a [Line]),
    Bf16(&'a [Bf16Line]),
}

impl std::fmt::Debug for Source<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Source").finish_non_exhaustive()
    }
}

impl<'a> Source<'a> {
    fn floats(shape: Shape, data: &'a Buffer) -> Self {
        match shape.layout {
            Layout::Rows => Self::Rows(data),
            Layout::Panels => Self::Floats(data.lines()),
        }
    }
}
