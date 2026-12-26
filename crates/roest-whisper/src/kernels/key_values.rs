//! A cache stores chunks of positions, one position for scalar kernels or
//! one line for vector kernels. Each chunk contains all heads in order.
//! Only the audio that the decoder reads can use reduced precision.

mod audio;
mod run;
mod shape;
#[cfg(test)]
mod tests;

pub use audio::{AudioCache, CacheFormat};
pub(crate) use audio::{AudioLayers, AudioWrite};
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

/// Memory that keys and values are written to.
trait Parts {
    /// One head of one chunk, which has `len` elements.
    fn part(&mut self, at: Elements, len: Elements) -> Head<'_>;
}

impl Parts for [f32] {
    fn part(&mut self, at: Elements, len: Elements) -> Head<'_> {
        Head::Floats(&mut self[at.0..][..len.0])
    }
}

trait Storage: Parts {
    fn initialize(&mut self, elements: Elements);

    #[cfg(test)]
    fn initialized(&self) -> Elements;
}

impl Parts for Buffer {
    fn part(&mut self, at: Elements, len: Elements) -> Head<'_> {
        self[..].part(at, len)
    }
}

impl Storage for Buffer {
    fn initialize(&mut self, elements: Elements) {
        self.grow(elements.0);
    }

    #[cfg(test)]
    fn initialized(&self) -> Elements {
        Elements(self.len())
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

    /// Hides everything from `first` on, for `count` new positions to take its place.
    fn begin(&mut self, first: usize, count: usize) -> Write<'_, S> {
        assert!(first <= self.len, "positions before {first} are missing");
        assert!(count <= self.capacity - first, "the cache is full");
        self.len = first;
        Write {
            next: first,
            end: first + count,
            cache: self,
        }
    }
}

/// The right to write a range of positions, and how far that has come. The cache does not show any of
/// them before [`Self::commit`], also if the writer unwinds or is forgotten.
///
/// Positions count only through the functions here, each of which writes every head of a position
/// or panics. So a commit has the whole range.
#[must_use]
struct Write<'a, S> {
    cache: &'a mut Cache<S>,
    /// The first position that is still missing.
    next: usize,
    end: usize,
}

impl<S: Storage> Write<'_, S> {
    /// Initializes what the next `count` positions need, and no more than that.
    fn reserve(&mut self, count: usize) {
        assert!(count <= self.end - self.next, "positions after the range");
        let end = self.next + count;
        #[cfg(test)]
        let used = self.cache.data.initialized();
        self.cache.data.initialize(self.cache.shape.size(end));
        #[cfg(test)]
        self.leave_stale(used, end);
    }

    /// Fills the chunks up to `end` with what an earlier use could have left there, where there was
    /// none and they would have zeros. What an earlier use did leave stays, so that a test can choose
    /// it. Padding after a value is not filled.
    #[cfg(test)]
    fn leave_stale(&mut self, used: Elements, end: usize) {
        let shape = self.cache.shape;
        let used = used.0 / shape.chunk().0 * shape.lanes();
        let mut row = vec![0.0; super::stacked::Kv(shape.state()).width()];
        for position in self.next.max(used)..shape.chunks(end) * shape.lanes() {
            super::unwritten(&mut row);
            shape.write(&mut self.cache.data, position, shape.split(&row));
        }
    }

    /// Writes the next positions. Each row is a key followed by its value.
    fn append(&mut self, rows: Rows<'_>) {
        self.reserve(rows.count());
        let shape = self.cache.shape;
        for i in 0..rows.count() {
            let heads = shape.split(rows.row(i));
            shape.write(&mut self.cache.data, self.next, heads);
            self.next += 1;
        }
    }

    /// Writes the next position, whose key and value come from `heads`.
    fn append_heads<'r>(&mut self, heads: impl Fn(usize) -> (&'r [f32], &'r [f32])) {
        self.reserve(1);
        let shape = self.cache.shape;
        shape.write(&mut self.cache.data, self.next, heads);
        self.next += 1;
    }

    fn is_complete(&self) -> bool {
        self.next == self.end
    }

    fn commit(self) {
        assert!(self.is_complete(), "positions are missing");
        self.cache.len = self.end;
    }
}

impl Write<'_, Buffer> {
    /// [`Self::append`] for the whole range at once, with a task for each chunk.
    fn append_chunks(&mut self, compute: &Compute, rows: Rows<'_>) {
        assert_eq!((self.next, self.end), (0, rows.count()));
        self.reserve(rows.count());
        let shape = self.cache.shape;
        let chunks = &mut self.cache.data[..shape.size(self.end).0];
        compute
            .pool()
            .for_each_chunk(chunks, shape.chunk().0, &|i, chunk| {
                let first = i * shape.lanes();
                for lane in 0..shape.lanes().min(rows.count() - first) {
                    shape.write(chunk, lane, shape.split(rows.row(first + lane)));
                }
            });
        self.next = self.end;
    }
}

impl Cache<Buffer> {
    fn store(&mut self, first: usize, rows: Rows<'_>) {
        let mut write = self.begin(first, rows.count());
        write.append(rows);
        write.commit();
    }

    fn row(&self, head: usize, position: usize) -> (&[f32], &[f32]) {
        assert!(position < self.len);
        self.shape.row(&self.data, head, position)
    }

    /// The first `positions`, in whole chunks. Lanes after them in the last chunk hold anything.
    fn source(&self, positions: usize) -> Source<'_> {
        assert!(positions <= self.len);
        Source::floats(self.shape, &self.data, positions)
    }

    /// All positions, in whole chunks of panels.
    fn lines(&self) -> &[Line] {
        &self.data.lines()[..self.shape.size(self.len).lines().0]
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
        assert!(col < shape.head_width && row.len() <= shape.head_width - col);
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
        // The exact extent, so that a row without room panics. The loops would stop short.
        let end = at + (row.len() - 1) * step + 1;
        match self {
            Self::Floats(data) if step == 1 => {
                data[at..end].copy_from_slice(row);
            }
            Self::Floats(data) => {
                for (to, &x) in data[at..end].iter_mut().step_by(step).zip(row) {
                    *to = x;
                }
            }
            Self::Rounded(data) => {
                for (to, &x) in data[at..end].iter_mut().step_by(step).zip(row) {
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
        assert_eq!([key.len(), value.len()], [shape.head_width; 2]);
        self.write(shape, lane, 0, true, key);
        self.write(shape, lane, 0, false, value);
    }
}

impl Shape {
    /// Writes every head of one position, whose key and value come from `heads`.
    fn write<'r>(
        self,
        data: &mut (impl Parts + ?Sized),
        position: usize,
        heads: impl Fn(usize) -> (&'r [f32], &'r [f32]),
    ) {
        let slot = self.slot(position);
        for head in 0..self.heads {
            let (key, value) = heads(head);
            data.part(self.head(head, slot), self.part())
                .pair(self, slot.lane, key, value);
        }
    }

    /// The key and the value of each head in a row that has them for the whole state.
    fn split<'r>(self, row: &'r [f32]) -> impl Fn(usize) -> (&'r [f32], &'r [f32]) {
        let (keys, values) = super::stacked::Kv(self.state()).split(row);
        let width = self.head_width;
        move |head| {
            let first = head * width;
            (&keys[first..][..width], &values[first..][..width])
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
        self.0.lines()
    }

    /// Replace the window. Each row is a key followed by its value.
    pub fn store(&mut self, compute: &Compute, rows: Rows<'_>) {
        let mut write = self.0.begin(0, rows.count());
        write.append_chunks(compute, rows);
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
        self.0.lines()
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
        let mut write = self.0.begin(self.len(), 1);
        write.append_heads(|head| table.row(head, row));
        write.commit();
    }
}

impl StepTable {
    pub(crate) fn capacity(&self) -> usize {
        self.0.capacity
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
    fn floats(shape: Shape, data: &'a Buffer, positions: usize) -> Self {
        let size = shape.size(positions);
        match shape.layout {
            Layout::Rows => Self::Rows(&data[..size.0]),
            Layout::Panels => Self::Floats(&data.lines()[..size.lines().0]),
        }
    }
}
