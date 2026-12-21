use super::buffer::{Buffer, Half, LINE, Line, from_half, to_half};
use super::isa::Layout;
use super::{Compute, Rows};

/// How a cache keeps its keys and values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Format {
    #[default]
    F32,
    /// Rounded to the upper 16 bits of their `f32`, bfloat16, to halve what attention reads. The
    /// vector kernels keep them so, and widen them back exactly as they read; the scalar kernels keep
    /// the rounded values as `f32`. Every kernel sees the same values, and the arithmetic on them is
    /// as with [`Format::F32`].
    ///
    /// Meant for the keys and values of the audio, which every step of the decoder reads in full.
    Bf16,
}

/// The keys and values that attention looks at: those of one layer for one text, or for the audio.
///
/// It knows how many positions have been written, and attention cannot look past them.
///
/// Positions are kept in chunks: one by one for the scalar kernels, and 16 side by side for the
/// others. A chunk is contiguous, so threads can write different ones at the same time.
#[derive(Debug)]
pub struct KeyValues {
    shape: Shape,
    capacity: usize,
    len: usize,
    /// How far the open write in [`Self::parts`] reaches: [`Self::finish`] may count no more.
    prepared: usize,
    /// `[capacity / lanes][heads]`, each first keys as `[width][lanes]`, then values as
    /// `[lanes][padded]`. Room for all of it is reserved when the cache is made, but only the chunks
    /// up to the furthest ever written are initialized, so a cache costs what it is used for. They stay
    /// initialized when the cache is cleared and used again; what lies past the length is stale.
    data: Data,
}

#[derive(Debug)]
enum Data {
    Floats(Buffer),
    /// The same layout in lines of [`Half`], for 16 positions side by side.
    Halves(Vec<Half>),
}

/// The lines of a cache, for the vector kernels.
pub(super) enum Lines<'a> {
    Floats(&'a [Line]),
    Halves(&'a [Half]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    format: Format,
    heads: usize,
    /// Values per position and head.
    width: usize,
    /// `width` filled up to a multiple of `lanes`.
    padded: usize,
    layout: Layout,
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
    fn lanes(self) -> usize {
        self.layout.lanes()
    }

    fn state(self) -> usize {
        self.heads * self.width
    }

    /// Floats of one head in a chunk.
    fn part(self) -> usize {
        self.lanes() * (self.width + self.padded)
    }

    fn chunk(self) -> usize {
        self.heads * self.part()
    }

    /// Where the values begin among the floats of one head.
    fn values(self) -> usize {
        self.lanes() * self.width
    }

    /// Lines of one head in a chunk, for 16 positions side by side.
    fn part_lines(self) -> usize {
        self.part() / LINE
    }

    fn write_head(self, part: &mut [f32], lane: usize, key: &[f32], value: &[f32]) {
        let (keys, values) = part.split_at_mut(self.values());
        let to = &mut values[lane * self.padded..][..self.width];
        if self.format == Format::F32 {
            if self.layout == Layout::Rows {
                keys.copy_from_slice(key);
            } else {
                for (to, &from) in keys[lane..].iter_mut().step_by(self.lanes()).zip(key) {
                    *to = from;
                }
            }
            to.copy_from_slice(value);
        } else {
            // Only the scalar layout keeps rounded values as floats.
            for (to, &from) in keys.iter_mut().zip(key) {
                *to = self.keep(from);
            }
            for (to, &from) in to.iter_mut().zip(value) {
                *to = self.keep(from);
            }
        }
    }

    /// What a value becomes when it is stored.
    fn keep(self, x: f32) -> f32 {
        match self.format {
            Format::F32 => x,
            Format::Bf16 => from_half(to_half(x)),
        }
    }
}

impl Compute {
    pub(crate) fn accepts(&self, cache: &KeyValues) -> bool {
        cache.shape.layout == self.isa().layout()
    }

    /// An empty cache for `capacity` positions of `state` values, split over `heads` heads.
    pub fn key_values(&self, heads: usize, state: usize, capacity: usize) -> KeyValues {
        self.key_values_with_format(heads, state, capacity, Format::F32)
    }

    /// The same, keeping the keys and values as `format` says.
    pub fn key_values_with_format(
        &self,
        heads: usize,
        state: usize,
        capacity: usize,
        format: Format,
    ) -> KeyValues {
        KeyValues::new(self.isa().layout(), heads, state, capacity, format)
    }
}

impl KeyValues {
    fn new(layout: Layout, heads: usize, state: usize, capacity: usize, format: Format) -> Self {
        assert!(heads > 0 && state > 0 && state.is_multiple_of(heads) && capacity > 0);
        let lanes = layout.lanes();
        // As if every head were padded on both sides, so that nothing below can wrap.
        let most = heads
            .checked_mul(lanes)
            .and_then(|padding| padding.checked_add(state))
            .and_then(|state| state.checked_mul(2 * lanes))
            .and_then(|chunk| chunk.checked_mul(capacity.div_ceil(lanes)));
        assert!(most.is_some(), "a cache that cannot fit in memory");
        let width = state / heads;
        let shape = Shape {
            format,
            heads,
            width,
            padded: width.next_multiple_of(lanes),
            layout,
        };
        let size = capacity.div_ceil(lanes) * shape.chunk();
        let data = if format == Format::Bf16 && layout == Layout::Panels {
            Data::Halves(Vec::with_capacity(size / LINE))
        } else {
            Data::Floats(Buffer::reserved(size))
        };
        Self {
            shape,
            capacity,
            len: 0,
            prepared: 0,
            data,
        }
    }

    /// Initializes the chunks up to the one that holds position `end - 1`, if they are not yet.
    fn grow(&mut self, end: usize) {
        let chunks = end.div_ceil(self.shape.lanes());
        match &mut self.data {
            // A chunk of the scalar kernels is not whole lines, so the floats are counted in all.
            Data::Floats(data) => data.grow(chunks * self.shape.chunk()),
            Data::Halves(data) => {
                let lines = chunks * self.shape.chunk() / LINE;
                if data.len() < lines {
                    // Within what was reserved, so nothing moves.
                    data.resize(lines, Half::default());
                }
            }
        }
    }

    pub fn format(&self) -> Format {
        self.shape.format
    }

    pub fn heads(&self) -> usize {
        self.shape.heads
    }

    /// Values per position over all heads.
    pub fn state(&self) -> usize {
        self.shape.state()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Positions that have been written, from the first on.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Forgets every position.
    pub fn clear(&mut self) {
        self.len = 0;
        self.prepared = 0;
    }

    /// Writes positions from `first` on, and forgets any after them. Each row is the `state` values
    /// of the key, then those of the value.
    pub fn store(&mut self, first: usize, rows: Rows<'_>) {
        let mut done = 0;
        for part in self.parts(first, rows.count()) {
            let count = part.count();
            part.write(rows.slice(done, count));
            done += count;
        }
        self.finish(first + rows.count());
    }

    /// The places of `count` positions from `first` on, in order. This forgets them and any after
    /// them. Once all parts are written, [`Self::finish`] makes the positions count.
    pub(crate) fn parts(
        &mut self,
        first: usize,
        count: usize,
    ) -> impl Iterator<Item = Part<'_>> + use<'_> {
        assert!(first <= self.len, "positions before {first} are missing");
        assert!(count <= self.capacity - first, "the cache is full");
        self.len = first;
        let (shape, end) = (self.shape, first + count);
        self.prepared = end;
        self.grow(end);
        let begin = first / shape.lanes();
        let after = if count == 0 {
            begin
        } else {
            end.div_ceil(shape.lanes())
        };
        let (floats, halves): (&mut [f32], &mut [Half]) = match &mut self.data {
            Data::Floats(data) => (data, &mut []),
            Data::Halves(data) => (&mut [], data),
        };
        let chunks = floats
            .chunks_exact_mut(shape.chunk())
            .map(PartData::Floats)
            .chain(
                halves
                    .chunks_exact_mut(shape.chunk().div_ceil(LINE))
                    .map(PartData::Halves),
            );
        (begin..after)
            .zip(chunks.skip(begin))
            .map(move |(i, data)| {
                let start = i * shape.lanes();
                Part {
                    shape,
                    data,
                    first: first.max(start) - start,
                    end: end.min(start + shape.lanes()) - start,
                }
            })
    }

    /// Scatter directly into the chunk slices. The pool splits them
    /// before the write so there is no per-layer list of destinations.
    pub(super) fn store_window(&mut self, pool: &crate::pool::Pool, rows: Rows<'_>) {
        let shape = self.shape;
        let count = rows.count();
        // Prepare exactly this write, as for a sequential store.
        drop(self.parts(0, count));
        let write = |i: usize, data: PartData<'_>| {
            let first = i * shape.lanes();
            let end = shape.lanes().min(count - first);
            Part {
                shape,
                first: 0,
                end,
                data,
            }
            .write(rows.slice(first, end));
        };
        let chunks = count.div_ceil(shape.lanes());
        match &mut self.data {
            Data::Floats(data) => {
                let size = shape.chunk();
                pool.for_each_chunk(&mut data[..chunks * size], size, &|i, data| {
                    write(i, PartData::Floats(data));
                });
            }
            Data::Halves(data) => {
                let size = shape.chunk() / LINE;
                pool.for_each_chunk(&mut data[..chunks * size], size, &|i, data| {
                    write(i, PartData::Halves(data));
                });
            }
        }
        self.finish(count);
    }

    /// A stacked product owns each head across all positions. Split
    /// the prepared chunks once, before the pool takes the heads.
    pub(super) fn audio_heads(&mut self, count: usize) -> Vec<AudioHead<'_>> {
        let shape = self.shape;
        assert_eq!(shape.lanes(), LINE);
        let mut heads: Vec<_> = (0..shape.heads)
            .map(|_| AudioHead {
                width: shape.width,
                chunks: Vec::with_capacity(count.div_ceil(LINE)),
            })
            .collect();
        for part in self.parts(0, count) {
            match part.data {
                PartData::Floats(data) => {
                    for (head, chunk) in heads.iter_mut().zip(data.chunks_exact_mut(shape.part())) {
                        head.chunks.push(PartData::Floats(chunk));
                    }
                }
                PartData::Halves(data) => {
                    for (head, chunk) in heads
                        .iter_mut()
                        .zip(data.chunks_exact_mut(shape.part_lines()))
                    {
                        head.chunks.push(PartData::Halves(chunk));
                    }
                }
            }
        }
        heads
    }

    /// Says that the first `len` positions are written.
    pub(crate) fn finish(&mut self, len: usize) {
        assert!(
            (self.len..=self.prepared).contains(&len),
            "positions that no part was handed out for"
        );
        // The write is over: what it did not reach cannot be counted later.
        self.len = len;
        self.prepared = len;
    }

    /// Becomes the first `len` positions of `other`, given that the first `same` already are.
    pub fn copy_from(&mut self, other: &Self, same: usize, len: usize) {
        assert_eq!(self.shape, other.shape);
        assert!(same <= self.len && same <= len && len <= other.len && len <= self.capacity);
        let shape = self.shape;
        let chunks = len.div_ceil(shape.lanes());
        self.grow(len);
        // The positions of chunk `i` to copy, if any.
        let range = |i: usize| {
            let start = i * shape.lanes();
            (same < start + shape.lanes())
                .then(|| same.max(start) - start..len.min(start + shape.lanes()) - start)
        };
        match (&mut self.data, &other.data) {
            (Data::Floats(to), Data::Floats(from)) => {
                let from = from.chunks_exact(shape.chunk());
                let pairs = to.chunks_exact_mut(shape.chunk()).zip(from);
                for (i, (to, from)) in pairs.enumerate().take(chunks) {
                    let Some(range) = range(i) else { continue };
                    let heads = from.chunks_exact(shape.part());
                    for (to, from) in to.chunks_exact_mut(shape.part()).zip(heads) {
                        let (to_keys, to_values) = to.split_at_mut(shape.values());
                        let (from_keys, from_values) = from.split_at(shape.values());
                        let keys = from_keys.chunks_exact(shape.lanes());
                        for (to, from) in to_keys.chunks_exact_mut(shape.lanes()).zip(keys) {
                            to[range.clone()].copy_from_slice(&from[range.clone()]);
                        }
                        let values = range.start * shape.padded..range.end * shape.padded;
                        to_values[values.clone()].copy_from_slice(&from_values[values]);
                    }
                }
            }
            (Data::Halves(to), Data::Halves(from)) => {
                let lines = shape.chunk() / LINE;
                let from = from.chunks_exact(lines);
                let pairs = to.chunks_exact_mut(lines).zip(from);
                for (i, (to, from)) in pairs.enumerate().take(chunks) {
                    let Some(range) = range(i) else { continue };
                    let heads = from.chunks_exact(shape.part_lines());
                    for (to, from) in to.chunks_exact_mut(shape.part_lines()).zip(heads) {
                        let (to_keys, to_values) = to.split_at_mut(shape.width);
                        let (from_keys, from_values) = from.split_at(shape.width);
                        // Two positions share each word, so they are copied one by one.
                        for (to, from) in to_keys.iter_mut().zip(from_keys) {
                            for lane in range.clone() {
                                to.set(lane, from.get(lane));
                            }
                        }
                        let per = shape.padded / LINE;
                        let values = range.start * per..range.end * per;
                        to_values[values.clone()].copy_from_slice(&from_values[values]);
                    }
                }
            }
            _ => unreachable!("the shapes are the same, and so are the formats"),
        }
        self.len = len;
        self.prepared = len;
    }

    pub(crate) fn panel(&self) -> Self {
        Self::new(
            self.shape.layout,
            self.heads(),
            self.state(),
            LINE,
            Format::F32,
        )
    }

    /// Each row of a step can have different descendants. Keep its heads in
    /// the scalar layout for direct access, even when the prefix is packed.
    pub(crate) fn step_table(&self, beams: usize) -> Self {
        Self::new(Layout::Rows, self.heads(), self.state(), beams, Format::F32)
    }

    /// Promote a surviving row from a step table into the packed prefix.
    pub(crate) fn append_row(&mut self, table: &Self, row: usize) {
        let end = self.len + 1;
        {
            let part = self.parts(self.len, 1).next().expect("one row");
            let PartData::Floats(data) = part.data else {
                unreachable!("text caches use f32")
            };
            for (head, to) in data.chunks_exact_mut(part.shape.part()).enumerate() {
                let (key, value) = table.row(head, row);
                part.shape.write_head(to, part.first, key, value);
            }
        }
        self.finish(end);
    }

    /// The key and the value of one position in one head, as the scalar kernels keep them.
    #[inline(always)]
    pub(super) fn row(&self, head: usize, position: usize) -> (&[f32], &[f32]) {
        assert!(position < self.len && self.shape.layout == Layout::Rows);
        let Data::Floats(data) = &self.data else {
            unreachable!("one position per chunk is kept in floats")
        };
        let at = position * self.shape.chunk() + head * self.shape.part();
        data[at..][..self.shape.part()].split_at(self.shape.width)
    }

    /// Values per position and head, before they are filled up.
    pub(super) fn width(&self) -> usize {
        self.shape.width
    }

    /// The lines of the whole cache. [`Self::line`] says where a head of a chunk begins: first its
    /// keys, a line of 16 positions for each of the `width` values, then its values, `padded / 16`
    /// lines for each position.
    pub(super) fn lines(&self) -> Lines<'_> {
        match &self.data {
            Data::Floats(data) => Lines::Floats(data.lines()),
            Data::Halves(data) => Lines::Halves(data),
        }
    }

    /// Values per position and head, with what they are filled up with.
    pub(super) fn padded_width(&self) -> usize {
        self.shape.padded
    }

    /// Lines from one chunk to the next.
    pub(super) fn chunk_lines(&self) -> usize {
        self.shape.chunk() / LINE
    }

    /// Where in [`Self::lines`] the head of the chunk that begins at `position` begins.
    #[inline(always)]
    pub(super) fn line(&self, head: usize, position: usize) -> usize {
        assert!(self.shape.lanes() == LINE && position.is_multiple_of(LINE));
        assert!(head < self.shape.heads && position < self.len);
        position / LINE * self.chunk_lines() + head * self.shape.part() / LINE
    }
}

/// Some positions next to each other in one chunk of a cache, to be written.
pub(crate) struct Part<'a> {
    shape: Shape,
    /// The whole chunk. Its positions before `first` can hold something, and must stay.
    data: PartData<'a>,
    first: usize,
    end: usize,
}

enum PartData<'a> {
    Floats(&'a mut [f32]),
    Halves(&'a mut [Half]),
}

pub(super) struct AudioHead<'a> {
    width: usize,
    chunks: Vec<PartData<'a>>,
}

impl AudioHead<'_> {
    /// A strip of key or value columns for one position. Heads here
    /// consist of whole strips, so the value rows have no padding.
    #[inline(always)]
    pub(super) fn write(&mut self, position: usize, col: usize, key: bool, row: &[f32]) {
        let lane = position % LINE;
        match &mut self.chunks[position / LINE] {
            PartData::Floats(data) => {
                if key {
                    for (i, &x) in row.iter().enumerate() {
                        data[(col + i) * LINE + lane] = x;
                    }
                } else {
                    let at = (LINE + lane) * self.width + col;
                    data[at..][..row.len()].copy_from_slice(row);
                }
            }
            PartData::Halves(data) => {
                if key {
                    for (i, &x) in row.iter().enumerate() {
                        data[col + i].set(lane, to_half(x));
                    }
                } else {
                    let at = ((LINE + lane) * self.width + col) / LINE;
                    for (i, &x) in row.iter().enumerate() {
                        data[at + i / LINE].set(i % LINE, to_half(x));
                    }
                }
            }
        }
    }
}

impl Part<'_> {
    pub fn count(&self) -> usize {
        self.end - self.first
    }

    /// `rows` is laid out as for [`KeyValues::store`].
    pub fn write(self, rows: Rows<'_>) {
        let shape = self.shape;
        let Shape { width, padded, .. } = shape;
        assert_eq!(rows.width(), 2 * shape.state());
        assert_eq!(rows.count(), self.count());
        let mut data = self.data;
        for (i, lane) in (self.first..self.end).enumerate() {
            let (key, value) = rows.row(i).split_at(shape.state());
            let heads = key.chunks_exact(width).zip(value.chunks_exact(width));
            match &mut data {
                PartData::Floats(data) => {
                    for (part, (key, value)) in data.chunks_exact_mut(shape.part()).zip(heads) {
                        shape.write_head(part, lane, key, value);
                    }
                }
                PartData::Halves(data) => {
                    for (part, (key, value)) in data.chunks_exact_mut(shape.part_lines()).zip(heads)
                    {
                        let (keys, values) = part.split_at_mut(width);
                        for (to, &from) in keys.iter_mut().zip(key) {
                            to.set(lane, to_half(from));
                        }
                        let per = padded / LINE;
                        let to = &mut values[lane * per..][..per];
                        for (k, &from) in value.iter().enumerate() {
                            to[k / LINE].set(k % LINE, to_half(from));
                        }
                    }
                }
            }
        }
    }
}

/// Consecutive queries over a cache. A branching run also has a path per query.
#[derive(Clone, Copy, Debug)]
pub struct Run<'a> {
    pub source: &'a KeyValues,
    /// How many rows of queries.
    pub queries: usize,
    pub seen: Seen<'a>,
}

/// The positions a query looks at.
#[derive(Clone, Copy, Debug)]
pub enum Seen<'a> {
    /// The first so many, for every query.
    First(usize),
    /// Those up to and including its own: query `i` of the run is at position `before + i`.
    Causal { before: usize },
    /// A shared prefix and a path per query. The run's source holds the newest rows.
    Branches(Branches<'a>),
}

/// What precedes the newest rows of a branching step. Each path selects one
/// panel per complete block and then one row per recent position, including
/// the newest table, which the projection is still writing.
#[derive(Clone, Copy, Debug)]
pub struct Branches<'a> {
    pub(super) prefix: &'a KeyValues,
    pub(super) panels: &'a [Vec<KeyValues>],
    past: &'a [KeyValues],
    paths: &'a [Vec<usize>],
}

impl<'a> Branches<'a> {
    pub(crate) fn new(
        prefix: &'a KeyValues,
        panels: &'a [Vec<KeyValues>],
        past: &'a [KeyValues],
        paths: &'a [Vec<usize>],
    ) -> Self {
        Self {
            prefix,
            panels,
            past,
            paths,
        }
    }

    pub(super) fn len(self) -> usize {
        self.prefix.len() + self.panels.len() * LINE + self.past.len() + 1
    }

    pub(super) fn check(self, current: &KeyValues, count: usize) {
        assert_eq!(count, self.paths.len());
        assert_eq!(current.state(), self.prefix.state());
        assert_eq!(current.heads(), self.prefix.heads());
        assert_eq!(current.shape.layout, Layout::Rows);
        assert!(!self.prefix.is_empty());
    }

    #[inline(always)]
    pub(super) fn panel(self, query: usize, block: usize) -> &'a KeyValues {
        &self.panels[block][self.paths[query][block]]
    }

    /// Key and value of one head, at position `i` after the prefix.
    #[inline(always)]
    pub(super) fn row(
        self,
        current: &'a KeyValues,
        head: usize,
        query: usize,
        i: usize,
    ) -> (&'a [f32], &'a [f32]) {
        if i < self.panels.len() * LINE {
            return self.panel(query, i / LINE).row(head, i % LINE);
        }
        let i = i - self.panels.len() * LINE;
        let table = self.past.get(i).unwrap_or(current);
        table.row(head, self.paths[query][self.panels.len() + i])
    }
}

impl<'a> Run<'a> {
    pub(super) fn prefix(&self) -> &'a KeyValues {
        match self.seen {
            Seen::Branches(b) => b.prefix,
            _ => self.source,
        }
    }

    pub(super) fn row(&self, head: usize, query: usize, position: usize) -> (&'a [f32], &'a [f32]) {
        if let Seen::Branches(b) = self.seen
            && position >= b.prefix.len()
        {
            return b.row(self.source, head, query, position - b.prefix.len());
        }
        self.prefix().row(head, position)
    }

    /// How many positions query `i` of the run looks at.
    pub fn seen(&self, i: usize) -> usize {
        match self.seen {
            Seen::First(count) => count,
            Seen::Branches(b) => b.len(),
            // Too large a number must stay one, so that it is refused and does not wrap.
            Seen::Causal { before } => before.saturating_add(i).saturating_add(1),
        }
    }

    /// The part of `runs` for `count` query rows from `first` on.
    pub(super) fn slice<'b>(
        runs: &[Run<'a>],
        first: usize,
        count: usize,
        some: &'b mut [Run<'a>],
    ) -> &'b [Run<'a>] {
        let mut start = 0;
        let mut n = 0;
        for run in runs {
            let skip = first.max(start) - start;
            let end = (first + count).min(start + run.queries);
            if start + skip < end {
                some[n] = Run {
                    source: run.source,
                    queries: end - start - skip,
                    seen: match run.seen {
                        Seen::First(count) => Seen::First(count),
                        Seen::Branches(b) => Seen::Branches(Branches {
                            paths: &b.paths[skip..end - start],
                            ..b
                        }),
                        Seen::Causal { before } => Seen::Causal {
                            before: before + skip,
                        },
                    },
                };
                n += 1;
            }
            start += run.queries;
        }
        &some[..n]
    }

    pub(super) fn most_seen(&self) -> usize {
        self.seen(self.queries.saturating_sub(1))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Isa, tests::compute};
    use super::*;

    /// Rows of 8 values, all different.
    fn rows(count: u8) -> Vec<f32> {
        (0..count * 8).map(f32::from).collect()
    }

    /// What `cache`, with two heads of two values, holds at `position`, laid out as it was stored.
    fn read(cache: &KeyValues, position: usize) -> Vec<f32> {
        let shape = cache.shape;
        let (chunk, lane) = (position / shape.lanes(), position % shape.lanes());
        match &cache.data {
            Data::Floats(data) => {
                let head = |head| &data[chunk * shape.chunk() + head * shape.part()..];
                let keys = (0..4).map(|i| head(i / 2)[i % 2 * shape.lanes() + lane]);
                let values =
                    (0..4).map(|i| head(i / 2)[shape.values() + lane * shape.padded + i % 2]);
                keys.chain(values).collect()
            }
            Data::Halves(data) => {
                let head = |head| &data[chunk * shape.chunk() / LINE + head * shape.part_lines()..];
                let keys = (0..4).map(|i| from_half(head(i / 2)[i % 2].get(lane)));
                let values = (0..4).map(|i| from_half(head(i / 2)[shape.width + lane].get(i % 2)));
                keys.chain(values).collect()
            }
        }
    }

    /// What the cache keeps of `rows`.
    fn kept(format: Format, rows: &[f32]) -> Vec<f32> {
        match format {
            Format::F32 => rows.to_vec(),
            Format::Bf16 => rows.iter().map(|&x| from_half(to_half(x))).collect(),
        }
    }

    #[test]
    fn halves_round_to_nearest_even_and_keep_what_is_not_a_number() {
        assert_eq!(to_half(1.0), 0x3f80);
        // Halfway between two: to the even one, either way.
        assert_eq!(to_half(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(to_half(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(to_half(f32::from_bits(0x3f80_8001)), 0x3f81);
        assert_eq!(to_half(-0.0), 0x8000);
        assert_eq!(to_half(f32::INFINITY), 0x7f80);
        assert_eq!(to_half(f32::MAX), 0x7f80);
        assert!(from_half(to_half(f32::from_bits(0x7f80_0001))).is_nan());
        assert!(from_half(to_half(f32::NAN)).is_nan());
        let mut half = Half::default();
        half.set(3, 0x1234);
        half.set(11, 0xabcd);
        assert_eq!(
            (half.get(3), half.get(11), half.0[3]),
            (0x1234, 0xabcd, 0x1234_abcd)
        );
    }

    #[test]
    fn rows_come_back_rounded_in_halves() {
        let rows: Vec<f32> = rows(31).iter().map(|x| x * 1.001 + 0.3).collect();
        for isa in Isa::all() {
            for (first, count) in [(0, 31), (16, 15), (5, 7), (14, 17), (17, 1)] {
                let mut cache = compute(isa, 1).key_values_with_format(2, 4, 33, Format::Bf16);
                cache.store(0, Rows::dense(&rows[..8 * first.max(1)], 8));
                let new: Vec<f32> = rows[..8 * count].iter().map(|x| -x).collect();
                cache.store(first, Rows::dense(&new, 8));
                let expected = [&rows[..8 * first], &new[..]].concat();
                check(&cache, &[&kept(Format::Bf16, &expected)]);
            }
            let mut a = compute(isa, 1).key_values_with_format(2, 4, 33, Format::Bf16);
            a.store(0, Rows::dense(&rows, 8));
            let other: Vec<f32> = rows.iter().map(|x| -x).collect();
            for (same, len) in [(0, 31), (1, 3), (17, 19), (15, 17), (3, 12), (20, 20)] {
                let mut b = compute(isa, 1).key_values_with_format(2, 4, 50, Format::Bf16);
                b.store(0, Rows::dense(&other, 8));
                b.copy_from(&a, same, len);
                let expected = [&other[..8 * same], &rows[8 * same..8 * len]].concat();
                check(&b, &[&kept(Format::Bf16, &expected)]);
            }
        }
    }

    fn check(cache: &KeyValues, expected: &[&[f32]]) {
        let expected = expected.concat();
        assert_eq!(cache.len() * 8, expected.len());
        for (i, expected) in expected.as_chunks::<8>().0.iter().enumerate() {
            assert_eq!(read(cache, i), expected, "position {i}");
        }
    }

    #[test]
    fn rows_come_back_wherever_the_chunks_are_cut() {
        let rows = rows(31);
        for isa in Isa::all() {
            for (first, count) in [(0, 31), (16, 15), (5, 7), (14, 17), (17, 1)] {
                let mut cache = compute(isa, 1).key_values(2, 4, 33);
                cache.store(0, Rows::dense(&rows[..8 * first.max(1)], 8));
                let new: Vec<f32> = rows[..8 * count].iter().map(|x| -x).collect();
                cache.store(first, Rows::dense(&new, 8));
                check(&cache, &[&rows[..8 * first], &new]);
            }
        }
    }

    #[test]
    fn storing_forgets_later_positions_and_copies_continue_a_prefix() {
        let rows = rows(31);
        let other: Vec<f32> = rows.iter().map(|x| -x).collect();
        for isa in Isa::all() {
            let mut a = compute(isa, 1).key_values(2, 4, 33);
            a.store(0, Rows::dense(&rows, 8));
            for (same, len) in [(0, 31), (1, 3), (17, 19), (15, 17), (16, 31), (20, 20)] {
                let mut b = compute(isa, 1).key_values(2, 4, 50);
                // Where the two are the same is the caller's claim. That it stays shows it is used.
                b.store(0, Rows::dense(&other, 8));
                b.copy_from(&a, same, len);
                check(&b, &[&other[..8 * same], &rows[8 * same..8 * len]]);
            }
            a.store(1, Rows::dense(&rows[..8], 8));
            check(&a, &[&rows[..8], &rows[..8]]);
        }
    }

    #[test]
    fn parts_that_were_not_finished_do_not_count() {
        let rows = rows(20);
        for isa in Isa::all() {
            let mut cache = compute(isa, 1).key_values(2, 4, 33);
            cache.store(0, Rows::dense(&rows, 8));
            assert!(cache.parts(18, 15).map(|part| part.count()).sum::<usize>() == 15);
            check(&cache, &[&rows[..8 * 18]]);
            assert_eq!(cache.parts(17, 0).count(), 0);
            check(&cache, &[&rows[..8 * 17]]);
        }
    }

    #[test]
    fn runs_can_be_cut_anywhere() {
        let cache = compute(Isa::detect(), 1).key_values(1, 2, 3);
        let run = |queries, seen| Run {
            source: &cache,
            queries,
            seen,
        };
        let runs = [
            run(3, Seen::Causal { before: 4 }),
            run(0, Seen::First(9)),
            run(2, Seen::First(7)),
        ];
        let seen = |runs: &[Run<'_>]| -> Vec<usize> {
            let each = runs
                .iter()
                .flat_map(|run| (0..run.queries).map(|i| run.seen(i)));
            each.collect()
        };
        for first in 0..5 {
            for end in first..=5 {
                let mut buf = runs;
                let some = Run::slice(&runs, first, end - first, &mut buf);
                assert_eq!(seen(some), [5, 6, 7, 7, 7][first..end]);
            }
        }
    }

    /// Lines that are initialized.
    fn touched(cache: &KeyValues) -> usize {
        match &cache.data {
            Data::Floats(data) => data.lines().len(),
            Data::Halves(data) => data.len(),
        }
    }

    #[test]
    fn only_chunks_that_were_written_are_initialized() {
        let rows = rows(20);
        for isa in Isa::all() {
            for format in [Format::F32, Format::Bf16] {
                let mut cache = compute(isa, 1).key_values_with_format(2, 4, 1000, format);
                assert_eq!(touched(&cache), 0);
                cache.store(0, Rows::dense(&rows, 8));
                let chunks = 20usize.div_ceil(cache.shape.lanes());
                let lines = (chunks * cache.shape.chunk()).div_ceil(LINE);
                assert_eq!(touched(&cache), lines);
                // Used again, it keeps what it has and shows only what is written now.
                cache.clear();
                let other: Vec<f32> = rows[..24].iter().map(|x| -x).collect();
                cache.store(0, Rows::dense(&other, 8));
                assert_eq!(touched(&cache), lines);
                check(&cache, &[&kept(format, &other)]);
            }
        }
    }

    #[test]
    #[should_panic(expected = "no part was handed out")]
    fn positions_that_were_not_handed_out_cannot_count() {
        let mut cache = compute(Isa::detect(), 1).key_values(2, 4, 40);
        cache.store(0, Rows::dense(&rows(20), 8));
        cache.clear();
        assert_eq!(cache.parts(0, 1).count(), 1);
        cache.finish(17);
    }

    #[test]
    #[should_panic(expected = "no part was handed out")]
    fn a_finished_write_cannot_count_more() {
        let mut cache = compute(Isa::detect(), 1).key_values(2, 4, 40);
        cache.store(0, Rows::dense(&rows(20), 8));
        assert_eq!(cache.parts(0, 17).count(), 2);
        cache.finish(16);
        cache.finish(17);
    }

    #[test]
    #[should_panic(expected = "cannot fit")]
    fn sizes_that_wrap_are_refused() {
        compute(Isa::detect(), 1).key_values(1, usize::MAX / 32 + 1, 1);
    }

    #[test]
    #[should_panic(expected = "missing")]
    fn gaps_are_refused() {
        let mut cache = compute(Isa::detect(), 1).key_values(1, 2, 3);
        cache.store(1, Rows::dense(&[0.0; 4], 4));
    }
}
