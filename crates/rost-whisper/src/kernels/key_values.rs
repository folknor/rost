use super::Rows;
use super::buffer::{Buffer, LINE, Line};
use super::isa::{Isa, Level};

/// The keys and values that attention looks at: those of one layer for one text, or for the audio.
///
/// It knows how many positions have been written, and attention cannot look past them.
///
/// Positions are kept in chunks: one by one for the scalar kernels, and 16 side by side for the
/// others. A chunk is contiguous, so threads can write different ones at the same time.
#[derive(Debug)]
pub struct KeyValues {
    isa: Isa,
    shape: Shape,
    capacity: usize,
    len: usize,
    /// `[capacity / lanes][heads]`, each first keys as `[width][lanes]`, then values as
    /// `[lanes][padded]`. All of it is initialized, also what lies past the length.
    data: Buffer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    heads: usize,
    /// Values per position and head.
    width: usize,
    /// `width` filled up to a multiple of `lanes`.
    padded: usize,
    /// Positions per chunk.
    lanes: usize,
}

impl Shape {
    fn state(self) -> usize {
        self.heads * self.width
    }

    /// Floats of one head in a chunk.
    fn part(self) -> usize {
        self.lanes * (self.width + self.padded)
    }

    fn chunk(self) -> usize {
        self.heads * self.part()
    }

    /// Where the values begin among the floats of one head.
    fn values(self) -> usize {
        self.lanes * self.width
    }
}

impl KeyValues {
    /// An empty cache for `capacity` positions of `state` values, split over `heads` heads.
    pub fn new(isa: Isa, heads: usize, state: usize, capacity: usize) -> Self {
        assert!(heads > 0 && state > 0 && state.is_multiple_of(heads) && capacity > 0);
        let lanes = if isa.level() == Level::Scalar {
            1
        } else {
            LINE
        };
        // As if every head were padded on both sides, so that nothing below can wrap.
        let most = heads
            .checked_mul(lanes)
            .and_then(|padding| padding.checked_add(state))
            .and_then(|state| state.checked_mul(2 * lanes))
            .and_then(|chunk| chunk.checked_mul(capacity.div_ceil(lanes)));
        assert!(most.is_some(), "a cache that cannot fit in memory");
        let width = state / heads;
        let shape = Shape {
            heads,
            width,
            padded: width.next_multiple_of(lanes),
            lanes,
        };
        let size = capacity.div_ceil(lanes) * shape.chunk();
        Self {
            isa,
            shape,
            capacity,
            len: 0,
            data: Buffer::zeros(size),
        }
    }

    pub fn isa(&self) -> Isa {
        self.isa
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
        let begin = first / shape.lanes;
        let after = if count == 0 {
            begin
        } else {
            end.div_ceil(shape.lanes)
        };
        let chunks = self.data.chunks_exact_mut(shape.chunk()).enumerate();
        chunks.take(after).skip(begin).map(move |(i, data)| {
            let start = i * shape.lanes;
            Part {
                shape,
                data,
                first: first.max(start) - start,
                end: end.min(start + shape.lanes) - start,
            }
        })
    }

    /// Says that the first `len` positions are written.
    pub(crate) fn finish(&mut self, len: usize) {
        assert!((self.len..=self.capacity).contains(&len));
        self.len = len;
    }

    /// Becomes the first `len` positions of `other`, given that the first `same` already are.
    pub fn copy_from(&mut self, other: &Self, same: usize, len: usize) {
        assert_eq!((self.isa, self.shape), (other.isa, other.shape));
        assert!(same <= self.len && same <= len && len <= other.len && len <= self.capacity);
        let shape = self.shape;
        let from = other.data.chunks_exact(shape.chunk());
        let chunks = self.data.chunks_exact_mut(shape.chunk()).zip(from);
        for (i, (to, from)) in chunks.enumerate().take(len.div_ceil(shape.lanes)) {
            let start = i * shape.lanes;
            let range = same.max(start) - start..len.min(start + shape.lanes) - start;
            if same >= start + shape.lanes {
                continue;
            }
            let heads = from.chunks_exact(shape.part());
            for (to, from) in to.chunks_exact_mut(shape.part()).zip(heads) {
                let (to_keys, to_values) = to.split_at_mut(shape.values());
                let (from_keys, from_values) = from.split_at(shape.values());
                let keys = from_keys.chunks_exact(shape.lanes);
                for (to, from) in to_keys.chunks_exact_mut(shape.lanes).zip(keys) {
                    to[range.clone()].copy_from_slice(&from[range.clone()]);
                }
                let values = range.start * shape.padded..range.end * shape.padded;
                to_values[values.clone()].copy_from_slice(&from_values[values]);
            }
        }
        self.len = len;
    }

    /// The key and the value of one position in one head, as the scalar kernels keep them.
    pub(super) fn row(&self, head: usize, position: usize) -> (&[f32], &[f32]) {
        assert!(position < self.len && self.shape.lanes == 1);
        let at = position * self.shape.chunk() + head * self.shape.part();
        self.data[at..][..self.shape.part()].split_at(self.shape.width)
    }

    /// Values per position and head, with what they are filled up with.
    pub(super) fn padded_width(&self) -> usize {
        self.shape.padded
    }

    /// Lines from one chunk to the next.
    pub(super) fn chunk_lines(&self) -> usize {
        self.shape.chunk() / LINE
    }

    /// The keys of the chunk that begins at `position`, a line of 16 positions for each of the
    /// `width` values.
    pub(super) fn keys(&self, head: usize, position: usize) -> &[Line] {
        &self.data.lines()[self.line(head, position)..][..self.shape.width]
    }

    /// The values from the chunk that begins at `position` on, with other things between the chunks.
    pub(super) fn values(&self, head: usize, position: usize) -> &[Line] {
        &self.data.lines()[self.line(head, position) + self.shape.width..]
    }

    fn line(&self, head: usize, position: usize) -> usize {
        assert!(self.shape.lanes == LINE && position.is_multiple_of(LINE));
        assert!(head < self.shape.heads && position < self.len);
        position / LINE * self.chunk_lines() + head * self.shape.part() / LINE
    }
}

/// Some positions next to each other in one chunk of a cache, to be written.
pub(crate) struct Part<'a> {
    shape: Shape,
    /// The whole chunk. Its positions before `first` can hold something, and must stay.
    data: &'a mut [f32],
    first: usize,
    end: usize,
}

impl Part<'_> {
    pub fn count(&self) -> usize {
        self.end - self.first
    }

    /// `rows` is laid out as for [`KeyValues::store`].
    pub fn write(self, rows: Rows<'_>) {
        let Shape {
            width,
            padded,
            lanes,
            ..
        } = self.shape;
        assert_eq!(rows.width(), 2 * self.shape.state());
        assert_eq!(rows.count(), self.count());
        for (i, lane) in (self.first..self.end).enumerate() {
            let (key, value) = rows.row(i).split_at(self.shape.state());
            let parts = self.data.chunks_exact_mut(self.shape.part());
            let heads = key.chunks_exact(width).zip(value.chunks_exact(width));
            for (part, (key, value)) in parts.zip(heads) {
                let (keys, values) = part.split_at_mut(self.shape.values());
                for (to, &from) in keys[lane..].iter_mut().step_by(lanes).zip(key) {
                    *to = from;
                }
                values[lane * padded..][..width].copy_from_slice(value);
            }
        }
    }
}

/// Consecutive queries that look at the same keys and values.
#[derive(Clone, Copy, Debug)]
pub struct Run<'a> {
    pub source: &'a KeyValues,
    /// How many rows of queries.
    pub queries: usize,
    pub seen: Seen,
}

/// The positions a query looks at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seen {
    /// The first so many, for every query.
    First(usize),
    /// Those up to and including its own: query `i` of the run is at position `before + i`.
    Causal { before: usize },
}

impl Run<'_> {
    /// How many positions query `i` of the run looks at.
    pub fn seen(&self, i: usize) -> usize {
        match self.seen {
            Seen::First(count) => count,
            // Too large a number must stay one, so that it is refused and does not wrap.
            Seen::Causal { before } => before.saturating_add(i).saturating_add(1),
        }
    }

    /// The part of `runs` for `count` query rows from `first` on.
    pub(super) fn slice<'a>(runs: &[Run<'a>], first: usize, count: usize) -> Vec<Run<'a>> {
        let mut start = 0;
        let mut some = Vec::new();
        for run in runs {
            let skip = first.max(start) - start;
            let end = (first + count).min(start + run.queries);
            if start + skip < end {
                some.push(Run {
                    source: run.source,
                    queries: end - start - skip,
                    seen: match run.seen {
                        Seen::First(count) => Seen::First(count),
                        Seen::Causal { before } => Seen::Causal {
                            before: before + skip,
                        },
                    },
                });
            }
            start += run.queries;
        }
        some
    }

    pub(super) fn most_seen(&self) -> usize {
        self.seen(self.queries.saturating_sub(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows of 8 values, all different.
    fn rows(count: u8) -> Vec<f32> {
        (0..count * 8).map(f32::from).collect()
    }

    /// What `cache`, with two heads of two values, holds at `position`, laid out as it was stored.
    fn read(cache: &KeyValues, position: usize) -> Vec<f32> {
        let shape = cache.shape;
        let (chunk, lane) = (position / shape.lanes, position % shape.lanes);
        let head = |head| &cache.data[chunk * shape.chunk() + head * shape.part()..];
        let keys = (0..4).map(|i| head(i / 2)[i % 2 * shape.lanes + lane]);
        let values = (0..4).map(|i| head(i / 2)[shape.values() + lane * shape.padded + i % 2]);
        keys.chain(values).collect()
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
                let mut cache = KeyValues::new(isa, 2, 4, 33);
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
            let mut a = KeyValues::new(isa, 2, 4, 33);
            a.store(0, Rows::dense(&rows, 8));
            for (same, len) in [(0, 31), (1, 3), (17, 19), (15, 17), (16, 31), (20, 20)] {
                let mut b = KeyValues::new(isa, 2, 4, 50);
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
            let mut cache = KeyValues::new(isa, 2, 4, 33);
            cache.store(0, Rows::dense(&rows, 8));
            assert!(cache.parts(18, 15).map(|part| part.count()).sum::<usize>() == 15);
            check(&cache, &[&rows[..8 * 18]]);
            assert_eq!(cache.parts(17, 0).count(), 0);
            check(&cache, &[&rows[..8 * 17]]);
        }
    }

    #[test]
    fn runs_can_be_cut_anywhere() {
        let cache = KeyValues::new(Isa::detect(), 1, 2, 3);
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
                let some = Run::slice(&runs, first, end - first);
                assert_eq!(seen(&some), [5, 6, 7, 7, 7][first..end]);
            }
        }
    }

    #[test]
    #[should_panic(expected = "cannot fit")]
    fn sizes_that_wrap_are_refused() {
        KeyValues::new(Isa::detect(), 1, usize::MAX / 32 + 1, 1);
    }

    #[test]
    #[should_panic(expected = "missing")]
    fn gaps_are_refused() {
        let mut cache = KeyValues::new(Isa::detect(), 1, 2, 3);
        cache.store(1, Rows::dense(&[0.0; 4], 4));
    }
}
