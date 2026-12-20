use super::Rows;
use super::isa::Isa;

/// The keys and values that attention looks at: those of one layer for one text, or for the audio.
///
/// It knows how many positions have been written, and attention cannot look past them.
#[derive(Debug)]
pub struct KeyValues {
    isa: Isa,
    heads: usize,
    /// Values per position and head.
    width: usize,
    capacity: usize,
    len: usize,
    /// `[heads][capacity][width]`
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl KeyValues {
    /// An empty cache for `capacity` positions of `state` values, split over `heads` heads.
    pub fn new(isa: Isa, heads: usize, state: usize, capacity: usize) -> Self {
        assert!(heads > 0 && state > 0 && state.is_multiple_of(heads) && capacity > 0);
        let size = state.checked_mul(capacity).expect("a cache that fits");
        Self {
            isa,
            heads,
            width: state / heads,
            capacity,
            len: 0,
            keys: vec![0.0; size],
            values: vec![0.0; size],
        }
    }

    pub fn isa(&self) -> Isa {
        self.isa
    }

    pub fn heads(&self) -> usize {
        self.heads
    }

    /// Values per position over all heads.
    pub fn state(&self) -> usize {
        self.heads * self.width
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
        assert_eq!(rows.width(), 2 * self.state());
        assert!(first <= self.len, "positions before {first} are missing");
        assert!(rows.count() <= self.capacity - first, "the cache is full");
        for i in 0..rows.count() {
            let (key, value) = rows.row(i).split_at(self.state());
            for head in 0..self.heads {
                let to = self.at(head, first + i);
                let from = head * self.width..(head + 1) * self.width;
                self.keys[to.clone()].copy_from_slice(&key[from.clone()]);
                self.values[to].copy_from_slice(&value[from]);
            }
        }
        self.len = first + rows.count();
    }

    /// Becomes the first `len` positions of `other`, given that the first `same` already are.
    pub fn copy_from(&mut self, other: &Self, same: usize, len: usize) {
        assert_eq!(
            (self.isa, self.heads, self.width),
            (other.isa, other.heads, other.width)
        );
        assert!(same <= self.len && same <= len && len <= other.len && len <= self.capacity);
        for head in 0..self.heads {
            let count = (len - same) * self.width;
            let to = self.at(head, same).start;
            let from = other.at(head, same).start;
            self.keys[to..][..count].copy_from_slice(&other.keys[from..][..count]);
            self.values[to..][..count].copy_from_slice(&other.values[from..][..count]);
        }
        self.len = len;
    }

    fn at(&self, head: usize, position: usize) -> std::ops::Range<usize> {
        let start = (head * self.capacity + position) * self.width;
        start..start + self.width
    }

    /// The keys and values of the first `count` positions in one head, `[count][width]` each.
    pub(super) fn head(&self, head: usize, count: usize) -> (&[f32], &[f32]) {
        assert!(count <= self.len);
        let start = (head * self.capacity) * self.width;
        let range = start..start + count * self.width;
        (&self.keys[range.clone()], &self.values[range])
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

    pub(super) fn most_seen(&self) -> usize {
        self.seen(self.queries.saturating_sub(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(count: u8) -> Vec<f32> {
        (0..count).map(f32::from).collect()
    }

    #[test]
    fn rows_are_split_into_heads() {
        let mut cache = KeyValues::new(Isa::detect(), 2, 4, 3);
        let rows = numbers(16);
        cache.store(0, Rows::dense(&rows, 8));
        assert_eq!((cache.len(), cache.state()), (2, 4));
        let (keys, values) = cache.head(1, 2);
        assert_eq!(keys, [2.0, 3.0, 10.0, 11.0]);
        assert_eq!(values, [6.0, 7.0, 14.0, 15.0]);
    }

    #[test]
    fn storing_forgets_later_positions_and_copies_continue_a_prefix() {
        let rows = numbers(24);
        let mut a = KeyValues::new(Isa::detect(), 2, 4, 3);
        a.store(0, Rows::dense(&rows, 8));
        let mut b = KeyValues::new(Isa::detect(), 2, 4, 5);
        b.store(0, Rows::dense(&rows[..8], 8));
        b.copy_from(&a, 1, 3);
        for head in 0..2 {
            assert_eq!(a.head(head, 3), b.head(head, 3));
        }
        b.store(1, Rows::dense(&rows[..8], 8));
        assert_eq!(b.len(), 2);
    }

    #[test]
    #[should_panic(expected = "missing")]
    fn gaps_are_refused() {
        let mut cache = KeyValues::new(Isa::detect(), 1, 2, 3);
        cache.store(1, Rows::dense(&[0.0; 4], 4));
    }
}
