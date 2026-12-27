//! A run borrows a finished cache. A branching run also has a path per query.

use super::*;
use crate::beams::Branches;

/// Consecutive queries over one cache.
///
/// It has the chunks with the positions that some query of the run sees, and no others. A part of a run
/// keeps those of the whole. What each query sees of them is up to [`Self::seen`].
#[derive(Clone, Copy, Debug)]
pub struct Run<'a> {
    pub(in crate::kernels) shape: &'a Shape,
    pub(in crate::kernels) source: Source<'a>,
    /// Positions in `source`. With branches they are the common prefix.
    pub(in crate::kernels) len: usize,
    pub(in crate::kernels) queries: usize,
    pub(in crate::kernels) seen: Seen<'a>,
}

#[derive(Clone, Copy, Debug)]
pub(in crate::kernels) enum Seen<'a> {
    /// Every query sees all of the source.
    All,
    Causal {
        before: usize,
    },
    Branches(Branches<'a>),
}

impl TextCache {
    /// Each query looks at the same first `positions` rows.
    #[cfg(test)]
    pub(crate) fn first(&self, positions: usize, queries: usize) -> Run<'_> {
        assert!(
            (1..=self.len()).contains(&positions),
            "a query sees {positions} of {} positions",
            self.len()
        );
        self.run(positions, queries, Seen::All)
    }

    /// Query i sees all positions up to and including position `before + i`.
    pub fn causal(&self, before: usize, queries: usize) -> Run<'_> {
        assert!(before <= self.len() && queries <= self.len() - before);
        self.run(before + queries, queries, Seen::Causal { before })
    }

    pub(crate) fn branching<'a>(&'a self, branches: Branches<'a>) -> Run<'a> {
        assert!(!self.is_empty());
        let queries = branches.queries();
        self.run(self.len(), queries, Seen::Branches(branches))
    }

    fn run<'a>(&'a self, positions: usize, queries: usize, seen: Seen<'a>) -> Run<'a> {
        Run {
            shape: &self.0.shape,
            source: self.0.source(positions),
            len: positions,
            queries,
            seen,
        }
    }
}

impl<'a> Run<'a> {
    #[cfg(any(test, feature = "bench"))]
    pub fn queries(&self) -> usize {
        self.queries
    }

    /// The keys of every head at `position` of the source, then the values.
    #[cfg(test)]
    pub(crate) fn position(&self, position: usize) -> Vec<f32> {
        assert!(position < self.len);
        let shape = *self.shape;
        let slot = shape.slot(position);
        let get = |head: usize, col: usize, key: bool| {
            let offset = if key {
                shape.key(slot.lane, col)
            } else {
                shape.value(slot.lane, col)
            };
            let at = shape.head(head, slot).0 + offset;
            match self.source {
                Source::Rows(data) => data[at],
                Source::Floats(data) => data[at / LINE].0[at % LINE],
                Source::Audio(data) => {
                    let view = data.head(head);
                    if key {
                        view.keys(position - slot.lane)[col].0[slot.lane]
                    } else {
                        view.strip(col / LINE)[position].0[col % LINE]
                    }
                }
                #[cfg(feature = "bench")]
                Source::Adjacent(data) => {
                    let view = data.head(head);
                    f32::from(if key {
                        view.keys(position - slot.lane)[col].get(slot.lane)
                    } else {
                        view.strip(col / LINE)[position].get(col % LINE)
                    })
                }
                Source::Bf16(data) => {
                    let view = data.head(head);
                    f32::from(if key {
                        view.keys(position - slot.lane)[col].get(slot.lane)
                    } else {
                        view.strip(col / LINE)[position].get(col % LINE)
                    })
                }
            }
        };
        let columns = || (0..shape.heads).flat_map(|h| (0..shape.head_width).map(move |c| (h, c)));
        let keys = columns().map(|(head, col)| get(head, col, true));
        let values = columns().map(|(head, col)| get(head, col, false));
        keys.chain(values).collect()
    }

    /// Select scalar storage once, before iterating over positions.
    pub(in crate::kernels) fn rows(
        &self,
        query: usize,
    ) -> impl Fn(usize, usize) -> (&'a [f32], &'a [f32]) + '_ {
        let Source::Rows(data) = self.source else {
            panic!("incompatible cache layout");
        };
        move |head, position| {
            if let Seen::Branches(b) = self.seen
                && position >= self.len
            {
                return b.row(head, query, position - self.len);
            }
            self.shape.row(data, head, position)
        }
    }

    /// How many positions query `i` of the run looks at.
    pub(in crate::kernels) fn seen(&self, i: usize) -> usize {
        match self.seen {
            Seen::All => self.len,
            Seen::Branches(b) => self.len + b.len(),
            Seen::Causal { before } => before + i + 1,
        }
    }

    /// Cut a block of queries, shifting its causal origin or its beam paths.
    pub(in crate::kernels) fn slice<'b>(
        runs: &[Self],
        first: usize,
        count: usize,
        some: &'b mut [Self],
    ) -> &'b [Self] {
        let mut start = 0;
        let mut n = 0;
        for run in runs {
            let skip = first.max(start) - start;
            let end = (first + count).min(start + run.queries);
            if start + skip < end {
                some[n] = Self {
                    queries: end - start - skip,
                    seen: match run.seen {
                        Seen::All => Seen::All,
                        Seen::Branches(b) => Seen::Branches(b.slice(skip..end - start)),
                        Seen::Causal { before } => Seen::Causal {
                            before: before + skip,
                        },
                    },
                    ..*run
                };
                n += 1;
            }
            start += run.queries;
        }
        &some[..n]
    }

    pub(in crate::kernels) fn most_seen(&self) -> usize {
        self.seen(self.queries - 1)
    }
}
