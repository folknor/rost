//! A run borrows a finished cache. A branching run also has a path per query.

use super::*;
use crate::beams::Branches;

/// Consecutive queries over one cache.
#[derive(Clone, Copy, Debug)]
pub struct Run<'a> {
    pub(in crate::kernels) shape: &'a Shape,
    pub(in crate::kernels) source: Source<'a>,
    pub(in crate::kernels) len: usize,
    pub(in crate::kernels) queries: usize,
    pub(in crate::kernels) seen: Seen<'a>,
}

#[derive(Clone, Copy, Debug)]
pub(in crate::kernels) enum Seen<'a> {
    First(usize),
    Causal { before: usize },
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
        self.run(queries, Seen::First(positions))
    }

    /// Query i sees all positions up to and including position `before + i`.
    pub fn causal(&self, before: usize, queries: usize) -> Run<'_> {
        assert!(before <= self.len() && queries <= self.len() - before);
        self.run(queries, Seen::Causal { before })
    }

    pub(crate) fn branching<'a>(&'a self, branches: Branches<'a>) -> Run<'a> {
        assert!(!self.is_empty());
        debug_assert_eq!(branches.prefix_len, self.len());
        self.run(branches.paths.len(), Seen::Branches(branches))
    }

    fn run<'a>(&'a self, queries: usize, seen: Seen<'a>) -> Run<'a> {
        Run {
            shape: &self.0.shape,
            source: Source::floats(self.shape(), &self.0.data),
            len: self.len(),
            queries,
            seen,
        }
    }
}

impl WindowCache {
    pub(in crate::kernels) fn all(&self, queries: usize) -> Run<'_> {
        assert!(self.len() > 0);
        Run {
            shape: &self.0.shape,
            source: Source::floats(self.shape(), &self.0.data),
            len: self.len(),
            queries,
            seen: Seen::First(self.len()),
        }
    }
}

impl<'a> Run<'a> {
    #[cfg(any(test, feature = "bench"))]
    pub fn queries(&self) -> usize {
        self.queries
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
            Seen::First(count) => count,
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
                        Seen::First(count) => Seen::First(count),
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
