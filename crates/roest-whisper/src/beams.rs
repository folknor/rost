//! The self-attention cache of several texts that keep branching off each other.

use crate::kernels::{Branches, Compute, KeyValues, Part, Seen};

/// One packed prefix, then packed panels, then up to one panel of recent positions.
/// Each recent position holds the beams in the order they were projected in, however
/// often they have since been selected, dropped or reordered. Unused storage is spare.
#[derive(Debug)]
struct Layer {
    prefix: KeyValues,
    steps: Vec<KeyValues>,
    /// Full panels after the prefix, one per distinct surviving ancestry.
    panels: Vec<Vec<KeyValues>>,
}

/// Keys and values for up to `max_beams` texts of equal length, in every decoder layer.
///
/// Forking copies only indices. While all survivors agree on the first few recent
/// positions, move those rows to the prefix and recycle their tables. Beams can also
/// diverge very early and never converge. Pack a full panel once per surviving parent
/// in that case. Later forks keep sharing those panels by index, even when only a
/// subset of the beams agree. On the medium model with five beams, for example,
/// the median suffix outside the common prefix exceeded 50 positions on both
/// npsc-window and npsc-long. A greedy search needs only the prefix.
///
/// Keep text rows in f32 throughout. Rounding when a row changes layout would
/// make its value depend on which of the other beams survived.
///
/// One step is [`Self::begin`], then [`Self::layer`] for each layer, then [`Self::commit`].
/// After an abandoned step, only [`Self::reset`] can start another.
#[derive(Debug)]
pub struct BeamCache {
    layers: Vec<Layer>,
    max_beams: usize,
    /// Per text, one index per packed panel followed by one row per recent
    /// position, including the row reserved for the open step.
    paths: Vec<Vec<usize>>,
    /// Space for the next generation, so no parent is overwritten while still needed.
    next: Vec<Vec<usize>>,
    live: usize,
    /// Number of panel indices at the start of each path.
    packed: usize,
    len: usize,
    stepping: bool,
}

impl Compute {
    /// Room for texts of `capacity` tokens.
    pub fn beam_cache(
        &self,
        max_beams: usize,
        layers: usize,
        heads: usize,
        state: usize,
        capacity: usize,
    ) -> BeamCache {
        assert!(max_beams > 0 && layers > 0);
        BeamCache {
            layers: (0..layers)
                .map(|_| Layer {
                    prefix: self.key_values(heads, state, capacity),
                    steps: Vec::new(),
                    panels: Vec::new(),
                })
                .collect(),
            max_beams,
            paths: vec![Vec::new(); max_beams],
            next: vec![Vec::new(); max_beams],
            live: 0,
            packed: 0,
            len: 0,
            stepping: false,
        }
    }
}

impl BeamCache {
    pub fn capacity(&self) -> usize {
        self.layers[0].prefix.capacity()
    }

    pub fn max_beams(&self) -> usize {
        self.max_beams
    }

    /// Whether it holds caches of this shape, for any number of texts.
    /// The prefix determines layout compatibility. Step tables always use rows.
    pub fn fits(
        &self,
        compute: &Compute,
        layers: usize,
        heads: usize,
        state: usize,
        capacity: usize,
    ) -> bool {
        let cache = &self.layers[0].prefix;
        self.capacity() == capacity
            && self.layers.len() == layers
            && compute.accepts(cache)
            && cache.heads() == heads
            && cache.state() == state
    }

    /// Keeps the storage for a new search, which may have a different width.
    pub fn prepare(&mut self, max_beams: usize) {
        assert!(max_beams > 0);
        if self.paths.len() < max_beams {
            self.paths.resize_with(max_beams, Vec::new);
            self.next.resize_with(max_beams, Vec::new);
        }
        self.max_beams = max_beams;
        self.reset();
    }

    /// Positions that are complete, and so the position the next row goes to.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Live texts.
    pub fn beams(&self) -> usize {
        self.live
    }

    /// Forgets everything and starts a step with one empty text, for a prompt of any length.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.prefix.clear();
        }
        // With no path, none of the step tables are reachable.
        self.paths[0].clear();
        self.packed = 0;
        self.live = 1;
        self.len = 0;
        self.stepping = true;
    }

    /// Drop all forks, keeping only the given part of the shared prefix.
    /// The whole prompt remains there even when the live paths have diverged.
    pub(crate) fn rewind(&mut self, len: usize) {
        assert!(!self.stepping && (1..=self.layers[0].prefix.len()).contains(&len));
        for layer in &mut self.layers {
            // A zero-row write forgets the suffix without touching the kept rows.
            assert_eq!(layer.prefix.parts(len, 0).count(), 0);
            layer.prefix.finish(len);
        }
        self.paths[0].clear();
        self.packed = 0;
        self.live = 1;
        self.len = len;
    }

    /// Starts a step in which text `i` continues what was text `parents[i]`.
    pub fn begin(&mut self, parents: &[usize]) {
        assert!(!self.stepping, "the last step was not committed");
        assert!((1..=self.max_beams()).contains(&parents.len()));
        assert!(parents.iter().all(|&p| p < self.live));
        assert!(self.len < self.capacity(), "the texts are full");
        self.stepping = true;
        if self.live == 1 && parents.len() == 1 && self.packed == 0 {
            return;
        }

        let first = &self.paths[parents[0]];
        // After the first panel, even a panel that becomes common stays in
        // place. All descendants already address it with the same index.
        let common = if self.packed == 0 {
            (0..first.len())
                .take_while(|&i| parents.iter().all(|&p| self.paths[p][i] == first[i]))
                .count()
        } else {
            0
        };
        let recent = first.len() - self.packed;
        let pack = recent - common == crate::kernels::PANEL;
        let depth = if pack { 0 } else { recent - common };
        let branching = parents.len() > 1 || self.packed > 0;
        let mut representatives = Vec::new();
        for (i, &p) in parents.iter().enumerate() {
            let path = &mut self.next[i];
            path.clear();
            if pack {
                path.extend_from_slice(&self.paths[p][..self.packed]);
                let index = representatives
                    .iter()
                    .position(|&other| other == p)
                    .unwrap_or_else(|| {
                        representatives.push(p);
                        representatives.len() - 1
                    });
                path.push(index);
            } else {
                path.extend_from_slice(&self.paths[p][common..]);
            }
            if branching {
                path.push(i);
            }
        }
        for layer in &mut self.layers {
            for (&row, table) in first[..common].iter().zip(&layer.steps) {
                layer.prefix.append_row(table, row);
            }
            // Only the descriptors move. All other rows stay where they were written.
            layer.steps[..recent].rotate_left(common);
            if pack {
                if layer.panels.len() == self.packed {
                    layer.panels.push(Vec::new());
                }
                let panels = &mut layer.panels[self.packed];
                for (slot, &p) in representatives.iter().enumerate() {
                    if slot == panels.len() {
                        panels.push(layer.prefix.panel());
                    }
                    let panel = &mut panels[slot];
                    panel.clear();
                    for (table, &row) in layer.steps.iter().zip(&self.paths[p][self.packed..]) {
                        panel.append_row(table, row);
                    }
                }
            }
            if branching {
                let steps = &mut layer.steps;
                if steps.len() == depth {
                    steps.push(layer.prefix.step_table(self.max_beams));
                } else if steps[depth].capacity() < self.max_beams {
                    steps[depth] = layer.prefix.step_table(self.max_beams);
                } else {
                    steps[depth].clear();
                }
            }
        }
        self.packed += usize::from(pack);
        self.live = parents.len();
        std::mem::swap(&mut self.paths, &mut self.next);
    }

    /// One destination for the batch. A prompt or greedy search extends the
    /// prefix. With paths, each beam writes one row of the newest table.
    pub fn layer(&mut self, layer: usize) -> (Tail<'_>, Seen<'_>) {
        assert!(self.stepping, "no step to write for");
        let Layer {
            prefix,
            steps,
            panels,
        } = &mut self.layers[layer];
        let (cache, first, seen) = if self.paths[0].is_empty() {
            (prefix, self.len, Seen::Causal { before: self.len })
        } else {
            let depth = self.paths[0].len() - self.packed - 1;
            let (past, current) = steps.split_at_mut(depth);
            let branches = Branches::new(
                prefix,
                &panels[..self.packed],
                past,
                &self.paths[..self.live],
            );
            (&mut current[0], 0, Seen::Branches(branches))
        };
        assert_eq!(cache.len(), first, "this step has already written here");
        (Tail { cache, first }, seen)
    }

    /// Ends a prompt or one step of every live text. Nothing can continue a partial write.
    pub fn commit(&mut self, added: usize) {
        assert!(self.stepping && added > 0, "no step to commit");
        assert!(added <= self.capacity() - self.len);
        for layer in &self.layers {
            if self.paths[0].is_empty() {
                assert_eq!(layer.prefix.len(), self.len + added);
            } else {
                assert_eq!(added, 1);
                assert_eq!(
                    layer.steps[self.paths[0].len() - self.packed - 1].len(),
                    self.live
                );
            }
        }
        self.len += added;
        self.stepping = false;
    }
}

/// The end of a cache, where new positions go.
///
/// It can be finished once, and only that gives access to the cache. So positions that were complete
/// before cannot change, and attention sees the new ones as they will stay.
#[derive(Debug)]
pub struct Tail<'a> {
    cache: &'a mut KeyValues,
    first: usize,
}

impl<'a> Tail<'a> {
    /// For new contents, in place of all that `cache` holds.
    pub fn replacing(cache: &'a mut KeyValues) -> Self {
        Self { cache, first: 0 }
    }

    /// The places of `count` new positions, in order, for [`Compute::project`] to write.
    ///
    /// [`Compute::project`]: crate::kernels::Compute
    pub(crate) fn parts(&mut self, count: usize) -> impl Iterator<Item = Part<'_>> {
        self.cache.parts(self.first, count)
    }

    /// The whole cache, once all [`Self::parts`] are written.
    pub(crate) fn finish(self, count: usize) -> &'a KeyValues {
        self.cache.finish(self.first + count);
        self.cache
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::*;
    use crate::kernels::{Isa, Rows, Run, Seen};

    const LAYERS: usize = 2;

    /// A cache next to the texts it should hold. A row's value is its token, so attention with a
    /// query that likes all keys equally gives the mean of the tokens seen.
    struct Checked {
        cache: BeamCache,
        texts: Vec<Vec<u8>>,
        compute: Compute,
    }

    impl Checked {
        fn new(max_beams: usize, prompt: &[u8]) -> Self {
            let compute = Compute::new(Isa::detect(), NonZeroUsize::MIN).expect("no threads");
            let mut cache = compute.beam_cache(max_beams, LAYERS, 1, 2, 32);
            cache.reset();
            for layer in 0..LAYERS {
                let rows: Vec<f32> = prompt.iter().flat_map(|&t| row(layer, t)).collect();
                add(cache.layer(layer).0, &rows);
            }
            cache.commit(prompt.len());
            Self {
                cache,
                texts: vec![prompt.to_vec()],
                compute,
            }
        }

        fn step(&mut self, parents: &[usize], tokens: &[u8]) {
            self.cache.begin(parents);
            for layer in 0..LAYERS {
                write(&mut self.cache, layer, tokens);
            }
            self.cache.commit(1);
            self.texts = parents
                .iter()
                .zip(tokens)
                .map(|(&p, &t)| [self.texts[p].as_slice(), &[t]].concat())
                .collect();
            self.check();
        }

        fn check(&self) {
            assert_eq!(self.cache.beams(), self.texts.len());
            for (text, tokens) in self.texts.iter().enumerate() {
                for (layer, cache) in self.cache.layers.iter().enumerate() {
                    // Every prefix, so that each position is checked and not only the sum.
                    for len in 1..=tokens.len() {
                        let mut out = [0.0; 2];
                        let run = if len <= cache.prefix.len() {
                            Run {
                                source: &cache.prefix,
                                queries: 1,
                                seen: Seen::First(len),
                            }
                        } else {
                            let i = len - cache.prefix.len() - 1;
                            let branches = Branches::new(
                                &cache.prefix,
                                &[],
                                &cache.steps[..i],
                                &self.cache.paths[text..=text],
                            );
                            Run {
                                source: &cache.steps[i],
                                queries: 1,
                                seen: Seen::Branches(branches),
                            }
                        };
                        self.compute
                            .attention(Rows::dense(&[0.0; 2], 2), &[run], &mut out);
                        let sum: f32 = tokens[..len].iter().map(|&t| value(layer, t)).sum();
                        let mean = sum / f32::from(u8::try_from(len).expect("short"));
                        assert!((out[0] - mean).abs() < 1e-3, "{out:?} is not {mean}");
                    }
                }
            }
        }
    }

    fn value(layer: usize, token: u8) -> f32 {
        f32::from(token) + if layer == 0 { 0.0 } else { 100.0 }
    }

    fn row(layer: usize, token: u8) -> [f32; 4] {
        [value(layer, token); 4]
    }

    /// Adds rows of four values to a tail.
    fn add(mut tail: Tail<'_>, rows: &[f32]) {
        let rows = Rows::dense(rows, 4);
        let mut done = 0;
        for part in tail.parts(rows.count()) {
            let count = part.count();
            part.write(rows.slice(done, count));
            done += count;
        }
        tail.finish(rows.count());
    }

    /// Adds one position to the first texts, as many as there are `tokens`.
    fn write(cache: &mut BeamCache, layer: usize, tokens: &[u8]) {
        let rows: Vec<f32> = tokens.iter().flat_map(|&token| row(layer, token)).collect();
        add(cache.layer(layer).0, &rows);
    }

    #[test]
    fn texts_keep_their_own_history() {
        let mut t = Checked::new(3, &[1, 2]);
        t.step(&[0, 0, 0], &[3, 4, 5]);
        t.step(&[1, 0, 2], &[6, 7, 8]);
        t.step(&[1, 0, 1], &[9, 10, 11]);
        assert_eq!(t.cache.layers[0].prefix.len(), 2);
        t.step(&[2, 2, 2], &[12, 13, 14]);
        assert_eq!(t.cache.layers[0].prefix.len(), 5);
        assert_eq!(t.cache.paths[2], [2]);
        t.step(&[2, 0], &[15, 16]);
        t.step(&[1, 1, 0], &[17, 18, 19]);
        t.step(&[0], &[20]);
        assert_eq!(t.cache.layers[0].prefix.len(), t.cache.len());
        t.step(&[0, 0, 0], &[21, 22, 23]);
    }

    #[test]
    fn common_rows_move_even_when_the_survivors_have_different_parents() {
        let mut t = Checked::new(3, &[1; 15]);
        for i in 0..5 {
            t.step(&[0, 0, 0], &[i, 25, 26]);
            t.step(&[1, 1, 0], &[27, 28, 29]);
            t.step(&[1, 0, 1], &[30, 31, 32]);
            for layer in &t.cache.layers {
                assert_eq!(layer.prefix.len(), t.cache.len() - 2);
                assert_eq!(layer.steps.len(), 2);
            }
        }
    }

    #[test]
    fn an_abandoned_step_leaves_nothing_behind() {
        let mut t = Checked::new(2, &[1, 2, 3]);
        t.step(&[0, 0], &[4, 5]);
        // One layer of one text is written, then the step is given up.
        t.cache.begin(&[1, 1]);
        write(&mut t.cache, 0, &[99]);
        t.cache.reset();
        assert!(t.cache.layers[0].prefix.is_empty());
        for layer in 0..LAYERS {
            write(&mut t.cache, layer, &[7]);
        }
        t.cache.commit(1);
        t.texts = vec![vec![7]];
        t.check();
        t.step(&[0, 0], &[8, 9]);
        t.step(&[1, 0], &[10, 11]);
    }

    #[test]
    fn a_partial_write_after_packing_cannot_commit_or_escape_reset() {
        let mut t = Checked::new(2, &[1]);
        t.step(&[0, 0], &[2, 3]);
        for _ in 1..crate::kernels::PANEL {
            t.step(&[0, 1], &[4, 5]);
        }
        t.cache.begin(&[1, 0]);
        assert_eq!(t.cache.packed, 1);
        write(&mut t.cache, 0, &[6, 7]);
        write(&mut t.cache, 1, &[8]);
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| t.cache.commit(1)));
        assert!(failed.is_err());
        t.cache.prepare(3);
        for layer in 0..LAYERS {
            write(&mut t.cache, layer, &[9]);
        }
        t.cache.commit(1);
        t.texts = vec![vec![9]];
        t.step(&[0, 0, 0], &[10, 11, 12]);
        assert_eq!(t.cache.packed, 0);
    }

    #[test]
    #[should_panic(expected = "already written")]
    fn rows_that_were_written_stay() {
        let mut t = Checked::new(2, &[1]);
        t.cache.begin(&[0]);
        write(&mut t.cache, 1, &[2]);
        write(&mut t.cache, 1, &[3]);
    }

    #[test]
    #[should_panic(expected = "not committed")]
    fn a_step_cannot_start_inside_another() {
        let mut t = Checked::new(2, &[1]);
        t.cache.begin(&[0]);
        t.cache.begin(&[0]);
    }
}
