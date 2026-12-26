//! The self-attention cache of several texts that keep branching off each other.

use crate::kernels::{CacheShape, Compute, HISTORY, Rows, Run, StepTable, TextCache};

/// One packed prefix, then packed panels, then up to one panel of recent positions.
/// Each recent position holds the beams in the order they were projected in, however
/// often they have since been selected, dropped or reordered. Unused storage is spare.
#[derive(Debug)]
struct Layer {
    prefix: TextCache,
    steps: Vec<StepTable>,
    /// Full panels after the prefix, one per distinct surviving ancestry.
    panels: Vec<Vec<TextCache>>,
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
    /// How much of the original prompt survives, even as the prefix grows.
    retained: usize,
    stepping: bool,
}

impl Compute {
    /// Room for texts of `shape.capacity` tokens.
    pub(crate) fn beam_cache(
        &self,
        max_beams: usize,
        layers: usize,
        shape: CacheShape,
    ) -> BeamCache {
        assert!(max_beams > 0 && layers > 0);
        BeamCache {
            layers: (0..layers)
                .map(|_| Layer {
                    prefix: self.text_cache(shape),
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
            retained: 0,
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
    pub fn fits(&self, compute: &Compute, layers: usize, shape: CacheShape) -> bool {
        self.layers.len() == layers && self.layers[0].prefix.fits(compute, shape)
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

    /// Forgets everything and starts a step with one empty text, for a prompt of any length.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.prefix.truncate(0);
        }
        // With no path, none of the step tables are reachable.
        self.paths[0].clear();
        self.packed = 0;
        self.live = 1;
        self.len = 0;
        self.retained = 0;
        self.stepping = true;
    }

    /// Drop all forks, keeping only the given part of the shared prefix.
    /// The whole prompt remains there even when the live paths have diverged.
    pub(crate) fn rewind(&mut self, len: usize) {
        assert!(
            !self.stepping && (1..=self.retained).contains(&len),
            "outside retained prompt"
        );
        self.retained = len;
        for layer in &mut self.layers {
            layer.prefix.truncate(len);
        }
        self.paths[0].clear();
        self.packed = 0;
        self.live = 1;
        self.len = len;
    }

    /// Panics if [`Self::begin`] would, so that a batch can check every cache before it changes one.
    pub fn check(&self, parents: &[usize]) {
        let live = self.live;
        assert!(!self.stepping, "the last step was not committed");
        assert!((1..=self.max_beams()).contains(&parents.len()));
        assert!(parents.iter().all(|&p| p < live), "{parents:?} of {live}");
        assert!(self.len < self.capacity(), "the texts are full");
    }

    /// Starts a step in which text `i` continues what was text `parents[i]`.
    pub fn begin(&mut self, parents: &[usize]) {
        self.check(parents);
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
        let pack = recent - common == HISTORY;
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
                    panel.truncate(0);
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

    /// Store one layer's projected rows. A prompt or greedy search extends
    /// the prefix. With paths each beam writes one row of the newest table.
    pub fn layer(&mut self, layer: usize, rows: Rows<'_>) -> Run<'_> {
        assert!(self.stepping, "no step to write for");
        let Layer {
            prefix,
            steps,
            panels,
        } = &mut self.layers[layer];
        if self.paths[0].is_empty() {
            assert_eq!(prefix.len(), self.len, "this step has already written here");
            prefix.store(self.len, rows);
            prefix.causal(self.len, rows.count())
        } else {
            let depth = self.paths[0].len() - self.packed;
            let steps = &mut steps[..depth];
            let current = &mut steps[depth - 1];
            assert_eq!(current.len(), 0, "this step has already written here");
            current.store(rows);
            prefix.branching(Branches {
                prefix_len: prefix.len(),
                panels: &panels[..self.packed],
                steps,
                paths: &self.paths[..self.live][..rows.count()],
            })
        }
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
        if self.len == 0 {
            self.retained = added;
        }
        self.len += added;
        self.stepping = false;
    }
}

/// Positions after a shared prefix. Each path selects one panel per
/// complete block and one row per recent step, including the newest.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Branches<'a> {
    pub(crate) prefix_len: usize,
    pub(crate) panels: &'a [Vec<TextCache>],
    steps: &'a [StepTable],
    pub(crate) paths: &'a [Vec<usize>],
}

impl<'a> Branches<'a> {
    pub(crate) fn len(self) -> usize {
        self.panels.len() * HISTORY + self.steps.len()
    }

    pub(crate) fn slice(self, range: std::ops::Range<usize>) -> Self {
        Self {
            paths: &self.paths[range],
            ..self
        }
    }

    #[inline(always)]
    pub(crate) fn panel(self, query: usize, block: usize) -> &'a TextCache {
        &self.panels[block][self.paths[query][block]]
    }

    #[inline(always)]
    pub(crate) fn row(self, head: usize, query: usize, position: usize) -> (&'a [f32], &'a [f32]) {
        let packed = self.panels.len() * HISTORY;
        if position < packed {
            return self
                .panel(query, position / HISTORY)
                .row(head, position % HISTORY);
        }
        let i = position - packed;
        self.steps[i].row(head, self.paths[query][self.panels.len() + i])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::compute;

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
            let compute = compute(1);
            let mut cache = compute.beam_cache(
                max_beams,
                LAYERS,
                CacheShape {
                    heads: 1,
                    state: 2,
                    capacity: 32,
                },
            );
            cache.reset();
            for layer in 0..LAYERS {
                let rows: Vec<f32> = prompt.iter().flat_map(|&t| row(layer, t)).collect();
                cache.layer(layer, Rows::dense(&rows, 4));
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
            assert_eq!(self.cache.live, self.texts.len());
            for (text, tokens) in self.texts.iter().enumerate() {
                for (layer, cache) in self.cache.layers.iter().enumerate() {
                    // Every prefix, so that each position is checked and not only the sum.
                    for len in 1..=tokens.len() {
                        let mut out = [0.0; 2];
                        let run = if len <= cache.prefix.len() {
                            cache.prefix.first(len, 1)
                        } else {
                            cache.prefix.branching(Branches {
                                prefix_len: cache.prefix.len(),
                                panels: &[],
                                steps: &cache.steps[..len - cache.prefix.len()],
                                paths: &self.cache.paths[text..=text],
                            })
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

    /// Adds one position to the first texts, as many as there are `tokens`.
    fn write(cache: &mut BeamCache, layer: usize, tokens: &[u8]) {
        let rows: Vec<f32> = tokens.iter().flat_map(|&token| row(layer, token)).collect();
        cache.layer(layer, Rows::dense(&rows, 4));
    }

    #[test]
    #[should_panic(expected = "outside retained prompt")]
    fn greedy_steps_cannot_restore_a_discarded_prompt() {
        let mut t = Checked::new(1, &[1, 2, 3]);
        t.cache.rewind(1);
        t.texts[0].truncate(1);
        t.step(&[0], &[4]);
        t.step(&[0], &[5]);
        t.cache.rewind(2);
    }

    #[test]
    #[should_panic(expected = "outside retained prompt")]
    fn collapsed_beams_do_not_extend_the_prompt() {
        let mut t = Checked::new(2, &[1, 2]);
        t.step(&[0, 0], &[3, 4]);
        t.step(&[1], &[5]);
        assert_eq!(t.cache.layers[0].prefix.len(), 4);
        t.cache.rewind(3);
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
        for _ in 1..HISTORY {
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
