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

/// Memory for a [`BeamCache`], kept from one window to the next. It does not know what it holds.
#[derive(Debug, Default)]
pub struct BeamStorage {
    layers: Vec<Layer>,
    /// Per text, one index per packed panel followed by one row per recent
    /// position, including the row reserved for the open step.
    paths: Vec<Vec<usize>>,
    /// Space for the next generation, so no parent is overwritten while still needed.
    next: Vec<Vec<usize>>,
    groups: Groups,
}

/// One order for all layers and all packed blocks. A panel has just one
/// ancestry, so sorting by path puts all users of each panel together.
#[derive(Debug, Default)]
struct Groups {
    order: Vec<usize>,
    /// At each group's first query, its panel slot and exclusive end.
    blocks: Vec<(usize, usize)>,
}

impl Groups {
    fn plan(&mut self, paths: &[Vec<usize>], packed: usize) {
        self.order.clear();
        self.blocks.clear();
        if packed == 0 {
            return;
        }
        let count = paths.len();
        self.order.extend(0..count);
        self.order
            .sort_unstable_by_key(|&i| (&paths[i][..packed], i));
        self.blocks.resize(packed * count, (0, 0));
        for (block, slots) in self.blocks.chunks_exact_mut(count).enumerate() {
            let mut first = 0;
            for group in self
                .order
                .chunk_by(|&a, &b| paths[a][block] == paths[b][block])
            {
                let end = first + group.len();
                slots[first] = (paths[group[0]][block], end);
                first = end;
            }
        }
        if self.order.is_sorted() {
            self.order.clear();
        }
    }
}

impl BeamStorage {
    /// A cache without a text yet, for up to `max_beams` texts of `shape.capacity` tokens.
    pub(crate) fn texts(
        &mut self,
        compute: &Compute,
        max_beams: usize,
        layers: usize,
        shape: CacheShape,
    ) -> BeamCache<'_> {
        assert!(max_beams > 0 && layers > 0);
        if !self.fits(compute, layers, shape) {
            self.layers.clear();
            self.layers.resize_with(layers, || Layer {
                prefix: compute.text_cache(shape),
                steps: Vec::new(),
                panels: Vec::new(),
            });
        }
        if self.paths.len() < max_beams {
            self.paths.resize_with(max_beams, Vec::new);
            self.next.resize_with(max_beams, Vec::new);
        }
        BeamCache {
            storage: self,
            max_beams,
            live: None,
        }
    }

    /// Whether it has caches of this shape, for any number of texts.
    /// The prefix determines layout compatibility. Step tables always use rows.
    pub(crate) fn fits(&self, compute: &Compute, layers: usize, shape: CacheShape) -> bool {
        self.layers.len() == layers && self.layers.iter().all(|l| l.prefix.fits(compute, shape))
    }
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
/// Branches advance together. A tree with descendants in the same five rows
/// would need spare rows after resolving the parents. Even knowing the next
/// scores in advance usually left none (see reference/performance.md).
///
/// The texts are replaced through a [`Step`], from [`Self::prompt`], [`Self::extend`] or [`Self::begin`]. Opening one
/// takes the live texts away, and only [`Finished::publish`] gives new ones. So
/// whatever becomes of a step that does not get there, also if it is forgotten, there is no text
/// then, as in a new cache, and only a prompt can follow.
#[derive(Debug)]
pub struct BeamCache<'a> {
    storage: &'a mut BeamStorage,
    max_beams: usize,
    live: Option<Live>,
}

/// The texts that can be continued, and where the storage has them.
#[derive(Debug)]
struct Live {
    texts: usize,
    /// Number of panel indices at the start of each path.
    packed: usize,
    /// Positions of each text.
    len: usize,
    /// How much of the prompt and its causal extensions survives, even as the prefix grows.
    retained: usize,
}

impl BeamCache<'_> {
    pub fn capacity(&self) -> usize {
        self.storage.layers[0].prefix.capacity()
    }

    pub fn max_beams(&self) -> usize {
        self.max_beams
    }

    /// Forgets every text and starts a step for the `len` rows of one new text.
    pub fn prompt(&mut self, len: usize) -> Step<'_> {
        assert!((1..=self.capacity()).contains(&len), "a prompt of {len}");
        self.live = None;
        for layer in &mut self.storage.layers {
            layer.prefix.truncate(0);
        }
        // With no path, none of the step tables are reachable.
        self.storage.paths[0].clear();
        let next = Live {
            texts: 1,
            packed: 0,
            len,
            retained: len,
        };
        self.step(0, len, next)
    }

    /// Only a single text held entirely in the prefix can take several more rows at once.
    pub fn check_extension(&self, rows: usize) {
        let live = self.live.as_ref().expect("no text to continue");
        assert_eq!(live.texts, 1);
        assert!(self.storage.paths[0].is_empty());
        assert!((1..=self.capacity() - live.len).contains(&rows));
    }

    /// Keep the existing prefix and let the search rewind anywhere in the extended one.
    pub fn extend(&mut self, rows: usize) -> Step<'_> {
        self.check_extension(rows);
        let mut next = self.live.take().expect("checked");
        let start = next.len;
        next.len += rows;
        next.retained = next.len;
        self.step(start, rows, next)
    }

    fn step(&mut self, start: usize, rows: usize, next: Live) -> Step<'_> {
        let paths = &self.storage.paths[..next.texts];
        self.storage.groups.plan(paths, next.packed);
        Step {
            layers: &mut self.storage.layers,
            paths,
            groups: &self.storage.groups,
            max_beams: self.max_beams,
            live: &mut self.live,
            next,
            start,
            rows,
            written: 0,
        }
    }

    /// Drop all forks, keeping only the given part of the shared prefix.
    /// The whole prompt remains there even when the live paths have diverged.
    pub(crate) fn rewind(&mut self, len: usize) {
        let retained = self.live.as_ref().map_or(0, |live| live.retained);
        assert!((1..=retained).contains(&len), "outside retained prompt");
        self.live = None;
        for layer in &mut self.storage.layers {
            layer.prefix.truncate(len);
        }
        self.storage.paths[0].clear();
        self.live = Some(Live {
            texts: 1,
            packed: 0,
            len,
            retained: len,
        });
    }

    /// Panics if [`Self::begin`] would, so that a batch can check every cache before it changes one.
    pub fn check(&self, parents: &[usize]) {
        let live = self.live.as_ref().expect("no text to continue");
        let texts = live.texts;
        assert!((1..=self.max_beams).contains(&parents.len()));
        assert!(parents.iter().all(|&p| p < texts), "{parents:?} of {texts}");
        assert!(live.len < self.capacity(), "the texts are full");
    }

    /// Starts a step in which text `i` continues what was text `parents[i]`, with one row each.
    pub fn begin(&mut self, compute: &Compute, parents: &[usize]) -> Step<'_> {
        self.check(parents);
        let Live {
            texts,
            packed,
            len,
            retained,
        } = self.live.take().expect("checked");
        let mut next = Live {
            texts: parents.len(),
            packed,
            len: len + 1,
            retained,
        };
        if texts == 1 && parents.len() == 1 && packed == 0 {
            return self.step(len, 1, next);
        }

        let BeamStorage {
            layers,
            paths,
            next: new_paths,
            ..
        } = &mut *self.storage;
        let first = &paths[parents[0]];
        // After the first panel, even a panel that becomes common stays in
        // place. All descendants already address it with the same index.
        let common = if packed == 0 {
            (0..first.len())
                .take_while(|&i| parents.iter().all(|&p| paths[p][i] == first[i]))
                .count()
        } else {
            0
        };
        let recent = first.len() - packed;
        let pack = recent - common == HISTORY;
        let branching = parents.len() > 1 || packed > 0;
        let mut representatives = Vec::new();
        for (i, &p) in parents.iter().enumerate() {
            let path = &mut new_paths[i];
            path.clear();
            if pack {
                path.extend_from_slice(&paths[p][..packed]);
                let index = representatives
                    .iter()
                    .position(|&other| other == p)
                    .unwrap_or_else(|| {
                        representatives.push(p);
                        representatives.len() - 1
                    });
                path.push(index);
            } else {
                path.extend_from_slice(&paths[p][common..]);
            }
            if branching {
                path.push(i);
            }
        }
        // A full pack can write 15 MiB across the layers of medium. One
        // dispatch shares it without adding a barrier to every layer.
        if pack || common > 0 {
            compute.pool().for_each_chunk(layers, 1, &|_, layer| {
                let layer = &mut layer[0];
                if common > 0 {
                    for (&row, table) in first[..common].iter().zip(&layer.steps) {
                        layer.prefix.append_row(table, row);
                    }
                    // Only descriptors move. A promotion leaves less than a full panel.
                    layer.steps[..recent].rotate_left(common);
                    return;
                }
                if layer.panels.len() == packed {
                    layer.panels.push(Vec::new());
                }
                let panels = &mut layer.panels[packed];
                for (slot, &p) in representatives.iter().enumerate() {
                    if slot == panels.len() {
                        panels.push(layer.prefix.panel());
                    }
                    let panel = &mut panels[slot];
                    panel.truncate(0);
                    for (table, &row) in layer.steps.iter().zip(&paths[p][packed..]) {
                        panel.append_row(table, row);
                    }
                }
            });
        }
        next.packed += usize::from(pack);
        std::mem::swap(paths, new_paths);
        self.step(len, parents.len(), next)
    }
}

/// One step of every text, or a prompt, while its rows are written. The cache has no text meanwhile.
#[must_use]
pub struct Step<'c> {
    layers: &'c mut [Layer],
    /// One for each of the new texts.
    paths: &'c [Vec<usize>],
    groups: &'c Groups,
    max_beams: usize,
    live: &'c mut Option<Live>,
    /// What is live once all layers have their rows.
    next: Live,
    start: usize,
    /// Rows that each layer gets.
    rows: usize,
    /// Layers that have them.
    written: usize,
}

impl<'c> Step<'c> {
    /// The position of the first new row in its text.
    pub fn start(&self) -> usize {
        self.start
    }

    /// Store one layer's projected rows. The layers come in order. A prompt or greedy search extends
    /// the prefix. With paths each beam writes one row of the newest table.
    pub fn layer(&mut self, layer: usize, rows: Rows<'_>) -> Run<'_> {
        assert_eq!(layer, self.written, "layers out of order");
        assert_eq!(rows.count(), self.rows, "rows of layer {layer}");
        let Layer {
            prefix,
            steps,
            panels,
        } = &mut self.layers[layer];
        if self.paths[0].is_empty() {
            assert_eq!(prefix.len(), self.start);
            prefix.store(self.start, rows);
            self.written += 1;
            prefix.causal(self.start, rows.count())
        } else {
            let packed = self.next.packed;
            let depth = self.paths[0].len() - packed;
            if steps.len() < depth {
                steps.push(prefix.step_table(self.max_beams));
            } else if steps[depth - 1].capacity() < self.max_beams {
                steps[depth - 1] = prefix.step_table(self.max_beams);
            }
            steps[depth - 1].store(rows);
            self.written += 1;
            prefix.branching(Branches {
                panels: &panels[..packed],
                steps: &steps[..depth],
                paths: self.paths,
                groups: Some(self.groups),
            })
        }
    }

    /// Panics if a layer lacks its rows. The texts can still not be continued, so that whoever works on
    /// several caches at once can be done with all that may fail before the first changes.
    pub fn finish(self) -> Finished<'c> {
        assert_eq!(self.written, self.layers.len(), "layers are missing");
        Finished {
            live: self.live,
            next: self.next,
        }
    }
}

/// A step with all its rows.
#[must_use]
pub struct Finished<'c> {
    live: &'c mut Option<Live>,
    next: Live,
}

impl Finished<'_> {
    /// Makes the new texts the live ones. This cannot fail.
    pub fn publish(self) {
        *self.live = Some(self.next);
    }
}

/// Positions after a shared prefix. Each path selects one panel per
/// complete block and one row per recent step, including the newest.
///
/// The storage can have more panels in a block than there are paths, with texts of before.
/// So they are private, and only a path leads to one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Branches<'a> {
    panels: &'a [Vec<TextCache>],
    steps: &'a [StepTable],
    paths: &'a [Vec<usize>],
    groups: Option<&'a Groups>,
}

impl<'a> Branches<'a> {
    pub(crate) fn queries(self) -> usize {
        self.paths.len()
    }

    /// Complete blocks, each of `HISTORY` positions.
    #[inline(always)]
    pub(crate) fn panel_count(self) -> usize {
        self.panels.len()
    }

    pub(crate) fn len(self) -> usize {
        self.panels.len() * HISTORY + self.steps.len()
    }

    pub(crate) fn slice(self, range: std::ops::Range<usize>) -> Self {
        if range == (0..self.queries()) {
            return self;
        }
        Self {
            paths: &self.paths[range],
            groups: None,
            ..self
        }
    }

    pub(crate) fn order(self) -> &'a [usize] {
        self.groups.map_or(&[], |g| &g.order)
    }

    #[inline(always)]
    pub(crate) fn original(self, i: usize) -> usize {
        self.order().get(i).copied().unwrap_or(i)
    }

    /// A tile that cuts through a run keeps its own query order. Only
    /// adjacent users of a panel can share the product then.
    #[inline(always)]
    pub(crate) fn group(self, block: usize, first: usize) -> (&'a TextCache, usize) {
        if let Some(groups) = self.groups {
            let (slot, end) = groups.blocks[block * self.queries() + first];
            return (&self.panels[block][slot], end);
        }
        let slot = self.paths[first][block];
        let mut end = first + 1;
        while end < self.queries() && self.paths[end][block] == slot {
            end += 1;
        }
        (&self.panels[block][slot], end)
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

    #[test]
    fn one_order_groups_all_ancestors_and_resets_on_reuse() {
        let mut groups = Groups::default();
        let paths = [vec![1, 0], vec![0, 2], vec![1, 1], vec![0, 2], vec![1, 0]];
        groups.plan(&paths, 2);
        assert_eq!(groups.order, [1, 3, 0, 4, 2]);
        for block in 0..2 {
            let mut first = 0;
            while first < paths.len() {
                let (slot, end) = groups.blocks[block * paths.len() + first];
                let expected: Vec<_> = paths
                    .iter()
                    .enumerate()
                    .filter_map(|(i, path)| (path[block] == slot).then_some(i))
                    .collect();
                let mut actual = groups.order[first..end].to_vec();
                actual.sort_unstable();
                assert_eq!(actual, expected);
                first = end;
            }
        }
        groups.plan(&paths[..1], 0);
        assert!(groups.order.is_empty() && groups.blocks.is_empty());
    }

    const SHAPE: CacheShape = CacheShape {
        heads: 1,
        state: 2,
        capacity: 32,
    };

    /// A cache next to the texts it should hold. A row's value is its token, so attention with a
    /// query that likes all keys equally gives the mean of the tokens seen.
    struct Checked<'a> {
        cache: BeamCache<'a>,
        texts: Vec<Vec<u8>>,
        compute: Compute,
    }

    impl<'a> Checked<'a> {
        fn new(storage: &'a mut BeamStorage, max_beams: usize, prompt: &[u8]) -> Self {
            let compute = compute(1);
            let cache = storage.texts(&compute, max_beams, LAYERS, SHAPE);
            let mut checked = Self {
                cache,
                texts: Vec::new(),
                compute,
            };
            checked.prompt(prompt);
            checked
        }

        fn prompt(&mut self, prompt: &[u8]) {
            let step = self.cache.prompt(prompt.len());
            assert_eq!(step.start(), 0);
            write_all(step, prompt);
            self.texts = vec![prompt.to_vec()];
            self.check();
        }

        fn step(&mut self, parents: &[usize], tokens: &[u8]) {
            let step = self.cache.begin(&self.compute, parents);
            assert_eq!(step.start(), self.texts[0].len());
            write_all(step, tokens);
            self.texts = parents
                .iter()
                .zip(tokens)
                .map(|(&p, &t)| [self.texts[p].as_slice(), &[t]].concat())
                .collect();
            self.check();
        }

        fn live(&self) -> &Live {
            self.cache.live.as_ref().expect("a live text")
        }

        fn layers(&self) -> &[Layer] {
            &self.cache.storage.layers
        }

        fn check(&self) {
            assert_eq!(self.live().texts, self.texts.len());
            for (text, tokens) in self.texts.iter().enumerate() {
                assert_eq!(self.live().len, tokens.len());
                for (layer, cache) in self.layers().iter().enumerate() {
                    // Every prefix, so that each position is checked and not only the sum.
                    for len in 1..=tokens.len() {
                        let mut out = [0.0; 2];
                        let run = if len <= cache.prefix.len() {
                            cache.prefix.first(len, 1)
                        } else {
                            cache.prefix.branching(Branches {
                                panels: &[],
                                steps: &cache.steps[..len - cache.prefix.len()],
                                paths: &self.cache.storage.paths[text..=text],
                                groups: None,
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

        /// Nothing can follow but a prompt, and that leaves nothing of the texts before.
        fn check_empty(&mut self) {
            use std::panic::{AssertUnwindSafe, catch_unwind};

            assert!(self.cache.live.is_none());
            let step = AssertUnwindSafe(|| self.cache.begin(&self.compute, &[0]).start());
            assert!(catch_unwind(step).is_err());
            let rewind = AssertUnwindSafe(|| self.cache.rewind(1));
            assert!(catch_unwind(rewind).is_err());
            self.prompt(&[7]);
            self.step(&[0, 0], &[8, 9]);
            self.step(&[1, 0], &[10, 11]);
        }
    }

    fn value(layer: usize, token: u8) -> f32 {
        f32::from(token) + if layer == 0 { 0.0 } else { 100.0 }
    }

    /// One row for each token.
    fn rows(layer: usize, tokens: &[u8]) -> Vec<f32> {
        tokens.iter().flat_map(|&t| [value(layer, t); 4]).collect()
    }

    fn write(step: &mut Step<'_>, layer: usize, tokens: &[u8]) {
        step.layer(layer, Rows::dense(&rows(layer, tokens), 4));
    }

    fn write_all(mut step: Step<'_>, tokens: &[u8]) {
        for layer in 0..LAYERS {
            write(&mut step, layer, tokens);
        }
        step.finish().publish();
    }

    #[test]
    #[should_panic(expected = "outside retained prompt")]
    fn greedy_steps_cannot_restore_a_discarded_prompt() {
        let mut storage = BeamStorage::default();
        let mut t = Checked::new(&mut storage, 1, &[1, 2, 3]);
        t.cache.rewind(1);
        t.texts[0].truncate(1);
        t.step(&[0], &[4]);
        t.step(&[0], &[5]);
        t.cache.rewind(2);
    }

    #[test]
    #[should_panic(expected = "outside retained prompt")]
    fn collapsed_beams_do_not_extend_the_prompt() {
        let mut storage = BeamStorage::default();
        let mut t = Checked::new(&mut storage, 2, &[1, 2]);
        t.step(&[0, 0], &[3, 4]);
        t.step(&[1], &[5]);
        assert_eq!(t.layers()[0].prefix.len(), 4);
        t.cache.rewind(3);
    }

    #[test]
    fn texts_keep_their_own_history() {
        let mut storage = BeamStorage::default();
        let mut t = Checked::new(&mut storage, 3, &[1, 2]);
        t.step(&[0, 0, 0], &[3, 4, 5]);
        t.step(&[1, 0, 2], &[6, 7, 8]);
        t.step(&[1, 0, 1], &[9, 10, 11]);
        assert_eq!(t.layers()[0].prefix.len(), 2);
        t.step(&[2, 2, 2], &[12, 13, 14]);
        assert_eq!(t.layers()[0].prefix.len(), 5);
        assert_eq!(t.cache.storage.paths[2], [2]);
        t.step(&[2, 0], &[15, 16]);
        t.step(&[1, 1, 0], &[17, 18, 19]);
        t.step(&[0], &[20]);
        assert_eq!(t.layers()[0].prefix.len(), t.live().len);
        t.step(&[0, 0, 0], &[21, 22, 23]);
    }

    #[test]
    fn common_rows_move_even_when_the_survivors_have_different_parents() {
        let mut storage = BeamStorage::default();
        let mut t = Checked::new(&mut storage, 3, &[1; 15]);
        for i in 0..5 {
            t.step(&[0, 0, 0], &[i, 25, 26]);
            t.step(&[1, 1, 0], &[27, 28, 29]);
            t.step(&[1, 0, 1], &[30, 31, 32]);
            for layer in t.layers() {
                assert_eq!(layer.prefix.len(), t.live().len - 2);
                assert_eq!(layer.steps.len(), 2);
            }
        }
    }

    /// Before the first layer or after some, over the prefix or over branches,
    /// and also when the memory goes to a cache for more texts.
    #[test]
    fn a_step_that_is_given_up_leaves_no_text() {
        for written in 0..=LAYERS {
            for branches in [false, true] {
                let mut storage = BeamStorage::default();
                let mut t = Checked::new(&mut storage, 2, &[1, 2, 3]);
                if branches {
                    t.step(&[0, 0], &[4, 5]);
                }
                let give_up = |mut step: Step<'_>, tokens: &[u8]| {
                    for layer in 0..written {
                        write(&mut step, layer, tokens);
                    }
                };
                give_up(t.cache.begin(&t.compute, &[0, 0]), &[98, 99]);
                t.check_empty();
                give_up(t.cache.prompt(2), &[96, 97]);
                t.check_empty();
                let mut wider = Checked::new(&mut storage, 3, &[12]);
                wider.step(&[0, 0, 0], &[13, 14, 15]);
            }
        }
    }

    /// So that nobody moves this into a `Drop`, which safe code can avoid.
    #[test]
    #[allow(clippy::forget_non_drop)]
    fn a_forgotten_step_leaves_no_text() {
        let mut storage = BeamStorage::default();
        let mut t = Checked::new(&mut storage, 2, &[1, 2]);
        std::mem::forget(t.cache.begin(&t.compute, &[0, 0]));
        t.check_empty();
    }

    #[test]
    fn a_finished_step_is_not_live_before_it_is_published() {
        let mut storage = BeamStorage::default();
        let mut t = Checked::new(&mut storage, 2, &[1, 2]);
        let mut step = t.cache.begin(&t.compute, &[0, 0]);
        for layer in 0..LAYERS {
            write(&mut step, layer, &[3, 4]);
        }
        let _finished = step.finish();
        t.check_empty();
    }

    #[test]
    fn a_step_after_packing_needs_every_row_of_every_layer() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        type Fault = fn(Step<'_>);
        let faults: [Fault; 4] = [
            |step| {
                let _finished = step.finish();
            },
            |mut step| {
                write(&mut step, 0, &[6, 7]);
                let _finished = step.finish();
            },
            // One text without a row in the last layer.
            |mut step| {
                write(&mut step, 0, &[6, 7]);
                write(&mut step, 1, &[8]);
            },
            |mut step| write(&mut step, 1, &[6, 7]),
        ];
        for fault in faults {
            let mut storage = BeamStorage::default();
            let mut t = Checked::new(&mut storage, 2, &[1]);
            t.step(&[0, 0], &[2, 3]);
            for _ in 1..HISTORY {
                let step = t.cache.begin(&t.compute, &[0, 1]);
                write_all(step, &[4, 5]);
            }
            let step = t.cache.begin(&t.compute, &[1, 0]);
            assert_eq!(step.next.packed, 1);
            assert!(catch_unwind(AssertUnwindSafe(|| fault(step))).is_err());
            t.check_empty();
        }
    }

    #[test]
    #[should_panic(expected = "out of order")]
    fn rows_that_were_written_stay() {
        let mut storage = BeamStorage::default();
        let mut t = Checked::new(&mut storage, 2, &[1]);
        let mut step = t.cache.begin(&t.compute, &[0]);
        write(&mut step, 0, &[2]);
        write(&mut step, 0, &[3]);
    }
}
