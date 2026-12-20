//! The self-attention cache of several texts that keep branching off each other.

use crate::kernels::{Isa, KeyValues, Part};

/// Keys and values for up to `max_beams` texts of equal length, in every decoder layer.
///
/// Each text lives in a slot of its own, contiguous, so attention never has to gather scattered
/// rows. Moving on to a new set of texts stays cheap because:
///
/// - the first continuation of a text stays in that text's slot, so a mere change of order copies
///   nothing;
/// - further continuations go to slots that no continued text is in. There always is one, and since
///   a slot is never both read and overwritten, the order of copying does not matter;
/// - they copy only the positions where the two slots differ. Texts usually share all but their
///   last few tokens.
///
/// One step is [`Self::begin`], then for every layer new positions for each of [`Self::tails`],
/// then [`Self::commit`]. If it is abandoned half way, [`Self::reset`] has to come next.
#[derive(Debug)]
pub struct BeamCache {
    /// `[slot][layer]`. Slots from `max_beams` on are kept for a later search that wants more.
    slots: Vec<Vec<KeyValues>>,
    /// Texts the current search may have, at most as many as there are slots.
    max_beams: usize,
    /// Per slot and position, which row is there. Equal ids mean equal rows in every layer, so an
    /// id is only written once all layers have the row.
    rows: Vec<Vec<u64>>,
    next_row: u64,
    /// The slot of each live text.
    live: Vec<usize>,
    /// Positions every live text has.
    len: usize,
    capacity: usize,
    stepping: bool,
}

impl BeamCache {
    /// Room for texts of `capacity` tokens.
    pub fn new(
        isa: Isa,
        max_beams: usize,
        layers: usize,
        heads: usize,
        state: usize,
        capacity: usize,
    ) -> Self {
        assert!(max_beams > 0 && layers > 0);
        let slot = || {
            (0..layers)
                .map(|_| KeyValues::new(isa, heads, state, capacity))
                .collect()
        };
        Self {
            slots: (0..max_beams).map(|_| slot()).collect(),
            max_beams,
            rows: vec![Vec::with_capacity(capacity); max_beams],
            next_row: 0,
            live: Vec::with_capacity(max_beams),
            len: 0,
            capacity,
            stepping: false,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn max_beams(&self) -> usize {
        self.max_beams
    }

    /// Whether it holds caches of this shape, for any number of texts.
    pub fn fits(
        &self,
        isa: Isa,
        layers: usize,
        heads: usize,
        state: usize,
        capacity: usize,
    ) -> bool {
        let cache = &self.slots[0];
        self.capacity == capacity
            && cache.len() == layers
            && cache
                .iter()
                .all(|c| c.isa() == isa && c.heads() == heads && c.state() == state)
    }

    /// Makes room for up to `max_beams` texts, keeping the slots it has, and forgets everything as
    /// [`Self::reset`] does.
    pub fn prepare(&mut self, max_beams: usize) {
        assert!(max_beams > 0);
        let template = &self.slots[0];
        let (isa, layers) = (template[0].isa(), template.len());
        let (heads, state, capacity) = (template[0].heads(), template[0].state(), self.capacity);
        while self.slots.len() < max_beams {
            let slot = (0..layers)
                .map(|_| KeyValues::new(isa, heads, state, capacity))
                .collect();
            self.slots.push(slot);
            self.rows.push(Vec::with_capacity(capacity));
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
        self.live.len()
    }

    /// Forgets everything and starts a step with one empty text, for a prompt of any length.
    pub fn reset(&mut self) {
        for rows in &mut self.rows {
            rows.clear();
        }
        for layer in self.slots.iter_mut().flatten() {
            layer.clear();
        }
        // No row of before is left to be equal to.
        self.next_row = 0;
        self.live.clear();
        self.live.push(0);
        self.len = 0;
        self.stepping = true;
    }

    /// Starts a step in which text `i` continues what was text `parents[i]`.
    pub fn begin(&mut self, parents: &[usize]) {
        assert!(!self.stepping, "the last step was not committed");
        assert!((1..=self.max_beams()).contains(&parents.len()));
        assert!(self.len < self.capacity, "the texts are full");
        self.stepping = true;

        let sources: Vec<usize> = parents.iter().map(|&p| self.live[p]).collect();
        let mut free = (0..self.max_beams()).filter(|slot| !sources.contains(slot));
        let mut copies = Vec::new();
        self.live.clear();
        for (i, &source) in sources.iter().enumerate() {
            if sources[..i].contains(&source) {
                let slot = free.next().expect("as many slots as texts");
                copies.push((source, slot));
                self.live.push(slot);
            } else {
                self.live.push(source);
            }
        }
        for (source, slot) in copies {
            self.copy(source, slot);
        }
    }

    /// Makes `slot` equal to `source` over the complete positions.
    fn copy(&mut self, source: usize, slot: usize) {
        let [from, to] = self
            .rows
            .get_disjoint_mut([source, slot])
            .expect("two different slots");
        let same = from.iter().zip(&*to).take_while(|(a, b)| a == b).count();
        to.truncate(same);
        to.extend_from_slice(&from[same..]);
        let [from, to] = self
            .slots
            .get_disjoint_mut([source, slot])
            .expect("two different slots");
        for (from, to) in from.iter().zip(to) {
            to.copy_from(from, same, self.len);
        }
    }

    /// What a live text has in one layer: the complete positions, and those this step has written.
    pub fn get(&self, text: usize, layer: usize) -> &KeyValues {
        &self.slots[self.live[text]][layer]
    }

    /// Where the rows that this step adds in one layer go, for each live text in order.
    ///
    /// Panics if the step has already written any of them.
    pub fn tails(&mut self, layer: usize) -> Vec<Tail<'_>> {
        assert!(self.stepping, "no step to write for");
        // The texts can be in any order over the slots.
        let mut slots: Vec<_> = self.slots.iter_mut().map(Some).collect();
        self.live
            .iter()
            .map(|&slot| {
                let layers = slots[slot].take().expect("a slot for each text");
                let cache = &mut layers[layer];
                assert_eq!(cache.len(), self.len, "this step has already written here");
                Tail {
                    cache,
                    first: self.len,
                }
            })
            .collect()
    }

    /// Ends a step in which every layer of every live text got `added` positions.
    pub fn commit(&mut self, added: usize) {
        assert!(self.stepping && added > 0, "no step to commit");
        let len = self.len + added;
        for &slot in &self.live {
            assert!(self.slots[slot].iter().all(|layer| layer.len() == len));
            for _ in 0..added {
                self.rows[slot].push(self.next_row);
                self.next_row += 1;
            }
        }
        self.len = len;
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
    use crate::kernels::{Compute, Rows, Run, Seen};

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
            let mut cache = BeamCache::new(Isa::detect(), max_beams, LAYERS, 1, 2, 32);
            cache.reset();
            for layer in 0..LAYERS {
                let rows: Vec<f32> = prompt.iter().flat_map(|&t| row(layer, t)).collect();
                add(cache.tails(layer).swap_remove(0), &rows);
            }
            cache.commit(prompt.len());
            Self {
                cache,
                texts: vec![prompt.to_vec()],
                compute: Compute::new(Isa::detect(), NonZeroUsize::MIN).expect("no threads"),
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
                for layer in 0..LAYERS {
                    // Every prefix, so that each position is checked and not only the sum.
                    for len in 1..=tokens.len() {
                        let mut out = [0.0; 2];
                        let run = Run {
                            source: self.cache.get(text, layer),
                            queries: 1,
                            seen: Seen::First(len),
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
        for (tail, &token) in cache.tails(layer).into_iter().zip(tokens) {
            add(tail, &row(layer, token));
        }
    }

    #[test]
    fn texts_keep_their_own_history() {
        let mut t = Checked::new(3, &[1, 2]);
        t.step(&[0, 0, 0], &[3, 4, 5]);
        t.step(&[1, 0, 2], &[6, 7, 8]);
        t.step(&[1, 0, 1], &[9, 10, 11]);
        t.step(&[2, 2, 2], &[12, 13, 14]);
        t.step(&[2, 0], &[15, 16]);
        t.step(&[1, 1, 0], &[17, 18, 19]);
        t.step(&[0], &[20]);
        t.step(&[0, 0, 0], &[21, 22, 23]);
    }

    #[test]
    fn an_abandoned_step_leaves_nothing_behind() {
        let mut t = Checked::new(2, &[1, 2, 3]);
        t.step(&[0, 0], &[4, 5]);
        // One layer of one text is written, then the step is given up.
        t.cache.begin(&[1, 1]);
        write(&mut t.cache, 0, &[99]);
        t.cache.reset();
        assert!(t.cache.get(0, 0).is_empty());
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
