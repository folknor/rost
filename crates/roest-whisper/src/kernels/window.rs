//! The queries, keys and values of one layer over a window of audio, for encoder self-attention.
//!
//! Products run over bands of positions and attention over heads. Here the first hand over to the
//! second, once: a product writes each head where attention reads it. The positions of a head lie
//! together, so the reader goes straight through memory. Only for heads that do not fit the strips of a
//! product, and in the scalar kernels, a band goes through plain rows first.

use super::attention::POSITIONS;
use super::buffer::{self, Buffer, LINE, Line};
use super::isa::Layout;
use super::stacked::Projection;
use super::{CacheShape, Compute, Qkv, Rows};
use crate::pool::Pool;

/// Bands meet only at multiples of this. Keys keep so many positions side by side, and no two threads
/// can write one line of them.
pub(super) const PANEL_POSITIONS: usize = LINE;
const _: () = assert!(POSITIONS.is_multiple_of(PANEL_POSITIONS));

/// Queries are dense rows. Keys and values come in tiles of [`POSITIONS`], which is what attention
/// reads at a time: first the keys, in panels of `[column][position]`, then the values, as
/// `[strip][position][column within strip]`. The last tile has the size of the others. For the scalar
/// kernels both are plain rows, `[position][column]`.
#[derive(Clone, Copy, Debug)]
struct Shape {
    heads: usize,
    width: usize,
    layout: Layout,
}

impl Shape {
    /// Columns of a value that lie side by side.
    fn strip(self) -> usize {
        match self.layout {
            Layout::Rows => self.width,
            Layout::Panels => LINE,
        }
    }

    fn strips(self) -> usize {
        self.width.div_ceil(self.strip())
    }

    /// Floats for the queries of one head, which end with a line.
    fn queries(self, positions: usize) -> usize {
        (positions * self.width).next_multiple_of(LINE)
    }

    /// Floats for the keys in a tile, and for all of it.
    fn tile(self) -> (usize, usize) {
        let keys = POSITIONS * self.width;
        (keys, keys + POSITIONS * self.strips() * self.strip())
    }

    /// Floats for the tiles of one head.
    fn tiles(self, positions: usize) -> usize {
        positions.div_ceil(POSITIONS) * self.tile().1
    }
}

/// One layer at a time, with room for a whole window. How far apart the heads are follows from the
/// positions there are now.
#[derive(Debug)]
pub struct WindowHeads {
    shape: Shape,
    capacity: usize,
    /// Zero from when a window is begun until all of it is there.
    len: usize,
    queries: Buffer,
    keys_values: Buffer,
}

impl Compute {
    /// Reserves a window for encoder self-attention.
    pub fn window_heads(&self, request: CacheShape) -> WindowHeads {
        let CacheShape {
            heads,
            state,
            capacity,
        } = request;
        assert!(heads > 0 && state > 0 && state.is_multiple_of(heads) && capacity > 0);
        let shape = Shape {
            heads,
            width: state / heads,
            layout: self.isa().layout(),
        };
        // Reserving touches no memory. Only what windows write is ever initialized.
        WindowHeads {
            shape,
            capacity,
            len: 0,
            queries: Buffer::reserved(heads * shape.queries(capacity)),
            keys_values: Buffer::reserved(heads * shape.tiles(capacity)),
        }
    }
}

impl WindowHeads {
    pub(crate) fn fits(&self, compute: &Compute, request: CacheShape) -> bool {
        self.accepts(compute)
            && self.shape.heads == request.heads
            && self.state() == request.state
            && self.capacity >= request.capacity
    }

    pub(super) fn accepts(&self, compute: &Compute) -> bool {
        self.shape.layout == compute.isa().layout()
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn heads(&self) -> usize {
        self.shape.heads
    }

    pub(super) fn width(&self) -> usize {
        self.shape.width
    }

    pub(super) fn state(&self) -> usize {
        self.heads() * self.width()
    }

    pub(super) fn queries(&self, head: usize) -> Rows<'_> {
        assert!(head < self.heads() && self.len > 0);
        let width = self.width();
        let first = head * self.shape.queries(self.len);
        Rows::dense(&self.queries[first..][..self.len * width], width)
    }

    /// Positions `POSITIONS * index` and on, as the vector kernels read them. What follows the last
    /// position of the window can be anything.
    #[inline(always)]
    pub(super) fn tile(&self, head: usize, index: usize) -> WindowTile<'_> {
        assert!(head < self.heads() && index < self.len.div_ceil(POSITIONS));
        assert_eq!(self.shape.layout, Layout::Panels);
        let (keys, all) = self.shape.tile();
        let first = head * self.shape.tiles(self.len) + index * all;
        let (keys, values) =
            self.keys_values.lines()[first / LINE..][..all / LINE].split_at(keys / LINE);
        WindowTile {
            width: self.width(),
            keys,
            values,
        }
    }

    /// The key and the value of one position, as the scalar kernels read them.
    pub(super) fn row(&self, head: usize, position: usize) -> (&[f32], &[f32]) {
        assert!(head < self.heads() && position < self.len);
        assert_eq!(self.shape.layout, Layout::Rows);
        let (keys, all) = self.shape.tile();
        let first = head * self.shape.tiles(self.len) + position / POSITIONS * all;
        let (keys, values) = self.keys_values[first..][..all].split_at(keys);
        let at = position % POSITIONS * self.width();
        (&keys[at..][..self.width()], &values[at..][..self.width()])
    }

    /// Hides what there is, for a window of `positions` to take its place.
    pub(crate) fn begin(&mut self, positions: usize) -> WindowWrite<'_> {
        assert!(positions > 0 && positions <= self.capacity);
        self.len = 0;
        let shape = self.shape;
        let queries = shape.queries(positions);
        let tiles = shape.tiles(positions);
        let all_queries = begin(&mut self.queries, shape.heads * queries);
        let all_tiles = begin(&mut self.keys_values, shape.heads * tiles);
        WindowWrite {
            shape,
            len: &mut self.len,
            positions,
            next: 0,
            lending: false,
            heads: all_queries
                .chunks_exact_mut(queries)
                .zip(all_tiles.chunks_exact_mut(tiles))
                .map(|(queries, tiles)| Rest {
                    queries,
                    tiles: tiles.chunks_exact_mut(shape.tile().1),
                    keys: &mut [],
                    values: Vec::with_capacity(shape.strips()),
                })
                .collect(),
        }
    }

    /// Replaces the window with whole rows of queries, keys and values.
    #[cfg(any(test, feature = "bench"))]
    pub fn store(&mut self, rows: Rows<'_>) {
        let mut write = self.begin(rows.count());
        write.lend(std::iter::once(rows.count()), |bands| {
            bands[0].write_rows(rows);
        });
        write.commit();
    }

    /// The query, the key and the value of a head at one position.
    #[cfg(test)]
    fn at(&self, head: usize, position: usize) -> [Vec<f32>; 3] {
        let query = self.queries(head).row(position).to_vec();
        if self.shape.layout == Layout::Rows {
            let (key, value) = self.row(head, position);
            return [query, key.to_vec(), value.to_vec()];
        }
        let tile = self.tile(head, position / POSITIONS);
        let at = position % POSITIONS;
        let key = tile.keys(at / LINE).iter().map(|line| line.0[at % LINE]);
        let value = (0..self.width()).map(|col| tile.strips()[col / LINE][at].0[col % LINE]);
        [query, key.collect(), value.collect()]
    }
}

/// The keys and values of one head at [`POSITIONS`] positions.
#[derive(Clone, Copy)]
pub(super) struct WindowTile<'a> {
    width: usize,
    keys: &'a [Line],
    values: &'a [Line],
}

impl<'a> WindowTile<'a> {
    /// A line for each column, with one position in each lane.
    #[inline(always)]
    pub(super) fn keys(&self, panel: usize) -> &'a [Line] {
        &self.keys[panel * self.width..][..self.width]
    }

    /// For each 16 columns a line for each position.
    #[inline(always)]
    pub(super) fn strips(&self) -> &'a [[Line; POSITIONS]] {
        self.values.as_chunks().0
    }
}

/// The first `len` floats, for a window to write. What earlier windows left there stays, so that a test
/// can choose it. Only what no window has used can be replaced in tests.
fn begin(buffer: &mut Buffer, len: usize) -> &mut [f32] {
    let used = buffer.len().min(len);
    buffer.grow(len);
    buffer::unwritten(&mut buffer[used..len]);
    &mut buffer[..len]
}

/// What of a head no band has been given yet.
struct Rest<'a> {
    queries: &'a mut [f32],
    tiles: std::slice::ChunksExactMut<'a, f32>,
    /// Of the tile that was begun last.
    keys: &'a mut [f32],
    /// The same, one slice for each strip.
    values: Vec<&'a mut [f32]>,
}

/// One window on its way in. Nothing shows it before [`Self::commit`], also if the writer unwinds or
/// is dropped.
#[must_use]
pub(crate) struct WindowWrite<'a> {
    shape: Shape,
    len: &'a mut usize,
    /// All that there will be, and how many of them are there.
    positions: usize,
    next: usize,
    /// Stays set when a task unwinds, since its positions cannot be lent again.
    lending: bool,
    heads: Vec<Rest<'a>>,
}

impl<'a> WindowWrite<'a> {
    /// Calls `task` with the next positions, a band for each of `counts`. It has to fill all of them.
    /// Each band but the last of the window has whole panels.
    pub(crate) fn lend(
        &mut self,
        counts: impl Iterator<Item = usize>,
        task: impl FnOnce(&mut [WindowBand<'a>]),
    ) {
        assert!(!self.lending, "a band was abandoned");
        self.lending = true;
        let mut end = self.next;
        let mut bands: Vec<_> = counts
            .map(|count| {
                let band = self.band(end, count);
                end += count;
                band
            })
            .collect();
        // The task can exchange bands, also for those of another window.
        let places: Vec<_> = bands.iter().map(WindowBand::place).collect();
        task(&mut bands);
        for (band, place) in bands.iter().zip(places) {
            assert!(
                band.place() == place && band.state == State::Complete,
                "positions are missing"
            );
        }
        self.next = end;
        self.lending = false;
    }

    /// Shows the window. Panics if it is not whole.
    pub(crate) fn commit(self) {
        assert!(
            !self.lending && self.next == self.positions,
            "positions are missing"
        );
        *self.len = self.positions;
    }

    fn band(&mut self, first: usize, count: usize) -> WindowBand<'a> {
        let shape = self.shape;
        let left = self.positions - first;
        assert!(
            count > 0 && (count == left || count < left && count.is_multiple_of(PANEL_POSITIONS)),
            "a band of {count} at {first}"
        );
        let end = first + count;
        let state = shape.heads * shape.width;
        let tiles = (first % POSITIONS + count).div_ceil(POSITIONS);
        let mut roles = Vec::with_capacity(shape.heads * Projection::QKV.len());
        for (head, rest) in self.heads.iter_mut().enumerate() {
            let queries = rest.queries.split_off_mut(..count * shape.width);
            let mut keys = Vec::with_capacity(tiles);
            let mut values = Vec::with_capacity(tiles * shape.strips());
            let mut at = first;
            while at < end {
                if at.is_multiple_of(POSITIONS) {
                    let tile = rest.tiles.next().expect("a tile for every position");
                    let (k, v) = tile.split_at_mut(shape.tile().0);
                    rest.keys = k;
                    rest.values.clear();
                    rest.values
                        .extend(v.chunks_exact_mut(POSITIONS * shape.strip()));
                }
                let next = end.min((at / POSITIONS + 1) * POSITIONS);
                let room = (next - at).next_multiple_of(PANEL_POSITIONS);
                let piece = rest.keys.split_off_mut(..room * shape.width);
                keys.push(piece.expect("room for the keys"));
                for strip in &mut rest.values {
                    let piece = strip.split_off_mut(..room * shape.strip());
                    values.push(piece.expect("room for the values"));
                }
                at = next;
            }
            let pieces = [vec![queries.expect("room for the queries")], keys, values];
            for (i, (role, pieces)) in Projection::QKV.into_iter().zip(pieces).enumerate() {
                roles.push(RoleWrite {
                    role,
                    source: i * state + head * shape.width,
                    shape,
                    first,
                    count,
                    pieces,
                });
            }
        }
        WindowBand {
            first,
            count,
            state: State::Fresh,
            roles,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Fresh,
    /// Stays so if the writer unwinds.
    Writing,
    Complete,
}

/// Every head at some consecutive positions. It is filled once.
pub(crate) struct WindowBand<'a> {
    first: usize,
    count: usize,
    state: State,
    /// Queries, keys and values of the first head, then those of the next.
    roles: Vec<RoleWrite<'a>>,
}

impl WindowBand<'_> {
    /// Its first position in the window.
    pub(crate) fn first(&self) -> usize {
        self.first
    }

    pub(super) fn count(&self) -> usize {
        self.count
    }

    /// Where its first query goes, which no other band shares.
    fn place(&self) -> *const f32 {
        self.roles[0].pieces[0].as_ptr()
    }

    pub(super) fn head_width(&self) -> usize {
        self.roles[0].shape.width
    }

    /// Columns of the product.
    pub(super) fn width(&self) -> usize {
        Qkv::width(self.roles[0].shape.heads * self.head_width())
    }

    fn begin(&mut self) {
        assert_eq!(self.state, State::Fresh, "a band is filled once");
        self.state = State::Writing;
    }

    /// Writes `N` columns of the product at a time. A task has the queries, the keys or the values of
    /// one head. It calls `project` for one strip after another, and does not go on before a strip
    /// has all its positions.
    pub(super) fn fill<const N: usize>(
        &mut self,
        pool: &Pool,
        project: impl Fn(&mut WindowStrip<'_, '_, N>) + Sync,
    ) {
        const { assert!(N > 0 && N.is_multiple_of(LINE)) };
        assert!(self.head_width().is_multiple_of(N));
        self.begin();
        pool.for_each_chunk(&mut self.roles, 1, &|_, role| {
            let to = &mut role[0];
            for col in (0..to.shape.width).step_by(N) {
                let mut strip = WindowStrip {
                    to: &mut *to,
                    col,
                    next: 0,
                };
                project(&mut strip);
                assert_eq!(strip.next, strip.to.count, "positions are missing");
            }
        });
        self.state = State::Complete;
    }

    /// Writes whole rows of the product, for heads of any width.
    pub(super) fn write_rows(&mut self, rows: Rows<'_>) {
        assert_eq!((rows.count(), rows.width()), (self.count, self.width()));
        self.begin();
        for to in &mut self.roles {
            for position in 0..self.count {
                let row = &rows.row(position)[to.source..][..to.shape.width];
                to.write(0, position, row);
            }
        }
        self.state = State::Complete;
    }
}

/// The queries, the keys or the values of one head at the positions of a band.
struct RoleWrite<'a> {
    role: Projection,
    /// The first of the columns of the product that belong here.
    source: usize,
    shape: Shape,
    /// The first position of the band.
    first: usize,
    count: usize,
    /// For the queries one. For the keys one for each tile, and for the values one for each strip of
    /// each tile.
    pieces: Vec<&'a mut [f32]>,
}

impl RoleWrite<'_> {
    /// `row` goes to the columns from `col` on, at a position counted from the start of the band.
    #[inline(always)]
    fn write(&mut self, col: usize, position: usize, row: &[f32]) {
        let shape = self.shape;
        let width = shape.width;
        debug_assert!(position < self.count && col + row.len() <= width);
        // The first piece begins where the band does, the others with a tile.
        let skip = self.first % POSITIONS;
        let tile = (skip + position) / POSITIONS;
        let at = (skip + position) % POSITIONS - if tile == 0 { skip } else { 0 };
        match (self.role, shape.layout) {
            (Projection::Query, _) => {
                self.pieces[0][position * width + col..][..row.len()].copy_from_slice(row);
            }
            (_, Layout::Rows) => {
                self.pieces[tile][at * width + col..][..row.len()].copy_from_slice(row);
            }
            (Projection::Key, Layout::Panels) => {
                let first = at / LINE * LINE * width + col * LINE + at % LINE;
                let to = self.pieces[tile][first..].iter_mut().step_by(LINE);
                for (to, &x) in to.zip(row) {
                    *to = x;
                }
            }
            (Projection::Value, Layout::Panels) => {
                debug_assert!(col.is_multiple_of(LINE));
                let strips = &mut self.pieces[tile * shape.strips() + col / LINE..];
                for (strip, row) in strips.iter_mut().zip(row.chunks(LINE)) {
                    strip[at * LINE..][..row.len()].copy_from_slice(row);
                }
            }
        }
    }
}

/// `N` columns of the queries, the keys or the values of one head, for every position of a band in
/// order.
pub(super) struct WindowStrip<'s, 'a, const N: usize> {
    to: &'s mut RoleWrite<'a>,
    col: usize,
    next: usize,
}

impl<const N: usize> WindowStrip<'_, '_, N> {
    /// The first of the columns of the product that belong here.
    pub(super) fn source(&self) -> usize {
        self.to.source + self.col
    }

    #[inline(always)]
    pub(super) fn write(&mut self, position: usize, row: &[f32; N]) {
        // A tile has room after the last position, so this needs its own check.
        assert!(position == self.next && position < self.to.count);
        self.to.write(self.col, position, row);
        self.next += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::super::Isa;
    use super::super::tests::{bits, compute, noise};
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    fn shape(heads: usize, width: usize, capacity: usize) -> CacheShape {
        CacheShape {
            heads,
            state: heads * width,
            capacity,
        }
    }

    fn check(window: &WindowHeads, rows: Rows<'_>) {
        assert_eq!(window.len(), rows.count());
        let (state, width) = (window.state(), window.width());
        for position in 0..rows.count() {
            for head in 0..window.heads() {
                for (role, got) in window.at(head, position).iter().enumerate() {
                    let expected = &rows.row(position)[role * state + head * width..][..width];
                    assert_eq!(bits(got), bits(expected), "{role}, {head}, {position}");
                }
            }
        }
    }

    /// Bands that begin and end anywhere in a tile, and some that cover several.
    #[test]
    fn rows_come_back_wherever_the_bands_are_cut() {
        let cuts: [&[usize]; 7] = [
            &[1],
            &[17],
            &[16, 48, 1],
            &[48, 32, 48, 5],
            &[64, 64],
            &[16, 160, 16, 16, 15],
            &[208, 3],
        ];
        for isa in Isa::all() {
            let compute = compute(isa, 3);
            for (heads, width) in [(1, 1), (3, 17), (2, 32), (2, 64)] {
                let mut window = compute.window_heads(shape(heads, width, 300));
                for counts in cuts {
                    let count: usize = counts.iter().sum();
                    let data = noise(count * 3 * heads * width, 7);
                    let rows = Rows::dense(&data, 3 * heads * width);
                    let fill = |bands: &mut [WindowBand<'_>]| {
                        for band in bands {
                            let rows = rows.slice(band.first(), band.count());
                            if !width.is_multiple_of(LINE) {
                                band.write_rows(rows);
                                continue;
                            }
                            band.fill::<LINE>(compute.pool(), |strip| {
                                for i in 0..rows.count() {
                                    let row = &rows.row(i)[strip.source()..];
                                    strip.write(i, row.first_chunk().expect("a strip"));
                                }
                            });
                        }
                    };
                    let mut write = window.begin(count);
                    write.lend(counts.iter().copied(), fill);
                    write.commit();
                    check(&window, rows);
                    // The same with a loop for every band.
                    let mut write = window.begin(count);
                    for &count in counts {
                        write.lend(std::iter::once(count), fill);
                    }
                    write.commit();
                    check(&window, rows);
                }
            }
        }
    }

    /// Every way to leave a strip incomplete, or to write more than it has, after a whole window.
    #[test]
    fn a_window_with_a_position_wrong_is_never_shown() {
        let (heads, width) = (2, 32);
        let state = heads * width;
        let all: Vec<_> = (0..17).collect();
        let swapped: Vec<_> = (0..15).chain([16, 15]).collect();
        let twice: Vec<_> = (0..16).chain([15]).collect();
        let more: Vec<_> = (0..18).collect();
        let cases: [(&[usize], bool); 6] = [
            (&all, true),
            (&[], false),
            (&all[..16], false),
            (&swapped, false),
            (&twice, false),
            (&more, false),
        ];
        let old = noise(40 * 3 * state, 3);
        for isa in Isa::all() {
            let compute = compute(isa, 1);
            // The last strip of the queries, of the keys and of the values.
            for last in [state, 2 * state, 3 * state].map(|end| end - LINE) {
                for (positions, good) in cases {
                    let mut window = compute.window_heads(shape(heads, width, 40));
                    window.store(Rows::dense(&old, 3 * state));
                    let run = AssertUnwindSafe(|| {
                        let mut write = window.begin(17);
                        write.lend(std::iter::once(17), |bands| {
                            bands[0].fill::<LINE>(compute.pool(), |strip| {
                                let wrong = strip.source() == last;
                                for &position in if wrong { positions } else { &all } {
                                    strip.write(position, &[2.0; LINE]);
                                }
                            });
                        });
                        write.commit();
                    });
                    assert_eq!(catch_unwind(run).is_ok(), good, "{positions:?}");
                    assert_eq!(window.len(), if good { 17 } else { 0 });
                }
            }
        }
    }

    #[test]
    fn only_a_whole_window_can_be_shown() {
        let compute = compute(Isa::detect(), 1);
        let mut window = compute.window_heads(shape(1, 32, 64));
        let data = noise(64 * 96, 5);
        let rows = Rows::dense(&data, 96);
        let refused = |window: &mut WindowHeads, task: &dyn Fn(&mut WindowWrite<'_>)| {
            window.store(rows);
            let run = AssertUnwindSafe(|| {
                let mut write = window.begin(40);
                task(&mut write);
                write.commit();
            });
            assert!(catch_unwind(run).is_err());
            assert_eq!(window.len(), 0);
        };
        let once = std::iter::once::<usize>;
        let fill = |bands: &mut [WindowBand<'_>]| {
            for band in bands {
                band.write_rows(rows.slice(band.first(), band.count()));
            }
        };
        // Nothing at all, a part, and a band that nobody filled.
        refused(&mut window, &|_| ());
        refused(&mut window, &|write| write.lend(once(32), fill));
        refused(&mut window, &|write| {
            write.lend([32, 8].into_iter(), |bands| fill(&mut bands[..1]));
        });
        // Not in whole panels, and more than there are.
        refused(&mut window, &|write| write.lend([8, 32].into_iter(), fill));
        refused(&mut window, &|write| write.lend([32, 9].into_iter(), fill));
        // In another order.
        refused(&mut window, &|write| {
            write.lend([32, 8].into_iter(), |bands| {
                fill(bands);
                bands.swap(0, 1);
            });
        });
        // No band is filled twice.
        refused(&mut window, &|write| {
            write.lend(once(40), |bands| {
                fill(bands);
                fill(bands);
            });
        });
        // Whoever catches the panic of a writer has no way on either.
        refused(&mut window, &|write| {
            let lend = AssertUnwindSafe(|| write.lend(once(32), |_| panic!("gives up")));
            assert!(catch_unwind(lend).is_err());
            write.lend(once(8), fill);
        });
        refused(&mut window, &|write| {
            write.lend(once(40), |bands| {
                let half = AssertUnwindSafe(|| {
                    bands[0].fill::<LINE>(compute.pool(), |_| panic!("gives up"));
                });
                assert!(catch_unwind(half).is_err());
            });
        });
        window.store(rows);
        check(&window, rows);
    }

    /// It has all its positions, but this window has none of them.
    #[test]
    #[should_panic(expected = "positions are missing")]
    fn a_band_of_another_window_does_not_count() {
        let compute = compute(Isa::detect(), 1);
        let [mut window, mut other] = [(); 2].map(|()| compute.window_heads(shape(1, 32, 64)));
        let data = noise(40 * 96, 5);
        let [mut write, mut others] = [window.begin(40), other.begin(40)];
        write.lend(std::iter::once(40), |bands| {
            let exchange = AssertUnwindSafe(|| {
                others.lend(std::iter::once(40), |others| {
                    others[0].write_rows(Rows::dense(&data, 96));
                    std::mem::swap(&mut bands[0], &mut others[0]);
                });
            });
            assert!(catch_unwind(exchange).is_err());
        });
    }
}
