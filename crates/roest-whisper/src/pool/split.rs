//! Loops over data that is cut into pieces, one for each task.
//!
//! Pieces of one slice go to several threads at once. That is sound because `Lender::run` and
//! `Lender::run_bands` give every index to one call at most, also when another call panics, and
//! because no call still runs when they return or unwind. The views below stay in this file, so nothing else can pick a piece.

use super::Pool;
use std::marker::PhantomData;

/// All of the data, borrowed for as long as tasks take pieces of it.
struct Whole<'a, T> {
    start: *mut T,
    len: usize,
    data: PhantomData<&'a mut [T]>,
}

// SAFETY: a shared `Whole` only gives out pieces that do not overlap, see `piece` and `tile`, so
// this only moves `T`s between threads.
unsafe impl<T: Send> Sync for Whole<'_, T> {}

impl<'a, T> Whole<'a, T> {
    fn new(data: &'a mut [T]) -> Self {
        Self {
            start: data.as_mut_ptr(),
            len: data.len(),
            data: PhantomData,
        }
    }

    /// # Safety
    /// No other piece in use may overlap with this one.
    #[allow(clippy::mut_from_ref)]
    unsafe fn piece(&self, at: usize, len: usize) -> &mut [T] {
        assert!(at <= self.len && len <= self.len - at);
        // SAFETY: inside the data, which is borrowed for longer than `self`. The caller sees to it
        // that nothing else refers to this part.
        unsafe { std::slice::from_raw_parts_mut(self.start.add(at), len) }
    }

    /// The columns `cols` of the rows `rows`, each a start and a length, of data with `width`
    /// columns.
    ///
    /// # Safety
    /// No other piece in use may overlap with this one.
    unsafe fn tile(&self, width: usize, rows: (usize, usize), cols: (usize, usize)) -> Tile<'_, T> {
        let count = self.len / width;
        assert!(rows.0 < count && rows.1 <= count - rows.0);
        assert!(cols.0 < width && cols.1 <= width - cols.0);
        Tile {
            // SAFETY: this row and column are inside the data.
            start: unsafe { self.start.add(rows.0 * width + cols.0) },
            width,
            rows: rows.1,
            cols: cols.1,
            data: PhantomData,
        }
    }
}

/// Some columns of some rows. Neighbouring tiles lie between its rows in memory, so there is no
/// slice of all of it, not even for a moment.
pub struct Tile<'a, T> {
    start: *mut T,
    width: usize,
    rows: usize,
    cols: usize,
    data: PhantomData<&'a mut [T]>,
}

impl<'a, T> Tile<'a, T> {
    pub(crate) fn dense(data: &'a mut [T], width: usize) -> Self {
        assert!(width > 0 && data.len().is_multiple_of(width));
        Self {
            start: data.as_mut_ptr(),
            width,
            rows: data.len() / width,
            cols: width,
            data: PhantomData,
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn row(&mut self, i: usize) -> &mut [T] {
        assert!(i < self.rows);
        // SAFETY: the tile lies inside the data, has these columns to itself, and is borrowed for as
        // long as the slice.
        unsafe { std::slice::from_raw_parts_mut(self.start.add(i * self.width), self.cols) }
    }
}

impl Pool {
    /// Cuts `data` into pieces of `size`, the last one possibly shorter, and calls `task` with the
    /// number and the contents of each, spread over the threads.
    pub fn for_each_chunk<T: Send>(
        &self,
        data: &mut [T],
        size: usize,
        task: &(dyn Fn(usize, &mut [T]) + Sync),
    ) {
        assert!(size > 0);
        let len = data.len();
        let whole = Whole::new(data);
        self.lender.run(len.div_ceil(size), &|i| {
            let start = i * size;
            // SAFETY: each `i` comes once, and has a range of its own.
            let chunk = unsafe { whole.piece(start, size.min(len - start)) };
            task(i, chunk);
        });
    }

    /// Calls `task` with each of `bands`, spread over the threads. Threads that find no more of them
    /// help with the loops that `task` starts, so there can be fewer bands than threads.
    pub fn for_each_band<T: Send>(&self, bands: &mut [T], task: &(dyn Fn(&mut T) + Sync)) {
        let count = bands.len();
        let whole = Whole::new(bands);
        self.lender.run_bands(count, &|i| {
            // SAFETY: each `i` comes once.
            let band = unsafe { whole.piece(i, 1) };
            task(&mut band[0]);
        });
    }

    /// Divide all rows at the same panel boundaries. Ranges differ by
    /// at most one panel, counting a partial last panel as a whole one.
    pub(crate) fn for_each_strip<T: Send>(
        &self,
        data: &mut [T],
        width: usize,
        panel: usize,
        ranges: usize,
        task: &(dyn Fn(usize, &mut Tile<'_, T>) + Sync),
    ) {
        assert!(!data.is_empty() && width > 0 && data.len().is_multiple_of(width));
        let rows = data.len() / width;
        assert!(panel > 0 && ranges > 0);
        let panels = width.div_ceil(panel);
        let ranges = ranges.min(panels);
        let (size, extra) = (panels / ranges, panels % ranges);
        let whole = Whole::new(data);
        let start = |i: usize| (i * size + i.min(extra)).saturating_mul(panel);
        self.lender.run(ranges, &|i| {
            let first = start(i);
            let cols = start(i + 1).min(width) - first;
            // SAFETY: each i comes once, and consecutive boundaries give disjoint columns.
            let mut tile = unsafe { whole.tile(width, (0, rows), (first, cols)) };
            task(first, &mut tile);
        });
    }

    /// Cuts `data`, rows of `width` values, into tiles of `rows` rows and `cols` columns, the last ones
    /// possibly smaller. Calls `task` with the first row, the first column and the contents of each,
    /// spread over the threads.
    pub fn for_each_tile<T: Send>(
        &self,
        data: &mut [T],
        width: usize,
        (rows, cols): (usize, usize),
        task: &(dyn Fn(usize, usize, &mut Tile<'_, T>) + Sync),
    ) {
        assert!(width > 0 && rows > 0 && cols > 0 && data.len().is_multiple_of(width));
        let count = data.len() / width;
        let across = width.div_ceil(cols);
        let whole = Whole::new(data);
        self.lender.run(count.div_ceil(rows) * across, &|i| {
            let (row, col) = (i / across * rows, i % across * cols);
            let tall = (row, rows.min(count - row));
            let wide = (col, cols.min(width - col));
            // SAFETY: each `i` comes once, and has rows and columns that no other has both of.
            let mut tile = unsafe { whole.tile(width, tall, wide) };
            task(row, col, &mut tile);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::pool;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn strips_balance_panels_and_keep_the_partial_panel_last() {
        let pool = pool(3);
        for (width, ranges, sizes) in [
            (96 * 8, 11, vec![9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8]),
            (
                128 * 8 - 3,
                12,
                vec![11, 11, 11, 11, 11, 11, 11, 11, 10, 10, 10, 10],
            ),
            (9, 5, vec![1, 1]),
        ] {
            let mut data = vec![usize::MAX; 2 * width];
            pool.for_each_strip(&mut data, width, 8, ranges, &|first, tile| {
                for row in 0..2 {
                    tile.row(row).fill(first);
                }
            });
            for row in data.chunks_exact(width) {
                let mut start = 0;
                for &panels in &sizes {
                    let end = width.min(start + panels * 8);
                    assert!(row[start..end].iter().all(|&x| x == start));
                    start = end;
                }
                assert_eq!(start, width);
            }
        }
    }

    #[test]
    fn chunks_cover_the_data() {
        let pool = pool(3);
        let mut data = vec![0usize; 103];
        pool.for_each_chunk(&mut data, 10, &|i, chunk| {
            assert_eq!(chunk.len(), if i == 10 { 3 } else { 10 });
            chunk.fill(i);
        });
        assert!(data.iter().enumerate().all(|(at, &i)| i == at / 10));
        pool.for_each_chunk(&mut data[..0], 10, &|_, _| panic!("no chunks"));
    }

    #[test]
    fn tiles_cover_the_data() {
        let pool = pool(3);
        for region in [false, true] {
            for (size, tiles) in [
                ((2, 4), 9),
                ((5, 3), 4),
                ((9, 99), 1),
                ((1, 10), 5),
                ((1, 7), 10),
            ] {
                let mut data = vec![(0, 0, 0); 5 * 10];
                let seen = AtomicUsize::new(0);
                let mut cover = || {
                    pool.for_each_tile(&mut data, 10, size, &|row, col, tile| {
                        seen.fetch_add(1, Ordering::Relaxed);
                        for i in 0..tile.rows() {
                            assert_eq!(tile.row(i).len(), tile.cols());
                            for (j, value) in tile.row(i).iter_mut().enumerate() {
                                *value = (row + i, col + j, value.2 + 1);
                            }
                        }
                    });
                };
                if region {
                    pool.region(cover);
                } else {
                    cover();
                }
                assert_eq!(seen.into_inner(), tiles);
                for (at, &value) in data.iter().enumerate() {
                    assert_eq!(value, (at / 10, at % 10, 1));
                }
            }
        }
    }

    #[test]
    fn data_without_size_or_columns_to_spare_is_cut_too() {
        let pool = pool(3);
        let seen = AtomicUsize::new(0);
        pool.for_each_chunk(&mut [(); 25], 4, &|i, chunk| {
            assert_eq!(chunk.len(), if i == 6 { 1 } else { 4 });
            seen.fetch_add(chunk.len(), Ordering::Relaxed);
        });
        assert_eq!(seen.into_inner(), 25);
        let mut column = [0; 7];
        pool.for_each_tile(&mut column, 1, (3, 5), &|row, col, tile| {
            assert_eq!((tile.rows(), tile.cols(), col), (3.min(7 - row), 1, 0));
            for i in 0..tile.rows() {
                tile.row(i)[0] = row + i;
            }
        });
        assert_eq!(column, [0, 1, 2, 3, 4, 5, 6]);
        pool.for_each_tile(&mut column[..0], 4, (1, 1), &|_, _, _| panic!("no tiles"));
    }
}
