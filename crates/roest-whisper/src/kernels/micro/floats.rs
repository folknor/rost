use super::*;
use crate::kernels::buffer::Lines;

entry! {
    /// Accumulate one slice of the product, starting from zero for the first slice. A
    /// panel contains one line per column.
    float_products => float_products_body(start: bool, inputs: Rows<'_>, panel: &[Line], sums: &mut [[f32; LINE]])
}
/// Inputs that the float kernel takes at once: as many as the 16 registers have room for.
pub(in crate::kernels) const FLOAT_INPUTS: usize = 6;

/// A line of 16 values, as the kernels read it.
pub(in crate::kernels) trait Unit: Copy {
    fn load<S: Simd>(&self, s: S) -> [S::F; 2];
}

impl Unit for Line {
    #[inline(always)]
    fn load<S: Simd>(&self, s: S) -> [S::F; 2] {
        s.load_line(self)
    }
}

impl Unit for Bf16Line {
    #[inline(always)]
    fn load<S: Simd>(&self, s: S) -> [S::F; 2] {
        s.load_bf16(self)
    }
}

/// Each segment holds `depth` contiguous lines, with `stride` lines between segment starts.
#[derive(Clone, Copy)]
pub(in crate::kernels) struct Panel<'a, U = Line> {
    pub(in crate::kernels) data: &'a [U],
    pub(in crate::kernels) depth: usize,
    pub(in crate::kernels) segments: usize,
    pub(in crate::kernels) stride: Lines,
}

impl<'a, U> Panel<'a, U> {
    pub(in crate::kernels) fn dense(data: &'a [U]) -> Self {
        Self {
            data,
            depth: data.len(),
            segments: 1,
            stride: Lines(0),
        }
    }

    /// Whether it has `rows` lines, all of them inside `data`.
    #[inline(always)]
    fn fits(&self, rows: usize) -> bool {
        self.depth.checked_mul(self.segments) == Some(rows)
            && self
                .segments
                .checked_sub(1)
                .and_then(|last| last.checked_mul(self.stride.0))
                .and_then(|start| start.checked_add(self.depth))
                .is_some_and(|end| end <= self.data.len())
    }
}

/// Adds to the sums of each input its values times the lines of `panel`.
#[inline(always)]
pub(in crate::kernels) fn float_tiles<S: Simd, U: Unit>(
    s: S,
    inputs: Rows<'_>,
    panel: Panel<'_, U>,
    sums: &mut [[f32; LINE]],
) {
    accumulate_tiles(s, inputs, panel, sums, false);
}

#[inline(always)]
fn accumulate_tiles<S: Simd, U: Unit>(
    s: S,
    inputs: Rows<'_>,
    panel: Panel<'_, U>,
    sums: &mut [[f32; LINE]],
    start: bool,
) {
    assert_eq!(inputs.count(), sums.len());
    in_tiles!(sums, FLOAT_INPUTS, [1 2 3 4 5 6], |T, first, rest| {
        accumulate::<S, U, T>(s, inputs, first, panel, rest, start);
    });
}

#[inline(always)]
pub(in crate::kernels) fn float_tile<S: Simd, U: Unit, const T: usize>(
    s: S,
    inputs: Rows<'_>,
    first: usize,
    panel: Panel<'_, U>,
    sums: &mut [[f32; LINE]],
) {
    accumulate::<S, U, T>(s, inputs, first, panel, sums, false);
}

#[inline(always)]
fn accumulate<S: Simd, U: Unit, const T: usize>(
    s: S,
    inputs: Rows<'_>,
    first: usize,
    panel: Panel<'_, U>,
    sums: &mut [[f32; LINE]],
    start: bool,
) {
    assert!(panel.fits(inputs.width()));
    let sums = sums.first_chunk_mut::<T>().expect("a sum for each input");
    let mut input = [std::ptr::null(); T];
    let mut low = [s.splat(0.0); T];
    let mut high = low;
    for t in 0..T {
        input[t] = inputs.row(first + t).as_ptr();
        if !start {
            let (halves, _) = sums[t].as_chunks();
            low[t] = s.load(&halves[0]);
            high[t] = s.load(&halves[1]);
        }
    }
    let mut k = 0;
    for segment in 0..panel.segments {
        for row in 0..panel.depth {
            // SAFETY: `fits` says that this line is inside the data.
            let line = unsafe { panel.data.get_unchecked(segment * panel.stride.0 + row) };
            let [a, b] = line.load(s);
            for t in 0..T {
                // SAFETY: `k` counts the lines of the panel, as many as an input has values.
                let x = s.splat(unsafe { *input[t].add(k) });
                low[t] = s.mul_add(x, a, low[t]);
                high[t] = s.mul_add(x, b, high[t]);
            }
            k += 1;
        }
    }
    for t in 0..T {
        let (halves, _) = sums[t].as_chunks_mut();
        s.store(low[t], &mut halves[0]);
        s.store(high[t], &mut halves[1]);
    }
}

#[inline(always)]
fn float_products_body<S: Simd>(
    s: S,
    start: bool,
    inputs: Rows<'_>,
    panel: &[Line],
    sums: &mut [[f32; LINE]],
) {
    accumulate_tiles(s, inputs, Panel::dense(panel), sums, start);
}

/// The products of each input with one panel of keys, times `scale`. They replace the line `panel` of
/// its scores, and its lanes of `highest` are raised to them.
#[inline(always)]
pub(in crate::kernels) fn score_tiles<S: Simd, const PANELS: usize>(
    s: S,
    inputs: Rows<'_>,
    keys: &[Line],
    panel: usize,
    scale: S::F,
    highest: &mut [S::F],
    scores: &mut [[[f32; LINE]; PANELS]],
) {
    assert_eq!(
        (highest.len(), scores.len()),
        (inputs.count(), inputs.count())
    );
    in_tiles!(highest, FLOAT_INPUTS, [1 2 3 4 5 6], |T, first, highest| {
        let inputs = inputs.slice(first, T);
        score_tile::<S, PANELS, T>(s, inputs, keys, panel, scale, highest, &mut scores[first..]);
    });
}

/// [`float_tile`] for sums that begin and end here, so that they never leave the registers.
#[inline(always)]
fn score_tile<S: Simd, const PANELS: usize, const T: usize>(
    s: S,
    inputs: Rows<'_>,
    keys: &[Line],
    panel: usize,
    scale: S::F,
    highest: &mut [S::F],
    scores: &mut [[[f32; LINE]; PANELS]],
) {
    assert_eq!(keys.len(), inputs.width());
    let highest = highest
        .first_chunk_mut::<T>()
        .expect("maxima for each input");
    let scores = scores
        .first_chunk_mut::<T>()
        .expect("scores for each input");
    let input: [_; T] = std::array::from_fn(|t| inputs.row(t).as_ptr());
    let mut low = [s.splat(0.0); T];
    let mut high = low;
    for (k, line) in keys.iter().enumerate() {
        let [a, b] = line.load(s);
        for t in 0..T {
            // SAFETY: there are as many lines as an input has values.
            let x = s.splat(unsafe { *input[t].add(k) });
            low[t] = s.mul_add(x, a, low[t]);
            high[t] = s.mul_add(x, b, high[t]);
        }
    }
    for t in 0..T {
        // Not part of the last addition, which would round differently.
        let (a, b) = (s.mul(low[t], scale), s.mul(high[t], scale));
        highest[t] = s.max(s.max(highest[t], a), b);
        let (halves, _) = scores[t][panel].as_chunks_mut();
        s.store(a, &mut halves[0]);
        s.store(b, &mut halves[1]);
    }
}

#[cfg(feature = "bench")]
entry! { narrow => narrow_body(start:bool,inputs:Rows<'_>,panel:&[Line],sums:&mut [[f32;LINE]]) }

#[cfg(feature = "bench")]
#[inline(always)]
fn narrow_body<S: Simd>(
    s: S,
    start: bool,
    inputs: Rows<'_>,
    panel: &[Line],
    sums: &mut [[f32; LINE]],
) {
    narrow_tiles::<S, 6>(s, start, inputs, panel, sums);
}

#[cfg(feature = "bench")]
entry! { eight => eight_body(start:bool,inputs:Rows<'_>,panel:&[Line],sums:&mut [[f32;LINE]]) }

#[cfg(feature = "bench")]
#[inline(always)]
fn eight_body<S: Simd>(
    s: S,
    start: bool,
    inputs: Rows<'_>,
    panel: &[Line],
    sums: &mut [[f32; LINE]],
) {
    narrow_tiles::<S, 8>(s, start, inputs, panel, sums);
}

#[cfg(feature = "bench")]
entry! { short => short_body(start:bool,inputs:Rows<'_>,panel:&[Line],sums:&mut [[f32;LINE]]) }

#[cfg(feature = "bench")]
#[inline(always)]
fn short_body<S: Simd>(
    s: S,
    start: bool,
    inputs: Rows<'_>,
    panel: &[Line],
    sums: &mut [[f32; LINE]],
) {
    assert_eq!(inputs.count(), sums.len());
    in_tiles!(sums, 4, [1 2 3 4], |T, first, rest| {
        accumulate::<S, Line, T>(s, inputs, first, Panel::dense(panel), rest, start);
    });
}

#[cfg(feature = "bench")]
#[inline(always)]
fn narrow_tiles<S: Simd, const N: usize>(
    s: S,
    start: bool,
    inputs: Rows<'_>,
    panel: &[Line],
    sums: &mut [[f32; LINE]],
) {
    assert_eq!(inputs.count(), sums.len());
    in_tiles!(sums, N, [1 2 3 4 5 6 7 8], |T, first, rest| {
        narrow_tile::<S, T>(s, start, inputs, first, panel, rest);
    });
}

#[cfg(feature = "bench")]
#[inline(always)]
fn narrow_tile<S: Simd, const T: usize>(
    s: S,
    start: bool,
    inputs: Rows<'_>,
    first: usize,
    panel: &[Line],
    rest: &mut [[f32; LINE]],
) {
    assert_eq!(inputs.width(), panel.len());
    let dst = rest.first_chunk_mut::<T>().expect("tile");
    let rows: [_; T] = std::array::from_fn(|t| inputs.row(first + t).as_ptr());
    for side in 0..2 {
        let mut totals = [s.splat(0.0); T];
        if !start {
            for t in 0..T {
                totals[t] = s.load(&dst[t].as_chunks().0[side]);
            }
        }
        for (k, line) in panel.iter().enumerate() {
            let w = s.load(&line.0.as_chunks().0[side]);
            for t in 0..T {
                // SAFETY: the panel has exactly the width of every row.
                let x = s.splat(unsafe { *rows[t].add(k) });
                totals[t] = s.add(s.mul(x, w), totals[t]);
            }
        }
        for t in 0..T {
            s.store(totals[t], &mut dst[t].as_chunks_mut().0[side]);
        }
    }
}

#[cfg(feature = "bench")]
impl Unit for crate::kernels::buffer::Adjacent {
    #[inline(always)]
    fn load<S: Simd>(&self, s: S) -> [S::F; 2] {
        s.adjacent(&self.0)
    }
}
