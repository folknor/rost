use super::*;
use crate::kernels::buffer::Lines;

entry! {
    /// Adds to `sums`, one for each input, the products of the input with the weights in `panel`, a
    /// line for each column.
    float_products => float_products_body(inputs: Rows<'_>, panel: &[Line], sums: &mut [[f32; LINE]])
}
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

/// Lines in memory: `segments` times `depth` of them, `step` from one to the next and `stride` from
/// one segment to the next.
#[derive(Clone, Copy)]
pub(in crate::kernels) struct Panel<'a, U = Line> {
    pub(in crate::kernels) data: &'a [U],
    pub(in crate::kernels) depth: usize,
    pub(in crate::kernels) step: Lines,
    pub(in crate::kernels) segments: usize,
    pub(in crate::kernels) stride: Lines,
}

impl<'a, U> Panel<'a, U> {
    pub(in crate::kernels) fn dense(data: &'a [U]) -> Self {
        Self {
            data,
            depth: data.len(),
            step: Lines(1),
            segments: 1,
            stride: Lines(0),
        }
    }

    /// Whether it has `rows` lines, all of them inside `data`.
    #[inline(always)]
    fn fits(&self, rows: usize) -> bool {
        let last = |count: usize, step: Lines| count.checked_sub(1)?.checked_mul(step.0);
        self.depth.checked_mul(self.segments) == Some(rows)
            && last(self.segments, self.stride)
                .zip(last(self.depth, self.step))
                .and_then(|(a, b)| a.checked_add(b))
                .is_some_and(|last| last < self.data.len())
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
    assert_eq!(inputs.count(), sums.len());
    let mut first = 0;
    while first < sums.len() {
        let rest = &mut sums[first..];
        let count = rest.len().min(S::FLOAT_INPUTS);
        match count {
            1 => float_tile::<S, U, 1>(s, inputs, first, panel, rest),
            2 => float_tile::<S, U, 2>(s, inputs, first, panel, rest),
            3 => float_tile::<S, U, 3>(s, inputs, first, panel, rest),
            4 => float_tile::<S, U, 4>(s, inputs, first, panel, rest),
            5 => float_tile::<S, U, 5>(s, inputs, first, panel, rest),
            _ => float_tile::<S, U, 6>(s, inputs, first, panel, rest),
        }
        first += count.min(6);
    }
}

#[inline(always)]
pub(in crate::kernels) fn float_tile<S: Simd, U: Unit, const T: usize>(
    s: S,
    inputs: Rows<'_>,
    first: usize,
    panel: Panel<'_, U>,
    sums: &mut [[f32; LINE]],
) {
    assert!(panel.fits(inputs.width()));
    let sums = sums.first_chunk_mut::<T>().expect("a sum for each input");
    let mut input = [std::ptr::null(); T];
    let mut low = [s.splat(0.0); T];
    let mut high = low;
    for t in 0..T {
        input[t] = inputs.row(first + t).as_ptr();
        let (halves, _) = sums[t].as_chunks();
        low[t] = s.load(&halves[0]);
        high[t] = s.load(&halves[1]);
    }
    let mut k = 0;
    for segment in 0..panel.segments {
        for row in 0..panel.depth {
            // SAFETY: `fits` says that this line is inside the data.
            let line = unsafe {
                panel
                    .data
                    .get_unchecked(segment * panel.stride.0 + row * panel.step.0)
            };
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
fn float_products_body<S: Simd>(s: S, inputs: Rows<'_>, panel: &[Line], sums: &mut [[f32; LINE]]) {
    float_tiles(s, inputs, Panel::dense(panel), sums);
}
