//! Memory for the vector kernels: aligned, so that no load crosses a cache line, and reused, so that
//! products of a few rows do not allocate each time.

use std::cell::RefCell;
use std::ops::{Deref, DerefMut};
use std::thread::LocalKey;

use super::gemm::{Blocks, InputBlock};
use super::matrix::{Group, GroupPair, MatrixError};
use super::simd::LANES;

/// Values side by side in a panel, of weights or of positions. Two vectors of floats, which are a
/// cache line.
pub const LINE: usize = 2 * LANES;

/// Distance in complete vectors of 16 values, for either f32 or bf16.
#[derive(Clone, Copy)]
pub(super) struct Lines(pub usize);

/// A cache line of floats.
#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
pub struct Line(pub [f32; LINE]);

impl std::fmt::Debug for Line {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Line").finish_non_exhaustive()
    }
}

// Lines are read and written as plain floats, so there can be nothing between them.
const _: () = assert!(size_of::<Line>() == LINE * size_of::<f32>());
const _: () = assert!(align_of::<Line>() == size_of::<Line>());

/// A line of 16 values in 16 bits each, the upper halves of their `f32`: word `i` has value `i` in its
/// high half and value `i + LANES` in its low half, so that one mask gives the first vector and one
/// shift the other.
#[repr(C, align(32))]
#[derive(Clone, Copy, Default)]
pub struct Bf16Line(pub [u32; LANES]);

impl std::fmt::Debug for Bf16Line {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bf16Line").finish_non_exhaustive()
    }
}

const _: () = assert!(align_of::<Bf16Line>() == size_of::<Bf16Line>());
const _: () = assert!(size_of::<Bf16Line>() == LINE * size_of::<Bf16>());

impl Bf16Line {
    pub(super) const SHIFT: i32 = u16::BITS.cast_signed();
    pub(super) const HIGH: u32 = 0xffff << Self::SHIFT;

    #[cfg(test)]
    pub fn get(&self, i: usize) -> Bf16 {
        let word = self.0[i % LANES];
        // The cast keeps the half that is asked for.
        #[allow(clippy::cast_possible_truncation)]
        if i < LANES {
            Bf16((word >> 16) as u16)
        } else {
            Bf16(word as u16)
        }
    }

    pub fn set(&mut self, i: usize, Bf16(x): Bf16) {
        let word = &mut self.0[i % LANES];
        *word = if i < LANES {
            (*word & !Self::HIGH) | u32::from(x) << Self::SHIFT
        } else {
            (*word & Self::HIGH) | u32::from(x)
        };
    }
}

/// The upper 16 bits of an f32, rounded to nearest with ties to even.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Bf16(pub u16);

impl From<f32> for Bf16 {
    fn from(x: f32) -> Self {
        let bits = x.to_bits();
        // The casts keep the upper half, which is what is meant.
        #[allow(clippy::cast_possible_truncation)]
        if x.is_nan() {
            // The quiet bit, so that a payload only in the lower half does not become infinity.
            Self((bits >> 16) as u16 | 0x0040)
        } else {
            // At most 0xff7f_ffff + 0x8000 for a finite value, so this cannot wrap.
            Self(((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16)
        }
    }
}

impl From<Bf16> for f32 {
    fn from(Bf16(x): Bf16) -> Self {
        f32::from_bits(u32::from(x) << 16)
    }
}

/// Floats that start on a cache line. The length is rounded up to whole lines.
#[derive(Default)]
pub struct Buffer(Vec<Line>);

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer").finish_non_exhaustive()
    }
}

/// Reserve the full destination before writing any packed weights.
pub(super) fn packing_space<T>(count: usize) -> Result<Vec<T>, MatrixError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| MatrixError::Allocation)?;
    Ok(values)
}

impl Buffer {
    pub(super) fn zeroed_lines(count: usize) -> Result<Self, MatrixError> {
        let mut lines = packing_space(count)?;
        lines.resize(count, Line::default());
        Ok(Self(lines))
    }

    /// Nothing yet, with room for at least `len` floats reserved. Reserving touches no memory, so
    /// pages that [`Self::grow`] never reaches cost nothing.
    pub fn reserved(len: usize) -> Self {
        Self(Vec::with_capacity(len.div_ceil(LINE)))
    }

    /// Makes it hold at least `len` floats, zeros where it held none. Within what was reserved
    /// nothing moves.
    pub fn grow(&mut self, len: usize) {
        let lines = len.div_ceil(LINE);
        if self.0.len() < lines {
            self.0.resize(lines, Line([0.0; LINE]));
        }
    }

    pub fn lines(&self) -> &[Line] {
        &self.0
    }
}

impl Deref for Buffer {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        // SAFETY: a `Line` is exactly its floats.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * LINE) }
    }
}

impl DerefMut for Buffer {
    fn deref_mut(&mut self) -> &mut [f32] {
        floats_mut(&mut self.0)
    }
}

fn floats_mut(lines: &mut [Line]) -> &mut [f32] {
    // SAFETY: a `Line` is exactly its floats, and they stay borrowed for as long as the slice.
    unsafe { std::slice::from_raw_parts_mut(lines.as_mut_ptr().cast(), lines.len() * LINE) }
}

/// Elements of memory that is used again without being cleared.
pub(crate) trait Scratch: Clone + Default {
    /// Element `i` of what tests leave behind in such memory.
    #[cfg(test)]
    fn stale(i: usize) -> Self;
}

impl Scratch for f32 {
    /// Large, so that a result it gets into with any weight is far off. It has to be finite: attention
    /// replays a query whose result is not, from the visible positions alone, and that would hide the
    /// mistake. Both signs come up, since a softmax does not show a large negative score.
    #[cfg(test)]
    fn stale(i: usize) -> Self {
        if i.is_multiple_of(2) { 1e12 } else { -1e12 }
    }
}

impl Scratch for Line {
    #[cfg(test)]
    fn stale(i: usize) -> Self {
        Self(std::array::from_fn(|lane| f32::stale(i + lane)))
    }
}

impl Scratch for InputBlock {
    #[cfg(test)]
    fn stale(i: usize) -> Self {
        Self {
            scale: f32::stale(i),
            correction: 12_345,
            values: [[101; _]; _],
        }
    }
}

impl Scratch for GroupPair {
    #[cfg(test)]
    fn stale(i: usize) -> Self {
        Self {
            scales: std::array::from_fn(|side| Group::stale(i + side).scales),
            weights: [[[23; _]; _]; _],
        }
    }
}

impl Scratch for Group {
    #[cfg(test)]
    fn stale(i: usize) -> Self {
        Self {
            scales: std::array::from_fn(|row| f32::stale(i + row)),
            weights: [[23; _]; _],
        }
    }
}

/// Hands `values` to a producer that writes all of them. What they hold until then means nothing,
/// and in tests it is replaced, to help show a value which the producer skips.
#[inline(always)]
pub(crate) fn unwritten<T: Scratch>(values: &mut [T]) -> &mut [T] {
    #[cfg(test)]
    {
        use std::cell::Cell;
        // Every other time the signs change, so that two runs are less likely to agree on a wrong result.
        thread_local!(static TURN: Cell<usize> = const { Cell::new(0) });
        let turn = TURN.replace(TURN.get() ^ 1);
        for (i, value) in values.iter_mut().enumerate() {
            *value = T::stale(i + turn);
        }
    }
    values
}

thread_local! {
    static LINES: Free<Line> = const { RefCell::new(Vec::new()) };
    static INPUTS: Free<InputBlock> = const { RefCell::new(Vec::new()) };
    static PAIRS: Free<GroupPair> = const { RefCell::new(Vec::new()) };
    static GROUPS: Free<Group> = const { RefCell::new(Vec::new()) };
}

/// What this thread has for the next call.
type Free<T> = RefCell<Vec<Vec<T>>>;

/// Calls `task` with `len` values that hold anything. Calls can be nested: each gets memory of its
/// own, and nothing stays borrowed from the thread while `task` runs.
fn reuse<T: Scratch, R>(
    free: &'static LocalKey<Free<T>>,
    len: usize,
    task: impl FnOnce(&mut [T]) -> R,
) -> R {
    let mut buffer = free.with_borrow_mut(Vec::pop).unwrap_or_default();
    if buffer.len() < len {
        buffer.resize(len, T::default());
    }
    let result = task(unwritten(&mut buffer[..len]));
    free.with_borrow_mut(|free| free.push(buffer));
    result
}

/// Calls `task` with `len` floats that hold anything, starting on a cache line.
pub fn with_floats<R>(len: usize, task: impl FnOnce(&mut [f32]) -> R) -> R {
    reuse(&LINES, len.div_ceil(LINE), |lines| {
        task(&mut floats_mut(lines)[..len])
    })
}

/// The same for quantized activations.
pub fn with_inputs<R>(len: Blocks, task: impl FnOnce(&mut [InputBlock]) -> R) -> R {
    reuse(&INPUTS, len.count(), task)
}

/// Paired groups for encoder strips.
pub fn with_pairs<R>(len: usize, task: impl FnOnce(&mut [GroupPair]) -> R) -> R {
    reuse(&PAIRS, len, task)
}

/// The same for unpacked weights.
pub fn with_groups<R>(len: usize, task: impl FnOnce(&mut [Group]) -> R) -> R {
    reuse(&GROUPS, len, task)
}

#[cfg(feature = "bench")]
pub(super) fn with_lines<R>(count: usize, task: impl FnOnce(&mut [Line]) -> R) -> R {
    reuse(&LINES, count, task)
}

#[cfg(feature = "bench")]
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Adjacent(pub [u16; LINE]);

#[cfg(all(feature = "bench", test))]
impl Adjacent {
    pub fn get(&self, i: usize) -> Bf16 {
        Bf16(self.0[i])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversized_panels_fail_before_initialization() {
        assert_eq!(
            Buffer::zeroed_lines(usize::MAX).expect_err("too many lines"),
            MatrixError::Allocation
        );
    }

    #[test]
    fn what_a_producer_skips_is_large_and_changes_sign() {
        let skip = || with_floats(3, |values| (values[1], values[2]));
        let (first, second) = (skip(), skip());
        assert!(first.0.abs() > 1e11 && first.1.abs() > 1e11);
        assert!((first.0 - second.0).abs() > 1e11 && (first.1 - second.1).abs() > 1e11);
    }

    #[test]
    fn nested_scratch_is_separate_and_aligned() {
        let (outer_ptr, inner_ptr) = with_floats(20, |outer| {
            outer.fill(1.0);
            assert_eq!(outer.as_ptr().align_offset(align_of::<Line>()), 0);
            let inner_ptr = with_floats(40, |inner| {
                assert_eq!(inner.len(), 40);
                inner.fill(2.0);
                inner.as_ptr()
            });
            assert!(outer.iter().all(|&x| x < 1.5));
            (outer.as_ptr(), inner_ptr)
        });
        with_floats(20, |outer| {
            assert_eq!(outer.as_ptr(), outer_ptr);
            with_floats(40, |inner| assert_eq!(inner.as_ptr(), inner_ptr));
        });
    }
}
