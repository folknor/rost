//! Memory for the vector kernels: aligned, so that no load crosses a cache line, and reused, so that
//! products of a few rows do not allocate each time.

use std::cell::RefCell;
use std::ops::{Deref, DerefMut};
use std::thread::LocalKey;

use super::matrix::Group;
use super::products::InputBlock;

pub const LINE: usize = 16;

/// A cache line of floats.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default)]
pub struct Line(pub [f32; LINE]);

/// Floats that start on a cache line. The length is rounded up to whole lines.
#[derive(Debug, Default)]
pub struct Buffer(Vec<Line>);

impl Buffer {
    /// At least `len` zeros.
    pub fn zeros(len: usize) -> Self {
        Self(vec![Line([0.0; LINE]); len.div_ceil(LINE)])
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

thread_local! {
    static LINES: Free<Line> = const { RefCell::new(Vec::new()) };
    static INPUTS: Free<InputBlock> = const { RefCell::new(Vec::new()) };
    static GROUPS: Free<Group> = const { RefCell::new(Vec::new()) };
}

/// What this thread has for the next call.
type Free<T> = RefCell<Vec<Vec<T>>>;

/// Calls `task` with `len` values that hold anything. Calls can be nested: each gets memory of its
/// own, and nothing stays borrowed from the thread while `task` runs.
fn reuse<T: Clone + Default, R>(
    free: &'static LocalKey<Free<T>>,
    len: usize,
    task: impl FnOnce(&mut [T]) -> R,
) -> R {
    let mut buffer = free.with_borrow_mut(Vec::pop).unwrap_or_default();
    if buffer.len() < len {
        buffer.resize(len, T::default());
    }
    let result = task(&mut buffer[..len]);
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
pub fn with_inputs<R>(len: usize, task: impl FnOnce(&mut [InputBlock]) -> R) -> R {
    reuse(&INPUTS, len, task)
}

/// The same for unpacked weights.
pub fn with_groups<R>(len: usize, task: impl FnOnce(&mut [Group]) -> R) -> R {
    reuse(&GROUPS, len, task)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_scratch_is_separate_and_aligned() {
        with_floats(20, |outer| {
            outer.fill(1.0);
            assert_eq!(outer.as_ptr().align_offset(64), 0);
            with_floats(40, |inner| {
                assert_eq!(inner.len(), 40);
                inner.fill(2.0);
            });
            assert!(outer.iter().all(|&x| x < 1.5));
        });
    }
}
