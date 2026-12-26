use std::ops::{Add, AddAssign, Sub};
use std::time::Duration;

use crate::vad::FRAME_SAMPLES;

const FRAME: Duration = crate::audio::duration(FRAME_SAMPLES);

/// Whole frames of the detector, 32 ms each: a length, or a distance from where some audio starts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Frames(usize);

impl Frames {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);

    pub const fn new(frames: usize) -> Self {
        Self(frames)
    }

    /// The most frames that take no longer than this.
    pub const fn floor(time: Duration) -> Self {
        Self::count(time.as_nanos() / FRAME.as_nanos())
    }

    /// The fewest frames that take at least this long.
    pub const fn ceil(time: Duration) -> Self {
        Self::count(time.as_nanos().div_ceil(FRAME.as_nanos()))
    }

    const fn count(frames: u128) -> Self {
        // Only for times beyond any recording, which mean without end.
        if frames > usize::MAX as u128 {
            return Self(usize::MAX);
        }
        #[allow(clippy::cast_possible_truncation)]
        Self(frames as usize)
    }

    /// The complete frames in this many samples.
    pub const fn whole_in(samples: usize) -> Self {
        Self(samples / FRAME_SAMPLES)
    }

    pub const fn get(self) -> usize {
        self.0
    }

    /// The sample count, capped at `usize::MAX`.
    pub const fn samples(self) -> usize {
        self.0.saturating_mul(FRAME_SAMPLES)
    }

    pub const fn duration(self) -> Duration {
        let nanos = self.0 as u128 * FRAME.as_nanos();
        // Even u64::MAX frames take fewer than u64::MAX seconds.
        #[allow(clippy::cast_possible_truncation)]
        Duration::new(
            (nanos / 1_000_000_000) as u64,
            (nanos % 1_000_000_000) as u32,
        )
    }
}

impl Add for Frames {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }
}

impl AddAssign for Frames {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Sub for Frames {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self(self.0 - other.0)
    }
}

/// Assembles whole VAD frames from successive chunks of mono audio. It passes samples on without
/// looking at them.
pub struct FrameBuffer<T = f32> {
    samples: [T; FRAME_SAMPLES],
    len: usize,
}

impl<T: Copy + Default> Default for FrameBuffer<T> {
    fn default() -> Self {
        Self {
            samples: [T::default(); FRAME_SAMPLES],
            len: 0,
        }
    }
}

impl<T: Copy> FrameBuffer<T> {
    /// Advances the chunk by one frame, borrowing directly from it when possible.
    /// If no whole frame is available, retains the remaining samples and empties the chunk.
    pub fn next<'a, 'chunk: 'a>(
        &'a mut self,
        chunk: &mut &'chunk [T],
    ) -> Option<&'a [T; FRAME_SAMPLES]> {
        if self.len == 0
            && let Some((frame, rest)) = chunk.split_first_chunk()
        {
            *chunk = rest;
            return Some(frame);
        }

        let count = (FRAME_SAMPLES - self.len).min(chunk.len());
        let (head, rest) = chunk.split_at(count);
        self.samples[self.len..self.len + count].copy_from_slice(head);
        self.len += count;
        *chunk = rest;
        if self.len == FRAME_SAMPLES {
            self.clear();
            return Some(&self.samples);
        }
        None
    }

    /// Samples still waiting for a whole frame.
    pub fn tail(&self) -> &[T] {
        &self.samples[..self.len]
    }

    /// Discards the pending tail at a stream boundary.
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_time_survives_overflow_of_the_sample_count() {
        let frames = Frames::new(usize::MAX);
        assert_eq!(frames.samples(), usize::MAX);
        assert_eq!(
            frames.duration().as_nanos(),
            usize::MAX as u128 * 32_000_000
        );
        let hours = Duration::from_secs(75 * 3600);
        assert_eq!(Frames::floor(hours).duration(), hours);
    }

    #[test]
    fn durations_become_frames_with_the_rounding_asked_for() {
        let ms = Duration::from_millis;
        for (time, floor, ceil) in [
            (Duration::ZERO, 0, 0),
            (ms(1), 0, 1),
            (ms(32), 1, 1),
            (ms(2000), 62, 63),
            (ms(6000), 187, 188),
            (ms(8000), 250, 250),
            (ms(10_000), 312, 313),
            (ms(32) + Duration::from_nanos(1), 1, 2),
        ] {
            assert_eq!(Frames::floor(time), Frames(floor), "{time:?}");
            assert_eq!(Frames::ceil(time), Frames(ceil), "{time:?}");
        }
        assert_eq!(Frames(3).duration(), ms(96));
        assert_eq!(Frames::whole_in(1023), Frames::ONE);
    }

    #[test]
    fn assembles_in_order_and_clears_a_discontinuous_tail() {
        let audio: Vec<_> = (0..2 * FRAME_SAMPLES + 3).map(|i| i as f32).collect();
        let mut frames = FrameBuffer::default();
        let (mut first, mut rest) = audio.split_at(7);

        assert!(frames.next(&mut first).is_none());
        assert!(first.is_empty());
        assert_eq!(frames.tail(), &audio[..7]);
        assert_eq!(
            frames.next(&mut rest).expect("whole frame"),
            &audio[..FRAME_SAMPLES]
        );
        let direct = frames.next(&mut rest).expect("whole frame");
        assert_eq!(direct.as_ptr(), audio[FRAME_SAMPLES..].as_ptr());
        assert!(frames.next(&mut rest).is_none());
        assert_eq!(frames.tail(), &audio[2 * FRAME_SAMPLES..]);

        frames.clear();
        assert!(frames.tail().is_empty());
    }
}
