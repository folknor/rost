//! The audio that every part of this crate takes, 16 kHz mono, and time in it.
//!
//! A bare `usize` offset into audio is a number of samples from the start of the slice, clip or
//! recording it belongs to. [`StreamPosition`] is the clock of a stream that goes on across
//! recordings. The detector's frames are `vad::Frames`.

use std::fmt;
use std::ops::{Add, AddAssign};
use std::time::Duration;

/// Samples per second of the audio.
pub const SAMPLE_RATE: usize = 16_000;

#[cfg(feature = "transcribe")]
const _: () = assert!(SAMPLE_RATE == roest_whisper::SAMPLE_RATE);

const SAMPLE_NANOS: u64 = 1_000_000_000 / SAMPLE_RATE as u64;
const _: () = assert!(SAMPLE_NANOS * SAMPLE_RATE as u64 == 1_000_000_000);

/// How long this many samples last, exactly.
pub const fn duration(samples: usize) -> Duration {
    Duration::from_nanos(samples as u64 * SAMPLE_NANOS)
}

/// Samples since a stream began, which every sample fed counts toward, whatever is made of it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StreamPosition(u64);

impl StreamPosition {
    pub const START: Self = Self(0);

    pub const fn new(samples: u64) -> Self {
        Self(samples)
    }

    pub const fn get(self) -> u64 {
        self.0
    }

    /// How long the stream had lasted.
    pub const fn time(self) -> Duration {
        Duration::from_nanos(self.0 * SAMPLE_NANOS)
    }

    /// The position this many samples earlier.
    #[must_use]
    pub const fn before(self, samples: usize) -> Self {
        Self(self.0 - samples as u64)
    }
}

impl Add<usize> for StreamPosition {
    type Output = Self;

    fn add(self, samples: usize) -> Self {
        Self(self.0 + samples as u64)
    }
}

impl AddAssign<usize> for StreamPosition {
    fn add_assign(&mut self, samples: usize) {
        *self = *self + samples;
    }
}

impl fmt::Display for StreamPosition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_in_the_audio_is_exact() {
        assert_eq!(duration(1), Duration::from_nanos(62_500));
        assert_eq!(duration(3 * SAMPLE_RATE), Duration::from_secs(3));
        let at = StreamPosition::START + SAMPLE_RATE + 160;
        assert_eq!(at.time(), Duration::from_millis(1010));
        assert_eq!(at.before(160).time(), Duration::from_secs(1));
    }
}
