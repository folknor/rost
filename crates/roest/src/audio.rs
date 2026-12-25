//! The audio that every part of this crate takes, 16 kHz mono with a full scale of 1, and time in
//! it. [`from_pcm16`] and [`to_pcm16`] are the only conversions to and from 16-bit samples.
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
    StreamPosition::new(samples as u64).time()
}

/// What a sample of 1.0 is in 16-bit PCM. The magnitude of `i16::MIN`, not `i16::MAX`: it is what
/// sound servers and audio decoders use, every `i16` then has an exact `f32` within -1 to 1, and
/// dividing by it and multiplying by it lose nothing.
const PCM16_FULL_SCALE: f32 = -(i16::MIN as f32);

/// The sample that a 16-bit PCM value stands for. Exact, and [`to_pcm16`] gives the value back.
pub fn from_pcm16(value: i16) -> f32 {
    f32::from(value) / PCM16_FULL_SCALE
}

/// The nearest 16-bit PCM value. The ends of the range hold what lies beyond them, so 1.0 becomes
/// `i16::MAX`. What is not a number becomes 0.
///
/// Recordings are written and the wake word models are fed through this one conversion, so the
/// models get the same numbers from a recording as from the audio it was made of, if that was all
/// finite.
#[allow(clippy::cast_possible_truncation)]
pub fn to_pcm16(sample: f32) -> i16 {
    // A cast from float to integer saturates.
    (sample * PCM16_FULL_SCALE).round() as i16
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
        let rate = SAMPLE_RATE as u64;
        #[allow(clippy::cast_possible_truncation)]
        let nanos = ((self.0 % rate) * SAMPLE_NANOS) as u32;
        Duration::new(self.0 / rate, nanos)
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
    fn pcm16_survives_a_round_trip() {
        for value in i16::MIN..=i16::MAX {
            let sample = from_pcm16(value);
            assert!((-1.0..1.0).contains(&sample));
            assert_eq!(to_pcm16(sample), value);
        }
        assert_eq!(from_pcm16(i16::MIN).to_bits(), (-1.0f32).to_bits());
        assert_eq!(to_pcm16(1.0), i16::MAX);
        assert_eq!(to_pcm16(-1.5), i16::MIN);
        assert_eq!(to_pcm16(0.6 / 32768.0), 1);
    }

    #[test]
    fn the_last_stream_position_keeps_its_fractional_second() {
        let expected = u128::from(u64::MAX) * u128::from(SAMPLE_NANOS);
        assert_eq!(StreamPosition::new(u64::MAX).time().as_nanos(), expected);
        assert_eq!(duration(usize::MAX).as_nanos(), usize::MAX as u128 * 62_500);
    }

    #[test]
    fn time_in_the_audio_is_exact() {
        assert_eq!(duration(1), Duration::from_nanos(62_500));
        assert_eq!(duration(3 * SAMPLE_RATE), Duration::from_secs(3));
        let at = StreamPosition::START + SAMPLE_RATE + 160;
        assert_eq!(at.time(), Duration::from_millis(1010));
        assert_eq!(at.before(160).time(), Duration::from_secs(1));
    }
}
