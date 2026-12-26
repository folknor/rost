//! The two grids that audio is counted on beside its samples: mel frames and encoder positions.
//!
//! A bare `usize` offset into audio is always samples, the index of a slice of them. Frames and
//! positions are types, and what turns one unit into another is a method here.
//!
//! A result that does not fit panics, also in a release build. A capped count would be no whole
//! number of the other unit, and would point at the wrong audio. No real clip comes near.

use std::fmt;
use std::ops::{Add, AddAssign, Sub};
use std::str::FromStr;
use std::time::Duration;

use crate::error::{Error, OptionError, Result};
use crate::{FRAMES_PER_POSITION, FRAMES_PER_SECOND, SAMPLES_PER_FRAME};

const SECOND_NANOS: usize = 1_000_000_000;
const FRAME_NANOS: usize = SECOND_NANOS / FRAMES_PER_SECOND;
const _: () = assert!(SECOND_NANOS.is_multiple_of(FRAMES_PER_SECOND));

/// Mel frames of 10 ms: a length of audio, or a distance from where a clip or window starts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Frames(usize);

impl Frames {
    pub const ZERO: Self = Self(0);

    pub const fn new(frames: usize) -> Self {
        Self(frames)
    }

    /// The complete frames in this many samples. What is left at the end is too little for one.
    pub const fn whole_in(samples: usize) -> Self {
        Self(samples / SAMPLES_PER_FRAME)
    }

    /// # Panics
    /// Panics if the frame count exceeds `usize::MAX`.
    pub const fn from_secs(seconds: usize) -> Self {
        Self(
            seconds
                .checked_mul(FRAMES_PER_SECOND)
                .expect("too many frames"),
        )
    }

    pub const fn get(self) -> usize {
        self.0
    }

    /// # Panics
    /// Panics if the sample count exceeds `usize::MAX`.
    pub const fn samples(self) -> usize {
        self.0
            .checked_mul(SAMPLES_PER_FRAME)
            .expect("too many samples")
    }

    pub const fn duration(self) -> Duration {
        let seconds = self.0 / FRAMES_PER_SECOND;
        let remainder = self.0 % FRAMES_PER_SECOND;
        // Less than a second in nanoseconds.
        #[allow(clippy::cast_possible_truncation)]
        Duration::new(seconds as u64, (remainder * FRAME_NANOS) as u32)
    }

    #[must_use]
    pub const fn saturating_sub(self, other: Self) -> Self {
        Self(self.0.saturating_sub(other.0))
    }
}

/// Encoder positions of 20 ms, the unit of a model's audio context and of its timestamps. Like
/// [`Frames`], a length or a distance. There is no upper bound: see [`ContextLength`] for what the
/// encoder can take.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Positions(usize);

impl Positions {
    pub const fn new(positions: usize) -> Self {
        Self(positions)
    }

    /// The fewest positions that hold all these frames.
    pub const fn covering(frames: Frames) -> Self {
        Self(frames.0.div_ceil(FRAMES_PER_POSITION))
    }

    pub const fn get(self) -> usize {
        self.0
    }

    /// # Panics
    /// Panics if the frame count exceeds `usize::MAX`.
    pub const fn frames(self) -> Frames {
        Frames(
            self.0
                .checked_mul(FRAMES_PER_POSITION)
                .expect("too many frames"),
        )
    }

    /// # Panics
    /// Panics if the sample count exceeds `usize::MAX`.
    pub const fn samples(self) -> usize {
        self.frames().samples()
    }

    #[must_use]
    pub const fn saturating_add(self, other: Self) -> Self {
        Self(self.0.saturating_add(other.0))
    }

    #[must_use]
    pub const fn saturating_sub(self, other: Self) -> Self {
        Self(self.0.saturating_sub(other.0))
    }
}

macro_rules! arithmetic {
    ($unit:ident) => {
        impl Add for $unit {
            type Output = Self;

            fn add(self, other: Self) -> Self {
                Self(self.0.checked_add(other.0).expect("the sum does not fit"))
            }
        }

        impl AddAssign for $unit {
            fn add_assign(&mut self, other: Self) {
                *self = *self + other;
            }
        }

        impl Sub for $unit {
            type Output = Self;

            fn sub(self, other: Self) -> Self {
                Self(
                    self.0
                        .checked_sub(other.0)
                        .expect("the difference is negative"),
                )
            }
        }

        impl fmt::Display for $unit {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.fmt(f)
            }
        }
    };
}

arithmetic!(Frames);
arithmetic!(Positions);

impl FromStr for Positions {
    type Err = std::num::ParseIntError;

    fn from_str(text: &str) -> std::result::Result<Self, Self::Err> {
        text.parse().map(Self)
    }
}

/// How much of its window the encoder computes: at least one position, at most
/// [`WINDOW_POSITIONS`](crate::WINDOW_POSITIONS).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextLength(Positions);

impl ContextLength {
    pub const FULL: Self = Self(crate::WINDOW_POSITIONS);

    /// The nearest length to this many positions that the encoder can take, no shorter than
    /// `minimum`.
    pub(crate) fn fitting(positions: Positions, minimum: Option<Self>) -> Self {
        let minimum = minimum.map_or(Positions(1), Self::positions);
        Self(positions.clamp(minimum, crate::WINDOW_POSITIONS))
    }

    pub const fn positions(self) -> Positions {
        self.0
    }

    pub const fn frames(self) -> Frames {
        self.0.frames()
    }
}

impl TryFrom<Positions> for ContextLength {
    type Error = Error;

    fn try_from(positions: Positions) -> Result<Self> {
        if (Positions(1)..=crate::WINDOW_POSITIONS).contains(&positions) {
            Ok(Self(positions))
        } else {
            Err(Error::Options(OptionError::AudioContext { positions }))
        }
    }
}

impl TryFrom<usize> for ContextLength {
    type Error = Error;

    fn try_from(positions: usize) -> Result<Self> {
        Positions(positions).try_into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions_accept_the_last_representable_input_and_reject_the_next() {
        let check = |scale: usize, convert: fn(usize) -> usize| {
            let last = usize::MAX / scale;
            assert_eq!(convert(last), last * scale);
            assert!(std::panic::catch_unwind(|| convert(last + 1)).is_err());
        };
        check(FRAMES_PER_SECOND, |n| Frames::from_secs(n).get());
        check(SAMPLES_PER_FRAME, |n| Frames(n).samples());
        check(FRAMES_PER_POSITION, |n| Positions(n).frames().get());
        check(FRAMES_PER_POSITION * SAMPLES_PER_FRAME, |n| {
            Positions(n).samples()
        });
    }

    #[test]
    fn sums_and_differences_never_wrap() {
        let refused = |work: fn() -> Frames| std::panic::catch_unwind(work).is_err();
        assert!(refused(|| Frames(usize::MAX) + Frames(1)));
        assert!(refused(|| Frames(1) - Frames(2)));
        assert!(refused(|| {
            let mut sum = Frames(usize::MAX);
            sum += Frames(1);
            sum
        }));
    }

    #[test]
    fn the_largest_frame_count_keeps_its_fractional_second() {
        let duration = Frames::new(usize::MAX).duration();
        assert_eq!(duration.as_millis(), usize::MAX as u128 * 10);
    }

    #[test]
    fn each_conversion_rounds_the_way_it_says() {
        assert_eq!(Frames::whole_in(0), Frames::ZERO);
        assert_eq!(Frames::whole_in(319), Frames(1));
        assert_eq!(Frames::whole_in(320), Frames(2));
        assert_eq!(Positions::covering(Frames(2)), Positions(1));
        assert_eq!(Positions::covering(Frames(3)), Positions(2));
        assert_eq!(Frames::from_secs(3).duration(), Duration::from_secs(3));
        assert_eq!(Frames(7).duration(), Duration::from_millis(70));
        assert_eq!(Positions(50).samples(), crate::SAMPLE_RATE);
    }

    #[test]
    fn only_what_the_encoder_can_take_is_a_context_length() {
        assert_eq!(ContextLength::FULL.frames(), Frames::from_secs(30));
        assert_eq!(
            ContextLength::try_from(crate::WINDOW_POSITIONS).ok(),
            Some(ContextLength::FULL)
        );
        assert!(ContextLength::try_from(crate::WINDOW_POSITIONS + Positions(1)).is_err());
        assert!(ContextLength::try_from(0).is_err());
    }
}
