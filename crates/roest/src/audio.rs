//! The audio that every part of this crate takes, 16 kHz mono with a full scale of 1, and time in
//! it. [`from_pcm16`] and [`to_pcm16`] are the only conversions to and from 16-bit samples.
//!
//! A sample is audio if it is finite and at most [`MAX_SAMPLE`] in size. Whatever takes samples
//! refuses anything else by that one rule, which [`check`] applies to a slice. A bad sample is a hole
//! in the audio, never silence and never sound. In audio that arrives bit by bit, what came before
//! it still counts, and what comes after it does not follow. A clip that is all there is refused
//! whole.
//!
//! Samples do not show at which rate they were taken or how many channels they hold, so nothing
//! here can check that. Whoever opens the source has to, as `wav` does for files.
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

/// The largest magnitude that counts as audio, 40 dB over full scale. Resampling and a raised
/// volume take real sound past 1, so that much is let through and nothing is cut off. This is no
/// promise that the models do well on such audio. It finds gross mistakes, mostly audio in
/// whole numbers of 16 bits that was not scaled down, and far beyond it a network's numbers overflow.
pub const MAX_SAMPLE: f32 = 100.0;

/// The first sample that is not audio, counted from the start of what was given. Its value is not
/// kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotAudio {
    pub at: usize,
}

impl fmt::Display for NotAudio {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "sample {} is not finite or more than {MAX_SAMPLE} times full scale",
            self.at
        )
    }
}

impl std::error::Error for NotAudio {}

fn is_audio(sample: f32) -> bool {
    // Not a number is not in any range.
    (-MAX_SAMPLE..=MAX_SAMPLE).contains(&sample)
}

/// Whether every sample is audio.
pub fn check(audio: &[f32]) -> Result<(), NotAudio> {
    match audio.iter().position(|&sample| !is_audio(sample)) {
        Some(at) => Err(NotAudio { at }),
        None => Ok(()),
    }
}

/// A sample that is audio. Only this module makes one from a number, and the default is silence, so
/// what takes them has nothing to check.
#[cfg(feature = "wake")]
#[derive(Clone, Copy, Default)]
pub(crate) struct Sample(f32);

#[cfg(feature = "wake")]
impl Sample {
    pub(crate) fn get(self) -> f32 {
        self.0
    }
}

/// A whole clip must pass before a model hears any of it.
#[cfg(feature = "wake")]
pub(crate) fn checked(audio: &[f32]) -> Result<impl Iterator<Item = Sample> + '_, NotAudio> {
    check(audio)?;
    Ok(audio.iter().copied().map(Sample))
}

/// Stop at the first gap as the samples are consumed.
#[cfg(feature = "listen")]
pub(crate) fn until_bad(audio: &[f32]) -> impl Iterator<Item = Sample> + '_ {
    audio
        .iter()
        .copied()
        .map_while(|x| is_audio(x).then_some(Sample(x)))
        .fuse()
}

/// The samples up to the first that is not audio, if there is one.
#[cfg(all(feature = "wake", any(feature = "live", test)))]
pub(crate) fn admit(audio: &[f32]) -> (Vec<Sample>, Option<NotAudio>) {
    let bad = check(audio).err();
    let good = bad.map_or(audio.len(), |bad| bad.at);
    (audio[..good].iter().copied().map(Sample).collect(), bad)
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
/// `i16::MAX`.
///
/// This only converts. It has a value for everything, 0 for what is not a number, and does not say
/// whether that was audio. Whoever has samples that nobody checked calls [`check`] first, as the
/// writer of WAV files does.
///
/// Recordings are written and the wake word models are fed through this one conversion, so the
/// models get the same numbers from a recording as from the audio it was made of. Speech detection
/// and transcription get the samples as they are. So for them a recording differs by the rounding,
/// and by what it cuts off where the audio went past full scale.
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

/// The values that the entrances to this crate are tested with.
#[cfg(test)]
pub(crate) mod values {
    use super::MAX_SAMPLE;

    pub const AUDIO: [f32; 12] = [
        0.0,
        -0.0,
        f32::MIN_POSITIVE / 2.0,
        1.0,
        -1.0,
        1.01,
        -1.01,
        2.0,
        MAX_SAMPLE.next_down(),
        -MAX_SAMPLE.next_down(),
        MAX_SAMPLE,
        -MAX_SAMPLE,
    ];

    pub const NOT_AUDIO: [f32; 10] = [
        MAX_SAMPLE.next_up(),
        -MAX_SAMPLE.next_up(),
        101.0,
        i16::MIN as f32,
        i16::MAX as f32,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
}

/// Samples for a test that starts behind the entrance.
#[cfg(all(test, feature = "wake"))]
pub(crate) fn samples(audio: &[f32]) -> Vec<Sample> {
    let (samples, bad) = admit(audio);
    assert_eq!(bad, None);
    samples
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_bad_sample_is_found_wherever_it_is() {
        assert_eq!(check(&[]), Ok(()));
        assert_eq!(check(&values::AUDIO), Ok(()));
        for bad in values::NOT_AUDIO {
            for at in 0..=values::AUDIO.len() {
                let mut audio = values::AUDIO.to_vec();
                audio.insert(at, bad);
                audio.push(f32::NAN);
                assert_eq!(check(&audio), Err(NotAudio { at }), "{bad}");
            }
        }
    }

    #[cfg(feature = "wake")]
    #[test]
    fn what_is_admitted_is_unchanged_and_ends_before_the_bad_sample() {
        let bits = |samples: &[Sample]| -> Vec<u32> {
            samples
                .iter()
                .map(|sample| sample.get().to_bits())
                .collect()
        };
        let expected = values::AUDIO.map(f32::to_bits);
        assert_eq!(bits(&samples(&values::AUDIO)), expected);
        for bad in values::NOT_AUDIO {
            let audio = [&values::AUDIO[..], &[bad], &values::AUDIO].concat();
            let (good, found) = admit(&audio);
            assert_eq!(bits(&good), expected);
            assert_eq!(found, Some(NotAudio { at: good.len() }));
        }
    }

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
        let clipped = values::AUDIO.map(to_pcm16);
        let (low, high) = (i16::MIN, i16::MAX);
        assert_eq!(
            clipped,
            [0, 0, 0, high, low, high, low, high, high, low, high, low]
        );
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
