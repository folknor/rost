//! Compare powers within one stretch of audio so microphone gain does not decide the cut.
//!
//! The samples are those the spectrogram hears, and everything here is `f64`, so no sample makes a
//! power overflow.

use crate::mel::heard;
use crate::{FRAMES_PER_SECOND, Frames, SAMPLES_PER_FRAME};

/// In frames: 100 ms.
const PAUSE_HALF_WIDTH: usize = FRAMES_PER_SECOND / 10;
const MIN_ACTIVITY_CONTRAST: f64 = 16.0;
const MAX_ACTIVITY_ATTENUATION: f64 = 100.0;
const MIN_PAUSE_ATTENUATION: f64 = 10.0;

pub(super) struct Power {
    frames: Vec<f64>,
    loud: f64,
}

impl Power {
    /// One power per complete 10 ms frame. Call only on a nonempty run of frames.
    pub fn new(samples: &[f32]) -> Self {
        let frames: Vec<f64> = samples
            .as_chunks::<SAMPLES_PER_FRAME>()
            .0
            .iter()
            .map(|row| row.iter().map(|&x| heard(x)).map(|x| x * x).sum())
            .collect();
        let loud = levels(&frames).1;
        Self { frames, loud }
    }

    /// A steady fan can be loud and a quiet room can have variation. Require both level and
    /// contrast.
    fn active(&self, part: &[f64]) -> bool {
        let (low, high) = levels(part);
        high > low * MIN_ACTIVITY_CONTRAST && high * MAX_ACTIVITY_ATTENUATION >= self.loud
    }

    pub fn active_from(&self, start: Frames) -> bool {
        self.active(&self.frames[start.get()..])
    }

    fn energy(&self, centre: usize) -> f64 {
        self.frames[centre - PAUSE_HALF_WIDTH..centre + PAUSE_HALF_WIDTH]
            .iter()
            .sum()
    }

    fn mean_power(&self, centre: usize) -> f64 {
        self.energy(centre) / (2 * PAUSE_HALF_WIDTH) as f64
    }

    #[cfg(test)]
    pub fn depth_db(&self, centre: Frames) -> Option<f64> {
        let mean = self.mean_power(centre.get());
        (self.loud > 0.).then(|| 10. * (self.loud.log10() - mean.log10()))
    }

    /// First centre with the quietest 200 ms among those that qualify. Sum each candidate
    /// afresh so rounding in a running sum cannot move the cut. Unless forced, require
    /// activity on both sides and a pause at least 10 dB down from the louder frames.
    pub fn quietest(&self, centres: impl Iterator<Item = usize>, force: bool) -> Option<Frames> {
        let mut candidates: Vec<_> = centres
            .filter(|&i| force || self.mean_power(i) <= self.loud / MIN_PAUSE_ATTENUATION)
            .map(|i| (self.energy(i), i))
            .collect();
        candidates.sort_unstable_by(|(a, i), (b, j)| a.total_cmp(b).then(i.cmp(j)));
        candidates.into_iter().find_map(|(_, cut)| {
            (force || self.active(&self.frames[..cut]) && self.active(&self.frames[cut..]))
                .then_some(Frames::new(cut))
        })
    }
}

/// Tenth and ninetieth percentiles, insensitive to an isolated click.
fn levels(power: &[f64]) -> (f64, f64) {
    let mut sorted = power.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    (sorted[power.len() / 10], sorted[9 * power.len() / 10])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Loud and soft frames in turn, with a pause around frame 60. The gain is a power of two, so
    /// that it changes no digit.
    fn sound(gain: f32) -> Vec<f32> {
        (0..100)
            .flat_map(|i| {
                let level = match i {
                    50..70 => 0.0,
                    _ if i % 2 == 0 => 1.0,
                    _ => 0.125,
                };
                [level * gain; SAMPLES_PER_FRAME]
            })
            .collect()
    }

    fn cut(samples: &[f32], force: bool) -> Option<Frames> {
        Power::new(samples).quietest(20..80, force)
    }

    #[test]
    fn the_loudest_and_softest_samples_make_the_same_clear_cut() {
        // The square of the last three is infinite or zero as an f32.
        for exponent in [0, 7, 14, 126, 127, -100] {
            let samples = sound(2.0f32.powi(exponent));
            for force in [false, true] {
                assert_eq!(cut(&samples, force), Some(Frames::new(60)), "2^{exponent}");
            }
            let loud = Power::new(&samples).loud;
            assert!(loud.is_finite() && loud > 0.0);
        }
        // Without a pause there is no cut, however loud the sound is.
        let steady = vec![f32::MAX; 100 * SAMPLES_PER_FRAME];
        assert_eq!(cut(&steady, false), None);
    }

    #[test]
    fn a_sample_that_is_not_finite_counts_as_zero() {
        let mut zeros = sound(1.0);
        for (i, x) in zeros.iter_mut().enumerate() {
            if i % 7 < 3 {
                *x = 0.0;
            }
        }
        let mut bad = zeros.clone();
        let values = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        for (i, x) in bad.iter_mut().enumerate() {
            if i % 7 < 3 {
                *x = values[i % 7];
            }
        }
        let bits = |samples: &[f32]| -> Vec<u64> {
            let power = Power::new(samples);
            power.frames.iter().map(|x| x.to_bits()).collect()
        };
        assert_eq!(bits(&bad), bits(&zeros));
        assert_eq!(cut(&bad, false), Some(Frames::new(60)));
    }
}
