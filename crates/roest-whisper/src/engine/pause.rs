//! Compare powers within one stretch of audio so microphone gain does not decide the cut.

use crate::{FRAMES_PER_SECOND, Frames, SAMPLES_PER_FRAME};

/// In frames: 100 ms.
const PAUSE_HALF_WIDTH: usize = FRAMES_PER_SECOND / 10;
const MIN_ACTIVITY_CONTRAST: f32 = 16.0;
const MAX_ACTIVITY_ATTENUATION: f32 = 100.0;
const MIN_PAUSE_ATTENUATION: f32 = 10.0;

pub(super) struct Power {
    frames: Vec<f32>,
    loud: f32,
}

impl Power {
    /// One power per complete 10 ms frame. Call only on a nonempty run of frames.
    pub fn new(samples: &[f32]) -> Self {
        let frames: Vec<f32> = samples
            .as_chunks::<SAMPLES_PER_FRAME>()
            .0
            .iter()
            .map(|row| row.iter().filter(|x| x.is_finite()).map(|x| x * x).sum())
            .collect();
        let loud = levels(&frames).1;
        Self { frames, loud }
    }

    /// A steady fan can be loud and a quiet room can have variation. Require both level and
    /// contrast.
    fn active(&self, part: &[f32]) -> bool {
        let (low, high) = levels(part);
        high > low * MIN_ACTIVITY_CONTRAST && high * MAX_ACTIVITY_ATTENUATION >= self.loud
    }

    pub fn active_from(&self, start: Frames) -> bool {
        self.active(&self.frames[start.get()..])
    }

    fn energy(&self, centre: usize) -> f32 {
        self.frames[centre - PAUSE_HALF_WIDTH..centre + PAUSE_HALF_WIDTH]
            .iter()
            .sum()
    }

    fn mean_power(&self, centre: usize) -> f32 {
        self.energy(centre) / (2 * PAUSE_HALF_WIDTH) as f32
    }

    #[cfg(feature = "bench")]
    pub fn depth_db(&self, centre: Frames) -> Option<f32> {
        let mean = self.mean_power(centre.get());
        (self.loud > 0. && self.loud.is_finite() && mean.is_finite())
            .then(|| 10. * (self.loud.log10() - mean.log10()))
    }

    /// First centre with the quietest 200 ms among those that qualify. Sum each candidate
    /// afresh so rounding in a running sum cannot move the cut. Unless forced, require
    /// activity on both sides and a pause at least 10 dB down from the louder frames.
    pub fn quietest(&self, centres: impl Iterator<Item = usize>, force: bool) -> Option<Frames> {
        let mut candidates: Vec<_> = centres
            .filter(|&i| force || self.mean_power(i) <= self.loud / MIN_PAUSE_ATTENUATION)
            .map(|i| (self.energy(i).to_bits(), i))
            .collect();
        candidates.sort_unstable();
        candidates.into_iter().find_map(|(_, cut)| {
            (force || self.active(&self.frames[..cut]) && self.active(&self.frames[cut..]))
                .then_some(Frames::new(cut))
        })
    }
}

/// Tenth and ninetieth percentiles, insensitive to an isolated click.
fn levels(power: &[f32]) -> (f32, f32) {
    let mut sorted = power.to_vec();
    sorted.sort_unstable_by(f32::total_cmp);
    (sorted[power.len() / 10], sorted[9 * power.len() / 10])
}
