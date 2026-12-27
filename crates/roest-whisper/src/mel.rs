//! Whisper's log-mel spectrogram.
//!
//! It is computed for a whole clip of any length at once: the scaling depends on the loudest point
//! of the clip, so windows of it cannot be computed on their own. The clip counts as followed by
//! silence, as in Whisper and whisper.cpp, but frames that see nothing else are left out.
//!
//! Everything up to the logarithm is `f64`. No `f32` sample can overflow that, and for samples from
//! -1 to 1 the rounding errors are far below the floor of the logarithm. There are no kernels per
//! instruction set, since next to the encoder this is very little work.

mod fft;
mod filters;
mod spectrogram;

use std::ops::Range;
use std::sync::LazyLock;

pub use filters::MelFilters;
pub(crate) use spectrogram::Spectrogram;

use fft::Spectrum;
use filters::sparse;

use crate::cancel::Cancel;
use crate::error::Result;
use crate::kernels::Compute;
use crate::{Frames, MelWork, SAMPLES_PER_FRAME};

/// Samples in the window of one mel frame.
pub const FFT_SIZE: usize = 400;

/// Frequencies from zero to half the sample rate, both included.
pub(crate) const FREQUENCIES: usize = HALF + 1;

/// Samples of a frame's window before the start of its own 10 ms. Also the complex numbers in a
/// transform of `FFT_SIZE` real ones.
const HALF: usize = FFT_SIZE / 2;
const _: () = assert!(2 * HALF == FFT_SIZE);

/// The least energy the logarithm sees.
const ENERGY_FLOOR: f64 = 1e-10;

/// How far below the loudest point of the clip values can be, in powers of ten.
const RANGE: f32 = 8.0;

/// Frames that one task computes.
const TASK_FRAMES: usize = 16;

/// Frames computed or scaled between two questions to the caller whether to stop.
const BATCH_FRAMES: usize = 1024;

/// Roots and window coefficients depend only on the fixed transform size.
static SPECTRUM: LazyLock<Spectrum> = LazyLock::new(Spectrum::new);

/// The spectrogram of a clip, stored without the silence that fills a window up to 30 s.
///
/// Silence after the clip has the same value in every bin, because the logarithm has a floor and
/// the scaling looks at the whole clip. So one number stands for all of it. That number and the
/// scaling belong to this one finished clip: more audio could change every value.
///
/// Three lengths are easily confused. `audio_frames` is how many complete frames the
/// clip has, and decides when a transcription is done. [`Self::stored_frames`] can be a little
/// more, since a frame's window reaches past its own 10 ms. The encoder reads as many frames as
/// its context needs from a [`MelSection`], and that can be more than both.
#[derive(Clone, PartialEq)]
pub struct Mel {
    bins: usize,
    audio_frames: Frames,
    silence: f32,
    data: Vec<f32>,
}

impl std::fmt::Debug for Mel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mel").finish_non_exhaustive()
    }
}

/// A part of a clip's spectrogram, at the scale of the whole clip, followed by silence.
#[derive(Clone, Copy)]
pub struct MelSection<'a> {
    bins: usize,
    silence: f32,
    /// `[frames][bins]`
    rows: &'a [f32],
}

impl std::fmt::Debug for MelSection<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MelSection").finish_non_exhaustive()
    }
}

impl Mel {
    /// `data` is `[stored_frames][bins]`. Every frame after those must be `silence` in all bins.
    pub(crate) fn new(bins: usize, audio_frames: Frames, silence: f32, data: Vec<f32>) -> Self {
        assert!(bins > 0 && data.len().is_multiple_of(bins));
        Self {
            bins,
            audio_frames,
            silence,
            data,
        }
    }

    #[cfg(test)]
    pub fn bins(&self) -> usize {
        self.bins
    }

    pub fn audio_frames(&self) -> Frames {
        self.audio_frames
    }

    pub fn stored_frames(&self) -> Frames {
        Frames::new(self.data.len() / self.bins)
    }

    /// Everything from `start` on. Only silence if that is past the end.
    pub fn after(&self, start: Frames) -> MelSection<'_> {
        self.rows(start..self.stored_frames())
    }

    /// These frames alone, with silence in place of what comes after them. Only a section that
    /// reaches the real end of the clip has the extra frames that straddle that end.
    pub fn section(&self, frames: Range<Frames>) -> MelSection<'_> {
        if frames.end == self.audio_frames() {
            self.after(frames.start)
        } else {
            self.rows(frames)
        }
    }

    fn rows(&self, frames: Range<Frames>) -> MelSection<'_> {
        let row = |frame: Frames| frame.min(self.stored_frames()).get() * self.bins;
        MelSection {
            bins: self.bins,
            silence: self.silence,
            rows: &self.data[row(frames.start)..row(frames.end)],
        }
    }
}

impl MelSection<'_> {
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// Fills `out`, `[frames][bins]`, with the section from its start, and silence after it.
    ///
    /// The zeros that the convolutions want before and after their input are not part of this:
    /// those are true zeros, not silence, and the encoder adds them.
    /// Keep the clip scale even for a short window. Recovery can read
    /// different windows of the same spectrogram, each with its own padding.
    pub fn copy_to(&self, out: &mut [f32]) {
        assert!(out.len().is_multiple_of(self.bins));
        let (spoken, after) = out.split_at_mut(self.rows.len().min(out.len()));
        spoken.copy_from_slice(&self.rows[..spoken.len()]);
        after.fill(self.silence);
    }
}

/// The window loop uses the spectrogram for encoding and the samples for finding pauses
/// when planning the last windows and when recovering missed speech.
pub(crate) struct Input<'a> {
    pub samples: &'a [f32],
    pub mel: Mel,
    pub work: MelWork,
}

impl<'a> Input<'a> {
    /// A clip with nothing to reuse.
    pub fn new(
        filters: &MelFilters,
        compute: &Compute,
        samples: &'a [f32],
        cancel: Cancel<'_>,
    ) -> Result<Self> {
        let mel = log_mel(filters, compute, samples, cancel)?;
        let work = MelWork {
            computed_frames: mel.stored_frames().get(),
            ..MelWork::default()
        };
        Ok(Self { samples, mel, work })
    }
}

fn stored_frames(samples: usize) -> usize {
    if samples == 0 {
        0
    } else {
        (samples + HALF).div_ceil(SAMPLES_PER_FRAME)
    }
}

/// The spectrogram of a clip of 16 kHz samples, which may be empty or shorter than one window, or
/// longer than 30 s.
///
/// `audio_frames` of the result counts complete frames.
///
/// Samples that are not finite count as zero. The result is finite, whatever the samples.
pub fn log_mel(
    filters: &MelFilters,
    compute: &Compute,
    samples: &[f32],
    cancel: Cancel<'_>,
) -> Result<Mel> {
    cancel.check()?;
    #[cfg(feature = "bench")]
    crate::bench::stage("spectrogram");
    let bins = filters.bins();
    let mut data = vec![0.0; stored_frames(samples.len()) * bins];
    let floor = log_energy(0.0);
    let peaks = transform(filters, compute, samples, 0, &mut data, floor, cancel)?;
    let max = peaks.last().copied().unwrap_or(floor);
    scaled(data, samples.len(), bins, max, cancel)
}

/// Computes the frames from `offset` on into `data`, before scaling. Returns the
/// loudest value up to and including each of them, where `max` is that of the frames before.
fn transform(
    filters: &MelFilters,
    compute: &Compute,
    samples: &[f32],
    offset: usize,
    data: &mut [f32],
    mut max: f32,
    cancel: Cancel<'_>,
) -> Result<Vec<f32>> {
    let bins = filters.bins();
    let filters = sparse(filters);
    let spectrum = &*SPECTRUM;
    let mut peaks = vec![0.0; data.len() / bins];
    for (batch, rows) in data.chunks_mut(BATCH_FRAMES * bins).enumerate() {
        cancel.check()?;
        #[cfg(feature = "bench")]
        crate::bench::stage("spectrogram");
        let base = batch * BATCH_FRAMES;
        let local = &mut peaks[base..base + rows.len() / bins];
        let fill = |first: usize, rows: &mut [f32], peaks: &mut [f32]| {
            for (i, (row, peak)) in rows.chunks_exact_mut(bins).zip(peaks).enumerate() {
                let power = spectrum.power(&window_of(samples, offset + base + first + i));
                for (out, filter) in row.iter_mut().zip(&filters) {
                    *out = log_energy(filter.energy(&power));
                }
                *peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            }
        };
        if local.len() <= 2 * TASK_FRAMES {
            fill(0, rows, local);
        } else {
            let mut tasks: Vec<_> = rows
                .chunks_mut(TASK_FRAMES * bins)
                .zip(local.chunks_mut(TASK_FRAMES))
                .collect();
            compute.pool().for_each_chunk(&mut tasks, 1, &|task, pair| {
                let (rows, peaks) = &mut pair[0];
                fill(task * TASK_FRAMES, rows, peaks);
            });
        }
        // Only the prefix maximum crosses task boundaries. Keep one per frame
        // since a shorter request may stop anywhere inside a task.
        for peak in local {
            max = max.max(*peak);
            *peak = max;
        }
    }
    Ok(peaks)
}

fn scale(x: f32, max: f32) -> f32 {
    (x.max(max - RANGE) + 4.0) / 4.0
}

fn scaled(
    mut data: Vec<f32>,
    samples: usize,
    bins: usize,
    max: f32,
    cancel: Cancel<'_>,
) -> Result<Mel> {
    let floor = log_energy(0.0);
    for rows in data.chunks_mut(BATCH_FRAMES * bins) {
        cancel.check()?;
        #[cfg(feature = "bench")]
        crate::bench::stage("spectrogram");
        for x in rows {
            *x = scale(*x, max);
        }
    }
    Ok(Mel::new(
        bins,
        Frames::whole_in(samples),
        scale(floor, max),
        data,
    ))
}

/// A sample as everything in this crate that looks at sound hears it. There is no full scale: the
/// spectrogram and the search for pauses compare parts of a clip with each other. So every finite
/// sample is sound, and one that is not finite counts as zero.
///
/// The number is an `f64` since the square of an `f32` can overflow one, and a sum of them.
pub(crate) fn heard(sample: f32) -> f64 {
    if sample.is_finite() {
        f64::from(sample)
    } else {
        0.0
    }
}

/// The samples frame `frame` sees. Before the clip they are its mirror image, without repeating the
/// first sample. After it they are zeros, also in the mirror image of a very short clip.
fn window_of(samples: &[f32], frame: usize) -> [f64; FFT_SIZE] {
    let start = frame * SAMPLES_PER_FRAME;
    std::array::from_fn(|i| {
        let sample = samples.get((start + i).abs_diff(HALF)).copied();
        sample.map_or(0.0, heard)
    })
}

fn log_energy(energy: f64) -> f32 {
    // From -10 to a few hundred, so the cast only rounds.
    #[allow(clippy::cast_possible_truncation)]
    let log = energy.max(ENERGY_FLOOR).log10() as f32;
    log
}

#[cfg(test)]
mod tests;
