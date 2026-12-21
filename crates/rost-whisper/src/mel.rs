//! Whisper's log-mel spectrogram.
//!
//! It is computed for a whole clip of any length at once: the scaling depends on the loudest point
//! of the clip, so windows of it cannot be computed on their own. The clip counts as followed by
//! silence, as in Whisper and whisper.cpp, but frames that see nothing else are left out.
//!
//! Everything up to the logarithm is `f64`. No `f32` sample can overflow that, and for samples from
//! -1 to 1 the rounding errors are far below the floor of the logarithm. There are no kernels per
//! instruction set, since next to the encoder this is very little work.

use std::f64::consts::PI;

use crate::cancel::Cancel;
use crate::error::{Error, OptionError, Result};
use crate::kernels::Compute;
use crate::{FRAMES_PER_POSITION, SAMPLES_PER_FRAME, WINDOW_POSITIONS};

/// Samples in the window of one mel frame.
pub const FFT_SIZE: usize = 400;

/// Frequencies from zero to half the sample rate, both included.
const FREQUENCIES: usize = FFT_SIZE / 2 + 1;

/// Samples of a frame's window before the start of its own 10 ms.
const LEAD: usize = FFT_SIZE / 2;

/// The least energy the logarithm sees.
const ENERGY_FLOOR: f64 = 1e-10;

/// How far below the loudest point of the clip values can be, in powers of ten.
const RANGE: f32 = 8.0;

/// Frames that one task computes.
const TASK_FRAMES: usize = 16;

/// Frames between two questions to the caller whether to stop, one audio window.
const BATCH_FRAMES: usize = WINDOW_POSITIONS * FRAMES_PER_POSITION;

/// The filter bank that comes with a model.
#[derive(Clone, Debug, PartialEq)]
pub struct MelFilters {
    pub bins: usize,
    /// Frequencies per bin: `FFT_SIZE / 2 + 1`.
    pub frequencies: usize,
    /// `[bins][frequencies]`
    pub weights: Vec<f32>,
}

impl MelFilters {
    /// Refuses a filter bank of the wrong shape, or with a weight that is negative or not finite.
    /// Whether it has as many bins as the encoder wants is for the loader to check.
    pub fn validate(&self) -> Result<()> {
        if self.bins == 0
            || self.frequencies != FREQUENCIES
            || self.bins.checked_mul(self.frequencies) != Some(self.weights.len())
        {
            return Err(Error::Model(format!(
                "{} mel filter weights for {} bins of {} frequencies",
                self.weights.len(),
                self.bins,
                self.frequencies
            )));
        }
        if let Some(weight) = self.weights.iter().find(|w| !w.is_finite() || **w < 0.0) {
            return Err(Error::Model(format!("mel filter weight {weight}")));
        }
        Ok(())
    }
}

/// The spectrogram of a clip, stored without the silence that fills a window up to 30 s.
///
/// Silence after the clip has the same value in every bin, because the logarithm has a floor and
/// the scaling looks at the whole clip. So one number stands for all of it. That number and the
/// scaling belong to this one finished clip: more audio could change every value.
///
/// Three lengths are easily confused. `audio_frames` is how many complete frames of 10 ms the
/// clip has, and decides when a transcription is done. [`Self::stored_frames`] can be a little
/// more, since a frame's window reaches past its own 10 ms. The encoder asks for as many frames as its context needs, through
/// [`Self::copy_window`], and that can be more than both.
#[derive(Clone, Debug, PartialEq)]
pub struct Mel {
    bins: usize,
    audio_frames: usize,
    silence: f32,
    data: Vec<f32>,
}

impl Mel {
    /// `data` is `[stored_frames][bins]`. Every frame after those must be `silence` in all bins.
    pub(crate) fn new(bins: usize, audio_frames: usize, silence: f32, data: Vec<f32>) -> Self {
        assert!(bins > 0 && data.len().is_multiple_of(bins));
        Self {
            bins,
            audio_frames,
            silence,
            data,
        }
    }

    pub fn bins(&self) -> usize {
        self.bins
    }

    pub fn audio_frames(&self) -> usize {
        self.audio_frames
    }

    pub fn stored_frames(&self) -> usize {
        self.data.len() / self.bins
    }

    /// Isolate part of a window for a retry, keeping the scale of the whole clip. Only the
    /// part that reaches the real end gets the extra frames that straddle that end.
    pub(crate) fn section(&self, first: usize, frames: usize) -> Self {
        let end = first + frames;
        let stored = if end == self.audio_frames {
            self.stored_frames().saturating_sub(first)
        } else {
            frames
        };
        let mut data = vec![0.0; stored * self.bins];
        self.copy_window(first, &mut data);
        Self::new(self.bins, frames, self.silence, data)
    }

    /// Fills `out`, `[frames][bins]`, with the frames from `first` on, and silence after them.
    ///
    /// The zeros that the convolutions want before and after their input are not part of this:
    /// those are true zeros, not silence, and the encoder adds them.
    pub fn copy_window(&self, first: usize, out: &mut [f32]) {
        assert!(out.len().is_multiple_of(self.bins));
        let start = first.min(self.stored_frames()) * self.bins;
        let rest = &self.data[start..];
        let (spoken, after) = out.split_at_mut(rest.len().min(out.len()));
        spoken.copy_from_slice(&rest[..spoken.len()]);
        after.fill(self.silence);
    }
}

/// An append-only recording with reusable, unscaled log-mel frames.
/// Keep the samples for the boundary frames and the engine's recovery test.
/// A section is a new clip, with its own reflection, silence and scale.
#[derive(Default)]
pub struct Spectrogram {
    samples: Vec<f32>,
    // Only the worker preparing a section needs the cache. Appending audio
    // never takes the lock. Changing the start changes the frame grid.
    cache: std::sync::Mutex<Option<Prefix>>,
}

struct Prefix {
    start: usize,
    filters: MelFilters,
    data: Vec<f32>,
    /// Peak through each complete transform. A proposed cut or submit
    /// may need a shorter prefix than the preceding preview.
    peaks: Vec<f32>,
}

impl Spectrogram {
    pub fn append(&mut self, samples: &[f32]) {
        self.samples.extend_from_slice(samples);
    }

    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    pub(crate) fn section(
        &self,
        range: std::ops::Range<usize>,
        filters: &MelFilters,
        compute: &Compute,
        cancel: Cancel<'_>,
    ) -> Result<(Mel, usize, &[f32], bool)> {
        cancel.check()?;
        let samples = self.samples.get(range.clone()).ok_or_else(|| {
            Error::Options(OptionError::SpectrogramRange {
                range: range.clone(),
                samples: self.samples.len(),
            })
        })?;
        // Concurrent readers, even a caller re-entering from its cancellation
        // check, can always compute independently.
        let Ok(mut cache) = self.cache.try_lock() else {
            return Ok((
                log_mel(filters, compute, samples, cancel)?,
                0,
                samples,
                true,
            ));
        };
        if !cache
            .as_ref()
            .is_some_and(|p| p.start == range.start && &p.filters == filters)
        {
            filters.validate()?;
            *cache = Some(Prefix {
                start: range.start,
                filters: filters.clone(),
                data: Vec::new(),
                peaks: Vec::new(),
            });
        }
        let prefix = cache.as_mut().expect("installed above");
        // Frame i reads through i * 160 + 199, except that frame
        // zero also reflects sample 200. All later frames need fresh
        // right padding. Depending on the end this can be three frames.
        let stable = if samples.len() > LEAD {
            (samples.len() - LEAD) / SAMPLES_PER_FRAME + 1
        } else {
            0
        };
        let bins = filters.bins;
        let reused = prefix.peaks.len().min(stable);
        let len = stored_frames(samples.len()) * bins;
        let mut data = Vec::with_capacity(len);
        data.extend_from_slice(&prefix.data[..reused * bins]);
        data.resize(len, 0.0);
        let fresh = &mut data[reused * bins..];
        transform(filters, compute, samples, reused, fresh, cancel)?;
        let mut max = reused
            .checked_sub(1)
            .map_or_else(|| log_energy(0.0), |i| prefix.peaks[i]);
        let (fixed, edge) = fresh.split_at((stable - reused) * bins);
        for row in fixed.chunks_exact(bins) {
            max = row.iter().copied().fold(max, f32::max);
            prefix.peaks.push(max);
        }
        prefix.data.extend_from_slice(fixed);
        max = edge.iter().copied().fold(max, f32::max);
        drop(cache);
        let mel = scaled(data, samples.len(), bins, max, cancel)?;
        Ok((mel, reused, samples, false))
    }
}

fn stored_frames(samples: usize) -> usize {
    if samples == 0 {
        0
    } else {
        (samples + LEAD).div_ceil(SAMPLES_PER_FRAME)
    }
}

/// The spectrogram of a clip of 16 kHz samples, which may be empty or shorter than one window, or
/// longer than 30 s.
///
/// `audio_frames` of the result counts complete frames: `samples.len() / SAMPLES_PER_FRAME`.
///
/// Samples that are not finite count as zero. The result is finite, whatever the samples.
pub fn log_mel(
    filters: &MelFilters,
    compute: &Compute,
    samples: &[f32],
    cancel: Cancel<'_>,
) -> Result<Mel> {
    cancel.check()?;
    filters.validate()?;
    let bins = filters.bins;
    let mut data = vec![0.0; stored_frames(samples.len()) * bins];
    transform(filters, compute, samples, 0, &mut data, cancel)?;
    let max = data.iter().copied().fold(log_energy(0.0), f32::max);
    scaled(data, samples.len(), bins, max, cancel)
}

fn transform(
    filters: &MelFilters,
    compute: &Compute,
    samples: &[f32],
    offset: usize,
    data: &mut [f32],
    cancel: Cancel<'_>,
) -> Result<()> {
    let bins = filters.bins;
    let filters = sparse(filters);
    let spectrum = Spectrum::new();
    for (batch, rows) in data.chunks_mut(BATCH_FRAMES * bins).enumerate() {
        cancel.check()?;
        compute
            .pool()
            .for_each_chunk(rows, TASK_FRAMES * bins, &|task, rows| {
                let first = offset + batch * BATCH_FRAMES + task * TASK_FRAMES;
                for (i, row) in rows.chunks_exact_mut(bins).enumerate() {
                    let power = spectrum.power(&window_of(samples, first + i));
                    for (out, filter) in row.iter_mut().zip(&filters) {
                        *out = log_energy(filter.energy(&power));
                    }
                }
            });
    }
    Ok(())
}

fn scaled(
    mut data: Vec<f32>,
    samples: usize,
    bins: usize,
    max: f32,
    cancel: Cancel<'_>,
) -> Result<Mel> {
    let floor = log_energy(0.0);
    let scale = |x: f32| (x.max(max - RANGE) + 4.0) / 4.0;
    for rows in data.chunks_mut(BATCH_FRAMES * bins) {
        cancel.check()?;
        for x in rows {
            *x = scale(*x);
        }
    }
    let audio_frames = samples / SAMPLES_PER_FRAME;
    Ok(Mel::new(bins, audio_frames, scale(floor), data))
}

/// The samples frame `frame` sees. Before the clip they are its mirror image, without repeating the
/// first sample. After it they are zeros, also in the mirror image of a very short clip.
fn window_of(samples: &[f32], frame: usize) -> [f64; FFT_SIZE] {
    let start = frame * SAMPLES_PER_FRAME;
    std::array::from_fn(|i| {
        let sample = samples.get((start + i).abs_diff(LEAD)).copied();
        f64::from(sample.filter(|x| x.is_finite()).unwrap_or(0.0))
    })
}

fn log_energy(energy: f64) -> f32 {
    // From -10 to a few hundred, so the cast only rounds.
    #[allow(clippy::cast_possible_truncation)]
    let log = energy.max(ENERGY_FLOOR).log10() as f32;
    log
}

/// The frequencies that count for one mel bin.
struct Filter<'a> {
    first: usize,
    weights: &'a [f32],
}

impl Filter<'_> {
    fn energy(&self, power: &[f64; FREQUENCIES]) -> f64 {
        self.weights
            .iter()
            .zip(&power[self.first..])
            .map(|(&weight, power)| f64::from(weight) * power)
            .sum()
    }
}

/// The filters without the zeros around them, which are nearly all of the matrix.
fn sparse(filters: &MelFilters) -> Vec<Filter<'_>> {
    filters
        .weights
        .chunks_exact(filters.frequencies)
        .map(|weights| {
            let first = weights.iter().position(|&w| w > 0.0).unwrap_or(0);
            let end = weights.iter().rposition(|&w| w > 0.0).map_or(0, |i| i + 1);
            Filter {
                first,
                weights: &weights[first..end],
            }
        })
        .collect()
}

/// Complex numbers in a transform of `FFT_SIZE` real ones.
const HALF: usize = FFT_SIZE / 2;

#[derive(Clone, Copy)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };

    fn plus(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }

    fn minus(self, other: Self) -> Self {
        Self {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }

    fn times(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }

    fn scaled(self, by: f64) -> Self {
        Self {
            re: self.re * by,
            im: self.im * by,
        }
    }

    fn times_minus_i(self) -> Self {
        Self {
            re: self.im,
            im: -self.re,
        }
    }

    fn conjugate(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
}

/// The power spectrum of one Hann-windowed frame.
struct Spectrum {
    window: [f64; FFT_SIZE],
    /// `e^(-2 pi i k / FFT_SIZE)` for each `k`.
    roots: [Complex; FFT_SIZE],
}

impl Spectrum {
    fn new() -> Self {
        let roots = std::array::from_fn(|k| {
            // Both are small, so the conversion is exact.
            #[allow(clippy::cast_precision_loss)]
            let angle = -2.0 * PI * k as f64 / FFT_SIZE as f64;
            Complex {
                re: angle.cos(),
                im: angle.sin(),
            }
        });
        Self {
            // Periodic: the zero at the end of the window is the start of the next one.
            window: roots.map(|root| 0.5 * (1.0 - root.re)),
            roots,
        }
    }

    fn power(&self, samples: &[f64; FFT_SIZE]) -> [f64; FREQUENCIES] {
        // Even samples become the real parts and odd ones the imaginary parts of a transform of
        // half the size. Symmetry tells the two spectra apart again.
        let mut z = std::array::from_fn(|i| Complex {
            re: samples[2 * i] * self.window[2 * i],
            im: samples[2 * i + 1] * self.window[2 * i + 1],
        });
        self.transform(&mut z);
        std::array::from_fn(|k| {
            let a = z[k % HALF];
            let b = z[(HALF - k) % HALF].conjugate();
            let even = a.plus(b);
            let odd = a.minus(b).times_minus_i();
            // Twice the spectrum, hence the quarter.
            let x = even.plus(odd.times(self.roots[k]));
            0.25 * (x.re * x.re + x.im * x.im)
        })
    }

    /// The Fourier transform of `x`, by Stockham's method, which leaves the result in order.
    fn transform(&self, x: &mut [Complex; HALF]) {
        const { assert!(HALF == 5 * 5 * 4 * 2) };
        let mut y = [Complex::ZERO; HALF];
        self.pass(x, &mut y, 1, fourier_5);
        self.pass(&y, x, 5, fourier_5);
        self.pass(x, &mut y, 25, fourier_4);
        self.pass(&y, x, 100, |[a, b]| [a.plus(b), a.minus(b)]);
    }

    /// Splits each transform that is left into `R` shorter ones. `done` is the product of the `R`
    /// of the passes before.
    ///
    /// In `from`, the numbers of each remaining transform are `done` apart, and the first `done`
    /// numbers each start a different one. In `to`, the transforms that a transform splits into
    /// start `done` apart, so each pass puts another digit of the frequency in its final place.
    #[inline]
    fn pass<const R: usize>(
        &self,
        from: &[Complex; HALF],
        to: &mut [Complex; HALF],
        done: usize,
        fourier: impl Fn([Complex; R]) -> [Complex; R],
    ) {
        for (group, to) in to.chunks_exact_mut(R * done).enumerate() {
            // The roots are for `FFT_SIZE`, twice the size of this transform.
            let twiddles: [Complex; R] =
                std::array::from_fn(|k| self.roots[FFT_SIZE / HALF * group * k * done]);
            for i in 0..done {
                let x = fourier(std::array::from_fn(|j| {
                    from[i + done * group + j * (HALF / R)]
                }));
                for (k, (x, twiddle)) in x.into_iter().zip(twiddles).enumerate() {
                    to[i + done * k] = x.times(twiddle);
                }
            }
        }
    }
}

fn fourier_4([a, b, c, d]: [Complex; 4]) -> [Complex; 4] {
    let (even, even_difference) = (a.plus(c), a.minus(c));
    let (odd, odd_difference) = (b.plus(d), b.minus(d).times_minus_i());
    [
        even.plus(odd),
        even_difference.plus(odd_difference),
        even.minus(odd),
        even_difference.minus(odd_difference),
    ]
}

fn fourier_5([a, b, c, d, e]: [Complex; 5]) -> [Complex; 5] {
    // Cosine and sine of one and two fifths of a turn.
    const COS_1: f64 = 0.309_016_994_374_947_45;
    const COS_2: f64 = -0.809_016_994_374_947_5;
    const SIN_1: f64 = 0.951_056_516_295_153_5;
    const SIN_2: f64 = 0.587_785_252_292_473_1;
    let (outer, outer_difference) = (b.plus(e), b.minus(e).times_minus_i());
    let (inner, inner_difference) = (c.plus(d), c.minus(d).times_minus_i());
    let cos_1 = a.plus(outer.scaled(COS_1)).plus(inner.scaled(COS_2));
    let cos_2 = a.plus(outer.scaled(COS_2)).plus(inner.scaled(COS_1));
    let sin_1 = outer_difference
        .scaled(SIN_1)
        .plus(inner_difference.scaled(SIN_2));
    let sin_2 = outer_difference
        .scaled(SIN_2)
        .minus(inner_difference.scaled(SIN_1));
    [
        a.plus(outer).plus(inner),
        cos_1.plus(sin_1),
        cos_2.plus(sin_2),
        cos_2.minus(sin_2),
        cos_1.minus(sin_1),
    ]
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::num::NonZeroUsize;

    use super::*;
    use crate::kernels::Isa;

    /// Samples in 30 s.
    const WINDOW: usize = 480_000;

    #[test]
    fn windows_end_in_silence() {
        let mel = Mel::new(2, 2, -1.5, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!((mel.audio_frames(), mel.stored_frames()), (2, 3));
        let window = |first: usize, frames: usize| {
            let mut out = vec![0.0; frames * mel.bins()];
            mel.copy_window(first, &mut out);
            out
        };
        assert_eq!(window(0, 2), [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(window(2, 2), [5.0, 6.0, -1.5, -1.5]);
        assert_eq!(window(9, 1), [-1.5, -1.5]);
        assert_eq!(window(usize::MAX / 2 + 1, 1), [-1.5, -1.5]);
    }

    /// Triangles over all frequencies, both ends included, and one filter that is all zeros.
    fn filters() -> MelFilters {
        let bins = 7u16;
        let weights = (0..bins)
            .flat_map(|bin| {
                (0..=200u16).map(move |k| (1.0 - f32::from(k.abs_diff(40 * bin)) / 40.0).max(0.0))
            })
            .collect();
        MelFilters {
            bins: bins.into(),
            frequencies: FREQUENCIES,
            weights,
        }
    }

    fn compute(threads: usize) -> Compute {
        Compute::new(Isa::detect(), NonZeroUsize::new(threads).expect("not zero"))
            .expect("threads start")
    }

    fn mel_of(samples: &[f32]) -> Mel {
        log_mel(&filters(), &compute(4), samples, Cancel::never()).expect("a spectrogram")
    }

    /// Numbers from -1 to 1 that look random and are always the same.
    fn noise(count: usize) -> Vec<f32> {
        let mut state = 2_654_435_761u32;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let [_, _, low, high] = state.to_le_bytes();
                // Reference PCM uses a signed 16-bit scale: -32768 maps to -1.0.
                f32::from(i16::from_le_bytes([low, high])) / 32768.0
            })
            .collect()
    }

    /// The definition, with 30 s of actual zeros after the clip and a plain Fourier sum.
    fn by_definition(filters: &MelFilters, samples: &[f32]) -> Vec<f64> {
        let mut clip: Vec<f64> = samples.iter().copied().map(f64::from).collect();
        clip.resize(samples.len() + WINDOW + LEAD, 0.0);
        let mut padded: Vec<f64> = clip[1..=LEAD].iter().rev().copied().collect();
        padded.append(&mut clip);

        let turn = |i: u32| 2.0 * PI * f64::from(i) / 400.0;
        let (cos, sin): (Vec<f64>, Vec<f64>) =
            (0..400).map(|i| (turn(i).cos(), turn(i).sin())).unzip();
        let mut mel = Vec::new();
        for frame in 0..(samples.len() + WINDOW) / SAMPLES_PER_FRAME {
            let frame = &padded[frame * SAMPLES_PER_FRAME..][..FFT_SIZE];
            if frame.iter().all(|&x| x.abs() <= 0.0) {
                mel.resize(mel.len() + filters.bins, -10.0);
                continue;
            }
            let power: Vec<f64> = (0..FREQUENCIES)
                .map(|k| {
                    let (mut re, mut im) = (0.0, 0.0);
                    for (i, x) in frame.iter().enumerate() {
                        let x = x * 0.5 * (1.0 - cos[i]);
                        re += x * cos[i * k % FFT_SIZE];
                        im -= x * sin[i * k % FFT_SIZE];
                    }
                    re * re + im * im
                })
                .collect();
            for weights in filters.weights.as_chunks::<FREQUENCIES>().0 {
                let products = weights.iter().zip(&power).map(|(&w, p)| f64::from(w) * p);
                mel.push(products.sum::<f64>().max(1e-10).log10());
            }
        }
        let max = mel.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for x in &mut mel {
            *x = (x.max(max - 8.0) + 4.0) / 4.0;
        }
        mel
    }

    #[test]
    fn any_length_matches_the_definition() {
        let noise = noise(WINDOW + 1234);
        let short = [
            0, 1, 2, 39, 40, 41, 120, 121, 159, 160, 161, 199, 200, 201, 202, 399, 400, 401, 5000,
        ];
        for length in short.into_iter().chain([WINDOW, WINDOW + 1234]) {
            // A loud start and a quiet end, so that some of it falls below the range.
            let samples: Vec<f32> = noise[..length]
                .iter()
                .enumerate()
                .map(|(i, x)| if i < 1000 { *x } else { x * 1e-4 })
                .collect();
            let mel = mel_of(&samples);
            assert_eq!(mel.audio_frames(), length / SAMPLES_PER_FRAME);
            let expected = by_definition(&filters(), &samples);
            let mut got = vec![0.0; expected.len()];
            mel.copy_window(0, &mut got);
            for (i, (&got, expected)) in got.iter().zip(expected).enumerate() {
                assert!(
                    (f64::from(got) - expected).abs() < 1e-5,
                    "{length} samples, value {i}: {got} is not {expected}"
                );
            }
        }
    }

    #[test]
    fn the_ends_of_the_spectrum_are_told_apart() {
        let spectrum = Spectrum::new();
        let (a, b) = (spectrum.window[200], spectrum.window[201]);
        let (sum, difference) = ((a + b) * (a + b), (a - b) * (a - b));
        for (second, zero, highest) in [(-1.0, difference, sum), (1.0, sum, difference)] {
            let mut samples = [0.0; FFT_SIZE];
            samples[200] = 1.0;
            samples[201] = second;
            let power = spectrum.power(&samples);
            assert!((power[0] - zero).abs() < 1e-14);
            assert!((power[FREQUENCIES - 1] - highest).abs() < 1e-14);
        }
    }

    #[test]
    fn a_section_keeps_the_scale_but_excludes_neighbouring_frames() {
        let mel = Mel::new(1, 5, -1.0, vec![1., 2., 3., 4., 5., 6.]);
        let mut values = [0.; 4];
        let middle = mel.section(1, 2);
        middle.copy_window(0, &mut values);
        assert_eq!(values, [2., 3., -1., -1.]);
        let last = mel.section(3, 2);
        assert_eq!(last.audio_frames(), 2);
        last.copy_window(0, &mut values);
        assert_eq!(values, [4., 5., 6., -1.]);
    }

    #[test]
    fn the_loudest_point_of_the_whole_clip_counts() {
        let mut samples = noise(WINDOW + 8000);
        for x in &mut samples {
            *x *= 1e-3;
        }
        let quiet = mel_of(&samples);
        samples[WINDOW + 4000] = 1000.0;
        let loud = mel_of(&samples);
        let first = |mel: &Mel| {
            let mut out = vec![0.0; mel.bins()];
            mel.copy_window(0, &mut out);
            out[0]
        };
        assert!(first(&loud) > first(&quiet) + 0.1);
    }

    #[test]
    fn sound_at_the_end_of_30_s_reaches_the_frames_after() {
        let mut samples = vec![0.0; WINDOW];
        samples[WINDOW - 1] = 1.0;
        let mel = mel_of(&samples);
        let expected = by_definition(&filters(), &samples);
        let mut got = vec![0.0; 4 * mel.bins()];
        mel.copy_window(2999, &mut got);
        for (&got, expected) in got.iter().zip(&expected[2999 * mel.bins()..]) {
            assert!((f64::from(got) - expected).abs() < 1e-5);
        }
        let loudest = |frame: usize| {
            let row = &got[frame * mel.bins()..][..mel.bins()];
            row.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        };
        assert!(loudest(1) > loudest(0) && loudest(2) > mel.silence);
        assert!((loudest(3) - mel.silence).abs() <= 0.0);
    }

    #[test]
    fn every_section_has_its_own_edges_and_peak() {
        let compute = compute(3);
        let mut filters = filters();
        let mut audio = noise(12137);
        for x in &mut audio[..8000] {
            *x *= 1e-6;
        }
        audio[4000] = f32::NAN;
        audio[8031] = 999.0;
        let mut stream = Spectrogram::default();
        let cancel = Cancel::never();
        let check = |stream: &Spectrogram, range: std::ops::Range<usize>, filters: &MelFilters| {
            let (got, reused, _, _) = stream
                .section(range.clone(), filters, &compute, cancel)
                .expect("section");
            let fresh = log_mel(filters, &compute, &audio[range], cancel).expect("fresh");
            assert_eq!(got.audio_frames, fresh.audio_frames);
            assert_eq!(got.silence.to_bits(), fresh.silence.to_bits());
            assert!(
                got.data
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(fresh.data.iter().map(|x| x.to_bits()))
            );
            reused
        };
        for end in [
            0,
            1,
            199,
            200,
            201,
            359,
            360,
            361,
            1000,
            7879,
            8031,
            8032,
            8210,
            audio.len(),
        ] {
            stream.append(&audio[stream.samples().len()..end]);
            check(&stream, 0..end, &filters);
        }
        // A late peak must not raise the floor of an earlier candidate.
        assert_eq!(check(&stream, 0..8000, &filters), 49);
        for end in 8000..8160 {
            check(&stream, 0..end, &filters);
        }
        // A detector frame is 512 samples, off the 160-sample mel grid.
        assert_eq!(check(&stream, 512..5000, &filters), 0);
        assert!(check(&stream, 512..10000, &filters) > 0);
        filters.weights.fill(0.0);
        assert_eq!(check(&stream, 512..10000, &filters), 0);
    }

    #[test]
    fn cancelled_growth_does_not_publish_unfinished_frames() {
        let compute = compute(2);
        let filters = filters();
        let samples = noise(WINDOW + 1234);
        for limit in 1..=4 {
            let mut stream = Spectrogram::default();
            stream.append(&samples);
            let asked = Cell::new(0);
            let stop = || asked.replace(asked.get() + 1) == limit;
            let section = |cancel| stream.section(0..samples.len(), &filters, &compute, cancel);
            assert!(matches!(
                section(Cancel::when(&stop)),
                Err(Error::Cancelled)
            ));
            let (got, _, _, _) = section(Cancel::never()).expect("resumed");
            assert_eq!(got, mel_of(&samples));
        }
    }

    #[test]
    fn threads_do_not_change_the_result() {
        let samples = noise(WINDOW + 777);
        let with = |threads| {
            let mel = log_mel(&filters(), &compute(threads), &samples, Cancel::never())
                .expect("a spectrogram");
            let values = mel.data.iter().chain([&mel.silence]);
            values.map(|x| x.to_bits()).collect::<Vec<_>>()
        };
        assert!(with(1) == with(5));
    }

    #[test]
    fn no_sample_gives_a_value_that_is_not_finite() {
        let mut samples = noise(2000);
        samples[700..703].fill(0.0);
        let zeros = mel_of(&samples);
        samples[700..703].copy_from_slice(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
        assert_eq!(mel_of(&samples), zeros);

        samples.fill(f32::MAX);
        let mel = mel_of(&samples);
        assert!(mel.silence.is_finite() && mel.data.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn impossible_filters_are_refused() {
        let change = |change: &dyn Fn(&mut MelFilters)| {
            let mut filters = filters();
            change(&mut filters);
            log_mel(&filters, &compute(1), &[0.0; 100], Cancel::never())
        };
        assert!(change(&|_| {}).is_ok());
        let damages: [&dyn Fn(&mut MelFilters); 6] = [
            &|f| f.weights[3] = f32::NAN,
            &|f| f.weights[3] = f32::INFINITY,
            &|f| f.weights[3] = -1.0,
            &|f| f.bins += 1,
            &|f| std::mem::swap(&mut f.bins, &mut f.frequencies),
            &|f| {
                f.bins = 0;
                f.weights.clear();
            },
        ];
        for damage in damages {
            assert!(matches!(change(damage), Err(Error::Model(_))));
        }
    }

    #[test]
    fn the_caller_can_stop_it_at_any_point() {
        let samples = vec![0.0; 2 * WINDOW];
        let compute = compute(2);
        let run = |allowed: usize| {
            let asked = Cell::new(0);
            let stop = || {
                asked.set(asked.get() + 1);
                asked.get() > allowed
            };
            let result = log_mel(&filters(), &compute, &samples, Cancel::when(&stop));
            (asked.get(), result)
        };
        let (questions, result) = run(usize::MAX);
        // Once at the start, then before each of three batches, computed first and scaled later.
        assert!(result.is_ok());
        assert_eq!(questions, 7);
        for allowed in 0..questions {
            assert!(matches!(run(allowed), (_, Err(Error::Cancelled))));
        }
    }
}
