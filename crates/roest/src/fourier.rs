//! The Fourier transform of several windows of real samples at once, for `vad` and `wake`.
//!
//! Their models hold it as a matrix of every sample by every frequency. This gives the same up to
//! rounding, for a small part of the work. The windows are computed side by side: every number
//! below is a line with one element for each, which the compiler can turn into vector instructions
//! without any shuffling. Nothing is fused, so on one platform the result has the same bits whatever
//! instructions the build may use. That one window cannot disturb another also means that a sample that is not a
//! number spoils only its own.
//!
//! The method is that of the engine's spectrogram (`mel/fft.rs` in `roest-whisper`), which has another size
//! and is in `f64`: even samples become the real parts and odd ones the imaginary parts of a transform of
//! half the size, by Stockham's method, and symmetry tells the two spectra apart again.

use std::f64::consts::PI;

/// One number for each window.
type Line<const WINDOWS: usize> = [f32; WINDOWS];

#[derive(Clone, Copy)]
struct Complex<const WINDOWS: usize> {
    re: Line<WINDOWS>,
    im: Line<WINDOWS>,
}

/// `e^(-i a)` as its real and imaginary part.
type Root = [f32; 2];

/// Transforms of `SIZE` samples, by way of `HALF` complex numbers.
pub(crate) struct Fourier<const SIZE: usize, const HALF: usize> {
    window: [f32; SIZE],
    /// `e^(-2 pi i k / SIZE)` for each `k`.
    roots: [Root; SIZE],
}

/// Tells the frequencies apart when asked for one, since not every caller wants them all.
pub(crate) struct Spectrum<'a, const HALF: usize, const WINDOWS: usize> {
    halves: [Complex<WINDOWS>; HALF],
    roots: &'a [Root],
}

impl<const SIZE: usize, const HALF: usize> Fourier<SIZE, HALF> {
    /// `window` is what each sample is multiplied by first.
    pub fn new(window: [f32; SIZE]) -> Self {
        const { assert!(SIZE == 2 * HALF && HALF.is_power_of_two()) };
        let roots = std::array::from_fn(|k| {
            let angle = -2.0 * PI * k as f64 / SIZE as f64;
            // Rounded once, from numbers that are good to many more digits.
            #[allow(clippy::cast_possible_truncation)]
            [angle.cos() as f32, angle.sin() as f32]
        });
        Self { window, roots }
    }

    pub fn transform<const WINDOWS: usize>(
        &self,
        samples: [&[f32; SIZE]; WINDOWS],
    ) -> Spectrum<'_, HALF, WINDOWS> {
        let mut x = [Complex::ZERO; HALF];
        let weights = self.window.as_chunks::<2>().0;
        for (i, (x, [even, odd])) in x.iter_mut().zip(weights).enumerate() {
            x.re = samples.map(|samples| samples[2 * i] * even);
            x.im = samples.map(|samples| samples[2 * i + 1] * odd);
        }
        let mut y = [Complex::ZERO; HALF];
        let (mut from, mut to) = (&mut x, &mut y);
        let mut done = 1;
        while done < HALF {
            if (HALF / done).is_multiple_of(4) {
                self.pass(from, to, done, fourier_4);
                done *= 4;
            } else {
                self.pass(from, to, done, |[a, b]| [a.plus(b), a.minus(b)]);
                done *= 2;
            }
            std::mem::swap(&mut from, &mut to);
        }
        Spectrum {
            halves: *from,
            roots: &self.roots,
        }
    }

    /// Splits each transform that is left into `R` shorter ones. `done` is the product of the `R` of
    /// the passes before.
    ///
    /// In `from`, the numbers of each remaining transform are `done` apart, and the first `done`
    /// numbers each start a different one. In `to`, the transforms that a transform splits into start
    /// `done` apart, so each pass puts another digit of the frequency in its final place.
    #[inline(always)]
    fn pass<const R: usize, const WINDOWS: usize>(
        &self,
        from: &[Complex<WINDOWS>; HALF],
        to: &mut [Complex<WINDOWS>; HALF],
        done: usize,
        fourier: impl Fn([Complex<WINDOWS>; R]) -> [Complex<WINDOWS>; R],
    ) {
        for (group, to) in to.chunks_exact_mut(R * done).enumerate() {
            // The roots are for `SIZE`, twice the size of this transform.
            let twiddles: [Root; R] = std::array::from_fn(|k| self.roots[2 * group * k * done]);
            for i in 0..done {
                let x = fourier(std::array::from_fn(|j| {
                    from[i + done * group + j * (HALF / R)]
                }));
                for (k, (x, twiddle)) in x.into_iter().zip(twiddles).enumerate() {
                    // The first is always multiplied by one.
                    to[i + done * k] = if k == 0 { x } else { x.times(twiddle) };
                }
            }
        }
    }
}

impl<const HALF: usize, const WINDOWS: usize> Spectrum<'_, HALF, WINDOWS> {
    /// The squared size of a frequency, from 0 to `HALF`, in each window.
    #[inline(always)]
    pub fn power(&self, frequency: usize) -> Line<WINDOWS> {
        let Complex { re, im } = self.twice(frequency);
        std::array::from_fn(|i| 0.25 * (re[i] * re[i] + im[i] * im[i]))
    }

    /// Twice what the transform gives for a frequency.
    #[inline(always)]
    fn twice(&self, frequency: usize) -> Complex<WINDOWS> {
        let a = self.halves[frequency % HALF];
        let b = self.halves[(HALF - frequency) % HALF].conjugate();
        let odd = a.minus(b).times_minus_i();
        a.plus(b).plus(odd.times(self.roots[frequency]))
    }
}

impl<const WINDOWS: usize> Complex<WINDOWS> {
    const ZERO: Self = Self {
        re: [0.0; WINDOWS],
        im: [0.0; WINDOWS],
    };

    #[inline(always)]
    fn plus(self, other: Self) -> Self {
        Self {
            re: std::array::from_fn(|i| self.re[i] + other.re[i]),
            im: std::array::from_fn(|i| self.im[i] + other.im[i]),
        }
    }

    #[inline(always)]
    fn minus(self, other: Self) -> Self {
        Self {
            re: std::array::from_fn(|i| self.re[i] - other.re[i]),
            im: std::array::from_fn(|i| self.im[i] - other.im[i]),
        }
    }

    #[inline(always)]
    fn times(self, [re, im]: Root) -> Self {
        Self {
            re: std::array::from_fn(|i| self.re[i] * re - self.im[i] * im),
            im: std::array::from_fn(|i| self.re[i] * im + self.im[i] * re),
        }
    }

    #[inline(always)]
    fn times_minus_i(self) -> Self {
        Self {
            re: self.im,
            im: self.re.map(|x| -x),
        }
    }

    #[inline(always)]
    fn conjugate(self) -> Self {
        Self {
            re: self.re,
            im: self.im.map(|x| -x),
        }
    }
}

#[inline(always)]
fn fourier_4<const WINDOWS: usize>([a, b, c, d]: [Complex<WINDOWS>; 4]) -> [Complex<WINDOWS>; 4] {
    let (even, even_difference) = (a.plus(c), a.minus(c));
    let (odd, odd_difference) = (b.plus(d), b.minus(d).times_minus_i());
    [
        even.plus(odd),
        even_difference.plus(odd_difference),
        even.minus(odd),
        even_difference.minus(odd_difference),
    ]
}

/// The products with a basis from a model file, in `f64`, against what the transform gives in its place.
#[cfg(test)]
pub(crate) mod exact {
    use super::Fourier;

    /// Signals of `len` samples up to `loudest` that are hard in different ways: noise, a constant, the
    /// highest frequency alone, impulses, and a tone in the upper half with a thousand times weaker one in
    /// the lower.
    pub(crate) fn signals(len: usize, loudest: f32) -> Vec<Vec<f32>> {
        let mut seed = 1u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as f32 / 32768.0 - 1.0
        };
        let sign = |i: usize| if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        let mut signals = vec![
            (0..len).map(|_| noise()).collect::<Vec<_>>(),
            vec![-1.0; len],
            (0..len).map(sign).collect(),
            (0..len)
                .map(|i| (i as f32 * 2.2).sin() * 0.99 + (i as f32 * 0.3).sin() * 1e-3)
                .collect(),
        ];
        for step in [97, 128, 160] {
            let impulse = |i: usize| {
                if i.is_multiple_of(step) {
                    sign(i / step)
                } else {
                    0.0
                }
            };
            signals.push((0..len).map(impulse).collect());
        }
        for x in signals.iter_mut().flatten() {
            *x *= loudest;
        }
        signals
    }

    /// How far the size of any frequency is from the exact one, as a share of `loudest`. `real` and
    /// `imaginary` have a row of `SIZE` for each frequency.
    pub(crate) fn furthest<const SIZE: usize, const HALF: usize, const WINDOWS: usize>(
        fourier: &Fourier<SIZE, HALF>,
        [real, imaginary]: [&[f32]; 2],
        hop: usize,
        loudest: f32,
    ) -> f64 {
        assert_eq!([real.len(), imaginary.len()], [(HALF + 1) * SIZE; 2]);
        let mut furthest = 0.0f64;
        for signal in signals(SIZE + (WINDOWS - 1) * hop, loudest) {
            let windows: [&[f32; SIZE]; WINDOWS] =
                std::array::from_fn(|i| signal[i * hop..].first_chunk().expect("a window"));
            let spectrum = fourier.transform(windows);
            let rows = real.as_chunks::<SIZE>().0.iter();
            for (k, rows) in rows.zip(imaginary.as_chunks::<SIZE>().0).enumerate() {
                let power = spectrum.power(k);
                for (window, power) in windows.iter().zip(power) {
                    let [re, im] = [rows.0, rows.1].map(|row| {
                        let products = row.iter().zip(*window);
                        products
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum::<f64>()
                    });
                    let exact = re.hypot(im);
                    let off = (f64::from(power).sqrt() - exact).abs();
                    // `max` would pass over it.
                    assert!(off.is_finite(), "frequency {k}");
                    furthest = furthest.max(off);
                }
            }
        }
        furthest / f64::from(loudest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With a window that has no symmetry, and another signal in each place, against the definition.
    fn is_the_definition<const SIZE: usize, const HALF: usize, const WINDOWS: usize>() {
        let window: [f32; SIZE] =
            std::array::from_fn(|i| 0.2 + (i as f32 / SIZE as f32).powi(3) * 0.8);
        let fourier = Fourier::<SIZE, HALF>::new(window);
        let all = exact::signals(SIZE, 1.0);
        let samples =
            std::array::from_fn(|i| all[i % all.len()].first_chunk::<SIZE>().expect("a window"));
        let spectrum = fourier.transform::<WINDOWS>(samples);
        for k in 0..=HALF {
            let Complex { re, im } = spectrum.twice(k);
            for (i, samples) in samples.iter().enumerate() {
                let (mut cosine, mut sine) = (0.0, 0.0);
                for (n, (&x, &w)) in samples.iter().zip(&window).enumerate() {
                    let angle = -2.0 * PI * (k * n % SIZE) as f64 / SIZE as f64;
                    let x = f64::from(x) * f64::from(w);
                    cosine += x * angle.cos();
                    sine += x * angle.sin();
                }
                for (found, exact) in [(re[i], cosine), (im[i], sine)] {
                    let off = (f64::from(found) / 2.0 - exact).abs();
                    assert!(off < 1e-4, "{SIZE}, frequency {k}, window {i}: {off}");
                }
            }
        }
    }

    #[test]
    fn every_frequency_is_that_of_the_definition() {
        is_the_definition::<512, 256, 8>();
        is_the_definition::<256, 128, 4>();
        is_the_definition::<8, 4, 1>();
        is_the_definition::<4, 2, 3>();
    }

    #[test]
    fn silence_is_exactly_silent_and_a_bad_window_spoils_no_other() {
        let fourier = Fourier::<256, 128>::new([1.0; 256]);
        let (silence, mut bad) = ([0.0; 256], [0.0; 256]);
        bad[200] = f32::NAN;
        let spectrum = fourier.transform([&silence, &bad, &silence]);
        for k in 0..=128 {
            let [first, spoiled, last] = spectrum.power(k);
            assert!(spoiled.is_nan());
            assert_eq!([first, last].map(f32::to_bits), [0; 2]);
        }
    }
}
