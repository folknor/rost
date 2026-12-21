use std::f64::consts::PI;

use super::{FFT_SIZE, FREQUENCIES};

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
pub(super) struct Spectrum {
    window: [f64; FFT_SIZE],
    /// `e^(-2 pi i k / FFT_SIZE)` for each `k`.
    roots: [Complex; FFT_SIZE],
}

impl Spectrum {
    pub(super) fn new() -> Self {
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

    pub(super) fn power(&self, samples: &[f64; FFT_SIZE]) -> [f64; FREQUENCIES] {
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
    use super::*;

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
}
