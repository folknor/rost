use super::error::{Result, ensure};
use crate::wake::{BINS, FRAMES, SAMPLES, STRIDE, WINDOW, accumulate, file};

const FREQ: usize = WINDOW / 2 + 1;

/// STFT and mel filters. Only compute frequencies used by the filter bank.
#[derive(Clone)]
pub(super) struct Mel {
    basis: Vec<f32>,
    filters: Vec<(usize, usize, f32)>,
}

impl Mel {
    pub fn read(file: &[u8]) -> Result<Self> {
        let graph = file::fixed(file, 0x02c2_d092_d93b_5a96, "mel")?;
        let bank = file::weights(&graph, "1.melW", &[FREQ, BINS])?;
        let mut filters = Vec::new();
        let mut active = Vec::new();
        for (freq, row) in bank.as_chunks::<BINS>().0.iter().enumerate() {
            let index = active.len();
            if row.iter().all(|&gain| gain == 0.0) {
                continue;
            }
            active.push(freq);
            for (bin, &gain) in row.iter().enumerate() {
                if gain != 0.0 {
                    filters.push((index, bin, gain));
                }
            }
        }
        ensure!(!active.is_empty(), "empty mel bank");
        let mut basis = vec![0.0; WINDOW * active.len() * 2];
        for (part, name) in ["0.stft.conv_real.weight", "0.stft.conv_imag.weight"]
            .iter()
            .enumerate()
        {
            let matrix = file::weights(&graph, name, &[FREQ, 1, WINDOW])?;
            for (sample, row) in basis.chunks_exact_mut(active.len() * 2).enumerate() {
                for (i, &freq) in active.iter().enumerate() {
                    row[2 * i + part] = matrix[freq * WINDOW + sample];
                }
            }
        }
        Ok(Self { basis, filters })
    }

    /// Eight frames in dB, from mono audio at [`crate::audio::SAMPLE_RATE`] Hz already
    /// rounded to the PCM16 range.
    /// The floor depends on the maximum across this entire call.
    pub fn compute(&self, pcm: &[f32; SAMPLES]) -> Result<[[f32; BINS]; FRAMES]> {
        let mut frames = [[0.0f32; BINS]; FRAMES];
        let mut peak = f32::NEG_INFINITY;
        for (index, frame) in frames.iter_mut().enumerate() {
            let start = index * STRIDE;
            let samples = &pcm[start..start + WINDOW];
            let mut spectrum = [0.0; 2 * FREQ];
            let used = self.basis.len() / WINDOW;
            accumulate(&mut spectrum[..used], samples, &self.basis);
            for &(i, bin, gain) in &self.filters {
                let [re, im] = [spectrum[2 * i], spectrum[2 * i + 1]];
                frame[bin] += (re * re + im * im) * gain;
            }
            for x in frame {
                ensure!(x.is_finite(), "non-finite mel energy");
                *x = x.max(1e-10).ln() * 10.0 / std::f32::consts::LN_10;
                peak = peak.max(*x);
            }
        }
        for x in frames.iter_mut().flatten() {
            *x = x.max(peak - 80.0);
        }
        Ok(frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_loud_frame_sets_the_floor_for_all_eight() {
        let mut mel = Mel {
            basis: vec![0.0; WINDOW * 2],
            filters: vec![(0, 0, 1.0)],
        };
        mel.basis[0] = 1.0;
        let mut input = [0.0; SAMPLES];
        input[(FRAMES - 1) * STRIDE] = 1000.0;
        let frames = mel.compute(&input).expect("mel");
        assert!((frames[7][0] - 60.0).abs() < 1e-4);
        assert!((frames[0][0] + 20.0).abs() < 1e-4);
        assert!((frames[7][1] + 20.0).abs() < 1e-4);
        input[0] = f32::NAN;
        assert!(mel.compute(&input).is_err());
    }
}
