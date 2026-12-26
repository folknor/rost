use super::error::{Result, ensure};
use crate::fourier::Fourier;
use crate::onnx::recognize::{ModelError, basis_digest};
use crate::wake::{BINS, FRAMES, SAMPLES, STRIDE, WINDOW, file};

const FREQ: usize = WINDOW / 2 + 1;

/// The matrix of the Fourier transform in the file, cosines and sines, and the digest of the two. The
/// test `the_transform_is_the_product_with_the_basis_in_the_word_model` compares them with the transform.
const BASIS: [&str; 2] = ["0.stft.conv_real.weight", "0.stft.conv_imag.weight"];
const KNOWN_BASIS: u64 = 0xf4ae_3fe6_4a95_a5e1;

/// A Fourier transform and mel filters.
pub(super) struct Mel {
    fourier: Fourier<WINDOW, { WINDOW / 2 }>,
    /// Frequency, bin and gain, by frequency. Only those that are not zero.
    filters: Vec<(usize, usize, f32)>,
}

impl Mel {
    pub fn read(file: &[u8]) -> Result<Self> {
        let graph = file::fixed(file, 0x02c2_d092_d93b_5a96, "mel")?;
        let bank = file::weights(&graph, "1.melW", &[FREQ, BINS])?;
        let mut filters = Vec::new();
        for (freq, row) in bank.as_chunks::<BINS>().0.iter().enumerate() {
            for (bin, &gain) in row.iter().enumerate() {
                if gain != 0.0 {
                    filters.push((freq, bin, gain));
                }
            }
        }
        ensure!(!filters.is_empty(), "empty mel bank");
        let basis = |name| file::weights(&graph, name, &[FREQ, 1, WINDOW]);
        let [cosines, sines] = [basis(BASIS[0])?, basis(BASIS[1])?];
        if basis_digest(&[&cosines, &sines]) != KNOWN_BASIS {
            return Err(ModelError::UnknownBasis(BASIS.join(" and ")).into());
        }
        // At frequency 0 every sample counts as much as the window says.
        let window = cosines.first_chunk().expect("a window");
        Ok(Self {
            fourier: Fourier::new(*window),
            filters,
        })
    }

    /// Eight frames in dB, from mono audio at [`crate::audio::SAMPLE_RATE`] Hz already
    /// rounded to the PCM16 range.
    /// The floor depends on the maximum across this entire call.
    pub fn compute(&self, pcm: &[f32; SAMPLES]) -> Result<[[f32; BINS]; FRAMES]> {
        let windows = std::array::from_fn(|i| pcm[i * STRIDE..].first_chunk().expect("a window"));
        let spectrum = self.fourier.transform::<FRAMES>(windows);
        let mut energies = [[0.0f32; FRAMES]; BINS];
        for same in self.filters.chunk_by(|a, b| a.0 == b.0) {
            let power = spectrum.power(same[0].0);
            for &(_, bin, gain) in same {
                for (energy, power) in energies[bin].iter_mut().zip(power) {
                    *energy += power * gain;
                }
            }
        }
        let mut frames = [[0.0f32; BINS]; FRAMES];
        let mut peak = f32::NEG_INFINITY;
        for (index, frame) in frames.iter_mut().enumerate() {
            for (x, energies) in frame.iter_mut().zip(&energies) {
                let energy = energies[index];
                ensure!(energy.is_finite(), "non-finite mel energy");
                *x = energy.max(1e-10).ln() * 10.0 / std::f32::consts::LN_10;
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
    use crate::wake::{MEL_FILE, fixtures};

    #[test]
    fn one_loud_frame_sets_the_floor_for_all_eight() {
        let mut window = [0.0; WINDOW];
        window[0] = 1.0;
        let mel = Mel {
            fourier: Fourier::new(window),
            filters: vec![(0, 0, 1.0)],
        };
        let mut input = [0.0; SAMPLES];
        input[(FRAMES - 1) * STRIDE] = 1000.0;
        let frames = mel.compute(&input).expect("mel");
        assert!((frames[7][0] - 60.0).abs() < 1e-4);
        assert!((frames[0][0] + 20.0).abs() < 1e-4);
        assert!((frames[7][1] + 20.0).abs() < 1e-4);
        input[0] = f32::NAN;
        assert!(mel.compute(&input).is_err());
    }

    #[test]
    #[ignore = "requires the openWakeWord mel model"]
    fn every_number_of_the_basis_in_the_word_model_counts() {
        use std::error::Error as _;

        let good = fixtures::model(&fixtures::model_dir(), MEL_FILE);
        for name in BASIS {
            let start = {
                let graph = crate::onnx::Model::read(&good).expect("a model").graph;
                let Some(crate::onnx::Data::Raw(raw)) = graph.tensor(name).map(|x| &x.data) else {
                    panic!("no raw basis");
                };
                raw.as_ptr().addr() - good.as_ptr().addr()
            };
            for at in [0, FREQ * WINDOW / 2, FREQ * WINDOW - 1] {
                let mut other = good.clone();
                other[start + 4 * at] ^= 1;
                let error = Mel::read(&other).err().expect("another basis");
                let source = error.source().and_then(|x| x.downcast_ref::<ModelError>());
                assert!(
                    matches!(source, Some(ModelError::UnknownBasis(_))),
                    "{error:#}"
                );
            }
        }
    }

    /// All frequencies of all windows, over full scale. This is what [`KNOWN_BASIS`] stands for.
    #[test]
    #[ignore = "requires the openWakeWord mel model"]
    fn the_transform_is_the_product_with_the_basis_in_the_word_model() {
        let bytes = fixtures::model(&fixtures::model_dir(), MEL_FILE);
        let mel = Mel::read(&bytes).expect("the model");
        let graph = crate::onnx::Model::read(&bytes).expect("a model").graph;
        let [cosines, sines] = BASIS
            .map(|name| file::weights(&graph, name, &[FREQ, 1, WINDOW]).expect("half the basis"));
        let basis = [&cosines[..], &sines];
        let loudest = 32768.0;
        let off =
            crate::fourier::exact::furthest::<_, _, FRAMES>(&mel.fourier, basis, STRIDE, loudest);
        assert!(off < 1e-4, "{off}");
    }
}
