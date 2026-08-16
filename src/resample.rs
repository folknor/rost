use anyhow::{Context, Result};
use rubato::{
    Async, FixedAsync, Resampler, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};
use tracing::debug;

/// Resampler that converts audio from one sample rate to 16kHz mono.
pub struct AudioResampler {
    resampler: Async<f32>,
    input_buffer: Vec<Vec<f32>>,
    output_buffer: Vec<Vec<f32>>,
    input_frames: usize,
}

impl AudioResampler {
    /// Create a new resampler from `source_rate` Hz to 16kHz, mono.
    pub fn new(source_rate: u32) -> Result<Self> {
        let target_rate = 16_000u32;
        let ratio = target_rate as f64 / source_rate as f64;
        let chunk_size = 1024;

        let params = SincInterpolationParameters {
            sinc_len: 256,
            f_cutoff: Some(0.95),
            oversampling_factor: 128,
            interpolation: SincInterpolationType::Cubic,
            window: WindowFunction::BlackmanHarris2,
        };

        let resampler = Async::<f32>::new_sinc(
            ratio,
            1.1, // max_resample_ratio_relative
            &params,
            chunk_size,
            1, // mono
            FixedAsync::Input,
        )
        .context("Failed to create sinc resampler")?;

        let input_frames = resampler.input_frames_next();
        let output_max = resampler.output_frames_max();

        debug!(
            source_rate,
            target_rate,
            ratio,
            chunk_size,
            input_frames,
            output_max,
            "Created audio resampler"
        );

        Ok(Self {
            resampler,
            input_buffer: vec![Vec::with_capacity(chunk_size)],
            output_buffer: vec![vec![0.0f32; output_max]],
            input_frames,
        })
    }

    /// Return the number of input frames needed for one resampling call.
    pub fn input_frames_next(&self) -> usize {
        self.input_frames
    }

    /// Resample a chunk of mono f32 audio. Input length must match `input_frames_next()`.
    /// Returns the resampled output samples.
    pub fn process(&mut self, input: &[f32]) -> Result<Vec<f32>> {
        self.input_buffer[0].clear();
        self.input_buffer[0].extend_from_slice(input);

        let needed_input = self.resampler.input_frames_next();
        let needed_output = self.resampler.output_frames_next();

        // Ensure output buffer is large enough
        if self.output_buffer[0].len() < needed_output {
            self.output_buffer[0].resize(needed_output, 0.0);
        }

        // Use SequentialSliceOfVecs adapters for rubato 1.0
        use audioadapter_buffers::direct::SequentialSliceOfVecs;

        let input_adapter =
            SequentialSliceOfVecs::new(&self.input_buffer, 1, needed_input)
                .context("Failed to create input adapter")?;
        let mut output_adapter =
            SequentialSliceOfVecs::new_mut(&mut self.output_buffer, 1, needed_output)
                .context("Failed to create output adapter")?;

        let (_in_frames, out_frames) = self
            .resampler
            .process_into_buffer(&input_adapter, &mut output_adapter, None)
            .context("Resampling failed")?;

        self.input_frames = self.resampler.input_frames_next();

        Ok(self.output_buffer[0][..out_frames].to_vec())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap)]
mod tests {
    use super::*;

    #[test]
    fn test_resampler_creation() {
        let resampler = AudioResampler::new(48000);
        assert!(resampler.is_ok());
        let r = resampler.unwrap();
        assert!(r.input_frames_next() > 0);
    }

    #[test]
    fn test_resampler_44100_to_16000() {
        let resampler = AudioResampler::new(44100);
        assert!(resampler.is_ok());
    }

    #[test]
    fn test_resample_silence() {
        let mut resampler = AudioResampler::new(48000).unwrap();
        let input_len = resampler.input_frames_next();
        let silence = vec![0.0f32; input_len];
        let output = resampler.process(&silence);
        assert!(output.is_ok());
        let samples = output.unwrap();
        // Output should be all near-zero
        for s in &samples {
            assert!(s.abs() < 1e-6, "Expected silence, got {s}");
        }
    }

    #[test]
    fn test_resample_ratio() {
        let mut resampler = AudioResampler::new(48000).unwrap();
        let input_len = resampler.input_frames_next();
        // Generate a simple sine wave at 48kHz
        let input: Vec<f32> = (0..input_len)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48000.0).sin())
            .collect();
        let output = resampler.process(&input).unwrap();
        // Output should be roughly input_len * 16000/48000 = input_len / 3
        let expected_len = (input_len as f64 * 16000.0 / 48000.0).round() as usize;
        // Allow some tolerance
        assert!(
            (output.len() as i64 - expected_len as i64).unsigned_abs() <= 5,
            "Expected ~{expected_len} output frames, got {}",
            output.len()
        );
    }
}
