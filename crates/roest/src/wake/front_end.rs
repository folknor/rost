use std::path::Path;

use super::{Embedding, HOP, SAMPLES, embedding::Encoder, file, mel::Mel};
use crate::error::{Context, Result, ensure};

pub const MEL_FILE: &str = "melspectrogram.onnx";
pub const ENCODER_FILE: &str = "embedding_model.onnx";

/// Earlier samples sent along with each hop. The mel model has a 512-sample
/// window, a 160-sample stride and no padding, so a bare hop yields only 5 of
/// its 8 frames. These 3 strides of history supply the rest.
const HISTORY: usize = SAMPLES - HOP;

/// The shared mel and embedding stages of openWakeWord.
///
/// Feed normalized 16 kHz mono audio. The first embedding needs
/// [`Self::FIRST_EMBEDDING_SAMPLES`] samples, then one arrives every [`HOP`]
/// samples. No synthetic audio is used to fill the first window.
pub struct FrontEnd {
    mel: Mel,
    encoder: Encoder,
    audio: Vec<f32>,
}

impl FrontEnd {
    /// Samples through the first complete embedding, including mel history.
    pub const FIRST_EMBEDDING_SAMPLES: usize = HISTORY + Encoder::HOPS_TO_FIRST_EMBEDDING * HOP;

    /// Load [`MEL_FILE`] and [`ENCODER_FILE`] from a model directory.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let mel = file::read(&dir.join(MEL_FILE))?;
        let encoder = file::read(&dir.join(ENCODER_FILE))?;
        Self::parse(dir, &mel, &encoder)
    }

    /// Load the two models from the contents of their ONNX files.
    pub fn from_bytes(mel: &[u8], encoder: &[u8]) -> Result<Self> {
        Self::parse(Path::new(""), mel, encoder)
    }

    fn parse(dir: &Path, mel: &[u8], encoder: &[u8]) -> Result<Self> {
        Ok(Self {
            mel: Mel::read(mel)
                .with_context(|| format!("Cannot parse {}", dir.join(MEL_FILE).display()))?,
            encoder: Encoder::read(encoder)
                .with_context(|| format!("Cannot parse {}", dir.join(ENCODER_FILE).display()))?,
            audio: Vec::with_capacity(SAMPLES),
        })
    }

    /// Return each embedding with its exclusive end offset in this chunk.
    /// On error the front end resets itself. Discard any classifier history
    /// as well so no window spans the gap.
    pub fn process(&mut self, audio: &[f32]) -> Result<Vec<(usize, Embedding)>> {
        let result = self.extract(audio);
        if result.is_err() {
            self.reset();
        }
        result
    }

    /// Forget the audio and encoder history at a discontinuity.
    pub fn reset(&mut self) {
        self.audio.clear();
        self.encoder.reset();
    }

    fn extract(&mut self, audio: &[f32]) -> Result<Vec<(usize, Embedding)>> {
        ensure!(
            audio.iter().all(|s| s.is_finite()),
            "non-finite wake word audio"
        );
        // openWakeWord expects rounded PCM-16 amplitudes. The sound server
        // supplies normalized floats, including when its source uses s16,
        // so all input goes through the same scaling and rounding here.
        let previous = self.audio.len();
        self.audio.extend(audio.iter().map(|s| {
            (s * f32::from(i16::MAX))
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX))
                .round()
        }));
        let mut embeddings = Vec::new();
        consume_hops(&mut self.audio, |end, input| {
            let frames = self.mel.compute(input)?;
            if let Some(embedding) = self.encoder.push_hop(&frames)? {
                // Hops end within the new audio, since the old was too short for one.
                embeddings.push((end - previous, embedding));
            }
            Ok(())
        })?;
        Ok(embeddings)
    }
}

/// Consume only complete hops. Leave their overlap and any partial hop
/// for the next chunk, however small it is. `process` also gets where each
/// input ends in the buffer.
fn consume_hops(
    audio: &mut Vec<f32>,
    mut process: impl FnMut(usize, &[f32; SAMPLES]) -> Result<()>,
) -> Result<()> {
    for (i, input) in audio.array_windows::<SAMPLES>().step_by(HOP).enumerate() {
        process(i * HOP + SAMPLES, input)?;
    }
    let used = audio.len().saturating_sub(HISTORY) / HOP * HOP;
    audio.drain(..used);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mel_inputs_overlap_by_the_history_for_any_chunk_size() {
        let audio: Vec<_> = (0..SAMPLES + 3 * HOP).map(|i| i as f32).collect();
        for chunk_size in [1, 341, HOP, audio.len()] {
            let mut buffer = Vec::new();
            let mut start = 0;
            for chunk in audio.chunks(chunk_size) {
                buffer.extend_from_slice(chunk);
                let before = start;
                consume_hops(&mut buffer, |end, input| {
                    assert_eq!(input[..], audio[start..start + SAMPLES]);
                    assert_eq!(end, start - before + SAMPLES);
                    start += HOP;
                    Ok(())
                })
                .expect("hop");
            }
            assert_eq!(start, 4 * HOP);
            assert_eq!(buffer, audio[start..]);
        }
    }
}
