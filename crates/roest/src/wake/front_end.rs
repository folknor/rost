use std::path::Path;

use super::error::{Context, Error, Result};
use super::{Embedding, HOP, SAMPLES, embedding::Encoder, file, mel::Mel};
use crate::audio::to_pcm16;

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
    /// On error the front end resets itself. Call [`super::Detector::clear_window`]
    /// on each detector so no window spans the gap.
    pub fn process(&mut self, audio: &[f32]) -> Result<Vec<(usize, Embedding)>> {
        let mut embeddings = Vec::new();
        let mut end = 0;
        while end < audio.len() {
            let (used, result) = self.next_hop(&audio[end..]);
            end += used;
            if let Some(embedding) = result? {
                embeddings.push((end, embedding));
            }
        }
        Ok(embeddings)
    }

    /// Forget the audio and encoder history at a discontinuity.
    pub fn reset(&mut self) {
        self.audio.clear();
        self.encoder.reset();
    }

    /// Consume through one hop, one invalid sample or the end of the slice.
    /// On failure the next sample starts a fresh window.
    pub(crate) fn next_hop(&mut self, audio: &[f32]) -> (usize, Result<Option<Embedding>>) {
        let (used, input) = fill(&mut self.audio, audio);
        let result = input.and_then(|window| {
            let Some(window) = window else {
                return Ok(None);
            };
            let frames = self.mel.compute(window)?;
            self.encoder.push_hop(&frames)
        });
        match &result {
            Err(_) => self.reset(),
            Ok(_) if self.audio.len() == SAMPLES => {
                self.audio.drain(..HOP);
            }
            Ok(_) => {}
        }
        (used, result)
    }
}

/// openWakeWord expects whole PCM-16 amplitudes. Stop at the first bad
/// sample even when there is too little audio for a full window.
fn fill<'a>(
    buffer: &'a mut Vec<f32>,
    audio: &[f32],
) -> (usize, Result<Option<&'a [f32; SAMPLES]>>) {
    let take = audio.len().min(SAMPLES - buffer.len());
    for (i, &sample) in audio[..take].iter().enumerate() {
        if !sample.is_finite() {
            return (i + 1, Err(Error::msg("non-finite wake word audio")));
        }
        buffer.push(f32::from(to_pcm16(sample)));
    }
    (take, Ok(buffer.first_chunk()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mel_inputs_overlap_by_the_history_for_any_chunk_size() {
        let audio: Vec<_> = (0..SAMPLES + 3 * HOP).map(|i| i as f32 / 32768.0).collect();
        let pcm: Vec<_> = audio.iter().map(|&s| f32::from(to_pcm16(s))).collect();
        for chunk_size in [1, 341, HOP, audio.len()] {
            let mut buffer = Vec::new();
            let mut start = 0;
            for mut chunk in audio.chunks(chunk_size) {
                while !chunk.is_empty() {
                    let (used, input) = fill(&mut buffer, chunk);
                    chunk = &chunk[used..];
                    if let Some(input) = input.expect("finite") {
                        assert_eq!(input[..], pcm[start..start + SAMPLES]);
                        start += HOP;
                        buffer.drain(..HOP);
                    }
                }
            }
            assert_eq!(start, 4 * HOP);
            assert_eq!(buffer, pcm[start..]);
        }
    }
}
