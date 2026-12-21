use crate::error::{Context, Result, ensure};
use crate::wake::{Encoder, HOP, Mel, SAMPLES};

pub use crate::wake::{DIM as EMBEDDING_DIM, Embedding};

/// Earlier samples sent along with each hop. The mel model has a 512-sample
/// window, a 160-sample stride and no padding, so a bare hop yields only 5 of
/// its 8 frames. These 3 strides of history supply the rest.
const HISTORY: usize = SAMPLES - HOP;

/// Fingerprints of the complete ONNX files, including their weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelIdentity {
    pub mel: u64,
    pub encoder: u64,
}

/// Reusable mel-spectrogram + embedding extractor (stages 1-2 of openWakeWord).
///
/// Converts 16 kHz mono audio into 96-dimensional embedding vectors, one per
/// 80 ms, each covering the latest 76 mel frames. The first arrives after
/// 0.83 s of audio. Only real audio is used, with no synthetic warm-up.
pub struct EmbeddingExtractor {
    mel: Mel,
    encoder: Encoder,
    audio: Vec<f32>,
    identity: ModelIdentity,
}

impl ModelIdentity {
    /// The fingerprints of the contents of the two ONNX files.
    pub fn of(mel: &[u8], encoder: &[u8]) -> Self {
        Self {
            mel: crate::fnv1a(mel.iter().copied()),
            encoder: crate::fnv1a(encoder.iter().copied()),
        }
    }
}

impl EmbeddingExtractor {
    /// Load the openWakeWord mel spectrogram and embedding models from the
    /// contents of their ONNX files.
    pub fn from_bytes(mel: &[u8], encoder: &[u8]) -> Result<Self> {
        Ok(Self::new(
            Mel::read(mel).context("Cannot parse the mel spectrogram model")?,
            Encoder::read(encoder).context("Cannot parse the embedding model")?,
            ModelIdentity::of(mel, encoder),
        ))
    }

    /// Use models already read, for a caller that reports each file's errors itself.
    pub fn new(mel: Mel, encoder: Encoder, identity: ModelIdentity) -> Self {
        Self {
            mel,
            encoder,
            identity,
            audio: Vec::with_capacity(SAMPLES),
        }
    }

    pub fn identity(&self) -> ModelIdentity {
        self.identity
    }

    /// On error the extractor resets itself, so that no later embedding spans
    /// the gap. Callers must drop the embeddings they hold for the same reason.
    pub fn process(&mut self, audio: &[f32]) -> Result<Vec<Embedding>> {
        Ok(self
            .process_timed(audio)?
            .into_iter()
            .map(|(_, embedding)| embedding)
            .collect())
    }

    /// Like [`Self::process`], with each embedding the number of samples of
    /// `audio` after the last one it covers.
    pub(crate) fn process_timed(&mut self, audio: &[f32]) -> Result<Vec<(usize, Embedding)>> {
        let result = self.extract(audio);
        if result.is_err() {
            self.reset();
        }
        result
    }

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
        self.audio.extend(audio.iter().map(|s| {
            (s * f32::from(i16::MAX))
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX))
                .round()
        }));
        let mut embeddings = Vec::new();
        let buffered = self.audio.len();
        let new = audio.len();
        consume_hops(&mut self.audio, |end, input| {
            let frames = self.mel.compute(input)?;
            if let Some(embedding) = self.encoder.push_hop(&frames)? {
                // Hops end within the new audio, since the old was too short for one.
                embeddings.push((buffered - end, embedding));
            }
            Ok(())
        })?;
        debug_assert!(embeddings.iter().all(|&(after, _)| after < new));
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
    use std::path::{Path, PathBuf};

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

    #[test]
    #[ignore = "requires the two openWakeWord base models"]
    #[allow(clippy::disallowed_methods)] // Standalone fixture lookup mirrors the wake module tests.
    fn chunking_and_reset_preserve_the_embedding_windows() {
        let dir = std::env::var_os("ROST_TEST_WAKE_MODEL_DIR")
            .filter(|value| !value.is_empty())
            .map_or_else(
                || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/wake_word"),
                PathBuf::from,
            );
        let mut files = Vec::new();
        for name in ["melspectrogram.onnx", "embedding_model.onnx"] {
            let path = dir.join(name);
            match std::fs::read(&path) {
                Ok(bytes) => files.push(bytes),
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    eprintln!("skipping: {path:?} is missing (set ROST_TEST_WAKE_MODEL_DIR)");
                    return;
                }
                Err(err) => panic!("{path:?}: {err}"),
            }
        }
        let mut extractor =
            EmbeddingExtractor::from_bytes(&files[0], &files[1]).expect("base models");
        let audio: Vec<_> = (0..HISTORY + 14 * HOP)
            .map(|i| (i % 179) as f32 / 90.0 - 1.0)
            .collect();
        let expected = extractor.process(&audio).expect("all at once");
        assert_eq!(expected.len(), 5);
        for chunk_size in [1, 341, HOP] {
            extractor.reset();
            let mut fed = 0;
            let mut found = Vec::new();
            for chunk in audio.chunks(chunk_size) {
                fed += chunk.len();
                found.extend(extractor.process(chunk).expect("chunk"));
                assert_eq!(
                    found.len(),
                    (fed.saturating_sub(HISTORY) / HOP).saturating_sub(9)
                );
            }
            assert_eq!(found, expected);
        }
        assert!(extractor.process(&[f32::NAN]).is_err());
        assert_eq!(extractor.process(&audio).expect("after gap"), expected);
    }
}
