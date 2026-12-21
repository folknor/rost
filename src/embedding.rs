#![deny(clippy::print_stdout)]

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rost_wake::{Encoder, HOP, Mel, SAMPLES};
use serde::{Deserialize, Serialize};
use tracing::info;

pub use rost_wake::{DIM as EMBEDDING_DIM, Embedding};

/// Earlier samples sent along with each hop. The mel model has a 512-sample
/// window, a 160-sample stride and no padding, so a bare hop yields only 5 of
/// its 8 frames. These 3 strides of history supply the rest.
const HISTORY: usize = SAMPLES - HOP;

/// Fingerprints of the complete ONNX files, including their weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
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

impl EmbeddingExtractor {
    pub fn new(models_dir: &Path) -> Result<Self> {
        info!(path = %models_dir.display(), "Loading embedding models");
        let mel_path = models_dir.join("melspectrogram.onnx");
        let encoder_path = models_dir.join("embedding_model.onnx");
        let load = |path: &Path| {
            std::fs::read(path).with_context(|| format!("Cannot read {}", path.display()))
        };
        let mel = load(&mel_path)?;
        let encoder = load(&encoder_path)?;
        Ok(Self {
            mel: Mel::read(&mel).with_context(|| format!("Cannot parse {}", mel_path.display()))?,
            encoder: Encoder::read(&encoder)
                .with_context(|| format!("Cannot parse {}", encoder_path.display()))?,
            identity: ModelIdentity {
                mel: rost_onnx::fnv1a(mel),
                encoder: rost_onnx::fnv1a(encoder),
            },
            audio: Vec::with_capacity(SAMPLES),
        })
    }

    pub fn identity(&self) -> ModelIdentity {
        self.identity
    }

    /// On error the extractor resets itself, so that no later embedding spans
    /// the gap. Callers must drop the embeddings they hold for the same reason.
    pub fn process(&mut self, audio: &[f32]) -> Result<Vec<Embedding>> {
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

    fn extract(&mut self, audio: &[f32]) -> Result<Vec<Embedding>> {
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
        consume_hops(&mut self.audio, |input| {
            let frames = self.mel.compute(input)?;
            if let Some(embedding) = self.encoder.push_hop(&frames)? {
                embeddings.push(embedding);
            }
            Ok(())
        })?;
        Ok(embeddings)
    }
}

/// Consume only complete hops. Leave their overlap and any partial hop
/// for the next chunk, however small it is.
fn consume_hops(
    audio: &mut Vec<f32>,
    mut process: impl FnMut(&[f32; SAMPLES]) -> Result<()>,
) -> Result<()> {
    for input in audio.array_windows::<SAMPLES>().step_by(HOP) {
        process(input)?;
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
                consume_hops(&mut buffer, |input| {
                    assert_eq!(input[..], audio[start..start + SAMPLES]);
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
    #[allow(clippy::disallowed_methods)] // Standalone fixture lookup mirrors the wake crate tests.
    fn chunking_and_reset_preserve_the_embedding_windows() {
        let dir = std::env::var_os("ROST_TEST_WAKE_MODEL_DIR")
            .filter(|value| !value.is_empty())
            .map_or_else(
                || Path::new(env!("CARGO_MANIFEST_DIR")).join("models/wake_word"),
                std::path::PathBuf::from,
            );
        for name in ["melspectrogram.onnx", "embedding_model.onnx"] {
            let path = dir.join(name);
            if let Err(err) = std::fs::metadata(&path) {
                if err.kind() == std::io::ErrorKind::NotFound {
                    eprintln!("skipping: {path:?} is missing (set ROST_TEST_WAKE_MODEL_DIR)");
                    return;
                }
                panic!("{path:?}: {err}");
            }
        }
        let mut extractor = EmbeddingExtractor::new(&dir).expect("base models");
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
