use std::path::Path;

use anyhow::{Result, ensure};
use ort::session::Session;
use ort::value::Tensor;
use tracing::info;

/// Audio samples the pipeline advances per step (80ms at 16kHz).
const HOP_SAMPLES: usize = 1280;

/// Earlier samples sent along with each hop. The mel model has a 512-sample
/// window, a 160-sample stride and no padding, so a bare hop yields only 5 of
/// its 8 frames. These 3 strides of history supply the rest.
const HISTORY_SAMPLES: usize = 480;

/// Samples per mel call. The model clips relative to the loudest value of the
/// whole call, so the call size is part of what the later networks expect.
const MEL_INPUT_SAMPLES: usize = HISTORY_SAMPLES + HOP_SAMPLES;

/// Number of mel frequency bins output by the melspectrogram model.
const MEL_BINS: usize = 32;

/// Mel frames per hop, and the step between two embeddings (80ms).
const MEL_STEP: usize = 8;

/// Number of mel frames one embedding covers.
const MEL_WINDOW: usize = 76;

/// Dimensionality of the embedding vectors.
pub const EMBEDDING_DIM: usize = 96;

pub type Embedding = [f32; EMBEDDING_DIM];

/// Cuts audio into overlapping mel inputs, and mel frames into embedding
/// windows that advance by exactly `MEL_STEP` frames.
#[derive(Default)]
struct Framing {
    audio: Vec<f32>,
    mel: Vec<f32>,
}

impl Framing {
    /// Take the next mel input, keeping its tail as history for the one after.
    fn next_mel_input(&mut self) -> Option<Vec<f32>> {
        let input = self.audio.get(..MEL_INPUT_SAMPLES)?.to_vec();
        self.audio.drain(..HOP_SAMPLES);
        Some(input)
    }

    /// Add one hop of mel frames. Returns the latest window once enough
    /// frames have arrived: one window per hop, never the same one twice.
    fn push_mel(&mut self, frames: &[f32]) -> Option<Vec<f32>> {
        self.mel.extend_from_slice(frames);
        let excess = self.mel.len().checked_sub(MEL_WINDOW * MEL_BINS)?;
        self.mel.drain(..excess);
        Some(self.mel.clone())
    }

    fn clear(&mut self) {
        self.audio.clear();
        self.mel.clear();
    }
}

/// Reusable mel-spectrogram + embedding extractor (stages 1-2 of the openWakeWord pipeline).
///
/// Converts raw 16kHz mono f32 audio into 96-dimensional embedding vectors:
/// one per 80ms, each covering the latest 76 mel frames. The first arrives
/// after 0.83s of audio. Only real audio is used, with no synthetic warm-up.
pub struct EmbeddingExtractor {
    mel_model: Session,
    embedding_model: Session,
    framing: Framing,
}

/// Load a single-threaded session for one of the small wake word networks.
pub fn load_session(path: &Path) -> Result<Session> {
    let mut builder = Session::builder(crate::onnx_env::get()?)
        .map_err(|e| anyhow::anyhow!("Failed to create session builder: {e}"))?;
    builder = builder
        .with_intra_threads(1)
        .map_err(|e| anyhow::anyhow!("Failed to set intra threads: {e}"))?;
    builder
        .commit_from_file(path)
        .map_err(|e| anyhow::anyhow!("Failed to load ONNX model {path:?}: {e}"))
}

impl EmbeddingExtractor {
    /// Load the mel-spectrogram and embedding ONNX models from the given directory.
    pub fn new(models_dir: &Path) -> Result<Self> {
        info!("Loading embedding models from {:?}", models_dir);

        Ok(Self {
            mel_model: load_session(&models_dir.join("melspectrogram.onnx"))?,
            embedding_model: load_session(&models_dir.join("embedding_model.onnx"))?,
            framing: Framing::default(),
        })
    }

    /// Feed audio samples (16kHz mono f32) and return any new embedding vectors produced.
    ///
    /// On error the extractor resets itself, so that no later embedding spans
    /// the gap. Callers must drop the embeddings they hold for the same reason.
    pub fn process(&mut self, audio: &[f32]) -> Result<Vec<Embedding>> {
        let result = self.extract(audio);
        if result.is_err() {
            self.reset();
        }
        result
    }

    /// Reset all internal buffers.
    pub fn reset(&mut self) {
        self.framing.clear();
    }

    fn extract(&mut self, audio: &[f32]) -> Result<Vec<Embedding>> {
        self.framing.audio.extend_from_slice(audio);
        let mut embeddings = Vec::new();
        while let Some(input) = self.framing.next_mel_input() {
            let frames = self.compute_mel(&input)?;
            if let Some(window) = self.framing.push_mel(&frames) {
                embeddings.push(self.compute_embedding(window)?);
            }
        }
        Ok(embeddings)
    }

    /// Stage 1: mel spectrogram. Input [1, 1760] f32 (int16-range), output 8 mel frames.
    fn compute_mel(&mut self, input: &[f32]) -> Result<Vec<f32>> {
        let input_data: Vec<f32> = input
            .iter()
            .map(|&s| {
                (s * i16::MAX as f32)
                    .clamp(i16::MIN as f32, i16::MAX as f32)
                    .round()
            })
            .collect();

        let input_tensor =
            Tensor::from_array(([1usize, input_data.len()], input_data.into_boxed_slice()))
                .map_err(|e| anyhow::anyhow!("Failed to create mel input tensor: {e}"))?;

        let outputs = self
            .mel_model
            .run(ort::inputs![input_tensor])
            .map_err(|e| anyhow::anyhow!("Mel spectrogram inference failed: {e}"))?;

        let view = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract mel tensor: {e}"))?;
        ensure!(
            view.len() == MEL_STEP * MEL_BINS,
            "Mel model returned shape {:?}, expected {MEL_STEP} frames of {MEL_BINS} bins",
            view.shape()
        );

        Ok(view.iter().map(|&x| x / 10.0 + 2.0).collect())
    }

    /// Stage 2: embedding. Input [1, 76, 32, 1], output [96].
    fn compute_embedding(&mut self, window: Vec<f32>) -> Result<Embedding> {
        let input_tensor =
            Tensor::from_array(([1usize, MEL_WINDOW, MEL_BINS, 1], window.into_boxed_slice()))
                .map_err(|e| anyhow::anyhow!("Failed to create embedding input tensor: {e}"))?;

        let outputs = self
            .embedding_model
            .run(ort::inputs![input_tensor])
            .map_err(|e| anyhow::anyhow!("Embedding inference failed: {e}"))?;

        let view = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract embedding tensor: {e}"))?;
        ensure!(
            view.len() == EMBEDDING_DIM,
            "Embedding model returned shape {:?}, expected {EMBEDDING_DIM} values",
            view.shape()
        );

        let mut embedding = [0.0f32; EMBEDDING_DIM];
        for (slot, &val) in embedding.iter_mut().zip(view.iter()) {
            *slot = val;
        }
        Ok(embedding)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(len: usize) -> Vec<f32> {
        (0..len).map(|i| i as f32).collect()
    }

    /// One hop of mel frames, every bin holding its frame's index.
    fn mel_hop(hop: usize) -> Vec<f32> {
        (0..MEL_STEP * MEL_BINS)
            .map(|i| (hop * MEL_STEP + i / MEL_BINS) as f32)
            .collect()
    }

    #[test]
    fn mel_inputs_overlap_by_the_history_for_any_chunk_size() {
        let audio = ramp(MEL_INPUT_SAMPLES + 3 * HOP_SAMPLES);
        for chunk_size in [1, 341, HOP_SAMPLES, audio.len()] {
            let mut framing = Framing::default();
            let mut inputs = Vec::new();
            for chunk in audio.chunks(chunk_size) {
                framing.audio.extend_from_slice(chunk);
                while let Some(input) = framing.next_mel_input() {
                    inputs.push(input);
                }
            }
            assert_eq!(inputs.len(), 4);
            for (i, input) in inputs.iter().enumerate() {
                let start = i * HOP_SAMPLES;
                assert_eq!(input[..], audio[start..start + MEL_INPUT_SAMPLES]);
            }
        }
    }

    #[test]
    fn windows_advance_by_one_step_without_repeats_also_after_clear() {
        let mut framing = Framing::default();
        for _ in 0..2 {
            let windows: Vec<(usize, Vec<f32>)> = (0..14)
                .filter_map(|hop| framing.push_mel(&mel_hop(hop)).map(|w| (hop, w)))
                .collect();

            // 10 hops make 80 frames, the first count to reach 76.
            let hops: Vec<usize> = windows.iter().map(|(hop, _)| *hop).collect();
            assert_eq!(hops, [9, 10, 11, 12, 13]);

            for (hop, window) in &windows {
                let end = (hop + 1) * MEL_STEP;
                let frames: Vec<f32> = window.iter().step_by(MEL_BINS).copied().collect();
                let expected: Vec<f32> = (end - MEL_WINDOW..end).map(|f| f as f32).collect();
                assert_eq!(frames, expected);
            }
            framing.clear();
        }
    }
}
