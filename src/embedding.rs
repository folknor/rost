use anyhow::{Result, bail};
use ort::session::Session;
use ort::value::Tensor;
use tracing::info;

/// Number of audio samples per frame (80ms at 16kHz).
pub const FRAME_SAMPLES: usize = 1280;

/// Number of mel frequency bins output by the melspectrogram model.
pub const MEL_BINS: usize = 32;

/// Number of mel frames accumulated before producing an embedding.
pub const MEL_WINDOW: usize = 76;

/// Number of mel frames to advance between embedding computations.
pub const MEL_STEP: usize = 8;

/// Dimensionality of the embedding vectors.
pub const EMBEDDING_DIM: usize = 96;

/// Reusable mel-spectrogram + embedding extractor (stages 1-2 of the openWakeWord pipeline).
///
/// Converts raw 16kHz mono f32 audio into sequences of 96-dimensional embedding vectors.
pub struct EmbeddingExtractor {
    mel_model: Session,
    embedding_model: Session,
    mel_buffer: Vec<f32>,
    mel_frames_since_embed: usize,
    audio_accumulator: Vec<f32>,
}

fn load_session(path: &std::path::Path) -> Result<Session> {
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
    pub fn new(models_dir: &std::path::Path) -> Result<Self> {
        let mel_path = models_dir.join("melspectrogram.onnx");
        let embed_path = models_dir.join("embedding_model.onnx");

        info!("Loading embedding models from {:?}", models_dir);

        let mel_model = load_session(&mel_path)?;
        let embedding_model = load_session(&embed_path)?;

        Ok(Self {
            mel_model,
            embedding_model,
            mel_buffer: Vec::with_capacity(MEL_WINDOW * MEL_BINS),
            mel_frames_since_embed: 0,
            audio_accumulator: Vec::with_capacity(FRAME_SAMPLES),
        })
    }

    /// Feed audio samples (16kHz mono f32) and return any new embedding vectors produced.
    pub fn process(&mut self, audio: &[f32]) -> Result<Vec<[f32; EMBEDDING_DIM]>> {
        self.audio_accumulator.extend_from_slice(audio);
        let mut embeddings = Vec::new();

        while self.audio_accumulator.len() >= FRAME_SAMPLES {
            let frame: Vec<f32> = self.audio_accumulator.drain(..FRAME_SAMPLES).collect();

            let mel_chunk = self.compute_mel(&frame)?;
            // mel ONNX returns multiple mel frames per call (5 frames per
            // 1280-sample window). We need to count actual frames, not calls,
            // so MEL_STEP slides at the right cadence (~128ms).
            let n_frames_added = mel_chunk.len() / MEL_BINS;
            self.push_mel_frame(&mel_chunk);
            self.mel_frames_since_embed += n_frames_added;

            while self.mel_frames_since_embed >= MEL_STEP
                && self.mel_buffer.len() >= MEL_WINDOW * MEL_BINS
            {
                self.mel_frames_since_embed -= MEL_STEP;
                let embedding = self.compute_embedding()?;
                embeddings.push(embedding);
            }
        }

        Ok(embeddings)
    }

    /// Reset all internal buffers.
    pub fn reset(&mut self) {
        self.mel_buffer.clear();
        self.mel_frames_since_embed = 0;
        self.audio_accumulator.clear();
    }

    /// Stage 1: mel spectrogram. Input [1, 1280] f32 (int16-range), output mel frame.
    fn compute_mel(&mut self, frame: &[f32]) -> Result<Vec<f32>> {
        let input_data: Vec<f32> = frame
            .iter()
            .map(|&s| {
                (s * i16::MAX as f32)
                    .clamp(i16::MIN as f32, i16::MAX as f32)
                    .round()
            })
            .collect();

        let input_tensor =
            Tensor::from_array(([1usize, FRAME_SAMPLES], input_data.into_boxed_slice()))
                .map_err(|e| anyhow::anyhow!("Failed to create mel input tensor: {e}"))?;

        let outputs = self
            .mel_model
            .run(ort::inputs![input_tensor])
            .map_err(|e| anyhow::anyhow!("Mel spectrogram inference failed: {e}"))?;

        let output = &outputs[0];
        let view = output
            .try_extract_array::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract mel tensor: {e}"))?;

        let mel_values: Vec<f32> = view.iter().map(|&x| x / 10.0 + 2.0).collect();
        Ok(mel_values)
    }

    fn push_mel_frame(&mut self, frame: &[f32]) {
        self.mel_buffer.extend_from_slice(frame);
        let max_len = MEL_WINDOW * MEL_BINS;
        if self.mel_buffer.len() > max_len {
            let excess = self.mel_buffer.len() - max_len;
            self.mel_buffer.drain(..excess);
        }
    }

    /// Stage 2: embedding. Input [1, 76, 32, 1], output [96].
    fn compute_embedding(&mut self) -> Result<[f32; EMBEDDING_DIM]> {
        if self.mel_buffer.len() < MEL_WINDOW * MEL_BINS {
            bail!("Not enough mel frames for embedding");
        }

        let start = self.mel_buffer.len() - MEL_WINDOW * MEL_BINS;
        let mel_data: Vec<f32> = self.mel_buffer[start..].to_vec();

        let input_tensor = Tensor::from_array((
            [1usize, MEL_WINDOW, MEL_BINS, 1],
            mel_data.into_boxed_slice(),
        ))
        .map_err(|e| anyhow::anyhow!("Failed to create embedding input tensor: {e}"))?;

        let outputs = self
            .embedding_model
            .run(ort::inputs![input_tensor])
            .map_err(|e| anyhow::anyhow!("Embedding inference failed: {e}"))?;

        let output = &outputs[0];
        let view = output
            .try_extract_array::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract embedding tensor: {e}"))?;

        let mut embedding = [0.0f32; EMBEDDING_DIM];
        for (i, &val) in view.iter().enumerate().take(EMBEDDING_DIM) {
            embedding[i] = val;
        }
        Ok(embedding)
    }
}
