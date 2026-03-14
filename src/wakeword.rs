use anyhow::{Result, bail};
use ort::session::Session;
use ort::value::{Tensor, ValueType};
use tracing::{debug, info};

use crate::config::WakeWordConfig;

/// Number of audio samples per frame (80ms at 16kHz).
const FRAME_SAMPLES: usize = 1280;

/// Number of mel frequency bins output by the melspectrogram model.
const MEL_BINS: usize = 32;

/// Number of mel frames accumulated before producing an embedding.
const MEL_WINDOW: usize = 76;

/// Number of mel frames to advance between embedding computations.
const MEL_STEP: usize = 8;

/// Dimensionality of the embedding vectors.
const EMBEDDING_DIM: usize = 96;

/// openWakeWord 3-stage ONNX wake word detector.
pub struct WakeWordDetector {
    mel_model: Session,
    embedding_model: Session,
    classifier: Session,
    /// Number of consecutive embeddings the classifier expects.
    classifier_window: usize,
    threshold: f32,
    mel_buffer: Vec<f32>,
    mel_frames_since_embed: usize,
    embedding_buffer: Vec<f32>,
    embeddings_count: usize,
    audio_accumulator: Vec<f32>,
}

fn load_session(path: &std::path::Path) -> Result<Session> {
    let mut builder = Session::builder()
        .map_err(|e| anyhow::anyhow!("Failed to create session builder: {e}"))?;
    builder = builder
        .with_intra_threads(1)
        .map_err(|e| anyhow::anyhow!("Failed to set intra threads: {e}"))?;
    builder
        .commit_from_file(path)
        .map_err(|e| anyhow::anyhow!("Failed to load ONNX model {path:?}: {e}"))
}

impl WakeWordDetector {
    pub fn new(config: &WakeWordConfig) -> Result<Self> {
        let models_dir = std::path::Path::new(&config.models_dir);

        let mel_path = models_dir.join("melspectrogram.onnx");
        let embed_path = models_dir.join("embedding_model.onnx");
        let classifier_path = models_dir.join(format!("{}.onnx", config.model));

        info!("Loading wake word models from {:?}", models_dir);

        let mel_model = load_session(&mel_path)?;
        let embedding_model = load_session(&embed_path)?;
        let classifier = load_session(&classifier_path)?;

        // Derive classifier window from the model's input shape [1, N, 96].
        let classifier_window = classifier
            .inputs()
            .first()
            .and_then(|input| match input.dtype() {
                ValueType::Tensor { shape, .. } => {
                    shape.get(1).and_then(|&d| usize::try_from(d).ok())
                }
                _ => None,
            })
            .unwrap_or(16); // fallback: standard openWakeWord classifiers use 16

        info!(
            classifier_window,
            threshold = config.threshold,
            model = &*config.model,
            "Wake word detector loaded"
        );

        Ok(Self {
            mel_model,
            embedding_model,
            classifier,
            classifier_window,
            threshold: config.threshold,
            mel_buffer: Vec::with_capacity(MEL_WINDOW * MEL_BINS),
            mel_frames_since_embed: 0,
            embedding_buffer: Vec::with_capacity(classifier_window * EMBEDDING_DIM),
            embeddings_count: 0,
            audio_accumulator: Vec::with_capacity(FRAME_SAMPLES),
        })
    }

    /// Feed audio samples (16kHz mono f32) and check for wake word.
    /// Returns `true` if detected.
    pub fn process(&mut self, audio: &[f32]) -> Result<bool> {
        self.audio_accumulator.extend_from_slice(audio);
        let mut detected = false;

        while self.audio_accumulator.len() >= FRAME_SAMPLES {
            let frame: Vec<f32> = self.audio_accumulator.drain(..FRAME_SAMPLES).collect();

            let mel_frame = self.compute_mel(&frame)?;
            self.push_mel_frame(&mel_frame);
            self.mel_frames_since_embed += 1;

            if self.mel_frames_since_embed >= MEL_STEP
                && self.mel_buffer.len() >= MEL_WINDOW * MEL_BINS
            {
                self.mel_frames_since_embed = 0;
                let embedding = self.compute_embedding()?;
                self.push_embedding(&embedding);

                if self.embeddings_count >= self.classifier_window {
                    let confidence = self.classify()?;
                    if confidence >= self.threshold {
                        debug!(confidence, "Wake word detected!");
                        detected = true;
                        self.reset();
                    }
                }
            }
        }

        Ok(detected)
    }

    pub fn reset(&mut self) {
        self.mel_buffer.clear();
        self.mel_frames_since_embed = 0;
        self.embedding_buffer.clear();
        self.embeddings_count = 0;
        self.audio_accumulator.clear();
    }

    /// Stage 1: mel spectrogram. Input [1, 1280] f32 (int16-range), output mel frame.
    fn compute_mel(&mut self, frame: &[f32]) -> Result<Vec<f32>> {
        let input_data: Vec<f32> = frame
            .iter()
            .map(|&s| (s * i16::MAX as f32).clamp(i16::MIN as f32, i16::MAX as f32).round())
            .collect();

        let input_tensor = Tensor::from_array(([1usize, FRAME_SAMPLES], input_data.into_boxed_slice()))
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
    fn compute_embedding(&mut self) -> Result<Vec<f32>> {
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

        Ok(view.iter().copied().collect())
    }

    fn push_embedding(&mut self, embedding: &[f32]) {
        self.embedding_buffer.extend_from_slice(embedding);
        self.embeddings_count += 1;

        let max_len = self.classifier_window * EMBEDDING_DIM;
        if self.embedding_buffer.len() > max_len {
            let excess = self.embedding_buffer.len() - max_len;
            self.embedding_buffer.drain(..excess);
            self.embeddings_count = self.classifier_window;
        }
    }

    /// Stage 3: classifier. Input [1, N, 96], output confidence.
    fn classify(&mut self) -> Result<f32> {
        let n = self.classifier_window;
        if self.embedding_buffer.len() < n * EMBEDDING_DIM {
            bail!("Not enough embeddings for classification");
        }

        let start = self.embedding_buffer.len() - n * EMBEDDING_DIM;
        let data: Vec<f32> = self.embedding_buffer[start..].to_vec();

        let input_tensor = Tensor::from_array((
            [1usize, n, EMBEDDING_DIM],
            data.into_boxed_slice(),
        ))
        .map_err(|e| anyhow::anyhow!("Failed to create classifier input tensor: {e}"))?;

        let outputs = self
            .classifier
            .run(ort::inputs![input_tensor])
            .map_err(|e| anyhow::anyhow!("Classifier inference failed: {e}"))?;

        let output = &outputs[0];
        let view = output
            .try_extract_array::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract classifier tensor: {e}"))?;

        let confidence = view.iter().copied().fold(0.0f32, f32::max);
        Ok(confidence)
    }
}
