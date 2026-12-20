use anyhow::{Result, bail};
use ort::session::Session;
use ort::value::{Tensor, ValueType};
use tracing::info;

use crate::config::WakeWordConfig;
use crate::embedding::{EMBEDDING_DIM, EmbeddingExtractor};

/// openWakeWord 3-stage ONNX wake word detector.
///
/// Uses `EmbeddingExtractor` for stages 1-2 (mel + embedding) and runs
/// a per-word ONNX classifier for stage 3.
pub struct WakeWordDetector {
    extractor: EmbeddingExtractor,
    classifier: Session,
    /// Number of consecutive embeddings the classifier expects.
    classifier_window: usize,
    threshold: f32,
    embedding_buffer: Vec<f32>,
    embeddings_count: usize,
    /// Diagnostics: rolling stats since last info log.
    diag_max_conf: f32,
    diag_max_abs_audio: f32,
    diag_classifications: u32,
    diag_last_log: std::time::Instant,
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

impl WakeWordDetector {
    pub fn new(config: &WakeWordConfig) -> Result<Self> {
        let models_dir = std::path::Path::new(&config.models_dir);
        let classifier_path = models_dir.join(format!("{}.onnx", config.model));

        let extractor = EmbeddingExtractor::new(models_dir)?;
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
            extractor,
            classifier,
            classifier_window,
            threshold: config.threshold,
            embedding_buffer: Vec::with_capacity(classifier_window * EMBEDDING_DIM),
            embeddings_count: 0,
            diag_max_conf: 0.0,
            diag_max_abs_audio: 0.0,
            diag_classifications: 0,
            diag_last_log: std::time::Instant::now(),
        })
    }

    /// Feed audio samples (16kHz mono f32) and check for wake word.
    /// Returns `true` if detected.
    pub fn process(&mut self, audio: &[f32]) -> Result<bool> {
        let peak = audio.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        if peak > self.diag_max_abs_audio {
            self.diag_max_abs_audio = peak;
        }

        let new_embeddings = self.extractor.process(audio)?;
        let mut detected = false;

        for emb in &new_embeddings {
            self.push_embedding(emb);

            if self.embeddings_count >= self.classifier_window {
                let confidence = self.classify()?;
                self.diag_classifications += 1;
                if confidence > self.diag_max_conf {
                    self.diag_max_conf = confidence;
                }
                if confidence >= self.threshold {
                    info!(confidence, "Wake word detected!");
                    detected = true;
                    self.reset();
                    break;
                }
            }
        }

        if self.diag_last_log.elapsed() >= std::time::Duration::from_secs(3) {
            info!(
                max_confidence = self.diag_max_conf,
                max_audio_peak = self.diag_max_abs_audio,
                classifications = self.diag_classifications,
                threshold = self.threshold,
                "Wake word diag (3s window)"
            );
            self.diag_max_conf = 0.0;
            self.diag_max_abs_audio = 0.0;
            self.diag_classifications = 0;
            self.diag_last_log = std::time::Instant::now();
        }

        Ok(detected)
    }

    /// Feed audio and return every classifier confidence produced, without
    /// resetting on detection. For offline analysis only.
    pub fn probe(&mut self, audio: &[f32]) -> Result<Vec<f32>> {
        let new_embeddings = self.extractor.process(audio)?;
        let mut confidences = Vec::new();
        for emb in &new_embeddings {
            self.push_embedding(emb);
            if self.embeddings_count >= self.classifier_window {
                confidences.push(self.classify()?);
            }
        }
        Ok(confidences)
    }

    pub fn reset(&mut self) {
        self.extractor.reset();
        self.embedding_buffer.clear();
        self.embeddings_count = 0;
    }

    fn push_embedding(&mut self, embedding: &[f32; EMBEDDING_DIM]) {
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

        let input_tensor =
            Tensor::from_array(([1usize, n, EMBEDDING_DIM], data.into_boxed_slice()))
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
