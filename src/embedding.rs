use std::path::Path;

use anyhow::{Context, Result};
use tracing::info;

pub use roest::listen::{EMBEDDING_DIM, Embedding, EmbeddingExtractor};

/// Load the mel and embedding models from the wake word directory.
pub fn load(models_dir: &Path) -> Result<EmbeddingExtractor> {
    info!(path = %models_dir.display(), "Loading embedding models");
    let mel_path = models_dir.join("melspectrogram.onnx");
    let encoder_path = models_dir.join("embedding_model.onnx");
    let read = |path: &Path| {
        std::fs::read(path).with_context(|| format!("Cannot read {}", path.display()))
    };
    let mel = read(&mel_path)?;
    let encoder = read(&encoder_path)?;
    Ok(EmbeddingExtractor::new(
        roest::wake::Mel::read(&mel)
            .with_context(|| format!("Cannot parse {}", mel_path.display()))?,
        roest::wake::Encoder::read(&encoder)
            .with_context(|| format!("Cannot parse {}", encoder_path.display()))?,
        roest::listen::ModelIdentity::of(&mel, &encoder),
    ))
}
