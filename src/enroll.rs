use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::audio::AudioStream;
use crate::config::AudioConfig;
use crate::embedding::{EMBEDDING_DIM, EmbeddingExtractor};
use crate::vad::SileroVad;

/// Current on-disk format version. Bump when changing the schema in an
/// incompatible way; older files without `version` default to 1.
pub const ENROLLMENT_FORMAT_VERSION: u32 = 1;

fn default_format_version() -> u32 {
    1
}

/// Persisted enrollment data: a set of embedding sequences for a named word.
/// Uses `Vec<Vec<Vec<f32>>>` for serde compatibility (arrays > 32 aren't auto-supported).
#[derive(Debug, Serialize, Deserialize)]
pub struct EnrollmentData {
    #[serde(default = "default_format_version")]
    pub version: u32,
    pub name: String,
    pub samples: Vec<Vec<Vec<f32>>>,
}

impl EnrollmentData {
    /// Convert from the typed array format used at runtime.
    pub fn from_arrays(name: String, samples: Vec<Vec<[f32; EMBEDDING_DIM]>>) -> Self {
        let samples = samples
            .into_iter()
            .map(|seq| seq.into_iter().map(|emb| emb.to_vec()).collect())
            .collect();
        Self {
            version: ENROLLMENT_FORMAT_VERSION,
            name,
            samples,
        }
    }

    /// Convert to the typed array format for DTW matching.
    pub fn to_arrays(&self) -> Vec<Vec<[f32; EMBEDDING_DIM]>> {
        self.samples
            .iter()
            .map(|seq| {
                seq.iter()
                    .map(|emb| {
                        let mut arr = [0.0f32; EMBEDDING_DIM];
                        arr.copy_from_slice(&emb[..EMBEDDING_DIM]);
                        arr
                    })
                    .collect()
            })
            .collect()
    }

    /// Load enrollment data from a JSON file.
    pub fn load(path: &Path) -> Result<Self> {
        let contents = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read enrollment file: {path:?}"))?;
        serde_json::from_str(&contents)
            .with_context(|| format!("Failed to parse enrollment file: {path:?}"))
    }

    /// Save enrollment data to a JSON file. Writes atomically via a `.tmp`
    /// sibling + rename so a crash mid-write can't corrupt the existing file.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create directory: {parent:?}"))?;
        }
        let json =
            serde_json::to_string_pretty(self).context("Failed to serialize enrollment data")?;
        let tmp = match path.file_name() {
            Some(name) => {
                let mut tmp_name = name.to_os_string();
                tmp_name.push(".tmp");
                path.with_file_name(tmp_name)
            }
            None => anyhow::bail!("enrollment path has no filename: {path:?}"),
        };
        std::fs::write(&tmp, json)
            .with_context(|| format!("Failed to write enrollment tmp file: {tmp:?}"))?;
        std::fs::rename(&tmp, path)
            .with_context(|| format!("Failed to rename enrollment file into place: {path:?}"))
    }
}

/// Run the enrollment process: record samples and save embedding sequences.
pub fn run(
    name: &str,
    num_samples: usize,
    models_dir: &Path,
    vad_model_path: &str,
    audio_config: &AudioConfig,
) -> Result<()> {
    let mut extractor =
        EmbeddingExtractor::new(models_dir).context("Failed to initialize embedding extractor")?;

    let vad_config = crate::config::VadConfig::for_enrollment();
    let mut vad =
        SileroVad::new(vad_model_path, &vad_config).context("Failed to initialize VAD")?;

    let audio_stream = AudioStream::start(audio_config).context("Failed to start audio capture")?;

    let mut samples = Vec::new();

    for i in 1..=num_samples {
        print!("Sample {i}/{num_samples}: Press Enter, then say the word...");
        std::io::stdout().flush()?;
        let mut line = String::new();
        std::io::stdin().read_line(&mut line)?;

        // Drain any buffered audio
        audio_stream.drain();
        extractor.reset();
        vad.reset();

        println!("  Recording... speak now!");

        let mut embeddings = Vec::new();
        let mut speech_started = false;
        let mut total_samples = 0usize;

        loop {
            let chunk = audio_stream.recv()?;
            total_samples += chunk.len();

            // Extract embeddings from this chunk
            let new_embeddings = extractor.process(&chunk)?;
            embeddings.extend(new_embeddings);

            // Use VAD to detect speech boundaries
            match vad.process(&chunk)? {
                Some(true) => {
                    speech_started = true;
                }
                Some(false) if speech_started => {
                    // Speech ended
                    break;
                }
                _ => {}
            }

            // Safety: 5-second hard cap
            if total_samples > 16000 * 5 {
                if speech_started {
                    break;
                }
                println!("  No speech detected in 5s, try again.");
                embeddings.clear();
                extractor.reset();
                vad.reset();
                audio_stream.drain();
                total_samples = 0;
                println!("  Recording... speak now!");
            }
        }

        if embeddings.is_empty() {
            println!("  Warning: no embeddings captured, skipping sample.");
            continue;
        }

        let duration = total_samples as f32 / 16000.0;
        println!(
            "  Got {:.1}s of audio, {} embeddings.",
            duration,
            embeddings.len()
        );
        samples.push(embeddings);
    }

    if samples.is_empty() {
        anyhow::bail!("No samples captured, enrollment failed.");
    }

    let enrollment = EnrollmentData::from_arrays(name.to_string(), samples);

    let path = Path::new("enrollments").join(format!("{name}.json"));
    enrollment.save(&path)?;

    println!(
        "\nEnrolled '{}' with {} samples, saved to {}",
        name,
        enrollment.samples.len(),
        path.display()
    );

    audio_stream.stop();
    Ok(())
}
