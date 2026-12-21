use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use rost_vad::{End, Endpointer, FRAME_SAMPLES};
use serde::{Deserialize, Serialize};

use crate::audio::AudioStream;
use crate::config::{AudioConfig, VadConfig};
use crate::dtw;
use crate::embedding::{EMBEDDING_DIM, Embedding, EmbeddingExtractor};
use crate::vad::SileroVad;

/// The longest recording of one word, in seconds.
const MAX_SAMPLE_SECONDS: u32 = 5;

/// Current on-disk format version. Bump when the schema changes in an
/// incompatible way, and when `EmbeddingExtractor` starts producing different
/// values or a different rate, since saved embeddings are compared with live
/// ones. Files without `version` are version 1. The audio is not saved, so an
/// old file cannot be converted and `load` refuses it.
///
/// 1: 5 mel frames per 80ms, and repeated embeddings at the start of a sample.
/// 2: 8 mel frames per 80ms, one embedding per 80ms.
/// 3: the same frames, computed by rost-wake instead of ONNX Runtime, whose rounding differs.
/// 4: adds a measured DTW distance threshold, with the same embeddings as version 3.
const ENROLLMENT_FORMAT_VERSION: u32 = 4;

fn default_format_version() -> u32 {
    1
}

/// The part of the file that is readable whatever its version.
#[derive(Deserialize)]
struct Header {
    #[serde(default = "default_format_version")]
    version: u32,
}

/// Persisted enrollment data: a set of embedding sequences for a named word.
/// Uses `Vec<Vec<Vec<f32>>>` for serde compatibility (arrays > 32 aren't auto-supported).
#[derive(Debug, Serialize, Deserialize)]
pub struct EnrollmentData {
    version: u32,
    pub name: String,
    pub threshold: f32,
    pub samples: Vec<Vec<Vec<f32>>>,
}

impl EnrollmentData {
    /// Convert from the typed array format used at runtime.
    fn from_arrays(name: String, samples: Vec<Vec<Embedding>>) -> Result<Self> {
        ensure!(
            samples.len() >= 2,
            "At least two recorded samples are needed to measure the threshold"
        );
        // Hold each take out in turn. Use the worst nearest-template distance
        // with 0.05 headroom for new takes and the strict comparison in detect.
        let mut worst = 0.0_f32;
        for (index, sample) in samples.iter().enumerate() {
            let nearest = samples
                .iter()
                .enumerate()
                .filter(|(other, _)| *other != index)
                .map(|(_, template)| dtw::dtw_distance(sample, template))
                .fold(f32::INFINITY, f32::min);
            worst = worst.max(nearest);
        }
        let threshold = (worst + 0.05).min(2.0);
        let samples = samples
            .into_iter()
            .map(|seq| seq.into_iter().map(|emb| emb.to_vec()).collect())
            .collect();
        Ok(Self {
            version: ENROLLMENT_FORMAT_VERSION,
            name,
            threshold,
            samples,
        })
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
        Self::parse(&contents).with_context(|| format!("Cannot use enrollment file {path:?}"))
    }

    fn parse(contents: &str) -> Result<Self> {
        let Header { version } = serde_json::from_str(contents)?;
        ensure!(
            version == ENROLLMENT_FORMAT_VERSION,
            "it has format version {version}, but this build needs version \
             {ENROLLMENT_FORMAT_VERSION}. Record the word again with `rost enroll`"
        );
        let data: Self = serde_json::from_str(contents)?;
        ensure!(
            (0.0..=2.0).contains(&data.threshold),
            "DTW threshold must be between 0 and 2"
        );
        ensure!(
            !data.samples.is_empty() && data.samples.iter().all(|seq| !seq.is_empty()),
            "it has no samples, or an empty one"
        );
        ensure!(
            data.samples
                .iter()
                .flatten()
                .all(|e| e.len() == EMBEDDING_DIM),
            "it has embeddings that are not {EMBEDDING_DIM} values long"
        );
        Ok(data)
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
    ensure!(num_samples >= 2, "Enrollment requires at least two samples");
    let mut extractor =
        EmbeddingExtractor::new(models_dir).context("Failed to initialize embedding extractor")?;

    let vad_config = VadConfig::for_enrollment(vad_model_path);
    let mut vad = SileroVad::new(&vad_config).context("Failed to initialize VAD")?;

    let audio_stream = AudioStream::start(audio_config).context("Failed to start audio capture")?;

    let mut samples = Vec::new();

    for i in 1..=num_samples {
        print!("Sample {i}/{num_samples}: Press Enter, then say the word...");
        std::io::stdout().flush()?;
        let mut line = String::new();
        std::io::stdin().read_line(&mut line)?;

        let (embeddings, duration) = loop {
            // Drain any buffered audio
            audio_stream.drain();
            extractor.reset();
            vad.reset();
            println!("  Recording... speak now!");
            if let Some(sample) = record(&audio_stream, &mut extractor, &mut vad, &vad_config)? {
                break sample;
            }
            println!("  No speech detected, try again.");
        };

        if embeddings.is_empty() {
            println!("  Warning: no embeddings captured, skipping sample.");
            continue;
        }

        println!(
            "  Got {:.1}s of audio, {} embeddings.",
            duration,
            embeddings.len()
        );
        samples.push(embeddings);
    }

    let enrollment = EnrollmentData::from_arrays(name.to_string(), samples)?;

    let path = Path::new("enrollments").join(format!("{name}.json"));
    enrollment.save(&path)?;

    println!(
        "\nEnrolled '{}' with {} samples, DTW threshold {:.4}, saved to {}",
        name,
        enrollment.samples.len(),
        enrollment.threshold,
        path.display()
    );

    audio_stream.stop();
    Ok(())
}

/// Record one word. Returns its embeddings and the seconds of audio, or `None`
/// if nobody spoke.
fn record(
    audio_stream: &AudioStream,
    extractor: &mut EmbeddingExtractor,
    vad: &mut SileroVad,
    vad_config: &VadConfig,
) -> Result<Option<(Vec<Embedding>, f32)>> {
    let mut endpointer = Endpointer::new(&vad_config.endpoint(MAX_SAMPLE_SECONDS));
    let mut embeddings = Vec::new();
    let mut total_samples = 0usize;
    let mut partial: Vec<f32> = Vec::new();
    loop {
        let chunk = audio_stream.recv()?;
        total_samples += chunk.len();
        embeddings.extend(extractor.process(&chunk)?);

        partial.extend_from_slice(&chunk);
        while let Some((&frame, rest)) = partial.split_first_chunk::<FRAME_SAMPLES>() {
            partial = rest.to_vec();
            match endpointer.push(Some(vad.process(&frame)?)) {
                None => {}
                Some(End::Silence | End::Limit) if endpointer.qualified() => {
                    return Ok(Some((embeddings, total_samples as f32 / 16000.0)));
                }
                Some(_) => return Ok(None),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_error(json: &str) -> String {
        EnrollmentData::parse(json).map_or_else(|e| format!("{e:#}"), |_| "parsed".into())
    }

    #[test]
    fn current_version_round_trips() -> Result<()> {
        let samples = vec![vec![[0.5; EMBEDDING_DIM]; 3]; 2];
        let data = EnrollmentData::from_arrays("submit".into(), samples.clone())?;
        let parsed = EnrollmentData::parse(&serde_json::to_string(&data)?)?;
        assert_eq!(parsed.name, "submit");
        assert_eq!(parsed.threshold, data.threshold);
        assert!((parsed.threshold - 0.05).abs() < 1e-6);
        assert_eq!(parsed.to_arrays(), samples);
        Ok(())
    }

    #[test]
    fn other_versions_are_refused_before_the_rest_is_read() {
        let unversioned = parse_error(r#"{"name": "submit", "samples": []}"#);
        assert!(unversioned.contains("format version 1"), "{unversioned}");
        assert!(unversioned.contains("rost enroll"), "{unversioned}");

        let uncalibrated = parse_error(r#"{"version": 3, "name": "submit", "samples": []}"#);
        assert!(uncalibrated.contains("format version 3"), "{uncalibrated}");
        assert!(uncalibrated.contains("rost enroll"), "{uncalibrated}");

        let newer = parse_error(r#"{"samples": "a new schema", "version": 99}"#);
        assert!(newer.contains("format version 99"), "{newer}");
    }

    #[test]
    fn malformed_samples_are_refused() {
        for samples in ["[]", "[[]]", "[[[1.0, 2.0]]]"] {
            let json = format!(
                r#"{{"version": {ENROLLMENT_FORMAT_VERSION}, "name": "x", "threshold": 0.05, "samples": {samples}}}"#
            );
            assert!(parse_error(&json).contains("it has"), "{samples}");
        }
    }
}
