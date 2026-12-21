use std::io::{self, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use rost_vad::{End, Endpointer, FRAME_SAMPLES};
use serde::{Deserialize, Serialize};

use crate::audio::AudioStream;
use crate::config::{AudioConfig, VadConfig};
use crate::dtw;
use crate::embedding::{EMBEDDING_DIM, Embedding, EmbeddingExtractor, ModelIdentity};
use crate::vad::SileroVad;

/// The longest recording of one word, in seconds.
const MAX_SAMPLE_SECONDS: u32 = 5;

const MAX_ATTEMPTS: usize = 3;

pub(crate) struct WordName<'a>(&'a str);

impl<'a> WordName<'a> {
    pub(crate) fn parse(name: &'a str) -> Result<Self> {
        ensure!(
            !name.is_empty()
                && name
                    .bytes()
                    .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-')),
            "Word name must match [a-z0-9_-]+"
        );
        Ok(Self(name))
    }

    fn legacy_path(&self) -> PathBuf {
        Path::new("enrollments").join(format!("{}.json", self.0))
    }

    fn path(&self) -> Result<PathBuf> {
        let base = crate::audio::env::var("XDG_DATA_HOME")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .or_else(|| {
                let home = PathBuf::from(crate::audio::env::var("HOME")?);
                home.is_absolute().then(|| home.join(".local/share"))
            })
            .context("Set XDG_DATA_HOME or HOME to an absolute path")?;
        Ok(base
            .join("rost/enrollments")
            .join(format!("{}.json", self.0)))
    }

    pub(crate) fn load(&self) -> Result<(PathBuf, EnrollmentData)> {
        let path = self.path()?;
        match std::fs::read_to_string(&path) {
            Ok(contents) => {
                let data = EnrollmentData::parse(&contents)
                    .with_context(|| format!("Cannot use enrollment file {path:?}"))?;
                Ok((path, data))
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                let path = self.legacy_path();
                let data = EnrollmentData::load(&path)?;
                Ok((path, data))
            }
            Err(error) => {
                Err(error).with_context(|| format!("Failed to read enrollment file: {path:?}"))
            }
        }
    }
}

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
/// 5: identifies the mel and embedding exports used to record the takes.
const ENROLLMENT_FORMAT_VERSION: u32 = 5;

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
#[serde(deny_unknown_fields)]
pub struct EnrollmentData {
    version: u32,
    pub models: ModelIdentity,
    pub name: String,
    pub threshold: f32,
    pub samples: Vec<Vec<Vec<f32>>>,
}

impl EnrollmentData {
    /// Convert from the typed array format used at runtime.
    fn from_arrays(
        name: String,
        samples: Vec<Vec<Embedding>>,
        models: ModelIdentity,
    ) -> Result<Self> {
        ensure!(
            samples.len() >= 2,
            "At least two recorded samples are needed to measure the threshold"
        );
        // Hold each take out in turn and score it at every frame as live
        // detection would. Use the worst held-out score plus 0.05 headroom.
        let mut worst = 0.0_f32;
        for (index, sample) in samples.iter().enumerate() {
            let templates = samples
                .iter()
                .enumerate()
                .filter(|(other, _)| *other != index)
                .map(|(_, template)| template.as_slice());
            let matcher = dtw::Matcher::new(templates).context("No calibration templates")?;
            let nearest = (1..=sample.len())
                .filter_map(|end| matcher.distance(&sample[..end]))
                .fold(f32::INFINITY, f32::min);
            ensure!(
                nearest.is_finite(),
                "Sample {} is too short to calibrate",
                index + 1
            );
            worst = worst.max(nearest);
        }
        let threshold = (worst + 0.05).min(dtw::MAX_DISTANCE);
        let samples = samples
            .into_iter()
            .map(|seq| seq.into_iter().map(|emb| emb.to_vec()).collect())
            .collect();
        Ok(Self {
            version: ENROLLMENT_FORMAT_VERSION,
            models,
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
            dtw::valid_threshold(data.threshold),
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

    /// Save enrollment data by atomically replacing the destination.
    pub fn save(&self, path: &Path) -> Result<()> {
        ensure!(
            path.file_name().is_some(),
            "enrollment path has no filename: {path:?}"
        );
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(parent)
            .with_context(|| format!("Failed to create directory: {parent:?}"))?;
        let metadata = std::fs::symlink_metadata(parent)?;
        // The private directory must belong to the effective user creating the file.
        let uid = unsafe { libc::geteuid() };
        ensure!(
            metadata.is_dir() && metadata.uid() == uid && metadata.mode() & 0o077 == 0,
            "Enrollment directory must be owned by the current user and private: {parent:?}"
        );
        let json =
            serde_json::to_string_pretty(self).context("Failed to serialize enrollment data")?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent)
            .with_context(|| format!("Failed to create enrollment tmp file in {parent:?}"))?;
        tmp.write_all(json.as_bytes())
            .with_context(|| format!("Failed to write enrollment tmp file: {:?}", tmp.path()))?;
        tmp.persist(path)
            .map_err(|error| error.error)
            .with_context(|| format!("Failed to rename enrollment file into place: {path:?}"))?;
        Ok(())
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
    let path = WordName::parse(name)?.path()?;
    ensure!(num_samples >= 2, "Enrollment requires at least two samples");
    let mut extractor =
        EmbeddingExtractor::new(models_dir).context("Failed to initialize embedding extractor")?;

    let vad_config = VadConfig::for_enrollment(vad_model_path);
    let mut vad = SileroVad::new(&vad_config).context("Failed to initialize VAD")?;

    let mut audio_stream =
        AudioStream::start(audio_config).context("Failed to start audio capture")?;

    let mut samples = Vec::new();

    for i in 1..=num_samples {
        eprintln!("Sample {i}/{num_samples}: Press Enter, then say the word...");
        let mut line = String::new();
        ensure!(
            std::io::stdin().read_line(&mut line)? != 0,
            "Enrollment input closed"
        );

        let (embeddings, duration) = retry_take(|| {
            audio_stream.drain();
            extractor.reset();
            vad.reset();
            eprintln!("  Recording... speak now!");
            record(
                || audio_stream.recv(),
                |chunk| extractor.process(chunk),
                |frame| Ok(vad.process(frame)?),
                &vad_config,
            )
        })
        .with_context(|| format!("Could not record sample {i}/{num_samples}"))?;

        eprintln!(
            "  Got {:.1}s of audio, {} embeddings.",
            duration,
            embeddings.len()
        );
        samples.push(embeddings);
    }

    let enrollment = EnrollmentData::from_arrays(name.to_string(), samples, extractor.identity())?;

    enrollment.save(&path)?;

    crate::report::line(format_args!(
        "Enrolled '{}' with {} samples, DTW threshold {:.4}, saved to {}",
        name,
        enrollment.samples.len(),
        enrollment.threshold,
        path.display()
    ));

    // Dropping the stream shuts down capture here and on early returns.
    drop(audio_stream);
    Ok(())
}

fn retry_take(
    mut attempt: impl FnMut() -> Result<Option<(Vec<Embedding>, f32)>>,
) -> Result<(Vec<Embedding>, f32)> {
    for _ in 0..MAX_ATTEMPTS {
        match attempt()? {
            Some(sample) if !sample.0.is_empty() => return Ok(sample),
            Some(_) => eprintln!("  Recording was too short to produce embeddings."),
            None => eprintln!("  No speech detected."),
        }
    }
    anyhow::bail!("No usable recording after {MAX_ATTEMPTS} attempts")
}

/// Record one word. Returns its embeddings and the seconds of audio, or `None`
/// if nobody spoke.
fn record(
    mut recv: impl FnMut() -> Result<Vec<f32>>,
    mut embed: impl FnMut(&[f32]) -> Result<Vec<Embedding>>,
    mut speech_probability: impl FnMut(&[f32; FRAME_SAMPLES]) -> Result<f32>,
    vad_config: &VadConfig,
) -> Result<Option<(Vec<Embedding>, f32)>> {
    let mut endpointer = Endpointer::new(&vad_config.endpoint(MAX_SAMPLE_SECONDS));
    let mut embeddings = Vec::new();
    let mut total_samples = 0usize;
    let mut partial: Vec<f32> = Vec::new();
    loop {
        let chunk = recv()?;
        partial.extend_from_slice(&chunk);
        let (frames, rest) = partial.as_chunks::<FRAME_SAMPLES>();
        let consumed = partial.len() - rest.len();
        for frame in frames {
            let end = endpointer.push(Some(speech_probability(frame)?));
            embeddings.extend(embed(frame)?);
            total_samples += frame.len();
            match end {
                None => {}
                Some(End::Silence | End::Limit) if endpointer.qualified() => {
                    return Ok(Some((embeddings, total_samples as f32 / 16000.0)));
                }
                Some(_) => return Ok(None),
            }
        }
        partial.drain(..consumed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODELS: ModelIdentity = ModelIdentity { mel: 1, encoder: 2 };

    fn parse_error(json: &str) -> String {
        EnrollmentData::parse(json).map_or_else(|e| format!("{e:#}"), |_| "parsed".into())
    }

    #[test]
    fn calibration_uses_the_live_score_for_held_out_audio() -> Result<()> {
        let positive = [1.0; EMBEDDING_DIM];
        let negative = [-1.0; EMBEDDING_DIM];
        let samples = vec![vec![positive, negative], vec![negative, positive]];
        let enrollment = EnrollmentData::from_arrays("word".into(), samples.clone(), MODELS)?;
        assert!((enrollment.threshold - 1.05).abs() < 1e-6);

        let matcher =
            dtw::Matcher::new(samples.iter().map(Vec::as_slice)).context("Missing templates")?;
        let held_out = [positive, positive];
        assert!((1..=held_out.len()).any(|end| {
            matcher
                .distance(&held_out[..end])
                .is_some_and(|score| score < enrollment.threshold)
        }));
        Ok(())
    }

    #[test]
    fn word_names_are_safe_path_components() -> Result<()> {
        for name in ["", "../../x", "a/b", "Word", "with space", "word.json"] {
            assert!(WordName::parse(name).is_err(), "{name:?}");
        }
        assert_eq!(
            WordName::parse("word_1-ok")?.legacy_path(),
            Path::new("enrollments/word_1-ok.json")
        );
        Ok(())
    }

    #[test]
    fn recording_retries_short_takes_and_bounds_silence() -> Result<()> {
        let mut config = VadConfig::for_enrollment("");
        config.min_speech_duration_ms = 32;
        config.silence_duration_ms = 32;
        config.no_speech_timeout_ms = 32;

        let mut attempts = 0;
        let (embeddings, _) = retry_take(|| {
            attempts += 1;
            let mut probabilities = [1.0, 0.0].into_iter();
            record(
                || Ok(vec![0.0; FRAME_SAMPLES]),
                |_| {
                    Ok(if attempts == 1 {
                        vec![]
                    } else {
                        vec![[1.0; EMBEDDING_DIM]]
                    })
                },
                |_| probabilities.next().context("Unexpected extra frame"),
                &config,
            )
        })?;
        assert_eq!(attempts, 2);
        assert!(!embeddings.is_empty());

        let mut attempts = 0;
        let result = retry_take(|| {
            attempts += 1;
            record(
                || Ok(vec![0.0; FRAME_SAMPLES]),
                |_| Ok(vec![]),
                |_| Ok(0.0),
                &config,
            )
        });
        assert!(result.is_err());
        assert_eq!(attempts, MAX_ATTEMPTS);
        Ok(())
    }

    #[test]
    fn recording_stops_at_the_same_frame_across_receive_boundaries() -> Result<()> {
        let mut config = VadConfig::for_enrollment("");
        config.min_speech_duration_ms = 32;
        config.silence_duration_ms = 32;
        let samples = [
            vec![1.0; FRAME_SAMPLES],
            vec![0.0; FRAME_SAMPLES],
            vec![2.0; FRAME_SAMPLES],
        ]
        .concat();
        for chunk_size in [FRAME_SAMPLES / 2 + 1, FRAME_SAMPLES, samples.len()] {
            let mut chunks = samples.chunks(chunk_size);
            let mut embedded = Vec::new();
            let (_, duration) = record(
                || {
                    Ok(chunks
                        .next()
                        .context("Recording ran past its endpoint")?
                        .to_vec())
                },
                |frame| {
                    embedded.extend_from_slice(frame);
                    Ok(Vec::new())
                },
                |frame| Ok(frame[0]),
                &config,
            )?
            .context("Expected a qualified recording")?;
            assert_eq!(embedded, samples[..2 * FRAME_SAMPLES]);
            assert!((duration - 0.064).abs() < f32::EPSILON);
        }
        Ok(())
    }

    #[test]
    fn concurrent_saves_leave_one_complete_enrollment() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir_in(".")?;
        let private = dir.path().join("private");
        let path = private.join("word.json");
        std::fs::DirBuilder::new().mode(0o700).create(&private)?;
        std::fs::write(&path, "old enrollment")?;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644))?;
        let first = EnrollmentData::from_arrays(
            "word".into(),
            vec![vec![[0.5; EMBEDDING_DIM]; 3]; 2],
            MODELS,
        )?;
        let second = EnrollmentData::from_arrays(
            "word".into(),
            vec![vec![[0.25; EMBEDDING_DIM]; 16]; 2],
            MODELS,
        )?;
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|scope| -> Result<()> {
            let (start_ref, path_ref, first_ref) = (&start, &path, &first);
            let writer = scope.spawn(move || {
                start_ref.wait();
                first_ref.save(path_ref)
            });
            start.wait();
            let result = second.save(&path);
            writer
                .join()
                .map_err(|_| anyhow::anyhow!("Enrollment writer panicked"))??;
            result
        })?;
        assert_eq!(std::fs::metadata(&path)?.mode() & 0o777, 0o600);
        let saved = std::fs::read_to_string(&path)?;
        assert!(
            saved == serde_json::to_string_pretty(&first)?
                || saved == serde_json::to_string_pretty(&second)?
        );
        assert_eq!(std::fs::read_dir(private)?.count(), 1);
        Ok(())
    }

    #[test]
    fn current_version_round_trips() -> Result<()> {
        let samples = vec![vec![[0.5; EMBEDDING_DIM]; 3]; 2];
        let data = EnrollmentData::from_arrays("submit".into(), samples.clone(), MODELS)?;
        let parsed = EnrollmentData::parse(&serde_json::to_string(&data)?)?;
        assert_eq!(parsed.name, "submit");
        assert_eq!(parsed.models, MODELS);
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
                r#"{{"version": {ENROLLMENT_FORMAT_VERSION}, "name": "x", "threshold": 0.05, "models": {{"mel": 1, "encoder": 2}}, "samples": {samples}}}"#
            );
            assert!(parse_error(&json).contains("it has"), "{samples}");
        }
    }
}
