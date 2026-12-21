use std::path::Path;

use anyhow::{Context, Result, ensure};

use crate::audio::AudioStream;
use crate::config::AudioConfig;
use crate::dtw;
use crate::embedding::EMBEDDING_DIM;
use crate::enroll::{ModelIdentity, WordName};

const VERBOSE_EVERY_EMBEDDINGS: usize = 6;

const REFRACTORY_EMBEDDINGS: usize = (1500 * crate::SAMPLE_RATE / 1000).div_ceil(roest::wake::HOP);

pub(crate) fn parse_threshold(text: &str) -> Result<f32, String> {
    text.parse::<f32>()
        .ok()
        .filter(|value| dtw::valid_threshold(*value))
        .ok_or_else(|| format!("DTW threshold must be between 0 and {}", dtw::MAX_DISTANCE))
}

/// Run live detection against enrolled templates.
pub fn run(
    name: &str,
    threshold: Option<f32>,
    models_dir: &Path,
    audio_config: &AudioConfig,
    verbose: bool,
) -> Result<()> {
    let (path, enrollment) = WordName::parse(name)?.load()?;
    let mut extractor =
        crate::embedding::load(models_dir).context("Failed to initialize embedding extractor")?;
    ensure!(
        enrollment.models == ModelIdentity::from(extractor.identity()),
        "{} was recorded with different wake word models. Use the original models or record the word again with `rost enroll`",
        path.display()
    );
    let threshold = threshold.unwrap_or(enrollment.threshold);
    let templates = enrollment.to_arrays();

    let template_lengths: Vec<usize> = templates.iter().map(Vec::len).collect();
    // Loading rejects empty enrollments before audio capture starts.
    let matcher = dtw::Matcher::new(templates.iter().map(Vec::as_slice))
        .with_context(|| format!("No templates in {}", path.display()))?;

    tracing::info!(
        name,
        templates = templates.len(),
        ?template_lengths,
        threshold,
        "Loaded enrollment"
    );
    let mut audio_stream =
        AudioStream::start(audio_config).context("Failed to start audio capture")?;
    tracing::info!("Listening... (Ctrl+C to stop)");

    // Sliding window of recent embeddings
    let window_capacity = matcher.window_capacity();
    let mut window: Vec<[f32; EMBEDDING_DIM]> = Vec::with_capacity(window_capacity + 1);

    // DTW scores a rolling window containing the same utterance for several
    // embeddings. Clear it and wait before reporting another match.
    let mut cooldown: usize = 0;
    let mut verbose_phase = 0;

    loop {
        let chunk = audio_stream.recv()?;
        // An extractor error ends this command and drops the DTW window.
        let new_embeddings = extractor.process(&chunk)?;

        for emb in new_embeddings {
            cooldown = cooldown.saturating_sub(1);
            window.push(emb);

            // Keep window bounded
            if window.len() > window_capacity {
                window.remove(0);
            }

            verbose_phase = (verbose_phase + 1) % VERBOSE_EVERY_EMBEDDINGS;

            if let Some(best_dist) = matcher.distance(&window) {
                if verbose && verbose_phase == 0 {
                    eprintln!("  distance: {best_dist:.4}");
                }

                if best_dist < threshold && cooldown == 0 {
                    crate::report::line(format_args!(
                        ">>> DETECTED '{name}' (distance: {best_dist:.4})"
                    ));
                    cooldown = REFRACTORY_EMBEDDINGS;
                    window.clear();
                }
            }
        }
    }
}
