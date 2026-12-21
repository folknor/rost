use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};

use crate::audio::AudioStream;
use crate::config::AudioConfig;
use crate::dtw;
use crate::embedding::{EMBEDDING_DIM, EmbeddingExtractor};
use crate::enroll::EnrollmentData;

/// How many embeddings (80ms each) a spoken word may be shorter or longer
/// than the enrolled samples.
const LENGTH_SLACK: usize = 3;

/// Run live detection against enrolled templates.
pub fn run(
    name: &str,
    threshold: Option<f32>,
    models_dir: &Path,
    audio_config: &AudioConfig,
    verbose: bool,
) -> Result<()> {
    let path = Path::new("enrollments").join(format!("{name}.json"));
    let enrollment = EnrollmentData::load(&path)?;
    let threshold = threshold.unwrap_or(enrollment.threshold);
    let templates = enrollment.to_arrays();

    let template_lengths: Vec<usize> = templates.iter().map(Vec::len).collect();
    let min_len = template_lengths.iter().copied().min().unwrap_or(1);
    let max_len = template_lengths.iter().copied().max().unwrap_or(1);

    println!(
        "Loaded '{}': {} templates, lengths {:?}",
        name,
        templates.len(),
        template_lengths,
    );
    println!("Threshold: {threshold}");
    println!("Listening... (Ctrl+C to stop)\n");

    let mut extractor =
        EmbeddingExtractor::new(models_dir).context("Failed to initialize embedding extractor")?;

    let audio_stream = AudioStream::start(audio_config).context("Failed to start audio capture")?;

    // Sliding window of recent embeddings
    let window_capacity = max_len + LENGTH_SLACK;
    let mut window: Vec<[f32; EMBEDDING_DIM]> = Vec::with_capacity(window_capacity + 1);

    let mut last_detection: Option<Instant> = None;
    let refractory_period = std::time::Duration::from_millis(1500);
    let mut check_counter = 0u32;

    loop {
        let chunk = audio_stream.recv()?;
        let new_embeddings = extractor.process(&chunk)?;

        for emb in new_embeddings {
            window.push(emb);

            // Keep window bounded
            if window.len() > window_capacity {
                window.remove(0);
            }

            check_counter += 1;

            // Check every embedding (one per 80ms of audio), trying different
            // query window sizes around the template lengths
            let query_min = min_len.saturating_sub(LENGTH_SLACK).max(1);
            if window.len() >= query_min {
                let mut best_dist = f32::INFINITY;
                for query_len in query_min..=window.len() {
                    let start = window.len() - query_len;
                    let query = &window[start..];
                    let dist = dtw::best_match_distance(query, &templates);
                    if dist < best_dist {
                        best_dist = dist;
                    }
                }

                if verbose && check_counter.is_multiple_of(6) {
                    println!("  distance: {best_dist:.4}");
                }

                let rested = last_detection.is_none_or(|t| t.elapsed() >= refractory_period);
                if best_dist < threshold && rested {
                    println!(">>> DETECTED '{name}' (distance: {best_dist:.4})");
                    last_detection = Some(Instant::now());
                    window.clear();
                }
            }
        }
    }
}
