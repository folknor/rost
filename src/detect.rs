use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};

use crate::audio::AudioStream;
use crate::config::AudioConfig;
use crate::dtw;
use crate::embedding::{EmbeddingExtractor, EMBEDDING_DIM};
use crate::enroll::EnrollmentData;

/// Run live detection against enrolled templates.
pub fn run(
    name: &str,
    threshold: f32,
    models_dir: &Path,
    audio_config: &AudioConfig,
    verbose: bool,
) -> Result<()> {
    let path = Path::new("enrollments").join(format!("{name}.json"));
    let enrollment = EnrollmentData::load(&path)?;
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

    let mut extractor = EmbeddingExtractor::new(models_dir)
        .context("Failed to initialize embedding extractor")?;

    let audio_stream = AudioStream::start(audio_config)
        .context("Failed to start audio capture")?;

    // Sliding window of recent embeddings
    let window_capacity = max_len + 4; // some headroom
    let mut window: Vec<[f32; EMBEDDING_DIM]> = Vec::with_capacity(window_capacity);

    let mut last_detection = Instant::now();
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

            // Check every embedding (they arrive ~every 640ms worth of audio)
            if window.len() >= min_len {
                // Try different query window sizes around the template lengths
                let query_min = min_len.saturating_sub(2).max(1);
                let query_max = (max_len + 2).min(window.len());

                let mut best_dist = f32::INFINITY;
                for query_len in query_min..=query_max {
                    if query_len > window.len() {
                        continue;
                    }
                    let start = window.len() - query_len;
                    let query = &window[start..];
                    let dist = dtw::best_match_distance(query, &templates);
                    if dist < best_dist {
                        best_dist = dist;
                    }
                }

                if verbose && check_counter.is_multiple_of(4) {
                    println!("  distance: {best_dist:.4}");
                }

                if best_dist < threshold && last_detection.elapsed() >= refractory_period {
                    println!(">>> DETECTED '{name}' (distance: {best_dist:.4})");
                    last_detection = Instant::now();
                    window.clear();
                    extractor.reset();
                }
            }
        }
    }
}
