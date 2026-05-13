use anyhow::{Context, Result};
use tracing::{debug, info, warn};
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters,
};

use crate::config::SttConfig;

/// Known Whisper hallucination phrases that appear in silent or noisy audio.
const HALLUCINATION_PHRASES: &[&str] = &[
    "[MUSIC]",
    "[music]",
    "[Music]",
    "[BLANK_AUDIO]",
    "[Blank Audio]",
    "[blank_audio]",
    "[SOUND]",
    "[sound]",
    "(music)",
    "(Music)",
    "Thank you.",
    "Thank you!",
    "Thank you for watching.",
    "Thank you for watching!",
    "Thanks for watching.",
    "Thanks for watching!",
    "Subscribe",
    "subscribe",
    "Like and subscribe",
    "Please subscribe",
    "Takk for at du så på.",
    "Takk for at du så på!",
    "Teksting av Nicolai Winther",
    "Undertekster av Ai-Media",
    "...",
    "you",
    "You",
];

/// Threshold above which a segment is considered non-speech and filtered out.
const NO_SPEECH_PROB_THRESHOLD: f32 = 0.6;

/// Minimum N-gram size for repetition detection.
const NGRAM_SIZE: usize = 3;

/// Maximum consecutive repetitions before truncating.
const MAX_REPETITIONS: usize = 2;

/// Speech-to-text transcriber backed by whisper-rs (whisper.cpp).
pub struct Transcriber {
    ctx: WhisperContext,
    warmup_language: String,
}

impl Transcriber {
    /// Load a GGML whisper model and warm up the inference engine.
    ///
    /// Runs a 1-second silent audio segment through inference at startup so the
    /// first real transcription doesn't pay cold-start costs. The warmup uses
    /// the same language as later transcription so it actually primes the path
    /// that will run in production.
    pub fn new(model_path: &str, warmup_language: &str) -> Result<Self> {
        // Suppress whisper.cpp / GGML log noise before loading the model
        whisper_rs::install_logging_hooks();

        info!("Loading whisper model from {model_path}");
        let ctx = WhisperContext::new_with_params(model_path, WhisperContextParameters::default())
            .context("Failed to load whisper model")?;
        info!("Whisper model loaded");

        let transcriber = Self {
            ctx,
            warmup_language: warmup_language.to_string(),
        };
        transcriber.warmup()?;

        Ok(transcriber)
    }

    /// Run inference on 1 second of silence to warm up the model (JIT, caches, etc.).
    fn warmup(&self) -> Result<()> {
        info!("Warming up whisper model with 1s of silence");
        let silence = vec![0.0f32; 16000]; // 1 second at 16kHz
        let mut state = self
            .ctx
            .create_state()
            .context("Failed to create whisper state for warmup")?;

        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(Some(&self.warmup_language));
        params.set_no_context(true);
        params.set_single_segment(true);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);

        if let Err(e) = state.full(params, &silence) {
            warn!("Whisper warmup inference failed: {e}");
        }
        info!("Whisper warmup complete");
        Ok(())
    }

    /// Transcribe 16kHz mono f32 audio samples to text.
    ///
    /// Applies the `audio_ctx` optimization for short audio (~30% speedup),
    /// hallucination filtering, and repetition loop detection.
    pub fn transcribe(&self, audio: &[f32], config: &SttConfig) -> Result<String> {
        if audio.is_empty() {
            return Ok(String::new());
        }

        let mut state = self
            .ctx
            .create_state()
            .context("Failed to create whisper state")?;

        let params = self.build_params(audio.len(), config);

        state
            .full(params, audio)
            .context("Whisper inference failed")?;

        let text = self.extract_and_filter(&state);
        debug!("Transcribed: {text:?}");

        Ok(text)
    }

    /// Build whisper inference parameters with all optimizations applied.
    fn build_params<'a>(&self, n_samples: usize, config: &'a SttConfig) -> FullParams<'a, 'a> {
        let strategy = if config.beam_size > 1 {
            SamplingStrategy::BeamSearch {
                beam_size: config.beam_size,
                patience: -1.0,
            }
        } else {
            SamplingStrategy::Greedy { best_of: 1 }
        };

        let mut params = FullParams::new(strategy);

        // Language
        params.set_language(Some(&config.language));

        // audio_ctx optimization: only process mel frames covering actual audio length.
        // Each mel frame covers 160 samples (10ms at 16kHz). Cap at 1500 (30s max).
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let audio_ctx = ((n_samples / 160) as i32).min(1500);
        params.set_audio_ctx(audio_ctx);

        // Prevent cross-segment hallucination contamination
        params.set_no_context(true);

        // Suppress non-speech tokens
        params.set_suppress_nst(true);

        // Suppress printing to stdout/stderr
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);

        params
    }

    /// Extract text from whisper segments, applying hallucination and quality filters.
    fn extract_and_filter(&self, state: &whisper_rs::WhisperState) -> String {
        let n_segments = state.full_n_segments();
        let mut segments: Vec<String> = Vec::new();

        for i in 0..n_segments {
            let Some(segment) = state.get_segment(i) else {
                continue;
            };

            // Skip segments with high non-speech probability
            let no_speech_prob = segment.no_speech_probability();
            if no_speech_prob > NO_SPEECH_PROB_THRESHOLD {
                debug!("Skipping segment {i}: no_speech_prob={no_speech_prob:.3}");
                continue;
            }

            let text = match segment.to_str_lossy() {
                Ok(cow) => cow.to_string(),
                Err(e) => {
                    warn!("Failed to decode segment {i} text: {e}");
                    continue;
                }
            };

            let trimmed = text.trim();
            if trimmed.is_empty() {
                continue;
            }

            // Filter known hallucination phrases
            if is_hallucination(trimmed) {
                debug!("Filtered hallucination segment {i}: {trimmed:?}");
                continue;
            }

            segments.push(trimmed.to_string());
        }

        let joined = segments.join(" ");
        let cleaned = remove_repetition_loops(&joined);
        cleaned.trim().to_string()
    }
}

/// Check if a text segment matches a known hallucination phrase.
fn is_hallucination(text: &str) -> bool {
    let trimmed = text.trim();
    for phrase in HALLUCINATION_PHRASES {
        if trimmed.eq_ignore_ascii_case(phrase) {
            return true;
        }
    }
    // Also catch bracket-enclosed patterns like [anything]
    if trimmed.starts_with('[') && trimmed.ends_with(']') && trimmed.len() < 30 {
        return true;
    }
    if trimmed.starts_with('(') && trimmed.ends_with(')') && trimmed.len() < 30 {
        return true;
    }
    false
}

/// Detect and remove repetition loops in transcribed text.
///
/// Finds 3+ consecutive identical N-gram sequences and keeps only the first occurrence.
/// Works with word-level N-grams of size `NGRAM_SIZE`.
fn remove_repetition_loops(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < NGRAM_SIZE * MAX_REPETITIONS {
        return text.to_string();
    }

    let mut result_words: Vec<&str> = Vec::with_capacity(words.len());
    let mut i = 0;

    while i < words.len() {
        // Try to find a repeating N-gram starting at position i
        let mut found_loop = false;

        // Try different N-gram sizes from NGRAM_SIZE up to half the remaining text
        let max_n = ((words.len() - i) / 2).min(10);
        for n in NGRAM_SIZE..=max_n {
            let ngram = &words[i..i + n];
            let mut reps = 1;

            // Count consecutive repetitions of this N-gram
            let mut j = i + n;
            while j + n <= words.len() && words[j..j + n] == *ngram {
                reps += 1;
                j += n;
            }

            if reps > MAX_REPETITIONS {
                // Keep only the first occurrence
                debug!(
                    "Repetition loop detected: {:?} x{reps}, keeping first",
                    ngram.join(" ")
                );
                result_words.extend_from_slice(ngram);
                i = j; // skip past all repetitions
                found_loop = true;
                break;
            }
        }

        if !found_loop {
            result_words.push(words[i]);
            i += 1;
        }
    }

    result_words.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hallucination_detection() {
        assert!(is_hallucination("[MUSIC]"));
        assert!(is_hallucination("  Thank you.  "));
        assert!(is_hallucination("[BLANK_AUDIO]"));
        assert!(is_hallucination("[some random tag]"));
        assert!(is_hallucination("(music)"));
        assert!(!is_hallucination("Hello, how are you?"));
        assert!(!is_hallucination("Kan du hjelpe meg?"));
    }

    #[test]
    fn test_repetition_loop_removal() {
        // Simple repetition: "word word word" repeated 3+ times
        let input = "hello world foo hello world foo hello world foo hello world foo bar";
        let result = remove_repetition_loops(input);
        assert_eq!(result, "hello world foo bar");

        // No repetition
        let input = "this is a normal sentence with no loops";
        let result = remove_repetition_loops(input);
        assert_eq!(result, input);
    }

    #[test]
    fn test_repetition_short_text() {
        // Text shorter than threshold should pass through unchanged
        let input = "hello world";
        let result = remove_repetition_loops(input);
        assert_eq!(result, input);
    }

    #[test]
    fn test_empty_hallucination() {
        assert!(!is_hallucination(""));
    }
}
