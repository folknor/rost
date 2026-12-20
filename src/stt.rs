use anyhow::{Context, Result};
use tracing::{debug, info, warn};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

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

/// Samples covered by one encoder position: two 10 ms mel frames at 16 kHz.
const SAMPLES_PER_POSITION: usize = 320;

/// Encoder positions in whisper's full 30 s window, the most it accepts.
const MAX_AUDIO_CTX: usize = 1500;

/// Encoder positions of silence (up to 2 s) given to whisper after the audio.
///
/// With none, nb-whisper-small q5_0 at beam 5 often typed a phrase twice or
/// looped. This was chosen by comparing margins on one speaker's recording and
/// a few Norwegian FLEURS clips: complete phrases of about 1 to 6 s, with and
/// without 2 s of room noise after them, and longer clips. Repeated phrases
/// became rarer up to this margin and no rarer beyond it, but every margin
/// tried had at least one: a 1 s phrase looped here and at each larger margin,
/// though not at 50 or 75. Text that differs from the full 30 s context is not
/// necessarily worse, since the full context sometimes skipped speech.
const AUDIO_CTX_MARGIN: usize = 100;

/// The most samples (28 s) that still leave room for `AUDIO_CTX_MARGIN`.
///
/// Longer audio is accepted, but whisper.cpp then splits it into windows where
/// its own timestamps say, and that can lose speech: from 8 FLEURS clips in a
/// row (96 s, with a second or more of silence between some) it dropped a
/// sentence that it got right from the clip alone. With the silences trimmed
/// to 0.7 s it kept everything.
pub const LONGEST_CLIP: usize = (MAX_AUDIO_CTX - AUDIO_CTX_MARGIN) * SAMPLES_PER_POSITION;

/// Minimum N-gram size for repetition detection.
const NGRAM_SIZE: usize = 3;

/// Maximum consecutive repetitions before truncating.
const MAX_REPETITIONS: usize = 2;

/// Letters and digits per second of audio that nobody says. The fastest clips
/// behind `AUDIO_CTX_MARGIN` had about 16.
const MAX_LETTERS_PER_SECOND: usize = 20;

/// Speech-to-text transcriber backed by whisper-rs (whisper.cpp).
pub struct Transcriber {
    ctx: WhisperContext,
    config: SttConfig,
}

impl Transcriber {
    /// Load a GGML whisper model and try it on a second of silence.
    ///
    /// That runs the same code with the same settings as a short dictation. If
    /// it fails, røst does not start, and what is only set up once is ready
    /// for the first dictation.
    pub fn new(config: &SttConfig) -> Result<Self> {
        // Suppress whisper.cpp / GGML log noise before loading the model
        whisper_rs::install_logging_hooks();

        let model_path = &config.model_path;
        info!("Loading whisper model from {model_path}");
        let ctx = WhisperContext::new_with_params(model_path, WhisperContextParameters::default())
            .context("Failed to load whisper model")?;
        let transcriber = Self {
            ctx,
            config: config.clone(),
        };

        info!("Warming up whisper model with 1s of silence");
        let silence = vec![0.0f32; 16_000];
        transcriber
            .decode(&silence, audio_ctx_for(silence.len()))
            .context("The whisper model does not work")?;
        info!("Whisper model ready");
        Ok(transcriber)
    }

    /// Transcribe 16kHz mono f32 audio samples to text.
    ///
    /// Shortens the encoder context to fit the audio, filters hallucinations and
    /// removes repetition loops.
    ///
    /// In a short clip whisper can repeat what was said until there is more
    /// text than fits in the time. Such a clip is decoded once more with the
    /// full context. Fewer repeats are left alone: they cannot be told from
    /// something said several times, as "Hei, Jarvis. Hei, Jarvis." often is.
    pub fn transcribe(&self, audio: &[f32]) -> Result<String> {
        if audio.is_empty() {
            return Ok(String::new());
        }

        let audio_ctx = audio_ctx_for(audio.len());
        let mut text = self.decode(audio, audio_ctx)?;
        if audio_ctx < MAX_AUDIO_CTX && is_impossibly_long(&text, audio.len()) {
            warn!("More text than fits in the audio, transcribing it again");
            match self.decode(audio, MAX_AUDIO_CTX) {
                Ok(second) => text = better_of(text, second, audio.len()),
                Err(e) => warn!("The second transcription failed: {e:#}"),
            }
        }

        let text = remove_repetition_loops(&text);
        debug!("Transcribed: {text:?}");
        Ok(text)
    }

    /// Run whisper once and return the text of the segments that pass the filters.
    fn decode(&self, audio: &[f32], audio_ctx: usize) -> Result<String> {
        let mut state = self
            .ctx
            .create_state()
            .context("Failed to create whisper state")?;
        state
            .full(self.build_params(audio_ctx), audio)
            .context("Whisper inference failed")?;
        Ok(extract_and_filter(&state))
    }

    /// Build whisper inference parameters with all optimizations applied.
    fn build_params(&self, audio_ctx: usize) -> FullParams<'_, '_> {
        let config = &self.config;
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

        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        params.set_audio_ctx(audio_ctx as i32);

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
}

/// Extract text from whisper segments, applying hallucination and quality filters.
fn extract_and_filter(state: &whisper_rs::WhisperState) -> String {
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

    segments.join(" ")
}

/// Whether a text has more letters and digits than can be said in a clip.
fn is_impossibly_long(text: &str, n_samples: usize) -> bool {
    letters(text) * 16_000 > MAX_LETTERS_PER_SECOND * n_samples
}

fn letters(text: &str) -> usize {
    text.chars().filter(|c| c.is_alphanumeric()).count()
}

/// Choose between an impossibly long text and a second attempt. If that is also
/// impossible, both are probably loops, and the shorter has less of it.
fn better_of(first: String, second: String, n_samples: usize) -> String {
    let better = !second.is_empty()
        && (!is_impossibly_long(&second, n_samples) || letters(&second) < letters(&first));
    if better { second } else { first }
}

/// Encoder context for a clip: enough to cover it, plus `AUDIO_CTX_MARGIN`.
fn audio_ctx_for(n_samples: usize) -> usize {
    (n_samples.div_ceil(SAMPLES_PER_POSITION) + AUDIO_CTX_MARGIN).min(MAX_AUDIO_CTX)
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
/// Works with word-level N-grams of size `NGRAM_SIZE` and up. Shorter phrases and
/// fewer repeats are often really said, so they are left alone.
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
    fn test_audio_ctx_counts_20ms_positions() {
        assert_eq!(audio_ctx_for(5 * 16_000), 250 + AUDIO_CTX_MARGIN);
        // A partly filled position still needs covering
        assert_eq!(audio_ctx_for(5 * 16_000 + 1), 251 + AUDIO_CTX_MARGIN);
        // whisper.cpp rejects more than the model's full context
        assert_eq!(audio_ctx_for(30 * 16_000), MAX_AUDIO_CTX);
        assert_eq!(audio_ctx_for(60 * 16_000), MAX_AUDIO_CTX);
    }

    #[test]
    fn text_that_does_not_fit_in_the_audio_is_impossible() {
        let looped = "Ble godtatt.ble godtatt.ble godtatt.ble godtatt.";
        assert!(is_impossibly_long(looped, 16_000));
        assert!(!is_impossibly_long("Ble godtatt.", 16_000));
        // Really said twice in 3s.
        assert!(!is_impossibly_long("Hei, Jarvis. Hei, Jarvis.", 3 * 16_000));
        assert!(!is_impossibly_long("", 0));
    }

    #[test]
    fn a_second_attempt_must_be_an_improvement() {
        let long = |n: usize| "a".repeat(n);
        let choose = |first: usize, second: usize| better_of(long(first), long(second), 16_000);
        assert_eq!(choose(70, 10).len(), 10);
        assert_eq!(choose(70, 50).len(), 50);
        assert_eq!(choose(50, 70).len(), 50);
        assert_eq!(choose(70, 0).len(), 70);
    }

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
