use anyhow::{Context, Result, bail};
use ort::session::Session;
use ort::value::Tensor;
use std::io::Write;
use std::process::{Command, Stdio};
use tracing::{debug, info};

use crate::config::TtsConfig;

/// Text-to-speech engine using native ONNX inference via `ort`.
///
/// Phonemization is handled by the bundled `piper_phonemize` binary (~20ms
/// subprocess overhead). The VITS ONNX model stays loaded in memory for
/// zero-cost inference after the first call.
///
/// This replaces the previous approach of shelling out to the full `piper`
/// binary (~200ms overhead per call including model loading).
pub struct Tts {
    session: Session,
    phonemize_bin: String,
    espeak_data_path: String,
    language: String,
    sample_rate: u32,
    noise_scale: f32,
    length_scale: f32,
    noise_w: f32,
}

impl Tts {
    pub fn new(config: &TtsConfig) -> Result<Self> {
        let bin_dir = std::path::Path::new("./bin");
        let phonemize_bin = bin_dir.join("piper_phonemize");
        let espeak_data_path = bin_dir.join("espeak-ng-data");
        let model_path = std::path::Path::new(&config.model_path);

        if !phonemize_bin.exists() {
            bail!(
                "piper_phonemize binary not found at {}",
                phonemize_bin.display()
            );
        }
        if !model_path.exists() {
            bail!("TTS model not found at {}", model_path.display());
        }

        // Read model config JSON for sample rate, language, and inference params
        let config_path = format!("{}.json", config.model_path);
        let model_config: serde_json::Value = if std::path::Path::new(&config_path).exists() {
            serde_json::from_str(
                &std::fs::read_to_string(&config_path)
                    .context("Failed to read TTS model config")?,
            )
            .context("Failed to parse TTS model config")?
        } else {
            bail!("TTS model config not found at {config_path}");
        };

        #[allow(clippy::cast_possible_truncation)]
        let sample_rate = model_config["audio"]["sample_rate"]
            .as_u64()
            .unwrap_or(22050) as u32;
        let language = model_config["espeak"]["voice"]
            .as_str()
            .unwrap_or("nb")
            .to_string();
        #[allow(clippy::cast_possible_truncation)]
        let (noise_scale, length_scale, noise_w) = (
            model_config["inference"]["noise_scale"]
                .as_f64()
                .unwrap_or(0.667) as f32,
            model_config["inference"]["length_scale"]
                .as_f64()
                .unwrap_or(1.0) as f32,
            model_config["inference"]["noise_w"]
                .as_f64()
                .unwrap_or(0.8) as f32,
        );

        // Load ONNX model
        info!("Loading TTS ONNX model from {}", model_path.display());
        let mut builder = Session::builder()
            .map_err(|e| anyhow::anyhow!("Failed to create TTS session builder: {e}"))?;
        builder = builder
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("Failed to set TTS intra threads: {e}"))?;
        let session = builder
            .commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("Failed to load TTS ONNX model: {e}"))?;

        info!(
            sample_rate,
            language,
            noise_scale,
            length_scale,
            noise_w,
            model = %model_path.display(),
            "TTS engine initialized (native ONNX)"
        );

        Ok(Self {
            session,
            phonemize_bin: phonemize_bin.to_string_lossy().into_owned(),
            espeak_data_path: espeak_data_path.to_string_lossy().into_owned(),
            language,
            sample_rate,
            noise_scale,
            length_scale,
            noise_w,
        })
    }

    /// Output sample rate of TTS audio.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Synthesize text to raw i16 PCM samples at the model's sample rate.
    pub fn synthesize(&mut self, text: &str) -> Result<Vec<i16>> {
        let cleaned = clean_for_tts(text);
        if cleaned.is_empty() {
            return Ok(Vec::new());
        }

        debug!(text = %cleaned, "Synthesizing TTS");

        // Step 1: Phonemize via piper_phonemize binary
        let phoneme_ids = self.phonemize(&cleaned)?;
        if phoneme_ids.is_empty() {
            return Ok(Vec::new());
        }

        // Step 2: Run ONNX inference
        let audio = self.infer(&phoneme_ids)?;

        // Step 3: Convert f32 [-1, 1] to i16
        let samples: Vec<i16> = audio
            .iter()
            .map(|&s| {
                let clamped = s.clamp(-1.0, 1.0);
                #[allow(clippy::cast_possible_truncation)]
                { (clamped * i16::MAX as f32) as i16 }
            })
            .collect();

        debug!(
            samples = samples.len(),
            duration_s = samples.len() as f32 / self.sample_rate as f32,
            "TTS synthesis complete"
        );

        Ok(samples)
    }

    /// Convert text to phoneme IDs using the bundled piper_phonemize binary.
    ///
    /// Returns a Vec<i64> of phoneme IDs including BOS/EOS tokens and
    /// inter-phoneme padding, ready for direct ONNX model input.
    fn phonemize(&self, text: &str) -> Result<Vec<i64>> {
        let bin_dir = std::path::Path::new(&self.phonemize_bin)
            .parent()
            .unwrap_or(std::path::Path::new("."));

        let mut child = Command::new(&self.phonemize_bin)
            .arg("-l")
            .arg(&self.language)
            .arg("--espeak_data")
            .arg(&self.espeak_data_path)
            .env("LD_LIBRARY_PATH", bin_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("Failed to spawn piper_phonemize")?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(text.as_bytes())
                .context("Failed to write to piper_phonemize stdin")?;
        }

        let output = child
            .wait_with_output()
            .context("Failed to wait for piper_phonemize")?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!("piper_phonemize failed: {stderr}");
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        let json: serde_json::Value =
            serde_json::from_str(stdout.trim()).context("Failed to parse phonemize output")?;

        let ids: Vec<i64> = json["phoneme_ids"]
            .as_array()
            .context("phoneme_ids not found in phonemize output")?
            .iter()
            .filter_map(serde_json::Value::as_i64)
            .collect();

        debug!(
            phoneme_count = ids.len(),
            "Phonemization complete"
        );

        Ok(ids)
    }

    /// Run VITS ONNX model inference on phoneme IDs.
    ///
    /// Input tensors:
    /// - `input`: i64 [1, N] — phoneme IDs
    /// - `input_lengths`: i64 [1] — number of phoneme IDs
    /// - `scales`: f32 [3] — [noise_scale, length_scale, noise_w]
    ///
    /// Output tensor:
    /// - `output`: f32 [1, T, 1, D] — raw audio samples (flattened)
    fn infer(&mut self, phoneme_ids: &[i64]) -> Result<Vec<f32>> {
        let n = phoneme_ids.len();

        // Input: phoneme IDs [1, N]
        let input_tensor = Tensor::from_array((
            [1usize, n],
            phoneme_ids.to_vec().into_boxed_slice(),
        ))
        .map_err(|e| anyhow::anyhow!("Failed to create TTS input tensor: {e}"))?;

        // Input lengths: [1]
        #[allow(clippy::cast_possible_wrap)]
        let lengths_tensor = Tensor::from_array((
            [1usize],
            vec![n as i64].into_boxed_slice(),
        ))
        .map_err(|e| anyhow::anyhow!("Failed to create TTS lengths tensor: {e}"))?;

        // Scales: [3] — noise_scale, length_scale, noise_w
        let scales_tensor = Tensor::from_array((
            [3usize],
            vec![self.noise_scale, self.length_scale, self.noise_w].into_boxed_slice(),
        ))
        .map_err(|e| anyhow::anyhow!("Failed to create TTS scales tensor: {e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![input_tensor, lengths_tensor, scales_tensor])
            .map_err(|e| anyhow::anyhow!("TTS ONNX inference failed: {e}"))?;

        // Output: f32 [1, T, 1, D] — flatten to 1D audio
        let output_view = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract TTS audio output: {e}"))?;

        let audio: Vec<f32> = output_view.iter().copied().collect();

        Ok(audio)
    }
}

/// Accumulates streaming text and yields complete sentences for TTS.
///
/// Splits at sentence boundaries (`. `, `! `, `? `) to enable
/// speaking while Claude is still generating.
pub struct SentenceBatcher {
    buffer: String,
}

impl SentenceBatcher {
    pub fn new() -> Self {
        Self {
            buffer: String::new(),
        }
    }

    /// Add text to the buffer and return any complete sentences.
    pub fn add(&mut self, text: &str) -> Vec<String> {
        self.buffer.push_str(text);
        let mut sentences = Vec::new();
        let mut search_from = 0;

        while let Some(pos) = find_sentence_end(&self.buffer[search_from..]) {
            let abs_pos = search_from + pos;
            let sentence = self.buffer[search_from..abs_pos].trim().to_string();
            if !sentence.is_empty() {
                sentences.push(sentence);
            }
            search_from = abs_pos;
        }

        if search_from > 0 {
            self.buffer.drain(..search_from);
        }

        sentences
    }

    /// Flush any remaining text as a final sentence.
    pub fn flush(&mut self) -> Option<String> {
        let text = std::mem::take(&mut self.buffer);
        let trimmed = text.trim().to_string();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    }
}

/// Find the end of the first complete sentence in text.
/// Returns the byte position after the sentence-ending punctuation (`.`, `!`, `?`).
/// Requires at least 10 characters (not bytes) before the boundary to avoid
/// splitting on abbreviations like "e.g." or "Mr.".
fn find_sentence_end(text: &str) -> Option<usize> {
    let mut prev_byte_idx = 0;
    let mut prev_char = '\0';

    for (char_count, (byte_idx, ch)) in text.char_indices().enumerate() {
        if char_count > 0 && (prev_char == '.' || prev_char == '!' || prev_char == '?')
            && (ch == ' ' || ch == '\n')
            && char_count >= 11 // at least 10 chars before the punctuation
        {
            return Some(prev_byte_idx + prev_char.len_utf8());
        }
        prev_byte_idx = byte_idx;
        prev_char = ch;
    }
    None
}

/// Clean text for TTS consumption.
///
/// Strips markdown formatting, code blocks, excessive punctuation,
/// and other artifacts that don't translate well to speech.
fn clean_for_tts(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut in_code_block = false;
    let mut prev_was_punct = false;

    for line in text.lines() {
        let trimmed = line.trim();

        // Skip code blocks entirely
        if trimmed.starts_with("```") {
            in_code_block = !in_code_block;
            continue;
        }
        if in_code_block {
            continue;
        }

        // Skip inline code that takes up the whole line
        if trimmed.starts_with('`') && trimmed.ends_with('`') && trimmed.len() > 2 {
            continue;
        }

        let mut cleaned = trimmed.to_string();

        // Strip markdown headers
        cleaned = cleaned.trim_start_matches('#').trim_start().to_string();

        // Strip bold/italic markers
        cleaned = cleaned.replace("**", "").replace("__", "");
        cleaned = cleaned.replace('*', "").replace('_', " ");

        // Strip markdown links: [text](url) → text
        while let Some(start) = cleaned.find('[') {
            if let Some(mid) = cleaned[start..].find("](")
                && let Some(end) = cleaned[start + mid..].find(')')
            {
                let link_text = &cleaned[start + 1..start + mid].to_string();
                let full_end = start + mid + end + 1;
                cleaned =
                    format!("{}{}{}", &cleaned[..start], link_text, &cleaned[full_end..]);
                continue;
            }
            break;
        }

        // Strip inline code backticks
        cleaned = cleaned.replace('`', "");

        // Strip bullet points
        if cleaned.starts_with("- ") || cleaned.starts_with("• ") {
            cleaned = cleaned[2..].to_string();
        }
        // Numbered list: "1. " etc
        if let Some(rest) = cleaned.find(". ").and_then(|i| {
            if i <= 3 && cleaned[..i].chars().all(|c| c.is_ascii_digit()) {
                Some(&cleaned[i + 2..])
            } else {
                None
            }
        }) {
            cleaned = rest.to_string();
        }

        // Collapse repeated punctuation
        let mut collapsed = String::with_capacity(cleaned.len());
        for ch in cleaned.chars() {
            if ch == '!' || ch == '?' || ch == '.' {
                if !prev_was_punct {
                    collapsed.push(ch);
                }
                prev_was_punct = true;
            } else {
                prev_was_punct = false;
                collapsed.push(ch);
            }
        }

        let trimmed = collapsed.trim();
        if !trimmed.is_empty() {
            if !result.is_empty() {
                result.push(' ');
            }
            result.push_str(trimmed);
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clean_strips_markdown() {
        assert_eq!(clean_for_tts("## Hello World"), "Hello World");
        assert_eq!(clean_for_tts("**bold** text"), "bold text");
        // Lone inline code on its own line is skipped (not useful as speech)
        assert_eq!(clean_for_tts("`code`"), "");
        // Inline code within a sentence is stripped of backticks
        assert_eq!(clean_for_tts("run `cargo build` now"), "run cargo build now");
    }

    #[test]
    fn test_clean_strips_code_blocks() {
        let input = "Before\n```rust\nlet x = 1;\n```\nAfter";
        assert_eq!(clean_for_tts(input), "Before After");
    }

    #[test]
    fn test_clean_strips_links() {
        assert_eq!(
            clean_for_tts("Check [this link](https://example.com) out"),
            "Check this link out"
        );
    }

    #[test]
    fn test_clean_collapses_punctuation() {
        assert_eq!(clean_for_tts("Wow!!!"), "Wow!");
        assert_eq!(clean_for_tts("Really???"), "Really?");
    }

    #[test]
    fn test_clean_strips_bullets() {
        let input = "- First item\n- Second item";
        assert_eq!(clean_for_tts(input), "First item Second item");
    }

    #[test]
    fn test_clean_empty() {
        assert_eq!(clean_for_tts(""), "");
        assert_eq!(clean_for_tts("```\ncode only\n```"), "");
    }

    #[test]
    fn test_sentence_batcher_basic() {
        let mut batcher = SentenceBatcher::new();
        let sentences =
            batcher.add("Hello world, this is great. How are you doing today? I am fine. ");
        assert_eq!(sentences.len(), 3);
        assert_eq!(sentences[0], "Hello world, this is great.");
        assert_eq!(sentences[1], "How are you doing today?");
        assert_eq!(sentences[2], "I am fine.");
        // Nothing left in buffer (just trailing whitespace)
        assert_eq!(batcher.flush(), None);
    }

    #[test]
    fn test_sentence_batcher_streaming() {
        let mut batcher = SentenceBatcher::new();
        assert!(batcher.add("This is a ").is_empty());
        assert!(batcher.add("longer sentence").is_empty());
        let sentences = batcher.add(" that ends here. And ");
        assert_eq!(sentences, vec!["This is a longer sentence that ends here."]);
        let rest = batcher.flush();
        assert_eq!(rest, Some("And".to_string()));
    }

    #[test]
    fn test_sentence_batcher_flush_empty() {
        let mut batcher = SentenceBatcher::new();
        assert_eq!(batcher.flush(), None);
        batcher.add("  ");
        assert_eq!(batcher.flush(), None);
    }

    #[test]
    fn test_sentence_batcher_multiple_sentences() {
        let mut batcher = SentenceBatcher::new();
        let sentences = batcher.add(
            "First sentence here. Second sentence here. Third sentence here. Short. ",
        );
        // All three longer sentences should be detected; "Short." stays in buffer
        assert_eq!(sentences.len(), 3);
        assert_eq!(sentences[0], "First sentence here.");
        assert_eq!(sentences[1], "Second sentence here.");
        assert_eq!(sentences[2], "Third sentence here.");
        assert_eq!(batcher.flush(), Some("Short.".to_string()));
    }
}
