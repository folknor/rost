use anyhow::{Context, Result, bail};
use std::io::Write;
use std::process::{Command, Stdio};
use tracing::{debug, info, warn};

use crate::config::TtsConfig;

/// Text-to-speech engine backed by Piper CLI.
///
/// Piper outputs raw 16-bit signed PCM at the model's sample rate (typically 22050 Hz).
/// We return the raw samples along with the sample rate for playback.
pub struct Tts {
    piper_path: String,
    model_path: String,
    espeak_data_path: String,
    speaker_id: u32,
    sample_rate: u32,
}

impl Tts {
    pub fn new(config: &TtsConfig) -> Result<Self> {
        // Resolve paths relative to the binary
        let bin_dir = std::path::Path::new("./bin");
        let piper_path = bin_dir.join("piper");
        let espeak_data_path = bin_dir.join("espeak-ng-data");
        let model_path = std::path::Path::new(&config.model_path);

        if !piper_path.exists() {
            bail!("Piper binary not found at {}", piper_path.display());
        }
        if !model_path.exists() {
            bail!("TTS model not found at {}", model_path.display());
        }

        // Read sample rate from model config JSON
        let config_path = format!("{}.json", config.model_path);
        let sample_rate = if std::path::Path::new(&config_path).exists() {
            let json: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(&config_path)
                    .context("Failed to read TTS model config")?,
            )
            .context("Failed to parse TTS model config")?;
            json["audio"]["sample_rate"].as_u64().unwrap_or(22050) as u32
        } else {
            22050
        };

        info!(
            sample_rate,
            model = %model_path.display(),
            "TTS engine initialized (Piper CLI)"
        );

        Ok(Self {
            piper_path: piper_path.to_string_lossy().into_owned(),
            model_path: config.model_path.clone(),
            espeak_data_path: espeak_data_path.to_string_lossy().into_owned(),
            speaker_id: config.speaker_id,
            sample_rate,
        })
    }

    /// Output sample rate of TTS audio.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Synthesize text to raw i16 PCM samples at the model's sample rate.
    pub fn synthesize(&self, text: &str) -> Result<Vec<i16>> {
        let cleaned = clean_for_tts(text);
        if cleaned.is_empty() {
            return Ok(Vec::new());
        }

        debug!(text = %cleaned, "Synthesizing TTS");

        // Piper needs LD_LIBRARY_PATH set to find its bundled libs
        let bin_dir = std::path::Path::new(&self.piper_path)
            .parent()
            .unwrap_or(std::path::Path::new("."));

        let mut child = Command::new(&self.piper_path)
            .arg("--model")
            .arg(&self.model_path)
            .arg("--speaker")
            .arg(self.speaker_id.to_string())
            .arg("--output_raw")
            .arg("--espeak_data")
            .arg(&self.espeak_data_path)
            .arg("--quiet")
            .env("LD_LIBRARY_PATH", bin_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("Failed to spawn piper process")?;

        // Write text to stdin
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(cleaned.as_bytes())
                .context("Failed to write to piper stdin")?;
            // stdin is dropped here, closing the pipe
        }

        let output = child
            .wait_with_output()
            .context("Failed to wait for piper process")?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!("Piper TTS failed: {stderr}");
        }

        // Output is raw 16-bit signed LE PCM
        let samples: Vec<i16> = output
            .stdout
            .chunks_exact(2)
            .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
            .collect();

        debug!(
            samples = samples.len(),
            duration_s = samples.len() as f32 / self.sample_rate as f32,
            "TTS synthesis complete"
        );

        Ok(samples)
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

        while let Some(pos) = find_sentence_end(&self.buffer) {
            let sentence = self.buffer[..pos].trim().to_string();
            self.buffer = self.buffer[pos..].to_string();
            if !sentence.is_empty() {
                sentences.push(sentence);
            }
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
/// Returns position after the sentence-ending punctuation (`.`, `!`, `?`).
/// Requires at least 10 characters before the boundary to avoid splitting
/// on abbreviations like "e.g." or "Mr.".
fn find_sentence_end(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    for i in 0..bytes.len().saturating_sub(1) {
        let c = bytes[i];
        let next = bytes[i + 1];
        if (c == b'.' || c == b'!' || c == b'?')
            && (next == b' ' || next == b'\n')
            && i >= 10
        {
            return Some(i + 1);
        }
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
            if let Some(mid) = cleaned[start..].find("](") {
                if let Some(end) = cleaned[start + mid..].find(')') {
                    let link_text = &cleaned[start + 1..start + mid].to_string();
                    let full_end = start + mid + end + 1;
                    cleaned = format!("{}{}{}", &cleaned[..start], link_text, &cleaned[full_end..]);
                    continue;
                }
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
        if let Some(rest) = cleaned
            .find(". ")
            .and_then(|i| {
                if i <= 3 && cleaned[..i].chars().all(|c| c.is_ascii_digit()) {
                    Some(&cleaned[i + 2..])
                } else {
                    None
                }
            })
        {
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
