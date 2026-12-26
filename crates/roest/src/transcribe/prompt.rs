//! Dictation input, before the model adds its leading space and counts tokens.

use roest_whisper::Prompt;

/// Bound work on a single long word even before a model is loaded. This
/// application budget is independent of the model's token budget.
pub const MAX_PROMPT_BYTES: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptError {
    /// One-based, so a diagnostic can identify the entry without quoting it.
    Entry(usize),
    TooLong,
}

impl std::fmt::Display for PromptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Entry(index) => write!(
                f,
                "vocabulary entry {index} must contain text and have no leading or trailing comma"
            ),
            Self::TooLong => write!(f, "prompt exceeds {MAX_PROMPT_BYTES} UTF-8 bytes"),
        }
    }
}

impl std::error::Error for PromptError {}

/// Free text for prompt comparisons. Preserve punctuation exactly.
pub fn raw_prompt(text: &str) -> Result<Option<Prompt>, PromptError> {
    let text = text.trim();
    if text.len() > MAX_PROMPT_BYTES {
        return Err(PromptError::TooLong);
    }
    Ok(Prompt::new(text))
}

/// Join trimmed words with comma and space. Finish the list once, preserving
/// abbreviations and punctuation within it. An empty list means no prompt.
pub fn vocabulary(words: &[impl AsRef<str>]) -> Result<Option<Prompt>, PromptError> {
    let mut text = String::new();
    for (index, word) in words.iter().enumerate() {
        let word = word.as_ref().trim();
        if word.is_empty() || word.starts_with(',') || word.ends_with(',') {
            return Err(PromptError::Entry(index + 1));
        }
        let separator = if index == 0 { "" } else { ", " };
        if text.len() + separator.len() + word.len() > MAX_PROMPT_BYTES {
            return Err(PromptError::TooLong);
        }
        text.push_str(separator);
        text.push_str(word);
    }
    if !text.is_empty() && !text.ends_with(['.', '!', '?']) {
        text.push('.');
    }
    raw_prompt(&text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_and_raw_text_give_the_engine_the_same_input() {
        assert_eq!(vocabulary(&[] as &[&str]), Ok(None));
        for ending in ["", ".", "!", "?"] {
            let last = format!(" Bergen{ending} ");
            let suffix = if ending.is_empty() { "." } else { ending };
            assert_eq!(
                vocabulary(&[" Dr. ", &last]),
                raw_prompt(&format!("Dr., Bergen{suffix}"))
            );
        }
        for bad in [" ", " ,Oslo", "Oslo, "] {
            assert_eq!(vocabulary(&["A", bad]), Err(PromptError::Entry(2)));
        }
    }

    #[test]
    fn separators_and_punctuation_count_toward_the_byte_budget() {
        let full = "ø".repeat(MAX_PROMPT_BYTES / 2);
        assert!(raw_prompt(&full).is_ok());
        assert_eq!(vocabulary(&[&full]), Err(PromptError::TooLong));
        let tail = &full[4..];
        assert!(vocabulary(&["A", tail]).is_ok());
        assert_eq!(vocabulary(&["AB", tail]), Err(PromptError::TooLong));
    }
}
