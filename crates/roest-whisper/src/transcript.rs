//! How segments become text, and how a text is measured against the audio it is said to be in. For
//! programs that filter segments before they join them, by the same rules as the engine.

use crate::{MAX_LETTERS_PER_SECOND, SAMPLE_RATE};

/// The text of segments in a row, without space at either end. Nothing is added or removed between
/// them: the model writes the space in front of a word itself, also at the start of a window, and a
/// segment without one goes on from the text before it.
pub fn join(segments: impl IntoIterator<Item = impl AsRef<str>>) -> String {
    let mut all = String::new();
    for segment in segments {
        all.push_str(segment.as_ref());
    }
    all.trim().to_owned()
}

/// The letters and digits in a text, which is how its length is measured against that of audio.
pub fn letters(text: &str) -> usize {
    text.chars().filter(|c| c.is_alphanumeric()).count()
}

/// Whether a text is short enough to have been said in this many samples of audio. Repetition loops
/// often are not. A text without letters always fits.
pub fn fits_speech_rate(text: &str, samples: usize) -> bool {
    letters(text) as u128 * SAMPLE_RATE as u128 <= MAX_LETTERS_PER_SECOND as u128 * samples as u128
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_keep_the_spacing_of_the_model() {
        assert_eq!(
            join([" På arbeids", "plassen", ".  Ja. "]),
            "På arbeidsplassen.  Ja."
        );
    }

    #[test]
    fn speech_rate_products_can_exceed_the_sample_count_type() {
        assert!(fits_speech_rate("", usize::MAX));
        assert!(fits_speech_rate("a", 214_748_365));
        assert!(!fits_speech_rate(&"a".repeat(268_436), SAMPLE_RATE));
    }

    #[test]
    fn text_that_cannot_be_said_in_the_time_does_not_fit() {
        assert_eq!(letters(" På 2 språk!"), 8);
        let looped = "Ble godtatt.ble godtatt.ble godtatt.ble godtatt.";
        assert!(!fits_speech_rate(looped, SAMPLE_RATE));
        assert!(fits_speech_rate("Ble godtatt.", SAMPLE_RATE));
        // Really said twice in 3 s.
        assert!(fits_speech_rate(
            "Hei, Jarvis. Hei, Jarvis.",
            3 * SAMPLE_RATE
        ));
        let most = "a".repeat(MAX_LETTERS_PER_SECOND);
        assert!(fits_speech_rate(&most, SAMPLE_RATE));
        assert!(!fits_speech_rate(&most, SAMPLE_RATE - 1));
        assert!(fits_speech_rate("", 0));
    }
}
