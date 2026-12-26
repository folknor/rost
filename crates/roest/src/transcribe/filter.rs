//! The text røst types: Whisper's text without known hallucinations and
//! repetition loops, decoded again with the full context when there is more
//! text than fits in the audio. [`preview_text`] applies the same filters to
//! a preview, so a hallucination does not show while someone speaks either.

use std::sync::Arc;

use roest_whisper::transcript::{fits_speech_rate, join, letters};
use roest_whisper::{
    Cancel, Engine, Error, PreparedOptions, Result, Segment, TranscribeOptions, Transcript,
    TranscriptionReport, WindowReport, Work,
};

use super::policy;

const BRACKETED_SEGMENT_LIMIT_BYTES: usize = 30;

/// Known Whisper hallucination phrases that appear in silent or noisy audio.
/// Where this selection was collected is not recorded.
const HALLUCINATION_PHRASES: &[&str] = &[
    "thank you.",
    "thank you!",
    "thank you for watching.",
    "thank you for watching!",
    "thanks for watching.",
    "thanks for watching!",
    "subscribe",
    "like and subscribe",
    "please subscribe",
    "takk for at du så på.",
    "takk for at du så på!",
    "teksting av nicolai winther",
    "undertekster av ai-media",
    "...",
    "you",
];

/// Minimum N-gram size for repetition detection.
const NGRAM_SIZE: usize = 3;

/// Maximum word-group size considered by the final text filter.
const MAX_NGRAM_SIZE: usize = 10;

/// Maximum consecutive repetitions before truncating.
const MAX_REPETITIONS: usize = 2;

/// What the cleaner did, in the order it did it.
#[derive(Debug)]
pub enum Note<'a> {
    /// A window of one decode.
    Window(&'a WindowReport),
    /// A segment of this many bytes was a known hallucination and left out.
    Hallucination { bytes: usize },
    /// More text than fits in the audio. It is transcribed again with the full context.
    TooLong,
    /// The second transcription failed. The first text is kept.
    RetryFailed(&'a Error),
    /// A group of `words` words said `repetitions` times in a row was kept once.
    Loop { words: usize, repetitions: usize },
}

/// The text of a clip, and what it took.
#[derive(Clone, Default)]
pub struct Cleaned {
    pub text: String,
    pub work: Work,
    /// The text seemed too long for the audio, and the second transcription of
    /// it failed with this. `text` is then from the first.
    pub retry_failure: Option<Arc<Error>>,
}

/// Transcribes a clip and cleans its text.
///
/// Segments that are only a phrase Whisper is known to make up from silence,
/// such as "Thank you.", or a short label in brackets are left out, also when
/// someone really said them. A group of words repeated over and over is kept
/// once. More text than fits in the audio is decoded again with the full context.
pub struct Cleaner {
    // Prepared together, so that both use the same search and prompt.
    first: PreparedOptions,
    full_context: PreparedOptions,
}

impl Cleaner {
    /// Use the same engine here and when transcribing.
    pub fn new(engine: &Engine, options: TranscribeOptions) -> Result<Self> {
        let full_context = engine.prepare_options(policy::full_context_retry(&options))?;
        let first = engine.prepare_options(options)?;
        Ok(Self {
            first,
            full_context,
        })
    }

    /// Options for the first decode, for example to warm up the engine.
    pub fn options(&self) -> &PreparedOptions {
        &self.first
    }

    /// Decode a piece from the start of a growing clip. A cut can
    /// leave samples beyond the end of the piece in the clip.
    #[cfg(feature = "live")]
    pub(crate) fn transcribe_growing(
        &self,
        engine: &Engine,
        clip: &roest_whisper::GrowingClip,
        len: usize,
        cancel: Cancel<'_>,
        observe: &mut dyn FnMut(Note<'_>),
    ) -> Result<Cleaned> {
        // A recording can end before even one window can start. Pad only
        // the decoder input, never the range or the speech-rate allowance.
        // Samples beyond len in the growing clip may belong to a removed word.
        if len < policy::SHORTEST_CLIP {
            let mut padded = [0.0; policy::SHORTEST_CLIP];
            padded[..len].copy_from_slice(&clip.samples()[..len]);
            return self.clean(
                |options| engine.transcribe(&padded, options, cancel),
                len,
                observe,
            );
        }
        self.clean(
            |options| engine.transcribe_range(clip, 0..len, options, cancel),
            len,
            observe,
        )
    }

    /// The clean text of 16 kHz mono audio.
    pub fn transcribe(
        &self,
        engine: &Engine,
        audio: &[f32],
        cancel: Cancel<'_>,
        observe: &mut dyn FnMut(Note<'_>),
    ) -> Result<Cleaned> {
        self.clean(
            |options| engine.transcribe(audio, options, cancel),
            audio.len(),
            observe,
        )
    }

    /// In a short clip whisper can repeat what was said until there is more
    /// text than fits in the time. Such a clip is decoded once more with the
    /// full context. Fewer repeats are left alone: they cannot be told from
    /// something said several times, as "Hei, Jarvis. Hei, Jarvis." often is.
    fn clean(
        &self,
        decode: impl Fn(&PreparedOptions) -> Result<TranscriptionReport>,
        n_samples: usize,
        observe: &mut dyn FnMut(Note<'_>),
    ) -> Result<Cleaned> {
        let first = decode(&self.first)?;
        let mut work = first.work();
        let mut retry_failure = None;
        let mut text = filtered(&first, observe);
        // Judged without the hallucinations, but before any loop is removed.
        if !fits_speech_rate(&text, n_samples) {
            // Reserve the extra full decode for this symptom. Changing
            // context can break a loop, but can also lose real speech.
            observe(Note::TooLong);
            match decode(&self.full_context) {
                Ok(report) => {
                    work += report.work();
                    text = better_of(text, filtered(&report, observe));
                }
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(e) => {
                    observe(Note::RetryFailed(&e));
                    retry_failure = Some(Arc::new(e));
                }
            }
        }
        Ok(Cleaned {
            text: remove_repetition_loops(&text, observe),
            work,
            retry_failure,
        })
    }
}

/// Apply the same filters to a preview, skipping the full-context retry.
pub fn preview_text(transcript: &Transcript, observe: &mut dyn FnMut(Note<'_>)) -> String {
    remove_repetition_loops(&join_and_filter(&transcript.segments, observe), observe)
}

fn filtered(report: &TranscriptionReport, observe: &mut dyn FnMut(Note<'_>)) -> String {
    for window in &report.windows {
        observe(Note::Window(window));
    }
    join_and_filter(&report.transcript.segments, observe)
}

/// The text of the segments that are not known hallucinations. Those are left out whole and
/// nothing else changes: the rest keeps the model's spacing, as in [`Transcript::text`].
///
/// `no_speech_prob` is no help here. nb-whisper small and medium put it near
/// zero for digital silence and room noise too. With a model that does use it,
/// it is sometimes high for speech, so the engine itself drops a window only if
/// its text is unlikely as well. `avg_logprob` alone does not separate them
/// either: that of a real short phrase can be lower than that of made-up text.
fn join_and_filter(segments: &[Segment], observe: &mut dyn FnMut(Note<'_>)) -> String {
    join(segments.iter().map(|s| s.text.as_str()).filter(|text| {
        let text = text.trim();
        let hallucination = is_hallucination(text);
        if hallucination {
            observe(Note::Hallucination { bytes: text.len() });
        }
        !hallucination
    }))
}

/// Choose between a text too long for the audio and a second attempt. One that
/// fits is always shorter. If neither fits, both are probably loops, and the
/// shorter has less of it.
fn better_of(first: String, second: String) -> String {
    if !second.is_empty() && letters(&second) < letters(&first) {
        second
    } else {
        first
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
    is_short_sound_label(trimmed)
}

// Decoder suppression masks specific tokens. This checks complete rendered segments.
fn is_short_sound_label(text: &str) -> bool {
    if text.len() >= BRACKETED_SEGMENT_LIMIT_BYTES {
        return false;
    }
    let (open, close) = match text.as_bytes().first() {
        Some(b'[') => (b'[', b']'),
        Some(b'(') => (b'(', b')'),
        _ => return false,
    };
    let mut depth = 0;
    for (index, byte) in text.bytes().enumerate() {
        if byte == open {
            depth += 1;
        } else if byte == close {
            depth -= 1;
            if depth == 0 {
                return index + 1 == text.len();
            }
        }
    }
    false
}

/// Detect and remove repetition loops in transcribed text.
///
/// Keep the shortest matching group of 3 to 10 words repeated at least
/// three times once. Nine identical words count as three equal trigrams.
/// Only the duplicate spans are cut.
fn remove_repetition_loops(text: &str, observe: &mut dyn FnMut(Note<'_>)) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < NGRAM_SIZE * MAX_REPETITIONS {
        return text.to_string();
    }

    let mut result = String::new();
    let mut kept_from = 0;
    // Each word is a slice of text, so its address gives its byte offset.
    let end = |word: &str| word.as_ptr() as usize - text.as_ptr() as usize + word.len();
    let mut i = 0;

    while i < words.len() {
        // Try to find a repeating N-gram starting at position i
        let mut found_loop = false;

        // Try different N-gram sizes from NGRAM_SIZE up to half the remaining text
        let max_n = ((words.len() - i) / 2).min(MAX_NGRAM_SIZE);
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
                observe(Note::Loop {
                    words: n,
                    repetitions: reps,
                });
                result.push_str(&text[kept_from..end(words[i + n - 1])]);
                kept_from = end(words[j - 1]);
                i = j; // skip past all repetitions
                found_loop = true;
                break;
            }
        }

        if !found_loop {
            i += 1;
        }
    }

    result.push_str(&text[kept_from..]);
    result
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn loops(text: &str) -> String {
        remove_repetition_loops(text, &mut |_| {})
    }

    #[test]
    fn filtering_leaves_out_whole_segments_and_adds_no_space() {
        let segment = |text: &str| Segment {
            start: Duration::ZERO,
            end: Duration::ZERO,
            text: text.into(),
            no_speech_prob: 0.9,
            avg_logprob: -0.2,
        };
        let hallucination = " Takk for at du så på.";
        let segments = [
            " Hei.",
            hallucination,
            " På arbeids",
            "plassen",
            " [musikk]",
            ".",
        ];
        let mut filtered = Vec::new();
        let text = join_and_filter(&segments.map(segment), &mut |note| {
            if let Note::Hallucination { bytes } = note {
                filtered.push(bytes);
            }
        });
        assert_eq!(text, "Hei. På arbeidsplassen.");
        assert_eq!(filtered, [hallucination.trim().len(), "[musikk]".len()]);
        assert_eq!(join_and_filter(&[], &mut |_| {}), "");
    }

    #[test]
    fn previews_lose_hallucinations_and_loops_too() {
        let segment = |text: &str| Segment {
            start: Duration::ZERO,
            end: Duration::ZERO,
            text: text.into(),
            no_speech_prob: 0.0,
            avg_logprob: 0.0,
        };
        let transcript = Transcript {
            segments: vec![
                segment(" Takk for at du så på."),
                segment(" en to tre en to tre en to tre en to tre"),
            ],
        };
        assert_eq!(preview_text(&transcript, &mut |_| {}), "en to tre");
    }

    #[test]
    fn a_second_attempt_must_be_an_improvement() {
        let choose = |first: &str, second: &str| better_of(first.into(), second.into());
        assert_eq!(choose("aaaa", "aaa"), "aaa");
        assert_eq!(choose("aaa", "aaaa"), "aaa");
        assert_eq!(choose("aaa", "bbb"), "aaa");
        assert_eq!(choose("aaa", ""), "aaa");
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
    fn hallucination_phrases_are_distinct_and_needed() {
        for (index, phrase) in HALLUCINATION_PHRASES.iter().enumerate() {
            assert!(!is_short_sound_label(phrase));
            assert!(
                !HALLUCINATION_PHRASES[..index]
                    .iter()
                    .any(|other| other.eq_ignore_ascii_case(phrase))
            );
        }
    }

    #[test]
    fn test_repetition_loop_removal() {
        let spaced = "one two  three\nfour five six";
        assert_eq!(loops(spaced), spaced);
        // Simple repetition: "word word word" repeated 3+ times
        let input = "hello world foo hello world foo hello world foo hello world foo bar";
        let mut seen = Vec::new();
        let result = remove_repetition_loops(input, &mut |note| {
            if let Note::Loop { words, repetitions } = note {
                seen.push((words, repetitions));
            }
        });
        assert_eq!(result, "hello world foo bar");
        assert_eq!(seen, [(3, 4)]);

        // No repetition
        let input = "this is a normal sentence with no loops";
        assert_eq!(loops(input), input);
    }

    #[test]
    fn test_repetition_short_text() {
        // Text shorter than threshold should pass through unchanged
        let input = "hello world";
        assert_eq!(loops(input), input);
    }

    #[test]
    fn sound_label_must_enclose_the_whole_segment() {
        for text in [
            "[a] keep me [b]",
            "(a) keep me (b)",
            "[a][b]",
            "((a)",
            "[a]]",
        ] {
            assert!(!is_hallucination(text));
        }
        for text in ["[a [b] c]", "(a (b) c)", " [music] "] {
            assert!(is_hallucination(text));
        }
        assert!(is_hallucination(&format!("[{}]", "a".repeat(27))));
        assert!(!is_hallucination(&format!("[{}]", "a".repeat(28))));
    }

    #[test]
    fn loop_bounds_and_spacing() {
        assert_eq!(loops(&"a ".repeat(8)), "a ".repeat(8));
        assert_eq!(loops(&"a ".repeat(9)), "a a a ");
        let ten = "a b c d e f g h i j ";
        assert_eq!(loops(&ten.repeat(3)), ten);
        let eleven = "a b c d e f g h i j k ".repeat(3);
        assert_eq!(loops(&eleven), eleven);
        assert_eq!(
            loops("x  y\na  b c a b c a b c\tø å z ø å z ø å z  end"),
            "x  y\na  b c\tø å z  end"
        );
    }

    #[test]
    fn test_empty_hallucination() {
        assert!(!is_hallucination(""));
    }
}
