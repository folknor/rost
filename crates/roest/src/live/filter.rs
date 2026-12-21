//! The text røst types: Whisper's text without known hallucinations and
//! repetition loops, decoded again with the full context when there is more
//! text than fits in the audio. [`preview_text`] applies the same filters to
//! a preview, so a hallucination does not show while someone speaks either.

use roest_whisper::{
    Cancel, Engine, Error, MAX_LETTERS_PER_SECOND, PreparedOptions, Result, SAMPLE_RATE, Segment,
    TranscribeOptions, Transcript, TranscriptionReport, WindowReport, transcript::Work,
};

use crate::live::{Job, policy};

const BRACKETED_SEGMENT_LIMIT_BYTES: usize = 30;

/// Known Whisper hallucination phrases that appear in silent or noisy audio.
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

/// Cleans final text. Holds the options for the full-context retry.
pub struct Cleaner {
    full_context: PreparedOptions,
}

impl Cleaner {
    /// `options` are the final options, before they are prepared. Use the
    /// same engine here as for the finals.
    pub fn new(engine: &Engine, options: &TranscribeOptions) -> Result<Self> {
        let full_context = engine.prepare_options(policy::full_context_retry(options))?;
        Ok(Self { full_context })
    }

    /// The clean text of a final job, to give back with `apply_final`, and
    /// the work of every decode it took. Either the caller or Live can stop
    /// it, as with [`Job::run`]. A preview has no final text and gives
    /// `Error::Cancelled`.
    pub fn final_text(
        &self,
        job: &Job,
        engine: &Engine,
        options: &PreparedOptions,
        cancel: Cancel<'_>,
        observe: &mut dyn FnMut(Note<'_>),
    ) -> Result<(String, Work)> {
        if job.is_preview() {
            return Err(Error::Cancelled);
        }
        let stop = || job.cancelled() || cancel.check().is_err();
        let cancel = Cancel::when(&stop);
        self.clean(
            |options| job.run_final(engine, options, cancel),
            job.samples().len(),
            options,
            observe,
        )
    }

    /// The clean text of 16 kHz mono audio.
    pub fn transcribe(
        &self,
        engine: &Engine,
        audio: &[f32],
        options: &PreparedOptions,
        cancel: Cancel<'_>,
        observe: &mut dyn FnMut(Note<'_>),
    ) -> Result<String> {
        self.clean(
            |options| engine.transcribe(audio, options, cancel),
            audio.len(),
            options,
            observe,
        )
        .map(|(text, _)| text)
    }

    /// In a short clip whisper can repeat what was said until there is more
    /// text than fits in the time. Such a clip is decoded once more with the
    /// full context. Fewer repeats are left alone: they cannot be told from
    /// something said several times, as "Hei, Jarvis. Hei, Jarvis." often is.
    fn clean(
        &self,
        decode: impl Fn(&PreparedOptions) -> Result<TranscriptionReport>,
        n_samples: usize,
        options: &PreparedOptions,
        observe: &mut dyn FnMut(Note<'_>),
    ) -> Result<(String, Work)> {
        let first = decode(options)?;
        let mut work = first.transcript.work;
        let mut text = filtered(&first, observe);
        if is_impossibly_long(&text, n_samples) {
            // Reserve the extra full decode for this symptom. Changing
            // context can break a loop, but can also lose real speech.
            observe(Note::TooLong);
            match decode(&self.full_context) {
                Ok(report) => {
                    work += report.transcript.work;
                    text = better_of(text, filtered(&report, observe), n_samples);
                }
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(e) => observe(Note::RetryFailed(&e)),
            }
        }
        Ok((remove_repetition_loops(&text, observe), work))
    }
}

/// The text to show for a preview, to give back with `apply_preview`: the
/// same filters as a final, without the second decode, which a preview is
/// too fast and too short-lived to be worth.
pub fn preview_text(transcript: &Transcript, observe: &mut dyn FnMut(Note<'_>)) -> String {
    remove_repetition_loops(&join_and_filter(&transcript.segments, observe), observe)
}

fn filtered(report: &TranscriptionReport, observe: &mut dyn FnMut(Note<'_>)) -> String {
    for window in &report.windows {
        observe(Note::Window(window));
    }
    join_and_filter(&report.transcript.segments, observe)
}

/// Join the segments that are not known hallucinations.
///
/// `no_speech_prob` is no help here. nb-whisper small and medium put it near
/// zero for digital silence and room noise too. With a model that does use it,
/// it is sometimes high for speech, so the engine itself drops a window only if
/// its text is unlikely as well. `avg_logprob` alone does not separate them
/// either: that of a real short phrase can be lower than that of made-up text.
pub fn join_and_filter(segments: &[Segment], observe: &mut dyn FnMut(Note<'_>)) -> String {
    let texts: Vec<&str> = segments
        .iter()
        .map(|segment| segment.text.trim())
        .filter(|text| {
            let filtered = is_hallucination(text);
            if filtered {
                observe(Note::Hallucination { bytes: text.len() });
            }
            !filtered && !text.is_empty()
        })
        .collect();
    texts.join(" ")
}

/// Retries are based on length after removing hallucinated segments.
/// Measure the letters and digits that survived that filter.
fn is_impossibly_long(text: &str, n_samples: usize) -> bool {
    letters(text) * SAMPLE_RATE > MAX_LETTERS_PER_SECOND * n_samples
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
    text.len() < BRACKETED_SEGMENT_LIMIT_BYTES
        && ((text.starts_with('[') && text.ends_with(']'))
            || (text.starts_with('(') && text.ends_with(')')))
}

/// Detect and remove repetition loops in transcribed text.
///
/// Finds 3+ consecutive identical N-gram sequences and keeps only the first occurrence.
/// Works with word-level N-grams of size `NGRAM_SIZE` and up. Shorter phrases and
/// fewer repeats are often really said, so they are left alone.
pub fn remove_repetition_loops(text: &str, observe: &mut dyn FnMut(Note<'_>)) -> String {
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

    if result_words.len() == words.len() {
        text.to_owned()
    } else {
        result_words.join(" ")
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn loops(text: &str) -> String {
        remove_repetition_loops(text, &mut |_| {})
    }

    #[test]
    fn segments_are_filtered_one_by_one_and_spaced() {
        let segment = |text: &str| Segment {
            start: Duration::ZERO,
            end: Duration::ZERO,
            text: text.into(),
            no_speech_prob: 0.9,
            avg_logprob: -0.2,
        };
        let segments = [" Hei.", " ", " Takk for at du så på.", "Ha det. "].map(segment);
        let mut filtered = Vec::new();
        let text = join_and_filter(&segments, &mut |note| {
            if let Note::Hallucination { bytes } = note {
                filtered.push(bytes);
            }
        });
        assert_eq!(text, "Hei. Ha det.");
        assert_eq!(filtered, ["Takk for at du så på.".len()]);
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
            work: Default::default(),
            preview_tokens: vec![1, 2],
        };
        assert_eq!(preview_text(&transcript, &mut |_| {}), "en to tre");
    }

    #[test]
    fn text_that_does_not_fit_in_the_audio_is_impossible() {
        let looped = "Ble godtatt.ble godtatt.ble godtatt.ble godtatt.";
        assert!(is_impossibly_long(looped, SAMPLE_RATE));
        assert!(!is_impossibly_long("Ble godtatt.", SAMPLE_RATE));
        // Really said twice in 3s.
        assert!(!is_impossibly_long(
            "Hei, Jarvis. Hei, Jarvis.",
            3 * SAMPLE_RATE
        ));
        assert!(!is_impossibly_long("", 0));
    }

    #[test]
    fn a_second_attempt_must_be_an_improvement() {
        let long = |n: usize| "a".repeat(n);
        let choose =
            |first: usize, second: usize| better_of(long(first), long(second), SAMPLE_RATE);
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
    fn test_empty_hallucination() {
        assert!(!is_hallucination(""));
    }
}
