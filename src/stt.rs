use std::path::Path;

use anyhow::{Context, Result};
use rost_whisper::{
    AudioContext, Cancel, Engine, EngineOptions, Error, FRAMES_PER_POSITION,
    MAX_LETTERS_PER_SECOND, PreparedOptions, SAMPLE_RATE, SAMPLES_PER_FRAME, Search, Segment,
    TranscribeOptions,
};
use tracing::{debug, info, warn};

use crate::config::SttConfig;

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

/// Samples covered by one encoder position (20 ms).
const SAMPLES_PER_POSITION: usize = SAMPLES_PER_FRAME * FRAMES_PER_POSITION;

/// Encoder positions in whisper's full 30 s window.
const FULL_CONTEXT: usize = 1500;

/// Encoder positions of silence (up to 2 s) given to whisper after the audio.
///
/// With none, nb-whisper-small q5_0 at beam 5 often typed a phrase twice or
/// looped. This was chosen by comparing margins on one speaker's recording and
/// a few Norwegian FLEURS clips: complete phrases of about 1 to 6 s, with and
/// without 2 s of room noise after them, and longer clips. Loops became rarer
/// up to about 75 and no rarer beyond this, while larger margins changed more
/// of the text of long clips. Text that differs from the full 30 s context is
/// not necessarily worse, since the full context sometimes skipped speech.
///
/// With rost-whisper at beam 5, 50 lost seven extra words on small in one
/// clip. At 75 the totals improved, but medium missed more words on both
/// short and long NPSC cuts. Even restricting the saving to clips up to
/// 6 s would include the short losses. See reference/whisper-omissions.md.
const CONTEXT_MARGIN: usize = 100;

/// The most samples (28 s) that still leave room for `CONTEXT_MARGIN`.
///
/// Longer audio is accepted. Between 28 and 30 s the margin shrinks. Beyond
/// 30 s whisper needs several windows, divided where its own timestamps say.
/// From 8 FLEURS clips in a row (69 s) it missed half a sentence that it got
/// right from the clip alone.
pub const LONGEST_CLIP: usize = (FULL_CONTEXT - CONTEXT_MARGIN) * SAMPLES_PER_POSITION;

/// Minimum N-gram size for repetition detection.
const NGRAM_SIZE: usize = 3;

/// Maximum word-group size considered by the final text filter.
const MAX_NGRAM_SIZE: usize = 10;

/// Maximum consecutive repetitions before truncating.
const MAX_REPETITIONS: usize = 2;

/// Speech-to-text with the engine in `rost-whisper`, and røst's own filters.
pub struct Transcriber {
    engine: Engine,
    options: PreparedOptions,
    full_context_options: PreparedOptions,
}

impl Transcriber {
    /// Load a GGML whisper model and try it on a second of silence.
    ///
    /// That runs the same code with the same settings as a short dictation. If
    /// it fails, røst does not start, and the first dictation does not wait for
    /// anything that is only set up once.
    pub fn new(config: &SttConfig) -> Result<Self> {
        let options = options(config)?;
        let model_path = &config.model_path;
        info!("Loading whisper model from {model_path}");
        let engine = Engine::load(Path::new(model_path), &EngineOptions::default())
            .context("Failed to load whisper model")?;
        info!(compute = %engine.compute(), "Whisper compute");
        let full_context_options = engine
            .prepare_options(TranscribeOptions {
                audio_context: AudioContext::Full,
                ..options.clone()
            })
            .context("Cannot prepare full-context whisper retry")?;
        let options = engine
            .prepare_options(options)
            .context("Cannot prepare whisper options")?;
        let transcriber = Self {
            engine,
            options,
            full_context_options,
        };

        info!("Warming up whisper model with 1s of silence");
        transcriber
            .decode(&[0.0; SAMPLE_RATE], &transcriber.options, Cancel::never())
            .context("The whisper model does not work")?;
        info!("Whisper model ready");
        Ok(transcriber)
    }

    /// Transcribe 16kHz mono f32 audio samples to text.
    ///
    /// Filters hallucinations and removes repetition loops.
    ///
    /// In a short clip whisper can repeat what was said until there is more
    /// text than fits in the time. Such a clip is decoded once more with the
    /// full context. Fewer repeats are left alone: they cannot be told from
    /// something said several times, as "Hei, Jarvis. Hei, Jarvis." often is.
    ///
    /// Fails with `Error::Cancelled` if `cancel` stops it. It can also succeed
    /// just after the caller has changed its mind.
    pub fn transcribe(&self, audio: &[f32], cancel: Cancel<'_>) -> rost_whisper::Result<String> {
        let mut text = self.decode(audio, &self.options, cancel)?;
        if is_impossibly_long(&text, audio.len()) {
            // Reserve the extra full decode for this symptom. Changing
            // context can break a loop, but can also lose real speech.
            warn!("More text than fits in the audio, transcribing it again");
            match self.decode(audio, &self.full_context_options, cancel) {
                Ok(second) => text = better_of(text, second, audio.len()),
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(e) => warn!("The second transcription failed: {e}"),
            }
        }

        Ok(remove_repetition_loops(&text))
    }

    /// Run whisper once and return the text of the segments that pass the filter.
    fn decode(
        &self,
        audio: &[f32],
        options: &PreparedOptions,
        cancel: Cancel<'_>,
    ) -> rost_whisper::Result<String> {
        let report = self.engine.transcribe_prepared(audio, options, cancel)?;
        for window in report.windows {
            debug!(?window, "Whisper window");
        }
        Ok(join_and_filter(&report.transcript.segments))
    }
}

/// How røst wants its audio transcribed.
///
/// Nobody reads the timestamps, and nb-whisper would rather not write them. But
/// without them it lost and repeated more, here and with whisper.cpp.
fn options(config: &SttConfig) -> Result<TranscribeOptions> {
    let language = config
        .language
        .parse()
        .context("Cannot use the language in [stt]")?;
    let options = TranscribeOptions {
        search: Search::Beam {
            width: config.beam_size.get().into(),
        },
        audio_context: AudioContext::Fit {
            margin: CONTEXT_MARGIN,
            minimum: 0,
        },
        suppress_non_speech: true,
        prompt: prompt(&config.vocabulary),
        ..TranscribeOptions::new(language)
    };
    options
        .validate()
        .context("Cannot use the options in [stt]")?;
    Ok(options)
}

/// The text whisper reads before every window: the names and words of
/// `[stt] vocabulary` as a list, "Horpestad, Pollestad, Vigrestad.". Nothing if
/// the list is empty, so that whisper then gets no prompt at all.
fn prompt(vocabulary: &[String]) -> String {
    let words: Vec<&str> = vocabulary
        .iter()
        .map(|word| word.trim())
        .filter(|word| !word.is_empty())
        .collect();
    if words.is_empty() {
        String::new()
    } else {
        format!("{}.", words.join(", "))
    }
}

/// Join the segments that are not known hallucinations.
///
/// `no_speech_prob` is no help here. nb-whisper small and medium put it near
/// zero for digital silence and room noise too. With a model that does use it,
/// it is sometimes high for speech, so the engine itself drops a window only if
/// its text is unlikely as well. `avg_logprob` alone does not separate them
/// either: that of a real short phrase can be lower than that of made-up text.
fn join_and_filter(segments: &[Segment]) -> String {
    let texts: Vec<&str> = segments
        .iter()
        .map(|segment| segment.text.trim())
        .filter(|text| {
            let filtered = is_hallucination(text);
            if filtered {
                debug!(bytes = text.len(), "Filtered hallucination");
            }
            !filtered && !text.is_empty()
        })
        .collect();
    texts.join(" ")
}

/// Whether a text has more letters and digits than can be said in a clip.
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
    text.len() < 30
        && ((text.starts_with('[') && text.ends_with(']'))
            || (text.starts_with('(') && text.ends_with(')')))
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
                debug!(words = n, repetitions = reps, "Collapsed repetition loop");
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

    fn config(language: &str, beam_size: u8) -> SttConfig {
        SttConfig {
            model_path: String::new(),
            language: language.into(),
            beam_size: beam_size.try_into().expect("not zero"),
            vocabulary: Vec::new(),
        }
    }

    #[test]
    fn the_vocabulary_is_a_list_or_nothing() {
        let list =
            |words: &[&str]| prompt(&words.iter().map(|w| (*w).to_owned()).collect::<Vec<_>>());
        assert_eq!(list(&[]), "");
        assert_eq!(list(&[" ", ""]), "");
        assert_eq!(list(&["Horpestad", " Undheim ", ""]), "Horpestad, Undheim.");
    }

    #[test]
    fn the_longest_clip_keeps_its_margin() {
        let context = options(&config("no", 5)).expect("options").audio_context;
        let positions = |samples: usize| {
            // Like Mel::audio_frames, count only complete 10 ms frames.
            let frames = samples / SAMPLES_PER_FRAME;
            context.positions(frames, FULL_CONTEXT).expect("a context")
        };
        assert_eq!(LONGEST_CLIP, 28 * SAMPLE_RATE);
        assert_eq!(positions(LONGEST_CLIP), FULL_CONTEXT);
        assert_eq!(positions(5 * SAMPLE_RATE), 250 + CONTEXT_MARGIN);
        assert_eq!(positions(5 * SAMPLE_RATE + 1), 250 + CONTEXT_MARGIN);
        // An odd last frame needs a 20 ms position of its own.
        assert_eq!(
            positions(5 * SAMPLE_RATE + SAMPLES_PER_FRAME),
            251 + CONTEXT_MARGIN
        );
    }

    #[test]
    fn unknown_languages_are_refused() {
        assert!(options(&config("nb", 5)).is_err());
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
        assert_eq!(join_and_filter(&segments), "Hei. Ha det.");
        assert_eq!(join_and_filter(&[]), "");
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
        assert_eq!(remove_repetition_loops(spaced), spaced);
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
