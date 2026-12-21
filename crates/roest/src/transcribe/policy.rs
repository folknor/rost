//! Røst's tuned transcription settings. Live callers may choose other final
//! options. The piece limit and fast previews use the default margin.

use std::num::NonZeroU8;

use roest_whisper::{
    AudioContext, Language, SAMPLES_PER_POSITION, Search, TranscribeOptions, WINDOW_POSITIONS,
};

pub const LANGUAGE: Language = Language::NORWEGIAN;
pub const BEAM: NonZeroU8 = NonZeroU8::new(5).expect("positive beam width");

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
/// With roest-whisper at beam 5, 50 lost seven extra words on small in one
/// clip. At 75 the totals improved, but medium missed more words on both
/// short and long NPSC cuts. Even restricting the saving to clips up to
/// 6 s would include the short losses. See reference/whisper-omissions.md.
pub const CONTEXT_MARGIN: u16 = 100;

/// Samples in the audio positions left after reserving the margin.
/// Longer clips can lose some silence or require multiple windows, where
/// Whisper sometimes misses speech it gets right in an independent clip.
pub const LONGEST_CLIP: usize = (WINDOW_POSITIONS - CONTEXT_MARGIN as usize) * SAMPLES_PER_POSITION;

/// Fit the remaining audio and leave up to `margin` encoder positions of silence.
pub fn fit(margin: u16) -> AudioContext {
    AudioContext::Fit {
        margin: margin.into(),
        minimum: 0,
    }
}

/// Keep timestamps even for plain text. Without them nb-whisper lost and
/// repeated more words both here and with whisper.cpp.
pub fn options(language: Language, beam: NonZeroU8, prompt: String) -> TranscribeOptions {
    TranscribeOptions {
        search: match beam.get() {
            1 => Search::Greedy,
            width => Search::Beam {
                width: width.into(),
            },
        },
        audio_context: fit(CONTEXT_MARGIN),
        suppress_non_speech: true,
        prompt,
        ..TranscribeOptions::new(language)
    }
}

/// Use a fast, untimed search for previews, keeping the prompt of the final.
pub fn preview_options(options: &TranscribeOptions) -> TranscribeOptions {
    // A timestamp-free decode also skips recovery. Keep the caller's static
    // prompt. Feeding guesses back into the next window can propagate errors.
    TranscribeOptions {
        search: Search::Greedy,
        timestamps: false,
        fallback_temperatures: Vec::new(),
        // Bound preview cost with the usual fitted context even when a
        // caller requests full context or a different margin for finals.
        // Whole-recording transcription never schedules previews.
        audio_context: fit(CONTEXT_MARGIN),
        ..options.clone()
    }
}

/// Repeat the same search with all available audio positions. The app decides
/// from its filtered text whether to retry. The benchmark's `fit-then-full` times both calls.
pub fn full_context_retry(first: &TranscribeOptions) -> TranscribeOptions {
    TranscribeOptions {
        audio_context: AudioContext::Full,
        ..first.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roest_whisper::{SAMPLE_RATE, SAMPLES_PER_FRAME};

    #[test]
    fn the_longest_clip_keeps_its_margin() {
        let context = options(LANGUAGE, BEAM, String::new()).audio_context;
        let positions = |samples: usize| {
            let frames = samples / SAMPLES_PER_FRAME;
            context
                .positions(frames, WINDOW_POSITIONS)
                .expect("context")
        };
        let margin = usize::from(CONTEXT_MARGIN);
        assert_eq!(
            LONGEST_CLIP / SAMPLES_PER_POSITION + margin,
            WINDOW_POSITIONS
        );
        assert_eq!(positions(LONGEST_CLIP), WINDOW_POSITIONS);
        assert_eq!(positions(5 * SAMPLE_RATE), 250 + margin);
        assert_eq!(positions(5 * SAMPLE_RATE + 1), 250 + margin);
        assert_eq!(positions(5 * SAMPLE_RATE + SAMPLES_PER_FRAME), 251 + margin);
    }

    #[test]
    fn only_previews_change_the_search() {
        let mut options = options(LANGUAGE, BEAM, "Bergen".into());
        options.audio_context = roest_whisper::AudioContext::Full;
        let preview = preview_options(&options);
        assert_eq!(preview.search, Search::Greedy);
        assert_eq!(preview.audio_context, fit(CONTEXT_MARGIN));
        assert!(!preview.timestamps);
        assert!(preview.fallback_temperatures.is_empty());
        assert_eq!(preview.prompt, options.prompt);
        assert!(options.timestamps && !options.fallback_temperatures.is_empty());
    }

    #[test]
    fn retry_preserves_the_requested_search_and_prompt() {
        let mut first = options(Language::ENGLISH, NonZeroU8::MIN, "Oslo".into());
        assert_eq!(first.search, Search::Greedy);
        assert!(first.timestamps && first.suppress_non_speech);
        let retry = full_context_retry(&first);
        first.audio_context = AudioContext::Full;
        assert_eq!(retry, first);
    }
}
