//! Røst's tuned transcription settings. Live callers may choose other final
//! options. The piece limit and fast previews use the default margin.

use std::num::NonZeroU8;

use roest_whisper::{
    AudioContext, BeamWidth, Language, PreviewOptions, SAMPLES_PER_POSITION, TemperatureLadder,
    TranscribeOptions, WINDOW_POSITIONS,
};

pub const LANGUAGE: Language = Language::NORWEGIAN;
pub const DEFAULT_BEAM: BeamWidth = BeamWidth::new(5).expect("supported default width");
/// Default for the configuration's numeric beam field.
pub const BEAM: NonZeroU8 = NonZeroU8::new(DEFAULT_BEAM.get()).expect("positive beam width");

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
        minimum: None,
    }
}

/// Inputs shared by dictation, scoring and timed comparisons.
#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    pub language: Language,
    pub beam: BeamWidth,
    pub prompt: String,
    pub audio_context: AudioContext,
    pub fallback: TemperatureLadder,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            language: LANGUAGE,
            beam: DEFAULT_BEAM,
            prompt: String::new(),
            audio_context: fit(CONTEXT_MARGIN),
            fallback: TemperatureLadder::default(),
        }
    }
}

impl Policy {
    /// Keep timestamps even for plain text. Without them nb-whisper lost and
    /// repeated more words both here and with whisper.cpp.
    pub fn options(self) -> TranscribeOptions {
        TranscribeOptions {
            beam: self.beam,
            prompt: self.prompt,
            audio_context: self.audio_context,
            fallback: self.fallback,
            suppress_non_speech: true,
            ..TranscribeOptions::new(self.language)
        }
    }
}

/// Keep the final's static prompt. Bound preview cost with the usual
/// margin even when a caller requests a different context for finals.
pub fn preview_options(options: &TranscribeOptions) -> PreviewOptions {
    PreviewOptions {
        audio_context: fit(CONTEXT_MARGIN),
        ..PreviewOptions::from(options)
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
        let context = Policy::default().audio_context;
        let positions = |samples: usize| {
            let frames = samples / SAMPLES_PER_FRAME;
            context.positions(frames).get()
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
        let options = Policy {
            prompt: "Bergen".into(),
            audio_context: AudioContext::Full,
            ..Policy::default()
        }
        .options();
        let preview = preview_options(&options);
        assert_eq!(preview.audio_context, fit(CONTEXT_MARGIN));
        assert_eq!(preview.prompt, options.prompt);
        assert!(options.timing.timestamps() && !options.fallback.as_slice().is_empty());
    }

    #[test]
    fn retry_preserves_the_requested_search_and_prompt() {
        let mut first = Policy {
            language: Language::ENGLISH,
            beam: BeamWidth::GREEDY,
            prompt: "Oslo".into(),
            ..Policy::default()
        }
        .options();
        assert_eq!(first.beam, BeamWidth::GREEDY);
        assert!(first.timing.timestamps() && first.suppress_non_speech);
        let retry = full_context_retry(&first);
        first.audio_context = AudioContext::Full;
        assert_eq!(retry, first);
    }
}
