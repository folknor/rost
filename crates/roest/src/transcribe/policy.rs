//! Transcription settings for dictation, tuned on Norwegian with the nb-whisper
//! models. For another language, set [`Policy::language`]. Live callers may choose
//! other final options. The piece limit always uses the default margin.

use roest_whisper::{
    AudioContext, BeamWidth, Language, Positions, PreviewOptions, Prompt, TemperatureLadder,
    TranscribeOptions, WINDOW_POSITIONS,
};

pub const LANGUAGE: Language = Language::NORWEGIAN;
pub const DEFAULT_BEAM: BeamWidth = BeamWidth::new(5).expect("supported default width");

/// Silence (up to 2 s) given to whisper after the audio.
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
/// 6 s would include the short losses.
// The measurements are in reference/whisper-omissions.md.
pub const CONTEXT_MARGIN: Positions = Positions::new(100);

/// Silence after a preview, in 20 ms positions. Tuning this must not move cuts.
pub const PREVIEW_MARGIN: Positions = Positions::new(100);

/// Samples in the audio positions left after reserving the margin.
/// Longer clips can lose some silence or require multiple windows, where
/// Whisper sometimes misses speech it gets right in an independent clip.
pub const LONGEST_CLIP: usize = WINDOW_POSITIONS.saturating_sub(CONTEXT_MARGIN).samples();

/// Whisper starts no window with ten or fewer complete mel frames left.
#[cfg(feature = "live")]
pub(crate) const SHORTEST_CLIP: usize = roest_whisper::Frames::new(11).samples();

/// Fit the remaining audio and leave up to `margin` of silence.
pub fn fit(margin: Positions) -> AudioContext {
    AudioContext::Fit {
        margin,
        minimum: None,
    }
}

/// Inputs shared by dictation, scoring and timed comparisons.
#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    pub language: Language,
    pub beam: BeamWidth,
    pub prompt: Option<Prompt>,
    pub audio_context: AudioContext,
    pub fallback: TemperatureLadder,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            language: LANGUAGE,
            beam: DEFAULT_BEAM,
            prompt: None,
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
            language: self.language,
            timing: roest_whisper::Timing::Recover,
            stop_on_repetition: true,
            thresholds: roest_whisper::Thresholds::default(),
        }
    }
}

/// Keep the final's prompt but fit the audio with an independent preview margin.
/// Verifying a draft requires greedy decoding without timestamps or retries,
/// as enforced by the engine's [`PreviewOptions`].
pub fn preview_options(options: &TranscribeOptions, margin: Positions) -> PreviewOptions {
    PreviewOptions {
        audio_context: fit(margin),
        ..PreviewOptions::from(options)
    }
}

/// Repeat the same search with all available audio positions.
/// [`Cleaner`](super::Cleaner) decides from its filtered text whether to retry.
pub fn full_context_retry(first: &TranscribeOptions) -> TranscribeOptions {
    TranscribeOptions {
        audio_context: AudioContext::Full,
        ..first.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roest_whisper::{ContextLength, Frames, SAMPLE_RATE};

    // Pin even the defaults we deliberately share with the engine. Review
    // their effect on dictation before accepting a change in either crate.
    #[test]
    fn effective_dictation_settings() {
        use roest_whisper::{
            AverageLogProb, CacheFormat, EngineOptions, Entropy, NoSpeechProb, Thresholds, Timing,
            WeightFormat,
        };

        let thresholds = Thresholds {
            avg_logprob: AverageLogProb::new(-1.0).expect("log probability"),
            no_speech_prob: NoSpeechProb::new(0.6).expect("probability"),
            entropy: Entropy::new(2.4).expect("entropy"),
        };
        let context = AudioContext::Fit {
            margin: Positions::new(100),
            minimum: None,
        };
        let options = Policy::default().options();
        assert_eq!(
            options,
            TranscribeOptions {
                language: Language::NORWEGIAN,
                prompt: None,
                beam: BeamWidth::new(5).expect("beam"),
                audio_context: context,
                timing: Timing::Recover,
                suppress_non_speech: true,
                stop_on_repetition: true,
                fallback: TemperatureLadder::new(vec![0.2, 0.4, 0.6, 0.8, 1.0]).expect("ladder"),
                thresholds,
            }
        );
        assert_eq!(
            preview_options(&options, PREVIEW_MARGIN),
            PreviewOptions {
                language: Language::NORWEGIAN,
                prompt: None,
                audio_context: context,
                suppress_non_speech: true,
                stop_on_repetition: true,
                max_tokens: None,
                thresholds,
            }
        );
        let EngineOptions {
            level,
            threads,
            encoder_weights,
            decoder_weights,
            audio_cache,
        } = EngineOptions::default();
        assert!(level.is_none() && threads.is_none());
        assert_eq!(encoder_weights, WeightFormat::AsStored);
        assert_eq!(decoder_weights, WeightFormat::AsStored);
        assert_eq!(audio_cache, CacheFormat::F32);
    }

    #[test]
    fn the_longest_clip_keeps_its_margin() {
        let context = Policy::default().audio_context;
        let length = |samples| context.length(Frames::whole_in(samples));
        let with_margin = |positions| Positions::new(positions) + CONTEXT_MARGIN;
        assert_eq!(LONGEST_CLIP, 28 * SAMPLE_RATE);
        assert_eq!(length(LONGEST_CLIP), ContextLength::FULL);
        let five = 5 * SAMPLE_RATE;
        assert_eq!(length(five).positions(), with_margin(250));
        assert_eq!(length(five + 1).positions(), with_margin(250));
        let next = five + Frames::new(1).samples();
        assert_eq!(length(next).positions(), with_margin(251));
    }

    #[test]
    fn only_previews_change_the_search() {
        let options = Policy {
            prompt: Prompt::new("Bergen"),
            audio_context: AudioContext::Full,
            ..Policy::default()
        }
        .options();
        let margin = Positions::new(50);
        let preview = preview_options(&options, margin);
        assert_eq!(preview.audio_context, fit(margin));
        assert_eq!(options.audio_context, AudioContext::Full);
        assert_eq!(preview.prompt, options.prompt);
        assert!(options.timing.timestamps() && !options.fallback.as_slice().is_empty());
    }

    #[test]
    fn retry_preserves_the_requested_search_and_prompt() {
        let mut first = Policy {
            language: Language::ENGLISH,
            beam: BeamWidth::GREEDY,
            prompt: Prompt::new("Oslo"),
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
