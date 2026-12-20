//! The search for the text of one window.

mod rules;
mod search;
mod segments;
#[cfg(test)]
mod tests;

use crate::cancel::Cancel;
use crate::error::{Error, Result};
use crate::kernels::Isa;
use crate::options::TranscribeOptions;
use crate::token_model::TokenModel;
use crate::transcript::Segment;
use crate::vocab::Vocab;
use rules::{Rules, index, not_numbers};
use search::{Choice, Random, Search};

/// This many frames or fewer are too short to hold speech. A timestamp that leaves no more of the clip
/// ends the text, and [`crate::Engine::transcribe`] starts no window for so little.
pub(crate) const TOO_SHORT: usize = 10;

/// The audio a window covers, in mel frames of 10 ms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    /// Frames the encoder saw.
    pub encoded: usize,
    /// Frames of audio from the start of the window to the end of the clip. More than `encoded` if
    /// other windows follow, fewer if the window ends in silence.
    pub remaining: usize,
}

impl Window {
    /// The furthest a window can move the clip on: never past audio the encoder has not seen.
    pub fn longest_advance(&self) -> usize {
        self.encoded.min(self.remaining)
    }
}

/// The text of a window.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedWindow {
    /// Empty if the window was judged to be silence. Times here are from the start of the window,
    /// not of the clip: the caller adds where the window starts.
    pub segments: Vec<Segment>,
    /// Every token of the chosen text, also if it was judged to be silence: text, timestamps and
    /// the end token if it came. Different tokens can give the same text, so a comparison with
    /// another engine needs these.
    pub tokens: Vec<u32>,
    /// Frames to move on before the next window starts.
    ///
    /// Always from 1 to [`Window::longest_advance`], so that a clip ends and no audio is skipped.
    /// If the model started a segment after a finished one, but did not finish it, this is where
    /// the finished one ends. The unfinished one is then not in `segments`, as the next window
    /// decodes it again. Otherwise this is the longest advance, even when the model chose
    /// the end token long before the audio ended. The engine checks for missed speech before
    /// moving on.
    pub advance: usize,
}

/// Finds the text of a window, including the retries of
/// [`TranscribeOptions::fallback_temperatures`].
///
/// As whisper.cpp does by default, a text cannot begin with a blank or end at once, and a timestamp
/// it begins with is at most one second. Unlike there, a timestamp that ends a segment is always
/// later than its start, and no timestamp can be later than the audio the encoder saw
/// ([`Window::encoded`]). One that falls in the silence after the clip is allowed, and counts as the
/// end of the clip for segment times and for [`DecodedWindow::advance`].
///
/// A timestamp in the last 100 ms of the clip or after it ends the text, unless it is the first
/// token. If it ends a segment, what is left is too short for another. If it starts one, the model
/// is trusted that nothing is said between the segment before and this one.
///
/// A text that reaches a limit is kept as it is, including the token that reached it. That limit is
/// [`TranscribeOptions::max_tokens`], or having no room left to give the model the next token.
///
/// Log-probabilities are the model's own at every temperature, out of the tokens that could follow.
///
/// `options` must pass [`TranscribeOptions::validate`], `window` must have encoded audio, and `model`
/// must know the tokens of `vocab` and allow as many beams as the search is wide. `isa` is for the vector functions over the scores.
pub fn decode_window(
    model: &mut dyn TokenModel,
    vocab: &Vocab,
    isa: Isa,
    options: &TranscribeOptions,
    window: Window,
    cancel: Cancel<'_>,
) -> Result<DecodedWindow> {
    assert!(window.longest_advance() > 0, "a window without audio");
    let width = options.search.width();
    assert!(
        (1..=model.max_beams()).contains(&width),
        "a search {width} wide with a model for {} beams",
        model.max_beams()
    );
    let Prompt {
        tokens: prompt,
        start,
    } = prompt(vocab, options, model.context_limit())?;
    let last = prompt.len() - 1;
    let rules = Rules::new(vocab, options, window);
    let search = Search {
        isa,
        rules: &rules,
        options,
        prompt: prompt.len(),
    };
    let thresholds = &options.thresholds;

    // The model was trained to say at the start of the transcript whether there is speech. After
    // the caller's text, so that is in what it says.
    model.prefill(&prompt, &[last, start], cancel)?;
    let no_speech_prob = probability(isa, model.logits(1), vocab.special().no_speech)?;
    let looks_silent = no_speech_prob > thresholds.no_speech_prob;
    let is_unlikely = |avg_logprob: f64| avg_logprob < f64::from(thresholds.avg_logprob);

    let mut text = search.run(model, Choice::Likeliest { width }, cancel)?;
    let mut random = Random::new(0);
    for &temperature in &options.fallback_temperatures {
        let is_bad = search.is_loop(&text) || (is_unlikely(text.avg_logprob()) && !looks_silent);
        if !is_bad {
            break;
        }
        model.prefill(&prompt, &[last], cancel)?;
        let choice = Choice::Draw {
            temperature,
            random: &mut random,
        };
        text = search.run(model, choice, cancel)?;
    }

    let avg_logprob = text.avg_logprob();
    let (segments, advance) = if looks_silent && is_unlikely(avg_logprob) {
        (Vec::new(), window.longest_advance())
    } else {
        // A log-probability needs no more than single precision.
        #[allow(clippy::cast_possible_truncation)]
        let avg_logprob = avg_logprob as f32;
        segments::cut(
            text.counted(&rules),
            &rules,
            vocab,
            window,
            |start, end, text| Segment {
                start,
                end,
                text,
                no_speech_prob,
                avg_logprob,
            },
        )
    };
    Ok(DecodedWindow {
        segments,
        tokens: text.tokens,
        advance,
    })
}

/// What the model is given before its first token of text.
pub(crate) struct Prompt {
    pub tokens: Vec<u32>,
    /// Where the start of the transcript is in `tokens`, after the caller's text.
    pub start: usize,
}

/// What the model is given before its first token of text: the caller's text if there is any, and
/// then the start of the transcript, as OpenAI gives it (see `THIRD-PARTY-NOTICES.md`). Fails if the model does not know the language, if the caller's
/// text is too long or cannot be encoded, or if `limit`, the text context, has no room.
pub(crate) fn prompt(vocab: &Vocab, options: &TranscribeOptions, limit: usize) -> Result<Prompt> {
    let special = vocab.special();
    let mut prompt = Vec::new();
    let text = options.prompt.trim();
    if !text.is_empty() {
        let tokens = vocab.encode(&format!(" {text}"))?;
        let most = (limit / 2).saturating_sub(1);
        if tokens.len() > most {
            return Err(Error::Options(format!(
                "a prompt of {} tokens, where the model takes at most {most}",
                tokens.len()
            )));
        }
        prompt.push(special.previous_text);
        prompt.extend(tokens);
    }
    let start = prompt.len();
    prompt.push(special.start_of_transcript);
    if let Some(language) = special.language(options.language)? {
        prompt.extend([language, special.transcribe]);
    }
    if !options.timestamps {
        prompt.push(special.no_timestamps);
    }
    if prompt.len() > limit {
        return Err(Error::Model(format!(
            "a text context of {limit}, too short to start a text"
        )));
    }
    Ok(Prompt {
        tokens: prompt,
        start,
    })
}

/// The probability of `token`, out of all tokens.
fn probability(isa: Isa, scores: &[f32], token: u32) -> Result<f32> {
    let total = isa.log_sum_exp(scores);
    if total.is_finite() {
        Ok((scores[index(token)] - total).exp())
    } else {
        Err(not_numbers())
    }
}
