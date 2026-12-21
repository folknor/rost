//! The search for the text of one window.

mod batch;
mod head;
pub use head::Selection;
pub(crate) use head::Tiles;
mod rules;
mod search;
mod segments;
#[cfg(test)]
mod tests;

use crate::cancel::Cancel;
use crate::error::{Error, OptionError, Result};
use crate::kernels::Isa;
use crate::options::TranscribeOptions;
use crate::token_model::TokenModel;
use crate::transcript::Segment;
use crate::vocab::Vocab;
use batch::Session;
pub(crate) use batch::decode_batch;
use rules::{InvalidScores, Rules, index};

/// This many frames or fewer are too short to hold speech. A timestamp that leaves no more of the clip
/// ends the text, and [`crate::Engine::transcribe`] starts no window for so little.
pub(crate) const TOO_SHORT: usize = 10;

/// Maximum candidate tokens verified in one causal pass.
const DRAFT_TOKENS: usize = 32;

/// The audio a window covers, in mel frames of 10 ms.
/// Encoded frames come from whole encoder positions. Remaining frames may end
/// between positions. Production windows use `for_remaining`; decoder tests can
/// supply frame counts directly to exercise timestamp boundaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    /// Start of the window, in clip-relative mel frames.
    pub start: usize,
    /// Frames the encoder saw.
    pub encoded: usize,
    /// Frames of audio from the start of the window to the end of the clip. More than `encoded` if
    /// other windows follow, fewer if the window ends in silence.
    pub remaining: usize,
}

impl Window {
    pub(crate) fn for_remaining(
        start: usize,
        context: crate::AudioContext,
        remaining: usize,
        full: usize,
    ) -> Result<Self> {
        Ok(Self {
            start,
            encoded: crate::FRAMES_PER_POSITION * context.positions(remaining, full)?,
            remaining,
        })
    }

    pub(crate) fn positions(&self) -> usize {
        self.encoded / crate::FRAMES_PER_POSITION
    }

    /// The furthest a window can move the clip on: never past audio the encoder has not seen.
    pub fn longest_advance(&self) -> usize {
        self.encoded.min(self.remaining)
    }
}

/// The text of a window.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedWindow {
    pub(crate) report: crate::WindowReport,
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
#[cfg(test)]
pub(crate) fn decode_window(
    model: &mut dyn TokenModel,
    vocab: &Vocab,
    isa: Isa,
    options: &TranscribeOptions,
    window: Window,
    cancel: Cancel<'_>,
) -> Result<DecodedWindow> {
    decode_window_with_draft(model, vocab, isa, options, window, &[], cancel)
}

/// As [decode_window], with candidate tokens from an earlier greedy
/// preview of this same growing window. Verify up to 32 text tokens in
/// one causal pass. Forcing even an agreed prefix would feed guesses
/// back into the model, so every token is chosen anew. Wider beams and
/// searches with fallback ignore the draft.
#[cfg(test)]
pub(crate) fn decode_window_with_draft(
    model: &mut dyn TokenModel,
    vocab: &Vocab,
    isa: Isa,
    options: &TranscribeOptions,
    window: Window,
    draft: &[u32],
    cancel: Cancel<'_>,
) -> Result<DecodedWindow> {
    let prompt = prompt(vocab, options, model.context_limit())?;
    let prepared = Prepared {
        options,
        prompt: &prompt,
    };
    decode_one(model, vocab, isa, &prepared, window, draft, cancel).map(|(text, _)| text)
}

pub(crate) fn decode_one(
    model: &mut dyn TokenModel,
    vocab: &Vocab,
    isa: Isa,
    prepared: &Prepared<'_>,
    window: Window,
    draft: &[u32],
    cancel: Cancel<'_>,
) -> Result<(DecodedWindow, usize)> {
    let options = prepared.options;
    let prompt = prepared.prompt;
    let mut tokens = std::borrow::Cow::Borrowed(prompt.tokens.as_slice());
    let len = prompt.tokens.len();
    let mut want = vec![len - 1, prompt.start];
    if !draft.is_empty() && options.search.width() == 1 && options.fallback_temperatures.is_empty()
    {
        // No score after the end token is useful. Bound speculative
        // work even if the caller hands us a whole long transcript.
        let room = (model.context_limit() - len).min(options.max_tokens.unwrap_or(usize::MAX));
        tokens.to_mut().extend(
            draft
                .iter()
                .copied()
                .take(room.min(DRAFT_TOKENS))
                .take_while(|&id| id < vocab.special().end_of_text),
        );
        want.extend(len..tokens.len());
    }
    model.prefill(&tokens, &want, cancel)?;
    let mut session = Session::new(model, vocab, isa, options, window, len)?;
    let mut step = session.verify(model, &tokens[len..], cancel)?;
    while !step.tokens.is_empty() {
        model.step_search(
            &step.parents,
            &step.tokens,
            &mut session.selections().collect::<Vec<_>>(),
            cancel,
        )?;
        step = session.next(model, cancel)?;
    }
    session.finish(vocab)
}

pub(crate) struct Prepared<'a> {
    pub options: &'a TranscribeOptions,
    pub prompt: &'a Prompt,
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
            return Err(Error::Options(OptionError::PromptLength {
                tokens: tokens.len(),
                maximum: most,
            }));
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
        return Err(Error::Options(OptionError::TextContext {
            required: prompt.len(),
            available: limit,
        }));
    }
    Ok(Prompt {
        tokens: prompt,
        start,
    })
}

/// The probability of `token`, out of all tokens.
fn probability(isa: Isa, scores: &[f32], token: u32) -> std::result::Result<f32, InvalidScores> {
    let total = isa.log_sum_exp(scores);
    if total.is_finite() {
        Ok((scores[index(token)] - total).exp())
    } else {
        Err(InvalidScores)
    }
}
