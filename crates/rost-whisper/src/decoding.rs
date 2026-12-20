//! The search for the text of one window.

use crate::cancel::Cancel;
use crate::error::Result;
use crate::kernels::Isa;
use crate::options::TranscribeOptions;
use crate::token_model::TokenModel;
use crate::transcript::Segment;
use crate::vocab::Vocab;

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
    /// It is the last timestamp if the model started a segment there that it did not finish. In
    /// every other case, such as no timestamps, no text, or a timestamp at zero, it is the longest
    /// advance.
    pub advance: usize,
}

/// Finds the text of a window, including the retries of
/// [`TranscribeOptions::fallback_temperatures`].
///
/// As whisper.cpp does by default, a text cannot begin with a blank or end at once, and its first
/// timestamp is at most one second. Unlike there, no timestamp can be later than the audio the
/// encoder saw ([`Window::encoded`]). One that falls in the silence after the clip is allowed, and
/// counts as the end of the clip for segment times and for [`DecodedWindow::advance`].
///
/// A text that reaches a limit is kept as it is, including the token that reached it. That limit is
/// [`TranscribeOptions::max_tokens`], or having no room left to give the model the next token.
///
/// `window` must have audio remaining. `isa` is for the vector functions over the scores.
pub fn decode_window(
    model: &mut dyn TokenModel,
    vocab: &Vocab,
    isa: Isa,
    options: &TranscribeOptions,
    window: Window,
    cancel: Cancel<'_>,
) -> Result<DecodedWindow> {
    assert!(window.longest_advance() > 0, "a window without audio");
    let language = vocab.special().language(options.language)?;
    cancel.check()?;
    todo!(
        "decode with language token {language:?}, {:?} and {isa:?} over {} tokens",
        options.search,
        model.vocab_size()
    )
}
