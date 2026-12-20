//! Which tokens may follow a text.

use super::Window;
use crate::FRAMES_PER_POSITION;
use crate::error::{Error, Result};
use crate::kernels::Isa;
use crate::options::TranscribeOptions;
use crate::vocab::{SpecialTokens, Vocab};

/// The latest timestamp a text can begin with: one second.
const LATEST_FIRST_STEP: usize = 50;

/// Frames that are too few to hold speech. [`crate::Engine::transcribe`] skips what is left of a
/// clip when it is shorter.
const TOO_SHORT: usize = 10;

/// What only describes sounds, on its own or after a space. This is OpenAI's list, which
/// whisper.cpp has too.
const SYMBOLS: &[&str] = &[
    "\"",
    "#",
    "(",
    ")",
    "*",
    "+",
    "/",
    ":",
    ";",
    "<",
    "=",
    ">",
    "@",
    "[",
    "\\",
    "]",
    "^",
    "_",
    "`",
    "{",
    "|",
    "}",
    "~",
    "「",
    "」",
    "『",
    "』",
    "<<",
    ">>",
    "<<<",
    ">>>",
    "--",
    "---",
    "-(",
    "-[",
    "('",
    "(\"",
    "((",
    "))",
    "(((",
    ")))",
    "[[",
    "]]",
    "{{",
    "}}",
    "\u{266a}\u{266a}",
    "\u{266a}\u{266a}\u{266a}",
    "\u{2669}",
    "\u{266a}",
    "\u{266b}",
    "\u{266c}",
    "\u{266d}",
    "\u{266e}",
    "\u{266f}",
];

/// Music notes can be split over two tokens, and this is the first of them. OpenAI suppresses it,
/// whisper.cpp does not.
const HALF_A_NOTE: &[u8] = b"\xe2\x99";

/// What the last token of a text is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Last {
    /// There is none.
    #[default]
    Nothing,
    Words,
    /// A timestamp that starts a segment.
    Opening,
    /// A timestamp that ends one.
    Closing,
}

/// How far a text has come. The end token does not count.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Progress {
    pub last: Last,
    /// The last timestamp, in frames. Zero if there is none: words without one in front start with
    /// the window.
    pub time: usize,
    /// The end of the last finished segment, in frames.
    pub finished: Option<usize>,
}

impl Progress {
    /// Adds a word, or the timestamp at `time`.
    pub fn push(&mut self, time: Option<usize>) {
        self.last = match (time, self.last) {
            (None, _) => Last::Words,
            (Some(_), Last::Words) => Last::Closing,
            (Some(_), _) => Last::Opening,
        };
        self.time = time.unwrap_or(self.time);
        if self.last == Last::Closing {
            self.finished = time;
        }
    }
}

/// The rules for one window.
pub(super) struct Rules {
    special: SpecialTokens,
    /// Text tokens that are never chosen.
    suppressed: Vec<u32>,
    /// The token that is a lone space.
    blank: Option<u32>,
    /// The latest timestamp in steps of 20 ms, or `None` to do without timestamps.
    latest_step: Option<usize>,
    /// Frames to the end of the clip.
    remaining: usize,
}

impl Rules {
    pub fn new(vocab: &Vocab, options: &TranscribeOptions, window: Window) -> Self {
        let special = *vocab.special();
        let mut blank = None;
        let mut suppressed = Vec::new();
        // One pass, since looking up each symbol would go through the vocabulary a hundred times.
        for id in 0..special.end_of_text {
            let piece = vocab.piece(id);
            if piece == b" " {
                blank = Some(id);
            } else if options.suppress_non_speech && is_non_speech(piece) {
                suppressed.push(id);
            }
        }
        Self {
            special,
            suppressed,
            blank,
            latest_step: options
                .timestamps
                .then_some(window.encoded / FRAMES_PER_POSITION),
            remaining: window.remaining,
        }
    }

    pub fn end_of_text(&self) -> u32 {
        self.special.end_of_text
    }

    /// The time of a timestamp in frames, or `None` for any other token.
    pub fn time(&self, token: u32) -> Option<usize> {
        token
            .checked_sub(self.special.timestamp_begin)
            .map(|step| index(step) * FRAMES_PER_POSITION)
    }

    /// Whether what follows `time` is too short to hold speech.
    pub fn is_clip_end(&self, time: usize) -> bool {
        time + TOO_SHORT >= self.remaining
    }

    /// Sets the scores of tokens that may not follow a text to negative infinity. Subtracting the
    /// result from a score that is left gives its log-probability.
    ///
    /// Timestamps compete with words as a group: if their probabilities add up to more than that of
    /// the likeliest other token, only they are left. That rule does not count in the result, as
    /// the choice it makes says nothing about how sure the model is of one of them.
    pub fn restrict(&self, isa: Isa, scores: &mut [f32], progress: &Progress) -> Result<f32> {
        let end = index(self.special.end_of_text);
        let (words, times) = scores.split_at_mut(index(self.special.timestamp_begin));
        words[end + 1..].fill(f32::NEG_INFINITY);
        for &id in &self.suppressed {
            words[index(id)] = f32::NEG_INFINITY;
        }

        let mut latest = self.latest_step;
        let mut earliest = progress.time / FRAMES_PER_POSITION;
        match progress.last {
            Last::Nothing => {
                words[end] = f32::NEG_INFINITY;
                if let Some(blank) = self.blank {
                    words[index(blank)] = f32::NEG_INFINITY;
                }
                latest = latest.map(|step| step.min(LATEST_FIRST_STEP));
            }
            // A segment takes time, so that no window ends where it began.
            Last::Words => earliest += 1,
            Last::Opening => latest = None,
            Last::Closing => words[..end].fill(f32::NEG_INFINITY),
        }
        let after = latest.map_or(0, |step| step + 1).min(times.len());
        times[after..].fill(f32::NEG_INFINITY);
        times[..earliest.min(after)].fill(f32::NEG_INFINITY);

        let all_times = isa.log_sum_exp(times);
        let total = isa.log_sum_exp(&[isa.log_sum_exp(words), all_times]);
        if !total.is_finite() {
            return Err(not_numbers());
        }
        let likeliest = words.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if all_times > likeliest {
            words.fill(f32::NEG_INFINITY);
        }
        Ok(total)
    }

    /// Of the tokens that would end the text with the same words and the same advance, leaves only
    /// the likeliest. Otherwise they fill a beam with copies of one text, and end its search.
    pub fn merge_endings(&self, scores: &mut [f32], progress: &Progress) {
        let clip_end = self
            .remaining
            .saturating_sub(TOO_SHORT)
            .div_ceil(FRAMES_PER_POSITION);
        let first = (index(self.special.timestamp_begin) + clip_end).min(scores.len());
        let end = index(self.special.end_of_text);
        let end = match progress.last {
            Last::Nothing | Last::Opening => return,
            // After a finished segment the end token is another matter: it leaves this one to the
            // next window.
            Last::Words => progress.finished.is_none().then_some(end),
            Last::Closing => Some(end),
        };
        let endings = end.into_iter().chain(first..scores.len());
        let Some(best) = endings.reduce(|a, b| if scores[b] > scores[a] { b } else { a }) else {
            return;
        };
        let kept = scores[best];
        if let Some(end) = end {
            scores[end] = f32::NEG_INFINITY;
        }
        scores[first..].fill(f32::NEG_INFINITY);
        scores[best] = kept;
    }
}

fn is_non_speech(piece: &[u8]) -> bool {
    // These two are fine inside a word, but not at the start of one.
    if piece == b" -" || piece == b" '" {
        return true;
    }
    let symbol = piece.strip_prefix(b" ").unwrap_or(piece);
    // Nearly every piece is a word, and needs no search.
    !symbol.first().is_none_or(u8::is_ascii_alphanumeric)
        && (symbol == HALF_A_NOTE || SYMBOLS.iter().any(|known| known.as_bytes() == symbol))
}

pub(super) fn not_numbers() -> Error {
    Error::Model("it gives scores that are not numbers".to_owned())
}

/// Token ids index the scores.
pub(super) fn index(token: u32) -> usize {
    token as usize
}
