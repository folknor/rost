//! From the tokens of a window to its segments.

use super::Window;
use crate::Frames;
use crate::token_model::scoring::{Last, Progress};
use crate::transcript::WindowSegment;
use crate::vocab::Vocab;

/// The segments in `tokens`, which must not include the end token, and how far the window moves the
/// clip on. `describe` makes a segment from its start, its end and its text.
///
/// A segment that was begun after a finished one, but not finished itself, is left out: the next
/// window starts where the finished one ends, and decodes it again. There is always enough audio
/// left for that, since a timestamp close to the end of the clip ends the text. If that timestamp
/// starts a segment, there is nothing to decode again, and the whole window is done.
pub(super) fn cut(
    tokens: &[u32],
    vocab: &Vocab,
    window: Window,
    describe: impl Fn(Frames, Frames, String) -> WindowSegment,
) -> (Vec<WindowSegment>, Frames) {
    let whole = window.longest_advance();
    let mut segments = Vec::new();
    let mut add = |start: Frames, end: Frames, text: String| {
        if !text.trim().is_empty() {
            segments.push(describe(start.min(whole), end.min(whole), text));
        }
    };

    let mut progress = Progress::default();
    let mut words = Vec::new();
    for &token in tokens {
        let start = progress.time.frames();
        progress.push(vocab.special().classify(token));
        if progress.last == Last::Words {
            words.push(token);
        }
        if progress.last == Last::Closing {
            add(start, progress.time.frames(), vocab.text(&words));
            words.clear();
        }
    }
    let advance = match progress.finished {
        Some(end) if progress.last != Last::Closing && !window.is_clip_end(progress.time) => {
            end.frames()
        }
        _ => {
            // A limit can stop the text in the middle of a character.
            let text = vocab.text(&words);
            let text = text.trim_end_matches(char::REPLACEMENT_CHARACTER);
            add(progress.time.frames(), whole, text.to_owned());
            whole
        }
    };
    (segments, advance)
}
