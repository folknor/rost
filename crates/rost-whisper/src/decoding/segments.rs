//! From the tokens of a window to its segments.

use std::time::Duration;

use super::Window;
use super::rules::{Last, Progress, Rules};
use crate::transcript::Segment;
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
    rules: &Rules,
    vocab: &Vocab,
    window: Window,
    describe: impl Fn(Duration, Duration, String) -> Segment,
) -> (Vec<Segment>, usize) {
    let whole = window.longest_advance();
    let mut segments = Vec::new();
    let mut add = |start: usize, end: usize, text: String| {
        if !text.trim().is_empty() {
            let time = |frames: usize| Duration::from_millis(10 * frames.min(whole) as u64);
            segments.push(describe(time(start), time(end), text));
        }
    };

    let mut progress = Progress::default();
    let mut words = Vec::new();
    for &token in tokens {
        let start = progress.time;
        let time = rules.time(token);
        progress.push(time);
        if time.is_none() {
            words.push(token);
        }
        if progress.last == Last::Closing {
            add(start, progress.time, vocab.text(&words));
            words.clear();
        }
    }
    let advance = match progress.finished {
        Some(end) if progress.last != Last::Closing && !rules.is_clip_end(progress.time) => end,
        _ => {
            // A limit can stop the text in the middle of a character.
            let text = vocab.text(&words);
            let text = text.trim_end_matches(char::REPLACEMENT_CHARACTER);
            add(progress.time, whole, text.to_owned());
            whole
        }
    };
    (segments, advance)
}
