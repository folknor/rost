//! From the tokens of a window to its segments.

use super::Window;
use crate::Frames;
use crate::report::WindowSegment;
use crate::token_model::scoring::{Last, Progress};
use crate::vocab::Vocab;

/// The segments in `tokens`, which must not include the end token, and how far the window moves the
/// clip on. `describe` makes a segment from its start, its end and its text.
///
/// A segment that was begun after a finished one, but not finished itself, is left out: the next
/// window starts where the finished one ends, and decodes it again. There is always enough audio
/// left for that, since a timestamp close to the clip end or planned cut ends the text. If it
/// starts a segment, there is nothing to decode again, and the whole window is done.
pub(crate) fn cut(
    tokens: &[u32],
    vocab: &Vocab,
    window: Window,
    describe: impl Fn(Frames, Frames, String) -> WindowSegment,
) -> (Vec<WindowSegment>, Frames) {
    let mut spans = Vec::new();
    let (bytes, advance) = collect(tokens, vocab, window, |start, end, until| {
        spans.push((start, end, until));
    });

    // A character belongs to the segment with its first byte. Carry whitespace-only
    // spans forward to the next word, or back to the last one at the end of a window.
    let mut chars = characters(&bytes).peekable();
    let mut segments = Vec::new();
    let mut text = String::new();
    for (start, end, until) in spans {
        let mut has_words = false;
        while let Some((_, ch)) = chars.next_if(|&(at, _)| at < until) {
            has_words |= !ch.is_whitespace();
            text.push(ch);
        }
        if has_words {
            segments.push(describe(start, end, std::mem::take(&mut text)));
        }
    }
    if let Some(last) = segments.last_mut() {
        last.text.push_str(&text);
    }
    (segments, advance)
}

/// Rank only the text that would survive the cut, even when the last words are
/// left for the next window.
pub(super) fn has_words(tokens: &[u32], vocab: &Vocab, window: Window) -> bool {
    let (bytes, _) = collect(tokens, vocab, window, |_, _, _| {});
    characters(&bytes).any(|(_, ch)| !ch.is_whitespace())
}

/// Collect the bytes kept in this window. Each span ends at an exclusive byte offset.
fn collect(
    tokens: &[u32],
    vocab: &Vocab,
    window: Window,
    mut span: impl FnMut(Frames, Frames, usize),
) -> (Vec<u8>, Frames) {
    let whole = window.longest_advance();
    let mut progress = Progress::default();
    let mut bytes = Vec::new();
    let mut finished = 0;
    for &token in tokens {
        let start = progress.time.frames();
        progress.push(vocab.special().classify(token));
        match progress.last {
            Last::Words => bytes.extend_from_slice(vocab.piece(token)),
            Last::Closing => {
                finished = bytes.len();
                span(
                    start.min(whole),
                    progress.time.frames().min(whole),
                    finished,
                );
            }
            Last::Opening | Last::Nothing => {}
        }
    }
    if let Some(end) = progress.finished
        && progress.last != Last::Closing
        && !window.is_clip_end(progress.time)
    {
        bytes.truncate(finished);
        return (bytes, end.frames());
    }
    if progress.last == Last::Words {
        span(progress.time.frames().min(whole), whole, bytes.len());
    }
    (bytes, whole)
}

/// Lossy UTF-8 with original byte offsets. Drop only an incomplete final character.
/// A malformed sequence and a literal replacement character both remain visible.
fn characters(bytes: &[u8]) -> impl Iterator<Item = (usize, char)> {
    let mut offset = 0;
    bytes.utf8_chunks().flat_map(move |chunk| {
        let start = offset;
        let invalid = chunk.invalid();
        let at = start + chunk.valid().len();
        offset = at + invalid.len();
        let replace = !invalid.is_empty()
            && (offset < bytes.len()
                || str::from_utf8(invalid).is_err_and(|error| error.error_len().is_some()));
        chunk
            .valid()
            .char_indices()
            .map(move |(i, ch)| (start + i, ch))
            .chain(replace.then_some((at, char::REPLACEMENT_CHARACTER)))
    })
}
