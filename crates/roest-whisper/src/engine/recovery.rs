//! A closing timestamp followed by the end token can leave seconds of speech unaccounted
//! for. The words can even be from the *end* of the recording, timed much too early.
//! Appending a decode from the timestamp would then repeat them. See reference/whisper-omissions.md.

use std::ops::Range;

use crate::decoding::{DecodedWindow, Window};
use crate::error::{Error, Result};
use crate::report::WindowSegment;
use crate::transcript::{fits_speech_rate, join, letters};
use crate::{FRAMES_PER_SECOND, Frames, Recovery, SAMPLES_PER_FRAME};

#[cfg(test)]
mod tests;

const GAP: Frames = Frames::from_secs(3);
const SHORTEST_WINDOW: Frames = Frames::from_secs(9);
const TIMING_SLACK: Frames = Frames::from_secs(1);
/// In frames: 100 ms.
const PAUSE_HALF_WIDTH: usize = FRAMES_PER_SECOND / 10;
const MIN_ACTIVITY_CONTRAST: f32 = 16.0;
const MAX_ACTIVITY_ATTENUATION: f32 = 100.0;
const MIN_PAUSE_ATTENUATION: f32 = 10.0;
const MIN_LOGPROB: f32 = -0.5;
const MIN_ADDED_WORDS: usize = 3;
const MAX_MISSING_WORDS: usize = 2;
const REPEATED_WORD_SPAN: usize = 8;

/// Two disjoint parts of a window, to be tried once. Neither can itself retry or move the next
/// window. Together they are as long as the window's advance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Split {
    left: Frames,
    right: Frames,
}

impl Split {
    /// Where to split `window` of the clip `samples`, if its text seems to have missed speech.
    pub fn find(decoded: &DecodedWindow, window: Window, samples: &[f32]) -> Option<Self> {
        let frames = decoded.advance;
        if frames != window.longest_advance() || decoded.report.stop != crate::StopReason::EndToken
        {
            return None;
        }
        let end = decoded.segments.last()?.end;
        // Short gaps also occur when the model heard the ending. On npsc-long the
        // small model left 1.04 s. Splitting at a pause lost 29 consecutive words
        // in the middle even though both pieces passed credible(). Keep the gap
        // and word checks independent. See reference/whisper-omissions.md.
        if frames < SHORTEST_WINDOW || frames.saturating_sub(end) < GAP {
            return None;
        }
        let heard = &samples[window.start.samples()..][..frames.samples()];
        let left = pause(heard, end)?;
        Some(Self {
            left,
            right: frames - left,
        })
    }

    /// The parts on the clock of the clip, for a window that starts at `start`.
    pub fn parts(self, start: Frames) -> [Range<Frames>; 2] {
        let middle = start + self.left;
        [start..middle, middle..middle + self.right]
    }

    /// Judge what the two parts gave, and take their text if it is better. Whatever goes wrong
    /// leaves the original as it was, but a caller who asked to stop is obeyed.
    pub fn settle(
        self,
        decoded: &mut DecodedWindow,
        halves: Result<[DecodedWindow; 2]>,
    ) -> Result<()> {
        decoded.report.recovery = match halves {
            Ok([left, right]) => {
                decoded.report.fallbacks += left.report.fallbacks + right.report.fallbacks;
                self.replace(&mut decoded.segments, left, right)
            }
            Err(Error::Cancelled) => return Err(Error::Cancelled),
            Err(_) => Recovery::DecodeFailed,
        };
        Ok(())
    }

    fn replace(
        self,
        original: &mut Vec<WindowSegment>,
        left: DecodedWindow,
        right: DecodedWindow,
    ) -> Recovery {
        if !credible(&left, self.left) || !credible(&right, self.right) {
            return Recovery::UncredibleHalf;
        }
        let mut replacement = left.segments;
        replacement.extend(right.segments.into_iter().map(|s| s.delayed(self.left)));
        let outcome = recovers(original, &replacement);
        if outcome == Recovery::Accepted {
            *original = replacement;
        }
        outcome
    }
}

/// Look for modulated sound well past the timestamp, allowing a second for timing error.
/// Compare powers within this window so microphone gain does not decide. A steady fan can
/// be loud and a quiet room can have variation. Require both level and contrast.
fn pause(samples: &[f32], end: Frames) -> Option<Frames> {
    // At most one 30 s window (3000 powers). Sort each range for its own percentiles
    // and sum each candidate afresh so rounding in a running sum cannot move the cut.
    let power: Vec<f32> = samples
        .as_chunks::<SAMPLES_PER_FRAME>()
        .0
        .iter()
        .map(|row| row.iter().filter(|x| x.is_finite()).map(|x| x * x).sum())
        .collect();
    let frames = power.len();
    let loud = levels(&power).1;
    let active = |part: &[f32]| {
        let (low, high) = levels(part);
        high > low * MIN_ACTIVITY_CONTRAST && high * MAX_ACTIVITY_ATTENUATION >= loud
    };
    if !active(&power[(end + TIMING_SLACK).get()..]) {
        return None;
    }

    // Quietest 200 ms in the middle third. Both pieces must contain activity and the
    // pause must be at least 10 dB down from the louder frames.
    let energy = |i: usize| {
        power[i - PAUSE_HALF_WIDTH..i + PAUSE_HALF_WIDTH]
            .iter()
            .sum::<f32>()
    };
    let cut = (frames / 3..2 * frames / 3).min_by_key(|&i| energy(i).to_bits())?;
    (energy(cut) / (2 * PAUSE_HALF_WIDTH) as f32 <= loud / MIN_PAUSE_ATTENUATION
        && active(&power[..cut])
        && active(&power[cut..]))
    .then_some(Frames::new(cut))
}

/// Tenth and ninetieth percentiles, insensitive to an isolated click.
fn levels(power: &[f32]) -> (f32, f32) {
    let mut sorted = power.to_vec();
    sorted.sort_unstable_by(f32::total_cmp);
    (sorted[power.len() / 10], sorted[9 * power.len() / 10])
}

/// A speculative replacement needs two complete, confident pieces. Even a confident loop
/// can run far beyond plausible speech speed.
fn credible(piece: &DecodedWindow, frames: Frames) -> bool {
    let Some(last) = piece.segments.last() else {
        return false;
    };
    let text = text(&piece.segments);
    piece.advance == frames
        && last.end <= frames
        && frames - last.end < GAP
        && last.avg_logprob >= MIN_LOGPROB
        && letters(&text) > 0
        && fits_speech_rate(&text, frames.samples())
}

fn text(segments: &[WindowSegment]) -> String {
    join(segments.iter().map(|s| s.text.as_str()))
}

/// The words of the text the caller would get. A word can go on in the next segment, so they
/// cannot be counted segment by segment.
fn words(segments: &[WindowSegment]) -> Vec<String> {
    text(segments)
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// Require more words and substantial agreement. Decline a retry with a long
/// repeated passage, even across the cut. Never remove repetitions from the original.
fn recovers(original: &[WindowSegment], replacement: &[WindowSegment]) -> Recovery {
    let before = words(original);
    let after = words(replacement);
    if before.is_empty() || after.len() < before.len() + MIN_ADDED_WORDS {
        return Recovery::InsufficientNewWords;
    }
    for (i, span) in after.windows(REPEATED_WORD_SPAN).enumerate() {
        if after[i + REPEATED_WORD_SPAN..]
            .windows(REPEATED_WORD_SPAN)
            .any(|next| next == span)
        {
            return Recovery::RepeatedPassage;
        }
    }
    if retains(&before, &after) {
        Recovery::Accepted
    } else {
        Recovery::MissingOriginalWords
    }
}

/// The longest common subsequence must account for at least half the old words and
/// miss at most two. Allow small changes in spelling. Matching letters instead let
/// unrelated words stand in for a whole missing phrase.
fn retains(before: &[String], after: &[String]) -> bool {
    let mut lengths = vec![0; before.len() + 1];
    for word in after {
        let mut previous = 0;
        for (i, old) in before.iter().enumerate() {
            let length = if old == word {
                previous + 1
            } else {
                lengths[i].max(lengths[i + 1])
            };
            previous = std::mem::replace(&mut lengths[i + 1], length);
        }
    }
    let kept = lengths[before.len()];
    kept * 2 >= before.len() && before.len() - kept <= MAX_MISSING_WORDS
}
