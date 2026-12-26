//! A segment can close early, with only the end token or a timestamp at the clip end
//! following it. The words can be from the *end* of the recording, timed much too early.
//! Appending a decode from the timestamp would then repeat them. See reference/whisper-omissions.md.

use std::ops::Range;

use super::pause::Power;
use crate::decoding::{DecodedWindow, PairStop, Window};
use crate::error::{Error, Result};
use crate::report::WindowSegment;
use crate::transcript::{fits_speech_rate, join, letters};
use crate::{Frames, Recovery, StopReason};

#[cfg(test)]
mod tests;

const GAP: Frames = Frames::from_secs(3);
const SHORTEST_WINDOW: Frames = Frames::from_secs(9);
const TIMING_SLACK: Frames = Frames::from_secs(1);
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
        // An opening at the clip end can stand in for EOT after an early
        // close. Check the gap from the last segment with words in either case.
        if frames != window.longest_advance() || !complete(decoded.report.stop) {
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
        let power = Power::new(heard);
        if !power.active_from(end + TIMING_SLACK) {
            return None;
        }
        let n = frames.get();
        let left = power.quietest(n / 3..2 * n / 3, false)?;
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
        halves: Result<[DecodedWindow; 2], PairStop>,
    ) -> Result<()> {
        decoded.report.recovery = match halves {
            Ok([left, right]) => {
                decoded.report.fallbacks += left.report.fallbacks + right.report.fallbacks;
                self.replace(&mut decoded.segments, left, right)
            }
            Err(PairStop::Rejected { fallbacks }) => {
                decoded.report.fallbacks += fallbacks;
                Recovery::UncredibleHalf
            }
            Err(PairStop::Shared(error)) => unexpected(&error)?,
            Err(PairStop::Left(error)) => failure(false, &error)?,
            Err(PairStop::Right(error)) => failure(true, &error)?,
        };
        Ok(())
    }

    fn replace(
        self,
        original: &mut Vec<WindowSegment>,
        left: DecodedWindow,
        right: DecodedWindow,
    ) -> Recovery {
        let mut replacement = left.segments;
        replacement.extend(right.segments.into_iter().map(|s| s.delayed(self.left)));
        let outcome = recovers(original, &replacement);
        if outcome == Recovery::Accepted {
            *original = replacement;
        }
        outcome
    }
}

/// The original text is already there, so an extra attempt that goes wrong must
/// never cost it. Only a caller who asked to stop gets an error.
fn failure(right_half: bool, error: &Error) -> Result<Recovery> {
    Ok(match *error {
        Error::NonFiniteAudio => Recovery::EncodingFailed { right_half },
        Error::NonFiniteProjection => Recovery::ProjectionFailed { right_half },
        Error::NoSpeechScores { window_start } => Recovery::NoSpeechFailed {
            right_half,
            window_start,
        },
        Error::Scores {
            window_start,
            step,
            row,
        } => Recovery::RankingFailed {
            right_half,
            window_start,
            step,
            row,
        },
        Error::SamplingScores {
            window_start,
            step,
            row,
            attempt,
            temperature,
        } => Recovery::SamplingFailed {
            right_half,
            window_start,
            step,
            row,
            attempt,
            temperature,
        },
        Error::Cancelled
        | Error::Io { .. }
        | Error::ModelFile { .. }
        | Error::UnknownLanguage(_)
        | Error::Options(_)
        | Error::Threads { .. } => return unexpected(error),
    })
}

/// What should not happen this late. The report is `Copy`, so it can only name the kind.
fn unexpected(error: &Error) -> Result<Recovery> {
    let cause = match error {
        Error::Cancelled => return Err(Error::Cancelled),
        Error::NonFiniteAudio
        | Error::NonFiniteProjection
        | Error::NoSpeechScores { .. }
        | Error::Scores { .. }
        | Error::SamplingScores { .. } => "scores",
        Error::Io { .. } | Error::ModelFile { .. } => "model file",
        Error::UnknownLanguage(_) | Error::Options(_) => "options",
        Error::Threads { .. } => "threads",
    };
    Ok(Recovery::Unexpected { cause })
}

/// A full advance alone is insufficient. An unclosed first segment gets the
/// whole span even when search was interrupted.
fn complete(stop: StopReason) -> bool {
    match stop {
        StopReason::EndToken | StopReason::ClipEnd => true,
        StopReason::Repetition | StopReason::ContextLimit | StopReason::TokenLimit => false,
    }
}

/// A speculative replacement needs two complete, confident pieces. Even a confident loop
/// can run far beyond plausible speech speed.
pub(super) fn credible(piece: &DecodedWindow, frames: Frames) -> bool {
    if !complete(piece.report.stop) {
        return false;
    }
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
