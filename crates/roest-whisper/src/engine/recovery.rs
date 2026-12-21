//! A closing timestamp followed by the end token can leave seconds of speech unaccounted
//! for. The words can even be from the *end* of the recording, timed much too early.
//! Appending a decode from the timestamp would then repeat them. See reference/whisper-omissions.md.

use crate::decoding::{DecodedWindow, Window};
use crate::error::{Error, Result};
use crate::transcript::{Segment, Work};
use crate::{
    FRAMES_PER_SECOND, MAX_LETTERS_PER_SECOND, Recovery, SAMPLES_PER_FRAME, frame_time, time_frame,
};

#[cfg(test)]
mod tests;

const GAP: usize = 300; // Three seconds in mel frames.
const TIMING_SLACK: usize = FRAMES_PER_SECOND;
const PAUSE_HALF_WIDTH: usize = FRAMES_PER_SECOND / 10;
const MIN_ACTIVITY_CONTRAST: f32 = 16.0;
const MAX_ACTIVITY_ATTENUATION: f32 = 100.0;
const MIN_PAUSE_ATTENUATION: f32 = 10.0;
const MIN_LOGPROB: f32 = -0.5;
const MIN_ADDED_WORDS: usize = 3;
const MAX_MISSING_WORDS: usize = 2;
const REPEATED_WORD_SPAN: usize = 8;

/// Try two disjoint pieces once. Neither can itself retry or move the next window.
pub(super) fn retry(
    decoded: &mut DecodedWindow,
    window: Window,
    samples: &[f32],
    work: &mut Work,
    decode: impl FnMut(usize, usize) -> Result<(DecodedWindow, DecodedWindow, usize)>,
) -> Result<Recovery> {
    if decoded.advance != window.longest_advance()
        || decoded.report.stop != crate::StopReason::EndToken
    {
        return Ok(Recovery::NotAttempted);
    }
    let start = window.start * SAMPLES_PER_FRAME;
    let end = start + decoded.advance * SAMPLES_PER_FRAME;
    split(&mut decoded.segments, &samples[start..end], work, decode)
}

fn split(
    original: &mut Vec<Segment>,
    samples: &[f32],
    work: &mut Work,
    mut decode: impl FnMut(usize, usize) -> Result<(DecodedWindow, DecodedWindow, usize)>,
) -> Result<Recovery> {
    let frames = samples.len() / SAMPLES_PER_FRAME;
    let Some(last) = original.last() else {
        return Ok(Recovery::NotAttempted);
    };
    let Some(end) = time_frame(last.end) else {
        return Ok(Recovery::NotAttempted);
    };
    // Short gaps also occur when the model heard the ending. On npsc-long the
    // small model left 1.04 s. Splitting at a pause lost 29 consecutive words
    // in the middle even though both pieces passed credible(). Keep the gap
    // and word checks independent. See reference/whisper-omissions.md.
    if frames < 3 * GAP || frames.saturating_sub(end) < GAP {
        return Ok(Recovery::NotAttempted);
    }
    let Some(cut) = pause(samples, end) else {
        return Ok(Recovery::NotAttempted);
    };
    let (left, right, fallbacks) = match decode(cut, frames - cut) {
        Ok(pair) => pair,
        Err(Error::Cancelled) => return Err(Error::Cancelled),
        Err(_) => {
            work.recovery_failures += 1;
            return Ok(Recovery::DecodeFailed);
        }
    };
    work.recovery_halves += 2;
    work.fallbacks += fallbacks;
    if !credible(&left, cut) || !credible(&right, frames - cut) {
        return Ok(Recovery::UncredibleHalf);
    }
    let mut replacement = left.segments;
    let offset = frame_time(cut);
    replacement.extend(right.segments.into_iter().map(|mut segment| {
        segment.start += offset;
        segment.end += offset;
        segment
    }));
    let outcome = recovers(original, &replacement);
    if outcome == Recovery::Accepted {
        *original = replacement;
    }
    Ok(outcome)
}

/// Look for modulated sound well past the timestamp, allowing a second for timing error.
/// Compare powers within this window so microphone gain does not decide. A steady fan can
/// be loud and a quiet room can have variation. Require both level and contrast.
fn pause(samples: &[f32], end: usize) -> Option<usize> {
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
    if !active(&power[end + TIMING_SLACK..]) {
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
    .then_some(cut)
}

/// Tenth and ninetieth percentiles, insensitive to an isolated click.
fn levels(power: &[f32]) -> (f32, f32) {
    let mut sorted = power.to_vec();
    sorted.sort_unstable_by(f32::total_cmp);
    (sorted[power.len() / 10], sorted[9 * power.len() / 10])
}

/// A speculative replacement needs two complete, confident pieces. Even a confident loop
/// can run far beyond plausible speech speed.
fn credible(piece: &DecodedWindow, frames: usize) -> bool {
    let Some(last) = piece.segments.last() else {
        return false;
    };
    let letters = piece
        .segments
        .iter()
        .flat_map(|s| s.text.chars())
        .filter(|c| c.is_alphanumeric())
        .count();
    piece.advance == frames
        && time_frame(last.end)
            .and_then(|end| frames.checked_sub(end))
            .is_some_and(|gap| gap < GAP)
        && last.avg_logprob >= MIN_LOGPROB
        && letters > 0
        && letters * FRAMES_PER_SECOND <= frames * MAX_LETTERS_PER_SECOND
}

fn words(segments: &[Segment]) -> Vec<String> {
    segments
        .iter()
        .flat_map(|s| s.text.split(|c: char| !c.is_alphanumeric()))
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// Require more words and substantial agreement. Decline a retry with a long
/// repeated passage, even across the cut. Never remove repetitions from the original.
fn recovers(original: &[Segment], replacement: &[Segment]) -> Recovery {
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
