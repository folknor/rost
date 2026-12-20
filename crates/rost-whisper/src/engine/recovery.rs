//! A closing timestamp followed by the end token can leave seconds of speech unaccounted
//! for. The words can even be from the *end* of the recording, timed much too early.
//! Appending a decode from the timestamp would then repeat them. See reference/whisper-omissions.md.

use std::time::Duration;

use crate::SAMPLES_PER_FRAME;
use crate::decoding::DecodedWindow;
use crate::error::Result;
use crate::transcript::Segment;

#[cfg(test)]
mod tests;

const GAP: usize = 300; // Three seconds in mel frames.

/// Try two disjoint pieces once. Neither can itself retry or move the next window.
pub(super) fn retry(
    original: &mut Vec<Segment>,
    samples: &[f32],
    mut decode: impl FnMut(usize, usize) -> Result<DecodedWindow>,
) -> Result<()> {
    let frames = samples.len() / SAMPLES_PER_FRAME;
    let Some(last) = original.last() else {
        return Ok(());
    };
    let end = frame(last.end);
    // Short gaps also occur when the model heard the ending. On npsc-long the
    // small model left 1.04 s. Splitting at a pause lost 29 consecutive words
    // in the middle even though both pieces passed credible(). Keep the gap
    // and word checks independent. See reference/whisper-omissions.md.
    if frames < 3 * GAP || frames - end < GAP {
        return Ok(());
    }
    let Some(cut) = pause(samples, end) else {
        return Ok(());
    };
    let left = decode(0, cut)?;
    if !credible(&left, cut) {
        return Ok(());
    }
    let right = decode(cut, frames - cut)?;
    if !credible(&right, frames - cut) {
        return Ok(());
    }
    let mut replacement = left.segments;
    let offset = Duration::from_millis(cut as u64 * 10);
    replacement.extend(right.segments.into_iter().map(|mut segment| {
        segment.start += offset;
        segment.end += offset;
        segment
    }));
    if recovers(original, &replacement) {
        *original = replacement;
    }
    Ok(())
}

fn frame(time: Duration) -> usize {
    usize::try_from(time.as_millis() / 10).expect("within one window")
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
        high > low * 16.0 && high * 100.0 >= loud
    };
    if !active(&power[end + 100..]) {
        return None;
    }

    // Quietest 200 ms in the middle third. Both pieces must contain activity and the
    // pause must be at least 10 dB down from the louder frames.
    let energy = |i: usize| power[i - 10..i + 10].iter().sum::<f32>();
    let cut = (frames / 3..2 * frames / 3).min_by_key(|&i| energy(i).to_bits())?;
    (energy(cut) / 20.0 <= loud / 10.0 && active(&power[..cut]) && active(&power[cut..]))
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
        && frames - frame(last.end) < GAP
        && last.avg_logprob >= -0.5
        && letters > 0
        && letters * 100 <= frames * 20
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
fn recovers(original: &[Segment], replacement: &[Segment]) -> bool {
    let before = words(original);
    let after = words(replacement);
    if before.is_empty() || after.len() < before.len() + 3 {
        return false;
    }
    const SPAN: usize = 8;
    for (i, span) in after.windows(SPAN).enumerate() {
        if after[i + SPAN..].windows(SPAN).any(|next| next == span) {
            return false;
        }
    }
    retains(&before, &after)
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
    kept * 2 >= before.len() && before.len() - kept <= 2
}
