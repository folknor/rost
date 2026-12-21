use std::ops::Range;

use rost_vad::{FRAME_SAMPLES, SAMPLE_RATE, cut_point};

use crate::boundary::Boundary;
use crate::job::{Job, Pending};
use crate::join;

// Refresh the tail, usually rolling over at a pause between 6 and 8 s.
// If the worker falls behind, cover the backlog in order, at most 10 s
// per decode. All of this text remains tentative.
const PREFER: usize = 6 * SAMPLE_RATE;
const ROLL: usize = 8 * SAMPLE_RATE;
const LIMIT: usize = 10 * SAMPLE_RATE;

/// Consecutive, disjoint previews of a single growing piece. Keep the text
/// before the window for display only. No agreement test, token alignment
/// or word timing is needed, and a bad guess cannot affect a final.
#[derive(Default)]
pub(super) struct Preview {
    prefix: String,
    tail: String,
    range: Range<usize>,
    pub pending: Option<Pending>,
}

impl Preview {
    /// A cut can leave more than one preview window after it. Keep the
    /// earlier display until all the speech it covered has a replacement.
    pub fn missing(&self, open: usize, through: usize, boundary: &Boundary) -> bool {
        let start = self.range.end.max(open);
        start < through
            && boundary.probabilities
                [(start - open) / FRAME_SAMPLES..(through - open) / FRAME_SAMPLES]
                .iter()
                .any(|&p| boundary.is_speech(p))
    }

    pub fn shown(&self, open: usize) -> Option<(Range<usize>, String)> {
        if self.range.is_empty() {
            return None;
        }
        let mut text = self.prefix.clone();
        join(&mut text, &self.tail);
        Some((open..self.range.end, text))
    }

    pub fn apply(&mut self, job: &Job, text: String) {
        if self.pending.as_ref().is_some_and(|p| p.matches(job)) {
            self.pending = None;
            if job.range.start >= self.range.end {
                join(&mut self.prefix, &self.tail);
            }
            self.tail = text;
            self.range = job.range.clone();
        }
    }

    pub fn job(&mut self, open: usize, audio: &[f32], boundary: &Boundary) -> Option<Job> {
        let frames = &boundary.probabilities;
        let arrived = open + frames.len() * FRAME_SAMPLES;
        if self.pending.is_some() || self.range.end == arrived {
            return None;
        }
        let through = self.range.end.saturating_sub(open) / FRAME_SAMPLES;
        let pause = through >= 3
            && frames[through - 3..through]
                .iter()
                .all(|&p| boundary.is_quiet(p));
        let roll = self.range.len() >= ROLL || (self.range.len() >= PREFER && pause);
        let mut start = if roll {
            self.range.end
        } else {
            self.range.start.max(open)
        };
        let mut from = (start - open) / FRAME_SAMPLES;
        // Never open a new preview on silence alone. A long silent stretch
        // can exceed the limit. Leave a little lead-in for soft beginnings.
        let first = frames[from..].iter().position(|&p| boundary.is_speech(p))?;
        if first >= ROLL / FRAME_SAMPLES {
            from += first - 10;
            start = open + from * FRAME_SAMPLES;
        }
        let mut end = arrived;
        if end - start > LIMIT {
            let window = &frames[from..from + LIMIT / FRAME_SAMPLES];
            let cut = cut_point(window, boundary.threshold, ROLL / FRAME_SAMPLES);
            end = open + (from + cut.at) * FRAME_SAMPLES;
        }
        // Below this the engine has too little audio to give text.
        if end <= self.range.end || end - start < 4 * FRAME_SAMPLES {
            return None;
        }
        Some(Job::request(&mut self.pending, audio, start..end, true))
    }
}
