use std::ops::Range;

use rost_vad::{FRAME_SAMPLES, SAMPLE_RATE, cut_point};

use crate::boundary::Boundary;
use crate::job::{Inputs, Job, Pending};
use crate::join;

// Refresh the tail, usually rolling over at a pause between 6 and 8 s.
// If the worker falls behind, cover the backlog in order, at most 10 s
// per decode. All of this text remains tentative.
const PREFER: usize = 6 * SAMPLE_RATE;
const ROLL: usize = 8 * SAMPLE_RATE;
const LIMIT: usize = 10 * SAMPLE_RATE;

/// Consecutive, disjoint previews of a single growing piece. Keep the text
/// before the window for display only. Scheduling follows the latest
/// decode, even while the reader still sees an earlier version.
#[derive(Default)]
pub(super) struct Preview {
    prefix: String,
    tail: String,
    draft: Vec<u32>,
    visible: String,
    visible_end: usize,
    range: Range<usize>,
    pub pending: Option<Pending>,
}

impl Preview {
    /// A cut can leave more than one preview window after it. Keep the
    /// earlier display until all the speech it covered has a replacement.
    pub fn missing(&self, open: usize, through: usize, boundary: &Boundary) -> bool {
        let start = self.visible_end.max(open);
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
        join(&mut text, &self.visible);
        Some((open..self.visible_end, text))
    }

    pub fn apply(&mut self, job: &Job, transcript: &rost_whisper::Transcript) {
        if self.pending.as_ref().is_some_and(|p| p.matches(job)) {
            self.pending = None;
            let text = transcript.text();
            self.draft.clone_from(&transcript.preview_tokens);
            let roll = job.range.start >= self.range.end;
            if roll {
                join(&mut self.prefix, &self.tail);
            }
            // Fast jobs can replace a sentence every 32 ms. Prefer a
            // complete guess that survived one more decode. Never hold a
            // correction beyond the first result 256 ms of audio later,
            // or wait for agreement on a slow worker or across a roll.
            if roll || job.range.end - self.visible_end >= 8 * FRAME_SAMPLES || text == self.visible
            {
                self.visible.clone_from(&text);
                self.visible_end = job.range.end;
            } else if !self.tail.is_empty()
                && text
                    .strip_prefix(&self.tail)
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with(char::is_whitespace))
            {
                self.visible.clone_from(&self.tail);
                self.visible_end = self.range.end;
            }
            self.tail = text;
            self.range = job.range.clone();
        }
    }

    pub fn job(
        &mut self,
        open: usize,
        audio: &[f32],
        inputs: &mut Inputs,
        boundary: &Boundary,
    ) -> Option<Job> {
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
        let input = if start == open {
            &mut inputs.piece
        } else {
            &mut inputs.tail
        };
        let mut job = Job::request(&mut self.pending, input, audio, start..end, true);
        // Only verify the last accepted preview of this same window.
        // Rolling the display never supplies a prefix for a new window.
        if start == self.range.start {
            job.draft.clone_from(&self.draft);
        } else {
            self.draft.clear();
        }
        Some(job)
    }
}
