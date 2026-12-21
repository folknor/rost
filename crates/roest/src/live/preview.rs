use std::ops::Range;

use crate::live::job::{Inputs, Job, Pending};
use crate::segmentation::Boundary;
use crate::transcribe::join;
use crate::vad::FRAME_SAMPLES;

/// Consecutive, disjoint previews of a single growing piece. Keep the text
/// before the window for display only. Scheduling follows the latest
/// decode, even while the reader still sees an earlier version.
#[derive(Default)]
pub(super) struct Preview {
    prefix: String,
    prefix_end: usize,
    tail: String,
    draft: Vec<u32>,
    visible: String,
    // Coverage includes decodes that returned no text.
    visible_end: usize,
    range: Range<usize>,
    pub pending: Option<Pending>,
}

impl Preview {
    /// A cut can leave more than one preview window after it. Keep the
    /// earlier display until all the speech it covered has a replacement.
    pub fn missing(&self, through: usize, boundary: &Boundary) -> bool {
        boundary.has_speech(&(self.visible_end..through))
    }

    pub fn shown(&self, open: usize) -> Option<(Range<usize>, String)> {
        if self.prefix.is_empty() && self.visible.is_empty() {
            return None;
        }
        let mut text = self.prefix.clone();
        join(&mut text, &self.visible);
        let end = if self.visible.is_empty() {
            self.prefix_end
        } else {
            self.visible_end
        };
        Some((open..end, text))
    }

    /// `text` is what to show for the transcript, which still supplies the
    /// tokens the next preview of the same window checks.
    pub fn apply(&mut self, job: &Job, transcript: &roest_whisper::Transcript, text: String) {
        if self.pending.as_ref().is_some_and(|p| p.matches(job)) {
            self.pending = None;
            self.draft.clone_from(&transcript.preview_tokens);
            let range = job.range();
            let roll = range.start >= self.range.end;
            if roll && !self.tail.is_empty() {
                join(&mut self.prefix, &self.tail);
                self.prefix_end = self.range.end;
            }
            // Fast jobs can replace a sentence every frame. Prefer a
            // complete guess that survived one more decode. Never hold a
            // correction beyond the first result eight frames later,
            // or wait for agreement on a slow worker or across a roll.
            if roll || range.end - self.visible_end >= 8 * FRAME_SAMPLES || text == self.visible {
                self.visible.clone_from(&text);
                self.visible_end = range.end;
            } else if !self.tail.is_empty()
                && text
                    .strip_prefix(&self.tail)
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with(char::is_whitespace))
            {
                self.visible.clone_from(&self.tail);
                self.visible_end = self.range.end;
            }
            self.tail = text;
            self.range = range;
        }
    }

    pub fn job(&mut self, inputs: &mut Inputs, boundary: &Boundary) -> Option<Job> {
        if self.pending.is_some() {
            return None;
        }
        let range = boundary.preview(&self.range)?;
        let start = range.start;
        let input = if start == boundary.open() {
            &mut inputs.piece
        } else {
            &mut inputs.tail
        };
        let mut job = Job::request(&mut self.pending, input, boundary.audio(), range, true);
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
