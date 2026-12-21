use std::ops::Range;

use super::inputs::Inputs;
use super::job::{Guess, Job, Pending, Request};
use crate::segmentation::Boundary;
use crate::transcribe::join;
use crate::vad::Frames;

/// What is on screen, and the piece that will replace it at a cut.
#[derive(Clone)]
pub(super) struct Shown {
    pub piece_start: usize,
    pub range: Range<usize>,
    pub text: String,
}

/// Consecutive, disjoint previews of a single growing piece. Keep the text
/// before the window for display only. Scheduling follows the latest
/// decode, even while the reader still sees an earlier version.
#[derive(Default)]
pub(super) struct Preview {
    prefix: String,
    prefix_range: Range<usize>,
    tail: String,
    draft: Vec<u32>,
    visible: String,
    // Coverage includes decodes that returned no text.
    visible_end: usize,
    range: Range<usize>,
    pending: Option<Pending>,
}

/// Fast guesses wait for a second reading until this much more was heard.
const LONGEST_WAIT: Frames = Frames::new(8);

impl Preview {
    /// A cut can leave more than one preview window after it. Keep the
    /// earlier display until all the speech it covered has a replacement.
    pub fn missing(&self, through: usize, boundary: &Boundary) -> bool {
        boundary.has_speech(&(self.visible_end..through))
    }

    pub fn shown(&self, piece_start: usize) -> Option<Shown> {
        if self.prefix.is_empty() && self.visible.is_empty() {
            return None;
        }
        let mut text = self.prefix.clone();
        join(&mut text, &self.visible);
        // A window can skip silence. Its start stays fixed across corrections.
        let mut range = self.prefix_range.clone();
        if !self.visible.is_empty() {
            if self.prefix.is_empty() {
                range.start = self.range.start;
            }
            range.end = self.visible_end;
        }
        Some(Shown {
            piece_start,
            range,
            text,
        })
    }

    pub fn revoke(&mut self) {
        self.pending = None;
    }

    pub fn matches(&self, request: &Request) -> bool {
        self.pending.as_ref().is_some_and(|p| p.matches(request))
    }

    pub fn complete(&mut self, range: Range<usize>, guess: Option<Guess>) {
        if let Some(mut pending) = self.pending.take() {
            pending.complete();
        }
        // A failed preview leaves the window eligible for another search.
        let Some(Guess { text, tokens }) = guess else {
            return;
        };
        self.draft = tokens;
        let roll = range.start >= self.range.end;
        if roll && !self.tail.is_empty() {
            if self.prefix.is_empty() {
                self.prefix_range.start = self.range.start;
            }
            join(&mut self.prefix, &self.tail);
            self.prefix_range.end = self.range.end;
        }
        // Fast jobs can replace a sentence every frame. Prefer a
        // complete guess that survived one more decode. Never hold a
        // correction beyond the first result eight frames later,
        // or wait for agreement on a slow worker or across a roll.
        if roll || range.end - self.visible_end >= LONGEST_WAIT.samples() || text == self.visible {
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

    pub fn job(&mut self, inputs: &mut Inputs, boundary: &Boundary) -> Option<Job> {
        if self.pending.is_some() {
            return None;
        }
        let range = boundary.preview(&self.range)?;
        let clip = inputs.preview(boundary, &range);
        // Only verify the last accepted preview of this same window.
        let draft = if range.start == self.range.start {
            self.draft.clone()
        } else {
            Vec::new()
        };
        let (pending, request) = Request::new(range, clip);
        self.pending = Some(pending);
        Some(Job::Preview { request, draft })
    }
}
