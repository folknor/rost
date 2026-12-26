use std::ops::Range;

use super::inputs::Inputs;
use super::job::{Job, JobInfo, Pending, Request};
use crate::segmentation::Boundary;
use crate::transcribe::join;
use crate::vad::Frames;

/// Consecutive, disjoint previews of a single growing piece. Keep the text
/// before the window for display only. Scheduling follows the latest
/// decode, even while the reader still sees an earlier version.
#[derive(Default)]
pub(super) struct Preview {
    prefix: String,
    /// Where in `prefix` a window was passed over, as byte offsets in order.
    gaps: Vec<usize>,
    prefix_range: Range<usize>,
    tail: String,
    visible: String,
    // Coverage includes decodes that returned no text.
    visible_end: usize,
    range: Range<usize>,
    /// Where scheduling goes on from: `range`, or a later window that was
    /// passed over because it failed.
    from: Range<usize>,
    pending: Option<Pending>,
    failed: Option<Range<usize>>,
    /// The text, its gaps or its coverage may have changed since this was last taken.
    changed: bool,
}

impl Preview {
    /// A cut can leave more than one preview window after it. Keep the
    /// earlier display until all the speech it covered has a replacement.
    pub fn missing(&self, through: usize, boundary: &Boundary) -> bool {
        boundary.has_speech(&(self.visible_end..through))
    }

    /// No text and no gap comes before the current window.
    fn at_start(&self) -> bool {
        self.prefix.is_empty() && self.gaps.is_empty()
    }

    pub fn take_changed(&mut self) -> bool {
        std::mem::take(&mut self.changed)
    }

    /// The text, the audio it covers and the offsets where words are missing.
    pub fn shown(&self) -> Option<(Range<usize>, String, Vec<usize>)> {
        if self.at_start() && self.visible.is_empty() {
            return None;
        }
        let mut text = self.prefix.clone();
        join(&mut text, &self.visible);
        // A window can skip silence. Its start stays fixed across corrections.
        let mut range = self.prefix_range.clone();
        if !self.visible.is_empty() {
            if self.at_start() {
                range.start = self.range.start;
            }
            range.end = self.visible_end;
        }
        Some((range, text, self.gaps.clone()))
    }

    pub fn revoke(&mut self) {
        self.pending = None;
    }

    pub fn matches(&self, request: &Request) -> bool {
        self.pending.as_ref().is_some_and(|p| p.matches(request))
    }

    // A new window cannot confirm a correction to an earlier one.
    fn freeze(&mut self) {
        if !self.visible.is_empty() {
            if self.at_start() {
                self.prefix_range.start = self.range.start;
            }
            join(&mut self.prefix, &self.visible);
            self.prefix_range.end = self.visible_end;
        }
        self.visible.clear();
        self.tail.clear();
    }

    pub fn complete(&mut self, range: Range<usize>, text: Option<String>, wait: Frames) {
        if let Some(mut pending) = self.pending.take() {
            pending.complete();
        }
        // Keep the last successful window for display. The owner asks for work
        // immediately, even without more audio, so remember what not to repeat.
        let Some(text) = text else {
            self.failed = Some(range);
            return;
        };
        self.failed = None;
        // Even an empty or equal text can cover what the display waits for.
        self.changed = true;
        let roll = range.start >= self.range.end;
        if roll {
            self.freeze();
        }
        // Fast jobs can replace a sentence every frame. Prefer a
        // complete guess that survived one more decode. Count audio
        // since the visible guess, so a slow worker need not wait again.
        let elapsed = Frames::whole_in(range.end - self.visible_end);
        if roll || elapsed >= wait || text == self.visible {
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
        self.from = range.clone();
        self.range = range;
    }

    /// The next window to decode, and whether the one that failed is passed over for it.
    ///
    /// The same audio would fail the same way. A window that ends with
    /// the audio grows with the next frame. One that was cut short to
    /// catch up never changes, so go on after it: its words are missing
    /// until the final, but the speaker sees the ones that follow.
    fn next(&self, boundary: &Boundary) -> Option<(Range<usize>, bool)> {
        let range = boundary.preview(&self.from)?;
        if self.failed.as_ref() == Some(&range) {
            Some((boundary.preview(&range)?, true))
        } else {
            Some((range, false))
        }
    }

    /// In a pause, show a correction that waits for another guess to confirm it, if no
    /// other is to come. It covers only what it was made from.
    pub fn settle(&mut self, boundary: &Boundary) {
        if self.pending.is_none() && self.tail != self.visible && self.next(boundary).is_none() {
            self.visible.clone_from(&self.tail);
            self.visible_end = self.range.end;
            self.changed = true;
        }
    }

    pub fn job(&mut self, about: JobInfo, inputs: &mut Inputs, boundary: &Boundary) -> Option<Job> {
        if self.pending.is_some() {
            return None;
        }
        let (range, passed) = self.next(boundary)?;
        if let Some(failed) = self.failed.take_if(|_| passed) {
            self.freeze();
            if self.at_start() {
                self.prefix_range.start = failed.start;
            }
            // Only a gap: which mark shows it is for the program to choose.
            self.gaps.push(self.prefix.len());
            self.changed = true;
            self.prefix_range.end = failed.end;
            self.visible_end = failed.end;
            self.from = failed;
        }
        let clip = inputs.preview(boundary, &range);
        let (pending, request) = Request::new(about, range, clip);
        self.pending = Some(pending);
        Some(Job::Preview(request))
    }
}
