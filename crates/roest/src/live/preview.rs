use std::ops::Range;

use super::inputs::Inputs;
use super::job::{Job, JobInfo, Pending, Request};
use crate::segmentation::Boundary;
use crate::transcribe::join;
use crate::vad::Frames;

/// A rolled window or a finished search in a pause. None marks a failed window.
/// Keep sample boundaries even for empty answers so a cut can reuse whole windows.
struct Span {
    range: Range<usize>,
    text: Option<String>,
}

/// Consecutive, disjoint previews of a single growing piece. Keep the text
/// before the window for display only. Scheduling follows the latest
/// decode, even while the reader still sees an earlier version.
#[derive(Default)]
pub(super) struct Preview {
    prefix: Vec<Span>,
    /// Speech between a cut and the first surviving window.
    repair: Option<Range<usize>>,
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
        self.repair.is_some() || boundary.has_speech(&(self.visible_end..through))
    }

    /// An untimed window has no safe word boundary inside it. Keep everything
    /// wholly to the right and decode just the uncovered speech before it.
    /// Never guess how many repeated words belonged to the cut.
    pub fn cut(&mut self, boundary: &Boundary) {
        self.pending = None;
        let start = boundary.open();
        if self.from.start < start {
            *self = Self::default();
            return;
        }
        self.prefix.retain(|span| span.range.start >= start);
        let first = self
            .prefix
            .first()
            .map_or(self.from.start, |span| span.range.start);
        let missing = start..first;
        if boundary.has_speech(&missing) {
            if !Boundary::fits_preview(&missing) {
                // A sliver cannot stand alone, and a pause prediction
                // can span more than a whole preview. Rebuild in order.
                *self = Self::default();
                return;
            }
            self.repair = Some(missing);
        } else {
            self.repair = None;
        }
    }

    /// Replace even failed windows. If speech resumes, start after the
    /// silence already heard by this search, never with the old greedy text.
    pub fn pause(&mut self, range: Range<usize>, text: &str) {
        let end = range.end;
        *self = Self {
            prefix: vec![Span {
                range,
                text: Some(text.to_owned()),
            }],
            from: end..end,
            visible_end: end,
            changed: true,
            ..Self::default()
        };
    }

    pub fn take_changed(&mut self) -> bool {
        std::mem::take(&mut self.changed)
    }

    /// The text, the audio it covers and the offsets where words are missing.
    pub fn shown(&self) -> Option<(Range<usize>, String, Vec<usize>)> {
        let mut text = String::new();
        let mut gaps = Vec::new();
        let mut coverage: Option<Range<usize>> = None;
        let prefix = self
            .prefix
            .iter()
            .map(|span| (span.range.clone(), span.text.as_deref()));
        let tail = (
            self.range.start..self.visible_end,
            Some(self.visible.as_str()),
        );
        for (range, words) in prefix.chain([tail]) {
            match words {
                Some("") => continue,
                Some(words) => join(&mut text, words),
                None => gaps.push(text.len()),
            }
            coverage.get_or_insert(range.clone()).end = range.end;
        }
        Some((coverage?, text, gaps))
    }

    pub fn matches(&self, request: &Request) -> bool {
        self.pending.as_ref().is_some_and(|p| p.matches(request))
    }

    // A new window cannot confirm a correction to an earlier one.
    fn freeze(&mut self) {
        if !self.range.is_empty() {
            self.prefix.push(Span {
                range: self.range.start..self.visible_end,
                text: Some(std::mem::take(&mut self.visible)),
            });
            self.range = 0..0;
        }
        self.tail.clear();
    }

    pub fn complete(&mut self, range: Range<usize>, text: Option<String>, wait: Frames) {
        if let Some(mut pending) = self.pending.take() {
            pending.complete();
        }
        if let Some(repair) = self.repair.take() {
            debug_assert_eq!(repair, range);
            self.prefix.insert(0, Span { range, text });
            self.changed = true;
            return;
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

    /// Repairing an old window does not bring the speaker the last words.
    /// A successful search for the end will cover that hole too.
    pub fn needs_tail(&self, boundary: &Boundary) -> bool {
        boundary.preview(&self.from).is_some()
    }

    /// The next window to decode, and whether the one that failed is passed over for it.
    ///
    /// The same audio would fail the same way. A window that ends with
    /// the audio grows with the next frame. One that was cut short to
    /// catch up never changes, so go on after it: its words are missing
    /// until the final, but the speaker sees the ones that follow.
    fn next(&self, boundary: &Boundary) -> Option<(Range<usize>, bool)> {
        if let Some(range) = &self.repair {
            return Some((range.clone(), false));
        }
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
            self.prefix.push(Span {
                range: failed.clone(),
                text: None,
            });
            self.changed = true;
            self.visible_end = failed.end;
            self.from = failed;
        }
        let clip = inputs.preview(boundary, &range);
        let (pending, request) = Request::new(about, range, clip);
        self.pending = Some(pending);
        Some(Job::Preview(request))
    }
}
