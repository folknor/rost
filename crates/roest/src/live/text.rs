use std::ops::Range;

use super::Snapshot;
use super::bench::{Bench, Event};
use super::inputs::Inputs;
use super::job::{Job, JobInfo, Phase, Reply};
use super::piece::Piece;
use super::preview::Preview;
use crate::listen::DictationId;
use crate::segmentation::{Boundary, Seal, Sealed};
use crate::transcribe::{FinalText, PieceText, join};
use crate::vad::Frames;

/// The text of one recording, read from a [`Boundary`] that the listener
/// feeds and cuts.
pub(super) struct TextState {
    bench: Bench,
    pause_change: Option<usize>,
    id: DictationId,
    inputs: Inputs,
    pieces: Vec<Piece>,
    /// How many pieces have their result before the first that has none.
    resolved: usize,
    /// The text of those, as a view without anything tentative.
    committed: Snapshot,
    preview: Preview,
    /// Finals of the growing piece begun on a guess of where it ends, never committed on
    /// that alone. One for each range, whether that is the guess for an end, for a cut or for
    /// both. Only what is wanted now is worked on, but what is done stays until the piece is
    /// cut: a pause that was not the end can later be where the cut falls.
    predictions: Vec<Piece>,
    /// The ranges wanted now, the most useful first.
    proposed: Vec<Range<usize>>,
    /// A final has begun on a guess since the last preview, so the next guess is a preview if
    /// there is one to make. The screen has its turn also if speech keeps proving guesses wrong.
    preview_owed: bool,
    /// In a pause it is so once, whatever has begun: the speaker sees the last words, and then the
    /// finals go first.
    pause_owed: bool,
    /// Whether it was silent long enough for an end at the last frame.
    paused: bool,
    /// Only this exact prediction can replace previews in the current pause.
    pause_end: Option<Range<usize>>,
    submit: bool,
    /// None disables preview jobs. Piece cuts and speculation are independent.
    preview_wait: Option<Frames>,
    /// The last view given, exactly as it was. One that looks the same but
    /// covers other audio does not replace it.
    shown: Option<Snapshot>,
    /// The view may have changed for another reason than the preview.
    changed: bool,
}

impl TextState {
    pub fn new(id: DictationId, submit: bool, preview_wait: Option<Frames>) -> Self {
        Self {
            bench: Bench::default(),
            pause_change: None,
            id,
            inputs: Inputs::default(),
            pieces: Vec::new(),
            resolved: 0,
            committed: Snapshot::default(),
            preview: Preview::default(),
            predictions: Vec::new(),
            proposed: Vec::new(),
            preview_owed: false,
            pause_owed: false,
            paused: false,
            pause_end: None,
            submit,
            preview_wait,
            shown: None,
            changed: false,
        }
    }

    pub fn with_bench(mut self, bench: Bench) -> Self {
        self.bench = bench;
        self
    }

    #[cfg(test)]
    pub fn with_submit_word(&mut self) {
        self.submit = true;
    }

    /// Of the pieces so far. More can come until the recording ends.
    pub fn has_all_results(&self) -> bool {
        self.resolved == self.pieces.len()
    }

    /// The final text, and what was last shown. Called only after the finished
    /// recording has been taken from the queue.
    pub fn into_text(self) -> (FinalText, Option<Snapshot>) {
        let pieces = self.pieces.into_iter().map(Piece::into_result).collect();
        (FinalText { pieces }, self.shown)
    }

    /// Apply the cut before predicting anything in the remaining audio. `silence_left` is how
    /// much more silence ends the recording, if that is known.
    pub fn continued(
        &mut self,
        boundary: &Boundary,
        cut: Option<Sealed>,
        silence_left: Option<Frames>,
    ) {
        if let Some(piece) = cut {
            self.seal(boundary, piece);
        }
        let paused = boundary.paused();
        if paused != self.paused {
            self.bench.send(Event::Pause {
                through: boundary.len(),
                paused,
            });
        }
        // In a pause the speaker gets to see the last words first, if no preview has
        // heard them yet. A slow worker that is several windows behind shows one of
        // them and leaves the rest to the final, which may be what is waited for.
        self.pause_owed = paused && (self.pause_owed || !self.paused);
        self.paused = paused;
        // If it stays silent, does the recording end before the piece is cut?
        let ends_first = silence_left.map(|left| left <= boundary.frames_left());
        let end = boundary.possible_end(self.submit);
        let pause_end = end
            .clone()
            .filter(|_| paused && self.preview_wait.is_some());
        if self.pause_end != pause_end {
            self.pause_end = pause_end;
            // A search for a cut may have finished before this pause.
            self.show_pause();
        }
        // A cut prediction can still replace the preview if it matches the pause.
        let end = end.filter(|_| !self.bench.disable_ends);
        let cut = boundary.possible_cut();
        // A cut that is near comes unless the recording ends, while most of what follows a
        // short gap is not the submit word.
        let proposed = if paused && ends_first != Some(false) {
            [end, cut]
        } else {
            [cut, end]
        };
        self.proposed.clear();
        self.proposed.extend(proposed.into_iter().flatten());
        self.proposed.dedup();
        // Dropping one that is running revokes its request.
        let proposed = &self.proposed;
        self.predictions
            .retain(|piece| piece.result().is_some() || proposed.contains(&piece.range));
        for range in proposed {
            if !self.predictions.iter().any(|piece| piece.range == *range) {
                self.predictions.push(Piece::new(range.clone()));
            }
        }
        // Otherwise a prediction that is running and can still come true goes on, since the
        // next frame can change what is best. But a dictation that is about to end is waited
        // for, and the cut is then never made.
        if paused
            && ends_first == Some(true)
            && let Some(end) = self.proposed.first()
            && let Some(at) = self.predictions.iter().position(|p| p.range == *end)
            && self.predictions[at].wanted()
        {
            self.predictions.iter_mut().for_each(Piece::withdraw);
        }
    }

    fn show_pause(&mut self) {
        if let Some(range) = &self.pause_end
            && let Some(piece) = self.predictions.iter().find(|p| p.range == *range)
            && let Some(PieceText::Text(text)) = piece.result()
        {
            self.preview.pause(range.clone(), text);
            self.pause_change = piece.tracked.as_ref().map(|t| t.serial);
        }
    }

    // A forced boundary can split a word. The final contract calls for
    // independent non-overlapping pieces even when a whole long decode
    // would choose other words. On npsc-long at beam 5, small had 16
    // word errors either way and medium had 15 whole, 17 in pieces.
    // One clip cannot justify changing the cut or stitching the texts.
    fn seal(&mut self, boundary: &Boundary, Sealed { range, kind }: Sealed) {
        self.pause_end = None;
        if boundary.ended() {
            self.preview = Preview::default();
        } else {
            self.preview.cut(boundary);
        }
        self.preview_owed = false;
        self.pause_owed = false;
        self.paused = false;
        self.changed = true;
        self.proposed.clear();
        // Dropping those that were wrong revokes their requests.
        let predicted = self
            .predictions
            .drain(..)
            .find(|piece| piece.range == range);
        let mut inputs = self.inputs.seal(boundary);
        if kind != Seal::Quiet {
            // Freeze exactly what a final or a retry may need before the listener
            // releases the cut. A successful prediction needs no audio at all.
            let piece = predicted
                .unwrap_or_else(|| Piece::new(range.clone()))
                .confirm(|| inputs.piece(boundary, &range));
            self.pieces.push(piece);
            // A prediction can have its result already.
            self.resolve();
        }
        self.bench.send(Event::Seal {
            through: range.end,
            waiting: self.waiting(),
            last: boundary.ended(),
        });
    }

    /// Go on over the pieces that have got their result. Independent of the
    /// display: a recording that has ended is never shown again, and still
    /// has to know when its last result is there.
    fn resolve(&mut self) {
        while let Some(piece) = self.pieces.get_mut(self.resolved)
            && let Some(result) = piece.result()
        {
            // Put together anew once per piece, not once per view.
            let committed = &mut self.committed;
            match result {
                PieceText::Text(text) if text.is_empty() => {}
                PieceText::Text(text) => {
                    let mut all = String::with_capacity(committed.committed.len() + 1 + text.len());
                    all.push_str(&committed.committed);
                    join(&mut all, text);
                    committed.committed = all.into();
                    committed.committed_range = Some(piece.range.clone());
                }
                PieceText::Failed(_) => {
                    let gap = committed.committed.len();
                    committed.gaps = committed.gaps.iter().copied().chain([gap]).collect();
                }
            }
            if let Some(request) = piece.tracked.take() {
                request.commit();
            }
            self.resolved += 1;
            self.changed = true;
        }
    }

    /// The recording ended with `piece`. Nothing is shown from here on but
    /// the final text.
    pub fn end(&mut self, boundary: &Boundary, piece: Sealed) {
        self.seal(boundary, piece);
    }

    fn about(&self, piece: usize, phase: Phase) -> JobInfo {
        JobInfo {
            dictation: self.id,
            piece,
            phase,
        }
    }

    /// Sealed audio still awaiting its final, including the job on the worker.
    pub fn waiting(&self) -> usize {
        self.pieces[self.resolved..]
            .iter()
            .map(|p| p.range.len())
            .sum()
    }

    /// The final of a piece that has been cut. No later audio changes what it covers.
    pub fn certain_job(&mut self) -> Option<Job> {
        // A quiet cut leaves no piece, so this is the index in the final text.
        (self.resolved..self.pieces.len()).find_map(|index| {
            let about = self.about(index, Phase::Final);
            self.pieces[index].job(about, &self.bench)
        })
    }

    /// Work that the next frame can make useless, for when there is nothing
    /// certain to do. A possible final goes before a fresh preview, unless that has its turn.
    ///
    /// Nothing certain ever waits for a guess to finish: the cut or the end that makes a final
    /// certain cancels every guess but the one that turned out right, which goes on as that
    /// final. A preview cannot help while a cut piece is transcribed either, since what follows
    /// a piece without its text is not shown. So one job at a time is enough, and there is
    /// nothing to gain from keeping an interrupted one to go on with.
    pub fn guess(&mut self, boundary: &Boundary) -> Option<Job> {
        let owed = if self.paused {
            self.pause_owed && self.preview_wait.is_some() && self.preview.needs_tail(boundary)
        } else {
            self.preview_owed
        };
        if owed && let Some(job) = self.preview_job(boundary) {
            return Some(job);
        }
        let about = self.about(self.pieces.len(), Phase::Speculative);
        for range in &self.proposed {
            if let Some(piece) = self.predictions.iter_mut().find(|p| p.range == *range)
                && let Some(job) =
                    piece.predict(about, &self.bench, || self.inputs.piece(boundary, range))
            {
                self.preview_owed = true;
                return Some(job);
            }
        }
        self.preview_job(boundary)
    }

    fn preview_job(&mut self, boundary: &Boundary) -> Option<Job> {
        if boundary.ended() || self.preview_wait.is_none() {
            return None;
        }
        let about = self.about(self.pieces.len(), Phase::Preview);
        let job = self.preview.job(about, &mut self.inputs, boundary)?;
        // Whatever it was begun for, the screen has had its turn.
        self.preview_owed = false;
        self.pause_owed = false;
        Some(job)
    }

    /// Deliver an answer only to its original request. A revoked job
    /// finds no match, even if the same audio has been requested again.
    pub fn complete<'a>(mut states: impl Iterator<Item = &'a mut Self>, reply: Reply) {
        match reply {
            Reply::Preview(request, result) => {
                if let Some(state) = states.find(|state| state.preview.matches(&request)) {
                    // The driver has reported the cause of a failure.
                    state.preview.complete(
                        request.range,
                        result.ok().map(|cleaned| cleaned.text),
                        state.preview_wait.expect("previews enabled"),
                    );
                }
            }
            Reply::Final(request, result) => {
                for state in states {
                    let waiting = &mut state.pieces[state.resolved..];
                    if let Some(piece) = waiting
                        .iter_mut()
                        .chain(&mut state.predictions)
                        .find(|piece| piece.matches(&request))
                    {
                        piece.complete(result.map(|cleaned| cleaned.text));
                        if state.pause_end.as_ref() == Some(&request.range) {
                            state.show_pause();
                        }
                        state.resolve();
                        return;
                    }
                }
            }
        }
    }

    /// What to show while the recording goes on, if it is not what was last
    /// given. It then counts as given, though a stop can still keep it from
    /// being sent, and the consumer can be gone. After either, nobody is told
    /// what was last shown.
    pub fn changed(&mut self, boundary: &Boundary) -> Option<Snapshot> {
        debug_assert!(!boundary.ended());
        let pause_change = self.pause_change.take();
        // Uncertain frames and detector failures warrant a final even
        // when no frame has yet qualified the recording for display. What
        // has changed until then is shown with the first speech.
        if !boundary.heard_speech() {
            return None;
        }
        if boundary.paused() {
            self.preview.settle(boundary);
        }
        // Nothing else that a view is made of changes with more audio.
        let preview = self.preview.take_changed();
        if !(std::mem::take(&mut self.changed) || preview) {
            return None;
        }
        let view = self.view(boundary)?;
        if !view.changed_from(self.shown.as_ref()) {
            return None;
        }
        if let Some(serial) = pause_change {
            self.bench.send(Event::Shown(serial));
        }
        self.shown = Some(view.clone());
        Some(view)
    }

    /// `None` to keep what is shown, until there is something to replace it with.
    fn view(&self, boundary: &Boundary) -> Option<Snapshot> {
        let waiting = self.pieces.get(self.resolved);
        // Several cuts can pass before the worker catches up. Only the
        // published view tells us what needs replacing. A quiet cut
        // leaves no piece, but can still divide a preview window.
        if let Some(shown) = &self.shown
            && let Some(Range { end, .. }) = shown.tentative_range
            && (self.preview.missing(end, boundary)
                || waiting.is_some_and(|piece| piece.range.start < end))
        {
            return None;
        }
        let mut view = self.committed.clone();
        // What follows a piece without its text cannot be shown yet.
        if waiting.is_none()
            && let Some((range, text, gaps)) = self.preview.shown()
        {
            view.tentative_range = Some(range);
            view.tentative = text;
            view.tentative_gaps = gaps;
        }
        Some(view)
    }

    /// The last view given, whether or not it has changed since.
    #[cfg(test)]
    pub fn shown(&self) -> Snapshot {
        self.shown.clone().unwrap_or_default()
    }

    #[cfg(test)]
    pub fn pieces(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.pieces.iter().map(|p| p.range.clone())
    }
}
