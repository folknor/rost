use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use roest_whisper::mel::Spectrogram;

/// One request still wanted by Live. Its identity distinguishes even a
/// tentative and a final for exactly the same samples.
pub(super) struct Pending(Arc<AtomicBool>);

impl Pending {
    pub fn matches(&self, job: &Job) -> bool {
        Arc::ptr_eq(&self.0, &job.cancelled)
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

// Keep the first preview for a later final and the current rolling tail.
// Each start has its own reflected edge and possibly a different frame grid.
#[derive(Default)]
pub(super) struct Inputs {
    pub piece: Input,
    pub tail: Input,
}

#[derive(Default)]
pub(super) struct Input {
    start: usize,
    clip: Arc<Spectrogram>,
}

impl Input {
    fn through(&mut self, audio: &[f32], range: &Range<usize>) -> Arc<Spectrogram> {
        let samples = &audio[range.clone()];
        if self.start != range.start {
            self.start = range.start;
            self.clip = Arc::default();
        }
        if samples.len() > self.clip.samples().len() {
            // Usually the previous job is back and gone. Never wait on
            // a worker still using its snapshot or change its samples.
            if let Some(clip) = Arc::get_mut(&mut self.clip) {
                clip.append(&samples[clip.samples().len()..]);
            } else {
                let mut clip = Spectrogram::default();
                clip.append(samples);
                self.clip = Arc::new(clip);
            }
        }
        Arc::clone(&self.clip)
    }
}

/// A transcription the caller should run. Return the job itself with the
/// result so a late answer cannot satisfy another request for the same audio.
pub struct Job {
    range: Range<usize>,
    pub(super) clip: Arc<Spectrogram>,
    preview: bool,
    pub(super) draft: Vec<u32>,
    cancelled: Arc<AtomicBool>,
}

impl Job {
    pub(super) fn request(
        pending: &mut Option<Pending>,
        input: &mut Input,
        audio: &[f32],
        range: Range<usize>,
        preview: bool,
    ) -> Self {
        let cancelled = Arc::new(AtomicBool::new(false));
        *pending = Some(Pending(Arc::clone(&cancelled)));
        Self {
            clip: input.through(audio, &range),
            range,
            preview,
            draft: Vec::new(),
            cancelled,
        }
    }

    /// The sample range from the start of the recording.
    pub fn range(&self) -> Range<usize> {
        self.range.clone()
    }

    /// The samples to transcribe.
    #[cfg(test)]
    pub fn samples(&self) -> &[f32] {
        &self.clip.samples()[..self.range.len()]
    }

    /// Whether the worker should run the short, tentative search.
    pub fn is_preview(&self) -> bool {
        self.preview
    }

    /// Live no longer needs this job. It is safe to abandon it.
    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_share_a_growing_clip_without_changing_an_outstanding_job() {
        let audio: Vec<f32> = (0..80u8).map(f32::from).collect();
        let mut input = Input::default();
        let first = input.through(&audio, &(5..30));
        let ptr = Arc::as_ptr(&first);
        drop(first);
        let next = input.through(&audio, &(5..60));
        assert_eq!(Arc::as_ptr(&next), ptr);
        let cut = input.through(&audio, &(5..40));
        assert!(Arc::ptr_eq(&next, &cut));
        let longer = input.through(&audio, &(5..80));
        assert_eq!(next.samples(), &audio[5..60]);
        assert_eq!(longer.samples(), &audio[5..]);
        assert_eq!(input.through(&audio, &(20..30)).samples(), &audio[20..30]);
    }
}
