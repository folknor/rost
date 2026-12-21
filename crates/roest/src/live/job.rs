use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use roest_whisper::mel::Spectrogram;
use roest_whisper::{
    Cancel, Engine, PreparedOptions, PreparedPreview, Result, Search, TranscribeOptions,
    TranscriptionReport,
};

use crate::live::policy;

/// One request still wanted by Live. Its identity distinguishes even a
/// tentative and a final for exactly the same samples.
pub(super) struct Pending(Arc<AtomicBool>, pub Range<usize>);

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
    clip: Arc<Spectrogram>,
    len: usize,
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
        *pending = Some(Pending(Arc::clone(&cancelled), range.clone()));
        Self {
            clip: input.through(audio, &range),
            len: range.len(),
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
    pub fn samples(&self) -> &[f32] {
        &self.clip.samples()[..self.len]
    }

    /// Only a preview may run on a different, smaller model.
    pub fn is_preview(&self) -> bool {
        self.preview
    }

    /// Live no longer needs this job. It is safe to abandon it.
    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    /// Prepare the shorter search used by preview jobs on their chosen engine.
    pub fn prepare_preview(
        engine: &Engine,
        options: &TranscribeOptions,
    ) -> Result<PreparedPreview> {
        engine.prepare_preview_options(preview_options(options))
    }

    /// Keep the same final engine and options throughout the recording.
    /// A preview can use a smaller engine and never becomes final.
    /// Either the caller or Live can stop the job.
    pub fn run(
        &self,
        final_decode: (&Engine, &PreparedOptions),
        preview: (&Engine, &PreparedPreview),
        cancel: Cancel<'_>,
    ) -> Result<TranscriptionReport> {
        let stop = || self.cancelled() || cancel.check().is_err();
        let cancel = Cancel::when(&stop);
        if !self.preview {
            return self.run_final(final_decode.0, final_decode.1, cancel);
        }
        let (engine, options) = preview;
        engine.preview_mel(&self.clip, 0..self.len, options, &self.draft, cancel)
    }

    pub(super) fn run_final(
        &self,
        engine: &Engine,
        options: &PreparedOptions,
        cancel: Cancel<'_>,
    ) -> Result<TranscriptionReport> {
        debug_assert!(!self.preview);
        engine.transcribe_mel(&self.clip, 0..self.len, options, cancel)
    }
}

fn preview_options(options: &TranscribeOptions) -> TranscribeOptions {
    // A timestamp-free decode also skips recovery. Keep the caller's static
    // prompt. Feeding guesses back into the next window can propagate errors.
    TranscribeOptions {
        search: Search::Greedy,
        timestamps: false,
        fallback_temperatures: Vec::new(),
        // Bound preview cost with the usual fitted context even when a
        // caller requests full context or a different margin for finals.
        // Whole-recording transcription never schedules previews.
        audio_context: policy::fit(policy::CONTEXT_MARGIN),
        ..options.clone()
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

    #[test]
    fn only_previews_change_the_search() {
        let mut options = policy::options(policy::LANGUAGE, policy::BEAM, "Bergen".into());
        options.audio_context = roest_whisper::AudioContext::Full;
        let preview = preview_options(&options);
        assert_eq!(preview.search, Search::Greedy);
        assert_eq!(preview.audio_context, policy::fit(policy::CONTEXT_MARGIN));
        assert!(!preview.timestamps);
        assert!(preview.fallback_temperatures.is_empty());
        assert_eq!(preview.prompt, options.prompt);
        assert!(options.timestamps && !options.fallback_temperatures.is_empty());
    }
}
