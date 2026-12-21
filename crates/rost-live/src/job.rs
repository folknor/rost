use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rost_whisper::{AudioContext, Cancel, Engine, Result, Search, TranscribeOptions, Transcript};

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

/// A transcription the caller should run. Return the job itself with the
/// result so a late answer cannot satisfy another request for the same audio.
pub struct Job {
    /// Samples from the start of the recording.
    pub range: Range<usize>,
    samples: Vec<f32>,
    preview: bool,
    cancelled: Arc<AtomicBool>,
}

impl Job {
    pub(super) fn request(
        pending: &mut Option<Pending>,
        audio: &[f32],
        range: Range<usize>,
        preview: bool,
    ) -> Self {
        let cancelled = Arc::new(AtomicBool::new(false));
        *pending = Some(Pending(Arc::clone(&cancelled)));
        Self {
            samples: audio[range.clone()].to_vec(),
            range,
            preview,
            cancelled,
        }
    }

    /// The samples to transcribe.
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// Only a preview may run on a different, smaller model.
    pub fn is_preview(&self) -> bool {
        self.preview
    }

    /// Live no longer needs this job. It is safe to abandon it.
    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    /// Keep the same final engine and options throughout the recording.
    /// Previews use a shorter search and never become final, even on an
    /// exact range match. Both the caller and Live can stop a job.
    pub fn run(
        &self,
        engine: &Engine,
        options: &TranscribeOptions,
        cancel: Cancel<'_>,
    ) -> Result<Transcript> {
        let stop = || self.cancelled() || cancel.check().is_err();
        let cancel = Cancel::when(&stop);
        let preview;
        let options = if self.preview {
            preview = preview_options(options);
            &preview
        } else {
            options
        };
        engine.transcribe(&self.samples, options, cancel)
    }
}

fn preview_options(options: &TranscribeOptions) -> TranscribeOptions {
    // A timestamp-free decode also skips recovery. Keep the caller's static
    // prompt. Feeding guesses back into the next window can propagate errors.
    TranscribeOptions {
        search: Search::Greedy,
        timestamps: false,
        fallback_temperatures: Vec::new(),
        audio_context: AudioContext::Fit {
            margin: 100,
            minimum: 0,
        },
        ..options.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rost_whisper::Language;

    #[test]
    fn only_previews_change_the_search() {
        let mut options = TranscribeOptions::new(Language::NORWEGIAN);
        options.search = Search::Beam { width: 5 };
        options.prompt = "Bergen".to_owned();
        let preview = preview_options(&options);
        assert_eq!(preview.search, Search::Greedy);
        assert!(!preview.timestamps);
        assert!(preview.fallback_temperatures.is_empty());
        assert_eq!(preview.prompt, options.prompt);
        assert!(options.timestamps && !options.fallback_temperatures.is_empty());
    }
}
