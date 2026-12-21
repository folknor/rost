use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::decoding::Draft;
use crate::mel::Spectrogram;

/// A recording that is transcribed again and again while it grows.
///
/// It remembers what makes the next time cheaper: the log-mel frames of one start, and the words
/// that the last completed preview chose there. Neither ever changes a text. The frames are the same
/// as fresh ones, and a preview checks every remembered word on the new audio. So there is
/// nothing to tell it when a preview is thrown away, or when the options or the engine change.
#[derive(Default)]
pub struct GrowingClip {
    pub(super) spectrogram: Spectrogram,
    preview: Mutex<Option<Remembered>>,
}

/// A draft is only good for the engine and the start it was made with.
struct Remembered {
    engine: Arc<()>,
    start: usize,
    draft: Draft,
}

impl GrowingClip {
    /// Add 16 kHz mono audio to the end.
    pub fn append(&mut self, samples: &[f32]) {
        self.spectrogram.append(samples);
    }

    pub fn samples(&self) -> &[f32] {
        self.spectrogram.samples()
    }

    /// What there is to verify in a preview from `start`, empty if nothing. This is a copy, so that
    /// no lock is held while decoding: the caller's cancellation check may use the clip again.
    pub(super) fn draft(&self, engine: &Arc<()>, start: usize) -> Draft {
        self.preview()
            .as_ref()
            .filter(|last| Arc::ptr_eq(&last.engine, engine) && last.start == start)
            .map(|last| last.draft.clone())
            .unwrap_or_default()
    }

    /// Of previews at the same time, the one that ends last is remembered.
    pub(super) fn remember(&self, engine: &Arc<()>, start: usize, draft: Draft) {
        *self.preview() = Some(Remembered {
            engine: Arc::clone(engine),
            start,
            draft,
        });
    }

    fn preview(&self) -> MutexGuard<'_, Option<Remembered>> {
        self.preview.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
