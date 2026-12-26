use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::decoding::Draft;
use crate::mel::Spectrogram;

/// An append-only recording that is transcribed again and again while it grows.
///
/// The clip keeps all samples (64 kB per second) until dropped. Its cache can grow to the
/// longest range requested from the current start (about 32 kB per second for 80 mel bins).
/// A shorter range leaves the rest available for a later request. Each call still scales a
/// fresh spectrogram for the requested range because a new peak can change every frame.
///
/// For continuous input, use one clip per piece and limit the length of each preview.
/// Start a new clip when you no longer need the old audio. Ranges count from the first
/// sample of each clip.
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

/// A draft belongs to one engine and start. A rolled preview hears new speech,
/// and the tokens have no times to find a suffix if a cut divides a preview.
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

    /// Extend a clip while another reader still holds it. Copies the samples
    /// and shares already published stable mel frames. Later appends and cache
    /// updates are independent, and the new clip starts without a preview draft.
    /// Prefer [`Self::append`] when the clip is yours alone.
    pub fn extended(&self, extra: &[f32]) -> Self {
        Self {
            spectrogram: self.spectrogram.extended(extra),
            preview: Mutex::default(),
        }
    }

    /// All samples appended so far, including any outside the last requested range.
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

    /// Concurrent previews that decoded a window replace one another in publication order.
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
