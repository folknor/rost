use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::cancel::Cancel;
use crate::error::{Error, OptionError, Result};
use crate::kernels::Compute;
use crate::{MelWork, SAMPLES_PER_FRAME};

use super::{HALF, Input, MelFilters, log_energy, scaled, stored_frames, transform};

/// An append-only recording with reusable, unscaled log-mel frames.
/// Keep the samples for boundary frames, planning window ends and recovering missed speech.
/// A section is a new clip, with its own reflection, silence and scale.
///
/// The cache holds one start offset. Alternating starts recomputes the whole section.
/// Sections made at the same time each start from what is cached then, and can compute the same
/// frames twice. One that adds stable frames puts them in the cache before it scales its own, in
/// place of what is there, unless that has as many from the same start and filters already.
#[derive(Default)]
pub(crate) struct Spectrogram {
    samples: Vec<f32>,
    // Held only to copy or exchange the pointer. Samples are never changed, so
    // frames that are stable stay right however long someone works with them.
    pub(super) cache: Mutex<Option<Arc<Prefix>>>,
}

/// The frames from one start whose windows end before the audio does.
pub(super) struct Prefix {
    start: usize,
    filters: MelFilters,
    frames: usize,
    /// Shared with the shorter prefixes that this one was made from.
    blocks: Vec<Arc<Block>>,
}

struct Block {
    data: Vec<f32>,
    /// Peak from the start of the prefix through each frame. A proposed cut or submit
    /// may need a shorter prefix than the preceding preview.
    peaks: Vec<f32>,
}

impl Prefix {
    fn is_from(&self, start: usize, filters: &MelFilters) -> bool {
        self.start == start && &self.filters == filters
    }

    /// Appends the first `frames` to `out`, and returns the peak through the last of them.
    fn copy_to(&self, frames: usize, out: &mut Vec<f32>) -> Option<f32> {
        assert!(frames <= self.frames);
        let mut left = frames;
        let mut peak = None;
        for block in &self.blocks {
            let count = left.min(block.peaks.len());
            let Some(last) = count.checked_sub(1) else {
                break;
            };
            out.extend_from_slice(&block.data[..count * self.filters.bins()]);
            peak = Some(block.peaks[last]);
            left -= count;
        }
        peak
    }

    /// This prefix and the frames right after it.
    fn extended(&self, data: &[f32], peaks: &[f32]) -> Self {
        let mut blocks = Vec::with_capacity(self.blocks.len() + 1);
        blocks.extend_from_slice(&self.blocks);
        blocks.push(Arc::new(Block {
            data: data.to_vec(),
            peaks: peaks.to_vec(),
        }));
        Self {
            start: self.start,
            filters: self.filters.clone(),
            frames: self.frames + peaks.len(),
            blocks,
        }
    }
}

impl Spectrogram {
    pub fn append(&mut self, samples: &[f32]) {
        self.samples.extend_from_slice(samples);
    }

    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    pub fn section(
        &self,
        range: std::ops::Range<usize>,
        filters: &MelFilters,
        compute: &Compute,
        cancel: Cancel<'_>,
    ) -> Result<Input<'_>> {
        cancel.check()?;
        let samples = self.samples.get(range.clone()).ok_or_else(|| {
            Error::Options(OptionError::ClipRange {
                range: range.clone(),
                samples: self.samples.len(),
            })
        })?;
        let prefix = self.cached(range.start, filters);
        // Frame i reads through i * 160 + 199, except that frame
        // zero also reflects sample 200. All later frames need fresh
        // right padding. Depending on the end this can be three frames.
        let stable = if samples.len() > HALF {
            (samples.len() - HALF) / SAMPLES_PER_FRAME + 1
        } else {
            0
        };
        let bins = filters.bins();
        let reused = prefix.frames.min(stable);
        let len = stored_frames(samples.len()) * bins;
        let mut data = Vec::with_capacity(len);
        let max = prefix
            .copy_to(reused, &mut data)
            .unwrap_or_else(|| log_energy(0.0));
        data.resize(len, 0.0);
        let fresh = &mut data[reused * bins..];
        let peaks = transform(filters, compute, samples, reused, fresh, max, cancel)?;
        let work = MelWork {
            computed_frames: peaks.len(),
            reused_frames: reused,
        };
        let added = stable - reused;
        if added > 0 {
            self.publish(prefix.extended(&fresh[..added * bins], &peaks[..added]));
        }
        let max = peaks.last().copied().unwrap_or(max);
        let mel = scaled(data, samples.len(), bins, max, cancel)?;
        Ok(Input { samples, mel, work })
    }

    /// What there is to reuse from `start`, which can be nothing.
    fn cached(&self, start: usize, filters: &MelFilters) -> Arc<Prefix> {
        let cached = self.cache().clone();
        cached
            .filter(|prefix| prefix.is_from(start, filters))
            .unwrap_or_else(|| {
                Arc::new(Prefix {
                    start,
                    filters: filters.clone(),
                    frames: 0,
                    blocks: Vec::new(),
                })
            })
    }

    fn publish(&self, prefix: Prefix) {
        let prefix = Arc::new(prefix);
        let mut cache = self.cache();
        let keep = cache.as_ref().is_some_and(|cached| {
            cached.is_from(prefix.start, &prefix.filters) && cached.frames >= prefix.frames
        });
        let unused = if keep {
            Some(prefix)
        } else {
            cache.replace(prefix)
        };
        drop(cache);
        // It can be the last owner of a long list of blocks, so free it outside the lock.
        drop(unused);
    }

    fn cache(&self) -> MutexGuard<'_, Option<Arc<Prefix>>> {
        // Only whole prefixes are ever put there, so a poisoned lock is still good.
        self.cache.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
