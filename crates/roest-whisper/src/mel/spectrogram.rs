use std::sync::{Mutex, TryLockError};

use crate::cancel::Cancel;
use crate::error::{Error, OptionError, Result};
use crate::kernels::Compute;
use crate::{MelWork, SAMPLES_PER_FRAME};

use super::{Input, LEAD, MelFilters, log_energy, scaled, stored_frames, transform};

/// An append-only recording with reusable, unscaled log-mel frames.
/// Keep the samples for boundary frames, planning window ends and recovering missed speech.
/// A section is a new clip, with its own reflection, silence and scale.
/// The cache holds one start offset. Alternating starts recomputes the whole section.
#[derive(Default)]
pub(crate) struct Spectrogram {
    samples: Vec<f32>,
    // Only the worker preparing a section needs the cache. Appending audio
    // never takes the lock. Changing the start changes the frame grid.
    cache: Mutex<Option<Prefix>>,
}

struct Prefix {
    start: usize,
    filters: MelFilters,
    data: Vec<f32>,
    /// Peak through each complete transform. A proposed cut or submit
    /// may need a shorter prefix than the preceding preview.
    peaks: Vec<f32>,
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
        let mut cache = match self.cache.try_lock() {
            Ok(cache) => cache,
            Err(TryLockError::WouldBlock) => {
                // Even a caller re-entering from its cancellation check can read independently.
                let mut input = Input::new(filters, compute, samples, cancel)?;
                input.work.cache_bypassed = true;
                return Ok(input);
            }
            Err(TryLockError::Poisoned(error)) => {
                // A panic may have left peaks and data out of step. Rebuild from the samples.
                let mut cache = error.into_inner();
                *cache = None;
                self.cache.clear_poison();
                cache
            }
        };
        if !cache
            .as_ref()
            .is_some_and(|p| p.start == range.start && &p.filters == filters)
        {
            *cache = Some(Prefix {
                start: range.start,
                filters: filters.clone(),
                data: Vec::new(),
                peaks: Vec::new(),
            });
        }
        let prefix = cache.as_mut().expect("installed above");
        // Frame i reads through i * 160 + 199, except that frame
        // zero also reflects sample 200. All later frames need fresh
        // right padding. Depending on the end this can be three frames.
        let stable = if samples.len() > LEAD {
            (samples.len() - LEAD) / SAMPLES_PER_FRAME + 1
        } else {
            0
        };
        let bins = filters.bins();
        let reused = prefix.peaks.len().min(stable);
        let len = stored_frames(samples.len()) * bins;
        let mut data = Vec::with_capacity(len);
        data.extend_from_slice(&prefix.data[..reused * bins]);
        data.resize(len, 0.0);
        let fresh = &mut data[reused * bins..];
        transform(filters, compute, samples, reused, fresh, cancel)?;
        let work = MelWork {
            computed_frames: fresh.len() / bins,
            reused_frames: reused,
            cache_bypassed: false,
        };
        let mut max = reused
            .checked_sub(1)
            .map_or_else(|| log_energy(0.0), |i| prefix.peaks[i]);
        let (fixed, edge) = fresh.split_at((stable - reused) * bins);
        for row in fixed.chunks_exact(bins) {
            max = row.iter().copied().fold(max, f32::max);
            prefix.peaks.push(max);
        }
        prefix.data.extend_from_slice(fixed);
        max = edge.iter().copied().fold(max, f32::max);
        drop(cache);
        let mel = scaled(data, samples.len(), bins, max, cancel)?;
        Ok(Input { samples, mel, work })
    }
}
