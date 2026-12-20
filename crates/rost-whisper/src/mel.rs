//! Whisper's log-mel spectrogram.

use crate::cancel::Cancel;
use crate::error::Result;
use crate::kernels::Compute;

/// Samples in the window of one mel frame.
pub const FFT_SIZE: usize = 400;

/// The filter bank that comes with a model.
#[derive(Clone, Debug)]
pub struct MelFilters {
    pub bins: usize,
    /// Frequencies per bin: `FFT_SIZE / 2 + 1`.
    pub frequencies: usize,
    /// `[bins][frequencies]`
    pub weights: Vec<f32>,
}

/// The spectrogram of a clip, stored without the silence that fills a window up to 30 s.
///
/// Silence after the clip has the same value in every bin, because the logarithm has a floor and
/// the scaling looks at the whole clip. So one number stands for all of it.
///
/// Three lengths are easily confused. `audio_frames` is how long the clip is, and decides when a
/// transcription is done. [`Self::stored_frames`] can be a little more, since a frame's window
/// reaches past its own 10 ms. The encoder asks for as many frames as its context needs, through
/// [`Self::copy_window`], and that can be more than both.
#[derive(Clone, Debug, PartialEq)]
pub struct Mel {
    bins: usize,
    audio_frames: usize,
    silence: f32,
    data: Vec<f32>,
}

impl Mel {
    /// `data` is `[stored_frames][bins]`, and must hold every frame whose window touches the clip.
    pub fn new(bins: usize, audio_frames: usize, silence: f32, data: Vec<f32>) -> Self {
        assert!(bins > 0 && data.len().is_multiple_of(bins));
        Self {
            bins,
            audio_frames,
            silence,
            data,
        }
    }

    pub fn bins(&self) -> usize {
        self.bins
    }

    pub fn audio_frames(&self) -> usize {
        self.audio_frames
    }

    pub fn stored_frames(&self) -> usize {
        self.data.len() / self.bins
    }

    /// Fills `out`, `[frames][bins]`, with the frames from `first` on, and silence after them.
    ///
    /// The zeros that the convolutions want before and after their input are not part of this:
    /// those are true zeros, not silence, and the encoder adds them.
    pub fn copy_window(&self, first: usize, out: &mut [f32]) {
        assert!(out.len().is_multiple_of(self.bins));
        let start = first.min(self.stored_frames()) * self.bins;
        let rest = &self.data[start..];
        let (spoken, after) = out.split_at_mut(rest.len().min(out.len()));
        spoken.copy_from_slice(&rest[..spoken.len()]);
        after.fill(self.silence);
    }
}

/// The spectrogram of a clip of 16 kHz samples, which may be empty or shorter than one window.
///
/// `audio_frames` of the result counts complete frames: `samples.len() / SAMPLES_PER_FRAME`.
pub fn log_mel(
    filters: &MelFilters,
    compute: &Compute,
    samples: &[f32],
    cancel: Cancel<'_>,
) -> Result<Mel> {
    cancel.check()?;
    todo!(
        "compute {} bins over {} samples on {} threads",
        filters.bins,
        samples.len(),
        compute.threads()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_end_in_silence() {
        let mel = Mel::new(2, 2, -1.5, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!((mel.audio_frames(), mel.stored_frames()), (2, 3));
        let window = |first: usize, frames: usize| {
            let mut out = vec![0.0; frames * mel.bins()];
            mel.copy_window(first, &mut out);
            out
        };
        assert_eq!(window(0, 2), [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(window(2, 2), [5.0, 6.0, -1.5, -1.5]);
        assert_eq!(window(9, 1), [-1.5, -1.5]);
        assert_eq!(window(usize::MAX / 2 + 1, 1), [-1.5, -1.5]);
    }
}
