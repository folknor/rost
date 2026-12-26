use std::path::Path;
use std::sync::Arc;

use super::error::{Context, Result};
use super::{Embedding, HISTORY, HOP, SAMPLES, embedding::Encoder, file, mel::Mel};
use crate::audio::{Sample, admit, check, to_pcm16};

pub const MEL_FILE: &str = "melspectrogram.onnx";
pub const ENCODER_FILE: &str = "embedding_model.onnx";

/// The shared mel and embedding stages of openWakeWord.
///
/// Feed normalized 16 kHz mono audio. The first embedding needs
/// [`Self::FIRST_EMBEDDING_SAMPLES`] samples, then one arrives every [`HOP`]
/// samples. No synthetic audio is used to fill the first window.
///
/// A clone goes on by itself from the same place in the audio. It shares the models.
#[derive(Clone)]
pub struct FrontEnd {
    mel: Arc<Mel>,
    encoder: Encoder,
    audio: Vec<f32>,
}

impl FrontEnd {
    /// Samples through the first complete embedding, including mel history.
    pub const FIRST_EMBEDDING_SAMPLES: usize = HISTORY + Encoder::HOPS_TO_FIRST_EMBEDDING * HOP;

    /// Load [`MEL_FILE`] and [`ENCODER_FILE`] from a model directory.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        Ok(Self::new(
            file::load(&dir.join(MEL_FILE), Mel::read)?,
            file::load(&dir.join(ENCODER_FILE), Encoder::read)?,
        ))
    }

    /// Load the two models from ONNX files of up to 16 MiB each.
    pub fn from_bytes(mel: &[u8], encoder: &[u8]) -> Result<Self> {
        Ok(Self::new(
            Mel::read(mel).with_context(|| format!("Cannot parse {MEL_FILE}"))?,
            Encoder::read(encoder).with_context(|| format!("Cannot parse {ENCODER_FILE}"))?,
        ))
    }

    fn new(mel: Mel, encoder: Encoder) -> Self {
        Self {
            mel: Arc::new(mel),
            encoder,
            audio: Vec::with_capacity(SAMPLES),
        }
    }

    /// Return each embedding with its exclusive end offset in this chunk.
    /// On error the front end resets itself. Call [`super::Detector::clear_window`]
    /// on each detector so no window spans the gap.
    ///
    /// A sample that is not audio, see [`check`](crate::audio::check), refuses
    /// the whole chunk before any of it is heard.
    pub fn process(&mut self, audio: &[f32]) -> Result<Vec<(usize, Embedding)>> {
        if let Err(bad) = check(audio) {
            self.reset();
            return Err(bad.into());
        }
        let mut embeddings = Vec::new();
        let mut end = 0;
        while end < audio.len() {
            let rest = &audio[end..];
            let (samples, _) = admit(&rest[..rest.len().min(self.wanted())]);
            let (used, result) = self.next_hop(&samples);
            end += used;
            if let Some(embedding) = result? {
                embeddings.push((end, embedding));
            }
        }
        Ok(embeddings)
    }

    /// Forget the audio and encoder history at a discontinuity.
    pub fn reset(&mut self) {
        self.audio.clear();
        self.encoder.reset();
    }

    /// The samples through the next hop, never zero. No more than that need be
    /// admitted at a time.
    pub(crate) fn wanted(&self) -> usize {
        SAMPLES - self.audio.len()
    }

    /// Make the next hop fail as a model does that goes wrong.
    #[cfg(all(test, feature = "listen"))]
    pub(crate) fn spoil(&mut self) {
        *self.audio.last_mut().expect("some audio") = f32::NAN;
    }

    /// Consume through one hop or the end of the slice.
    /// On failure the next sample starts a fresh window.
    pub(crate) fn next_hop(&mut self, audio: &[Sample]) -> (usize, Result<Option<Embedding>>) {
        let (used, window) = fill(&mut self.audio, audio);
        let result = match window {
            Some(window) => self
                .mel
                .compute(window)
                .and_then(|frames| self.encoder.push_hop(&frames)),
            None => Ok(None),
        };
        match &result {
            Err(_) => self.reset(),
            Ok(_) if self.audio.len() == SAMPLES => {
                self.audio.drain(..HOP);
            }
            Ok(_) => {}
        }
        (used, result)
    }
}

/// openWakeWord expects whole PCM-16 amplitudes, which end at full scale.
fn fill<'a>(buffer: &'a mut Vec<f32>, audio: &[Sample]) -> (usize, Option<&'a [f32; SAMPLES]>) {
    let take = audio.len().min(SAMPLES - buffer.len());
    let pcm = audio[..take].iter().map(|sample| to_pcm16(sample.get()));
    buffer.extend(pcm.map(f32::from));
    (take, buffer.first_chunk())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wake::fixtures;

    /// End offsets and bits.
    fn hear(front_end: &mut FrontEnd, audio: &[f32]) -> Vec<(usize, Vec<u32>)> {
        let embeddings = front_end.process(audio).expect("embeddings");
        let bits = |x: Embedding| x.iter().map(|x| x.to_bits()).collect();
        embeddings
            .into_iter()
            .map(|(end, x)| (end, bits(x)))
            .collect()
    }

    fn sweep(samples: usize, step: f32) -> Vec<f32> {
        (0..samples)
            .map(|i| 0.5 * (i as f32 * step).sin())
            .collect()
    }

    #[test]
    #[ignore = "requires the two openWakeWord base models"]
    fn a_clone_goes_on_by_itself_wherever_it_was_made() {
        let fresh = fixtures::front_end(&fixtures::model_dir());
        let audio = sweep(FrontEnd::FIRST_EMBEDDING_SAMPLES + 3 * HOP, 0.1);
        let expected = hear(&mut fresh.clone(), &audio);
        assert_eq!(expected.len(), 4);
        for hops in 0..12 {
            let (before, after) = audio.split_at(hops * HOP + 100);
            let mut first = fresh.clone();
            let start = hear(&mut first, before);
            let mut second = first.clone();
            // What one hears is nothing to the other.
            hear(&mut first.clone(), &sweep(3 * HOP, 0.3));
            for front_end in [&mut first, &mut second] {
                let rest = hear(front_end, after).into_iter();
                let rest = rest.map(|(end, x)| (before.len() + end, x));
                let found: Vec<_> = start.iter().cloned().chain(rest).collect();
                assert_eq!(found, expected, "{hops}");
            }
        }
    }

    #[test]
    #[ignore = "requires the two openWakeWord base models"]
    fn nothing_is_left_of_a_hop_that_failed_in_the_last_layer() {
        let mut front_end = fixtures::front_end(&fixtures::model_dir());
        let audio = sweep(FrontEnd::FIRST_EMBEDDING_SAMPLES + 2 * HOP, 0.1);
        let expected = hear(&mut front_end, &audio);
        assert_eq!(expected.len(), 3);
        front_end.encoder.spoil();
        assert!(front_end.process(&audio[..HOP]).is_err());
        assert_eq!(hear(&mut front_end, &audio), expected);
    }

    #[test]
    fn mel_inputs_overlap_by_the_history_for_any_chunk_size() {
        let audio: Vec<_> = (0..SAMPLES + 3 * HOP).map(|i| i as f32 / 32768.0).collect();
        let pcm: Vec<_> = audio.iter().map(|&s| f32::from(to_pcm16(s))).collect();
        let samples = crate::audio::samples(&audio);
        for chunk_size in [1, 341, HOP, audio.len()] {
            let mut buffer = Vec::new();
            let mut start = 0;
            for mut chunk in samples.chunks(chunk_size) {
                while !chunk.is_empty() {
                    let (used, input) = fill(&mut buffer, chunk);
                    chunk = &chunk[used..];
                    if let Some(input) = input {
                        assert_eq!(input[..], pcm[start..start + SAMPLES]);
                        start += HOP;
                        buffer.drain(..HOP);
                    }
                }
            }
            assert_eq!(start, 4 * HOP);
            assert_eq!(buffer, pcm[start..]);
        }
    }
}
