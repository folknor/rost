use super::Engine;
use super::pass::Workspace;
use crate::mel::log_mel;
use crate::{BeamWidth, Cancel, ContextLength, Frames, Result};

/// A transcription up to its first token, by the engine's own code: the spectrogram of the whole
/// clip, the encoder over the first window, and a decoder made ready with the audio's keys and
/// values in every layer.
///
/// Like the transcriptions of an engine, each run computes in the buffers of the one before.
pub struct FirstWindow<'a> {
    engine: &'a Engine,
    length: ContextLength,
    beam: BeamWidth,
    workspace: Workspace,
}

impl<'a> FirstWindow<'a> {
    /// For windows of `length`, and a decoder ready for `beam` texts.
    pub fn new(engine: &'a Engine, length: ContextLength, beam: BeamWidth) -> Self {
        Self {
            engine,
            length,
            beam,
            workspace: Workspace::default(),
        }
    }

    /// Calls `mel_ready` once the spectrogram is there. A clip too short to transcribe is encoded
    /// all the same.
    pub fn run(&mut self, samples: &[f32], mel_ready: impl FnOnce()) -> Result<()> {
        let Engine { model, compute, .. } = self.engine;
        let Workspace { audio, decoder, .. } = &mut self.workspace;
        let cancel = Cancel::never();
        let mel = log_mel(&model.mel_filters, compute, samples, cancel)?;
        mel_ready();
        let mel = mel.after(Frames::ZERO);
        let capacity = self.beam.get().into();
        self.engine
            .stream(decoder, audio, (mel, self.length), None, capacity, cancel)?;
        Ok(())
    }
}
