use std::num::NonZeroUsize;
use std::path::Path;

use crate::cancel::Cancel;
use crate::error::Result;
use crate::kernels::{Compute, Isa};
use crate::loader;
use crate::model::Model;
use crate::options::TranscribeOptions;
use crate::pool::physical_cores;
use crate::transcript::Transcript;

/// How to load and run a model.
#[derive(Clone, Copy, Debug, Default)]
pub struct EngineOptions {
    /// Threads that compute, the calling one included. By default one per physical core: a second
    /// thread on a core adds nothing to kernels that keep its arithmetic units busy.
    pub threads: Option<NonZeroUsize>,
    pub encoder_weights: WeightFormat,
    pub decoder_weights: WeightFormat,
}

/// The form the weight matrices are kept in. Which one is faster depends on the CPU, and can differ
/// between encoder and decoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeightFormat {
    /// As in the file, with half-precision floats widened to `f32`.
    #[default]
    AsStored,
    /// Everything expanded to `f32`.
    F32,
}

/// A loaded model, ready to transcribe.
///
/// It can be shared between threads. Transcriptions share nothing but the weights and the thread
/// pool, so one never affects another's text, only its speed.
pub struct Engine {
    model: Model,
    compute: Compute,
}

impl Engine {
    pub fn load(path: &Path, options: &EngineOptions) -> Result<Self> {
        let isa = Isa::detect();
        let threads = options.threads.unwrap_or_else(physical_cores);
        let compute = Compute::new(isa, threads)?;
        let model = loader::load(path, isa, options.encoder_weights, options.decoder_weights)?;
        Ok(Self { model, compute })
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    pub fn compute(&self) -> &Compute {
        &self.compute
    }

    /// Transcribes 16 kHz mono audio of any length. Less than 100 ms, whether a whole clip or what
    /// is left after its last window, is too short to hold speech and gives no text.
    pub fn transcribe(
        &self,
        samples: &[f32],
        options: &TranscribeOptions,
        cancel: Cancel<'_>,
    ) -> Result<Transcript> {
        options.validate()?;
        cancel.check()?;
        todo!(
            "loop over the windows of {} samples: mel, encode, decode",
            samples.len()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_engine_can_be_shared_between_threads() {
        fn shared<T: Send + Sync>() {}
        shared::<Engine>();
    }
}
