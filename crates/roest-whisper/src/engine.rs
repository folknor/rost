use std::io::{Read, Seek};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use crate::cancel::Cancel;
use crate::cpu::{Isa, KernelLevel, physical_cores};
use crate::decoding::{Draft, Plan};
use crate::error::{Error, OptionError, Result};
use crate::kernels::{CacheFormat, Compute};
use crate::loader::{self, WeightFormat};
use crate::mel::Input;
use crate::model::Model;
use crate::options::{PreviewOptions, TranscribeOptions};
use crate::report::TranscriptionReport;

mod clip;
#[cfg(feature = "bench")]
mod first_window;
mod pass;
mod pause;
mod recovery;
#[cfg(test)]
mod tests;
mod windows;

pub use clip::GrowingClip;
#[cfg(feature = "bench")]
pub use first_window::FirstWindow;
use pass::{Pass, Workspace};
use windows::{TailPolicy, transcribe_windows};

/// How to load and run a model. The defaults suit most programs. The weight and cache formats are
/// there to compare speed and text.
#[derive(Clone, Copy, Debug, Default)]
pub struct EngineOptions {
    /// Select a kernel level for this engine, including score reductions.
    /// Defaults to the best supported level. Loading fails if the CPU lacks
    /// the requested instructions. This does not change the compiler target.
    pub level: Option<KernelLevel>,
    /// Threads that compute, the calling one included. By default one per physical core when known,
    /// otherwise one per logical CPU. Linux uses the loading thread's affinity mask and
    /// caps the count at available parallelism, which can reflect a CPU quota.
    /// Loading returns [`Error::Threads`] if the pool
    /// cannot represent the count or start all the requested workers.
    pub threads: Option<NonZeroUsize>,
    /// Defaults to the stored format on every CPU. Expanding q5_0 also skips
    /// activation quantization and can change the text.
    pub encoder_weights: WeightFormat,
    /// The same for the decoder, which can differ from the encoder.
    pub decoder_weights: WeightFormat,
    /// Storage for decoder cross-attention keys and values. Defaults to [`CacheFormat::F32`].
    pub audio_cache: CacheFormat,
}

/// A loaded model, ready to transcribe.
///
/// Threads can share the weights and the thread pool without affecting one another's text.
/// Each concurrent transcription needs its own workspace, which can take hundreds of megabytes.
/// The engine keeps at most one idle workspace so that successive calls can reuse its buffers,
/// even after cancellation.
pub struct Engine {
    identity: Arc<()>,
    model: Model,
    compute: Compute,
    audio_cache: CacheFormat,
    spare: Mutex<Option<Box<Workspace>>>,
    pub(crate) tail: TailPolicy,
    #[cfg(any(test, feature = "bench"))]
    pub(crate) observe_window: Option<fn(crate::Frames, crate::Frames, crate::Frames)>,
}

/// Validated options and tokenized prompt for a particular loaded engine.
///
/// The engine is checked at run time rather than tied by a lifetime, so that options can be
/// kept beside an `Arc<Engine>`.
pub struct PreparedOptions {
    identity: Arc<()>,
    plan: Plan,
}

/// The plan for repeated previews on a particular engine.
pub struct PreparedPreview(PreparedOptions);

impl Engine {
    /// Loads a Whisper model in whisper.cpp's legacy GGML format, not GGUF. Its tensors can be `f32`
    /// or `f16`, and its matrices also q5_0. Other quantizations, such as q5_1 and q8_0, are refused.
    ///
    /// In each self-attention block the query, key and value weight matrices must all be
    /// q5_0 or all floating point (f16 and f32 may mix). The same rule applies to each
    /// decoder cross-attention key and value pair. Groups may differ across layers.
    /// The loader checks these groups before expanding weights with [`WeightFormat::F32`].
    ///
    /// A damaged or unsupported file is an [`Error::ModelFile`], whose
    /// [`source`](std::error::Error::source) says what is wrong.
    pub fn load(path: &Path, options: &EngineOptions) -> Result<Self> {
        let isa = options.level.map_or_else(|| Ok(Isa::detect()), Isa::new)?;
        Self::build(loader::open(path)?, isa, options)
    }

    /// `isa` is the level that `options` ask for, checked before the file was opened.
    fn build(
        file: loader::ModelFile<'_, impl Read + Seek>,
        isa: Isa,
        options: &EngineOptions,
    ) -> Result<Self> {
        let threads = options.threads.unwrap_or_else(physical_cores);
        let compute = Compute::new(isa, threads)?;
        let model = loader::build(
            file,
            &compute,
            options.encoder_weights,
            options.decoder_weights,
        )?;
        Ok(Self {
            model,
            compute,
            audio_cache: options.audio_cache,
            spare: Mutex::default(),
            identity: Arc::new(()),
            tail: TailPolicy::DEFAULT,
            #[cfg(any(test, feature = "bench"))]
            observe_window: None,
        })
    }

    /// The level of the kernels it computes with.
    pub fn level(&self) -> KernelLevel {
        self.compute.isa().level()
    }

    /// The threads it computes with, the calling one included.
    pub fn threads(&self) -> usize {
        self.compute.threads()
    }

    /// Check the language, tokenize the prompt and resolve the search limits once.
    pub fn prepare_options(&self, options: TranscribeOptions) -> Result<PreparedOptions> {
        Ok(PreparedOptions {
            identity: Arc::clone(&self.identity),
            plan: Plan::new(
                &self.model.vocab,
                options,
                self.model.decoder.layout.dims().text_context,
            )?,
        })
    }

    /// Validate options for repeated speculative previews.
    pub fn prepare_preview_options(&self, options: PreviewOptions) -> Result<PreparedPreview> {
        self.prepare_options(options.into_options())
            .map(PreparedPreview)
    }

    fn checked_options<'a>(&self, prepared: &'a PreparedOptions) -> Result<&'a Plan> {
        if !Arc::ptr_eq(&self.identity, &prepared.identity) {
            return Err(Error::Options(OptionError::WrongEngine));
        }
        Ok(&prepared.plan)
    }

    /// Transcribes 16 kHz mono audio of any length.
    ///
    /// Each window starts where the one before says. A window starts only if more than ten
    /// complete 10 ms frames remain. With [`crate::Timing::Recover`], if a 30 s window would
    /// leave 11 to 99 frames, the engine can end it at a pause 20 to 26 s into the window.
    /// The audio context applies to that shorter span. Without a suitable pause the short
    /// window remains. Fixed contexts keep their usual boundaries.
    ///
    /// With [`crate::Timing::Recover`], a timed text that ends early with substantial
    /// sound left may be tried once more in two independent parts. Each uses the configured
    /// audio context. This does not change where the next window starts.
    ///
    /// Prepare options on this engine with [`Self::prepare_options`].
    pub fn transcribe(
        &self,
        samples: &[f32],
        options: &PreparedOptions,
        cancel: Cancel<'_>,
    ) -> Result<TranscriptionReport> {
        let plan = self.checked_options(options)?;
        let input = Input::new(&self.model.mel_filters, &self.compute, samples, cancel)?;
        self.run(&input, plan, None, cancel)
    }

    /// Transcribe a sample range of a growing clip as an independent clip.
    /// The same options, timestamps, recovery and scale apply as in [`Self::transcribe`]
    /// on exactly those samples. A different filter bank or start resets reuse.
    pub fn transcribe_range(
        &self,
        clip: &GrowingClip,
        range: Range<usize>,
        options: &PreparedOptions,
        cancel: Cancel<'_>,
    ) -> Result<TranscriptionReport> {
        let plan = self.checked_options(options)?;
        let input = self.section(clip, range, cancel)?;
        self.run(&input, plan, None, cancel)
    }

    /// Tentative text from a sample range of a growing clip. The words that the last preview from
    /// the same start chose in its first window are checked together on the new audio, which is
    /// faster than finding them one by one. No word is forced, whether or not a reader has seen it.
    pub fn preview(
        &self,
        clip: &GrowingClip,
        range: Range<usize>,
        options: &PreparedPreview,
        cancel: Cancel<'_>,
    ) -> Result<TranscriptionReport> {
        let plan = self.checked_options(&options.0)?;
        let start = range.start;
        let input = self.section(clip, range, cancel)?;
        let mut draft = clip.draft(&self.identity, start);
        let report = self.run(&input, plan, Some(&mut draft), cancel)?;
        // Without a window the draft is only a snapshot, possibly already stale.
        if !report.windows.is_empty() {
            clip.remember(&self.identity, start, draft);
        }
        Ok(report)
    }

    fn section<'a>(
        &self,
        clip: &'a GrowingClip,
        range: Range<usize>,
        cancel: Cancel<'_>,
    ) -> Result<Input<'a>> {
        clip.spectrogram
            .section(range, &self.model.mel_filters, &self.compute, cancel)
    }

    /// Only a preview has a draft, and only its first window uses and replaces it.
    fn run(
        &self,
        input: &Input<'_>,
        plan: &Plan,
        mut draft: Option<&mut Draft>,
        cancel: Cancel<'_>,
    ) -> Result<TranscriptionReport> {
        let pass = Pass {
            engine: self,
            plan,
            input,
            cancel,
        };
        // Only move the box under the lock. A panic during transcription drops it.
        let spare = || self.spare.lock().unwrap_or_else(PoisonError::into_inner);
        let available = spare().take();
        let mut workspace = available.unwrap_or_default();
        let policy = if plan.recover {
            self.tail
        } else {
            TailPolicy::OFF
        };
        let windows = transcribe_windows(input.samples, plan.audio_context, policy, |window| {
            let decoded = pass.window(&mut workspace, window, draft.take())?;
            #[cfg(any(test, feature = "bench"))]
            if let Some(observe) = self.observe_window {
                observe(window.start, window.longest_advance(), decoded.advance);
            }
            Ok(decoded)
        });
        // Return it even on error. Free any other caller's buffers outside the lock.
        let previous = spare().replace(workspace);
        drop(previous);
        let windows = windows?;
        Ok(TranscriptionReport {
            transcript: windows.transcript,
            windows: windows.reports,
            mel: input.work,
        })
    }
}
