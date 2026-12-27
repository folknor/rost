use std::io::{Read, Seek};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use crate::cancel::{Cancel, Run};
use crate::cpu::{Isa, KernelLevel, physical_cores};
use crate::decoding::{Draft, Plan};
use crate::error::{Error, OptionError, Result};
use crate::kernels::{CacheFormat, Compute};
use crate::loader::{self, WeightFormat};
use crate::mel::Input;
use crate::model::Model;
use crate::options::{AudioContext, PreviewOptions, TranscribeOptions};
use crate::report::TranscriptionReport;

mod attempt;
mod clip;
#[cfg(feature = "bench")]
mod first_window;
mod pass;
mod pause;
mod recovery;
#[cfg(test)]
mod tests;
mod turns;
mod windows;

pub use attempt::{Attempt, Retry};
pub use clip::GrowingClip;
#[cfg(feature = "bench")]
pub use first_window::{FirstWindow, MelTiming, PromptTiming, prefill, spectrogram};
use pass::{Pass, Workspace};
use turns::Turns;
use windows::{Earlier, TailPolicy, Walk, Windows};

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
/// Threads can share the weights and the thread pool without affecting one another's text. They
/// take turns, and [`Priority`](crate::Priority) says who goes first.
/// Each concurrent transcription needs its own workspace, which can take hundreds of megabytes.
/// The engine keeps at most one idle workspace so that successive calls can reuse its buffers,
/// even after cancellation. A workspace can also keep one preview's scaled mel input and
/// convolution output, each bounded by the model's audio context.
pub struct Engine {
    identity: Arc<()>,
    model: Model,
    compute: Compute,
    audio_cache: CacheFormat,
    spare: Mutex<Option<Box<Workspace>>>,
    turns: Turns,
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
    /// What the plan was made of, to make one for another audio context.
    options: TranscribeOptions,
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
        Self::assemble(file, options, compute)
    }

    #[cfg(feature = "bench")]
    pub(crate) fn experimental(
        path: &Path,
        options: &EngineOptions,
        experiment: crate::bench::Experiment,
    ) -> Result<Self> {
        let isa = options.level.map_or_else(|| Ok(Isa::detect()), Isa::new)?;
        let file = loader::open(path)?;
        let compute = Compute::configured(
            isa,
            options.threads.unwrap_or_else(physical_cores),
            experiment,
        )?;
        Self::assemble(file, options, compute)
    }

    fn assemble(
        file: loader::ModelFile<'_, impl Read + Seek>,
        options: &EngineOptions,
        compute: Compute,
    ) -> Result<Self> {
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
            turns: Turns::default(),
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
            plan: self.plan(options.clone())?,
            options,
        })
    }

    fn plan(&self, options: TranscribeOptions) -> Result<Plan> {
        let text_context = self.model.network.layout().dims().text_context;
        Plan::new(&self.model.vocab, options, text_context)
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
    pub fn transcribe<'r>(
        &self,
        samples: &[f32],
        options: &PreparedOptions,
        run: impl Into<Run<'r>>,
    ) -> Result<TranscriptionReport> {
        self.attempt(samples, options, run)
            .map(Attempt::into_report)
    }

    /// Like [`Self::transcribe`], for a caller that may want to
    /// [try once more](Attempt::again_in) with more or less of the audio context.
    pub fn attempt<'a, 'r>(
        &'a self,
        samples: &'a [f32],
        options: &'a PreparedOptions,
        run: impl Into<Run<'r>>,
    ) -> Result<Attempt<'a>> {
        self.checked_options(options)?;
        self.in_turn(run.into(), |cancel| {
            let input = Input::new(&self.model.mel_filters, &self.compute, samples, cancel)?;
            Attempt::new(self, options, input, cancel)
        })
    }

    /// Transcribe a sample range of a growing clip as an independent clip.
    /// The same options, timestamps, recovery and scale apply as in [`Self::transcribe`]
    /// on exactly those samples. A different filter bank or start resets reuse.
    pub fn transcribe_range<'r>(
        &self,
        clip: &GrowingClip,
        range: Range<usize>,
        options: &PreparedOptions,
        run: impl Into<Run<'r>>,
    ) -> Result<TranscriptionReport> {
        self.attempt_range(clip, range, options, run)
            .map(Attempt::into_report)
    }

    /// [`Self::attempt`] for a sample range of a growing clip.
    pub fn attempt_range<'a, 'r>(
        &'a self,
        clip: &'a GrowingClip,
        range: Range<usize>,
        options: &'a PreparedOptions,
        run: impl Into<Run<'r>>,
    ) -> Result<Attempt<'a>> {
        self.checked_options(options)?;
        self.in_turn(run.into(), |cancel| {
            let input = self.section(clip, range, cancel)?;
            Attempt::new(self, options, input, cancel)
        })
    }

    /// Tentative text from a sample range of a growing clip. The words that the last preview from
    /// the same start chose in its first window are checked together on the new audio, which is
    /// faster than finding them one by one. No word is forced, whether or not a reader has seen it.
    pub fn preview<'r>(
        &self,
        clip: &GrowingClip,
        range: Range<usize>,
        options: &PreparedPreview,
        run: impl Into<Run<'r>>,
    ) -> Result<TranscriptionReport> {
        let plan = self.checked_options(&options.0)?;
        self.in_turn(run.into(), |cancel| {
            self.preview_with(plan, clip, range, cancel)
        })
    }

    fn preview_with(
        &self,
        plan: &Plan,
        clip: &GrowingClip,
        range: Range<usize>,
        cancel: Cancel<'_>,
    ) -> Result<TranscriptionReport> {
        let start = range.start;
        let input = self.section(clip, range, cancel)?;
        let mut draft = clip.draft(&self.identity, start);
        let walk = self.walk(&input, plan, plan.audio_context);
        let mut report = self
            .run(&input, plan, walk, None, Some(&mut draft), cancel)?
            .report;
        report.mel = input.work;
        // Without a window the draft is only a snapshot, possibly already stale.
        if !report.windows.is_empty() {
            clip.remember(&self.identity, start, draft);
        }
        Ok(report)
    }

    /// Calls `work` when it is the turn of `run`. The questions that `work` asks are where others
    /// can go first. All that computes for a caller has to go through here, once: a run that held the
    /// turn and entered again would wait for itself.
    fn in_turn<T>(&self, run: Run<'_>, work: impl FnOnce(Cancel<'_>) -> Result<T>) -> Result<T> {
        let turn = self.turns.enter(run)?;
        work(Cancel::when(&|| turn.pass().is_err()))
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

    /// `context` can be another one than that of `plan`, which then only says whether to recover.
    fn walk<'a>(&self, input: &Input<'a>, plan: &Plan, context: AudioContext) -> Walk<'a> {
        let policy = if plan.recover {
            self.tail
        } else {
            TailPolicy::OFF
        };
        Walk::new(input.samples, context, policy)
    }

    /// Only a preview has a draft, and only its first window uses and replaces it.
    /// A dictation final usually chooses a timestamp first and branches immediately.
    /// Even a perfect guess of its words cannot skip a pass with competing parents.
    fn run(
        &self,
        input: &Input<'_>,
        plan: &Plan,
        walk: Walk<'_>,
        earlier: Option<Earlier<'_>>,
        mut draft: Option<&mut Draft>,
        cancel: Cancel<'_>,
    ) -> Result<Windows> {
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
        let windows = walk.finish(earlier, cancel, |window| {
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
        windows
    }
}
