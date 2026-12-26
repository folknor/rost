use super::windows::{Earlier, Walk, Windows};
use super::{Engine, PreparedOptions};
use crate::cancel::{Cancel, Run};
use crate::error::Result;
use crate::mel::Input;
use crate::options::{AudioContext, TranscribeOptions};
use crate::report::TranscriptionReport;

/// A finished transcription that can be tried once more with another [`AudioContext`], as the same
/// search on the same audio.
///
/// It keeps the spectrogram, so the second one computes none. It holds no buffers of the engine.
pub struct Attempt<'a> {
    engine: &'a Engine,
    options: &'a PreparedOptions,
    input: Input<'a>,
    windows: Windows,
}

/// A second transcription that is known to need at least one window decoded.
pub struct Retry<'a> {
    first: &'a Attempt<'a>,
    context: AudioContext,
    /// Past the windows at the start that are taken from the first.
    walk: Walk<'a>,
}

impl<'a> Attempt<'a> {
    /// `options` are from this engine.
    pub(super) fn new(
        engine: &'a Engine,
        options: &'a PreparedOptions,
        input: Input<'a>,
        cancel: Cancel<'_>,
    ) -> Result<Self> {
        let plan = &options.plan;
        let walk = engine.walk(&input, plan, plan.audio_context);
        let mut windows = engine.run(&input, plan, walk, None, None, cancel)?;
        windows.report.mel = input.work;
        Ok(Self {
            engine,
            options,
            input,
            windows,
        })
    }

    pub fn report(&self) -> &TranscriptionReport {
        &self.windows.report
    }

    pub fn into_report(self) -> TranscriptionReport {
        self.windows.report
    }

    /// Prepares the same transcription with `context` in place of the audio context in the options.
    /// Nothing is decoded yet.
    ///
    /// `None` if every window is known to come out as before, so that the text would be the same.
    /// A window is if it has the same start, length and remaining audio. One that recovery tried in
    /// two parts also needs a context that gives the same length for any audio. Some windows are
    /// therefore decoded again to the same result.
    pub fn again_in(&self, context: AudioContext, cancel: Cancel<'_>) -> Result<Option<Retry<'_>>> {
        cancel.check()?;
        let mut walk = self.engine.walk(&self.input, &self.options.plan, context);
        let next = walk.next(Some(self.earlier()), cancel)?;
        Ok(next.map(|_| Retry {
            first: self,
            context,
            walk,
        }))
    }

    fn earlier(&self) -> Earlier<'_> {
        Earlier {
            windows: &self.windows,
            context: self.options.plan.audio_context,
        }
    }
}

impl Retry<'_> {
    /// Gives the text and times that a transcription from nothing would give. Windows that are
    /// known to come out as in the first attempt are taken from there and marked as
    /// [`reused`](crate::WindowReport::reused).
    pub fn run<'r>(self, run: impl Into<Run<'r>>) -> Result<TranscriptionReport> {
        let run = run.into();
        run.cancel.check()?;
        let Attempt {
            engine,
            options,
            input,
            ..
        } = self.first;
        let plan = engine.plan(TranscribeOptions {
            audio_context: self.context,
            ..options.options.clone()
        })?;
        let earlier = Some(self.first.earlier());
        // The spectrogram was counted in the first attempt.
        let windows = engine.in_turn(run, |cancel| {
            engine.run(input, &plan, self.walk, earlier, None, cancel)
        })?;
        Ok(windows.report)
    }
}
