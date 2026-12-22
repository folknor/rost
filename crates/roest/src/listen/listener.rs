use crate::audio::StreamPosition;

use super::recording::{Progress, Recording};
use super::words::Detectors;
use super::{
    DictationId, Dropped, Heard, Kept, Lost, Observation, Role, WakeWords, WordObservation,
};
use crate::segmentation::{Boundary, Seal, Sealed};
use crate::vad::{EndpointOptions, FRAME_SAMPLES, FrameBuffer, Score, Stream, Threshold};

// One bit per role preserves order only if no frame can span two embeddings.
const _: () = assert!(FRAME_SAMPLES <= crate::wake::HOP);

/// The listener keeps the reader's state with the recording it belongs to.
/// Refusing a start or a cut drops both before the next frame.
pub(crate) trait RecordingHook {
    type State;
    fn started(&mut self, id: DictationId) -> Option<Self::State>;
    fn continued(
        &mut self,
        id: DictationId,
        state: &mut Self::State,
        boundary: &Boundary,
        cut: Option<Sealed>,
    ) -> bool;
    fn finished(
        &mut self,
        id: DictationId,
        state: Self::State,
        boundary: Boundary,
        rest: Sealed,
        reason: Kept,
    );
    fn abandoned(&mut self, id: DictationId, reason: Dropped);
}

type Observer = dyn FnMut(StreamPosition, Observation<'_>) + Send;
type Frame = [f32; FRAME_SAMPLES];

trait FrameSource: Send {
    fn frame(
        &mut self,
        frame: &Frame,
        at: StreamPosition,
        recording: Option<DictationId>,
        observe: &mut Observer,
    ) -> (Heard, Score);
    fn reset(&mut self) {}
}

struct Models {
    words: Option<Detectors>,
    vad: Stream,
}

impl FrameSource for Models {
    fn frame(
        &mut self,
        frame: &Frame,
        at: StreamPosition,
        recording: Option<DictationId>,
        observe: &mut Observer,
    ) -> (Heard, Score) {
        // Feed every word in both states to keep its window warm.
        let heard = self.words.as_mut().map_or_else(Heard::default, |words| {
            words.hear(frame, at, |pos, words| {
                observe(pos, Observation::Words(words));
            })
        });
        let Some(id) = recording else {
            if heard.wake {
                self.vad.reset();
            }
            return (heard, Score::Failed);
        };
        let result = self.vad.push(frame);
        observe(at, Observation::Vad { id, result });
        (heard, result.map_or(Score::Failed, Score::Heard))
    }

    /// Only the words, which hear all audio. The wake word resets the VAD.
    fn reset(&mut self) {
        if let Some(words) = &mut self.words {
            words.reset();
        }
    }
}

enum Mode {
    Wake(EndpointOptions),
    Whole(Threshold),
}

/// Turns microphone audio into dictations. The VAD starts afresh at each
/// wake word that starts one. Whole frames preserve word order across input chunk boundaries.
///
/// When audio is lost, what comes next does not follow what came before:
///
/// - The words start over at once, with a [`WordObservation::Reset`]. A word
///   is not heard until new audio has filled its window, which typically takes
///   about two seconds.
/// - A recording under way ends. It is kept if it had enough speech in its
///   whole frames, and then ends with the samples of the unfinished frame,
///   which are not judged. An unfinished frame never continues after the gap.
/// - The VAD keeps its state until the next wake word resets it. Until then it
///   gets no audio.
/// - Positions and dictation IDs go on. A position counts every sample
///   received, also of an unfinished frame that was dropped, but not the time
///   or the samples that were lost.
///
/// An [open-ended](Self::open_ended) listener keeps its recording whatever is
/// in it. That was its only one, so it ignores all audio after a gap, unless
/// the gap came before the first sample.
pub struct Listener {
    mode: Mode,
    source: Box<dyn FrameSource>,
    observer: Box<Observer>,
    pub(crate) submit: bool,
}

impl Listener {
    /// The endpoint decides when to stop and its threshold where to cut.
    pub fn new(wake_words: WakeWords, vad: Stream, endpoint: EndpointOptions) -> Self {
        let submit = wake_words.word(Role::Submit).is_some();
        Self::from_source(
            Mode::Wake(endpoint),
            Models {
                words: Some(wake_words.detectors),
                vad,
            },
            submit,
        )
    }

    /// One dictation, starting at the first sample and ending with the input.
    ///
    /// Use this or [`Source::Whole`](crate::live::Source::Whole) for finite input.
    /// The driver keeps the recording until it hands off the final text or abandons
    /// the dictation. Cutting pieces bounds each decode, but the samples alone
    /// take 64 kB per second for the whole recording, plus spare capacity.
    /// For a microphone, [`Self::new`] limits each recording with [`EndpointOptions::max`].
    pub fn open_ended(vad: Stream, threshold: Threshold) -> Self {
        Self::from_source(Mode::Whole(threshold), Models { words: None, vad }, false)
    }

    fn from_source(mode: Mode, source: impl FrameSource + 'static, submit: bool) -> Self {
        Self {
            mode,
            source: Box::new(source),
            observer: Box::new(|_, _| {}),
            submit,
        }
    }

    /// Report observations with the exclusive end sample on the input clock.
    #[must_use]
    pub fn with_observer(
        mut self,
        observer: impl FnMut(StreamPosition, Observation<'_>) + Send + 'static,
    ) -> Self {
        self.observer = Box::new(observer);
        self
    }

    #[cfg(test)]
    pub(crate) fn scripted(
        script: impl FnMut() -> (Heard, Score) + Send + 'static,
        endpoint: EndpointOptions,
    ) -> Self {
        Self::from_source(Mode::Wake(endpoint), script, true)
    }
}

#[cfg(test)]
impl<F: FnMut() -> (Heard, Score) + Send> FrameSource for F {
    fn frame(
        &mut self,
        _: &Frame,
        _: StreamPosition,
        _: Option<DictationId>,
        _: &mut Observer,
    ) -> (Heard, Score) {
        self()
    }
}

struct Active<T> {
    id: DictationId,
    recording: Recording,
    state: T,
}

/// The single owner of the active recording and its identity.
pub(crate) struct Listening<T> {
    listener: Listener,
    partial: FrameBuffer,
    position: StreamPosition,
    last_id: Option<DictationId>,
    active: Option<Active<T>>,
}

impl<T> Listening<T> {
    pub fn new(listener: Listener) -> Self {
        Self {
            listener,
            partial: FrameBuffer::default(),
            position: StreamPosition::START,
            last_id: None,
            active: None,
        }
    }

    pub fn active(&self) -> Option<DictationId> {
        self.active.as_ref().map(|a| a.id)
    }

    pub fn cancel(&mut self, id: DictationId) -> bool {
        self.active.take_if(|a| a.id == id).is_some()
    }

    pub fn recording(&self) -> Option<(&T, &Boundary)> {
        let a = self.active.as_ref()?;
        Some((&a.state, a.recording.boundary()))
    }

    pub fn recording_mut(&mut self) -> Option<(&mut T, &Boundary)> {
        let a = self.active.as_mut()?;
        Some((&mut a.state, a.recording.boundary()))
    }

    fn start(
        &mut self,
        recording: Recording,
        at: StreamPosition,
        hook: &mut impl RecordingHook<State = T>,
    ) {
        let id = DictationId::next(self.last_id);
        self.last_id = Some(id);
        (self.listener.observer)(at, Observation::RecordingStarted { id });
        self.active = hook.started(id).map(|state| Active {
            id,
            recording,
            state,
        });
    }

    pub fn process(&mut self, mut audio: &[f32], hook: &mut impl RecordingHook<State = T>) {
        if let Mode::Whole(threshold) = self.listener.mode
            && self.position == StreamPosition::START
            && !audio.is_empty()
        {
            self.start(
                Recording::open_ended(threshold),
                StreamPosition::START,
                hook,
            );
        }
        self.position += audio.len();
        let mut partial = std::mem::take(&mut self.partial);
        while let Some(frame) = partial.next(&mut audio) {
            let at = self.position.before(audio.len());
            let (heard, score) =
                self.listener
                    .source
                    .frame(frame, at, self.active(), &mut *self.listener.observer);
            self.step(frame, at, heard, score, hook);
        }
        self.partial = partial;
    }

    fn step(
        &mut self,
        frame: &Frame,
        at: StreamPosition,
        heard: Heard,
        score: Score,
        hook: &mut impl RecordingHook<State = T>,
    ) {
        // A wake during a dictation must never cost the speech so far.
        let Some(mut active) = self.active.take() else {
            if heard.wake
                && let Mode::Wake(options) = &self.listener.mode
            {
                self.start(Recording::endpointed(options), at, hook);
            }
            return;
        };
        match active.recording.push(frame, score, heard) {
            Progress::Continued(cut) => {
                if cut.as_ref().is_some_and(|piece| piece.kind == Seal::Forced) {
                    (self.listener.observer)(at, Observation::ForcedCut { id: active.id });
                }
                if hook.continued(
                    active.id,
                    &mut active.state,
                    active.recording.boundary(),
                    cut,
                ) {
                    self.active = Some(active);
                }
            }
            Progress::Ended(outcome) => self.end(active, at, &[], outcome, hook),
        }
    }

    /// End at a gap in the audio. [`Listener`] says what survives it.
    pub fn lost(&mut self, reason: Lost, hook: &mut impl RecordingHook<State = T>) {
        let whole = matches!(self.listener.mode, Mode::Whole(_));
        if !whole {
            self.listener.source.reset();
            (self.listener.observer)(self.position, Observation::Words(WordObservation::Reset));
        }
        let tail = std::mem::take(&mut self.partial);
        if let Some(active) = self.active.take() {
            let outcome = if whole || active.recording.qualified() {
                Ok(Kept::AudioLost(reason))
            } else {
                Err(Dropped::AudioLost(reason))
            };
            self.end(active, self.position, tail.tail(), outcome, hook);
        }
    }

    fn end(
        &mut self,
        active: Active<T>,
        at: StreamPosition,
        tail: &[f32],
        outcome: Result<Kept, Dropped>,
        hook: &mut impl RecordingHook<State = T>,
    ) {
        (self.listener.observer)(
            at,
            Observation::RecordingEnded {
                id: active.id,
                outcome,
            },
        );
        match outcome {
            Ok(reason) => {
                let (boundary, rest) = active.recording.finish(tail);
                hook.finished(active.id, active.state, boundary, rest, reason);
            }
            Err(reason) => {
                let id = active.id;
                drop(active);
                hook.abandoned(id, reason);
            }
        }
    }
}

#[cfg(test)]
mod tests;
