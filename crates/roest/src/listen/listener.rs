use std::time::Duration;

use crate::audio::{Sample, StreamPosition};

use super::recording::{LastSaid, Progress, Recording};
use super::words::Detectors;
use super::{
    DictationId, Dropped, Heard, Kept, Lost, Observation, Role, WakeWords, WordKept,
    WordObservation,
};
use crate::segmentation::{Boundary, Seal, Sealed};
use crate::vad::{EndpointOptions, FRAME_SAMPLES, FrameBuffer, Frames, Score, Stream, Threshold};

// One bit per role preserves order only if no frame can span two embeddings.
const _: () = assert!(FRAME_SAMPLES <= crate::wake::HOP);

/// The listener keeps the reader's state with the recording it belongs to.
pub(crate) trait RecordingHook {
    type State;
    fn started(&mut self, id: DictationId) -> Self::State;
    fn continued(
        &mut self,
        id: DictationId,
        state: &mut Self::State,
        boundary: &Boundary,
        cut: Option<Sealed>,
        silence_left: Option<Frames>,
    );
    fn finished(
        &mut self,
        id: DictationId,
        state: Self::State,
        boundary: Boundary,
        rest: Sealed,
        reason: Kept,
        length: Duration,
    );
    fn abandoned(&mut self, id: DictationId, reason: Dropped);
}

type Observer = dyn FnMut(StreamPosition, Observation<'_>) + Send;
type Frame = [Sample; FRAME_SAMPLES];

trait FrameSource: Send {
    fn words(&mut self, audio: &[Sample], at: StreamPosition, observe: &mut Observer) -> Heard;

    fn frame(
        &mut self,
        frame: &Frame,
        at: StreamPosition,
        recording: Option<DictationId>,
        observe: &mut Observer,
    ) -> (Heard, Score);

    /// Whether the submit word just heard is alone in what was last said,
    /// which ends with the audio it was heard in.
    fn submit_alone(&mut self, said: &LastSaid) -> Result<(), WordKept>;

    fn reset(&mut self) {}
}

struct Models {
    words: Option<Detectors>,
    vad: Stream,
}

impl FrameSource for Models {
    fn words(&mut self, audio: &[Sample], at: StreamPosition, observe: &mut Observer) -> Heard {
        self.words.as_mut().map_or_else(Heard::default, |words| {
            words.hear(audio, at, |pos, words| {
                observe(pos, Observation::Words(words));
            })
        })
    }

    fn frame(
        &mut self,
        frame: &Frame,
        at: StreamPosition,
        recording: Option<DictationId>,
        observe: &mut Observer,
    ) -> (Heard, Score) {
        // The program observes every role in both states. Even without an
        // observer, scoring only at a transition could miss a classifier
        // failure that clears its window but leaves its last high score held.
        let heard = self.words(frame, at, observe);
        let Some(id) = recording else {
            if heard.wake {
                self.vad.reset();
            }
            return (heard, Score::Failed);
        };
        let result = self.vad.push_samples(frame);
        observe(at, Observation::Vad { id, result });
        (heard, result.map_or(Score::Failed, Score::Heard))
    }

    fn submit_alone(&mut self, said: &LastSaid) -> Result<(), WordKept> {
        self.words
            .as_mut()
            .map_or(Err(WordKept::CheckFailed), |words| words.submit_alone(said))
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
/// - The words hear the unfinished frame before [`WordObservation::Reset`].
///   A final wake is reported but starts nothing since no audio follows it
///   before the gap. Cancel and submit still end an active recording, in
///   that order of priority. Submit keeps the recording however short the
///   speech in it is. After reset each word needs fresh audio to fill its
///   window, which typically takes about two seconds.
/// - Otherwise a recording is kept if it had enough speech in its
///   whole frames, and then ends with the samples of the unfinished frame,
///   which the VAD never judges. What of its end is transcribed is another
///   matter, see [`live`](crate::live). An unfinished frame never continues after the gap.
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
    /// Starts a fresh session at sample zero, clearing word and VAD history.
    /// The endpoint decides when to stop and its threshold where to cut.
    pub fn new(wake_words: WakeWords, mut vad: Stream, endpoint: EndpointOptions) -> Self {
        vad.reset();
        let submit = wake_words.word(Role::Submit).is_some();
        Self::from_source(
            Mode::Wake(endpoint),
            Models {
                words: Some(wake_words.into_fresh_detectors()),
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
    pub fn open_ended(mut vad: Stream, threshold: Threshold) -> Self {
        vad.reset();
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
    // There is no sound in these scripts, so only the pauses decide.
    fn submit_alone(&mut self, _: &LastSaid) -> Result<(), WordKept> {
        Ok(())
    }

    // These scripts supply one result per whole frame only.
    fn words(&mut self, _: &[Sample], _: StreamPosition, _: &mut Observer) -> Heard {
        Heard::default()
    }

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
    began: StreamPosition,
    recording: Recording,
    state: T,
}

/// The single owner of the active recording and its identity.
pub(crate) struct Listening<T> {
    listener: Listener,
    partial: FrameBuffer<Sample>,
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
        let id = self
            .last_id
            .map_or_else(DictationId::first, DictationId::next);
        self.last_id = Some(id);
        (self.listener.observer)(at, Observation::RecordingStarted { id });
        self.active = Some(Active {
            id,
            began: at,
            recording,
            state: hook.started(id),
        });
    }

    pub fn process(&mut self, mut audio: &[Sample], hook: &mut impl RecordingHook<State = T>) {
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
        // A rise inside an unfinished frame cannot start a recording yet.
        // If a gap comes first, lost() honors only the ending words.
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
        let source = &mut self.listener.source;
        let alone = |said: &LastSaid| source.submit_alone(said);
        // From here on the samples are only kept and cut, never judged. The engine that gets them
        // takes plain numbers, and the check of a submit word goes through an entrance again.
        let frame = frame.map(Sample::get);
        match active.recording.advance(&frame, score, heard, alone) {
            Progress::Continued(cut) => {
                if cut.as_ref().is_some_and(|piece| piece.kind == Seal::Forced) {
                    (self.listener.observer)(at, Observation::ForcedCut { id: active.id });
                }
                let sealed = cut.is_some();
                hook.continued(
                    active.id,
                    &mut active.state,
                    active.recording.boundary(),
                    cut,
                    active.recording.silence_left(),
                );
                if sealed {
                    active.recording.release_cut();
                }
                self.active = Some(active);
            }
            Progress::Ended(outcome) => self.end(active, at, &[], outcome, hook),
        }
    }

    /// End at a gap in the audio. [`Listener`] says what survives it.
    pub fn lost(&mut self, reason: Lost, hook: &mut impl RecordingHook<State = T>) {
        let whole = matches!(self.listener.mode, Mode::Whole(_));
        let partial = std::mem::take(&mut self.partial);
        let samples = partial.tail();
        let tail: Vec<f32> = samples.iter().copied().map(Sample::get).collect();
        let mut command = None;
        if !whole {
            if !tail.is_empty() {
                let at = self.position;
                let source = &mut self.listener.source;
                let heard = source.words(samples, at, &mut *self.listener.observer);
                // Before the reset, while the words know where one was heard.
                command = self.active.as_mut().and_then(|active| {
                    let alone = |said: &LastSaid| source.submit_alone(said);
                    active.recording.command(heard, &tail, alone)
                });
            }
            self.listener.source.reset();
            (self.listener.observer)(self.position, Observation::Words(WordObservation::Reset));
        }
        if let Some(active) = self.active.take() {
            let outcome = if let Some(command) = command {
                command
            } else if whole || active.recording.qualified() {
                Ok(Kept::AudioLost(reason))
            } else {
                Err(Dropped::AudioLost(reason))
            };
            self.end(active, self.position, &tail, outcome, hook);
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
        if let Some(word) = active.recording.submit_word() {
            (self.listener.observer)(
                at,
                Observation::SubmitWord {
                    id: active.id,
                    word,
                },
            );
        }
        (self.listener.observer)(
            at,
            Observation::RecordingEnded {
                id: active.id,
                outcome,
            },
        );
        match outcome {
            Ok(reason) => {
                // A removed submit word includes everything after its start.
                let tail: &[f32] = match reason {
                    Kept::SubmitWord { removed: true } => &[],
                    _ => tail,
                };
                // Of all that was listened to, also what does not go on from here.
                let length = at.time() - active.began.time();
                let (boundary, rest) = active.recording.finish(tail);
                hook.finished(active.id, active.state, boundary, rest, reason, length);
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
