// The listener is driven only by `live`, through its hook.
#![cfg_attr(not(feature = "live"), allow(dead_code))]

use crate::listen::{Heard, Observation, Role, WakeWords};
use crate::segmentation::{Boundary, Recording, Sealed};
use crate::vad::{End, EndpointOptions, FRAME_SAMPLES, FrameBuffer, Stream, Threshold};

/// What happened in the audio. The audio itself stays in the recording, whose
/// ranges count from its start; the hook reads it from there.
pub(crate) enum Event {
    /// The wake word was heard and a dictation began.
    Started { dictation_id: u64 },
    /// A piece of the dictation was cut off, and the dictation goes on. The
    /// hook was given the cut itself.
    Piece,
    /// The dictation is over and keeps what was said.
    Finished { reason: &'static str },
    /// The dictation is over and nothing of it should be typed.
    Abandoned { reason: &'static str },
}

/// The reader of each recording. It sees the same frames, scores and cuts as
/// the listener, at the moment the listener makes them. This module does not
/// know what reads it.
pub(crate) trait RecordingHook {
    /// The recording goes on after a frame. `cut` is the piece cut on it.
    fn continued(&mut self, boundary: &Boundary, cut: Option<Sealed>);

    /// The recording is over and keeps what was said: `rest` is the last
    /// piece. `word_removed` says whether a submit word was taken off first.
    fn finished(&mut self, boundary: Boundary, rest: Sealed, word_removed: bool);

    /// Hand on an event. `false` drops the recording.
    fn event(&mut self, event: Event) -> bool;
}

type Observer = Box<dyn FnMut(u64, Observation<'_>) + Send>;

/// Gives each frame its words and its speech probability, `None` for a
/// failed frame.
#[cfg(all(test, feature = "live"))]
pub(crate) type Script = Box<dyn FnMut(&[f32; FRAME_SAMPLES]) -> (Heard, Option<f32>) + Send>;

/// What hears the words and the speech. Outside tests there is one kind.
// One per listener, so the sizes of the kinds do not matter.
#[allow(clippy::large_enum_variant)]
enum Ears {
    Models {
        wake_words: WakeWords,
        vad: Stream,
    },
    /// No words: the whole input is one recording, from its first sample to
    /// [`Listener::end_of_input`], with no endpoint of its own.
    Speech {
        vad: Stream,
        threshold: Threshold,
        /// The recording has begun.
        started: bool,
    },
    /// Scores from a test, in place of the models.
    #[cfg(all(test, feature = "live"))]
    Scripted {
        script: Script,
        /// The probability the script gave the current frame.
        next: Option<f32>,
    },
}

/// Turns microphone audio into dictations: wake word, recording, end.
///
/// Works in whole VAD frames, so that the result does not depend on how the
/// audio was divided on arrival. A frame is too short to give a word two
/// scores, so words are also heard in the order they were said. In a frame
/// with several, cancel wins over submit.
pub struct Listener {
    /// When a dictation after a wake word is over. `None` for an open-ended
    /// listener, which has no wake word.
    endpoint: Option<EndpointOptions>,
    ears: Ears,
    dictation_id: u64,
    /// Audio waiting to become a whole frame.
    partial: FrameBuffer,
    /// Input samples so far.
    position: u64,
    dictation: Option<Recording>,
    observer: Option<Observer>,
}

impl Listener {
    /// `endpoint` decides when a dictation is over, and its threshold where it
    /// can be cut. The VAD starts afresh at each wake word.
    pub fn new(wake_words: WakeWords, vad: Stream, endpoint: EndpointOptions) -> Self {
        Self::with_ears(Ears::Models { wake_words, vad }, Some(endpoint))
    }

    /// A listener for a recording that is all one dictation, such as a file:
    /// it starts at the first sample and ends only at
    /// [`Self::end_of_input`]. Pieces are cut as in a dictation.
    pub fn open_ended(vad: Stream, threshold: Threshold) -> Self {
        Self::with_ears(
            Ears::Speech {
                vad,
                threshold,
                started: false,
            },
            None,
        )
    }

    /// A listener whose words and scores come from `script`, which hears
    /// a submit word.
    #[cfg(all(test, feature = "live"))]
    pub(crate) fn scripted(script: Script, endpoint: EndpointOptions) -> Self {
        Self::with_ears(Ears::Scripted { script, next: None }, Some(endpoint))
    }

    fn with_ears(ears: Ears, endpoint: Option<EndpointOptions>) -> Self {
        Self {
            endpoint,
            ears,
            dictation_id: 0,
            partial: FrameBuffer::default(),
            position: 0,
            dictation: None,
            observer: None,
        }
    }

    /// Report each [`Observation`] to `observer`, with the number of input
    /// samples fed before the end of the audio it is about.
    #[must_use]
    pub fn with_observer(
        mut self,
        observer: impl FnMut(u64, Observation<'_>) + Send + 'static,
    ) -> Self {
        self.observer = Some(Box::new(observer));
        self
    }

    /// Feed audio samples (16kHz mono f32). Events go to `hook` before any
    /// later audio is looked at. If it refuses one, the current dictation is
    /// dropped.
    pub(crate) fn process_with<H: RecordingHook>(&mut self, mut audio: &[f32], hook: &mut H) {
        let start = self.position;
        let len = audio.len();
        if let Ears::Speech {
            threshold, started, ..
        } = &mut self.ears
            && !*started
            && len > 0
        {
            *started = true;
            self.dictation = Some(Recording::new(*threshold, None));
            self.dictation_id += 1;
            let dictation_id = self.dictation_id;
            self.observe(start, Observation::RecordingStarted { dictation_id });
            if !hook.event(Event::Started { dictation_id }) {
                self.dictation = None;
            }
        }
        let mut partial = std::mem::take(&mut self.partial);
        while let Some(frame) = partial.next(&mut audio) {
            let at = start + (len - audio.len()) as u64;
            if let Some(event) = self.frame(frame, at, hook)
                && !hook.event(event)
            {
                self.dictation = None;
            }
        }
        self.partial = partial;
        self.position = start + len as u64;
    }

    /// The audio stopped, and whatever comes next does not follow it. Ends the
    /// dictation, keeping what was said if it had speech, or all of it for an
    /// open-ended listener. The event is returned rather than handed to `hook`.
    pub(crate) fn audio_lost_with<H: RecordingHook>(
        &mut self,
        reason: &'static str,
        hook: &mut H,
    ) -> Option<Event> {
        // An open-ended recording has no speech check: it keeps what came,
        // as at the end of the input, and takes no more.
        if matches!(self.ears, Ears::Speech { .. }) {
            let tail = std::mem::take(&mut self.partial);
            let dictation = self.dictation.take()?;
            finish(dictation, tail.tail(), false, hook);
            return Some(Event::Finished { reason });
        }
        if let Ears::Models { wake_words, .. } = &mut self.ears {
            wake_words.reset();
            // Report it now, at the loss, rather than with the next audio.
            wake_words.reset_reported();
        }
        self.observe(self.position, Observation::Reset);
        let tail = std::mem::take(&mut self.partial);
        Some(lose(self.dictation.take()?, tail.tail(), reason, hook))
    }

    /// No more audio comes, which is a loss like any other: an open-ended
    /// listener keeps all of its recording, speech or not, and after a wake
    /// word the speech check applies. The event is returned rather than
    /// handed to `hook`.
    pub(crate) fn end_of_input_with<H: RecordingHook>(&mut self, hook: &mut H) -> Option<Event> {
        self.audio_lost_with("the input ended", hook)
    }

    /// Drop the recording going on, as if its caller had refused it.
    pub(crate) fn drop_recording(&mut self) {
        self.dictation = None;
    }

    /// The recording going on, if any.
    #[cfg_attr(not(feature = "live"), allow(dead_code))]
    pub(crate) fn recording(&self) -> Option<&Boundary> {
        self.dictation.as_ref().map(Recording::boundary)
    }

    /// Samples received that do not make a whole frame yet.
    #[cfg_attr(not(feature = "live"), allow(dead_code))]
    pub(crate) fn waiting_samples(&self) -> usize {
        self.partial.tail().len()
    }

    #[cfg_attr(not(feature = "live"), allow(dead_code))]
    pub(crate) fn has_submit_word(&self) -> bool {
        match &self.ears {
            Ears::Models { wake_words, .. } => wake_words.word(Role::Submit).is_some(),
            Ears::Speech { .. } => false,
            #[cfg(all(test, feature = "live"))]
            Ears::Scripted { .. } => true,
        }
    }

    fn observe(&mut self, at: u64, observation: Observation<'_>) {
        if let Some(observer) = &mut self.observer {
            observer(at, observation);
        }
    }

    fn frame<H: RecordingHook>(
        &mut self,
        frame: &[f32; FRAME_SAMPLES],
        at: u64,
        hook: &mut H,
    ) -> Option<Event> {
        // In every state, so that no word starts from an empty window.
        let observer = &mut self.observer;
        let heard = match &mut self.ears {
            Ears::Models { wake_words, .. } => {
                wake_words.hear(frame, at, &mut |at: u64, observation: Observation<'_>| {
                    if let Some(observer) = observer {
                        observer(at, observation);
                    }
                })
            }
            Ears::Speech { .. } => Heard::default(),
            #[cfg(all(test, feature = "live"))]
            Ears::Scripted { script, next } => {
                let (heard, probability) = script(frame);
                *next = probability;
                heard
            }
        };

        // The wake word itself does nothing during a dictation: one false
        // alarm would otherwise cost everything said so far.
        let Some(dictation) = self.dictation.take() else {
            let endpoint = self.endpoint.as_ref().filter(|_| heard.wake)?;
            if let Ears::Models { vad, .. } = &mut self.ears {
                vad.reset();
            }
            self.dictation = Some(Recording::new(endpoint.threshold, Some(endpoint)));
            self.dictation_id += 1;
            self.observe(
                at,
                Observation::RecordingStarted {
                    dictation_id: self.dictation_id,
                },
            );
            return Some(Event::Started {
                dictation_id: self.dictation_id,
            });
        };

        let observer = &mut self.observer;
        let probability = match &mut self.ears {
            Ears::Models { vad, .. } | Ears::Speech { vad, .. } => match vad.push(frame) {
                Ok(probability) => {
                    if let Some(observer) = observer {
                        observer(at, Observation::Vad { probability });
                    }
                    Some(probability)
                }
                Err(error) => {
                    if let Some(observer) = observer {
                        observer(at, Observation::VadFailed(&error));
                    }
                    None
                }
            },
            #[cfg(all(test, feature = "live"))]
            Ears::Scripted { next, .. } => *next,
        };
        let mut observe = |observation: Observation<'_>| {
            if let Some(observer) = observer {
                observer(at, observation);
            }
        };
        let (dictation, event) = record(dictation, frame, probability, heard, hook, &mut observe);
        self.dictation = dictation;
        event
    }
}

/// One frame of a recording, scored and with the words heard in it. Returns
/// the recording if it goes on. A full piece is cut here, on the frame that
/// filled it, once nothing about the frame ends the recording.
pub(crate) fn record<H: RecordingHook>(
    mut dictation: Recording,
    frame: &[f32; FRAME_SAMPLES],
    probability: Option<f32>,
    heard: Heard,
    hook: &mut H,
    observe: &mut dyn FnMut(Observation<'_>),
) -> (Option<Recording>, Option<Event>) {
    let end = dictation.push(frame, probability);
    if matches!(end, Some(End::Fault)) {
        observe(Observation::VadFault);
    }

    if heard.cancel {
        let reason = "cancel word";
        return (None, Some(Event::Abandoned { reason }));
    }
    let mut word_removed = false;
    let reason = if heard.submit {
        word_removed = dictation.remove_last_word();
        if !word_removed {
            observe(Observation::SubmitWithoutPause);
        }
        "submit word"
    } else {
        match end {
            Some(End::Silence) => "silence",
            Some(End::Limit) => "it reached the maximum length",
            Some(End::Fault) if dictation.has_speech() => "the VAD keeps failing",
            Some(End::Fault) => {
                let reason = "the VAD keeps failing";
                return (None, Some(Event::Abandoned { reason }));
            }
            Some(End::NoSpeech) => {
                let reason = "no speech";
                return (None, Some(Event::Abandoned { reason }));
            }
            None => {
                let cut = dictation.cut();
                let forced = cut.as_ref().filter(|cut| !cut.quiet).map(|cut| cut.forced);
                hook.continued(dictation.boundary(), cut);
                if forced == Some(true) {
                    observe(Observation::ForcedCut);
                }
                return (Some(dictation), forced.map(|_| Event::Piece));
            }
        }
    };
    finish(dictation, &[], word_removed, hook);
    (None, Some(Event::Finished { reason }))
}

/// The audio stopped in the middle of a recording. `tail` is less than a frame.
pub(crate) fn lose<H: RecordingHook>(
    dictation: Recording,
    tail: &[f32],
    reason: &'static str,
    hook: &mut H,
) -> Event {
    if dictation.has_speech() {
        finish(dictation, tail, false, hook);
        Event::Finished { reason }
    } else {
        Event::Abandoned { reason }
    }
}

fn finish<H: RecordingHook>(dictation: Recording, tail: &[f32], word_removed: bool, hook: &mut H) {
    let mut boundary = dictation.into_boundary();
    let rest = boundary.finish(tail);
    hook.finished(boundary, rest, word_removed);
}
