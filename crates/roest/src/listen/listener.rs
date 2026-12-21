use crate::listen::{Observation, WakeWords};
use crate::segmentation::{AudioPiece, Recording};
use crate::vad::{End, EndpointOptions, FRAME_SAMPLES, FrameBuffer, Stream};

/// What happened in the audio.
pub enum Event {
    /// The wake word was heard and a dictation began.
    Started { dictation_id: u64 },
    /// Part of the dictation, which goes on.
    Piece(AudioPiece),
    /// The dictation is over. `audio` is the rest of it, empty if quiet.
    Finished {
        reason: &'static str,
        audio: Vec<f32>,
    },
    /// The dictation is over and nothing of it should be typed.
    Abandoned { reason: &'static str },
}

type Observer = Box<dyn FnMut(u64, Observation<'_>) + Send>;

/// Turns microphone audio into dictations: wake word, recording, end.
///
/// Works in whole VAD frames, so that the result does not depend on how the
/// audio was divided on arrival. A frame is too short to give a word two
/// scores, so words are also heard in the order they were said. In a frame
/// with several, cancel wins over submit.
pub struct Listener {
    endpoint: EndpointOptions,
    wake_words: WakeWords,
    vad: Stream,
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
        Self {
            endpoint,
            wake_words,
            vad,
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

    /// Feed audio samples (16kHz mono f32).
    ///
    /// Events go to `handle` before any later audio is looked at. If it returns
    /// `false`, the current dictation is dropped.
    pub fn process(&mut self, mut audio: &[f32], mut handle: impl FnMut(Event) -> bool) {
        let start = self.position;
        let len = audio.len();
        let mut partial = std::mem::take(&mut self.partial);
        while let Some(frame) = partial.next(&mut audio) {
            let at = start + (len - audio.len()) as u64;
            if let Some(event) = self.frame(frame, at)
                && !handle(event)
            {
                self.dictation = None;
            }
        }
        self.partial = partial;
        self.position = start + len as u64;
    }

    /// The audio stopped, and whatever comes next does not follow it. Ends the
    /// dictation, keeping what was said.
    pub fn audio_lost(&mut self, reason: &'static str) -> Option<Event> {
        self.wake_words.reset();
        // Report it now, at the loss, rather than with the next audio.
        self.wake_words.reset_reported();
        self.observe(self.position, Observation::Reset);
        let tail = std::mem::take(&mut self.partial);
        let dictation = self.dictation.take()?;
        Some(if dictation.has_speech() {
            Event::Finished {
                reason,
                audio: dictation.finish(tail.tail()),
            }
        } else {
            Event::Abandoned { reason }
        })
    }

    fn observe(&mut self, at: u64, observation: Observation<'_>) {
        if let Some(observer) = &mut self.observer {
            observer(at, observation);
        }
    }

    fn frame(&mut self, frame: &[f32; FRAME_SAMPLES], at: u64) -> Option<Event> {
        // In every state, so that no word starts from an empty window.
        let observer = &mut self.observer;
        let heard =
            self.wake_words
                .hear(frame, at, &mut |at: u64, observation: Observation<'_>| {
                    if let Some(observer) = observer {
                        observer(at, observation);
                    }
                });

        // The wake word itself does nothing during a dictation: one false
        // alarm would otherwise cost everything said so far.
        let Some(mut dictation) = self.dictation.take() else {
            if !heard.wake {
                return None;
            }
            self.vad.reset();
            self.dictation = Some(Recording::new(
                self.endpoint.threshold,
                Some(&self.endpoint),
            ));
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

        let probability = match self.vad.push(frame) {
            Ok(probability) => {
                self.observe(at, Observation::Vad { probability });
                Some(probability)
            }
            Err(error) => {
                self.observe(at, Observation::VadFailed(&error));
                None
            }
        };
        let end = dictation.push(frame, probability);
        if matches!(end, Some(End::Fault)) {
            self.observe(at, Observation::VadFault);
        }

        if heard.cancel {
            return Some(Event::Abandoned {
                reason: "cancel word",
            });
        }
        let reason = if heard.submit {
            if !dictation.remove_last_word() {
                self.observe(at, Observation::SubmitWithoutPause);
            }
            "submit word"
        } else {
            match end {
                Some(End::Silence) => "silence",
                Some(End::Limit) => "it reached the maximum length",
                Some(End::Fault) if dictation.has_speech() => "the VAD keeps failing",
                Some(End::Fault) => {
                    return Some(Event::Abandoned {
                        reason: "the VAD keeps failing",
                    });
                }
                Some(End::NoSpeech) => {
                    return Some(Event::Abandoned {
                        reason: "no speech",
                    });
                }
                None => {
                    let piece = dictation.take_piece();
                    if piece.as_ref().is_some_and(|piece| piece.forced) {
                        self.observe(at, Observation::ForcedCut);
                    }
                    self.dictation = Some(dictation);
                    return piece.map(Event::Piece);
                }
            }
        };
        Some(Event::Finished {
            reason,
            audio: dictation.finish(&[]),
        })
    }
}
