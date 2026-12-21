use anyhow::{Context, Result};
use rost_vad::{End, FRAME_SAMPLES};
use tracing::{info, warn};

use crate::config::{VadConfig, WakeWordConfig};
use crate::dictation::{Dictation, Piece};
use crate::vad::SileroVad;
use crate::wakeword::WakeWords;

/// What happened in the audio.
pub enum Event {
    /// The wake word was heard and a dictation began.
    Started { dictation_id: u64 },
    /// Part of the dictation, which goes on.
    Piece(Piece),
    /// The dictation is over. `audio` is the rest of it, empty if quiet.
    Finished {
        reason: &'static str,
        audio: Vec<f32>,
    },
    /// The dictation is over and nothing of it should be typed.
    Abandoned { reason: &'static str },
}

/// Turns microphone audio into dictations: wake word, recording, end.
///
/// Works in whole VAD frames, so that the result does not depend on how the
/// audio was divided on arrival. A frame is too short to give a word two
/// scores, so words are also heard in the order they were said. In a frame
/// with several, cancel wins over submit.
pub struct Listener<'a> {
    config: &'a VadConfig,
    wake_words: WakeWords,
    vad: SileroVad,
    vad_failures: usize,
    dictation_id: u64,
    /// Audio waiting to become a whole frame.
    partial: Vec<f32>,
    dictation: Option<Dictation>,
}

impl<'a> Listener<'a> {
    pub fn new(
        config: &'a VadConfig,
        wake: &WakeWordConfig,
        submit: Option<&WakeWordConfig>,
        cancel: Option<&WakeWordConfig>,
    ) -> Result<Self> {
        Ok(Self {
            config,
            wake_words: WakeWords::new(wake, submit, cancel)
                .context("Failed to initialize wake, submit and cancel word detection")?,
            vad: SileroVad::new(config).context("Failed to initialize Silero VAD")?,
            vad_failures: 0,
            dictation_id: 0,
            partial: Vec::new(),
            dictation: None,
        })
    }

    /// Feed audio samples (16kHz mono f32).
    ///
    /// Events go to `handle` before any later audio is looked at. If it returns
    /// `false`, the current dictation is dropped.
    pub fn process(&mut self, audio: &[f32], mut handle: impl FnMut(Event) -> bool) {
        self.partial.extend_from_slice(audio);
        let mut partial = std::mem::take(&mut self.partial);
        let (frames, rest) = partial.as_chunks::<FRAME_SAMPLES>();
        let consumed = partial.len() - rest.len();
        for frame in frames {
            if let Some(event) = self.frame(frame)
                && !handle(event)
            {
                self.dictation = None;
            }
        }
        partial.drain(..consumed);
        self.partial = partial;
    }

    /// The audio stopped, and whatever comes next does not follow it. Ends the
    /// dictation, keeping what was said.
    pub fn audio_lost(&mut self, reason: &'static str) -> Option<Event> {
        self.wake_words.reset();
        let tail = std::mem::take(&mut self.partial);
        let dictation = self.dictation.take()?;
        Some(if dictation.has_speech() {
            Event::Finished {
                reason,
                audio: dictation.finish(&tail),
            }
        } else {
            Event::Abandoned { reason }
        })
    }

    fn frame(&mut self, frame: &[f32; FRAME_SAMPLES]) -> Option<Event> {
        // In every state, so that no word starts from an empty window.
        let heard = self.wake_words.process(frame);
        if let Some(faults) = heard.faults {
            warn!(
                front_end_failures = faults.front_end,
                wake_failures = faults.wake,
                submit_failures = faults.submit,
                cancel_failures = faults.cancel,
                window_samples = crate::DiagWindow::SAMPLES,
                "Wake word inference failures in diagnostic window"
            );
        }

        // The wake word itself does nothing during a dictation: one false
        // alarm would otherwise cost everything said so far.
        let Some(mut dictation) = self.dictation.take() else {
            if !heard.wake {
                return None;
            }
            self.vad.reset();
            self.vad_failures = 0;
            self.dictation = Some(Dictation::new(self.config));
            self.dictation_id += 1;
            return Some(Event::Started {
                dictation_id: self.dictation_id,
            });
        };

        let probability = match self.vad.process(frame) {
            Ok(p) => Some(p),
            Err(e) => {
                self.vad_failures += 1;
                if self.vad_failures == 1 {
                    warn!(dictation_id = self.dictation_id, failed_frames = self.vad_failures, error = %format_args!("{e:#}"), "VAD frame failed");
                }
                None
            }
        };
        let end = dictation.push(frame, probability);
        if matches!(end, Some(End::Fault)) {
            warn!(
                dictation_id = self.dictation_id,
                failed_frames = self.vad_failures,
                "VAD fault ended recording"
            );
        }

        if heard.cancel {
            return Some(Event::Abandoned {
                reason: "cancel word",
            });
        }
        let reason = if heard.submit {
            if !dictation.remove_last_word() {
                info!("No clear pause before the submit word, so it may be typed too");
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
                    let piece = dictation.cut();
                    if piece.as_ref().is_some_and(|piece| piece.forced) {
                        warn!("No pause to cut the dictation in, so a word may be damaged");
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
