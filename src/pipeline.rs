use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Context;
use crossbeam_channel::{Receiver, Sender};
use roest_whisper::{Cancel, Error};
use tracing::{debug, error, info};

use crate::listener::Event;
use crate::stt::Transcriber;
use crate::ydotool;

/// Shared backlog budget across dictations. It must fit every job from one
/// maximum-length dictation, including its terminal job.
const QUEUE_LEN: usize = 64;
const _: () = assert!(
    QUEUE_LEN
        > crate::listener::MAX_SECONDS as usize * crate::SAMPLE_RATE
            / roest::vad::FRAME_SAMPLES
            / roest::live::MIN_PIECE_FRAMES
);

/// Typed where a piece of a dictation could not be transcribed, so that the
/// gap is visible in the text.
const GAP_MARK: &str = "[...]";

/// Only a last job authorizes typing. An abandoned dictation never sends one.
/// Its flag lets the worker stop early even while transcribing a previous piece.
struct Job {
    dictation_id: u64,
    abandoned: Arc<AtomicBool>,
    audio: Vec<f32>,
    last: bool,
}

/// The listener sends one dictation at a time. Only the one still being
/// recorded can be taken back. Finished ones stay in FIFO order.
pub struct Pipeline {
    jobs: Sender<Job>,
    recording: Option<Arc<AtomicBool>>,
    dictation_id: u64,
}

impl Pipeline {
    fn channel() -> (Self, Receiver<Job>) {
        let (jobs, receiver) = crossbeam_channel::bounded(QUEUE_LEN);
        (
            Self {
                jobs,
                recording: None,
                dictation_id: 0,
            },
            receiver,
        )
    }

    pub fn new(transcriber: Transcriber, shutdown: Arc<AtomicBool>) -> anyhow::Result<Self> {
        let (pipeline, jobs) = Self::channel();
        std::thread::Builder::new()
            .name("pipeline-worker".into())
            .spawn(move || {
                let mut reaper = ydotool::Reaper::default();
                jobs.iter().for_each(worker(
                    shutdown,
                    |audio, cancel| transcribe(audio, &transcriber, cancel),
                    |text| {
                        if let Err(e) = ydotool::type_text(text, &mut reaper) {
                            error!(error = %format_args!("{e:#}"), "Failed to type the dictation");
                        }
                    },
                ));
            })
            .context("Failed to spawn pipeline worker thread")?;
        Ok(pipeline)
    }

    /// A false return tells the listener to drop the recording immediately.
    pub fn handle(&mut self, event: Event) -> bool {
        match event {
            Event::Started { dictation_id } => {
                self.abandon();
                self.dictation_id = dictation_id;
                info!(
                    dictation_id = self.dictation_id,
                    "Wake word detected! Listening..."
                );
                self.recording = Some(Arc::new(AtomicBool::new(false)));
                true
            }
            Event::Abandoned { reason } => {
                info!(
                    dictation_id = self.dictation_id,
                    reason, "Dictation abandoned"
                );
                self.abandon();
                info!("Listening for wake word...");
                true
            }
            Event::Piece(piece) => self.send(piece.audio, false),
            // Even a quiet tail must release the text of earlier pieces.
            Event::Finished { audio, reason } => {
                info!(
                    dictation_id = self.dictation_id,
                    reason, "Dictation finished"
                );
                let sent = self.send(audio, true);
                info!("Listening for wake word...");
                sent
            }
        }
    }

    fn abandon(&mut self) {
        if let Some(flag) = self.recording.take() {
            flag.store(true, Ordering::SeqCst);
        }
    }

    fn send(&mut self, audio: Vec<f32>, last: bool) -> bool {
        let Some(flag) = &self.recording else {
            error!("Received dictation audio without a wake word");
            return false;
        };
        let job = Job {
            dictation_id: self.dictation_id,
            abandoned: Arc::clone(flag),
            audio,
            last,
        };
        if self.jobs.try_send(job).is_err() {
            self.abandon();
            error!(
                dictation_id = self.dictation_id,
                "The transcription worker is stuck or gone. This dictation is lost"
            );
            return false;
        }
        if last {
            self.recording = None;
            info!(
                dictation_id = self.dictation_id,
                "Dictation queued for typing"
            );
        }
        true
    }
}

/// Replay each event to completion before reading more audio. This keeps
/// diagnostics in order and avoids manufacturing a backlog at file speed.
pub fn probe(transcriber: &Transcriber) -> impl FnMut(Event) -> bool {
    let (mut pipeline, jobs) = Pipeline::channel();
    let mut process = worker(
        Arc::new(AtomicBool::new(false)),
        |audio, cancel| {
            let text = transcribe(audio, transcriber, cancel);
            crate::report::line(format_args!(
                "           {:.2}s: {text:?}",
                crate::seconds(audio.len())
            ));
            text
        },
        |text| crate::report::line(format_args!("           typed: {text:?}")),
    );
    move |event| {
        let accepted = pipeline.handle(event);
        jobs.try_iter().for_each(&mut process);
        accepted
    }
}

/// A strong reference keeps the token unique for as long as we have its text.
struct Pending {
    token: Arc<AtomicBool>,
    texts: Vec<Option<String>>,
}

impl Pending {
    fn record(previous: Option<Self>, job: &Job, text: Option<String>) -> Self {
        let mut pending = previous
            .filter(|p| Arc::ptr_eq(&p.token, &job.abandoned))
            .unwrap_or_else(|| Self {
                token: Arc::clone(&job.abandoned),
                texts: Vec::new(),
            });
        if !job.audio.is_empty() {
            pending.texts.push(text);
        }
        pending
    }
}

fn worker(
    shutdown: Arc<AtomicBool>,
    mut recognize: impl FnMut(&[f32], Cancel<'_>) -> Option<String>,
    mut type_text: impl FnMut(&str),
) -> impl FnMut(Job) {
    let mut pending = None;
    move |job| {
        let span = tracing::info_span!("dictation", dictation_id = job.dictation_id);
        let _entered = span.enter();
        let interrupted =
            || shutdown.load(Ordering::SeqCst) || job.abandoned.load(Ordering::SeqCst);
        if interrupted() {
            debug!("Skipping audio of an interrupted dictation");
            return;
        }
        let text = if job.audio.is_empty() {
            None
        } else {
            let text = recognize(&job.audio, Cancel::when(&interrupted));
            // The request may have come too late for whisper to notice.
            if interrupted() {
                debug!("Interrupted while transcribing");
                return;
            }
            text
        };
        let current = Pending::record(pending.take(), &job, text);
        if !job.last {
            pending = Some(current);
            return;
        }

        let text = join(&current.texts);
        if text.is_empty() {
            info!("Transcription was empty, ignoring");
        } else if interrupted() {
            // The last chance to take the text back. Once dispatched,
            // ydotool may continue typing even after røst exits.
            debug!("Interrupted before typing");
        } else {
            type_text(&text);
        }
    }
}

/// `None` if whisper failed or `cancel` stopped it.
fn transcribe(audio: &[f32], transcriber: &Transcriber, cancel: Cancel<'_>) -> Option<String> {
    let duration = crate::seconds(audio.len());
    // Measure transcription latency separately from sample-based detector diagnostics.
    let started = std::time::Instant::now();
    match transcriber.transcribe(audio, cancel) {
        Ok(text) => {
            info!(audio_seconds = duration, elapsed = ?started.elapsed(), bytes = text.len(), "Transcribed audio");
            Some(text)
        }
        Err(Error::Cancelled) => None,
        Err(e) => {
            error!(error = %format_args!("{e:#}"), "STT failed");
            None
        }
    }
}

/// Join the texts of a dictation's pieces, marking those that failed. If none
/// succeeded there is nothing to type.
fn join(texts: &[Option<String>]) -> String {
    if texts.iter().flatten().all(String::is_empty) {
        return String::new();
    }
    let parts: Vec<&str> = texts
        .iter()
        .map(|t| t.as_deref().unwrap_or(GAP_MARK))
        .filter(|t| !t.is_empty())
        .collect();
    parts.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use roest::segmentation::AudioPiece as Piece;

    fn piece(samples: usize) -> Event {
        Event::Piece(Piece {
            audio: vec![0.0; samples],
            forced: false,
        })
    }

    fn finish(samples: usize) -> Event {
        Event::Finished {
            reason: "silence",
            audio: vec![0.0; samples],
        }
    }

    fn recognize(audio: &[f32], cancel: Cancel<'_>) -> Option<String> {
        cancel.check().expect("still wanted");
        match audio.len() {
            1 => Some("En.".into()),
            2 => Some("To.".into()),
            3 => None,
            _ => panic!("unexpected audio"),
        }
    }

    #[test]
    fn waking_during_transcription_preserves_both_dictations_in_order() {
        let (mut pipeline, jobs) = Pipeline::channel();
        assert!(pipeline.handle(Event::Started { dictation_id: 1 }));
        assert!(pipeline.handle(finish(1)));
        let mut typed = Vec::new();
        jobs.try_iter().for_each(worker(
            Arc::default(),
            |audio, cancel| {
                if audio.len() == 1 {
                    assert!(pipeline.handle(Event::Started { dictation_id: 2 }));
                    assert!(pipeline.handle(finish(2)));
                }
                recognize(audio, cancel)
            },
            |text| typed.push(text.to_owned()),
        ));
        assert_eq!(typed, ["En.", "To."]);
    }

    #[test]
    fn a_quiet_tail_flushes_only_its_own_text_and_gaps() {
        let (mut pipeline, jobs) = Pipeline::channel();
        let mut typed = Vec::new();
        let mut process = worker(Arc::default(), recognize, |text| {
            typed.push(text.to_owned());
        });
        for event in [
            Event::Started { dictation_id: 1 },
            piece(1),
            piece(3),
            Event::Abandoned {
                reason: "cancel word",
            },
            Event::Started { dictation_id: 2 },
            piece(2),
            piece(3),
            piece(1),
            finish(0),
            Event::Started { dictation_id: 3 },
            finish(0),
            Event::Started { dictation_id: 4 },
            finish(3),
        ] {
            assert!(pipeline.handle(event));
            jobs.try_iter().for_each(&mut process);
        }
        drop(process);
        assert_eq!(typed, ["To. [...] En."]);
    }

    #[test]
    fn losing_the_last_job_cancels_only_its_recording() {
        let (mut pipeline, jobs) = Pipeline::channel();
        assert!(pipeline.handle(Event::Started { dictation_id: 1 }));
        assert!(pipeline.handle(finish(1)));
        assert!(pipeline.handle(Event::Started { dictation_id: 2 }));
        for _ in 1..QUEUE_LEN {
            assert!(pipeline.handle(piece(4)));
        }
        assert!(!pipeline.handle(finish(0)));
        assert!(pipeline.recording.is_none());

        let mut typed = Vec::new();
        let mut process = worker(Arc::default(), recognize, |text| {
            typed.push(text.to_owned());
        });
        jobs.try_iter().for_each(&mut process);
        assert!(pipeline.handle(Event::Started { dictation_id: 3 }));
        assert!(pipeline.handle(finish(2)));
        jobs.try_iter().for_each(process);
        assert_eq!(typed, ["En.", "To."]);
    }

    #[test]
    fn abandoning_interrupts_whisper_and_skips_queued_pieces() {
        let (mut pipeline, jobs) = Pipeline::channel();
        assert!(pipeline.handle(Event::Started { dictation_id: 1 }));
        assert!(pipeline.handle(piece(1)));
        assert!(pipeline.handle(piece(2)));
        let mut calls = 0;
        jobs.try_iter().for_each(worker(
            Arc::default(),
            |_, cancel| {
                calls += 1;
                assert!(pipeline.handle(Event::Abandoned {
                    reason: "cancel word"
                }));
                assert!(matches!(cancel.check(), Err(Error::Cancelled)));
                None
            },
            |_| panic!("abandoned"),
        ));
        assert_eq!(calls, 1);
    }

    #[test]
    fn shutdown_stops_late_success_and_queued_dictations() {
        let (mut pipeline, jobs) = Pipeline::channel();
        for event in [
            Event::Started { dictation_id: 1 },
            finish(1),
            Event::Started { dictation_id: 2 },
            finish(2),
        ] {
            assert!(pipeline.handle(event));
        }
        let shutdown = Arc::new(AtomicBool::new(false));
        jobs.try_iter().for_each(worker(
            Arc::clone(&shutdown),
            |audio, cancel| {
                let text = recognize(audio, cancel);
                assert!(!shutdown.swap(true, Ordering::SeqCst));
                assert!(matches!(cancel.check(), Err(Error::Cancelled)));
                text
            },
            |_| panic!("shutting down"),
        ));
        assert!(shutdown.load(Ordering::SeqCst));
    }

    #[test]
    fn only_an_open_recording_can_send_audio() {
        let (mut pipeline, jobs) = Pipeline::channel();
        assert!(!pipeline.handle(piece(1)));
        assert!(pipeline.handle(Event::Started { dictation_id: 1 }));
        assert!(pipeline.handle(piece(4)));
        assert!(pipeline.handle(Event::Started { dictation_id: 2 }));
        assert!(pipeline.handle(finish(2)));
        assert!(!pipeline.handle(finish(1)));
        let mut typed = Vec::new();
        jobs.try_iter()
            .for_each(worker(Arc::default(), recognize, |text| {
                typed.push(text.to_owned());
            }));
        assert_eq!(typed, ["To."]);
    }

    #[test]
    fn join_marks_failed_pieces_between_text() {
        let text = |s: &str| Some(s.to_string());
        assert_eq!(join(&[text("En."), text(""), text("To.")]), "En. To.");
        assert_eq!(join(&[text("En."), None, text("To.")]), "En. [...] To.");
        assert_eq!(join(&[None, text("")]), "");
        assert_eq!(join(&[]), "");
    }
}
