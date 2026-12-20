use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread::JoinHandle;

use anyhow::Context;
use crossbeam_channel::{Receiver, Sender};
use tracing::{debug, error, info};

use crate::config::Config;
use crate::stt::Transcriber;
use crate::ydotool;

/// Commands sent from main thread to worker.
pub enum WorkerCommand {
    /// Process a captured speech buffer.
    ProcessSpeech(Vec<f32>),
    /// Shut down the worker thread.
    Shutdown,
}

/// Events sent from worker back to main thread.
pub enum WorkerEvent {
    /// Worker finished processing and is ready for next command.
    Idle,
}

/// Multi-threaded pipeline coordinator.
///
/// Main thread handles audio capture, wake word detection, and VAD.
/// Worker thread handles STT then types the result via ydotool.
/// Connected by bounded crossbeam channels.
pub struct Pipeline {
    cmd_tx: Sender<WorkerCommand>,
    event_rx: Receiver<WorkerEvent>,
    _worker: JoinHandle<()>,
}

impl Pipeline {
    pub fn new(config: Arc<Config>, transcriber: Transcriber) -> anyhow::Result<Self> {
        let (cmd_tx, cmd_rx) = crossbeam_channel::bounded(1);
        let (event_tx, event_rx) = crossbeam_channel::bounded(8);

        let worker = std::thread::Builder::new()
            .name("pipeline-worker".into())
            .spawn(move || {
                worker_loop(cmd_rx, &event_tx, &config, transcriber);
            })
            .context("Failed to spawn pipeline worker thread")?;

        Ok(Self {
            cmd_tx,
            event_rx,
            _worker: worker,
        })
    }

    /// Send a command to the worker, blocking if the queue is full.
    /// Use this for shutdown where blocking is fine and the message must land.
    pub fn send(&self, cmd: WorkerCommand) {
        if let Err(e) = self.cmd_tx.send(cmd) {
            error!("Failed to send command to pipeline worker: {e}");
        }
    }

    /// Non-blocking send. Returns `true` if the worker accepted the command,
    /// `false` if the queue was full (worker still busy with previous work)
    /// or disconnected.
    pub fn try_send(&self, cmd: WorkerCommand) -> bool {
        match self.cmd_tx.try_send(cmd) {
            Ok(()) => true,
            Err(crossbeam_channel::TrySendError::Full(_)) => false,
            Err(crossbeam_channel::TrySendError::Disconnected(_)) => {
                error!("Pipeline worker disconnected");
                false
            }
        }
    }

    /// Check for events from the worker (non-blocking).
    pub fn try_recv_event(&self) -> Option<WorkerEvent> {
        self.event_rx.try_recv().ok()
    }
}

fn worker_loop(
    cmd_rx: Receiver<WorkerCommand>,
    event_tx: &Sender<WorkerEvent>,
    config: &Config,
    mut transcriber: Transcriber,
) {
    for cmd in cmd_rx {
        match cmd {
            WorkerCommand::ProcessSpeech(audio) => {
                let expected = crate::INTERRUPT.load(Ordering::SeqCst);
                process_speech(&audio, expected, config, &mut transcriber);
                drop(event_tx.send(WorkerEvent::Idle));
            }
            WorkerCommand::Shutdown => break,
        }
    }
}

/// STT → ydotool. Aborts early if the interrupt counter changes.
fn process_speech(audio: &[f32], expected: u64, config: &Config, transcriber: &mut Transcriber) {
    if crate::is_interrupted(expected) {
        debug!("Interrupted before STT");
        return;
    }

    let duration = audio.len() as f32 / 16000.0;
    info!("Speech captured: {duration:.1}s ({} samples)", audio.len());

    let text = match transcriber.transcribe(audio, &config.stt) {
        Ok(t) if t.is_empty() => {
            info!("Transcription was empty, ignoring");
            return;
        }
        Ok(t) => {
            info!("Transcribed: {t:?}");
            t
        }
        Err(e) => {
            error!("STT failed: {e}");
            return;
        }
    };

    if crate::is_interrupted(expected) {
        debug!("Interrupted before typing");
        return;
    }

    if let Err(e) = ydotool::type_text(&text) {
        error!("ydotool failed: {e}");
    }
}
