use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender, TryRecvError, TrySendError};
use roest::vad::FrameBuffer;
use std::path::Path;
use std::sync::Arc;
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};
use tracing::{error, info};

use crate::Stop;
use crate::clock::{self, Clock};
use crate::config::DeviceChoice;
use crate::devices::{self, OpenError};
use crate::pulse::{self, Connection, Device, Direction, Recording, Target};
use crate::sink::Sink;

mod dump;
mod open;
mod reader;
mod recovery;
pub(crate) use dump::check_dump_name;
pub(crate) use recovery::Recovery;

#[derive(Clone, Debug)]
pub(crate) enum AudioError {
    /// Holds the place of the capture while it is opened. Success and failure both replace it, so
    /// `recv` never gives it in normal running.
    NotOpen,
    Open(OpenError),
    Lost(Arc<anyhow::Error>),
    TimedOut(Duration),
    TooSlow,
    Ended,
}

impl std::fmt::Display for AudioError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotOpen => f.write_str("The microphone is not open"),
            Self::Open(error) => std::fmt::Display::fmt(error, f),
            // The cause itself is the source, so that its type stays in the chain.
            Self::Lost(_) if f.alternate() => {
                write!(f, "{}", roest::diagnostic::chain(self))
            }
            Self::Lost(_) => f.write_str("The microphone was interrupted"),
            Self::TimedOut(timeout) => write!(f, "No complete audio frame for {timeout:?}"),
            Self::TooSlow => {
                f.write_str("røst could not keep up with the microphone, so audio was lost")
            }
            Self::Ended => f.write_str("Audio capture ended"),
        }
    }
}

impl std::error::Error for AudioError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Open(error) => error.source(),
            Self::Lost(error) => {
                let cause: &anyhow::Error = error;
                Some(cause.as_ref())
            }
            _ => None,
        }
    }
}

// Keep capture watchdogs internal until hardware needs different budgets.
// Capture::read already accepts timing, and a connection with its clock, for deterministic tests.

/// How long a device that has just been opened has to deliver audio. A
/// Bluetooth headset first has to switch its microphone on.
const FIRST_AUDIO_TIMEOUT: Duration = Duration::from_secs(5);

/// A working microphone delivers audio many times per second, silent or not.
/// After this long without a complete frame, it is considered lost.
const NO_AUDIO_TIMEOUT: Duration = Duration::from_secs(2);

/// How long the listening thread parks before it looks by itself for what it was not
/// woken for, such as a panic of the capture thread before its last wake.
const LOST_WAKE: Duration = Duration::from_secs(2);

#[derive(Clone, Copy)]
struct CaptureTiming {
    first: Duration,
    idle: Duration,
}

impl CaptureTiming {
    const DEFAULT: Self = Self {
        first: FIRST_AUDIO_TIMEOUT,
        idle: NO_AUDIO_TIMEOUT,
    };
}

/// At least eight seconds of complete detector frames can wait for the pipeline.
const CHANNEL_CHUNKS: usize = (8 * crate::SAMPLE_RATE)
    .div_ceil(crate::CHUNK_SAMPLES)
    .next_power_of_two();

/// Captures from the microphone and provides 16kHz mono f32 chunks.
///
/// Between errors or calls to `reopen`, `recv` delivers contiguous audio, in which
/// every sample is audio by [`roest::audio::check`].
/// An interruption is reported before any audio from after the gap.
pub struct AudioStream {
    input: DeviceChoice,
    /// Why there is none, when the last attempt to open the microphone failed.
    capture: Result<Capture, AudioError>,
    /// Internal name of the last microphone, to find the same one again.
    device: Target,
    /// Best-effort copy of received audio, including chunks the driver
    /// refuses. Gaps in capture or in the dump leave no marker.
    dump: Option<Sink<Vec<f32>>>,
}

impl AudioStream {
    /// Open the configured microphone once and report startup failures to the caller.
    /// After capture starts, callers decide how to recover from interruptions.
    /// A signal still ends the process at once here. `stop` is for a driver or
    /// worker that fails meanwhile.
    pub fn start(input: DeviceChoice, stop: &Stop) -> Result<Self, OpenError> {
        let mut stream = Self {
            input,
            capture: Err(AudioError::NotOpen),
            device: Target::Default,
            dump: None,
        };
        stream.reopen(stop)?;
        Ok(stream)
    }

    pub fn device_name(&self) -> &Target {
        &self.device
    }

    pub fn enable_dump(&mut self, path: &Path) {
        self.dump = dump::start(path);
    }

    /// Wait on the opening thread for audio or a stop request.
    ///
    /// After an error nothing more comes before `reopen`.
    pub fn recv(&mut self, stop: &Stop) -> Result<Vec<f32>, AudioError> {
        let chunk = match &mut self.capture {
            Ok(capture) => capture.recv(stop)?,
            Err(e) => return Err(e.clone()),
        };
        if let Some(dump) = &self.dump {
            dump.offer(chunk.clone());
        }
        Ok(chunk)
    }

    /// Close the microphone and open it again.
    fn reopen(&mut self, stop: &Stop) -> Result<(), OpenError> {
        // First, since a device may refuse to be opened twice.
        drop(std::mem::replace(
            &mut self.capture,
            Err(AudioError::NotOpen),
        ));
        let previous = self.device.name();
        let opened = Capture::start(self.input.clone(), previous.cloned(), stop);
        match opened {
            Ok((capture, device)) => {
                if previous != Some(&device.name) {
                    info!("Listening to {device}");
                }
                self.device = Target::Named(device.name);
                self.capture = Ok(capture);
                Ok(())
            }
            Err(e) => {
                self.capture = Err(AudioError::Open(e.clone()));
                Err(e)
            }
        }
    }

    /// Stop capturing audio by consuming the stream.
    pub fn stop(self) {
        drop(self);
        info!("Audio capture stopped");
    }
}

/// One recording stream and the thread that reads it.
///
/// What it delivers has no gaps. Whatever would make one ends it instead, also
/// when the pipeline is too slow. What was captured before that is still
/// delivered.
struct Capture {
    receiver: Receiver<Vec<f32>>,
    /// After joining, repeated reads report the same interruption.
    ended: Option<AudioError>,
    /// Shared with the capture thread from setup through the final read.
    socket: Arc<pulse::Interrupt>,
    /// The last partial frame has its own storage even when the queue is full.
    thread: Option<JoinHandle<(Vec<f32>, AudioError)>>,
}

impl Drop for Capture {
    fn drop(&mut self) {
        // Fails only if the connection is already gone, which also ends it.
        self.socket.stop();
        drop(self.join());
    }
}

impl Capture {
    fn join(&mut self) -> Option<(Vec<f32>, AudioError)> {
        self.thread
            .take()?
            .join()
            .map_err(|_| {
                error!("Audio capture thread panicked");
            })
            .ok()
    }

    fn recv(&mut self, stop: &Stop) -> Result<Vec<f32>, AudioError> {
        match wait_for(&self.receiver, stop, clock::park) {
            Waited::Received(chunk) => Ok(chunk),
            Waited::Stopped => {
                self.socket.stop();
                Err(AudioError::Ended)
            }
            Waited::Disconnected => {
                if let Some((tail, reason)) = self.join() {
                    self.ended = Some(reason);
                    if !tail.is_empty() {
                        return Ok(tail);
                    }
                }
                Err(self.ended.clone().unwrap_or(AudioError::Ended))
            }
        }
    }
}

enum Waited<T> {
    Received(T),
    Stopped,
    Disconnected,
}

/// Wait for the capture thread, on the thread that the stop unparks. The capture
/// thread unparks it too, after each send and after it has dropped its sender. A wake
/// between the look and the parking is kept by the thread, so none is missed.
fn wait_for<T>(from: &Receiver<T>, stop: &Stop, mut park: impl FnMut(Duration)) -> Waited<T> {
    while !stop.requested() {
        match from.try_recv() {
            Ok(received) => return Waited::Received(received),
            Err(TryRecvError::Empty) => park(LOST_WAKE),
            Err(TryRecvError::Disconnected) => return Waited::Disconnected,
        }
    }
    Waited::Stopped
}

#[cfg(test)]
mod tests;
