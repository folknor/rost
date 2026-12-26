use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, TryRecvError};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::info;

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
/// woken for, such as a panic of the setup thread before its last wake.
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
    pub fn recv(&mut self, stop: &Stop) -> Result<&[f32], AudioError> {
        let chunk = match &mut self.capture {
            Ok(capture) => capture.recv(stop)?,
            Err(e) => return Err(e.clone()),
        };
        if let Some(dump) = &self.dump {
            dump.offer(chunk.to_vec());
        }
        Ok(chunk)
    }

    /// Open at startup or after recovery has released the old device.
    fn reopen(&mut self, stop: &Stop) -> Result<(), OpenError> {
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

/// Only setup needs a separate thread. The main thread reads straight
/// into the driver's bounded mailbox, independent of model execution.
/// PulseAudio can silently lose capture data if we stall on detection.
struct Capture {
    reader: Result<reader::Reader, AudioError>,
    socket: Arc<pulse::Interrupt>,
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.socket.finish(|| {});
    }
}

impl Capture {
    fn recv(&mut self, stop: &Stop) -> Result<&[f32], AudioError> {
        if stop.requested() {
            return Err(AudioError::Ended);
        }
        self.reader.as_mut().map_err(|e| e.clone())?.recv()
    }
}

enum Waited<T> {
    Received(T),
    Stopped,
    Disconnected,
}

/// Setup and stop both unpark the main thread. A wake between
/// the look and the parking is kept by the thread.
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
