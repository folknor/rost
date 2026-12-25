use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender, TryRecvError, TrySendError};
use roest::vad::FrameBuffer;
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};
use tracing::{error, info};

use crate::config::DeviceChoice;
use crate::devices::{self, OpenError};
use crate::pulse::{self, Connection, Device, Direction, Recording, Target};

mod dump;
use dump::WavDump;
pub(crate) use dump::check_dump_name;

#[derive(Clone, Debug)]
pub(crate) enum AudioError {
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
            Self::Lost(error) => std::fmt::Display::fmt(error, f),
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
            Self::Lost(error) => error.as_ref().source(),
            _ => None,
        }
    }
}

// Keep capture watchdogs internal until hardware needs different budgets.
// Capture::read already accepts timing and a clock for deterministic tests.

/// How long a device that has just been opened has to deliver audio. A
/// Bluetooth headset first has to switch its microphone on.
const FIRST_AUDIO_TIMEOUT: Duration = Duration::from_secs(5);

/// A working microphone delivers audio many times per second, silent or not.
/// After this long without a complete frame, it is considered lost.
const NO_AUDIO_TIMEOUT: Duration = Duration::from_secs(2);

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
/// Between errors or calls to `reopen`, `recv` delivers contiguous audio.
/// An interruption is reported before any audio from after the gap.
pub struct AudioStream {
    input: DeviceChoice,
    /// Why there is none, when the last attempt to open the microphone failed.
    capture: Result<Capture, AudioError>,
    /// Internal name of the last microphone, to find the same one again.
    device: Target,
    /// Holds what `recv` has returned. Audio from before and after a gap ends
    /// up back to back in the file.
    dump: Option<WavDump>,
}

impl AudioStream {
    /// Open the configured microphone once and report startup failures to the caller.
    /// After capture starts, callers decide how to recover from interruptions.
    pub fn start(input: DeviceChoice) -> Result<Self, OpenError> {
        let mut stream = Self {
            input,
            capture: Err(AudioError::NotOpen),
            device: Target::Default,
            dump: None,
        };
        stream.reopen()?;
        Ok(stream)
    }

    pub fn device_name(&self) -> &Target {
        &self.device
    }

    pub fn enable_dump(&mut self, path: &Path) {
        self.dump = WavDump::open(path);
    }

    /// Wait on the opening thread for audio or a stop request.
    ///
    /// After an error nothing more comes before `reopen`.
    pub fn recv(&mut self, shutdown: &AtomicBool) -> Result<Vec<f32>, AudioError> {
        let chunk = match &mut self.capture {
            Ok(capture) => capture.recv(shutdown)?,
            Err(e) => return Err(e.clone()),
        };
        if let Some(dump) = &mut self.dump {
            dump.write_samples(&chunk);
        }
        Ok(chunk)
    }

    /// Close the microphone and open it again.
    pub fn reopen(&mut self) -> Result<(), OpenError> {
        // First, since a device may refuse to be opened twice.
        drop(std::mem::replace(
            &mut self.capture,
            Err(AudioError::NotOpen),
        ));
        let previous = self.device.name();
        let opened = Capture::start(&self.input, previous);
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
    /// The thread's own socket. Shutting it down ends the thread.
    socket: UnixStream,
    /// The last partial frame has its own storage even when the queue is full.
    thread: Option<JoinHandle<(Vec<f32>, AudioError)>>,
}

impl Drop for Capture {
    fn drop(&mut self) {
        // Fails only if the connection is already gone, which also ends it.
        self.socket.shutdown(Shutdown::Both).ok();
        drop(self.join());
    }
}

impl Capture {
    fn start(
        input: &DeviceChoice,
        previous: Option<&pulse::DeviceName>,
    ) -> Result<(Self, Device), OpenError> {
        let mut connection = Connection::open()?;
        let source = devices::choose(&mut connection, Direction::Capture, input, previous)?;
        Self::read(connection, &source, CaptureTiming::DEFAULT, capture_time)
            .map_err(OpenError::from)
    }

    /// Start recording and read until interrupted.
    fn read(
        connection: Connection,
        source: &Target,
        timing: CaptureTiming,
        clock: impl Fn() -> Result<CaptureTime> + Send + 'static,
    ) -> Result<(Self, Device), pulse::SetupError> {
        // Fail startup here if the host lacks the capture clock. The baseline
        // must also precede any audio queued before the uncork reply.
        let baseline = clock()?;
        let (mut recording, device) = connection
            .record(source)
            .map_err(|e| e.context("Failed to open the microphone"))?;
        let socket = recording.socket()?;
        let (sender, receiver) = crossbeam_channel::bounded(CHANNEL_CHUNKS);
        let main = std::thread::current();
        let thread = std::thread::Builder::new()
            .name("audio-capture".into())
            .spawn(move || {
                let end = read_audio(&mut recording, &sender, &main, timing, baseline, clock);
                drop(sender);
                main.unpark();
                end
            })
            .context("Failed to spawn the audio capture thread")?;
        Ok((
            Self {
                receiver,
                ended: None,
                socket,
                thread: Some(thread),
            },
            device,
        ))
    }

    fn join(&mut self) -> Option<(Vec<f32>, AudioError)> {
        self.thread
            .take()?
            .join()
            .map_err(|_| {
                error!("Audio capture thread panicked");
            })
            .ok()
    }

    fn recv(&mut self, shutdown: &AtomicBool) -> Result<Vec<f32>, AudioError> {
        loop {
            if shutdown.load(Ordering::SeqCst) {
                self.socket.shutdown(Shutdown::Both).ok();
                return Err(AudioError::Ended);
            }
            match self.receiver.try_recv() {
                Ok(chunk) => return Ok(chunk),
                // Both Stop and the producer unpark the opening thread. The
                // timeout also covers a producer panic before the last wake.
                Err(TryRecvError::Empty) => std::thread::park_timeout(NO_AUDIO_TIMEOUT),
                Err(TryRecvError::Disconnected) => {
                    if let Some((tail, reason)) = self.join() {
                        self.ended = Some(reason);
                        if !tail.is_empty() {
                            return Ok(tail);
                        }
                    }
                    return Err(self.ended.clone().unwrap_or(AudioError::Ended));
                }
            }
        }
    }
}

/// Linux boot time minus monotonic time is cumulative time asleep. The boot
/// reading is bracketed, so the truth is always between the two bounds. A
/// scheduling delay moves them apart, but can never look like a suspend.
#[derive(Clone, Copy)]
struct CaptureTime {
    boot: Duration,
    least_sleep: Duration,
    most_sleep: Duration,
}

impl CaptureTime {
    fn read() -> Result<Self> {
        let before = clock_time(libc::CLOCK_MONOTONIC)?;
        let boot = clock_time(libc::CLOCK_BOOTTIME)?;
        let after = clock_time(libc::CLOCK_MONOTONIC)?;
        Ok(Self {
            boot,
            least_sleep: boot.saturating_sub(after),
            most_sleep: boot.saturating_sub(before),
        })
    }

    fn doubt(&self) -> Duration {
        self.most_sleep.saturating_sub(self.least_sleep)
    }
}

/// The most precise of up to three readings. A machine so busy that all three
/// are vague is no reason to end a recording: a suspend shorter than the doubt
/// goes unseen here, and the next precise reading still finds it.
fn capture_time() -> Result<CaptureTime> {
    // Well below one 16 kHz sample period, even across two readings.
    const PRECISE: Duration = Duration::from_micros(10);

    let mut best = CaptureTime::read()?;
    for _ in 0..2 {
        if best.doubt() <= PRECISE {
            break;
        }
        let again = CaptureTime::read()?;
        if again.doubt() < best.doubt() {
            best = again;
        }
    }
    Ok(best)
}

fn clock_time(id: libc::clockid_t) -> Result<Duration> {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: time is valid writable storage for the clock reading.
    if unsafe { libc::clock_gettime(id, &mut time) } != 0 {
        return Err(std::io::Error::last_os_error()).context("Read the Linux capture clock");
    }
    Ok(Duration::new(
        u64::try_from(time.tv_sec)?,
        u32::try_from(time.tv_nsec)?,
    ))
}

/// The socket uses Instant, which pauses during suspend. The capture clock
/// also catches a gap when audio is already queued by the time we resume.
struct Watchdog {
    socket: Instant,
    capture: Duration,
    timeout: Duration,
}

impl Watchdog {
    fn arm(now: Duration, timeout: Duration) -> Self {
        Self {
            socket: Instant::now() + timeout,
            capture: now + timeout,
            timeout,
        }
    }

    fn expired(&self, now: Duration) -> bool {
        now > self.capture || Instant::now() > self.socket
    }
}

/// Return the last partial frame and the reason capture ended.
fn read_audio(
    recording: &mut Recording,
    sender: &Sender<Vec<f32>>,
    main: &Thread,
    timing: CaptureTiming,
    baseline: CaptureTime,
    clock: impl Fn() -> Result<CaptureTime>,
) -> (Vec<f32>, AudioError) {
    let mut frames = FrameBuffer::default();
    let lost = |error: anyhow::Error| AudioError::Lost(Arc::new(error));
    // Keep the tightest upper bound for the whole recording. Never rebase
    // on resume, even when a packet only completes a partial sample or frame.
    let mut most_sleep = baseline.most_sleep;
    let mut checked_time = || -> Result<Duration> {
        let now = clock()?;
        anyhow::ensure!(
            now.least_sleep <= most_sleep,
            "System suspended during capture"
        );
        most_sleep = most_sleep.min(now.most_sleep);
        Ok(now.boot)
    };
    let start = match checked_time() {
        Ok(now) => now,
        Err(e) => return (Vec::new(), lost(e)),
    };
    let mut watchdog = Watchdog::arm(start, timing.first);
    let gap = loop {
        let audio = match recording.next(watchdog.socket) {
            Ok(Some(audio)) => audio,
            Ok(None) => break AudioError::TimedOut(watchdog.timeout),
            Err(e) => break lost(e),
        };
        let now = match checked_time() {
            Ok(now) => now,
            Err(e) => break lost(e),
        };
        if watchdog.expired(now) {
            break AudioError::TimedOut(watchdog.timeout);
        }
        let mut rest = audio.as_slice();
        let mut prior = frames.tail().len();
        while let Some(frame) = frames.next(&mut rest) {
            match sender.try_send(frame.to_vec()) {
                Ok(()) => {
                    main.unpark();
                    prior = 0;
                    watchdog = Watchdog::arm(now, timing.idle);
                }
                Err(TrySendError::Disconnected(_)) => return (Vec::new(), AudioError::Ended),
                Err(TrySendError::Full(mut rejected)) => {
                    // Keep any prefix accepted from the previous packet.
                    rejected.truncate(prior);
                    return (rejected, AudioError::TooSlow);
                }
            }
        }
    };
    (frames.tail().to_vec(), gap)
}

#[cfg(test)]
mod tests;
