use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender, TrySendError};
use roest::wav::{MAX_MONO_SAMPLES, PCM_FULL_SCALE, wav_header};
use std::fs::File;
use std::io::{BufWriter, Seek, Write};
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tracing::{error, info, warn};

use crate::config::{AudioConfig, DeviceChoice};
pub mod env;
use crate::pulse::{self, Connection, Device, Direction};

#[derive(Clone, Debug)]
pub(crate) struct SharedError(Arc<anyhow::Error>);

impl From<anyhow::Error> for SharedError {
    fn from(error: anyhow::Error) -> Self {
        Self(Arc::new(error))
    }
}

impl std::fmt::Display for SharedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.0, f)
    }
}

impl std::error::Error for SharedError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.0.source()
    }
}

#[derive(Clone, Debug)]
pub(crate) enum AudioError {
    NotOpen,
    Open(OpenError),
    Lost(SharedError),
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
            Self::TimedOut(timeout) => write!(f, "No audio for {timeout:?}"),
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
            Self::Lost(error) => error.source(),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum OpenError {
    NotFound { wanted: String, available: String },
    Setup(Arc<pulse::SetupError>),
}

impl From<pulse::SetupError> for OpenError {
    fn from(error: pulse::SetupError) -> Self {
        Self::Setup(Arc::new(error))
    }
}

impl std::fmt::Display for OpenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound { wanted, available } => {
                write!(f, "No device matches {wanted:?}. There are: {available}")
            }
            Self::Setup(error) => std::fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for OpenError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NotFound { .. } => None,
            Self::Setup(error) => error.source(),
        }
    }
}

impl OpenError {
    pub fn same_cause(&self, previous: &Self) -> bool {
        use pulse::{Refusal, SetupCause};
        match (self, previous) {
            (Self::NotFound { .. }, Self::NotFound { .. }) => true,
            // The server can report the same missing device after local selection.
            (Self::NotFound { .. }, Self::Setup(error))
            | (Self::Setup(error), Self::NotFound { .. }) => {
                error.cause == Some(SetupCause::Refused(Refusal::NoSuchEntity))
            }
            (Self::Setup(current), Self::Setup(previous)) => {
                current.cause.is_some() && current.cause == previous.cause
            }
        }
    }
}

// Keep capture watchdogs internal until hardware needs different budgets.
// Capture::read already accepts timing and a clock for deterministic tests.

/// How long a device that has just been opened has to deliver audio. A
/// Bluetooth headset first has to switch its microphone on.
const FIRST_AUDIO_TIMEOUT: Duration = Duration::from_secs(5);

/// A working microphone delivers audio many times per second, silent or not.
/// After this long without any, it is considered lost.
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

/// Samples in a chunk (32ms).
const CHUNK_SAMPLES: usize = 512;

/// How many chunks (8s) can wait for the pipeline.
const CHANNEL_CHUNKS: usize = 256;

/// List microphones and speakers for choosing input and output devices.
pub fn list_devices() -> Result<Vec<String>> {
    let mut connection = Connection::open()?;
    let mut listing = Vec::new();
    for device in connection.devices(Direction::Capture)? {
        if !device.monitor {
            listing.push(format!("Microphone: {device}"));
        }
    }
    for device in connection.devices(Direction::Playback)? {
        listing.push(format!("Speaker: {device}"));
    }
    Ok(listing)
}

/// The internal name of the device that the configuration asks for, or `None`
/// for the server's default.
pub fn choose_device(
    connection: &mut Connection,
    direction: Direction,
    wanted: &DeviceChoice,
    previous: Option<&str>,
) -> Result<Option<String>, OpenError> {
    let DeviceChoice::Named(wanted) = wanted else {
        return Ok(None);
    };
    let devices = connection.devices(direction)?;
    let found = pulse::matching(&devices, wanted, previous);
    let names = |devices: &[&Device]| {
        let names: Vec<String> = devices.iter().map(ToString::to_string).collect();
        names.join(", ")
    };
    let Some(device) = found.first() else {
        let all: Vec<&Device> = devices.iter().filter(|d| !d.monitor).collect();
        return Err(OpenError::NotFound {
            wanted: wanted.clone(),
            available: names(&all),
        });
    };
    if found.len() > 1 && previous != Some(device.name.as_str()) {
        warn!(
            "Several devices match {wanted:?}: {}. Using the first",
            names(&found)
        );
    }
    Ok(Some(device.name.clone()))
}

/// Captures from the microphone and provides 16kHz mono f32 chunks.
///
/// All that `recv` returns between two errors, or calls to `reopen` and
/// `drain`, is one piece of audio without gaps, as far as the sound server lets
/// us know. Anything that breaks it is an error, so nobody who listens takes
/// audio from both sides of a gap for consecutive.
pub struct AudioStream<'a> {
    config: &'a AudioConfig,
    /// Why there is none, when the last attempt to open the microphone failed.
    capture: Result<Capture, AudioError>,
    /// Internal name of the last microphone, to find the same one again.
    device: Option<String>,
    /// Holds what `recv` has returned. Audio from before and after a gap ends
    /// up back to back in the file.
    dump: Option<WavDump>,
}

impl<'a> AudioStream<'a> {
    /// Open the configured microphone once and report startup failures to the caller.
    /// After capture starts, callers decide how to recover from interruptions.
    /// Interactive enrollment drains old audio, detection reports the gap, and
    /// the daemon retries after notifying the listener.
    pub fn start(config: &'a AudioConfig) -> Result<Self, OpenError> {
        let mut stream = Self {
            config,
            capture: Err(AudioError::NotOpen),
            device: None,
            dump: None,
        };
        stream.reopen()?;
        Ok(stream)
    }

    pub fn device_name(&self) -> Option<&str> {
        self.device.as_deref()
    }

    pub fn enable_dump(&mut self, path: &Path) {
        self.dump = WavDump::open(path);
    }

    /// Block until an audio chunk is available. Returns 16kHz mono f32 samples.
    ///
    /// After an error nothing more comes before `reopen`.
    pub fn recv(&mut self) -> Result<Vec<f32>, AudioError> {
        let chunk = self.capture.as_ref().map_err(Clone::clone)?.recv()?;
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
        let previous = self.device.as_deref();
        let opened = Capture::start(self.config, previous);
        match opened {
            Ok((capture, device)) => {
                if previous != Some(device.name.as_str()) {
                    info!("Listening to {device}");
                }
                self.device = Some(device.name);
                self.capture = Ok(capture);
                Ok(())
            }
            Err(e) => {
                self.capture = Err(AudioError::Open(e.clone()));
                Err(e)
            }
        }
    }

    /// Start over with audio recorded from now on.
    ///
    /// For use after a wait in which nobody called `recv`: what was captured
    /// meanwhile is old, and some of it may be lost. If the microphone cannot
    /// be opened again, the next `recv` says why.
    pub fn drain(&mut self) {
        if let Err(e) = self.reopen() {
            warn!("Cannot open the microphone: {e:#}");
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
    /// Why there is no more audio. Set before the channel closes.
    ended: Arc<OnceLock<AudioError>>,
    /// The thread's own socket. Shutting it down ends the thread.
    socket: UnixStream,
    /// `None` only while dropping.
    thread: Option<JoinHandle<()>>,
}

impl Drop for Capture {
    fn drop(&mut self) {
        // Fails only if the connection is already gone, which also ends it.
        self.socket.shutdown(Shutdown::Both).ok();
        if self.thread.take().is_some_and(|t| t.join().is_err()) {
            error!("Audio capture thread panicked");
        }
    }
}

impl Capture {
    fn start(config: &AudioConfig, previous: Option<&str>) -> Result<(Self, Device), OpenError> {
        let mut connection = Connection::open()?;
        let source = choose_device(
            &mut connection,
            Direction::Capture,
            &config.input_device,
            previous,
        )?;
        let device = connection
            .record(source.as_deref(), roest::wav::SAMPLE_RATE)
            .map_err(|e| e.context("Failed to open the microphone"))?;
        Ok((
            Self::read(connection, CaptureTiming::DEFAULT, capture_time)
                .map_err(pulse::SetupError::from)?,
            device,
        ))
    }

    /// Read the stream that `connection` records.
    fn read(
        mut connection: Connection,
        timing: CaptureTiming,
        clock: impl Fn() -> Result<Duration> + Send + 'static,
    ) -> Result<Self> {
        let socket = connection.socket()?;
        let (sender, receiver) = crossbeam_channel::bounded(CHANNEL_CHUNKS);
        let ended = Arc::new(OnceLock::new());
        let reason = Arc::clone(&ended);
        let thread = std::thread::Builder::new()
            .name("audio-capture".into())
            .spawn(move || {
                if let Err(e) = read_audio(&mut connection, &sender, timing, clock) {
                    // Nobody else sets it.
                    reason.set(e).ok();
                }
            })
            .context("Failed to spawn the audio capture thread")?;
        Ok(Self {
            receiver,
            ended,
            socket,
            thread: Some(thread),
        })
    }

    fn recv(&self) -> Result<Vec<f32>, AudioError> {
        // The thread ends when the audio stops, so this does not wait forever.
        self.receiver
            .recv()
            .map_err(|_| self.ended.get().cloned().unwrap_or(AudioError::Ended))
    }
}

/// Linux CLOCK_BOOTTIME includes suspend time, so a suspend breaks continuity.
fn capture_time() -> Result<Duration> {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: time is valid writable storage for the clock reading.
    if unsafe { libc::clock_gettime(libc::CLOCK_BOOTTIME, &mut time) } != 0 {
        return Err(std::io::Error::last_os_error())
            .context("Read the Linux CLOCK_BOOTTIME capture clock");
    }
    Ok(Duration::new(
        u64::try_from(time.tv_sec)?,
        u32::try_from(time.tv_nsec)?,
    ))
}

/// Pass audio on until there is a gap in it, which is the error, or until
/// nobody wants it.
fn read_audio(
    connection: &mut Connection,
    sender: &Sender<Vec<f32>>,
    timing: CaptureTiming,
    clock: impl Fn() -> Result<Duration>,
) -> Result<(), AudioError> {
    let mut bytes = Vec::new();
    let mut timeout = timing.first;
    let lost = |error: anyhow::Error| AudioError::Lost(error.into());
    let mut capture_deadline = clock().map_err(lost)? + timeout;
    let mut socket_deadline = Instant::now() + timeout;
    let gap = loop {
        let audio = match connection.recorded(socket_deadline) {
            Ok(Some(audio)) => audio,
            Ok(None) => break AudioError::TimedOut(timeout),
            Err(e) => break lost(e),
        };
        // Socket waits use Instant, which stops during system suspend on Linux.
        // Check the capture clock before accepting even a packet already queued.
        let now = match clock() {
            Ok(now) => now,
            Err(e) => break lost(e),
        };
        if now > capture_deadline {
            break AudioError::TimedOut(timeout);
        }
        if !audio.is_empty() {
            bytes.extend(audio);
            timeout = timing.idle;
            capture_deadline = now + timeout;
            socket_deadline = Instant::now() + timeout;
        }
        while bytes.len() >= CHUNK_SAMPLES * size_of::<f32>() {
            match sender.try_send(pulse::take_samples(&mut bytes, CHUNK_SAMPLES)) {
                Ok(()) => {}
                Err(TrySendError::Disconnected(_)) => return Ok(()),
                Err(TrySendError::Full(_)) => {
                    return Err(AudioError::TooSlow);
                }
            }
        }
    };
    let rest = pulse::take_samples(&mut bytes, CHUNK_SAMPLES);
    if !rest.is_empty() {
        // Less than 32ms, so it is no great loss if there is no room for it.
        sender.try_send(rest).ok();
    }
    Err(gap)
}

/// A WAV file (16kHz, mono, PCM-16) of what røst hears. The sizes in its header
/// are filled in on drop.
struct WavDump {
    writer: Option<BufWriter<File>>,
    samples_written: u32,
    path: PathBuf,
}

impl WavDump {
    fn open(path: &Path) -> Option<Self> {
        match Self::create(path) {
            Ok(dump) => {
                info!("Dumping captured audio to {path:?}");
                Some(dump)
            }
            Err(e) => {
                warn!("ROST_DUMP_WAV set but could not open {path:?}: {e}");
                None
            }
        }
    }

    fn create(path: &Path) -> std::io::Result<Self> {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty());
        let mut private = tempfile::NamedTempFile::new_in(parent.unwrap_or(Path::new(".")))?;
        private.write_all(&wav_header(0, roest::wav::SAMPLE_RATE))?;
        let file = private.persist(path)?;
        Ok(Self {
            writer: Some(BufWriter::new(file)),
            samples_written: 0,
            path: path.into(),
        })
    }

    fn write_samples(&mut self, samples: &[f32]) {
        let Some(writer) = &mut self.writer else {
            return;
        };
        let remaining = (MAX_MONO_SAMPLES - self.samples_written) as usize;
        let count = remaining.min(samples.len());
        for &s in &samples[..count] {
            let scaled = (s.clamp(-1.0, 1.0) * PCM_FULL_SCALE).round();
            #[allow(clippy::cast_possible_truncation)]
            let pcm = scaled.clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
            if let Err(e) = writer.write_all(&pcm.to_le_bytes()) {
                warn!(
                    "Disabled WAV dump {:?} after a write failure: {e}",
                    self.path
                );
                self.finalize(true);
                return;
            }
        }
        self.samples_written += u32::try_from(count).expect("count fits in RIFF");
        if self.samples_written == MAX_MONO_SAMPLES {
            warn!("Reached the RIFF size limit for WAV dump {:?}", self.path);
            self.finalize(false);
        }
    }

    fn finalize(&mut self, write_failed: bool) {
        let Some(mut writer) = self.writer.take() else {
            return;
        };
        let recover = write_failed || writer.flush().is_err();
        // Drop buffered PCM after an error. Retrying it could extend the file
        // beyond the complete samples that reached disk.
        let (mut file, _) = writer.into_parts();
        let written = if recover {
            self.recover(&mut file)
        } else {
            self.write_header(&mut file)
        };
        match written {
            Ok(()) => info!(
                "Closed WAV dump {:?} ({} samples)",
                self.path, self.samples_written
            ),
            Err(e) => warn!("Failed to finish WAV dump {:?}: {e}", self.path),
        }
    }

    fn recover(&mut self, file: &mut File) -> std::io::Result<()> {
        let header_len = wav_header(0, roest::wav::SAMPLE_RATE).len() as u64;
        let samples = file.metadata()?.len().saturating_sub(header_len) / 2;
        self.samples_written = u32::try_from(samples.min(u64::from(MAX_MONO_SAMPLES)))
            .map_err(std::io::Error::other)?;
        file.set_len(header_len + 2 * u64::from(self.samples_written))?;
        self.write_header(file)
    }

    fn write_header(&self, file: &mut File) -> std::io::Result<()> {
        file.rewind()?;
        file.write_all(&wav_header(self.samples_written, roest::wav::SAMPLE_RATE))
    }
}

impl Drop for WavDump {
    fn drop(&mut self) {
        self.finalize(false);
    }
}

#[cfg(test)]
mod tests;
