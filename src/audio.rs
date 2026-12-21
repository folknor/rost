use anyhow::{Context, Result, anyhow, bail};
use crossbeam_channel::{Receiver, Sender, TrySendError};
use std::cell::RefCell;
use std::fs::File;
use std::io::{BufWriter, Seek, Write};
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tracing::{error, info, warn};

use crate::config::AudioConfig;
use crate::pulse::{self, Connection, Device, Direction};

/// Sample rate of the entire pipeline (VAD, wake word and STT all require 16kHz).
const SAMPLE_RATE: u32 = 16_000;

/// How long the sound server has to open a device.
const OPEN_LIMIT: Duration = Duration::from_secs(5);

/// How long a device that has just been opened has to deliver audio. A
/// Bluetooth headset first has to switch its microphone on.
const FIRST_AUDIO_TIMEOUT: Duration = Duration::from_secs(5);

/// A working microphone delivers audio many times per second, silent or not.
/// After this long without any, it is considered lost.
const NO_AUDIO_TIMEOUT: Duration = Duration::from_secs(2);

/// Samples in a chunk (32ms).
const CHUNK_SAMPLES: usize = 512;

/// How many chunks (8s) can wait for the pipeline.
const CHANNEL_CHUNKS: usize = 256;

/// Log every microphone and speaker, to choose `input_device` and
/// `output_device` from.
pub fn list_devices() -> Result<()> {
    let mut connection = Connection::open(OPEN_LIMIT)?;
    for device in connection.devices(Direction::Capture)? {
        if !device.monitor {
            info!("Microphone: {:?} ({})", device.description, device.name);
        }
    }
    for device in connection.devices(Direction::Playback)? {
        info!("Speaker: {:?} ({})", device.description, device.name);
    }
    Ok(())
}

/// The internal name of the device that the configuration asks for, or `None`
/// for the server's default.
pub fn choose_device(
    connection: &mut Connection,
    direction: Direction,
    wanted: &str,
    previous: Option<&str>,
) -> Result<Option<String>> {
    if wanted == "default" {
        return Ok(None);
    }
    let devices = connection.devices(direction)?;
    let found = pulse::matching(&devices, wanted, previous);
    let names = |devices: &[&Device]| {
        let names: Vec<String> = devices
            .iter()
            .map(|d| format!("{:?} ({})", d.description, d.name))
            .collect();
        names.join(", ")
    };
    let Some(device) = found.first() else {
        let all: Vec<&Device> = devices.iter().filter(|d| !d.monitor).collect();
        bail!("No device matches {wanted:?}. There are: {}", names(&all));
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
    capture: RefCell<Result<Capture, String>>,
    /// Internal name of the last microphone, to find the same one again.
    device: RefCell<Option<String>>,
    /// Holds what `recv` has returned. Audio from before and after a gap ends
    /// up back to back in the file.
    dump: Option<RefCell<WavDump>>,
}

impl<'a> AudioStream<'a> {
    /// Open the configured microphone once and report startup failures to the caller.
    /// After capture starts, callers decide how to recover from interruptions.
    pub fn start(config: &'a AudioConfig) -> Result<Self> {
        let stream = Self {
            config,
            capture: RefCell::new(Err("The microphone is not open".into())),
            device: RefCell::new(None),
            dump: WavDump::from_env().map(RefCell::new),
        };
        stream.reopen()?;
        Ok(stream)
    }

    /// Block until an audio chunk is available. Returns 16kHz mono f32 samples.
    ///
    /// After an error nothing more comes before `reopen`.
    pub fn recv(&self) -> Result<Vec<f32>> {
        let capture = self.capture.borrow();
        let chunk = capture.as_ref().map_err(|e| anyhow!("{e}"))?.recv()?;
        if let Some(dump) = &self.dump {
            dump.borrow_mut().write_samples(&chunk);
        }
        Ok(chunk)
    }

    /// Close the microphone and open it again.
    pub fn reopen(&self) -> Result<()> {
        // First, since a device may refuse to be opened twice.
        drop(
            self.capture
                .replace(Err("The microphone is not open".into())),
        );
        let previous = self.device.borrow().clone();
        let opened = Capture::start(self.config, previous.as_deref());
        match opened {
            Ok((capture, device)) => {
                if previous.as_ref() != Some(&device.name) {
                    info!("Listening to {:?} ({})", device.description, device.name);
                }
                self.device.replace(Some(device.name));
                drop(self.capture.replace(Ok(capture)));
                Ok(())
            }
            Err(e) => {
                drop(self.capture.replace(Err(format!("{e:#}"))));
                Err(e)
            }
        }
    }

    /// Start over with audio recorded from now on.
    ///
    /// For use after a wait in which nobody called `recv`: what was captured
    /// meanwhile is old, and some of it may be lost. If the microphone cannot
    /// be opened again, the next `recv` says why.
    pub fn drain(&self) {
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
    ended: Arc<OnceLock<String>>,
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
    fn start(config: &AudioConfig, previous: Option<&str>) -> Result<(Self, Device)> {
        let mut connection = Connection::open(OPEN_LIMIT)?;
        let source = choose_device(
            &mut connection,
            Direction::Capture,
            &config.input_device,
            previous,
        )?;
        let device = connection
            .record(source.as_deref(), SAMPLE_RATE)
            .context("Failed to open the microphone")?;
        Ok((Self::read(connection)?, device))
    }

    /// Read the stream that `connection` records.
    fn read(mut connection: Connection) -> Result<Self> {
        let socket = connection.socket()?;
        let (sender, receiver) = crossbeam_channel::bounded(CHANNEL_CHUNKS);
        let ended = Arc::new(OnceLock::new());
        let reason = Arc::clone(&ended);
        let thread = std::thread::Builder::new()
            .name("audio-capture".into())
            .spawn(move || {
                if let Err(e) = read_audio(&mut connection, &sender) {
                    // Nobody else sets it.
                    reason.set(format!("{e:#}")).ok();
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

    fn recv(&self) -> Result<Vec<f32>> {
        // The thread ends when the audio stops, so this does not wait forever.
        self.receiver.recv().map_err(|_| {
            let reason = self.ended.get().map_or("Audio capture ended", |r| r);
            anyhow!("{reason}")
        })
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
fn read_audio(connection: &mut Connection, sender: &Sender<Vec<f32>>) -> Result<()> {
    let mut bytes = Vec::new();
    let mut timeout = FIRST_AUDIO_TIMEOUT;
    let mut capture_deadline = capture_time()? + timeout;
    let mut socket_deadline = Instant::now() + timeout;
    let gap = loop {
        let audio = match connection.recorded(socket_deadline) {
            Ok(Some(audio)) => audio,
            Ok(None) => break anyhow!("No audio for {timeout:?}"),
            Err(e) => break e,
        };
        // Socket waits use Instant, which stops during system suspend on Linux.
        // Check the capture clock before accepting even a packet already queued.
        let now = match capture_time() {
            Ok(now) => now,
            Err(e) => break e,
        };
        if now > capture_deadline {
            break anyhow!("No audio for {timeout:?}");
        }
        if !audio.is_empty() {
            bytes.extend(audio);
            timeout = NO_AUDIO_TIMEOUT;
            capture_deadline = now + timeout;
            socket_deadline = Instant::now() + timeout;
        }
        while bytes.len() >= CHUNK_SAMPLES * size_of::<f32>() {
            match sender.try_send(pulse::take_samples(&mut bytes, CHUNK_SAMPLES)) {
                Ok(()) => {}
                Err(TrySendError::Disconnected(_)) => return Ok(()),
                Err(TrySendError::Full(_)) => {
                    bail!("røst could not keep up with the microphone, so audio was lost")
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
    /// The file that `ROST_DUMP_WAV` names, if it does and can be created.
    fn from_env() -> Option<Self> {
        let path = PathBuf::from(std::env::var_os("ROST_DUMP_WAV")?);
        match Self::create(&path) {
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
        let mut writer = BufWriter::new(File::create(path)?);
        writer.write_all(&wav_header(0, SAMPLE_RATE))?;
        Ok(Self {
            writer: Some(writer),
            samples_written: 0,
            path: path.into(),
        })
    }

    fn write_samples(&mut self, samples: &[f32]) {
        let Some(writer) = &mut self.writer else {
            return;
        };
        for &s in samples {
            let scaled = (s.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round();
            #[allow(clippy::cast_possible_truncation)]
            let pcm = scaled.clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
            if let Err(e) = writer.write_all(&pcm.to_le_bytes()) {
                warn!(
                    "Disabled WAV dump {:?} after a write failure: {e}",
                    self.path
                );
                // Discard the buffer without retrying the partial write on drop.
                if let Some(writer) = self.writer.take() {
                    drop(writer.into_parts());
                }
                return;
            }
        }
        let added = u32::try_from(samples.len()).unwrap_or(u32::MAX);
        self.samples_written = self.samples_written.saturating_add(added);
    }
}

impl Drop for WavDump {
    fn drop(&mut self) {
        let Some(mut writer) = self.writer.take() else {
            return;
        };
        let header = wav_header(self.samples_written, SAMPLE_RATE);
        // Rewinding writes out what is buffered first.
        let written = writer
            .rewind()
            .and_then(|()| writer.write_all(&header))
            .and_then(|()| writer.flush());
        match written {
            Ok(()) => info!(
                "Closed WAV dump {:?} ({} samples)",
                self.path, self.samples_written
            ),
            Err(e) => warn!("Failed to finish WAV dump {:?}: {e}", self.path),
        }
    }
}

fn wav_header(num_samples: u32, sample_rate: u32) -> [u8; 44] {
    let channels: u16 = 1;
    let bits: u16 = 16;
    let byte_rate = sample_rate * u32::from(channels) * u32::from(bits) / 8;
    let block_align = channels * bits / 8;
    let data_size = num_samples.saturating_mul(u32::from(block_align));
    let riff_size = 36u32.saturating_add(data_size);

    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&riff_size.to_le_bytes());
    h[8..12].copy_from_slice(b"WAVE");
    h[12..16].copy_from_slice(b"fmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    h[22..24].copy_from_slice(&channels.to_le_bytes());
    h[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    h[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    h[32..34].copy_from_slice(&block_align.to_le_bytes());
    h[34..36].copy_from_slice(&bits.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&data_size.to_le_bytes());
    h
}

#[cfg(test)]
mod tests;
