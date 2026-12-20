use anyhow::{Context, Result, anyhow, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, StreamConfig};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, TrySendError};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;
use tracing::{debug, error, info, warn};

use crate::config::AudioConfig;
use crate::resample::AudioResampler;

/// Target sample rate for the entire pipeline (VAD, wake word, STT all require 16kHz).
const TARGET_SAMPLE_RATE: u32 = 16000;

/// A working microphone delivers audio many times per second, silent or not.
/// After this long without any, it is considered lost.
const NO_AUDIO_TIMEOUT: Duration = Duration::from_secs(2);

/// Suppress ALSA stderr noise during device enumeration.
/// ALSA prints warnings about missing configs to stderr; this silences them
/// by redirecting fd 2 to /dev/null temporarily.
fn suppress_alsa_stderr<F, T>(f: F) -> T
where
    F: FnOnce() -> T,
{
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;

        /// Drop guard that restores stderr even if the closure panics.
        struct RestoreStderr(i32);
        impl Drop for RestoreStderr {
            fn drop(&mut self) {
                unsafe {
                    libc::dup2(self.0, 2);
                    libc::close(self.0);
                }
            }
        }

        let devnull = std::fs::File::open("/dev/null").ok();
        let guard = devnull
            .as_ref()
            .and_then(|_| {
                // SAFETY: dup is safe on a valid fd
                let saved = unsafe { libc::dup(2) };
                if saved >= 0 { Some(saved) } else { None }
            })
            .map(RestoreStderr);

        if let (Some(devnull), Some(_)) = (&devnull, &guard) {
            unsafe {
                libc::dup2(devnull.as_raw_fd(), 2);
            }
        }

        let result = f();

        drop(guard);
        result
    }

    #[cfg(not(target_os = "linux"))]
    {
        f()
    }
}

/// List available audio input/output devices.
pub fn list_devices() -> Result<()> {
    let host = suppress_alsa_stderr(cpal::default_host);

    if let Some(device) = host.default_input_device() {
        let config = device.default_input_config()?;
        info!(
            "Default input: {:?} ({} Hz, {} ch, {:?})",
            device.description(),
            config.sample_rate(),
            config.channels(),
            config.sample_format(),
        );
    } else {
        info!("No default input device found");
    }

    if let Some(device) = host.default_output_device() {
        info!("Default output: {:?}", device.description());
    }

    Ok(())
}

/// Convert multi-channel interleaved samples to mono by averaging channels.
fn to_mono(samples: &[f32], channels: u16) -> Vec<f32> {
    if channels == 1 {
        return samples.to_vec();
    }
    let ch = channels as usize;
    samples
        .chunks_exact(ch)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

/// Convert i16 samples to f32.
fn i16_to_f32(samples: &[i16]) -> Vec<f32> {
    samples
        .iter()
        .map(|&s| s as f32 / i16::MAX as f32)
        .collect()
}

/// Convert u16 samples to f32.
fn u16_to_f32(samples: &[u16]) -> Vec<f32> {
    samples
        .iter()
        .map(|&s| (s as f32 / u16::MAX as f32) * 2.0 - 1.0)
        .collect()
}

/// Audio stream that captures from the microphone and provides 16kHz mono f32 chunks.
pub struct AudioStream<'a> {
    config: &'a AudioConfig,
    /// `None` after a failed `reopen`. Declared before `dump`, so that its
    /// thread has stopped writing when the dump is closed.
    capture: Option<Capture>,
    /// Shared by all captures. Audio from before and after a loss ends up
    /// back to back in the file.
    dump: Option<Arc<WavDump>>,
}

impl<'a> AudioStream<'a> {
    /// Start capturing audio from the configured input device.
    /// Audio is resampled to 16kHz mono f32 and sent in chunks.
    pub fn start(config: &'a AudioConfig) -> Result<Self> {
        let dump = WavDump::from_env().map(Arc::new);
        Ok(Self {
            config,
            capture: Some(Capture::start(config, dump.clone())?),
            dump,
        })
    }

    /// Block until an audio chunk is available. Returns 16kHz mono f32 samples.
    ///
    /// An error means that the microphone is lost. Some losses end the capture,
    /// others just stop the audio, so waiting forever would not do.
    pub fn recv(&self) -> Result<Vec<f32>> {
        self.capture
            .as_ref()
            .and_then(|c| c.receiver.as_ref())
            .context("The microphone is not open")?
            .recv_timeout(NO_AUDIO_TIMEOUT)
            .map_err(|e| match e {
                RecvTimeoutError::Timeout => anyhow!("No audio for {NO_AUDIO_TIMEOUT:?}"),
                RecvTimeoutError::Disconnected => anyhow!("Audio capture ended"),
            })
    }

    /// Open the configured input device again after losing it.
    pub fn reopen(&mut self) -> Result<()> {
        // First, since a device may refuse to be opened twice.
        self.capture = None;
        self.capture = Some(Capture::start(self.config, self.dump.clone())?);
        Ok(())
    }

    /// Drain all pending audio chunks from the channel, discarding them.
    ///
    /// For use after a wait in which nobody called `recv`, when what is in the
    /// channel is old.
    pub fn drain(&self) {
        if let Some(receiver) = self.capture.as_ref().and_then(|c| c.receiver.as_ref()) {
            while receiver.try_recv().is_ok() {}
        }
    }

    /// Stop capturing audio by consuming the stream.
    pub fn stop(self) {
        drop(self);
        info!("Audio capture stopped");
    }
}

/// One opened input device and the thread that processes its audio.
struct Capture {
    /// Receives 16kHz mono f32 audio chunks. `None` only while dropping.
    receiver: Option<Receiver<Vec<f32>>>,
    /// Dropping it stops the capture. `None` only while dropping.
    stream: Option<cpal::Stream>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for Capture {
    fn drop(&mut self) {
        // The thread can be waiting for room in one channel or for audio in the
        // other. Both ends must be gone before it is joined.
        self.receiver = None;
        self.stream = None;
        if self.thread.take().is_some_and(|t| t.join().is_err()) {
            error!("Audio processing thread panicked");
        }
    }
}

impl Capture {
    fn start(config: &AudioConfig, dump: Option<Arc<WavDump>>) -> Result<Self> {
        let host = suppress_alsa_stderr(cpal::default_host);

        let (device, supported_config) = if &config.input_device == "default" {
            let device = host
                .default_input_device()
                .context("No default input device available")?;
            let cfg = device
                .default_input_config()
                .context("Failed to get default input config")?;
            (device, cfg)
        } else {
            // ALSA exposes many "hints" whose descriptions all contain the card
            // name (sysdefault, front, plughw, dsnoop, usbstream, ...). Most are
            // not openable for capture. Walk every match and pick the first one
            // whose default_input_config() actually succeeds.
            let needle = config.input_device.clone();
            let picked = suppress_alsa_stderr(|| {
                let devices = host.input_devices().ok()?;
                let mut tried: Vec<String> = Vec::new();
                let mut chosen: Option<(cpal::Device, cpal::SupportedStreamConfig)> = None;
                for d in devices {
                    let desc = match d.description() {
                        Ok(desc) => desc.to_string(),
                        Err(_) => continue,
                    };
                    if !desc.contains(needle.as_str()) {
                        continue;
                    }
                    match d.default_input_config() {
                        Ok(cfg) => {
                            info!(device = %desc, "Selected input device");
                            chosen = Some((d, cfg));
                            break;
                        }
                        Err(e) => {
                            tried.push(format!("{desc} ({e})"));
                        }
                    }
                }
                if chosen.is_none() && !tried.is_empty() {
                    warn!(
                        "No openable input device matched '{}'. Tried: {}",
                        needle,
                        tried.join("; ")
                    );
                }
                chosen
            });
            picked.with_context(|| {
                format!(
                    "Could not find an openable input device matching '{}'",
                    config.input_device
                )
            })?
        };

        let device_sample_rate = supported_config.sample_rate();
        let device_channels = supported_config.channels();
        let sample_format = supported_config.sample_format();

        info!(
            device_sample_rate,
            device_channels,
            ?sample_format,
            "Opening audio input stream"
        );

        let stream_config: StreamConfig = supported_config.config();

        // Bounded channel: 64 slots, try_send never blocks the audio callback
        let (sender, receiver): (Sender<Vec<f32>>, Receiver<Vec<f32>>) =
            crossbeam_channel::bounded(64);

        let resampler = if device_sample_rate == TARGET_SAMPLE_RATE {
            None
        } else {
            Some(AudioResampler::new(device_sample_rate)?)
        };

        // Build a processing pipeline that runs on a separate thread.
        // The audio callback sends raw f32 mono chunks via try_send.
        // A processing thread handles resampling if needed.
        let (raw_sender, raw_receiver): (Sender<Vec<f32>>, Receiver<Vec<f32>>) =
            crossbeam_channel::bounded(64);

        // Spawn processing thread for resampling
        let thread = std::thread::Builder::new()
            .name("audio-resample".into())
            .spawn(move || process_audio_thread(raw_receiver, &sender, resampler, dump.as_deref()))
            .context("Failed to spawn audio processing thread")?;

        let channels = device_channels;

        let stream =
            build_input_stream(&device, stream_config, sample_format, channels, raw_sender)?;

        // If this fails, dropping the capture also ends and joins the thread.
        let capture = Self {
            receiver: Some(receiver),
            stream: Some(stream),
            thread: Some(thread),
        };
        if let Some(stream) = &capture.stream {
            stream.play().context("Failed to start audio stream")?;
        }

        info!(
            device_sample_rate,
            target_rate = TARGET_SAMPLE_RATE,
            "Audio capture started"
        );
        Ok(capture)
    }
}

/// Build the cpal input stream for the given sample format.
/// Converts samples to mono f32 and sends them via `try_send` so the
/// audio callback never blocks.
fn build_input_stream(
    device: &cpal::Device,
    stream_config: StreamConfig,
    sample_format: SampleFormat,
    channels: u16,
    raw_sender: Sender<Vec<f32>>,
) -> Result<cpal::Stream> {
    let stream = match sample_format {
        SampleFormat::F32 => {
            let tx = raw_sender;
            device.build_input_stream(
                stream_config,
                move |data: &[f32], _info| {
                    let mono = to_mono(data, channels);
                    if let Err(TrySendError::Full(_)) = tx.try_send(mono) {
                        debug!("Audio channel full, dropping frame");
                    }
                },
                move |err| {
                    error!("Audio input stream error: {}", err);
                },
                None,
            )?
        }
        SampleFormat::I16 => {
            let tx = raw_sender;
            device.build_input_stream(
                stream_config,
                move |data: &[i16], _info| {
                    let f32_data = i16_to_f32(data);
                    let mono = to_mono(&f32_data, channels);
                    if let Err(TrySendError::Full(_)) = tx.try_send(mono) {
                        debug!("Audio channel full, dropping frame");
                    }
                },
                move |err| {
                    error!("Audio input stream error: {}", err);
                },
                None,
            )?
        }
        SampleFormat::U16 => {
            let tx = raw_sender;
            device.build_input_stream(
                stream_config,
                move |data: &[u16], _info| {
                    let f32_data = u16_to_f32(data);
                    let mono = to_mono(&f32_data, channels);
                    if let Err(TrySendError::Full(_)) = tx.try_send(mono) {
                        debug!("Audio channel full, dropping frame");
                    }
                },
                move |err| {
                    error!("Audio input stream error: {}", err);
                },
                None,
            )?
        }
        other => {
            bail!("Unsupported sample format: {other:?}");
        }
    };
    Ok(stream)
}

/// Open a WAV file for dumping the post-resample 16kHz mono stream if
/// `ROST_DUMP_WAV` is set. Writes a standard PCM-16 WAV header up front
/// and rewrites the size fields on drop. Returns None if the env var is
/// unset or the file cannot be opened.
struct WavDump {
    writer: Mutex<BufWriter<File>>,
    samples_written: Mutex<u32>,
    path: PathBuf,
}

impl WavDump {
    fn from_env() -> Option<Self> {
        let path = std::env::var_os("ROST_DUMP_WAV")?;
        let path = PathBuf::from(path);
        let file = match File::create(&path) {
            Ok(f) => f,
            Err(e) => {
                warn!("ROST_DUMP_WAV set but could not open {:?}: {}", path, e);
                return None;
            }
        };
        let mut writer = BufWriter::new(file);
        // Placeholder WAV header for 16kHz, mono, PCM-16. Sizes get fixed on drop.
        let header = wav_header(0, 16_000);
        if writer.write_all(&header).is_err() {
            return None;
        }
        info!("Dumping post-resample audio to {:?}", path);
        Some(Self {
            writer: Mutex::new(writer),
            samples_written: Mutex::new(0),
            path,
        })
    }

    fn write_samples(&self, samples: &[f32]) {
        let Ok(mut w) = self.writer.lock() else {
            return;
        };
        let Ok(mut count) = self.samples_written.lock() else {
            return;
        };
        for &s in samples {
            let scaled = (s.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round();
            #[allow(clippy::cast_possible_truncation)]
            let pcm = scaled.clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
            if w.write_all(&pcm.to_le_bytes()).is_err() {
                return;
            }
        }
        let added = u32::try_from(samples.len()).unwrap_or(u32::MAX);
        *count = count.saturating_add(added);
    }
}

impl Drop for WavDump {
    fn drop(&mut self) {
        let Ok(mut w) = self.writer.lock() else {
            return;
        };
        let Ok(count) = self.samples_written.lock() else {
            return;
        };
        if w.flush().is_err() {
            return;
        }
        let Ok(file) = w.get_mut().try_clone() else {
            return;
        };
        drop(w);
        let mut file = file;
        use std::io::Seek;
        let header = wav_header(*count, 16_000);
        if file.rewind().is_err() {
            return;
        }
        if file.write_all(&header).is_err() {
            return;
        }
        if file.flush().is_err() {
            return;
        }
        info!("Closed WAV dump {:?} ({} samples)", self.path, *count);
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

/// Processing thread: receives raw mono chunks, resamples if needed,
/// and sends 16kHz chunks to the output channel.
fn process_audio_thread(
    input: Receiver<Vec<f32>>,
    output: &Sender<Vec<f32>>,
    resampler: Option<AudioResampler>,
    dump: Option<&WavDump>,
) {
    let Some(mut resampler) = resampler else {
        // Pass through directly
        debug!("Audio processing: passthrough mode (no resampling needed)");
        for chunk in input {
            if let Some(d) = dump {
                d.write_samples(&chunk);
            }
            if output.send(chunk).is_err() {
                break; // Receiver dropped
            }
        }
        return;
    };

    debug!(
        input_frames = resampler.input_frames_next(),
        "Audio processing: resampling mode"
    );

    // Accumulation buffer for collecting enough samples for the resampler
    let mut accumulator: Vec<f32> = Vec::new();

    for chunk in input {
        accumulator.extend_from_slice(&chunk);

        // Process all complete chunks
        while accumulator.len() >= resampler.input_frames_next() {
            let needed = resampler.input_frames_next();
            let input_chunk: Vec<f32> = accumulator.drain(..needed).collect();

            match resampler.process(&input_chunk) {
                Ok(resampled) => {
                    if !resampled.is_empty() {
                        if let Some(d) = dump {
                            d.write_samples(&resampled);
                        }
                        if output.send(resampled).is_err() {
                            return; // Receiver dropped
                        }
                    }
                }
                Err(e) => {
                    warn!("Resampling error: {}", e);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_to_mono_single_channel() {
        let input = vec![0.5, -0.3, 0.8];
        let result = to_mono(&input, 1);
        assert_eq!(result, input);
    }

    #[test]
    fn test_to_mono_stereo() {
        let input = vec![0.4, 0.6, -0.2, 0.8];
        let result = to_mono(&input, 2);
        assert_eq!(result.len(), 2);
        assert!((result[0] - 0.5).abs() < 1e-6);
        assert!((result[1] - 0.3).abs() < 1e-6);
    }

    #[test]
    fn test_i16_to_f32_conversion() {
        let input = vec![0i16, i16::MAX, i16::MIN];
        let result = i16_to_f32(&input);
        assert!((result[0]).abs() < 1e-6);
        assert!((result[1] - 1.0).abs() < 1e-4);
        assert!((result[2] + 1.0).abs() < 1e-2);
    }

    #[test]
    fn test_u16_to_f32_conversion() {
        let input = vec![u16::MAX / 2, 0u16, u16::MAX];
        let result = u16_to_f32(&input);
        // Midpoint should be near 0
        assert!(result[0].abs() < 0.01);
        // 0 should be near -1
        assert!((result[1] + 1.0).abs() < 0.01);
        // MAX should be near 1
        assert!((result[2] - 1.0).abs() < 0.01);
    }

    /// A capture without a device. The caller plays the part of the device.
    fn fake_capture() -> Result<(Capture, Sender<Vec<f32>>)> {
        let (raw_sender, raw_receiver) = crossbeam_channel::bounded(64);
        let (sender, receiver) = crossbeam_channel::bounded(1);
        let thread = std::thread::Builder::new()
            .spawn(move || process_audio_thread(raw_receiver, &sender, None, None))?;
        let capture = Capture {
            receiver: Some(receiver),
            stream: None,
            thread: Some(thread),
        };
        Ok((capture, raw_sender))
    }

    #[test]
    fn recv_reports_a_lost_microphone() -> Result<()> {
        let config: AudioConfig = toml::from_str("")?;
        let (capture, device) = fake_capture()?;
        let stream = AudioStream {
            config: &config,
            capture: Some(capture),
            dump: None,
        };
        device.send(vec![0.5])?;
        assert_eq!(stream.recv()?, [0.5]);

        let error = |s: &AudioStream| s.recv().map_or_else(|e| e.to_string(), |_| "audio".into());
        // Open, but silent in the sense of sending nothing at all.
        assert!(error(&stream).contains("No audio"));
        drop(device);
        assert!(error(&stream).contains("ended"));
        Ok(())
    }

    #[test]
    fn dropping_a_capture_nobody_reads_does_not_hang() -> Result<()> {
        let (capture, device) = fake_capture()?;
        // More than the output holds, so that the thread waits for room.
        for _ in 0..4 {
            device.send(vec![0.0])?;
        }
        std::thread::sleep(Duration::from_millis(50));
        drop(capture);
        Ok(())
    }

    #[test]
    fn test_suppress_alsa_stderr() {
        // Just verify it doesn't panic and returns the value
        let result = suppress_alsa_stderr(|| 42);
        assert_eq!(result, 42);
    }
}
