use anyhow::{Context, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, StreamConfig};
use crossbeam_channel::{Receiver, Sender, TrySendError};
use tracing::{debug, error, info, warn};

use crate::config::AudioConfig;
use crate::resample::AudioResampler;

/// Target sample rate for the entire pipeline (VAD, wake word, STT all require 16kHz).
const TARGET_SAMPLE_RATE: u32 = 16000;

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
        let guard = devnull.as_ref().and_then(|_| {
            // SAFETY: dup is safe on a valid fd
            let saved = unsafe { libc::dup(2) };
            if saved >= 0 { Some(saved) } else { None }
        }).map(RestoreStderr);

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
pub struct AudioStream {
    /// Receives 16kHz mono f32 audio chunks
    receiver: Receiver<Vec<f32>>,
    /// Keep the cpal stream alive - dropping it stops capture
    _stream: cpal::Stream,
}

impl AudioStream {
    /// Start capturing audio from the default input device.
    /// Audio is resampled to 16kHz mono f32 and sent in chunks.
    pub fn start(config: &AudioConfig) -> Result<Self> {
        let host = suppress_alsa_stderr(cpal::default_host);

        let device = if &config.input_device == "default" {
            host.default_input_device()
                .context("No default input device available")?
        } else {
            // Try to find the named device
            let device_name = &config.input_device;
            suppress_alsa_stderr(|| {
                host.input_devices()
                    .ok()
                    .and_then(|mut devices| {
                        devices.find(|d| {
                            d.description()
                                .map(|desc| desc.to_string().contains(device_name.as_str()))
                                .unwrap_or(false)
                        })
                    })
            })
            .context("Could not find specified input device")?
        };

        let supported_config = device
            .default_input_config()
            .context("Failed to get default input config")?;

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

        let needs_resample = device_sample_rate != TARGET_SAMPLE_RATE;

        // Build a processing pipeline that runs on a separate thread.
        // The audio callback sends raw f32 mono chunks via try_send.
        // A processing thread handles resampling if needed.
        let (raw_sender, raw_receiver): (Sender<Vec<f32>>, Receiver<Vec<f32>>) =
            crossbeam_channel::bounded(64);

        // Spawn processing thread for resampling
        let target_rate = TARGET_SAMPLE_RATE;
        std::thread::Builder::new()
            .name("audio-resample".into())
            .spawn(move || {
                process_audio_thread(
                    raw_receiver,
                    &sender,
                    device_sample_rate,
                    target_rate,
                    needs_resample,
                );
            })
            .context("Failed to spawn audio processing thread")?;

        let channels = device_channels;

        let stream = build_input_stream(
            &device,
            &stream_config,
            sample_format,
            channels,
            raw_sender,
        )?;

        stream.play().context("Failed to start audio stream")?;

        info!(
            device_sample_rate,
            target_rate = TARGET_SAMPLE_RATE,
            needs_resample,
            "Audio capture started"
        );

        Ok(Self {
            receiver,
            _stream: stream,
        })
    }

    /// Block until an audio chunk is available. Returns 16kHz mono f32 samples.
    pub fn recv(&self) -> Result<Vec<f32>> {
        self.receiver
            .recv()
            .context("Audio channel closed unexpectedly")
    }

    /// Drain all pending audio chunks from the channel, discarding them.
    /// Returns the number of chunks drained.
    ///
    /// Call this before resuming wake word detection after a long blocking
    /// operation (STT, Claude, TTS) to avoid processing stale audio that
    /// includes our own speaker output.
    /// Currently unused - kept for potential error recovery (mic disconnect, etc.)
    #[allow(dead_code)]
    pub fn drain(&self) -> usize {
        let mut count = 0;
        while self.receiver.try_recv().is_ok() {
            count += 1;
        }
        count
    }

    /// Stop capturing audio by consuming the stream.
    pub fn stop(self) {
        // Dropping self._stream stops capture.
        // Dropping self.receiver closes the channel.
        info!("Audio capture stopped");
    }
}

/// Build the cpal input stream for the given sample format.
/// Converts samples to mono f32 and sends them via `try_send` so the
/// audio callback never blocks.
fn build_input_stream(
    device: &cpal::Device,
    stream_config: &StreamConfig,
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

/// Processing thread: receives raw mono chunks, resamples if needed,
/// and sends 16kHz chunks to the output channel.
fn process_audio_thread(
    input: Receiver<Vec<f32>>,
    output: &Sender<Vec<f32>>,
    source_rate: u32,
    target_rate: u32,
    needs_resample: bool,
) {
    if !needs_resample {
        // Pass through directly
        debug!("Audio processing: passthrough mode (no resampling needed)");
        for chunk in input {
            if output.send(chunk).is_err() {
                break; // Receiver dropped
            }
        }
        return;
    }

    // Create resampler
    let mut resampler = match AudioResampler::new(source_rate) {
        Ok(r) => r,
        Err(e) => {
            error!("Failed to create resampler: {}", e);
            return;
        }
    };

    debug!(
        source_rate,
        target_rate,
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
                    if !resampled.is_empty() && output.send(resampled).is_err() {
                        return; // Receiver dropped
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

    #[test]
    fn test_suppress_alsa_stderr() {
        // Just verify it doesn't panic and returns the value
        let result = suppress_alsa_stderr(|| 42);
        assert_eq!(result, 42);
    }
}
