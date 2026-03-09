use anyhow::{Context, Result};
use core::num::NonZero;
use rodio::buffer::SamplesBuffer;
use rodio::{DeviceSinkBuilder, MixerDeviceSink, Player};
use tracing::{debug, info};

/// Audio playback via rodio 0.22.
///
/// Holds the output device sink alive and provides a method to play raw PCM samples.
pub struct AudioPlayer {
    sink: MixerDeviceSink,
}

impl AudioPlayer {
    /// Create a new player using the default output device.
    pub fn new() -> Result<Self> {
        let sink = DeviceSinkBuilder::open_default_sink()
            .context("Failed to open default audio output device")?;
        info!("Audio playback initialized");
        Ok(Self { sink })
    }

    /// Play raw i16 PCM samples at the given sample rate (mono).
    /// Blocks until playback is complete.
    pub fn play_blocking(&self, samples: &[i16], sample_rate: u32) {
        if samples.is_empty() {
            return;
        }

        let duration = samples.len() as f32 / sample_rate as f32;
        debug!(duration_s = duration, sample_rate, "Playing audio");

        // Convert i16 to f32 for rodio
        let f32_samples: Vec<f32> = samples.iter().map(|&s| s as f32 / i16::MAX as f32).collect();

        let channels = NonZero::new(1).unwrap();
        let rate = NonZero::new(sample_rate).unwrap();
        let source = SamplesBuffer::new(channels, rate, f32_samples);

        // Create a Player connected to the mixer, append source, wait for it to finish
        let player = Player::connect_new(self.sink.mixer());
        player.append(source);
        player.sleep_until_end();
    }
}
