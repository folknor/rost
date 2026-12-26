use std::path::PathBuf;

use anyhow::{Context, Result};
use roest::live::Settings;
use tracing::info;

use crate::{Stop, audio, config, env, listener, output, playback, signals};

pub(crate) fn run(config: &config::Config, driver: Settings, stop: &Stop) -> Result<()> {
    let sound = config.audio()?;
    let listen = config.listen()?;
    let stt = config.stt()?;
    info!("Røst {} starting...", env!("CARGO_PKG_VERSION"));
    let dump = env::var("ROST_DUMP_WAV").map(PathBuf::from);
    if let Some(path) = &dump {
        audio::check_dump_name(path)?;
    }

    let listener = listener::new(&listen, || info!("Waiting for the wake word"))?;

    let wake_sound = wake_sound(sound)?;

    // Nothing shows the text before it is typed, so no previews.
    let (dictation, updates) = super::start(listener, stt, false, driver)?;
    let input = sound.input_device.clone();
    output::run(updates, wake_sound, stop, signals::interrupted, || {
        info!("Press Ctrl+C to exit");
        crate::capture(input, dictation, stop, dump)
    })?;
    info!("Røst stopped.");
    Ok(())
}

fn wake_sound(audio: &config::AudioConfig) -> Result<Option<playback::AudioPlayer>> {
    let Some(path) = &audio.wake_sound else {
        return Ok(None);
    };
    let clip = playback::SoundClip::load(path).context("Failed to prepare the wake sound")?;
    Ok(Some(playback::AudioPlayer::new(
        &clip,
        audio.output_device.clone(),
        audio.sound_volume,
    )))
}
