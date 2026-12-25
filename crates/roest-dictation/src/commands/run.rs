use std::sync::{Arc, atomic::AtomicBool};

use anyhow::{Context, Result};
use roest::live::{Dictation, Source};
use tracing::info;

use crate::{
    Stop, audio, config, env, listener, microphone, output, playback, set_ctrlc_handler, stt,
};

pub(crate) fn run(config: &config::Config) -> Result<()> {
    let audio = config.audio()?;
    let listen = config.listen()?;
    let stt = config.stt()?;
    info!("Røst {} starting...", env!("CARGO_PKG_VERSION"));

    let mut audio_stream = audio::AudioStream::start(audio.input_device.clone())
        .context("Failed to start audio capture")?;
    if let Some(path) = env::var("ROST_DUMP_WAV") {
        audio_stream.enable_dump(std::path::Path::new(&path));
    }
    info!("Audio capture started");

    let listener = listener::new(&listen)?;

    let wake_sound = wake_sound(audio)?;

    let shutdown = Arc::new(AtomicBool::new(false));
    // Nothing shows the text before it is typed, so no previews.
    let decoders = stt::decoders(stt, false).context("Failed to initialize STT")?;
    let (mut dictation, updates) = Dictation::start(
        Source::Listener(listener),
        decoders,
        stt::settings(Arc::clone(&shutdown)),
    );
    let stop = Stop::new(Arc::clone(&shutdown));
    let output = output::spawn(updates, wake_sound, stop.clone())?;

    set_ctrlc_handler(stop)?;

    info!("Listening for wake word...");
    info!("Press Ctrl+C to exit");

    microphone::listen(&mut audio_stream, &mut dictation, &shutdown);

    audio_stream.stop();
    // Every dictation not dispatched yet is abandoned, and the output stops.
    drop(dictation);
    output
        .join()
        .map_err(|_| anyhow::anyhow!("The output thread panicked"))??;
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
