use std::path::PathBuf;
use std::sync::{Arc, atomic::AtomicBool};

use anyhow::{Context, Result};
use roest::live::{Dictation, Source};
use tracing::info;

use crate::{Stop, audio, config, env, listener, output, playback, set_ctrlc_handler, stt};

pub(crate) fn run(config: &config::Config) -> Result<()> {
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

    let shutdown = Arc::new(AtomicBool::new(false));
    // Nothing shows the text before it is typed, so no previews.
    let decoders = stt::decoders(stt, false).context("Failed to initialize STT")?;
    let (dictation, updates) = Dictation::start(
        Source::Listener(listener),
        decoders,
        stt::settings(Arc::clone(&shutdown)),
    );
    let stop = Stop::new(Arc::clone(&shutdown));
    set_ctrlc_handler(stop.clone())?;
    let output = output::spawn(updates, wake_sound, stop)?;

    info!("Press Ctrl+C to exit");
    let result = crate::capture(sound.input_device.clone(), dictation, &shutdown, dump);
    output
        .join()
        .map_err(|_| anyhow::anyhow!("The output thread panicked"))??;
    result?;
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
