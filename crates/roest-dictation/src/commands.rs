pub(crate) mod probe;
mod run;
pub(crate) mod transcribe;

pub(crate) use run::run;

/// A whole recording, however long. Our own dump can fill a WAV file, and the
/// commands that take one are run by hand to look into it. The library's
/// default limit would refuse that after a little over two hours.
fn read_wav(path: &std::path::Path) -> Result<Vec<f32>, roest::wav::ReadError> {
    let samples = roest::wav::read_with_limit(path, roest::wav::MAX_MONO_SAMPLES as usize)?;
    tracing::info!(
        path = %roest::diagnostic::path(path),
        samples = samples.len(),
        seconds = roest::audio::duration(samples.len()).as_secs_f32(),
        "Loaded WAV"
    );
    Ok(samples)
}

pub(crate) fn start(
    listener: crate::listener::Listener,
    config: &crate::config::SttConfig,
    previews: bool,
    stop: &crate::Stop,
) -> anyhow::Result<(roest::live::Dictation, roest::live::Updates)> {
    use anyhow::Context;
    use roest::live::{Dictation, Source};

    let decoders = crate::stt::decoders(config, previews).context("Failed to initialize STT")?;
    Ok(Dictation::start(
        Source::Listener(listener),
        decoders,
        crate::stt::settings(std::sync::Arc::clone(&stop.shutdown)),
    )?)
}

pub(crate) fn cut(forced: bool) -> &'static str {
    if forced {
        "without a pause"
    } else {
        "in a pause"
    }
}

/// What røst types for a dictation, if anything. The one place that decides
/// it, for the program and for the commands that show what it would do. A
/// diagnostic can show gaps even when there is nothing to type.
pub(crate) fn to_type(text: &roest::transcribe::FinalText) -> Option<String> {
    text.has_text().then(|| text.render(crate::stt::GAP_MARK))
}
