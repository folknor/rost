use anyhow::Result;
use roest::live::{Source, Update};
use tracing::info;

use crate::{config, report, stt, vad};
use roest::audio::duration;

/// The whole file as one dictation, cut into pieces and cleaned as røst
/// types a dictation.
pub(crate) fn run_transcribe(path: &std::path::Path, config: &config::Config) -> Result<()> {
    let samples = roest::wav::read(path)?;
    info!(
        path = ?path,
        samples = samples.len(),
        seconds = duration(samples.len()).as_secs_f32(),
        "Loaded WAV"
    );
    let vad_config = config.transcribe_vad();
    let source = Source::Whole {
        vad: vad::load(vad_config)?.stream(),
        threshold: vad_config.speech_threshold,
    };
    let decoders = stt::decoders(config.stt()?, false)?;
    let mut abandoned = None;
    stt::run_file(source, decoders, &samples, |update| match update {
        Update::Done { text, .. } => report::line(format_args!("{}", text.render(stt::GAP_MARK))),
        Update::Abandoned { reason, .. } => abandoned = Some(reason),
        _ => {}
    });
    match abandoned {
        Some(reason) => anyhow::bail!("The transcription was abandoned: {reason}"),
        None => Ok(()),
    }
}
