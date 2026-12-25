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
    let mut result = Err(anyhow::anyhow!("The transcription ended without a result"));
    stt::run_file(source, decoders, &samples, |update| match update {
        Update::Done { text, .. } => {
            result = finish(&text, |line| report::line(format_args!("{line}")));
        }
        Update::Abandoned { reason, .. } => {
            result = Err(anyhow::anyhow!("The transcription was abandoned: {reason}"));
        }
        _ => {}
    });
    result
}

fn finish(text: &roest::transcribe::FinalText, print: impl FnOnce(&str)) -> Result<()> {
    print(&text.render(stt::GAP_MARK));
    if let Some((piece, error)) = text.failures().next() {
        if text.has_text() {
            anyhow::bail!("Partial transcription, piece {piece} failed: {error}");
        }
        anyhow::bail!("No text recovered, piece {piece} failed: {error}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use roest::roest_whisper::{Error, Frames};
    use roest::transcribe::{FinalText, PieceText};
    use std::sync::Arc;

    #[test]
    fn gaps_survive_even_when_the_command_fails() {
        let failure = PieceText::Failed(Arc::new(Error::Scores {
            window_start: Frames::ZERO,
            step: 7,
            row: 2,
        }));
        let mut text = FinalText::default();
        finish(&text, |line| assert_eq!(line, "")).expect("silence");
        text.pieces.push(failure);
        let error = finish(&text, |line| assert_eq!(line, "[...]")).expect_err("failed");
        assert!(error.to_string().contains("No text recovered"));
        text.pieces.push(PieceText::Text("Hei".into()));
        let error = finish(&text, |line| assert_eq!(line, "[...] Hei")).expect_err("partial");
        assert!(error.to_string().contains("Partial transcription"));
        text.pieces.remove(0);
        finish(&text, |line| assert_eq!(line, "Hei")).expect("complete");
    }
}
