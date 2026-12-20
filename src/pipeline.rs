use anyhow::Context;
use crossbeam_channel::{Receiver, Sender};
use rost_whisper::{Cancel, Error};
use tracing::{debug, error, info};

use crate::stt::Transcriber;
use crate::ydotool;

/// Room for more pieces than the longest dictation has, since each is cut
/// after 10s or more. It fills up only if the worker falls far behind.
const QUEUE_LEN: usize = 64;

/// Typed where a piece of a dictation could not be transcribed, so that the
/// gap is visible in the text.
const GAP_MARK: &str = "[...]";

/// Part of a dictation, to be transcribed.
pub struct Job {
    /// From `interrupt`. Once another interrupt has come, the job is stale.
    pub dictation: u64,
    /// May be empty if it is the last.
    pub audio: Vec<f32>,
    /// The dictation is complete and its text should be typed.
    pub last: bool,
}

/// The worker thread, which transcribes each piece of a dictation as it
/// arrives and types all the text via ydotool after the last one.
pub struct Pipeline {
    jobs: Sender<Job>,
}

impl Pipeline {
    pub fn new(transcriber: Transcriber) -> anyhow::Result<Self> {
        let (jobs, job_rx) = crossbeam_channel::bounded(QUEUE_LEN);
        std::thread::Builder::new()
            .name("pipeline-worker".into())
            .spawn(move || worker_loop(&job_rx, &transcriber))
            .context("Failed to spawn pipeline worker thread")?;
        Ok(Self { jobs })
    }

    /// Queue a job without blocking. Returns `false` if the queue is full or the
    /// worker gone. The caller must then give up the whole dictation.
    pub fn try_send(&self, job: Job) -> bool {
        self.jobs.try_send(job).is_ok()
    }
}

fn worker_loop(jobs: &Receiver<Job>, transcriber: &Transcriber) {
    let mut dictation = 0;
    let mut texts = Vec::new();
    for job in jobs {
        if job.dictation != dictation {
            dictation = job.dictation;
            texts.clear();
        }
        if crate::is_interrupted(dictation) {
            debug!("Skipping audio of an interrupted dictation");
            continue;
        }
        if !job.audio.is_empty() {
            let interrupted = || crate::is_interrupted(dictation);
            let text = transcribe(&job.audio, transcriber, Cancel::when(&interrupted));
            // Asked again, since the interrupt can come too late to stop it.
            if interrupted() {
                debug!("Interrupted while transcribing");
                continue;
            }
            texts.push(text);
        }
        if !job.last {
            continue;
        }

        let text = join(&texts);
        if text.is_empty() {
            info!("Transcription was empty, ignoring");
        } else if crate::is_interrupted(dictation) {
            // The last chance to take the text back.
            debug!("Interrupted before typing");
        } else if let Err(e) = ydotool::type_text(&text) {
            error!("Failed to type the dictation: {e:#}");
        }
    }
}

/// `None` if whisper failed or `cancel` stopped it.
pub fn transcribe(audio: &[f32], transcriber: &Transcriber, cancel: Cancel<'_>) -> Option<String> {
    let duration = audio.len() as f32 / 16000.0;
    info!("Transcribing {duration:.1}s");
    match transcriber.transcribe(audio, cancel) {
        Ok(text) => {
            info!("Transcribed: {text:?}");
            Some(text)
        }
        Err(Error::Cancelled) => None,
        Err(e) => {
            error!("STT failed: {e}");
            None
        }
    }
}

/// Join the texts of a dictation's pieces, marking those that failed. If none
/// succeeded there is nothing to type.
pub fn join(texts: &[Option<String>]) -> String {
    if texts.iter().flatten().all(String::is_empty) {
        return String::new();
    }
    let parts: Vec<&str> = texts
        .iter()
        .map(|t| t.as_deref().unwrap_or(GAP_MARK))
        .filter(|t| !t.is_empty())
        .collect();
    parts.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_marks_failed_pieces_between_text() {
        let text = |s: &str| Some(s.to_string());
        assert_eq!(join(&[text("En."), text(""), text("To.")]), "En. To.");
        assert_eq!(join(&[text("En."), None, text("To.")]), "En. [...] To.");
        assert_eq!(join(&[None, text("")]), "");
        assert_eq!(join(&[]), "");
    }
}
