//! The thread that transcribes, one job after the other, and how long each took.

use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use roest_whisper::{Cancel, Error};

use super::control::Control;
use super::{Decoders, Diagnostic, JobOutcome};
use crate::live::Job;
use crate::live::job::{JobInfo, Reply};
use crate::transcribe::{Cleaned, Note, preview_text};

pub struct Completion {
    pub reply: Reply,
    pub started: Instant,
    pub took: Duration,
}

impl Completion {
    pub fn diagnostic(&self) -> Diagnostic {
        let (Reply::Preview(request, answer) | Reply::Final(request, answer)) = &self.reply;
        let outcome = match answer {
            Ok(cleaned) => JobOutcome::Done {
                work: cleaned.work,
                retry_failure: cleaned.retry_failure.clone(),
            },
            Err(error) if matches!(**error, Error::Cancelled) => JobOutcome::Cancelled,
            Err(error) => JobOutcome::Failed(Arc::clone(error)),
        };
        Diagnostic::Job {
            serial: request.serial,
            started: self.started,
            job: request.about,
            range: request.range.clone(),
            took: self.took,
            outcome,
        }
    }
}

/// Returns at a stop, or when no more jobs come.
///
/// The time is only reported. Nothing in the driver decides anything by it, so this is a plain
/// stopwatch around the work and not a clock that could be given.
pub fn work(mut decode: impl FnMut(Job) -> Reply, jobs: &Receiver<Job>, control: &Control) {
    for job in jobs {
        if control.stopped() {
            return;
        }
        let started = Instant::now();
        let reply = decode(job);
        control.complete(Completion {
            reply,
            started,
            took: started.elapsed(),
        });
    }
}

pub fn run(
    decoders: &Decoders,
    job: Job,
    control: &Control,
    notes: fn(JobInfo, Note<'_>),
) -> Reply {
    match job {
        Job::Preview(request) => {
            // Dictation::start enables previews only with these same decoders.
            let (_, options) = decoders.preview.as_ref().expect("previews enabled");
            let stop = || request.cancelled() || control.stopped();
            let result = decoders
                .engine
                .preview(
                    &request.clip,
                    0..request.range.len(),
                    options,
                    Cancel::when(&stop),
                )
                .map(|report| Cleaned {
                    text: preview_text(&report.transcript, &mut |note| notes(request.about, note)),
                    work: report.work(),
                    retry_failure: None,
                })
                .map_err(Arc::new);
            Reply::Preview(request, result)
        }
        Job::Final(request) => {
            let stop = || request.cancelled() || control.stopped();
            let result = decoders
                .cleaner
                .transcribe_growing(
                    &decoders.engine,
                    &request.clip,
                    request.range.len(),
                    Cancel::when(&stop),
                    &mut |note| notes(request.about, note),
                )
                .map_err(Arc::new);
            Reply::Final(request, result)
        }
    }
}
