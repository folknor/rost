use std::collections::BTreeSet;
use std::ops::Range;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use roest::live::bench::Event;
use roest::live::{Diagnostic, JobOutcome, Phase, Update};

use super::{DriverPass, Plan, audio, micros};
use crate::report::{Group, Seal, Verdict};

fn position(samples: usize) -> u64 {
    micros(audio(samples))
}

#[derive(Default)]
struct Owner {
    committed: BTreeSet<usize>,
    discarded: BTreeSet<usize>,
    shown: BTreeSet<usize>,
}

pub(super) fn finish(
    pass: &mut DriverPass,
    plan: &Plan,
    start: Instant,
    sent: Vec<(Instant, Update)>,
    observations: impl Iterator<Item = Event>,
    jobs: impl Iterator<Item = Diagnostic>,
) -> Result<()> {
    let owner = Owner::observe(pass, plan, observations)?;
    updates(pass, plan, start, sent)?;
    for diagnostic in jobs {
        let job = Job::read(start, diagnostic)?;
        if job.phase == Phase::Speculative {
            owner.count(pass, &job)?;
        }
        if owner.committed.contains(&job.id) {
            pass.final_start_us = Some(job.start);
            pass.final_duration_us = Some(job.duration);
            pass.final_predicted = Some(job.phase == Phase::Speculative);
        }
        job.resumption(pass, plan.speech)?;
    }
    ensure!(
        pass.visible_to.is_none() || pass.visible_from.is_some(),
        "no source for visible change"
    );
    Ok(())
}

impl Owner {
    fn observe(
        pass: &mut DriverPass,
        plan: &Plan,
        observations: impl Iterator<Item = Event>,
    ) -> Result<Self> {
        let mut owner = Self::default();
        pass.quiet_start_us = plan.quiet.map(position);
        pass.endpoint_us = plan.endpoint.map(position);
        pass.resume_us = plan.resume.map(position);
        pass.speech_us = plan.speech.map(position);
        for event in observations {
            match event {
                Event::Seal {
                    through,
                    waiting,
                    last,
                } => {
                    pass.sealed_peak = pass.sealed_peak.max(waiting);
                    pass.seals.push(Seal {
                        through,
                        waiting,
                        last,
                    });
                }
                Event::Pause { through, paused } => {
                    if plan.quiet.is_some_and(|from| through > from)
                        && through <= plan.resume.unwrap_or(plan.samples.len())
                    {
                        pass.paused_us = paused.then(|| position(through));
                    } else if !paused && plan.resume.is_some_and(|at| through > at) {
                        pass.unpaused_us.get_or_insert(position(through));
                    }
                }
                Event::Committed(id) => {
                    owner.committed.insert(id);
                }
                Event::Discarded(id) => {
                    owner.discarded.insert(id);
                }
                Event::Shown(id) => {
                    owner.shown.insert(id);
                }
            }
        }
        if plan.quiet.is_some() && pass.refused_sample.is_none() {
            ensure!(
                pass.paused_us.is_some(),
                "driver did not hear the inserted pause"
            );
            ensure!(
                plan.resume.is_none() || pass.unpaused_us.is_some(),
                "driver never left the pause"
            );
        }
        Ok(owner)
    }
}

fn updates(
    pass: &mut DriverPass,
    plan: &Plan,
    start: Instant,
    sent: Vec<(Instant, Update)>,
) -> Result<()> {
    let mut finished = false;
    let mut before = String::new();
    for (at, update) in sent {
        let at = micros(at.duration_since(start));
        match update {
            Update::Text { view, .. } => {
                if pass.visible_us.is_none()
                    && before != view.tentative
                    && !view.tentative.is_empty()
                    && let Some(range) = view.tentative_range
                    && plan.speech.is_some_and(|heard| range.end >= heard)
                {
                    pass.visible_us = Some(at);
                    pass.visible_to = Some(range.end);
                }
                before = view.tentative;
            }
            Update::Ended { .. } => pass.confirmed_us = at,
            Update::Done { text, .. } => {
                pass.done_us = at;
                pass.text = Verdict::of(&crate::live::complete_text(&text)?);
                finished = true;
            }
            Update::Abandoned { reason, .. } => anyhow::bail!("abandoned: {reason}"),
            Update::Cut { .. } | Update::Started { .. } => {}
        }
    }
    ensure!(
        finished && pass.confirmed_us > 0,
        "missing end or final text"
    );
    Ok(())
}

struct Job {
    id: usize,
    phase: Phase,
    range: Range<usize>,
    start: u64,
    finish: u64,
    duration: u64,
    cancelled: bool,
}

impl Job {
    fn read(origin: Instant, diagnostic: Diagnostic) -> Result<Self> {
        let Diagnostic::Job {
            serial,
            job,
            range,
            started,
            took,
            outcome,
        } = diagnostic
        else {
            anyhow::bail!("speech detector failed during replay");
        };
        let cancelled = match outcome {
            JobOutcome::Done {
                retry_failure: None,
                ..
            } => false,
            JobOutcome::Cancelled => true,
            JobOutcome::Failed(_) | JobOutcome::Done { .. } => {
                anyhow::bail!("transcription job {serial} failed")
            }
        };
        Ok(Self {
            id: serial,
            phase: job.phase,
            range,
            start: micros(started.duration_since(origin)),
            finish: micros((started + took).duration_since(origin)),
            duration: micros(took),
            cancelled,
        })
    }

    fn resumption(&self, pass: &mut DriverPass, speech: Option<usize>) -> Result<()> {
        if speech.is_none_or(|through| self.range.end < through) {
            return Ok(());
        }
        if self.phase == Phase::Preview && pass.preview_start_us.is_none() {
            pass.preview_start_us = Some(self.start);
            pass.preview_finish_us = Some(self.finish);
            pass.preview_cancelled = Some(self.cancelled);
            pass.preview_from = Some(self.range.start);
            pass.preview_to = Some(self.range.end);
        }
        // In this single uncut piece successful previews advance strictly.
        // Agreement can show a previous job, and the view can include earlier
        // windows. Find the actual contributing range, never the newest job.
        if !self.cancelled
            && self.phase != Phase::Final
            && pass.visible_to == Some(self.range.end)
            && self.finish <= pass.visible_us.context("missing display time")?
        {
            ensure!(
                pass.visible_from.replace(self.range.start).is_none(),
                "ambiguous visible range"
            );
        }
        Ok(())
    }
}

impl Owner {
    fn count(&self, pass: &mut DriverPass, job: &Job) -> Result<()> {
        let add = |group: &mut Group| {
            group.count += 1;
            group.worker_us += job.duration;
        };
        add(&mut pass.started);
        let committed = self.committed.contains(&job.id);
        ensure!(
            committed != self.discarded.contains(&job.id),
            "missing or conflicting prediction outcome"
        );
        if job.cancelled {
            ensure!(!committed, "cancelled prediction committed");
            add(&mut pass.cancelled);
        } else {
            add(&mut pass.completed);
            if committed {
                add(&mut pass.committed);
            } else {
                add(&mut pass.discarded);
                if self.shown.contains(&job.id) {
                    add(&mut pass.shown_discarded);
                } else {
                    add(&mut pass.unused);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn successful_late_replies_are_discarded_and_cancelled_work_counts_once() -> Result<()> {
        let owner = Owner {
            committed: BTreeSet::from([4]),
            discarded: BTreeSet::from([1, 2, 3]),
            shown: BTreeSet::from([3, 4]),
        };
        let mut pass = DriverPass::default();
        for id in 1..=4 {
            let job = Job {
                id,
                phase: Phase::Speculative,
                range: 0..100,
                start: 0,
                finish: u64::try_from(id)?,
                duration: u64::try_from(id)?,
                cancelled: id == 1,
            };
            owner.count(&mut pass, &job)?;
        }
        assert_eq!((pass.started.count, pass.started.worker_us), (4, 10));
        assert_eq!((pass.completed.count, pass.completed.worker_us), (3, 9));
        assert_eq!(pass.cancelled.worker_us, 1);
        assert_eq!(pass.discarded.worker_us, 5);
        assert_eq!(pass.unused.worker_us, 2);
        assert_eq!(pass.shown_discarded.worker_us, 3);
        assert_eq!(pass.committed.worker_us, 4);
        Ok(())
    }

    #[test]
    fn a_change_can_show_an_earlier_window_than_the_one_just_finished() -> Result<()> {
        let mut pass = DriverPass {
            visible_us: Some(110),
            visible_to: Some(300),
            ..DriverPass::default()
        };
        for (range, start) in [(0..100, 20), (0..200, 40), (200..300, 60), (200..400, 80)] {
            Job {
                id: range.end,
                phase: Phase::Preview,
                range,
                start,
                finish: start + 20,
                duration: 20,
                cancelled: false,
            }
            .resumption(&mut pass, Some(150))?;
        }
        assert_eq!(
            (pass.preview_start_us, pass.preview_finish_us),
            (Some(40), Some(60))
        );
        assert_eq!((pass.preview_from, pass.preview_to), (Some(0), Some(200)));
        assert_eq!((pass.visible_from, pass.visible_to), (Some(200), Some(300)));
        Ok(())
    }
}
