//! Prepare the samples before starting the replay clock. Whole recordings have no
//! endpointer. Stop feeding an ending exactly where the real endpoint would fire.

use anyhow::{Context, Result, ensure};
use roest::audio::SAMPLE_RATE;
use roest::vad::{
    End, EndpointOptions, Endpointer, FRAME_SAMPLES, Score, Silero, Threshold, Verdict,
};
use roest::wav;

use super::Args;

pub(super) struct Plan {
    pub samples: Vec<f32>,
    pub quiet: Option<usize>,
    pub resume: Option<usize>,
    pub speech: Option<usize>,
    pub endpoint: Option<usize>,
}

fn join(clips: &[Vec<f32>], repeats: usize, quiet: usize, after: &[Vec<f32>]) -> Plan {
    let mut samples = clips.concat().repeat(repeats);
    let start = samples.len();
    samples.resize(start + quiet * FRAME_SAMPLES, 0.0);
    let resume = (!after.is_empty()).then_some(samples.len());
    for clip in after {
        samples.extend_from_slice(clip);
    }
    Plan {
        samples,
        quiet: (quiet > 0).then_some(start),
        resume,
        speech: None,
        endpoint: None,
    }
}

fn speech_span(silero: &Silero, samples: &[f32]) -> Result<std::ops::Range<usize>> {
    let mut stream = silero.stream();
    let mut first = None;
    let mut end = 0;
    for (i, frame) in samples.as_chunks::<FRAME_SAMPLES>().0.iter().enumerate() {
        if Threshold::default().verdict(Score::Heard(stream.push(frame)?)) == Verdict::Speech {
            first.get_or_insert(i * FRAME_SAMPLES);
            end = (i + 1) * FRAME_SAMPLES;
        }
    }
    let start = first.context("no speech beside the inserted pause")?;
    Ok(start..end)
}

impl Plan {
    pub fn load(args: &Args, silero: &Silero) -> Result<Self> {
        let mut clips = args
            .recording
            .iter()
            .map(|p| wav::read(p))
            .collect::<Result<Vec<_>, _>>()?;
        let after = usize::from(args.resume_clips);
        ensure!(after < clips.len(), "missing speech before the pause");
        let mut tail = clips.split_off(clips.len() - after);
        let repeats = usize::from(args.repeats.get());
        let quiet = usize::from(args.quiet_frames);
        ensure!(quiet > 0 || tail.is_empty(), "no pause before resumption");
        // Discard padding on both sides of the join. Otherwise even a short
        // lead-in can turn 50 inserted frames into an endpoint (62 frames).
        if let Some(next) = tail.first_mut() {
            let mut all = clips.concat();
            all.truncate(speech_span(silero, &all)?.end);
            clips = vec![all];
            let start = speech_span(silero, next)?.start;
            next.drain(..start);
        }
        let mut plan = join(&clips, repeats, quiet, &tail);
        ensure!(!plan.samples.is_empty(), "empty plan");
        if quiet != 0 {
            plan.check_pause(silero)?;
            ensure!(
                plan.samples.len() < 26 * SAMPLE_RATE,
                "pause plan could predict a cut"
            );
        }
        Ok(plan)
    }

    fn check_pause(&mut self, silero: &Silero) -> Result<()> {
        let mut stream = silero.stream();
        let options = EndpointOptions::default();
        let mut endpoint = Endpointer::new(&options);
        for (i, frame) in self
            .samples
            .as_chunks::<FRAME_SAMPLES>()
            .0
            .iter()
            .enumerate()
        {
            let score = Score::Heard(stream.push(frame)?);
            let at = (i + 1) * FRAME_SAMPLES;
            if let Some(reason) = endpoint.push(score) {
                ensure!(
                    reason == End::Silence && self.resume.is_none() && Some(at) > self.quiet,
                    "unexpected endpoint {reason:?} at sample {at}"
                );
                self.endpoint = Some(at);
                break;
            }
            if let Some(resume) = self.resume {
                if at <= resume && at + FRAME_SAMPLES > resume {
                    ensure!(
                        endpoint.qualified(),
                        "speech before the pause did not qualify"
                    );
                }
                if at > resume && options.threshold.verdict(score) == Verdict::Speech {
                    self.speech.get_or_insert(at);
                }
            }
        }
        if self.resume.is_some() {
            ensure!(self.speech.is_some(), "detector heard no resumed speech");
        } else {
            self.samples.truncate(
                self.endpoint
                    .context("quiet did not trigger the endpoint")?,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joins_in_order_then_inserts_whole_quiet_frames() {
        let clips = [vec![1.0, 2.0], vec![3.0]];
        let plan = join(&clips, 2, 2, &[vec![4.0, 5.0]]);
        let resume = 6 + 2 * FRAME_SAMPLES;
        assert_eq!(plan.quiet, Some(6));
        assert_eq!(plan.resume, Some(resume));
        assert_eq!(plan.samples[..6], [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
        assert_eq!(plan.samples[6..resume], [0.0; 2 * FRAME_SAMPLES]);
        assert_eq!(plan.samples[resume..], [4.0, 5.0]);
        let plain = join(&clips, 1, 0, &[]);
        assert_eq!(plain.samples, [1.0, 2.0, 3.0]);
        assert_eq!((plain.quiet, plain.resume), (None, None));
    }
}
