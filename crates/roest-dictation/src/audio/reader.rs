//! What the capture thread makes of the packets: whole frames, for as long as they follow each other.

use std::ops::ControlFlow;

use super::*;
use crate::clock::{Asleep, Clock};

/// Reads a recording until something would make a gap in it.
///
/// Two rules decide that, and each kind of time has one of them. A suspend ends the
/// recording however short it is, if the clock can tell. While the machine is awake,
/// a whole frame has to come within the timeout. Both go by one reading of the clock
/// for each packet, taken when it has been decoded.
pub(super) struct Reader {
    recording: Recording,
    /// The clock that the connection judges the deadline by.
    clock: Clock,
    timing: CaptureTiming,
    frames: FrameBuffer,
    /// The tightest upper bound for the whole recording. Never rebase it on resume,
    /// even when a packet only completes a partial sample or frame.
    most_asleep: Duration,
    timeout: Duration,
    deadline: Instant,
}

fn lost(error: anyhow::Error) -> AudioError {
    AudioError::Lost(Arc::new(error))
}

/// The time, unless the reading proves a suspend: even the least time asleep is then
/// more than `most_asleep`, the smallest upper bound so far. A precise reading can show
/// a suspend that a vague one before it could not. One that is short enough to fit in
/// the doubt of the bound itself stays unseen.
fn awake(clock: &Clock, most_asleep: &mut Duration) -> Result<Instant, AudioError> {
    let reading = clock.read().map_err(lost)?;
    if reading.asleep.least > *most_asleep {
        return Err(lost(anyhow::anyhow!("System suspended during capture")));
    }
    *most_asleep = reading.asleep.most.min(*most_asleep);
    Ok(reading.now)
}

impl Reader {
    /// `baseline` is from before the recording started. The time for the first frame
    /// counts from here, and does not include the setup.
    pub(super) fn new(
        recording: Recording,
        timing: CaptureTiming,
        baseline: Asleep,
    ) -> Result<Self, AudioError> {
        let clock = recording.clock().clone();
        let mut most_asleep = baseline.most;
        let now = awake(&clock, &mut most_asleep)?;
        Ok(Self {
            recording,
            clock,
            timing,
            frames: FrameBuffer::default(),
            most_asleep,
            timeout: timing.first,
            deadline: now + timing.first,
        })
    }

    /// The next packet, and when it was accepted.
    fn packet(&mut self) -> Result<(Vec<f32>, Instant), AudioError> {
        match self.recording.next(self.deadline).map_err(lost)? {
            Some(audio) => Ok((audio, self.accept()?)),
            None => Err(AudioError::TimedOut(self.timeout)),
        }
    }

    /// Whether a packet that has been decoded still counts. The connection takes no
    /// message past the deadline, but decoding one and looking at the clock take time
    /// too.
    fn accept(&mut self) -> Result<Instant, AudioError> {
        let now = awake(&self.clock, &mut self.most_asleep)?;
        if now >= self.deadline {
            return Err(AudioError::TimedOut(self.timeout));
        }
        Ok(now)
    }

    /// Take one packet and hand over the frames that it completes. Breaks with the
    /// last partial frame and the reason when the recording is over.
    pub(super) fn step(
        &mut self,
        sender: &Sender<Vec<f32>>,
        main: &Thread,
    ) -> ControlFlow<(Vec<f32>, AudioError)> {
        let (audio, now) = match self.packet() {
            Ok(accepted) => accepted,
            Err(gap) => return ControlFlow::Break((self.frames.tail().to_vec(), gap)),
        };
        // Where such a sample is, there was sound that nobody has, so it is a gap like any other.
        // Silence in its place would pass for a working microphone, and if a filter of the server
        // is stuck on it, only opening the stream again can help.
        let bad = roest::audio::check(&audio).err();
        let mut rest = &audio[..bad.map_or(audio.len(), |bad| bad.at)];
        let mut prior = self.frames.tail().len();
        while let Some(frame) = self.frames.next(&mut rest) {
            match sender.try_send(frame.to_vec()) {
                Ok(()) => {
                    main.unpark();
                    prior = 0;
                    self.timeout = self.timing.idle;
                    self.deadline = now + self.timing.idle;
                }
                Err(TrySendError::Disconnected(_)) => {
                    return ControlFlow::Break((Vec::new(), AudioError::Ended));
                }
                Err(TrySendError::Full(mut rejected)) => {
                    // Keep any prefix accepted from the previous packet.
                    rejected.truncate(prior);
                    return ControlFlow::Break((rejected, AudioError::TooSlow));
                }
            }
        }
        if let Some(bad) = bad {
            let error = anyhow::Error::new(bad);
            let gap = lost(error.context("The sound server sent something else than sound"));
            return ControlFlow::Break((self.frames.tail().to_vec(), gap));
        }
        ControlFlow::Continue(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CHUNK_SAMPLES;
    use crate::pulse::fake::{FakeServer, recording};

    /// A reader on a clock that stands still, driven by the test itself.
    struct ByHand {
        clock: Clock,
        server: FakeServer,
        reader: Reader,
        sender: Sender<Vec<f32>>,
        frames: Receiver<Vec<f32>>,
    }

    impl ByHand {
        fn new(baseline: Asleep) -> Result<Self> {
            let clock = Clock::held_now();
            let (recording, server) = recording()?;
            let recording = recording.on_clock(clock.clone());
            let (sender, frames) = crossbeam_channel::bounded(CHANNEL_CHUNKS);
            Ok(Self {
                reader: Reader::new(recording, CaptureTiming::DEFAULT, baseline)?,
                clock,
                server,
                sender,
                frames,
            })
        }

        /// Send one packet and take it. What ends the recording, if it does.
        fn packet(&mut self, audio: &[f32]) -> Result<Option<(Vec<f32>, AudioError)>> {
            self.server.send_audio(audio)?;
            let step = self.reader.step(&self.sender, &std::thread::current());
            Ok(step.break_value())
        }
    }

    #[test]
    fn partial_packets_do_not_renew_the_frame_deadline() -> Result<()> {
        const SHORT: Duration = Duration::from_millis(100);
        for (first, limit) in [(true, FIRST_AUDIO_TIMEOUT), (false, NO_AUDIO_TIMEOUT)] {
            let mut by_hand = ByHand::new(Asleep::default())?;
            if !first {
                // The time before the first frame does not count against the next.
                by_hand.clock.advance(FIRST_AUDIO_TIMEOUT - SHORT);
                assert!(by_hand.packet(&[0.5; CHUNK_SAMPLES])?.is_none());
                assert_eq!(by_hand.frames.try_recv()?, [0.5; CHUNK_SAMPLES]);
            }
            by_hand.clock.advance(limit - SHORT);
            assert!(by_hand.packet(&[0.25])?.is_none());
            by_hand.clock.advance(SHORT);
            let (tail, why) = by_hand
                .packet(&[-0.5; CHUNK_SAMPLES - 1])?
                .expect("exactly at the limit");
            assert_eq!(tail, [0.25]);
            assert!(
                matches!(why, AudioError::TimedOut(t) if t == limit),
                "{why}"
            );
            assert!(by_hand.frames.is_empty());
        }
        Ok(())
    }

    #[test]
    fn a_packet_that_expires_while_it_is_decoded_does_not_count() -> Result<()> {
        const MOMENT: Duration = Duration::from_nanos(1);
        let mut by_hand = ByHand::new(Asleep::default())?;
        by_hand.server.send_audio(&[0.5; CHUNK_SAMPLES])?;
        by_hand.clock.advance(FIRST_AUDIO_TIMEOUT - MOMENT);
        let deadline = by_hand.reader.deadline;
        assert!(by_hand.reader.recording.next(deadline)?.is_some());
        assert!(by_hand.reader.accept().is_ok());
        by_hand.clock.advance(MOMENT);
        let why = by_hand.reader.accept().expect_err("too late");
        assert!(matches!(why, AudioError::TimedOut(t) if t == FIRST_AUDIO_TIMEOUT));
        Ok(())
    }

    #[test]
    fn a_vague_reading_is_no_suspend_and_the_next_precise_one_finds_it() -> Result<()> {
        const SECOND: Duration = Duration::from_secs(1);
        let mut by_hand = ByHand::new(Asleep::default())?;
        by_hand.clock.set_asleep(Duration::ZERO, 2 * SECOND);
        assert!(by_hand.packet(&[0.5; CHUNK_SAMPLES])?.is_none());
        by_hand.clock.set_asleep(SECOND, SECOND);
        let (_, why) = by_hand.packet(&[-0.5; CHUNK_SAMPLES])?.expect("a suspend");
        assert!(format!("{why:#}").contains("suspended"), "{why:#}");
        assert_eq!(by_hand.frames.len(), 1);
        Ok(())
    }

    #[test]
    fn the_reading_after_the_setup_tightens_a_vague_baseline() -> Result<()> {
        const SECOND: Duration = Duration::from_secs(1);
        let vague = Asleep {
            least: Duration::ZERO,
            most: 2 * SECOND,
        };
        let mut by_hand = ByHand::new(vague)?;
        by_hand.clock.set_asleep(SECOND, SECOND);
        let (_, why) = by_hand.packet(&[0.5; CHUNK_SAMPLES])?.expect("a suspend");
        assert!(format!("{why:#}").contains("suspended"), "{why:#}");
        Ok(())
    }
}
