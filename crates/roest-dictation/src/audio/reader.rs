//! Split accepted packets into detector frames on the socket reader.

use super::*;
use crate::CHUNK_SAMPLES;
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
    audio: Vec<f32>,
    offset: usize,
    ended: Option<AudioError>,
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
            audio: Vec::new(),
            offset: 0,
            ended: None,
            most_asleep,
            timeout: timing.first,
            deadline: now + timing.first,
        })
    }

    /// Return every accepted sample once, including the final short frame.
    pub(super) fn recv(&mut self) -> Result<&[f32], AudioError> {
        while self.audio.len() - self.offset < CHUNK_SAMPLES {
            if let Some(error) = &self.ended {
                if self.audio.len() == self.offset {
                    return Err(error.clone());
                }
                break;
            }
            if let Err(error) = self.packet() {
                self.ended = Some(error);
            }
        }
        let start = self.offset;
        self.offset = (start + CHUNK_SAMPLES).min(self.audio.len());
        Ok(&self.audio[start..self.offset])
    }

    /// Keep only the unfinished frame. A packet renews the watchdog
    /// once, however many frames it completes. A late packet contributes
    /// nothing, even if it would complete a frame.
    fn packet(&mut self) -> Result<(), AudioError> {
        self.audio.drain(..self.offset);
        self.offset = 0;
        let prior = self.audio.len();
        if !self
            .recording
            .append(self.deadline, &mut self.audio)
            .map_err(lost)?
        {
            return Err(AudioError::TimedOut(self.timeout));
        }
        let now = match self.accept() {
            Ok(now) => now,
            Err(error) => {
                self.audio.truncate(prior);
                return Err(error);
            }
        };
        // A bad sample is a gap. Keep its prefix but never put silence
        // in its place, which could mask a broken server filter.
        if let Err(bad) = roest::audio::check(&self.audio[prior..]) {
            self.audio.truncate(prior + bad.at);
            return Err(lost(
                anyhow::Error::new(bad).context("The sound server sent something else than sound"),
            ));
        }
        if self.audio.len() >= CHUNK_SAMPLES {
            self.timeout = self.timing.idle;
            self.deadline = now + self.timing.idle;
        }
        Ok(())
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pulse::fake::{FakeServer, recording};

    /// A reader on a clock that stands still, driven by the test itself.
    struct ByHand {
        clock: Clock,
        server: FakeServer,
        reader: Reader,
    }

    impl ByHand {
        fn new(baseline: Asleep) -> Result<Self> {
            let clock = Clock::held_now();
            let (recording, server) = recording()?;
            let recording = recording.on_clock(clock.clone());
            Ok(Self {
                reader: Reader::new(recording, CaptureTiming::DEFAULT, baseline)?,
                clock,
                server,
            })
        }

        /// Send one packet and take it. What ends the recording, if it does.
        fn packet(&mut self, audio: &[f32]) -> Result<Option<(Vec<f32>, AudioError)>> {
            self.server.send_audio(audio)?;
            Ok(self
                .reader
                .packet()
                .err()
                .map(|why| (self.reader.audio[self.reader.offset..].to_vec(), why)))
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
                assert_eq!(by_hand.reader.recv()?, [0.5; CHUNK_SAMPLES]);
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
        assert_eq!(by_hand.reader.audio, [0.5; CHUNK_SAMPLES]);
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
