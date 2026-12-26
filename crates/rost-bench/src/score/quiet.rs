//! Gives a clip another end: a chosen length of quiet after the last sound in it.
//!
//! How much of the quiet at the end the model hears can change the words, and a recording kept for
//! scoring seldom has as much of it as a dictation that waited for the speaker to go on.

use anyhow::Result;
use roest::vad::{FRAME_SAMPLES, Frames, Score, Silero, Threshold, Verdict};

/// A clip with less room sound of its own than this borrows some, since a very short stretch repeated
/// would hum.
const ENOUGH_ROOM: Frames = Frames::new(8);

/// Frames next to a sound that room sound is not taken from. They can hold the end of a word, or the
/// soft beginning of one.
const NEAR_SOUND: usize = 6;

/// A clip up to its last sound, and the quiet to put after it.
pub struct Quiet {
    spoken: usize,
    /// How much of the quiet after the last sound is the clip's own.
    pub own: Frames,
    /// The longest quiet in the clip, for what it lacks at the end.
    pub room: Vec<f32>,
}

impl Quiet {
    /// Look for the last sound, a frame that is not clearly quiet, and for the longest quiet in the clip. A
    /// clip without any sound is all end.
    pub fn find(silero: &Silero, threshold: Threshold, samples: &[f32]) -> Result<Self> {
        let mut vad = silero.stream();
        let mut quiet = Vec::new();
        for frame in samples.as_chunks::<FRAME_SAMPLES>().0 {
            quiet.push(threshold.verdict(Score::Heard(vad.push(frame)?)) == Verdict::Quiet);
        }
        let spoken = quiet
            .iter()
            .rposition(|quiet| !quiet)
            .map_or(0, |at| at + 1);
        let mut longest = 0..0;
        let mut start = 0;
        for run in quiet.chunk_by(|a, b| a == b) {
            let end = start + run.len();
            // The ends of the clip have no sound on the other side.
            let from = start + if start == 0 { 0 } else { NEAR_SOUND };
            let to = end
                - if end == quiet.len() {
                    0
                } else {
                    NEAR_SOUND.min(end)
                };
            if run[0] && to > from && to - from > longest.len() {
                longest = from..to;
            }
            start = end;
        }
        Ok(Self {
            spoken: spoken * FRAME_SAMPLES,
            own: Frames::new(quiet.len() - spoken),
            room: samples[longest.start * FRAME_SAMPLES..longest.end * FRAME_SAMPLES].to_vec(),
        })
    }

    pub fn borrows(&self) -> bool {
        Frames::whole_in(self.room.len()) < ENOUGH_ROOM
    }

    /// The clip with `length` of quiet after its last sound. What the clip lacks is room sound, its
    /// own or `borrowed`, forwards and backwards in turn so that no sample is far from the next.
    pub fn end(&self, samples: &[f32], length: Frames, borrowed: &[f32]) -> Vec<f32> {
        let own = length.min(self.own).samples();
        let mut ended = samples[..self.spoken + own].to_vec();
        let room = if self.borrows() { borrowed } else { &self.room };
        let there_and_back = room.iter().chain(room.iter().rev()).cycle();
        ended.extend(there_and_back.take(length.samples() - own));
        ended
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clip_gets_its_own_quiet_first_and_then_room_sound() {
        const LONG: usize = ENOUGH_ROOM.samples();
        let samples: Vec<f32> = (0..3 * FRAME_SAMPLES).map(|i| i as f32).collect();
        let mut clip = Quiet {
            spoken: 2 * FRAME_SAMPLES,
            own: Frames::ONE,
            room: vec![0.1; LONG],
        };
        clip.room[0] = 0.2;
        let ended = |clip: &Quiet, frames| clip.end(&samples, Frames::new(frames), &[0.3]);
        assert_eq!(ended(&clip, 0), samples[..clip.spoken]);
        assert_eq!(ended(&clip, 1), samples);
        let longer = ended(&clip, 1 + 2 * ENOUGH_ROOM.get());
        assert_eq!(longer.len(), samples.len() + 2 * LONG);
        assert_eq!(longer[..samples.len()], samples);
        let room = &longer[samples.len()..];
        assert_eq!((room[0], room[1]), (0.2, 0.1));
        assert_eq!((room[LONG], room.last()), (0.1, Some(&0.2)));
        clip.room.truncate(LONG - FRAME_SAMPLES);
        assert_eq!(ended(&clip, 2)[samples.len()..], [0.3; FRAME_SAMPLES]);
    }
}
