use std::ops::Range;

use crate::{AudioContext, ContextLength, Frames, Positions};

/// This much or less is too short to hold speech. A timestamp that leaves no more of the clip
/// ends the text, and [`crate::Engine::transcribe`] starts no window for so little.
pub(crate) const TOO_SHORT: Frames = Frames::new(10);

/// The audio a window covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    /// From the start of the clip. Every other time in a window counts from here.
    pub start: Frames,
    /// What the encoder sees.
    pub length: ContextLength,
    /// The audio from the start of the window to the end of the clip. More than `length` if
    /// other windows follow, less if the window ends in silence. It may end between positions.
    pub remaining: Frames,
}

impl Window {
    /// The window at `start` with `remaining` left of the clip.
    pub(crate) fn new(start: Frames, context: AudioContext, remaining: Frames) -> Self {
        Self {
            start,
            length: context.length(remaining),
            remaining,
        }
    }

    pub(crate) fn is_clip_end(&self, time: Positions) -> bool {
        time >= self.first_clip_end()
    }

    /// The first time after which too little of the clip remains for speech. This can be later
    /// than any timestamp of the window.
    pub(crate) fn first_clip_end(&self) -> Positions {
        Positions::covering(self.remaining.saturating_sub(TOO_SHORT))
    }

    /// The furthest a window can move the clip on: never past audio the encoder has not seen.
    pub fn longest_advance(&self) -> Frames {
        self.length.frames().min(self.remaining)
    }

    /// The parts of the clip before and after `cut`, up to the longest advance. `cut` counts from
    /// the start of the window, the parts from the start of the clip.
    pub(crate) fn split_at(&self, cut: Frames) -> [Range<Frames>; 2] {
        let middle = self.start + cut;
        [
            self.start..middle,
            middle..self.start + self.longest_advance(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_ending_timestamp_rounds_up_to_a_whole_position() {
        for (remaining, first) in [
            (0, 0),
            (10, 0),
            (11, 1),
            (12, 1),
            (13, 2),
            (2181, 1086),
            (3011, 1501),
        ] {
            let window = Window {
                start: Frames::new(19),
                length: ContextLength::FULL,
                remaining: Frames::new(remaining),
            };
            assert_eq!(window.first_clip_end(), Positions::new(first));
            assert!(window.is_clip_end(Positions::new(first)));
            if first > 0 {
                assert!(!window.is_clip_end(Positions::new(first - 1)));
            }
        }
    }

    #[test]
    fn a_split_covers_what_was_heard_on_the_clock_of_the_clip() {
        // The first encodes silence after the clip, the second leaves audio to another window.
        for (remaining, end) in [(1201, 4201), (9000, 4402)] {
            let window = Window {
                start: Frames::new(3000),
                length: 701.try_into().expect("length"),
                remaining: Frames::new(remaining),
            };
            let frames = |range: Range<Frames>| range.start.get()..range.end.get();
            assert_eq!(
                window.split_at(Frames::new(601)).map(frames),
                [3000..3601, 3601..end]
            );
        }
    }
}
