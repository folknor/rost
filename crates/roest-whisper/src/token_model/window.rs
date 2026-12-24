use crate::{AudioContext, ContextLength, Frames, Positions};

/// This much or less is too short to hold speech. A timestamp that leaves no more of the clip
/// ends the text, and no window starts for so little.
const TOO_SHORT: Frames = Frames::new(10);

/// The first time after which too little of these `remaining` frames is left for speech.
fn first_clip_end(remaining: Frames) -> Positions {
    Positions::covering(remaining.saturating_sub(TOO_SHORT))
}

/// The audio a window covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    /// From the start of the clip. Every other time in a window counts from here.
    pub start: Frames,
    /// What the encoder sees.
    pub length: ContextLength,
    /// Audio to the clip end or to an earlier planned cut treated as a local clip end.
    /// Can exceed the context, fall short of it or end between positions.
    pub remaining: Frames,
}

impl Window {
    /// Enough audio to start a separate window.
    pub(crate) fn can_start(remaining: Frames) -> bool {
        remaining > TOO_SHORT
    }

    /// The window at `start` of a clip of `clip` frames, or `None` if the clip ends there: a
    /// timestamp at the start of the window would already end its text.
    pub(crate) fn starting_at(start: Frames, clip: Frames, context: AudioContext) -> Option<Self> {
        let remaining = clip - start;
        Self::can_start(remaining).then(|| Self::new(start, context, remaining))
    }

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
        first_clip_end(self.remaining)
    }

    /// The furthest a window can move the clip on: never past audio the encoder has not seen.
    pub fn longest_advance(&self) -> Frames {
        self.length.frames().min(self.remaining)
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
            // A window starts exactly where its first moment does not end the clip.
            let clip = window.start + window.remaining;
            assert_eq!(
                Window::starting_at(window.start, clip, AudioContext::Full),
                (!window.is_clip_end(Positions::new(0))).then_some(window)
            );
        }
    }
}
