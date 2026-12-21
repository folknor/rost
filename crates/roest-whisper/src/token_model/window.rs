use crate::{FRAMES_PER_POSITION, Result};

/// This many frames or fewer are too short to hold speech. A timestamp that leaves no more of the clip
/// ends the text, and [`crate::Engine::transcribe`] starts no window for so little.
pub(crate) const TOO_SHORT: usize = 10;

/// The audio a window covers, in mel frames of 10 ms.
/// Encoded frames come from whole encoder positions. Remaining frames may end
/// between positions. Production windows use `for_remaining`; decoder tests can
/// supply frame counts directly to exercise timestamp boundaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    /// Start of the window, in clip-relative mel frames.
    pub start: usize,
    /// Frames the encoder saw.
    pub encoded: usize,
    /// Frames of audio from the start of the window to the end of the clip. More than `encoded` if
    /// other windows follow, fewer if the window ends in silence.
    pub remaining: usize,
}

impl Window {
    pub(crate) fn for_remaining(
        start: usize,
        context: crate::AudioContext,
        remaining: usize,
        full: usize,
    ) -> Result<Self> {
        Ok(Self {
            start,
            encoded: FRAMES_PER_POSITION * context.positions(remaining, full)?,
            remaining,
        })
    }

    pub(crate) fn positions(&self) -> usize {
        self.encoded / FRAMES_PER_POSITION
    }

    /// First frame after which too little of the clip remains for speech.
    fn first_clip_end(&self) -> usize {
        self.remaining.saturating_sub(TOO_SHORT)
    }

    pub(crate) fn is_clip_end(&self, time: usize) -> bool {
        time >= self.first_clip_end()
    }

    pub(crate) fn first_clip_end_step(&self) -> usize {
        self.first_clip_end().div_ceil(FRAMES_PER_POSITION)
    }

    /// The furthest a window can move the clip on: never past audio the encoder has not seen.
    pub fn longest_advance(&self) -> usize {
        self.encoded.min(self.remaining)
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
                start: 19,
                encoded: 3000,
                remaining,
            };
            assert_eq!(window.first_clip_end_step(), first);
            assert!(window.is_clip_end(first * FRAMES_PER_POSITION));
            if first > 0 {
                assert!(!window.is_clip_end((first - 1) * FRAMES_PER_POSITION));
            }
        }
    }
}
