use crate::vad::FRAME_SAMPLES;

/// Assembles whole VAD frames from successive chunks of mono audio.
pub struct FrameBuffer {
    samples: [f32; FRAME_SAMPLES],
    len: usize,
}

impl Default for FrameBuffer {
    fn default() -> Self {
        Self {
            samples: [0.0; FRAME_SAMPLES],
            len: 0,
        }
    }
}

impl FrameBuffer {
    /// Advances the chunk by one frame, borrowing directly from it when possible.
    /// If no whole frame is available, retains the remaining samples and empties the chunk.
    pub fn next<'a, 'chunk: 'a>(
        &'a mut self,
        chunk: &mut &'chunk [f32],
    ) -> Option<&'a [f32; FRAME_SAMPLES]> {
        if self.len == 0
            && let Some((frame, rest)) = chunk.split_first_chunk()
        {
            *chunk = rest;
            return Some(frame);
        }

        let count = (FRAME_SAMPLES - self.len).min(chunk.len());
        let (head, rest) = chunk.split_at(count);
        self.samples[self.len..self.len + count].copy_from_slice(head);
        self.len += count;
        *chunk = rest;
        if self.len == FRAME_SAMPLES {
            self.clear();
            return Some(&self.samples);
        }
        None
    }

    /// Samples still waiting for a whole frame.
    pub fn tail(&self) -> &[f32] {
        &self.samples[..self.len]
    }

    /// Discards the pending tail at a stream boundary.
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_in_order_and_clears_a_discontinuous_tail() {
        let audio: Vec<_> = (0..2 * FRAME_SAMPLES + 3).map(|i| i as f32).collect();
        let mut frames = FrameBuffer::default();
        let (mut first, mut rest) = audio.split_at(7);

        assert!(frames.next(&mut first).is_none());
        assert!(first.is_empty());
        assert_eq!(frames.tail(), &audio[..7]);
        assert_eq!(
            frames.next(&mut rest).expect("whole frame"),
            &audio[..FRAME_SAMPLES]
        );
        let direct = frames.next(&mut rest).expect("whole frame");
        assert_eq!(direct.as_ptr(), audio[FRAME_SAMPLES..].as_ptr());
        assert!(frames.next(&mut rest).is_none());
        assert_eq!(frames.tail(), &audio[2 * FRAME_SAMPLES..]);

        frames.clear();
        assert!(frames.tail().is_empty());
    }
}
