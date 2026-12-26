use std::ops::Range;
use std::sync::Arc;

use roest_whisper::GrowingClip;

use crate::segmentation::Boundary;

// Keep the piece start for a later final and one rolling preview tail.
// Each start has its own reflected edge and possibly a different frame grid.
// The clip also remembers the words of its last preview for the next one.
#[derive(Default)]
pub(super) struct Inputs {
    piece: Input,
    tail: Input,
}

impl Inputs {
    /// Give the sealed piece its input. A preview wholly beyond the cut can
    /// still grow from the same absolute start, even across a repair of the
    /// speech before it. Keep its samples, mel frames and draft together.
    pub fn seal(&mut self, boundary: &Boundary) -> Self {
        let mut sealed = std::mem::take(self);
        if !boundary.ended() && sealed.tail.start >= boundary.open() {
            let input = self.preview_input(boundary, sealed.tail.start);
            std::mem::swap(input, &mut sealed.tail);
        }
        sealed
    }

    pub fn piece(&mut self, boundary: &Boundary, range: &Range<usize>) -> Arc<GrowingClip> {
        self.piece
            .through(boundary.samples(range.clone()), range.start)
    }

    pub fn preview(&mut self, boundary: &Boundary, range: &Range<usize>) -> Arc<GrowingClip> {
        // A roll starts at or after the end of the previous window. Its
        // draft describes other audio. A cut through a window can leave
        // some of its speech, but untimed tokens cannot locate the cut.
        self.preview_input(boundary, range.start)
            .through(boundary.samples(range.clone()), range.start)
    }

    // Share mel with the final exactly when the absolute starts coincide.
    fn preview_input(&mut self, boundary: &Boundary, start: usize) -> &mut Input {
        if start == boundary.open() {
            &mut self.piece
        } else {
            &mut self.tail
        }
    }
}

#[derive(Default)]
struct Input {
    start: usize,
    clip: Arc<GrowingClip>,
}

impl Input {
    fn through(&mut self, samples: &[f32], start: usize) -> Arc<GrowingClip> {
        if self.start != start {
            self.start = start;
            self.clip = Arc::default();
        }
        // Each recording has its own Inputs. Boundary forbids appending
        // after removing a submit word, so a start always names the same
        // samples. A cut or submit can ask for less than a preview saw.
        // Jobs read only range.len() samples from the clip.
        if samples.len() > self.clip.samples().len() {
            // Usually the previous job is back and gone. Never wait on
            // a worker still using its snapshot or change its samples.
            if let Some(clip) = Arc::get_mut(&mut self.clip) {
                clip.append(&samples[clip.samples().len()..]);
            } else {
                // At most one fork per seal. A final predicted in silence
                // already has the right length. Keep contiguous samples for
                // pause searches and recovery, and share the stable mel rows.
                let extra = &samples[self.clip.samples().len()..];
                self.clip = Arc::new(self.clip.extended(extra));
            }
        }
        Arc::clone(&self.clip)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vad::{FRAME_SAMPLES, Score, Threshold};

    #[test]
    fn skipping_silence_cannot_displace_the_piece_start() {
        let mut boundary = Boundary::new(Threshold::default());
        for _ in 0..500 {
            boundary.push_frame(&[0.0; FRAME_SAMPLES], Score::heard(0.1));
        }
        boundary.push_frame(&[1.0; FRAME_SAMPLES], Score::heard(0.9));
        let mut inputs = Inputs::default();
        let whole = 0..boundary.audio().len();
        let piece = inputs.piece(&boundary, &whole);
        let skipped = boundary.preview(&(0..0)).expect("preview after silence");
        assert_eq!(skipped.start, 490 * FRAME_SAMPLES);
        let tail = inputs.preview(&boundary, &skipped);
        assert_eq!(tail.samples(), &boundary.audio()[skipped]);
        assert!(Arc::ptr_eq(&piece, &inputs.preview(&boundary, &whole)));
    }

    #[test]
    fn a_tail_starting_at_the_cut_becomes_the_piece_input() {
        let mut boundary = Boundary::new(Threshold::default());
        for _ in 0..crate::segmentation::PIECE_FRAMES.get() {
            boundary.push_frame(&[1.0; FRAME_SAMPLES], Score::heard(0.9));
        }
        let mut inputs = Inputs::default();
        let range = 313 * FRAME_SAMPLES..500 * FRAME_SAMPLES;
        let tail = inputs.preview(&boundary, &range);
        let cut = boundary.cut().expect("full piece");
        assert_eq!(cut.range.end, range.start);
        let mut sealed = inputs.seal(&boundary);
        assert!(!Arc::ptr_eq(&tail, &sealed.piece(&boundary, &cut.range)));
        assert!(Arc::ptr_eq(&tail, &inputs.piece(&boundary, &range)));
        assert!(Arc::ptr_eq(&tail, &inputs.preview(&boundary, &range)));
    }

    #[test]
    fn continuous_speech_keeps_only_piece_sized_clips() {
        use crate::audio::SAMPLE_RATE;
        use crate::segmentation::PIECE_FRAMES;

        let mut boundary = Boundary::new(Threshold::default());
        let mut inputs = Inputs::default();
        let mut previous = 0..0;
        for frame in 0..6 * 60 * SAMPLE_RATE / FRAME_SAMPLES {
            boundary.push_frame(&[1.0; FRAME_SAMPLES], Score::heard(0.9));
            if let Some(cut) = boundary.cut() {
                inputs.piece(&boundary, &cut.range);
                previous = 0..0;
            }
            if frame % 32 == 0
                && let Some(range) = boundary.preview(&previous)
            {
                inputs.preview(&boundary, &range);
                previous = range;
            }
            assert!(inputs.piece.clip.samples().len() <= PIECE_FRAMES.samples());
            assert!(inputs.tail.clip.samples().len() <= 10 * SAMPLE_RATE);
        }
        assert!(inputs.piece.start > 0 && inputs.tail.start > 0);
    }

    #[test]
    fn a_submit_can_shorten_the_recording_under_a_preview() {
        let mut boundary = Boundary::new(Threshold::default());
        for (frames, level) in [(20, 0.9), (10, 0.1), (5, 0.9)] {
            for _ in 0..frames {
                boundary.push_frame(&[level; FRAME_SAMPLES], Score::heard(level));
            }
        }
        let mut inputs = Inputs::default();
        let preview = inputs.preview(&boundary, &(0..boundary.audio().len()));
        assert!(boundary.remove_last_word());
        let range = boundary.finish(&[]).range;
        let clip = inputs.piece(&boundary, &range);
        assert!(Arc::ptr_eq(&preview, &clip));
        assert_eq!(range, 0..30 * FRAME_SAMPLES);
        assert_eq!(&clip.samples()[..range.len()], boundary.audio());
        assert_eq!(preview.samples().len(), 35 * FRAME_SAMPLES);
    }

    #[test]
    fn requests_share_a_growing_clip_without_changing_an_outstanding_job() {
        let audio: Vec<f32> = (0..80u8).map(f32::from).collect();
        let mut input = Input::default();
        let first = input.through(&audio[5..30], 5);
        let ptr = Arc::as_ptr(&first);
        drop(first);
        let next = input.through(&audio[5..60], 5);
        assert_eq!(Arc::as_ptr(&next), ptr);
        let cut = input.through(&audio[5..40], 5);
        assert!(Arc::ptr_eq(&next, &cut));
        let longer = input.through(&audio[5..80], 5);
        assert_eq!(next.samples(), &audio[5..60]);
        assert_eq!(longer.samples(), &audio[5..]);
        assert_eq!(input.through(&audio[20..30], 20).samples(), &audio[20..30]);
    }
}
