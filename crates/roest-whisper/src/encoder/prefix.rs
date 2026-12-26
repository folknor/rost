//! The second convolution before positions are added. Only previews use this,
//! and only in a workspace that stays with one engine and so one set of weights.

#[derive(Default)]
pub(crate) struct Prefix {
    frames: Vec<f32>,
    rows: Vec<f32>,
}

impl Prefix {
    /// Both windows start at position zero, with the same left padding. Row p
    /// reads through frame 2p+2. Count only frames inside both shortened inputs,
    /// so neither right pad, nor a copy restored after convolution, can enter.
    pub(super) fn matching(&self, input: &[f32], bins: usize) -> usize {
        let same = self
            .frames
            .iter()
            .zip(input)
            .take_while(|(old, new)| old.to_bits() == new.to_bits())
            .count();
        (same / bins).saturating_sub(1) / 2
    }

    /// Only called after both products finish. The caller writes the suffix
    /// directly into the residual stream and needs the old prefix there too.
    pub(super) fn finish(&mut self, input: &[f32], rows: &mut [f32], kept: usize) {
        let (old, new) = rows.split_at_mut(kept);
        old.copy_from_slice(&self.rows[..kept]);
        self.rows.truncate(kept);
        self.rows.extend_from_slice(new);
        self.frames.clear();
        self.frames.extend_from_slice(input);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_whole_matching_frames_count_and_the_last_position_needs_padding() {
        let mut prefix = Prefix::default();
        prefix.finish(&[0.0; 16], &mut [1.0; 4], 0);
        assert_eq!(prefix.matching(&[0.0; 20], 2), 3);
        assert_eq!(prefix.matching(&[0.0; 6], 2), 1);
        for i in 0..16 {
            let mut frames = [0.0; 16];
            frames[i] = -0.0;
            assert_eq!(prefix.matching(&frames, 2), [0, 0, 0, 1, 1, 2, 2, 3][i / 2]);
        }
    }
}
