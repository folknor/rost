/// Numbers from -1 to 1 that look random and are always the same.
pub(crate) fn noise(count: usize, seed: u32) -> Vec<f32> {
    random(seed)
        .map(|bits| {
            let [_, _, low, high] = bits.to_le_bytes();
            // Map the signed high word to [-1, 1) in exact steps of 1/32768.
            f32::from(i16::from_le_bytes([low, high])) / 32768.0
        })
        .take(count)
        .collect()
}

/// Marsaglia's xorshift.
pub(crate) fn random(seed: u32) -> Random {
    Random(seed.wrapping_mul(2_654_435_761) | 1)
}

pub(crate) struct Random(u32);

impl Iterator for Random {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        Some(self.0)
    }
}

#[test]
fn seeds_keep_the_benchmark_stream() {
    let mut stream = random(1);
    assert_eq!(stream.next(), Some(0x512d_4711));
    assert_eq!(stream.next(), Some(0xc02c_6536));
    assert_eq!(noise(1, 1)[0].to_bits(), (20781.0_f32 / 32768.0).to_bits());
}
