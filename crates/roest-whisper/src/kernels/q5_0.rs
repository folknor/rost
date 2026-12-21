//! ggml's q5_0 format: blocks of 32 weights that share a scale, at five bits each.
//!
//! A block is an IEEE binary16 scale, 32 bits with the top bit of each weight, then 16 bytes with the
//! low four bits: weight `i` in the low half of byte `i`, weight `i + 16` in the high half. A weight
//! is its five bits minus 16, times the scale.

/// Weights per block.
pub const BLOCK: usize = 32;

/// Bytes per block.
pub const BLOCK_BYTES: usize = 22;

/// IEEE binary16 as stored in a q5_0 block, including in packed panels.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct F16(pub u16);

impl F16 {
    pub(super) fn scale(block: &[u8; BLOCK_BYTES]) -> Self {
        Self(u16::from_le_bytes([block[0], block[1]]))
    }

    pub(super) fn is_finite(self) -> bool {
        self.0 & 0x7c00 != 0x7c00
    }
}

/// The scale and the weights, from -16 to 15, of one block.
pub(super) fn unpack(block: &[u8; BLOCK_BYTES]) -> (f32, [i8; BLOCK]) {
    let scale = f32::from(F16::scale(block));
    let high = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    let bit = |i: usize| if high >> i & 1 == 1 { 0 } else { -16 };
    let mut weights = [0; BLOCK];
    for (i, &byte) in block[6..].iter().enumerate() {
        weights[i] = (byte & 15).cast_signed() + bit(i);
        weights[i + 16] = (byte >> 4).cast_signed() + bit(i + 16);
    }
    (scale, weights)
}

/// Expands whole blocks to floats.
pub fn dequantize(blocks: &[u8], out: &mut [f32]) {
    let (blocks, rest) = blocks.as_chunks::<BLOCK_BYTES>();
    assert!(rest.is_empty() && out.len() == blocks.len() * BLOCK);
    for (block, out) in blocks.iter().zip(out.as_chunks_mut::<BLOCK>().0) {
        let (scale, weights) = unpack(block);
        for (out, weight) in out.iter_mut().zip(weights) {
            *out = f32::from(weight) * scale;
        }
    }
}

/// Widens an IEEE binary16 float, given as its bits. Not every supported CPU can do it in hardware.
pub fn f16_to_f32(bits: u16) -> f32 {
    f32::from(F16(bits))
}

impl From<F16> for f32 {
    fn from(F16(bits): F16) -> Self {
        let sign = u32::from(bits >> 15) << 31;
        let exponent = u32::from(bits >> 10 & 31);
        let fraction = u32::from(bits & 1023);
        match exponent {
            // Zero, and numbers too small for an exponent of their own: units of 2^-24.
            0 => {
                let size = f32::from(bits & 1023) / 16_777_216.0;
                f32::from_bits(size.to_bits() | sign)
            }
            31 => f32::from_bits(sign | 0x7f80_0000 | fraction << 13),
            _ => f32::from_bits(sign | (exponent + 127 - 15) << 23 | fraction << 13),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary16_widens_exactly() {
        let cases = [
            (0x0000, 0.0),
            (0x8000, -0.0),
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x7bff, 65504.0),
            (0x3555, 0.333_251_95),
            (0x0400, 6.103_515_6e-5),
            (0x03ff, 6.097_555e-5),
            (0x0001, 5.960_464_5e-8),
            (0x7c00, f32::INFINITY),
        ];
        for (bits, value) in cases {
            assert_eq!(f16_to_f32(bits).to_bits(), f32::to_bits(value), "{bits:#x}");
        }
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn bits_go_to_the_right_weights() {
        let mut block = [0; BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3800u16.to_le_bytes()); // 0.5
        block[2..6].copy_from_slice(&(1u32 << 1 | 1 << 16 | 1 << 31).to_le_bytes());
        block[6] = 0x52;
        block[7] = 0x0f;
        block[21] = 0xf0;
        let mut out = [0.0; BLOCK];
        dequantize(&block, &mut out);
        let mut expected = [-8.0; BLOCK];
        expected[0] = -7.0; // 2 - 16
        expected[1] = 7.5; // 15 + 16 - 16
        expected[16] = 2.5; // 5 + 16 - 16
        expected[31] = 7.5;
        assert_eq!(out.map(f32::to_bits), expected.map(f32::to_bits));
    }
}
