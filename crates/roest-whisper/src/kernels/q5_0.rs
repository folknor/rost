//! ggml's q5_0 format: blocks of 32 weights that share a scale, at five bits each.
//!
//! A block is an IEEE binary16 scale, 32 bits with the top bit of each weight, then 16 bytes with the
//! low four bits: weight `i` in the low half of byte `i`, weight `i + 16` in the high half. A weight
//! is its five bits minus 16, times the scale.

/// Weights per block.
pub const BLOCK: usize = 32;

/// Bytes per block.
pub const BLOCK_BYTES: usize = size_of::<F16>() + size_of::<u32>() + BLOCK / 2;

pub(super) const QUAD: usize = 4;
pub(super) const OFFSET: i8 = 16;
const LIMIT: u8 = i8::MAX.cast_unsigned();

// A pair dot uses unsigned weights before correction. Each of the two
// i16 sums starts with -OFFSET times half the inputs. Each pair replaces
// two coefficients of -OFFSET by weights of no greater magnitude.
const _: () = {
    assert!(BLOCK == 32 && BLOCK_BYTES == 22 && BLOCK / QUAD == 8);
    assert!(OFFSET == 16 && LIMIT == 127);
    let magnitude = OFFSET.cast_unsigned() as usize;
    let limit = LIMIT as usize;
    assert!(2 * (2 * magnitude - 1) * limit <= i16::MAX.cast_unsigned() as usize);
    let half = (BLOCK / 2) * magnitude * limit;
    assert!(half <= i16::MAX.cast_unsigned() as usize && 2 * half <= 1 << f32::MANTISSA_DIGITS);
};

/// Keep both divisions in this order in the scalar and vector quantizers.
#[inline(always)]
pub(super) fn activation_scales(largest: f32) -> Option<(f32, f32)> {
    let limit = f32::from(LIMIT);
    (largest >= super::Matrix::SMALLEST_ACTIVATION).then_some((largest / limit, limit / largest))
}

/// IEEE binary16 as stored in a q5_0 block, including in packed panels.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct F16(pub u16);

impl F16 {
    pub(super) fn is_finite(self) -> bool {
        self.0 & 0x7c00 != 0x7c00
    }
}

/// Both packing paths read the same complete little-endian file block.
/// Dequantization also accepts nonfinite scales. Matrix creation checks
/// them before the finite-only vector conversion can see them.
pub(super) struct FileBlock<'a> {
    pub scale: F16,
    pub high: u32,
    pub low: &'a [u8; BLOCK / 2],
}

impl<'a> FileBlock<'a> {
    pub fn new(bytes: &'a [u8; BLOCK_BYTES]) -> Self {
        let &[a, b, h0, h1, h2, h3, ref low @ ..] = bytes;
        Self {
            scale: F16(u16::from_le_bytes([a, b])),
            high: u32::from_le_bytes([h0, h1, h2, h3]),
            low,
        }
    }

    pub fn unpack(self) -> (f32, [i8; BLOCK]) {
        let bit = |i: usize| if self.high >> i & 1 == 1 { 0 } else { -OFFSET };
        let mut weights = [0; BLOCK];
        for (i, &byte) in self.low.iter().enumerate() {
            let j = i + BLOCK / 2;
            weights[i] = (byte & 15).cast_signed() + bit(i);
            weights[j] = (byte >> 4).cast_signed() + bit(j);
        }
        (f32::from(self.scale), weights)
    }
}

pub(crate) fn nonfinite_scale(blocks: &[[u8; BLOCK_BYTES]]) -> Option<usize> {
    blocks
        .iter()
        .position(|b| !FileBlock::new(b).scale.is_finite())
}

/// Expands whole blocks to floats.
pub fn dequantize(blocks: &[u8], out: &mut [f32]) {
    let (blocks, rest) = blocks.as_chunks::<BLOCK_BYTES>();
    assert!(rest.is_empty() && out.len() == blocks.len() * BLOCK);
    for (block, out) in blocks.iter().zip(out.as_chunks_mut::<BLOCK>().0) {
        let (scale, weights) = FileBlock::new(block).unpack();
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
    fn all_half_encodings_match_successive_exact_values() {
        // Walk the positive half table by addition. Spacing doubles at each
        // normal binade after the first. All these additions are exact in f32.
        let mut value = 0.0_f32;
        let mut step = 2.0_f32.powi(-24);
        for code in 0..=0x7fff_u16 {
            for sign in [0, 0x8000] {
                let bits = code | sign;
                let expected = match code {
                    0..=0x7bff => value.to_bits(),
                    0x7c00 => f32::INFINITY.to_bits(),
                    _ => f32::INFINITY.to_bits() | (u32::from(code - 0x7c00) << 13),
                } | (u32::from(sign) << 16);
                assert_eq!(f16_to_f32(bits).to_bits(), expected, "{bits:#x}");
                assert_eq!(F16(bits).is_finite(), code < 0x7c00);
            }
            if code >= 2048 && code.is_multiple_of(1024) {
                step *= 2.0;
            }
            value += step;
        }
    }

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
