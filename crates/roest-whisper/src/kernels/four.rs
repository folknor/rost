//! Two four-output planes share a scale load and one float accumulator per row.
use super::*;
use crate::bench::DecoderPanel;

#[derive(Debug)]
pub(in crate::kernels) enum Fours {
    Compact(Vec<Compact>),
    Bytes(Vec<Decoded>),
}

#[derive(Debug)]
#[repr(C, align(16))]
pub(in crate::kernels) struct Compact {
    pub scales: [F16; GROUP],
    pub planes: [[[u8; 16]; 5]; 2],
}

#[derive(Debug)]
#[repr(C, align(16))]
pub(in crate::kernels) struct Decoded {
    pub scales: [f32; GROUP],
    pub planes: [[[u8; 16]; 8]; 2],
}

const _: () = assert!(size_of::<Compact>() == 176 && size_of::<Decoded>() == 288);

impl Fours {
    pub(super) fn pack(
        layout: DecoderPanel,
        groups: &[Packed],
    ) -> Result<Option<Self>, MatrixError> {
        Ok(Some(match layout {
            DecoderPanel::Standard => return Ok(None),
            DecoderPanel::Four => {
                let mut dst = packing_space(groups.len())?;
                for g in groups {
                    let mut planes = [[[0; 16]; 5]; 2];
                    for (i, half) in planes.iter_mut().enumerate() {
                        for (to, from) in
                            half.iter_mut().zip(std::iter::once(&g.high).chain(&g.low))
                        {
                            to.copy_from_slice(&from[i * 16..][..16]);
                        }
                    }
                    dst.push(Compact {
                        scales: g.scales,
                        planes,
                    });
                }
                Self::Compact(dst)
            }
            DecoderPanel::Bytes => {
                let mut dst = packing_space(groups.len())?;
                for g in groups {
                    let mut planes = [[[0; 16]; 8]; 2];
                    for row in 0..GROUP {
                        for (i, w) in g.get(row).weights.into_iter().enumerate() {
                            planes[row / 4][i / 4][4 * (row % 4) + i % 4] =
                                (w + OFFSET).cast_unsigned();
                        }
                    }
                    dst.push(Decoded {
                        scales: g.scales.map(f32::from),
                        planes,
                    });
                }
                Self::Bytes(dst)
            }
        }))
    }

    pub(super) fn get(&self, block: usize, row: usize) -> Block {
        let at = |i: usize| 4 * (row % 4) + i % 4;
        match self {
            Self::Compact(groups) => {
                let g = &groups[block];
                let p = &g.planes[row / 4];
                Block {
                    scale: g.scales[row].into(),
                    weights: std::array::from_fn(|i| {
                        let q = i / 4;
                        let low = p[1 + q / 2][at(i)] >> (4 * (q % 2)) & 15;
                        (low | ((p[0][at(i)] >> q & 1) << 4)).cast_signed() - OFFSET
                    }),
                }
            }
            Self::Bytes(groups) => {
                let g = &groups[block];
                Block {
                    scale: g.scales[row],
                    weights: std::array::from_fn(|i| {
                        g.planes[row / 4][i / 4][at(i)].cast_signed() - OFFSET
                    }),
                }
            }
        }
    }
}
