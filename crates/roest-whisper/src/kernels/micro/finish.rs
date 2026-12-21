use super::*;

use super::integers::quantize_body;
use super::math::{gelu_of, load_part, store_part};
entry! {
    /// Finish one whole hidden block in the form that the contraction reads.
    gelu_blocks => gelu_blocks_body(sums: &[f32], bias: Option<&[f32]>, out: &mut [InputBlock])
}
entry! {
    /// Adds the bias to `sums` and combines them with `out`.
    finish => finish_body(sums: &[f32], bias: Option<&[f32]>, epilogue: Epilogue, out: &mut [f32])
}
#[inline(always)]
fn gelu_blocks_body<S: Simd>(s: S, sums: &[f32], bias: Option<&[f32]>, out: &mut [InputBlock]) {
    let mut row = [0.0; BLOCK];
    finish_body(s, sums, bias, Epilogue::Gelu, &mut row);
    quantize_body(s, &row, out);
}

#[inline(always)]
fn finish_body<S: Simd>(
    s: S,
    sums: &[f32],
    bias: Option<&[f32]>,
    epilogue: Epilogue,
    out: &mut [f32],
) {
    assert!(sums.len() == out.len() && bias.is_none_or(|bias| bias.len() == out.len()));
    for at in (0..out.len()).step_by(LANES) {
        let end = out.len().min(at + LANES);
        let mut x = load_part(s, &sums[at..end], 0.0);
        if let Some(bias) = bias {
            x = s.add(x, load_part(s, &bias[at..end], 0.0));
        }
        let out = &mut out[at..end];
        let x = match epilogue {
            Epilogue::Store => x,
            Epilogue::Gelu => gelu_of(s, x),
            Epilogue::Add => s.add(load_part(s, out, 0.0), x),
        };
        store_part(s, x, out);
    }
}
