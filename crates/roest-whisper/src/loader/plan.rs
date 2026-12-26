//! Everything the header requires, before reading any variable-sized section.

use std::collections::HashMap;

use crate::error::ModelError;
use crate::kernels::{PANEL, Projection};
use crate::model::{CONV_KERNEL, Dims};

// Large-v3 needs about 5.8 GiB expanded and another 800 MiB while packing
// all cross-attention keys and values. Keep the plan independent of the CPU
// and WeightFormat. A 32-bit target must also be able to address the buffers.
pub(super) const LIMIT: u64 = if usize::BITS >= 64 {
    8_u64 << 30
} else {
    (1_u64 << (usize::BITS - 1)) - 1
};

pub(super) struct Slot {
    pub shape: Vec<usize>,
    pub matrix: bool,
}

#[derive(Default)]
pub(super) struct Plan {
    pub slots: HashMap<String, Slot>,
    pub groups: Vec<Vec<String>>,
    resident: u64,
    largest: u64,
}

impl Plan {
    pub fn new(d: &Dims, limit: u64) -> Result<Self, ModelError> {
        let mut plan = Self::default();
        // 11 fixed tensors, 15 per transformer block and 9 more per
        // decoder block for cross-attention.
        let count = 11 + 15 * d.audio_layers + 24 * d.text_layers;
        plan.slots
            .try_reserve(count)
            .map_err(|_| ModelError::Allocation)?;
        plan.groups
            .try_reserve_exact(d.audio_layers + 2 * d.text_layers)
            .map_err(|_| ModelError::Allocation)?;
        let s = d.state;
        for (name, inputs) in [("encoder.conv1", d.mel_bins), ("encoder.conv2", s)] {
            plan.add(&format!("{name}.weight"), &[CONV_KERNEL, inputs, s], false);
            plan.add(&format!("{name}.bias"), &[1, s], false);
        }
        plan.add("encoder.positional_embedding", &[s, d.audio_context], false);
        plan.add("decoder.positional_embedding", &[s, d.text_context], false);
        plan.add("decoder.token_embedding.weight", &[s, d.vocab], true);
        plan.norm("encoder.ln_post", s);
        plan.norm("decoder.ln", s);
        for i in 0..d.audio_layers {
            plan.block(&format!("encoder.blocks.{i}"), d);
        }
        for i in 0..d.text_layers {
            let block = format!("decoder.blocks.{i}");
            plan.block(&block, d);
            plan.attention(&format!("{block}.cross_attn"), s, true);
        }

        debug_assert_eq!(count, plan.slots.len());
        // Each stack can coexist with its input during conversion or packing.
        // Self-attention stacks three matrices, cross-attention up to two per layer.
        let parts = (Projection::KV.len() * d.text_layers).max(Projection::QKV.len());
        let stack = parts as u64 * s as u64 * s as u64 * 4;
        let required = plan.resident + 2 * plan.largest.max(stack);
        if required > limit {
            return Err(ModelError::WeightBudget { required, limit });
        }
        Ok(plan)
    }

    fn block(&mut self, name: &str, d: &Dims) {
        self.attention(&format!("{name}.attn"), d.state, false);
        self.norm(&format!("{name}.mlp_ln"), d.state);
        self.linear(&format!("{name}.mlp.0"), d.state, d.hidden());
        self.linear(&format!("{name}.mlp.2"), d.hidden(), d.state);
    }

    fn norm(&mut self, name: &str, s: usize) {
        self.add(&format!("{name}.weight"), &[s], false);
        self.add(&format!("{name}.bias"), &[s], false);
    }

    fn linear(&mut self, name: &str, cols: usize, rows: usize) {
        self.add(&format!("{name}.weight"), &[cols, rows], true);
        self.add(&format!("{name}.bias"), &[rows], false);
    }

    fn attention(&mut self, name: &str, s: usize, cross: bool) {
        self.norm(&format!("{name}_ln"), s);
        self.linear(&format!("{name}.out"), s, s);
        for role in Projection::QKV {
            let part = role.name(name);
            if role.has_bias() {
                self.linear(&part, s, s);
            } else {
                self.add(&format!("{part}.weight"), &[s, s], true);
                self.resident += s as u64 * 4; // Zero bias supplied by the loader.
            }
        }
        // Keep the diagnostic order (key, value, then query) independent of packing order.
        let weight = |role: Projection| format!("{}.weight", role.name(name));
        let mut group = Vec::from(Projection::KV.map(weight));
        if !cross {
            group.push(weight(Projection::Query));
        }
        self.groups.push(group);
    }

    fn add(&mut self, name: &str, shape: &[usize], matrix: bool) {
        // Dims::validate bounds every product and even their sum well below
        // u64::MAX. Charge each matrix separately with full f32 panel padding,
        // which also covers scalar and quantized storage and joined panels.
        let (&rows, inner) = shape.split_last().expect("tensor has axes");
        let rows = if matrix || shape.len() == 3 {
            rows.next_multiple_of(PANEL)
        } else {
            rows
        };
        let bytes = inner.iter().fold(4 * rows as u64, |n, &d| n * d as u64);
        self.resident += bytes;
        self.largest = self.largest.max(bytes);
        let slot = Slot {
            shape: shape.to_vec(),
            matrix,
        };
        assert!(self.slots.insert(name.to_owned(), slot).is_none());
    }
}
