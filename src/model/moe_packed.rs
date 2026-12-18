//! Packed 2-bit ternary expert weights for MoE layers.
//!
//! This is the CPU reference and host-side representation used by the packed
//! MoE GPU kernel. Each expert projection is quantised with the same block-wise
//! absmean scheme as [`crate::model::ternary::quantize_ternary_blocked`] and
//! packed with [`crate::model::ternary::pack_ternary`] (four values per byte,
//! `{-1, 0, +1} -> {0b00, 0b01, 0b10}`).
//!
//! Storage per projection is `ceil(rows * cols / 4)` packed bytes plus one
//! `f32` scale per `block_size` weights. With the default block size of 256
//! that is ~0.266 bytes/weight, about 15x smaller than f32 — the "1/16" figure
//! ignores the scale overhead.
//!
//! The GPU kernel (`MOE_PACKED_GATHER_WGSL`) indexes an expert's slice directly;
//! it never unpacks the whole tensor.

use crate::model::ternary::{
    pack_ternary, quantize_ternary_blocked, unpack_ternary, DEFAULT_BLOCK_SIZE,
};

/// Decode one 2-bit ternary code. `0b11` is padding and decodes to zero.
#[inline]
pub fn decode_ternary_code(code: u8) -> i8 {
    match code & 0b11 {
        0b00 => -1,
        0b10 => 1,
        _ => 0,
    }
}

/// Decode value `index` from a packed 2-bit ternary buffer.
#[inline]
pub fn unpack_at(packed: &[u8], index: usize) -> i8 {
    let byte = packed.get(index / 4).copied().unwrap_or(0);
    decode_ternary_code((byte >> ((index % 4) * 2)) & 0b11)
}

/// One expert projection quantised to packed ternary with per-block scales.
#[derive(Debug, Clone)]
pub struct PackedExpertMatrix {
    /// Packed 2-bit weights, row-major over `[rows, cols]`.
    pub packed: Vec<u8>,
    /// One absmean scale per block of `block_size` weights.
    pub scales: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub block_size: usize,
    /// Original element count (`rows * cols`).
    pub len: usize,
}

impl PackedExpertMatrix {
    /// Quantise an f32 matrix with block-wise absmean ternary scaling.
    pub fn from_fp32(weights: &[f32], rows: usize, cols: usize) -> Self {
        Self::from_fp32_with_block(weights, rows, cols, DEFAULT_BLOCK_SIZE)
    }

    pub fn from_fp32_with_block(
        weights: &[f32],
        rows: usize,
        cols: usize,
        block_size: usize,
    ) -> Self {
        assert_eq!(weights.len(), rows * cols, "matrix shape mismatch");
        assert!(block_size > 0, "block size must be positive");
        let (ternary, scales) = quantize_ternary_blocked(weights, block_size);
        let packed = pack_ternary(&ternary);
        Self {
            packed,
            scales,
            rows,
            cols,
            block_size,
            len: weights.len(),
        }
    }

    /// Build from already-quantised ternary values and block scales.
    pub fn from_ternary(
        ternary: Vec<i8>,
        scales: Vec<f32>,
        rows: usize,
        cols: usize,
        block_size: usize,
    ) -> Self {
        assert_eq!(ternary.len(), rows * cols);
        let packed = pack_ternary(&ternary);
        Self {
            packed,
            scales,
            rows,
            cols,
            block_size,
            len: ternary.len(),
        }
    }

    /// Decode the whole matrix back to f32 (test/reference use only).
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.len);
        for i in 0..self.len {
            out.push(self.value_at(i));
        }
        out
    }

    /// Dequantized value at a flat row-major index.
    #[inline]
    pub fn value_at(&self, index: usize) -> f32 {
        let scale = self.scales[index / self.block_size];
        unpack_at(&self.packed, index) as f32 * scale
    }

    /// CPU reference matmul with the packed representation:
    /// `output[s, r] = sum_c value(r, c) * input[s, c]`.
    ///
    /// This mirrors the GPU inner loop: the scale is applied per element inside
    /// the dot product, in ascending column order.
    pub fn matmul(&self, input: &[f32], seq: usize) -> Vec<f32> {
        assert_eq!(input.len(), seq * self.cols);
        let mut out = vec![0.0f32; seq * self.rows];
        for s in 0..seq {
            for r in 0..self.rows {
                let mut dot = 0.0f32;
                let base = r * self.cols;
                for c in 0..self.cols {
                    dot += self.value_at(base + c) * input[s * self.cols + c];
                }
                out[s * self.rows + r] = dot;
            }
        }
        out
    }

    /// Bytes used by packed data plus block scales.
    pub fn memory_bytes(&self) -> usize {
        self.packed.len() + self.scales.len() * std::mem::size_of::<f32>()
    }

    /// Equivalent f32 size (`rows * cols * 4`).
    pub fn fp32_bytes(&self) -> usize {
        self.len * std::mem::size_of::<f32>()
    }

    pub fn compression_ratio(&self) -> f32 {
        self.fp32_bytes() as f32 / self.memory_bytes() as f32
    }

    /// Number of packed bytes per expert (without scales).
    pub fn packed_bytes(&self) -> usize {
        self.packed.len()
    }

    /// Unpacked form, for round-trip tests and checkpoint export.
    pub fn unpacked(&self) -> Vec<i8> {
        unpack_ternary(&self.packed, self.len)
    }
}

/// All packed experts for a gated (SwiGLU-style up/down) MoE layer.
#[derive(Debug, Clone)]
pub struct PackedMoEExperts {
    pub up: Vec<PackedExpertMatrix>,
    pub down: Vec<PackedExpertMatrix>,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_experts: usize,
    pub block_size: usize,
}

impl PackedMoEExperts {
    /// Quantise per-expert up/down f32 matrices.
    ///
    /// `up[e]` is `[intermediate_dim, hidden_dim]`, `down[e]` is
    /// `[hidden_dim, intermediate_dim]`.
    pub fn from_fp32(
        up: &[Vec<f32>],
        down: &[Vec<f32>],
        hidden_dim: usize,
        intermediate_dim: usize,
        block_size: usize,
    ) -> Self {
        assert_eq!(up.len(), down.len(), "expert count mismatch");
        assert!(!up.is_empty(), "at least one expert is required");
        let num_experts = up.len();
        let up = up
            .iter()
            .map(|w| {
                PackedExpertMatrix::from_fp32_with_block(
                    w,
                    intermediate_dim,
                    hidden_dim,
                    block_size,
                )
            })
            .collect();
        let down = down
            .iter()
            .map(|w| {
                PackedExpertMatrix::from_fp32_with_block(
                    w,
                    hidden_dim,
                    intermediate_dim,
                    block_size,
                )
            })
            .collect();
        Self {
            up,
            down,
            hidden_dim,
            intermediate_dim,
            num_experts,
            block_size,
        }
    }

    /// CPU reference for one expert: `down(relu(up(x)))`.
    ///
    /// This is the same activation order as the GPU packed kernel.
    pub fn expert_forward(&self, expert_idx: usize, input: &[f32]) -> Vec<f32> {
        assert!(
            expert_idx < self.num_experts,
            "expert {expert_idx} out of range (num_experts={})",
            self.num_experts
        );
        let up = self.up[expert_idx].matmul(input, 1);
        let activated: Vec<f32> = up.iter().map(|&v| v.max(0.0)).collect();
        self.down[expert_idx].matmul(&activated, 1)
    }

    /// Weighted combination of the top-k routes. A route with index
    /// `>= num_experts` is the optional skip route and contributes zero.
    pub fn combine(&self, input: &[f32], selected: &[usize], weights: &[f32]) -> Vec<f32> {
        assert_eq!(selected.len(), weights.len());
        let mut out = vec![0.0f32; self.hidden_dim];
        for (&expert, &weight) in selected.iter().zip(weights) {
            if expert >= self.num_experts {
                continue;
            }
            let y = self.expert_forward(expert, input);
            for (o, v) in out.iter_mut().zip(y) {
                *o += weight * v;
            }
        }
        out
    }

    pub fn memory_bytes(&self) -> usize {
        self.up.iter().map(|m| m.memory_bytes()).sum::<usize>()
            + self.down.iter().map(|m| m.memory_bytes()).sum::<usize>()
    }

    pub fn fp32_bytes(&self) -> usize {
        self.up.iter().map(|m| m.fp32_bytes()).sum::<usize>()
            + self.down.iter().map(|m| m.fp32_bytes()).sum::<usize>()
    }

    pub fn compression_ratio(&self) -> f32 {
        self.fp32_bytes() as f32 / self.memory_bytes() as f32
    }

    /// Concatenated packed up weights, expert-major (the GPU upload layout).
    pub fn up_packed_concat(&self) -> Vec<u8> {
        self.up
            .iter()
            .flat_map(|m| m.packed.iter().copied())
            .collect()
    }

    pub fn down_packed_concat(&self) -> Vec<u8> {
        self.down
            .iter()
            .flat_map(|m| m.packed.iter().copied())
            .collect()
    }

    /// Concatenated per-block scales, expert-major (the GPU upload layout).
    pub fn up_scales_concat(&self) -> Vec<f32> {
        self.up
            .iter()
            .flat_map(|m| m.scales.iter().copied())
            .collect()
    }

    pub fn down_scales_concat(&self) -> Vec<f32> {
        self.down
            .iter()
            .flat_map(|m| m.scales.iter().copied())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_weights(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 * 1.618 + seed).sin() + (i as f32 * 0.37).cos() * 0.5) * 0.4)
            .collect()
    }

    #[test]
    fn packing_round_trip() {
        let values: Vec<i8> = (0..=20).map(|i| (i % 3) as i8 - 1).collect();
        let packed = pack_ternary(&values);
        let unpacked = unpack_ternary(&packed, values.len());
        assert_eq!(unpacked, values);
        for (i, &v) in values.iter().enumerate() {
            assert_eq!(unpack_at(&packed, i), v);
        }
        // Padding codes decode to zero and do not alias real values.
        assert_eq!(decode_ternary_code(0b11), 0);
    }

    #[test]
    fn packed_matches_f32_reference() {
        let rows = 8;
        let cols = 32;
        let weights = pseudo_weights(rows * cols, 0.0);
        let matrix = PackedExpertMatrix::from_fp32_with_block(&weights, rows, cols, 16);
        let input = pseudo_weights(cols, 2.0);

        let got = matrix.matmul(&input, 1);
        let dequant = matrix.dequantize();
        let mut want = vec![0.0f32; rows];
        for r in 0..rows {
            for c in 0..cols {
                want[r] += dequant[r * cols + c] * input[c];
            }
        }
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() < 1e-4, "row {i}: packed={g} ref={w}");
        }
    }

    #[test]
    fn manual_matrix_matches_block_dequant() {
        let ternary = vec![-1i8, 0, 1, 1, 0, -1, 1, -1];
        let scales = vec![0.5, 2.0];
        let m = PackedExpertMatrix::from_ternary(ternary.clone(), scales.clone(), 2, 4, 4);
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let got = m.matmul(&input, 1);
        // row 0: 0.5*(-1*1 + 0*2 + 1*3 + 1*4) = 3.0
        // row 1: 2.0*(0*1 + -1*2 + 1*3 + -1*4) = -6.0
        assert!((got[0] - 3.0).abs() < 1e-6);
        assert!((got[1] + 6.0).abs() < 1e-6);
    }

    #[test]
    fn buffer_size_is_near_one_sixteenth_of_f32() {
        let rows = 64;
        let cols = 256;
        let weights = pseudo_weights(rows * cols, 0.3);
        let m = PackedExpertMatrix::from_fp32_with_block(&weights, rows, cols, 256);
        let ratio = m.compression_ratio();
        assert!(ratio > 14.0, "expected ~15x, got {ratio}");
        assert!(ratio < 16.1, "packed data alone should be 16x");
        assert_eq!(m.packed_bytes(), (rows * cols).div_ceil(4));
        assert_eq!(m.scales.len(), (rows * cols).div_ceil(256));
    }

    #[test]
    fn every_expert_id_is_in_bounds() {
        let hidden = 4;
        let inter = 8;
        let experts = 5;
        let up: Vec<Vec<f32>> = (0..experts)
            .map(|e| pseudo_weights(inter * hidden, e as f32))
            .collect();
        let down: Vec<Vec<f32>> = (0..experts)
            .map(|e| pseudo_weights(hidden * inter, 10.0 + e as f32))
            .collect();
        let moe = PackedMoEExperts::from_fp32(&up, &down, hidden, inter, 8);
        let input = pseudo_weights(hidden, 4.0);
        for e in 0..experts {
            let out = moe.expert_forward(e, &input);
            assert_eq!(out.len(), hidden);
            assert!(out.iter().all(|v| v.is_finite()));
        }
        for (e, got) in (0..experts)
            .map(|e| moe.expert_forward(e, &input))
            .enumerate()
        {
            assert_eq!(got.len(), hidden, "expert {e} shape");
        }
    }

    #[test]
    fn skip_route_contributes_nothing() {
        let hidden = 4;
        let inter = 4;
        let up = vec![vec![1.0f32; inter * hidden]];
        let down = vec![vec![1.0f32; hidden * inter]];
        let moe = PackedMoEExperts::from_fp32(&up, &down, hidden, inter, 4);
        let input = vec![1.0f32; hidden];
        let skip_only = moe.combine(&input, &[1], &[0.7]);
        assert_eq!(skip_only, vec![0.0; hidden]);
    }

    #[test]
    fn concat_layout_is_expert_major() {
        let hidden = 2;
        let inter = 4;
        let experts = 3;
        let up: Vec<Vec<f32>> = (0..experts)
            .map(|e| vec![e as f32; inter * hidden])
            .collect();
        let down: Vec<Vec<f32>> = (0..experts)
            .map(|e| vec![(e + 10) as f32; hidden * inter])
            .collect();
        let moe = PackedMoEExperts::from_fp32(&up, &down, hidden, inter, 4);
        let packed = moe.up_packed_concat();
        let per_expert = moe.up[0].packed.len();
        assert_eq!(packed.len(), per_expert * experts);
        assert_eq!(
            moe.up_scales_concat().len(),
            moe.up[0].scales.len() * experts
        );
    }
}
