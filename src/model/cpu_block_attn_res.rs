//! CPU implementation of the Block AttnRes transformer.
//!
//! # Causal inter-block attention
//!
//! Inter-block attention is a causal mechanism. For the token at position `t`:
//!
//! 1. The query is that token's own hidden state `h[t]`.
//! 2. The keys are the RMS-normed (with `block_config.attn_res_norm`) causal
//!    summaries of every entry that exists at or before `t`: entry 0 is the
//!    initial embedding, entry `b + 1` is block `b`'s layer outputs.
//! 3. Entry 0's summary at `t` is `(1 / (t + 1)) * sum_{s <= t} embed[s]`.
//!    Entry `b + 1`'s summary at `t` is
//!    `(1 / ((t + 1) * layers_per_block)) * sum_{s <= t} sum_{l in block b} x_l[s]`,
//!    where `x_l[s]` is layer `l`'s post-`layer_scalar` output at position `s`.
//!    The divisor includes `layers_per_block` because the numerator sums over
//!    both positions and the block's layers.
//! 4. `score_e = (h[t] . key_e) / sqrt(hidden_dim)`, a softmax over the entries
//!    gives the weights, and the output is `sum_e w_e * key_e`, added to `h[t]`.
//!
//! The summary of the block that just completed at a boundary layer is used by
//! every position at that layer, but each position uses its own prefix mean, so
//! position `t` sees only positions `0..=t`. Positions `t' < t` never see token
//! `t`. `forward` (full sequence), `forward_prefill` + `forward_decode`
//! (cached) and the f32 trainer implement the same rule.

use crate::model::cpu_linear::{CpuLinear, CpuRmsNorm};
use crate::model::cpu_moe::CpuMoELayer;
use crate::model::model_mapper::{apply_rope, apply_rope_gqa, gelu_tanh, matmul, rms_norm};
use crate::model::model_mapper::{FfnActivation, FfnWeights, MappedModel};

/// Stored activations from a forward pass, used for proper backward.
///
/// Rather than storing ALL intermediate tensors (which would be ~4GB for 35 layers),
/// we store only what's needed for gradient computation:
/// - pre-attention normed input (for LoRA grad on Q/K/V/O)
/// - pre-FFN normed input (for expert LoRA grad)
/// - attention output (for LoRA grad on O)
/// - per-expert intermediate activations (gate, up, combined — for expert backward)
///
/// Memory: ~2 × seq × hidden_dim per layer (pre-attn + pre-ffn norms) ≈ 2×32×1536×35×4 ≈ 14MB
/// Plus expert intermediates: 2 × seq × inter_dim per expert per layer.
#[derive(Clone, Debug, Default)]
pub struct LayerActivations {
    /// Pre-attention RMSNorm output: [seq, hidden_dim]
    pub pre_attn_normed: Vec<f32>,
    /// Post-attention output (before O projection + LoRA): [seq, q_dim]
    pub post_attn_raw: Vec<f32>,
    /// Pre-FFN RMSNorm output: [seq, hidden_dim]
    pub pre_ffn_normed: Vec<f32>,
    /// Raw FFN/MoE output before `post_ffn_norm`: [seq, hidden_dim]
    pub ffn_out_raw: Vec<f32>,
    /// Per-expert activations: gate, up, combined for each selected expert.
    /// Stored as: [seq][top_k] → ExpertActivation
    pub expert_activations: Vec<Vec<ExpertActivation>>,
}

/// Intermediate activations for a single expert evaluation.
#[derive(Clone, Debug)]
pub struct ExpertActivation {
    pub expert_idx: usize,
    /// Gate projection output before activation: [intermediate_dim]
    pub gate_pre: Vec<f32>,
    /// Gate projection output (after activation): [intermediate_dim]
    pub gated: Vec<f32>,
    /// Up projection output: [intermediate_dim]
    pub upped: Vec<f32>,
    /// Element-wise combined (gated * upped): [intermediate_dim]
    pub combined: Vec<f32>,
    /// Input token: [hidden_dim]
    pub input: Vec<f32>,
}

/// Full forward output including routing data, activations for backward, and logits.
#[derive(Clone, Debug)]
pub struct ForwardOutput {
    pub logits: Vec<f32>,
    pub routing_data: Vec<crate::model::cpu_moe::MoERoutingData>,
    pub activations: Vec<LayerActivations>,
    /// Post-final-norm hidden states (input to lm_head): [seq, hidden_dim]
    pub final_hidden: Vec<f32>,
    /// Adaptive-depth halting statistics when the visit loop ran with
    /// halting enabled; `None` for the fixed-depth paths, so existing
    /// callers are unchanged.
    pub halting: Option<crate::model::halting::HaltingOutput>,
}

/// CPU-only BlockAttnResLayer with full Gemma 4 architectural support.
///
/// This is the student model layer for distillation. It mirrors the GPU
/// BlockAttnResLayer but uses Vec<f32> weights and CPU computation.
/// All 10 Gemma 4 features are supported:
/// 1. Post-attention RMSNorm
/// 2. Post-FFN RMSNorm
/// 3. Per-head Q/K RMSNorm
/// 4. V norm
/// 5. Layer scalar (out_scale)
/// 6. PLE (Per-Layer Embeddings) gate + projection
/// 7. KV sharing (accept externally-computed K/V)
/// 8. Per-layer RoPE parameters
/// 9. Per-layer dimensions (head_dim, intermediate_dim)
/// 10. GELU activation (configurable SwiGLU vs GELU)
pub struct CpuBlockAttnResLayer {
    pub layer_number: usize,
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_dim: usize,

    // Attention
    pub attn_norm: CpuRmsNorm, // Pre-attention RMSNorm
    pub q_proj: CpuLinear,
    pub k_proj: CpuLinear,
    pub v_proj: CpuLinear,
    pub out_proj: CpuLinear,
    pub q_norm: CpuRmsNorm, // Per-head Q RMSNorm [num_heads * head_dim]
    pub k_norm: CpuRmsNorm, // Per-head K RMSNorm [num_kv_heads * head_dim]
    pub v_norm: CpuRmsNorm, // Per-head V RMSNorm [num_kv_heads * head_dim]
    pub post_attn_norm: CpuRmsNorm, // Post-attention RMSNorm (feature 1)

    // FFN
    pub pre_ffn_norm: CpuRmsNorm,    // Pre-FFN RMSNorm
    pub ffn_gate: Option<CpuLinear>, // Dense FFN gate projection
    pub ffn_up: Option<CpuLinear>,   // Dense FFN up projection
    pub ffn_down: Option<CpuLinear>, // Dense FFN down projection
    pub moe: Option<CpuMoELayer>,    // MoE FFN (alternative to dense)
    pub post_ffn_norm: CpuRmsNorm,   // Post-FFN RMSNorm (feature 2)

    // Layer scalar (feature 5)
    pub layer_scalar: f32,

    // PLE (feature 6) — per-layer gate and projection
    pub ple_input_gate: Option<CpuLinear>, // [hidden_dim → ple_dim]
    pub ple_projection: Option<CpuLinear>, // [ple_dim → hidden_dim]
    pub ple_post_norm: Option<CpuRmsNorm>, // [hidden_dim]

    // RoPE parameters (feature 8)
    pub rope_theta: f64,
    pub partial_rotary_factor: f32,

    // Activation type (feature 10)
    pub use_gelu: bool,

    // KV sharing (feature 7) — if true, this layer uses externally-provided K/V
    pub kv_shared: bool,
}

impl CpuBlockAttnResLayer {
    /// Create a new layer with all-zero weights.
    pub fn new(
        hidden_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        intermediate_dim: usize,
    ) -> Self {
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        Self {
            layer_number: 0,
            hidden_dim,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_dim,

            // Attention
            attn_norm: CpuRmsNorm::new(hidden_dim, 1e-6),
            q_proj: CpuLinear::new(hidden_dim, q_dim, false),
            k_proj: CpuLinear::new(hidden_dim, kv_dim, false),
            v_proj: CpuLinear::new(hidden_dim, kv_dim, false),
            out_proj: CpuLinear::new(q_dim, hidden_dim, false),
            q_norm: CpuRmsNorm::new(head_dim, 1e-6), // Per-head Q RMSNorm [head_dim]
            k_norm: CpuRmsNorm::new(head_dim, 1e-6), // Per-head K RMSNorm [head_dim]
            v_norm: CpuRmsNorm::new(head_dim, 1e-6), // Per-head V RMSNorm [head_dim]
            post_attn_norm: CpuRmsNorm::new(hidden_dim, 1e-6),

            // FFN
            pre_ffn_norm: CpuRmsNorm::new(hidden_dim, 1e-6),
            ffn_gate: Some(CpuLinear::new(hidden_dim, intermediate_dim, false)),
            ffn_up: Some(CpuLinear::new(hidden_dim, intermediate_dim, false)),
            ffn_down: Some(CpuLinear::new(intermediate_dim, hidden_dim, false)),
            moe: None,
            post_ffn_norm: CpuRmsNorm::new(hidden_dim, 1e-6),

            layer_scalar: 1.0,
            ple_input_gate: None,
            ple_projection: None,
            ple_post_norm: None,

            rope_theta: 10000.0,
            partial_rotary_factor: 1.0,
            use_gelu: true, // Gemma 4 default
            kv_shared: false,
        }
    }

    /// Full layer forward: attention + FFN + PLE + layer_scalar.
    ///
    /// `hidden`: [seq, hidden_dim] input hidden states (modified in-place)
    /// `ple_input`: optional pre-computed PLE input for this layer [seq, ple_dim]
    /// `shared_kv`: optional externally-provided K/V for KV-shared layers
    ///   - shared_k: [seq, kv_dim]  shared K states
    ///   - shared_v: [seq, kv_dim]  shared V states
    ///   Returns: (k_states, v_states) for KV sharing with later layers
    pub fn forward(
        &self,
        hidden: &mut Vec<f32>,
        _ple_input: Option<&[f32]>,
        shared_kv: Option<(&[f32], &[f32])>,
    ) -> (Vec<f32>, Vec<f32>) {
        let hd = self.hidden_dim;
        let nh = self.num_heads;
        let nkv = self.num_kv_heads;
        let head_d = self.head_dim;
        let seq = hidden.len() / hd;
        let q_dim = nh * head_d;
        let kv_dim = nkv * head_d;

        // === Attention Block ===
        let residual = hidden.clone();

        // Pre-attention RMSNorm
        let normed = self.attn_norm.forward(hidden);

        // Q projection + per-head norm + RoPE
        let mut q = self.q_proj.forward_batch(&normed, seq);
        q = crate::model::model_mapper::per_head_rms_norm(
            &q,
            self.q_norm.weight(),
            seq,
            nh,
            head_d,
        );
        apply_rope(
            &mut q,
            seq,
            nh,
            head_d,
            0,
            self.rope_theta,
            self.partial_rotary_factor,
        );

        // K/V: either shared or computed
        let (k, v, should_share) = match shared_kv {
            Some((shared_k, shared_v)) => {
                // KV-shared layer — use externally provided K/V
                (shared_k.to_vec(), shared_v.to_vec(), false)
            }
            None => {
                // Normal layer — compute own K/V
                let mut k = self.k_proj.forward_batch(&normed, seq);
                let v_raw = self.v_proj.forward_batch(&normed, seq);

                // Per-head K/V norms
                k = crate::model::model_mapper::per_head_rms_norm(
                    &k,
                    self.k_norm.weight(),
                    seq,
                    nkv,
                    head_d,
                );
                let v = crate::model::model_mapper::per_head_rms_norm_no_scale(
                    &v_raw, seq, nkv, head_d,
                );

                // RoPE on K
                apply_rope_gqa(
                    &mut k,
                    seq,
                    nkv,
                    head_d,
                    0,
                    self.rope_theta,
                    self.partial_rotary_factor,
                );

                (k, v, true)
            }
        };

        // GQA attention with scale=1.0 (after per-head norm)
        let attn_out = self.cpu_attention(&q, &k, &v, seq, seq, nh, nkv, head_d, q_dim, kv_dim);

        // Post-attention norm (feature 1)
        let attn_out = self.post_attn_norm.forward(&attn_out);

        // Residual
        for i in 0..hidden.len() {
            hidden[i] = residual[i] + attn_out[i];
        }

        // Return K/V for sharing (empty if we used shared K/V)
        if should_share {
            (k, v)
        } else {
            (vec![], vec![])
        }
    }

    /// Complete the FFN + PLE + layer_scalar after attention.
    /// Call after forward() to apply the second half of the transformer layer.
    pub fn forward_ffn(&self, hidden: &mut Vec<f32>, ple_input: Option<&[f32]>) {
        self.forward_ffn_with_routing(hidden, ple_input, None, 0, None);
    }

    /// Parallel FFN forward using rayon — use for decode path.
    pub fn forward_ffn_parallel(&self, hidden: &mut Vec<f32>, ple_input: Option<&[f32]>) {
        let hd = self.hidden_dim;
        let seq = hidden.len() / hd;

        let residual2 = hidden.clone();
        let normed2 = self.pre_ffn_norm.forward(hidden);

        let ffn_out = if let Some(ref moe) = self.moe {
            moe.forward_packed_parallel(&normed2, seq)
        } else {
            self.cpu_ffn(&normed2, seq)
        };

        let ffn_out = self.post_ffn_norm.forward(&ffn_out);
        for i in 0..hidden.len() {
            hidden[i] = residual2[i] + ffn_out[i];
        }

        // PLE injection
        if let Some(ple_slice) = ple_input {
            if let (Some(ref gate), Some(ref proj), Some(ref norm)) = (
                &self.ple_input_gate,
                &self.ple_projection,
                &self.ple_post_norm,
            ) {
                let ple_dim = ple_slice.len() / seq;
                let gate_out = gate.forward_packed_parallel(hidden, seq);
                let gate_gelu: Vec<f32> = gate_out
                    .iter()
                    .map(|&x| crate::model::model_mapper::gelu_tanh(x))
                    .collect();
                let mut gated = vec![0.0f32; seq * ple_dim];
                for i in 0..seq * ple_dim {
                    gated[i] = gate_gelu[i] * ple_slice[i];
                }
                let proj_out = proj.forward_packed_parallel(&gated, seq);
                let ple_final = norm.forward(&proj_out);
                for i in 0..hidden.len() {
                    hidden[i] += ple_final[i];
                }
            }
        }

        if self.layer_scalar != 1.0 {
            for h in hidden.iter_mut() {
                *h *= self.layer_scalar;
            }
        }
    }

    /// FFN forward with optional MoE routing data collection.
    /// `routing_collector`: if Some, appends MoERoutingData for this layer's MoE.
    /// `layer_idx`: layer number for routing metadata.
    pub fn forward_ffn_with_routing(
        &self,
        hidden: &mut Vec<f32>,
        ple_input: Option<&[f32]>,
        routing_collector: Option<&mut Vec<crate::model::cpu_moe::MoERoutingData>>,
        layer_idx: usize,
        lora_manager: Option<&crate::training::lora::LoraManager>,
    ) {
        let hd = self.hidden_dim;
        let seq = hidden.len() / hd;

        // === FFN Block ===
        let residual2 = hidden.clone();

        // Pre-FFN RMSNorm
        let normed2 = self.pre_ffn_norm.forward(hidden);

        // FFN (feature 10: GELU vs SwiGLU)
        let ffn_out = if let Some(ref moe) = self.moe {
            if routing_collector.is_some() || lora_manager.is_some() {
                moe.forward_with_routing(&normed2, seq, routing_collector, layer_idx, lora_manager)
                    .0
            } else {
                // Prefill batches each expert's tokens onto the parallel
                // kernel; seq == 1 stays on the serial path.
                moe.forward_prefill(&normed2, seq)
            }
        } else {
            self.cpu_ffn(&normed2, seq)
        };

        // Post-FFN norm (feature 2)
        let ffn_out = self.post_ffn_norm.forward(&ffn_out);

        // Residual
        for i in 0..hidden.len() {
            hidden[i] = residual2[i] + ffn_out[i];
        }

        // PLE injection (feature 6)
        if let Some(ple_slice) = ple_input {
            if let (Some(ref gate), Some(ref proj), Some(ref norm)) = (
                &self.ple_input_gate,
                &self.ple_projection,
                &self.ple_post_norm,
            ) {
                let ple_dim = ple_slice.len() / seq;
                // Gate: hidden → ple_dim with GELU
                let gate_out = gate.forward_batch(hidden, seq);
                let gate_gelu: Vec<f32> = gate_out.iter().map(|&x| gelu_tanh(x)).collect();

                // Gated input: gate * ple_slice (element-wise)
                let mut gated = vec![0.0f32; seq * ple_dim];
                for i in 0..seq * ple_dim {
                    gated[i] = gate_gelu[i] * ple_slice[i];
                }

                // Project back: [seq, ple_dim] → [seq, hd]
                let proj_out = proj.forward_batch(&gated, seq);

                // Post norm and add residual
                let ple_final = norm.forward(&proj_out);
                for i in 0..hidden.len() {
                    hidden[i] += ple_final[i];
                }
            }
        }

        // Layer scalar (feature 5)
        if self.layer_scalar != 1.0 {
            for h in hidden.iter_mut() {
                *h *= self.layer_scalar;
            }
        }
    }

    /// Full forward: attention + FFN + PLE + layer_scalar in one call.
    pub fn forward_full(
        &self,
        hidden: &mut Vec<f32>,
        ple_input: Option<&[f32]>,
        shared_kv: Option<(&[f32], &[f32])>,
    ) -> (Vec<f32>, Vec<f32>) {
        // Delegate to the LoRA-aware version with no LoRA manager
        self.forward_full_with_lora(hidden, ple_input, shared_kv, None, 0)
    }

    /// Full forward with optional LoRA adapters.
    /// LoRA is applied to q_proj and v_proj projections via the LoraManager.
    /// When LoRA is active, the adapter contributions are computed alongside
    /// the base projections and added as deltas.
    pub fn forward_full_with_lora(
        &self,
        hidden: &mut Vec<f32>,
        ple_input: Option<&[f32]>,
        shared_kv: Option<(&[f32], &[f32])>,
        lora: Option<&crate::training::lora::LoraManager>,
        layer_idx: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        // If no LoRA, use the standard path
        if lora.is_none() {
            let kv = self.forward(hidden, ple_input, shared_kv);
            self.forward_ffn(hidden, ple_input);
            return kv;
        }
        let lora_m = lora.unwrap();
        let hd = self.hidden_dim;
        let nh = self.num_heads;
        let nkv = self.num_kv_heads;
        let head_d = self.head_dim;
        let seq = hidden.len() / hd;

        // === Attention Block with LoRA ===
        let residual = hidden.clone();
        let normed = self.attn_norm.forward(hidden);

        // Q projection + LoRA
        let mut q = self.q_proj.forward(&normed, seq);
        if let Some(lora_out) = lora_m.forward(layer_idx, "q_proj", &normed, seq) {
            for (i, v) in lora_out.iter().enumerate() {
                q[i] += v;
            }
        }
        q = crate::model::model_mapper::per_head_rms_norm(
            &q,
            self.q_norm.weight(),
            seq,
            nh,
            head_d,
        );
        apply_rope(
            &mut q,
            seq,
            nh,
            head_d,
            0,
            self.rope_theta,
            self.partial_rotary_factor,
        );

        // K/V: either shared or computed (with LoRA on K and V)
        let (k, v, should_share) = match shared_kv {
            Some((sk, sv)) => (sk.to_vec(), sv.to_vec(), false),
            None => {
                let mut k = self.k_proj.forward(&normed, seq);
                if let Some(lora_out) = lora_m.forward(layer_idx, "k_proj", &normed, seq) {
                    for (i, l) in lora_out.iter().enumerate() {
                        k[i] += l;
                    }
                }
                let mut v_raw = self.v_proj.forward(&normed, seq);
                if let Some(lora_out) = lora_m.forward(layer_idx, "v_proj", &normed, seq) {
                    for (i, l) in lora_out.iter().enumerate() {
                        v_raw[i] += l;
                    }
                }
                k = crate::model::model_mapper::per_head_rms_norm(
                    &k,
                    self.k_norm.weight(),
                    seq,
                    nkv,
                    head_d,
                );
                let v = crate::model::model_mapper::per_head_rms_norm_no_scale(
                    &v_raw, seq, nkv, head_d,
                );
                apply_rope_gqa(
                    &mut k,
                    seq,
                    nkv,
                    head_d,
                    0,
                    self.rope_theta,
                    self.partial_rotary_factor,
                );
                (k, v, true)
            }
        };

        let q_dim = nh * head_d;
        let kv_dim = nkv * head_d;
        // Raw attention output (before out_proj) — LoRA needs the same input as the base weight
        let attn_raw = self.cpu_attention_raw(&q, &k, &v, seq, nh, nkv, head_d, q_dim, kv_dim);
        // Apply out_proj + LoRA on O projection
        let mut attn_out = self.out_proj.forward(&attn_raw, seq);
        if let Some(lora_out) = lora_m.forward(layer_idx, "o_proj", &attn_raw, seq) {
            for (i, l) in lora_out.iter().enumerate() {
                attn_out[i] += l;
            }
        }
        let attn_out = self.post_attn_norm.forward(&attn_out);
        for i in 0..hidden.len() {
            hidden[i] = residual[i] + attn_out[i];
        }

        // === FFN Block (standard, no LoRA on FFN yet) ===
        self.forward_ffn(hidden, ple_input);

        // Return K/V for sharing
        if should_share {
            (k, v)
        } else {
            (vec![], vec![])
        }
    }

    /// CPU causal self-attention with GQA.
    /// scale = 1.0 (after per-head RMSNorm, no 1/sqrt(d) needed).
    /// Raw attention computation (before output projection).
    /// Returns [seq × q_dim] — the concatenation of all head outputs.
    /// Use `out_proj.forward(result, seq)` to get the final attention output.
    pub fn cpu_attention_raw(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        q_dim: usize,
        kv_dim: usize,
    ) -> Vec<f32> {
        self.cpu_attention_cached(
            q,
            k,
            v,
            seq,
            seq,
            num_heads,
            num_kv_heads,
            head_dim,
            q_dim,
            kv_dim,
        )
    }

    /// CPU causal attention for `q_len` queries over `kv_len` cached keys.
    ///
    /// Query `t` is the absolute position `kv_len - q_len + t` and may attend
    /// to keys `0..=that position`. Prefill passes `q_len == kv_len`; decode
    /// passes `q_len == 1` with `kv_len` equal to the cache length.
    #[allow(clippy::too_many_arguments)]
    pub fn cpu_attention_cached(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        q_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        q_dim: usize,
        kv_dim: usize,
    ) -> Vec<f32> {
        let heads_per_kv = num_heads / num_kv_heads;
        let scale = 1.0f32; // Per-head RMSNorm replaces 1/sqrt(d)
        let mut attn_out = vec![0.0f32; q_len * q_dim];
        assert!(kv_len >= q_len, "kv_len {} < q_len {}", kv_len, q_len);

        if q_len > 1 {
            // Prefill: one query row per task. Each row writes a contiguous
            // slice of `attn_out`, and the per-row arithmetic is identical to
            // the serial loop below, so this is bit-identical. The score
            // buffer is allocated once per worker thread instead of once per
            // (head, query) — the serial loop allocated `q_len * num_heads`
            // short-lived vectors per layer.
            use rayon::prelude::*;
            attn_out.par_chunks_mut(q_dim).enumerate().for_each_init(
                || vec![0.0f32; kv_len],
                |scores, (t, out_row)| {
                    let q_pos = kv_len - q_len + t;
                    for h in 0..num_heads {
                        let kv_h = h / heads_per_kv;
                        let scores = &mut scores[..=q_pos];
                        let mut max_score = f32::NEG_INFINITY;
                        for (s, score) in scores.iter_mut().enumerate() {
                            let mut dot = 0.0f32;
                            for d in 0..head_dim {
                                dot += q[t * q_dim + h * head_dim + d]
                                    * k[s * kv_dim + kv_h * head_dim + d];
                            }
                            *score = dot * scale;
                            if *score > max_score {
                                max_score = *score;
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        for score in scores.iter_mut() {
                            *score = (*score - max_score).exp();
                            sum_exp += *score;
                        }
                        for score in scores.iter_mut() {
                            *score /= sum_exp;
                        }
                        for d in 0..head_dim {
                            let mut sum = 0.0f32;
                            for (s, &score) in scores.iter().enumerate() {
                                sum += score * v[s * kv_dim + kv_h * head_dim + d];
                            }
                            out_row[h * head_dim + d] = sum;
                        }
                    }
                },
            );
            return attn_out;
        }

        for h in 0..num_heads {
            let kv_h = h / heads_per_kv;
            for t in 0..q_len {
                let q_pos = kv_len - q_len + t;
                let mut max_score = f32::NEG_INFINITY;
                let mut scores = vec![0.0f32; q_pos + 1];
                for s in 0..=q_pos {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot +=
                            q[t * q_dim + h * head_dim + d] * k[s * kv_dim + kv_h * head_dim + d];
                    }
                    scores[s] = dot * scale;
                    if scores[s] > max_score {
                        max_score = scores[s];
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in 0..=q_pos {
                    scores[s] = (scores[s] - max_score).exp();
                    sum_exp += scores[s];
                }
                for s in 0..=q_pos {
                    scores[s] /= sum_exp;
                }
                for d in 0..head_dim {
                    let mut sum = 0.0f32;
                    for s in 0..=q_pos {
                        sum += scores[s] * v[s * kv_dim + kv_h * head_dim + d];
                    }
                    attn_out[t * q_dim + h * head_dim + d] = sum;
                }
            }
        }

        attn_out
    }

    /// Full attention computation including output projection.
    /// `q_len` queries attend causally over `kv_len` cached keys.
    /// Returns `[q_len × hidden_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn cpu_attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        q_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        q_dim: usize,
        kv_dim: usize,
    ) -> Vec<f32> {
        let attn_out = self.cpu_attention_cached(
            q,
            k,
            v,
            q_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            q_dim,
            kv_dim,
        );
        self.out_proj.forward_batch(&attn_out, q_len)
    }

    /// CPU attention with packed parallel O projection (for decode path).
    /// `q_len` queries attend causally over `kv_len` cached keys.
    #[allow(clippy::too_many_arguments)]
    pub fn cpu_attention_packed_parallel(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        q_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        q_dim: usize,
        kv_dim: usize,
    ) -> Vec<f32> {
        let attn_out = self.cpu_attention_cached(
            q,
            k,
            v,
            q_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            q_dim,
            kv_dim,
        );
        self.out_proj.forward_packed_parallel(&attn_out, q_len)
    }

    /// CPU dense FFN with configurable activation (feature 10).
    pub fn cpu_ffn(&self, input: &[f32], seq: usize) -> Vec<f32> {
        let hd = self.hidden_dim;
        let id = self.intermediate_dim;

        if let (Some(gate), Some(up), Some(down)) = (&self.ffn_gate, &self.ffn_up, &self.ffn_down) {
            let gated = gate.forward_batch(input, seq);
            let gated: Vec<f32> = if self.use_gelu {
                gated.iter().map(|&x| gelu_tanh(x)).collect()
            } else {
                // SwiGLU: silu(x) = x / (1 + exp(-x))
                gated.iter().map(|&x| x / (1.0 + (-x).exp())).collect()
            };
            let upped = up.forward_batch(input, seq);
            let mut combined = vec![0.0; seq * id];
            for i in 0..combined.len() {
                combined[i] = gated[i] * upped[i];
            }
            down.forward_batch(&combined, seq)
        } else {
            vec![0.0; seq * hd]
        }
    }
}

// ---------------------------------------------------------------------------
// CpuBlockAttnResModel — full model with PLE pre-computation and KV sharing
// ---------------------------------------------------------------------------

/// Per-stage wall time of one prefill, filled by
/// [`CpuBlockAttnResModel::forward_prefill_profiled`].
///
/// The stages partition the prefill: embedding lookup, PLE precomputation,
/// per-layer attention (norm, Q/K/V, scores, softmax, value, O projection),
/// per-layer FFN/MoE, inter-block attention, KV-cache appends, and the final
/// norm + LM head.
#[derive(Clone, Copy, Debug, Default)]
pub struct PrefillProfile {
    pub embedding: std::time::Duration,
    pub ple: std::time::Duration,
    pub attention: std::time::Duration,
    pub ffn: std::time::Duration,
    pub inter_block: std::time::Duration,
    pub kv_cache: std::time::Duration,
    pub lm_head: std::time::Duration,
}

/// How loop visits use the KV cache.
///
/// This is an architecture property, not a decode-time switch: sharing KV is
/// learned behaviour, so a model trained per-visit must not be decoded shared.
/// See `docs/looped-inference-memory.md` §5.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvSharing {
    /// One KV slot per `(visit, layer)`: every visit writes and reads its own
    /// K/V. This is the original behaviour and the default.
    #[default]
    PerVisit,
    /// The first visit writes one slot per layer; later visits read that slot.
    /// With `local_window > 0` a later visit also keeps a short ring of its own
    /// most recent positions per layer.
    FirstVisitShared,
}

/// One loop group: a contiguous layer range that loops together.
///
/// Groups are how a checkpoint says *which* layers loop and *how*: the ends of
/// the stack can run once while the middle loops (R5 in
/// `docs/looped-model-recipes.md`; design in `docs/loop-scope-config.md`).
/// An empty group list desugars to the whole-stack `visits` field, so a
/// checkpoint without groups is bit-identical to the old behaviour.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LoopGroup {
    /// First layer of the range, inclusive.
    pub start: usize,
    /// One past the last layer of the range, exclusive.
    pub end: usize,
    /// How many times this range is applied. The weights are shared, never
    /// copied.
    pub visits: usize,
    /// Learned per-visit step embedding. Parsed and persisted, but not yet
    /// implemented: a group that sets it is refused at load by name.
    #[serde(default)]
    pub step_embedding: bool,
    /// This group's convergence is what the halting head reads. At most one
    /// group per checkpoint may set it.
    #[serde(default)]
    pub exit: bool,
}

impl LoopGroup {
    /// Validate one group against a layer count. Returns a named error for
    /// every defect: empty range, out-of-bounds range, `visits == 0`, or an
    /// unimplemented `step_embedding`.
    pub fn validate(&self, num_layers: usize) -> crate::error::Result<()> {
        if self.start >= self.end {
            return Err(crate::error::FerrisResError::Unsupported(format!(
                "loop group {}..{} is empty (start must be < end)",
                self.start, self.end
            )));
        }
        if self.end > num_layers {
            return Err(crate::error::FerrisResError::Unsupported(format!(
                "loop group {}..{} exceeds the {} stored layers",
                self.start, self.end, num_layers
            )));
        }
        if self.visits == 0 {
            return Err(crate::error::FerrisResError::Unsupported(format!(
                "loop group {}..{} records visits=0; a group that runs once must use visits=1",
                self.start, self.end
            )));
        }
        if self.step_embedding {
            return Err(crate::error::FerrisResError::Unsupported(
                "loop group step_embedding is not implemented yet; the format accepts it, \
                 but a group that sets it is refused at load until the trainer learns it"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

/// Validate a whole loop-group list: each group valid, ranges non-overlapping
/// (sorted by start), at most one `exit` group, and agreement with the global
/// `visits` when both are present.
/// Per-layer visit budgets from loop groups: the shared desugar both the
/// inference model and the f32 trainer run on.
///
/// Empty groups desugar to the whole-stack `visits` (the historical
/// behaviour, bit-identical); otherwise each layer takes its covering
/// group's count and uncovered layers run once.
pub fn loop_group_budgets(groups: &[LoopGroup], visits: usize, num_layers: usize) -> Vec<usize> {
    if groups.is_empty() {
        return vec![visits.max(1); num_layers];
    }
    let mut budgets = vec![1usize; num_layers];
    for group in groups {
        for slot in budgets.iter_mut().take(group.end).skip(group.start) {
            *slot = group.visits.max(1);
        }
    }
    budgets
}

/// Build loop groups from a per-segment schedule `(start, end,
/// Option<visits>)`: a segment with `None` visits runs `global_visits`
/// times. Adjacent segments with different counts give the looped span a
/// contracting/expanding schedule across visits (U-Loop style, arXiv
/// 2612.41726). Validated with [`validate_loop_groups`], so a bad schedule
/// fails before the first step.
pub fn loop_groups_from_schedule(
    schedule: &[(usize, usize, Option<usize>)],
    global_visits: usize,
    num_layers: usize,
) -> crate::error::Result<Vec<LoopGroup>> {
    let groups: Vec<LoopGroup> = schedule
        .iter()
        .map(|(start, end, visits)| LoopGroup {
            start: *start,
            end: *end,
            visits: visits.unwrap_or(global_visits).max(1),
            step_embedding: false,
            exit: false,
        })
        .collect();
    validate_loop_groups(&groups, num_layers, global_visits)?;
    Ok(groups)
}

pub fn validate_loop_groups(
    groups: &[LoopGroup],
    num_layers: usize,
    global_visits: usize,
) -> crate::error::Result<()> {
    if groups.is_empty() {
        return Ok(());
    }
    let mut sorted: Vec<&LoopGroup> = groups.iter().collect();
    sorted.sort_by_key(|g| g.start);
    let mut exits = 0usize;
    for (i, group) in sorted.iter().enumerate() {
        group.validate(num_layers)?;
        if group.exit {
            exits += 1;
        }
        if let Some(prev) = i.checked_sub(1).map(|j| sorted[j]) {
            if group.start < prev.end {
                return Err(crate::error::FerrisResError::Unsupported(format!(
                    "loop groups {}..{} and {}..{} overlap",
                    prev.start, prev.end, group.start, group.end
                )));
            }
        }
    }
    if exits > 1 {
        return Err(crate::error::FerrisResError::Unsupported(
            "more than one loop group declares exit; at most one group is the halting exit"
                .to_string(),
        ));
    }
    if global_visits > 1 {
        let max_group_visits = sorted.iter().map(|g| g.visits).max().unwrap_or(1);
        if global_visits != max_group_visits {
            return Err(crate::error::FerrisResError::Unsupported(format!(
                "checkpoint records both visits={} and loop groups whose maximum is {}; \
                 the two must agree or only one may be present",
                global_visits, max_group_visits
            )));
        }
    }
    Ok(())
}

/// How the uncached forward turns per-visit outputs into the state the LM head
/// reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VisitPolicy {
    /// Fixed depth: the last visit's output.
    Fixed,
    /// Adaptive depth: ACT-weighted mixture driven by the configured head.
    Halting,
    /// Fixed depth, equal mixture over `visits` visit outputs (the control arm
    /// for the readout confound; see [`CpuBlockAttnResModel::forward_uniform_blend`]).
    UniformBlend(usize),
}

/// Full BlockAttnRes model that runs on CPU with all Gemma 4 features.
/// Manages layers, PLE pre-computation, KV sharing, embedding, and LM head.
pub struct CpuBlockAttnResModel {
    pub layers: Vec<CpuBlockAttnResLayer>,
    pub embed_tokens: Vec<f32>, // [vocab_size, hidden_dim]
    pub lm_head: Vec<f32>,      // [hidden_dim, vocab_size]
    pub final_norm: Vec<f32>,   // [hidden_dim]
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub num_layers: usize,
    /// Applications of the stored layer stack (looped depth). `1` is a plain
    /// transformer; the stored weights are shared by every visit. Used only
    /// when [`Self::loop_groups`] is empty; with groups present it must agree
    /// with the groups' maximum (checked at load).
    pub visits: usize,
    /// Which layers loop and how. Empty desugars to the whole-stack `visits`;
    /// otherwise each layer takes its covering group's count and uncovered
    /// layers run once. See `docs/loop-scope-config.md`.
    pub loop_groups: Vec<LoopGroup>,
    /// Per-layer attention arrangement. Full attention is the default so an
    /// existing checkpoint keeps its architecture. A hybrid model is a
    /// training-side feature for now; cached decode refuses it by name.
    pub attention: crate::model::linear_attention::AttentionPattern,
    /// How visits share the KV cache (see [`KvSharing`]). Persisted in the
    /// checkpoint and checked on load.
    pub kv_sharing: KvSharing,
    /// In [`KvSharing::FirstVisitShared`] mode, how many of its most recent
    /// positions each later visit keeps in a private ring buffer. `0` means the
    /// later visits read only the shared slot. Ignored by `PerVisit`.
    pub local_window: usize,
    pub final_logit_softcapping: Option<f32>,

    // PLE model-level weights
    pub ple_model_projection: Option<Vec<f32>>, // [hidden_dim, ple_total]
    pub ple_projection_norm: Option<Vec<f32>>,  // [ple_dim]
    pub embed_tokens_per_layer: Option<Vec<f32>>, // [vocab_size, ple_total]
    pub hidden_size_per_layer_input: usize,     // ple_dim
    pub num_kv_shared_layers: usize,            // number of shared KV layers

    // Block-MoE-Res structure
    pub block_config: BlockConfig,

    // LoRA adapters (wired from src/training/lora.rs)
    pub lora_manager: Option<crate::training::lora::LoraManager>,

    /// Native multi-token-prediction head (DMTP), exported alongside the
    /// weights. `None` means the checkpoint has no MTP module, and `--mtp`
    /// refuses instead of drafting from an untrained head.
    pub mtp: Option<MtpHead>,

    /// Adaptive-depth halting configuration for the visit loop. `None` keeps
    /// the fixed-depth behaviour bit-for-bit.
    pub halting: Option<crate::model::halting::HaltingConfig>,
    /// Learned halting head used together with [`Self::halting`]. Halting runs
    /// only when both are set.
    pub halting_head: Option<crate::model::halting::HaltingHead>,
}

/// Inference-side copy of the trained native MTP module.
///
/// At position `t` it consumes `concat(h_t, emb(x_{t+1}))`, where `h_t` is the
/// post-final-norm hidden state, RMSNorms the `[2h]` concatenation, projects
/// it to `[h]`, and applies the same (tied or detached) LM head used by the
/// main model. It was trained to predict `x_{t+2}`; that is exactly the first
/// speculative draft token after `x_{t+1}`.
#[derive(Clone, Debug)]
pub struct MtpHead {
    /// RMSNorm weight over the concatenated `[2h]` input.
    pub norm_w: Vec<f32>,
    /// Projection `[2h, h]`, row-major `[in, out]`.
    pub proj: Vec<f32>,
    /// Auxiliary-loss weight retained for logging/round-trip; inference does
    /// not scale anything by it.
    pub loss_weight: f32,
}

/// Block partitioning configuration.
/// Gemma 4 E2B: 7 blocks × 5 layers, full attention at end of each block.
#[derive(Clone, Debug)]
pub struct BlockConfig {
    /// Number of blocks (7 for E2B)
    pub num_blocks: usize,
    /// Layers per block (5 for E2B: 4 sliding + 1 full attention)
    pub layers_per_block: usize,
    /// Layer indices that are block boundaries (full attention layers)
    pub boundary_layers: Vec<usize>,
    /// Inter-block attention projection: [hidden_dim, hidden_dim] (learned query)
    pub attn_res_proj: Vec<f32>,
    /// Inter-block attention norm weights: [hidden_dim]
    pub attn_res_norm: Vec<f32>,
}

impl CpuBlockAttnResModel {
    /// Named refusal for operations that cannot run a hybrid model yet.
    ///
    /// Returning an error instead of computing a different function is the
    /// point: a hybrid model's linear layers have no KV cache, so the cached
    /// decode path would silently use full attention over an empty cache.
    pub fn attention_refusal(&self, operation: &str) -> Option<crate::error::FerrisResError> {
        if self.attention == crate::model::linear_attention::AttentionPattern::Full {
            None
        } else {
            Some(crate::error::FerrisResError::Unsupported(format!(
                "{operation}: {} is not implemented; cached decode supports only full attention",
                self.attention.name()
            )))
        }
    }

    fn assert_full_attention(&self, operation: &str) {
        if let Some(err) = self.attention_refusal(operation) {
            panic!("{err}");
        }
    }

    /// LM-head logits. With a tied head (`lm_head` empty) this is
    /// `logits[t, v] = hidden[t] . embed[v]`, i.e. `h @ embed^T`; otherwise it
    /// is the stored `[hidden, vocab]` head. No duplicate head tensor exists
    /// for a tied model.
    pub(crate) fn head_logits(&self, hidden: &[f32], seq: usize) -> Vec<f32> {
        let hd = self.hidden_dim;
        let vs = self.vocab_size;
        if !self.lm_head.is_empty() {
            return matmul(hidden, &self.lm_head, seq, hd, vs);
        }
        let mut out = vec![0.0f32; seq * vs];
        for t in 0..seq {
            let x = &hidden[t * hd..(t + 1) * hd];
            for v in 0..vs {
                let w = &self.embed_tokens[v * hd..(v + 1) * hd];
                let mut acc = 0.0f32;
                for c in 0..hd {
                    acc += x[c] * w[c];
                }
                out[t * vs + v] = acc;
            }
        }
        out
    }

    /// Whether this checkpoint carries a trained MTP head.
    pub fn supports_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Run one MTP step and return `(logits, mtp_hidden)`.
    ///
    /// `h_last` is the **post-final-norm** hidden state at the position that
    /// produced `next_token`. The returned logits predict the token after
    /// `next_token`. `mtp_hidden` is the projected `[h]` vector; chaining it as
    /// the `h_last` of the next step is a cheap way to draft more than one
    /// token from a single-module head, but only the first step is exactly the
    /// function the module was trained for.
    pub fn mtp_step(&self, h_last: &[f32], next_token: u32) -> Option<(Vec<f32>, Vec<f32>)> {
        let mtp = self.mtp.as_ref()?;
        let h = self.hidden_dim;
        if h_last.len() != h || next_token as usize >= self.vocab_size {
            return None;
        }
        let tok = next_token as usize;
        let mut concat = vec![0.0f32; 2 * h];
        concat[..h].copy_from_slice(h_last);
        concat[h..].copy_from_slice(&self.embed_tokens[tok * h..(tok + 1) * h]);
        let normed = crate::model::model_mapper::rms_norm(&concat, &mtp.norm_w, 2 * h, 1e-6);
        let hidden = crate::model::model_mapper::matmul(&normed, &mtp.proj, 1, 2 * h, h);
        let mut logits = self.head_logits(&hidden, 1);
        if let Some(cap) = self.final_logit_softcapping {
            for l in logits.iter_mut() {
                *l = (*l / cap).tanh() * cap;
            }
        }
        Some((logits, hidden))
    }

    /// Per-layer visit budget derived from [`Self::loop_groups`].
    ///
    /// Empty groups desugar to the whole-stack `visits` (the historical
    /// behaviour, bit-identical); otherwise each layer takes its covering
    /// group's count and uncovered layers run once.
    pub fn layer_visit_budgets(&self) -> Vec<usize> {
        loop_group_budgets(&self.loop_groups, self.visits, self.layers.len())
    }

    /// The loop's upper bound: the largest per-layer budget. This is what the
    /// visit loops iterate over; a layer with a smaller budget simply skips
    /// the later visits.
    pub fn max_layer_visits(&self) -> usize {
        self.layer_visit_budgets()
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
    }

    /// Whether the groups give layers different visit counts. The GPU paths
    /// run a single visit per layer today and refuse a non-uniform scope by
    /// name rather than silently computing a different function.
    pub fn has_nonuniform_loop_scope(&self) -> bool {
        let budgets = self.layer_visit_budgets();
        budgets
            .first()
            .is_none_or(|&first| budgets.iter().any(|&b| b != first))
    }

    /// Slots one layer owns under the current KV mode and budgets.
    fn layer_slots(&self, budget: usize) -> usize {
        match self.kv_sharing {
            KvSharing::PerVisit => budget.max(1),
            KvSharing::FirstVisitShared => {
                if budget > 1 {
                    1 + self.local_window
                } else {
                    1
                }
            }
        }
    }

    /// Prefix-sum slot offset of a layer: the number of slots owned by the
    /// layers before it. Every slot index below is `offset(layer) + k`.
    fn layer_slot_offset(&self, layer_idx: usize) -> usize {
        let budgets = self.layer_visit_budgets();
        budgets[..layer_idx]
            .iter()
            .map(|&b| self.layer_slots(b))
            .sum()
    }

    /// Number of [`LayerKVCache`] slots this model's loop mode needs.
    ///
    /// `PerVisit` needs one slot per `(visit, layer)` the groups actually run:
    /// `Σ_layers budget(layer)`. `FirstVisitShared` needs one shared slot per
    /// looping layer plus `local_window` ring slots for it; a layer that runs
    /// once needs neither a ring nor extra visits. With no groups this is the
    /// historical `layers × visits` / `layers × (1 + local_window)`.
    pub fn kv_cache_slots(&self) -> usize {
        self.layer_visit_budgets()
            .iter()
            .map(|&b| self.layer_slots(b))
            .sum()
    }

    /// Cache slot a visit reads and, when it is the writer, appends to.
    ///
    /// In shared mode every visit reads the first visit's slot for its layer;
    /// later visits never append there.
    fn visit_cache_index(&self, visit: usize, layer_idx: usize) -> usize {
        let offset = self.layer_slot_offset(layer_idx);
        match self.kv_sharing {
            KvSharing::PerVisit => offset + visit,
            KvSharing::FirstVisitShared => offset,
        }
    }

    /// Ring slot a later visit writes its own K/V to in shared mode.
    ///
    /// Returns `None` when the mode is per-visit or `local_window == 0`. The
    /// `local_window` slots for a layer follow the shared slots; positions wrap
    /// modulo the window. Keys already carry RoPE at their absolute position, so
    /// slot order inside the ring does not affect attention.
    fn window_cache_index(&self, layer_idx: usize, pos: usize) -> Option<usize> {
        if self.kv_sharing == KvSharing::PerVisit || self.local_window == 0 {
            return None;
        }
        let offset = self.layer_slot_offset(layer_idx);
        Some(offset + 1 + pos % self.local_window)
    }

    /// Grow the KV cache to the slot count this loop mode needs.
    ///
    /// Per-visit keeps one slot per `(visit, layer)`: a visit's attention must
    /// not see the previous visit's K/V. Shared mode keeps only the first
    /// visit's slots (plus the optional local windows).
    fn ensure_visit_cache(&self, cache: &mut crate::inference::student_kv_cache::ModelKVCache) {
        let need = self.kv_cache_slots();
        while cache.layers.len() < need {
            let layer = &self.layers[cache.layers.len() % self.layers.len()];
            cache
                .layers
                .push(crate::inference::student_kv_cache::LayerKVCache::new(
                    self.hidden_dim,
                    layer.num_kv_heads * layer.head_dim,
                ));
        }
    }

    /// Full forward pass: token IDs → logits.
    ///
    /// When adaptive halting is configured (both [`Self::halting`] and
    /// [`Self::halting_head`] set) the logits come from the blended visit
    /// outputs; [`Self::forward_with_halting`] additionally returns the
    /// per-token halting weights.
    pub fn forward(&self, token_ids: &[u32]) -> Vec<f32> {
        self.forward_with_halting(token_ids).0
    }

    /// Full forward pass that also reports adaptive-depth halting statistics.
    ///
    /// With halting enabled every position computes its own halting
    /// probability after each visit. A token's weight for visit `v` is
    /// `p_v * prod_{j<v} (1 - p_j)`; once `min_visits` have run and the
    /// cumulative mass reaches `threshold`, the token halts and its current
    /// visit takes the remainder. The hidden state is the weighted blend of
    /// the visit outputs and the loop stops as soon as every position has
    /// halted. With halting disabled this is exactly [`Self::forward`] and the
    /// second element is `None`.
    pub fn forward_with_halting(
        &self,
        token_ids: &[u32],
    ) -> (Vec<f32>, Option<crate::model::halting::HaltingOutput>) {
        self.forward_policy(token_ids, VisitPolicy::Halting)
    }

    /// Fixed-depth forward whose LM-head input is the *equal mixture* of the
    /// visit outputs instead of the last visit's output.
    ///
    /// This is the control arm for adaptive halting. The halting path feeds
    /// the LM head a weighted mixture of visit states, while the plain
    /// fixed-depth path feeds a single state; that difference alone can
    /// account for the whole apparent gain of halting (equalising the readout
    /// removes it, arXiv:2608.22347). Any claim that halting beats fixed depth
    /// must therefore beat both [`Self::forward`] and this arm at the same
    /// visit count. `visits` is clamped into `1..=self.visits`, matching the
    /// cap the halting path uses. Without a halting head this still blends:
    /// the arm is about the readout, not about the head.
    pub fn forward_uniform_blend(&self, token_ids: &[u32], visits: usize) -> Vec<f32> {
        self.forward_policy(token_ids, VisitPolicy::UniformBlend(visits))
            .0
    }

    fn forward_policy(
        &self,
        token_ids: &[u32],
        policy: VisitPolicy,
    ) -> (Vec<f32>, Option<crate::model::halting::HaltingOutput>) {
        self.assert_full_attention("CpuBlockAttnResModel::forward");
        let seq = token_ids.len();
        let hd = self.hidden_dim;

        // 1. Embedding (Gemma scales by sqrt(hidden_dim))
        let mut hidden = vec![0.0f32; seq * hd];
        for (t, &tid) in token_ids.iter().enumerate() {
            let id = tid as usize;
            if id * hd + hd <= self.embed_tokens.len() {
                for d in 0..hd {
                    hidden[t * hd + d] = self.embed_tokens[id * hd + d];
                }
            }
        }
        let scale = (hd as f32).sqrt();
        for h in hidden.iter_mut() {
            *h *= scale;
        }

        // 2. Pre-compute PLE inputs from initial hidden state
        let ple_dim = self.hidden_size_per_layer_input;
        let ple_precomputed = self.precompute_ple(&hidden, token_ids, seq, hd, ple_dim);

        // 3. Per-layer transformer with block structure, KV sharing, and inter-block attention
        let first_shared_layer = self.num_layers.saturating_sub(self.num_kv_shared_layers);
        let mut shared_kv: std::collections::HashMap<usize, (Vec<f32>, Vec<f32>)> =
            std::collections::HashMap::new();

        // Block representations are causal: entry 0 is the per-position prefix
        // mean of the initial embedding, entry b+1 is the per-position prefix
        // mean of block b's layer outputs. `prefix_sums` stores the raw prefix
        // sums; the means are formed at each boundary.
        let boundaries = &self.block_config.boundary_layers;
        let has_blocks = !boundaries.is_empty();
        let lpb = self.block_config.layers_per_block.max(1);
        let num_entries = boundaries.len() + 1;
        let mut prefix_sums: Vec<Vec<f32>> = if has_blocks {
            vec![vec![0.0f32; seq * hd]; num_entries]
        } else {
            Vec::new()
        };
        if has_blocks {
            prefix_sums[0] = embedding_prefix(&hidden, seq, hd);
        }

        // Adaptive-depth state. With halting disabled none of this runs and
        // the loop below is the fixed-depth loop unchanged.
        let halting = match policy {
            VisitPolicy::Halting => match (&self.halting, &self.halting_head) {
                (Some(config), Some(head)) => Some((config, head)),
                _ => None,
            },
            _ => None,
        };
        let uniform = match policy {
            VisitPolicy::UniformBlend(visits) => Some(visits.clamp(1, self.max_layer_visits())),
            _ => None,
        };
        let max_visits = match (halting, uniform) {
            (Some((config, _)), _) => config.effective_max_visits(self.max_layer_visits()),
            (None, Some(visits)) => visits,
            (None, None) => self.max_layer_visits(),
        };
        // Per-layer visit budgets from the loop groups; a layer whose budget
        // is already spent skips this visit.
        let budgets = self.layer_visit_budgets();
        let (halt_threshold, min_visits) = match halting {
            Some((config, _)) => config.normalized(max_visits),
            None => (1.0, 1),
        };
        // Per-position ACT state: accumulated blend, unassigned mass and the
        // per-visit weights reported back to the caller.
        let blending = halting.is_some() || uniform.is_some();
        let mut blend = if blending {
            vec![0.0f32; seq * hd]
        } else {
            Vec::new()
        };
        let mut remaining = if halting.is_some() {
            vec![1.0f32; seq]
        } else {
            Vec::new()
        };
        let mut halted = if halting.is_some() {
            vec![false; seq]
        } else {
            Vec::new()
        };
        let mut weight_rows = if halting.is_some() {
            vec![vec![0.0f32; max_visits]; seq]
        } else {
            Vec::new()
        };
        let mut expected = if halting.is_some() {
            vec![0.0f32; seq]
        } else {
            Vec::new()
        };

        for visit in 0..max_visits {
            if halting.is_some() && halted.iter().all(|&done| done) {
                break;
            }
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                if visit >= budgets[layer_idx] {
                    continue;
                }
                // Get PLE slice for this layer
                let ple_slice = ple_precomputed.as_ref().map(|pre| {
                    let mut slice = vec![0.0f32; seq * ple_dim];
                    for t in 0..seq {
                        let src = t * self.num_layers * ple_dim + layer_idx * ple_dim;
                        let dst = t * ple_dim;
                        for d in 0..ple_dim {
                            slice[dst + d] = pre[src + d];
                        }
                    }
                    slice
                });

                // Determine KV sharing
                let (kv, should_store) = if layer_idx >= first_shared_layer
                    && first_shared_layer > 0
                    && layer.kv_shared
                {
                    let kv_source =
                        Self::kv_shared_source_layer(layer_idx, first_shared_layer, &self.layers);
                    if let Some((sk, sv)) = shared_kv.get(&kv_source) {
                        (Some((sk.as_slice(), sv.as_slice())), false)
                    } else {
                        (None, false)
                    }
                } else {
                    (None, true)
                };

                let (k_states, v_states) =
                    layer.forward_full(&mut hidden, ple_slice.as_ref().map(|s| s.as_slice()), kv);

                // Store K/V for later shared layers
                if should_store && first_shared_layer > 0 && !k_states.is_empty() {
                    shared_kv.insert(layer_idx, (k_states, v_states));
                }

                if has_blocks {
                    let bi = block_index_of_layer(boundaries, layer_idx);
                    add_layer_prefix(&mut prefix_sums[bi + 1], &hidden, seq, hd);

                    // Block boundary: inter-block attention.
                    if self.is_block_boundary(layer_idx) {
                        let means = prefix_means(&prefix_sums, bi + 1, seq, hd, lpb);
                        let inter_out = self.inter_block_attention(&hidden, &means, seq);
                        for i in 0..seq * hd {
                            hidden[i] += inter_out[i];
                        }
                    }
                }
            }

            // Adaptive-depth halting: every position weighs this visit's
            // output by its own halting weight and halts once its cumulative
            // mass crosses the threshold (or the visit budget runs out).
            if let Some((_, head)) = halting {
                let last_visit = visit + 1 == max_visits;
                for t in 0..seq {
                    if halted[t] {
                        continue;
                    }
                    let p = head.probability(&hidden[t * hd..(t + 1) * hd]);
                    let (w, left, halt_now) = crate::model::halting::halt_visit(
                        p,
                        remaining[t],
                        visit,
                        last_visit,
                        min_visits,
                        halt_threshold,
                    );
                    for d in 0..hd {
                        blend[t * hd + d] += w * hidden[t * hd + d];
                    }
                    weight_rows[t][visit] = w;
                    expected[t] += (visit + 1) as f32 * w;
                    remaining[t] = left;
                    halted[t] = halt_now;
                }
            } else if uniform.is_some() {
                // Equal mixture over the visits that actually ran: the
                // fixed-depth control arm for the readout confound.
                let w = 1.0 / max_visits as f32;
                for i in 0..seq * hd {
                    blend[i] += w * hidden[i];
                }
            }
        }

        if blending {
            hidden = blend;
        }

        // 4. Final norm + LM head
        hidden = rms_norm(&hidden, &self.final_norm, hd, 1e-6);
        let mut logits = self.head_logits(&hidden, seq);

        // 5. Final logit softcapping
        if let Some(cap) = self.final_logit_softcapping {
            for l in logits.iter_mut() {
                *l = (*l / cap).tanh() * cap;
            }
        }

        let halting_output = halting.map(|_| crate::model::halting::HaltingOutput {
            weights: weight_rows,
            expected_visits: expected,
        });
        (logits, halting_output)
    }

    /// Prefill forward: processes all prompt tokens, populates KV cache.
    ///
    /// This is the first phase of cached inference. It runs the full forward
    /// pass on all prompt tokens and stores K/V projections in the cache.
    /// Returns logits for the last position.
    ///
    /// After this call, use `forward_decode()` for each subsequent token.
    ///
    /// When adaptive halting is configured this runs the adaptive loop and
    /// panics on a configuration the cached path refuses; use
    /// [`Self::forward_prefill_halting`] to receive that refusal as a
    /// [`Result`] instead.
    pub fn forward_prefill(
        &self,
        token_ids: &[u32],
        cache: &mut crate::inference::student_kv_cache::ModelKVCache,
    ) -> Vec<f32> {
        self.forward_prefill_impl(token_ids, cache, None, None)
            .unwrap_or_else(|err| panic!("{err}"))
    }

    /// Blended fixed-depth cached prefill: the LM head reads the equal mixture
    /// of the `visits` visit outputs instead of the last visit's state.
    ///
    /// The control arm for adaptive halting on the serving path. Halting feeds
    /// the head a mixture while plain fixed depth feeds one state, and that
    /// readout difference alone can account for the whole apparent gain
    /// (arXiv:2608.22347). Every visit still runs, so writing and reading KV is
    /// unchanged and no KV mode is refused; this only changes the readout.
    /// `visits` is clamped into `1..=self.visits` and stored in
    /// `cache.blend_visits` so [`Self::forward_decode_uniform_blend`] runs the
    /// same depth. Refused by name if adaptive halting is configured.
    pub fn forward_prefill_uniform_blend(
        &self,
        token_ids: &[u32],
        cache: &mut crate::inference::student_kv_cache::ModelKVCache,
        visits: usize,
    ) -> crate::error::Result<Vec<f32>> {
        self.forward_prefill_impl(token_ids, cache, None, Some(visits))
    }

    /// Halting-aware cached prefill.
    ///
    /// With halting disabled this is exactly [`Self::forward_prefill`]. With
    /// halting enabled it requires [`KvSharing::FirstVisitShared`] and
    /// `local_window == 0`: a skipped visit must not leave KV (or ring) slots
    /// that later decode steps read. The per-position halting state is kept in
    /// `cache.halting` for [`Self::forward_decode_halting`].
    pub fn forward_prefill_halting(
        &self,
        token_ids: &[u32],
        cache: &mut crate::inference::student_kv_cache::ModelKVCache,
    ) -> crate::error::Result<Vec<f32>> {
        self.forward_prefill_impl(token_ids, cache, None, None)
    }

    /// Same as [`Self::forward_prefill`], and reports where the time went.
    ///
    /// The timers only wrap existing calls; they do not change the computation.
    pub fn forward_prefill_profiled(
        &self,
        token_ids: &[u32],
        cache: &mut crate::inference::student_kv_cache::ModelKVCache,
    ) -> (Vec<f32>, PrefillProfile) {
        let mut profile = PrefillProfile::default();
        let logits = self
            .forward_prefill_impl(token_ids, cache, Some(&mut profile), None)
            .unwrap_or_else(|err| panic!("{err}"));
        (logits, profile)
    }

    fn forward_prefill_impl(
        &self,
        token_ids: &[u32],
        cache: &mut crate::inference::student_kv_cache::ModelKVCache,
        mut profile: Option<&mut PrefillProfile>,
        uniform_visits: Option<usize>,
    ) -> crate::error::Result<Vec<f32>> {
        macro_rules! timed {
            ($stage:ident, $body:block) => {{
                let started = std::time::Instant::now();
                let value = $body;
                if let Some(p) = profile.as_deref_mut() {
                    p.$stage += started.elapsed();
                }
                value
            }};
        }

        let seq = token_ids.len();
        let hd = self.hidden_dim;

        if let Some(err) = self.attention_refusal("CpuBlockAttnResModel::forward_prefill") {
            return Err(err);
        }

        // Adaptive-depth state. With halting disabled none of this runs and
        // the loop below is the fixed-depth loop unchanged.
        let halting = match (&self.halting, &self.halting_head) {
            (Some(config), Some(head)) => Some((config, head)),
            _ => None,
        };
        if halting.is_some() {
            crate::model::halting::validate_cached_halting(
                self.kv_sharing == KvSharing::FirstVisitShared,
                self.local_window,
                "CpuBlockAttnResModel::forward_prefill",
            )?;
        }
        if halting.is_some() && uniform_visits.is_some() {
            return Err(crate::error::FerrisResError::Unsupported(
                "CpuBlockAttnResModel::forward_prefill: the uniform-blend readout is the \
                 fixed-depth control arm for adaptive halting and cannot be combined with it; \
                 disable halting (or use forward_prefill_halting)"
                    .to_string(),
            ));
        }
        let blend_visits = uniform_visits.map(|k| k.clamp(1, self.max_layer_visits()));
        cache.blend_visits = blend_visits;
        let max_visits = match halting {
            Some((config, _)) => config.effective_max_visits(self.max_layer_visits()),
            None => blend_visits.unwrap_or(self.max_layer_visits()),
        };
        let budgets = self.layer_visit_budgets();
        let (halt_threshold, min_visits) = match halting {
            Some((config, _)) => config.normalized(max_visits),
            None => (1.0, 1),
        };
        let mut halting_state =
            halting.map(|_| crate::model::halting::CachedHaltingState::new(seq, max_visits));
        let blending = halting.is_some() || blend_visits.is_some();
        let mut blend = if blending {
            vec![0.0f32; seq * hd]
        } else {
            Vec::new()
        };

        // Store token IDs for PLE recomputation during decode
        cache.cached_token_ids = token_ids.to_vec();

        // 1. Embedding
        let mut hidden = timed!(embedding, {
            let mut hidden = vec![0.0f32; seq * hd];
            for (t, &tid) in token_ids.iter().enumerate() {
                let id = tid as usize;
                if id * hd + hd <= self.embed_tokens.len() {
                    for d in 0..hd {
                        hidden[t * hd + d] = self.embed_tokens[id * hd + d];
                    }
                }
            }
            let scale = (hd as f32).sqrt();
            for h in hidden.iter_mut() {
                *h *= scale;
            }
            hidden
        });

        // 2. Pre-compute PLE
        let ple_dim = self.hidden_size_per_layer_input;
        let ple_precomputed = timed!(ple, {
            let ple_precomputed = self.precompute_ple(&hidden, token_ids, seq, hd, ple_dim);
            cache.ple_prefix = ple_precomputed.clone();
            ple_precomputed
        });

        // 3. Per-layer forward, caching K/V
        let first_shared_layer = self.num_layers.saturating_sub(self.num_kv_shared_layers);
        let mut shared_kv: std::collections::HashMap<usize, (Vec<f32>, Vec<f32>)> =
            std::collections::HashMap::new();

        // Causal block tracking. `prefix_sums[e]` is `[seq, hidden]`: row t is
        // entry e's prefix sum over positions 0..=t. The cache keeps only the
        // final running sums (row seq-1), which is what decode extends.
        let boundaries = &self.block_config.boundary_layers;
        let has_blocks = !boundaries.is_empty();
        let lpb = self.block_config.layers_per_block.max(1);
        let num_entries = boundaries.len() + 1;
        let mut prefix_sums: Vec<Vec<f32>> = if has_blocks {
            vec![vec![0.0f32; seq * hd]; num_entries]
        } else {
            Vec::new()
        };
        if has_blocks {
            prefix_sums[0] = embedding_prefix(&hidden, seq, hd);
        }
        cache.block_token_count = seq;
        self.ensure_visit_cache(cache);
        cache.block_reps.clear();

        for visit in 0..max_visits {
            if halting.is_some() && halting_state.as_ref().is_some_and(|s| s.all_halted()) {
                break;
            }
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                if visit >= budgets[layer_idx] {
                    continue;
                }
                let cache_idx = self.visit_cache_index(visit, layer_idx);
                let ple_slice = ple_precomputed.as_ref().map(|pre| {
                    let mut slice = vec![0.0f32; seq * ple_dim];
                    for t in 0..seq {
                        let src = t * self.num_layers * ple_dim + layer_idx * ple_dim;
                        let dst = t * ple_dim;
                        for d in 0..ple_dim {
                            slice[dst + d] = pre[src + d];
                        }
                    }
                    slice
                });

                let (kv, should_store) = if layer_idx >= first_shared_layer
                    && first_shared_layer > 0
                    && layer.kv_shared
                {
                    let kv_source =
                        Self::kv_shared_source_layer(layer_idx, first_shared_layer, &self.layers);
                    if let Some((sk, sv)) = shared_kv.get(&kv_source) {
                        (Some((sk.as_slice(), sv.as_slice())), false)
                    } else {
                        (None, false)
                    }
                } else {
                    (None, true)
                };

                // `forward_full` is `forward` (attention) + `forward_ffn`; call them
                // separately so the profile can attribute the attention and FFN
                // stages. The result is identical: `forward_full` delegates to the
                // same two calls when no LoRA manager is active.
                let (k_states, v_states) = timed!(attention, {
                    layer.forward(&mut hidden, ple_slice.as_ref().map(|s| s.as_slice()), kv)
                });
                timed!(ffn, {
                    layer.forward_ffn(&mut hidden, ple_slice.as_ref().map(|s| s.as_slice()))
                });

                // Cache K/V for this layer. Move the buffers into `shared_kv` (no
                // per-layer clone); the cache append borrows them first.
                if !k_states.is_empty() {
                    if self.kv_sharing == KvSharing::FirstVisitShared && visit > 0 {
                        // A later visit never grows the shared slot. If it keeps a
                        // local window, the most recent positions go into that
                        // layer's ring; earlier positions of this pass are not
                        // needed for decode.
                        if self.window_cache_index(layer_idx, 0).is_some() {
                            let kv_dim = layer.num_kv_heads * layer.head_dim;
                            let n = seq.min(self.local_window);
                            let first_pos = seq - n;
                            timed!(kv_cache, {
                                for p in first_pos..seq {
                                    let slot = self
                                        .window_cache_index(layer_idx, p)
                                        .expect("a shared-mode window has a ring slot");
                                    let off = p * kv_dim;
                                    cache.layers[slot].write_ring_slot(
                                        p % self.local_window,
                                        &k_states[off..off + kv_dim],
                                        &v_states[off..off + kv_dim],
                                        (p + 1).min(self.local_window),
                                    );
                                }
                            });
                        }
                    } else {
                        timed!(kv_cache, {
                            cache.layers[cache_idx].append_batch(&k_states, &v_states, seq);
                        });
                    }
                    if should_store {
                        shared_kv.insert(layer_idx, (k_states, v_states));
                    }
                }

                if has_blocks {
                    let bi = block_index_of_layer(boundaries, layer_idx);
                    add_layer_prefix(&mut prefix_sums[bi + 1], &hidden, seq, hd);

                    if self.is_block_boundary(layer_idx) {
                        timed!(inter_block, {
                            let means = prefix_means(&prefix_sums, bi + 1, seq, hd, lpb);
                            let inter_out = self.inter_block_attention(&hidden, &means, seq);
                            for i in 0..seq * hd {
                                hidden[i] += inter_out[i];
                            }
                        });
                    }
                }
            }

            // Snapshot the prompt prefix sums as visit `v` leaves them, so a
            // decode at visit `v` sees only visits `0..=v`, as in `forward`.
            if has_blocks && seq > 0 {
                cache.block_reps.push(
                    prefix_sums
                        .iter()
                        .map(|entry| entry[(seq - 1) * hd..].to_vec())
                        .collect(),
                );
            }

            // Adaptive-depth halting: every position weighs this visit's
            // output by its own halting weight and halts once its cumulative
            // mass crosses the threshold (or the visit budget runs out).
            if let (Some((_, head)), Some(state)) = (halting, halting_state.as_mut()) {
                let last_visit = visit + 1 == max_visits;
                for t in 0..seq {
                    if state.halted[t] {
                        continue;
                    }
                    let p = head.probability(&hidden[t * hd..(t + 1) * hd]);
                    let (w, _) =
                        state.record_visit(t, p, visit, last_visit, min_visits, halt_threshold);
                    for d in 0..hd {
                        blend[t * hd + d] += w * hidden[t * hd + d];
                    }
                }
            } else if blend_visits.is_some() {
                // Uniform-blend control arm: equal weight over the visits
                // that ran, no halting decision involved.
                let w = 1.0 / max_visits as f32;
                for i in 0..seq * hd {
                    blend[i] += w * hidden[i];
                }
            }
        }

        // A visit that never ran leaves no block snapshot; decode extends the
        // last one it has, so pad instead of truncating the visit-major view.
        if halting.is_some() && has_blocks && seq > 0 {
            if let Some(last) = cache.block_reps.last().cloned() {
                while cache.block_reps.len() < max_visits {
                    cache.block_reps.push(last.clone());
                }
            }
        }

        if let Some(state) = halting_state {
            hidden = blend;
            cache.halting = Some(state);
        } else if blend_visits.is_some() {
            hidden = blend;
        }

        // 4. Final norm + LM head
        let logits = timed!(lm_head, {
            let normed = rms_norm(&hidden, &self.final_norm, hd, 1e-6);
            let mut logits = self.head_logits(&normed, seq);
            if let Some(cap) = self.final_logit_softcapping {
                for l in logits.iter_mut() {
                    *l = (*l / cap).tanh() * cap;
                }
            }
            logits
        });
        Ok(logits)
    }

    /// Decode forward: processes a single new token using cached K/V.
    ///
    /// This is the fast path — O(1) per token instead of O(n).
    /// Only computes Q/K/V for the new token, attends against cached K/V.
    ///
    /// Must call `forward_prefill()` first to populate the cache.
    ///
    /// When adaptive halting is configured this runs the adaptive loop and
    /// panics on a configuration the cached path refuses; use
    /// [`Self::forward_decode_halting`] to receive that refusal as a
    /// [`Result`] instead.
    pub fn forward_decode(
        &self,
        new_token_id: u32,
        cache: &mut crate::inference::student_kv_cache::ModelKVCache,
    ) -> Vec<f32> {
        self.forward_decode_halting(new_token_id, cache)
            .unwrap_or_else(|err| panic!("{err}"))
    }

    /// Halting-aware cached decode.
    ///
    /// With halting disabled this is exactly [`Self::forward_decode`]. With
    /// halting enabled the new position starts with a fresh budget and stops
    /// taking visits once it halts; its KV was written by the first visit, so
    /// later positions attending to it are unaffected. Requires the same
    /// KV-consistent configuration as [`Self::forward_prefill_halting`].
    pub fn forward_decode_halting(
        &self,
        new_token_id: u32,
        cache: &mut crate::inference::student_kv_cache::ModelKVCache,
    ) -> crate::error::Result<Vec<f32>> {
        if let Some(err) = self.attention_refusal("CpuBlockAttnResModel::forward_decode") {
            return Err(err);
        }
        let hd = self.hidden_dim;
        let pos = cache.seq_len(); // Current position before appending

        let halting = match (&self.halting, &self.halting_head) {
            (Some(config), Some(head)) => Some((config, head)),
            _ => None,
        };
        if halting.is_some() {
            crate::model::halting::validate_cached_halting(
                self.kv_sharing == KvSharing::FirstVisitShared,
                self.local_window,
                "CpuBlockAttnResModel::forward_decode",
            )?;
        }
        // Set by a uniform-blend prefill; decode must run the same visits so
        // the readout and the cached KV layout agree.
        let blend_visits = cache.blend_visits;
        if halting.is_some() && blend_visits.is_some() {
            return Err(crate::error::FerrisResError::Unsupported(
                "CpuBlockAttnResModel::forward_decode: the cache holds a uniform-blend \
                 readout while adaptive halting is configured; the control arm is fixed \
                 depth and cannot run under halting"
                    .to_string(),
            ));
        }
        let max_visits = match (halting, blend_visits) {
            (Some((config, _)), _) => config.effective_max_visits(self.max_layer_visits()),
            (None, Some(k)) => k.clamp(1, self.max_layer_visits()),
            (None, None) => self.max_layer_visits(),
        };
        let budgets = self.layer_visit_budgets();
        let (halt_threshold, min_visits) = match halting {
            Some((config, _)) => config.normalized(max_visits),
            None => (1.0, 1),
        };
        let mut blend = if halting.is_some() || blend_visits.is_some() {
            vec![0.0f32; hd]
        } else {
            Vec::new()
        };

        cache.cached_token_ids.push(new_token_id);

        // Per-position ACT state: this decode step appends one fresh position.
        // Positions that halted earlier keep their row and are not revisited.
        let halting_pos = match halting {
            Some(_) => {
                let state = cache.halting.as_mut().ok_or_else(|| {
                    crate::error::FerrisResError::Unsupported(format!(
                        "CpuBlockAttnResModel::forward_decode: adaptive halting needs the \
                         per-position state from the prefill, but the cache at position {pos} \
                         has none"
                    ))
                })?;
                if state.remaining.len() != pos {
                    return Err(crate::error::FerrisResError::Shape(format!(
                        "CpuBlockAttnResModel::forward_decode: halting state covers {} \
                         positions but the KV cache covers {pos}",
                        state.remaining.len()
                    )));
                }
                Some(state.push_position(max_visits))
            }
            None => None,
        };

        // 1. Embedding for new token only
        let mut hidden = vec![0.0f32; hd];
        let id = new_token_id as usize;
        if id * hd + hd <= self.embed_tokens.len() {
            for d in 0..hd {
                hidden[d] = self.embed_tokens[id * hd + d];
            }
        }
        let scale = (hd as f32).sqrt();
        for h in hidden.iter_mut() {
            *h *= scale;
        }

        // Causal block state: extend the running sums with this position. The
        // number of processed positions includes the new token.
        let boundaries = &self.block_config.boundary_layers;
        let has_blocks = !boundaries.is_empty();
        let lpb = self.block_config.layers_per_block.max(1);
        if has_blocks {
            self.begin_decode_block_state(cache, &hidden, max_visits);
            debug_assert_eq!(cache.block_token_count, pos + 1);
        }

        // 2. PLE: compute PLE input for just this token at this position
        let ple_dim = self.hidden_size_per_layer_input;

        // 3. Per-layer decode
        let first_shared_layer = self.num_layers.saturating_sub(self.num_kv_shared_layers);
        self.ensure_visit_cache(cache);

        // `token_contrib[e]` accumulates this token's block contributions visit
        // by visit (entry 0 is the embedding, which `begin_decode_block_state`
        // already added to every snapshot). Inside visit `v`, `cur` is the
        // running sum a boundary must see: snapshot `v` plus contributions
        // through visit `v`.
        let mut token_contrib: Vec<Vec<f32>> = if has_blocks {
            vec![vec![0.0f32; hd]; boundaries.len() + 1]
        } else {
            Vec::new()
        };
        let mut new_snapshots: Vec<Vec<Vec<f32>>> = Vec::new();

        for visit in 0..max_visits {
            if halting.is_some()
                && halting_pos.is_some_and(|t| cache.halting.as_ref().is_some_and(|s| s.halted[t]))
            {
                break;
            }
            let mut cur: Vec<Vec<f32>> = if has_blocks {
                cache
                    .block_reps
                    .get(visit)
                    .or_else(|| cache.block_reps.last())
                    .map(|snapshot| {
                        snapshot
                            .iter()
                            .zip(token_contrib.iter())
                            .map(|(sum, contribution)| {
                                sum.iter()
                                    .zip(contribution.iter())
                                    .map(|(s, c)| s + c)
                                    .collect()
                            })
                            .collect()
                    })
                    .unwrap_or_else(|| vec![vec![0.0f32; hd]; boundaries.len() + 1])
            } else {
                Vec::new()
            };

            for (layer_idx, layer) in self.layers.iter().enumerate() {
                if visit >= budgets[layer_idx] {
                    continue;
                }
                let cache_idx = self.visit_cache_index(visit, layer_idx);
                // Later visits in shared mode read the first visit's slot instead
                // of writing one of their own.
                let reads_shared = self.kv_sharing == KvSharing::FirstVisitShared && visit > 0;
                // PLE for this layer, single token
                let ple_input = cache.ple_prefix.as_ref().and_then(|pre| {
                    // Recompute PLE for this single token at this layer
                    // PLE index: token_pos * num_layers * ple_dim + layer_idx * ple_dim
                    let all_tokens = &cache.cached_token_ids;
                    let t = all_tokens.len() - 1; // Last token
                    let idx = t * self.num_layers * ple_dim + layer_idx * ple_dim;
                    if idx + ple_dim <= pre.len() {
                        Some(pre[idx..idx + ple_dim].to_vec())
                    } else {
                        None
                    }
                });

                let kv_dim = layer.num_kv_heads * layer.head_dim;
                let q_dim = layer.num_heads * layer.head_dim;

                // === Attention for single new token ===
                let residual = hidden.clone();
                let normed = layer.attn_norm.forward_single(&hidden);

                // Q for new token (packed parallel — 4× less memory bandwidth)
                let mut q = layer.q_proj.forward_packed_parallel(&normed, 1);
                q = crate::model::model_mapper::per_head_rms_norm(
                    &q,
                    layer.q_norm.weight(),
                    1,
                    layer.num_heads,
                    layer.head_dim,
                );
                apply_rope(
                    &mut q,
                    1,
                    layer.num_heads,
                    layer.head_dim,
                    pos,
                    layer.rope_theta,
                    layer.partial_rotary_factor,
                );

                // K/V for new token
                let is_shared =
                    layer_idx >= first_shared_layer && first_shared_layer > 0 && layer.kv_shared;
                let window_slot = if reads_shared {
                    self.window_cache_index(layer_idx, pos)
                } else {
                    None
                };
                let (new_k, new_v) = if reads_shared && window_slot.is_none() {
                    // This visit writes nothing: it attends purely to the first
                    // visit's cache, so its K/V projections are not needed.
                    (Vec::new(), Vec::new())
                } else if is_shared {
                    // Use shared K/V — get from source layer cache
                    let kv_source =
                        Self::kv_shared_source_layer(layer_idx, first_shared_layer, &self.layers);
                    if let Some(source_kv) = cache.layers.get(self.visit_cache_index(0, kv_source))
                    {
                        let (_sk, _sv) = source_kv.get();
                        // Still need to compute new K/V for this position
                        let mut k_new = layer.k_proj.forward_packed_parallel(&normed, 1);
                        let v_new = layer.v_proj.forward_packed_parallel(&normed, 1);
                        k_new = crate::model::model_mapper::per_head_rms_norm(
                            &k_new,
                            layer.k_norm.weight(),
                            1,
                            layer.num_kv_heads,
                            layer.head_dim,
                        );
                        apply_rope_gqa(
                            &mut k_new,
                            1,
                            layer.num_kv_heads,
                            layer.head_dim,
                            pos,
                            layer.rope_theta,
                            layer.partial_rotary_factor,
                        );
                        // But use source layer's full cache for attention
                        // Actually for shared layers, the spec says they reuse source K/V entirely
                        // So we use source_kv for attention but still append to our cache
                        (k_new, v_new)
                    } else {
                        let mut k_new = layer.k_proj.forward_packed_parallel(&normed, 1);
                        let v_new = layer.v_proj.forward_packed_parallel(&normed, 1);
                        k_new = crate::model::model_mapper::per_head_rms_norm(
                            &k_new,
                            layer.k_norm.weight(),
                            1,
                            layer.num_kv_heads,
                            layer.head_dim,
                        );
                        apply_rope_gqa(
                            &mut k_new,
                            1,
                            layer.num_kv_heads,
                            layer.head_dim,
                            pos,
                            layer.rope_theta,
                            layer.partial_rotary_factor,
                        );
                        (k_new, v_new)
                    }
                } else {
                    let mut k_new = layer.k_proj.forward_packed_parallel(&normed, 1);
                    let v_new = layer.v_proj.forward_packed_parallel(&normed, 1);
                    k_new = crate::model::model_mapper::per_head_rms_norm(
                        &k_new,
                        layer.k_norm.weight(),
                        1,
                        layer.num_kv_heads,
                        layer.head_dim,
                    );
                    apply_rope_gqa(
                        &mut k_new,
                        1,
                        layer.num_kv_heads,
                        layer.head_dim,
                        pos,
                        layer.rope_theta,
                        layer.partial_rotary_factor,
                    );
                    let v_normed = crate::model::model_mapper::per_head_rms_norm_no_scale(
                        &v_new,
                        1,
                        layer.num_kv_heads,
                        layer.head_dim,
                    );
                    (k_new, v_normed)
                };

                // Append new K/V to cache. A later shared-mode visit writes only to
                // its local-window ring, never to the shared slot.
                if reads_shared {
                    if let Some(slot) = window_slot {
                        let valid = (pos + 1).min(self.local_window);
                        cache.layers[slot].write_ring_slot(
                            pos % self.local_window,
                            &new_k,
                            &new_v,
                            valid,
                        );
                    }
                } else {
                    cache.layers[cache_idx].append(&new_k, &new_v);
                }

                // Get full cached K/V for attention. In shared mode a later visit
                // concatenates the ring after the shared prefix; RoPE is absolute,
                // so a valid key's score is unchanged by the slot order.
                let combined: Option<(Vec<f32>, Vec<f32>)> = if reads_shared {
                    window_slot.map(|slot| {
                        let (sk, sv) = cache.layers[cache_idx].get();
                        let (wk, wv) = cache.layers[slot].get();
                        let mut ck = Vec::with_capacity(sk.len() + wk.len());
                        ck.extend_from_slice(sk);
                        ck.extend_from_slice(wk);
                        let mut cv = Vec::with_capacity(sv.len() + wv.len());
                        cv.extend_from_slice(sv);
                        cv.extend_from_slice(wv);
                        (ck, cv)
                    })
                } else {
                    None
                };
                let (full_k, full_v) = if reads_shared {
                    match &combined {
                        Some((ck, cv)) => (ck.as_slice(), cv.as_slice()),
                        None => cache.layers[cache_idx].get(),
                    }
                } else if is_shared {
                    let kv_source =
                        Self::kv_shared_source_layer(layer_idx, first_shared_layer, &self.layers);
                    let kv_source = self.visit_cache_index(visit, kv_source);
                    if let Some(source_kv) = cache.layers.get(kv_source) {
                        source_kv.get()
                    } else {
                        cache.layers[cache_idx].get()
                    }
                } else {
                    cache.layers[cache_idx].get()
                };
                let _total_seq = full_k.len() / kv_dim;

                // Attention: Q[1, heads, head_dim] × K[total_seq, kv_heads, head_dim]
                let kv_len = full_k.len() / kv_dim;
                let attn_out = layer.cpu_attention_packed_parallel(
                    &q,
                    full_k,
                    full_v,
                    1,
                    kv_len,
                    layer.num_heads,
                    layer.num_kv_heads,
                    layer.head_dim,
                    q_dim,
                    kv_dim,
                );

                // Post-attention norm + residual
                let attn_out = layer.post_attn_norm.forward_single(&attn_out);
                for i in 0..hd {
                    hidden[i] = residual[i] + attn_out[i];
                }

                // === FFN for single token (parallel) ===
                layer.forward_ffn_parallel(&mut hidden, ple_input.as_ref().map(|p| p.as_slice()));

                // Block tracking: extend every block's running sum with this
                // position's layer output, then apply causal inter-block attention
                // at a boundary.
                if has_blocks {
                    let bi = block_index_of_layer(boundaries, layer_idx);
                    let entry = bi + 1;
                    for d in 0..hd {
                        token_contrib[entry][d] += hidden[d];
                        cur[entry][d] += hidden[d];
                    }

                    if self.is_block_boundary(layer_idx) {
                        let means = running_means(&cur, entry, cache.block_token_count, lpb);
                        let inter_out = self.inter_block_attention_single(&hidden, &means);
                        for d in 0..hd {
                            hidden[d] += inter_out[d];
                        }
                    }
                }
            }

            if has_blocks {
                new_snapshots.push(cur);
            }

            // ACT step for the new position: blend this visit's output and
            // halt once the cumulative mass crosses the threshold.
            if let (Some((_, head)), Some(t), Some(state)) =
                (halting, halting_pos, cache.halting.as_mut())
            {
                if !state.halted[t] {
                    let last_visit = visit + 1 == max_visits;
                    let p = head.probability(&hidden);
                    let (w, _) =
                        state.record_visit(t, p, visit, last_visit, min_visits, halt_threshold);
                    for d in 0..hd {
                        blend[d] += w * hidden[d];
                    }
                }
            } else if blend_visits.is_some() {
                // Uniform-blend control arm: equal weight per visit.
                let w = 1.0 / max_visits as f32;
                for d in 0..hd {
                    blend[d] += w * hidden[d];
                }
            }
        }

        if has_blocks {
            // A skipped visit leaves no snapshot; decode extends the last one,
            // so pad rather than truncate the visit-major view.
            if let Some(last) = new_snapshots.last().cloned() {
                while new_snapshots.len() < max_visits {
                    new_snapshots.push(last.clone());
                }
            }
            // Advance every visit's prefix snapshot by this token.
            cache.block_reps = new_snapshots;
        }

        if halting.is_some() || blend_visits.is_some() {
            hidden = blend;
        }

        // 4. Final norm + LM head
        hidden = crate::model::model_mapper::rms_norm(&hidden, &self.final_norm, hd, 1e-6);
        let mut logits = self.head_logits(&hidden, 1);
        if let Some(cap) = self.final_logit_softcapping {
            for l in logits.iter_mut() {
                *l = (*l / cap).tanh() * cap;
            }
        }
        Ok(logits)
    }
    /// Embedding, norms, attention scores, RoPE stay on CPU (cheap ops).
    /// Q/K/V/O projections, FFN gate/up/down, MoE experts, LM head go to GPU.
    /// GPU ternary matmul helper: uses WGSL kernel with packed ternary weights.
    /// Falls back to CPU if GPU fails or buffer too large.
    fn gpu_ternary_mm(
        gpu: &crate::model::gpu_forward::GpuMatmulAccelerator,
        packed: &[u32],
        scales: &[f32],
        input: &[f32],
        seq: usize,
        in_cols: usize,
        out_rows: usize,
    ) -> Vec<f32> {
        match gpu.gpu_ternary_matmul(packed, scales, input, seq, in_cols, out_rows) {
            Ok(result) => result,
            Err(_) => {
                // CPU fallback: unpack ternary and matmul
                let mut result = vec![0.0f32; seq * out_rows];
                let cols_packed = (in_cols + 15) / 16;
                for t in 0..seq {
                    for row in 0..out_rows {
                        let mut sum = 0.0f32;
                        for c in 0..cols_packed {
                            let packed = packed[row * cols_packed + c];
                            for bit in 0..16u32 {
                                let col = c * 16 + bit as usize;
                                if col >= in_cols {
                                    break;
                                }
                                let code = (packed >> (bit * 2)) & 3;
                                let val = input[t * in_cols + col];
                                match code {
                                    0 => sum -= val,
                                    2 => sum += val,
                                    _ => {}
                                }
                            }
                        }
                        result[t * out_rows + row] = sum * scales[row];
                    }
                }
                result
            }
        }
    }

    /// GPU forward using ternary matmul kernels.
    ///
    /// Key difference from old forward_gpu: uses packed ternary weights directly
    /// on GPU instead of dequantizing to FP32 every call.
    pub fn forward_gpu(
        &self,
        token_ids: &[u32],
        gpu: &crate::model::gpu_forward::GpuMatmulAccelerator,
        _dispatch: &crate::device::DispatchPlan,
    ) -> Vec<f32> {
        if self.has_nonuniform_loop_scope() {
            panic!(
                "{}: per-group loop scopes (layers with different visit counts) are \
                 CPU-only for now; the GPU forward runs a uniform visit count",
                "CpuBlockAttnResModel::forward_gpu"
            );
        }
        let seq = token_ids.len();
        let hd = self.hidden_dim;

        // 1. Embedding (CPU — just a lookup)
        let mut hidden = vec![0.0f32; seq * hd];
        for (t, &tid) in token_ids.iter().enumerate() {
            let id = tid as usize;
            if id * hd + hd <= self.embed_tokens.len() {
                for d in 0..hd {
                    hidden[t * hd + d] = self.embed_tokens[id * hd + d];
                }
            }
        }
        let scale = (hd as f32).sqrt();
        for h in hidden.iter_mut() {
            *h *= scale;
        }

        // 2. PLE
        let ple_dim = self.hidden_size_per_layer_input;
        let ple_precomputed = self.precompute_ple(&hidden, token_ids, seq, hd, ple_dim);

        // 3. Per-layer transformer
        let first_shared_layer = self.num_layers.saturating_sub(self.num_kv_shared_layers);
        let mut shared_kv: std::collections::HashMap<usize, (Vec<f32>, Vec<f32>)> =
            std::collections::HashMap::new();
        let boundaries = &self.block_config.boundary_layers;
        let has_blocks = !boundaries.is_empty();
        let lpb = self.block_config.layers_per_block.max(1);
        let num_entries = boundaries.len() + 1;
        let mut prefix_sums: Vec<Vec<f32>> = if has_blocks {
            vec![vec![0.0f32; seq * hd]; num_entries]
        } else {
            Vec::new()
        };
        if has_blocks {
            prefix_sums[0] = embedding_prefix(&hidden, seq, hd);
        }

        for _visit in 0..self.max_layer_visits() {
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                let ple_slice = ple_precomputed.as_ref().map(|pre| {
                    let mut slice = vec![0.0f32; seq * ple_dim];
                    for t in 0..seq {
                        let src = t * self.num_layers * ple_dim + layer_idx * ple_dim;
                        let dst = t * ple_dim;
                        for d in 0..ple_dim {
                            slice[dst + d] = pre[src + d];
                        }
                    }
                    slice
                });

                let (kv, should_store) = if layer_idx >= first_shared_layer
                    && first_shared_layer > 0
                    && layer.kv_shared
                {
                    let kv_source =
                        Self::kv_shared_source_layer(layer_idx, first_shared_layer, &self.layers);
                    if let Some((sk, sv)) = shared_kv.get(&kv_source) {
                        (Some((sk.as_slice(), sv.as_slice())), false)
                    } else {
                        (None, false)
                    }
                } else {
                    (None, true)
                };

                // === Attention ===
                let residual = hidden.clone();
                let normed = layer.attn_norm.forward(&hidden);
                let lora_m = self.lora_manager.as_ref();

                // Q projection via GPU ternary matmul
                let (q_packed, q_scales) = layer.q_proj.gpu_packed();
                let mut q = Self::gpu_ternary_mm(
                    gpu,
                    &q_packed,
                    &q_scales,
                    &normed,
                    seq,
                    hd,
                    layer.q_proj.out_features(),
                );
                if let Some(ref lora_m) = lora_m {
                    if let Some(lora_out) = lora_m.forward(layer_idx, "q_proj", &normed, seq) {
                        for (i, v) in lora_out.iter().enumerate() {
                            q[i] += v;
                        }
                    }
                }
                q = crate::model::model_mapper::per_head_rms_norm(
                    &q,
                    layer.q_norm.weight(),
                    seq,
                    layer.num_heads,
                    layer.head_dim,
                );
                apply_rope(
                    &mut q,
                    seq,
                    layer.num_heads,
                    layer.head_dim,
                    0,
                    layer.rope_theta,
                    layer.partial_rotary_factor,
                );

                // K/V via GPU ternary matmul
                let (k, v) = match kv {
                    Some((sk, sv)) => (sk.to_vec(), sv.to_vec()),
                    None => {
                        let (k_packed, k_scales) = layer.k_proj.gpu_packed();
                        let (v_packed, v_scales) = layer.v_proj.gpu_packed();
                        let mut k = Self::gpu_ternary_mm(
                            gpu,
                            &k_packed,
                            &k_scales,
                            &normed,
                            seq,
                            hd,
                            layer.k_proj.out_features(),
                        );
                        let mut v_raw = Self::gpu_ternary_mm(
                            gpu,
                            &v_packed,
                            &v_scales,
                            &normed,
                            seq,
                            hd,
                            layer.v_proj.out_features(),
                        );
                        if let Some(ref lora_m) = lora_m {
                            if let Some(lora_out) =
                                lora_m.forward(layer_idx, "v_proj", &normed, seq)
                            {
                                for (i, l) in v_raw.iter_mut().enumerate() {
                                    *l += lora_out[i];
                                }
                            }
                        }
                        k = crate::model::model_mapper::per_head_rms_norm(
                            &k,
                            layer.k_norm.weight(),
                            seq,
                            layer.num_kv_heads,
                            layer.head_dim,
                        );
                        let v = crate::model::model_mapper::per_head_rms_norm_no_scale(
                            &v_raw,
                            seq,
                            layer.num_kv_heads,
                            layer.head_dim,
                        );
                        apply_rope_gqa(
                            &mut k,
                            seq,
                            layer.num_kv_heads,
                            layer.head_dim,
                            0,
                            layer.rope_theta,
                            layer.partial_rotary_factor,
                        );
                        (k, v)
                    }
                };

                // Attention (CPU — small matrices)
                let attn_raw = layer.cpu_attention_raw(
                    &q,
                    &k,
                    &v,
                    seq,
                    layer.num_heads,
                    layer.num_kv_heads,
                    layer.head_dim,
                    layer.q_proj.out_features(),
                    layer.v_proj.out_features(),
                );
                // O projection via GPU ternary matmul
                let (o_packed, o_scales) = layer.out_proj.gpu_packed();
                let mut attn_out = Self::gpu_ternary_mm(
                    gpu,
                    &o_packed,
                    &o_scales,
                    &attn_raw,
                    seq,
                    layer.q_proj.out_features(),
                    layer.out_proj.out_features(),
                );
                if let Some(ref lora_m) = lora_m {
                    if let Some(lora_out) = lora_m.forward(layer_idx, "o_proj", &attn_raw, seq) {
                        for (i, l) in attn_out.iter_mut().enumerate() {
                            *l += lora_out[i];
                        }
                    }
                }
                let attn_out = layer.post_attn_norm.forward(&attn_out);
                for i in 0..hidden.len() {
                    hidden[i] = residual[i] + attn_out[i];
                }

                if should_store && first_shared_layer > 0 && !k.is_empty() {
                    shared_kv.insert(layer_idx, (k, v));
                }

                // === FFN / MoE ===
                let ffn_residual = hidden.clone();
                let normed2 = layer.pre_ffn_norm.forward(&hidden);

                if let Some(ref moe) = layer.moe {
                    // Router (CPU — small)
                    let mut router_out = vec![0.0f32; seq * moe.num_experts];
                    for t in 0..seq {
                        for e in 0..moe.num_experts {
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += normed2[t * hd + d] * moe.gate_weights[e * hd + d];
                            }
                            router_out[t * moe.num_experts + e] = dot;
                        }
                    }
                    let mut expert_outputs = vec![0.0f32; seq * hd];
                    for t in 0..seq {
                        let r_off = t * moe.num_experts;
                        let max_r = (0..moe.num_experts)
                            .map(|e| router_out[r_off + e])
                            .fold(f32::NEG_INFINITY, f32::max);
                        let mut sum_e = 0.0f32;
                        for e in 0..moe.num_experts {
                            router_out[r_off + e] = (router_out[r_off + e] - max_r).exp();
                            sum_e += router_out[r_off + e];
                        }
                        for e in 0..moe.num_experts {
                            router_out[r_off + e] /= sum_e;
                        }
                        let mut indices: Vec<usize> = (0..moe.num_experts).collect();
                        indices.sort_by(|&a, &b| {
                            router_out[r_off + b]
                                .partial_cmp(&router_out[r_off + a])
                                .unwrap()
                        });
                        let top_k_sum: f32 = indices[..moe.top_k]
                            .iter()
                            .map(|&e| router_out[r_off + e])
                            .sum();
                        for &ei in &indices[..moe.top_k] {
                            let w = router_out[r_off + ei] / top_k_sum;
                            let input_t = &normed2[t * hd..(t + 1) * hd];
                            // Expert via GPU ternary matmul
                            let (g_packed, g_scales) = moe.expert_gate[ei].gpu_packed();
                            let (u_packed, u_scales) = moe.expert_up[ei].gpu_packed();
                            let (d_packed, d_scales) = moe.expert_down[ei].gpu_packed();
                            let gated = Self::gpu_ternary_mm(
                                gpu,
                                &g_packed,
                                &g_scales,
                                input_t,
                                1,
                                hd,
                                moe.intermediate_dim,
                            );
                            let upped = Self::gpu_ternary_mm(
                                gpu,
                                &u_packed,
                                &u_scales,
                                input_t,
                                1,
                                hd,
                                moe.intermediate_dim,
                            );
                            let gated: Vec<f32> = if moe.use_gelu {
                                gated
                                    .iter()
                                    .map(|&x| crate::model::model_mapper::gelu_tanh(x))
                                    .collect()
                            } else {
                                gated.iter().map(|&x| x / (1.0 + (-x).exp())).collect()
                            };
                            let combined: Vec<f32> = gated
                                .iter()
                                .zip(upped.iter())
                                .map(|(&g, &u)| g * u)
                                .collect();
                            let down = Self::gpu_ternary_mm(
                                gpu,
                                &d_packed,
                                &d_scales,
                                &combined,
                                1,
                                moe.intermediate_dim,
                                hd,
                            );
                            for d in 0..hd {
                                expert_outputs[t * hd + d] += w * down[d];
                            }
                        }
                    }
                    let normed_ffn = layer.post_ffn_norm.forward(&expert_outputs);
                    for i in 0..hidden.len() {
                        hidden[i] = ffn_residual[i] + normed_ffn[i] * layer.layer_scalar;
                    }
                } else if let (Some(gate), Some(up), Some(down)) =
                    (&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down)
                {
                    let id = layer.intermediate_dim;
                    let (g_packed, g_scales) = gate.gpu_packed();
                    let (u_packed, u_scales) = up.gpu_packed();
                    let (d_packed, d_scales) = down.gpu_packed();
                    let gated =
                        Self::gpu_ternary_mm(gpu, &g_packed, &g_scales, &normed2, seq, hd, id);
                    let upped =
                        Self::gpu_ternary_mm(gpu, &u_packed, &u_scales, &normed2, seq, hd, id);
                    let gated: Vec<f32> = if layer.use_gelu {
                        gated
                            .iter()
                            .map(|&x| crate::model::model_mapper::gelu_tanh(x))
                            .collect()
                    } else {
                        gated.iter().map(|&x| x / (1.0 + (-x).exp())).collect()
                    };
                    let combined: Vec<f32> = gated
                        .iter()
                        .zip(upped.iter())
                        .map(|(&g, &u)| g * u)
                        .collect();
                    let ffn_out =
                        Self::gpu_ternary_mm(gpu, &d_packed, &d_scales, &combined, seq, id, hd);
                    let normed_ffn = layer.post_ffn_norm.forward(&ffn_out);
                    for i in 0..hidden.len() {
                        hidden[i] = ffn_residual[i] + normed_ffn[i] * layer.layer_scalar;
                    }
                }

                // PLE residual
                if let Some(ref ple_s) = ple_slice {
                    if let (Some(ref gate), Some(ref proj), Some(ref norm)) = (
                        &layer.ple_input_gate,
                        &layer.ple_projection,
                        &layer.ple_post_norm,
                    ) {
                        let ple_dim = ple_s.len() / seq;
                        let (pg_packed, pg_scales) = gate.gpu_packed();
                        let (pp_packed, pp_scales) = proj.gpu_packed();
                        let gate_out = Self::gpu_ternary_mm(
                            gpu, &pg_packed, &pg_scales, &hidden, seq, hd, ple_dim,
                        );
                        let gate_gelu: Vec<f32> = gate_out
                            .iter()
                            .map(|&x| crate::model::model_mapper::gelu_tanh(x))
                            .collect();
                        let mut gated = vec![0.0f32; seq * ple_dim];
                        for i in 0..seq * ple_dim {
                            gated[i] = gate_gelu[i] * ple_s[i];
                        }
                        let proj_out = Self::gpu_ternary_mm(
                            gpu, &pp_packed, &pp_scales, &gated, seq, ple_dim, hd,
                        );
                        let ple_final = norm.forward(&proj_out);
                        for i in 0..hidden.len() {
                            hidden[i] += ple_final[i];
                        }
                    }
                }

                if has_blocks {
                    let bi = block_index_of_layer(boundaries, layer_idx);
                    add_layer_prefix(&mut prefix_sums[bi + 1], &hidden, seq, hd);
                    if self.is_block_boundary(layer_idx) {
                        let means = prefix_means(&prefix_sums, bi + 1, seq, hd, lpb);
                        let inter_out = self.inter_block_attention(&hidden, &means, seq);
                        for i in 0..seq * hd {
                            hidden[i] += inter_out[i];
                        }
                    }
                }
            }
        }

        // 4. Final norm + LM head (CPU — too large for GPU buffer)
        hidden = crate::model::model_mapper::rms_norm(&hidden, &self.final_norm, hd, 1e-6);
        let mut logits = self.head_logits(&hidden, seq);
        if let Some(cap) = self.final_logit_softcapping {
            for l in logits.iter_mut() {
                *l = (*l / cap).tanh() * cap;
            }
        }
        logits
    }

    /// Forward pass that also collects MoE routing data for loss/gradient computation.
    /// Returns (logits, routing_data_per_moe_layer).
    ///
    /// This is the ONLY forward that should be used during distillation training.
    /// It separates attention from FFN internally so routing is collected inline
    /// — no extra forward pass, no redundant computation.
    pub fn forward_with_routing(
        &self,
        token_ids: &[u32],
    ) -> (Vec<f32>, Vec<crate::model::cpu_moe::MoERoutingData>) {
        let seq = token_ids.len();
        let hd = self.hidden_dim;
        let vs = self.vocab_size;

        // 1. Embedding (Gemma scales by sqrt(hidden_dim))
        let mut hidden = vec![0.0f32; seq * hd];
        for (t, &tid) in token_ids.iter().enumerate() {
            let id = tid as usize;
            if id * hd + hd <= self.embed_tokens.len() {
                for d in 0..hd {
                    hidden[t * hd + d] = self.embed_tokens[id * hd + d];
                }
            }
        }
        let scale = (hd as f32).sqrt();
        for h in hidden.iter_mut() {
            *h *= scale;
        }

        // 2. Pre-compute PLE inputs
        let ple_dim = self.hidden_size_per_layer_input;
        let ple_precomputed = self.precompute_ple(&hidden, token_ids, seq, hd, ple_dim);

        // 3. Per-layer transformer — attention + FFN separated for routing collection
        let first_shared_layer = self.num_layers.saturating_sub(self.num_kv_shared_layers);
        let mut shared_kv: std::collections::HashMap<usize, (Vec<f32>, Vec<f32>)> =
            std::collections::HashMap::new();
        let boundaries = &self.block_config.boundary_layers;
        let has_blocks = !boundaries.is_empty();
        let lpb = self.block_config.layers_per_block.max(1);
        let num_entries = boundaries.len() + 1;
        let mut prefix_sums: Vec<Vec<f32>> = if has_blocks {
            vec![vec![0.0f32; seq * hd]; num_entries]
        } else {
            Vec::new()
        };
        if has_blocks {
            prefix_sums[0] = embedding_prefix(&hidden, seq, hd);
        }

        let mut routing_data = Vec::new();

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let ple_slice = ple_precomputed.as_ref().map(|pre| {
                let mut slice = vec![0.0f32; seq * ple_dim];
                for t in 0..seq {
                    let src = t * self.num_layers * ple_dim + layer_idx * ple_dim;
                    let dst = t * ple_dim;
                    for d in 0..ple_dim {
                        slice[dst + d] = pre[src + d];
                    }
                }
                slice
            });

            let (kv, should_store) =
                if layer_idx >= first_shared_layer && first_shared_layer > 0 && layer.kv_shared {
                    let kv_source =
                        Self::kv_shared_source_layer(layer_idx, first_shared_layer, &self.layers);
                    if let Some((sk, sv)) = shared_kv.get(&kv_source) {
                        (Some((sk.as_slice(), sv.as_slice())), false)
                    } else {
                        (None, false)
                    }
                } else {
                    (None, true)
                };

            // === Attention (always CPU) ===
            let lora_m = self.lora_manager.as_ref();
            let residual = hidden.clone();
            let normed = layer.attn_norm.forward(&hidden);

            let nh = layer.num_heads;
            let nkv = layer.num_kv_heads;
            let head_d = layer.head_dim;
            let q_dim = nh * head_d;
            let kv_dim_out = nkv * head_d;

            // Q + LoRA
            let mut q = layer.q_proj.forward(&normed, seq);
            if let Some(ref lm) = lora_m {
                if let Some(lo) = lm.forward(layer_idx, "q_proj", &normed, seq) {
                    for (i, v) in lo.iter().enumerate() {
                        q[i] += v;
                    }
                }
            }
            q = crate::model::model_mapper::per_head_rms_norm(
                &q,
                layer.q_norm.weight(),
                seq,
                nh,
                head_d,
            );
            apply_rope(
                &mut q,
                seq,
                nh,
                head_d,
                0,
                layer.rope_theta,
                layer.partial_rotary_factor,
            );

            // K/V + LoRA
            let (k, v) = match kv {
                Some((sk, sv)) => (sk.to_vec(), sv.to_vec()),
                None => {
                    let mut k = layer.k_proj.forward(&normed, seq);
                    if let Some(ref lm) = lora_m {
                        if let Some(lo) = lm.forward(layer_idx, "k_proj", &normed, seq) {
                            for (i, l) in lo.iter().enumerate() {
                                k[i] += l;
                            }
                        }
                    }
                    let mut v_raw = layer.v_proj.forward(&normed, seq);
                    if let Some(ref lm) = lora_m {
                        if let Some(lo) = lm.forward(layer_idx, "v_proj", &normed, seq) {
                            for (i, l) in lo.iter().enumerate() {
                                v_raw[i] += l;
                            }
                        }
                    }
                    k = crate::model::model_mapper::per_head_rms_norm(
                        &k,
                        layer.k_norm.weight(),
                        seq,
                        nkv,
                        head_d,
                    );
                    let v = crate::model::model_mapper::per_head_rms_norm_no_scale(
                        &v_raw, seq, nkv, head_d,
                    );
                    apply_rope_gqa(
                        &mut k,
                        seq,
                        nkv,
                        head_d,
                        0,
                        layer.rope_theta,
                        layer.partial_rotary_factor,
                    );
                    (k, v)
                }
            };

            // Attention scores (CPU — O(seq²) but small per-head dim)
            // Raw attention (before out_proj) — LoRA on O needs same input as base weight
            let attn_raw =
                layer.cpu_attention_raw(&q, &k, &v, seq, nh, nkv, head_d, q_dim, kv_dim_out);
            let mut attn_out = layer.out_proj.forward(&attn_raw, seq);
            // LoRA on O projection
            if let Some(ref lm) = lora_m {
                if let Some(lo) = lm.forward(layer_idx, "o_proj", &attn_raw, seq) {
                    for (i, l) in lo.iter().enumerate() {
                        attn_out[i] += l;
                    }
                }
            }
            let attn_out = layer.post_attn_norm.forward(&attn_out);
            for i in 0..hidden.len() {
                hidden[i] = residual[i] + attn_out[i];
            }

            // Store K/V for sharing
            if should_store && first_shared_layer > 0 && !k.is_empty() {
                shared_kv.insert(layer_idx, (k, v));
            }

            // === FFN with routing collection ===
            layer.forward_ffn_with_routing(
                &mut hidden,
                ple_slice.as_ref().map(|s| s.as_slice()),
                Some(&mut routing_data),
                layer_idx,
                self.lora_manager.as_ref(),
            );

            // Block boundary
            if has_blocks {
                let bi = block_index_of_layer(boundaries, layer_idx);
                add_layer_prefix(&mut prefix_sums[bi + 1], &hidden, seq, hd);
                if self.is_block_boundary(layer_idx) {
                    let means = prefix_means(&prefix_sums, bi + 1, seq, hd, lpb);
                    let inter_out = self.inter_block_attention(&hidden, &means, seq);
                    for i in 0..seq * hd {
                        hidden[i] += inter_out[i];
                    }
                }
            }
        }

        // 4. Final norm + LM head
        hidden = crate::model::model_mapper::rms_norm(&hidden, &self.final_norm, hd, 1e-6);
        let mut logits = crate::model::model_mapper::matmul(&hidden, &self.lm_head, seq, hd, vs);
        if let Some(cap) = self.final_logit_softcapping {
            for l in logits.iter_mut() {
                *l = (*l / cap).tanh() * cap;
            }
        }

        (logits, routing_data)
    }

    /// Forward pass returning per-layer hidden states for distillation.
    /// Returns Vec where [0] = post-embedding, [1] = post-layer0, etc.
    pub fn forward_with_hidden_states(&self, token_ids: &[u32]) -> Vec<Vec<f32>> {
        let seq = token_ids.len();
        let hd = self.hidden_dim;
        let mut states = Vec::new();

        // Embedding
        let mut hidden = vec![0.0f32; seq * hd];
        for (t, &tid) in token_ids.iter().enumerate() {
            let id = tid as usize;
            if id * hd + hd <= self.embed_tokens.len() {
                for d in 0..hd {
                    hidden[t * hd + d] = self.embed_tokens[id * hd + d];
                }
            }
        }
        let scale = (hd as f32).sqrt();
        for h in hidden.iter_mut() {
            *h *= scale;
        }
        states.push(hidden.clone());

        // PLE pre-compute
        let ple_dim = self.hidden_size_per_layer_input;
        let ple_precomputed = self.precompute_ple(&hidden, token_ids, seq, hd, ple_dim);

        // Layers
        let first_shared_layer = self.num_layers.saturating_sub(self.num_kv_shared_layers);
        let mut shared_kv: std::collections::HashMap<usize, (Vec<f32>, Vec<f32>)> =
            std::collections::HashMap::new();

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let ple_slice = ple_precomputed.as_ref().map(|pre| {
                let mut slice = vec![0.0f32; seq * ple_dim];
                for t in 0..seq {
                    let src = t * self.num_layers * ple_dim + layer_idx * ple_dim;
                    let dst = t * ple_dim;
                    for d in 0..ple_dim {
                        slice[dst + d] = pre[src + d];
                    }
                }
                slice
            });

            let (kv, should_store) =
                if layer_idx >= first_shared_layer && first_shared_layer > 0 && layer.kv_shared {
                    let kv_source =
                        Self::kv_shared_source_layer(layer_idx, first_shared_layer, &self.layers);
                    if let Some((sk, sv)) = shared_kv.get(&kv_source) {
                        (Some((sk.as_slice(), sv.as_slice())), false)
                    } else {
                        (None, false)
                    }
                } else {
                    (None, true)
                };

            let (k_states, v_states) =
                layer.forward_full(&mut hidden, ple_slice.as_ref().map(|s| s.as_slice()), kv);

            if should_store && first_shared_layer > 0 && !k_states.is_empty() {
                shared_kv.insert(layer_idx, (k_states, v_states));
            }

            states.push(hidden.clone());
        }

        states
    }

    /// Pre-compute PLE inputs from initial hidden state (matches llama.cpp).
    pub fn precompute_ple(
        &self,
        hidden: &[f32],
        token_ids: &[u32],
        seq: usize,
        hd: usize,
        ple_dim: usize,
    ) -> Option<Vec<f32>> {
        if ple_dim == 0 || self.ple_model_projection.is_none() || self.ple_projection_norm.is_none()
        {
            return None;
        }

        let model_proj = self.ple_model_projection.as_ref().unwrap();
        let proj_norm = self.ple_projection_norm.as_ref().unwrap();
        let ple_total = ple_dim * self.num_layers;

        // 1. Context projection scaled by 1/sqrt(hd)
        let model_proj_scale = (hd as f32).sqrt().recip();
        let ple_all = matmul(hidden, model_proj, seq, hd, ple_total);

        // Reshape and scale
        let mut ple_projected = vec![0.0f32; seq * self.num_layers * ple_dim];
        for t in 0..seq {
            for l in 0..self.num_layers {
                for d in 0..ple_dim {
                    let src = t * ple_total + l * ple_dim + d;
                    let dst = t * self.num_layers * ple_dim + l * ple_dim + d;
                    ple_projected[dst] = ple_all[src] * model_proj_scale;
                }
            }
        }

        // 2. Per-layer RMS norm
        let mut ple_normed = vec![0.0f32; ple_projected.len()];
        for t in 0..seq {
            for l in 0..self.num_layers {
                let base = t * self.num_layers * ple_dim + l * ple_dim;
                let slice = &ple_projected[base..base + ple_dim];
                let normed = rms_norm(slice, proj_norm, ple_dim, 1e-6);
                ple_normed[base..base + ple_dim].copy_from_slice(&normed);
            }
        }

        // 3. Add token embeddings scaled by sqrt(ple_dim)
        let tok_scale = (ple_dim as f32).sqrt();
        if let Some(ref token_embs) = self.embed_tokens_per_layer {
            for t in 0..seq {
                let tok_id = token_ids[t] as usize;
                for l in 0..self.num_layers {
                    let dst = t * self.num_layers * ple_dim + l * ple_dim;
                    let src = tok_id * ple_total + l * ple_dim;
                    for d in 0..ple_dim {
                        ple_normed[dst + d] += token_embs[src + d] * tok_scale;
                    }
                }
            }
        }

        // 4. 1/sqrt(2) scale
        let combined_scale = (2.0f32).sqrt().recip();
        for v in ple_normed.iter_mut() {
            *v *= combined_scale;
        }

        Some(ple_normed)
    }

    /// Find KV sharing source: last non-shared layer of same type.
    pub fn kv_shared_source_layer(
        layer_idx: usize,
        first_shared: usize,
        layers: &[CpuBlockAttnResLayer],
    ) -> usize {
        let my_rope = layers
            .get(layer_idx)
            .map(|l| l.rope_theta)
            .unwrap_or(10000.0);
        layers[..first_shared]
            .iter()
            .enumerate()
            .rev()
            .find(|(_, l)| (l.rope_theta - my_rope).abs() < 1.0)
            .map(|(i, _)| i)
            .unwrap_or(first_shared.saturating_sub(1))
    }
}

// ---------------------------------------------------------------------------
// Inter-Block Attention
// ---------------------------------------------------------------------------

/// Zero-based block index of `layer_idx`: the number of block boundaries that
/// are strictly before it. Layers `0..=boundary[0]` are block 0, layers
/// `boundary[0]+1..=boundary[1]` are block 1, and so on.
pub(crate) fn block_index_of_layer(boundaries: &[usize], layer_idx: usize) -> usize {
    boundaries.iter().filter(|&&b| b < layer_idx).count()
}

/// Add one layer's per-position prefix sums into a block accumulator.
///
/// `acc` is `[seq, hidden]`; after the call `acc[t]` contains the previous
/// value plus `sum_{s <= t} hidden[s]`.
pub(crate) fn add_layer_prefix(acc: &mut [f32], hidden: &[f32], seq: usize, hd: usize) {
    let mut run = vec![0.0f32; hd];
    for t in 0..seq {
        for d in 0..hd {
            run[d] += hidden[t * hd + d];
        }
        for d in 0..hd {
            acc[t * hd + d] += run[d];
        }
    }
}

/// Per-position prefix sums of the initial embeddings: `acc[t] = sum_{s <= t} embed[s]`.
pub(crate) fn embedding_prefix(hidden: &[f32], seq: usize, hd: usize) -> Vec<f32> {
    let mut acc = vec![0.0f32; seq * hd];
    let mut run = vec![0.0f32; hd];
    for t in 0..seq {
        for d in 0..hd {
            run[d] += hidden[t * hd + d];
        }
        acc[t * hd..(t + 1) * hd].copy_from_slice(&run);
    }
    acc
}

/// Turn per-position prefix sums into per-position causal means for entries
/// `0..=last_entry`. Entry 0 divides by `t + 1`; every block entry divides by
/// `(t + 1) * layers_per_block`.
pub(crate) fn prefix_means(
    prefix_sums: &[Vec<f32>],
    last_entry: usize,
    seq: usize,
    hd: usize,
    layers_per_block: usize,
) -> Vec<Vec<f32>> {
    let lpb = layers_per_block.max(1) as f32;
    (0..=last_entry)
        .map(|e| {
            let div = if e == 0 { 1.0 } else { lpb };
            let mut means = vec![0.0f32; seq * hd];
            for t in 0..seq {
                let denom = (t + 1) as f32 * div;
                for d in 0..hd {
                    means[t * hd + d] = prefix_sums[e][t * hd + d] / denom;
                }
            }
            means
        })
        .collect()
}

/// Turn running sums (one `[hidden]` vector per entry, accumulated over all
/// processed positions) into the causal means for the *current* position.
pub(crate) fn running_means(
    block_sums: &[Vec<f32>],
    last_entry: usize,
    count: usize,
    layers_per_block: usize,
) -> Vec<Vec<f32>> {
    let count = count.max(1) as f32;
    let lpb = layers_per_block.max(1) as f32;
    (0..=last_entry)
        .map(|e| {
            let denom = count * if e == 0 { 1.0 } else { lpb };
            block_sums[e].iter().map(|v| v / denom).collect()
        })
        .collect()
}

impl CpuBlockAttnResModel {
    /// Start (or extend) the causal block state for one decode position.
    ///
    /// Adds the new token's embedding to entry 0 of every visit snapshot and
    /// increments the processed position count. Per-layer outputs are added by
    /// the caller with [`block_index_of_layer`].
    fn begin_decode_block_state(
        &self,
        cache: &mut crate::inference::student_kv_cache::ModelKVCache,
        embedding: &[f32],
        num_visits: usize,
    ) {
        let boundaries = &self.block_config.boundary_layers;
        if boundaries.is_empty() {
            return;
        }
        let hd = self.hidden_dim;
        let num_entries = boundaries.len() + 1;
        // The visits this decode step will actually run, not `self.visits`: a
        // halting prefill may have used `effective_max_visits` and a blend
        // prefill `visits`, and validating against `self.visits` would discard
        // the prefill's block state and reset it to zeros.
        let num_visits = num_visits.max(1);
        let valid = cache.block_reps.len() == num_visits
            && cache
                .block_reps
                .first()
                .is_some_and(|visit| visit.len() == num_entries);
        if !valid {
            cache.block_reps = vec![vec![vec![0.0f32; hd]; num_entries]; num_visits];
        }
        cache.block_token_count += 1;
        for visit in cache.block_reps.iter_mut() {
            for d in 0..hd {
                visit[0][d] += embedding[d];
            }
        }
    }

    /// Inter-block attention over a full sequence, with causal prefix-mean keys.
    ///
    /// `hidden` is `[seq, hidden_dim]` (the query for position `t` is
    /// `hidden[t]`). `block_reps[e]` is `[seq, hidden_dim]`, where row `t` is
    /// entry `e`'s causal mean at position `t` (see the module docs). The
    /// result is `[seq, hidden_dim]`, the residual to add at each position.
    pub fn inter_block_attention(
        &self,
        hidden: &[f32],          // [seq, hidden_dim] current token states
        block_reps: &[Vec<f32>], // [num_entries][seq, hidden_dim] causal means
        seq: usize,
    ) -> Vec<f32> {
        let hd = self.hidden_dim;
        let num_entries = block_reps.len();
        let mut output = vec![0.0f32; seq * hd];
        if num_entries == 0 || seq == 0 {
            return output;
        }

        let norm_weights = &self.block_config.attn_res_norm;
        let scale = 1.0f32 / (hd as f32).sqrt();

        for t in 0..seq {
            let query = &hidden[t * hd..(t + 1) * hd];

            // key_e = rms_norm(block_reps[e][t], attn_res_norm)
            let mut keys = Vec::with_capacity(num_entries);
            for rep in block_reps {
                let row = &rep[t * hd..(t + 1) * hd];
                keys.push(rms_norm(row, norm_weights, hd, 1e-6));
            }

            // scores[e] = dot(query, key_e) * scale. Softmax over e.
            let mut max_score = f32::NEG_INFINITY;
            let mut scores = vec![0.0f32; num_entries];
            for (e, key) in keys.iter().enumerate() {
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += query[d] * key[d];
                }
                scores[e] = dot * scale;
                if scores[e] > max_score {
                    max_score = scores[e];
                }
            }
            let mut sum_exp = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max_score).exp();
                sum_exp += *s;
            }
            let inv = 1.0 / sum_exp;

            let out = &mut output[t * hd..(t + 1) * hd];
            for (e, key) in keys.iter().enumerate() {
                let w = scores[e] * inv;
                for d in 0..hd {
                    out[d] += w * key[d];
                }
            }
        }

        output
    }

    /// Inter-block attention for a single token (decode mode).
    ///
    /// `hidden` is `[hidden_dim]`; `block_reps[e]` is entry `e`'s causal mean
    /// at the current position, also `[hidden_dim]`.
    pub fn inter_block_attention_single(
        &self,
        hidden: &[f32], // [hidden_dim] single token
        block_reps: &[Vec<f32>],
    ) -> Vec<f32> {
        let hd = self.hidden_dim;
        let num_entries = block_reps.len();
        if num_entries == 0 {
            return vec![0.0; hd];
        }

        let norm_weights = &self.block_config.attn_res_norm;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut keys = Vec::with_capacity(num_entries);
        for rep in block_reps {
            keys.push(rms_norm(rep, norm_weights, hd, 1e-6));
        }

        let mut max_score = f32::NEG_INFINITY;
        let mut scores = vec![0.0f32; num_entries];
        for (e, key) in keys.iter().enumerate() {
            let mut dot = 0.0f32;
            for d in 0..hd {
                dot += hidden[d] * key[d];
            }
            scores[e] = dot * scale;
            if scores[e] > max_score {
                max_score = scores[e];
            }
        }
        let mut sum_exp = 0.0f32;
        for s in scores.iter_mut() {
            *s = (*s - max_score).exp();
            sum_exp += *s;
        }
        let inv = 1.0 / sum_exp;

        let mut output = vec![0.0f32; hd];
        for (e, key) in keys.iter().enumerate() {
            let w = scores[e] * inv;
            for d in 0..hd {
                output[d] += w * key[d];
            }
        }
        output
    }

    /// Attach LoRA adapters to targeted projections.
    /// Uses LoraManager.auto_populate() to create adapters for matching modules.
    pub fn attach_lora(&mut self, config: crate::training::lora::LoraConfig) {
        let mut manager = crate::training::lora::LoraManager::new(config);

        // Auto-populate adapters for each layer's target modules
        let attention_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "ple_gate"];
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // Attention + PLE targets
            for &module in &attention_targets {
                let (in_f, out_f) = match module {
                    "q_proj" => (layer.hidden_dim, layer.q_proj.out_features()),
                    "k_proj" => (layer.hidden_dim, layer.k_proj.out_features()),
                    "v_proj" => (layer.hidden_dim, layer.v_proj.out_features()),
                    "o_proj" => (layer.q_proj.out_features(), layer.out_proj.out_features()),
                    "ple_gate" => {
                        if let Some(ref gate) = layer.ple_input_gate {
                            (gate.in_features(), gate.out_features())
                        } else {
                            continue;
                        }
                    }
                    _ => continue,
                };
                if in_f == 0 || out_f == 0 {
                    tracing::debug!(
                        event = "lora_skip",
                        layer_idx,
                        module,
                        in_f,
                        out_f,
                        "Skipping LoRA adapter with zero dimensions"
                    );
                    continue;
                }
                manager.add_adapter(layer_idx, module, in_f, out_f);
            }

            // Expert FFN LoRA (rank 4 — lower than attention's rank 8 to save memory)
            if let Some(ref moe) = layer.moe {
                for e in 0..moe.num_experts {
                    let hd = layer.hidden_dim;
                    let id = moe.intermediate_dim;
                    // gate: [hd, id] — input=hd, output=id
                    manager.add_adapter(layer_idx, &format!("moe.expert.{}.gate", e), hd, id);
                    // up: [hd, id] — input=hd, output=id
                    manager.add_adapter(layer_idx, &format!("moe.expert.{}.up", e), hd, id);
                    // down: [id, hd] — input=id, output=hd
                    manager.add_adapter(layer_idx, &format!("moe.expert.{}.down", e), id, hd);
                }
            }
        }

        tracing::info!(
            event = "lora_attached",
            adapters = manager.num_adapters(),
            params = manager.total_params(),
            "LoRA adapters attached"
        );
        self.lora_manager = Some(manager);
    }

    /// Check if a layer is a block boundary (last layer of its block).
    pub fn is_block_boundary(&self, layer_idx: usize) -> bool {
        self.block_config.boundary_layers.contains(&layer_idx)
    }

    /// Merge LoRA adapters into ternary base weights.
    ///
    /// For each LoRA target: dequantize ternary → FP32, merge LoRA delta,
    /// re-quantize to ternary. After this, LoRA adapters can be removed
    /// and the model runs with merged weights at full decode speed.
    pub fn merge_lora(&mut self) {
        if self.lora_manager.is_none() {
            return;
        }
        let lora_m = self.lora_manager.as_ref().unwrap();

        for (layer_idx, module_name, lora_layer) in lora_m.adapters_iter() {
            let layer = match self.layers.get_mut(layer_idx) {
                Some(l) => l,
                None => continue,
            };

            match module_name {
                "q_proj" => merge_lora_into_linear(&mut layer.q_proj, lora_layer),
                "k_proj" => merge_lora_into_linear(&mut layer.k_proj, lora_layer),
                "v_proj" => merge_lora_into_linear(&mut layer.v_proj, lora_layer),
                "o_proj" => merge_lora_into_linear(&mut layer.out_proj, lora_layer),
                name if name.starts_with("moe.expert.") => {
                    // Parse "moe.expert.{e}.{gate|up|down}"
                    let parts: Vec<&str> = name.split('.').collect();
                    if parts.len() == 4 {
                        if let Ok(ei) = parts[2].parse::<usize>() {
                            if let Some(ref mut moe) = layer.moe {
                                match parts[3] {
                                    "gate" => {
                                        if let Some(expert) = moe.expert_gate.get_mut(ei) {
                                            merge_lora_into_expert(expert, lora_layer);
                                        }
                                    }
                                    "up" => {
                                        if let Some(expert) = moe.expert_up.get_mut(ei) {
                                            merge_lora_into_expert(expert, lora_layer);
                                        }
                                    }
                                    "down" => {
                                        if let Some(expert) = moe.expert_down.get_mut(ei) {
                                            merge_lora_into_expert(expert, lora_layer);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Drop LoRA manager after merge
        self.lora_manager = None;
    }

    /// Quantize all base weights to ternary for inference.
    ///
    /// Returns a `TernaryBlockAttnResModel` that uses ternary matmul
    /// (add/subtract only) for all base weight operations. LoRA adapters
    /// remain in FP32 and are added on top.
    ///
    /// This is the deployment path:
    /// 1. Train with LoRA on FP32 base
    /// 2. Merge LoRA into base (FP32)
    /// 3. Call `quantize_for_inference()` → ternary base + no LoRA
    /// 4. Deploy ~16× smaller model
    ///
    /// If `drop_unpacked` is true, only packed 2-bit weights are kept
    /// (minimum memory, packed-only forward path).
    pub fn quantize_for_inference(&self, drop_unpacked: bool) -> TernaryBlockAttnResModel {
        // The ternary format has no linear-attention state or gate tensors;
        // converting a hybrid model would silently produce a full-attention
        // artefact. Refuse by name, as the safetensors save and decode paths do.
        if self.attention != crate::model::linear_attention::AttentionPattern::Full {
            panic!(
                "CpuBlockAttnResModel::quantize_for_inference: {} is not implemented; the ternary inference format has no linear-attention state or gate tensors",
                self.attention.name()
            );
        }
        use crate::model::ternary_linear::TernaryLinear;
        use crate::model::ternary_moe::{TernaryMoELayer, TernaryWeight};

        let mut t_layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let t_layer = TernaryBlockAttnResLayer {
                q_proj: TernaryLinear::from_cpu_linear(&layer.q_proj),
                k_proj: TernaryLinear::from_cpu_linear(&layer.k_proj),
                v_proj: TernaryLinear::from_cpu_linear(&layer.v_proj),
                out_proj: TernaryLinear::from_cpu_linear(&layer.out_proj),
                moe: layer.moe.as_ref().map(|m| {
                    let mut t = TernaryMoELayer::from_cpu_moe(m);
                    if drop_unpacked {
                        t.drop_all_unpacked();
                    }
                    t
                }),
                // Dense FFN fallback (for layers without MoE)
                ffn_gate: layer.ffn_gate.as_ref().map(|g| {
                    let mut t = TernaryLinear::from_cpu_linear(g);
                    if drop_unpacked {
                        t.drop_unpacked();
                    }
                    t
                }),
                ffn_up: layer.ffn_up.as_ref().map(|u| {
                    let mut t = TernaryLinear::from_cpu_linear(u);
                    if drop_unpacked {
                        t.drop_unpacked();
                    }
                    t
                }),
                ffn_down: layer.ffn_down.as_ref().map(|d| {
                    let mut t = TernaryLinear::from_cpu_linear(d);
                    if drop_unpacked {
                        t.drop_unpacked();
                    }
                    t
                }),
                // Norms stay FP32 (tiny, critical for quality)
                attn_norm: layer.attn_norm.weight().to_vec(),
                post_attn_norm: layer.post_attn_norm.weight().to_vec(),
                ffn_norm: layer.pre_ffn_norm.weight().to_vec(),
                // PLE
                ple_input_gate: layer.ple_input_gate.as_ref().map(|g| {
                    let mut t = TernaryLinear::from_cpu_linear(g);
                    if drop_unpacked {
                        t.drop_unpacked();
                    }
                    t
                }),
                ple_projection: layer.ple_projection.as_ref().map(|p| {
                    let mut t = TernaryLinear::from_cpu_linear(p);
                    if drop_unpacked {
                        t.drop_unpacked();
                    }
                    t
                }),
                // Metadata
                hidden_dim: layer.hidden_dim,
                num_heads: layer.num_heads,
                num_kv_heads: layer.num_kv_heads,
                head_dim: layer.head_dim,
                rope_theta: layer.rope_theta,
                partial_rotary_factor: layer.partial_rotary_factor,
                use_gelu: layer.use_gelu,
                sliding_window: None,
                q_norm: layer.q_norm.weight().to_vec(),
                k_norm: layer.k_norm.weight().to_vec(),
            };
            t_layers.push(t_layer);
        }

        // Model-level weights
        let ple_model_proj = self.ple_model_projection.as_ref().map(|w| {
            let (ternary, scale) = crate::model::ternary::quantize_ternary(w);
            let packed = crate::model::ternary::pack_ternary(&ternary);
            TernaryWeight {
                packed,
                scale,
                ternary,
                packed_len: w.len(),
            }
        });

        let embed_ternary = {
            let (ternary, scale) = crate::model::ternary::quantize_ternary(&self.embed_tokens);
            let packed = crate::model::ternary::pack_ternary(&ternary);
            let len = ternary.len();
            TernaryWeight {
                packed,
                scale,
                ternary,
                packed_len: len,
            }
        };

        let lm_head_ternary = {
            let (ternary, scale) = crate::model::ternary::quantize_ternary(&self.lm_head);
            let packed = crate::model::ternary::pack_ternary(&ternary);
            let len = ternary.len();
            TernaryWeight {
                packed,
                scale,
                ternary,
                packed_len: len,
            }
        };

        let mut model = TernaryBlockAttnResModel {
            layers: t_layers,
            embed_tokens: embed_ternary,
            lm_head: lm_head_ternary,
            final_norm: self.final_norm.clone(),
            hidden_dim: self.hidden_dim,
            vocab_size: self.vocab_size,
            num_layers: self.num_layers,
            final_logit_softcapping: self.final_logit_softcapping,
            ple_model_projection: ple_model_proj,
            ple_projection_norm: self.ple_projection_norm.clone(),
            hidden_size_per_layer_input: self.hidden_size_per_layer_input,
            num_kv_shared_layers: self.num_kv_shared_layers,
            block_config: self.block_config.clone(),
        };

        if drop_unpacked {
            model.drop_all_unpacked();
        }

        model
    }

    /// GPU-accelerated decode: single token with KV cache.
    /// Matmuls go through gpu_ternary_matmul, KV cache stays on CPU.
    pub fn forward_decode_gpu(
        &self,
        new_token_id: u32,
        cache: &mut crate::inference::student_kv_cache::ModelKVCache,
        gpu: &crate::model::gpu_forward::GpuMatmulAccelerator,
    ) -> Vec<f32> {
        let hd = self.hidden_dim;
        let vs = self.vocab_size;
        let pos = cache.seq_len();

        cache.cached_token_ids.push(new_token_id);

        // 1. Embedding
        let mut hidden = vec![0.0f32; hd];
        let id = new_token_id as usize;
        if id * hd + hd <= self.embed_tokens.len() {
            for d in 0..hd {
                hidden[d] = self.embed_tokens[id * hd + d];
            }
        }
        let scale = (hd as f32).sqrt();
        for h in hidden.iter_mut() {
            *h *= scale;
        }

        self.begin_decode_block_state(cache, &hidden, self.visits.max(1));

        let ple_dim = self.hidden_size_per_layer_input;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let ple_input = cache.ple_prefix.as_ref().and_then(|pre| {
                let all_tokens = &cache.cached_token_ids;
                let t = all_tokens.len() - 1;
                let idx = t * self.num_layers * ple_dim + layer_idx * ple_dim;
                if idx + ple_dim <= pre.len() {
                    Some(pre[idx..idx + ple_dim].to_vec())
                } else {
                    None
                }
            });

            let kv_dim = layer.num_kv_heads * layer.head_dim;
            let q_dim = layer.num_heads * layer.head_dim;

            let residual = hidden.clone();
            let normed = layer.attn_norm.forward_single(&hidden);

            // Q via GPU ternary matmul
            let (q_packed, q_scales) = layer.q_proj.gpu_packed();
            let mut q = Self::gpu_ternary_mm(
                gpu,
                &q_packed,
                &q_scales,
                &normed,
                1,
                hd,
                layer.q_proj.out_features(),
            );
            q = crate::model::model_mapper::per_head_rms_norm(
                &q,
                layer.q_norm.weight(),
                1,
                layer.num_heads,
                layer.head_dim,
            );
            apply_rope(
                &mut q,
                1,
                layer.num_heads,
                layer.head_dim,
                pos,
                layer.rope_theta,
                layer.partial_rotary_factor,
            );

            // K/V via GPU ternary matmul
            let (new_k, new_v) = {
                let (k_packed, k_scales) = layer.k_proj.gpu_packed();
                let (v_packed, v_scales) = layer.v_proj.gpu_packed();
                let mut k = Self::gpu_ternary_mm(
                    gpu,
                    &k_packed,
                    &k_scales,
                    &normed,
                    1,
                    hd,
                    layer.k_proj.out_features(),
                );
                let v_raw = Self::gpu_ternary_mm(
                    gpu,
                    &v_packed,
                    &v_scales,
                    &normed,
                    1,
                    hd,
                    layer.v_proj.out_features(),
                );
                k = crate::model::model_mapper::per_head_rms_norm(
                    &k,
                    layer.k_norm.weight(),
                    1,
                    layer.num_kv_heads,
                    layer.head_dim,
                );
                let v = crate::model::model_mapper::per_head_rms_norm_no_scale(
                    &v_raw,
                    1,
                    layer.num_kv_heads,
                    layer.head_dim,
                );
                apply_rope_gqa(
                    &mut k,
                    1,
                    layer.num_kv_heads,
                    layer.head_dim,
                    pos,
                    layer.rope_theta,
                    layer.partial_rotary_factor,
                );
                (k, v)
            };

            cache.layers[layer_idx].append(&new_k, &new_v);

            let (full_k, full_v) = { cache.layers[layer_idx].get() };

            // Attention (CPU — small matrices)
            let kv_len = full_k.len() / kv_dim;
            let attn_out = layer.cpu_attention_packed_parallel(
                &q,
                full_k,
                full_v,
                1,
                kv_len,
                layer.num_heads,
                layer.num_kv_heads,
                layer.head_dim,
                q_dim,
                kv_dim,
            );

            // O projection via GPU ternary matmul
            let (o_packed, o_scales) = layer.out_proj.gpu_packed();
            let attn_out = Self::gpu_ternary_mm(
                gpu,
                &o_packed,
                &o_scales,
                &attn_out,
                1,
                layer.out_proj.in_features(),
                layer.out_proj.out_features(),
            );
            let attn_out = layer.post_attn_norm.forward_single(&attn_out);
            for i in 0..hd {
                hidden[i] = residual[i] + attn_out[i];
            }

            // FFN via GPU
            let ffn_residual = hidden.clone();
            let normed2 = layer.pre_ffn_norm.forward_single(&hidden);

            if let Some(ref moe) = layer.moe {
                // Router (CPU — tiny)
                let mut router_out = vec![0.0f32; moe.num_experts];
                for e in 0..moe.num_experts {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += normed2[d] * moe.gate_weights[e * hd + d];
                    }
                    router_out[e] = dot;
                }
                let max_r = router_out.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_e = 0.0f32;
                for e in 0..moe.num_experts {
                    router_out[e] = (router_out[e] - max_r).exp();
                    sum_e += router_out[e];
                }
                for e in 0..moe.num_experts {
                    router_out[e] /= sum_e;
                }
                let mut indices: Vec<usize> = (0..moe.num_experts).collect();
                indices.sort_by(|&a, &b| router_out[b].partial_cmp(&router_out[a]).unwrap());
                let top_k_sum: f32 = indices[..moe.top_k].iter().map(|&e| router_out[e]).sum();

                let mut expert_out = vec![0.0f32; hd];
                for &ei in &indices[..moe.top_k] {
                    let w = router_out[ei] / top_k_sum;
                    let (g_packed, g_scales) = moe.expert_gate[ei].gpu_packed();
                    let (u_packed, u_scales) = moe.expert_up[ei].gpu_packed();
                    let (d_packed, d_scales) = moe.expert_down[ei].gpu_packed();
                    let gated = Self::gpu_ternary_mm(
                        gpu,
                        &g_packed,
                        &g_scales,
                        &normed2,
                        1,
                        hd,
                        moe.intermediate_dim,
                    );
                    let upped = Self::gpu_ternary_mm(
                        gpu,
                        &u_packed,
                        &u_scales,
                        &normed2,
                        1,
                        hd,
                        moe.intermediate_dim,
                    );
                    let gated: Vec<f32> = if moe.use_gelu {
                        gated
                            .iter()
                            .map(|&x| crate::model::model_mapper::gelu_tanh(x))
                            .collect()
                    } else {
                        gated.iter().map(|&x| x / (1.0 + (-x).exp())).collect()
                    };
                    let combined: Vec<f32> = gated
                        .iter()
                        .zip(upped.iter())
                        .map(|(&g, &u)| g * u)
                        .collect();
                    let down = Self::gpu_ternary_mm(
                        gpu,
                        &d_packed,
                        &d_scales,
                        &combined,
                        1,
                        moe.intermediate_dim,
                        hd,
                    );
                    for d in 0..hd {
                        expert_out[d] += w * down[d];
                    }
                }
                let normed_ffn = layer.post_ffn_norm.forward_single(&expert_out);
                for i in 0..hd {
                    hidden[i] = ffn_residual[i] + normed_ffn[i] * layer.layer_scalar;
                }
            } else if let (Some(gate), Some(up), Some(down)) =
                (&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down)
            {
                let id = layer.intermediate_dim;
                let (g_packed, g_scales) = gate.gpu_packed();
                let (u_packed, u_scales) = up.gpu_packed();
                let (d_packed, d_scales) = down.gpu_packed();
                let gated = Self::gpu_ternary_mm(gpu, &g_packed, &g_scales, &normed2, 1, hd, id);
                let upped = Self::gpu_ternary_mm(gpu, &u_packed, &u_scales, &normed2, 1, hd, id);
                let gated: Vec<f32> = if layer.use_gelu {
                    gated
                        .iter()
                        .map(|&x| crate::model::model_mapper::gelu_tanh(x))
                        .collect()
                } else {
                    gated.iter().map(|&x| x / (1.0 + (-x).exp())).collect()
                };
                let combined: Vec<f32> = gated
                    .iter()
                    .zip(upped.iter())
                    .map(|(&g, &u)| g * u)
                    .collect();
                let ffn_out = Self::gpu_ternary_mm(gpu, &d_packed, &d_scales, &combined, 1, id, hd);
                let normed_ffn = layer.post_ffn_norm.forward_single(&ffn_out);
                for i in 0..hd {
                    hidden[i] = ffn_residual[i] + normed_ffn[i] * layer.layer_scalar;
                }
            }

            // PLE (CPU — small)
            if let Some(ref ple_s) = ple_input {
                if let (Some(ref gate), Some(ref proj), Some(ref norm)) = (
                    &layer.ple_input_gate,
                    &layer.ple_projection,
                    &layer.ple_post_norm,
                ) {
                    let ple_d = ple_s.len();
                    let gate_w = gate.weight();
                    let proj_w = proj.weight();
                    let gate_out = matmul(&hidden, &gate_w, 1, hd, ple_d);
                    let gate_gelu: Vec<f32> = gate_out
                        .iter()
                        .map(|&x| crate::model::model_mapper::gelu_tanh(x))
                        .collect();
                    let mut gated = vec![0.0f32; ple_d];
                    for i in 0..ple_d {
                        gated[i] = gate_gelu[i] * ple_s[i];
                    }
                    let proj_out = matmul(&gated, &proj_w, 1, ple_d, hd);
                    let ple_final = norm.forward_single(&proj_out);
                    for i in 0..hd {
                        hidden[i] += ple_final[i];
                    }
                }
            }

            if !self.block_config.boundary_layers.is_empty() {
                let boundaries = &self.block_config.boundary_layers;
                let bi = block_index_of_layer(boundaries, layer_idx);
                let entry = bi + 1;
                for d in 0..hd {
                    cache.block_reps[0][entry][d] += hidden[d];
                }
                if self.is_block_boundary(layer_idx) {
                    let means = running_means(
                        &cache.block_reps[0],
                        entry,
                        cache.block_token_count,
                        self.block_config.layers_per_block,
                    );
                    let inter_out = self.inter_block_attention_single(&hidden, &means);
                    for d in 0..hd {
                        hidden[d] += inter_out[d];
                    }
                }
            }
        }

        // Final norm + LM head (CPU — too large for GPU buffer on iGPU)
        hidden = crate::model::model_mapper::rms_norm(&hidden, &self.final_norm, hd, 1e-6);
        let mut logits = matmul(&hidden, &self.lm_head, 1, hd, vs);
        if let Some(cap) = self.final_logit_softcapping {
            for l in logits.iter_mut() {
                *l = (*l / cap).tanh() * cap;
            }
        }
        logits
    }

    /// GPU-accelerated decode with pre-cached weights.
    /// Avoids per-step gpu_packed() repacking — use GpuWeightCache for sustained decode.
    pub fn forward_decode_gpu_cached(
        &self,
        new_token_id: u32,
        cache: &mut crate::inference::student_kv_cache::ModelKVCache,
        gpu: &crate::model::gpu_forward::GpuMatmulAccelerator,
        weight_cache: &GpuWeightCache,
    ) -> Vec<f32> {
        let hd = self.hidden_dim;
        let vs = self.vocab_size;
        let pos = cache.seq_len();

        cache.cached_token_ids.push(new_token_id);

        // 1. Embedding
        let mut hidden = vec![0.0f32; hd];
        let id = new_token_id as usize;
        if id * hd + hd <= self.embed_tokens.len() {
            for d in 0..hd {
                hidden[d] = self.embed_tokens[id * hd + d];
            }
        }
        let scale = (hd as f32).sqrt();
        for h in hidden.iter_mut() {
            *h *= scale;
        }

        self.begin_decode_block_state(cache, &hidden, self.visits.max(1));

        let ple_dim = self.hidden_size_per_layer_input;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let ple_input = cache.ple_prefix.as_ref().and_then(|pre| {
                let all_tokens = &cache.cached_token_ids;
                let t = all_tokens.len() - 1;
                let idx = t * self.num_layers * ple_dim + layer_idx * ple_dim;
                if idx + ple_dim <= pre.len() {
                    Some(pre[idx..idx + ple_dim].to_vec())
                } else {
                    None
                }
            });

            let kv_dim = layer.num_kv_heads * layer.head_dim;
            let q_dim = layer.num_heads * layer.head_dim;
            let lw = &weight_cache.layers[layer_idx];

            let residual = hidden.clone();
            let normed = layer.attn_norm.forward_single(&hidden);

            // Q — cached packed weights
            let mut q = Self::gpu_ternary_mm(
                gpu,
                &lw.q_packed,
                &lw.q_scales,
                &normed,
                1,
                hd,
                layer.q_proj.out_features(),
            );
            q = crate::model::model_mapper::per_head_rms_norm(
                &q,
                layer.q_norm.weight(),
                1,
                layer.num_heads,
                layer.head_dim,
            );
            apply_rope(
                &mut q,
                1,
                layer.num_heads,
                layer.head_dim,
                pos,
                layer.rope_theta,
                layer.partial_rotary_factor,
            );

            // K/V — cached packed weights
            let mut k = Self::gpu_ternary_mm(
                gpu,
                &lw.k_packed,
                &lw.k_scales,
                &normed,
                1,
                hd,
                layer.k_proj.out_features(),
            );
            let v_raw = Self::gpu_ternary_mm(
                gpu,
                &lw.v_packed,
                &lw.v_scales,
                &normed,
                1,
                hd,
                layer.v_proj.out_features(),
            );
            k = crate::model::model_mapper::per_head_rms_norm(
                &k,
                layer.k_norm.weight(),
                1,
                layer.num_kv_heads,
                layer.head_dim,
            );
            let v = crate::model::model_mapper::per_head_rms_norm_no_scale(
                &v_raw,
                1,
                layer.num_kv_heads,
                layer.head_dim,
            );
            apply_rope_gqa(
                &mut k,
                1,
                layer.num_kv_heads,
                layer.head_dim,
                pos,
                layer.rope_theta,
                layer.partial_rotary_factor,
            );

            cache.layers[layer_idx].append(&k, &v);
            let (full_k, full_v) = cache.layers[layer_idx].get();

            // Attention (CPU)
            let kv_len = full_k.len() / kv_dim;
            let attn_out = layer.cpu_attention_packed_parallel(
                &q,
                full_k,
                full_v,
                1,
                kv_len,
                layer.num_heads,
                layer.num_kv_heads,
                layer.head_dim,
                q_dim,
                kv_dim,
            );

            // O — cached
            let attn_out = Self::gpu_ternary_mm(
                gpu,
                &lw.o_packed,
                &lw.o_scales,
                &attn_out,
                1,
                layer.out_proj.in_features(),
                layer.out_proj.out_features(),
            );
            let attn_out = layer.post_attn_norm.forward_single(&attn_out);
            for i in 0..hd {
                hidden[i] = residual[i] + attn_out[i];
            }

            // FFN via GPU with cached weights
            let ffn_residual = hidden.clone();
            let normed2 = layer.pre_ffn_norm.forward_single(&hidden);

            if let Some(ref experts) = lw.moe_experts {
                let moe = layer.moe.as_ref().unwrap();
                // Router (CPU)
                let mut router_out = vec![0.0f32; moe.num_experts];
                for e in 0..moe.num_experts {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += normed2[d] * moe.gate_weights[e * hd + d];
                    }
                    router_out[e] = dot;
                }
                let max_r = router_out.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_e = 0.0f32;
                for e in 0..moe.num_experts {
                    router_out[e] = (router_out[e] - max_r).exp();
                    sum_e += router_out[e];
                }
                for e in 0..moe.num_experts {
                    router_out[e] /= sum_e;
                }
                let mut indices: Vec<usize> = (0..moe.num_experts).collect();
                indices.sort_by(|&a, &b| router_out[b].partial_cmp(&router_out[a]).unwrap());
                let top_k_sum: f32 = indices[..moe.top_k].iter().map(|&e| router_out[e]).sum();

                let mut expert_out = vec![0.0f32; hd];
                for &ei in &indices[..moe.top_k] {
                    let w = router_out[ei] / top_k_sum;
                    let ew = &experts[ei]; // [gate, up, down]
                    let gated = Self::gpu_ternary_mm(
                        gpu,
                        &ew[0].0,
                        &ew[0].1,
                        &normed2,
                        1,
                        hd,
                        moe.intermediate_dim,
                    );
                    let upped = Self::gpu_ternary_mm(
                        gpu,
                        &ew[1].0,
                        &ew[1].1,
                        &normed2,
                        1,
                        hd,
                        moe.intermediate_dim,
                    );
                    let gated: Vec<f32> = if moe.use_gelu {
                        gated
                            .iter()
                            .map(|&x| crate::model::model_mapper::gelu_tanh(x))
                            .collect()
                    } else {
                        gated.iter().map(|&x| x / (1.0 + (-x).exp())).collect()
                    };
                    let combined: Vec<f32> = gated
                        .iter()
                        .zip(upped.iter())
                        .map(|(&g, &u)| g * u)
                        .collect();
                    let down = Self::gpu_ternary_mm(
                        gpu,
                        &ew[2].0,
                        &ew[2].1,
                        &combined,
                        1,
                        moe.intermediate_dim,
                        hd,
                    );
                    for d in 0..hd {
                        expert_out[d] += w * down[d];
                    }
                }
                let normed_ffn = layer.post_ffn_norm.forward_single(&expert_out);
                for i in 0..hd {
                    hidden[i] = ffn_residual[i] + normed_ffn[i] * layer.layer_scalar;
                }
            } else if let (Some(ref g), Some(ref u), Some(ref d)) =
                (&lw.ffn_gate, &lw.ffn_up, &lw.ffn_down)
            {
                let id = layer.intermediate_dim;
                let gated = Self::gpu_ternary_mm(gpu, &g.0, &g.1, &normed2, 1, hd, id);
                let upped = Self::gpu_ternary_mm(gpu, &u.0, &u.1, &normed2, 1, hd, id);
                let gated: Vec<f32> = if layer.use_gelu {
                    gated
                        .iter()
                        .map(|&x| crate::model::model_mapper::gelu_tanh(x))
                        .collect()
                } else {
                    gated.iter().map(|&x| x / (1.0 + (-x).exp())).collect()
                };
                let combined: Vec<f32> = gated
                    .iter()
                    .zip(upped.iter())
                    .map(|(&g, &u)| g * u)
                    .collect();
                let ffn_out = Self::gpu_ternary_mm(gpu, &d.0, &d.1, &combined, 1, id, hd);
                let normed_ffn = layer.post_ffn_norm.forward_single(&ffn_out);
                for i in 0..hd {
                    hidden[i] = ffn_residual[i] + normed_ffn[i] * layer.layer_scalar;
                }
            }

            // PLE (CPU — small)
            if let Some(ref ple_s) = ple_input {
                if let (Some(ref gate), Some(ref proj), Some(ref norm)) = (
                    &layer.ple_input_gate,
                    &layer.ple_projection,
                    &layer.ple_post_norm,
                ) {
                    let ple_d = ple_s.len();
                    let gate_w = gate.weight();
                    let proj_w = proj.weight();
                    let gate_out = matmul(&hidden, &gate_w, 1, hd, ple_d);
                    let gate_gelu: Vec<f32> = gate_out
                        .iter()
                        .map(|&x| crate::model::model_mapper::gelu_tanh(x))
                        .collect();
                    let mut gated = vec![0.0f32; ple_d];
                    for i in 0..ple_d {
                        gated[i] = gate_gelu[i] * ple_s[i];
                    }
                    let proj_out = matmul(&gated, &proj_w, 1, ple_d, hd);
                    let ple_final = norm.forward_single(&proj_out);
                    for i in 0..hd {
                        hidden[i] += ple_final[i];
                    }
                }
            }

            if !self.block_config.boundary_layers.is_empty() {
                let boundaries = &self.block_config.boundary_layers;
                let bi = block_index_of_layer(boundaries, layer_idx);
                let entry = bi + 1;
                for d in 0..hd {
                    cache.block_reps[0][entry][d] += hidden[d];
                }
                if self.is_block_boundary(layer_idx) {
                    let means = running_means(
                        &cache.block_reps[0],
                        entry,
                        cache.block_token_count,
                        self.block_config.layers_per_block,
                    );
                    let inter_out = self.inter_block_attention_single(&hidden, &means);
                    for d in 0..hd {
                        hidden[d] += inter_out[d];
                    }
                }
            }
        }

        // Final norm + LM head (CPU)
        hidden = crate::model::model_mapper::rms_norm(&hidden, &self.final_norm, hd, 1e-6);
        let mut logits = matmul(&hidden, &self.lm_head, 1, hd, vs);
        if let Some(cap) = self.final_logit_softcapping {
            for l in logits.iter_mut() {
                *l = (*l / cap).tanh() * cap;
            }
        }
        logits
    }

    /// GPU decode with VRAM-resident weights — zero per-step weight upload.
    /// Uses GpuVramCache for weight buffers, only uploads input each step.
    pub fn forward_decode_gpu_vram(
        &self,
        new_token_id: u32,
        cache: &mut crate::inference::student_kv_cache::ModelKVCache,
        gpu: &crate::model::gpu_forward::GpuMatmulAccelerator,
        vram: &GpuVramCache,
    ) -> Vec<f32> {
        let hd = self.hidden_dim;
        let vs = self.vocab_size;
        let pos = cache.seq_len();

        cache.cached_token_ids.push(new_token_id);

        // 1. Embedding
        let mut hidden = vec![0.0f32; hd];
        let id = new_token_id as usize;
        if id * hd + hd <= self.embed_tokens.len() {
            for d in 0..hd {
                hidden[d] = self.embed_tokens[id * hd + d];
            }
        }
        let scale = (hd as f32).sqrt();
        for h in hidden.iter_mut() {
            *h *= scale;
        }

        self.begin_decode_block_state(cache, &hidden, self.visits.max(1));

        let ple_dim = self.hidden_size_per_layer_input;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let ple_input = cache.ple_prefix.as_ref().and_then(|pre| {
                let all_tokens = &cache.cached_token_ids;
                let t = all_tokens.len() - 1;
                let idx = t * self.num_layers * ple_dim + layer_idx * ple_dim;
                if idx + ple_dim <= pre.len() {
                    Some(pre[idx..idx + ple_dim].to_vec())
                } else {
                    None
                }
            });

            let kv_dim = layer.num_kv_heads * layer.head_dim;
            let q_dim = layer.num_heads * layer.head_dim;
            let vl = &vram.layers[layer_idx];

            let residual = hidden.clone();
            let normed = layer.attn_norm.forward_single(&hidden);

            // Q — VRAM-resident weights
            let mut q = gpu
                .gpu_ternary_matmul_vram(
                    &vl.q_weights,
                    &vl.q_scales,
                    &normed,
                    1,
                    hd,
                    layer.q_proj.out_features(),
                )
                .unwrap_or_else(|_| {
                    Self::gpu_ternary_mm_cpu(
                        layer.q_proj.gpu_packed(),
                        &normed,
                        1,
                        hd,
                        layer.q_proj.out_features(),
                    )
                });
            q = crate::model::model_mapper::per_head_rms_norm(
                &q,
                layer.q_norm.weight(),
                1,
                layer.num_heads,
                layer.head_dim,
            );
            apply_rope(
                &mut q,
                1,
                layer.num_heads,
                layer.head_dim,
                pos,
                layer.rope_theta,
                layer.partial_rotary_factor,
            );

            // K/V
            let mut k = gpu
                .gpu_ternary_matmul_vram(
                    &vl.k_weights,
                    &vl.k_scales,
                    &normed,
                    1,
                    hd,
                    layer.k_proj.out_features(),
                )
                .unwrap_or_else(|_| {
                    Self::gpu_ternary_mm_cpu(
                        layer.k_proj.gpu_packed(),
                        &normed,
                        1,
                        hd,
                        layer.k_proj.out_features(),
                    )
                });
            let v_raw = gpu
                .gpu_ternary_matmul_vram(
                    &vl.v_weights,
                    &vl.v_scales,
                    &normed,
                    1,
                    hd,
                    layer.v_proj.out_features(),
                )
                .unwrap_or_else(|_| {
                    Self::gpu_ternary_mm_cpu(
                        layer.v_proj.gpu_packed(),
                        &normed,
                        1,
                        hd,
                        layer.v_proj.out_features(),
                    )
                });
            k = crate::model::model_mapper::per_head_rms_norm(
                &k,
                layer.k_norm.weight(),
                1,
                layer.num_kv_heads,
                layer.head_dim,
            );
            let v = crate::model::model_mapper::per_head_rms_norm_no_scale(
                &v_raw,
                1,
                layer.num_kv_heads,
                layer.head_dim,
            );
            apply_rope_gqa(
                &mut k,
                1,
                layer.num_kv_heads,
                layer.head_dim,
                pos,
                layer.rope_theta,
                layer.partial_rotary_factor,
            );

            cache.layers[layer_idx].append(&k, &v);
            let (full_k, full_v) = cache.layers[layer_idx].get();

            // Attention (CPU)
            let kv_len = full_k.len() / kv_dim;
            let attn_out = layer.cpu_attention_packed_parallel(
                &q,
                full_k,
                full_v,
                1,
                kv_len,
                layer.num_heads,
                layer.num_kv_heads,
                layer.head_dim,
                q_dim,
                kv_dim,
            );

            // O
            let attn_out = gpu
                .gpu_ternary_matmul_vram(
                    &vl.o_weights,
                    &vl.o_scales,
                    &attn_out,
                    1,
                    layer.out_proj.in_features(),
                    layer.out_proj.out_features(),
                )
                .unwrap_or_else(|_| {
                    Self::gpu_ternary_mm_cpu(
                        layer.out_proj.gpu_packed(),
                        &attn_out,
                        1,
                        layer.out_proj.in_features(),
                        layer.out_proj.out_features(),
                    )
                });
            let attn_out = layer.post_attn_norm.forward_single(&attn_out);
            for i in 0..hd {
                hidden[i] = residual[i] + attn_out[i];
            }

            // FFN
            let ffn_residual = hidden.clone();
            let normed2 = layer.pre_ffn_norm.forward_single(&hidden);

            if let Some(ref experts) = vl.moe_experts {
                let moe = layer.moe.as_ref().unwrap();
                // Router
                let mut router_out = vec![0.0f32; moe.num_experts];
                for e in 0..moe.num_experts {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += normed2[d] * moe.gate_weights[e * hd + d];
                    }
                    router_out[e] = dot;
                }
                let max_r = router_out.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_e = 0.0f32;
                for e in 0..moe.num_experts {
                    router_out[e] = (router_out[e] - max_r).exp();
                    sum_e += router_out[e];
                }
                for e in 0..moe.num_experts {
                    router_out[e] /= sum_e;
                }
                let mut indices: Vec<usize> = (0..moe.num_experts).collect();
                indices.sort_by(|&a, &b| router_out[b].partial_cmp(&router_out[a]).unwrap());
                let top_k_sum: f32 = indices[..moe.top_k].iter().map(|&e| router_out[e]).sum();

                let mut expert_out = vec![0.0f32; hd];
                for &ei in &indices[..moe.top_k] {
                    let w = router_out[ei] / top_k_sum;
                    let ew = &experts[ei];
                    let gated = gpu
                        .gpu_ternary_matmul_vram(
                            &ew.gate_weights,
                            &ew.gate_scales,
                            &normed2,
                            1,
                            hd,
                            moe.intermediate_dim,
                        )
                        .unwrap_or_else(|_| vec![0.0f32; moe.intermediate_dim]);
                    let upped = gpu
                        .gpu_ternary_matmul_vram(
                            &ew.up_weights,
                            &ew.up_scales,
                            &normed2,
                            1,
                            hd,
                            moe.intermediate_dim,
                        )
                        .unwrap_or_else(|_| vec![0.0f32; moe.intermediate_dim]);
                    let gated: Vec<f32> = if moe.use_gelu {
                        gated
                            .iter()
                            .map(|&x| crate::model::model_mapper::gelu_tanh(x))
                            .collect()
                    } else {
                        gated.iter().map(|&x| x / (1.0 + (-x).exp())).collect()
                    };
                    let combined: Vec<f32> = gated
                        .iter()
                        .zip(upped.iter())
                        .map(|(&g, &u)| g * u)
                        .collect();
                    let down = gpu
                        .gpu_ternary_matmul_vram(
                            &ew.down_weights,
                            &ew.down_scales,
                            &combined,
                            1,
                            moe.intermediate_dim,
                            hd,
                        )
                        .unwrap_or_else(|_| vec![0.0f32; hd]);
                    for d in 0..hd {
                        expert_out[d] += w * down[d];
                    }
                }
                let normed_ffn = layer.post_ffn_norm.forward_single(&expert_out);
                for i in 0..hd {
                    hidden[i] = ffn_residual[i] + normed_ffn[i] * layer.layer_scalar;
                }
            } else if let (Some(ref g), Some(ref u), Some(ref d)) =
                (&vl.ffn_gate, &vl.ffn_up, &vl.ffn_down)
            {
                let id = layer.intermediate_dim;
                let gated = gpu
                    .gpu_ternary_matmul_vram(&g.0, &g.1, &normed2, 1, hd, id)
                    .unwrap_or_else(|_| vec![0.0f32; id]);
                let upped = gpu
                    .gpu_ternary_matmul_vram(&u.0, &u.1, &normed2, 1, hd, id)
                    .unwrap_or_else(|_| vec![0.0f32; id]);
                let gated: Vec<f32> = if layer.use_gelu {
                    gated
                        .iter()
                        .map(|&x| crate::model::model_mapper::gelu_tanh(x))
                        .collect()
                } else {
                    gated.iter().map(|&x| x / (1.0 + (-x).exp())).collect()
                };
                let combined: Vec<f32> = gated
                    .iter()
                    .zip(upped.iter())
                    .map(|(&g, &u)| g * u)
                    .collect();
                let ffn_out = gpu
                    .gpu_ternary_matmul_vram(&d.0, &d.1, &combined, 1, id, hd)
                    .unwrap_or_else(|_| vec![0.0f32; hd]);
                let normed_ffn = layer.post_ffn_norm.forward_single(&ffn_out);
                for i in 0..hd {
                    hidden[i] = ffn_residual[i] + normed_ffn[i] * layer.layer_scalar;
                }
            }

            // PLE (CPU)
            if let Some(ref ple_s) = ple_input {
                if let (Some(ref gate), Some(ref proj), Some(ref norm)) = (
                    &layer.ple_input_gate,
                    &layer.ple_projection,
                    &layer.ple_post_norm,
                ) {
                    let ple_d = ple_s.len();
                    let gate_w = gate.weight();
                    let proj_w = proj.weight();
                    let gate_out = matmul(&hidden, &gate_w, 1, hd, ple_d);
                    let gate_gelu: Vec<f32> = gate_out
                        .iter()
                        .map(|&x| crate::model::model_mapper::gelu_tanh(x))
                        .collect();
                    let mut gated = vec![0.0f32; ple_d];
                    for i in 0..ple_d {
                        gated[i] = gate_gelu[i] * ple_s[i];
                    }
                    let proj_out = matmul(&gated, &proj_w, 1, ple_d, hd);
                    let ple_final = norm.forward_single(&proj_out);
                    for i in 0..hd {
                        hidden[i] += ple_final[i];
                    }
                }
            }

            if !self.block_config.boundary_layers.is_empty() {
                let boundaries = &self.block_config.boundary_layers;
                let bi = block_index_of_layer(boundaries, layer_idx);
                let entry = bi + 1;
                for d in 0..hd {
                    cache.block_reps[0][entry][d] += hidden[d];
                }
                if self.is_block_boundary(layer_idx) {
                    let means = running_means(
                        &cache.block_reps[0],
                        entry,
                        cache.block_token_count,
                        self.block_config.layers_per_block,
                    );
                    let inter_out = self.inter_block_attention_single(&hidden, &means);
                    for d in 0..hd {
                        hidden[d] += inter_out[d];
                    }
                }
            }
        }

        // Final norm + LM head (CPU)
        hidden = crate::model::model_mapper::rms_norm(&hidden, &self.final_norm, hd, 1e-6);
        let mut logits = matmul(&hidden, &self.lm_head, 1, hd, vs);
        if let Some(cap) = self.final_logit_softcapping {
            for l in logits.iter_mut() {
                *l = (*l / cap).tanh() * cap;
            }
        }
        logits
    }

    /// CPU fallback for ternary matmul
    fn gpu_ternary_mm_cpu(
        packed_scales: (Vec<u32>, Vec<f32>),
        input: &[f32],
        seq: usize,
        in_cols: usize,
        out_rows: usize,
    ) -> Vec<f32> {
        let (packed, scales) = packed_scales;
        let cols_packed = (in_cols + 15) / 16;
        let mut result = vec![0.0f32; seq * out_rows];
        for t in 0..seq {
            for row in 0..out_rows {
                let mut sum = 0.0f32;
                for c in 0..cols_packed {
                    let p = packed[row * cols_packed + c];
                    for bit in 0..16u32 {
                        let col = c * 16 + bit as usize;
                        if col >= in_cols {
                            break;
                        }
                        let code = (p >> (bit * 2)) & 3;
                        let val = input[t * in_cols + col];
                        match code {
                            0 => sum -= val,
                            2 => sum += val,
                            _ => {}
                        }
                    }
                }
                result[t * out_rows + row] = sum * scales[row];
            }
        }
        result
    }

    // ---------------------------------------------------------------------------
    // Ternary Inference Model
    // ---------------------------------------------------------------------------
}

/// A fully ternary-quantized BlockAttnResModel for inference.
///
/// All weight matrices (Q/K/V/O projections, FFN/MoE experts, PLE, LM head)
/// are stored as 2-bit packed ternary {-1, 0, +1} values. Norms and biases
/// remain in FP32 (negligible memory, critical for quality).
///
/// Forward pass uses add/subtract-only matmul — no hardware multipliers needed.
/// ~16× smaller than FP32, 3-5× faster on CPU.
///
/// Creation: `CpuBlockAttnResModel::quantize_for_inference(drop_unpacked)`
pub struct TernaryBlockAttnResModel {
    pub layers: Vec<TernaryBlockAttnResLayer>,
    pub embed_tokens: crate::model::ternary_moe::TernaryWeight,
    pub lm_head: crate::model::ternary_moe::TernaryWeight,
    pub final_norm: Vec<f32>,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub num_layers: usize,
    pub final_logit_softcapping: Option<f32>,

    pub ple_model_projection: Option<crate::model::ternary_moe::TernaryWeight>,
    pub ple_projection_norm: Option<Vec<f32>>,
    pub hidden_size_per_layer_input: usize,
    pub num_kv_shared_layers: usize,
    pub block_config: BlockConfig,
}

/// A single ternary-quantized BlockAttnRes layer.
pub struct TernaryBlockAttnResLayer {
    pub q_proj: crate::model::ternary_linear::TernaryLinear,
    pub k_proj: crate::model::ternary_linear::TernaryLinear,
    pub v_proj: crate::model::ternary_linear::TernaryLinear,
    pub out_proj: crate::model::ternary_linear::TernaryLinear,

    /// MoE layer (if converted from dense FFN).
    pub moe: Option<crate::model::ternary_moe::TernaryMoELayer>,
    /// Dense FFN fallback (for layers without MoE).
    pub ffn_gate: Option<crate::model::ternary_linear::TernaryLinear>,
    pub ffn_up: Option<crate::model::ternary_linear::TernaryLinear>,
    pub ffn_down: Option<crate::model::ternary_linear::TernaryLinear>,

    // Norms (FP32 — tiny, critical for quality)
    pub attn_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,

    // PLE per-layer
    pub ple_input_gate: Option<crate::model::ternary_linear::TernaryLinear>,
    pub ple_projection: Option<crate::model::ternary_linear::TernaryLinear>,

    // Metadata
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f64,
    pub partial_rotary_factor: f32,
    pub use_gelu: bool,
    pub sliding_window: Option<usize>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

impl TernaryBlockAttnResModel {
    /// Full forward pass using ternary matmul (add/subtract only).
    ///
    /// `token_ids` → embeddings → per-layer attention+FFN → LM head → logits
    /// All weight matmuls use ternary operations.
    pub fn forward(&self, token_ids: &[u32]) -> Vec<f32> {
        let seq = token_ids.len();
        let hd = self.hidden_dim;
        let vs = self.vocab_size;

        // 1. Embedding lookup + scaling (Gemma: scale by sqrt(hd))
        let mut hidden = vec![0.0f32; seq * hd];
        for (t, &tid) in token_ids.iter().enumerate() {
            let tid = tid as usize;
            if tid < vs {
                let emb_row = tid * hd;
                for j in 0..hd {
                    hidden[t * hd + j] = self.embed_tokens.scale
                        * self.embed_tokens.ternary[emb_row + j] as f32
                        * (hd as f32).sqrt();
                }
            }
        }

        // 2. Per-layer forward
        let mut shared_k: Option<Vec<f32>> = None;
        let mut shared_v: Option<Vec<f32>> = None;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let is_first_shared = self.num_kv_shared_layers > 0
                && layer_idx == (self.num_layers - self.num_kv_shared_layers);

            let (k, v) = if is_first_shared {
                let kv = layer.forward_attention(&mut hidden, None, None);
                shared_k = Some(kv.0.clone());
                shared_v = Some(kv.1.clone());
                kv
            } else if self.num_kv_shared_layers > 0
                && layer_idx > (self.num_layers - self.num_kv_shared_layers)
            {
                layer.forward_attention(
                    &mut hidden,
                    None,
                    Some((shared_k.as_ref().unwrap(), shared_v.as_ref().unwrap())),
                )
            } else {
                layer.forward_attention(&mut hidden, None, None)
            };

            drop(k);
            drop(v);

            layer.forward_ffn(&mut hidden, None);
        }

        // 3. Final norm + LM head
        let eps = 1e-6f32;
        for s in 0..seq {
            let row = &mut hidden[s * hd..(s + 1) * hd];
            let mean_sq: f32 = row.iter().map(|x| x * x).sum::<f32>() / hd as f32;
            let inv_rms = 1.0 / (mean_sq + eps).sqrt();
            for j in 0..hd {
                row[j] = row[j] * inv_rms * self.final_norm[j];
            }
        }

        // LM head: [hd, vs] ternary matmul
        let logits = self.lm_head.matmul(&hidden, vs, hd, seq);

        // 4. Logit softcapping (Gemma 4)
        let mut logits = logits;
        if let Some(cap) = self.final_logit_softcapping {
            for l in logits.iter_mut() {
                *l = cap * ((*l) / cap).tanh();
            }
        }

        logits
    }

    /// Drop all unpacked ternary values to minimize memory.
    pub fn drop_all_unpacked(&mut self) {
        for layer in &mut self.layers {
            layer.q_proj.drop_unpacked();
            layer.k_proj.drop_unpacked();
            layer.v_proj.drop_unpacked();
            layer.out_proj.drop_unpacked();
            if let Some(ref mut moe) = layer.moe {
                moe.drop_all_unpacked();
            }
            if let Some(ref mut g) = layer.ffn_gate {
                g.drop_unpacked();
            }
            if let Some(ref mut u) = layer.ffn_up {
                u.drop_unpacked();
            }
            if let Some(ref mut d) = layer.ffn_down {
                d.drop_unpacked();
            }
            if let Some(ref mut g) = layer.ple_input_gate {
                g.drop_unpacked();
            }
            if let Some(ref mut p) = layer.ple_projection {
                p.drop_unpacked();
            }
        }
    }

    /// Total memory usage in bytes.
    pub fn memory_bytes(&self) -> usize {
        let mut total = self.embed_tokens.memory_bytes()
            + self.lm_head.memory_bytes()
            + self.final_norm.len() * 4;
        for layer in &self.layers {
            total += layer.q_proj.memory_bytes()
                + layer.k_proj.memory_bytes()
                + layer.v_proj.memory_bytes()
                + layer.out_proj.memory_bytes()
                + layer.attn_norm.len() * 4
                + layer.post_attn_norm.len() * 4
                + layer.ffn_norm.len() * 4;
            if let Some(ref moe) = layer.moe {
                total += moe.memory_bytes();
            }
            if let Some(ref g) = layer.ffn_gate {
                total += g.memory_bytes();
            }
            if let Some(ref u) = layer.ffn_up {
                total += u.memory_bytes();
            }
            if let Some(ref d) = layer.ffn_down {
                total += d.memory_bytes();
            }
        }
        total
    }
}

impl TernaryBlockAttnResLayer {
    /// Attention forward using ternary Q/K/V/Out projections.
    /// Returns (K, V) for KV sharing.
    fn forward_attention(
        &self,
        hidden: &mut Vec<f32>,
        _ple_input: Option<&[f32]>,
        shared_kv: Option<(&[f32], &[f32])>,
    ) -> (Vec<f32>, Vec<f32>) {
        let hd = self.hidden_dim;
        let seq = hidden.len() / hd;

        let residual = hidden.clone();

        // RMS norm
        let eps = 1e-6f32;
        let mut normed = hidden.clone();
        for s in 0..seq {
            let row = &mut normed[s * hd..(s + 1) * hd];
            let mean_sq: f32 = row.iter().map(|x| x * x).sum::<f32>() / hd as f32;
            let inv_rms = 1.0 / (mean_sq + eps).sqrt();
            for j in 0..hd {
                row[j] = row[j] * inv_rms * self.attn_norm[j];
            }
        }

        // Q/K/V ternary matmul
        let q_raw = self.q_proj.forward(&normed, seq);
        let (k_raw, v_raw, shared) = match shared_kv {
            Some((sk, sv)) => (sk.to_vec(), sv.to_vec(), true),
            None => {
                let k = self.k_proj.forward(&normed, seq);
                let v = self.v_proj.forward(&normed, seq);
                (k, v, false)
            }
        };

        let nh = self.num_heads;
        let nkv = self.num_kv_heads;
        let head_d = self.head_dim;
        let q_dim = nh * head_d;
        let kv_dim = nkv * head_d;

        // Per-head Q/K norms + RoPE
        let mut q =
            crate::model::model_mapper::per_head_rms_norm(&q_raw, &self.q_norm, seq, nh, head_d);
        crate::model::model_mapper::apply_rope(
            &mut q,
            seq,
            nh,
            head_d,
            0,
            self.rope_theta,
            self.partial_rotary_factor,
        );

        let mut k = if shared {
            k_raw.clone()
        } else {
            crate::model::model_mapper::per_head_rms_norm(&k_raw, &self.k_norm, seq, nkv, head_d)
        };
        if !shared {
            crate::model::model_mapper::apply_rope_gqa(
                &mut k,
                seq,
                nkv,
                head_d,
                0,
                self.rope_theta,
                self.partial_rotary_factor,
            );
        }
        let v = if shared {
            v_raw.clone()
        } else {
            crate::model::model_mapper::per_head_rms_norm_no_scale(&v_raw, seq, nkv, head_d)
        };

        // GQA causal attention, scale 1.0
        let mut attn_out = vec![0.0f32; seq * q_dim];
        let heads_per_kv = nh / nkv.max(1);
        for h in 0..nh {
            let kv_h = h / heads_per_kv;
            for t in 0..seq {
                let q_pos = t;
                let mut max_score = f32::NEG_INFINITY;
                let mut scores = vec![0.0f32; q_pos + 1];
                for s in 0..=q_pos {
                    let mut dot = 0.0f32;
                    for d in 0..head_d {
                        dot += q[t * q_dim + h * head_d + d] * k[s * kv_dim + kv_h * head_d + d];
                    }
                    scores[s] = dot;
                    if scores[s] > max_score {
                        max_score = scores[s];
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in 0..=q_pos {
                    scores[s] = (scores[s] - max_score).exp();
                    sum_exp += scores[s];
                }
                for s in 0..=q_pos {
                    scores[s] /= sum_exp;
                }
                for d in 0..head_d {
                    let mut sum = 0.0f32;
                    for s in 0..=q_pos {
                        sum += scores[s] * v[s * kv_dim + kv_h * head_d + d];
                    }
                    attn_out[t * q_dim + h * head_d + d] = sum;
                }
            }
        }

        // Output projection: ternary
        let mut attn_proj = self.out_proj.forward(&attn_out, seq);

        // Post-attention norm
        for s in 0..seq {
            let row = &mut attn_proj[s * hd..(s + 1) * hd];
            let mean_sq: f32 = row.iter().map(|x| x * x).sum::<f32>() / hd as f32;
            let inv_rms = 1.0 / (mean_sq + eps).sqrt();
            for j in 0..hd {
                row[j] = row[j] * inv_rms * self.post_attn_norm[j];
            }
        }

        // Residual
        for i in 0..hidden.len() {
            hidden[i] = residual[i] + attn_proj[i];
        }

        if shared_kv.is_some() {
            (vec![], vec![])
        } else {
            (k, v)
        }
    }

    /// FFN forward: MoE (ternary experts) or dense FFN (ternary weights).
    fn forward_ffn(&self, hidden: &mut Vec<f32>, _ple_input: Option<&[f32]>) {
        let hd = self.hidden_dim;
        let seq = hidden.len() / hd;
        let residual = hidden.clone();

        // Pre-FFN norm
        let eps = 1e-6f32;
        let mut normed = hidden.clone();
        for s in 0..seq {
            let row = &mut normed[s * hd..(s + 1) * hd];
            let mean_sq: f32 = row.iter().map(|x| x * x).sum::<f32>() / hd as f32;
            let inv_rms = 1.0 / (mean_sq + eps).sqrt();
            for j in 0..hd {
                row[j] = row[j] * inv_rms * self.ffn_norm[j];
            }
        }

        let ffn_out = if let Some(ref moe) = self.moe {
            moe.forward(&normed, seq)
        } else if self.ffn_gate.is_some() {
            // Dense FFN with ternary weights
            let gate = self.ffn_gate.as_ref().unwrap().forward(&normed, seq);
            let up = self.ffn_up.as_ref().unwrap().forward(&normed, seq);
            let inter_dim = gate.len() / seq;
            let mut intermediate = vec![0.0f32; seq * inter_dim];
            for i in 0..seq * inter_dim {
                if self.use_gelu {
                    let x = gate[i];
                    let tanh_arg = 0.7978845608 * (x + 0.044715 * x * x * x);
                    intermediate[i] = 0.5 * x * (1.0 + tanh_arg.tanh());
                } else {
                    let silu = gate[i] / (1.0 + (-gate[i]).exp());
                    intermediate[i] = silu * up[i];
                }
            }
            self.ffn_down.as_ref().unwrap().forward(&intermediate, seq)
        } else {
            vec![0.0f32; seq * hd]
        };

        // Residual
        for i in 0..hidden.len() {
            hidden[i] = residual[i] + ffn_out[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Weight Mapping: MappedModel → CpuBlockAttnResModel
// ---------------------------------------------------------------------------

/// Convert every dense FFN in a CpuBlockAttnResModel to MoE.
/// FerrisRes ALWAYS produces MoE models — even from a dense teacher.
///
/// Expert 0: exact copy of dense FFN (preserves teacher knowledge).
/// Experts 1..N: dense FFN + Gaussian noise (perturbation init).
/// Router: small random init so initial routing is near-uniform.
pub fn dense_ffn_to_moe(
    model: &mut CpuBlockAttnResModel,
    num_experts: usize,
    top_k: usize,
    noise_stddev: f32,
) {
    use rand::Rng;
    let mut rng = rand::thread_rng();

    for layer in &mut model.layers {
        // Only convert layers that still have dense FFN
        let (gate, up, down, use_gelu, inter_dim) =
            match (&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down) {
                (Some(g), Some(u), Some(d)) => {
                    let idim = g.out_features();
                    (g.weight(), u.weight(), d.weight(), layer.use_gelu, idim)
                }
                _ => continue, // Already MoE or no FFN
            };

        let hd = layer.hidden_dim;
        let mut moe = crate::model::cpu_moe::CpuMoELayer::new(hd, inter_dim, num_experts, top_k);
        moe.use_gelu = use_gelu;

        // Router: small random init (near-uniform routing initially)
        moe.gate_weights = (0..num_experts * hd)
            .map(|_| rng.gen::<f32>() * noise_stddev * 2.0 - noise_stddev)
            .collect();

        // Expert 0: exact copy of dense FFN → ternary
        moe.expert_gate[0] = crate::model::cpu_moe::TernaryExpert::from_fp32(&gate, inter_dim, hd);
        moe.expert_up[0] = crate::model::cpu_moe::TernaryExpert::from_fp32(&up, inter_dim, hd);
        moe.expert_down[0] = crate::model::cpu_moe::TernaryExpert::from_fp32(&down, hd, inter_dim);

        // Experts 1..N: dense FFN + perturbation noise → ternary
        for e in 1..num_experts {
            let g_noised: Vec<f32> = gate
                .iter()
                .map(|&w| w + rng.gen::<f32>() * noise_stddev * 2.0 - noise_stddev)
                .collect();
            let u_noised: Vec<f32> = up
                .iter()
                .map(|&w| w + rng.gen::<f32>() * noise_stddev * 2.0 - noise_stddev)
                .collect();
            let d_noised: Vec<f32> = down
                .iter()
                .map(|&w| w + rng.gen::<f32>() * noise_stddev * 2.0 - noise_stddev)
                .collect();
            moe.expert_gate[e] =
                crate::model::cpu_moe::TernaryExpert::from_fp32(&g_noised, inter_dim, hd);
            moe.expert_up[e] =
                crate::model::cpu_moe::TernaryExpert::from_fp32(&u_noised, inter_dim, hd);
            moe.expert_down[e] =
                crate::model::cpu_moe::TernaryExpert::from_fp32(&d_noised, hd, inter_dim);
        }

        // Replace dense FFN with MoE
        layer.ffn_gate = None;
        layer.ffn_up = None;
        layer.ffn_down = None;
        layer.moe = Some(moe);
    }
}

/// Compute MoE load balancing auxiliary loss.
/// `balance_loss = num_experts * Σ(f_i × P_i)`
/// where f_i = fraction of tokens routed to expert i,
///       P_i = mean router probability for expert i.
/// This prevents router collapse (all tokens going to one expert).
pub fn moe_load_balance_loss(
    gate_logits: &[f32], // [seq, num_experts] raw router logits
    num_experts: usize,
    seq: usize,
) -> f32 {
    let mut f = vec![0.0f32; num_experts]; // fraction of tokens per expert
    let mut p = vec![0.0f32; num_experts]; // mean router prob per expert

    for t in 0..seq {
        let offset = t * num_experts;
        let logits = &gate_logits[offset..offset + num_experts];

        // Softmax to get probabilities
        let max_l = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0f32;
        let mut probs = vec![0.0f32; num_experts];
        for (i, &l) in logits.iter().enumerate() {
            probs[i] = (l - max_l).exp();
            sum_exp += probs[i];
        }
        for p_i in &mut probs {
            *p_i /= sum_exp;
        }

        // Accumulate mean probabilities and top-k fractions
        for (i, &prob) in probs.iter().enumerate() {
            p[i] += prob;
        }
        // For top-k=2, count tokens routed to each expert
        let mut indexed: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        for &(_, _top_prob) in &indexed[..2.min(num_experts)] {
            // Distribute fractionally by probability
            // Simplified: just count the top-k as 1 each
        }
        // Track which experts got selected (top-1 for simplicity)
        f[indexed[0].0] += 1.0;
    }

    // Normalize
    for p_i in &mut p {
        *p_i /= seq as f32;
    }
    for f_i in &mut f {
        *f_i /= seq as f32;
    }

    // Load balance loss: num_experts * Σ(f_i * P_i)
    num_experts as f32
        * f.iter()
            .zip(p.iter())
            .map(|(&fi, &pi)| fi * pi)
            .sum::<f32>()
}

/// Convert a loaded Gemma 4 model into a CpuBlockAttnResModel for distillation.
/// This preserves ALL weights — the student starts from the teacher's knowledge.
/// The conversion maps Gemma 4 architecture to BlockAttnRes with per-layer config.
pub fn mapped_model_to_block_attnres(teacher: &MappedModel) -> CpuBlockAttnResModel {
    let config = &teacher.config;
    let hd = config.hidden_dim;
    let nh = config.num_heads;
    let nkv = config.num_kv_heads;
    let vs = config.vocab_size;
    let first_shared_layer = config
        .num_layers
        .saturating_sub(config.num_kv_shared_layers);

    let layers: Vec<CpuBlockAttnResLayer> = teacher
        .layers
        .iter()
        .enumerate()
        .map(|(layer_idx, layer_weights)| {
            let layer_head_dim = layer_weights.attn.head_dim;
            let layer_q_dim = layer_weights.attn.q_dim;
            let layer_kv_dim = layer_weights.attn.kv_dim;
            let layer_inter_dim = layer_weights.intermediate_dim;
            let is_kv_shared = layer_idx >= first_shared_layer && first_shared_layer > 0;

            // Determine FFN type
            let (ffn_gate, ffn_up, ffn_down, moe, use_gelu) = match &layer_weights.ffn {
                FfnWeights::Dense {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => {
                    // Gate is stored transposed in model_mapper: [hd, inter_dim]
                    // CpuLinear expects [in_features, out_features] for matmul(input, weight)
                    // AttnWeights stores: q_proj is [hd, q_dim] (transposed for matmul)
                    // Same convention for gate_proj
                    (
                        Some(CpuLinear::from_weight(
                            gate_proj.clone(),
                            hd,
                            layer_inter_dim,
                        )),
                        Some(CpuLinear::from_weight(up_proj.clone(), hd, layer_inter_dim)),
                        Some(CpuLinear::from_weight(
                            down_proj.clone(),
                            layer_inter_dim,
                            hd,
                        )),
                        None,
                        matches!(config.ffn_activation, FfnActivation::GeluTanh),
                    )
                }
                FfnWeights::Moe {
                    router,
                    expert_gates,
                    expert_ups,
                    expert_downs,
                    ..
                } => {
                    let mut moe_layer =
                        CpuMoELayer::new(hd, layer_inter_dim, config.num_experts, config.top_k);
                    moe_layer.gate_weights = router.clone();
                    moe_layer.expert_gate = expert_gates
                        .iter()
                        .map(|g| {
                            crate::model::cpu_moe::TernaryExpert::from_fp32(g, layer_inter_dim, hd)
                        })
                        .collect();
                    moe_layer.expert_up = expert_ups
                        .iter()
                        .map(|u| {
                            crate::model::cpu_moe::TernaryExpert::from_fp32(u, layer_inter_dim, hd)
                        })
                        .collect();
                    moe_layer.expert_down = expert_downs
                        .iter()
                        .map(|d| {
                            crate::model::cpu_moe::TernaryExpert::from_fp32(d, hd, layer_inter_dim)
                        })
                        .collect();
                    let use_gelu = matches!(config.ffn_activation, FfnActivation::GeluTanh);
                    moe_layer.use_gelu = use_gelu;
                    (None, None, None, Some(moe_layer), use_gelu)
                }
            };

            let mut cpu_layer =
                CpuBlockAttnResLayer::new(hd, nh, nkv, layer_head_dim, layer_inter_dim);
            cpu_layer.layer_number = layer_idx;

            // Attention weights — stored in model_mapper as transposed for matmul(input, weight)
            // q_proj: [hd, q_dim], k_proj: [hd, kv_dim], v_proj: [hd, kv_dim], o_proj: [q_dim, hd]
            cpu_layer.q_proj =
                CpuLinear::from_weight(layer_weights.attn.q_proj.clone(), hd, layer_q_dim);
            cpu_layer.k_proj =
                CpuLinear::from_weight(layer_weights.attn.k_proj.clone(), hd, layer_kv_dim);
            cpu_layer.v_proj =
                CpuLinear::from_weight(layer_weights.attn.v_proj.clone(), hd, layer_kv_dim);
            cpu_layer.out_proj =
                CpuLinear::from_weight(layer_weights.attn.o_proj.clone(), layer_q_dim, hd);

            // Norms
            cpu_layer.attn_norm =
                CpuRmsNorm::from_weight(layer_weights.attn.input_norm.clone(), 1e-6);
            cpu_layer.q_norm = CpuRmsNorm::from_weight(layer_weights.attn.q_norm.clone(), 1e-6);
            cpu_layer.k_norm = CpuRmsNorm::from_weight(layer_weights.attn.k_norm.clone(), 1e-6);
            cpu_layer.v_norm = CpuRmsNorm::new(layer_head_dim, 1e-6); // V has no learned weights in Gemma 4
            cpu_layer.post_attn_norm =
                CpuRmsNorm::from_weight(layer_weights.attn.post_attn_norm.clone(), 1e-6);
            cpu_layer.pre_ffn_norm =
                CpuRmsNorm::from_weight(layer_weights.pre_ffn_norm.clone(), 1e-6);
            cpu_layer.post_ffn_norm =
                CpuRmsNorm::from_weight(layer_weights.post_ffn_norm.clone(), 1e-6);

            // FFN
            cpu_layer.ffn_gate = ffn_gate;
            cpu_layer.ffn_up = ffn_up;
            cpu_layer.ffn_down = ffn_down;
            cpu_layer.moe = moe;
            cpu_layer.use_gelu = use_gelu;

            // Layer scalar
            cpu_layer.layer_scalar = layer_weights.layer_scalar;

            // PLE per-layer weights
            if let Some(ref gate_w) = layer_weights.per_layer_input_gate {
                cpu_layer.ple_input_gate = Some(CpuLinear::from_weight(
                    gate_w.clone(),
                    hd,
                    config.hidden_size_per_layer_input.unwrap_or(0),
                ));
            }
            if let Some(ref proj_w) = layer_weights.per_layer_projection {
                cpu_layer.ple_projection = Some(CpuLinear::from_weight(
                    proj_w.clone(),
                    config.hidden_size_per_layer_input.unwrap_or(0),
                    hd,
                ));
            }
            if let Some(ref norm_w) = layer_weights.post_per_layer_input_norm {
                cpu_layer.ple_post_norm = Some(CpuRmsNorm::from_weight(norm_w.clone(), 1e-6));
            }

            // RoPE parameters
            cpu_layer.rope_theta = layer_weights.rope_theta;
            cpu_layer.partial_rotary_factor = layer_weights.partial_rotary_factor;

            // KV sharing
            cpu_layer.kv_shared = is_kv_shared;

            cpu_layer
        })
        .collect();

    // LM head: stored as [hd, vs] in model_mapper (transposed for matmul)
    let lm_head = teacher.lm_head.clone();

    // Block-MoE-Res structure: the teacher's own full-attention layers
    // (Gemma) or the uniform layer split (dense). The old code hardcoded
    // E2B's 7 × 5 boundaries here for every model.
    let boundary_layers = config.block_summary_injection_points();
    let num_blocks = boundary_layers.len().max(1);
    let layers_per_block = (config.num_layers + num_blocks - 1) / num_blocks;

    CpuBlockAttnResModel {
        halting: None,
        halting_head: None,
        layers,
        embed_tokens: teacher.embed_tokens.clone(),
        lm_head,
        final_norm: teacher.final_norm.clone(),
        hidden_dim: hd,
        vocab_size: vs,
        num_layers: config.num_layers,
        visits: 1,
        loop_groups: Vec::new(),
        attention: crate::model::linear_attention::AttentionPattern::Full,
        kv_sharing: KvSharing::PerVisit,
        local_window: 0,
        final_logit_softcapping: config.final_logit_softcapping,

        // PLE model-level weights
        ple_model_projection: teacher.ple_model_projection.clone(),
        ple_projection_norm: teacher.ple_projection_norm.clone(),
        embed_tokens_per_layer: teacher.embed_tokens_per_layer.clone(),
        hidden_size_per_layer_input: config.hidden_size_per_layer_input.unwrap_or(0),
        num_kv_shared_layers: config.num_kv_shared_layers,

        block_config: BlockConfig {
            num_blocks,
            layers_per_block,
            boundary_layers,
            attn_res_proj: vec![0.0f32; hd * hd], // identity init [hd, hd]
            attn_res_norm: vec![1.0f32; hd],      // norm weights = 1.0 (identity)
        },

        // LoRA: initialized to None. Call attach_lora() to add adapters.
        lora_manager: None,
        mtp: None,
    }
}

/// Merge LoRA delta into a CpuLinear's ternary weights.
/// Dequantize → merge → re-quantize in-place.

/// Apply LoRA delta (A @ B * scaling) to FP32 weights in-place.
fn apply_lora_delta(fp32_weights: &mut [f32], lora_layer: &crate::training::lora::LoraLayer) {
    let a = lora_layer.lora_a();
    let b = lora_layer.lora_b();
    let rank = lora_layer.rank();
    let in_f = lora_layer.in_features();
    let out_f = lora_layer.out_features();
    let scaling = lora_layer.scaling();

    // ΔW = B @ A * scaling, shape [out_f × in_f]
    for o in 0..out_f {
        for d in 0..in_f {
            let mut delta = 0.0f32;
            for r in 0..rank {
                delta += b[o * rank + r] * a[r * in_f + d];
            }
            fp32_weights[o * in_f + d] += delta * scaling;
        }
    }
}

/// Merge LoRA delta into a CpuLinear's ternary weights.
fn merge_lora_into_linear(
    linear: &mut crate::model::cpu_linear::CpuLinear,
    lora_layer: &crate::training::lora::LoraLayer,
) {
    use crate::model::ternary::{pack_ternary, quantize_ternary};

    let scale = linear.scale();

    // Dequantize: FP32 = ternary_i8 * scale
    let mut fp32_weights: Vec<f32> = linear
        .ternary_values()
        .iter()
        .map(|&v| v as f32 * scale)
        .collect();

    // Merge LoRA delta
    apply_lora_delta(&mut fp32_weights, lora_layer);

    // Re-quantize to ternary
    let (new_ternary, new_scale) = quantize_ternary(&fp32_weights);
    let new_packed = pack_ternary(&new_ternary);

    linear.update_weights(new_ternary, new_packed, new_scale);
}

/// Merge LoRA delta into a TernaryExpert's weights.
fn merge_lora_into_expert(
    expert: &mut crate::model::cpu_moe::TernaryExpert,
    lora_layer: &crate::training::lora::LoraLayer,
) {
    use crate::model::ternary::{pack_ternary, quantize_ternary};

    let scale = expert.scale;

    // Dequantize
    let mut fp32_weights: Vec<f32> = expert.values.iter().map(|&v| v as f32 * scale).collect();

    // Merge LoRA delta
    apply_lora_delta(&mut fp32_weights, lora_layer);

    // Re-quantize
    let (new_ternary, new_scale) = quantize_ternary(&fp32_weights);
    let new_packed = pack_ternary(&new_ternary);

    expert.values = new_ternary;
    expert.packed = new_packed;
    expert.scale = new_scale;
}

/// Pre-computed GPU weight cache for the student model.
/// Converts all ternary weights to GPU-ready u32 format once,
/// avoiding per-step repacking overhead.
pub struct GpuWeightCache {
    /// Per-layer cached weights: [q, k, v, o, experts...]
    pub layers: Vec<GpuLayerWeights>,
}

pub struct GpuLayerWeights {
    pub q_packed: Vec<u32>,
    pub q_scales: Vec<f32>,
    pub k_packed: Vec<u32>,
    pub k_scales: Vec<f32>,
    pub v_packed: Vec<u32>,
    pub v_scales: Vec<f32>,
    pub o_packed: Vec<u32>,
    pub o_scales: Vec<f32>,
    /// MoE expert weights: [expert_idx][gate, up, down]
    pub moe_experts: Option<Vec<Vec<(Vec<u32>, Vec<f32>)>>>,
    /// Dense FFN: gate, up, down
    pub ffn_gate: Option<(Vec<u32>, Vec<f32>)>,
    pub ffn_up: Option<(Vec<u32>, Vec<f32>)>,
    pub ffn_down: Option<(Vec<u32>, Vec<f32>)>,
}

impl GpuWeightCache {
    /// Pre-compute GPU weight cache from the student model.
    /// Call once after model creation, before any GPU inference.
    pub fn build(model: &CpuBlockAttnResModel) -> Self {
        let mut layers = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            let (q_packed, q_scales) = layer.q_proj.gpu_packed();
            let (k_packed, k_scales) = layer.k_proj.gpu_packed();
            let (v_packed, v_scales) = layer.v_proj.gpu_packed();
            let (o_packed, o_scales) = layer.out_proj.gpu_packed();

            let moe_experts = layer.moe.as_ref().map(|moe| {
                (0..moe.num_experts)
                    .map(|ei| {
                        let mut expert_weights = Vec::new();
                        // gate, up, down
                        expert_weights.push(moe.expert_gate[ei].gpu_packed());
                        expert_weights.push(moe.expert_up[ei].gpu_packed());
                        expert_weights.push(moe.expert_down[ei].gpu_packed());
                        expert_weights
                    })
                    .collect::<Vec<_>>()
            });

            let ffn_gate = layer.ffn_gate.as_ref().map(|g| g.gpu_packed());
            let ffn_up = layer.ffn_up.as_ref().map(|u| u.gpu_packed());
            let ffn_down = layer.ffn_down.as_ref().map(|d| d.gpu_packed());

            layers.push(GpuLayerWeights {
                q_packed,
                q_scales,
                k_packed,
                k_scales,
                v_packed,
                v_scales,
                o_packed,
                o_scales,
                moe_experts,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }
        GpuWeightCache { layers }
    }
}

/// GPU VRAM-resident weight cache.
/// Uploads all packed weights to GPU buffers once, avoids per-step upload.
/// Holds wgpu buffer references — must stay alive during inference.
pub struct GpuVramCache {
    pub layers: Vec<GpuVramLayer>,
    pub total_vram_bytes: usize,
}

pub struct GpuVramLayer {
    pub q_weights: crate::compute::GpuBuffer,
    pub q_scales: crate::compute::GpuBuffer,
    pub k_weights: crate::compute::GpuBuffer,
    pub k_scales: crate::compute::GpuBuffer,
    pub v_weights: crate::compute::GpuBuffer,
    pub v_scales: crate::compute::GpuBuffer,
    pub o_weights: crate::compute::GpuBuffer,
    pub o_scales: crate::compute::GpuBuffer,
    /// MoE experts: [expert_idx][gate_weights, gate_scales, up_weights, up_scales, down_weights, down_scales]
    pub moe_experts: Option<Vec<GpuVramExpert>>,
    /// Dense FFN
    pub ffn_gate: Option<(crate::compute::GpuBuffer, crate::compute::GpuBuffer)>,
    pub ffn_up: Option<(crate::compute::GpuBuffer, crate::compute::GpuBuffer)>,
    pub ffn_down: Option<(crate::compute::GpuBuffer, crate::compute::GpuBuffer)>,
}

pub struct GpuVramExpert {
    pub gate_weights: crate::compute::GpuBuffer,
    pub gate_scales: crate::compute::GpuBuffer,
    pub up_weights: crate::compute::GpuBuffer,
    pub up_scales: crate::compute::GpuBuffer,
    pub down_weights: crate::compute::GpuBuffer,
    pub down_scales: crate::compute::GpuBuffer,
}

impl GpuVramCache {
    /// Upload all weights from a pre-computed GpuWeightCache to GPU VRAM.
    /// Returns the VRAM cache with resident buffers.
    pub fn upload(
        weight_cache: &GpuWeightCache,
        gpu: &crate::model::gpu_forward::GpuMatmulAccelerator,
    ) -> anyhow::Result<Self> {
        let device = gpu.device();
        let queue = gpu.queue();
        let mut total_bytes = 0usize;

        let mut upload_buf =
            |data: &[u8], label: &str| -> anyhow::Result<crate::compute::GpuBuffer> {
                let buf = crate::compute::GpuBuffer::new(device, data.len(), Some(label))?;
                queue.write_buffer(buf.buffer(), 0, data);
                total_bytes += data.len();
                Ok(buf)
            };

        let mut layers = Vec::with_capacity(weight_cache.layers.len());

        for (li, lw) in weight_cache.layers.iter().enumerate() {
            let q_weights =
                upload_buf(bytemuck::cast_slice(&lw.q_packed), &format!("l{}_q_w", li))?;
            let q_scales = upload_buf(bytemuck::cast_slice(&lw.q_scales), &format!("l{}_q_s", li))?;
            let k_weights =
                upload_buf(bytemuck::cast_slice(&lw.k_packed), &format!("l{}_k_w", li))?;
            let k_scales = upload_buf(bytemuck::cast_slice(&lw.k_scales), &format!("l{}_k_s", li))?;
            let v_weights =
                upload_buf(bytemuck::cast_slice(&lw.v_packed), &format!("l{}_v_w", li))?;
            let v_scales = upload_buf(bytemuck::cast_slice(&lw.v_scales), &format!("l{}_v_s", li))?;
            let o_weights =
                upload_buf(bytemuck::cast_slice(&lw.o_packed), &format!("l{}_o_w", li))?;
            let o_scales = upload_buf(bytemuck::cast_slice(&lw.o_scales), &format!("l{}_o_s", li))?;

            let moe_experts = lw
                .moe_experts
                .as_ref()
                .map(|experts| {
                    experts
                        .iter()
                        .enumerate()
                        .map(|(ei, ew)| {
                            Ok(GpuVramExpert {
                                gate_weights: upload_buf(
                                    bytemuck::cast_slice(&ew[0].0),
                                    &format!("l{}_e{}_gw", li, ei),
                                )?,
                                gate_scales: upload_buf(
                                    bytemuck::cast_slice(&ew[0].1),
                                    &format!("l{}_e{}_gs", li, ei),
                                )?,
                                up_weights: upload_buf(
                                    bytemuck::cast_slice(&ew[1].0),
                                    &format!("l{}_e{}_uw", li, ei),
                                )?,
                                up_scales: upload_buf(
                                    bytemuck::cast_slice(&ew[1].1),
                                    &format!("l{}_e{}_us", li, ei),
                                )?,
                                down_weights: upload_buf(
                                    bytemuck::cast_slice(&ew[2].0),
                                    &format!("l{}_e{}_dw", li, ei),
                                )?,
                                down_scales: upload_buf(
                                    bytemuck::cast_slice(&ew[2].1),
                                    &format!("l{}_e{}_ds", li, ei),
                                )?,
                            })
                        })
                        .collect::<anyhow::Result<Vec<_>>>()
                })
                .transpose()?;

            let ffn_gate = lw
                .ffn_gate
                .as_ref()
                .map(|(w, s)| -> anyhow::Result<_> {
                    Ok((
                        upload_buf(bytemuck::cast_slice(w), &format!("l{}_fg_w", li))?,
                        upload_buf(bytemuck::cast_slice(s), &format!("l{}_fg_s", li))?,
                    ))
                })
                .transpose()?;
            let ffn_up = lw
                .ffn_up
                .as_ref()
                .map(|(w, s)| -> anyhow::Result<_> {
                    Ok((
                        upload_buf(bytemuck::cast_slice(w), &format!("l{}_fu_w", li))?,
                        upload_buf(bytemuck::cast_slice(s), &format!("l{}_fu_s", li))?,
                    ))
                })
                .transpose()?;
            let ffn_down = lw
                .ffn_down
                .as_ref()
                .map(|(w, s)| -> anyhow::Result<_> {
                    Ok((
                        upload_buf(bytemuck::cast_slice(w), &format!("l{}_fd_w", li))?,
                        upload_buf(bytemuck::cast_slice(s), &format!("l{}_fd_s", li))?,
                    ))
                })
                .transpose()?;

            layers.push(GpuVramLayer {
                q_weights,
                q_scales,
                k_weights,
                k_scales,
                v_weights,
                v_scales,
                o_weights,
                o_scales,
                moe_experts,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        Ok(GpuVramCache {
            layers,
            total_vram_bytes: total_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference implementation of the serial attention loop, kept in the test
    /// so the parallel prefill path is checked against the arithmetic it
    /// replaced rather than against itself.
    #[allow(clippy::too_many_arguments)]
    fn attention_reference(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        q_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        q_dim: usize,
        kv_dim: usize,
    ) -> Vec<f32> {
        let heads_per_kv = num_heads / num_kv_heads;
        let mut out = vec![0.0f32; q_len * q_dim];
        for h in 0..num_heads {
            let kv_h = h / heads_per_kv;
            for t in 0..q_len {
                let q_pos = kv_len - q_len + t;
                let mut scores = vec![0.0f32; q_pos + 1];
                let mut max_score = f32::NEG_INFINITY;
                for s in 0..=q_pos {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot +=
                            q[t * q_dim + h * head_dim + d] * k[s * kv_dim + kv_h * head_dim + d];
                    }
                    scores[s] = dot;
                    if scores[s] > max_score {
                        max_score = scores[s];
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in 0..=q_pos {
                    scores[s] = (scores[s] - max_score).exp();
                    sum_exp += scores[s];
                }
                for s in 0..=q_pos {
                    scores[s] /= sum_exp;
                }
                for d in 0..head_dim {
                    let mut sum = 0.0f32;
                    for s in 0..=q_pos {
                        sum += scores[s] * v[s * kv_dim + kv_h * head_dim + d];
                    }
                    out[t * q_dim + h * head_dim + d] = sum;
                }
            }
        }
        out
    }

    // ---- Shared-across-visits KV mode (`docs/looped-inference-memory.md` §5) ----

    use crate::model::cpu_linear::{CpuLinear, CpuRmsNorm};

    /// Deterministic pseudo-random weights, so every run builds the same model.
    fn det_weights(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 40) as f32) / ((1u64 << 23) as f32) - 1.0) * scale
            })
            .collect()
    }

    const TINY_HIDDEN: usize = 8;
    const TINY_VOCAB: usize = 16;
    const TINY_LAYERS: usize = 2;
    const TINY_TOKENS: [u32; 5] = [1, 4, 2, 7, 3];

    /// Two-layer, one-block model with every weight derived from `seed`.
    ///
    /// `head_dim = 4`, `num_heads = 2`, `num_kv_heads = 1`, `inter_dim = 16`.
    fn tiny_model(
        kv_sharing: KvSharing,
        local_window: usize,
        visits: usize,
    ) -> CpuBlockAttnResModel {
        let hd = TINY_HIDDEN;
        let (heads, kv_heads, head_dim, inter) = (2usize, 1usize, 4usize, 16usize);
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;

        let layers = (0..TINY_LAYERS)
            .map(|idx| {
                let s = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(idx as u64 + 1);
                CpuBlockAttnResLayer {
                    layer_number: idx,
                    hidden_dim: hd,
                    num_heads: heads,
                    num_kv_heads: kv_heads,
                    head_dim,
                    intermediate_dim: inter,
                    attn_norm: CpuRmsNorm::from_weight(vec![1.0f32; hd], 1e-6),
                    q_proj: CpuLinear::from_weight(det_weights(q_dim * hd, s + 1, 0.2), hd, q_dim),
                    k_proj: CpuLinear::from_weight(
                        det_weights(kv_dim * hd, s + 2, 0.2),
                        hd,
                        kv_dim,
                    ),
                    v_proj: CpuLinear::from_weight(
                        det_weights(kv_dim * hd, s + 3, 0.2),
                        hd,
                        kv_dim,
                    ),
                    out_proj: CpuLinear::from_weight(
                        det_weights(hd * q_dim, s + 4, 0.2),
                        q_dim,
                        hd,
                    ),
                    q_norm: CpuRmsNorm::from_weight(vec![1.0f32; head_dim], 1e-6),
                    k_norm: CpuRmsNorm::from_weight(vec![1.0f32; head_dim], 1e-6),
                    v_norm: CpuRmsNorm::from_weight(vec![1.0f32; kv_dim], 1e-6),
                    post_attn_norm: CpuRmsNorm::from_weight(vec![1.0f32; hd], 1e-6),
                    pre_ffn_norm: CpuRmsNorm::from_weight(vec![1.0f32; hd], 1e-6),
                    ffn_gate: Some(CpuLinear::from_weight(
                        det_weights(inter * hd, s + 5, 0.2),
                        hd,
                        inter,
                    )),
                    ffn_up: Some(CpuLinear::from_weight(
                        det_weights(inter * hd, s + 6, 0.2),
                        hd,
                        inter,
                    )),
                    ffn_down: Some(CpuLinear::from_weight(
                        det_weights(hd * inter, s + 7, 0.2),
                        inter,
                        hd,
                    )),
                    moe: None,
                    post_ffn_norm: CpuRmsNorm::from_weight(vec![1.0f32; hd], 1e-6),
                    layer_scalar: 1.0,
                    ple_input_gate: None,
                    ple_projection: None,
                    ple_post_norm: None,
                    rope_theta: 10_000.0,
                    partial_rotary_factor: 1.0,
                    use_gelu: false,
                    kv_shared: false,
                }
            })
            .collect();

        CpuBlockAttnResModel {
            halting: None,
            halting_head: None,
            layers,
            embed_tokens: det_weights(TINY_VOCAB * hd, 0xDEAD_BEEF, 0.2),
            lm_head: det_weights(hd * TINY_VOCAB, 0xFEED_FACE, 0.2),
            final_norm: vec![1.0f32; hd],
            hidden_dim: hd,
            vocab_size: TINY_VOCAB,
            num_layers: TINY_LAYERS,
            visits,
            loop_groups: Vec::new(),
            attention: crate::model::linear_attention::AttentionPattern::Full,
            kv_sharing,
            local_window,
            final_logit_softcapping: None,
            ple_model_projection: None,
            ple_projection_norm: None,
            embed_tokens_per_layer: None,
            hidden_size_per_layer_input: 0,
            num_kv_shared_layers: 0,
            block_config: BlockConfig {
                num_blocks: 1,
                layers_per_block: TINY_LAYERS,
                boundary_layers: vec![1],
                attn_res_proj: vec![0.0; hd * hd],
                attn_res_norm: vec![1.0; hd],
            },
            lora_manager: None,
            mtp: None,
        }
    }

    fn tiny_cache(
        model: &CpuBlockAttnResModel,
    ) -> crate::inference::student_kv_cache::ModelKVCache {
        let kv_dims =
            vec![model.layers[0].num_kv_heads * model.layers[0].head_dim; model.num_layers];
        crate::inference::student_kv_cache::ModelKVCache::new(
            model.num_layers,
            model.hidden_dim,
            &kv_dims,
            model.block_config.layers_per_block,
            model.hidden_size_per_layer_input,
        )
    }

    #[test]
    fn prefill_attention_matches_serial_reference() {
        let (heads, kv_heads, head_dim) = (8usize, 2usize, 4usize);
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let (q_len, kv_len) = (6usize, 6usize);

        let mut seed = 0x51EE_D001u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        let q: Vec<f32> = (0..q_len * q_dim).map(|_| next()).collect();
        let k: Vec<f32> = (0..kv_len * kv_dim).map(|_| next()).collect();
        let v: Vec<f32> = (0..kv_len * kv_dim).map(|_| next()).collect();

        let layer = CpuBlockAttnResLayer::new(16, heads, kv_heads, head_dim, 16);
        let parallel = layer.cpu_attention_cached(
            &q, &k, &v, q_len, kv_len, heads, kv_heads, head_dim, q_dim, kv_dim,
        );
        let reference = attention_reference(
            &q, &k, &v, q_len, kv_len, heads, kv_heads, head_dim, q_dim, kv_dim,
        );

        assert_eq!(parallel.len(), reference.len());
        let mut worst = 0.0f32;
        for (&a, &b) in parallel.iter().zip(&reference) {
            worst = worst.max((a - b).abs());
        }
        assert_eq!(
            worst, 0.0,
            "parallel attention differs from the serial loop by {worst}"
        );
    }

    /// SHA-256 of the raw f32 little-endian bytes. Two logit vectors have the
    /// same digest iff they are bit-identical, which is what criterion 1 asks.
    fn logits_sha256(logits: &[f32]) -> String {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        for value in logits {
            hasher.update(value.to_le_bytes());
        }
        let digest = hasher.finalize();
        digest.iter().map(|byte| format!("{:02x}", byte)).collect()
    }

    /// Golden digest captured from `origin/int/looped-trainer` (the base this
    /// branch starts from) with the same tiny model, seed and tokens.
    const PER_VISIT_GOLDEN_SHA256: &str =
        "8ecca94672ed2815f15c231425bc5a4281dc341e7f037074df489c057d3586cf";

    /// Criterion 1: the default mode is bit-identical to the per-visit base.
    #[test]
    fn per_visit_logits_are_bit_identical_to_base() {
        assert_eq!(KvSharing::default(), KvSharing::PerVisit);
        let model = tiny_model(KvSharing::default(), 0, 2);
        let logits = model.forward(&TINY_TOKENS);
        assert_eq!(logits.len(), TINY_TOKENS.len() * TINY_VOCAB);
        assert_eq!(
            logits_sha256(&logits),
            PER_VISIT_GOLDEN_SHA256,
            "per-visit logits changed; the default mode must not alter the model"
        );
    }

    /// Golden digest of the fixed-depth cached path (shared KV, three visits,
    /// prefill + three decodes), captured before adaptive halting was wired
    /// in. With halting `None` the digest must not change.
    const CACHED_FIXED_GOLDEN_SHA256: &str =
        "749b5a33ca5370f336888a3717c6d3d686e9dda301fe265a6551870a26c6e1e9";

    #[test]
    fn cached_fixed_depth_logits_are_bit_identical_to_base() {
        let model = tiny_model(KvSharing::FirstVisitShared, 0, 3);
        let mut cache = tiny_cache(&model);
        let mut logits = model.forward_prefill(&TINY_TOKENS, &mut cache);
        for token in [5u32, 2, 9] {
            logits = model.forward_decode(token, &mut cache);
        }
        assert_eq!(
            logits_sha256(&logits),
            CACHED_FIXED_GOLDEN_SHA256,
            "fixed-depth cached logits changed; halting must not alter the disabled path"
        );
    }

    /// Criterion 2: shared mode allocates one slot per layer, not
    /// `layers × visits`.
    #[test]
    fn first_visit_shared_allocates_one_slot_per_layer() {
        let shared = tiny_model(KvSharing::FirstVisitShared, 0, 4);
        let mut cache = tiny_cache(&shared);
        let logits = shared.forward_prefill(&TINY_TOKENS, &mut cache);
        assert_eq!(logits.len(), TINY_TOKENS.len() * TINY_VOCAB);
        assert_eq!(cache.layers.len(), TINY_LAYERS);
        assert_eq!(cache.layers.len(), shared.kv_cache_slots());

        // The contrast: the same loop per-visit still needs 2 × 4 slots.
        let per_visit = tiny_model(KvSharing::PerVisit, 0, 4);
        let mut pv_cache = tiny_cache(&per_visit);
        let _ = per_visit.forward_prefill(&TINY_TOKENS, &mut pv_cache);
        assert_eq!(pv_cache.layers.len(), TINY_LAYERS * 4);
    }

    /// Empty `loop_groups` desugars to the whole-stack `visits` loop, and a
    /// group covering the whole stack must be bit-identical to the scalar
    /// `visits` loop (docs/loop-scope-config.md acceptance #1).
    #[test]
    fn loop_groups_desugar_matches_global_visits() {
        let plain = tiny_model(KvSharing::PerVisit, 0, 3);
        let mut grouped = tiny_model(KvSharing::PerVisit, 0, 3);
        grouped.loop_groups = vec![LoopGroup {
            start: 0,
            end: TINY_LAYERS,
            visits: 3,
            step_embedding: false,
            exit: false,
        }];

        // Budgets and slot counts agree with the scalar loop.
        assert_eq!(plain.layer_visit_budgets(), vec![3; TINY_LAYERS]);
        assert_eq!(grouped.layer_visit_budgets(), vec![3; TINY_LAYERS]);
        assert_eq!(plain.kv_cache_slots(), grouped.kv_cache_slots());

        // And the logits are bit-identical.
        let mut plain_cache = tiny_cache(&plain);
        let mut grouped_cache = tiny_cache(&grouped);
        let a = plain.forward_prefill(&TINY_TOKENS, &mut plain_cache);
        let b = grouped.forward_prefill(&TINY_TOKENS, &mut grouped_cache);
        assert_eq!(a, b);
    }

    /// A per-visit schedule (U-Loop style, arXiv 2612.41726) desugars to the
    /// same per-layer budgets as the equivalent explicit groups, and a bad
    /// schedule is refused by name before training starts.
    #[test]
    fn loop_schedule_desugars_to_per_layer_budgets() {
        // Contracting schedule: layer 0 loops twice, layer 0ne once.
        let groups = crate::model::cpu_block_attn_res::loop_groups_from_schedule(
            &[(0, 1, Some(2)), (1, 2, Some(1))],
            2,
            TINY_LAYERS,
        )
        .expect("valid schedule");
        assert_eq!(
            groups,
            vec![
                LoopGroup {
                    start: 0,
                    end: 1,
                    visits: 2,
                    step_embedding: false,
                    exit: false
                },
                LoopGroup {
                    start: 1,
                    end: 2,
                    visits: 1,
                    step_embedding: false,
                    exit: false
                },
            ]
        );
        assert_eq!(loop_group_budgets(&groups, 2, TINY_LAYERS), vec![2, 1]);

        // Overlapping segments are refused by name.
        let err = crate::model::cpu_block_attn_res::loop_groups_from_schedule(
            &[(0, 2, Some(2)), (1, 2, Some(2))],
            2,
            TINY_LAYERS,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("overlap"), "{err}");

        // A schedule whose maximum visits disagrees with the global visits
        // is refused by name (same rule as explicit groups).
        let err = crate::model::cpu_block_attn_res::loop_groups_from_schedule(
            &[(0, 1, Some(3)), (1, 2, Some(1))],
            2,
            TINY_LAYERS,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("must agree"), "{err}");
    }

    /// Per-layer slot accounting: Σ over layers of `slots(layer)`, where a
    /// layer that runs once costs one slot and a looping layer costs
    /// `visits` (per-visit) or `1 + local_window` (shared) — acceptance #2.
    #[test]
    fn loop_groups_slot_count() {
        let group = |start: usize, end: usize, visits: usize| LoopGroup {
            start,
            end,
            visits,
            step_embedding: false,
            exit: false,
        };
        let groups = || vec![group(0, 1, 1), group(1, 2, 3)];

        let mut per_visit = tiny_model(KvSharing::PerVisit, 0, 1);
        per_visit.loop_groups = groups();
        assert_eq!(per_visit.layer_visit_budgets(), vec![1, 3]);
        assert_eq!(per_visit.kv_cache_slots(), 1 + 3);

        let mut shared = tiny_model(KvSharing::FirstVisitShared, 1, 1);
        shared.loop_groups = groups();
        // Layer 0 runs once: one slot. Layer 1 loops: shared prefix plus a
        // one-slot ring, so two slots — not three.
        assert_eq!(shared.kv_cache_slots(), 1 + (1 + 1));
    }

    /// A grouped scope changes the computation where layers loop: looping one
    /// layer three times must move the logits away from the single-visit
    /// model, while the cache still allocates per budget.
    #[test]
    fn loop_groups_change_logits_where_layers_loop() {
        let plain = tiny_model(KvSharing::PerVisit, 0, 1);
        let mut grouped = tiny_model(KvSharing::PerVisit, 0, 1);
        grouped.loop_groups = vec![LoopGroup {
            start: 1,
            end: 2,
            visits: 3,
            step_embedding: false,
            exit: false,
        }];

        let mut a_cache = tiny_cache(&plain);
        let mut b_cache = tiny_cache(&grouped);
        let a = plain.forward_prefill(&TINY_TOKENS, &mut a_cache);
        let b = grouped.forward_prefill(&TINY_TOKENS, &mut b_cache);
        assert_ne!(a, b, "looping layer 1 three times must change the output");
        assert_eq!(grouped.kv_cache_slots(), 1 + 3);
    }

    /// Malformed scopes are refused by name: overlap, out-of-bounds, empty
    /// range, zero visits, two exits, and visits disagreement.
    #[test]
    fn loop_groups_validation_refuses_bad_scopes() {
        let group = |start: usize, end: usize, visits: usize| LoopGroup {
            start,
            end,
            visits,
            step_embedding: false,
            exit: false,
        };

        let err =
            validate_loop_groups(&[group(0, 2, 3), group(1, 2, 3)], TINY_LAYERS, 0).unwrap_err();
        assert!(format!("{err}").contains("overlap"), "{err}");

        let err =
            validate_loop_groups(&[group(0, TINY_LAYERS + 1, 3)], TINY_LAYERS, 0).unwrap_err();
        assert!(format!("{err}").contains("exceeds"), "{err}");

        let err = validate_loop_groups(&[group(1, 1, 3)], TINY_LAYERS, 0).unwrap_err();
        assert!(format!("{err}").contains("empty"), "{err}");

        let err = validate_loop_groups(&[group(0, 1, 0)], TINY_LAYERS, 0).unwrap_err();
        assert!(format!("{err}").contains("visits=0"), "{err}");

        let mut first = group(0, 1, 3);
        first.exit = true;
        let mut second = group(1, 2, 3);
        second.exit = true;
        let err = validate_loop_groups(&[first, second], TINY_LAYERS, 0).unwrap_err();
        assert!(format!("{err}").contains("exit"), "{err}");

        let err = validate_loop_groups(&[group(0, 2, 2)], TINY_LAYERS, 3).unwrap_err();
        assert!(format!("{err}").contains("must agree"), "{err}");
    }

    /// Criterion 3: a shared checkpoint decodes at `visits = 4`, and the same
    /// checkpoint refused under `per_visit` is a named error.
    #[test]
    fn shared_checkpoint_decodes_and_per_visit_load_is_rejected() {
        use crate::model::checkpoint::{load_model_with_kv_sharing, save_model};

        let model = tiny_model(KvSharing::FirstVisitShared, 0, 4);
        let base = std::env::temp_dir().join(format!(
            "frs-kvshare-{}-shared-checkpoint",
            std::process::id()
        ));
        let path = base.to_string_lossy().to_string();
        save_model(&model, &path).expect("save shared checkpoint");

        // The runtime setting matches: load, prefill and decode all succeed.
        let loaded = load_model_with_kv_sharing(&path, KvSharing::FirstVisitShared, 0)
            .expect("shared checkpoint loads in shared mode");
        assert_eq!(loaded.kv_sharing, KvSharing::FirstVisitShared);
        assert_eq!(loaded.local_window, 0);
        assert_eq!(loaded.visits, 4);

        let mut cache = tiny_cache(&loaded);
        let mut logits = loaded.forward_prefill(&TINY_TOKENS[..1], &mut cache);
        for &token in &TINY_TOKENS[1..] {
            logits = loaded.forward_decode(token, &mut cache);
        }
        assert_eq!(logits.len(), TINY_VOCAB);
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "decode produced non-finite logits"
        );
        assert_eq!(
            cache.layers.len(),
            TINY_LAYERS,
            "decode must not grow past one slot per layer"
        );

        // The runtime is configured per-visit: the saved mode differs.
        let err = match load_model_with_kv_sharing(&path, KvSharing::PerVisit, 0) {
            Ok(_) => panic!("a shared checkpoint must not load as per-visit"),
            Err(err) => err,
        };
        match err {
            crate::error::FerrisResError::KvSharingMismatch(msg) => {
                assert!(
                    msg.contains("kv_sharing"),
                    "error must name the setting: {msg}"
                );
            }
            other => panic!("expected KvSharingMismatch, got {other:?}"),
        }

        let _ = std::fs::remove_file(format!("{path}.safetensors"));
        let _ = std::fs::remove_file(format!("{path}.json"));
    }

    /// The local window: `layers × (1 + local_window)` slots when it is on, and
    /// exactly `layers` when it is zero.
    #[test]
    fn local_window_allocates_one_shared_slot_plus_the_window() {
        let window = 3usize;
        let model = tiny_model(KvSharing::FirstVisitShared, window, 4);
        let mut cache = tiny_cache(&model);
        let _ = model.forward_prefill(&TINY_TOKENS, &mut cache);
        assert_eq!(cache.layers.len(), TINY_LAYERS * (1 + window));
        assert_eq!(cache.layers.len(), model.kv_cache_slots());

        // Every layer's ring holds the last `window` positions of the prompt.
        for layer_idx in 0..TINY_LAYERS {
            let ring = &cache.layers[TINY_LAYERS + layer_idx * window];
            let kv_dim = model.layers[layer_idx].num_kv_heads * model.layers[layer_idx].head_dim;
            assert_eq!(ring.k.len(), window * kv_dim);
            assert_eq!(ring.len, TINY_TOKENS.len().min(window));
        }

        // A decode step with a window must attend over shared + ring.
        let logits = model.forward_decode(5, &mut cache);
        assert_eq!(logits.len(), TINY_VOCAB);
        assert!(logits.iter().all(|v| v.is_finite()));

        // Window 0 is exactly one slot per layer (criterion 2).
        let no_window = tiny_model(KvSharing::FirstVisitShared, 0, 4);
        let mut no_window_cache = tiny_cache(&no_window);
        let _ = no_window.forward_prefill(&TINY_TOKENS, &mut no_window_cache);
        assert_eq!(no_window_cache.layers.len(), TINY_LAYERS);
    }

    // ---- Adaptive-depth halting ----

    use crate::model::halting::{
        cumulative_halt, ponder_loss, HaltingConfig, HaltingHead, HaltingOutput,
    };

    fn halting_config() -> HaltingConfig {
        HaltingConfig {
            max_visits: 0,
            threshold: 0.9,
            ponder_weight: 0.01,
            min_visits: 1,
        }
    }

    fn constant_head(bias: f32) -> HaltingHead {
        HaltingHead {
            weight: vec![0.0; TINY_HIDDEN],
            bias,
        }
    }

    fn worst_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// A head that always says "keep going" (p ~ 0) must reproduce the fixed
    /// full-depth forward, and every token must use every visit.
    #[test]
    fn halting_zero_probability_matches_full_depth() {
        let mut model = tiny_model(KvSharing::PerVisit, 0, 3);
        let full = model.forward(&TINY_TOKENS);

        model.halting = Some(halting_config());
        model.halting_head = Some(constant_head(-30.0));
        let (logits, stats) = model.forward_with_halting(&TINY_TOKENS);
        let stats = stats.expect("halting is enabled, so stats must be returned");

        assert_eq!(logits.len(), full.len());
        assert!(
            worst_diff(&logits, &full) < 1e-4,
            "p~0 blend differs from the full-depth forward by {}",
            worst_diff(&logits, &full)
        );
        assert_eq!(stats.weights.len(), TINY_TOKENS.len());
        for &visits in &stats.expected_visits {
            assert!(
                (visits - 3.0).abs() < 1e-3,
                "p~0 should use all three visits, got {visits}"
            );
        }
    }

    /// A head that always says "stop" (p ~ 1) must halt after one visit.
    #[test]
    fn halting_unit_probability_uses_one_visit() {
        let mut model = tiny_model(KvSharing::PerVisit, 0, 3);
        model.halting = Some(halting_config());
        model.halting_head = Some(constant_head(30.0));
        let (logits, stats) = model.forward_with_halting(&TINY_TOKENS);
        let stats = stats.expect("halting is enabled, so stats must be returned");

        for &visits in &stats.expected_visits {
            assert!(
                (visits - 1.0).abs() < 1e-6,
                "p~1 should use exactly one visit, got {visits}"
            );
        }
        for row in &stats.weights {
            assert_eq!(row[0], 1.0);
            assert!(row[1..].iter().all(|&w| w == 0.0));
        }

        // The result is the one-visit model's forward.
        let one = tiny_model(KvSharing::PerVisit, 0, 1);
        let expected = one.forward(&TINY_TOKENS);
        assert!(
            worst_diff(&logits, &expected) < 1e-5,
            "one-visit blend differs from visits=1 by {}",
            worst_diff(&logits, &expected)
        );
    }

    /// Whatever the head does, each token's blend weights form a distribution
    /// and the expected depth stays within the visit bounds.
    #[test]
    fn halting_weights_sum_to_one_per_token() {
        let mut model = tiny_model(KvSharing::PerVisit, 0, 4);
        model.halting = Some(HaltingConfig {
            threshold: 0.7,
            ..halting_config()
        });
        model.halting_head = Some(HaltingHead::new_random(TINY_HIDDEN, 0x5EED));

        let (logits, stats) = model.forward_with_halting(&TINY_TOKENS);
        let stats = stats.expect("halting is enabled, so stats must be returned");
        assert!(logits.iter().all(|v| v.is_finite()));
        assert_eq!(stats.weights.len(), TINY_TOKENS.len());
        for row in &stats.weights {
            let sum: f32 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "blend weights sum to {sum}");
            assert!(row.iter().all(|&w| w >= 0.0));
        }
        for &visits in &stats.expected_visits {
            assert!(
                visits >= 1.0 - 1e-5 && visits <= 4.0 + 1e-5,
                "expected visits {visits} outside [1, 4]"
            );
        }
    }

    /// The ponder loss falls as the head is pushed toward fewer visits, both
    /// when its bias is raised and after one gradient step.
    #[test]
    fn ponder_loss_decreases_toward_lower_visit_count() {
        let model = tiny_model(KvSharing::PerVisit, 0, 3);
        let hidden = model
            .forward_with_hidden_states(&TINY_TOKENS)
            .pop()
            .expect("hidden states are produced");
        let loss = |head: &HaltingHead| {
            let p = head.probability(&hidden);
            ponder_loss(&cumulative_halt(&[p, p, p]), Some(1.0)).0
        };

        let shallow = constant_head(2.0);
        let deep = constant_head(-2.0);
        assert!(
            loss(&shallow) < loss(&deep),
            "a head biased to halt earlier must have the lower ponder loss"
        );

        // A few small gradient steps on the head lower the loss further.
        let mut head = constant_head(-2.0);
        let before = loss(&head);
        for _ in 0..10 {
            let p = head.probability(&hidden);
            let (_, d_probs) = ponder_loss(&cumulative_halt(&[p, p, p]), Some(1.0));
            let (d_weight, d_bias) = head.backward(&hidden, d_probs[0]);
            for (w, g) in head.weight.iter_mut().zip(&d_weight) {
                *w -= 0.05 * g;
            }
            head.bias -= 0.05 * d_bias;
        }
        assert!(
            loss(&head) < before,
            "ponder loss did not fall after the update: {before} -> {}",
            loss(&head)
        );
    }

    /// Halting disabled keeps the old output shape: no stats, and forward is
    /// the fixed-depth result.
    #[test]
    fn halting_disabled_reports_no_stats() {
        let model = tiny_model(KvSharing::PerVisit, 0, 2);
        let (logits, stats) = model.forward_with_halting(&TINY_TOKENS);
        assert!(stats.is_none());
        assert_eq!(logits, model.forward(&TINY_TOKENS));
        let _: Option<HaltingOutput> = None;
    }

    // ---- Readout control arm ----

    /// The blended control arm with one visit is the plain one-visit readout.
    #[test]
    fn uniform_blend_one_visit_matches_forward() {
        let three = tiny_model(KvSharing::FirstVisitShared, 0, 3);
        let one = tiny_model(KvSharing::FirstVisitShared, 0, 1);
        let blended = three.forward_uniform_blend(&TINY_TOKENS, 1);
        let reference = one.forward(&TINY_TOKENS);
        assert!(
            worst_diff(&blended, &reference) < 1e-5,
            "one-visit blend differs from a one-visit forward by {}",
            worst_diff(&blended, &reference)
        );
    }

    /// With several visits the arm is an equal mixture, not the last visit's
    /// state, and it clamps to the model's visit budget.
    #[test]
    fn uniform_blend_mixes_visits_and_clamps() {
        let two = tiny_model(KvSharing::FirstVisitShared, 0, 2);
        let last = two.forward(&TINY_TOKENS);
        let blended = two.forward_uniform_blend(&TINY_TOKENS, 2);
        assert!(blended.iter().all(|v| v.is_finite()));
        assert!(
            worst_diff(&blended, &last) > 1e-4,
            "a two-visit blend must not collapse to the last visit's readout"
        );
        assert_eq!(
            blended,
            two.forward_uniform_blend(&TINY_TOKENS, 2),
            "the control arm must be deterministic"
        );
        assert_eq!(
            blended,
            two.forward_uniform_blend(&TINY_TOKENS, 99),
            "visits clamp to the model's visit budget"
        );
    }

    /// The arm ignores a configured halting head: it is about the readout.
    #[test]
    fn uniform_blend_ignores_the_halting_head() {
        let plain = tiny_model(KvSharing::FirstVisitShared, 0, 3);
        let mut halting = tiny_model(KvSharing::FirstVisitShared, 0, 3);
        halting.halting = Some(halting_config());
        halting.halting_head = Some(constant_head(30.0));
        assert_eq!(
            plain.forward_uniform_blend(&TINY_TOKENS, 2),
            halting.forward_uniform_blend(&TINY_TOKENS, 2)
        );
    }

    /// The cached blend arm reproduces the uncached control arm for prefill
    /// and decode (per-visit KV, where each visit attends over its own slot).
    #[test]
    fn cached_uniform_blend_matches_uncached_control_arm() {
        let model = tiny_model(KvSharing::PerVisit, 0, 3);
        let mut cache = tiny_cache(&model);
        let prefill = model
            .forward_prefill_uniform_blend(&TINY_TOKENS, &mut cache, 2)
            .expect("blend prefill");
        let reference = model.forward_uniform_blend(&TINY_TOKENS, 2);
        let vs = TINY_VOCAB;
        let last = TINY_TOKENS.len() - 1;
        assert!(
            worst_diff(&prefill[last * vs..], &reference[last * vs..]) < 1e-4,
            "cached blend prefill differs from the uncached arm by {}",
            worst_diff(&prefill[last * vs..], &reference[last * vs..])
        );

        let mut extended = TINY_TOKENS.to_vec();
        extended.push(5);
        let decode = model.forward_decode(5, &mut cache);
        let reference = model.forward_uniform_blend(&extended, 2);
        assert!(
            worst_diff(&decode, &reference[(last + 1) * vs..]) < 1e-4,
            "cached blend decode differs from the uncached arm by {}",
            worst_diff(&decode, &reference[(last + 1) * vs..])
        );
        assert_eq!(cache.blend_visits, Some(2));
    }

    /// A one-visit blend is the plain one-visit cached readout.
    #[test]
    fn cached_uniform_blend_one_visit_equals_plain_cached() {
        let three = tiny_model(KvSharing::FirstVisitShared, 0, 3);
        let one = tiny_model(KvSharing::FirstVisitShared, 0, 1);
        let mut c3 = tiny_cache(&three);
        let mut c1 = tiny_cache(&one);
        let a = three
            .forward_prefill_uniform_blend(&TINY_TOKENS, &mut c3, 1)
            .expect("blend prefill");
        let b = one.forward_prefill(&TINY_TOKENS, &mut c1);
        assert!(worst_diff(&a, &b) < 1e-5, "one-visit blend prefill differs");
        let a = three.forward_decode(5, &mut c3);
        let b = one.forward_decode(5, &mut c1);
        assert!(worst_diff(&a, &b) < 1e-5, "one-visit blend decode differs");
    }

    /// The control arm and adaptive halting are refused together, on both the
    /// prefill and the decode side.
    #[test]
    fn cached_uniform_blend_refuses_to_run_under_halting() {
        let mut model = tiny_model(KvSharing::FirstVisitShared, 0, 3);
        model.halting = Some(halting_config());
        model.halting_head = Some(constant_head(0.0));
        let mut cache = tiny_cache(&model);
        let err = model
            .forward_prefill_uniform_blend(&TINY_TOKENS, &mut cache, 2)
            .expect_err("halting and the control arm cannot share a prefill");
        match err {
            crate::error::FerrisResError::Unsupported(msg) => {
                assert!(msg.contains("uniform-blend"), "must name the arm: {msg}");
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }

        cache.blend_visits = Some(2);
        let err = model
            .forward_decode_halting(5, &mut cache)
            .expect_err("halting and the control arm cannot share a decode");
        match err {
            crate::error::FerrisResError::Unsupported(msg) => {
                assert!(msg.contains("uniform-blend"), "must name the arm: {msg}");
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    /// `effective_max_visits` below the model's `visits` must not make decode
    /// reset the prefill's block state.
    #[test]
    fn cached_halting_respects_effective_max_visits_for_block_state() {
        let mut model = tiny_model(KvSharing::FirstVisitShared, 0, 4);
        model.halting = Some(HaltingConfig {
            max_visits: 2,
            ..halting_config()
        });
        model.halting_head = Some(constant_head(-30.0)); // never halts early
        let mut cache = tiny_cache(&model);
        model
            .forward_prefill_halting(&TINY_TOKENS, &mut cache)
            .expect("halting prefill");
        assert_eq!(
            cache.block_reps.len(),
            2,
            "prefill runs effective_max_visits, not self.visits"
        );
        let before = cache.block_reps[0][0].clone();
        model
            .forward_decode_halting(5, &mut cache)
            .expect("halting decode");

        let hd = model.hidden_dim;
        let scale = (hd as f32).sqrt();
        let id = 5usize;
        let mut expected = before;
        for d in 0..hd {
            expected[d] += model.embed_tokens[id * hd + d] * scale;
        }
        assert!(
            worst_diff(&cache.block_reps[0][0], &expected) < 1e-5,
            "decode reset the prefill block state instead of extending it"
        );
    }

    // ---- Adaptive-depth halting on the cached path ----

    /// With halting disabled the halting-aware cached entry points are
    /// bit-identical to the fixed-depth ones (and keep no halting state).
    #[test]
    fn cached_halting_disabled_is_bit_identical() {
        let model = tiny_model(KvSharing::FirstVisitShared, 0, 3);
        let mut fixed = tiny_cache(&model);
        let mut aware = tiny_cache(&model);

        let fixed_prefill = model.forward_prefill(&TINY_TOKENS, &mut fixed);
        let aware_prefill = model
            .forward_prefill_halting(&TINY_TOKENS, &mut aware)
            .expect("halting is disabled");
        assert_eq!(fixed_prefill, aware_prefill);
        assert!(fixed.halting.is_none());
        assert!(aware.halting.is_none());

        let fixed_decode = model.forward_decode(5, &mut fixed);
        let aware_decode = model
            .forward_decode_halting(5, &mut aware)
            .expect("halting is disabled");
        assert_eq!(fixed_decode, aware_decode);
    }

    /// A head that always says "keep going" (p ~ 0) gives the cached path the
    /// same answer as the fixed-depth cached path, for prefill and decode.
    /// (With shared KV the uncached forward is a different architecture, so
    /// the fixed-depth cached loop is the right reference.)
    #[test]
    fn cached_halting_zero_probability_matches_fixed_depth_cached() {
        let mut model = tiny_model(KvSharing::FirstVisitShared, 0, 3);
        model.halting = Some(halting_config());
        model.halting_head = Some(constant_head(-30.0));
        let plain = tiny_model(KvSharing::FirstVisitShared, 0, 3);

        let mut cache = tiny_cache(&model);
        let prefill = model
            .forward_prefill_halting(&TINY_TOKENS, &mut cache)
            .expect("shared KV supports cached halting");
        let mut plain_cache = tiny_cache(&plain);
        let reference = plain.forward_prefill(&TINY_TOKENS, &mut plain_cache);
        assert!(
            worst_diff(&prefill, &reference) < 1e-4,
            "cached halting prefill differs from fixed depth by {}",
            worst_diff(&prefill, &reference)
        );

        for token in [5u32, 2] {
            let decode = model
                .forward_decode_halting(token, &mut cache)
                .expect("decode stays on the shared-KV path");
            let reference = plain.forward_decode(token, &mut plain_cache);
            assert!(
                worst_diff(&decode, &reference) < 1e-4,
                "cached halting decode differs from fixed depth by {}",
                worst_diff(&decode, &reference)
            );
        }
    }

    /// With one visit the cached path is exactly the uncached forward, so the
    /// halting-aware entry points must agree with it when nothing halts.
    #[test]
    fn cached_halting_single_visit_matches_uncached() {
        let mut model = tiny_model(KvSharing::FirstVisitShared, 0, 1);
        model.halting = Some(halting_config());
        model.halting_head = Some(constant_head(-30.0));

        let mut cache = tiny_cache(&model);
        let prefill = model
            .forward_prefill_halting(&TINY_TOKENS, &mut cache)
            .expect("shared KV supports cached halting");
        let (reference, _) = model.forward_with_halting(&TINY_TOKENS);
        let vs = TINY_VOCAB;
        let last = TINY_TOKENS.len() - 1;
        assert!(
            worst_diff(&prefill[last * vs..], &reference[last * vs..]) < 1e-4,
            "cached prefill differs from the uncached forward"
        );

        let decode = model
            .forward_decode_halting(5, &mut cache)
            .expect("decode stays on the shared-KV path");
        let mut extended = TINY_TOKENS.to_vec();
        extended.push(5);
        let (reference, _) = model.forward_with_halting(&extended);
        assert!(
            worst_diff(&decode, &reference[last * vs + vs..]) < 1e-4,
            "cached decode differs from the uncached forward"
        );
    }

    /// A head that always halts (p ~ 1) stops after the first visit, so the
    /// cached prefill/decode must equal a one-visit model's.
    #[test]
    fn cached_halting_unit_probability_matches_single_visit() {
        let mut model = tiny_model(KvSharing::FirstVisitShared, 0, 3);
        model.halting = Some(halting_config());
        model.halting_head = Some(constant_head(30.0));
        let one = tiny_model(KvSharing::FirstVisitShared, 0, 1);

        let mut cache = tiny_cache(&model);
        let mut one_cache = tiny_cache(&one);
        let prefill = model
            .forward_prefill_halting(&TINY_TOKENS, &mut cache)
            .expect("shared KV supports cached halting");
        let one_prefill = one.forward_prefill(&TINY_TOKENS, &mut one_cache);
        assert!(
            worst_diff(&prefill, &one_prefill) < 1e-5,
            "early exit differs from a one-visit prefill by {}",
            worst_diff(&prefill, &one_prefill)
        );

        for token in [5u32, 2] {
            let decode = model
                .forward_decode_halting(token, &mut cache)
                .expect("decode stays on the shared-KV path");
            let one_decode = one.forward_decode(token, &mut one_cache);
            assert!(
                worst_diff(&decode, &one_decode) < 1e-5,
                "decode after early exit differs from a one-visit decode by {}",
                worst_diff(&decode, &one_decode)
            );
        }

        let state = cache.halting.as_ref().expect("halting state is stored");
        for row in &state.weights {
            assert_eq!(row[0], 1.0);
            assert!(row[1..].iter().all(|&w| w == 0.0));
        }
    }

    /// Per-visit sharing and a local window are refused by name: a skipped
    /// visit would leave KV/ring slots that later decode steps read.
    #[test]
    fn cached_halting_refuses_per_visit_and_window_by_name() {
        let mut per_visit = tiny_model(KvSharing::PerVisit, 0, 3);
        per_visit.halting = Some(halting_config());
        per_visit.halting_head = Some(constant_head(0.0));
        let mut cache = tiny_cache(&per_visit);
        let err = per_visit
            .forward_prefill_halting(&TINY_TOKENS, &mut cache)
            .expect_err("per-visit sharing is refused");
        match err {
            crate::error::FerrisResError::Unsupported(msg) => {
                assert!(
                    msg.contains("first_visit_shared"),
                    "must name the mode: {msg}"
                );
                assert!(msg.contains("per_visit"), "must name the mode: {msg}");
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }

        let mut window = tiny_model(KvSharing::FirstVisitShared, 2, 3);
        window.halting = Some(halting_config());
        window.halting_head = Some(constant_head(0.0));
        let mut cache = tiny_cache(&window);
        let err = window
            .forward_prefill_halting(&TINY_TOKENS, &mut cache)
            .expect_err("a local window is refused");
        match err {
            crate::error::FerrisResError::Unsupported(msg) => {
                assert!(
                    msg.contains("local_window=0"),
                    "must name the setting: {msg}"
                );
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    /// Whatever the head does, the cached weights form a distribution per
    /// position and the state survives prefill into decode.
    #[test]
    fn cached_halting_weights_sum_to_one_per_position() {
        let mut model = tiny_model(KvSharing::FirstVisitShared, 0, 4);
        model.halting = Some(HaltingConfig {
            threshold: 0.7,
            ..halting_config()
        });
        model.halting_head = Some(HaltingHead::new_random(TINY_HIDDEN, 0xCAFE));

        let mut cache = tiny_cache(&model);
        let logits = model
            .forward_prefill_halting(&TINY_TOKENS, &mut cache)
            .expect("shared KV supports cached halting");
        assert!(logits.iter().all(|v| v.is_finite()));
        let state = cache.halting.as_ref().expect("halting state is stored");
        assert_eq!(state.weights.len(), TINY_TOKENS.len());
        for row in &state.weights {
            let sum: f32 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "weights sum to {sum}");
        }
        for &visits in &state.expected_visits {
            assert!(visits >= 1.0 - 1e-5 && visits <= 4.0 + 1e-5);
        }

        let covered = state.weights.len();
        let logits = model
            .forward_decode_halting(5, &mut cache)
            .expect("decode stays on the shared-KV path");
        assert!(logits.iter().all(|v| v.is_finite()));
        let state = cache.halting.as_ref().expect("state persists");
        assert_eq!(
            state.weights.len(),
            covered + 1,
            "decode appends one position"
        );
    }

    /// The halting configuration and head survive a full checkpoint save/load,
    /// and a checkpoint saved without them loads with halting disabled.
    #[test]
    fn halting_head_survives_checkpoint_roundtrip() {
        use crate::model::checkpoint::{load_model, save_model};

        let mut model = tiny_model(KvSharing::FirstVisitShared, 0, 2);
        model.halting = Some(halting_config());
        model.halting_head = Some(HaltingHead::new_random(TINY_HIDDEN, 0xA11_7E));

        let base =
            std::env::temp_dir().join(format!("frs-halting-{}-roundtrip", std::process::id()));
        let path = base.to_string_lossy().to_string();
        save_model(&model, &path).expect("save halting checkpoint");
        let loaded = load_model(&path).expect("load halting checkpoint");
        let halting = loaded.halting.as_ref().expect("halting config survives");
        assert_eq!(halting.max_visits, 0);
        assert_eq!(halting.min_visits, 1);
        let head = loaded.halting_head.as_ref().expect("halting head survives");
        assert_eq!(head.weight, model.halting_head.as_ref().unwrap().weight);
        assert_eq!(head.bias, 0.0);

        let plain = tiny_model(KvSharing::FirstVisitShared, 0, 2);
        save_model(&plain, &path).expect("save plain checkpoint");
        let loaded = load_model(&path).expect("load plain checkpoint");
        assert!(loaded.halting.is_none());
        assert!(loaded.halting_head.is_none());

        let _ = std::fs::remove_file(format!("{path}.safetensors"));
        let _ = std::fs::remove_file(format!("{path}.json"));
    }
}
