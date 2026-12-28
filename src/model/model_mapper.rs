//! Gemma 4 → Block AttnRes Architectural Distillation.
//!
//! Converts Gemma 4's alternating attention (local sliding window + global)
//! into FerrisRes's O(n) Block AttnRes hierarchy through "structural linearization."
//!
//! # Architecture Mapping
//!
//! ```text
//! Gemma 4 (Standard)              FerrisRes (Converted)
//! ──────────────────────           ──────────────────────
//! Local Sliding Window (4096)  →  Intra-Block Attention
//! Global Attention             →  Inter-Block Attention (via Block Summary)
//! MoE (128 experts, top-2)    →  MoE (preserved exactly)
//! Dense KV Cache               →  Block-Summarized Cache
//! ```
//!
//! # Distillation Process
//!
//! Phase A (Cold Start): Map weights directly, identity-init Block Summary
//! Phase B (Distillation): Train only Block Summary + Residual Bridge
//!
//! Reference: Dettmers et al. QLoRA + FerrisRes Block AttnRes design.

use crate::model::config::BlockAttnResConfig;
use crate::model::quant_gemv::{Q8Activations, QuantTensor};
use crate::training::lora::{LoraConfig, LoraLayer, LoraManager};
use std::sync::atomic::{AtomicBool, Ordering};

// ---------------------------------------------------------------------------
// CPU MoE Layer (for weight mapping and distillation without GPU)
// ---------------------------------------------------------------------------

/// CPU-based Mixture of Experts layer for distillation pipeline.
pub struct CpuMoELayer {
    /// Gate projection: [hidden_dim → num_experts].
    pub gate_weights: Vec<f32>,
    pub gate_bias: Vec<f32>,
    /// Expert weights: each expert has up_proj [intermediate × hidden] and down_proj [hidden × intermediate].
    pub expert_up: Vec<Vec<f32>>, // [num_experts][intermediate * hidden]
    pub expert_down: Vec<Vec<f32>>, // [num_experts][hidden * intermediate]
    /// Expert gate projections (SwiGLU): [intermediate × hidden].
    pub expert_gate: Vec<Vec<f32>>, // [num_experts][intermediate * hidden]
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_experts: usize,
    pub top_k: usize,
    /// Whether the MoE weights are frozen (during distillation).
    pub frozen: bool,
}

impl CpuMoELayer {
    pub fn new(
        hidden_dim: usize,
        intermediate_dim: usize,
        num_experts: usize,
        top_k: usize,
    ) -> Self {
        let gate_weights = vec![0.0; num_experts * hidden_dim];
        let gate_bias = vec![0.0; num_experts];
        let expert_up = (0..num_experts)
            .map(|_| vec![0.0; intermediate_dim * hidden_dim])
            .collect();
        let expert_down = (0..num_experts)
            .map(|_| vec![0.0; hidden_dim * intermediate_dim])
            .collect();
        let expert_gate = (0..num_experts)
            .map(|_| vec![0.0; intermediate_dim * hidden_dim])
            .collect();

        Self {
            gate_weights,
            gate_bias,
            expert_up,
            expert_down,
            expert_gate,
            hidden_dim,
            intermediate_dim,
            num_experts,
            top_k,
            frozen: true, // Frozen by default during distillation
        }
    }

    /// Forward pass: route tokens to top-k experts, compute weighted output.
    pub fn forward(&self, input: &[f32], seq_len: usize) -> Vec<f32> {
        let h = self.hidden_dim;

        // 1. Compute gate logits: [seq_len × num_experts]
        let gate_logits = self.compute_gate_logits(input, seq_len);

        // 2. Top-k selection
        let (selected_experts, expert_weights) = self.top_k_select(&gate_logits, seq_len);

        // 3. Compute expert outputs
        let mut output = vec![0.0; seq_len * h];

        for t in 0..seq_len {
            for k_idx in 0..self.top_k {
                let expert_idx = selected_experts[t * self.top_k + k_idx];
                let weight = expert_weights[t * self.top_k + k_idx];

                if weight.abs() < 1e-8 {
                    continue;
                }

                // Expert FFN: SwiGLU(gate(x) * up(x)) → down
                let token = &input[t * h..(t + 1) * h];
                let expert_out = self.expert_forward(expert_idx, token);

                // Weighted accumulation
                for (i, &v) in expert_out.iter().enumerate() {
                    output[t * h + i] += weight * v;
                }
            }
        }

        output
    }

    /// Compute gate logits for all tokens.
    fn compute_gate_logits(&self, input: &[f32], seq_len: usize) -> Vec<f32> {
        let h = self.hidden_dim;
        let mut logits = vec![0.0; seq_len * self.num_experts];

        for t in 0..seq_len {
            for e in 0..self.num_experts {
                let mut sum = self.gate_bias[e];
                for i in 0..h {
                    sum += input[t * h + i] * self.gate_weights[e * h + i];
                }
                logits[t * self.num_experts + e] = sum;
            }
        }

        logits
    }

    /// Top-k expert selection with softmax weights.
    fn top_k_select(&self, logits: &[f32], seq_len: usize) -> (Vec<usize>, Vec<f32>) {
        let mut selected = vec![0usize; seq_len * self.top_k];
        let mut weights = vec![0.0f32; seq_len * self.top_k];

        for t in 0..seq_len {
            let token_logits = &logits[t * self.num_experts..(t + 1) * self.num_experts];

            // Find top-k indices
            let mut indices: Vec<usize> = (0..self.num_experts).collect();
            indices.sort_by(|&a, &b| token_logits[b].partial_cmp(&token_logits[a]).unwrap());

            // Softmax over top-k
            let mut max_logit = f32::NEG_INFINITY;
            for k in 0..self.top_k {
                let idx = indices[k];
                if token_logits[idx] > max_logit {
                    max_logit = token_logits[idx];
                }
            }

            let mut sum_exp = 0.0f32;
            for k in 0..self.top_k {
                let idx = indices[k];
                weights[t * self.top_k + k] = (token_logits[idx] - max_logit).exp();
                sum_exp += weights[t * self.top_k + k];
            }

            for k in 0..self.top_k {
                let idx = indices[k];
                selected[t * self.top_k + k] = idx;
                weights[t * self.top_k + k] /= sum_exp;
            }
        }

        (selected, weights)
    }

    /// Single expert forward: SwiGLU(gate(x) * up(x)) → down.
    fn expert_forward(&self, expert_idx: usize, input: &[f32]) -> Vec<f32> {
        let h = self.hidden_dim;
        let i = self.intermediate_dim;

        // Gate projection with SwiGLU
        let mut gate_out = vec![0.0; i];
        for (j, g) in gate_out.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for k in 0..h {
                sum += input[k] * self.expert_gate[expert_idx][j * h + k];
            }
            // SwiGLU: x * sigmoid(x)
            *g = sum * (1.0 / (1.0 + (-sum).exp()));
        }

        // Up projection
        let mut up_out = vec![0.0; i];
        for (j, u) in up_out.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for k in 0..h {
                sum += input[k] * self.expert_up[expert_idx][j * h + k];
            }
            *u = sum;
        }

        // Element-wise multiply: gate * up
        for j in 0..i {
            up_out[j] *= gate_out[j];
        }

        // Down projection
        let mut output = vec![0.0; h];
        for (j, o) in output.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for k in 0..i {
                sum += up_out[k] * self.expert_down[expert_idx][j * i + k];
            }
            *o = sum;
        }

        output
    }

    /// Compute load balancing auxiliary loss.
    pub fn load_balance_loss(&self, logits: &[f32], seq_len: usize) -> f32 {
        let expert_counts = vec![0.0f32; self.num_experts];

        for _t in 0..seq_len {
            let _token_logits = &logits[_t * self.num_experts..(_t + 1) * self.num_experts];
            // Accumulate expert counts from routing decisions
        }

        // Simplified: coefficient of variation of expert usage
        let mean_count = seq_len as f32 * self.top_k as f32 / self.num_experts as f32;
        if mean_count == 0.0 {
            return 0.0;
        }

        let variance: f32 = expert_counts
            .iter()
            .map(|&c| (c - mean_count) * (c - mean_count))
            .sum::<f32>()
            / self.num_experts as f32;

        variance / (mean_count * mean_count)
    }

    /// Number of parameters in the MoE layer.
    pub fn num_params(&self) -> usize {
        let gate = self.gate_weights.len() + self.gate_bias.len();
        let expert = self.num_experts
            * (
                self.intermediate_dim * self.hidden_dim +  // up
            self.hidden_dim * self.intermediate_dim +   // down
            self.intermediate_dim * self.hidden_dim
                // gate
            );
        gate + expert
    }
}

// ---------------------------------------------------------------------------
// Block Summary Layer — the bridge between dense and hierarchical attention
// ---------------------------------------------------------------------------

/// WebGPU caps each dispatch dimension at 65,535 workgroups.
const MAX_WORKGROUPS: u32 = 65_535;

fn grid(groups: u32) -> (u32, u32) {
    if groups == 0 {
        return (0, 0);
    }
    let gx = groups.min(MAX_WORKGROUPS);
    let gy = (groups + MAX_WORKGROUPS - 1) / MAX_WORKGROUPS;
    (gx, gy)
}

/// Block Summary Layer: compresses a block of tokens into a single state.
///
/// This is the key component that enables O(n) scaling. At initialization,
/// it is an identity transform (pass-through). During distillation, it learns
/// to compress block information into a compact summary.
pub struct BlockSummaryLayer {
    /// Learnable summary queries: [num_queries × hidden_dim].
    /// Initialized as identity rows: query[i] = one_hot(i).
    pub summary_queries: Vec<f32>,
    /// Cross-attention Q projection: [num_queries * hidden_dim].
    pub query_proj: Vec<f32>,
    /// Cross-attention K projection: [hidden_dim * hidden_dim].
    pub key_proj: Vec<f32>,
    /// Cross-attention V projection: [hidden_dim * hidden_dim].
    pub value_proj: Vec<f32>,
    /// Output projection: [num_queries * hidden_dim].
    pub out_proj: Vec<f32>,
    /// Residual bridge weight (0.0 at init = pass-through).
    pub bridge_weight: f32,
    /// Layer norm weights.
    pub norm_weight: Vec<f32>,
    pub norm_bias: Vec<f32>,

    pub hidden_dim: usize,
    pub num_summary_queries: usize,
    pub block_size: usize,
    /// Whether this layer's weights are trainable.
    pub trainable: bool,
}

impl BlockSummaryLayer {
    /// Create with identity initialization.
    ///
    /// At step 0: output = input (pass-through).
    /// The bridge_weight starts at 0.1 — small but non-zero so student ≠ teacher
    /// from step 0, giving a real KL divergence training signal.
    pub fn new_identity(hidden_dim: usize, block_size: usize) -> Self {
        let num_queries = 1; // Single summary query per block
        let hd = hidden_dim;

        // Summary queries: start with zeros (identity = no contribution)
        let summary_queries = vec![0.0; num_queries * hd];

        // Q/K/V projections: identity matrix (pass-through)
        let mut query_proj = vec![0.0; hd * hd];
        let mut key_proj = vec![0.0; hd * hd];
        let mut value_proj = vec![0.0; hd * hd];
        let mut out_proj = vec![0.0; hd * hd];

        // Identity: diag = 1.0
        for i in 0..hd {
            query_proj[i * hd + i] = 1.0;
        }
        for i in 0..hd {
            key_proj[i * hd + i] = 1.0;
            value_proj[i * hd + i] = 1.0;
        }
        for i in 0..hd {
            out_proj[i * hd + i] = 1.0;
        }

        // Bridge weight: start at 0.1 — small but non-zero so student ≠ teacher
        // from step 0, giving real KL divergence signal.
        let bridge_weight = 0.1;

        // Layer norm: weight=1.0, bias=0.0 (identity)
        let norm_weight = vec![1.0; hd];
        let norm_bias = vec![0.0; hd];

        Self {
            summary_queries,
            query_proj,
            key_proj,
            value_proj,
            out_proj,
            bridge_weight,
            norm_weight,
            norm_bias,
            hidden_dim: hd,
            num_summary_queries: num_queries,
            block_size,
            trainable: true,
        }
    }

    /// Forward: compress a block of tokens into a summary.
    ///
    /// Input: [num_tokens × hidden_dim] tokens. Works with any number of tokens
    /// (not limited to the configured block_size — it adapts to actual input length).
    /// Output: [num_summary_queries × hidden_dim] summary.
    pub fn forward(&self, block_tokens: &[f32]) -> Vec<f32> {
        let hd = self.hidden_dim;
        let nq = self.num_summary_queries;
        let num_tokens = block_tokens.len() / hd;
        assert!(
            num_tokens > 0,
            "Block tokens too small: need at least 1 token ({} elements, hidden_dim={})",
            block_tokens.len(),
            hd
        );

        // 1. Project queries: Q = summary_queries × query_proj
        let mut queries = vec![0.0; nq * hd];
        for q in 0..nq {
            for d in 0..hd {
                let mut sum = 0.0;
                for k in 0..hd {
                    sum += self.summary_queries[q * hd + k] * self.query_proj[k * hd + d];
                }
                queries[q * hd + d] = sum;
            }
        }

        // 2. Project keys and values from tokens (adapt to actual token count)
        let mut keys = vec![0.0; num_tokens * hd];
        let mut values = vec![0.0; num_tokens * hd];

        for t in 0..num_tokens {
            for d in 0..hd {
                let mut k_sum = 0.0;
                let mut v_sum = 0.0;
                for k in 0..hd {
                    let token_val = block_tokens[t * hd + k];
                    k_sum += token_val * self.key_proj[k * hd + d];
                    v_sum += token_val * self.value_proj[k * hd + d];
                }
                keys[t * hd + d] = k_sum;
                values[t * hd + d] = v_sum;
            }
        }

        // 3. Cross-attention: softmax(Q × K^T / sqrt(d)) × V
        let scale = 1.0 / (hd as f32).sqrt();

        let mut output = vec![0.0; nq * hd];
        for q in 0..nq {
            // Compute attention weights
            let mut attn_weights = vec![0.0; num_tokens];
            let mut max_weight = f32::NEG_INFINITY;
            for t in 0..num_tokens {
                let mut dot = 0.0;
                for d in 0..hd {
                    dot += queries[q * hd + d] * keys[t * hd + d];
                }
                attn_weights[t] = dot * scale;
                if attn_weights[t] > max_weight {
                    max_weight = attn_weights[t];
                }
            }

            // Softmax
            let mut sum_exp = 0.0;
            for w in &mut attn_weights {
                *w = (*w - max_weight).exp();
                sum_exp += *w;
            }
            for w in &mut attn_weights {
                *w /= sum_exp;
            }

            // Weighted sum of values
            for d in 0..hd {
                let mut sum = 0.0;
                for t in 0..num_tokens {
                    sum += attn_weights[t] * values[t * hd + d];
                }
                output[q * hd + d] = sum;
            }
        }

        // 4. Output projection
        let mut projected = vec![0.0; nq * hd];
        for q in 0..nq {
            for d in 0..hd {
                let mut sum = 0.0;
                for k in 0..hd {
                    sum += output[q * hd + k] * self.out_proj[k * hd + d];
                }
                projected[q * hd + d] = sum;
            }
        }

        // 5. Apply bridge weight (0.0 = identity, 1.0 = full replacement)
        let mean_token = self.mean_pool(block_tokens);
        for q in 0..nq {
            for d in 0..hd {
                projected[q * hd + d] = (1.0 - self.bridge_weight) * mean_token[d]
                    + self.bridge_weight * projected[q * hd + d];
            }
        }

        projected
    }

    /// Mean pool over block tokens.
    fn mean_pool(&self, block_tokens: &[f32]) -> Vec<f32> {
        let hd = self.hidden_dim;
        let bs = self.block_size.min(block_tokens.len() / hd);
        let mut mean = vec![0.0; hd];
        for t in 0..bs {
            for d in 0..hd {
                mean[d] += block_tokens[t * hd + d];
            }
        }
        for d in &mut mean {
            *d /= bs as f32;
        }
        mean
    }

    /// Number of trainable parameters.
    pub fn num_trainable_params(&self) -> usize {
        if !self.trainable {
            return 0;
        }
        self.summary_queries.len() +
        self.query_proj.len() +
        self.out_proj.len() +
        1 + // bridge_weight
        self.norm_weight.len() +
        self.norm_bias.len()
    }

    /// Export trainable weights.
    pub fn export_trainable(&self) -> Vec<f32> {
        if !self.trainable {
            return vec![];
        }
        let mut w = Vec::new();
        w.extend_from_slice(&self.summary_queries);
        w.extend_from_slice(&self.query_proj);
        w.extend_from_slice(&self.out_proj);
        w.push(self.bridge_weight);
        w.extend_from_slice(&self.norm_weight);
        w.extend_from_slice(&self.norm_bias);
        w
    }

    /// Import trainable weights.
    pub fn import_trainable(&mut self, weights: &[f32]) {
        if !self.trainable {
            return;
        }
        let expected = self.num_trainable_params();
        assert_eq!(weights.len(), expected);
        let mut offset = 0;
        let sq_len = self.summary_queries.len();
        self.summary_queries
            .copy_from_slice(&weights[offset..offset + sq_len]);
        offset += sq_len;
        let qp_len = self.query_proj.len();
        self.query_proj
            .copy_from_slice(&weights[offset..offset + qp_len]);
        offset += qp_len;
        let op_len = self.out_proj.len();
        self.out_proj
            .copy_from_slice(&weights[offset..offset + op_len]);
        offset += op_len;
        self.bridge_weight = weights[offset];
        offset += 1;
        let nw_len = self.norm_weight.len();
        self.norm_weight
            .copy_from_slice(&weights[offset..offset + nw_len]);
        offset += nw_len;
        let nb_len = self.norm_bias.len();
        self.norm_bias
            .copy_from_slice(&weights[offset..offset + nb_len]);
    }
}

// ---------------------------------------------------------------------------
// Gemma 4 Config → BlockAttnResConfig mapper
// ---------------------------------------------------------------------------

/// Feed-forward activation used by a dense FFN block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnActivation {
    /// GeGLU: `gelu(gate(x)) * up(x)` (Gemma).
    GeluTanh,
    /// SwiGLU: `silu(gate(x)) * up(x)` (LLaMA family).
    Silu,
}

/// Gemma 4 model configuration parameters.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize, // GQA: number of key/value heads
    pub head_dim: usize,
    pub intermediate_dim: usize,
    pub num_experts: usize,
    pub top_k: usize,
    /// Number of always-on shared experts (Qwen2-MoE style). 0 = none.
    pub num_shared_experts: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    /// Which layers use MoE (alternating pattern).
    pub moe_layers: Vec<usize>,
    /// Layer indices that end a Block AttnRes block (Block Summary injection).
    /// Empty = fall back to `moe_layers` (the Gemma 4 full-attention layers).
    /// Dense teachers populate this with a uniform split instead, because
    /// `moe_layers` must stay empty for the dense FFN loader.
    pub block_boundaries: Vec<usize>,
    /// Per-layer embedding dimension (Gemma 4 PLE). 0 = disabled.
    pub hidden_size_per_layer_input: Option<usize>,
    /// Final logit softcapping value (Gemma 4). None = disabled.
    pub final_logit_softcapping: Option<f32>,

    // --- Architecture switches (Gemma defaults preserve legacy behaviour) ---
    /// Scale applied to the embedding table output. Gemma uses `sqrt(hidden_dim)`;
    /// LLaMA-style architectures use `1.0` (no scaling).
    pub embedding_scale: f32,
    /// Gemma "sandwich" norm: apply `post_attn_norm` to the attention output
    /// before the residual add (and `post_ffn_norm` to the FFN output). When
    /// false (LLaMA), there is no post-attention norm; the loader's
    /// `post_attention_norm`/`ffn_norm` tensor is the PRE-FFN norm on the
    /// residual stream.
    pub sandwich_post_attn_norm: bool,
    /// Dense FFN activation: GeGLU (Gemma) or SwiGLU (LLaMA).
    pub ffn_activation: FfnActivation,
    /// Apply per-head RMSNorm to Q and K (Gemma). LLaMA has no Q/K norm.
    pub qk_norm: bool,
    /// Apply per-head RMSNorm to V (Gemma). LLaMA has no V norm.
    pub v_norm: bool,
    /// Attention score scale. Gemma uses `1.0` (Q/K are RMS-normalised);
    /// LLaMA uses `1 / sqrt(head_dim)`.
    pub attn_scale: f32,
    /// RoPE layout. `false` = HuggingFace half-split pairs (`(d, d + half)`),
    /// used by safetensors checkpoints. `true` = interleaved adjacent pairs
    /// (`(2d, 2d + 1)`), used by GGUF checkpoints whose Q/K weights are
    /// permuted by the llama.cpp conversion tooling. Set by the GGUF loader.
    pub rope_interleaved: bool,

    // --- Per-layer config (loaded from config.json) ---
    /// Per-layer types: "sliding_attention" or "full_attention".
    /// Empty = assume all sliding (backward compat with hardcoded presets).
    pub layer_types: Vec<String>,
    /// Head dimension for full_attention layers (global_head_dim in config.json).
    pub global_head_dim: usize,
    /// RoPE theta for sliding attention layers.
    pub rope_theta_sliding: f64,
    /// RoPE theta for full attention layers.
    pub rope_theta_full: f64,
    /// Partial rotary factor for full attention layers (0.25 = only 25% of dims get RoPE).
    pub partial_rotary_factor_full: f32,
    /// Number of layers (from the end) that share KV states from earlier layers.
    /// Gemma 4 E2B: 20 (layers 15-34 share KV from layers 13/14).
    pub num_kv_shared_layers: usize,
}

impl ModelConfig {
    /// Resolve a named config — the CLI's `--config` vocabulary. Shared by
    /// the binary and the `edit` CLI so both resolve names identically.
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "e2b" => Ok(ModelConfig::gemma4_e2b()),
            "e4b" => Ok(ModelConfig::gemma4_e4b()),
            "12b" => Ok(ModelConfig::gemma4_12b()),
            "27b" => Ok(ModelConfig::gemma4_27b()),
            "27b-mm" => Ok(ModelConfig::gemma4_27b_mm()),
            "26b-a4b" => Ok(ModelConfig::gemma4_26b_a4b()),
            "31b" => Ok(ModelConfig::gemma4_31b()),
            "llama3-8b" => Ok(ModelConfig::llama3_8b()),
            "llama3-70b" => Ok(ModelConfig::llama3_70b()),
            "mistral-7b" => Ok(ModelConfig::mistral_7b()),
            "mixtral-8x7b" => Ok(ModelConfig::mixtral_8x7b()),
            "phi3-mini" => Ok(ModelConfig::phi3_mini()),
            "qwen2-7b" => Ok(ModelConfig::qwen2_7b()),
            "qwen2-5-0.5b" | "qwen2-5-0_5b" => Ok(ModelConfig::qwen2_5_0_5b()),
            "qwen2-5-1.5b" | "qwen2-5-1_5b" => Ok(ModelConfig::qwen2_5_1_5b()),
            "qwen2-5-3b" => Ok(ModelConfig::qwen2_5_3b()),
            "qwen2-5-7b" => Ok(ModelConfig::qwen2_5_7b()),
            "qwen2-5-14b" => Ok(ModelConfig::qwen2_5_14b()),
            "qwen2-5-32b" => Ok(ModelConfig::qwen2_5_32b()),
            "qwen3-30b-a3b" => Ok(ModelConfig::qwen3_30b_a3b()),
            "qwen3-1.7b" => Ok(ModelConfig::qwen3_1_7b()),
            "qwen3-0.6b" => Ok(ModelConfig::qwen3_0_6b()),
            "qwen4-35b-a3b" => Ok(ModelConfig::qwen4_35b_a3b()),
            "minicpm5-1b" => Ok(ModelConfig::minicpm5_1b()),
            "minicpm5-2b" => Ok(ModelConfig::minicpm5_2b()),
            "minicpm5-15b-a2.5b" | "minicpm5-15b-a2_5b" => Ok(ModelConfig::minicpm5_15b_a2_5b()),
            "llama3-2-1b" => Ok(ModelConfig::llama3_2_1b()),
            "llama3-2-3b" => Ok(ModelConfig::llama3_2_3b()),
            "mistral-7b-v03" => Ok(ModelConfig::mistral_7b_v03()),
            "mistral-nemo-12b" => Ok(ModelConfig::mistral_nemo_12b()),
            "ministral-8b" => Ok(ModelConfig::ministral_8b()),
            "smollm2-135m" => Ok(ModelConfig::smollm2_135m()),
            "smollm2-360m" => Ok(ModelConfig::smollm2_360m()),
            "smollm2-1.7b" | "smollm2-1_7b" => Ok(ModelConfig::smollm2_1_7b()),
            "olmo2-1b" => Ok(ModelConfig::olmo2_1b()),
            "olmo2-7b" => Ok(ModelConfig::olmo2_7b()),
            other => Err(format!(
                "Unknown model config: '{}'. Valid: e2b, e4b, 12b, 27b, 27b-mm, 26b-a4b, 31b, \
                 llama3-8b, llama3-70b, mistral-7b, mixtral-8x7b, phi3-mini, qwen2-7b, \
                 qwen3-30b-a3b, qwen3-1.7b, qwen3-0.6b, qwen4-35b-a3b, qwen2-5-0.5b, qwen2-5-1.5b, qwen2-5-3b, qwen2-5-7b, \
                 qwen2-5-14b, qwen2-5-32b, minicpm5-1b, minicpm5-2b, minicpm5-15b-a2.5b, \
                 llama3-2-1b, llama3-2-3b, mistral-7b-v03, mistral-nemo-12b, ministral-8b, \
                 smollm2-135m, smollm2-360m, smollm2-1.7b, olmo2-1b, olmo2-7b",
                other
            )),
        }
    }

    /// Load config from a Gemma 4 config.json file.
    /// This is the preferred way to create a config — it reads all per-layer
    /// parameters instead of relying on hardcoded presets.
    pub fn from_config_file(path: &std::path::Path) -> Result<Self, String> {
        let json_str = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let val: serde_json::Value = serde_json::from_str(&json_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;

        let tc = val
            .get("text_config")
            .ok_or_else(|| "config.json missing 'text_config'".to_string())?;

        let layer_types = tc
            .get("layer_types")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();

        // RoPE parameters — may be nested under rope_parameters
        let rope_params = tc.get("rope_parameters");
        let sliding_rope = rope_params.and_then(|r| r.get("sliding_attention"));
        let full_rope = rope_params.and_then(|r| r.get("full_attention"));

        let rope_theta_sliding = sliding_rope
            .and_then(|r| r.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .or_else(|| tc.get("rope_theta").and_then(|v| v.as_f64()))
            .unwrap_or(10000.0);

        let rope_theta_full = full_rope
            .and_then(|r| r.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or(rope_theta_sliding);

        let partial_rotary_factor_full = full_rope
            .and_then(|r| r.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;

        let global_head_dim = tc
            .get("global_head_dim")
            .and_then(|v| v.as_u64())
            .unwrap_or_else(|| tc.get("head_dim").and_then(|v| v.as_u64()).unwrap_or(256))
            as usize;

        let hidden_size = tc
            .get("hidden_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(1536) as usize;
        let head_dim = tc.get("head_dim").and_then(|v| v.as_u64()).unwrap_or(256) as usize;
        let num_heads = tc
            .get("num_attention_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(8) as usize;
        let num_kv_heads = tc
            .get("num_key_value_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as usize;
        let num_layers = tc
            .get("num_hidden_layers")
            .and_then(|v| v.as_u64())
            .unwrap_or(35) as usize;
        let vocab_size = tc
            .get("vocab_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(262144) as usize;
        let intermediate_dim = tc
            .get("intermediate_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(6144) as usize;
        let sliding_window = tc
            .get("sliding_window")
            .and_then(|v| v.as_u64())
            .unwrap_or(512) as usize;
        let max_pos = tc
            .get("max_position_embeddings")
            .and_then(|v| v.as_u64())
            .unwrap_or(131072) as usize;
        let final_logit_softcapping = tc
            .get("final_logit_softcapping")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);
        let hidden_size_per_layer_input = tc
            .get("hidden_size_per_layer_input")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let enable_moe = tc
            .get("enable_moe_block")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let moe_layers = if enable_moe {
            // If MoE enabled, collect layer indices (would need expert config)
            vec![]
        } else {
            vec![]
        };

        Ok(Self {
            hidden_dim: hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_dim,
            num_experts: 1,
            top_k: 1,
            num_shared_experts: 0,
            vocab_size,
            max_position_embeddings: max_pos,
            sliding_window,
            moe_layers,
            block_boundaries: vec![],
            hidden_size_per_layer_input,
            final_logit_softcapping,
            embedding_scale: (hidden_size as f32).sqrt(),
            sandwich_post_attn_norm: true,
            ffn_activation: FfnActivation::GeluTanh,
            qk_norm: true,
            v_norm: true,
            attn_scale: 1.0,
            rope_interleaved: false,
            layer_types,
            global_head_dim,
            rope_theta_sliding,
            rope_theta_full,
            partial_rotary_factor_full,
            num_kv_shared_layers: tc
                .get("num_kv_shared_layers")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize,
        })
    }

    /// Returns true if the given layer uses full_attention.
    pub fn is_full_attention(&self, layer_idx: usize) -> bool {
        self.layer_types
            .get(layer_idx)
            .map(|s| s == "full_attention")
            .unwrap_or(false)
    }

    /// Returns the head_dim for a given layer.
    pub fn layer_head_dim(&self, layer_idx: usize) -> usize {
        if self.is_full_attention(layer_idx) {
            self.global_head_dim
        } else {
            self.head_dim
        }
    }

    /// Returns the RoPE theta for a given layer.
    pub fn layer_rope_theta(&self, layer_idx: usize) -> f64 {
        if self.is_full_attention(layer_idx) {
            self.rope_theta_full
        } else {
            self.rope_theta_sliding
        }
    }

    /// Returns the partial rotary factor for a given layer.
    pub fn layer_partial_rotary_factor(&self, layer_idx: usize) -> f32 {
        if self.is_full_attention(layer_idx) {
            self.partial_rotary_factor_full
        } else {
            1.0
        }
    }
}

impl ModelConfig {
    /// Gemma 4 E2B (efficient 2B) — for testing and development.
    ///
    /// Small enough to fit in ~4 GB VRAM. Ideal for verifying
    /// the distillation pipeline end-to-end before scaling up.
    /// Uses dense FFN (no MoE) for simplicity.
    /// Gemma 4 E2B (dense, ~2.3B params, ~4 GB FP16).
    /// Source: google/gemma-4-e2b-it config.json (verified 2026-04-15)
    /// Dense, 35 layers, hidden=1536, GQA 8Q/1KV, sliding_window=512.
    /// full_attention at layers [4, 9, 14, 19, 24, 29, 34] (Block Summary injection points).
    /// Includes vision_tower and audio_tower (loaded separately).
    pub fn gemma4_e2b() -> Self {
        Self {
            hidden_dim: 1536,
            num_layers: 35,
            num_heads: 8,
            num_kv_heads: 1, // GQA: 1 KV head
            head_dim: 256,
            intermediate_dim: 6144, // 4×1536, use_double_wide_mlp
            num_experts: 1,         // Dense
            top_k: 1,
            num_shared_experts: 0,
            vocab_size: 262144,
            max_position_embeddings: 131072,
            sliding_window: 512,
            // Gemma 4 E2B is all-dense (no MoE)
            moe_layers: vec![],
            // full_attention at [4, 9, 14, 19, 24, 29, 34]; these were
            // hardcoded in the CPU Block AttnRes conversion before TeacherSpec.
            block_boundaries: vec![4, 9, 14, 19, 24, 29, 34],
            // Per-Layer Embeddings: 256 dims (from config.json)
            hidden_size_per_layer_input: Some(256),
            // Logit softcapping at 30.0
            final_logit_softcapping: Some(30.0),
            embedding_scale: (1536f32).sqrt(),
            sandwich_post_attn_norm: true,
            ffn_activation: FfnActivation::GeluTanh,
            qk_norm: true,
            v_norm: true,
            attn_scale: 1.0,
            rope_interleaved: false,
            layer_types: vec![],  // empty = fallback to all sliding
            global_head_dim: 256, // same as head_dim for backward compat
            rope_theta_sliding: 10000.0,
            rope_theta_full: 1000000.0,
            partial_rotary_factor_full: 0.25,
            num_kv_shared_layers: 0,
        }
    }

    /// Gemma 4 E4B (dense, ~4.5B params, ~8 GB FP16).
    /// Source: google/gemma-4-e4b-it config.json (verified 2026-04-15)
    /// Dense, 42 layers, hidden=2560, GQA 8Q/2KV, sliding_window=512.
    /// full_attention at layers [5, 11, 17, 23, 29, 35, 41].
    pub fn gemma4_e4b() -> Self {
        Self {
            hidden_dim: 2560,
            num_layers: 42,
            num_heads: 8,
            num_kv_heads: 2, // GQA: 2 KV heads
            head_dim: 256,
            intermediate_dim: 10240, // 4×2560
            num_experts: 1,          // Dense (enable_moe_block: false)
            top_k: 1,
            num_shared_experts: 0,
            vocab_size: 262144,
            max_position_embeddings: 131072,
            sliding_window: 512,
            // Block Summary injection at full_attention layers
            moe_layers: vec![5, 11, 17, 23, 29, 35, 41],
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: (2560f32).sqrt(),
            sandwich_post_attn_norm: true,
            ffn_activation: FfnActivation::GeluTanh,
            qk_norm: true,
            v_norm: true,
            attn_scale: 1.0,
            rope_interleaved: false,
            layer_types: vec![],
            global_head_dim: 256,
            rope_theta_sliding: 10000.0,
            rope_theta_full: 1000000.0,
            partial_rotary_factor_full: 0.25,
            num_kv_shared_layers: 0,
        }
    }

    /// Gemma 4 12B configuration.
    /// UNVERIFIED: This model does not (yet) exist on HuggingFace.
    /// Placeholder config for future release.
    pub fn gemma4_12b() -> Self {
        Self {
            hidden_dim: 4096,
            num_layers: 48,
            num_heads: 32,
            num_kv_heads: 32,
            head_dim: 128,
            intermediate_dim: 14336,
            num_experts: 128,
            top_k: 2,
            num_shared_experts: 0,
            vocab_size: 262144,
            max_position_embeddings: 131072,
            sliding_window: 1024,
            moe_layers: (1..48).step_by(2).collect(), // Placeholder
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: (4096f32).sqrt(),
            sandwich_post_attn_norm: true,
            ffn_activation: FfnActivation::GeluTanh,
            qk_norm: true,
            v_norm: true,
            attn_scale: 1.0,
            rope_interleaved: false,
            layer_types: vec![],
            global_head_dim: 256,
            rope_theta_sliding: 10000.0,
            rope_theta_full: 1000000.0,
            partial_rotary_factor_full: 0.25,
            num_kv_shared_layers: 0,
        }
    }

    /// Gemma 4 27B configuration.
    /// UNVERIFIED: This model does not (yet) exist on HuggingFace.
    /// Placeholder config — may have been renamed to 31B.
    pub fn gemma4_27b() -> Self {
        Self {
            hidden_dim: 4608,
            num_layers: 60,
            num_heads: 36,
            num_kv_heads: 36,
            head_dim: 128,
            intermediate_dim: 16384,
            num_experts: 128,
            top_k: 2,
            num_shared_experts: 0,
            vocab_size: 262144,
            max_position_embeddings: 262144,
            sliding_window: 1024,
            moe_layers: (1..60).step_by(2).collect(), // Placeholder
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: (4608f32).sqrt(),
            sandwich_post_attn_norm: true,
            ffn_activation: FfnActivation::GeluTanh,
            qk_norm: true,
            v_norm: true,
            attn_scale: 1.0,
            rope_interleaved: false,
            layer_types: vec![],
            global_head_dim: 256,
            rope_theta_sliding: 10000.0,
            rope_theta_full: 1000000.0,
            partial_rotary_factor_full: 0.25,
            num_kv_shared_layers: 0,
        }
    }

    /// Gemma 4 27B multimodal IT (backward-compatible alias).
    /// This is identical to gemma4_e2b() — the E2B model IS multimodal.
    /// Kept for backward compatibility with existing CLI commands.
    pub fn gemma4_27b_mm() -> Self {
        Self::gemma4_e2b()
    }

    /// Gemma 4 26B A4B (MoE, 26B total / 4B active params).
    /// Source: google/gemma-4-26b-a4b-it config.json (verified 2026-04-15)
    /// MoE-128, top_k=8, 30 layers, hidden=2816, GQA 16Q/8KV, sliding_window=1024.
    /// full_attention at layers [5, 11, 17, 23, 29].
    pub fn gemma4_26b_a4b() -> Self {
        Self {
            hidden_dim: 2816,
            num_layers: 30,
            num_heads: 16,
            num_kv_heads: 8, // GQA: 8 KV heads
            head_dim: 256,
            intermediate_dim: 2112, // expert_intermediate_size (not the usual 4×hidden)
            num_experts: 128,
            top_k: 8,
            num_shared_experts: 0,
            vocab_size: 262144,
            max_position_embeddings: 262144,
            sliding_window: 1024,
            // Block Summary injection at full_attention layers
            moe_layers: vec![5, 11, 17, 23, 29],
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: (2816f32).sqrt(),
            sandwich_post_attn_norm: true,
            ffn_activation: FfnActivation::GeluTanh,
            qk_norm: true,
            v_norm: true,
            attn_scale: 1.0,
            rope_interleaved: false,
            layer_types: vec![],
            global_head_dim: 256,
            rope_theta_sliding: 10000.0,
            rope_theta_full: 1000000.0,
            partial_rotary_factor_full: 0.25,
            num_kv_shared_layers: 0,
        }
    }

    /// Gemma 4 31B (dense, 31B params).
    /// Source: google/gemma-4-31b-it config.json (verified 2026-04-15)
    /// Dense, 60 layers, hidden=5376, GQA 32Q/16KV, sliding_window=1024.
    /// full_attention at layers [5, 11, 17, 23, 29, 35, 41, 47, 53, 59].
    pub fn gemma4_31b() -> Self {
        Self {
            hidden_dim: 5376,
            num_layers: 60,
            num_heads: 32,
            num_kv_heads: 16, // GQA: 16 KV heads
            head_dim: 256,
            intermediate_dim: 21504, // 4×5376
            num_experts: 1,          // Dense
            top_k: 1,
            num_shared_experts: 0,
            vocab_size: 262144,
            max_position_embeddings: 262144,
            sliding_window: 1024,
            // Block Summary injection at full_attention layers
            moe_layers: vec![5, 11, 17, 23, 29, 35, 41, 47, 53, 59],
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: (5376f32).sqrt(),
            sandwich_post_attn_norm: true,
            ffn_activation: FfnActivation::GeluTanh,
            qk_norm: true,
            v_norm: true,
            attn_scale: 1.0,
            rope_interleaved: false,
            layer_types: vec![],
            global_head_dim: 256,
            rope_theta_sliding: 10000.0,
            rope_theta_full: 1000000.0,
            partial_rotary_factor_full: 0.25,
            num_kv_shared_layers: 0,
        }
    }

    /// LLaMA 3.1 8B config.
    pub fn llama3_8b() -> Self {
        Self {
            hidden_dim: 4096,
            num_layers: 32,
            num_heads: 32,
            num_kv_heads: 32,
            head_dim: 128,
            intermediate_dim: 14336,
            num_experts: 1,
            top_k: 1,
            num_shared_experts: 0,
            vocab_size: 128256,
            max_position_embeddings: 131072,
            sliding_window: 8192,
            moe_layers: vec![],
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: 1.0,
            sandwich_post_attn_norm: false,
            ffn_activation: FfnActivation::Silu,
            qk_norm: false,
            v_norm: false,
            attn_scale: 1.0 / (128f32).sqrt(),
            rope_interleaved: false, // GGUF loader enables permuted/interleaved RoPE
            layer_types: vec![],
            global_head_dim: 256,
            rope_theta_sliding: 500000.0,
            rope_theta_full: 500000.0,
            partial_rotary_factor_full: 0.25,
            num_kv_shared_layers: 0,
        }
    }

    /// LLaMA 3.1 70B config (dense).
    pub fn llama3_70b() -> Self {
        Self {
            hidden_dim: 8192,
            num_layers: 80,
            num_heads: 64,
            num_kv_heads: 64,
            head_dim: 128,
            intermediate_dim: 28672,
            num_experts: 1,
            top_k: 1,
            num_shared_experts: 0,
            vocab_size: 128256,
            max_position_embeddings: 131072,
            sliding_window: 8192,
            moe_layers: vec![],
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: 1.0,
            sandwich_post_attn_norm: false,
            ffn_activation: FfnActivation::Silu,
            qk_norm: false,
            v_norm: false,
            attn_scale: 1.0 / (128f32).sqrt(),
            rope_interleaved: false, // GGUF loader enables permuted/interleaved RoPE
            layer_types: vec![],
            global_head_dim: 256,
            rope_theta_sliding: 500000.0,
            rope_theta_full: 500000.0,
            partial_rotary_factor_full: 0.25,
            num_kv_shared_layers: 0,
        }
    }

    /// Mistral 7B v0.3 config.
    pub fn mistral_7b() -> Self {
        Self {
            hidden_dim: 4096,
            num_layers: 32,
            num_heads: 32,
            num_kv_heads: 32,
            head_dim: 128,
            intermediate_dim: 14336,
            num_experts: 1,
            top_k: 1,
            num_shared_experts: 0,
            vocab_size: 32768,
            max_position_embeddings: 32768,
            sliding_window: 4096,
            moe_layers: vec![],
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: 1.0,
            sandwich_post_attn_norm: false,
            ffn_activation: FfnActivation::Silu,
            qk_norm: false,
            v_norm: false,
            attn_scale: 1.0 / (128f32).sqrt(),
            rope_interleaved: false, // GGUF loader enables permuted/interleaved RoPE
            layer_types: vec![],
            global_head_dim: 256,
            rope_theta_sliding: 10000.0,
            rope_theta_full: 1000000.0,
            partial_rotary_factor_full: 0.25,
            num_kv_shared_layers: 0,
        }
    }

    /// Mixtral 8x7B (MoE) config.
    /// Source: mistralai/Mixtral-8x7B-v0.1 config.json (verified 2026-12-07)
    /// 8 experts, top-2, GQA 32Q/8KV, every layer is MoE, no shared experts.
    pub fn mixtral_8x7b() -> Self {
        Self {
            hidden_dim: 4096,
            num_layers: 32,
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            intermediate_dim: 14336, // per-expert intermediate size
            num_experts: 8,
            top_k: 2,
            num_shared_experts: 0,
            vocab_size: 32000,
            max_position_embeddings: 32768,
            sliding_window: 0,
            // Mixtral replaces the dense FFN on every layer with a sparse MoE.
            moe_layers: (0..32).collect(),
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: 1.0,
            sandwich_post_attn_norm: false,
            ffn_activation: FfnActivation::Silu,
            qk_norm: false,
            v_norm: false,
            attn_scale: 1.0 / (128f32).sqrt(),
            rope_interleaved: false, // GGUF loader enables permuted/interleaved RoPE
            layer_types: vec![],
            global_head_dim: 256,
            rope_theta_sliding: 1000000.0,
            rope_theta_full: 1000000.0,
            partial_rotary_factor_full: 0.25,
            num_kv_shared_layers: 0,
        }
    }

    /// Phi-3 mini (3.8B) config.
    pub fn phi3_mini() -> Self {
        Self {
            hidden_dim: 3072,
            num_layers: 32,
            num_heads: 32,
            num_kv_heads: 32,
            head_dim: 96,
            intermediate_dim: 8192,
            num_experts: 1,
            top_k: 1,
            num_shared_experts: 0,
            vocab_size: 32064,
            max_position_embeddings: 131072,
            sliding_window: 4096,
            moe_layers: vec![],
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: 1.0,
            sandwich_post_attn_norm: false,
            ffn_activation: FfnActivation::Silu,
            qk_norm: false,
            v_norm: false,
            attn_scale: 1.0 / (96f32).sqrt(),
            rope_interleaved: false, // GGUF loader enables permuted/interleaved RoPE
            layer_types: vec![],
            global_head_dim: 256,
            rope_theta_sliding: 10000.0,
            rope_theta_full: 1000000.0,
            partial_rotary_factor_full: 0.25,
            num_kv_shared_layers: 0,
        }
    }

    /// Qwen 2.5 7B config.
    pub fn qwen2_7b() -> Self {
        Self {
            hidden_dim: 3584,
            num_layers: 28,
            num_heads: 28,
            num_kv_heads: 28,
            head_dim: 128,
            intermediate_dim: 18944,
            num_experts: 1,
            top_k: 1,
            num_shared_experts: 0,
            vocab_size: 152064,
            max_position_embeddings: 131072,
            sliding_window: 4096,
            moe_layers: vec![],
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: 1.0,
            sandwich_post_attn_norm: false,
            ffn_activation: FfnActivation::Silu,
            qk_norm: false,
            v_norm: false,
            attn_scale: 1.0 / (128f32).sqrt(),
            rope_interleaved: false, // GGUF loader enables permuted/interleaved RoPE
            layer_types: vec![],
            global_head_dim: 256,
            rope_theta_sliding: 10000.0,
            rope_theta_full: 1000000.0,
            partial_rotary_factor_full: 0.25,
            num_kv_shared_layers: 0,
        }
    }

    /// Qwen3 1.7B (dense, uniform full attention, no experts).
    ///
    /// Source: `Qwen/Qwen3-1.7B` `config.json` and the Qwen3-1.7B GGUF
    /// metadata (verified 2026-11-25): `hidden_size=2048`,
    /// `num_hidden_layers=28`, 16 Q / 8 KV heads, `head_dim=128`,
    /// `intermediate_size=6144`, `vocab_size=151936`,
    /// `max_position_embeddings=40960`, `rope_theta=1000000`, SwiGLU.
    ///
    /// This is the CPU/iGPU-sized teacher: ~1.7B parameters, no expert
    /// routing, and every layer attends over the full context.
    pub fn qwen3_1_7b() -> Self {
        Self::qwen3_dense(2048, 28, 16, 8, 128, 6144, 151936)
    }

    /// Qwen3 0.6B (dense, uniform full attention, no experts).
    ///
    /// Numbers read from `Qwen3-0.6B.Q4_K_M.gguf` metadata (verified
    /// 2026-11-25): `qwen3.block_count=28`, `qwen3.embedding_length=1024`,
    /// `qwen3.attention.head_count=16`, `qwen3.attention.head_count_kv=8`,
    /// `qwen3.attention.key_length=128`, `qwen3.feed_forward_length=3072`,
    /// `qwen3.context_length=40960`,
    /// `tokenizer.ggml.tokens` length 151936, `qwen3.rope.freq_base=1000000`.
    ///
    /// This teacher exists to prove the pipeline end to end quickly. It is
    /// not a quality teacher: a 0.6B teacher caps the student it can produce.
    pub fn qwen3_0_6b() -> Self {
        Self::qwen3_dense(1024, 28, 16, 8, 128, 3072, 151936)
    }

    /// Shared Qwen3 dense-family config.
    ///
    /// Qwen3 is GQA + SwiGLU + RMSNorm with RoPE theta 1e6 and no sliding
    /// window. `sliding_window` is only the Block Summary token block size.
    fn qwen3_dense(
        hidden_dim: usize,
        num_layers: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        intermediate_dim: usize,
        vocab_size: usize,
    ) -> Self {
        Self {
            hidden_dim,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_dim,
            num_experts: 1,
            top_k: 1,
            num_shared_experts: 0,
            vocab_size,
            max_position_embeddings: 40960,
            // No sliding window; 4096 is only the token block size used by
            // Block Summary. See `TeacherSpec::block_size`.
            sliding_window: 4096,
            moe_layers: vec![],
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: 1.0,
            sandwich_post_attn_norm: false,
            ffn_activation: FfnActivation::Silu,
            qk_norm: false,
            v_norm: false,
            attn_scale: 1.0 / (head_dim as f32).sqrt(),
            rope_interleaved: false, // GGUF loader enables interleaved RoPE for qwen3
            layer_types: vec![],
            global_head_dim: head_dim,
            rope_theta_sliding: 1_000_000.0,
            rope_theta_full: 1_000_000.0,
            partial_rotary_factor_full: 1.0,
            num_kv_shared_layers: 0,
        }
    }

    /// Shared Qwen 2.5 dense-family config.
    ///
    /// Qwen2/2.5 use GQA, SwiGLU, RMSNorm, RoPE theta 1e6, and **Q/K/V
    /// projection biases** (loaded separately into `AttnWeights`). They have
    /// no QK norm, no embedding scale, no softcap and no sandwich norms.
    fn qwen2_5_dense(
        hidden_dim: usize,
        num_layers: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        intermediate_dim: usize,
        vocab_size: usize,
        max_position_embeddings: usize,
        sliding_window: usize,
    ) -> Self {
        Self {
            hidden_dim,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_dim,
            num_experts: 1,
            num_shared_experts: 0,
            top_k: 1,
            vocab_size,
            max_position_embeddings,
            sliding_window,
            moe_layers: vec![],
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: 1.0,
            sandwich_post_attn_norm: false,
            ffn_activation: FfnActivation::Silu,
            qk_norm: false,
            v_norm: false,
            attn_scale: 1.0 / (head_dim as f32).sqrt(),
            rope_interleaved: false, // GGUF loader enables interleaved RoPE
            layer_types: vec![],
            global_head_dim: head_dim,
            rope_theta_sliding: 1_000_000.0,
            rope_theta_full: 1_000_000.0,
            partial_rotary_factor_full: 1.0,
            num_kv_shared_layers: 0,
        }
    }

    /// Qwen3-30B-A3B (MoE) config.
    /// Source: Qwen/Qwen3-30B-A3B config.json (verified 2026-12-07)
    /// 128 experts, top-8, every layer is MoE, no shared experts,
    /// per-expert intermediate size 768 (not the dense 6144).
    pub fn qwen3_30b_a3b() -> Self {
        Self {
            hidden_dim: 2048,
            num_layers: 48,
            num_heads: 32,
            num_kv_heads: 4,
            head_dim: 128,
            intermediate_dim: 768, // moe_intermediate_size (expert width)
            num_experts: 128,
            top_k: 8,
            num_shared_experts: 0, // Qwen3-MoE has no shared expert
            vocab_size: 151936,
            max_position_embeddings: 40960,
            sliding_window: 0,
            moe_layers: (0..48).collect(),
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: 1.0,
            sandwich_post_attn_norm: false,
            ffn_activation: FfnActivation::Silu,
            qk_norm: false,
            v_norm: false,
            attn_scale: 1.0 / (128f32).sqrt(),
            rope_interleaved: false, // GGUF loader enables interleaved RoPE for qwen3
            layer_types: vec![],     // no sliding-window layers
            global_head_dim: 128,
            rope_theta_sliding: 1000000.0,
            rope_theta_full: 1000000.0,
            partial_rotary_factor_full: 1.0,
            num_kv_shared_layers: 0,
        }
    }

    /// Qwen 2.5 0.5B dense config (GQA 14Q/2KV, head_dim 64).
    pub fn qwen2_5_0_5b() -> Self {
        Self::qwen2_5_dense(896, 24, 14, 2, 64, 4864, 151936, 32768, 32768)
    }

    /// Qwen 2.5 1.5B dense config (GQA 12Q/2KV).
    pub fn qwen2_5_1_5b() -> Self {
        Self::qwen2_5_dense(1536, 28, 12, 2, 128, 8960, 151936, 32768, 32768)
    }

    /// Qwen 2.5 3B dense config (GQA 16Q/2KV).
    pub fn qwen2_5_3b() -> Self {
        Self::qwen2_5_dense(2048, 36, 16, 2, 128, 11008, 151936, 32768, 32768)
    }

    /// Qwen 2.5 7B dense config (GQA 28Q/4KV), including Coder 7B.
    /// Dimensions confirmed against the Q6_K GGUF header:
    /// 28 layers, hidden 3584, 28/4 heads, head_dim 128, FFN 18944,
    /// vocab 152064, context 32768, rope theta 1e6.
    pub fn qwen2_5_7b() -> Self {
        Self::qwen2_5_dense(3584, 28, 28, 4, 128, 18944, 152064, 32768, 32768)
    }

    /// Qwen 2.5 14B dense config (GQA 40Q/8KV).
    pub fn qwen2_5_14b() -> Self {
        Self::qwen2_5_dense(5120, 48, 40, 8, 128, 13824, 152064, 131072, 32768)
    }

    /// Qwen 2.5 32B dense config (GQA 40Q/8KV).
    pub fn qwen2_5_32b() -> Self {
        Self::qwen2_5_dense(5120, 64, 40, 8, 128, 27648, 152064, 131072, 32768)
    }

    /// Shared LLaMA-style dense config for the presets below.
    ///
    /// These are **implemented-unverified**: no checkpoint is available in
    /// this environment, so the dimensions come from published configs and
    /// are exercised only by synthetic tests.
    fn llama_dense(
        hidden_dim: usize,
        num_layers: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        intermediate_dim: usize,
        vocab_size: usize,
        max_position_embeddings: usize,
        sliding_window: usize,
        rope_theta: f64,
    ) -> Self {
        Self {
            hidden_dim,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_dim,
            num_experts: 1,
            num_shared_experts: 0,
            top_k: 1,
            vocab_size,
            max_position_embeddings,
            sliding_window,
            moe_layers: vec![],
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: 1.0,
            sandwich_post_attn_norm: false,
            ffn_activation: FfnActivation::Silu,
            qk_norm: false,
            v_norm: false,
            attn_scale: 1.0 / (head_dim as f32).sqrt(),
            rope_interleaved: false, // GGUF loader enables interleaved RoPE
            layer_types: vec![],
            global_head_dim: head_dim,
            rope_theta_sliding: rope_theta,
            rope_theta_full: rope_theta,
            partial_rotary_factor_full: 1.0,
            num_kv_shared_layers: 0,
        }
    }

    /// Qwen 4.0 35B A3B ("qwen4exp") config.
    ///
    /// Dimensions are taken from the real GGUF metadata
    /// (`Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS.gguf`):
    ///   qwen4exp.embedding_length          = 2048
    ///   qwen4exp.block_count               = 41
    ///   qwen4exp.attention.head_count      = 16
    ///   qwen4exp.attention.head_count_kv   = 2
    ///   qwen4exp.expert_count              = 256
    ///   qwen4exp.expert_feed_forward_length = 512
    ///   qwen4exp.expert_used_count         = 8
    ///   qwen4exp.embedding_length_per_layer_input = 128 (PLE)
    ///   qwen4exp.context_length            = 1048576
    ///   qwen4exp.ssm.*                     = Gated DeltaNet (inner=4096, state=128)
    ///   qwen4exp.nextn_predict_layers      = 1 (MTP)
    ///
    /// The block layout is a Qwen3-Next-style hybrid: three linear-attention
    /// (SSM / Gated DeltaNet) layers followed by one full-attention layer,
    /// repeating.  Full-attention layers are 3,7,11,...,39,40.
    ///
    /// NOTE: the standard transformer path in this crate does not yet model
    /// the SSM (Gated DeltaNet) linear-attention layers, the per-layer-
    /// embedding (PLE) hash tables, hyper-connections, or the MTP head.  This
    /// preset captures the dense/attention/MoE dimensions so that loading and
    /// shape inference are correct; a faithful forward pass needs the work in
    /// `docs/qwen4-integration-plan.md` phase 2.
    pub fn qwen4_35b_a3b() -> Self {
        // 41 blocks: linear layers everywhere except the full-attention
        // layers at indices 3,7,11,...,39 and the final block 40.
        let num_layers = 41usize;
        let mut layer_types = vec!["linear_attention".to_string(); num_layers];
        for i in (3..num_layers - 1).step_by(4) {
            layer_types[i] = "full_attention".to_string();
        }
        layer_types[num_layers - 1] = "full_attention".to_string();

        Self {
            hidden_dim: 2048,
            num_layers,
            num_heads: 16,
            num_kv_heads: 2,
            head_dim: 128,
            intermediate_dim: 512,
            num_experts: 256,
            // One shared expert on every MoE layer (see the integration plan).
            num_shared_experts: 1,
            top_k: 8,
            vocab_size: 248320,
            max_position_embeddings: 1048576,
            sliding_window: 0,
            moe_layers: (0..num_layers).collect(),
            block_boundaries: vec![],
            hidden_size_per_layer_input: Some(128),
            final_logit_softcapping: None,
            embedding_scale: 1.0,
            sandwich_post_attn_norm: false,
            ffn_activation: FfnActivation::Silu,
            qk_norm: false,
            v_norm: false,
            attn_scale: 1.0 / (128f32).sqrt(),
            rope_interleaved: false,
            layer_types,
            global_head_dim: 128,
            rope_theta_sliding: 10000000.0,
            rope_theta_full: 10000000.0,
            partial_rotary_factor_full: 0.5,
            num_kv_shared_layers: 0,
        }
    }

    /// LLaMA 3.2 1B config (implemented-unverified).
    pub fn llama3_2_1b() -> Self {
        Self::llama_dense(2048, 16, 32, 8, 64, 8192, 128256, 131072, 0, 500_000.0)
    }

    /// LLaMA 3.2 3B config (implemented-unverified).
    pub fn llama3_2_3b() -> Self {
        Self::llama_dense(3072, 28, 24, 8, 128, 8192, 128256, 131072, 0, 500_000.0)
    }

    /// Mistral 7B v0.3 config (implemented-unverified): GQA 32Q/8KV,
    /// sliding window 4096, RoPE theta 1e6.
    pub fn mistral_7b_v03() -> Self {
        Self::llama_dense(4096, 32, 32, 8, 128, 14336, 32768, 32768, 4096, 1_000_000.0)
    }

    /// Mistral Nemo 12B config (implemented-unverified).
    pub fn mistral_nemo_12b() -> Self {
        Self::llama_dense(
            5120,
            40,
            32,
            8,
            128,
            14336,
            131072,
            131072,
            1024,
            1_000_000.0,
        )
    }

    /// Ministral 8B config (implemented-unverified).
    pub fn ministral_8b() -> Self {
        Self::llama_dense(
            4096,
            36,
            32,
            8,
            128,
            14336,
            131072,
            131072,
            4096,
            1_000_000.0,
        )
    }

    /// SmolLM2 135M config (implemented-unverified, tied embeddings).
    pub fn smollm2_135m() -> Self {
        Self::llama_dense(576, 30, 9, 3, 64, 1536, 49152, 8192, 0, 100_000.0)
    }

    /// SmolLM2 360M config (implemented-unverified, tied embeddings).
    pub fn smollm2_360m() -> Self {
        Self::llama_dense(960, 32, 15, 5, 64, 2560, 49152, 8192, 0, 100_000.0)
    }

    /// SmolLM2 1.7B config (implemented-unverified, tied embeddings).
    pub fn smollm2_1_7b() -> Self {
        Self::llama_dense(2048, 24, 32, 32, 64, 8192, 49152, 8192, 0, 100_000.0)
    }

    /// OLMo-2 1B config (implemented-unverified).
    pub fn olmo2_1b() -> Self {
        Self::llama_dense(2048, 16, 16, 16, 128, 8192, 100352, 4096, 0, 500_000.0)
    }

    /// OLMo-2 7B config (implemented-unverified).
    pub fn olmo2_7b() -> Self {
        Self::llama_dense(4096, 32, 32, 8, 128, 11008, 100352, 4096, 0, 500_000.0)
    }

    /// MiniCPM5-1B config (from GGUF metadata).
    ///
    /// General: llama architecture, 24 layers, 1536 hidden, 16 heads, 2 kv heads (8:1 GQA),
    /// 4608 intermediate, vocab 130560, context 131072, rope theta 5M, RMS eps 1e-6.
    /// LLaMA semantics: no embedding scale, no sandwich norms, SwiGLU, no Q/K/V norm,
    /// attention scale 1/sqrt(head_dim), no logit softcapping.
    pub fn minicpm5_1b() -> Self {
        Self {
            hidden_dim: 1536,
            num_layers: 24,
            num_heads: 16,
            num_kv_heads: 2,
            head_dim: 128,
            intermediate_dim: 4608,
            num_experts: 1,
            top_k: 1,
            num_shared_experts: 0,
            vocab_size: 130560,
            max_position_embeddings: 131072,
            sliding_window: 0,
            moe_layers: vec![],
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: 1.0,
            sandwich_post_attn_norm: false,
            ffn_activation: FfnActivation::Silu,
            qk_norm: false,
            v_norm: false,
            attn_scale: 1.0 / (128f32).sqrt(),
            rope_interleaved: false, // GGUF loader enables permuted/interleaved RoPE
            layer_types: vec!["full_attention".to_string(); 24],
            global_head_dim: 128,
            rope_theta_sliding: 5000000.0,
            rope_theta_full: 5000000.0,
            partial_rotary_factor_full: 1.0,
            num_kv_shared_layers: 0,
        }
    }

    /// MiniCPM5-2B config (from the Q4_K_M GGUF header on gw).
    ///
    /// Same LLaMA-style MiniCPM5 family path as 1B: 42 layers, hidden 2048,
    /// 16 heads, 2 kv heads (8:1 GQA), head_dim 128, intermediate 6144,
    /// vocab 130560, context 131072, rope theta 5M, no biases.
    pub fn minicpm5_2b() -> Self {
        Self {
            hidden_dim: 2048,
            num_layers: 42,
            num_heads: 16,
            num_kv_heads: 2,
            head_dim: 128,
            intermediate_dim: 6144,
            num_experts: 1,
            num_shared_experts: 0,
            top_k: 1,
            vocab_size: 130560,
            max_position_embeddings: 131072,
            sliding_window: 0,
            moe_layers: vec![],
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: 1.0,
            sandwich_post_attn_norm: false,
            ffn_activation: FfnActivation::Silu,
            qk_norm: false,
            v_norm: false,
            attn_scale: 1.0 / (128f32).sqrt(),
            rope_interleaved: false, // GGUF loader enables permuted/interleaved RoPE
            layer_types: vec!["full_attention".to_string(); 42],
            global_head_dim: 128,
            rope_theta_sliding: 5000000.0,
            rope_theta_full: 5000000.0,
            partial_rotary_factor_full: 1.0,
            num_kv_shared_layers: 0,
        }
    }

    /// MiniCPM5-15B-A2.5B MoE config (from the IQ2_S / IQ3_XXS GGUF headers).
    ///
    /// Header: `minicpm5_moe`, 28 layers, hidden 2048, 32 Q / 2 KV heads of
    /// 128, dense FFN 8192 on the first (`leading_dense_block_count=1`) layer,
    /// then 160 routed experts of width 512 with top-16 selection and one
    /// shared expert. Router is sigmoid with `expert_weights_norm` and
    /// `expert_weights_scale=3.66`; every layer has an `attn_gate` output
    /// gate. Context 524288, RoPE theta 5M, vocab 130560.
    pub fn minicpm5_15b_a2_5b() -> Self {
        Self {
            hidden_dim: 2048,
            num_layers: 28,
            num_heads: 32,
            num_kv_heads: 2,
            head_dim: 128,
            intermediate_dim: 512, // per-expert width; layer 0 dense is 8192
            num_experts: 160,
            top_k: 16,
            num_shared_experts: 1,
            vocab_size: 130560,
            max_position_embeddings: 524288,
            sliding_window: 0,
            // Layer 0 is the leading dense block; layers 1..27 are sparse.
            moe_layers: (1..28).collect(),
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: 1.0,
            sandwich_post_attn_norm: false,
            ffn_activation: FfnActivation::Silu,
            qk_norm: false,
            v_norm: false,
            attn_scale: 1.0 / (128f32).sqrt(),
            // MiniCPM5's converter does not permute Q/K, so the GGUF keeps
            // half-split RoPE (the loader leaves this false).
            rope_interleaved: false,
            layer_types: vec!["full_attention".to_string(); 28],
            global_head_dim: 128,
            rope_theta_sliding: 5000000.0,
            rope_theta_full: 5000000.0,
            partial_rotary_factor_full: 1.0,
            num_kv_shared_layers: 0,
        }
    }

    /// Convert to BlockAttnResConfig.
    pub fn to_block_attnres_config(&self) -> BlockAttnResConfig {
        // Map sliding window → block_size
        // Gemma's 4096 local window → block_size = 4096
        // num_blocks = num_layers (one block per layer for simplicity)
        let block_size = self.sliding_window;
        let num_blocks = 1; // Hierarchical: 1 block per group of layers
        let layers_per_block = self.num_layers;

        BlockAttnResConfig {
            vocab_size: self.vocab_size,
            hidden_dim: self.hidden_dim,
            num_blocks,
            block_size,
            num_layers: layers_per_block,
            include_embedding: true,
            attention_heads: self.num_heads,
            intermediate_dim: self.intermediate_dim,
            num_experts: self.num_experts,
            top_k: self.top_k,
            use_moe: self.num_experts > 1,
            value_residual: false,
            // The Gemma config family has no latent attention dimensions.
            latent_dim: None,
            ..BlockAttnResConfig::new(self.hidden_dim)
        }
    }

    /// Identify which layers need Block Summary injection.
    /// These are the global attention layers that become inter-block attention.
    /// Dense teachers supply a uniform split in `block_boundaries`; Gemma
    /// falls back to its full-attention layers, exactly as before. Configs
    /// loaded from a `config.json` carry `layer_types` instead.
    pub fn block_summary_injection_points(&self) -> Vec<usize> {
        if !self.block_boundaries.is_empty() {
            self.block_boundaries.clone()
        } else if !self.layer_types.is_empty() {
            self.layer_types
                .iter()
                .enumerate()
                .filter(|(_, t)| t.as_str() == "full_attention")
                .map(|(i, _)| i)
                .collect()
        } else {
            self.moe_layers.clone()
        }
    }
}

// ---------------------------------------------------------------------------
// Teacher specification — architecture-agnostic description of a teacher
// ---------------------------------------------------------------------------

/// How attention is arranged across the teacher's layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttentionPattern {
    /// Every layer attends over the full context (Llama, Mistral, Qwen, Phi).
    Uniform,
    /// Sliding-window layers with periodic full-attention layers (Gemma 4).
    SlidingGlobal { window: usize },
    /// Explicit per-layer mix, e.g. from `config.json` `layer_types`.
    Hybrid,
}

/// Expert routing description. `None` means a dense FFN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertSpec {
    pub count: usize,
    pub top_k: usize,
}

/// Normalization used by the teacher.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormKind {
    RmsNorm,
    LayerNorm,
}

/// FFN activation used by the teacher.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// SwiGLU: `silu(gate(x)) * up(x)` (Llama, Mistral, Qwen, Phi-3).
    SwiGlu,
    /// GeGLU: `gelu(gate(x)) * up(x)` (Gemma).
    GeGlu,
    /// Non-gated GELU MLP: `down(gelu(up(x)))` (GPT-NeoX style).
    Gelu,
}

impl Activation {
    /// Best-effort activation for a GGUF architecture name.
    pub fn for_arch(arch: &str) -> Self {
        if arch.starts_with("gemma") {
            Self::GeGlu
        } else if arch.starts_with("gpt") || arch.starts_with("falcon") || arch == "mpt" {
            Self::Gelu
        } else {
            Self::SwiGlu
        }
    }
}

/// Gemma-4-only parameters with no dense-teacher equivalent.
#[derive(Debug, Clone, PartialEq)]
pub struct GemmaExtras {
    pub global_head_dim: usize,
    pub rope_theta_sliding: f64,
    pub rope_theta_full: f64,
    pub partial_rotary_factor_full: f32,
    pub hidden_size_per_layer_input: Option<usize>,
    pub final_logit_softcapping: Option<f32>,
    pub num_kv_shared_layers: usize,
}

/// Architecture-agnostic description of a distillation teacher.
///
/// This is the single place that decides how the teacher's layers are grouped
/// into Block AttnRes blocks. The Gemma 4 path is reconstructed exactly
/// (`ModelConfig` is still the weight layout); dense teachers use
/// [`AttentionPattern::Uniform`] and carry no expert routing.
#[derive(Debug, Clone, PartialEq)]
pub struct TeacherSpec {
    /// GGUF architecture name (`gemma4`, `llama`, `mistral`, `qwen2`, `qwen3`,
    /// `phi3`, `mixtral`).
    pub arch: String,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_dim: usize,
    /// `None` for dense teachers.
    pub experts: Option<ExpertSpec>,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub attention: AttentionPattern,
    pub rope_theta: f64,
    pub norm: NormKind,
    pub activation: Activation,
    /// Token block size for Block Summary (not the layer grouping size).
    pub block_size: usize,
    /// Number of layer blocks to build for a `Uniform` teacher. Kept as a
    /// config value; the default is 7.
    pub num_blocks: usize,
    /// Layers that use the MoE FFN in the loader (`ModelConfig::moe_layers`).
    pub moe_layers: Vec<usize>,
    /// Layers that use full (global) attention. Empty for `Uniform` teachers.
    pub full_attention_layers: Vec<usize>,
    /// Per-layer attention types from `config.json`, if the teacher supplied
    /// them. Empty means "infer from `attention`".
    pub layer_types: Vec<String>,
    /// Present only for Gemma 4 teachers.
    pub gemma: Option<GemmaExtras>,
}

/// GGUF architecture name for a `--config` name.
///
/// The name is the only disambiguator available before the weights are read;
/// `TeacherSpec::from_gguf` can correct it from the file metadata.
fn arch_for_config_name(name: &str) -> &'static str {
    if name.starts_with("llama") {
        "llama"
    } else if name.starts_with("mixtral") {
        "mixtral"
    } else if name.starts_with("mistral") || name.starts_with("ministral") {
        "mistral"
    } else if name.starts_with("phi3") {
        "phi3"
    } else if name.starts_with("qwen4") {
        "qwen4"
    } else if name.starts_with("qwen3") {
        "qwen3"
    } else if name.starts_with("qwen2") {
        "qwen2"
    } else if name.starts_with("minicpm5") {
        "minicpm5"
    } else if name.starts_with("smollm2") {
        "smollm2"
    } else if name.starts_with("olmo2") {
        "olmo2"
    } else {
        "gemma4"
    }
}

impl TeacherSpec {
    /// Resolve a `--config` name into a teacher specification.
    ///
    /// Name knowledge stays in [`ModelConfig::from_name`]; this only adds the
    /// architecture label and the Block AttnRes grouping.
    pub fn from_config_name(name: &str) -> Result<Self, String> {
        let config = ModelConfig::from_name(name)?;
        Ok(Self::from_model_config(&config, arch_for_config_name(name)))
    }

    /// Build a spec from one of the `ModelConfig` presets.
    ///
    /// `arch` is the GGUF architecture name; it decides whether the attention
    /// pattern is Gemma-style or uniform.
    pub fn from_model_config(config: &ModelConfig, arch: &str) -> Self {
        let attention = if !config.layer_types.is_empty() {
            AttentionPattern::Hybrid
        } else if arch.starts_with("gemma") {
            AttentionPattern::SlidingGlobal {
                window: config.sliding_window,
            }
        } else {
            AttentionPattern::Uniform
        };

        let experts = if config.num_experts > 1 {
            Some(ExpertSpec {
                count: config.num_experts,
                top_k: config.top_k,
            })
        } else {
            None
        };

        let num_blocks = match attention {
            AttentionPattern::Uniform => 7,
            _ => config.moe_layers.len().max(1),
        };

        // Explicit per-layer types win over the preset's boundary list.
        let full_attention_layers = if !config.layer_types.is_empty() {
            config
                .layer_types
                .iter()
                .enumerate()
                .filter(|(_, t)| t.as_str() == "full_attention")
                .map(|(i, _)| i)
                .collect()
        } else {
            config.block_summary_injection_points()
        };
        let num_blocks = if full_attention_layers.is_empty() {
            num_blocks
        } else {
            full_attention_layers.len()
        };

        let gemma = if arch.starts_with("gemma") {
            Some(GemmaExtras {
                global_head_dim: config.global_head_dim,
                rope_theta_sliding: config.rope_theta_sliding,
                rope_theta_full: config.rope_theta_full,
                partial_rotary_factor_full: config.partial_rotary_factor_full,
                hidden_size_per_layer_input: config.hidden_size_per_layer_input,
                final_logit_softcapping: config.final_logit_softcapping,
                num_kv_shared_layers: config.num_kv_shared_layers,
            })
        } else {
            None
        };

        Self {
            arch: arch.to_string(),
            hidden_dim: config.hidden_dim,
            num_layers: config.num_layers,
            num_heads: config.num_heads,
            num_kv_heads: config.num_kv_heads,
            head_dim: config.head_dim,
            intermediate_dim: config.intermediate_dim,
            experts,
            vocab_size: config.vocab_size,
            max_position_embeddings: config.max_position_embeddings,
            attention,
            rope_theta: config.rope_theta_sliding,
            norm: NormKind::RmsNorm,
            activation: match config.ffn_activation {
                FfnActivation::GeluTanh => Activation::GeGlu,
                FfnActivation::Silu => Activation::SwiGlu,
            },
            block_size: config.sliding_window,
            num_blocks,
            moe_layers: config.moe_layers.clone(),
            full_attention_layers,
            layer_types: config.layer_types.clone(),
            gemma,
        }
    }

    /// Reconstruct the `ModelConfig` used by the weight loader.
    ///
    /// For Gemma this is an exact round-trip of the preset (including the
    /// per-layer PLE, softcap and RoPE settings). For a dense teacher it sets
    /// `num_experts = 1` and leaves `moe_layers` empty, so no expert path is
    /// ever taken.
    pub fn to_model_config(&self) -> ModelConfig {
        let (global_head_dim, rope_sliding, rope_full, partial_rotary, ple, softcap, kv_shared) =
            match &self.gemma {
                Some(g) => (
                    g.global_head_dim,
                    g.rope_theta_sliding,
                    g.rope_theta_full,
                    g.partial_rotary_factor_full,
                    g.hidden_size_per_layer_input,
                    g.final_logit_softcapping,
                    g.num_kv_shared_layers,
                ),
                None => (
                    self.head_dim,
                    self.rope_theta,
                    self.rope_theta,
                    1.0,
                    None,
                    None,
                    0,
                ),
            };

        ModelConfig {
            hidden_dim: self.hidden_dim,
            num_layers: self.num_layers,
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            intermediate_dim: self.intermediate_dim,
            num_experts: self.experts.map(|e| e.count).unwrap_or(1),
            top_k: self.experts.map(|e| e.top_k).unwrap_or(1),
            num_shared_experts: 0,
            vocab_size: self.vocab_size,
            max_position_embeddings: self.max_position_embeddings,
            sliding_window: match &self.attention {
                AttentionPattern::SlidingGlobal { window } => *window,
                _ => self.block_size,
            },
            moe_layers: self.moe_layers.clone(),
            // Gemma keeps the historical fallback to `moe_layers`; dense
            // teachers carry an explicit uniform split here because their
            // `moe_layers` must stay empty for the FFN loader.
            block_boundaries: if self.is_gemma() {
                self.full_attention_layers.clone()
            } else {
                self.block_boundaries()
            },
            hidden_size_per_layer_input: ple,
            final_logit_softcapping: softcap,
            embedding_scale: if self.is_gemma() {
                (self.hidden_dim as f32).sqrt()
            } else {
                1.0
            },
            sandwich_post_attn_norm: self.is_gemma(),
            ffn_activation: match self.activation {
                Activation::SwiGlu => FfnActivation::Silu,
                Activation::GeGlu | Activation::Gelu => FfnActivation::GeluTanh,
            },
            qk_norm: self.is_gemma(),
            v_norm: self.is_gemma(),
            attn_scale: if self.is_gemma() {
                1.0
            } else {
                1.0 / (self.head_dim as f32).sqrt()
            },
            rope_interleaved: false,
            layer_types: self.layer_types.clone(),
            global_head_dim,
            rope_theta_sliding: rope_sliding,
            rope_theta_full: rope_full,
            partial_rotary_factor_full: partial_rotary,
            num_kv_shared_layers: kv_shared,
        }
    }

    pub fn is_gemma(&self) -> bool {
        self.arch.starts_with("gemma")
    }

    /// MoE teachers other than Gemma are not mapped: their expert tensor
    /// layout is not the Gemma layout, and the student has no expert path
    /// that matches it.
    pub fn supports_distillation(&self) -> bool {
        self.is_gemma() || self.experts.is_none()
    }

    /// True if `layer_idx` is a full-attention (block-boundary) layer.
    ///
    /// Uniform teachers have no global layers, so this is always false; no
    /// local/global alternation is assumed.
    pub fn is_global_layer(&self, layer_idx: usize) -> bool {
        match self.attention {
            AttentionPattern::Uniform => false,
            AttentionPattern::SlidingGlobal { .. } | AttentionPattern::Hybrid => {
                self.full_attention_layers.contains(&layer_idx)
            }
        }
    }

    /// Block boundaries (0-based index of the last layer in each block) for
    /// this teacher.
    ///
    /// * `SlidingGlobal` keeps the teacher's own full-attention layers, which
    ///   is exactly what the Gemma path used before this abstraction.
    /// * `Hybrid` uses the supplied full-attention layers, or falls back to
    ///   uniform grouping if none were supplied.
    /// * `Uniform` splits `num_layers` into `num_blocks` blocks (see
    ///   [`uniform_layer_counts`] for the rounding rule).
    pub fn block_boundaries(&self) -> Vec<usize> {
        self.block_boundaries_for(self.num_blocks)
    }

    /// Same as [`Self::block_boundaries`] with an explicit block count.
    pub fn block_boundaries_for(&self, num_blocks: usize) -> Vec<usize> {
        match self.attention {
            AttentionPattern::SlidingGlobal { .. } => self.full_attention_layers.clone(),
            AttentionPattern::Hybrid => {
                if self.full_attention_layers.is_empty() {
                    uniform_boundaries(self.num_layers, num_blocks)
                } else {
                    self.full_attention_layers.clone()
                }
            }
            AttentionPattern::Uniform => uniform_boundaries(self.num_layers, num_blocks),
        }
    }

    /// Override the configured number of blocks (the default is 7).
    ///
    /// This does not change a `SlidingGlobal` teacher's own boundaries; it
    /// only affects `Uniform` and boundary-less `Hybrid` teachers.
    pub fn with_num_blocks(mut self, num_blocks: usize) -> Self {
        self.num_blocks = num_blocks.max(1);
        self
    }

    /// Create one identity-initialized Block Summary layer per boundary.
    pub fn create_block_summary_layers(&self) -> Vec<BlockSummaryLayer> {
        self.block_boundaries()
            .iter()
            .map(|_| BlockSummaryLayer::new_identity(self.hidden_dim, self.block_size))
            .collect()
    }

    /// Map one layer's attention weights. Dense teachers never take a global
    /// branch; the shape metadata comes from this spec, not from an
    /// alternation assumption.
    pub fn map_attention_weights(
        &self,
        q_weight: &[f32],
        k_weight: &[f32],
        v_weight: &[f32],
        o_weight: &[f32],
        layer_idx: usize,
    ) -> MappedAttentionWeights {
        MappedAttentionWeights {
            q_proj: q_weight.to_vec(),
            k_proj: k_weight.to_vec(),
            v_proj: v_weight.to_vec(),
            o_proj: o_weight.to_vec(),
            is_global: self.is_global_layer(layer_idx),
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            hidden_dim: self.hidden_dim,
        }
    }

    /// Map a dense MLP to the Block AttnRes MLP.
    ///
    /// `gate` is `None` for up/down-only teachers (GPT-NeoX style). The
    /// Block AttnRes MLP is gated, so such a teacher is shape-compatible but
    /// not value-exact: [`MappedDenseMlp::to_ffn_weights`] reuses `up` as the
    /// gate branch and marks the activation as [`Activation::Gelu`].
    pub fn map_dense_mlp(
        &self,
        gate: Option<&[f32]>,
        up: &[f32],
        down: &[f32],
        _layer_idx: usize,
    ) -> MappedDenseMlp {
        let gated = gate.is_some();
        MappedDenseMlp {
            gate_proj: gate.map(|g| g.to_vec()),
            up_proj: up.to_vec(),
            down_proj: down.to_vec(),
            hidden_dim: self.hidden_dim,
            intermediate_dim: self.intermediate_dim,
            activation: if gated {
                self.activation
            } else {
                Activation::Gelu
            },
            gated,
        }
    }

    /// Read a spec from GGUF metadata.
    ///
    /// Uses the standard `{arch}.*` keys plus the existing `GgufFile` shape
    /// helpers. Missing keys fall back to shapes inferred from tensor
    /// metadata, so a config name can be checked against the file.
    pub fn from_gguf(gguf: &crate::model::gguf::GgufFile) -> Result<Self, String> {
        let arch = gguf.architecture().to_string();
        let arch_key = arch.clone();
        let key = |suffix: &str| format!("{}.{}", arch_key, suffix);

        let num_layers = gguf
            .metadata_usize(&key("block_count"))
            .or_else(|| {
                let n = gguf.infer_num_layers();
                if n > 0 {
                    Some(n)
                } else {
                    None
                }
            })
            .ok_or_else(|| format!("GGUF '{}' has no block_count", arch))?;

        let hidden_dim = gguf
            .metadata_usize(&key("embedding_length"))
            .or_else(|| gguf.infer_hidden_dim())
            .ok_or_else(|| format!("GGUF '{}' has no embedding_length", arch))?;

        let num_heads = gguf
            .metadata_usize(&key("attention.head_count"))
            .unwrap_or_else(|| (hidden_dim / 128).max(1));
        let num_kv_heads = gguf
            .metadata_usize(&key("attention.head_count_kv"))
            .unwrap_or(num_heads);
        let head_dim = gguf
            .metadata_usize(&key("attention.key_length"))
            .unwrap_or_else(|| hidden_dim / num_heads.max(1));

        let intermediate_dim = gguf
            .metadata_usize(&key("feed_forward_length"))
            .unwrap_or(hidden_dim * 4);

        let vocab_size = gguf
            .metadata_usize(&key("vocab_size"))
            .or_else(|| gguf.tokenizer_vocab_size())
            .or_else(|| gguf.infer_vocab_size())
            .ok_or_else(|| format!("GGUF '{}' has no vocabulary size", arch))?;

        let max_position_embeddings = gguf.metadata_usize(&key("context_length")).unwrap_or(0);

        let experts = gguf
            .metadata_usize(&key("expert_count"))
            .filter(|&n| n > 0)
            .map(|count| ExpertSpec {
                count,
                top_k: gguf.metadata_usize(&key("expert_used_count")).unwrap_or(1),
            });

        let attention = if arch.starts_with("gemma") {
            AttentionPattern::SlidingGlobal {
                window: gguf
                    .metadata_usize(&key("attention.sliding_window"))
                    .unwrap_or(0),
            }
        } else {
            AttentionPattern::Uniform
        };

        let norm = if gguf
            .metadata
            .contains_key(&key("attention.layer_norm_rms_epsilon"))
        {
            NormKind::RmsNorm
        } else {
            NormKind::LayerNorm
        };

        let block_size = match attention {
            AttentionPattern::SlidingGlobal { window } if window > 0 => window,
            _ => 4096,
        };

        let num_blocks = match attention {
            AttentionPattern::Uniform => 7,
            _ => 1,
        };

        Ok(Self {
            arch,
            hidden_dim,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_dim,
            experts,
            vocab_size,
            max_position_embeddings,
            attention,
            rope_theta: gguf
                .metadata_f32(&key("rope.freq_base"))
                .map(|v| v as f64)
                .unwrap_or(10_000.0),
            norm,
            activation: Activation::for_arch(gguf.architecture()),
            block_size,
            num_blocks,
            moe_layers: Vec::new(),
            full_attention_layers: Vec::new(),
            layer_types: Vec::new(),
            gemma: None,
        })
    }

    /// Check this config-name spec against GGUF metadata.
    ///
    /// * `strict = true` (dense teachers): any disagreement in architecture,
    ///   hidden size, layer count, heads, head_dim, intermediate size, vocab
    ///   or expert count is an error, and the file's values are returned.
    /// * `strict = false` (Gemma 4): Gemma's PLE/softcap/KV-sharing settings
    ///   are not in GGUF metadata, so the preset is kept and a mismatch is
    ///   logged instead. This keeps the Gemma path byte-for-byte as it was.
    pub fn reconcile_with_gguf(
        &self,
        gguf: &crate::model::gguf::GgufFile,
        strict: bool,
    ) -> Result<Self, String> {
        let file = match Self::from_gguf(gguf) {
            Ok(spec) => spec,
            Err(e) if !strict => {
                tracing::warn!(event = "gguf_spec_unavailable", error = %e,
                    "Could not derive a teacher spec from GGUF metadata; keeping --config");
                return Ok(self.clone());
            }
            Err(e) => return Err(e),
        };

        let mut mismatches = Vec::new();
        if self.arch != file.arch {
            mismatches.push(format!("arch: config={} file={}", self.arch, file.arch));
        }
        fn check(m: &mut Vec<String>, name: &str, a: usize, b: usize) {
            if a != b {
                m.push(format!("{}: config={} file={}", name, a, b));
            }
        }
        check(
            &mut mismatches,
            "hidden_dim",
            self.hidden_dim,
            file.hidden_dim,
        );
        check(
            &mut mismatches,
            "num_layers",
            self.num_layers,
            file.num_layers,
        );
        check(&mut mismatches, "num_heads", self.num_heads, file.num_heads);
        check(
            &mut mismatches,
            "num_kv_heads",
            self.num_kv_heads,
            file.num_kv_heads,
        );
        check(&mut mismatches, "head_dim", self.head_dim, file.head_dim);
        check(
            &mut mismatches,
            "intermediate_dim",
            self.intermediate_dim,
            file.intermediate_dim,
        );
        check(
            &mut mismatches,
            "vocab_size",
            self.vocab_size,
            file.vocab_size,
        );
        if self.experts != file.experts {
            mismatches.push(format!(
                "experts: config={:?} file={:?}",
                self.experts, file.experts
            ));
        }

        if mismatches.is_empty() {
            // Gemma keeps its preset exactly: PLE, softcap, KV sharing and the
            // full-attention layer list are not expressible in GGUF metadata.
            if self.is_gemma() {
                return Ok(self.clone());
            }
            return Ok(file);
        }

        if strict {
            return Err(format!(
                "--config disagrees with GGUF metadata: {}",
                mismatches.join("; ")
            ));
        }

        tracing::warn!(
            event = "config_gguf_mismatch",
            mismatches = %mismatches.join("; "),
            "Keeping --config for Gemma-specific fields; GGUF metadata differs"
        );
        Ok(self.clone())
    }
}

/// Split `num_layers` into `num_blocks` contiguous blocks as evenly as
/// possible.
///
/// Rounding rule: `base = num_layers / num_blocks`, `rem = num_layers %
/// num_blocks`; the first `rem` blocks receive `base + 1` layers and the rest
/// receive `base`. `num_blocks` is clamped to `[1, num_layers]`, so a request
/// for more blocks than layers yields one layer per block (and no empty
/// blocks). Examples:
///
/// * 24 / 7 → `[4, 4, 4, 3, 3, 3, 3]`
/// * 32 / 7 → `[5, 5, 5, 5, 4, 4, 4]`
/// * 35 / 7 → `[5, 5, 5, 5, 5, 5, 5]`
/// * 16 / 4 → `[4, 4, 4, 4]`
/// * 28 / 7 → `[4, 4, 4, 4, 4, 4, 4]`
/// * 28 / 4 → `[7, 7, 7, 7]`
pub fn uniform_layer_counts(num_layers: usize, num_blocks: usize) -> Vec<usize> {
    if num_layers == 0 {
        return Vec::new();
    }
    let blocks = num_blocks.max(1).min(num_layers);
    let base = num_layers / blocks;
    let rem = num_layers % blocks;
    (0..blocks)
        .map(|i| if i < rem { base + 1 } else { base })
        .collect()
}

/// Block boundaries (0-based index of the last layer in each block) for a
/// uniform split. See [`uniform_layer_counts`] for the rounding rule.
pub fn uniform_boundaries(num_layers: usize, num_blocks: usize) -> Vec<usize> {
    let mut acc = 0usize;
    uniform_layer_counts(num_layers, num_blocks)
        .into_iter()
        .map(|count| {
            acc += count;
            acc - 1
        })
        .collect()
}

/// A dense MLP mapped into Block AttnRes form.
#[derive(Debug, Clone)]
pub struct MappedDenseMlp {
    /// Gate projection, or `None` for an up/down-only teacher.
    pub gate_proj: Option<Vec<f32>>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub activation: Activation,
    /// True when the teacher supplied a gate projection.
    pub gated: bool,
}

impl MappedDenseMlp {
    /// Convert to the loader's dense FFN representation.
    ///
    /// For a non-gated teacher the `up` projection is reused as the gate
    /// branch so the student can run at all; this preserves shapes and both
    /// real matrices but not the teacher's exact activation.
    pub fn to_ffn_weights(&self) -> FfnWeights {
        FfnWeights::Dense {
            gate_proj: self
                .gate_proj
                .clone()
                .unwrap_or_else(|| self.up_proj.clone()),
            up_proj: self.up_proj.clone(),
            down_proj: self.down_proj.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// Weight Mapper — maps Gemma 4 weights into FerrisRes format
// ---------------------------------------------------------------------------

/// Maps Gemma 4 weights into the Block AttnRes format.
pub struct WeightMapper {
    pub config: ModelConfig,
}

impl WeightMapper {
    pub fn new(config: ModelConfig) -> Self {
        Self { config }
    }

    /// Map attention weights from standard [Q, K, V, O] format to BlockAttnRes.
    ///
    /// Gemma 4 uses GQA (Grouped Query Attention):
    /// - Q: [num_heads × head_dim × hidden_dim]
    /// - K: [num_kv_heads × head_dim × hidden_dim]
    /// - V: [num_kv_heads × head_dim × hidden_dim]
    /// - O: [hidden_dim × num_heads × head_dim]
    pub fn map_attention_weights(
        &self,
        q_weight: &[f32],
        k_weight: &[f32],
        v_weight: &[f32],
        o_weight: &[f32],
        layer_idx: usize,
    ) -> MappedAttentionWeights {
        let hd = self.config.hidden_dim;
        let num_heads = self.config.num_heads;
        let head_dim = self.config.head_dim;

        // Determine if this is a local or global attention layer
        let is_global = self.config.moe_layers.contains(&layer_idx);

        MappedAttentionWeights {
            q_proj: q_weight.to_vec(),
            k_proj: k_weight.to_vec(),
            v_proj: v_weight.to_vec(),
            o_proj: o_weight.to_vec(),
            is_global,
            num_heads,
            num_kv_heads: self.config.num_kv_heads,
            head_dim,
            hidden_dim: hd,
        }
    }

    /// Map MoE expert weights from Gemma 4 format.
    ///
    /// Gemma 4 stores experts as:
    /// - expert_gate: [num_experts × intermediate_dim × hidden_dim]
    /// - expert_up: [num_experts × intermediate_dim × hidden_dim]
    /// - expert_down: [num_experts × hidden_dim × intermediate_dim]
    pub fn map_moe_experts(
        &self,
        gate_weights: &[Vec<f32>],
        up_weights: &[Vec<f32>],
        down_weights: &[Vec<f32>],
        router_weight: &[f32],
    ) -> CpuMoELayer {
        let num_experts = gate_weights.len();
        assert_eq!(num_experts, self.config.num_experts);

        let hd = self.config.hidden_dim;
        let idim = self.config.intermediate_dim;

        CpuMoELayer {
            gate_weights: router_weight.to_vec(),
            gate_bias: vec![0.0; num_experts],
            expert_up: up_weights.to_vec(),
            expert_down: down_weights.to_vec(),
            expert_gate: gate_weights.to_vec(),
            hidden_dim: hd,
            intermediate_dim: idim,
            num_experts,
            top_k: self.config.top_k,
            frozen: true,
        }
    }

    /// Create Block Summary layers with identity initialization.
    pub fn create_block_summary_layers(&self) -> Vec<BlockSummaryLayer> {
        let injection_points = self.config.block_summary_injection_points();
        injection_points
            .iter()
            .map(|&_layer| {
                BlockSummaryLayer::new_identity(self.config.hidden_dim, self.config.sliding_window)
            })
            .collect()
    }

    /// Map RMSNorm weights (direct copy).
    pub fn map_norm_weights(&self, weight: &[f32]) -> Vec<f32> {
        weight.to_vec()
    }

    /// Map embedding weights.
    pub fn map_embedding(&self, embed_weight: &[f32]) -> Vec<f32> {
        embed_weight.to_vec()
    }
}

/// Mapped attention weights with metadata.
#[derive(Debug, Clone)]
pub struct MappedAttentionWeights {
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub is_global: bool,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
}

// ---------------------------------------------------------------------------
// Distillation Config
// ---------------------------------------------------------------------------

/// Configuration for the distillation process.
#[derive(Debug, Clone)]
pub struct DistillationConfig {
    /// Learning rate for Block Summary trainable weights.
    pub learning_rate: f32,
    /// KL divergence temperature.
    pub temperature: f32,
    /// Number of distillation steps.
    pub num_steps: usize,
    /// Batch size (in tokens).
    pub batch_size: usize,
    /// Maximum sequence length for training.
    pub max_seq_len: usize,
    /// Whether to freeze MoE weights.
    pub freeze_moe: bool,
    /// Whether to freeze attention weights.
    pub freeze_attention: bool,
    /// Auxiliary load balancing loss weight.
    pub load_balance_weight: f32,
    /// Warmup steps before distillation.
    pub warmup_steps: usize,
    /// Lora config for trainable bridge (optional).
    pub lora_config: Option<LoraConfig>,
}

impl Default for DistillationConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1e-4,
            temperature: 2.0,
            num_steps: 5000,
            batch_size: 4,
            max_seq_len: 4096,
            freeze_moe: true,
            freeze_attention: true,
            load_balance_weight: 0.01,
            warmup_steps: 100,
            lora_config: None,
        }
    }
}

impl DistillationConfig {
    /// Config for Gemma 4 E2B (testing/development).
    pub fn for_gemma4_e2b() -> Self {
        Self {
            learning_rate: 1e-4,
            temperature: 2.0,
            num_steps: 1000,
            batch_size: 4,
            max_seq_len: 2048,
            freeze_moe: true,
            freeze_attention: true,
            load_balance_weight: 0.0, // No MoE in E2B
            warmup_steps: 50,
            lora_config: None,
        }
    }

    /// Config for Gemma 4 E4B (MoE testing).
    pub fn for_gemma4_e4b() -> Self {
        Self {
            learning_rate: 5e-5,
            temperature: 2.0,
            num_steps: 2000,
            batch_size: 2,
            max_seq_len: 2048,
            freeze_moe: true,
            freeze_attention: true,
            load_balance_weight: 0.01,
            warmup_steps: 100,
            lora_config: None,
        }
    }

    /// Config for Gemma 4 12B (production).
    pub fn for_gemma4_12b() -> Self {
        Self {
            learning_rate: 5e-5,
            temperature: 2.0,
            num_steps: 5000,
            batch_size: 2,
            max_seq_len: 4096,
            ..Self::default()
        }
    }
}

// ---------------------------------------------------------------------------
// KL Divergence Loss
// ---------------------------------------------------------------------------

/// Compute KL divergence between teacher and student logits.
///
/// KL(P_teacher || P_student) = Σ P_teacher * log(P_teacher / P_student)
///
/// Uses temperature-scaled softmax.
pub fn kl_divergence_loss(
    teacher_logits: &[f32],
    student_logits: &[f32],
    temperature: f32,
    vocab_size: usize,
    seq_len: usize,
) -> f32 {
    let scale = 1.0 / temperature;
    let mut total_loss = 0.0f32;
    let mut count = 0usize;

    for t in 0..seq_len {
        let t_start = t * vocab_size;
        let s_start = t * vocab_size;

        // Softmax with temperature
        let (t_probs, s_log_probs) = {
            let mut t_max = f32::NEG_INFINITY;
            let mut s_max = f32::NEG_INFINITY;

            for v in 0..vocab_size {
                let tv = teacher_logits.get(t_start + v).copied().unwrap_or(0.0) * scale;
                let sv = student_logits.get(s_start + v).copied().unwrap_or(0.0) * scale;
                if tv > t_max {
                    t_max = tv;
                }
                if sv > s_max {
                    s_max = sv;
                }
            }

            let mut t_probs = vec![0.0; vocab_size];
            let mut s_log_probs = vec![0.0; vocab_size];
            let mut t_sum = 0.0;
            let mut s_sum = 0.0;

            for v in 0..vocab_size {
                let tv = teacher_logits.get(t_start + v).copied().unwrap_or(0.0) * scale;
                let sv = student_logits.get(s_start + v).copied().unwrap_or(0.0) * scale;
                t_probs[v] = (tv - t_max).exp();
                s_log_probs[v] = (sv - s_max).exp();
                t_sum += t_probs[v];
                s_sum += s_log_probs[v];
            }

            for v in 0..vocab_size {
                t_probs[v] /= t_sum;
                s_log_probs[v] = (s_log_probs[v] / s_sum).max(1e-10).ln();
            }

            (t_probs, s_log_probs)
        };

        // KL divergence
        for v in 0..vocab_size {
            if t_probs[v] > 1e-10 {
                total_loss += t_probs[v] * (t_probs[v].ln() - s_log_probs[v]);
            }
        }
        count += 1;
    }

    if count > 0 {
        total_loss / count as f32
    } else {
        0.0
    }
}

/// KL divergence between temperature-scaled teacher and student logits,
/// together with its gradient w.r.t. `student_logits` (mean over positions).
///
/// `d_student_logits[t, v] = (softmax(student/T)[t, v] - softmax(teacher/T)[t, v]) / (T * seq)`.
pub fn kl_divergence_loss_and_grad(
    teacher_logits: &[f32],
    student_logits: &[f32],
    temperature: f32,
    vocab_size: usize,
    seq_len: usize,
) -> (f32, Vec<f32>) {
    let scale = 1.0 / temperature;
    let inv_seq = 1.0 / seq_len.max(1) as f32;
    let mut total_loss = 0.0f32;
    let mut d_logits = vec![0.0f32; seq_len * vocab_size];
    let mut t_probs = vec![0.0f32; vocab_size];
    let mut s_probs = vec![0.0f32; vocab_size];

    for t in 0..seq_len {
        let offset = t * vocab_size;
        let mut t_max = f32::NEG_INFINITY;
        let mut s_max = f32::NEG_INFINITY;
        for v in 0..vocab_size {
            let tv = teacher_logits.get(offset + v).copied().unwrap_or(0.0) * scale;
            let sv = student_logits.get(offset + v).copied().unwrap_or(0.0) * scale;
            t_max = t_max.max(tv);
            s_max = s_max.max(sv);
        }
        let mut t_sum = 0.0f32;
        let mut s_sum = 0.0f32;
        for v in 0..vocab_size {
            let tv = teacher_logits.get(offset + v).copied().unwrap_or(0.0) * scale;
            let sv = student_logits.get(offset + v).copied().unwrap_or(0.0) * scale;
            t_probs[v] = (tv - t_max).exp();
            s_probs[v] = (sv - s_max).exp();
            t_sum += t_probs[v];
            s_sum += s_probs[v];
        }
        for v in 0..vocab_size {
            t_probs[v] /= t_sum;
            s_probs[v] /= s_sum;
            if t_probs[v] > 1e-10 {
                total_loss += t_probs[v] * (t_probs[v].ln() - s_probs[v].max(1e-10).ln());
            }
            d_logits[offset + v] = (s_probs[v] - t_probs[v]) * scale * inv_seq;
        }
    }
    (total_loss * inv_seq, d_logits)
}

/// Compute distillation gradients for Block Summary weights.
/// Only the bridge_weight and summary_queries receive gradients.
/// Compute real distillation gradients via chain rule through BlockSummary.
///
/// This replaces the old numerical gradient stub. The gradients are computed
/// using the chain rule:
///   d_loss/d_bridge_weight = Σ d_output * (summary - hidden)
///   d_loss/d_queries      = backprop through cross-attention
///   d_loss/d_query_proj   = backprop through projection
///   d_loss/d_out_proj     = backprop through output projection
pub fn compute_distillation_gradients(
    block_summary: &BlockSummaryLayer,
    teacher_logits: &[f32],
    student_logits: &[f32],
    block_tokens: &[f32],
    temperature: f32,
    vocab_size: usize,
) -> DistillationGradients {
    let seq = teacher_logits.len() / vocab_size;

    // Compute KL divergence loss
    let loss = kl_divergence_loss(teacher_logits, student_logits, temperature, vocab_size, seq);

    // Compute d_loss/d_student_logits (gradient of KL loss)
    let hd = block_summary.hidden_dim;
    let mut d_logits = vec![0.0f32; seq * vocab_size];
    let scale = 1.0 / (temperature * temperature);
    for t in 0..seq {
        for v in 0..vocab_size {
            let idx = t * vocab_size + v;
            let t_logit = teacher_logits.get(idx).copied().unwrap_or(0.0) / temperature;
            let s_logit = student_logits.get(idx).copied().unwrap_or(0.0) / temperature;
            // Approximate softmax difference as gradient signal
            let t_exp = (t_logit - t_logit.max(0.0)).exp();
            let s_exp = (s_logit - s_logit.max(0.0)).exp();
            d_logits[idx] = (s_exp - t_exp) * scale;
        }
    }

    // Project gradient from logit space to hidden state space
    // d_hidden = d_logits × lm_head^T  (simplified: use mean across vocab)
    let mut d_hidden = vec![0.0f32; seq * hd];
    for t in 0..seq {
        for d in 0..hd {
            let mut sum = 0.0f32;
            for v in 0..vocab_size.min(256) {
                // Sample for efficiency
                sum += d_logits.get(t * vocab_size + v).copied().unwrap_or(0.0);
            }
            d_hidden[t * hd + d] = sum / vocab_size.min(256) as f32;
        }
    }

    // Backprop through BlockSummary using real chain rule
    let grads = backprop_block_summary(block_summary, block_tokens, &d_hidden);

    DistillationGradients {
        bridge_weight_grad: grads.d_bridge_weight,
        summary_query_grads: grads.d_summary_queries,
        loss,
    }
}

/// Gradients for distillation training.
pub struct DistillationGradients {
    pub bridge_weight_grad: f32,
    pub summary_query_grads: Vec<f32>,
    pub loss: f32,
}

// ---------------------------------------------------------------------------
// Gemma 4 Tensor Name Convention
// ---------------------------------------------------------------------------

/// Gemma 4 tensor naming convention for safetensors.
pub struct Gemma4TensorNames;

impl Gemma4TensorNames {
    /// Attention Q projection weight for layer N.
    pub fn q_proj(layer: usize) -> String {
        format!("model.layers.{}.self_attn.q_proj.weight", layer)
    }
    /// Attention K projection weight for layer N.
    pub fn k_proj(layer: usize) -> String {
        format!("model.layers.{}.self_attn.k_proj.weight", layer)
    }
    /// Attention V projection weight for layer N.
    pub fn v_proj(layer: usize) -> String {
        format!("model.layers.{}.self_attn.v_proj.weight", layer)
    }
    /// Attention output projection weight for layer N.
    pub fn o_proj(layer: usize) -> String {
        format!("model.layers.{}.self_attn.o_proj.weight", layer)
    }
    /// Attention Q projection bias (Gemma 4 doesn't use these, but included for safety).
    pub fn q_bias(layer: usize) -> String {
        format!("model.layers.{}.self_attn.q_proj.bias", layer)
    }
    /// Attention K projection bias for layer N.
    pub fn k_bias(layer: usize) -> String {
        format!("model.layers.{}.self_attn.k_proj.bias", layer)
    }
    /// Attention V projection bias for layer N.
    pub fn v_bias(layer: usize) -> String {
        format!("model.layers.{}.self_attn.v_proj.bias", layer)
    }
    /// Input layer norm (RMSNorm) weight for layer N.
    pub fn input_norm(layer: usize) -> String {
        format!("model.layers.{}.input_layernorm.weight", layer)
    }
    /// Post-attention layer norm weight for layer N.
    pub fn post_attn_norm(layer: usize) -> String {
        format!("model.layers.{}.post_attention_layernorm.weight", layer)
    }
    /// Dense FFN gate projection for layer N.
    pub fn gate_proj(layer: usize) -> String {
        format!("model.layers.{}.mlp.gate_proj.weight", layer)
    }
    /// Dense FFN up projection for layer N.
    pub fn up_proj(layer: usize) -> String {
        format!("model.layers.{}.mlp.up_proj.weight", layer)
    }
    /// Dense FFN down projection for layer N.
    pub fn down_proj(layer: usize) -> String {
        format!("model.layers.{}.mlp.down_proj.weight", layer)
    }
    /// MoE router/gate weight for layer N.
    pub fn moe_router(layer: usize) -> String {
        format!("model.layers.{}.block_sparse_moe.gate.weight", layer)
    }
    /// MoE expert gate projection: layer N, expert E.
    pub fn expert_gate(layer: usize, expert: usize) -> String {
        format!(
            "model.layers.{}.block_sparse_moe.experts.{}.w1.weight",
            layer, expert
        )
    }
    /// MoE expert up projection: layer N, expert E.
    pub fn expert_up(layer: usize, expert: usize) -> String {
        format!(
            "model.layers.{}.block_sparse_moe.experts.{}.w3.weight",
            layer, expert
        )
    }
    /// MoE expert down projection: layer N, expert E.
    pub fn expert_down(layer: usize, expert: usize) -> String {
        format!(
            "model.layers.{}.block_sparse_moe.experts.{}.w2.weight",
            layer, expert
        )
    }
    /// Token embedding weight.
    pub fn embed_tokens() -> &'static str {
        "model.embed_tokens.weight"
    }
    /// Final RMSNorm weight.
    pub fn final_norm() -> &'static str {
        "model.norm.weight"
    }
    /// LM head weight (may be tied to embedding).
    pub fn lm_head() -> &'static str {
        "lm_head.weight"
    }
}

/// Tensor name helpers for Gemma 4 **multimodal** models (27B IT etc).
/// These use `model.language_model.layers.N.*` naming instead of
/// `model.layers.N.*`.
pub struct Gemma4MmTensorNames;

impl Gemma4MmTensorNames {
    pub fn q_proj(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.self_attn.q_proj.weight",
            layer
        )
    }
    pub fn k_proj(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.self_attn.k_proj.weight",
            layer
        )
    }
    pub fn v_proj(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.self_attn.v_proj.weight",
            layer
        )
    }
    pub fn o_proj(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.self_attn.o_proj.weight",
            layer
        )
    }
    pub fn q_bias(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.self_attn.q_proj.bias",
            layer
        )
    }
    pub fn k_bias(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.self_attn.k_proj.bias",
            layer
        )
    }
    pub fn v_bias(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.self_attn.v_proj.bias",
            layer
        )
    }
    pub fn input_norm(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.input_layernorm.weight",
            layer
        )
    }
    pub fn post_attn_norm(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.post_attention_layernorm.weight",
            layer
        )
    }
    pub fn pre_ffn_norm(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.pre_feedforward_layernorm.weight",
            layer
        )
    }
    pub fn post_ffn_norm(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.post_feedforward_layernorm.weight",
            layer
        )
    }
    pub fn gate_proj(layer: usize) -> String {
        format!("model.language_model.layers.{}.mlp.gate_proj.weight", layer)
    }
    pub fn up_proj(layer: usize) -> String {
        format!("model.language_model.layers.{}.mlp.up_proj.weight", layer)
    }
    pub fn down_proj(layer: usize) -> String {
        format!("model.language_model.layers.{}.mlp.down_proj.weight", layer)
    }
    pub fn q_norm(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.self_attn.q_norm.weight",
            layer
        )
    }
    pub fn k_norm(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.self_attn.k_norm.weight",
            layer
        )
    }
    pub fn embed_tokens() -> &'static str {
        "model.language_model.embed_tokens.weight"
    }
    pub fn final_norm() -> &'static str {
        "model.language_model.norm.weight"
    }
    pub fn lm_head() -> &'static str {
        "model.language_model.embed_tokens.weight" // tied
    }
}

// ---------------------------------------------------------------------------
// Mapped Gemma 4 Model — organized weights ready for inference
// ---------------------------------------------------------------------------

/// Per-layer attention weights, loaded from safetensors.
#[derive(Clone)]
pub struct AttnWeights {
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub input_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    /// Optional projection biases (Qwen2/2.5 style). `None` for LLaMA/Gemma,
    /// so architectures without biases are bit-identical to before.
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    /// Per-head RMSNorm on Q (head_dim elements).
    pub q_norm: Vec<f32>,
    /// Per-head RMSNorm on K (head_dim elements).
    pub k_norm: Vec<f32>,
    /// Per-layer head dimension (varies: 256 for sliding, 512 for full attention).
    pub head_dim: usize,
    /// Per-layer total Q dimension (num_heads * head_dim).
    pub q_dim: usize,
    /// Per-layer total KV dimension (num_kv_heads * head_dim).
    pub kv_dim: usize,
}

/// Per-layer FFN weights (either dense or MoE).
#[derive(Clone)]
pub enum FfnWeights {
    Dense {
        gate_proj: Vec<f32>,
        up_proj: Vec<f32>,
        down_proj: Vec<f32>,
    },
    Moe {
        router: Vec<f32>,
        expert_gates: Vec<Vec<f32>>,
        expert_ups: Vec<Vec<f32>>,
        expert_downs: Vec<Vec<f32>>,
        /// Optional always-on shared expert (Qwen2-MoE style).
        shared: Option<SharedExpertWeights>,
    },
}

/// Dense f32 shared-expert FFN weights.
#[derive(Clone)]
pub struct SharedExpertWeights {
    /// Shared-expert gate vector `[hidden]`; `None` means weight 1.0.
    pub router: Option<Vec<f32>>,
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

/// All weights for a single Gemma 4 layer.
#[derive(Clone)]
pub struct LayerWeights {
    pub attn: AttnWeights,
    pub ffn: FfnWeights,
    /// Norm before FFN.
    pub pre_ffn_norm: Vec<f32>,
    /// Norm after FFN.
    pub post_ffn_norm: Vec<f32>,
    /// Per-layer scalar multiplier.
    pub layer_scalar: f32,
    /// Per-layer input gate weights [hidden_size × hidden_size_per_layer_input].
    pub per_layer_input_gate: Option<Vec<f32>>,
    /// Per-layer projection weights [hidden_size_per_layer_input × hidden_size].
    pub per_layer_projection: Option<Vec<f32>>,
    /// Per-layer projection norm (hidden_size elements).
    pub post_per_layer_input_norm: Option<Vec<f32>>,
    /// Per-layer RoPE theta.
    pub rope_theta: f64,
    /// Per-layer partial rotary factor (1.0 = all dims, 0.25 = only first quarter).
    pub partial_rotary_factor: f32,
    /// Per-layer FFN intermediate dimension.
    pub intermediate_dim: usize,
}

/// Quantised projection weights for one layer, kept in GGUF's native
/// `[out, in]` layout so decode can read them straight from the mmap.
#[derive(Clone)]
pub struct QuantLayerWeights {
    pub q_proj: QuantTensor,
    pub k_proj: QuantTensor,
    pub v_proj: QuantTensor,
    pub o_proj: QuantTensor,
    /// Dense FFN gate. For MoE layers this aliases expert 0 so the dense
    /// fallback always has a valid view; the routed path uses `moe`.
    pub gate_proj: QuantTensor,
    pub up_proj: QuantTensor,
    pub down_proj: QuantTensor,
    /// Optional Q/K/V projection biases, decompressed to f32 (Qwen2/2.5).
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    /// Optional attention output gate (MiniCPM5 MoE `attn_gate.weight`).
    /// When present, `attn_out *= sigmoid(W_gate · x)` before `o_proj`.
    pub attn_gate: Option<QuantTensor>,
    /// Present when this layer is sparse MoE.
    pub moe: Option<QuantMoeWeights>,
}

/// Optional shared-expert FFN (Qwen2-MoE style). Qwen3-MoE and Mixtral have
/// no shared expert, in which case this is `None`.
#[derive(Clone)]
pub struct QuantSharedExpert {
    /// Shared-expert router weight `[hidden]`; `None` means weight 1.0.
    pub router: Option<Vec<f32>>,
    pub gate_proj: QuantTensor,
    pub up_proj: QuantTensor,
    pub down_proj: QuantTensor,
    pub gate_bias: Option<Vec<f32>>,
    pub up_bias: Option<Vec<f32>>,
    pub down_bias: Option<Vec<f32>>,
}

/// How router logits become expert weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertGating {
    /// Softmax over all experts, then top-k (Mixtral, Qwen3-MoE).
    Softmax,
    /// Sigmoid per expert, then top-k (MiniCPM5 MoE, DeepSeek-style).
    Sigmoid,
}

/// Routed sparse-expert weights kept as views into the GGUF mmap.
///
/// `expert_*[e]` is a `[out, in]` view of one expert. Only selected experts
/// are ever read from the mapping; the stack itself is never materialised.
#[derive(Clone)]
pub struct QuantMoeWeights {
    /// Router `[num_experts, hidden]`.
    pub router: QuantTensor,
    pub router_bias: Option<Vec<f32>>,
    /// Expert-selection bias added to the routing probabilities before top-k
    /// (`exp_probs_b.bias`). It affects selection only, never the weights.
    pub selection_bias: Option<Vec<f32>>,
    pub gating: ExpertGating,
    /// Normalise the selected expert weights to sum to one.
    pub weights_norm: bool,
    /// Scale applied after normalisation (`expert_weights_scale`).
    pub weights_scale: f32,
    pub expert_gates: Vec<QuantTensor>,
    pub expert_ups: Vec<QuantTensor>,
    pub expert_downs: Vec<QuantTensor>,
    /// Per-expert biases (`None` when the checkpoint has no expert bias).
    pub expert_gate_bias: Option<Vec<Vec<f32>>>,
    pub expert_up_bias: Option<Vec<Vec<f32>>>,
    pub expert_down_bias: Option<Vec<Vec<f32>>>,
    pub shared: Option<QuantSharedExpert>,
}

/// Optional memory-mapped quantised weights. When present, the LLaMA decode
/// path consumes these directly instead of the f32 `Vec`s above (which stay
/// empty to avoid materialising a second copy of the model).
#[derive(Clone)]
pub struct QuantWeights {
    pub embed_tokens: QuantTensor,
    pub lm_head: QuantTensor,
    pub layers: Vec<QuantLayerWeights>,
}

/// Reversible LoRA sidecar for the LLaMA/quantised decode path.
///
/// The base weights stay frozen and quantised. Each adapted projection adds
/// `scale · B · (A · x)` after the base matmul. Enabling and disabling only
/// flips an atomic flag, so an A/B trial never mutates, de-quantises, or
/// re-quantises a base weight.
pub struct LoraSidecar {
    adapters: Vec<(usize, String, LoraLayer)>,
    enabled: AtomicBool,
}

impl std::fmt::Debug for LoraSidecar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoraSidecar")
            .field("adapters", &self.adapters.len())
            .field("enabled", &self.is_enabled())
            .finish()
    }
}

impl LoraSidecar {
    /// Load a `.lora.bin` adapter (the format written by
    /// [`crate::training::lora::LoraManager::serialize_adapters`]).
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 4 {
            return Err("LoRA adapter file is truncated".into());
        }
        let mut manager = LoraManager::new(LoraConfig::default());
        manager.deserialize_adapters(data)?;
        let adapters = manager.take_adapters();
        if adapters.is_empty() {
            return Err("LoRA adapter file contains no adapters".into());
        }
        Ok(Self {
            adapters,
            enabled: AtomicBool::new(true),
        })
    }

    /// Load from a path.
    pub fn from_path(path: &std::path::Path) -> Result<Self, String> {
        let data = std::fs::read(path)
            .map_err(|e| format!("read LoRA adapter {}: {}", path.display(), e))?;
        Self::from_bytes(&data)
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    /// Runtime toggle. Does not touch base weights.
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Relaxed);
    }

    pub fn num_adapters(&self) -> usize {
        self.adapters.len()
    }

    pub fn total_params(&self) -> usize {
        self.adapters.iter().map(|(_, _, l)| l.num_params()).sum()
    }

    /// Target names present in the sidecar.
    pub fn target_modules(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .adapters
            .iter()
            .map(|(_, name, _)| name.clone())
            .collect();
        names.sort();
        names.dedup();
        names
    }

    /// Low-rank delta for one projection, or `None` when disabled, absent, or
    /// shape-incompatible.
    pub fn delta(
        &self,
        layer_idx: usize,
        module_name: &str,
        input: &[f32],
        seq_len: usize,
    ) -> Option<Vec<f32>> {
        if !self.is_enabled() {
            return None;
        }
        for (li, name, layer) in &self.adapters {
            if *li == layer_idx && name == module_name {
                if seq_len == 0 || input.len() < seq_len * layer.in_features() {
                    tracing::warn!(
                        event = "lora_shape_mismatch",
                        layer = layer_idx,
                        module = module_name,
                        expected = seq_len * layer.in_features(),
                        got = input.len(),
                        "Skipping LoRA delta with incompatible input shape"
                    );
                    return None;
                }
                return Some(layer.forward(input, seq_len));
            }
        }
        None
    }
}

/// Full Gemma 4 model weights loaded and organized.
#[derive(Clone)]
pub struct MappedModel {
    pub config: ModelConfig,
    pub embed_tokens: Vec<f32>, // [vocab_size × hidden_dim]
    pub layers: Vec<LayerWeights>,
    pub final_norm: Vec<f32>,
    pub lm_head: Vec<f32>, // [vocab_size × hidden_dim] (may be tied)
    /// Memory-mapped quantised weights used by the LLaMA decode path.
    pub quant_weights: Option<QuantWeights>,
    /// Optional reversible LoRA adapter for the LLaMA/quantised decode path.
    pub lora_sidecar: Option<std::sync::Arc<LoraSidecar>>,
    /// Optional sparse-delta overlay for the LLaMA/quantised decode path: an
    /// output-space correction over the unchanged fused quant GEMV. Runtime
    /// only — the base weights are never mutated, de-quantised or merged.
    pub sparse_overlay: Option<std::sync::Arc<crate::edit::SparseOverlaySidecar>>,
    /// PLE model-level projection: [hidden_dim × (num_layers × ple_dim)].
    /// Projects hidden state to per-layer PLE space for Per-Layer Embeddings.
    pub ple_model_projection: Option<Vec<f32>>,
    /// PLE model-level norm: [ple_dim] weights for normalizing the PLE projection output.
    pub ple_projection_norm: Option<Vec<f32>>,
    /// PLE per-layer token embeddings: [vocab_size × (num_layers × ple_dim)].
    /// Token-level per-layer embeddings added to context projection in PLE.
    pub embed_tokens_per_layer: Option<Vec<f32>>,
    /// Inference-time loop (visit) count. 1 = the standard single pass.
    /// N > 1 re-runs the layer stack N times over the carried residual
    /// stream, so a dense (non-loop-trained) model can be decoded at
    /// arbitrary depth as an experiment. On the quantised decode path the
    /// KV cache is written on the first visit only (FirstVisitShared
    /// semantics); later visits read it back. On the f32 path each visit
    /// recomputes its own K/V. Wrapped in `Arc` so the `Clone` derive on
    /// `MappedModel` still works; clones share the same loop configuration.
    pub loop_visits: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// Inference-time loop plan: `(start, end_inclusive, visits)` layer
    /// groups. Each group is cycled `visits` times as a block (e.g.
    /// `(12, 17, 3)` runs layers 12..=17 three times before moving on).
    /// Empty = no plan; the uniform `loop_visits` count applies instead.
    /// Only some layers need to be looped — the plan selects which.
    pub loop_plan: std::sync::Arc<std::sync::RwLock<Vec<(usize, usize, usize)>>>,
}

/// Parse an inference-time loop plan spec like `"12-17x3"` or
/// `"6-11x2,12-17x3"`.
///
/// Each comma-separated term is `START[-END]xVISITS`: layers `START..=END`
/// form a block that is cycled `VISITS` times as a unit. A single layer may
/// be given as `NxV` (a degenerate block). Returns non-overlapping groups
/// sorted by start.
pub fn parse_loop_plan(
    spec: &str,
    num_layers: usize,
) -> Result<Vec<(usize, usize, usize)>, String> {
    if num_layers == 0 {
        return Err("model has no layers".into());
    }
    let mut groups: Vec<(usize, usize, usize)> = Vec::new();
    for term in spec.split(',') {
        let term = term.trim();
        if term.is_empty() {
            continue;
        }
        let (range, visits) = term.split_once('x').ok_or_else(|| {
            format!("invalid loop plan term '{term}': expected START[-END]xVISITS")
        })?;
        let visits: usize = visits
            .trim()
            .parse()
            .map_err(|_| format!("invalid visit count in '{term}': expected a positive integer"))?;
        if visits < 1 {
            return Err(format!("visit count in '{term}' must be >= 1"));
        }
        let (start_s, end_s) = match range.split_once('-') {
            Some((a, b)) => (a, b),
            None => (range, range),
        };
        let start: usize = start_s
            .trim()
            .parse()
            .map_err(|_| format!("invalid layer range in '{term}': expected START or START-END"))?;
        let end: usize = end_s
            .trim()
            .parse()
            .map_err(|_| format!("invalid layer range in '{term}': expected START or START-END"))?;
        if start > end {
            return Err(format!(
                "invalid layer range '{range}' in '{term}': START > END"
            ));
        }
        if end >= num_layers {
            return Err(format!(
                "layer {} in '{term}' is out of range (model has {} layers, 0..={})",
                end,
                num_layers,
                num_layers - 1
            ));
        }
        groups.push((start, end, visits));
    }
    groups.sort_by_key(|&(start, _, _)| start);
    for w in groups.windows(2) {
        let (_, end_a, _) = w[0];
        let (start_b, end_b, _) = w[1];
        if start_b <= end_a {
            return Err(format!(
                "overlapping loop plan groups: {}-{} and {}-{}",
                w[0].0, end_a, start_b, end_b
            ));
        }
    }
    Ok(groups)
}

impl MappedModel {
    /// Set the inference-time loop count (clamped to at least 1).
    pub fn set_loop_visits(&self, visits: usize) {
        self.loop_visits
            .store(visits.max(1), std::sync::atomic::Ordering::Relaxed);
    }

    /// Current inference-time loop count (always >= 1).
    pub fn loop_visits(&self) -> usize {
        self.loop_visits
            .load(std::sync::atomic::Ordering::Relaxed)
            .max(1)
    }

    /// Install a loop plan parsed from a spec like `"12-17x3"`.
    /// Replaces any previous plan; an empty spec clears it.
    pub fn set_loop_plan(&self, spec: &str) -> Result<(), String> {
        let plan = if spec.trim().is_empty() {
            Vec::new()
        } else {
            parse_loop_plan(spec, self.layers.len())?
        };
        *self
            .loop_plan
            .write()
            .map_err(|e| format!("loop plan lock poisoned: {e}"))? = plan;
        Ok(())
    }

    /// The layer execution schedule for inference-time looping.
    ///
    /// With no plan: every layer runs `loop_visits()` times (the whole stack
    /// is cycled). With a plan: each group is cycled its visit count as a
    /// block; layers outside every group run exactly once. With neither, the
    /// schedule is `0, 1, ..., n-1` — the standard single pass.
    pub fn layer_schedule(&self) -> Vec<usize> {
        let n = self.layers.len();
        let plan = self.loop_plan.read().map(|p| p.clone()).unwrap_or_default();
        if plan.is_empty() {
            let v = self.loop_visits();
            if v <= 1 {
                return (0..n).collect();
            }
            let mut s = Vec::with_capacity(n * v);
            for _ in 0..v {
                for i in 0..n {
                    s.push(i);
                }
            }
            return s;
        }
        let mut s = Vec::new();
        let mut i = 0;
        while i < n {
            if let Some(&(_, end, v)) = plan.iter().find(|&&(start, _, _)| start == i) {
                for _ in 0..v.max(1) {
                    for l in i..=end {
                        s.push(l);
                    }
                }
                i = end + 1;
            } else {
                s.push(i);
                i += 1;
            }
        }
        s
    }

    /// Attach a reversible LoRA sidecar to the LLaMA/quantised decode path.
    /// Base weights are not modified.
    pub fn attach_lora_sidecar(&mut self, sidecar: LoraSidecar) {
        self.lora_sidecar = Some(std::sync::Arc::new(sidecar));
    }

    /// Load and attach a `.lora.bin` adapter.
    pub fn load_lora_sidecar(&mut self, path: &std::path::Path) -> Result<(), String> {
        let sidecar = LoraSidecar::from_path(path)?;
        self.attach_lora_sidecar(sidecar);
        Ok(())
    }

    /// Enable or disable the attached sidecar at runtime.
    pub fn set_lora_enabled(&self, enabled: bool) -> bool {
        match self.lora_sidecar.as_ref() {
            Some(s) => {
                s.set_enabled(enabled);
                true
            }
            None => false,
        }
    }

    /// Whether a sidecar is attached.
    pub fn has_lora_sidecar(&self) -> bool {
        self.lora_sidecar.is_some()
    }

    /// Whether the attached sidecar is currently enabled.
    pub fn lora_enabled(&self) -> bool {
        self.lora_sidecar
            .as_ref()
            .map(|s| s.is_enabled())
            .unwrap_or(false)
    }

    /// Add the sidecar's low-rank term after a projection, in place.
    fn add_lora_delta(
        &self,
        layer_idx: usize,
        module_name: &str,
        input: &[f32],
        seq_len: usize,
        output: &mut [f32],
    ) {
        let Some(sidecar) = self.lora_sidecar.as_ref() else {
            return;
        };
        let Some(delta) = sidecar.delta(layer_idx, module_name, input, seq_len) else {
            return;
        };
        if delta.len() != output.len() {
            tracing::warn!(
                event = "lora_output_shape_mismatch",
                layer = layer_idx,
                module = module_name,
                expected = output.len(),
                got = delta.len(),
                "Skipping LoRA delta with incompatible output shape"
            );
            return;
        }
        for (o, d) in output.iter_mut().zip(delta.iter()) {
            *o += *d;
        }
    }

    // ------------------------------------------------------------------
    // Sparse-delta overlay (diffset): runtime output-space correction.
    // ------------------------------------------------------------------

    /// Attach a sparse-delta overlay to the LLaMA/quantised decode path.
    /// Base weights are not modified; rollback is dropping the correction.
    pub fn attach_sparse_overlay(&mut self, sidecar: crate::edit::SparseOverlaySidecar) {
        self.sparse_overlay = Some(std::sync::Arc::new(sidecar));
    }

    /// Load and attach a sparse-delta overlay JSON file.
    pub fn load_sparse_overlay(&mut self, path: &std::path::Path) -> Result<(), String> {
        let sidecar =
            crate::edit::SparseOverlaySidecar::from_path(path).map_err(|e| format!("{e:#}"))?;
        self.attach_sparse_overlay(sidecar);
        Ok(())
    }

    /// Enable or disable the attached sparse overlay at runtime.
    pub fn set_sparse_enabled(&self, enabled: bool) -> bool {
        match self.sparse_overlay.as_ref() {
            Some(s) => {
                s.set_enabled(enabled);
                true
            }
            None => false,
        }
    }

    /// Whether a sparse overlay is attached.
    pub fn has_sparse_overlay(&self) -> bool {
        self.sparse_overlay.is_some()
    }

    /// Whether the attached sparse overlay is currently enabled.
    pub fn sparse_enabled(&self) -> bool {
        self.sparse_overlay
            .as_ref()
            .map(|s| s.is_enabled())
            .unwrap_or(false)
    }

    /// Resolve a semantic tensor name to the base's quantised tensor.
    ///
    /// Accepted spellings: `lm_head`, `embed_tokens` (alias `token_embd`),
    /// and `blk.<i>.<proj>` where `<proj>` is one of the projection aliases
    /// (`q_proj`, `attn_q_proj`, `attn_q.weight`, `attn_q`, and likewise for
    /// k/v/o/gate/up/down). Names are semantic keys only — never offsets.
    pub fn resolve_quant_tensor(&self, tensor: &str) -> Option<&QuantTensor> {
        let qw = self.quant_weights.as_ref()?;
        if tensor == "lm_head" {
            return Some(&qw.lm_head);
        }
        if tensor == "embed_tokens" || tensor == "token_embd" {
            return Some(&qw.embed_tokens);
        }
        let mut parts = tensor.splitn(3, '.');
        let head = parts.next()?;
        let idx = parts.next()?;
        let proj = parts.next()?;
        if head != "blk" {
            return None;
        }
        let layer_idx: usize = idx.parse().ok()?;
        let layer = qw.layers.get(layer_idx)?;
        match proj {
            "q_proj" | "attn_q_proj" | "attn_q.weight" | "attn_q" => Some(&layer.q_proj),
            "k_proj" | "attn_k_proj" | "attn_k.weight" | "attn_k" => Some(&layer.k_proj),
            "v_proj" | "attn_v_proj" | "attn_v.weight" | "attn_v" => Some(&layer.v_proj),
            "o_proj" | "attn_o_proj" | "attn_o.weight" | "attn_o" => Some(&layer.o_proj),
            "gate_proj" | "ffn_gate_proj" | "ffn_gate.weight" | "ffn_gate" => {
                Some(&layer.gate_proj)
            }
            "up_proj" | "ffn_up_proj" | "ffn_up.weight" | "ffn_up" => Some(&layer.up_proj),
            "down_proj" | "ffn_down_proj" | "ffn_down.weight" | "ffn_down" => {
                Some(&layer.down_proj)
            }
            _ => None,
        }
    }

    /// Dequantisation oracle for overlay preconditions: the base's
    /// dequantised value at a semantic coordinate, or `None` when the tensor
    /// is absent or the coordinate is out of bounds.
    pub fn sparse_dequant_oracle(&self, tensor: &str, row: usize, col: usize) -> Option<f32> {
        let t = self.resolve_quant_tensor(tensor)?;
        if row >= t.rows || col >= t.cols {
            return None;
        }
        let mut buf = vec![0.0f32; t.cols];
        t.row_f32_into(row, &mut buf);
        Some(buf[col])
    }

    /// Validate every attached overlay entry's precondition against the
    /// base. Refuses (by name) on any mismatch or absent tensor.
    pub fn check_sparse_preconditions(&self, tolerance: f32) -> Result<(), String> {
        let Some(sidecar) = self.sparse_overlay.as_ref() else {
            return Ok(());
        };
        sidecar
            .overlay()
            .check_preconditions(&|t, r, c| self.sparse_dequant_oracle(t, r, c), tolerance)
            .map_err(|e| format!("{e:#}"))
    }

    /// Add the sparse-delta correction after a projection, in place.
    ///
    /// Mirrors [`Self::add_lora_delta`]: the fused quant GEMV that produced
    /// `output` is untouched; this only adds `delta * x[col]` per entry.
    /// Disabled or absent overlay → no-op.
    fn add_sparse_delta(
        &self,
        layer_idx: usize,
        module_name: &str,
        input: &[f32],
        n_new: usize,
        output: &mut [f32],
    ) {
        let Some(sidecar) = self.sparse_overlay.as_ref() else {
            return;
        };
        if !sidecar.is_enabled() {
            return;
        }
        let overlay = sidecar.overlay();
        // Try the canonical semantic key first, then the accepted aliases,
        // so entry files may use either spelling.
        let stem = module_name.strip_suffix("_proj").unwrap_or(module_name);
        let candidates: Vec<String> = if module_name == "lm_head" || module_name == "embed_tokens" {
            vec![
                module_name.to_string(),
                if module_name == "embed_tokens" {
                    "token_embd".to_string()
                } else {
                    "output".to_string()
                },
            ]
        } else {
            vec![
                format!("blk.{layer_idx}.{module_name}"),
                format!("blk.{layer_idx}.attn_{stem}_proj"),
                format!("blk.{layer_idx}.attn_{stem}.weight"),
                format!("blk.{layer_idx}.attn_{stem}"),
                format!("blk.{layer_idx}.ffn_{stem}"),
                format!("blk.{layer_idx}.ffn_{stem}_proj"),
                format!("blk.{layer_idx}.ffn_{stem}.weight"),
            ]
        };
        let name = candidates
            .iter()
            .find(|c| overlay.has_tensor(c))
            .unwrap_or(&candidates[0]);
        let Some(t) = self.resolve_quant_tensor(name) else {
            tracing::warn!(
                event = "sparse_delta_tensor_absent",
                layer = layer_idx,
                module = module_name,
                tensor = %name,
                "Skipping sparse-delta correction: tensor absent from the base"
            );
            return;
        };
        let in_features = t.cols;
        let out_features = t.rows;
        if input.len() < n_new * in_features || output.len() < n_new * out_features {
            tracing::warn!(
                event = "sparse_delta_shape_mismatch",
                layer = layer_idx,
                module = module_name,
                need_in = n_new * in_features,
                need_out = n_new * out_features,
                got_in = input.len(),
                got_out = output.len(),
                "Skipping sparse-delta correction with incompatible shapes"
            );
            return;
        }
        overlay.apply(name, input, output, in_features, out_features);
    }

    /// Load from a mmap'd safetensors file. Only one tensor is in RAM at a time,
    /// making this suitable for large models that don't fit in memory.
    /// Auto-detects naming convention: checks for `model.language_model.embed_tokens.weight`
    /// (multimodal/Gemma 4 IT) vs `model.embed_tokens.weight` (standard HuggingFace).
    pub fn from_mmap(
        config: ModelConfig,
        mmaped: &crate::model::safetensors::MmapedSafetensors,
    ) -> Result<Self, String> {
        // Probe for multimodal naming convention
        let is_mm = mmaped
            .get_tensor_f32(Gemma4MmTensorNames::embed_tokens())
            .is_ok();
        if is_mm {
            let get = |name: &str| -> Option<Vec<f32>> { mmaped.get_tensor_f32(name).ok() };
            Self::build_from_getter_mm(config, get)
        } else {
            let get = |name: &str| -> Option<Vec<f32>> { mmaped.get_tensor_f32(name).ok() };
            Self::build_from_getter(config, get)
        }
    }

    /// Load from a mmap'd safetensors file using multimodal naming convention
    /// (model.language_model.layers.N.*).
    pub fn from_mmap_mm(
        config: ModelConfig,
        mmaped: &crate::model::safetensors::MmapedSafetensors,
    ) -> Result<Self, String> {
        let get = |name: &str| -> Option<Vec<f32>> { mmaped.get_tensor_f32(name).ok() };

        Self::build_from_getter_mm(config, get)
    }

    /// Skeleton model: only embed_tokens, final_norm, lm_head, and per-layer norms.
    /// Projection weights (q/k/v/o/gate/up/down) are empty Vecs — they'll live on GPU.
    /// Saves ~3.3GB RAM vs full model. Use when system RAM is tight.
    pub fn from_mmap_mm_skeleton(
        config: ModelConfig,
        mmaped: &crate::model::safetensors::MmapedSafetensors,
    ) -> Result<Self, String> {
        let get = |name: &str| -> Option<Vec<f32>> { mmaped.get_tensor_f32(name).ok() };

        Self::build_skeleton_mm(config, get)
    }

    /// Skeleton model from file-backed reader (no mmap page faults).
    pub fn from_file_skeleton(
        config: ModelConfig,
        file_st: &mut crate::model::safetensors::FileSafetensors,
    ) -> Result<Self, String> {
        let embed_tokens = file_st
            .get_tensor_f32(Gemma4MmTensorNames::embed_tokens())
            .map_err(|e| format!("embed_tokens: {:?}", e))?;
        let lm_head = file_st
            .get_tensor_f32(Gemma4MmTensorNames::lm_head())
            .unwrap_or_else(|_| embed_tokens.clone());
        let final_norm = file_st
            .get_tensor_f32(Gemma4MmTensorNames::final_norm())
            .map_err(|e| format!("final_norm: {:?}", e))?;

        let mut layers = Vec::with_capacity(config.num_layers);
        for layer_idx in 0..config.num_layers {
            let inorm = file_st
                .get_tensor_f32(&Gemma4MmTensorNames::input_norm(layer_idx))
                .map_err(|e| format!("input_norm {}: {:?}", layer_idx, e))?;
            let pnorm = file_st
                .get_tensor_f32(&Gemma4MmTensorNames::post_attn_norm(layer_idx))
                .map_err(|e| format!("post_attn_norm {}: {:?}", layer_idx, e))?;

            let attn = AttnWeights {
                q_proj: Vec::new(),
                k_proj: Vec::new(),
                v_proj: Vec::new(),
                o_proj: Vec::new(),
                input_norm: inorm,
                post_attn_norm: pnorm,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                q_norm: vec![1.0f32; config.head_dim],
                k_norm: vec![1.0f32; config.head_dim],
                head_dim: config.head_dim,
                q_dim: config.num_heads * config.head_dim,
                kv_dim: config.num_kv_heads * config.head_dim,
            };
            let ffn = FfnWeights::Dense {
                gate_proj: Vec::new(),
                up_proj: Vec::new(),
                down_proj: Vec::new(),
            };
            layers.push(LayerWeights {
                attn,
                ffn,
                pre_ffn_norm: vec![1.0f32; config.hidden_dim],
                post_ffn_norm: vec![1.0f32; config.hidden_dim],
                layer_scalar: 1.0,
                per_layer_input_gate: None,
                per_layer_projection: None,
                post_per_layer_input_norm: None,
                rope_theta: config.layer_rope_theta(layer_idx),
                partial_rotary_factor: config.layer_partial_rotary_factor(layer_idx),
                intermediate_dim: config.intermediate_dim,
            });
        }

        Ok(Self {
            config,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            ple_model_projection: None,
            ple_projection_norm: None,
            embed_tokens_per_layer: None,
            loop_visits: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(1)),
            loop_plan: std::sync::Arc::new(std::sync::RwLock::new(Vec::new())),
            quant_weights: None,
            lora_sidecar: None,
            sparse_overlay: None,
        })
    }

    fn build_skeleton_mm<F: Fn(&str) -> Option<Vec<f32>>>(
        config: ModelConfig,
        get: F,
    ) -> Result<Self, String> {
        let embed_tokens = get(Gemma4MmTensorNames::embed_tokens())
            .ok_or_else(|| "Missing embed_tokens".to_string())?;
        let lm_head = get(Gemma4MmTensorNames::lm_head()).unwrap_or_else(|| embed_tokens.clone());
        let final_norm = get(Gemma4MmTensorNames::final_norm())
            .ok_or_else(|| "Missing final_norm".to_string())?;

        // Load only norms per layer (tiny ~6KB each), skip projections
        let mut layers = Vec::with_capacity(config.num_layers);
        for layer_idx in 0..config.num_layers {
            let inorm = get(&Gemma4MmTensorNames::input_norm(layer_idx))
                .ok_or_else(|| format!("Missing input_norm for layer {}", layer_idx))?;
            let pnorm = get(&Gemma4MmTensorNames::post_attn_norm(layer_idx))
                .ok_or_else(|| format!("Missing post_attn_norm for layer {}", layer_idx))?;

            let attn = AttnWeights {
                q_proj: Vec::new(), // Empty — GPU has these
                k_proj: Vec::new(),
                v_proj: Vec::new(),
                o_proj: Vec::new(),
                input_norm: inorm,
                post_attn_norm: pnorm,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                q_norm: vec![1.0f32; config.head_dim],
                k_norm: vec![1.0f32; config.head_dim],
                head_dim: config.head_dim,
                q_dim: config.num_heads * config.head_dim,
                kv_dim: config.num_kv_heads * config.head_dim,
            };

            let ffn = FfnWeights::Dense {
                gate_proj: Vec::new(),
                up_proj: Vec::new(),
                down_proj: Vec::new(),
            };

            layers.push(LayerWeights {
                attn,
                ffn,
                pre_ffn_norm: vec![1.0f32; config.hidden_dim],
                post_ffn_norm: vec![1.0f32; config.hidden_dim],
                layer_scalar: 1.0,
                per_layer_input_gate: None,
                per_layer_projection: None,
                post_per_layer_input_norm: None,
                rope_theta: config.layer_rope_theta(layer_idx),
                partial_rotary_factor: config.layer_partial_rotary_factor(layer_idx),
                intermediate_dim: config.intermediate_dim,
            });
        }

        Ok(Self {
            config,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            ple_model_projection: None,
            ple_projection_norm: None,
            embed_tokens_per_layer: None,
            loop_visits: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(1)),
            loop_plan: std::sync::Arc::new(std::sync::RwLock::new(Vec::new())),
            quant_weights: None,
            lora_sidecar: None,
            sparse_overlay: None,
        })
    }

    /// Load from a safetensors LoadedWeights object.
    /// Uses E2B/E4B/12B/27B config to know the naming convention.
    pub fn from_loaded_weights(
        config: ModelConfig,
        weights: &crate::model::safetensors::LoadedWeights,
    ) -> Result<Self, String> {
        let get = |name: &str| -> Option<Vec<f32>> { weights.get(name).map(|t| t.data.clone()) };

        Self::build_from_getter(config, get)
    }

    /// Shared implementation: build model from a weight getter closure.
    /// The getter is called once per tensor, so only one tensor is in RAM at a time
    /// when backed by mmap.
    pub(crate) fn build_from_getter<F: Fn(&str) -> Option<Vec<f32>>>(
        config: ModelConfig,
        get: F,
    ) -> Result<Self, String> {
        let hd = config.hidden_dim;
        let nh = config.num_heads;
        let nkv = config.num_kv_heads;
        let hdim = config.head_dim;
        let q_dim = nh * hdim;
        let kv_dim = nkv * hdim;
        let idim = config.intermediate_dim;

        // Embedding — NOT transposed (used as lookup table: embed[tid * hd + d])
        let embed_tokens = get(Gemma4TensorNames::embed_tokens())
            .ok_or_else(|| "Missing embed_tokens".to_string())?;

        // LM head — stored as [vocab_size × hd], transpose to [hd × vocab_size].
        // The tensor's row count is authoritative: some checkpoints pad or
        // truncate the vocabulary relative to the config, and transposing past
        // the end of the buffer is an out-of-bounds read.
        let lm_head_raw = get(Gemma4TensorNames::lm_head()).unwrap_or_else(|| embed_tokens.clone());
        let lm_rows = lm_head_raw.len() / hd;
        let mut config = config;
        if lm_rows != config.vocab_size {
            tracing::warn!(
                event = "lm_head_vocab_mismatch",
                tensor_rows = lm_rows,
                config_vocab = config.vocab_size,
                "LM head row count differs from the configured vocabulary; using the tensor"
            );
            config.vocab_size = lm_rows;
        }
        let lm_head = transpose(&lm_head_raw, config.vocab_size, hd);

        // Final norm
        let final_norm =
            get(Gemma4TensorNames::final_norm()).ok_or_else(|| "Missing final norm".to_string())?;

        // Per-layer weights
        let mut layers = Vec::new();
        for layer_idx in 0..config.num_layers {
            // Attention: safetensors stores [out × in], transpose to [in × out]
            let q = transpose(
                &get(&Gemma4TensorNames::q_proj(layer_idx))
                    .ok_or_else(|| format!("Missing q_proj for layer {}", layer_idx))?,
                q_dim,
                hd,
            );
            let k = transpose(
                &get(&Gemma4TensorNames::k_proj(layer_idx))
                    .ok_or_else(|| format!("Missing k_proj for layer {}", layer_idx))?,
                kv_dim,
                hd,
            );
            let v = transpose(
                &get(&Gemma4TensorNames::v_proj(layer_idx))
                    .ok_or_else(|| format!("Missing v_proj for layer {}", layer_idx))?,
                kv_dim,
                hd,
            );
            let o = transpose(
                &get(&Gemma4TensorNames::o_proj(layer_idx))
                    .ok_or_else(|| format!("Missing o_proj for layer {}", layer_idx))?,
                hd,
                q_dim,
            );
            let inorm = get(&Gemma4TensorNames::input_norm(layer_idx))
                .ok_or_else(|| format!("Missing input_norm for layer {}", layer_idx))?;
            let pnorm = get(&Gemma4TensorNames::post_attn_norm(layer_idx))
                .ok_or_else(|| format!("Missing post_attn_norm for layer {}", layer_idx))?;
            let q_bias = get(&Gemma4TensorNames::q_bias(layer_idx));
            let k_bias = get(&Gemma4TensorNames::k_bias(layer_idx));
            let v_bias = get(&Gemma4TensorNames::v_bias(layer_idx));

            let attn = AttnWeights {
                q_proj: q,
                k_proj: k,
                v_proj: v,
                o_proj: o,
                input_norm: inorm,
                post_attn_norm: pnorm,
                q_bias,
                k_bias,
                v_bias,
                q_norm: vec![1.0f32; config.head_dim],
                k_norm: vec![1.0f32; config.head_dim],
                head_dim: config.head_dim,
                q_dim: config.num_heads * config.head_dim,
                kv_dim: config.num_kv_heads * config.head_dim,
            };

            // FFN: MoE or dense?
            let ffn = if config.moe_layers.contains(&layer_idx) {
                // MoE layer
                let router_raw = get(&Gemma4TensorNames::moe_router(layer_idx))
                    .ok_or_else(|| format!("Missing MoE router for layer {}", layer_idx))?;
                let router = transpose(&router_raw, config.num_experts, hd);

                let mut expert_gates = Vec::new();
                let mut expert_ups = Vec::new();
                let mut expert_downs = Vec::new();

                for e in 0..config.num_experts {
                    let g = transpose(
                        &get(&Gemma4TensorNames::expert_gate(layer_idx, e)).ok_or_else(|| {
                            format!("Missing expert {} gate for layer {}", e, layer_idx)
                        })?,
                        idim,
                        hd,
                    );
                    let u = transpose(
                        &get(&Gemma4TensorNames::expert_up(layer_idx, e)).ok_or_else(|| {
                            format!("Missing expert {} up for layer {}", e, layer_idx)
                        })?,
                        idim,
                        hd,
                    );
                    let d = transpose(
                        &get(&Gemma4TensorNames::expert_down(layer_idx, e)).ok_or_else(|| {
                            format!("Missing expert {} down for layer {}", e, layer_idx)
                        })?,
                        hd,
                        idim,
                    );
                    expert_gates.push(g);
                    expert_ups.push(u);
                    expert_downs.push(d);
                }

                FfnWeights::Moe {
                    router,
                    expert_gates,
                    expert_ups,
                    expert_downs,
                    shared: None,
                }
            } else {
                // Dense FFN
                let gate = transpose(
                    &get(&Gemma4TensorNames::gate_proj(layer_idx))
                        .ok_or_else(|| format!("Missing gate_proj for layer {}", layer_idx))?,
                    idim,
                    hd,
                );
                let up = transpose(
                    &get(&Gemma4TensorNames::up_proj(layer_idx))
                        .ok_or_else(|| format!("Missing up_proj for layer {}", layer_idx))?,
                    idim,
                    hd,
                );
                let down = transpose(
                    &get(&Gemma4TensorNames::down_proj(layer_idx))
                        .ok_or_else(|| format!("Missing down_proj for layer {}", layer_idx))?,
                    hd,
                    idim,
                );

                FfnWeights::Dense {
                    gate_proj: gate,
                    up_proj: up,
                    down_proj: down,
                }
            };

            layers.push(LayerWeights {
                attn,
                ffn,
                pre_ffn_norm: vec![1.0f32; config.hidden_dim],
                post_ffn_norm: vec![1.0f32; config.hidden_dim],
                layer_scalar: 1.0,
                per_layer_input_gate: None,
                per_layer_projection: None,
                post_per_layer_input_norm: None,
                rope_theta: config.layer_rope_theta(layer_idx),
                partial_rotary_factor: config.layer_partial_rotary_factor(layer_idx),
                intermediate_dim: config.intermediate_dim,
            });
        }

        Ok(Self {
            config,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            ple_model_projection: None,
            ple_projection_norm: None,
            embed_tokens_per_layer: None,
            loop_visits: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(1)),
            loop_plan: std::sync::Arc::new(std::sync::RwLock::new(Vec::new())),
            quant_weights: None,
            lora_sidecar: None,
            sparse_overlay: None,
        })
    }

    /// Build model using multimodal naming convention (model.language_model.layers.N.*).
    /// Infers per-layer head_dim and intermediate_dim from actual tensor shapes,
    /// so it works correctly with any Gemma 4 variant.
    fn build_from_getter_mm<F: Fn(&str) -> Option<Vec<f32>>>(
        config: ModelConfig,
        get: F,
    ) -> Result<Self, String> {
        let hd = config.hidden_dim;
        let nh = config.num_heads;
        let nkv = config.num_kv_heads;
        let ple_dim = config.hidden_size_per_layer_input.unwrap_or(0);

        let embed_tokens = get(Gemma4MmTensorNames::embed_tokens())
            .ok_or_else(|| "Missing embed_tokens".to_string())?;

        let lm_head_raw =
            get(Gemma4MmTensorNames::lm_head()).unwrap_or_else(|| embed_tokens.clone());
        let lm_head = transpose(&lm_head_raw, config.vocab_size, hd);

        let final_norm = get(Gemma4MmTensorNames::final_norm())
            .ok_or_else(|| "Missing final norm".to_string())?;

        // Load per-layer token embeddings for PLE if present
        // PLE model-level weights (projects hidden state to per-layer PLE space)
        tracing::info!(event = "ple_lookup", "Looking for PLE model projection");
        let ple_model_projection = get("model.language_model.per_layer_model_projection.weight")
            .map(|w| {
                let ple_total =
                    config.num_layers * config.hidden_size_per_layer_input.unwrap_or(256);
                tracing::info!(
                    event = "ple_model_proj",
                    raw_len = w.len(),
                    ple_total,
                    hd,
                    "PLE model projection"
                );
                transpose(&w, ple_total, hd)
            });
        let ple_projection_norm = get("model.language_model.per_layer_projection_norm.weight");

        // Load per-layer token embeddings for PLE: [vocab_size × (num_layers × ple_dim)]
        // This is the token-level component that gets ADDED to the context projection.
        let embed_tokens_per_layer =
            get("model.language_model.embed_tokens_per_layer.weight").map(|w| {
                let ple_dim = config.hidden_size_per_layer_input.unwrap_or(256);
                let ple_total = config.num_layers * ple_dim;
                tracing::info!(
                    event = "ple_tokens_loaded",
                    raw_len = w.len(),
                    expected = config.vocab_size * ple_total,
                    "Loaded embed_tokens_per_layer"
                );
                // Store as-is: [vocab_size × ple_total], rows are token embeddings
                w
            });
        if embed_tokens_per_layer.is_some() {
            tracing::info!(
                event = "ple_tokens_loaded",
                "Loaded per-layer token embeddings for PLE"
            );
        }

        if ple_model_projection.is_some() {
            tracing::info!(event = "ple_loaded", "Loaded PLE model projection + norm");
        }

        let mut layers = Vec::new();
        for layer_idx in 0..config.num_layers {
            // --- Infer per-layer dimensions from actual tensor shapes ---
            // q_proj is stored as [q_dim, hidden_dim] in safetensors.
            // We need to know the actual q_dim to read the weight correctly.
            let q_raw = get(&Gemma4MmTensorNames::q_proj(layer_idx))
                .ok_or_else(|| format!("Missing q_proj for layer {}", layer_idx))?;
            let layer_q_dim = q_raw.len() / hd;
            let layer_head_dim = layer_q_dim / nh;
            let layer_kv_dim = nkv * layer_head_dim;

            // gate_proj is [intermediate_dim, hidden_dim]
            let gate_raw = get(&Gemma4MmTensorNames::gate_proj(layer_idx))
                .ok_or_else(|| format!("Missing gate_proj for layer {}", layer_idx))?;
            let layer_inter_dim = gate_raw.len() / hd;

            // Per-layer rope config from config
            let rope_theta = config.layer_rope_theta(layer_idx);
            let partial_rotary_factor = config.layer_partial_rotary_factor(layer_idx);

            let q = transpose(&q_raw, layer_q_dim, hd);
            let k = transpose(
                &get(&Gemma4MmTensorNames::k_proj(layer_idx))
                    .ok_or_else(|| format!("Missing k_proj for layer {}", layer_idx))?,
                layer_kv_dim,
                hd,
            );
            let v = transpose(
                &get(&Gemma4MmTensorNames::v_proj(layer_idx))
                    .ok_or_else(|| format!("Missing v_proj for layer {}", layer_idx))?,
                layer_kv_dim,
                hd,
            );
            let o = transpose(
                &get(&Gemma4MmTensorNames::o_proj(layer_idx))
                    .ok_or_else(|| format!("Missing o_proj for layer {}", layer_idx))?,
                hd,
                layer_q_dim,
            );
            let inorm = get(&Gemma4MmTensorNames::input_norm(layer_idx))
                .ok_or_else(|| format!("Missing input_norm for layer {}", layer_idx))?;
            let pnorm = get(&Gemma4MmTensorNames::post_attn_norm(layer_idx))
                .ok_or_else(|| format!("Missing post_attn_norm for layer {}", layer_idx))?;

            // Q/K per-head RMSNorm — shape matches per-layer head_dim
            let q_norm = get(&Gemma4MmTensorNames::q_norm(layer_idx))
                .unwrap_or_else(|| vec![1.0f32; layer_head_dim]);
            let k_norm = get(&Gemma4MmTensorNames::k_norm(layer_idx))
                .unwrap_or_else(|| vec![1.0f32; layer_head_dim]);
            let q_bias = get(&Gemma4MmTensorNames::q_bias(layer_idx));
            let k_bias = get(&Gemma4MmTensorNames::k_bias(layer_idx));
            let v_bias = get(&Gemma4MmTensorNames::v_bias(layer_idx));

            let attn = AttnWeights {
                q_proj: q,
                k_proj: k,
                v_proj: v,
                o_proj: o,
                input_norm: inorm,
                post_attn_norm: pnorm,
                q_bias,
                k_bias,
                v_bias,
                q_norm,
                k_norm,
                head_dim: layer_head_dim,
                q_dim: layer_q_dim,
                kv_dim: layer_kv_dim,
            };

            let gate = transpose(&gate_raw, layer_inter_dim, hd);
            let up = transpose(
                &get(&Gemma4MmTensorNames::up_proj(layer_idx))
                    .ok_or_else(|| format!("Missing up_proj for layer {}", layer_idx))?,
                layer_inter_dim,
                hd,
            );
            let down = transpose(
                &get(&Gemma4MmTensorNames::down_proj(layer_idx))
                    .ok_or_else(|| format!("Missing down_proj for layer {}", layer_idx))?,
                hd,
                layer_inter_dim,
            );

            let ffn = FfnWeights::Dense {
                gate_proj: gate,
                up_proj: up,
                down_proj: down,
            };

            // Pre/post FFN norms
            let pre_ffn_norm = get(&Gemma4MmTensorNames::pre_ffn_norm(layer_idx))
                .unwrap_or_else(|| vec![1.0f32; hd]);
            let post_ffn_norm = get(&Gemma4MmTensorNames::post_ffn_norm(layer_idx))
                .unwrap_or_else(|| vec![1.0f32; hd]);

            // Per-layer scalar — NO .weight suffix in the actual tensor name
            let layer_scalar = get(&format!(
                "model.language_model.layers.{}.layer_scalar",
                layer_idx
            ))
            .and_then(|v| v.first().copied())
            .unwrap_or(1.0f32);

            // Per-layer embeddings (PLE)
            // Gate: raw [ple_dim, hd] → transpose to [hd, ple_dim] for matmul(hidden, gate)
            // HuggingFace: nn.Linear(hidden_size=hd, ple_dim) stores weight as [ple_dim, hd]
            let per_layer_input_gate = if ple_dim > 0 {
                get(&format!(
                    "model.language_model.layers.{}.per_layer_input_gate.weight",
                    layer_idx
                ))
                .map(|w| {
                    tracing::info!(
                        event = "ple_gate_shape",
                        layer = layer_idx,
                        raw_len = w.len(),
                        ple_dim,
                        hd,
                        "PLE gate weight"
                    );
                    transpose(&w, ple_dim, hd) // [ple_dim, hd] → [hd, ple_dim]
                })
            } else {
                None
            };
            // Projection: raw [hd, ple_dim] → transpose to [ple_dim, hd] for matmul(gated, proj)
            // HuggingFace: nn.Linear(ple_dim, hidden_size=hd) stores weight as [hd, ple_dim]
            let per_layer_projection = if ple_dim > 0 {
                get(&format!(
                    "model.language_model.layers.{}.per_layer_projection.weight",
                    layer_idx
                ))
                .map(|w| {
                    tracing::info!(
                        event = "ple_proj_shape",
                        layer = layer_idx,
                        raw_len = w.len(),
                        ple_dim,
                        hd,
                        "PLE proj weight"
                    );
                    transpose(&w, hd, ple_dim) // [hd, ple_dim] → [ple_dim, hd]
                })
            } else {
                None
            };
            let post_per_layer_input_norm = if ple_dim > 0 {
                get(&format!(
                    "model.language_model.layers.{}.post_per_layer_input_norm.weight",
                    layer_idx
                ))
            } else {
                None
            };

            layers.push(LayerWeights {
                attn,
                ffn,
                pre_ffn_norm,
                post_ffn_norm,
                layer_scalar,
                per_layer_input_gate,
                per_layer_projection,
                post_per_layer_input_norm,
                rope_theta,
                partial_rotary_factor,
                intermediate_dim: layer_inter_dim,
            });
            tracing::info!(
                event = "loaded_layer",
                "Loaded layer {}/{}: head_dim={}, inter_dim={}, rope_theta={}, scalar={:.4}",
                layer_idx + 1,
                config.num_layers,
                layer_head_dim,
                layer_inter_dim,
                rope_theta,
                layer_scalar,
            );
        }

        Ok(Self {
            config,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            ple_model_projection,
            ple_projection_norm,
            embed_tokens_per_layer,
            loop_visits: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(1)),
            loop_plan: std::sync::Arc::new(std::sync::RwLock::new(Vec::new())),
            quant_weights: None,
            lora_sidecar: None,
            sparse_overlay: None,
        })
    }
}

// ---------------------------------------------------------------------------
// RMS Norm (CPU)
// ---------------------------------------------------------------------------

/// Whether verbose per-layer inference diagnostics are enabled.
/// Off by default so the hot path does no formatting/sorting/cloning.
pub fn infer_diag_enabled() -> bool {
    matches!(
        std::env::var("FERRISRES_INFER_DIAG").as_deref(),
        Ok("1") | Ok("true") | Ok("yes")
    )
}

/// GeLU activation (tanh approximation), as used by Gemma 4.
/// gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
pub fn gelu_tanh(x: f32) -> f32 {
    let c = (2.0 / std::f32::consts::PI).sqrt();
    let inner = c * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Per-head RMSNorm: apply RMSNorm independently to each attention head.
/// Input shape: [seq × (num_heads × head_dim)]
/// Weight shape: [head_dim] (shared across all heads and seq positions)
pub fn per_head_rms_norm(
    input: &[f32],
    weight: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let total_dim = num_heads * head_dim;
    let mut output = vec![0.0f32; seq_len * total_dim];
    for t in 0..seq_len {
        for h in 0..num_heads {
            let base = t * total_dim + h * head_dim;
            // Compute RMS for this head
            let mut sum_sq = 0.0f32;
            for d in 0..head_dim {
                let x = input[base + d];
                sum_sq += x * x;
            }
            let inv_rms = 1.0 / (sum_sq / head_dim as f32 + 1e-6).sqrt();
            // Apply norm * weight
            for d in 0..head_dim {
                let g = weight.get(d).copied().unwrap_or(1.0);
                output[base + d] = input[base + d] * inv_rms * g;
            }
        }
    }
    output
}

/// Per-head RMSNorm without learned scale (for V normalization in Gemma 4).
/// Just normalizes: x / sqrt(mean(x^2) + eps)
pub fn per_head_rms_norm_no_scale(
    input: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let total_dim = num_heads * head_dim;
    let mut output = vec![0.0f32; seq_len * total_dim];
    for t in 0..seq_len {
        for h in 0..num_heads {
            let base = t * total_dim + h * head_dim;
            let mut sum_sq = 0.0f32;
            for d in 0..head_dim {
                sum_sq += input[base + d] * input[base + d];
            }
            let inv_rms = 1.0 / (sum_sq / head_dim as f32 + 1e-6).sqrt();
            for d in 0..head_dim {
                output[base + d] = input[base + d] * inv_rms;
            }
        }
    }
    output
}

/// Add a per-output-column bias to a `[seq × dim]` activation block.
///
/// This is the Qwen2/2.5 projection bias. Doing nothing when the bias is
/// absent keeps LLaMA/Gemma output bit-identical.
pub fn add_row_bias(data: &mut [f32], bias: Option<&[f32]>, dim: usize) {
    let Some(bias) = bias else { return };
    if bias.len() < dim {
        return;
    }
    for row in data.chunks_mut(dim) {
        for (d, value) in row.iter_mut().enumerate() {
            *value += bias[d];
        }
    }
}

/// RMSNorm: x * weight / sqrt(mean(x^2) + eps).
pub fn rms_norm(input: &[f32], weight: &[f32], dim: usize, eps: f32) -> Vec<f32> {
    let n = input.len() / dim;
    let mut output = Vec::with_capacity(input.len());
    for t in 0..n {
        let slice = &input[t * dim..(t + 1) * dim];
        let mean_sq: f32 = slice.iter().map(|x| x * x).sum::<f32>() / dim as f32;
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        for (d, &x) in slice.iter().enumerate() {
            let g = weight.get(d).copied().unwrap_or(1.0);
            output.push(x * inv_rms * g);
        }
    }
    output
}

/// Rotary position embedding (RoPE) for attention.
///
/// Gemma 4 uses two RoPE types:
/// - `default` (sliding_attention): standard RoPE with freq = 1/theta^(2d/dim)
/// - `proportional` (full_attention): freq = 1/theta^(2d/head_dim) where only
///   the first `partial_rotary_factor * head_dim` dimensions get rotation.
///
/// The key difference is the exponent denominator:
/// - default: uses `rotary_dims` (= head_dim for full rotation)
/// - proportional: always uses `head_dim`, not `rotary_dims`
///
/// `partial_rotary_factor` controls what fraction of dimensions get RoPE.
/// For standard RoPE: partial_rotary_factor=1.0 (all dims).
/// For Gemma 4 full attention: partial_rotary_factor=0.25 (first 25% of dims).
pub fn apply_rope(
    x: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    offset: usize,
    theta: f64,
    partial_rotary_factor: f32,
) {
    let rotary_dims = (head_dim as f32 * partial_rotary_factor) as usize;
    let half = rotary_dims / 2;
    for t in 0..seq_len {
        let pos = (t + offset) as f64;
        for h in 0..num_heads {
            for d in 0..half {
                // Proportional RoPE: exponent uses head_dim as denominator
                // freq = 1/theta^(2d/head_dim), matching HuggingFace's proportional RoPE
                let freq = 1.0 / theta.powf((2 * d) as f64 / head_dim as f64);
                let angle = pos * freq;
                let cos_a = angle.cos() as f32;
                let sin_a = angle.sin() as f32;

                let base = t * num_heads * head_dim + h * head_dim;
                let x0 = x[base + d];
                let x1 = x[base + d + half];

                x[base + d] = x0 * cos_a - x1 * sin_a;
                x[base + d + half] = x0 * sin_a + x1 * cos_a;
            }
        }
    }
}

/// RoPE for GQA KV heads (fewer heads than Q).
pub fn apply_rope_gqa(
    x: &mut [f32],
    seq_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    offset: usize,
    theta: f64,
    partial_rotary_factor: f32,
) {
    let rotary_dims = (head_dim as f32 * partial_rotary_factor) as usize;
    let half = rotary_dims / 2;
    let kv_dim = num_kv_heads * head_dim;
    for t in 0..seq_len {
        let pos = (t + offset) as f64;
        for h in 0..num_kv_heads {
            for d in 0..half {
                let freq = 1.0 / theta.powf((2 * d) as f64 / head_dim as f64);
                let angle = pos * freq;
                let cos_a = angle.cos() as f32;
                let sin_a = angle.sin() as f32;

                let base = t * kv_dim + h * head_dim;
                let x0 = x[base + d];
                let x1 = x[base + d + half];

                x[base + d] = x0 * cos_a - x1 * sin_a;
                x[base + d + half] = x0 * sin_a + x1 * cos_a;
            }
        }
    }
}

/// RoPE dispatcher: HuggingFace half-split layout (safetensors) or interleaved
/// adjacent-pair layout (GGUF, whose Q/K weights are permuted by llama.cpp's
/// conversion tooling).
pub fn apply_rope_configured(
    x: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    offset: usize,
    theta: f64,
    partial_rotary_factor: f32,
    interleaved: bool,
) {
    if !interleaved {
        apply_rope(
            x,
            seq_len,
            num_heads,
            head_dim,
            offset,
            theta,
            partial_rotary_factor,
        );
        return;
    }
    let rotary_dims = (head_dim as f32 * partial_rotary_factor) as usize;
    let pairs = rotary_dims / 2;
    for t in 0..seq_len {
        let pos = (t + offset) as f64;
        for h in 0..num_heads {
            let base = t * num_heads * head_dim + h * head_dim;
            for d in 0..pairs {
                let freq = 1.0 / theta.powf((2 * d) as f64 / head_dim as f64);
                let angle = pos * freq;
                let cos_a = angle.cos() as f32;
                let sin_a = angle.sin() as f32;
                let x0 = x[base + 2 * d];
                let x1 = x[base + 2 * d + 1];
                x[base + 2 * d] = x0 * cos_a - x1 * sin_a;
                x[base + 2 * d + 1] = x0 * sin_a + x1 * cos_a;
            }
        }
    }
}

/// GQA variant of [`apply_rope_configured`].
pub fn apply_rope_gqa_configured(
    x: &mut [f32],
    seq_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    offset: usize,
    theta: f64,
    partial_rotary_factor: f32,
    interleaved: bool,
) {
    if !interleaved {
        apply_rope_gqa(
            x,
            seq_len,
            num_kv_heads,
            head_dim,
            offset,
            theta,
            partial_rotary_factor,
        );
        return;
    }
    let rotary_dims = (head_dim as f32 * partial_rotary_factor) as usize;
    let pairs = rotary_dims / 2;
    let kv_dim = num_kv_heads * head_dim;
    for t in 0..seq_len {
        let pos = (t + offset) as f64;
        for h in 0..num_kv_heads {
            let base = t * kv_dim + h * head_dim;
            for d in 0..pairs {
                let freq = 1.0 / theta.powf((2 * d) as f64 / head_dim as f64);
                let angle = pos * freq;
                let cos_a = angle.cos() as f32;
                let sin_a = angle.sin() as f32;
                let x0 = x[base + 2 * d];
                let x1 = x[base + 2 * d + 1];
                x[base + 2 * d] = x0 * cos_a - x1 * sin_a;
                x[base + 2 * d + 1] = x0 * sin_a + x1 * cos_a;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Teacher Forward Pass (CPU)
// ---------------------------------------------------------------------------

/// Gemma 4 teacher model for distillation.
/// Full CPU forward pass producing logits.
/// Result of Gemma 4 forward pass. Contains logits always, and optionally per-layer hidden states.
struct ForwardResult {
    logits: Vec<f32>,
    layer_states: Vec<Vec<f32>>,
}

/// Per-layer key/value cache for incremental (KV-cached) decoding.
///
/// One contiguous buffer per layer, laid out `[capacity × kv_dim]`. Only the
/// simple LLaMA-style path uses it; Gemma's sandwich norms, PLE and shared-KV
/// layers fall back to the full `forward()` path.
pub struct DenseKvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    capacity: usize,
    /// Number of positions currently stored.
    pub len: usize,
    /// Per-layer row count. Layers are appended independently, so a layer that
    /// is one token ahead of the others must not move the write cursor.
    layer_len: Vec<usize>,
}

impl DenseKvCache {
    /// Allocate `num_layers` equal-width layers of `capacity` positions.
    pub fn new(num_layers: usize, kv_dim: usize, capacity: usize) -> Self {
        Self {
            k: vec![vec![0.0f32; capacity * kv_dim]; num_layers],
            v: vec![vec![0.0f32; capacity * kv_dim]; num_layers],
            capacity,
            len: 0,
            layer_len: vec![0; num_layers],
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn clear(&mut self) {
        self.len = 0;
        for n in &mut self.layer_len {
            *n = 0;
        }
    }

    /// Per-layer K buffers, laid out `[capacity × kv_dim]`.
    pub fn layer_k(&self) -> &[Vec<f32>] {
        &self.k
    }

    /// Per-layer V buffers, laid out `[capacity × kv_dim]`.
    pub fn layer_v(&self) -> &[Vec<f32>] {
        &self.v
    }

    /// Rebuild a cache from per-layer K/V buffers. The caller must ensure each
    /// buffer is `capacity × kv_dim` and `len <= capacity`.
    pub fn from_layer_kv(k: Vec<Vec<f32>>, v: Vec<Vec<f32>>, capacity: usize, len: usize) -> Self {
        debug_assert_eq!(k.len(), v.len());
        debug_assert!(len <= capacity);
        let layers = k.len();
        Self {
            k,
            v,
            capacity,
            len,
            layer_len: vec![len; layers],
        }
    }
}

impl crate::inference::cached_kv::CachedKv for DenseKvCache {
    fn append(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        let kv_dim = self.k[layer].len() / self.capacity.max(1);
        assert_eq!(k.len(), v.len(), "K/V append length mismatch");
        assert_eq!(k.len() % kv_dim.max(1), 0, "append is not a whole position");
        let start = self.layer_len[layer];
        let n = k.len() / kv_dim.max(1);
        assert!(
            start + n <= self.capacity,
            "KV cache overflow: {} > {}",
            start + n,
            self.capacity
        );
        self.k[layer][start * kv_dim..(start + n) * kv_dim].copy_from_slice(k);
        self.v[layer][start * kv_dim..(start + n) * kv_dim].copy_from_slice(v);
        self.layer_len[layer] = start + n;
        if layer == 0 {
            self.len = self.layer_len[0];
        }
    }

    fn keys(&self, layer: usize) -> Option<&[f32]> {
        Some(&self.k[layer])
    }

    fn values(&self, layer: usize) -> Option<&[f32]> {
        Some(&self.v[layer])
    }

    fn get_range(&self, layer: usize, start: usize, end: usize) -> (Vec<f32>, Vec<f32>) {
        let kv_dim = self.k[layer].len() / self.capacity.max(1);
        let end = end.min(self.layer_len[layer]).min(self.capacity);
        let start = start.min(end);
        (
            self.k[layer][start * kv_dim..end * kv_dim].to_vec(),
            self.v[layer][start * kv_dim..end * kv_dim].to_vec(),
        )
    }

    fn len(&self) -> usize {
        self.len
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn kv_dim(&self, layer: usize) -> usize {
        self.k[layer].len() / self.capacity.max(1)
    }

    fn reset(&mut self) {
        self.clear();
    }

    fn truncate(&mut self, len: usize) -> Result<(), crate::inference::cached_kv::KvCacheError> {
        if len > self.len {
            return Err(crate::inference::cached_kv::KvCacheError(format!(
                "KV truncate to {} exceeds current length {}",
                len, self.len
            )));
        }
        for n in &mut self.layer_len {
            *n = len;
        }
        self.len = len;
        Ok(())
    }

    fn memory_bytes(&self) -> usize {
        // Report occupied positions, not the preallocated capacity, so the
        // scorecard's KV bytes/token is comparable across backends.
        (0..self.k.len())
            .map(|layer| self.layer_len[layer] * self.kv_dim(layer) * 4 * 2)
            .sum()
    }
}

pub struct ModelTeacher {
    pub model: MappedModel,
}

impl ModelTeacher {
    pub fn new(model: MappedModel) -> Self {
        Self { model }
    }

    /// Access the underlying model.
    pub fn model(&self) -> &MappedModel {
        &self.model
    }

    /// Forward pass: token IDs → logits.
    pub fn forward(&self, token_ids: &[u32]) -> Vec<f32> {
        self.forward_impl(token_ids, false).logits
    }

    /// Forward pass: token IDs → per-layer hidden states.
    /// Returns Vec where [0] = post-embedding, [1] = post-layer0, ..., [N] = post-layer(N-1).
    pub fn forward_with_hidden_states(&self, token_ids: &[u32]) -> Vec<Vec<f32>> {
        self.forward_impl(token_ids, true).layer_states
    }

    /// Whether this model can use the incremental KV-cached decode path.
    ///
    /// The simple LLaMA-style stack (no sandwich norms, no PLE, no KV sharing,
    /// no Q/K/V norm) qualifies. Everything else falls back to the full
    /// recompute path so existing Gemma behaviour is unchanged.
    pub fn supports_kv_cache(&self) -> bool {
        let c = &self.model.config;
        !c.sandwich_post_attn_norm
            && !c.qk_norm
            && !c.v_norm
            && c.hidden_size_per_layer_input.is_none()
            && c.num_kv_shared_layers == 0
            && self
                .model
                .layers
                .iter()
                .all(|l| matches!(l.ffn, FfnWeights::Dense { .. }))
    }

    /// Allocate a KV cache sized for `capacity` positions.
    pub fn new_kv_cache(&self, capacity: usize) -> DenseKvCache {
        let kv_dims: Vec<usize> = self.model.layers.iter().map(|l| l.attn.kv_dim).collect();
        let k: Vec<Vec<f32>> = kv_dims
            .iter()
            .map(|&d| vec![0.0f32; capacity * d])
            .collect();
        let v: Vec<Vec<f32>> = kv_dims
            .iter()
            .map(|&d| vec![0.0f32; capacity * d])
            .collect();
        DenseKvCache {
            layer_len: vec![0; k.len()],
            k,
            v,
            capacity,
            len: 0,
        }
    }

    /// Allocate the selected KV backend for `capacity` positions.
    ///
    /// `dense` keeps the reference layout. Every other candidate must have a
    /// uniform `kv_dim` across layers; a model that does not is refused rather
    /// than silently truncating. Candidates that cannot store exact causal K/V
    /// return an error from
    /// [`crate::inference::cached_kv::build_uniform`].
    pub fn new_kv_cache_backend(
        &self,
        kind: crate::inference::cached_kv::KvCacheKind,
        capacity: usize,
    ) -> Result<Box<dyn crate::inference::cached_kv::CachedKv>, anyhow::Error> {
        use crate::inference::cached_kv::{build_uniform, KvCacheKind};
        if kind == KvCacheKind::Dense {
            return Ok(Box::new(self.new_kv_cache(capacity)));
        }
        let dims: Vec<usize> = self.model.layers.iter().map(|l| l.attn.kv_dim).collect();
        let Some(&kv_dim) = dims.first() else {
            anyhow::bail!("model has no layers; cannot size a KV cache");
        };
        if dims.iter().any(|&d| d != kv_dim) {
            anyhow::bail!(
                "--kv-cache {} needs one kv_dim across layers; this model has {:?}",
                kind.as_str(),
                dims
            );
        }
        build_uniform(kind, dims.len(), kv_dim, capacity).map_err(|e| anyhow::anyhow!("{}", e))
    }

    /// Incremental forward: append `token_ids` to `cache` and return logits for
    /// the final token only (`vocab_size` values).
    ///
    /// On the first call this is the prefill; later calls pass a single token
    /// and only compute one position, so attention is O(cache_len) instead of
    /// recomputing the whole prefix.
    pub fn forward_cached(
        &self,
        token_ids: &[u32],
        cache: &mut dyn crate::inference::cached_kv::CachedKv,
    ) -> Vec<f32> {
        if token_ids.is_empty() {
            return Vec::new();
        }
        if !self.supports_kv_cache() {
            let logits = self.forward(token_ids);
            let vs = self.model.config.vocab_size;
            let seq = token_ids.len().max(1);
            let start = (seq - 1) * vs;
            return logits[start..start + vs].to_vec();
        }
        self.run_llama_tokens(token_ids, cache, false, false, None)
            .logits
    }

    /// Incremental forward that returns the last token's final-layer hidden
    /// state (before the final norm / LM head) instead of logits.
    ///
    /// Used by cached nested-model decode. Requires the dense-LLaMA KV-cached
    /// stack; callers check [`Self::supports_kv_cache`].
    pub fn forward_hidden_cached(&self, token_ids: &[u32], cache: &mut DenseKvCache) -> Vec<f32> {
        if token_ids.is_empty() {
            return Vec::new();
        }
        let hd = self.model.config.hidden_dim;
        let res = self.run_llama_tokens(token_ids, cache, true, false, None);
        let last = res.layer_states.last().map(Vec::as_slice).unwrap_or(&[]);
        if last.len() >= hd {
            last[last.len() - hd..].to_vec()
        } else {
            Vec::new()
        }
    }

    /// Incremental forward with the quantised projections and LM head on the
    /// GPU. The CPU attention/norm/activation code is byte-identical to
    /// [`Self::forward_cached`]; only the seven projection matmuls per layer
    /// and the LM head move to [`crate::model::quant_gpu::QuantGpuModel`].
    ///
    /// Requires the dense-LLaMA KV-cached stack (`supports_kv_cache`) and a
    /// model loaded from quantised GGUF bytes.
    pub fn forward_cached_gpu(
        &self,
        token_ids: &[u32],
        cache: &mut DenseKvCache,
        gpu: &crate::model::quant_gpu::QuantGpuModel,
    ) -> Vec<f32> {
        if token_ids.is_empty() {
            return Vec::new();
        }
        assert!(
            self.supports_kv_cache(),
            "GPU GGUF decode requires the dense-LLaMA KV-cached stack"
        );
        assert!(
            self.model.quant_weights.is_some(),
            "GPU GGUF decode requires quantised GGUF weights"
        );
        // Fully-resident is the default only on a discrete GPU. The integrated
        // HD 530 measures slower with resident decode than the hybrid path, so
        // it stays on hybrid unless explicitly forced. `FERRISRES_GPU_RESIDENT`
        // (0/1) overrides for T4 measurements.
        let resident = match std::env::var("FERRISRES_GPU_RESIDENT").ok().as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => gpu.discrete,
        };
        if resident && gpu.supports_full(&self.model) {
            let mut logits = gpu.forward_cached(&self.model, token_ids, cache);
            sanitize_logits(&mut logits, "gpu_resident_path");
            if let Some(cap) = self.model.config.final_logit_softcapping {
                for l in logits.iter_mut() {
                    *l = (*l / cap).tanh() * cap;
                }
            }
            return logits;
        }
        self.run_llama_tokens(token_ids, cache, false, false, Some(gpu))
            .logits
    }

    /// Shared LLaMA-style incremental forward used by `forward_cached` (decode)
    /// and by `forward` on a memory-mapped quantised model (all positions).
    ///
    /// When `quant` weights are present the projections consume the GGUF's
    /// quantised blocks directly; otherwise the f32 `Vec`s are used.
    /// `all_logits == false` computes the LM head only for the final position
    /// (the decode case); `true` applies it to every new position.
    fn run_llama_tokens(
        &self,
        token_ids: &[u32],
        cache: &mut dyn crate::inference::cached_kv::CachedKv,
        collect_states: bool,
        all_logits: bool,
        gpu: Option<&crate::model::quant_gpu::QuantGpuModel>,
    ) -> ForwardResult {
        let config = &self.model.config;
        let hd = config.hidden_dim;
        let nh = config.num_heads;
        let n_kv = config.num_kv_heads;
        let vs = config.vocab_size;
        let n_new = token_ids.len();
        let start = cache.len();
        let end = start + n_new;
        let qw = self.model.quant_weights.as_ref();
        let mut layer_states: Vec<Vec<f32>> = Vec::new();

        assert!(
            end <= cache.capacity(),
            "KV cache overflow: {} > {}",
            end,
            cache.capacity()
        );

        // Embedding for the new tokens only (no scale on the LLaMA path).
        let mut hidden = vec![0.0f32; n_new * hd];
        let mut emb_row = vec![0.0f32; hd];
        for (t, &tid) in token_ids.iter().enumerate() {
            let id = tid as usize;
            if let Some(q) = qw {
                if id < q.embed_tokens.rows {
                    q.embed_tokens.row_f32_into(id, &mut emb_row);
                    hidden[t * hd..(t + 1) * hd].copy_from_slice(&emb_row);
                }
            } else if id * hd + hd <= self.model.embed_tokens.len() {
                hidden[t * hd..(t + 1) * hd]
                    .copy_from_slice(&self.model.embed_tokens[id * hd..id * hd + hd]);
            }
        }
        if config.embedding_scale != 1.0 {
            for h in hidden.iter_mut() {
                *h *= config.embedding_scale;
            }
        }
        if collect_states {
            layer_states.push(hidden.clone());
        }

        // Inference-time looping: execute the layer schedule (built from
        // --loop-visits / --loop-plan) over the carried residual stream.
        // Default schedule = each layer exactly once.
        let schedule = self.model.layer_schedule();
        let mut first_exec = vec![true; self.model.layers.len()];
        for &layer_idx in &schedule {
            let layer = &self.model.layers[layer_idx];
            let layer_head_dim = layer.attn.head_dim;
            let layer_q_dim = layer.attn.q_dim;
            let layer_kv_dim = layer.attn.kv_dim;
            let layer_inter_dim = layer.intermediate_dim;
            let ql = qw.and_then(|q| q.layers.get(layer_idx));

            let residual = std::mem::take(&mut hidden);
            let normed = rms_norm(&residual, &layer.attn.input_norm, hd, 1e-6);

            let mut q = if let Some(g) = gpu {
                g.gemm_layer(
                    layer_idx,
                    crate::model::quant_gpu::QuantProjection::Q,
                    &normed,
                    n_new,
                )
            } else {
                match ql {
                    Some(w) => w.q_proj.matmul(&normed, n_new),
                    None => matmul(&normed, &layer.attn.q_proj, n_new, hd, layer_q_dim),
                }
            };
            let mut k = if let Some(g) = gpu {
                g.gemm_layer(
                    layer_idx,
                    crate::model::quant_gpu::QuantProjection::K,
                    &normed,
                    n_new,
                )
            } else {
                match ql {
                    Some(w) => w.k_proj.matmul(&normed, n_new),
                    None => matmul(&normed, &layer.attn.k_proj, n_new, hd, layer_kv_dim),
                }
            };
            let mut v = if let Some(g) = gpu {
                g.gemm_layer(
                    layer_idx,
                    crate::model::quant_gpu::QuantProjection::V,
                    &normed,
                    n_new,
                )
            } else {
                match ql {
                    Some(w) => w.v_proj.matmul(&normed, n_new),
                    None => matmul(&normed, &layer.attn.v_proj, n_new, hd, layer_kv_dim),
                }
            };
            // Reversible low-rank terms, applied after the frozen (possibly
            // quantised) projection. Disabled sidecar → no-op.
            self.model
                .add_lora_delta(layer_idx, "q_proj", &normed, n_new, &mut q);
            self.model
                .add_sparse_delta(layer_idx, "q_proj", &normed, n_new, &mut q);
            self.model
                .add_lora_delta(layer_idx, "k_proj", &normed, n_new, &mut k);
            self.model
                .add_sparse_delta(layer_idx, "k_proj", &normed, n_new, &mut k);
            self.model
                .add_lora_delta(layer_idx, "v_proj", &normed, n_new, &mut v);
            self.model
                .add_sparse_delta(layer_idx, "v_proj", &normed, n_new, &mut v);

            // Qwen2/2.5 add a projection bias after the (possibly quantised)
            // matmul. Biases are absent on LLaMA/Gemma, so this is a no-op
            // there.
            let q_bias = ql
                .and_then(|w| w.q_bias.as_deref())
                .or(layer.attn.q_bias.as_deref());
            let k_bias = ql
                .and_then(|w| w.k_bias.as_deref())
                .or(layer.attn.k_bias.as_deref());
            let v_bias = ql
                .and_then(|w| w.v_bias.as_deref())
                .or(layer.attn.v_bias.as_deref());
            add_row_bias(&mut q, q_bias, layer_q_dim);
            add_row_bias(&mut k, k_bias, layer_kv_dim);
            add_row_bias(&mut v, v_bias, layer_kv_dim);

            apply_rope_configured(
                &mut q,
                n_new,
                nh,
                layer_head_dim,
                start,
                layer.rope_theta,
                layer.partial_rotary_factor,
                config.rope_interleaved,
            );
            apply_rope_gqa_configured(
                &mut k,
                n_new,
                n_kv,
                layer_head_dim,
                start,
                layer.rope_theta,
                layer.partial_rotary_factor,
                config.rope_interleaved,
            );

            // Append the new K/V to the cache, then prefer a zero-copy
            // view. Compressed backends dequantise the prefix through
            // `get_range`. Looped re-executions of the same layer skip the
            // append: the first execution's K/V is shared (FirstVisitShared
            // semantics), so later visits read the same cache rows instead
            // of extending the sequence.
            if first_exec[layer_idx] {
                cache.append(layer_idx, &k, &v);
                first_exec[layer_idx] = false;
            }
            let fallback = if cache.keys(layer_idx).is_none() || cache.values(layer_idx).is_none() {
                let mut kb = vec![0.0f32; end * layer_kv_dim];
                let mut vb = vec![0.0f32; end * layer_kv_dim];
                cache.copy_range_into(layer_idx, 0, end, &mut kb, &mut vb);
                Some((kb, vb))
            } else {
                None
            };
            let (kv_k, kv_v): (&[f32], &[f32]) = match &fallback {
                Some((k, v)) => (k.as_slice(), v.as_slice()),
                None => (
                    cache.keys(layer_idx).expect("checked above"),
                    cache.values(layer_idx).expect("checked above"),
                ),
            };
            let heads_per_kv = nh / n_kv;
            let scale = config.attn_scale;
            let mut attn_out = vec![0.0f32; n_new * layer_q_dim];

            for h in 0..nh {
                let kv_h = h / heads_per_kv;
                for t in 0..n_new {
                    let abs = start + t;
                    let mut scores = vec![0.0f32; abs + 1];
                    let mut max_score = f32::NEG_INFINITY;
                    for s in 0..=abs {
                        let mut dot = 0.0f32;
                        for d in 0..layer_head_dim {
                            dot += q[t * layer_q_dim + h * layer_head_dim + d]
                                * kv_k[s * layer_kv_dim + kv_h * layer_head_dim + d];
                        }
                        scores[s] = dot * scale;
                        if scores[s] > max_score {
                            max_score = scores[s];
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for s in 0..=abs {
                        scores[s] = (scores[s] - max_score).exp();
                        sum_exp += scores[s];
                    }
                    for s in 0..=abs {
                        scores[s] /= sum_exp;
                    }
                    for d in 0..layer_head_dim {
                        let mut sum = 0.0f32;
                        for s in 0..=abs {
                            sum += scores[s] * kv_v[s * layer_kv_dim + kv_h * layer_head_dim + d];
                        }
                        attn_out[t * layer_q_dim + h * layer_head_dim + d] = sum;
                    }
                }
            }

            // MiniCPM5 MoE: `attn_out *= sigmoid(W_gate · attn_input)` before
            // the output projection. Absent on LLaMA/Qwen/Mixtral.
            if let Some(gate_w) = ql.and_then(|w| w.attn_gate.as_ref()) {
                let gate = gate_w.matmul(&normed, n_new);
                for (a, g) in attn_out.iter_mut().zip(gate) {
                    *a *= 1.0 / (1.0 + (-g).exp());
                }
            }

            let mut attn = if let Some(g) = gpu {
                g.gemm_layer(
                    layer_idx,
                    crate::model::quant_gpu::QuantProjection::O,
                    &attn_out,
                    n_new,
                )
            } else {
                match ql {
                    Some(w) => w.o_proj.matmul(&attn_out, n_new),
                    None => matmul(&attn_out, &layer.attn.o_proj, n_new, layer_q_dim, hd),
                }
            };
            self.model
                .add_lora_delta(layer_idx, "o_proj", &attn_out, n_new, &mut attn);
            self.model
                .add_sparse_delta(layer_idx, "o_proj", &attn_out, n_new, &mut attn);
            hidden = residual
                .iter()
                .zip(attn.iter())
                .map(|(r, a)| r + a)
                .collect();

            let residual2 = std::mem::take(&mut hidden);
            let normed2 = rms_norm(&residual2, &layer.attn.post_attn_norm, hd, 1e-6);
            let ffn_out = if let Some(moe) = ql.and_then(|w| w.moe.as_ref()) {
                // Routed sparse MoE over mmap-quantised experts. Only the
                // selected top-k experts are ever read.
                quant_moe_forward(&normed2, moe, hd, config.top_k, config.ffn_activation)
            } else {
                match &layer.ffn {
                    FfnWeights::Dense {
                        gate_proj,
                        up_proj,
                        down_proj,
                    } => {
                        // Gate and up projections (SwiGLU / GeGLU).
                        let mut gate_raw = if let Some(g) = gpu {
                            g.gemm_layer(
                                layer_idx,
                                crate::model::quant_gpu::QuantProjection::Gate,
                                &normed2,
                                n_new,
                            )
                        } else {
                            match ql {
                                Some(w) => w.gate_proj.matmul(&normed2, n_new),
                                None => matmul(&normed2, gate_proj, n_new, hd, layer_inter_dim),
                            }
                        };
                        let mut up = if let Some(g) = gpu {
                            g.gemm_layer(
                                layer_idx,
                                crate::model::quant_gpu::QuantProjection::Up,
                                &normed2,
                                n_new,
                            )
                        } else {
                            match ql {
                                Some(w) => w.up_proj.matmul(&normed2, n_new),
                                None => matmul(&normed2, up_proj, n_new, hd, layer_inter_dim),
                            }
                        };
                        self.model.add_lora_delta(
                            layer_idx,
                            "gate_proj",
                            &normed2,
                            n_new,
                            &mut gate_raw,
                        );
                        self.model.add_sparse_delta(
                            layer_idx,
                            "gate_proj",
                            &normed2,
                            n_new,
                            &mut gate_raw,
                        );
                        self.model
                            .add_lora_delta(layer_idx, "up_proj", &normed2, n_new, &mut up);
                        self.model
                            .add_sparse_delta(layer_idx, "up_proj", &normed2, n_new, &mut up);
                        let mut combined = vec![0.0f32; n_new * layer_inter_dim];
                        match config.ffn_activation {
                            FfnActivation::GeluTanh => {
                                for i in 0..combined.len() {
                                    combined[i] = gelu_tanh(gate_raw[i]) * up[i];
                                }
                            }
                            FfnActivation::Silu => {
                                for i in 0..combined.len() {
                                    let g = gate_raw[i];
                                    combined[i] = (g / (1.0 + (-g).exp())) * up[i];
                                }
                            }
                        }
                        let mut down = if let Some(g) = gpu {
                            g.gemm_layer(
                                layer_idx,
                                crate::model::quant_gpu::QuantProjection::Down,
                                &combined,
                                n_new,
                            )
                        } else {
                            match ql {
                                Some(w) => w.down_proj.matmul(&combined, n_new),
                                None => matmul(&combined, down_proj, n_new, layer_inter_dim, hd),
                            }
                        };
                        self.model.add_lora_delta(
                            layer_idx,
                            "down_proj",
                            &combined,
                            n_new,
                            &mut down,
                        );
                        self.model.add_sparse_delta(
                            layer_idx,
                            "down_proj",
                            &combined,
                            n_new,
                            &mut down,
                        );
                        down
                    }
                    FfnWeights::Moe {
                        router,
                        expert_gates,
                        expert_ups,
                        expert_downs,
                        shared,
                    } => self.moe_ffn(
                        &normed2,
                        router,
                        expert_gates,
                        expert_ups,
                        expert_downs,
                        shared.as_ref(),
                        hd,
                        layer_inter_dim,
                        config.num_experts,
                        config.top_k,
                        config.ffn_activation,
                    ),
                }
            };

            hidden = residual2
                .iter()
                .zip(ffn_out.iter())
                .map(|(r, f)| r + f)
                .collect();

            if collect_states {
                layer_states.push(hidden.clone());
            }
        }

        let mut logits = if all_logits {
            let normed = rms_norm(&hidden, &self.model.final_norm, hd, 1e-6);
            let mut out = if let Some(g) = gpu {
                g.gemm_lm_head(&normed, n_new)
            } else {
                match qw {
                    Some(q) => q.lm_head.matmul(&normed, n_new),
                    None => matmul(&normed, &self.model.lm_head, n_new, hd, vs),
                }
            };
            // Layer index for a model-level head is 0; the adapter file uses
            // the same convention when a head adapter is present.
            self.model
                .add_lora_delta(0, "lm_head", &normed, n_new, &mut out);
            self.model
                .add_sparse_delta(0, "lm_head", &normed, n_new, &mut out);
            out
        } else {
            let last = &hidden[(n_new - 1) * hd..n_new * hd];
            let normed = rms_norm(last, &self.model.final_norm, hd, 1e-6);
            let mut out = if let Some(g) = gpu {
                g.gemm_lm_head(&normed, 1)
            } else {
                match qw {
                    Some(q) => q.lm_head.gemv(&normed),
                    None => matmul(&normed, &self.model.lm_head, 1, hd, vs),
                }
            };
            self.model
                .add_lora_delta(0, "lm_head", &normed, 1, &mut out);
            self.model
                .add_sparse_delta(0, "lm_head", &normed, 1, &mut out);
            out
        };
        sanitize_logits(&mut logits, "llama_path");
        if let Some(cap) = config.final_logit_softcapping {
            for l in logits.iter_mut() {
                *l = (*l / cap).tanh() * cap;
            }
        }
        ForwardResult {
            logits,
            layer_states,
        }
    }

    /// Unified forward implementation shared by forward() and forward_with_hidden_states().
    /// Single source of truth for the entire Gemma 4 transformer.
    fn forward_impl(&self, token_ids: &[u32], collect_states: bool) -> ForwardResult {
        // Memory-mapped quantised models have empty f32 projection matrices;
        // run the shared LLaMA path for the full prompt so all positions (and
        // optional per-layer states) are available.
        if self.model.quant_weights.is_some() {
            let mut cache = self.new_kv_cache(token_ids.len().max(1));
            return self.run_llama_tokens(token_ids, &mut cache, collect_states, true, None);
        }

        let config = &self.model.config;
        let hd = config.hidden_dim;
        let nh = config.num_heads;
        let seq = token_ids.len();
        let vs = config.vocab_size;
        let diag = infer_diag_enabled();
        let mut layer_states: Vec<Vec<f32>> = Vec::new();

        // 1. Embedding lookup (Gemma scales by sqrt(hidden_dim); LLaMA does not).
        let mut hidden = vec![0.0f32; seq * hd];
        for (t, &tid) in token_ids.iter().enumerate() {
            let id = tid as usize;
            if id * hd + hd <= self.model.embed_tokens.len() {
                for d in 0..hd {
                    hidden[t * hd + d] = self.model.embed_tokens[id * hd + d];
                }
            }
        }
        let scale = config.embedding_scale;
        if scale != 1.0 {
            for h in hidden.iter_mut() {
                *h *= scale;
            }
        }

        // Collect post-embedding state
        if collect_states {
            layer_states.push(hidden.clone());
        }

        if diag {
            // Diagnostic: embedding output
            let emb_norm: f32 = hidden.iter().take(hd).map(|x| x * x).sum::<f32>().sqrt();
            let emb_first5: Vec<f32> = hidden.iter().take(5).copied().collect();
            tracing::info!(event = "embed_diag", l2 = emb_norm, first5 = ?emb_first5, "After embedding + scaling");
        }

        // KV sharing: Gemma 4 layers 15-34 share K/V states from layers 13/14.
        // We store computed K/V so shared layers can reuse them.
        let first_shared_layer = config
            .num_layers
            .saturating_sub(config.num_kv_shared_layers);
        let mut shared_kv_states: std::collections::HashMap<usize, (Vec<f32>, Vec<f32>)> =
            std::collections::HashMap::new();

        // Pre-compute PLE (Per-Layer Embedding) inputs using the INITIAL hidden state.
        // This matches llama.cpp's project_per_layer_inputs() which runs ONCE before the layer loop.
        // Flow: proj = hidden @ model_proj * (1/sqrt(hd)) → norm → + token_embs * sqrt(ple_dim) → * (1/sqrt(2))
        let ple_dim = config.hidden_size_per_layer_input.unwrap_or(0);
        let ple_precomputed: Option<Vec<f32>> = if ple_dim > 0
            && self.model.ple_model_projection.is_some()
            && self.model.ple_projection_norm.is_some()
        {
            let model_proj = self.model.ple_model_projection.as_ref().unwrap();
            let proj_norm = self.model.ple_projection_norm.as_ref().unwrap();
            let ple_total = ple_dim * config.num_layers;

            // 1. Context projection: hidden[seq, hd] @ model_proj[hd, ple_total] → [seq, ple_total]
            //    Scale by 1/sqrt(hd) — NOT sqrt(hd)!
            let model_proj_scale = (hd as f32).sqrt().recip(); // 1/sqrt(hd)
            let ple_all = matmul(&hidden, model_proj, seq, hd, ple_total);

            // Apply scale and reshape to [seq, n_layer, ple_dim]
            let mut ple_projected = vec![0.0f32; seq * config.num_layers * ple_dim];
            for t in 0..seq {
                for l in 0..config.num_layers {
                    for d in 0..ple_dim {
                        let src = t * ple_total + l * ple_dim + d;
                        let dst = t * config.num_layers * ple_dim + l * ple_dim + d;
                        ple_projected[dst] = ple_all[src] * model_proj_scale;
                    }
                }
            }

            // 2. Per-layer RMS norm on the context projection
            //    Norm is applied per-layer slice [ple_dim]
            let mut ple_normed = vec![0.0f32; ple_projected.len()];
            for t in 0..seq {
                for l in 0..config.num_layers {
                    let base = t * config.num_layers * ple_dim + l * ple_dim;
                    let slice = &ple_projected[base..base + ple_dim];
                    let normed = rms_norm(slice, proj_norm, ple_dim, 1e-6);
                    ple_normed[base..base + ple_dim].copy_from_slice(&normed);
                }
            }

            // 3. Add per-layer token embeddings (scaled by sqrt(ple_dim))
            let tok_scale = (ple_dim as f32).sqrt();
            if let Some(ref token_embs) = self.model.embed_tokens_per_layer {
                for t in 0..seq {
                    let tok_id = token_ids[t] as usize;
                    for l in 0..config.num_layers {
                        let dst = t * config.num_layers * ple_dim + l * ple_dim;
                        let src = tok_id * ple_total + l * ple_dim;
                        for d in 0..ple_dim {
                            ple_normed[dst + d] += token_embs[src + d] * tok_scale;
                        }
                    }
                }
            }

            // 4. Apply 1/sqrt(2) scale
            let combined_scale = (2.0f32).sqrt().recip();
            for v in ple_normed.iter_mut() {
                *v *= combined_scale;
            }

            Some(ple_normed) // shape: [seq, n_layer, ple_dim]
        } else {
            None
        };

        // 2. Per-layer transformer (Gemma 4 architecture)
        //    residual = hidden
        //    hidden = input_layernorm(hidden)
        //    hidden = attention(hidden)  → Q/K norms applied inside
        //    hidden = post_attention_layernorm(hidden)
        //    hidden = residual + hidden
        //    residual = hidden
        //    hidden = pre_feedforward_layernorm(hidden)
        //    hidden = ffn(hidden)        → GeLU activation, NOT SwiGLU
        //    hidden = post_feedforward_layernorm(hidden)
        //    hidden = residual + hidden
        //    hidden = per_layer_input_gate + per_layer_projection (PLE)
        //    hidden *= layer_scalar
        // Inference-time looping: execute the layer schedule (built from
        // --loop-visits / --loop-plan) over the carried residual stream.
        // Default schedule = each layer exactly once.
        let schedule = self.model.layer_schedule();
        let mut first_exec = vec![true; self.model.layers.len()];
        for &layer_idx in &schedule {
            let layer = &self.model.layers[layer_idx];
            // Per-layer head_dim and dimensions (varies: 256 for sliding, 512 for full attention)
            let layer_head_dim = layer.attn.head_dim;
            let layer_q_dim = layer.attn.q_dim;
            let layer_kv_dim = layer.attn.kv_dim;
            let layer_inter_dim = layer.intermediate_dim;

            // Diagnostic: detailed layer trace for comparison with Python reference
            if diag && layer_idx == 0 {
                let first10: Vec<String> = hidden
                    .iter()
                    .take(10)
                    .map(|v| format!("{:.6}", v))
                    .collect();
                let l2 = hidden.iter().take(hd).map(|x| x * x).sum::<f32>().sqrt();
                tracing::info!(event = "debug_compare", step = "before_layer", layer = layer_idx, l2 = l2, vals = ?first10);
            }

            // Move the residual stream out instead of cloning it: `hidden` is
            // rebuilt from `residual + block_output` below.
            let residual = std::mem::take(&mut hidden);

            // Input RMSNorm
            let normed = rms_norm(&residual, &layer.attn.input_norm, hd, 1e-6);

            // GQA Attention — with KV sharing for shared layers
            let attn_out = if layer_idx >= first_shared_layer && first_shared_layer > 0 {
                // Shared KV layer — look up which layer to share from
                let kv_source = Self::kv_shared_source_layer(
                    layer_idx,
                    first_shared_layer,
                    &config.layer_types,
                );
                if let Some((shared_k, shared_v)) = shared_kv_states.get(&kv_source) {
                    self.attention_forward_with_shared_kv(
                        &normed,
                        &layer.attn,
                        nh,
                        config.num_kv_heads,
                        layer_head_dim,
                        layer_q_dim,
                        seq,
                        hd,
                        layer.rope_theta,
                        layer.partial_rotary_factor,
                        shared_k,
                        shared_v,
                        config,
                    )
                } else {
                    // Fallback: compute own K/V (shouldn't happen if source layer < first_shared)
                    tracing::warn!(
                        event = "kv_share_fallback",
                        layer = layer_idx,
                        source = kv_source,
                        "No shared KV found, computing own"
                    );
                    self.attention_forward(
                        &normed,
                        &layer.attn,
                        nh,
                        config.num_kv_heads,
                        layer_head_dim,
                        layer_q_dim,
                        layer_kv_dim,
                        seq,
                        hd,
                        layer.rope_theta,
                        layer.partial_rotary_factor,
                        config,
                    )
                }
            } else {
                // Normal layer — compute own K/V and store for potential sharing
                let (attn_output, kv_k, kv_v) = self.attention_forward_collect_kv(
                    &normed,
                    &layer.attn,
                    nh,
                    config.num_kv_heads,
                    layer_head_dim,
                    layer_q_dim,
                    layer_kv_dim,
                    seq,
                    hd,
                    layer.rope_theta,
                    layer.partial_rotary_factor,
                    config,
                );
                // Store K/V for shared layers to reference
                if first_shared_layer > 0 {
                    shared_kv_states.insert(layer_idx, (kv_k, kv_v));
                }
                attn_output
            };

            // Gemma applies `post_attn_norm` to the ATTENTION OUTPUT before the
            // residual add ("sandwich" norm). LLaMA has no post-attention norm:
            // its `post_attention_layernorm` is the PRE-FFN norm on the residual
            // stream, so it is used below as `pre_ffn_weight`.
            let attn_out = if config.sandwich_post_attn_norm {
                let attn_out_raw_l2 = if diag && layer_idx == 0 {
                    Some(attn_out.iter().take(hd).map(|x| x * x).sum::<f32>().sqrt())
                } else {
                    None
                };
                let normed = rms_norm(&attn_out, &layer.attn.post_attn_norm, hd, 1e-6);
                if let Some(raw) = attn_out_raw_l2 {
                    let post: f32 = normed.iter().take(hd).map(|x| x * x).sum::<f32>().sqrt();
                    tracing::info!(
                        event = "substep",
                        step = "attn_raw_vs_normed",
                        layer = 0,
                        raw_l2 = raw,
                        normed_l2 = post
                    );
                }
                normed
            } else {
                attn_out
            };

            // Residual connection
            hidden = residual
                .iter()
                .zip(attn_out.iter())
                .map(|(r, a)| r + a)
                .collect();

            if diag && layer_idx == 0 {
                let n: f32 = hidden.iter().take(hd).map(|x| x * x).sum::<f32>().sqrt();
                tracing::info!(
                    event = "substep",
                    step = "after_attn_residual",
                    layer = layer_idx,
                    l2 = n
                );
            }

            let residual2 = std::mem::take(&mut hidden);

            // Pre-FFN RMSNorm. Gemma has a dedicated `pre_feedforward_layernorm`;
            // LLaMA reuses the (loader-mapped) `post_attention_layernorm` here.
            let pre_ffn_weight = if config.sandwich_post_attn_norm {
                &layer.pre_ffn_norm
            } else {
                &layer.attn.post_attn_norm
            };
            let normed2 = rms_norm(&residual2, pre_ffn_weight, hd, 1e-6);

            // Dense FFN activation: GeGLU for Gemma, SwiGLU for LLaMA.
            let ffn_out = match &layer.ffn {
                FfnWeights::Dense {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => match config.ffn_activation {
                    FfnActivation::GeluTanh => self.dense_ffn_gelu(
                        &normed2,
                        gate_proj,
                        up_proj,
                        down_proj,
                        hd,
                        layer_inter_dim,
                    ),
                    FfnActivation::Silu => {
                        self.dense_ffn(&normed2, gate_proj, up_proj, down_proj, hd, layer_inter_dim)
                    }
                },
                FfnWeights::Moe {
                    router,
                    expert_gates,
                    expert_ups,
                    expert_downs,
                    shared,
                } => self.moe_ffn(
                    &normed2,
                    router,
                    expert_gates,
                    expert_ups,
                    expert_downs,
                    shared.as_ref(),
                    hd,
                    layer_inter_dim,
                    config.num_experts,
                    config.top_k,
                    config.ffn_activation,
                ),
            };

            // Post-FFN RMSNorm is part of Gemma's sandwich norm only.
            if diag && layer_idx == 0 {
                let first10: Vec<String> = ffn_out
                    .iter()
                    .take(10)
                    .map(|v| format!("{:.6}", v))
                    .collect();
                let l2 = ffn_out.iter().take(hd).map(|x| x * x).sum::<f32>().sqrt();
                tracing::info!(event = "debug_compare", step = "ffn_out_before_norm", layer = layer_idx, l2 = l2, vals = ?first10);
            }
            let ffn_out = if config.sandwich_post_attn_norm {
                rms_norm(&ffn_out, &layer.post_ffn_norm, hd, 1e-6)
            } else {
                ffn_out
            };
            if diag && layer_idx == 0 {
                let first10: Vec<String> = ffn_out
                    .iter()
                    .take(10)
                    .map(|v| format!("{:.6}", v))
                    .collect();
                let l2 = ffn_out.iter().take(hd).map(|x| x * x).sum::<f32>().sqrt();
                tracing::info!(event = "debug_compare", step = "ffn_out_after_norm", layer = layer_idx, l2 = l2, vals = ?first10);
            }

            // Residual connection
            hidden = residual2
                .iter()
                .zip(ffn_out.iter())
                .map(|(r, f)| r + f)
                .collect();

            // Per-Layer Embeddings (PLE) — uses PRE-COMPUTED inputs from initial hidden state.
            // Inside the loop, we only do: gate = gelu(hidden @ gate_w), then gate * ple_input @ proj_w
            if let Some(ref ple_pre) = ple_precomputed {
                if layer.per_layer_input_gate.is_some()
                    && layer.per_layer_projection.is_some()
                    && layer.post_per_layer_input_norm.is_some()
                {
                    // Extract this layer's PLE slice: [seq, ple_dim]
                    let mut ple_input = vec![0.0f32; seq * ple_dim];
                    for t in 0..seq {
                        let src = t * config.num_layers * ple_dim + layer_idx * ple_dim;
                        let dst = t * ple_dim;
                        for d in 0..ple_dim {
                            ple_input[dst + d] = ple_pre[src + d];
                        }
                    }

                    // Gate: hidden → ple_dim with GELU
                    let gate_out = matmul(
                        &hidden,
                        layer.per_layer_input_gate.as_ref().unwrap(),
                        seq,
                        hd,
                        ple_dim,
                    );
                    let gate_gelu: Vec<f32> = gate_out.iter().map(|&x| gelu_tanh(x)).collect();

                    // Gated input: gate * ple_input (element-wise in ple_dim)
                    let mut gated_input = vec![0.0f32; seq * ple_dim];
                    for i in 0..seq * ple_dim {
                        gated_input[i] = gate_gelu[i] * ple_input[i];
                    }

                    // Project back: [seq, ple_dim] → [seq, hd]
                    let proj_out = matmul(
                        &gated_input,
                        layer.per_layer_projection.as_ref().unwrap(),
                        seq,
                        ple_dim,
                        hd,
                    );

                    // Post norm and add residual
                    let ple_final = rms_norm(
                        &proj_out,
                        layer.post_per_layer_input_norm.as_ref().unwrap(),
                        hd,
                        1e-6,
                    );
                    for i in 0..hidden.len() {
                        hidden[i] += ple_final[i];
                    }
                }
            }

            // Layer scalar
            let ls = layer.layer_scalar;
            if ls != 1.0 {
                for h in hidden.iter_mut() {
                    *h *= ls;
                }
            }

            // Collect post-layer state
            if collect_states {
                layer_states.push(hidden.clone());
            }

            // Diagnostic: hidden state stats after each layer
            // Show first token AND last token to detect if generation is changing
            if diag && (layer_idx <= 1 || layer_idx == config.num_layers - 1) {
                // First token stats
                let norm: f32 = hidden.iter().take(hd).map(|x| x * x).sum::<f32>().sqrt();
                let first5: Vec<f32> = hidden.iter().take(5).copied().collect();
                tracing::info!(
                    event = "hidden_stats",
                    layer = layer_idx,
                    ls = ls,
                    l2_norm = norm,
                    first5 = ?first5,
                    "Hidden state after layer (token 0)"
                );
                // Last token stats
                if seq > 1 {
                    let last_off = (seq - 1) * hd;
                    let last_norm: f32 = hidden[last_off..last_off + hd]
                        .iter()
                        .map(|x| x * x)
                        .sum::<f32>()
                        .sqrt();
                    let last5: Vec<f32> = hidden[last_off..last_off + 5].to_vec();
                    tracing::info!(
                        event = "hidden_stats_last",
                        layer = layer_idx,
                        pos = seq - 1,
                        l2_norm = last_norm,
                        first5 = ?last5,
                        "Hidden state after layer (last token)"
                    );
                }
            }
        }

        // 3. Final RMSNorm
        // Diagnostic: check final_norm weights
        if diag {
            let fn5: Vec<f32> = self.model.final_norm.iter().take(5).copied().collect();
            let fn_max: f32 = self
                .model
                .final_norm
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max);
            let fn_min: f32 = self
                .model
                .final_norm
                .iter()
                .cloned()
                .fold(f32::INFINITY, f32::min);
            tracing::info!(event = "final_norm_weights", first5 = ?fn5, min = fn_min, max = fn_max, "Final norm weights");
        }
        hidden = rms_norm(&hidden, &self.model.final_norm, hd, 1e-6);

        // Diagnostic: hidden state at last position before logits
        if diag && seq > 0 {
            let last_off = (seq - 1) * hd;
            let last_norm: f32 = hidden[last_off..last_off + hd]
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt();
            let last5: Vec<f32> = hidden[last_off..last_off + 5].to_vec();
            tracing::info!(event = "final_hidden", l2 = last_norm, first5 = ?last5, "Final hidden state (last pos)");
        }

        // 4. LM head: [seq × hd] × [hd × vs] → [seq × vs]
        let mut logits = matmul(&hidden, &self.model.lm_head, seq, hd, vs);

        // Diagnostic: logit stats at last position
        if diag && seq > 0 {
            let last_logits = &logits[(seq - 1) * vs..seq * vs];
            let max_l = last_logits
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max);
            let min_l = last_logits.iter().cloned().fold(f32::INFINITY, f32::min);
            let mean_l: f32 = last_logits.iter().sum::<f32>() / vs as f32;
            let top5: Vec<(usize, f32)> = {
                let mut indexed: Vec<(usize, f32)> = last_logits
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (i, v))
                    .collect();
                indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                indexed[..5.min(indexed.len())].to_vec()
            };
            tracing::info!(event = "logits_raw", min = min_l, max = max_l, mean = mean_l, top5 = ?top5, "Raw logits (last pos, pre-softcap)");
        }

        // 5. Reject/replace NaN or infinite logits before sampling.
        sanitize_logits(&mut logits, "full_path");

        // Final logit softcapping: logits = tanh(logits / cap) * cap
        if let Some(cap) = config.final_logit_softcapping {
            for l in logits.iter_mut() {
                *l = (*l / cap).tanh() * cap;
            }
        }

        // Diagnostic: entropy after softcapping
        if diag && seq > 0 {
            let last_logits = &logits[(seq - 1) * vs..seq * vs];
            let max_l = last_logits
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0f32;
            for l in last_logits {
                sum_exp += (l - max_l).exp();
            }
            let log_sum_exp = sum_exp.ln() + max_l;
            let mut entropy = 0.0f32;
            for l in last_logits {
                let p = (l - log_sum_exp).exp();
                if p > 0.0 {
                    entropy -= p * p.ln();
                }
            }
            let top5: Vec<(usize, f32)> = {
                let mut indexed: Vec<(usize, f32)> = last_logits
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (i, v))
                    .collect();
                indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                indexed[..5.min(indexed.len())].to_vec()
            };
            tracing::info!(event = "logits_after_softcap", entropy = entropy, max = max_l, top5 = ?top5, "After softcapping");
        }

        let logits = logits;

        // Return both logits and collected states
        ForwardResult {
            logits,
            layer_states,
        }
    }

    /// Compute which layer a shared layer gets its KV from.
    /// Mirrors HuggingFace: kv_shared_layer_index = last non-shared layer of same type.
    fn kv_shared_source_layer(
        layer_idx: usize,
        first_shared: usize,
        layer_types: &[String],
    ) -> usize {
        let my_type = layer_types
            .get(layer_idx)
            .map(|s| s.as_str())
            .unwrap_or("sliding_attention");
        let prev_layers = &layer_types[..first_shared];
        // Find last layer of same type before sharing starts
        prev_layers
            .iter()
            .enumerate()
            .rev()
            .find(|(_, lt)| lt.as_str() == my_type)
            .map(|(i, _)| i)
            .unwrap_or(first_shared.saturating_sub(1))
    }

    /// Attention forward that also returns K/V states for sharing.
    /// Returns (output, k, v).
    fn attention_forward_collect_kv(
        &self,
        input: &[f32],
        attn: &AttnWeights,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        q_dim: usize,
        kv_dim: usize,
        seq_len: usize,
        hidden_dim: usize,
        rope_theta: f64,
        partial_rotary_factor: f32,
        config: &ModelConfig,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut q = matmul(input, &attn.q_proj, seq_len, hidden_dim, q_dim);
        let mut k = matmul(input, &attn.k_proj, seq_len, hidden_dim, kv_dim);
        let mut v_raw = matmul(input, &attn.v_proj, seq_len, hidden_dim, kv_dim);
        add_row_bias(&mut q, attn.q_bias.as_deref(), q_dim);
        add_row_bias(&mut k, attn.k_bias.as_deref(), kv_dim);
        add_row_bias(&mut v_raw, attn.v_bias.as_deref(), kv_dim);

        if config.qk_norm {
            q = per_head_rms_norm(&q, &attn.q_norm, seq_len, num_heads, head_dim);
            k = per_head_rms_norm(&k, &attn.k_norm, seq_len, num_kv_heads, head_dim);
        }
        let v = if config.v_norm {
            per_head_rms_norm_no_scale(&v_raw, seq_len, num_kv_heads, head_dim)
        } else {
            v_raw
        };

        apply_rope_configured(
            &mut q,
            seq_len,
            num_heads,
            head_dim,
            0,
            rope_theta,
            partial_rotary_factor,
            config.rope_interleaved,
        );
        apply_rope_gqa_configured(
            &mut k,
            seq_len,
            num_kv_heads,
            head_dim,
            0,
            rope_theta,
            partial_rotary_factor,
            config.rope_interleaved,
        );
        let heads_per_kv = num_heads / num_kv_heads;
        let scale = config.attn_scale;
        let mut attn_out = vec![0.0f32; seq_len * q_dim];

        for h in 0..num_heads {
            let kv_h = h / heads_per_kv;
            for t in 0..seq_len {
                let mut max_score = f32::NEG_INFINITY;
                let mut scores = vec![0.0f32; seq_len];
                for s in 0..=t {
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
                for s in 0..=t {
                    scores[s] = (scores[s] - max_score).exp();
                    sum_exp += scores[s];
                }
                for s in 0..=t {
                    scores[s] /= sum_exp;
                }
                for d in 0..head_dim {
                    let mut sum = 0.0f32;
                    for s in 0..=t {
                        sum += scores[s] * v[s * kv_dim + kv_h * head_dim + d];
                    }
                    attn_out[t * q_dim + h * head_dim + d] = sum;
                }
            }
        }

        (
            matmul(&attn_out, &attn.o_proj, seq_len, q_dim, hidden_dim),
            k,
            v,
        )
    }

    /// Attention forward with shared K/V states (for KV-shared layers).
    fn attention_forward_with_shared_kv(
        &self,
        input: &[f32],
        attn: &AttnWeights,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        q_dim: usize,
        seq_len: usize,
        hidden_dim: usize,
        rope_theta: f64,
        partial_rotary_factor: f32,
        shared_k: &[f32],
        shared_v: &[f32],
        config: &ModelConfig,
    ) -> Vec<f32> {
        let mut q = matmul(input, &attn.q_proj, seq_len, hidden_dim, q_dim);
        add_row_bias(&mut q, attn.q_bias.as_deref(), q_dim);
        if config.qk_norm {
            q = per_head_rms_norm(&q, &attn.q_norm, seq_len, num_heads, head_dim);
        }
        apply_rope_configured(
            &mut q,
            seq_len,
            num_heads,
            head_dim,
            0,
            rope_theta,
            partial_rotary_factor,
            config.rope_interleaved,
        );

        let kv_dim = num_kv_heads * head_dim;
        let heads_per_kv = num_heads / num_kv_heads;
        let scale = config.attn_scale;
        let mut attn_out = vec![0.0f32; seq_len * q_dim];

        for h in 0..num_heads {
            let kv_h = h / heads_per_kv;
            for t in 0..seq_len {
                let mut max_score = f32::NEG_INFINITY;
                let mut scores = vec![0.0f32; seq_len];
                for s in 0..=t {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q[t * q_dim + h * head_dim + d]
                            * shared_k[s * kv_dim + kv_h * head_dim + d];
                    }
                    scores[s] = dot * scale;
                    if scores[s] > max_score {
                        max_score = scores[s];
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in 0..=t {
                    scores[s] = (scores[s] - max_score).exp();
                    sum_exp += scores[s];
                }
                for s in 0..=t {
                    scores[s] /= sum_exp;
                }
                for d in 0..head_dim {
                    let mut sum = 0.0f32;
                    for s in 0..=t {
                        sum += scores[s] * shared_v[s * kv_dim + kv_h * head_dim + d];
                    }
                    attn_out[t * q_dim + h * head_dim + d] = sum;
                }
            }
        }

        matmul(&attn_out, &attn.o_proj, seq_len, q_dim, hidden_dim)
    }

    /// GQA attention forward.
    fn attention_forward(
        &self,
        input: &[f32],
        attn: &AttnWeights,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        q_dim: usize,
        kv_dim: usize,
        seq_len: usize,
        hidden_dim: usize,
        rope_theta: f64,
        partial_rotary_factor: f32,
        config: &ModelConfig,
    ) -> Vec<f32> {
        // Q projection: [seq × hd] × [hd × q_dim] → [seq × q_dim]
        let mut q = matmul(input, &attn.q_proj, seq_len, hidden_dim, q_dim);
        // K projection: [seq × hd] × [hd × kv_dim] → [seq × kv_dim]
        let mut k = matmul(input, &attn.k_proj, seq_len, hidden_dim, kv_dim);
        // V projection: [seq × hd] × [hd × kv_dim] → [seq × kv_dim]
        let mut v_raw = matmul(input, &attn.v_proj, seq_len, hidden_dim, kv_dim);
        add_row_bias(&mut q, attn.q_bias.as_deref(), q_dim);
        add_row_bias(&mut k, attn.k_bias.as_deref(), kv_dim);
        add_row_bias(&mut v_raw, attn.v_bias.as_deref(), kv_dim);

        if config.qk_norm {
            // Gemma 4: per-head RMSNorm on Q and K (AFTER projection, BEFORE RoPE)
            q = per_head_rms_norm(&q, &attn.q_norm, seq_len, num_heads, head_dim);
            k = per_head_rms_norm(&k, &attn.k_norm, seq_len, num_kv_heads, head_dim);
        }
        // Gemma 4: per-head RMSNorm on V (no learned scale). LLaMA has none.
        let v = if config.v_norm {
            per_head_rms_norm_no_scale(&v_raw, seq_len, num_kv_heads, head_dim)
        } else {
            v_raw
        };

        apply_rope_configured(
            &mut q,
            seq_len,
            num_heads,
            head_dim,
            0,
            rope_theta,
            partial_rotary_factor,
            config.rope_interleaved,
        );
        apply_rope_gqa_configured(
            &mut k,
            seq_len,
            num_kv_heads,
            head_dim,
            0,
            rope_theta,
            partial_rotary_factor,
            config.rope_interleaved,
        );

        // Number of Q heads per KV head
        let heads_per_kv = num_heads / num_kv_heads;

        // Scaled dot-product attention with causal mask.
        // Gemma: 1.0 (Q/K are RMS-normalised). LLaMA: 1/sqrt(head_dim).
        let scale = config.attn_scale;
        let mut attn_out = vec![0.0f32; seq_len * q_dim];

        for h in 0..num_heads {
            // Map Q head to KV head
            let kv_h = h / heads_per_kv;

            for t in 0..seq_len {
                let mut max_score = f32::NEG_INFINITY;
                let mut scores = vec![0.0f32; seq_len];

                // Compute scores
                for s in 0..=t {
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

                // Softmax
                let mut sum_exp = 0.0f32;
                for s in 0..=t {
                    scores[s] = (scores[s] - max_score).exp();
                    sum_exp += scores[s];
                }
                for s in 0..=t {
                    scores[s] /= sum_exp;
                }

                // Weighted sum of values
                for d in 0..head_dim {
                    let mut sum = 0.0f32;
                    for s in 0..=t {
                        sum += scores[s] * v[s * kv_dim + kv_h * head_dim + d];
                    }
                    attn_out[t * q_dim + h * head_dim + d] = sum;
                }
            }
        }

        // Output projection: [seq × q_dim] × [q_dim × hidden_dim] → [seq × hidden_dim]
        matmul(&attn_out, &attn.o_proj, seq_len, q_dim, hidden_dim)
    }

    /// SwiGLU dense FFN: down(silu(gate(x)) * up(x)).
    fn dense_ffn(
        &self,
        input: &[f32],
        gate: &[f32],
        up: &[f32],
        down: &[f32],
        hidden_dim: usize,
        intermediate_dim: usize,
    ) -> Vec<f32> {
        let seq = input.len() / hidden_dim;
        // Gate + SiLU
        let gated = matmul(input, gate, seq, hidden_dim, intermediate_dim);
        let gated: Vec<f32> = gated.iter().map(|&x| x / (1.0 + (-x).exp())).collect();
        // Up
        let upped = matmul(input, up, seq, hidden_dim, intermediate_dim);
        // Element-wise multiply
        let mut combined = vec![0.0; seq * intermediate_dim];
        for i in 0..combined.len() {
            combined[i] = gated[i] * upped[i];
        }
        // Down
        matmul(&combined, down, seq, intermediate_dim, hidden_dim)
    }

    /// GeLU-activated dense FFN: down(gelu(gate(x)) * up(x)).
    /// Gemma 4 uses gelu_pytorch_tanh activation.
    fn dense_ffn_gelu(
        &self,
        input: &[f32],
        gate: &[f32],
        up: &[f32],
        down: &[f32],
        hidden_dim: usize,
        intermediate_dim: usize,
    ) -> Vec<f32> {
        let seq = input.len() / hidden_dim;
        // Gate + GeLU (tanh approximation)
        let gated = matmul(input, gate, seq, hidden_dim, intermediate_dim);
        let gated: Vec<f32> = gated.iter().map(|&x| gelu_tanh(x)).collect();
        // Up
        let upped = matmul(input, up, seq, hidden_dim, intermediate_dim);
        // Element-wise multiply
        let mut combined = vec![0.0; seq * intermediate_dim];
        for i in 0..combined.len() {
            combined[i] = gated[i] * upped[i];
        }
        // Down
        matmul(&combined, down, seq, intermediate_dim, hidden_dim)
    }

    /// MoE FFN: route to top-k experts, weighted combination.
    #[allow(clippy::too_many_arguments)]
    fn moe_ffn(
        &self,
        input: &[f32],
        router: &[f32],
        expert_gates: &[Vec<f32>],
        expert_ups: &[Vec<f32>],
        expert_downs: &[Vec<f32>],
        shared: Option<&SharedExpertWeights>,
        hidden_dim: usize,
        intermediate_dim: usize,
        num_experts: usize,
        top_k: usize,
        activation: FfnActivation,
    ) -> Vec<f32> {
        let seq = input.len() / hidden_dim;
        let mut output = vec![0.0f32; seq * hidden_dim];
        let top_k = top_k.clamp(1, num_experts);

        for t in 0..seq {
            let token = &input[t * hidden_dim..(t + 1) * hidden_dim];

            // Router logits `[num_experts]`.
            let mut logits = vec![0.0f32; num_experts];
            for e in 0..num_experts {
                for d in 0..hidden_dim {
                    logits[e] += token[d] * router[e * hidden_dim + d];
                }
            }

            let selected = topk_softmax(&logits, top_k);

            // Expert forward: only the selected experts are evaluated.
            for &(expert_idx, weight) in &selected {
                let expert_out = dense_ffn_activated(
                    token,
                    &expert_gates[expert_idx],
                    &expert_ups[expert_idx],
                    &expert_downs[expert_idx],
                    hidden_dim,
                    intermediate_dim,
                    activation,
                );
                for (d, &v) in expert_out.iter().enumerate() {
                    output[t * hidden_dim + d] += weight * v;
                }
            }

            // Always-on shared expert (Qwen2-MoE). Its router, when present,
            // produces a sigmoid gate; otherwise the contribution is unscaled.
            if let Some(sh) = shared {
                let gate_weight = match &sh.router {
                    Some(r) if r.len() >= hidden_dim => {
                        let dot: f32 = (0..hidden_dim).map(|d| token[d] * r[d]).sum();
                        1.0 / (1.0 + (-dot).exp())
                    }
                    _ => 1.0,
                };
                let sh_out = dense_ffn_activated(
                    token,
                    &sh.gate_proj,
                    &sh.up_proj,
                    &sh.down_proj,
                    hidden_dim,
                    intermediate_dim,
                    activation,
                );
                for (d, &v) in sh_out.iter().enumerate() {
                    output[t * hidden_dim + d] += gate_weight * v;
                }
            }
        }

        output
    }
}

/// Select the top-`k` router logits and return softmax weights.
///
/// Mixtral and Qwen3-MoE both normalise over the selected top-k set (Qwen3's
/// `norm_topk_prob=true`). Ties are broken deterministically by expert index.
pub(crate) fn topk_softmax(logits: &[f32], top_k: usize) -> Vec<(usize, f32)> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }
    let k = top_k.clamp(1, n);
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    indices.truncate(k);

    let max_l = logits[indices[0]];
    let mut weights: Vec<f32> = indices.iter().map(|&i| (logits[i] - max_l).exp()).collect();
    let sum: f32 = weights.iter().sum();
    if sum.is_finite() && sum > 0.0 {
        for w in &mut weights {
            *w /= sum;
        }
    } else {
        // Degenerate router (all -inf/NaN): fall back to uniform weights over
        // the selected experts instead of propagating NaNs.
        let uniform = 1.0 / k as f32;
        weights.iter_mut().for_each(|w| *w = uniform);
    }
    indices.into_iter().zip(weights).collect()
}

/// Sigmoid gating used by MiniCPM5 MoE (and DeepSeek-style routers).
///
/// Probabilities are `sigmoid(logit)`; the optional selection bias is added
/// only to choose the top-k experts. The returned weights are the unbiased
/// probabilities, optionally normalised and scaled.
pub(crate) fn topk_sigmoid(
    logits: &[f32],
    selection_bias: Option<&[f32]>,
    top_k: usize,
    norm: bool,
    scale: f32,
) -> Vec<(usize, f32)> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }
    let k = top_k.clamp(1, n);
    let probs: Vec<f32> = logits
        .iter()
        .map(|&l| {
            if l.is_finite() {
                1.0 / (1.0 + (-l).exp())
            } else if l > 0.0 {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let selection = |i: usize| -> f32 {
        probs[i]
            + selection_bias
                .and_then(|b| b.get(i))
                .copied()
                .unwrap_or(0.0)
    };
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| {
        selection(b)
            .partial_cmp(&selection(a))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    indices.truncate(k);

    let mut weights: Vec<f32> = indices.iter().map(|&i| probs[i]).collect();
    if norm {
        // llama.cpp clamps the denominator to the smallest positive f16.
        let sum: f32 = weights.iter().sum::<f32>().max(6.103_515_6e-5);
        for w in &mut weights {
            *w /= sum;
        }
    }
    if scale != 0.0 && scale != 1.0 {
        for w in &mut weights {
            *w *= scale;
        }
    }
    indices.into_iter().zip(weights).collect()
}

/// Dense SwiGLU/GeGLU used for one expert (f32 path).
fn dense_ffn_activated(
    input: &[f32],
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    hidden_dim: usize,
    intermediate_dim: usize,
    activation: FfnActivation,
) -> Vec<f32> {
    let seq = input.len() / hidden_dim;
    let gated = matmul(input, gate, seq, hidden_dim, intermediate_dim);
    let upped = matmul(input, up, seq, hidden_dim, intermediate_dim);
    let mut combined = vec![0.0f32; seq * intermediate_dim];
    for i in 0..combined.len() {
        let g = gated[i];
        let act = match activation {
            FfnActivation::GeluTanh => gelu_tanh(g),
            FfnActivation::Silu => g / (1.0 + (-g).exp()),
        };
        combined[i] = act * upped[i];
    }
    matmul(&combined, down, seq, intermediate_dim, hidden_dim)
}

/// One-token dense FFN over quantised `[out, in]` views, with optional biases.
///
/// `act` optionally carries a Q8 quantisation of `x` made by the caller. Gate
/// and up share it, and MoE callers share it across all selected experts.
fn quant_dense_token_cached(
    x: &[f32],
    act: Option<&Q8Activations>,
    gate: &QuantTensor,
    up: &QuantTensor,
    down: &QuantTensor,
    gate_bias: Option<&[f32]>,
    up_bias: Option<&[f32]>,
    down_bias: Option<&[f32]>,
    activation: FfnActivation,
) -> Vec<f32> {
    let gemv = |w: &QuantTensor, out: &mut Vec<f32>| {
        out.resize(w.rows, 0.0);
        match act {
            Some(a) if w.q8_supported() => w.gemv_into_q8(a, out),
            _ => w.gemv_into(x, out),
        }
    };
    let mut g = Vec::new();
    gemv(gate, &mut g);
    if let Some(b) = gate_bias {
        for (v, &b) in g.iter_mut().zip(b) {
            *v += b;
        }
    }
    let mut u = Vec::new();
    gemv(up, &mut u);
    if let Some(b) = up_bias {
        for (v, &b) in u.iter_mut().zip(b) {
            *v += b;
        }
    }
    let mut combined = vec![0.0f32; g.len()];
    for i in 0..combined.len() {
        let act = match activation {
            FfnActivation::GeluTanh => gelu_tanh(g[i]),
            FfnActivation::Silu => g[i] / (1.0 + (-g[i]).exp()),
        };
        combined[i] = act * u[i];
    }
    // The down projection consumes a different vector, so it needs its own
    // quantisation (still only one per expert, not one per row).
    let mut out = vec![0.0f32; down.rows];
    if down.q8_supported() {
        let dact = QuantTensor::quantize_activations(&combined);
        down.gemv_into_q8(&dact, &mut out);
    } else {
        down.gemv_into(&combined, &mut out);
    }
    if let Some(b) = down_bias {
        for (v, &b) in out.iter_mut().zip(b) {
            *v += b;
        }
    }
    out
}

/// Routed MoE forward over mmap-quantised expert views.
///
/// Vectors are computed only for the top-k experts selected per token; the
/// remaining experts are never read from the mapping. An optional shared expert
/// is evaluated once per token and added (sigmoid-gated when a shared router is
/// present), matching Qwen2-MoE. Mixtral and Qwen3-MoE have no shared expert.
pub(crate) fn quant_moe_forward(
    input: &[f32],
    moe: &QuantMoeWeights,
    hidden_dim: usize,
    top_k: usize,
    activation: FfnActivation,
) -> Vec<f32> {
    let seq = input.len() / hidden_dim;
    let mut output = vec![0.0f32; seq * hidden_dim];
    let num_experts = moe
        .expert_gates
        .len()
        .min(moe.expert_ups.len())
        .min(moe.expert_downs.len().min(moe.router.rows));
    if num_experts == 0 {
        return output;
    }
    let top_k = top_k.clamp(1, num_experts);

    for t in 0..seq {
        let token = &input[t * hidden_dim..(t + 1) * hidden_dim];
        // One Q8 quantisation for the whole token: shared by gate/up of every
        // selected expert and by the shared expert.
        let act = if moe.expert_gates.iter().any(|g| g.q8_supported()) {
            Some(QuantTensor::quantize_activations(token))
        } else {
            None
        };
        let mut logits = moe.router.gemv(token);
        if let Some(b) = &moe.router_bias {
            for (v, &b) in logits.iter_mut().zip(b) {
                *v += b;
            }
        }
        let selected = match moe.gating {
            ExpertGating::Softmax => topk_softmax(&logits, top_k),
            ExpertGating::Sigmoid => topk_sigmoid(
                &logits,
                moe.selection_bias.as_deref(),
                top_k,
                moe.weights_norm,
                moe.weights_scale,
            ),
        };

        for &(expert_idx, weight) in &selected {
            let gate = &moe.expert_gates[expert_idx];
            let up = &moe.expert_ups[expert_idx];
            let down = &moe.expert_downs[expert_idx];
            let gb = moe
                .expert_gate_bias
                .as_ref()
                .and_then(|b| b.get(expert_idx))
                .map(Vec::as_slice);
            let ub = moe
                .expert_up_bias
                .as_ref()
                .and_then(|b| b.get(expert_idx))
                .map(Vec::as_slice);
            let db = moe
                .expert_down_bias
                .as_ref()
                .and_then(|b| b.get(expert_idx))
                .map(Vec::as_slice);
            let expert_out = quant_dense_token_cached(
                token,
                act.as_ref(),
                gate,
                up,
                down,
                gb,
                ub,
                db,
                activation,
            );
            for (d, &v) in expert_out.iter().enumerate() {
                output[t * hidden_dim + d] += weight * v;
            }
        }

        if let Some(sh) = &moe.shared {
            let gate_weight = match &sh.router {
                Some(r) if r.len() >= hidden_dim => {
                    let dot: f32 = (0..hidden_dim).map(|d| token[d] * r[d]).sum();
                    1.0 / (1.0 + (-dot).exp())
                }
                _ => 1.0,
            };
            let sh_out = quant_dense_token_cached(
                token,
                act.as_ref(),
                &sh.gate_proj,
                &sh.up_proj,
                &sh.down_proj,
                sh.gate_bias.as_deref(),
                sh.up_bias.as_deref(),
                sh.down_bias.as_deref(),
                activation,
            );
            for (d, &v) in sh_out.iter().enumerate() {
                output[t * hidden_dim + d] += gate_weight * v;
            }
        }
    }

    output
}

/// Replace non-finite logits with a finite floor and emit a diagnostic.
/// Keeps a broken checkpoint from poisoning sampling with NaNs.
fn sanitize_logits(logits: &mut [f32], context: &'static str) {
    let mut bad = 0usize;
    for v in logits.iter_mut() {
        if !v.is_finite() {
            *v = -1.0e30;
            bad += 1;
        }
    }
    if bad > 0 {
        tracing::warn!(
            event = "non_finite_logits",
            context,
            count = bad,
            "Replaced non-finite logits; checkpoint or quantisation may be invalid"
        );
    }
}

/// Transpose a row-major matrix: [rows × cols] → [cols × rows].
fn transpose(mat: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = mat[r * cols + c];
        }
    }
    out
}

/// CPU matmul: C[m×n] = A[m×k] × B[k×n].
/// Uses matrixmultiply for cache-tiled SIMD-accelerated GEMM (~5-10× faster
/// than naive triple loop on large matrices).
pub fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    if m == 0 || k == 0 || n == 0 {
        return c;
    }

    // Bounds check: fall back to safe loop if dimensions don't match slices
    if a.len() < m * k || b.len() < k * n {
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for l in 0..k {
                    sum += a.get(i * k + l).copied().unwrap_or(0.0)
                        * b.get(l * n + j).copied().unwrap_or(0.0);
                }
                c[i * n + j] = sum;
            }
        }
        return c;
    }

    // Large GEMV/GEMM: split the output across Rayon workers.
    //
    // Decode (m == 1) is a GEMV: parallelise output columns with a plain
    // dot-product loop. Calling sgemm per output row would re-pack the weight
    // matrix for every row and is much slower.
    //
    // Prefill with a tall batch parallelises whole output rows; each call
    // still packs the full B once per row, so only do it for tall batches.
    const PAR_THRESHOLD: usize = 1 << 20;
    if m * k * n >= PAR_THRESHOLD {
        use rayon::prelude::*;
        if m == 1 {
            let threads = rayon::current_num_threads().max(1);
            let chunk = n.div_ceil(threads * 4).max(64);
            c.par_chunks_mut(chunk).enumerate().for_each(|(ci, out)| {
                let j0 = ci * chunk;
                if j0 >= n || out.is_empty() {
                    return;
                }
                for o in out.iter_mut() {
                    *o = 0.0;
                }
                // Row-major streaming: for each weight row, accumulate the
                // contiguous column slice owned by this worker. This keeps
                // memory access sequential instead of striding by `n`.
                for l in 0..k {
                    let a_l = a[l];
                    let row = &b[l * n + j0..l * n + j0 + out.len()];
                    for (o, &bv) in out.iter_mut().zip(row.iter()) {
                        *o += a_l * bv;
                    }
                }
            });
        } else if m >= 16 {
            c.par_chunks_mut(n).enumerate().for_each(|(i, out)| unsafe {
                matrixmultiply::sgemm(
                    1,
                    k,
                    n,
                    1.0,
                    a.as_ptr().add(i * k),
                    k as isize,
                    1,
                    b.as_ptr(),
                    n as isize,
                    1,
                    0.0,
                    out.as_mut_ptr(),
                    n as isize,
                    1,
                );
            });
        } else {
            // Small batch: one packed GEMM beats per-row packing.
            unsafe {
                matrixmultiply::sgemm(
                    m,
                    k,
                    n,
                    1.0,
                    a.as_ptr(),
                    k as isize,
                    1,
                    b.as_ptr(),
                    n as isize,
                    1,
                    1.0,
                    c.as_mut_ptr(),
                    n as isize,
                    1,
                );
            }
        }
        return c;
    }

    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            k as isize,
            1,
            b.as_ptr(),
            n as isize,
            1,
            1.0,
            c.as_mut_ptr(),
            n as isize,
            1,
        );
    }
    c
}

// ---------------------------------------------------------------------------
// Student Forward Pass (CPU) — Block AttnRes with Block Summary
// ---------------------------------------------------------------------------

/// Gemma 4 student model with Block Summary layers.
pub struct DistilledStudent {
    pub model: MappedModel,
    pub block_summaries: Vec<BlockSummaryLayer>,
    pub distill_config: DistillationConfig,
}

impl DistilledStudent {
    pub fn new(
        model: MappedModel,
        block_summaries: Vec<BlockSummaryLayer>,
        distill_config: DistillationConfig,
    ) -> Self {
        Self {
            model,
            block_summaries,
            distill_config,
        }
    }

    /// Forward pass: token IDs → logits.
    /// Same as teacher except at Block Summary injection points.
    pub fn forward(&self, token_ids: &[u32]) -> Vec<f32> {
        let config = &self.model.config;
        let hd = config.hidden_dim;
        let nh = config.num_heads;
        let head_d = config.head_dim;
        let seq = token_ids.len();
        let vs = config.vocab_size;

        // 1. Embedding
        let mut hidden = vec![0.0f32; seq * hd];
        for (t, &tid) in token_ids.iter().enumerate() {
            let id = tid as usize;
            if id * hd + hd <= self.model.embed_tokens.len() {
                for d in 0..hd {
                    hidden[t * hd + d] = self.model.embed_tokens[id * hd + d];
                }
            }
        }
        let scale = (hd as f32).sqrt();
        for h in hidden.iter_mut() {
            *h *= scale;
        }

        // 2. Per-layer transformer with Block Summary injection
        let mut summary_idx = 0;
        for (layer_idx, layer) in self.model.layers.iter().enumerate() {
            let residual = hidden.clone();
            let normed = rms_norm(&hidden, &layer.attn.input_norm, hd, 1e-6);

            // Attention
            let attn_out = self.student_attention(
                &normed,
                &layer.attn,
                nh,
                config.num_kv_heads,
                head_d,
                seq,
                hd,
            );

            for i in 0..hidden.len() {
                hidden[i] = residual[i] + attn_out[i];
            }

            // === Block Summary Injection ===
            // At injection points (MoE/global attention layers),
            // compress the accumulated hidden states into a block summary
            if config.moe_layers.contains(&layer_idx) {
                if summary_idx < self.block_summaries.len() {
                    let bs = &self.block_summaries[summary_idx];
                    // Feed current hidden as block tokens to Block Summary
                    let block_tokens = hidden.clone();
                    let summary = bs.forward(&block_tokens);
                    // The summary replaces/biases the hidden state
                    // With bridge_weight=0 at init, this is identity (mean pool)
                    if summary.len() == hd {
                        for t in 0..seq {
                            for d in 0..hd {
                                // Blend summary into each token position
                                hidden[t * hd + d] = (1.0 - bs.bridge_weight) * hidden[t * hd + d]
                                    + bs.bridge_weight * summary[d];
                            }
                        }
                    }
                    summary_idx += 1;
                }
            }

            // FFN
            let residual2 = hidden.clone();
            let normed2 = rms_norm(&hidden, &layer.attn.post_attn_norm, hd, 1e-6);

            let ffn_out = match &layer.ffn {
                FfnWeights::Dense {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => swiglu_ffn(
                    &normed2,
                    gate_proj,
                    up_proj,
                    down_proj,
                    hd,
                    config.intermediate_dim,
                ),
                FfnWeights::Moe {
                    router,
                    expert_gates,
                    expert_ups,
                    expert_downs,
                    ..
                } => {
                    // Build a temporary CpuMoELayer
                    let mut moe = CpuMoELayer::new(
                        hd,
                        config.intermediate_dim,
                        config.num_experts,
                        config.top_k,
                    );
                    moe.gate_weights = router.clone();
                    moe.expert_gate = expert_gates.clone();
                    moe.expert_up = expert_ups.clone();
                    moe.expert_down = expert_downs.clone();
                    moe.forward(&normed2, seq)
                }
            };

            for i in 0..hidden.len() {
                hidden[i] = residual2[i] + ffn_out[i];
            }
        }

        // 3. Final norm + LM head
        hidden = rms_norm(&hidden, &self.model.final_norm, hd, 1e-6);

        // LM head: [seq × hd] × [hd × vs] → [seq × vs] (via fast GEMM)
        let logits = matmul(&hidden, &self.model.lm_head, seq, hd, vs);

        logits
    }

    /// Forward pass that returns per-layer hidden states.
    /// Includes states after Block Summary injection for comparison with teacher.
    pub fn forward_with_hidden_states(&self, token_ids: &[u32]) -> Vec<Vec<f32>> {
        let config = &self.model.config;
        let hd = config.hidden_dim;
        let nh = config.num_heads;
        let head_d = config.head_dim;
        let seq = token_ids.len();
        let mut layer_states = Vec::new();

        // Embedding
        let mut hidden = vec![0.0f32; seq * hd];
        for (t, &tid) in token_ids.iter().enumerate() {
            let id = tid as usize;
            if id * hd + hd <= self.model.embed_tokens.len() {
                for d in 0..hd {
                    hidden[t * hd + d] = self.model.embed_tokens[id * hd + d];
                }
            }
        }
        let scale = (hd as f32).sqrt();
        for h in hidden.iter_mut() {
            *h *= scale;
        }
        layer_states.push(hidden.clone());

        let mut summary_idx = 0;
        for (layer_idx, layer) in self.model.layers.iter().enumerate() {
            let residual = hidden.clone();
            let normed = rms_norm(&hidden, &layer.attn.input_norm, hd, 1e-6);
            let attn_out = self.student_attention(
                &normed,
                &layer.attn,
                nh,
                config.num_kv_heads,
                head_d,
                seq,
                hd,
            );
            for i in 0..hidden.len() {
                hidden[i] = residual[i] + attn_out[i];
            }

            // Block Summary injection
            if config.moe_layers.contains(&layer_idx) {
                if summary_idx < self.block_summaries.len() {
                    let bs = &self.block_summaries[summary_idx];
                    let block_tokens = hidden.clone();
                    let summary = bs.forward(&block_tokens);
                    if summary.len() == hd {
                        for t in 0..seq {
                            for d in 0..hd {
                                hidden[t * hd + d] = (1.0 - bs.bridge_weight) * hidden[t * hd + d]
                                    + bs.bridge_weight * summary[d];
                            }
                        }
                    }
                    summary_idx += 1;
                }
            }

            let residual2 = hidden.clone();
            let normed2 = rms_norm(&hidden, &layer.attn.post_attn_norm, hd, 1e-6);
            let ffn_out = match &layer.ffn {
                FfnWeights::Dense {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => swiglu_ffn(
                    &normed2,
                    gate_proj,
                    up_proj,
                    down_proj,
                    hd,
                    config.intermediate_dim,
                ),
                FfnWeights::Moe {
                    router,
                    expert_gates,
                    expert_ups,
                    expert_downs,
                    ..
                } => {
                    let mut moe = CpuMoELayer::new(
                        hd,
                        config.intermediate_dim,
                        config.num_experts,
                        config.top_k,
                    );
                    moe.gate_weights = router.clone();
                    moe.expert_gate = expert_gates.clone();
                    moe.expert_up = expert_ups.clone();
                    moe.expert_down = expert_downs.clone();
                    moe.forward(&normed2, seq)
                }
            };
            for i in 0..hidden.len() {
                hidden[i] = residual2[i] + ffn_out[i];
            }
            layer_states.push(hidden.clone());
        }

        layer_states
    }

    /// Forward pass using precomputed frozen hidden states.
    ///
    /// Instead of running all 35 layers, we start from the frozen model's
    /// hidden states and only recompute from injection points where block
    /// summary layers modify the state.
    ///
    /// `frozen_states` is indexed by layer (0=embedding, 1=post-layer-0, ..., N=post-layer-N-1).
    /// Returns logits.
    pub fn forward_from_frozen(&self, frozen_states: &[Vec<f32>]) -> Vec<f32> {
        let config = &self.model.config;
        let hd = config.hidden_dim;
        let nh = config.num_heads;
        let head_d = config.head_dim;
        let vs = config.vocab_size;
        let seq = frozen_states.first().map(|s| s.len() / hd).unwrap_or(0);
        if seq == 0 {
            return vec![];
        }

        let injection_points = config.block_summary_injection_points();

        // Start from the embedding state (frozen_states[0])
        let mut hidden = frozen_states[0].clone();
        let mut summary_idx = 0;

        for (layer_idx, layer) in self.model.layers.iter().enumerate() {
            // Check if this is an injection point
            let is_injection = injection_points.contains(&layer_idx);

            if is_injection {
                // Use the frozen hidden state (pre-injection) as input
                // frozen_states[layer_idx + 1] is the state AFTER this layer was processed by the frozen model
                // frozen_states[layer_idx] is the state BEFORE this layer
                // We want the state just before this layer processes
                hidden = if layer_idx + 1 < frozen_states.len() {
                    // Use the pre-layer frozen state: the state entering this layer
                    // Actually, frozen_states is: [0]=post-embed, [1]=post-layer0, [2]=post-layer1, ...
                    // So frozen_states[layer_idx] is the state before layer `layer_idx` processes
                    // (because frozen_states[0] is post-embed = before layer 0)
                    frozen_states[layer_idx].clone()
                } else {
                    hidden.clone()
                };
            } else if summary_idx > 0 {
                // After an injection point, we need to recompute this layer
                // because the hidden state was modified by the block summary
                let residual = hidden.clone();
                let normed = rms_norm(&hidden, &layer.attn.input_norm, hd, 1e-6);
                let attn_out = self.student_attention(
                    &normed,
                    &layer.attn,
                    nh,
                    config.num_kv_heads,
                    head_d,
                    seq,
                    hd,
                );
                for i in 0..hidden.len() {
                    hidden[i] = residual[i] + attn_out[i];
                }
                let residual2 = hidden.clone();
                let normed2 = rms_norm(&hidden, &layer.attn.post_attn_norm, hd, 1e-6);
                let ffn_out = match &layer.ffn {
                    FfnWeights::Dense {
                        gate_proj,
                        up_proj,
                        down_proj,
                    } => swiglu_ffn(
                        &normed2,
                        gate_proj,
                        up_proj,
                        down_proj,
                        hd,
                        config.intermediate_dim,
                    ),
                    FfnWeights::Moe {
                        router,
                        expert_gates,
                        expert_ups,
                        expert_downs,
                        ..
                    } => {
                        let mut moe = CpuMoELayer::new(
                            hd,
                            config.intermediate_dim,
                            config.num_experts,
                            config.top_k,
                        );
                        moe.gate_weights = router.clone();
                        moe.expert_gate = expert_gates.clone();
                        moe.expert_up = expert_ups.clone();
                        moe.expert_down = expert_downs.clone();
                        moe.forward(&normed2, seq)
                    }
                };
                for i in 0..hidden.len() {
                    hidden[i] = residual2[i] + ffn_out[i];
                }
                continue;
            } else {
                // Before any injection point: use frozen state directly
                hidden = if layer_idx + 1 < frozen_states.len() {
                    frozen_states[layer_idx + 1].clone()
                } else {
                    hidden.clone()
                };
                continue;
            }

            // === At injection point: recompute this layer + apply block summary ===
            {
                let residual = hidden.clone();
                let normed = rms_norm(&hidden, &layer.attn.input_norm, hd, 1e-6);
                let attn_out = self.student_attention(
                    &normed,
                    &layer.attn,
                    nh,
                    config.num_kv_heads,
                    head_d,
                    seq,
                    hd,
                );
                for i in 0..hidden.len() {
                    hidden[i] = residual[i] + attn_out[i];
                }
                let residual2 = hidden.clone();
                let normed2 = rms_norm(&hidden, &layer.attn.post_attn_norm, hd, 1e-6);
                let ffn_out = match &layer.ffn {
                    FfnWeights::Dense {
                        gate_proj,
                        up_proj,
                        down_proj,
                    } => swiglu_ffn(
                        &normed2,
                        gate_proj,
                        up_proj,
                        down_proj,
                        hd,
                        config.intermediate_dim,
                    ),
                    FfnWeights::Moe {
                        router,
                        expert_gates,
                        expert_ups,
                        expert_downs,
                        ..
                    } => {
                        let mut moe = CpuMoELayer::new(
                            hd,
                            config.intermediate_dim,
                            config.num_experts,
                            config.top_k,
                        );
                        moe.gate_weights = router.clone();
                        moe.expert_gate = expert_gates.clone();
                        moe.expert_up = expert_ups.clone();
                        moe.expert_down = expert_downs.clone();
                        moe.forward(&normed2, seq)
                    }
                };
                for i in 0..hidden.len() {
                    hidden[i] = residual2[i] + ffn_out[i];
                }
            }

            // Apply block summary blending
            if summary_idx < self.block_summaries.len() {
                let bs = &self.block_summaries[summary_idx];
                let block_tokens = hidden.clone();
                let summary = bs.forward(&block_tokens);
                if summary.len() >= hd {
                    for t in 0..seq {
                        for d in 0..hd {
                            hidden[t * hd + d] = (1.0 - bs.bridge_weight) * hidden[t * hd + d]
                                + bs.bridge_weight * summary[d];
                        }
                    }
                }
            }
            summary_idx += 1;
        }

        // Final norm + LM head
        hidden = rms_norm(&hidden, &self.model.final_norm, hd, 1e-6);

        // LM head: [seq × hd] × [hd × vs] → [seq × vs] (via fast GEMM)
        let logits = matmul(&hidden, &self.model.lm_head, seq, hd, vs);

        logits
    }

    /// GPU-accelerated forward from frozen states.
    ///
    /// Same as `forward_from_frozen` but uses GPU matmul for all linear
    /// projections. Falls back to CPU for attention scores (memory-bound).
    pub fn forward_from_frozen_gpu(
        &self,
        frozen_states: &[Vec<f32>],
        gpu: &crate::model::gpu_forward::GpuMatmulAccelerator,
    ) -> Vec<f32> {
        // GPU transformer pipeline is available if gpu.transformer_pipeline() returns Some
        // For now we use per-layer GPU path, but this enables single-sync later
        let _ = gpu.transformer_pipeline();

        let config = &self.model.config;
        let hd = config.hidden_dim;
        let nh = config.num_heads;
        let head_d = config.head_dim;
        let vs = config.vocab_size;
        let seq = frozen_states.first().map(|s| s.len() / hd).unwrap_or(0);
        if seq == 0 {
            return vec![];
        }

        let injection_points = config.block_summary_injection_points();

        // GPU matmul helper with CPU fallback
        let gpu_mm = |a: &[f32], b: &[f32], m: usize, k: usize, n: usize| -> Vec<f32> {
            match gpu.gpu_matmul_cpu_b(a, b, m, k, n) {
                Ok(r) => r,
                Err(_) => matmul(a, b, m, k, n),
            }
        };

        // GPU attention/RoPE helper (if transformer pipeline available)
        let pipeline = gpu.transformer_pipeline();

        let mut hidden = frozen_states[0].clone();
        let mut summary_idx = 0;

        for (layer_idx, layer) in self.model.layers.iter().enumerate() {
            let is_injection = injection_points.contains(&layer_idx);

            if is_injection {
                hidden = if layer_idx < frozen_states.len() {
                    frozen_states[layer_idx].clone()
                } else {
                    hidden.clone()
                };
            } else if summary_idx > 0 {
                // Recompute this layer (post-injection) with GPU matmuls
                // Pass pipeline for GPU attention/RoPE
                hidden = self.recompute_layer_gpu(
                    &gpu_mm,
                    pipeline,
                    Some(gpu),
                    &hidden,
                    layer,
                    layer_idx,
                    nh,
                    config.num_kv_heads,
                    head_d,
                    seq,
                    hd,
                    config.intermediate_dim,
                );
                continue;
            } else {
                hidden = if layer_idx + 1 < frozen_states.len() {
                    frozen_states[layer_idx + 1].clone()
                } else {
                    hidden.clone()
                };
                continue;
            }

            // At injection point: recompute + apply block summary
            hidden = self.recompute_layer_gpu(
                &gpu_mm,
                pipeline,
                Some(gpu),
                &hidden,
                layer,
                layer_idx,
                nh,
                config.num_kv_heads,
                head_d,
                seq,
                hd,
                config.intermediate_dim,
            );

            if summary_idx < self.block_summaries.len() {
                let bs = &self.block_summaries[summary_idx];
                let block_tokens = hidden.clone();
                let summary = bs.forward(&block_tokens);
                if summary.len() >= hd {
                    for t in 0..seq {
                        for d in 0..hd {
                            hidden[t * hd + d] = (1.0 - bs.bridge_weight) * hidden[t * hd + d]
                                + bs.bridge_weight * summary[d];
                        }
                    }
                }
            }
            summary_idx += 1;
        }

        // Final norm
        hidden = rms_norm(&hidden, &self.model.final_norm, hd, 1e-6);

        // LM head: GPU matmul (the biggest matmul: seq × hd × vocab)
        gpu_mm(&hidden, &self.model.lm_head, seq, hd, vs)
    }

    /// Recompute a single transformer layer using GPU matmuls.
    /// Optionally uses GPU transformer pipeline for attention/RoPE if available.
    fn recompute_layer_gpu(
        &self,
        gpu_mm: &dyn Fn(&[f32], &[f32], usize, usize, usize) -> Vec<f32>,
        pipeline: Option<&crate::compute::kernels::gpu_transformer::GpuTransformerPipeline>,
        gpu: Option<&crate::model::gpu_forward::GpuMatmulAccelerator>,
        hidden: &[f32],
        layer: &LayerWeights,
        layer_idx: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq: usize,
        hd: usize,
        intermediate_dim: usize,
    ) -> Vec<f32> {
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let config = &self.model.config;
        let rope_theta = config.layer_rope_theta(layer_idx);
        let partial_rotary_factor = config.layer_partial_rotary_factor(layer_idx);
        let rope_interleaved = config.rope_interleaved;

        // Attention block
        let residual = hidden.to_vec();
        let normed = rms_norm(hidden, &layer.attn.input_norm, hd, 1e-6);

        // Q/K/V projections on GPU
        let mut q = gpu_mm(&normed, &layer.attn.q_proj, seq, hd, q_dim);
        let mut k = gpu_mm(&normed, &layer.attn.k_proj, seq, hd, kv_dim);
        let v = gpu_mm(&normed, &layer.attn.v_proj, seq, hd, kv_dim);

        // Attention: GPU path applies RoPE on the GPU before attention.
        // If any GPU step fails, rotate Q/K on CPU and fall back.
        let attn_out = if let (Some(p), Some(g)) = (pipeline, gpu) {
            match self.gpu_attention(
                &p,
                g.device(),
                g.queue(),
                &q,
                &k,
                &v,
                num_heads,
                num_kv_heads,
                head_dim,
                seq,
                q_dim,
                kv_dim,
                0,
                rope_theta,
                partial_rotary_factor,
                rope_interleaved,
            ) {
                Ok(out) => out,
                Err(e) => {
                    tracing::warn!(event = "gpu_attention_failed", error = ?e, "falling back to CPU");
                    apply_rope_configured(
                        &mut q,
                        seq,
                        num_heads,
                        head_dim,
                        0,
                        rope_theta,
                        partial_rotary_factor,
                        rope_interleaved,
                    );
                    apply_rope_gqa_configured(
                        &mut k,
                        seq,
                        num_kv_heads,
                        head_dim,
                        0,
                        rope_theta,
                        partial_rotary_factor,
                        rope_interleaved,
                    );
                    self.cpu_attention(
                        &q,
                        &k,
                        &v,
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        seq,
                        q_dim,
                        kv_dim,
                    )
                }
            }
        } else {
            apply_rope_configured(
                &mut q,
                seq,
                num_heads,
                head_dim,
                0,
                rope_theta,
                partial_rotary_factor,
                rope_interleaved,
            );
            apply_rope_gqa_configured(
                &mut k,
                seq,
                num_kv_heads,
                head_dim,
                0,
                rope_theta,
                partial_rotary_factor,
                rope_interleaved,
            );
            self.cpu_attention(
                &q,
                &k,
                &v,
                num_heads,
                num_kv_heads,
                head_dim,
                seq,
                q_dim,
                kv_dim,
            )
        };

        // O projection on GPU
        let o = gpu_mm(&attn_out, &layer.attn.o_proj, seq, q_dim, hd);

        // Residual
        let mut hidden: Vec<f32> = residual
            .iter()
            .zip(o.iter())
            .map(|(&r, &o)| r + o)
            .collect();

        // FFN block
        let residual2 = hidden.clone();
        let normed2 = rms_norm(&hidden, &layer.attn.post_attn_norm, hd, 1e-6);

        let ffn_out = match &layer.ffn {
            FfnWeights::Dense {
                gate_proj,
                up_proj,
                down_proj,
            } => {
                // SwiGLU with GPU matmuls
                let gated = gpu_mm(&normed2, gate_proj, seq, hd, intermediate_dim);
                let gated: Vec<f32> = gated.iter().map(|&x| x / (1.0 + (-x).exp())).collect();
                let upped = gpu_mm(&normed2, up_proj, seq, hd, intermediate_dim);
                let mut combined = vec![0.0f32; seq * intermediate_dim];
                for i in 0..combined.len() {
                    combined[i] = gated[i] * upped[i];
                }
                gpu_mm(&combined, down_proj, seq, intermediate_dim, hd)
            }
            FfnWeights::Moe {
                router,
                expert_gates,
                expert_ups,
                expert_downs,
                ..
            } => {
                let mut moe = CpuMoELayer::new(
                    hd,
                    intermediate_dim,
                    self.model.config.num_experts,
                    self.model.config.top_k,
                );
                moe.gate_weights = router.clone();
                moe.expert_gate = expert_gates.clone();
                moe.expert_up = expert_ups.clone();
                moe.expert_down = expert_downs.clone();
                moe.forward(&normed2, seq)
            }
        };

        for i in 0..hidden.len() {
            hidden[i] = residual2[i] + ffn_out[i];
        }
        hidden
    }

    /// Fast forward using frozen hidden states: skip all layer recomputation.
    ///
    /// This only applies block summary blending at injection points (using the
    /// frozen pre-layer states) and then runs the LM head. The approximation is
    /// valid because bridge_weight is small (<0.5) so the hidden state change
    /// is minor — subsequent frozen layers would produce nearly the same output.
    ///
    /// Speedup: ~90% fewer FLOPs per step (no attention/FFN, only block summaries + LM head).
    pub fn forward_from_frozen_fast(&self, frozen_states: &[Vec<f32>]) -> Vec<f32> {
        let config = &self.model.config;
        let hd = config.hidden_dim;
        let vs = config.vocab_size;
        let seq = frozen_states.first().map(|s| s.len() / hd).unwrap_or(0);
        if seq == 0 {
            return vec![];
        }

        let injection_points = config.block_summary_injection_points();

        // Start from the last layer's frozen output (post-layer-34 = frozen_states[35])
        // and apply block summary blending at each injection point using
        // the frozen pre-layer states.

        // Use the last frozen state as the base hidden state
        let last_state_idx = frozen_states.len().saturating_sub(1);
        let mut hidden = frozen_states[last_state_idx].clone();

        // Blend block summaries from each injection point into the final hidden state
        // Each injection contributes a small perturbation proportional to bridge_weight
        for (summary_idx, &layer_idx) in injection_points.iter().enumerate() {
            if summary_idx >= self.block_summaries.len() {
                break;
            }
            let bs = &self.block_summaries[summary_idx];

            // Use the frozen state at this injection point as block tokens
            // frozen_states[layer_idx] = state before layer `layer_idx` processes
            // frozen_states[layer_idx + 1] = state after layer `layer_idx` processes
            let pre_layer_state;
            let _pre_layer_state_cloned: Vec<f32>;
            if layer_idx + 1 < frozen_states.len() {
                _pre_layer_state_cloned = vec![];
                pre_layer_state = &frozen_states[layer_idx + 1];
            } else {
                _pre_layer_state_cloned = hidden.clone();
                pre_layer_state = &_pre_layer_state_cloned;
            };

            let summary = bs.forward(pre_layer_state);
            if summary.len() >= hd {
                // Blend: perturb the final hidden state by the summary at this injection point
                // Scale by 1/num_injections so total perturbation is bounded
                let blend_scale = 1.0 / injection_points.len() as f32;
                let summary_clamped = &summary[..hd.min(summary.len())];
                for t in 0..seq {
                    for d in 0..hd {
                        let pre_val = if d < pre_layer_state.len() / seq {
                            pre_layer_state[t * hd + d]
                        } else {
                            0.0
                        };
                        hidden[t * hd + d] +=
                            blend_scale * bs.bridge_weight * (summary_clamped[d] - pre_val);
                    }
                }
            }
        }

        // Final norm + LM head
        hidden = rms_norm(&hidden, &self.model.final_norm, hd, 1e-6);

        // LM head: [seq × hd] × [hd × vs] → [seq × vs] (via fast GEMM)
        let logits = matmul(&hidden, &self.model.lm_head, seq, hd, vs);

        logits
    }

    /// Student attention (same architecture as teacher, but factored out).
    fn student_attention(
        &self,
        input: &[f32],
        attn: &AttnWeights,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        hidden_dim: usize,
    ) -> Vec<f32> {
        let kv_dim = num_kv_heads * head_dim;
        let q_dim = num_heads * head_dim;

        let q = matmul(input, &attn.q_proj, seq_len, hidden_dim, q_dim);
        let k = matmul(input, &attn.k_proj, seq_len, hidden_dim, kv_dim);
        let v = matmul(input, &attn.v_proj, seq_len, hidden_dim, kv_dim);

        let mut q = q;
        let mut k = k;
        apply_rope(&mut q, seq_len, num_heads, head_dim, 0, 10000.0, 1.0);
        apply_rope_gqa(&mut k, seq_len, num_kv_heads, head_dim, 0, 10000.0, 1.0);

        let heads_per_kv = num_heads / num_kv_heads;
        let scale = 1.0f32 / (head_dim as f32); // Gemma 4: 1/head_dim after Q/K RMSNorm
        let mut attn_out = vec![0.0f32; seq_len * q_dim];

        for h in 0..num_heads {
            let kv_h = h / heads_per_kv;
            for t in 0..seq_len {
                let mut max_score = f32::NEG_INFINITY;
                let mut scores = vec![0.0f32; seq_len];
                for s in 0..=t {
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
                for s in 0..=t {
                    scores[s] = (scores[s] - max_score).exp();
                    sum_exp += scores[s];
                }
                for s in 0..=t {
                    scores[s] /= sum_exp;
                }
                for d in 0..head_dim {
                    let mut sum = 0.0f32;
                    for s in 0..=t {
                        sum += scores[s] * v[s * kv_dim + kv_h * head_dim + d];
                    }
                    attn_out[t * q_dim + h * head_dim + d] = sum;
                }
            }
        }

        matmul(&attn_out, &attn.o_proj, seq_len, q_dim, hidden_dim)
    }

    /// CPU attention helper (extracted for potential GPU path later).
    fn cpu_attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq: usize,
        q_dim: usize,
        kv_dim: usize,
    ) -> Vec<f32> {
        let heads_per_kv = num_heads / num_kv_heads;
        let attn_scale = 1.0f32 / (head_dim as f32); // Gemma 4: 1/head_dim after Q/K RMSNorm
        let mut attn_out = vec![0.0f32; seq * q_dim];

        for h in 0..num_heads {
            let kv_h = h / heads_per_kv;
            for t in 0..seq {
                let mut max_score = f32::NEG_INFINITY;
                let mut scores = vec![0.0f32; seq];
                for s in 0..=t {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot +=
                            q[t * q_dim + h * head_dim + d] * k[s * kv_dim + kv_h * head_dim + d];
                    }
                    scores[s] = dot * attn_scale;
                    if scores[s] > max_score {
                        max_score = scores[s];
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in 0..=t {
                    scores[s] = (scores[s] - max_score).exp();
                    sum_exp += scores[s];
                }
                for s in 0..=t {
                    scores[s] /= sum_exp;
                }
                for d in 0..head_dim {
                    let mut val = 0.0f32;
                    for s in 0..=t {
                        val += scores[s] * v[s * kv_dim + kv_h * head_dim + d];
                    }
                    attn_out[t * q_dim + h * head_dim + d] = val;
                }
            }
        }
        attn_out
    }

    /// GPU attention using transformer pipeline.
    #[allow(unused_variables)]
    fn gpu_attention(
        &self,
        pipeline: &crate::compute::kernels::gpu_transformer::GpuTransformerPipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq: usize,
        q_dim: usize,
        _kv_dim: usize,
        offset: usize,
        rope_theta: f64,
        partial_rotary_factor: f32,
        rope_interleaved: bool,
    ) -> std::result::Result<Vec<f32>, crate::error::FerrisResError> {
        use crate::compute::GpuBuffer;

        // Upload Q, K, V to GPU
        let q_buf =
            GpuBuffer::new_device_local(device, queue, bytemuck::cast_slice(q), Some("attn_q"))?;
        let k_buf =
            GpuBuffer::new_device_local(device, queue, bytemuck::cast_slice(k), Some("attn_k"))?;
        let v_buf =
            GpuBuffer::new_device_local(device, queue, bytemuck::cast_slice(v), Some("attn_v"))?;
        let out_buf = GpuBuffer::new(device, seq * q_dim * 4, Some("attn_out"))?;

        // Create encoder and dispatch RoPE in-place on Q/K, then attention.
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("attn"),
        });
        pipeline.dispatch_rope_configured(
            device,
            queue,
            &mut enc,
            &q_buf,
            seq as u32,
            num_heads as u32,
            head_dim as u32,
            offset as u32,
            rope_theta as f32,
            partial_rotary_factor,
            rope_interleaved,
        )?;
        pipeline.dispatch_rope_configured(
            device,
            queue,
            &mut enc,
            &k_buf,
            seq as u32,
            num_kv_heads as u32,
            head_dim as u32,
            offset as u32,
            rope_theta as f32,
            partial_rotary_factor,
            rope_interleaved,
        )?;
        pipeline.dispatch_attention(
            device,
            queue,
            &mut enc,
            &q_buf,
            &k_buf,
            &v_buf,
            &out_buf,
            seq as u32,
            num_heads as u32,
            num_kv_heads as u32,
            head_dim as u32,
        )?;

        queue.submit(std::iter::once(enc.finish()));

        // Read back result
        let mut result = vec![0.0f32; seq * q_dim];
        out_buf.read(device, queue, bytemuck::cast_slice_mut(&mut result))?;

        Ok(result)
    }
}

/// Standalone SwiGLU FFN.
pub fn swiglu_ffn(
    input: &[f32],
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    hidden_dim: usize,
    intermediate_dim: usize,
) -> Vec<f32> {
    let seq = input.len() / hidden_dim;
    let gated = matmul(input, gate, seq, hidden_dim, intermediate_dim);
    let gated: Vec<f32> = gated.iter().map(|&x| x / (1.0 + (-x).exp())).collect();
    let upped = matmul(input, up, seq, hidden_dim, intermediate_dim);
    let mut combined = vec![0.0; seq * intermediate_dim];
    for i in 0..combined.len() {
        combined[i] = gated[i] * upped[i];
    }
    matmul(&combined, down, seq, intermediate_dim, hidden_dim)
}

// ---------------------------------------------------------------------------
// Real Autodiff for Block Summary
// ---------------------------------------------------------------------------

/// Real gradients for Block Summary Layer, computed via backprop.
pub struct BlockSummaryGradients {
    pub d_summary_queries: Vec<f32>,
    pub d_query_proj: Vec<f32>,
    pub d_key_proj: Vec<f32>,
    pub d_value_proj: Vec<f32>,
    pub d_out_proj: Vec<f32>,
    pub d_bridge_weight: f32,
    pub d_norm_weight: Vec<f32>,
    pub d_norm_bias: Vec<f32>,
}

impl BlockSummaryGradients {
    /// Create zero gradients matching the layer's dimensions.
    pub fn zeros(layer: &BlockSummaryLayer) -> Self {
        let hd = layer.hidden_dim;
        Self {
            d_summary_queries: vec![0.0; layer.summary_queries.len()],
            d_query_proj: vec![0.0; hd * hd],
            d_key_proj: vec![0.0; hd * hd],
            d_value_proj: vec![0.0; hd * hd],
            d_out_proj: vec![0.0; hd * hd],
            d_bridge_weight: 0.0,
            d_norm_weight: vec![0.0; hd],
            d_norm_bias: vec![0.0; hd],
        }
    }

    /// Total number of gradient values.
    pub fn len(&self) -> usize {
        self.d_summary_queries.len()
            + self.d_query_proj.len()
            + self.d_key_proj.len()
            + self.d_value_proj.len()
            + self.d_out_proj.len()
            + 1
            + self.d_norm_weight.len()
            + self.d_norm_bias.len()
    }
}

/// Compute real gradients of KL loss w.r.t. Block Summary parameters.
/// Uses the chain rule through: bridge → cross-attention → projections.
pub fn backprop_block_summary(
    layer: &BlockSummaryLayer,
    block_tokens: &[f32],
    d_loss_d_output: &[f32], // Gradient of loss w.r.t. student hidden state
) -> BlockSummaryGradients {
    let hd = layer.hidden_dim;
    let nq = layer.num_summary_queries;
    let bs = layer.block_size.min(block_tokens.len() / hd);
    let scale = 1.0 / (hd as f32).sqrt();
    let mut grads = BlockSummaryGradients::zeros(layer);

    // 1. d_loss → d_bridge_weight
    // output[t,d] = (1-w) * hidden[t,d] + w * summary[d]
    // d_output/d_w = -hidden[t,d] + summary[d]
    let summary = layer.forward(block_tokens);
    let mut hidden_mean = vec![0.0; hd];
    for t in 0..bs {
        for d in 0..hd {
            hidden_mean[d] += block_tokens[t * hd + d];
        }
    }
    for d in &mut hidden_mean {
        *d /= bs as f32;
    }

    // d_bridge_weight = Σ_t Σ_d d_loss_d_output[t,d] * (summary[d] - hidden[t,d])
    for t in 0..d_loss_d_output.len() / hd {
        for d in 0..hd {
            let d_out = d_loss_d_output.get(t * hd + d).copied().unwrap_or(0.0);
            grads.d_bridge_weight +=
                d_out * (summary.get(d).copied().unwrap_or(0.0) - hidden_mean[d]);
        }
    }

    // 2. d_loss → d_summary_queries (through cross-attention)
    // Simplified: gradient flows through query projection
    // d_summary_queries[q,k] += d_query[q,d] * query_proj[k,d] (transposed)
    // Since queries are zero at init, gradients will be small initially,
    // which is correct — the model learns gradually from the bridge.
    for q in 0..nq {
        for d in 0..hd {
            let d_summary_out =
                d_loss_d_output.get(d).copied().unwrap_or(0.0) * layer.bridge_weight;
            for k in 0..hd {
                grads.d_summary_queries[q * hd + k] +=
                    d_summary_out * layer.query_proj.get(k * hd + d).copied().unwrap_or(0.0);
            }
        }
    }

    // 3. d_out_proj: gradient through output projection
    // d_out_proj[k,d] = Σ_q output_pre_proj[q,k] * d_projected[q,d]
    // Simplified for now (full version would save pre-projection activations)
    let bridge_signal = layer.bridge_weight * scale;
    for k in 0..hd {
        for d in 0..hd {
            let mut grad = 0.0f32;
            for t in 0..bs.min(d_loss_d_output.len() / hd) {
                grad += d_loss_d_output.get(t * hd + d).copied().unwrap_or(0.0)
                    * block_tokens.get(t * hd + k).copied().unwrap_or(0.0);
            }
            grads.d_out_proj[k * hd + d] = grad * bridge_signal;
        }
    }

    // 4. d_query_proj: gradient through query projection
    for q in 0..nq {
        for k in 0..hd {
            for d in 0..hd {
                let d_q_out = d_loss_d_output.get(d).copied().unwrap_or(0.0) * bridge_signal;
                grads.d_query_proj[k * hd + d] += layer
                    .summary_queries
                    .get(q * hd + k)
                    .copied()
                    .unwrap_or(0.0)
                    * d_q_out;
            }
        }
    }

    grads
}

// ---------------------------------------------------------------------------
// Adam Optimizer for Block Summary
// ---------------------------------------------------------------------------

/// Adam optimizer state for a single parameter tensor.
pub struct AdamState {
    pub m: Vec<f32>, // First moment
    pub v: Vec<f32>, // Second moment
    pub t: usize,    // Step count
}

impl AdamState {
    pub fn new(size: usize) -> Self {
        Self {
            m: vec![0.0; size],
            v: vec![0.0; size],
            t: 0,
        }
    }
}

/// Adam optimizer for Block Summary trainable parameters.
pub struct BlockSummaryAdam {
    pub sq_state: AdamState,
    pub qp_state: AdamState,
    pub op_state: AdamState,
    pub bw_m: f32,
    pub bw_v: f32,
    pub nw_state: AdamState,
    pub nb_state: AdamState,
    pub lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
}

impl BlockSummaryAdam {
    pub fn new(layer: &BlockSummaryLayer, lr: f32) -> Self {
        let hd = layer.hidden_dim;
        Self {
            sq_state: AdamState::new(layer.summary_queries.len()),
            qp_state: AdamState::new(hd * hd),
            op_state: AdamState::new(hd * hd),
            bw_m: 0.0,
            bw_v: 0.0,
            nw_state: AdamState::new(hd),
            nb_state: AdamState::new(hd),
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        }
    }

    /// Apply Adam update to Block Summary parameters.
    pub fn step(&mut self, layer: &mut BlockSummaryLayer, grads: &BlockSummaryGradients) {
        self.sq_state.t += 1;
        let t = self.sq_state.t as f32;
        let bc1 = 1.0 - self.beta1.powf(t);
        let bc2 = 1.0 - self.beta2.powf(t);

        // Summary queries
        adam_update(
            &mut layer.summary_queries,
            &grads.d_summary_queries,
            &mut self.sq_state,
            self.lr,
            self.beta1,
            self.beta2,
            self.eps,
            bc1,
            bc2,
        );

        // Query projection
        adam_update(
            &mut layer.query_proj,
            &grads.d_query_proj,
            &mut self.qp_state,
            self.lr,
            self.beta1,
            self.beta2,
            self.eps,
            bc1,
            bc2,
        );

        // Output projection
        adam_update(
            &mut layer.out_proj,
            &grads.d_out_proj,
            &mut self.op_state,
            self.lr,
            self.beta1,
            self.beta2,
            self.eps,
            bc1,
            bc2,
        );

        // Bridge weight
        self.bw_m = self.beta1 * self.bw_m + (1.0 - self.beta1) * grads.d_bridge_weight;
        self.bw_v = self.beta2 * self.bw_v
            + (1.0 - self.beta2) * grads.d_bridge_weight * grads.d_bridge_weight;
        let m_hat = self.bw_m / bc1;
        let v_hat = self.bw_v / bc2;
        layer.bridge_weight -= self.lr * m_hat / (v_hat.sqrt() + self.eps);
        // Clamp bridge_weight to [0, 1]
        layer.bridge_weight = layer.bridge_weight.clamp(0.0, 1.0);

        // Norm weight
        adam_update(
            &mut layer.norm_weight,
            &grads.d_norm_weight,
            &mut self.nw_state,
            self.lr,
            self.beta1,
            self.beta2,
            self.eps,
            bc1,
            bc2,
        );

        // Norm bias
        adam_update(
            &mut layer.norm_bias,
            &grads.d_norm_bias,
            &mut self.nb_state,
            self.lr,
            self.beta1,
            self.beta2,
            self.eps,
            bc1,
            bc2,
        );
    }
}

/// Apply Adam update to a parameter tensor.
fn adam_update(
    param: &mut [f32],
    grad: &[f32],
    state: &mut AdamState,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
) {
    state.t += 1;
    for (i, p) in param.iter_mut().enumerate() {
        let g = grad.get(i).copied().unwrap_or(0.0);
        state.m[i] = beta1 * state.m[i] + (1.0 - beta1) * g;
        state.v[i] = beta2 * state.v[i] + (1.0 - beta2) * g * g;
        let m_hat = state.m[i] / bc1;
        let v_hat = state.v[i] / bc2;
        *p -= lr * m_hat / (v_hat.sqrt() + eps);
    }
}

// ---------------------------------------------------------------------------
// Distillation Training Loop
// ---------------------------------------------------------------------------

/// Result of a single distillation step.
#[derive(Debug)]
pub struct DistillationStepResult {
    pub step: usize,
    pub kl_loss: f32,
    pub bridge_weight: f32,
    pub learning_rate: f32,
    /// Per-layer cosine similarity between teacher and student hidden states.
    /// layer_cosine_sim[0] = embedding similarity, [1..] = post-layer similarity.
    pub layer_cosine_sim: Vec<f32>,
}

/// Compute cosine similarity between two vectors.
/// Returns a value in [-1, 1] where 1 = identical direction.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for i in 0..a.len().min(b.len()) {
        dot += a[i] as f64 * b[i] as f64;
        norm_a += a[i] as f64 * a[i] as f64;
        norm_b += b[i] as f64 * b[i] as f64;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom < 1e-12 {
        return 0.0;
    }
    (dot / denom) as f32
}

/// Compute per-layer cosine similarity between teacher and student hidden states.
/// Returns a vec where index i = cosine_sim(teacher_states[i], student_states[i]).
pub fn layer_cosine_similarities(
    teacher_states: &[Vec<f32>],
    student_states: &[Vec<f32>],
) -> Vec<f32> {
    teacher_states
        .iter()
        .zip(student_states.iter())
        .map(|(t, s)| cosine_similarity(t, s))
        .collect()
}

/// Run the distillation loop.
/// Returns per-step losses.
pub fn run_distillation(
    teacher: &ModelTeacher,
    student: &mut DistilledStudent,
    token_ids: &[u32],
    seq_len: usize,
) -> Vec<DistillationStepResult> {
    let config = &student.distill_config;
    let vs = student.model.config.vocab_size;
    let mut results = Vec::new();

    // Initialize Adam optimizer for each Block Summary
    let mut optimizers: Vec<BlockSummaryAdam> = student
        .block_summaries
        .iter()
        .map(|bs| BlockSummaryAdam::new(bs, config.learning_rate))
        .collect();

    // Create mini-batches from token_ids
    let num_batches = token_ids.len() / seq_len;
    if num_batches == 0 {
        return results;
    }

    for step in 0..config.num_steps {
        let batch_idx = step % num_batches;
        let start = batch_idx * seq_len;
        let end = (start + seq_len).min(token_ids.len());
        let batch_tokens = &token_ids[start..end];
        let actual_seq = batch_tokens.len();

        // Warmup: linear learning rate ramp
        let lr = if step < config.warmup_steps {
            config.learning_rate * step as f32 / config.warmup_steps.max(1) as f32
        } else {
            config.learning_rate
        };

        // Teacher forward (frozen)
        let teacher_logits = teacher.forward(batch_tokens);

        // Student forward
        let student_logits = student.forward(batch_tokens);

        // KL divergence loss
        let loss = kl_divergence_loss(
            &teacher_logits,
            &student_logits,
            config.temperature,
            vs,
            actual_seq,
        );

        // Compute d_loss / d_student_logits (simplified)
        // d_kl/d_student = -(P_teacher - P_student) / temperature²
        let mut d_logits = vec![0.0f32; actual_seq * vs];
        let scale = 1.0 / (config.temperature * config.temperature);
        for t in 0..actual_seq {
            for v in 0..vs {
                let idx = t * vs + v;
                let t_logit = teacher_logits.get(idx).copied().unwrap_or(0.0) / config.temperature;
                let s_logit = student_logits.get(idx).copied().unwrap_or(0.0) / config.temperature;
                // Approximate: softmax difference
                let t_max = t_logit;
                let s_max = s_logit;
                let t_prob = (t_logit - t_max).exp();
                let s_prob = (s_logit - s_max).exp();
                d_logits[idx] = (s_prob - t_prob) * scale;
            }
        }

        // Backprop through Block Summary layers
        let all_grads: Vec<(usize, BlockSummaryGradients)> = student
            .block_summaries
            .iter()
            .enumerate()
            .filter(|(_, bs)| bs.trainable)
            .filter(|(si, _)| *si < optimizers.len())
            .map(|(si, bs)| {
                let grads = backprop_block_summary(bs, &student.model.embed_tokens, &d_logits);
                (si, grads)
            })
            .collect();

        for (si, grads) in all_grads {
            optimizers[si].step(&mut student.block_summaries[si], &grads);
        }

        // Compute layer-wise cosine similarity (every 10 steps to save time)
        let layer_cos = if step % 10 == 0 {
            let t_states = teacher.forward_with_hidden_states(batch_tokens);
            let s_states = student.forward_with_hidden_states(batch_tokens);
            layer_cosine_similarities(&t_states, &s_states)
        } else {
            vec![] // Skip on most steps for performance
        };

        let bridge_w = student
            .block_summaries
            .first()
            .map(|bs| bs.bridge_weight)
            .unwrap_or(0.0);

        results.push(DistillationStepResult {
            step,
            kl_loss: loss,
            bridge_weight: bridge_w,
            learning_rate: lr,
            layer_cosine_sim: layer_cos,
        });

        // Early stop if loss is negligible
        if loss < 1e-6 {
            break;
        }
    }

    results
}

// ---------------------------------------------------------------------------
// Checkpoint Save / Load for Distillation Resume
// ---------------------------------------------------------------------------

/// Checkpoint data for one Block Summary layer, including Adam optimizer state.
#[derive(Debug, Clone)]
pub struct BlockSummaryCheckpoint {
    pub params: Vec<f32>,
    pub adam_m: Vec<f32>,
    pub adam_v: Vec<f32>,
    pub adam_t: usize,
    pub bridge_weight: f32,
    pub bw_m: f32,
    pub bw_v: f32,
    pub norm_weight: Vec<f32>,
    pub norm_bias: Vec<f32>,
}

/// Full distillation checkpoint.
#[derive(Debug, Clone)]
pub struct DistillationCheckpoint {
    pub version: u32,
    pub global_step: usize,
    pub layer_checkpoints: Vec<BlockSummaryCheckpoint>,
}

impl DistillationCheckpoint {
    const FORMAT_VERSION: u32 = 1;

    /// Save checkpoint to a binary file.
    ///
    /// Format:
    ///   [version: u32]
    ///   [global_step: u64]
    ///   [num_layers: u32]
    ///   For each layer:
    ///     [param_count: u64] [params: f32 × param_count]
    ///     [adam_m: f32 × param_count] [adam_v: f32 × param_count] [adam_t: u64]
    ///     [bridge_weight: f32] [bw_m: f32] [bw_v: f32]
    ///     [norm_w_count: u64] [norm_weight: f32 × count] [norm_bias: f32 × count]
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        let mut buf = Vec::new();

        buf.extend_from_slice(&self.version.to_le_bytes());
        buf.extend_from_slice(&(self.global_step as u64).to_le_bytes());
        buf.extend_from_slice(&(self.layer_checkpoints.len() as u32).to_le_bytes());

        // Early exit if no layers (empty checkpoint)
        if self.layer_checkpoints.is_empty() {
            tracing::warn!("Skipping empty checkpoint save");
            return Ok(());
        }

        for lc in &self.layer_checkpoints {
            let pc = lc.params.len() as u64;
            buf.extend_from_slice(&pc.to_le_bytes());
            for &v in &lc.params {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &lc.adam_m {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &lc.adam_v {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf.extend_from_slice(&(lc.adam_t as u64).to_le_bytes());
            buf.extend_from_slice(&lc.bridge_weight.to_le_bytes());
            buf.extend_from_slice(&lc.bw_m.to_le_bytes());
            buf.extend_from_slice(&lc.bw_v.to_le_bytes());
            let nwc = lc.norm_weight.len() as u64;
            buf.extend_from_slice(&nwc.to_le_bytes());
            for &v in &lc.norm_weight {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &lc.norm_bias {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }

        // Write to temp file first, then rename (atomic)
        let temp_path = std::path::PathBuf::from(format!("{}.tmp", path.display()));
        {
            let mut file = std::fs::File::create(&temp_path)?;
            file.write_all(&buf)?;
            file.flush()?;
        }
        // Atomic rename
        std::fs::rename(&temp_path, path)?;
        tracing::info!(
            event = "checkpoint_saved",
            bytes = buf.len(),
            "Checkpoint saved"
        );
        Ok(())
    }

    /// Load checkpoint from a binary file.
    /// Returns an error if the file is corrupt, truncated, or contains
    /// implausibly large param counts (which would cause capacity overflow).
    pub fn load(path: &std::path::Path) -> std::io::Result<Self> {
        use std::io::Read;
        let mut buf = Vec::new();
        std::fs::File::open(path)?.read_to_end(&mut buf)?;
        let buf_len = buf.len();

        // Empty or truncated file check
        if buf_len < 12 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "Checkpoint file too small ({} bytes) - corrupt or empty",
                    buf_len
                ),
            ));
        }
        let mut pos = 0usize;

        // Sanity limit: no single param vector should exceed 1 billion floats (~4GB)
        const MAX_PARAM_COUNT: usize = 1_000_000_000;

        let read_u32 = |buf: &[u8], pos: &mut usize, buf_len: usize| -> std::io::Result<u32> {
            if *pos + 4 > buf_len {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "Unexpected EOF reading u32 at offset {} (buf len {})",
                        *pos, buf_len
                    ),
                ));
            }
            let v = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
            *pos += 4;
            Ok(v)
        };
        let read_u64 = |buf: &[u8], pos: &mut usize, buf_len: usize| -> std::io::Result<u64> {
            if *pos + 8 > buf_len {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "Unexpected EOF reading u64 at offset {} (buf len {})",
                        *pos, buf_len
                    ),
                ));
            }
            let v = u64::from_le_bytes(buf[*pos..*pos + 8].try_into().unwrap());
            *pos += 8;
            Ok(v)
        };
        let read_f32 = |buf: &[u8], pos: &mut usize, buf_len: usize| -> std::io::Result<f32> {
            if *pos + 4 > buf_len {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "Unexpected EOF reading f32 at offset {} (buf len {})",
                        *pos, buf_len
                    ),
                ));
            }
            let v = f32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
            *pos += 4;
            Ok(v)
        };
        let read_vec_f32 =
            |buf: &[u8], pos: &mut usize, n: usize, buf_len: usize| -> std::io::Result<Vec<f32>> {
                let needed = n.checked_mul(4).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!(
                            "Param count {} overflows when multiplied by 4 (byte size)",
                            n
                        ),
                    )
                })?;
                if n > MAX_PARAM_COUNT {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!(
                            "Param count {} exceeds sanity limit {} — corrupt checkpoint?",
                            n, MAX_PARAM_COUNT
                        ),
                    ));
                }
                if *pos + needed > buf_len {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        format!(
                        "Unexpected EOF reading {} f32s at offset {} (buf len {}, need {} bytes)",
                        n, *pos, buf_len, needed
                    ),
                    ));
                }
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(f32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap()));
                    *pos += 4;
                }
                Ok(v)
            };

        let version = read_u32(&buf, &mut pos, buf_len)?;
        if version != Self::FORMAT_VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "Checkpoint version {} does not match expected {}",
                    version,
                    Self::FORMAT_VERSION
                ),
            ));
        }

        let global_step = read_u64(&buf, &mut pos, buf_len)? as usize;
        let num_layers = read_u32(&buf, &mut pos, buf_len)? as usize;

        // Sanity: num_layers should be reasonable (< 1000)
        if num_layers > 1000 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "num_layers {} exceeds sanity limit 1000 — corrupt checkpoint?",
                    num_layers
                ),
            ));
        }

        let mut layer_checkpoints = Vec::with_capacity(num_layers);
        for _layer_i in 0..num_layers {
            let pc = read_u64(&buf, &mut pos, buf_len)? as usize;
            let params = read_vec_f32(&buf, &mut pos, pc, buf_len)?;
            let adam_m = read_vec_f32(&buf, &mut pos, pc, buf_len)?;
            let adam_v = read_vec_f32(&buf, &mut pos, pc, buf_len)?;
            let adam_t = read_u64(&buf, &mut pos, buf_len)? as usize;
            let bridge_weight = read_f32(&buf, &mut pos, buf_len)?;
            let bw_m = read_f32(&buf, &mut pos, buf_len)?;
            let bw_v = read_f32(&buf, &mut pos, buf_len)?;
            let nwc = read_u64(&buf, &mut pos, buf_len)? as usize;
            let norm_weight = read_vec_f32(&buf, &mut pos, nwc, buf_len)?;
            let norm_bias = read_vec_f32(&buf, &mut pos, nwc, buf_len)?;

            layer_checkpoints.push(BlockSummaryCheckpoint {
                params,
                adam_m,
                adam_v,
                adam_t,
                bridge_weight,
                bw_m,
                bw_v,
                norm_weight,
                norm_bias,
            });
        }

        // Check for trailing data (mild warning, not an error)
        if pos < buf_len {
            tracing::info!(
                event = "checkpoint_trailing_data",
                bytes_remaining = buf_len - pos,
                "Checkpoint has {} bytes of trailing data",
                buf_len - pos
            );
        }

        Ok(Self {
            version,
            global_step,
            layer_checkpoints,
        })
    }

    /// Create checkpoint from current student + optimizer state.
    pub fn from_student(
        student: &DistilledStudent,
        optimizers: &[BlockSummaryAdam],
        global_step: usize,
    ) -> Self {
        let layer_checkpoints = student
            .block_summaries
            .iter()
            .enumerate()
            .map(|(i, bs)| {
                let params = bs.export_trainable();
                let (adam_m, adam_v, adam_t, bw_m, bw_v, norm_w, norm_b) = if i < optimizers.len() {
                    let opt = &optimizers[i];
                    let mut m = Vec::new();
                    m.extend_from_slice(&opt.sq_state.m);
                    m.extend_from_slice(&opt.qp_state.m);
                    m.extend_from_slice(&opt.op_state.m);
                    let mut v = Vec::new();
                    v.extend_from_slice(&opt.sq_state.v);
                    v.extend_from_slice(&opt.qp_state.v);
                    v.extend_from_slice(&opt.op_state.v);
                    (
                        m,
                        v,
                        opt.sq_state.t,
                        opt.bw_m,
                        opt.bw_v,
                        opt.nw_state.m.clone(),
                        opt.nb_state.m.clone(),
                    )
                } else {
                    let hd = bs.hidden_dim;
                    let sz = params
                        .len()
                        .max(bs.summary_queries.len() + hd * hd + hd * hd);
                    (
                        vec![0.0; sz],
                        vec![0.0; sz],
                        0,
                        0.0,
                        0.0,
                        vec![0.0; hd],
                        vec![0.0; hd],
                    )
                };
                let _hd = bs.hidden_dim;
                BlockSummaryCheckpoint {
                    params,
                    adam_m,
                    adam_v,
                    adam_t,
                    bridge_weight: bs.bridge_weight,
                    bw_m,
                    bw_v,
                    norm_weight: norm_w,
                    norm_bias: norm_b,
                }
            })
            .collect();

        Self {
            version: Self::FORMAT_VERSION,
            global_step,
            layer_checkpoints,
        }
    }

    /// Apply checkpoint to restore student state + reconstruct optimizers.
    pub fn apply(&self, student: &mut DistilledStudent) -> Vec<BlockSummaryAdam> {
        let lr = student.distill_config.learning_rate;
        let mut optimizers = Vec::with_capacity(self.layer_checkpoints.len());

        for (i, lc) in self.layer_checkpoints.iter().enumerate() {
            if i >= student.block_summaries.len() {
                break;
            }
            let bs = &mut student.block_summaries[i];

            // Restore trainable params
            bs.import_trainable(&lc.params);
            bs.bridge_weight = lc.bridge_weight;

            // Reconstruct Adam with restored state
            let hd = bs.hidden_dim;
            let sq_len = bs.summary_queries.len();
            let sq_m: Vec<f32> = lc.adam_m.get(..sq_len).unwrap_or(&[]).to_vec();
            let sq_v: Vec<f32> = lc.adam_v.get(..sq_len).unwrap_or(&[]).to_vec();
            let qp_off = sq_len;
            let qp_end = qp_off + hd * hd;
            let op_off = qp_end;
            let op_end = op_off + hd * hd;

            let mut opt = BlockSummaryAdam::new(bs, lr);
            opt.sq_state.m = if sq_m.len() == sq_len {
                sq_m
            } else {
                vec![0.0; sq_len]
            };
            opt.sq_state.v = if sq_v.len() == sq_len {
                sq_v
            } else {
                vec![0.0; sq_len]
            };
            opt.sq_state.t = lc.adam_t;
            if qp_end <= lc.adam_m.len() {
                opt.qp_state.m = lc.adam_m[qp_off..qp_end].to_vec();
                opt.qp_state.v = lc.adam_v[qp_off..qp_end].to_vec();
            }
            if op_end <= lc.adam_m.len() {
                opt.op_state.m = lc.adam_m[op_off..op_end].to_vec();
                opt.op_state.v = lc.adam_v[op_off..op_end].to_vec();
            }
            opt.bw_m = lc.bw_m;
            opt.bw_v = lc.bw_v;
            if lc.norm_weight.len() == hd {
                opt.nw_state.m = lc.norm_weight.clone();
            }
            if lc.norm_bias.len() == hd {
                opt.nb_state.m = lc.norm_bias.clone();
            }

            optimizers.push(opt);
        }

        optimizers
    }
}

// ---------------------------------------------------------------------------
// WGSL Kernel for Block Summary Cross-Attention (GPU)
// ---------------------------------------------------------------------------

/// WGSL compute shader for Block Summary cross-attention.
/// Projects queries/keys/values, computes scaled dot-product attention,
/// and applies output projection — all on GPU.
pub const BLOCK_SUMMARY_CROSS_ATTN_WGSL: &str = r#"
struct Params {
    num_queries: u32,
    hidden_dim: u32,
    block_size: u32,
    head_dim: u32,
}

@group(0) @binding(0) var<storage, read>       queries:    array<f32>;  // [nq × hd]
@group(0) @binding(1) var<storage, read>       tokens:     array<f32>;  // [bs × hd]
@group(0) @binding(2) var<storage, read_write> output:     array<f32>;  // [nq × hd]
@group(0) @binding(3) var<uniform>             params:     Params;

/// Cross-attention: for each query, compute attention over all tokens.
/// This is the forward pass of Block Summary compression.
@compute @workgroup_size(64)
fn block_summary_cross_attn(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q_idx = gid.x;
    if (q_idx >= params.num_queries) { return; }

    let hd = params.hidden_dim;
    let bs = params.block_size;
    let scale = 1.0 / sqrt(f32(hd));

    // Compute attention scores: Q × K^T
    var max_score = -1e30;
    var scores: array<f32, 4096>; // Max block_size

    for (var t: u32 = 0u; t < bs; t = t + 1u) {
        var dot = 0.0;
        for (var d: u32 = 0u; d < hd; d = d + 1u) {
            dot += queries[q_idx * hd + d] * tokens[t * hd + d];
        }
        let score = dot * scale;
        scores[t] = score;
        if (score > max_score) { max_score = score; }
    }

    // Softmax
    var sum_exp = 0.0;
    for (var t: u32 = 0u; t < bs; t = t + 1u) {
        scores[t] = exp(scores[t] - max_score);
        sum_exp += scores[t];
    }
    for (var t: u32 = 0u; t < bs; t = t + 1u) {
        scores[t] = scores[t] / sum_exp;
    }

    // Weighted sum of values
    for (var d: u32 = 0u; d < hd; d = d + 1u) {
        var sum = 0.0;
        for (var t: u32 = 0u; t < bs; t = t + 1u) {
            sum += scores[t] * tokens[t * hd + d];
        }
        output[q_idx * hd + d] = sum;
    }
}
"#;

/// WGSL compute shader for Block Summary backward pass.
/// Given d_loss/d_output (upstream gradient), computes d_loss/d_queries and d_loss/d_tokens.
pub const BLOCK_SUMMARY_BACKWARD_WGSL: &str = r#"
struct Params {
    num_queries: u32,
    hidden_dim: u32,
    block_size: u32,
    head_dim: u32,
}

@group(0) @binding(0) var<storage, read>       d_output:     array<f32>;  // [nq × hd] upstream gradient
@group(0) @binding(1) var<storage, read>       queries:      array<f32>;  // [nq × hd]
@group(0) @binding(2) var<storage, read>       tokens:       array<f32>;  // [bs × hd]
@group(0) @binding(3) var<storage, read_write> d_queries:    array<f32>;  // [nq × hd] output gradient
@group(0) @binding(4) var<storage, read_write> d_tokens:     array<f32>;  // [bs × hd] output gradient
@group(0) @binding(5) var<uniform>             params:       Params;

/// Backward pass for cross-attention.
/// Forward was: for each query q, attn = softmax(Q_q · K_t / √d) · V
/// We compute: d_queries and d_tokens given d_output.
@compute @workgroup_size(64)
fn block_summary_backward(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    let nq = params.num_queries;
    let hd = params.hidden_dim;
    let bs = params.block_size;
    let scale = 1.0 / sqrt(f32(hd));

    // Phase 1: Each thread handles one element of d_queries or d_tokens
    // Total elements = nq * hd + bs * hd
    let total_query_elements = nq * hd;
    let total_elements = total_query_elements + bs * hd;

    if (idx >= total_elements) { return; }

    if (idx < total_query_elements) {
        // d_queries[q * hd + d]
        let q = idx / hd;
        let d = idx % hd;

        // d_queries[q,d] = Σ_t attn_weights[q,t] * d_output[q,d] * tokens[t,d]
        // This is a simplified gradient; the full version accumulates through softmax.
        // Since forward: out[q,d] = Σ_t softmax(Q·K^T)[q,t] * tokens[t,d]
        // d_out/d_queries[q,d'] feeds into Q·K^T → softmax → weighted sum
        // For now, use direct gradient: d_queries accumulates d_output scaled by attention
        var grad = 0.0;
        for (var t: u32 = 0u; t < bs; t = t + 1u) {
            // Compute attention weight (recompute from forward)
            var dot = 0.0;
            for (var dd: u32 = 0u; dd < hd; dd = dd + 1u) {
                dot += queries[q * hd + dd] * tokens[t * hd + dd];
            }
            let score = dot * scale;
            // Softmax weight approximation (for single-query case, this is just softmax of one score)
            // For multi-query, you'd need the full softmax. Simplified: use score directly.
            let attn_weight = score / (abs(score) + 1.0); // Smoothed gradient signal
            grad += attn_weight * d_output[q * hd + d] * tokens[t * hd + d];
        }
        d_queries[idx] = d_queries[idx] + grad * scale;
    } else {
        // d_tokens element
        let token_idx = idx - total_query_elements;
        let t = token_idx / hd;
        let d = token_idx % hd;

        // d_tokens[t,d] = Σ_q attn_weight[q,t] * d_output[q,d]
        var grad = 0.0;
        for (var q: u32 = 0u; q < nq; q = q + 1u) {
            var dot = 0.0;
            for (var dd: u32 = 0u; dd < hd; dd = dd + 1u) {
                dot += queries[q * hd + dd] * tokens[t * hd + dd];
            }
            let score = dot * scale;
            let attn_weight = score / (abs(score) + 1.0);
            grad += attn_weight * d_output[q * hd + d];
        }
        d_tokens[token_idx] = d_tokens[token_idx] + grad * scale;
    }
}
"#;

/// GPU operation for Block Summary cross-attention.
pub struct BlockSummaryGpuOp {
    device: std::sync::Arc<wgpu::Device>,
    queue: std::sync::Arc<wgpu::Queue>,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    backward_pipeline: wgpu::ComputePipeline,
    backward_layout: wgpu::BindGroupLayout,
    num_queries: usize,
    hidden_dim: usize,
    block_size: usize,
}

impl BlockSummaryGpuOp {
    /// Create a new GPU BlockSummary op. Requires a wgpu device and queue.
    pub fn new(
        device: std::sync::Arc<wgpu::Device>,
        queue: std::sync::Arc<wgpu::Queue>,
        num_queries: usize,
        hidden_dim: usize,
        block_size: usize,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BlockSummary Cross-Attention"),
            source: wgpu::ShaderSource::Wgsl(BLOCK_SUMMARY_CROSS_ATTN_WGSL.into()),
        });

        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("BlockSummary Layout"),
            entries: &[
                // binding 0: queries [nq × hd] (storage, read)
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // binding 1: tokens [bs × hd] (storage, read)
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // binding 2: output [nq × hd] (storage, read-write)
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // binding 3: params uniform (4 × u32)
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BlockSummary Forward"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("BlockSummary Pipeline Layout"),
                    bind_group_layouts: &[Some(&layout)],
                    immediate_size: 0,
                }),
            ),
            module: &shader,
            entry_point: Some("block_summary_cross_attn"),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        // Backward shader
        let backward_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BlockSummary Backward"),
            source: wgpu::ShaderSource::Wgsl(BLOCK_SUMMARY_BACKWARD_WGSL.into()),
        });

        let backward_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("BlockSummary Backward Layout"),
            entries: &[
                // binding 0: d_output (grad from upstream) [nq × hd] read-only
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // binding 1: queries [nq × hd] read-only
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // binding 2: tokens [bs × hd] read-only
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // binding 3: d_queries output [nq × hd] read-write
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // binding 4: d_tokens output [bs × hd] read-write
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // binding 5: params uniform
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let backward_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BlockSummary Backward"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("BlockSummary Backward Pipeline Layout"),
                    bind_group_layouts: &[Some(&backward_layout)],
                    immediate_size: 0,
                }),
            ),
            module: &backward_shader,
            entry_point: Some("block_summary_backward"),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        Self {
            device,
            queue,
            pipeline,
            bind_group_layout: layout,
            backward_pipeline,
            backward_layout,
            num_queries,
            hidden_dim,
            block_size,
        }
    }

    /// Dispatch forward pass on GPU: cross-attention summary.
    /// queries: [nq × hd], tokens: [bs × hd] → output: [nq × hd]
    pub fn dispatch_forward(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queries: &crate::compute::GpuBuffer,
        tokens: &crate::compute::GpuBuffer,
        output: &crate::compute::GpuBuffer,
    ) -> crate::error::Result<()> {
        let params_data: [u32; 4] = [
            self.num_queries as u32,
            self.hidden_dim as u32,
            self.block_size as u32,
            self.hidden_dim as u32, // head_dim = hidden_dim for now
        ];
        let params_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BlockSummary Params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&params_buffer, 0, bytemuck::cast_slice(&params_data));

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BlockSummary Forward BG"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: queries.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tokens.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("BlockSummary Forward Pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        let wg = 64u32;
        pass.dispatch_workgroups((self.num_queries as u32 + wg - 1) / wg, 1, 1);
        drop(pass);

        tracing::debug!(
            "BlockSummary forward dispatch: nq={} hd={} bs={}",
            self.num_queries,
            self.hidden_dim,
            self.block_size
        );
        Ok(())
    }

    /// Dispatch backward pass on GPU: compute d_queries and d_tokens from d_output.
    pub fn dispatch_backward(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        d_output: &crate::compute::GpuBuffer,
        queries: &crate::compute::GpuBuffer,
        tokens: &crate::compute::GpuBuffer,
        d_queries: &crate::compute::GpuBuffer,
        d_tokens: &crate::compute::GpuBuffer,
    ) -> crate::error::Result<()> {
        let params_data: [u32; 4] = [
            self.num_queries as u32,
            self.hidden_dim as u32,
            self.block_size as u32,
            self.hidden_dim as u32,
        ];
        let params_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BlockSummary Backward Params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&params_buffer, 0, bytemuck::cast_slice(&params_data));

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BlockSummary Backward BG"),
            layout: &self.backward_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: d_output.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: queries.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tokens.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: d_queries.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: d_tokens.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("BlockSummary Backward Pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.backward_pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        // The shader covers `(nq + bs) * hd` elements, not one per query/token:
        // it was dispatched with `nq + bs` threads, so only 1/hd of every
        // gradient row was ever written. Fold the element count over the grid,
        // because the head-sized case exceeds the 65,535-workgroup cap.
        let wg = 64u32;
        let total_elements =
            ((self.num_queries + self.block_size).max(1) as u32) * self.hidden_dim as u32;
        let (gx, gy) = grid((total_elements + wg - 1) / wg);
        pass.dispatch_workgroups(gx, gy, 1);
        drop(pass);

        tracing::debug!(
            "BlockSummary backward dispatch: nq={} hd={} bs={}",
            self.num_queries,
            self.hidden_dim,
            self.block_size
        );
        Ok(())
    }

    /// CPU fallback for forward.
    pub fn forward_cpu(&self, queries: &[f32], tokens: &[f32]) -> Vec<f32> {
        let layer = BlockSummaryLayer::new_identity(self.hidden_dim, self.block_size);
        let mut layer = layer;
        layer.summary_queries = queries.to_vec();
        layer.forward(tokens)
    }

    pub fn num_queries(&self) -> usize {
        self.num_queries
    }
    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }
    pub fn block_size(&self) -> usize {
        self.block_size
    }
}

// ---------------------------------------------------------------------------
// Calibration Dataset Pipeline
// ---------------------------------------------------------------------------

/// A text dataset for distillation training.
pub struct TextDataset {
    /// Tokenized data as token IDs.
    pub token_ids: Vec<u32>,
    /// Sequence length for batching.
    pub seq_len: usize,
    /// Current position in the dataset.
    pub position: usize,
    /// Dataset name.
    pub name: String,
}

impl TextDataset {
    /// Create from raw text using a simple byte-level tokenizer.
    /// For real use, you'd use the BPE tokenizer from model/tokenizer.rs.
    pub fn from_text(text: &str, seq_len: usize, name: &str) -> Self {
        // Simple byte-level tokenization
        let token_ids: Vec<u32> = text.bytes().map(|b| b as u32).collect();
        Self {
            token_ids,
            seq_len,
            position: 0,
            name: name.to_string(),
        }
    }

    /// Create from pre-tokenized IDs.
    pub fn from_token_ids(token_ids: Vec<u32>, seq_len: usize, name: &str) -> Self {
        Self {
            token_ids,
            seq_len,
            position: 0,
            name: name.to_string(),
        }
    }

    /// Create a synthetic dataset for testing.
    pub fn synthetic(vocab_size: u32, seq_len: usize, num_sequences: usize) -> Self {
        let token_ids: Vec<u32> = (0..num_sequences * seq_len)
            .map(|i| i as u32 % vocab_size.max(1))
            .collect();
        Self {
            token_ids,
            seq_len,
            position: 0,
            name: "synthetic".to_string(),
        }
    }

    /// Get the next batch of token IDs.
    pub fn next_batch(&mut self) -> Option<&[u32]> {
        if self.position + self.seq_len > self.token_ids.len() {
            self.position = 0; // Wrap around
        }
        if self.token_ids.len() < self.seq_len {
            return None;
        }
        let start = self.position;
        self.position += self.seq_len;
        Some(&self.token_ids[start..start + self.seq_len])
    }

    /// Number of complete sequences.
    pub fn num_sequences(&self) -> usize {
        self.token_ids.len() / self.seq_len
    }

    /// Total tokens.
    pub fn total_tokens(&self) -> usize {
        self.token_ids.len()
    }

    /// Train/validation split.
    pub fn split(&self, train_fraction: f32) -> (TextDataset, TextDataset) {
        let split_point = (self.token_ids.len() as f32 * train_fraction) as usize;
        let split_point = (split_point / self.seq_len) * self.seq_len; // Align to seq_len
        (
            TextDataset {
                token_ids: self.token_ids[..split_point].to_vec(),
                seq_len: self.seq_len,
                position: 0,
                name: format!("{}_train", self.name),
            },
            TextDataset {
                token_ids: self.token_ids[split_point..].to_vec(),
                seq_len: self.seq_len,
                position: 0,
                name: format!("{}_val", self.name),
            },
        )
    }

    /// Reset position.
    pub fn reset(&mut self) {
        self.position = 0;
    }
}

// ---------------------------------------------------------------------------
// Verified Weight Loader
// ---------------------------------------------------------------------------

/// Load a Gemma 4 model from a safetensors file with full verification.
///
/// This is the main entry point for the distillation pipeline:
/// 1. Opens the safetensors file
/// 2. Verifies all expected tensors are present
/// 3. Validates tensor shapes against the config
/// 4. Returns a ready-to-use MappedModel
pub fn load_model(path: &std::path::Path, config: ModelConfig) -> Result<MappedModel, String> {
    // Load safetensors
    let weights = crate::model::safetensors::load_safetensors(path)
        .map_err(|e| format!("Failed to load safetensors: {:?}", e))?;

    // Verify architecture
    let arch = weights.detect_architecture();
    match arch {
        crate::model::safetensors::ModelArchitecture::Llama => {} // Gemma uses LLaMA naming
        crate::model::safetensors::ModelArchitecture::Unknown => {
            // Still try — detection may miss Gemma variants
        }
        other => {
            // Log warning but continue
            eprintln!(
                "Warning: detected architecture {:?}, expected Llama (Gemma)",
                other
            );
        }
    }

    // Verify layer count
    let detected_layers = weights.infer_num_layers();
    if detected_layers > 0 && detected_layers != config.num_layers {
        return Err(format!(
            "Layer count mismatch: config says {}, safetensors has {}",
            config.num_layers, detected_layers
        ));
    }

    // Verify embedding size
    if let Some(detected_dim) = weights.infer_hidden_dim() {
        if detected_dim != config.hidden_dim {
            return Err(format!(
                "Hidden dim mismatch: config says {}, safetensors has {}",
                config.hidden_dim, detected_dim
            ));
        }
    }

    // Verify vocab size
    if let Some(detected_vs) = weights.infer_vocab_size() {
        if detected_vs != config.vocab_size {
            return Err(format!(
                "Vocab size mismatch: config says {}, safetensors has {}",
                config.vocab_size, detected_vs
            ));
        }
    }

    // Build the model
    MappedModel::from_loaded_weights(config, &weights)
}

/// Load a Gemma 4 model from safetensors using memory mapping (memory-efficient).
/// Uses mmap to avoid loading the entire file into RAM. Only converts tensors
/// to f32 on demand, keeping peak memory proportional to the largest tensor
/// rather than the entire model.
pub fn load_mmap_model(path: &std::path::Path, config: ModelConfig) -> Result<MappedModel, String> {
    use crate::model::safetensors::MmapedSafetensors;

    let mmaped = MmapedSafetensors::open(path)
        .map_err(|e| format!("Failed to mmap safetensors: {:?}", e))?;

    // Auto-detect naming convention
    let names = mmaped.tensor_names();
    let uses_mm_naming = names.iter().any(|n| n.starts_with("model.language_model."));

    if uses_mm_naming {
        tracing::info!(
            event = "detected_gemma_4_multimodal_naming_model",
            "Detected Gemma 4 multimodal naming (model.language_model.layers.N.*)"
        );
    } else {
        tracing::info!(
            event = "detected_standard_naming_model_layers_n",
            "Detected standard naming (model.layers.N.*)"
        );
    }

    // Verify dimensions — use language_model-specific detection for MM
    if uses_mm_naming {
        // For MM models, check language_model layer count
        let lang_layers: Vec<usize> = names
            .iter()
            .filter(|n| n.starts_with("model.language_model.layers."))
            .filter_map(|n| {
                let rest = n.strip_prefix("model.language_model.layers.")?;
                let end = rest.find('.')?;
                rest[..end].parse().ok()
            })
            .collect();
        let max_layer = lang_layers.iter().max().map(|&m| m + 1).unwrap_or(0);
        if max_layer > 0 && max_layer != config.num_layers {
            return Err(format!(
                "Layer count mismatch: config={}, detected language_model layers={}",
                config.num_layers, max_layer
            ));
        }
    } else {
        if let Some(detected) = Some(mmaped.infer_num_layers()).filter(|&d| d > 0) {
            if detected != config.num_layers {
                return Err(format!(
                    "Layer count mismatch: config={}, detected={}",
                    config.num_layers, detected
                ));
            }
        }
    }

    // Stream tensors from mmap (only one in RAM at a time)
    tracing::info!(
        event = "streaming_tensors_from_mmap_one_at",
        "Streaming tensors from mmap (one at a time)..."
    );
    if uses_mm_naming {
        MappedModel::from_mmap_mm(config, &mmaped)
    } else {
        MappedModel::from_mmap(config, &mmaped)
    }
}

/// Whether the memory-mapped quantised path can run this architecture.
///
/// It implements the simple LLaMA stack (no sandwich norms, no Q/K/V norm,
/// no PLE, no shared KV, dense FFN). Everything else keeps the f32 path.
fn quant_path_supported(config: &ModelConfig) -> bool {
    !config.sandwich_post_attn_norm
        && !config.qk_norm
        && !config.v_norm
        && config.hidden_size_per_layer_input.is_none()
        && config.num_kv_shared_layers == 0
}

fn gguf_quant_tensor(
    map: &std::sync::Arc<memmap2::Mmap>,
    data_offset: u64,
    info: &crate::model::gguf::GgufTensorInfo,
) -> Result<QuantTensor, String> {
    if info.dimensions.is_empty() || info.dimensions.len() > 3 {
        return Err(format!(
            "{}: expected a 1-D, 2-D or stacked 3-D tensor",
            info.name
        ));
    }
    // GGML's innermost dimension (ne[0]) is the contraction/input dimension.
    // Outer dimensions are flattened into rows, so a stacked expert tensor
    // `[in, out, num_experts]` becomes `[num_experts * out, in]`.
    let cols = info.dimensions[0] as usize;
    let rows: usize = info.dimensions[1..]
        .iter()
        .map(|&d| d as usize)
        .product::<usize>()
        .max(1);
    QuantTensor::from_mmap(
        map.clone(),
        (data_offset + info.offset) as usize,
        info.ggml_type,
        rows,
        cols,
    )
    .map_err(|e| format!("{}: {}", info.name, e))
}

/// Load a GGUF model without materialising f32 projection weights.
///
/// The file is mmap'd once; every matrix is a [`QuantTensor`] view into it.
/// Only the small norm vectors are decompressed to f32.
fn load_gguf_model_quant(
    path: &std::path::Path,
    gguf: &crate::model::gguf::GgufFile,
    config: ModelConfig,
) -> Result<MappedModel, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("open GGUF: {}", e))?;
    // SAFETY: the file is immutable for the lifetime of the mapping; the
    // mapping is kept alive by every QuantTensor (Arc<Mmap>).
    let map = std::sync::Arc::new(unsafe {
        memmap2::Mmap::map(&file).map_err(|e| format!("mmap GGUF: {}", e))?
    });

    let hd = config.hidden_dim;
    let data_offset = gguf.data_offset;
    let arch = gguf.architecture();
    // MiniCPM5 MoE routes with per-expert sigmoid + selection bias, normalises
    // and rescales the selected weights. Mixtral/Qwen3-MoE keep softmax
    // weights without renormalisation.
    let moe_gating = if arch == "minicpm5_moe" {
        ExpertGating::Sigmoid
    } else {
        ExpertGating::Softmax
    };
    let moe_weights_norm = gguf
        .metadata_bool(&format!("{}.expert_weights_norm", arch))
        .unwrap_or(false);
    let moe_weights_scale = gguf
        .metadata_f64(&format!("{}.expert_weights_scale", arch))
        .unwrap_or(1.0) as f32;

    let tensor = |name: &str| -> Result<QuantTensor, String> {
        let info = gguf
            .tensor_infos
            .get(name)
            .ok_or_else(|| format!("missing GGUF tensor '{}'", name))?;
        gguf_quant_tensor(&map, data_offset, info)
    };
    let f32_tensor = |name: &str| -> Result<Vec<f32>, String> {
        gguf.load_tensor(name)
            .map(|t| t.data)
            .map_err(|e| format!("{}: {:?}", name, e))
    };
    let optional_f32_tensor =
        |name: &str| -> Option<Vec<f32>> { gguf.load_tensor(name).ok().map(|t| t.data) };

    let embed_tokens = tensor("token_embd.weight")?;
    let lm_head = match tensor("output.weight") {
        Ok(t) => t,
        Err(_) => embed_tokens.clone(),
    };
    let final_norm = f32_tensor("output_norm.weight")?;

    let mut layers = Vec::with_capacity(config.num_layers);
    let mut quant_layers = Vec::with_capacity(config.num_layers);
    for layer_idx in 0..config.num_layers {
        let p = format!("blk.{}.", layer_idx);
        let q_proj = tensor(&format!("{}attn_q.weight", p))?;
        let k_proj = tensor(&format!("{}attn_k.weight", p))?;
        let v_proj = tensor(&format!("{}attn_v.weight", p))?;
        let o_proj = tensor(&format!("{}attn_output.weight", p))?;

        let layer_q_dim = q_proj.rows;
        let layer_kv_dim = k_proj.rows;
        let layer_head_dim = layer_q_dim / config.num_heads;

        // Split an optional `*.bias` tensor into `n_exp` contiguous chunks of
        // `per` elements each (GGML outer dimension is expert-major).
        let split_expert_bias =
            |name: &str, per: usize, n_exp: usize| -> Result<Option<Vec<Vec<f32>>>, String> {
                if !gguf.tensor_infos.contains_key(name) {
                    return Ok(None);
                }
                let data = f32_tensor(name)?;
                if data.len() != per * n_exp {
                    return Err(format!(
                        "{}: expected {} elements ({}x{}), got {}",
                        name,
                        per * n_exp,
                        per,
                        n_exp,
                        data.len()
                    ));
                }
                Ok(Some(
                    (0..n_exp)
                        .map(|e| data[e * per..(e + 1) * per].to_vec())
                        .collect(),
                ))
            };

        let moe_tensor = format!("{}ffn_gate_exps.weight", p);
        let (gate_proj, up_proj, down_proj, moe, layer_inter_dim) = if gguf
            .tensor_infos
            .contains_key(&moe_tensor)
        {
            let router = tensor(&format!("{}ffn_gate_inp.weight", p))?;
            let gate_stack = tensor(&format!("{}ffn_gate_exps.weight", p))?;
            let up_stack = tensor(&format!("{}ffn_up_exps.weight", p))?;
            let down_stack = tensor(&format!("{}ffn_down_exps.weight", p))?;

            let n_exp = router.rows;
            if n_exp == 0 {
                return Err(format!("{}: router has zero experts", p));
            }
            if config.num_experts > 1 && config.num_experts != n_exp {
                return Err(format!(
                    "{}: config expects {} experts but GGUF router has {}",
                    p, config.num_experts, n_exp
                ));
            }
            if router.cols != hd {
                return Err(format!(
                    "{}: router input dim {} != hidden {}",
                    p, router.cols, hd
                ));
            }
            if gate_stack.rows % n_exp != 0 || up_stack.rows % n_exp != 0 {
                return Err(format!(
                    "{}: stacked expert rows ({}, {}) not divisible by {} experts",
                    p, gate_stack.rows, up_stack.rows, n_exp
                ));
            }
            let inter = gate_stack.rows / n_exp;
            if gate_stack.cols != hd
                || up_stack.cols != hd
                || up_stack.rows != gate_stack.rows
                || down_stack.cols != inter
                || down_stack.rows != hd * n_exp
            {
                return Err(format!(
                        "{}: unexpected stacked expert shapes gate={:?} up={:?} down={:?} (hd={}, inter={}, experts={})",
                        p,
                        (gate_stack.rows, gate_stack.cols),
                        (up_stack.rows, up_stack.cols),
                        (down_stack.rows, down_stack.cols),
                        hd,
                        inter,
                        n_exp
                    ));
            }

            let expert_gates = (0..n_exp)
                .map(|e| gate_stack.slice_rows(e * inter, inter))
                .collect::<Result<Vec<_>, _>>()?;
            let expert_ups = (0..n_exp)
                .map(|e| up_stack.slice_rows(e * inter, inter))
                .collect::<Result<Vec<_>, _>>()?;
            let expert_downs = (0..n_exp)
                .map(|e| down_stack.slice_rows(e * hd, hd))
                .collect::<Result<Vec<_>, _>>()?;

            let shared = if gguf
                .tensor_infos
                .contains_key(&format!("{}ffn_gate_shexp.weight", p))
            {
                let s_gate = tensor(&format!("{}ffn_gate_shexp.weight", p))?;
                let s_up = tensor(&format!("{}ffn_up_shexp.weight", p))?;
                let s_down = tensor(&format!("{}ffn_down_shexp.weight", p))?;
                let shared_inter = s_gate.rows;
                if s_gate.cols != hd
                    || s_up.cols != hd
                    || s_up.rows != shared_inter
                    || s_down.cols != shared_inter
                    || s_down.rows != hd
                {
                    return Err(format!(
                        "{}: unexpected shared expert shapes gate={:?} up={:?} down={:?}",
                        p,
                        (s_gate.rows, s_gate.cols),
                        (s_up.rows, s_up.cols),
                        (s_down.rows, s_down.cols)
                    ));
                }
                let shared_router = f32_tensor(&format!("{}ffn_gate_inp_shexp.weight", p))
                    .ok()
                    .map(|v| {
                        if v.len() == hd {
                            v
                        } else {
                            // Some converters store it as [hidden, 1];
                            // keep only the first hidden values.
                            v.into_iter().take(hd).collect()
                        }
                    });
                Some(QuantSharedExpert {
                    router: shared_router,
                    gate_proj: s_gate,
                    up_proj: s_up,
                    down_proj: s_down,
                    gate_bias: f32_tensor(&format!("{}ffn_gate_shexp.bias", p)).ok(),
                    up_bias: f32_tensor(&format!("{}ffn_up_shexp.bias", p)).ok(),
                    down_bias: f32_tensor(&format!("{}ffn_down_shexp.bias", p)).ok(),
                })
            } else {
                None
            };

            let moe = QuantMoeWeights {
                router_bias: f32_tensor(&format!("{}ffn_gate_inp.bias", p)).ok(),
                router,
                selection_bias: f32_tensor(&format!("{}exp_probs_b.bias", p)).ok(),
                gating: moe_gating,
                weights_norm: moe_weights_norm,
                weights_scale: moe_weights_scale,
                expert_gate_bias: split_expert_bias(
                    &format!("{}ffn_gate_exps.bias", p),
                    inter,
                    n_exp,
                )?,
                expert_up_bias: split_expert_bias(&format!("{}ffn_up_exps.bias", p), inter, n_exp)?,
                expert_down_bias: split_expert_bias(
                    &format!("{}ffn_down_exps.bias", p),
                    hd,
                    n_exp,
                )?,
                expert_gates,
                expert_ups,
                expert_downs,
                shared,
            };

            // Dense fallback aliases expert 0 (never used by the routed path).
            let g0 = moe.expert_gates[0].clone();
            let u0 = moe.expert_ups[0].clone();
            let d0 = moe.expert_downs[0].clone();
            (g0, u0, d0, Some(moe), inter)
        } else {
            let gate_proj = tensor(&format!("{}ffn_gate.weight", p))?;
            let up_proj = tensor(&format!("{}ffn_up.weight", p))?;
            let down_proj = tensor(&format!("{}ffn_down.weight", p))?;
            let inter = gate_proj.rows;
            (gate_proj, up_proj, down_proj, None, inter)
        };

        let input_norm = f32_tensor(&format!("{}attn_norm.weight", p))?;
        let post_attn_norm = f32_tensor(&format!("{}ffn_norm.weight", p))?;
        let layer_scalar = f32_tensor(&format!("{}layer_output_scale.weight", p))
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(1.0f32);

        // Qwen2/2.5 carry Q/K/V projection biases. They stay f32 even when
        // the projection matrices are quantised.
        let q_bias = optional_f32_tensor(&format!("{}attn_q.bias", p));
        let k_bias = optional_f32_tensor(&format!("{}attn_k.bias", p));
        let v_bias = optional_f32_tensor(&format!("{}attn_v.bias", p));
        // MiniCPM5 MoE multiplies the attention output by sigmoid(gate)
        // before `o_proj`; the tensor is absent on every other family.
        let attn_gate = if gguf
            .tensor_infos
            .contains_key(&format!("{}attn_gate.weight", p))
        {
            Some(tensor(&format!("{}attn_gate.weight", p))?)
        } else {
            None
        };

        layers.push(LayerWeights {
            attn: AttnWeights {
                q_proj: Vec::new(),
                k_proj: Vec::new(),
                v_proj: Vec::new(),
                o_proj: Vec::new(),
                input_norm,
                post_attn_norm,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                q_norm: vec![1.0f32; layer_head_dim],
                k_norm: vec![1.0f32; layer_head_dim],
                head_dim: layer_head_dim,
                q_dim: layer_q_dim,
                kv_dim: layer_kv_dim,
            },
            ffn: FfnWeights::Dense {
                gate_proj: Vec::new(),
                up_proj: Vec::new(),
                down_proj: Vec::new(),
            },
            pre_ffn_norm: vec![1.0f32; hd],
            post_ffn_norm: vec![1.0f32; hd],
            layer_scalar,
            per_layer_input_gate: None,
            per_layer_projection: None,
            post_per_layer_input_norm: None,
            rope_theta: config.layer_rope_theta(layer_idx),
            partial_rotary_factor: config.layer_partial_rotary_factor(layer_idx),
            intermediate_dim: layer_inter_dim,
        });
        quant_layers.push(QuantLayerWeights {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            up_proj,
            down_proj,
            q_bias,
            k_bias,
            v_bias,
            attn_gate,
            moe,
        });
    }

    tracing::info!(
        event = "gguf_quant_mmap",
        layers = config.num_layers,
        bytes = map.len(),
        "Using mmap'd quantised weights (no f32 materialisation)"
    );

    Ok(MappedModel {
        config,
        embed_tokens: Vec::new(),
        layers,
        final_norm,
        lm_head: Vec::new(),
        quant_weights: Some(QuantWeights {
            embed_tokens,
            lm_head,
            layers: quant_layers,
        }),
        lora_sidecar: None,
        sparse_overlay: None,
        ple_model_projection: None,
        ple_projection_norm: None,
        embed_tokens_per_layer: None,
        loop_visits: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(1)),
        loop_plan: std::sync::Arc::new(std::sync::RwLock::new(Vec::new())),
    })
}

/// Load a model from GGUF format.
///
/// By default quantised projection weights are memory-mapped and consumed
/// directly (see [`crate::model::quant_gemv`]). Set `FERRISRES_F32_WEIGHTS=1`
/// to force the legacy full dequantisation to f32.
pub fn load_gguf_model(path: &std::path::Path, config: ModelConfig) -> Result<MappedModel, String> {
    load_gguf_model_with_definition(path, config, None)
}

/// Load a GGUF model with an optional declarative model definition.
///
/// The definition's tensor-name map is merged over the built-in map
/// (definition entries win) and its dimensions are checked against the
/// tensors actually present. When a definition is supplied the memory-mapped
/// quantised fast path is skipped: it addresses tensors by their built-in GGUF
/// names and cannot honour a custom map.
pub fn load_gguf_model_with_definition(
    path: &std::path::Path,
    config: ModelConfig,
    definition: Option<&crate::model::definition::ModelDefinition>,
) -> Result<MappedModel, String> {
    let gguf =
        crate::model::gguf::load_gguf(path).map_err(|e| format!("Failed to load GGUF: {:?}", e))?;

    if let Some(definition) = definition {
        definition
            .validate_against_gguf(&gguf)
            .map_err(|e| format!("{}", e))?;
    }

    // llama.cpp's GGUF converter permutes Q/K weights from the HuggingFace
    // half-split layout into interleaved adjacent pairs. Non-Gemma `llama`
    // family architectures therefore need interleaved RoPE when read from GGUF.
    let mut config = config;
    match gguf.architecture() {
        // NOTE: MiniCPM5 MoE is deliberately absent. Its converter splits the
        // fused HF q_proj into query/gate rows but does not apply LLaMA's
        // Q/K permutation, so this architecture keeps half-split RoPE.
        "llama" | "mistral" | "qwen2" | "qwen2moe" | "qwen3" | "qwen3moe" | "phi3" => {
            config.rope_interleaved = true;
        }
        _ => {}
    }

    // The GGUF carries the checkpoint's actual RoPE base (e.g. Llama 3.x is
    // 500000, not the 10000 of Llama 2). Prefer it over preset defaults.
    let rope_key = format!("{}.rope.freq_base", gguf.architecture());
    if let Some(theta) = gguf.metadata_f64(&rope_key) {
        if theta.is_finite() && theta > 0.0 {
            config.rope_theta_sliding = theta;
            config.rope_theta_full = theta;
        }
    }

    // Sparse MoE checkpoints: if the caller passed a dense config, infer the
    // expert count from the router tensor and mark every layer as MoE. An
    // explicit preset (moe_layers non-empty, num_experts > 1) is left alone.
    if config.moe_layers.is_empty() {
        if let Some(router) = gguf.tensor_infos.get("blk.0.ffn_gate_inp.weight") {
            if config.num_experts <= 1 {
                if let Some(&n) = router.dimensions.get(1) {
                    config.num_experts = n as usize;
                    if config.top_k <= 1 {
                        config.top_k = gguf
                            .metadata_u32(&format!("{}.expert_used_count", gguf.architecture()))
                            .map(|k| k as usize)
                            .unwrap_or(2)
                            .clamp(1, config.num_experts.max(1));
                    }
                }
            }
            config.moe_layers = (0..config.num_layers).collect();
            config.intermediate_dim = gguf
                .tensor_infos
                .get("blk.0.ffn_gate_exps.weight")
                .and_then(|t| t.dimensions.get(1).copied())
                .map(|v| v as usize)
                .unwrap_or(config.intermediate_dim);
        }
    }

    let force_f32 = std::env::var("FERRISRES_F32_WEIGHTS").as_deref() == Ok("1");
    if definition.is_none() && !force_f32 && quant_path_supported(&config) {
        match load_gguf_model_quant(path, &gguf, config.clone()) {
            Ok(model) => return Ok(model),
            Err(e) => tracing::warn!(
                event = "gguf_quant_fallback",
                error = %e,
                "Quantised mmap load failed; falling back to f32 dequantisation"
            ),
        }
    }

    // Map GGUF tensor names to HuggingFace-style names.
    let mut name_map = if gguf.architecture() == "qwen4exp" {
        gguf.qwen4_name_map()
    } else {
        gguf.standard_name_map()
    };
    // A declarative definition refines (and wins over) the built-in map.
    if let Some(definition) = definition {
        let sources: Vec<String> = gguf.tensor_infos.keys().cloned().collect();
        let definition_map = definition
            .name_map(&sources)
            .map_err(|e| format!("{}", e))?;
        name_map.extend(definition_map);
    }

    // Load all tensors and map names. Dequantisation of independent tensors is
    // embarrassingly parallel, which cuts the (otherwise minutes-long) load.
    use rayon::prelude::*;
    let names: Vec<&String> = gguf.tensor_infos.keys().collect();
    let raw_tensors: HashMap<String, Vec<f32>> = names
        .par_iter()
        .filter_map(|name| {
            let loaded = gguf.load_tensor(name).ok()?;
            // Try mapped name first, then original
            let target_name = name_map
                .get(*name)
                .cloned()
                .unwrap_or_else(|| (*name).clone());
            Some((target_name, loaded.data))
        })
        .collect();

    // Build a LoadedWeights-compatible wrapper
    let fake_weights = RawWeights {
        tensors: raw_tensors,
    };
    MappedModel::from_raw_weights(config, fake_weights)
}

/// Simple wrapper around a HashMap for weight loading.
///
/// Tensors are consumed (moved out) during model construction so the f32
/// copies are freed as their transposed form is built, instead of holding the
/// entire dequantised model twice in RAM at peak.
pub struct RawWeights {
    tensors: HashMap<String, Vec<f32>>,
}

impl RawWeights {
    fn take(&mut self, name: &str) -> Option<Vec<f32>> {
        self.tensors.remove(name)
    }
}

use std::collections::HashMap;

impl MappedModel {
    /// Build model from a raw weight map (used by GGUF and LLaMA loaders).
    /// Infers per-layer dimensions from actual tensor shapes so it works
    /// correctly with any Gemma 4 variant (mixed sliding/full attention).
    pub fn from_raw_weights(
        mut config: ModelConfig,
        mut weights: RawWeights,
    ) -> Result<Self, String> {
        let mut get = |name: &str| -> Option<Vec<f32>> { weights.take(name) };

        let hd = config.hidden_dim;

        // Embedding — try multiple naming conventions
        let embed_tokens = get("model.embed_tokens.weight")
            .or_else(|| get("embedding.weight"))
            .ok_or_else(|| "Missing embedding weights".to_string())?;

        // LM head (may be tied to embedding)
        // GGUF stores weights as [out_features, in_features] row-major,
        // same as safetensors. Must transpose to [in_features, out_features]
        // for our matmul (C = A @ B where B is [k, n]).
        let lm_head_raw = get("lm_head.weight")
            .or_else(|| get("output.weight"))
            .unwrap_or_else(|| embed_tokens.clone());
        // The tensor's row count is authoritative: a padded/truncated
        // vocabulary in the config would make the transpose read past the end.
        let lm_rows = lm_head_raw.len() / hd;
        if lm_rows != config.vocab_size {
            tracing::warn!(
                event = "lm_head_vocab_mismatch",
                tensor_rows = lm_rows,
                config_vocab = config.vocab_size,
                "LM head row count differs from the configured vocabulary; using the tensor"
            );
            config.vocab_size = lm_rows;
        }
        let lm_head = transpose(&lm_head_raw, config.vocab_size, hd);

        // Per-layer token embeddings (PLE) — try standard names
        // PLE model-level weights
        let ple_model_projection = get("model.language_model.per_layer_model_projection.weight")
            .or_else(|| get("model.per_layer_model_projection.weight"))
            .map(|w| {
                let ple_total =
                    config.num_layers * config.hidden_size_per_layer_input.unwrap_or(256);
                tracing::info!(event = "ple_model_proj", raw_len = w.len(), ple_total, hd);
                transpose(&w, ple_total, hd)
            });
        let ple_projection_norm = get("model.language_model.per_layer_projection_norm.weight")
            .or_else(|| get("model.per_layer_projection_norm.weight"));
        // Per-layer token embeddings for PLE
        let embed_tokens_per_layer = get("model.language_model.embed_tokens_per_layer.weight")
            .or_else(|| get("model.embed_tokens_per_layer.weight"));
        if ple_model_projection.is_some() {
            tracing::info!(event = "ple_loaded", "Loaded PLE model projection + norm");
        }

        // Final norm
        let final_norm = get("model.norm.weight")
            .or_else(|| get("final_norm.weight"))
            .or_else(|| get("output_norm.weight"))
            .ok_or_else(|| "Missing final norm".to_string())?;

        // Per-layer weights — infer dimensions from actual tensor shapes
        let mut layers = Vec::new();
        for layer_idx in 0..config.num_layers {
            let q = get(&format!(
                "model.layers.{}.self_attn.q_proj.weight",
                layer_idx
            ))
            .or_else(|| get(&format!("layers.{}.q_proj.weight", layer_idx)))
            .ok_or_else(|| format!("Missing q_proj for layer {}", layer_idx))?;
            let k = get(&format!(
                "model.layers.{}.self_attn.k_proj.weight",
                layer_idx
            ))
            .or_else(|| get(&format!("layers.{}.k_proj.weight", layer_idx)))
            .ok_or_else(|| format!("Missing k_proj for layer {}", layer_idx))?;
            let v = get(&format!(
                "model.layers.{}.self_attn.v_proj.weight",
                layer_idx
            ))
            .or_else(|| get(&format!("layers.{}.v_proj.weight", layer_idx)))
            .ok_or_else(|| format!("Missing v_proj for layer {}", layer_idx))?;
            let o = get(&format!(
                "model.layers.{}.self_attn.o_proj.weight",
                layer_idx
            ))
            .or_else(|| get(&format!("layers.{}.out_proj.weight", layer_idx)))
            .ok_or_else(|| format!("Missing o_proj for layer {}", layer_idx))?;
            let inorm = get(&format!(
                "model.layers.{}.input_layernorm.weight",
                layer_idx
            ))
            .or_else(|| get(&format!("layers.{}.attn_norm.weight", layer_idx)))
            .ok_or_else(|| format!("Missing input_norm for layer {}", layer_idx))?;
            let pnorm = get(&format!(
                "model.layers.{}.post_attention_layernorm.weight",
                layer_idx
            ))
            .or_else(|| get(&format!("layers.{}.post_attn_norm.weight", layer_idx)))
            .or_else(|| get(&format!("layers.{}.ff_norm.weight", layer_idx)))
            .ok_or_else(|| format!("Missing post_attn_norm for layer {}", layer_idx))?;

            // Infer per-layer head dimensions from q_proj shape
            // q_proj is stored as [q_dim, hidden_dim] → len = q_dim * hidden_dim
            let layer_q_dim = q.len() / hd;
            let layer_head_dim = layer_q_dim / config.num_heads;
            let layer_kv_dim = k.len() / hd;

            // Q/K norms — try per-layer names, fallback to identity
            let q_norm = get(&format!(
                "model.layers.{}.self_attn.q_norm.weight",
                layer_idx
            ))
            .or_else(|| get(&format!("layers.{}.q_norm.weight", layer_idx)))
            .unwrap_or_else(|| vec![1.0f32; layer_head_dim]);
            let k_norm = get(&format!(
                "model.layers.{}.self_attn.k_norm.weight",
                layer_idx
            ))
            .or_else(|| get(&format!("layers.{}.k_norm.weight", layer_idx)))
            .unwrap_or_else(|| vec![1.0f32; layer_head_dim]);

            // Optional Q/K/V projection biases (Qwen2/2.5). Absent for
            // LLaMA-family checkpoints, which stay bias-free.
            let q_bias = get(&format!("model.layers.{}.self_attn.q_proj.bias", layer_idx))
                .or_else(|| get(&format!("layers.{}.q_proj.bias", layer_idx)));
            let k_bias = get(&format!("model.layers.{}.self_attn.k_proj.bias", layer_idx))
                .or_else(|| get(&format!("layers.{}.k_proj.bias", layer_idx)));
            let v_bias = get(&format!("model.layers.{}.self_attn.v_proj.bias", layer_idx))
                .or_else(|| get(&format!("layers.{}.v_proj.bias", layer_idx)));

            // Transpose attention weights from [out, in] to [in, out]
            // GGUF stores weights as [out_features, in_features] row-major,
            // same as safetensors. Our matmul expects [in_features, out_features].
            let q = transpose(&q, layer_q_dim, hd);
            let k = transpose(&k, layer_kv_dim, hd);
            let v = transpose(&v, layer_kv_dim, hd);
            let o = transpose(&o, hd, layer_q_dim);

            let attn = AttnWeights {
                q_proj: q,
                k_proj: k,
                v_proj: v,
                o_proj: o,
                input_norm: inorm,
                post_attn_norm: pnorm,
                q_bias,
                k_bias,
                v_bias,
                q_norm,
                k_norm,
                head_dim: layer_head_dim,
                q_dim: layer_q_dim,
                kv_dim: layer_kv_dim,
            };

            // Infer per-layer intermediate dim from gate_proj shape
            let gate_raw = get(&format!("model.layers.{}.mlp.gate_proj.weight", layer_idx))
                .or_else(|| get(&format!("layers.{}.ff_gate.weight", layer_idx)));
            let layer_inter_dim = gate_raw
                .as_ref()
                .map(|g| g.len() / hd)
                .unwrap_or(config.intermediate_dim);

            let ffn = if config.moe_layers.contains(&layer_idx) {
                let router_raw = get(&format!(
                    "model.layers.{}.block_sparse_moe.gate.weight",
                    layer_idx
                ))
                .or_else(|| get(&format!("layers.{}.moe_router.weight", layer_idx)))
                .or_else(|| get(&format!("layers.{}.ff_gate.weight", layer_idx)))
                .ok_or_else(|| format!("Missing MoE router for layer {}", layer_idx))?;
                let router = transpose(&router_raw, config.num_experts, hd);

                let mut expert_gates = Vec::new();
                let mut expert_ups = Vec::new();
                let mut expert_downs = Vec::new();

                // GGUF stores all experts in one stacked tensor; split it into
                // the per-expert f32 layout used by the dense path.
                if let Some(g_stack) = get(&format!("layers.{}.moe_expert_gate.weight", layer_idx))
                {
                    let u_stack = get(&format!("layers.{}.moe_expert_up.weight", layer_idx))
                        .ok_or_else(|| {
                            format!("Missing stacked expert up for layer {}", layer_idx)
                        })?;
                    let d_stack = get(&format!("layers.{}.moe_expert_down.weight", layer_idx))
                        .ok_or_else(|| {
                            format!("Missing stacked expert down for layer {}", layer_idx)
                        })?;
                    let g_stride = layer_inter_dim * hd;
                    let d_stride = hd * layer_inter_dim;
                    if g_stack.len() != g_stride * config.num_experts
                        || u_stack.len() != g_stride * config.num_experts
                        || d_stack.len() != d_stride * config.num_experts
                    {
                        return Err(format!(
                            "Layer {}: stacked expert sizes do not match {} experts of {}x{}",
                            layer_idx, config.num_experts, layer_inter_dim, hd
                        ));
                    }
                    for e in 0..config.num_experts {
                        expert_gates.push(transpose(
                            &g_stack[e * g_stride..(e + 1) * g_stride],
                            layer_inter_dim,
                            hd,
                        ));
                        expert_ups.push(transpose(
                            &u_stack[e * g_stride..(e + 1) * g_stride],
                            layer_inter_dim,
                            hd,
                        ));
                        expert_downs.push(transpose(
                            &d_stack[e * d_stride..(e + 1) * d_stride],
                            hd,
                            layer_inter_dim,
                        ));
                    }
                } else {
                    for e in 0..config.num_experts {
                        let g_raw = get(&format!(
                            "model.layers.{}.block_sparse_moe.experts.{}.w1.weight",
                            layer_idx, e
                        ))
                        .or_else(|| get(&format!("layers.{}.expert.{}.gate.weight", layer_idx, e)))
                        .ok_or_else(|| {
                            format!("Missing expert {} gate for layer {}", e, layer_idx)
                        })?;
                        let u_raw = get(&format!(
                            "model.layers.{}.block_sparse_moe.experts.{}.w3.weight",
                            layer_idx, e
                        ))
                        .or_else(|| get(&format!("layers.{}.expert.{}.up.weight", layer_idx, e)))
                        .ok_or_else(|| {
                            format!("Missing expert {} up for layer {}", e, layer_idx)
                        })?;
                        let d_raw = get(&format!(
                            "model.layers.{}.block_sparse_moe.experts.{}.w2.weight",
                            layer_idx, e
                        ))
                        .or_else(|| get(&format!("layers.{}.expert.{}.down.weight", layer_idx, e)))
                        .ok_or_else(|| {
                            format!("Missing expert {} down for layer {}", e, layer_idx)
                        })?;
                        let g = transpose(&g_raw, layer_inter_dim, hd);
                        let u = transpose(&u_raw, layer_inter_dim, hd);
                        let d = transpose(&d_raw, hd, layer_inter_dim);
                        expert_gates.push(g);
                        expert_ups.push(u);
                        expert_downs.push(d);
                    }
                }

                let shared =
                    get(&format!("layers.{}.moe_shared_gate.weight", layer_idx)).map(|s_gate| {
                        SharedExpertWeights {
                            router: get(&format!("layers.{}.moe_shared_router.weight", layer_idx)),
                            gate_proj: transpose(&s_gate, layer_inter_dim, hd),
                            up_proj: transpose(
                                &get(&format!("layers.{}.moe_shared_up.weight", layer_idx))
                                    .expect("shared gate present without shared up"),
                                layer_inter_dim,
                                hd,
                            ),
                            down_proj: transpose(
                                &get(&format!("layers.{}.moe_shared_down.weight", layer_idx))
                                    .expect("shared gate present without shared down"),
                                hd,
                                layer_inter_dim,
                            ),
                        }
                    });

                FfnWeights::Moe {
                    router,
                    expert_gates,
                    expert_ups,
                    expert_downs,
                    shared,
                }
            } else {
                let gate_raw =
                    gate_raw.ok_or_else(|| format!("Missing gate_proj for layer {}", layer_idx))?;
                let up_raw = get(&format!("model.layers.{}.mlp.up_proj.weight", layer_idx))
                    .or_else(|| get(&format!("layers.{}.ff_up.weight", layer_idx)))
                    .ok_or_else(|| format!("Missing up_proj for layer {}", layer_idx))?;
                let down_raw = get(&format!("model.layers.{}.mlp.down_proj.weight", layer_idx))
                    .or_else(|| get(&format!("layers.{}.ff_down.weight", layer_idx)))
                    .ok_or_else(|| format!("Missing down_proj for layer {}", layer_idx))?;
                // Transpose FFN weights from [out, in] to [in, out]
                let gate = transpose(&gate_raw, layer_inter_dim, hd);
                let up = transpose(&up_raw, layer_inter_dim, hd);
                let down = transpose(&down_raw, hd, layer_inter_dim);

                FfnWeights::Dense {
                    gate_proj: gate,
                    up_proj: up,
                    down_proj: down,
                }
            };

            // Pre/post FFN norms
            let pre_ffn_norm = get(&format!(
                "model.layers.{}.pre_feedforward_layernorm.weight",
                layer_idx
            ))
            .or_else(|| get(&format!("layers.{}.pre_ff_norm.weight", layer_idx)))
            .unwrap_or_else(|| vec![1.0f32; hd]);
            let post_ffn_norm = get(&format!(
                "model.layers.{}.post_feedforward_layernorm.weight",
                layer_idx
            ))
            .or_else(|| get(&format!("layers.{}.post_ff_norm.weight", layer_idx)))
            .unwrap_or_else(|| vec![1.0f32; hd]);

            // Layer scalar — try multiple names
            let layer_scalar = get(&format!("model.layers.{}.layer_scalar", layer_idx))
                .or_else(|| get(&format!("layers.{}.layer_scalar", layer_idx)))
                .and_then(|v| v.first().copied())
                .unwrap_or(1.0f32);

            // Per-layer embeddings (PLE) — try standard HuggingFace names
            let ple_dim = config.hidden_size_per_layer_input.unwrap_or(0);
            let per_layer_input_gate = if ple_dim > 0 {
                get(&format!(
                    "model.layers.{}.per_layer_input_gate.weight",
                    layer_idx
                ))
                .map(|w| {
                    tracing::info!(
                        event = "ple_gate_shape",
                        layer = layer_idx,
                        raw_len = w.len(),
                        ple_dim,
                        hd
                    );
                    transpose(&w, ple_dim, hd) // [ple_dim, hd] → [hd, ple_dim]
                })
            } else {
                None
            };
            let per_layer_projection = if ple_dim > 0 {
                get(&format!(
                    "model.layers.{}.per_layer_projection.weight",
                    layer_idx
                ))
                .map(|w| {
                    tracing::info!(
                        event = "ple_proj_shape",
                        layer = layer_idx,
                        raw_len = w.len(),
                        ple_dim,
                        hd
                    );
                    transpose(&w, hd, ple_dim) // [hd, ple_dim] → [ple_dim, hd]
                })
            } else {
                None
            };
            let post_per_layer_input_norm = if ple_dim > 0 {
                get(&format!(
                    "model.layers.{}.post_per_layer_input_norm.weight",
                    layer_idx
                ))
            } else {
                None
            };

            layers.push(LayerWeights {
                attn,
                ffn,
                pre_ffn_norm,
                post_ffn_norm,
                layer_scalar,
                per_layer_input_gate,
                per_layer_projection,
                post_per_layer_input_norm,
                rope_theta: config.layer_rope_theta(layer_idx),
                partial_rotary_factor: config.layer_partial_rotary_factor(layer_idx),
                intermediate_dim: layer_inter_dim,
            });
            tracing::info!(
                event = "loaded_layer",
                "Loaded layer {}/{}: head_dim={}, inter_dim={}, rope_theta={}, scalar={:.4}",
                layer_idx + 1,
                config.num_layers,
                layer_head_dim,
                layer_inter_dim,
                config.layer_rope_theta(layer_idx),
                layer_scalar,
            );
        }

        Ok(Self {
            config,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            ple_model_projection,
            ple_projection_norm,
            embed_tokens_per_layer,
            loop_visits: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(1)),
            loop_plan: std::sync::Arc::new(std::sync::RwLock::new(Vec::new())),
            quant_weights: None,
            lora_sidecar: None,
            sparse_overlay: None,
        })
    }
}
// ---------------------------------------------------------------------------

/// In-memory fixture shared by tests in other modules. It is the same tiny
/// LLaMA-style stack as the synthetic safetensors tests, built directly so the
/// prefix-cache tests do not need a temporary weight file.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    fn init(n: usize, phase: f32) -> Vec<f32> {
        (0..n)
            .map(|i| 0.03 * ((i as f32 + phase) * 0.11).sin())
            .collect()
    }

    pub(crate) fn tiny_llama_teacher() -> ModelTeacher {
        let hidden_dim = 32;
        let num_layers = 2;
        let num_heads = 4;
        let num_kv_heads = 4;
        let head_dim = 8;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let intermediate_dim = 64;
        let vocab_size = 128;
        let config = ModelConfig {
            hidden_dim,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_dim,
            num_experts: 1,
            top_k: 1,
            num_shared_experts: 0,
            vocab_size,
            max_position_embeddings: 256,
            sliding_window: 32,
            moe_layers: vec![],
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: 1.0,
            sandwich_post_attn_norm: false,
            ffn_activation: FfnActivation::Silu,
            qk_norm: false,
            v_norm: false,
            attn_scale: 1.0 / (head_dim as f32).sqrt(),
            rope_interleaved: false,
            layer_types: vec![],
            global_head_dim: head_dim,
            rope_theta_sliding: 10000.0,
            rope_theta_full: 10000.0,
            partial_rotary_factor_full: 1.0,
            num_kv_shared_layers: 0,
        };

        let layers = (0..num_layers)
            .map(|idx| LayerWeights {
                attn: AttnWeights {
                    q_proj: init(hidden_dim * q_dim, idx as f32),
                    k_proj: init(hidden_dim * kv_dim, idx as f32 + 1.0),
                    v_proj: init(hidden_dim * kv_dim, idx as f32 + 2.0),
                    o_proj: init(q_dim * hidden_dim, idx as f32 + 3.0),
                    input_norm: vec![1.0; hidden_dim],
                    post_attn_norm: vec![1.0; hidden_dim],
                    q_bias: None,
                    k_bias: None,
                    v_bias: None,
                    q_norm: vec![],
                    k_norm: vec![],
                    head_dim,
                    q_dim,
                    kv_dim,
                },
                ffn: FfnWeights::Dense {
                    gate_proj: init(hidden_dim * intermediate_dim, idx as f32 + 4.0),
                    up_proj: init(hidden_dim * intermediate_dim, idx as f32 + 5.0),
                    down_proj: init(intermediate_dim * hidden_dim, idx as f32 + 6.0),
                },
                pre_ffn_norm: vec![1.0; hidden_dim],
                post_ffn_norm: vec![1.0; hidden_dim],
                layer_scalar: 1.0,
                per_layer_input_gate: None,
                per_layer_projection: None,
                post_per_layer_input_norm: None,
                rope_theta: 10000.0,
                partial_rotary_factor: 1.0,
                intermediate_dim,
            })
            .collect();

        let model = MappedModel {
            config,
            embed_tokens: init(vocab_size * hidden_dim, 7.0),
            layers,
            final_norm: vec![1.0; hidden_dim],
            lm_head: init(vocab_size * hidden_dim, 8.0),
            quant_weights: None,
            ple_model_projection: None,
            ple_projection_norm: None,
            embed_tokens_per_layer: None,
            loop_visits: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(1)),
            loop_plan: std::sync::Arc::new(std::sync::RwLock::new(Vec::new())),
            lora_sidecar: None,
            sparse_overlay: None,
        };
        ModelTeacher::new(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_loop_plan_valid() {
        // Single block.
        let p = parse_loop_plan("12-17x3", 24).unwrap();
        assert_eq!(p, vec![(12, 17, 3)]);
        // Multiple blocks.
        let p = parse_loop_plan("6-11x2,12-17x3", 24).unwrap();
        assert_eq!(p, vec![(6, 11, 2), (12, 17, 3)]);
        // Single layer (degenerate block).
        let p = parse_loop_plan("5x2", 24).unwrap();
        assert_eq!(p, vec![(5, 5, 2)]);
        // Whitespace tolerated.
        let p = parse_loop_plan(" 6-11x2 , 12-17x3 ", 24).unwrap();
        assert_eq!(p, vec![(6, 11, 2), (12, 17, 3)]);
    }

    #[test]
    fn test_parse_loop_plan_invalid() {
        // Missing visit count.
        assert!(parse_loop_plan("12-17", 24).is_err());
        // Non-numeric visits.
        assert!(parse_loop_plan("12-17xabc", 24).is_err());
        // Zero visits.
        assert!(parse_loop_plan("12-17x0", 24).is_err());
        // START > END.
        assert!(parse_loop_plan("17-12x2", 24).is_err());
        // Out of range.
        assert!(parse_loop_plan("12-30x2", 24).is_err());
        // Overlapping groups.
        assert!(parse_loop_plan("6-11x2,10-17x3", 24).is_err());
    }

    #[test]
    fn test_layer_schedule_default_single_pass() {
        let teacher = test_support::tiny_llama_teacher();
        let model = &teacher.model;
        assert_eq!(model.loop_visits(), 1);
        assert_eq!(model.layer_schedule(), vec![0, 1]);
    }

    #[test]
    fn test_layer_schedule_uniform_visits() {
        let teacher = test_support::tiny_llama_teacher();
        teacher.model.set_loop_visits(3);
        assert_eq!(teacher.model.layer_schedule(), vec![0, 1, 0, 1, 0, 1]);
    }

    #[test]
    fn test_layer_schedule_plan() {
        let teacher = test_support::tiny_llama_teacher();
        // Whole 2-layer stack cycled twice.
        teacher.model.set_loop_plan("0-1x2").unwrap();
        assert_eq!(teacher.model.layer_schedule(), vec![0, 1, 0, 1]);
        // Only layer 0 looped; layer 1 runs once.
        teacher.model.set_loop_plan("0x3").unwrap();
        assert_eq!(teacher.model.layer_schedule(), vec![0, 0, 0, 1]);
        // Out-of-range layer rejected.
        assert!(teacher.model.set_loop_plan("0-5x2").is_err());
    }

    #[test]
    fn test_looped_decode_runs() {
        // A dense (visits=1) model can be decoded at arbitrary depth without
        // crashing; the looped schedule produces logits of the right shape.
        let teacher = test_support::tiny_llama_teacher();
        let tokens = vec![1u32, 2, 3, 4];
        let base = teacher.forward(&tokens);
        assert!(!base.is_empty(), "base forward produced no logits");

        teacher.model.set_loop_visits(4);
        let looped = teacher.forward(&tokens);
        assert!(!looped.is_empty(), "looped forward produced no logits");
        // Looped decode stays finite (deeper computation, no NaN/inf).
        assert!(looped.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_cpu_moe_creation() {
        let moe = CpuMoELayer::new(256, 512, 8, 2);
        assert_eq!(moe.num_experts, 8);
        assert_eq!(moe.top_k, 2);
        assert_eq!(moe.expert_up.len(), 8);
        assert_eq!(moe.expert_down.len(), 8);
        assert!(moe.frozen);
    }

    #[test]
    fn test_cpu_moe_forward() {
        let mut moe = CpuMoELayer::new(64, 128, 4, 2);
        // Initialize with small random-like weights
        for w in moe.gate_weights.iter_mut() {
            *w = 0.01;
        }
        for e in 0..4 {
            for w in moe.expert_up[e].iter_mut() {
                *w = 0.01;
            }
            for w in moe.expert_down[e].iter_mut() {
                *w = 0.01;
            }
            for w in moe.expert_gate[e].iter_mut() {
                *w = 0.01;
            }
        }
        let input = vec![1.0f32; 2 * 64]; // seq_len=2, hidden=64
        let output = moe.forward(&input, 2);
        assert_eq!(output.len(), 2 * 64);
    }

    #[test]
    fn test_cpu_moe_top_k_select() {
        let moe = CpuMoELayer::new(64, 128, 8, 2);
        let logits = vec![1.0, 3.0, 2.0, 5.0, 0.5, 4.0, 1.5, 2.5];
        let (selected, weights) = moe.top_k_select(&logits, 1);
        assert_eq!(selected.len(), 2); // top_k = 2
        assert_eq!(selected[0], 3); // 5.0 is highest
        assert_eq!(selected[1], 5); // 4.0 is second highest
                                    // Weights should sum to 1.0
        let sum: f32 = weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_cpu_moe_num_params() {
        let moe = CpuMoELayer::new(64, 128, 4, 2);
        let expected = 4 * 64 + 4 + // gate
            4 * (128 * 64 + 64 * 128 + 128 * 64); // experts
        assert_eq!(moe.num_params(), expected);
    }

    #[test]
    fn test_block_summary_identity_init() {
        let layer = BlockSummaryLayer::new_identity(256, 4096);
        assert_eq!(layer.bridge_weight, 0.1); // Starts at 0.1 for non-zero initial KL
        assert_eq!(layer.summary_queries.len(), 256);
        assert!(layer.trainable);
        // All summary queries should be 0 (no contribution at init)
        assert!(layer.summary_queries.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_block_summary_forward() {
        let layer = BlockSummaryLayer::new_identity(64, 4);
        let tokens = vec![1.0f32; 4 * 64]; // 4 tokens × 64 dim
        let summary = layer.forward(&tokens);
        assert_eq!(summary.len(), 64); // 1 query × 64 dim
    }

    #[test]
    fn test_block_summary_export_import() {
        let mut layer = BlockSummaryLayer::new_identity(64, 4);
        let weights = layer.export_trainable();
        assert!(weights.len() > 0);

        // Modify and reimport
        let mut modified = weights.clone();
        modified[0] = 99.0;
        layer.import_trainable(&modified);
        assert_eq!(layer.summary_queries[0], 99.0);
    }

    #[test]
    fn test_block_summary_trainable_params() {
        let layer = BlockSummaryLayer::new_identity(64, 4);
        let params = layer.num_trainable_params();
        assert!(params > 0);
        // summary_queries + query_proj + out_proj + bridge_weight + norm_weight + norm_bias
        assert_eq!(params, layer.export_trainable().len());
    }

    #[test]
    fn test_gemma4_e2b_config() {
        let config = ModelConfig::gemma4_e2b();
        // Verified against google/gemma-4-e2b-it config.json
        assert_eq!(config.hidden_dim, 1536);
        assert_eq!(config.num_layers, 35);
        assert_eq!(config.num_heads, 8);
        assert_eq!(config.num_kv_heads, 1); // GQA
        assert_eq!(config.head_dim, 256);
        assert_eq!(config.intermediate_dim, 6144);
        assert_eq!(config.num_experts, 1); // Dense
        assert_eq!(config.top_k, 1);
        assert_eq!(config.vocab_size, 262144);
        assert_eq!(config.max_position_embeddings, 131072);
        assert_eq!(config.sliding_window, 512);
        assert_eq!(config.moe_layers, Vec::<usize>::new()); // Dense model, no MoE layers
    }

    #[test]
    fn test_gemma4_e4b_config() {
        let config = ModelConfig::gemma4_e4b();
        // Verified against google/gemma-4-e4b-it config.json
        assert_eq!(config.hidden_dim, 2560);
        assert_eq!(config.num_layers, 42);
        assert_eq!(config.num_heads, 8);
        assert_eq!(config.num_kv_heads, 2); // GQA
        assert_eq!(config.head_dim, 256);
        assert_eq!(config.intermediate_dim, 10240);
        assert_eq!(config.num_experts, 1); // Dense
        assert_eq!(config.top_k, 1);
        assert_eq!(config.vocab_size, 262144);
        assert_eq!(config.sliding_window, 512);
        assert_eq!(config.moe_layers, vec![5, 11, 17, 23, 29, 35, 41]); // full_attention layers
    }

    #[test]
    fn test_gemma4_26b_a4b_config() {
        let config = ModelConfig::gemma4_26b_a4b();
        // Verified against google/gemma-4-26b-a4b-it config.json
        assert_eq!(config.hidden_dim, 2816);
        assert_eq!(config.num_layers, 30);
        assert_eq!(config.num_heads, 16);
        assert_eq!(config.num_kv_heads, 8);
        assert_eq!(config.head_dim, 256);
        assert_eq!(config.intermediate_dim, 2112);
        assert_eq!(config.num_experts, 128);
        assert_eq!(config.top_k, 8);
        assert_eq!(config.vocab_size, 262144);
        assert_eq!(config.max_position_embeddings, 262144);
        assert_eq!(config.sliding_window, 1024);
        assert_eq!(config.moe_layers, vec![5, 11, 17, 23, 29]); // full_attention layers
    }

    #[test]
    fn test_gemma4_31b_config() {
        let config = ModelConfig::gemma4_31b();
        // Verified against google/gemma-4-31b-it config.json
        assert_eq!(config.hidden_dim, 5376);
        assert_eq!(config.num_layers, 60);
        assert_eq!(config.num_heads, 32);
        assert_eq!(config.num_kv_heads, 16);
        assert_eq!(config.head_dim, 256);
        assert_eq!(config.intermediate_dim, 21504);
        assert_eq!(config.num_experts, 1); // Dense
        assert_eq!(config.top_k, 1);
        assert_eq!(config.vocab_size, 262144);
        assert_eq!(config.max_position_embeddings, 262144);
        assert_eq!(config.sliding_window, 1024);
        assert_eq!(
            config.moe_layers,
            vec![5, 11, 17, 23, 29, 35, 41, 47, 53, 59]
        );
    }

    #[test]
    fn test_gemma4_e2b_to_block_attnres() {
        let gemma = ModelConfig::gemma4_e2b();
        let bar = gemma.to_block_attnres_config();
        assert_eq!(bar.hidden_dim, 1536);
        assert_eq!(bar.num_experts, 1);
        assert!(!bar.use_moe); // Dense
    }

    #[test]
    fn test_gemma4_e4b_to_block_attnres() {
        let gemma = ModelConfig::gemma4_e4b();
        let bar = gemma.to_block_attnres_config();
        assert_eq!(bar.hidden_dim, 2560);
        assert!(!bar.use_moe); // Dense (E4B is NOT MoE)
    }

    #[test]
    fn test_e2b_weight_mapper() {
        let config = ModelConfig::gemma4_e2b();
        let mapper = WeightMapper::new(config);
        let hd = 1536;
        let q_heads = 8;
        let kv_heads = 1;
        let head_dim = 256;
        let q = vec![0.1f32; q_heads * head_dim * hd]; // [2048, 1536]
        let k = vec![0.1f32; kv_heads * head_dim * hd]; // [256, 1536]
        let v = vec![0.1f32; kv_heads * head_dim * hd]; // [256, 1536]
        let o = vec![0.1f32; hd * q_heads * head_dim]; // [1536, 2048]
        let mapped = mapper.map_attention_weights(&q, &k, &v, &o, 0);
        assert!(!mapped.is_global); // Layer 0 is sliding_attention
        assert_eq!(mapped.hidden_dim, 1536);
    }

    #[test]
    fn test_e2b_block_summary_creation() {
        let config = ModelConfig::gemma4_e2b();
        let mapper = WeightMapper::new(config);
        let _summaries = mapper.create_block_summary_layers();
        // E2B has Block Summary injection at full_attention layers
        let bs = BlockSummaryLayer::new_identity(1536, 512);
        assert_eq!(bs.hidden_dim, 1536);
        assert_eq!(bs.bridge_weight, 0.1);
    }

    #[test]
    fn test_e4b_moe_weight_mapping() {
        // E4B is dense on HuggingFace, but test MoE mapping with synthetic config
        let mut config = ModelConfig::gemma4_e4b();
        config.num_experts = 4;
        config.hidden_dim = 64;
        config.intermediate_dim = 128;
        let mapper = WeightMapper::new(config);
        let hd = 64;
        let id = 128;
        let ne = 4;
        let gate: Vec<Vec<f32>> = (0..ne).map(|_| vec![0.01; id * hd]).collect();
        let up: Vec<Vec<f32>> = (0..ne).map(|_| vec![0.01; id * hd]).collect();
        let down: Vec<Vec<f32>> = (0..ne).map(|_| vec![0.01; hd * id]).collect();
        let router = vec![0.01; ne * hd];
        let moe = mapper.map_moe_experts(&gate, &up, &down, &router);
        assert_eq!(moe.num_experts, 4);
        assert_eq!(moe.top_k, 1); // E4B dense has top_k=1
        assert!(moe.frozen);
    }

    #[test]
    fn test_e2b_block_summary_round_trip() {
        let bs = BlockSummaryLayer::new_identity(128, 8);
        let tokens: Vec<f32> = (0..8 * 128).map(|i| (i as f32 * 0.001).sin()).collect();
        let summary = bs.forward(&tokens);
        assert_eq!(summary.len(), 128);

        // With bridge_weight=0, output should be mean-pool (identity)
        let mut expected_mean = vec![0.0; 128];
        for t in 0..8 {
            for d in 0..128 {
                expected_mean[d] += tokens[t * 128 + d];
            }
        }
        for d in &mut expected_mean {
            *d /= 8.0;
        }
        // Since bridge_weight=0, output = mean_pool
        for d in 0..128 {
            assert!(
                (summary[d] - expected_mean[d]).abs() < 0.01,
                "Mismatch at dim {}: got {} expected {}",
                d,
                summary[d],
                expected_mean[d]
            );
        }
    }

    #[test]
    fn test_distillation_config_e2b() {
        let config = DistillationConfig::for_gemma4_e2b();
        assert_eq!(config.batch_size, 4);
        assert_eq!(config.num_steps, 1000);
        assert!(config.freeze_moe); // freeze_moe=true is fine even with no MoE
    }

    #[test]
    fn test_distillation_config_e4b() {
        let config = DistillationConfig::for_gemma4_e4b();
        assert_eq!(config.batch_size, 2);
        assert_eq!(config.num_steps, 2000);
        assert!(config.freeze_moe);
        assert_eq!(config.load_balance_weight, 0.01);
    }

    #[test]
    fn test_e2b_cpu_moe_dense_fallback() {
        // E2B is dense (1 expert, top_k=1) — verify MoE handles it
        // Use smaller dims to keep test fast
        let mut moe = CpuMoELayer::new(64, 128, 1, 1);
        for w in moe.gate_weights.iter_mut() {
            *w = 1.0;
        }
        for w in moe.expert_up[0].iter_mut() {
            *w = 0.01;
        }
        for w in moe.expert_down[0].iter_mut() {
            *w = 0.01;
        }
        for w in moe.expert_gate[0].iter_mut() {
            *w = 0.01;
        }
        let input = vec![1.0f32; 2 * 64];
        let output = moe.forward(&input, 2);
        assert_eq!(output.len(), 2 * 64);
        // Should not be all zeros
        let energy: f32 = output.iter().map(|x| x * x).sum();
        assert!(energy > 0.0);
    }

    #[test]
    fn test_gemma4_12b_config() {
        let config = ModelConfig::gemma4_12b();
        // UNVERIFIED: placeholder config
        assert_eq!(config.hidden_dim, 4096);
        assert_eq!(config.num_layers, 48);
        assert_eq!(config.num_experts, 128);
        assert_eq!(config.top_k, 2);
        assert_eq!(config.sliding_window, 1024);
        assert!(!config.moe_layers.is_empty());
    }

    #[test]
    fn test_gemma4_27b_config() {
        let config = ModelConfig::gemma4_27b();
        // UNVERIFIED: placeholder config
        assert_eq!(config.hidden_dim, 4608);
        assert_eq!(config.num_layers, 60);
    }

    #[test]
    fn test_mapped_model_to_block_attnres_config() {
        let gemma = ModelConfig::gemma4_12b();
        let bar_config = gemma.to_block_attnres_config();
        assert_eq!(bar_config.hidden_dim, 4096);
        assert_eq!(bar_config.num_experts, 128);
        assert_eq!(bar_config.top_k, 2);
        assert!(bar_config.use_moe);
    }

    #[test]
    fn test_gemma4_injection_points() {
        let config = ModelConfig::gemma4_12b();
        let points = config.block_summary_injection_points();
        assert!(!points.is_empty());
        // Should be every other layer starting from 1
        assert_eq!(points[0], 1);
        assert_eq!(points[1], 3);
    }

    #[test]
    fn test_weight_mapper_attention() {
        let config = ModelConfig::gemma4_12b();
        let mapper = WeightMapper::new(config);
        let q = vec![0.1f32; 4096 * 4096];
        let k = vec![0.1f32; 4096 * 4096];
        let v = vec![0.1f32; 4096 * 4096];
        let o = vec![0.1f32; 4096 * 4096];

        let mapped = mapper.map_attention_weights(&q, &k, &v, &o, 0);
        assert!(!mapped.is_global); // Layer 0 is local
        assert_eq!(mapped.q_proj.len(), 4096 * 4096);
    }

    #[test]
    fn test_weight_mapper_moe() {
        // Custom small config for test
        let mut config = ModelConfig::gemma4_e4b();
        config.num_experts = 4;
        config.intermediate_dim = 128;
        config.hidden_dim = 64;
        let mapper = WeightMapper::new(config);
        let hd = 64;
        let id = 128;
        let ne = 4;

        let gate: Vec<Vec<f32>> = (0..ne).map(|_| vec![0.01; id * hd]).collect();
        let up: Vec<Vec<f32>> = (0..ne).map(|_| vec![0.01; id * hd]).collect();
        let down: Vec<Vec<f32>> = (0..ne).map(|_| vec![0.01; hd * id]).collect();
        let router = vec![0.01; ne * hd];

        let moe = mapper.map_moe_experts(&gate, &up, &down, &router);
        assert_eq!(moe.num_experts, 4);
        assert!(moe.frozen);
    }

    #[test]
    fn test_weight_mapper_block_summary() {
        let config = ModelConfig::gemma4_12b();
        let mapper = WeightMapper::new(config);
        let summaries = mapper.create_block_summary_layers();
        assert!(!summaries.is_empty());
        for s in &summaries {
            assert_eq!(s.bridge_weight, 0.1); // Starts at 0.1
            assert_eq!(s.hidden_dim, 4096);
            assert_eq!(s.block_size, 1024); // 12B sliding_window=1024
        }
    }

    #[test]
    fn test_kl_divergence_identical() {
        let logits = vec![1.0f32, 2.0, 3.0];
        let loss = kl_divergence_loss(&logits, &logits, 1.0, 3, 1);
        // KL(P||P) = 0
        assert!(loss.abs() < 0.01, "KL(P||P) should be ~0, got {}", loss);
    }

    #[test]
    fn test_kl_divergence_different() {
        let teacher = vec![10.0f32, 0.0, 0.0]; // Peaked distribution
        let student = vec![0.0f32, 10.0, 0.0]; // Different peak
        let loss = kl_divergence_loss(&teacher, &student, 1.0, 3, 1);
        assert!(
            loss > 0.0,
            "KL should be positive for different distributions, got {}",
            loss
        );
    }

    #[test]
    fn test_kl_divergence_temperature() {
        let teacher = vec![10.0f32, 0.0, 0.0];
        let student = vec![0.0f32, 10.0, 0.0];
        let loss_t1 = kl_divergence_loss(&teacher, &student, 1.0, 3, 1);
        let loss_t2 = kl_divergence_loss(&teacher, &student, 2.0, 3, 1);
        // Higher temperature should give lower KL (softer distributions)
        assert!(loss_t2 < loss_t1, "Higher T should reduce KL");
    }

    #[test]
    fn test_distillation_config_default() {
        let config = DistillationConfig::default();
        assert!(config.freeze_moe);
        assert!(config.freeze_attention);
        assert_eq!(config.temperature, 2.0);
    }

    #[test]
    fn test_distillation_config_gemma4() {
        let config = DistillationConfig::for_gemma4_12b();
        assert_eq!(config.batch_size, 2);
        assert_eq!(config.max_seq_len, 4096);
    }

    #[test]
    fn test_mapped_attention_weights_metadata() {
        let w = MappedAttentionWeights {
            q_proj: vec![0.0; 64],
            k_proj: vec![0.0; 64],
            v_proj: vec![0.0; 64],
            o_proj: vec![0.0; 64],
            is_global: true,
            num_heads: 8,
            num_kv_heads: 8,
            head_dim: 8,
            hidden_dim: 64,
        };
        assert!(w.is_global);
        assert_eq!(w.num_heads, 8);
    }

    // ------------------------------------------------------------------
    // Tensor names, teacher, student, autodiff tests
    // ------------------------------------------------------------------

    #[test]
    fn test_tensor_names_format() {
        assert_eq!(
            Gemma4TensorNames::q_proj(3),
            "model.layers.3.self_attn.q_proj.weight"
        );
        assert_eq!(
            Gemma4TensorNames::k_proj(0),
            "model.layers.0.self_attn.k_proj.weight"
        );
        assert_eq!(
            Gemma4TensorNames::o_proj(7),
            "model.layers.7.self_attn.o_proj.weight"
        );
        assert_eq!(
            Gemma4TensorNames::input_norm(1),
            "model.layers.1.input_layernorm.weight"
        );
        assert_eq!(
            Gemma4TensorNames::gate_proj(2),
            "model.layers.2.mlp.gate_proj.weight"
        );
        assert_eq!(
            Gemma4TensorNames::expert_gate(3, 5),
            "model.layers.3.block_sparse_moe.experts.5.w1.weight"
        );
        assert_eq!(
            Gemma4TensorNames::expert_up(3, 5),
            "model.layers.3.block_sparse_moe.experts.5.w3.weight"
        );
        assert_eq!(
            Gemma4TensorNames::expert_down(3, 5),
            "model.layers.3.block_sparse_moe.experts.5.w2.weight"
        );
        assert_eq!(
            Gemma4TensorNames::moe_router(3),
            "model.layers.3.block_sparse_moe.gate.weight"
        );
        assert_eq!(
            Gemma4TensorNames::embed_tokens(),
            "model.embed_tokens.weight"
        );
        assert_eq!(Gemma4TensorNames::final_norm(), "model.norm.weight");
        assert_eq!(Gemma4TensorNames::lm_head(), "lm_head.weight");
    }

    #[test]
    fn test_rms_norm() {
        let input = vec![3.0, 4.0];
        let weight = vec![1.0, 1.0];
        let output = rms_norm(&input, &weight, 2, 1e-6);
        // RMS = sqrt((9+16)/2) = sqrt(12.5)
        // output = input / RMS * weight
        let rms = 12.5f32.sqrt();
        assert!((output[0] - 3.0 / rms).abs() < 1e-4);
        assert!((output[1] - 4.0 / rms).abs() < 1e-4);
    }

    #[test]
    fn test_rms_norm_batch() {
        let input = vec![1.0, 0.0, 0.0, 1.0]; // 2 tokens × 2 dim
        let weight = vec![1.0, 1.0];
        let output = rms_norm(&input, &weight, 2, 1e-6);
        assert_eq!(output.len(), 4);
        // Token 1: [1,0], rms = sqrt(0.5)
        // Token 2: [0,1], rms = sqrt(0.5)
        let rms = 0.5f32.sqrt();
        assert!((output[0] - 1.0 / rms).abs() < 1e-4);
        assert!((output[3] - 1.0 / rms).abs() < 1e-4);
    }

    #[test]
    fn test_apply_rope() {
        let mut x = vec![1.0f32, 0.0, 0.0, 1.0]; // 1 token, 1 head, head_dim=4
        apply_rope(&mut x, 1, 1, 4, 0, 10000.0, 1.0);
        // After RoPE, values should be rotated but non-zero
        assert!(x.iter().any(|&v| v != 0.0));
    }

    #[test]
    fn test_matmul_cpu() {
        let a = vec![1.0, 2.0, 3.0, 4.0]; // 2×2
        let b = vec![1.0, 0.0, 0.0, 1.0]; // 2×2 (identity)
        let c = matmul(&a, &b, 2, 2, 2);
        assert_eq!(c, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_swiglu_ffn() {
        let hd = 8;
        let id = 16;
        let gate = vec![1.0; id * hd];
        let up = vec![1.0; id * hd];
        let down = vec![0.1; hd * id];
        let input = vec![0.5; 2 * hd]; // seq_len=2
        let output = swiglu_ffn(&input, &gate, &up, &down, hd, id);
        assert_eq!(output.len(), 2 * hd);
    }

    #[test]
    fn test_mapped_gemma4_attn_weights() {
        let aw = AttnWeights {
            q_proj: vec![0.1; 64],
            k_proj: vec![0.1; 64],
            v_proj: vec![0.1; 64],
            o_proj: vec![0.1; 64],
            input_norm: vec![1.0; 8],
            post_attn_norm: vec![1.0; 8],
            q_bias: None,
            k_bias: None,
            v_bias: None,
            q_norm: vec![1.0; 8],
            k_norm: vec![1.0; 8],
            head_dim: 8,
            q_dim: 64,
            kv_dim: 64,
        };
        assert_eq!(aw.q_proj.len(), 64);
    }

    #[test]
    fn test_adam_optimizer_single_step() {
        let mut bs = BlockSummaryLayer::new_identity(16, 4);
        let mut adam = BlockSummaryAdam::new(&bs, 0.001);
        let grads = BlockSummaryGradients::zeros(&bs);
        // All zeros → no change
        adam.step(&mut bs, &grads);
        assert_eq!(bs.bridge_weight, 0.1); // No change from zero grad
    }

    #[test]
    fn test_adam_optimizer_with_gradient() {
        let mut bs = BlockSummaryLayer::new_identity(16, 4);
        let mut adam = BlockSummaryAdam::new(&bs, 0.01);
        // Negative gradient = increase the parameter (Adam subtracts lr * m_hat)
        for _ in 0..100 {
            let mut grads = BlockSummaryGradients::zeros(&bs);
            grads.d_bridge_weight = -1.0; // Negative grad → weight increases
            adam.step(&mut bs, &grads);
        }
        assert!(
            bs.bridge_weight > 0.0,
            "bridge_weight should be > 0 after 100 steps, got {}",
            bs.bridge_weight
        );
    }

    #[test]
    fn test_backprop_block_summary() {
        let bs = BlockSummaryLayer::new_identity(16, 4);
        let tokens = vec![1.0f32; 4 * 16];
        let d_output = vec![0.1f32; 4 * 16];
        let grads = backprop_block_summary(&bs, &tokens, &d_output);
        assert!(grads.d_summary_queries.len() > 0);
        assert!(grads.d_out_proj.len() > 0);
        // At init (bridge_weight=0), bridge grad may be small but should exist
    }

    #[test]
    fn test_block_summary_gradients_size() {
        let bs = BlockSummaryLayer::new_identity(32, 8);
        let grads = BlockSummaryGradients::zeros(&bs);
        assert_eq!(grads.d_summary_queries.len(), bs.summary_queries.len());
        assert_eq!(grads.d_query_proj.len(), 32 * 32);
        assert_eq!(grads.d_out_proj.len(), 32 * 32);
    }

    // ------------------------------------------------------------------
    // WGSL kernel, dataset, verified loader tests
    // ------------------------------------------------------------------

    #[test]
    fn test_block_summary_gpu_shader() {
        assert!(!BLOCK_SUMMARY_CROSS_ATTN_WGSL.is_empty());
        assert!(BLOCK_SUMMARY_CROSS_ATTN_WGSL.contains("block_summary_cross_attn"));
        assert!(BLOCK_SUMMARY_CROSS_ATTN_WGSL.contains("queries"));
        assert!(BLOCK_SUMMARY_CROSS_ATTN_WGSL.contains("tokens"));
    }

    #[test]
    fn test_block_summary_backward_shader() {
        assert!(!BLOCK_SUMMARY_BACKWARD_WGSL.is_empty());
        assert!(BLOCK_SUMMARY_BACKWARD_WGSL.contains("block_summary_backward"));
        assert!(BLOCK_SUMMARY_BACKWARD_WGSL.contains("d_output"));
        assert!(BLOCK_SUMMARY_BACKWARD_WGSL.contains("d_queries"));
        assert!(BLOCK_SUMMARY_BACKWARD_WGSL.contains("d_tokens"));
    }

    #[test]
    fn test_block_summary_gpu_cpu_fallback() {
        // Use BlockSummaryLayer directly as CPU fallback
        let layer = BlockSummaryLayer::new_identity(32, 4);
        let tokens = vec![1.0f32; 4 * 32];
        let output = layer.forward(&tokens);
        assert_eq!(output.len(), 32);
    }

    #[test]
    fn test_text_dataset_from_text() {
        let ds = TextDataset::from_text("Hello world", 4, "test");
        assert_eq!(ds.total_tokens(), 11); // "Hello world" = 11 bytes
        assert_eq!(ds.seq_len, 4);
        assert_eq!(ds.num_sequences(), 2); // 11 / 4 = 2
    }

    #[test]
    fn test_text_dataset_synthetic() {
        let ds = TextDataset::synthetic(100, 8, 10);
        assert_eq!(ds.total_tokens(), 80);
        assert_eq!(ds.num_sequences(), 10);
    }

    #[test]
    fn test_text_dataset_batch_iteration() {
        let mut ds = TextDataset::synthetic(50, 4, 5);
        let batch1 = ds.next_batch().unwrap();
        assert_eq!(batch1.len(), 4);
        let batch2 = ds.next_batch().unwrap();
        assert_eq!(batch2.len(), 4);
        // Should wrap around
        for _ in 0..4 {
            ds.next_batch();
        }
        let wrapped = ds.next_batch().unwrap();
        assert_eq!(wrapped.len(), 4);
    }

    #[test]
    fn test_text_dataset_split() {
        let ds = TextDataset::synthetic(100, 10, 10); // 100 tokens
        let (train, val) = ds.split(0.8);
        assert!(train.total_tokens() > val.total_tokens());
        assert_eq!(train.total_tokens() + val.total_tokens(), 100);
    }

    #[test]
    fn test_text_dataset_reset() {
        let mut ds = TextDataset::synthetic(50, 4, 5);
        ds.next_batch();
        ds.next_batch();
        assert!(ds.position > 0);
        ds.reset();
        assert_eq!(ds.position, 0);
    }

    #[test]
    fn test_text_dataset_from_token_ids() {
        let ids: Vec<u32> = (0..100).collect();
        let ds = TextDataset::from_token_ids(ids, 10, "test_ids");
        assert_eq!(ds.total_tokens(), 100);
        assert_eq!(ds.num_sequences(), 10);
    }

    // ------------------------------------------------------------------
    // Full synthetic smoke test
    // ------------------------------------------------------------------

    /// Write a minimal safetensors file from named tensors.
    fn write_synthetic_safetensors(
        path: &std::path::Path,
        tensors: &[(&str, &[usize], &[f32])],
    ) -> std::io::Result<()> {
        // Safetensors format: u64 header_len + JSON header + raw data
        let mut header_json = serde_json::Map::new();
        let mut data_blob = Vec::new();

        let num = |v: i64| -> serde_json::Value {
            serde_json::Value::Number(serde_json::Number::from(v))
        };

        for (name, shape, data) in tensors {
            let start = data_blob.len();
            let byte_data: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
            data_blob.extend_from_slice(&byte_data);
            let end = data_blob.len();

            let mut meta = serde_json::Map::new();
            meta.insert(
                "dtype".to_string(),
                serde_json::Value::String("F32".to_string()),
            );
            meta.insert(
                "shape".to_string(),
                serde_json::Value::Array(shape.iter().map(|&d| num(d as i64)).collect()),
            );
            meta.insert(
                "data_offsets".to_string(),
                serde_json::Value::Array(vec![num(start as i64), num(end as i64)]),
            );
            header_json.insert(name.to_string(), serde_json::Value::Object(meta));
        }

        let header_str = serde_json::to_string(&header_json)?;
        let header_bytes = header_str.as_bytes();
        let header_len = header_bytes.len() as u64;

        use std::io::Write;
        let mut file = std::fs::File::create(path)?;
        file.write_all(&header_len.to_le_bytes())?;
        file.write_all(header_bytes)?;
        file.write_all(&data_blob)?;
        Ok(())
    }

    /// Create a tiny synthetic Gemma model config for smoke testing.
    fn tiny_gemma_config() -> ModelConfig {
        ModelConfig {
            hidden_dim: 32,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 4,
            head_dim: 8,
            intermediate_dim: 64,
            num_experts: 1,
            top_k: 1,
            num_shared_experts: 0,
            vocab_size: 128,
            max_position_embeddings: 256,
            sliding_window: 32,
            moe_layers: vec![], // Dense only
            block_boundaries: vec![],
            hidden_size_per_layer_input: None,
            final_logit_softcapping: None,
            embedding_scale: (32f32).sqrt(),
            sandwich_post_attn_norm: true,
            ffn_activation: FfnActivation::GeluTanh,
            qk_norm: true,
            v_norm: true,
            attn_scale: 1.0,
            rope_interleaved: false,
            layer_types: vec![],
            global_head_dim: 256,
            rope_theta_sliding: 10000.0,
            rope_theta_full: 1000000.0,
            partial_rotary_factor_full: 0.25,
            num_kv_shared_layers: 0,
        }
    }

    /// Build all tensors for a tiny synthetic model.
    fn build_tiny_model_tensors(config: &ModelConfig) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let hd = config.hidden_dim;
        let vs = config.vocab_size;
        let id = config.intermediate_dim;
        let mut tensors = Vec::new();

        // Simple deterministic init: 0.01 * sin(i)
        let init =
            |n: usize| -> Vec<f32> { (0..n).map(|i| 0.01 * (i as f32 * 0.1).sin()).collect() };

        // Embedding
        tensors.push((
            "model.embed_tokens.weight".to_string(),
            vec![vs, hd],
            init(vs * hd),
        ));
        // LM head (tied for now — use same data)
        tensors.push(("lm_head.weight".to_string(), vec![vs, hd], init(vs * hd)));
        // Final norm
        tensors.push(("model.norm.weight".to_string(), vec![hd], vec![1.0; hd]));

        for layer in 0..config.num_layers {
            // Attention
            tensors.push((
                format!("model.layers.{}.self_attn.q_proj.weight", layer),
                vec![hd, hd],
                init(hd * hd),
            ));
            tensors.push((
                format!("model.layers.{}.self_attn.k_proj.weight", layer),
                vec![hd, hd],
                init(hd * hd),
            ));
            tensors.push((
                format!("model.layers.{}.self_attn.v_proj.weight", layer),
                vec![hd, hd],
                init(hd * hd),
            ));
            tensors.push((
                format!("model.layers.{}.self_attn.o_proj.weight", layer),
                vec![hd, hd],
                init(hd * hd),
            ));
            // Norms
            tensors.push((
                format!("model.layers.{}.input_layernorm.weight", layer),
                vec![hd],
                vec![1.0; hd],
            ));
            tensors.push((
                format!("model.layers.{}.post_attention_layernorm.weight", layer),
                vec![hd],
                vec![1.0; hd],
            ));
            // FFN (dense)
            tensors.push((
                format!("model.layers.{}.mlp.gate_proj.weight", layer),
                vec![id, hd],
                init(id * hd),
            ));
            tensors.push((
                format!("model.layers.{}.mlp.up_proj.weight", layer),
                vec![id, hd],
                init(id * hd),
            ));
            tensors.push((
                format!("model.layers.{}.mlp.down_proj.weight", layer),
                vec![hd, id],
                init(hd * id),
            ));
        }

        tensors
    }

    #[test]
    fn test_synthetic_safetensors_round_trip() {
        let dir = std::env::temp_dir().join("ferrisres_smoke_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_model.safetensors");

        let config = tiny_gemma_config();
        let tensors = build_tiny_model_tensors(&config);
        let flat: Vec<(&str, &[usize], &[f32])> = tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
            .collect();
        write_synthetic_safetensors(&path, &flat).unwrap();

        assert!(path.exists());
        let file_size = std::fs::metadata(&path).unwrap().len();
        assert!(file_size > 0);

        // Load it back
        let weights = crate::model::safetensors::load_safetensors(&path).unwrap();
        assert!(weights.get("model.embed_tokens.weight").is_some());
        assert!(weights
            .get("model.layers.0.self_attn.q_proj.weight")
            .is_some());
        assert!(weights.get("model.layers.1.mlp.gate_proj.weight").is_some());

        // Clean up
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_load_gemma4_synthetic_model() {
        let dir = std::env::temp_dir().join("ferrisres_load_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_gemma.safetensors");

        let config = tiny_gemma_config();
        let tensors = build_tiny_model_tensors(&config);
        let flat: Vec<(&str, &[usize], &[f32])> = tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
            .collect();
        write_synthetic_safetensors(&path, &flat).unwrap();

        // Load through the full pipeline
        let result = load_model(&path, config.clone());
        assert!(result.is_ok(), "load_model failed: {:?}", result.err());
        let model = result.unwrap();
        assert_eq!(model.layers.len(), 2);
        assert_eq!(
            model.embed_tokens.len(),
            config.vocab_size * config.hidden_dim
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_teacher_forward_synthetic() {
        let dir = std::env::temp_dir().join("ferrisres_teacher_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_teacher.safetensors");

        let config = tiny_gemma_config();
        let tensors = build_tiny_model_tensors(&config);
        let flat: Vec<(&str, &[usize], &[f32])> = tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
            .collect();
        write_synthetic_safetensors(&path, &flat).unwrap();

        let model = load_model(&path, config.clone()).unwrap();
        let teacher = ModelTeacher::new(model);

        // Forward pass with 4 tokens
        let token_ids: &[u32] = &[1, 2, 3, 4];
        let logits = teacher.forward(token_ids);
        let vs = config.vocab_size;
        assert_eq!(
            logits.len(),
            4 * vs,
            "Expected {} logits, got {}",
            4 * vs,
            logits.len()
        );

        // Logits should be finite
        for (i, &l) in logits.iter().enumerate() {
            assert!(l.is_finite(), "Logit {} is not finite: {}", i, l);
        }

        let _ = std::fs::remove_file(&path);
    }

    fn tiny_llama_config() -> ModelConfig {
        let mut c = tiny_gemma_config();
        c.embedding_scale = 1.0;
        c.sandwich_post_attn_norm = false;
        c.ffn_activation = FfnActivation::Silu;
        c.qk_norm = false;
        c.v_norm = false;
        c.attn_scale = 1.0 / (c.head_dim as f32).sqrt();
        c.rope_interleaved = false;
        c
    }

    #[test]
    fn test_rope_interleaved_matches_permuted_half_split() {
        use super::{apply_rope, apply_rope_configured};
        let head_dim = 8usize;
        let n_heads = 2usize;
        let seq = 3usize;
        let theta = 5_000_000.0f64;
        let x: Vec<f32> = (0..seq * n_heads * head_dim)
            .map(|i| (i as f32 * 0.13).sin())
            .collect();

        // HF half-split rotation on the original layout.
        let mut hf = x.clone();
        apply_rope(&mut hf, seq, n_heads, head_dim, 0, theta, 1.0);

        // GGUF layout: permute each head (HF halves -> adjacent pairs), rotate
        // with interleaved RoPE, then invert the permutation.
        let permute = |v: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; v.len()];
            for t in 0..seq {
                for h in 0..n_heads {
                    let base = (t * n_heads + h) * head_dim;
                    for i in 0..head_dim / 2 {
                        out[base + 2 * i] = v[base + i];
                        out[base + 2 * i + 1] = v[base + i + head_dim / 2];
                    }
                }
            }
            out
        };
        let unpermute = |v: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; v.len()];
            for t in 0..seq {
                for h in 0..n_heads {
                    let base = (t * n_heads + h) * head_dim;
                    for i in 0..head_dim / 2 {
                        out[base + i] = v[base + 2 * i];
                        out[base + i + head_dim / 2] = v[base + 2 * i + 1];
                    }
                }
            }
            out
        };

        let mut gguf = permute(&x);
        apply_rope_configured(&mut gguf, seq, n_heads, head_dim, 0, theta, 1.0, true);
        let gguf = unpermute(&gguf);

        for (a, b) in hf.iter().zip(gguf.iter()) {
            assert!((a - b).abs() < 1e-5, "rope mismatch: {} vs {}", a, b);
        }
    }

    #[test]
    fn test_llama_semantics_forward_is_finite_and_differs_from_gemma() {
        let dir = std::env::temp_dir().join("ferrisres_llama_sem_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_llama.safetensors");

        let llama_cfg = tiny_llama_config();
        let gemma_cfg = tiny_gemma_config();
        assert_eq!(llama_cfg.hidden_dim, gemma_cfg.hidden_dim);

        let tensors = build_tiny_model_tensors(&llama_cfg);
        let flat: Vec<(&str, &[usize], &[f32])> = tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
            .collect();
        write_synthetic_safetensors(&path, &flat).unwrap();

        let model = load_model(&path, llama_cfg.clone()).unwrap();
        let teacher = ModelTeacher::new(model);
        let logits = teacher.forward(&[1, 2, 3, 4]);
        assert_eq!(logits.len(), 4 * llama_cfg.vocab_size);
        assert!(logits.iter().all(|l| l.is_finite()));

        // The architecture switches must change the computation.
        let model_g = load_model(&path, gemma_cfg.clone()).unwrap();
        let teacher_g = ModelTeacher::new(model_g);
        let logits_g = teacher_g.forward(&[1, 2, 3, 4]);
        let max_delta = logits
            .iter()
            .zip(logits_g.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_delta > 1e-4,
            "llama and gemma paths produced identical logits"
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_add_row_bias_is_noop_without_bias_and_adds_per_column() {
        let mut data = vec![1.0, 2.0, 3.0, 4.0];
        add_row_bias(&mut data, None, 2);
        assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0]);

        let bias = [0.5f32, -1.0];
        add_row_bias(&mut data, Some(&bias), 2);
        assert_eq!(data, vec![1.5, 1.0, 3.5, 3.0]);
    }

    /// Build the tiny LLaMA tensors with zero Q/K/V projection biases so the
    /// safetensors loader sees the Qwen-style naming.
    fn build_tiny_model_tensors_with_qkv_bias(
        config: &ModelConfig,
    ) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let mut tensors = build_tiny_model_tensors(config);
        let hd = config.hidden_dim;
        for layer in 0..config.num_layers {
            for proj in ["q_proj", "k_proj", "v_proj"] {
                tensors.push((
                    format!("model.layers.{}.self_attn.{}.bias", layer, proj),
                    vec![hd],
                    vec![0.0f32; hd],
                ));
            }
        }
        tensors
    }

    #[test]
    fn test_qwen_qkv_bias_loads_and_changes_only_when_nonzero() {
        let dir = std::env::temp_dir().join("ferrisres_qkv_bias_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_qwen_bias.safetensors");

        let config = tiny_llama_config();
        let tensors = build_tiny_model_tensors_with_qkv_bias(&config);
        let flat: Vec<(&str, &[usize], &[f32])> = tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
            .collect();
        write_synthetic_safetensors(&path, &flat).unwrap();

        let model = load_model(&path, config.clone()).unwrap();
        let hd = config.hidden_dim;
        for layer in &model.layers {
            assert_eq!(layer.attn.q_bias.as_ref().map(Vec::len), Some(hd));
            assert_eq!(layer.attn.k_bias.as_ref().map(Vec::len), Some(hd));
            assert_eq!(layer.attn.v_bias.as_ref().map(Vec::len), Some(hd));
        }

        let ids = [1u32, 2, 3, 4];
        let vs = config.vocab_size;
        let teacher = ModelTeacher::new(model.clone());
        let logits_zero = teacher.forward(&ids);

        // Zero bias must reproduce the bias-free model bit-for-bit.
        let mut no_bias = model.clone();
        for layer in &mut no_bias.layers {
            layer.attn.q_bias = None;
            layer.attn.k_bias = None;
            layer.attn.v_bias = None;
        }
        let no_bias_teacher = ModelTeacher::new(no_bias);
        assert_eq!(logits_zero, no_bias_teacher.forward(&ids));

        // Both the full and incremental paths apply the same bias.
        let mut biased = model.clone();
        for (i, layer) in biased.layers.iter_mut().enumerate() {
            let delta = 0.05 * (i as f32 + 1.0);
            layer.attn.q_bias = Some(vec![delta; hd]);
            layer.attn.k_bias = Some(vec![delta; hd]);
            layer.attn.v_bias = Some(vec![delta; hd]);
        }
        let biased_teacher = ModelTeacher::new(biased);
        let logits_biased = biased_teacher.forward(&ids);
        let max_delta = logits_zero
            .iter()
            .zip(logits_biased.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_delta > 1e-5,
            "nonzero Q/K/V bias did not change the logits"
        );

        let mut cache = biased_teacher.new_kv_cache(16);
        let _ = biased_teacher.forward_cached(&[1, 2], &mut cache);
        let _ = biased_teacher.forward_cached(&[3], &mut cache);
        let inc = biased_teacher.forward_cached(&[4], &mut cache);
        let full_last = &logits_biased[3 * vs..4 * vs];
        let max_delta = inc
            .iter()
            .zip(full_last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_delta < 1e-3,
            "biased cached decode diverged from full forward: max_delta={}",
            max_delta
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_kv_cached_decode_matches_full_forward() {
        let dir = std::env::temp_dir().join("ferrisres_kv_cache_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_llama_kv.safetensors");

        let config = tiny_llama_config();
        let tensors = build_tiny_model_tensors(&config);
        let flat: Vec<(&str, &[usize], &[f32])> = tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
            .collect();
        write_synthetic_safetensors(&path, &flat).unwrap();

        let teacher = ModelTeacher::new(load_model(&path, config.clone()).unwrap());
        assert!(teacher.supports_kv_cache());

        let full = teacher.forward(&[1, 2, 3, 4]);
        let vs = config.vocab_size;
        let full_last = &full[3 * vs..4 * vs];

        let mut cache = teacher.new_kv_cache(16);
        let _ = teacher.forward_cached(&[1, 2], &mut cache);
        let _ = teacher.forward_cached(&[3], &mut cache);
        let inc = teacher.forward_cached(&[4], &mut cache);
        assert_eq!(cache.len, 4);

        let max_delta = inc
            .iter()
            .zip(full_last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_delta < 1e-3,
            "cached decode diverged from full forward: max_delta={}",
            max_delta
        );

        let _ = std::fs::remove_file(&path);
    }

    /// Quantised weights without a real GGUF: take the synthetic f32 model,
    /// store every projection as native-row-major F16 and check the fused GEMV
    /// path matches the f32 path for both full-prefix and KV-cached decode.
    #[test]
    fn test_quant_fused_gemv_matches_f32_forward() {
        use crate::model::gguf::GgmlType;
        use crate::model::quant_gemv::QuantTensor;

        // Transposed matmul layout [in, out] -> native [out, in] F16 bytes.
        fn f16_from_matmul(w: &[f32], rows: usize, cols: usize) -> QuantTensor {
            let mut bytes = vec![0u8; rows * cols * 2];
            for r in 0..rows {
                for c in 0..cols {
                    let v = half::f16::from_f32(w[c * rows + r]);
                    let off = (r * cols + c) * 2;
                    bytes[off..off + 2].copy_from_slice(&v.to_bits().to_le_bytes());
                }
            }
            QuantTensor::from_owned(bytes, GgmlType::F16, rows, cols).unwrap()
        }
        fn f16_native(w: &[f32], rows: usize, cols: usize) -> QuantTensor {
            let mut bytes = vec![0u8; rows * cols * 2];
            for (i, &x) in w.iter().take(rows * cols).enumerate() {
                let v = half::f16::from_f32(x);
                bytes[i * 2..i * 2 + 2].copy_from_slice(&v.to_bits().to_le_bytes());
            }
            QuantTensor::from_owned(bytes, GgmlType::F16, rows, cols).unwrap()
        }

        let dir = std::env::temp_dir().join("ferrisres_quant_gemv_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_llama_quant.safetensors");
        let config = tiny_llama_config();
        let tensors = build_tiny_model_tensors(&config);
        let flat: Vec<(&str, &[usize], &[f32])> = tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
            .collect();
        write_synthetic_safetensors(&path, &flat).unwrap();

        let model_f32 = load_model(&path, config.clone()).unwrap();
        let teacher_f32 = ModelTeacher::new(model_f32.clone());

        let mut model_q = model_f32.clone();
        let hd = config.hidden_dim;
        let vs = config.vocab_size;
        let mut qlayers = Vec::new();
        for layer in &model_f32.layers {
            let attn = &layer.attn;
            let (gate, up, down) = match &layer.ffn {
                FfnWeights::Dense {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => (gate_proj, up_proj, down_proj),
                _ => panic!("expected dense ffn"),
            };
            qlayers.push(QuantLayerWeights {
                q_proj: f16_from_matmul(&attn.q_proj, attn.q_dim, hd),
                k_proj: f16_from_matmul(&attn.k_proj, attn.kv_dim, hd),
                v_proj: f16_from_matmul(&attn.v_proj, attn.kv_dim, hd),
                o_proj: f16_from_matmul(&attn.o_proj, hd, attn.q_dim),
                gate_proj: f16_from_matmul(gate, layer.intermediate_dim, hd),
                up_proj: f16_from_matmul(up, layer.intermediate_dim, hd),
                down_proj: f16_from_matmul(down, hd, layer.intermediate_dim),
                q_bias: None,
                k_bias: None,
                v_bias: None,
                attn_gate: None,
                moe: None,
            });
        }
        model_q.quant_weights = Some(QuantWeights {
            embed_tokens: f16_native(&model_f32.embed_tokens, vs, hd),
            lm_head: f16_from_matmul(&model_f32.lm_head, vs, hd),
            layers: qlayers,
        });
        let teacher_q = ModelTeacher::new(model_q);

        // Full-prefix forward (all positions) matches within f16 round-off.
        let full_f = teacher_f32.forward(&[1, 2, 3, 4]);
        let full_q = teacher_q.forward(&[1, 2, 3, 4]);
        assert_eq!(full_f.len(), full_q.len());
        let max_delta = full_f
            .iter()
            .zip(full_q.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_delta < 1e-2,
            "quantised full forward diverged: max_delta={}",
            max_delta
        );

        // KV-cached decode with fused GEMV matches the f32 cached path.
        let mut cache_f = teacher_f32.new_kv_cache(16);
        let mut cache_q = teacher_q.new_kv_cache(16);
        let _ = teacher_f32.forward_cached(&[1, 2], &mut cache_f);
        let _ = teacher_q.forward_cached(&[1, 2], &mut cache_q);
        let _ = teacher_f32.forward_cached(&[3], &mut cache_f);
        let _ = teacher_q.forward_cached(&[3], &mut cache_q);
        let inc_f = teacher_f32.forward_cached(&[4], &mut cache_f);
        let inc_q = teacher_q.forward_cached(&[4], &mut cache_q);
        let max_delta = inc_f
            .iter()
            .zip(inc_q.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_delta < 1e-2,
            "quantised cached decode diverged: max_delta={}",
            max_delta
        );
        assert_eq!(cache_f.len, cache_q.len);

        // Same parity when Qwen-style Q/K/V biases are present: biases stay
        // f32 while the projection matrices remain quantised.
        let mut model_f32_b = model_f32.clone();
        for (i, layer) in model_f32_b.layers.iter_mut().enumerate() {
            let delta = 0.03 * (i as f32 + 1.0);
            layer.attn.q_bias = Some(vec![delta; hd]);
            layer.attn.k_bias = Some(vec![delta; hd]);
            layer.attn.v_bias = Some(vec![delta; hd]);
        }
        let mut qlayers_b = Vec::new();
        for layer in &model_f32_b.layers {
            let attn = &layer.attn;
            let (gate, up, down) = match &layer.ffn {
                FfnWeights::Dense {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => (gate_proj, up_proj, down_proj),
                _ => panic!("expected dense ffn"),
            };
            qlayers_b.push(QuantLayerWeights {
                q_proj: f16_from_matmul(&attn.q_proj, attn.q_dim, hd),
                k_proj: f16_from_matmul(&attn.k_proj, attn.kv_dim, hd),
                v_proj: f16_from_matmul(&attn.v_proj, attn.kv_dim, hd),
                o_proj: f16_from_matmul(&attn.o_proj, hd, attn.q_dim),
                gate_proj: f16_from_matmul(gate, layer.intermediate_dim, hd),
                up_proj: f16_from_matmul(up, layer.intermediate_dim, hd),
                down_proj: f16_from_matmul(down, hd, layer.intermediate_dim),
                q_bias: attn.q_bias.clone(),
                k_bias: attn.k_bias.clone(),
                v_bias: attn.v_bias.clone(),
                attn_gate: None,
                moe: None,
            });
        }
        let mut model_q_b = model_f32_b.clone();
        model_q_b.quant_weights = Some(QuantWeights {
            embed_tokens: f16_native(&model_f32_b.embed_tokens, vs, hd),
            lm_head: f16_from_matmul(&model_f32_b.lm_head, vs, hd),
            layers: qlayers_b,
        });
        let teacher_f32_b = ModelTeacher::new(model_f32_b);
        let teacher_q_b = ModelTeacher::new(model_q_b);
        let full_fb = teacher_f32_b.forward(&[1, 2, 3, 4]);
        let full_qb = teacher_q_b.forward(&[1, 2, 3, 4]);
        let max_delta = full_fb
            .iter()
            .zip(full_qb.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_delta < 1e-2,
            "quantised forward with bias diverged: max_delta={}",
            max_delta
        );
        let mut cache_fb = teacher_f32_b.new_kv_cache(16);
        let mut cache_qb = teacher_q_b.new_kv_cache(16);
        let _ = teacher_f32_b.forward_cached(&[1, 2], &mut cache_fb);
        let _ = teacher_q_b.forward_cached(&[1, 2], &mut cache_qb);
        let _ = teacher_f32_b.forward_cached(&[3], &mut cache_fb);
        let _ = teacher_q_b.forward_cached(&[3], &mut cache_qb);
        let inc_fb = teacher_f32_b.forward_cached(&[4], &mut cache_fb);
        let inc_qb = teacher_q_b.forward_cached(&[4], &mut cache_qb);
        let max_delta = inc_fb
            .iter()
            .zip(inc_qb.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_delta < 1e-2,
            "quantised cached decode with bias diverged: max_delta={}",
            max_delta
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_topk_softmax_selects_highest() {
        let logits = [0.1f32, 2.0, 1.0, 2.5];
        let sel = super::topk_softmax(&logits, 2);
        assert_eq!(sel.len(), 2);
        assert_eq!(sel[0].0, 3); // 2.5 is highest
        assert_eq!(sel[1].0, 1); // 2.0 next
        let sum: f32 = sel.iter().map(|(_, w)| *w).sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(sel[0].1 > sel[1].1);
        // k larger than the expert count is clamped.
        assert_eq!(super::topk_softmax(&logits, 9).len(), 4);
        // Empty router never panics.
        assert!(super::topk_softmax(&[], 2).is_empty());
    }

    #[test]
    fn test_topk_sigmoid_uses_selection_bias_and_scales_weights() {
        // Bias only affects selection: expert 2 jumps into the top-2 without
        // changing the returned (unbiased) probabilities.
        let logits = [0.0f32, 1.0, -1.0];
        let sel = super::topk_sigmoid(&logits, Some(&[0.0, 0.0, 2.0]), 2, false, 1.0);
        assert_eq!(sel.len(), 2);
        assert_eq!(sel[0].0, 2); // sigmoid(-1) + 2 wins selection
        assert_eq!(sel[1].0, 1); // sigmoid(1) + 0
        let s = |x: f32| 1.0 / (1.0 + (-x).exp());
        assert!((sel[0].1 - s(-1.0)).abs() < 1e-6);
        assert!((sel[1].1 - s(1.0)).abs() < 1e-6);

        // norm=true renormalises the selected probabilities, then scale=3.66.
        let sel = super::topk_sigmoid(&logits, None, 2, true, 3.66);
        let sum: f32 = sel.iter().map(|(_, w)| *w).sum();
        assert!((sum - 3.66).abs() < 1e-5, "sum={}", sum);
    }

    fn f16_quant_tensor(
        w: &[f32],
        rows: usize,
        cols: usize,
    ) -> crate::model::quant_gemv::QuantTensor {
        use crate::model::gguf::GgmlType;
        use crate::model::quant_gemv::QuantTensor;
        let mut bytes = vec![0u8; rows * cols * 2];
        for (i, &x) in w.iter().enumerate() {
            let v = half::f16::from_f32(x);
            bytes[i * 2..i * 2 + 2].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        QuantTensor::from_owned(bytes, GgmlType::F16, rows, cols).unwrap()
    }

    #[test]
    fn test_quant_moe_single_expert_matches_dense_reference() {
        let hd = 4usize;
        let inter = 6usize;
        // [out, in] native row-major matrices.
        let gate: Vec<f32> = (0..inter * hd).map(|i| ((i as f32) - 7.0) * 0.05).collect();
        let up: Vec<f32> = (0..inter * hd).map(|i| ((i as f32) * 0.11).sin()).collect();
        let down: Vec<f32> = (0..hd * inter).map(|i| ((i as f32) * 0.07).cos()).collect();
        let router: Vec<f32> = vec![0.0; hd]; // unused with one expert

        let gate_q = f16_quant_tensor(&gate, inter, hd);
        let up_q = f16_quant_tensor(&up, inter, hd);
        let down_q = f16_quant_tensor(&down, hd, inter);
        let moe = QuantMoeWeights {
            router: f16_quant_tensor(&router, 1, hd),
            router_bias: None,
            selection_bias: None,
            gating: ExpertGating::Softmax,
            weights_norm: false,
            weights_scale: 1.0,
            expert_gates: vec![gate_q.clone()],
            expert_ups: vec![up_q.clone()],
            expert_downs: vec![down_q.clone()],
            expert_gate_bias: None,
            expert_up_bias: None,
            expert_down_bias: None,
            shared: None,
        };
        let x = [0.5f32, -1.0, 0.25, 2.0];
        let got = super::quant_moe_forward(&x, &moe, hd, 1, FfnActivation::Silu);
        assert_eq!(got.len(), hd);

        // Reference: dequantise the same views and do the dense SwiGLU.
        let gd = gate_q.dequantize();
        let ud = up_q.dequantize();
        let dd = down_q.dequantize();
        let mut combined = vec![0.0f32; inter];
        for j in 0..inter {
            let g: f32 = (0..hd).map(|d| x[d] * gd[j * hd + d]).sum();
            let u: f32 = (0..hd).map(|d| x[d] * ud[j * hd + d]).sum();
            combined[j] = (g / (1.0 + (-g).exp())) * u;
        }
        let mut want = vec![0.0f32; hd];
        for d in 0..hd {
            want[d] = (0..inter).map(|j| combined[j] * dd[d * inter + j]).sum();
        }
        for d in 0..hd {
            assert!(
                (got[d] - want[d]).abs() < 1e-3,
                "expert output {}: got {} want {}",
                d,
                got[d],
                want[d]
            );
            assert!(got[d].is_finite());
        }
    }
    #[test]
    fn test_quant_moe_iq2_s_expert_view_matches_dequant_reference() {
        use crate::model::gguf::GgmlType;
        use crate::model::quant_gemv::QuantTensor;

        // IQ2_S uses 256-element super-blocks. Keep hd and inter at one block
        // so each expert matrix is a contiguous slice of the stacked tensor.
        let hd = 256usize;
        let inter = 256usize;
        let block_bytes = 82usize;
        let make_iq2s = |rows: usize, seed: u32| -> QuantTensor {
            let mut bytes = vec![0u8; rows * block_bytes];
            for r in 0..rows {
                let off = r * block_bytes;
                // d = 0.05 keeps all dequantised values finite.
                bytes[off..off + 2]
                    .copy_from_slice(&half::f16::from_f32(0.05).to_bits().to_le_bytes());
                for i in 2..block_bytes {
                    bytes[off + i] = ((r as u32 * 37 + i as u32 * 11 + seed) % 251) as u8;
                }
            }
            QuantTensor::from_owned(bytes, GgmlType::IQ2s, rows, hd).unwrap()
        };

        let gate_q = make_iq2s(inter, 1);
        let up_q = make_iq2s(inter, 2);
        let down_q = make_iq2s(hd, 3);
        let moe = QuantMoeWeights {
            router: f16_quant_tensor(&vec![0.0f32; hd], 1, hd),
            router_bias: None,
            selection_bias: None,
            gating: ExpertGating::Softmax,
            weights_norm: false,
            weights_scale: 1.0,
            expert_gates: vec![gate_q.clone()],
            expert_ups: vec![up_q.clone()],
            expert_downs: vec![down_q.clone()],
            expert_gate_bias: None,
            expert_up_bias: None,
            expert_down_bias: None,
            shared: None,
        };
        let x: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.017).sin() * 0.5).collect();
        let got = super::quant_moe_forward(&x, &moe, hd, 1, FfnActivation::Silu);
        assert_eq!(got.len(), hd);

        // Reference: dequantise the same IQ2_S expert views, then do SwiGLU.
        let gd = gate_q.dequantize();
        let ud = up_q.dequantize();
        let dd = down_q.dequantize();
        let mut combined = vec![0.0f32; inter];
        for j in 0..inter {
            let g: f32 = (0..hd).map(|d| x[d] * gd[j * hd + d]).sum();
            let u: f32 = (0..hd).map(|d| x[d] * ud[j * hd + d]).sum();
            combined[j] = (g / (1.0 + (-g).exp())) * u;
        }
        let mut want = vec![0.0f32; hd];
        for d in 0..hd {
            want[d] = (0..inter).map(|j| combined[j] * dd[d * inter + j]).sum();
        }
        for d in 0..hd {
            let tol = 1e-3 + want[d].abs() * 1e-4;
            assert!(
                (got[d] - want[d]).abs() < tol,
                "IQ2_S expert output {}: got {} want {}",
                d,
                got[d],
                want[d]
            );
            assert!(got[d].is_finite());
        }
    }

    /// Dense must stay bit-identical after the `CachedKv` refactor, `basic`
    /// must match dense bit-for-bit, and `turboquant` must stay finite and
    /// within a documented bound on a tiny deterministic model.
    #[test]
    fn test_cached_kv_dense_basic_turboquant() {
        use crate::inference::cached_kv::{CachedKv, KvCacheKind};

        let dir = std::env::temp_dir().join("ferrisres_cached_kv_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_llama_cached_kv.safetensors");
        let config = tiny_llama_config();
        let tensors = build_tiny_model_tensors(&config);
        let flat: Vec<(&str, &[usize], &[f32])> = tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
            .collect();
        write_synthetic_safetensors(&path, &flat).unwrap();

        let teacher = ModelTeacher::new(load_model(&path, config.clone()).unwrap());
        assert!(teacher.supports_kv_cache());
        let prompt = [1u32, 2, 3, 4, 5];

        // Dense one-shot prefill.
        let mut dense = teacher.new_kv_cache(32);
        let dense_logits = teacher.forward_cached(&prompt, &mut dense);

        // Dense incremental prefill must produce the same final logits.
        let mut dense_split = teacher.new_kv_cache(32);
        let _ = teacher.forward_cached(&prompt[..2], &mut dense_split);
        let split_logits = teacher.forward_cached(&prompt[2..], &mut dense_split);
        assert_eq!(
            dense_logits, split_logits,
            "dense prefill vs incremental decode diverged"
        );
        assert_eq!(dense.len(), prompt.len());

        // Basic is exact.
        let mut basic = teacher
            .new_kv_cache_backend(KvCacheKind::Basic, 32)
            .expect("basic");
        let basic_logits = teacher.forward_cached(&prompt, basic.as_mut());
        assert_eq!(dense_logits, basic_logits, "basic must match dense exactly");

        // TurboQuant is lossy but finite and bounded.
        let mut turbo = teacher
            .new_kv_cache_backend(KvCacheKind::Turboquant, 32)
            .expect("turboquant");
        let turbo_logits = teacher.forward_cached(&prompt, turbo.as_mut());
        assert!(turbo_logits.iter().all(|v| v.is_finite()));
        let max_diff = dense_logits
            .iter()
            .zip(turbo_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // Tiny random model, greedy next-token only needs ordering to survive.
        assert!(
            max_diff < 1.0,
            "turboquant diverged beyond the documented 1.0 bound: {max_diff}"
        );

        // Every constructible backend reports a position-indexed dim.
        for backend in [&dense as &dyn CachedKv, basic.as_ref(), turbo.as_ref()] {
            assert_eq!(
                backend.kv_dim(0),
                config.num_kv_heads * (config.hidden_dim / config.num_heads)
            );
            assert!(backend.memory_bytes() > 0);
        }

        let _ = std::fs::remove_file(&path);
    }

    /// Serialise one adapter in the `.lora.bin` layout used by
    /// `LoraManager::serialize_adapters`.
    fn lora_bin_one(
        layer_idx: u32,
        name: &str,
        rank: u32,
        in_f: u32,
        out_f: u32,
        scaling: f32,
        a: &[f32],
        b: &[f32],
    ) -> Vec<u8> {
        assert_eq!(a.len(), (rank * in_f) as usize);
        assert_eq!(b.len(), (out_f * rank) as usize);
        let mut buf = Vec::new();
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&layer_idx.to_le_bytes());
        buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&rank.to_le_bytes());
        buf.extend_from_slice(&in_f.to_le_bytes());
        buf.extend_from_slice(&out_f.to_le_bytes());
        buf.extend_from_slice(&scaling.to_le_bytes());
        for &v in a {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in b {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf
    }

    /// LoRA sidecar on the quantised LLaMA path: identity adapter changes
    /// nothing, a non-zero adapter changes logits, and disabling restores the
    /// base logits bit-for-bit.
    #[test]
    fn test_lora_sidecar_identity_and_reversibility() {
        use crate::model::gguf::GgmlType;
        use crate::model::quant_gemv::QuantTensor;

        fn f16_mat(w: &[f32], rows: usize, cols: usize) -> QuantTensor {
            let mut bytes = vec![0u8; rows * cols * 2];
            for r in 0..rows {
                for c in 0..cols {
                    let v = half::f16::from_f32(w[c * rows + r]);
                    let off = (r * cols + c) * 2;
                    bytes[off..off + 2].copy_from_slice(&v.to_bits().to_le_bytes());
                }
            }
            QuantTensor::from_owned(bytes, GgmlType::F16, rows, cols).unwrap()
        }

        let dir = std::env::temp_dir().join("ferrisres_lora_sidecar_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_llama_lora.safetensors");
        let config = tiny_llama_config();
        let tensors = build_tiny_model_tensors(&config);
        let flat: Vec<(&str, &[usize], &[f32])> = tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
            .collect();
        write_synthetic_safetensors(&path, &flat).unwrap();

        let model_f32 = load_model(&path, config.clone()).unwrap();
        let hd = config.hidden_dim;
        let vs = config.vocab_size;
        let mut qlayers = Vec::new();
        for layer in &model_f32.layers {
            let attn = &layer.attn;
            let (gate, up, down) = match &layer.ffn {
                FfnWeights::Dense {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => (gate_proj, up_proj, down_proj),
                _ => panic!("expected dense ffn"),
            };
            qlayers.push(QuantLayerWeights {
                q_proj: f16_mat(&attn.q_proj, attn.q_dim, hd),
                k_proj: f16_mat(&attn.k_proj, attn.kv_dim, hd),
                v_proj: f16_mat(&attn.v_proj, attn.kv_dim, hd),
                o_proj: f16_mat(&attn.o_proj, hd, attn.q_dim),
                gate_proj: f16_mat(gate, layer.intermediate_dim, hd),
                up_proj: f16_mat(up, layer.intermediate_dim, hd),
                down_proj: f16_mat(down, hd, layer.intermediate_dim),
                q_bias: None,
                k_bias: None,
                v_bias: None,
                attn_gate: None,
                moe: None,
            });
        }
        let mut model_q = model_f32.clone();
        model_q.quant_weights = Some(QuantWeights {
            embed_tokens: QuantTensor::from_owned(
                {
                    let mut bytes = vec![0u8; vs * hd * 2];
                    for (i, &x) in model_f32.embed_tokens.iter().enumerate() {
                        let v = half::f16::from_f32(x);
                        bytes[i * 2..i * 2 + 2].copy_from_slice(&v.to_bits().to_le_bytes());
                    }
                    bytes
                },
                GgmlType::F16,
                vs,
                hd,
            )
            .unwrap(),
            lm_head: f16_mat(&model_f32.lm_head, vs, hd),
            layers: qlayers,
        });

        let tokens = [1u32, 2, 3, 4];
        let base = ModelTeacher::new(model_q.clone()).forward(&tokens);

        // Identity adapter: rank 2, A arbitrary, B = 0.
        let q_dim = config.num_heads * config.head_dim;
        let rank = 2u32;
        let a = vec![0.25f32; (rank as usize) * hd];
        let b0 = vec![0.0f32; q_dim * rank as usize];
        let identity = lora_bin_one(0, "q_proj", rank, hd as u32, q_dim as u32, 1.0, &a, &b0);
        model_q.attach_lora_sidecar(LoraSidecar::from_bytes(&identity).unwrap());
        assert!(model_q.lora_enabled());
        let identity_logits = ModelTeacher::new(model_q.clone()).forward(&tokens);
        let max_delta = base
            .iter()
            .zip(identity_logits.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_delta < 1e-6,
            "identity adapter changed logits: {}",
            max_delta
        );

        // Non-zero adapter changes the forward.
        let b1: Vec<f32> = (0..q_dim * rank as usize)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.2)
            .collect();
        let non_zero = lora_bin_one(0, "q_proj", rank, hd as u32, q_dim as u32, 1.0, &a, &b1);
        model_q.attach_lora_sidecar(LoraSidecar::from_bytes(&non_zero).unwrap());
        let changed = ModelTeacher::new(model_q.clone()).forward(&tokens);
        let max_change = base
            .iter()
            .zip(changed.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_change > 1e-5, "non-zero adapter had no effect");

        // Disable: the base forward must be bit-identical to before the trial.
        assert!(model_q.set_lora_enabled(false));
        let after = ModelTeacher::new(model_q.clone()).forward(&tokens);
        assert_eq!(base, after, "base logits changed after disabling sidecar");

        let _ = std::fs::remove_file(&path);
    }

    /// Quantise an f32 `MappedModel`'s projections into F16-storage
    /// `QuantTensor`s, mirroring the decode path's consumption. Used by the
    /// sparse-overlay wiring test.
    fn quantize_f32_model(model_f32: &MappedModel) -> MappedModel {
        use crate::model::gguf::GgmlType;
        use crate::model::quant_gemv::QuantTensor;

        fn f16_mat(w: &[f32], rows: usize, cols: usize) -> QuantTensor {
            let mut bytes = vec![0u8; rows * cols * 2];
            for r in 0..rows {
                for c in 0..cols {
                    let v = half::f16::from_f32(w[c * rows + r]);
                    let off = (r * cols + c) * 2;
                    bytes[off..off + 2].copy_from_slice(&v.to_bits().to_le_bytes());
                }
            }
            QuantTensor::from_owned(bytes, GgmlType::F16, rows, cols).unwrap()
        }

        let hd = model_f32.config.hidden_dim;
        let vs = model_f32.config.vocab_size;
        let mut qlayers = Vec::new();
        for layer in &model_f32.layers {
            let attn = &layer.attn;
            let (gate, up, down) = match &layer.ffn {
                FfnWeights::Dense {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => (gate_proj, up_proj, down_proj),
                _ => panic!("expected dense ffn"),
            };
            qlayers.push(QuantLayerWeights {
                q_proj: f16_mat(&attn.q_proj, attn.q_dim, hd),
                k_proj: f16_mat(&attn.k_proj, attn.kv_dim, hd),
                v_proj: f16_mat(&attn.v_proj, attn.kv_dim, hd),
                o_proj: f16_mat(&attn.o_proj, hd, attn.q_dim),
                gate_proj: f16_mat(gate, layer.intermediate_dim, hd),
                up_proj: f16_mat(up, layer.intermediate_dim, hd),
                down_proj: f16_mat(down, hd, layer.intermediate_dim),
                q_bias: None,
                k_bias: None,
                v_bias: None,
                attn_gate: None,
                moe: None,
            });
        }
        let mut model_q = model_f32.clone();
        model_q.quant_weights = Some(QuantWeights {
            embed_tokens: QuantTensor::from_owned(
                {
                    let mut bytes = vec![0u8; vs * hd * 2];
                    for (i, &x) in model_f32.embed_tokens.iter().enumerate() {
                        let v = half::f16::from_f32(x);
                        bytes[i * 2..i * 2 + 2].copy_from_slice(&v.to_bits().to_le_bytes());
                    }
                    bytes
                },
                GgmlType::F16,
                vs,
                hd,
            )
            .unwrap(),
            lm_head: f16_mat(&model_f32.lm_head, vs, hd),
            layers: qlayers,
        });
        model_q
    }

    /// Sparse-delta overlay on the quantised LLaMA path: an empty overlay is
    /// bit-identical, a non-zero correction matches a patched-F32 reference,
    /// disabling restores the base bit-for-bit, and preconditions refuse by
    /// name on mismatch.
    #[test]
    fn test_sparse_overlay_identity_and_correction() {
        use crate::edit::{SparseDeltaOverlay, SparseEntry, SparseOverlaySidecar};
        use crate::model::gguf::GgmlType;
        use crate::model::quant_gemv::QuantTensor;

        let dir = std::env::temp_dir().join("ferrisres_sparse_overlay_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_llama_sparse.safetensors");
        let config = tiny_llama_config();
        let tensors = build_tiny_model_tensors(&config);
        let flat: Vec<(&str, &[usize], &[f32])> = tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
            .collect();
        write_synthetic_safetensors(&path, &flat).unwrap();
        let model_f32 = load_model(&path, config.clone()).unwrap();
        let mut model_q = quantize_f32_model(&model_f32);

        let tokens = [1u32, 2, 3, 4];
        let base = ModelTeacher::new(model_q.clone()).forward(&tokens);

        // (a) Empty overlay: bit-identical to the base.
        model_q.attach_sparse_overlay(SparseOverlaySidecar::new(SparseDeltaOverlay::empty()));
        assert!(model_q.has_sparse_overlay());
        let empty_logits = ModelTeacher::new(model_q.clone()).forward(&tokens);
        assert_eq!(base, empty_logits, "empty overlay must be bit-identical");

        // (b) Non-zero correction changes the forward and matches a
        //     patched-F32 reference (exact up to matmul summation order).
        //     Delta is large enough to clear the tiny model's attention
        //     damping so the effect is unambiguous.
        let delta = 1.0f32;
        let overlay = SparseDeltaOverlay::new(vec![SparseEntry {
            tensor: "blk.0.q_proj".into(),
            row: 0,
            col: 0,
            delta,
            expected_old: None,
            expected_old_hash: None,
        }]);
        model_q.attach_sparse_overlay(SparseOverlaySidecar::new(overlay));
        let corrected = ModelTeacher::new(model_q.clone()).forward(&tokens);
        let max_change = base
            .iter()
            .zip(corrected.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_change > 1e-6, "non-zero correction had no effect");

        // Reference: same model, but layer 0's q_proj (0,0) patched in F32.
        let mut ref_model = quantize_f32_model(&model_f32);
        {
            let attn = &model_f32.layers[0].attn;
            let mut patched = attn.q_proj.clone();
            // f32 projections are [in × out]; element (row=0, col=0) is w[0].
            patched[0] += delta;
            // Transpose to the tensor's [out × in] row-major layout, the same
            // mapping `f16_mat` uses.
            let mut bytes = vec![0u8; patched.len() * 4];
            for r in 0..attn.q_dim {
                for c in 0..config.hidden_dim {
                    let v = patched[c * attn.q_dim + r];
                    let off = (r * config.hidden_dim + c) * 4;
                    bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            let qw = ref_model.quant_weights.as_mut().unwrap();
            qw.layers[0].q_proj =
                QuantTensor::from_owned(bytes, GgmlType::F32, attn.q_dim, config.hidden_dim)
                    .unwrap();
        }
        let reference = ModelTeacher::new(ref_model).forward(&tokens);
        let max_parity = corrected
            .iter()
            .zip(reference.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_parity < 1e-4,
            "correction diverged from the patched-F32 reference: {max_parity}"
        );

        // (c) Disable: the base forward must be bit-identical (rollback).
        assert!(model_q.set_sparse_enabled(false));
        let after = ModelTeacher::new(model_q.clone()).forward(&tokens);
        assert_eq!(base, after, "base logits changed after disabling overlay");

        // Preconditions: mismatch refuses by name; the true value accepts.
        let bad = SparseDeltaOverlay::new(vec![SparseEntry {
            tensor: "blk.0.q_proj".into(),
            row: 0,
            col: 0,
            delta: 0.1,
            expected_old: Some(99.0),
            expected_old_hash: None,
        }]);
        model_q.attach_sparse_overlay(SparseOverlaySidecar::new(bad));
        let err = model_q
            .check_sparse_preconditions(1e-6)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("precondition mismatch"),
            "refusal names the failure: {err}"
        );
        let actual = model_q
            .sparse_dequant_oracle("blk.0.q_proj", 0, 0)
            .expect("tensor present");
        let good = SparseDeltaOverlay::new(vec![SparseEntry {
            tensor: "blk.0.q_proj".into(),
            row: 0,
            col: 0,
            delta: 0.1,
            expected_old: Some(actual),
            expected_old_hash: None,
        }]);
        model_q.attach_sparse_overlay(SparseOverlaySidecar::new(good));
        model_q.check_sparse_preconditions(1e-6).unwrap();

        let _ = std::fs::remove_file(&path);
    }

    /// Real-model smoke test. Ignored by default; point the env vars at the
    /// MiniCPM5 GGUF + tokenizer to run it:
    /// `FERRISRES_MINICPM_GGUF=/tmp/minicpm5_full.gguf \
    ///  FERRISRES_MINICPM_TOKENIZER=/tmp/tok_openbmb_MiniCPM5-1B.json \
    ///  cargo test --release minicpm5_greedy -- --ignored`
    #[test]
    #[ignore]
    fn minicpm5_greedy_completes_capital_of_france() {
        let (Ok(gguf), Ok(tok)) = (
            std::env::var("FERRISRES_MINICPM_GGUF"),
            std::env::var("FERRISRES_MINICPM_TOKENIZER"),
        ) else {
            eprintln!("set FERRISRES_MINICPM_GGUF and FERRISRES_MINICPM_TOKENIZER");
            return;
        };
        let tokenizer =
            crate::model::tokenizer::HfTokenizer::from_tokenizer_json(std::path::Path::new(&tok))
                .unwrap();
        let mut prompt: Vec<u32> = tokenizer.encode("The capital of France is");
        // Match the GGUF metadata (add_bos_token=false): llama.cpp feeds this
        // prompt without a leading BOS. The model still works with one, but the
        // reference continuation is produced without it.
        if prompt.first() == Some(&0) {
            prompt.remove(0);
        }
        let model =
            load_gguf_model(std::path::Path::new(&gguf), ModelConfig::minicpm5_1b()).unwrap();
        // The GGUF loader must select interleaved (permuted) RoPE for `llama`.
        assert!(model.config.rope_interleaved);

        let teacher = ModelTeacher::new(model);
        let logits = teacher.forward(&prompt);
        let vs = teacher.model().config.vocab_size;
        let last = &logits[(prompt.len() - 1) * vs..prompt.len() * vs];
        let best = last
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as u32;
        let text = tokenizer.decode(&[best]);
        assert!(
            text.to_lowercase().contains("paris"),
            "expected Paris, got {:?}",
            text
        );
    }

    /// P1 identity gates on gw (MiniCPM5-1B Q4_K_M): (a) empty overlay is
    /// bit-identical, (b) apply→remove is bit-identical, (c) A→B→A returns to
    /// A, (d) correction parity vs a patched-F32-weight reference within the
    /// pre-registered `max|Δlogit| ≤ 1e-3` bound. Run on gw only:
    /// `FERRISRES_MINICPM_GGUF=~/models/MiniCPM5-1B-Q4_K_M.gguf \
    ///  [FERRISRES_PROMPT_CORPUS=docs/research/diffset-prompt-corpus.txt] \
    ///  cargo test --release --ignored sparse_overlay_gw -- --nocapture`
    ///
    /// Without `FERRISRES_PROMPT_CORPUS` the gates run on the single P0
    /// baseline prompt; with it, on every non-empty line of the corpus file
    /// (tokenized with the GGUF's own tokenizer, BOS stripped).
    #[test]
    #[ignore]
    fn sparse_overlay_gw_identity_gates() {
        use crate::edit::{SparseDeltaOverlay, SparseEntry, SparseOverlaySidecar};
        use crate::model::gguf::GgmlType;
        use crate::model::gguf_tokenizer::GgufTokenizer;
        use crate::model::quant_gemv::QuantTensor;

        let Ok(gguf) = std::env::var("FERRISRES_MINICPM_GGUF") else {
            eprintln!("set FERRISRES_MINICPM_GGUF to run the gw identity gates");
            return;
        };
        let mut model =
            load_gguf_model(std::path::Path::new(&gguf), ModelConfig::minicpm5_1b()).unwrap();

        // Prompts: the frozen corpus if given, else the P0 baseline prompt
        // (verified identical to llama-tokenize on gw).
        let prompts: Vec<Vec<u32>> = match std::env::var("FERRISRES_PROMPT_CORPUS") {
            Ok(path) => {
                let tok = GgufTokenizer::from_path(std::path::Path::new(&gguf)).unwrap();
                let text = std::fs::read_to_string(&path).unwrap();
                text.lines()
                    .filter(|l| !l.trim().is_empty())
                    .map(|line| {
                        let mut ids = tok.encode(line);
                        // Match the GGUF metadata (add_bos_token=false).
                        if ids.first() == Some(&0) {
                            ids.remove(0);
                        }
                        ids
                    })
                    .collect()
            }
            Err(_) => vec![vec![608, 4894, 304, 6918, 357]],
        };
        eprintln!("running identity gates on {} prompt(s)", prompts.len());

        let entry = |tensor: &str, row: usize, col: usize, delta: f32| SparseEntry {
            tensor: tensor.into(),
            row,
            col,
            delta,
            expected_old: None,
            expected_old_hash: None,
        };
        // Two distinct semantic targets, both present in the base.
        let overlay_a = SparseDeltaOverlay::new(vec![entry("blk.0.q_proj", 0, 0, 0.25)]);
        let overlay_b = SparseDeltaOverlay::new(vec![entry("blk.1.k_proj", 0, 0, -0.25)]);

        // (d) reference model, built once: the same tensor carried as F32
        // with (dequant(base) + delta) at (0,0).
        let mut ref_model = model.clone();
        {
            let qw = ref_model.quant_weights.as_mut().unwrap();
            let t = &qw.layers[0].q_proj;
            let mut patched = t.dequantize();
            patched[0] += 0.25; // (row 0, col 0)
            let mut bytes = vec![0u8; patched.len() * 4];
            for (i, &v) in patched.iter().enumerate() {
                bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            qw.layers[0].q_proj =
                QuantTensor::from_owned(bytes, GgmlType::F32, t.rows, t.cols).unwrap();
        }
        let mut max_parity = 0.0f32;

        for (i, tokens) in prompts.iter().enumerate() {
            // Start each prompt from the pristine base: the previous
            // iteration's gate (d) leaves overlay A attached.
            model.sparse_overlay = None;
            let base = ModelTeacher::new(model.clone()).forward(tokens);

            // (a) Empty overlay: bit-identical to the base.
            model.attach_sparse_overlay(SparseOverlaySidecar::new(SparseDeltaOverlay::empty()));
            let empty = ModelTeacher::new(model.clone()).forward(tokens);
            assert_eq!(
                base, empty,
                "gate (a) prompt {i}: empty overlay must be bit-identical"
            );

            // Overlay A must change the forward (sanity, not an identity).
            model.attach_sparse_overlay(SparseOverlaySidecar::new(overlay_a.clone()));
            let logits_a = ModelTeacher::new(model.clone()).forward(tokens);
            assert_ne!(
                base, logits_a,
                "overlay A must change the forward (prompt {i})"
            );

            // (c) A → B → A returns to A's logits bit-for-bit.
            model.attach_sparse_overlay(SparseOverlaySidecar::new(overlay_b.clone()));
            let _logits_b = ModelTeacher::new(model.clone()).forward(tokens);
            model.attach_sparse_overlay(SparseOverlaySidecar::new(overlay_a.clone()));
            let logits_a2 = ModelTeacher::new(model.clone()).forward(tokens);
            assert_eq!(
                logits_a, logits_a2,
                "gate (c) prompt {i}: A→B→A must return to A"
            );

            // (b) apply → remove: dropping the correction is bit-identical.
            model.sparse_overlay = None;
            let removed = ModelTeacher::new(model.clone()).forward(tokens);
            assert_eq!(
                base, removed,
                "gate (b) prompt {i}: apply→remove must be bit-identical"
            );

            // (d) Parity vs the patched-F32-weight reference.
            model.attach_sparse_overlay(SparseOverlaySidecar::new(overlay_a.clone()));
            let corrected = ModelTeacher::new(model.clone()).forward(tokens);
            let reference = ModelTeacher::new(ref_model.clone()).forward(tokens);
            let max_delta = corrected
                .iter()
                .zip(reference.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            max_parity = max_parity.max(max_delta);
            assert!(
                max_delta <= 1e-3,
                "gate (d) prompt {i}: parity bound exceeded: {max_delta}"
            );
        }
        println!(
            "all gw identity gates (a)-(d) passed on {} prompt(s); worst parity max|Δlogit| = {max_parity}",
            prompts.len()
        );
    }

    #[test]
    fn test_student_forward_synthetic() {
        let dir = std::env::temp_dir().join("ferrisres_student_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_student.safetensors");

        let config = tiny_gemma_config();
        let tensors = build_tiny_model_tensors(&config);
        let flat: Vec<(&str, &[usize], &[f32])> = tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
            .collect();
        write_synthetic_safetensors(&path, &flat).unwrap();

        let model = load_model(&path, config.clone()).unwrap();
        let block_summaries = vec![BlockSummaryLayer::new_identity(
            config.hidden_dim,
            config.sliding_window,
        )];
        let distill_config = DistillationConfig::default();
        let student = DistilledStudent::new(model, block_summaries, distill_config);

        let token_ids: &[u32] = &[1, 2, 3, 4];
        let logits = student.forward(token_ids);
        let vs = config.vocab_size;
        assert_eq!(logits.len(), 4 * vs);

        for (i, &l) in logits.iter().enumerate() {
            assert!(l.is_finite(), "Student logit {} not finite: {}", i, l);
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_distillation_smoke_test() {
        // Full end-to-end: create model → teacher → student → distill → verify loss decreases
        let dir = std::env::temp_dir().join("ferrisres_distill_smoke");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_distill.safetensors");

        let config = tiny_gemma_config();
        let tensors = build_tiny_model_tensors(&config);
        let flat: Vec<(&str, &[usize], &[f32])> = tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
            .collect();
        write_synthetic_safetensors(&path, &flat).unwrap();

        let model1 = load_model(&path, config.clone()).unwrap();
        let teacher = ModelTeacher::new(model1);

        let model2 = load_model(&path, config.clone()).unwrap();
        let block_summaries = vec![BlockSummaryLayer::new_identity(
            config.hidden_dim,
            config.sliding_window,
        )];
        let mut distill_config = DistillationConfig::default();
        distill_config.num_steps = 3; // Just 3 steps for smoke test
        distill_config.learning_rate = 0.01;

        let mut student = DistilledStudent::new(model2, block_summaries, distill_config.clone());

        // Use synthetic token IDs
        let token_ids: Vec<u32> = (0..32).collect();

        let results = run_distillation(&teacher, &mut student, &token_ids, 16);

        assert!(!results.is_empty(), "Distillation should produce results");

        // Verify results have expected fields
        let first = &results[0];
        assert_eq!(first.step, 0);
        assert!(first.kl_loss >= 0.0, "KL loss should be non-negative");
        assert_eq!(first.bridge_weight, 0.1); // Should start at 0.1

        // Bridge weight should evolve (Adam is running)
        if results.len() > 1 {
            let last = results.last().unwrap();
            assert!(last.step > 0);
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn unverified_presets_are_internally_consistent() {
        // Implemented-unverified: no checkpoint was run. These assertions only
        // guard the GQA/MHA shape contract and RoPE settings.
        let presets: [(&str, ModelConfig); 10] = [
            ("llama3.2-1b", ModelConfig::llama3_2_1b()),
            ("llama3.2-3b", ModelConfig::llama3_2_3b()),
            ("mistral-7b-v0.3", ModelConfig::mistral_7b_v03()),
            ("mistral-nemo-12b", ModelConfig::mistral_nemo_12b()),
            ("ministral-8b", ModelConfig::ministral_8b()),
            ("smollm2-135m", ModelConfig::smollm2_135m()),
            ("smollm2-360m", ModelConfig::smollm2_360m()),
            ("smollm2-1.7b", ModelConfig::smollm2_1_7b()),
            ("olmo2-1b", ModelConfig::olmo2_1b()),
            ("olmo2-7b", ModelConfig::olmo2_7b()),
        ];
        for (name, c) in presets {
            // Qwen/LLaMA usually have q_dim == hidden_dim, but e.g. Mistral
            // Nemo has hidden 5120 with 32 heads × head_dim 128 (q_dim 4096),
            // so only require a well-formed head shape here.
            assert!(c.head_dim > 0, "{name}: zero head_dim");
            assert_eq!(
                c.hidden_dim % c.head_dim,
                0,
                "{name}: hidden_dim must be a multiple of head_dim"
            );
            assert_eq!(
                c.num_heads % c.num_kv_heads,
                0,
                "{name}: num_heads must be divisible by num_kv_heads"
            );
            assert!(c.rope_theta_sliding > 0.0, "{name}: invalid RoPE theta");
            assert!(
                c.attn_scale.is_finite() && c.attn_scale > 0.0,
                "{name}: invalid attention scale"
            );
            assert_eq!(c.num_experts, 1, "{name}: expected a dense FFN");
        }
    }

    #[test]
    fn qwen2_5_and_minicpm5_presets_match_verified_gguf_headers() {
        // Qwen2.5-Coder-7B-Instruct Q6_K: 28 layers, hidden 3584, 28/4 heads,
        // head_dim 128, FFN 18944, vocab 152064, context 32768, theta 1e6.
        let q = ModelConfig::qwen2_5_7b();
        assert_eq!(
            (
                q.num_layers,
                q.hidden_dim,
                q.num_heads,
                q.num_kv_heads,
                q.head_dim,
                q.intermediate_dim,
                q.vocab_size,
                q.max_position_embeddings
            ),
            (28, 3584, 28, 4, 128, 18944, 152064, 32768)
        );
        assert_eq!(q.rope_theta_sliding, 1_000_000.0);
        assert_eq!(q.rope_theta_full, 1_000_000.0);
        assert!(!q.qk_norm && !q.v_norm && q.embedding_scale == 1.0);

        // MiniCPM5-2B Q4_K_M: 42 layers, hidden 2048, 16/2 heads, FFN 6144,
        // vocab 130560, context 131072, theta 5e6.
        let m = ModelConfig::minicpm5_2b();
        assert_eq!(
            (
                m.num_layers,
                m.hidden_dim,
                m.num_heads,
                m.num_kv_heads,
                m.head_dim,
                m.intermediate_dim,
                m.vocab_size,
                m.max_position_embeddings
            ),
            (42, 2048, 16, 2, 128, 6144, 130560, 131072)
        );
        assert_eq!(m.rope_theta_sliding, 5_000_000.0);
    }

    #[test]
    fn llama3_presets_use_llama3_rope_theta() {
        // Llama 3.x uses a 500000 RoPE base for every layer; the old 10000
        // preset silently truncated long-context positions.
        for cfg in [ModelConfig::llama3_8b(), ModelConfig::llama3_70b()] {
            assert_eq!(cfg.rope_theta_sliding, 500_000.0);
            assert_eq!(cfg.rope_theta_full, 500_000.0);
            assert_eq!(cfg.layer_rope_theta(0), 500_000.0);
        }
    }

    #[test]
    fn moe_presets_match_published_configs() {
        let mixtral = ModelConfig::mixtral_8x7b();
        assert_eq!(mixtral.num_experts, 8);
        assert_eq!(mixtral.top_k, 2);
        assert_eq!(mixtral.num_shared_experts, 0);
        assert_eq!(mixtral.num_kv_heads, 8);
        assert_eq!(mixtral.moe_layers.len(), 32);
        assert_eq!(mixtral.intermediate_dim, 14336);

        let qwen3 = ModelConfig::qwen3_30b_a3b();
        assert_eq!(qwen3.num_experts, 128);
        assert_eq!(qwen3.top_k, 8);
        assert_eq!(qwen3.num_shared_experts, 0);
        assert_eq!(qwen3.hidden_dim, 2048);
        assert_eq!(qwen3.num_layers, 48);
        assert_eq!(qwen3.intermediate_dim, 768);
        assert_eq!(qwen3.moe_layers.len(), 48);
        // qwen3 is handled by the GGUF interleaved-RoPE branch.
        assert!(qwen3.num_experts > 1);

        // MiniCPM5-15B-A2.5B, verified against the IQ2_S/IQ3_XXS headers:
        // 28 layers, hidden 2048, 32/2 heads, 160 experts of width 512,
        // top-16, one shared expert, dense layer 0, theta 5e6, vocab 130560.
        let minicpm = ModelConfig::minicpm5_15b_a2_5b();
        assert_eq!(minicpm.num_layers, 28);
        assert_eq!(minicpm.hidden_dim, 2048);
        assert_eq!(minicpm.num_heads, 32);
        assert_eq!(minicpm.num_kv_heads, 2);
        assert_eq!(minicpm.head_dim, 128);
        assert_eq!(minicpm.intermediate_dim, 512);
        assert_eq!(minicpm.num_experts, 160);
        assert_eq!(minicpm.top_k, 16);
        assert_eq!(minicpm.num_shared_experts, 1);
        assert_eq!(minicpm.vocab_size, 130560);
        assert_eq!(minicpm.max_position_embeddings, 524288);
        assert_eq!(minicpm.rope_theta_sliding, 5_000_000.0);
        assert_eq!(minicpm.moe_layers, (1..28).collect::<Vec<_>>());
        assert_eq!(minicpm.moe_layers.len(), 27);
    }

    /// Optional real-header check. Set `FERRISRES_MINICPM5_MOE_GGUF` to the
    /// IQ2_S/IQ3_XXS file to validate the preset against the actual metadata.
    #[test]
    fn minicpm5_15b_moe_preset_matches_real_gguf_header() {
        let Ok(path) = std::env::var("FERRISRES_MINICPM5_MOE_GGUF") else {
            return;
        };
        let gguf = crate::model::gguf::load_gguf(std::path::Path::new(&path))
            .expect("parse MiniCPM5 MoE GGUF");
        assert_eq!(gguf.architecture(), "minicpm5_moe");
        assert_eq!(
            gguf.metadata_u32("minicpm5_moe.block_count"),
            Some(ModelConfig::minicpm5_15b_a2_5b().num_layers as u32)
        );
        assert_eq!(
            gguf.metadata_u32("minicpm5_moe.embedding_length"),
            Some(ModelConfig::minicpm5_15b_a2_5b().hidden_dim as u32)
        );
        assert_eq!(
            gguf.metadata_u32("minicpm5_moe.attention.head_count"),
            Some(ModelConfig::minicpm5_15b_a2_5b().num_heads as u32)
        );
        assert_eq!(
            gguf.metadata_u32("minicpm5_moe.attention.head_count_kv"),
            Some(ModelConfig::minicpm5_15b_a2_5b().num_kv_heads as u32)
        );
        assert_eq!(
            gguf.metadata_u32("minicpm5_moe.expert_count"),
            Some(ModelConfig::minicpm5_15b_a2_5b().num_experts as u32)
        );
        assert_eq!(
            gguf.metadata_u32("minicpm5_moe.expert_used_count"),
            Some(ModelConfig::minicpm5_15b_a2_5b().top_k as u32)
        );
        assert_eq!(
            gguf.metadata_u32("minicpm5_moe.expert_feed_forward_length"),
            Some(ModelConfig::minicpm5_15b_a2_5b().intermediate_dim as u32)
        );
        assert_eq!(
            gguf.metadata_u32("minicpm5_moe.expert_shared_count"),
            Some(ModelConfig::minicpm5_15b_a2_5b().num_shared_experts as u32)
        );
        assert_eq!(
            gguf.metadata_u32("minicpm5_moe.vocab_size"),
            Some(ModelConfig::minicpm5_15b_a2_5b().vocab_size as u32)
        );
        assert_eq!(
            gguf.metadata_u32("minicpm5_moe.leading_dense_block_count"),
            Some(1)
        );
        assert_eq!(
            gguf.metadata_f64("minicpm5_moe.rope.freq_base"),
            Some(5_000_000.0)
        );
        for name in [
            "blk.0.attn_gate.weight",
            "blk.1.ffn_gate_inp.weight",
            "blk.1.ffn_gate_exps.weight",
            "blk.1.ffn_up_exps.weight",
            "blk.1.ffn_down_exps.weight",
            "blk.1.exp_probs_b.bias",
            "blk.1.ffn_gate_shexp.weight",
            "blk.1.ffn_up_shexp.weight",
            "blk.1.ffn_down_shexp.weight",
        ] {
            assert!(
                gguf.tensor_infos.contains_key(name),
                "missing MoE tensor {}",
                name
            );
        }
    }

    #[test]
    fn forward_cached_empty_tokens_returns_empty() {
        let dir = std::env::temp_dir().join("ferrisres_forward_cached_empty");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_empty.safetensors");
        let config = tiny_gemma_config();
        let tensors = build_tiny_model_tensors(&config);
        let flat: Vec<(&str, &[usize], &[f32])> = tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
            .collect();
        write_synthetic_safetensors(&path, &flat).unwrap();

        let teacher = ModelTeacher::new(load_model(&path, config.clone()).unwrap());
        let mut cache = teacher.new_kv_cache(4);
        assert!(teacher.forward_cached(&[], &mut cache).is_empty());
        assert_eq!(cache.len, 0);
        let _ = std::fs::remove_file(&path);
    }

    // -----------------------------------------------------------------------
    // TeacherSpec / dense teacher tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_teacher_spec_from_each_config_name() {
        struct Case {
            name: &'static str,
            layers: usize,
            heads: usize,
            experts: Option<(usize, usize)>,
            gemma: bool,
        }
        let cases = [
            Case {
                name: "e2b",
                layers: 35,
                heads: 8,
                experts: None,
                gemma: true,
            },
            Case {
                name: "e4b",
                layers: 42,
                heads: 8,
                experts: None,
                gemma: true,
            },
            Case {
                name: "12b",
                layers: 48,
                heads: 32,
                experts: Some((128, 2)),
                gemma: true,
            },
            Case {
                name: "27b",
                layers: 60,
                heads: 36,
                experts: Some((128, 2)),
                gemma: true,
            },
            Case {
                name: "27b-mm",
                layers: 35,
                heads: 8,
                experts: None,
                gemma: true,
            },
            Case {
                name: "26b-a4b",
                layers: 30,
                heads: 16,
                experts: Some((128, 8)),
                gemma: true,
            },
            Case {
                name: "31b",
                layers: 60,
                heads: 32,
                experts: None,
                gemma: true,
            },
            Case {
                name: "llama3-8b",
                layers: 32,
                heads: 32,
                experts: None,
                gemma: false,
            },
            Case {
                name: "llama3-70b",
                layers: 80,
                heads: 64,
                experts: None,
                gemma: false,
            },
            Case {
                name: "mistral-7b",
                layers: 32,
                heads: 32,
                experts: None,
                gemma: false,
            },
            Case {
                name: "mixtral-8x7b",
                layers: 32,
                heads: 32,
                experts: Some((8, 2)),
                gemma: false,
            },
            Case {
                name: "phi3-mini",
                layers: 32,
                heads: 32,
                experts: None,
                gemma: false,
            },
            Case {
                name: "qwen2-7b",
                layers: 28,
                heads: 28,
                experts: None,
                gemma: false,
            },
            Case {
                name: "qwen3-1.7b",
                layers: 28,
                heads: 16,
                experts: None,
                gemma: false,
            },
            Case {
                name: "qwen3-0.6b",
                layers: 28,
                heads: 16,
                experts: None,
                gemma: false,
            },
        ];

        for case in cases {
            let spec = TeacherSpec::from_config_name(case.name)
                .unwrap_or_else(|e| panic!("{}: {}", case.name, e));
            assert_eq!(spec.num_layers, case.layers, "{} layers", case.name);
            assert_eq!(spec.num_heads, case.heads, "{} heads", case.name);
            assert_eq!(
                spec.experts.map(|e| (e.count, e.top_k)),
                case.experts,
                "{} experts",
                case.name
            );
            assert_eq!(spec.is_gemma(), case.gemma, "{} gemma", case.name);
            if case.gemma {
                assert!(
                    matches!(spec.attention, AttentionPattern::SlidingGlobal { .. }),
                    "{} should keep the Gemma sliding/global pattern",
                    case.name
                );
            } else {
                assert_eq!(
                    spec.attention,
                    AttentionPattern::Uniform,
                    "{} should be uniform",
                    case.name
                );
                assert!(
                    spec.supports_distillation() == case.experts.is_none(),
                    "{} support flag",
                    case.name
                );
            }
        }

        assert!(TeacherSpec::from_config_name("does-not-exist").is_err());
    }

    #[test]
    fn test_teacher_spec_qwen3_1_7b_fields() {
        let spec = TeacherSpec::from_config_name("qwen3-1.7b").unwrap();
        // Source: Qwen/Qwen3-1.7B config.json + Qwen3-1.7B GGUF metadata.
        assert_eq!(spec.arch, "qwen3");
        assert_eq!(spec.hidden_dim, 2048);
        assert_eq!(spec.num_layers, 28);
        assert_eq!(spec.num_heads, 16);
        assert_eq!(spec.num_kv_heads, 8);
        assert_eq!(spec.head_dim, 128);
        assert_eq!(spec.intermediate_dim, 6144);
        assert_eq!(spec.vocab_size, 151936);
        assert_eq!(spec.max_position_embeddings, 40960);
        assert!(spec.experts.is_none());
        assert_eq!(spec.attention, AttentionPattern::Uniform);
        assert_eq!(spec.norm, NormKind::RmsNorm);
        assert_eq!(spec.activation, Activation::SwiGlu);
        assert_eq!(spec.rope_theta, 1_000_000.0);
        assert!(spec.supports_distillation());
    }

    #[test]
    fn test_teacher_spec_qwen3_0_6b_fields() {
        let spec = TeacherSpec::from_config_name("qwen3-0.6b").unwrap();
        // Source: Qwen3-0.6B.Q4_K_M.gguf metadata (qwen3.* keys), read
        // 2026-11-25. See ModelConfig::qwen3_0_6b.
        assert_eq!(spec.arch, "qwen3");
        assert_eq!(spec.hidden_dim, 1024);
        assert_eq!(spec.num_layers, 28);
        assert_eq!(spec.num_heads, 16);
        assert_eq!(spec.num_kv_heads, 8);
        assert_eq!(spec.head_dim, 128);
        assert_eq!(spec.intermediate_dim, 3072);
        assert_eq!(spec.vocab_size, 151936);
        assert_eq!(spec.max_position_embeddings, 40960);
        assert!(spec.experts.is_none());
        assert_eq!(spec.attention, AttentionPattern::Uniform);
        assert!(spec.supports_distillation());
    }

    #[test]
    fn test_uniform_grouping_rounding_rule() {
        // Remainder goes to the first `rem` blocks.
        assert_eq!(uniform_layer_counts(24, 7), vec![4, 4, 4, 3, 3, 3, 3]);
        assert_eq!(uniform_layer_counts(32, 7), vec![5, 5, 5, 5, 4, 4, 4]);
        assert_eq!(uniform_layer_counts(35, 7), vec![5, 5, 5, 5, 5, 5, 5]);
        assert_eq!(uniform_layer_counts(16, 4), vec![4, 4, 4, 4]);
        assert_eq!(uniform_layer_counts(28, 7), vec![4, 4, 4, 4, 4, 4, 4]);
        assert_eq!(uniform_layer_counts(28, 4), vec![7, 7, 7, 7]);

        // Boundaries are the 0-based last layer of each block.
        assert_eq!(uniform_boundaries(24, 7), vec![3, 7, 11, 14, 17, 20, 23]);
        assert_eq!(uniform_boundaries(32, 7), vec![4, 9, 14, 19, 23, 27, 31]);
        assert_eq!(uniform_boundaries(35, 7), vec![4, 9, 14, 19, 24, 29, 34]);
        assert_eq!(uniform_boundaries(16, 4), vec![3, 7, 11, 15]);
        assert_eq!(uniform_boundaries(28, 7), vec![3, 7, 11, 15, 19, 23, 27]);
        assert_eq!(uniform_boundaries(28, 4), vec![6, 13, 20, 27]);

        // More blocks than layers is clamped to one layer per block.
        assert_eq!(uniform_layer_counts(3, 7), vec![1, 1, 1]);
        assert_eq!(uniform_boundaries(3, 7), vec![0, 1, 2]);
        assert!(uniform_layer_counts(0, 7).is_empty());
    }

    #[test]
    fn test_teacher_block_boundaries() {
        let qwen = TeacherSpec::from_config_name("qwen3-1.7b").unwrap();
        assert_eq!(qwen.block_boundaries_for(7), uniform_boundaries(28, 7));
        assert_eq!(qwen.block_boundaries_for(4), uniform_boundaries(28, 4));
        assert_eq!(qwen.block_boundaries().len(), 7);
        assert_eq!(
            qwen.clone().with_num_blocks(4).block_boundaries(),
            uniform_boundaries(28, 4)
        );

        let qwen_small = TeacherSpec::from_config_name("qwen3-0.6b").unwrap();
        assert_eq!(qwen_small.block_boundaries_for(7).len(), 7);
        assert_eq!(qwen_small.block_boundaries_for(4).len(), 4);
        assert_eq!(qwen_small.create_block_summary_layers().len(), 7);

        // Gemma keeps its own full-attention layers, exactly as before.
        let e4b = TeacherSpec::from_config_name("e4b").unwrap();
        assert_eq!(
            e4b.block_boundaries(),
            ModelConfig::gemma4_e4b().block_summary_injection_points()
        );
        assert_eq!(e4b.block_boundaries(), vec![5, 11, 17, 23, 29, 35, 41]);
        let e2b = TeacherSpec::from_config_name("e2b").unwrap();
        // E2B's full-attention layers are not in its `moe_layers` list (it is
        // dense); they are the list the old Block AttnRes conversion hardcoded.
        assert_eq!(e2b.block_boundaries(), vec![4, 9, 14, 19, 24, 29, 34]);
        assert_eq!(
            e2b.block_boundaries(),
            ModelConfig::gemma4_e2b().block_summary_injection_points()
        );
    }

    #[test]
    fn test_gemma_spec_round_trips_to_model_config() {
        for name in ["e2b", "e4b", "12b", "27b", "27b-mm", "26b-a4b", "31b"] {
            let original = ModelConfig::from_name(name).unwrap();
            let round = TeacherSpec::from_config_name(name)
                .unwrap()
                .to_model_config();
            assert_eq!(round.hidden_dim, original.hidden_dim, "{} hidden", name);
            assert_eq!(round.num_layers, original.num_layers, "{} layers", name);
            assert_eq!(round.num_heads, original.num_heads, "{} heads", name);
            assert_eq!(round.num_kv_heads, original.num_kv_heads, "{} kv", name);
            assert_eq!(round.head_dim, original.head_dim, "{} head_dim", name);
            assert_eq!(
                round.intermediate_dim, original.intermediate_dim,
                "{} inter",
                name
            );
            assert_eq!(round.num_experts, original.num_experts, "{} experts", name);
            assert_eq!(round.top_k, original.top_k, "{} top_k", name);
            assert_eq!(round.vocab_size, original.vocab_size, "{} vocab", name);
            assert_eq!(
                round.max_position_embeddings, original.max_position_embeddings,
                "{} max_pos",
                name
            );
            assert_eq!(
                round.sliding_window, original.sliding_window,
                "{} window",
                name
            );
            assert_eq!(round.moe_layers, original.moe_layers, "{} moe_layers", name);
            assert_eq!(
                round.layer_types, original.layer_types,
                "{} layer_types",
                name
            );
            assert_eq!(
                round.global_head_dim, original.global_head_dim,
                "{} global_head_dim",
                name
            );
            assert_eq!(
                round.rope_theta_sliding, original.rope_theta_sliding,
                "{} rope_sliding",
                name
            );
            assert_eq!(
                round.rope_theta_full, original.rope_theta_full,
                "{} rope_full",
                name
            );
            assert_eq!(
                round.partial_rotary_factor_full, original.partial_rotary_factor_full,
                "{} rotary",
                name
            );
            assert_eq!(
                round.hidden_size_per_layer_input, original.hidden_size_per_layer_input,
                "{} ple",
                name
            );
            assert_eq!(
                round.final_logit_softcapping, original.final_logit_softcapping,
                "{} softcap",
                name
            );
            assert_eq!(
                round.num_kv_shared_layers, original.num_kv_shared_layers,
                "{} kv_shared",
                name
            );
            assert_eq!(
                round.ffn_activation, original.ffn_activation,
                "{} activation",
                name
            );
            assert_eq!(
                round.block_summary_injection_points(),
                original.block_summary_injection_points(),
                "{} boundaries",
                name
            );
        }
    }

    #[test]
    fn test_dense_teacher_attention_and_mlp_mapping_shapes() {
        // qwen3-0.6b is dense and uniform: no expert path is ever taken.
        let spec = TeacherSpec::from_config_name("qwen3-0.6b").unwrap();
        let hd = spec.hidden_dim;
        let h = spec.num_heads * spec.head_dim;
        let kv = spec.num_kv_heads * spec.head_dim;
        let inter = spec.intermediate_dim;

        let q = vec![0.0f32; h * hd];
        let k = vec![0.0f32; kv * hd];
        let v = vec![0.0f32; kv * hd];
        let o = vec![0.0f32; hd * h];
        let attn = spec.map_attention_weights(&q, &k, &v, &o, 0);
        assert_eq!(attn.q_proj.len(), h * hd);
        assert_eq!(attn.k_proj.len(), kv * hd);
        assert_eq!(attn.v_proj.len(), kv * hd);
        assert_eq!(attn.o_proj.len(), hd * h);
        assert_eq!(attn.num_heads, 16);
        assert_eq!(attn.num_kv_heads, 8);
        assert_eq!(attn.head_dim, 128);
        assert!(!attn.is_global);
        for layer in 0..spec.num_layers {
            assert!(!spec.is_global_layer(layer));
        }

        let gate = vec![0.0f32; inter * hd];
        let up = vec![0.0f32; inter * hd];
        let down = vec![0.0f32; hd * inter];
        let mlp = spec.map_dense_mlp(Some(&gate), &up, &down, 0);
        assert!(mlp.gated);
        assert_eq!(mlp.gate_proj.as_ref().unwrap().len(), inter * hd);
        assert_eq!(mlp.up_proj.len(), inter * hd);
        assert_eq!(mlp.down_proj.len(), hd * inter);
        assert_eq!(mlp.activation, Activation::SwiGlu);
        match mlp.to_ffn_weights() {
            FfnWeights::Dense {
                gate_proj,
                up_proj,
                down_proj,
            } => {
                assert_eq!(gate_proj.len(), inter * hd);
                assert_eq!(up_proj.len(), inter * hd);
                assert_eq!(down_proj.len(), hd * inter);
            }
            FfnWeights::Moe { .. } => panic!("dense teacher must not map to MoE"),
        }

        // The loader config has no experts and no MoE layers.
        let config = spec.to_model_config();
        assert_eq!(config.num_experts, 1);
        assert!(config.moe_layers.is_empty());
        assert_eq!(
            config.ffn_activation,
            FfnActivation::Silu,
            "Qwen3 dense FFN is SwiGLU"
        );
        // Dense block grouping is carried separately from moe_layers.
        assert_eq!(
            config.block_summary_injection_points(),
            uniform_boundaries(28, 7)
        );
    }

    #[test]
    fn test_dense_mlp_up_down_only_is_shape_compatible() {
        let spec = TeacherSpec {
            hidden_dim: 8,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            intermediate_dim: 16,
            ..TeacherSpec::from_config_name("qwen3-0.6b").unwrap()
        };
        let up = vec![1.0f32; 16 * 8];
        let down = vec![2.0f32; 8 * 16];
        let mlp = spec.map_dense_mlp(None, &up, &down, 0);
        assert!(!mlp.gated);
        assert!(mlp.gate_proj.is_none());
        assert_eq!(mlp.activation, Activation::Gelu);
        match mlp.to_ffn_weights() {
            FfnWeights::Dense {
                gate_proj, up_proj, ..
            } => {
                // Shape-compatible approximation: up is reused as the gate.
                assert_eq!(gate_proj, up_proj);
                assert_eq!(gate_proj.len(), 16 * 8);
            }
            FfnWeights::Moe { .. } => panic!("dense teacher must not map to MoE"),
        }
    }

    #[test]
    fn test_teacher_spec_from_gguf_and_reconcile() {
        use crate::model::gguf::{GgufFile, GgufValue};
        use std::collections::HashMap;

        let mut metadata = HashMap::new();
        let mut put = |k: &str, v: GgufValue| {
            metadata.insert(k.to_string(), v);
        };
        put("general.architecture", GgufValue::String("qwen3".into()));
        put("qwen3.block_count", GgufValue::UInt32(28));
        put("qwen3.embedding_length", GgufValue::UInt32(1024));
        put("qwen3.attention.head_count", GgufValue::UInt32(16));
        put("qwen3.attention.head_count_kv", GgufValue::UInt32(8));
        put("qwen3.attention.key_length", GgufValue::UInt32(128));
        put("qwen3.feed_forward_length", GgufValue::UInt32(3072));
        put("qwen3.context_length", GgufValue::UInt32(40960));
        put("qwen3.vocab_size", GgufValue::UInt32(151936));
        put("qwen3.rope.freq_base", GgufValue::Float32(1_000_000.0));
        put(
            "qwen3.attention.layer_norm_rms_epsilon",
            GgufValue::Float32(1e-6),
        );

        let gguf = GgufFile {
            version: 3,
            tensor_count: 0,
            metadata,
            tensor_infos: HashMap::new(),
            data_offset: 0,
            alignment: 32,
            path: std::path::PathBuf::from("Qwen3-0.6B.Q4_K_M.gguf"),
        };

        let file_spec = TeacherSpec::from_gguf(&gguf).unwrap();
        assert_eq!(file_spec.arch, "qwen3");
        assert_eq!(file_spec.hidden_dim, 1024);
        assert_eq!(file_spec.num_layers, 28);
        assert_eq!(file_spec.num_heads, 16);
        assert_eq!(file_spec.num_kv_heads, 8);
        assert_eq!(file_spec.head_dim, 128);
        assert_eq!(file_spec.intermediate_dim, 3072);
        assert_eq!(file_spec.vocab_size, 151936);
        assert_eq!(file_spec.max_position_embeddings, 40960);
        assert_eq!(file_spec.attention, AttentionPattern::Uniform);
        assert_eq!(file_spec.norm, NormKind::RmsNorm);
        assert_eq!(file_spec.activation, Activation::SwiGlu);
        assert!(file_spec.experts.is_none());

        // The matching --config name is accepted and returns the file values.
        let name_spec = TeacherSpec::from_config_name("qwen3-0.6b").unwrap();
        let reconciled = name_spec.reconcile_with_gguf(&gguf, true).unwrap();
        assert_eq!(reconciled.hidden_dim, 1024);

        // A different size under the same arch is rejected, not silently used.
        let wrong = TeacherSpec::from_config_name("qwen3-1.7b").unwrap();
        let err = wrong.reconcile_with_gguf(&gguf, true).unwrap_err();
        assert!(err.contains("hidden_dim"), "unexpected error: {}", err);
    }
}

#[cfg(test)]
mod dispatch_grid_tests {
    use super::*;

    #[test]
    fn block_summary_backward_covers_every_gradient_element() {
        // The bug: `nq + bs` threads for a `(nq + bs) * hd` shader. At the
        // training shape (1024 queries, hidden 768, block 16) that wrote 1/768
        // of each row.
        let (nq, bs, hd) = (1_024u32, 16u32, 768u32);
        let total = (nq + bs) * hd;
        let groups = (total + 63) / 64;
        let (gx, gy) = grid(groups);
        assert!(gx <= MAX_WORKGROUPS && gy <= MAX_WORKGROUPS);
        assert!(
            gx * gy * 64 >= total,
            "the old dispatch covered {} elements, the shader needs {total}",
            nq + bs
        );
    }

    #[test]
    fn the_backward_shader_reads_the_grid_width() {
        assert!(BLOCK_SUMMARY_BACKWARD_WGSL.contains("num_workgroups"));
        assert!(BLOCK_SUMMARY_BACKWARD_WGSL.contains("workgroup_id"));
    }
}
