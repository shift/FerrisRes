//! Reverse-mode LoRA and router gradients for `CpuBlockAttnResModel`.
//!
//! The forward pass in [`crate::training::backward`] records the activations
//! the reference backward consumes: pre-attention and pre-FFN norms, raw
//! attention output, raw FFN output and per-expert intermediates. This module
//! walks the graph in reverse and produces the gradient of a scalar loss with
//! respect to every trainable LoRA adapter output and every MoE router.
//!
//! Supported paths:
//! * dense FFN and MoE FFN (top-k routing, expert LoRA, router gradient);
//! * per-layer embeddings (PLE injection, including its gradient to the
//!   residual stream);
//! * KV-sharing layers (`num_kv_shared_layers`, sharing K/V from the earlier
//!   source layer; the shared K/V gradient is accumulated back into the source
//!   layer's K/V projections);
//! * causal block summaries (inter-block suffix-sum gradient);
//! * final-norm Jacobian, attention softmax/value Jacobian, per-layer d_hidden.
//!
//! Unsupported paths return a named [`DistillGradError`]; there is no silent
//! `None`. Looped visits and loop-level KV-sharing are refused because
//! `forward_train` applies the stored layer stack once. LoRA adapters on
//! modules the forward pass does not consume (for example `ple_gate`) are
//! refused by name rather than given a zero or surrogate gradient.
//!
//! Memory note: the reverse pass replays attention and PLE from the recorded
//! per-layer norms and hidden states instead of storing O(heads × seq²)
//! attention probabilities; peak extra memory is O(seq × hidden) per layer
//! scratch plus the router/expert gradient buffers, bounded by the model's
//! existing activation storage.

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use crate::model::cpu_block_attn_res::{
    add_layer_prefix, block_index_of_layer, embedding_prefix, prefix_means, CpuBlockAttnResModel,
    KvSharing,
};
use crate::model::cpu_linear::CpuLinear;
use crate::model::cpu_moe::TernaryExpert;
use crate::model::model_mapper::{
    apply_rope, apply_rope_gqa, gelu_tanh, per_head_rms_norm, per_head_rms_norm_no_scale, rms_norm,
};
use crate::training::backward::TrainForwardOutput;
use crate::training::f32_trainer::{
    attention_bwd, attention_fwd_pub, inter_block_attention_bwd, inter_block_attention_fwd,
    propagate_mean_grad, rmsnorm_bwd, rmsnorm_no_scale_bwd,
};
use crate::training::lora::{LoraLayer, LoraManager};
use crate::training::optimizer::WeightOptimizer;

/// Named failures of the distillation gradient path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DistillGradError {
    /// A model-level path this reverse pass does not implement.
    UnsupportedPath(String),
    /// A LoRA adapter targets a module the training forward does not consume.
    UnsupportedLoraModule { layer_idx: usize, module: String },
    /// The forward did not record an activation the reverse pass requires.
    MissingActivations(String),
    /// Tensor shapes disagree with the model configuration.
    Shape(String),
}

impl fmt::Display for DistillGradError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DistillGradError::UnsupportedPath(path) => {
                write!(f, "distill_grad_unsupported_path: {path}")
            }
            DistillGradError::UnsupportedLoraModule { layer_idx, module } => write!(
                f,
                "distill_grad_unsupported_lora_module: layer {layer_idx} targets '{module}'"
            ),
            DistillGradError::MissingActivations(what) => {
                write!(f, "distill_grad_missing_activations: {what}")
            }
            DistillGradError::Shape(what) => write!(f, "distill_grad_shape: {what}"),
        }
    }
}

impl std::error::Error for DistillGradError {}

pub type DistillGradResult<T> = Result<T, DistillGradError>;

/// Gradient of the scalar loss w.r.t. one LoRA adapter's output, together with
/// the cached input the adapter consumed.
#[derive(Clone, Debug)]
pub struct LoraGradient {
    pub layer_idx: usize,
    pub module: String,
    /// `[seq, out_features]`
    pub grad_output: Vec<f32>,
    /// `[seq, in_features]`
    pub input: Vec<f32>,
}

/// Gradient of the scalar loss w.r.t. one MoE layer's router matrix.
/// Stored in the same layout as `CpuMoELayer::gate_weights` (`[hidden, experts]`).
#[derive(Clone, Debug)]
pub struct RouterGradient {
    pub layer_idx: usize,
    pub grad_weights: Vec<f32>,
}

/// All parameter gradients the CLI optimizes.
#[derive(Clone, Debug, Default)]
pub struct ModelGradients {
    pub lora: Vec<LoraGradient>,
    pub routers: Vec<RouterGradient>,
}

/// Optional extra loss terms whose gradient is added during backward.
#[derive(Clone, Copy)]
pub struct BackwardExtras<'a> {
    /// Per-layer gradient of the loss w.r.t. each layer's stored output state
    /// `per_layer_hidden[l]` (`[seq, hidden]`). Pass `&[]` when unused.
    pub layer_output_grads: &'a [Vec<f32>],
    /// Coefficient of the MoE load-balance auxiliary loss in the total loss.
    pub balance_loss_weight: f32,
}

impl<'a> Default for BackwardExtras<'a> {
    fn default() -> Self {
        Self {
            layer_output_grads: &[],
            balance_loss_weight: 0.0,
        }
    }
}

impl CpuBlockAttnResModel {
    /// Refuse configurations the training gradient does not cover, by name.
    pub fn validate_distill_gradient(&self) -> DistillGradResult<()> {
        if self.visits.max(1) != 1 {
            return Err(DistillGradError::UnsupportedPath(
                "loop_visits (forward_train applies the stored layer stack once)".into(),
            ));
        }
        if self.kv_sharing != KvSharing::PerVisit || self.local_window != 0 {
            return Err(DistillGradError::UnsupportedPath(
                "loop_kv_sharing (forward_train uses per-visit layer KV sharing)".into(),
            ));
        }
        if self.hidden_dim == 0 || self.num_layers == 0 {
            return Err(DistillGradError::Shape("empty model".into()));
        }
        if self.lm_head.is_empty() && self.embed_tokens.len() < self.vocab_size * self.hidden_dim {
            return Err(DistillGradError::Shape(
                "tied head without embed_tokens".into(),
            ));
        }
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let Some(ref moe) = layer.moe {
                if moe.num_experts == 0
                    || moe.top_k == 0
                    || moe.gate_weights.len() != self.hidden_dim * moe.num_experts
                    || moe.expert_gate.len() != moe.num_experts
                    || moe.expert_up.len() != moe.num_experts
                    || moe.expert_down.len() != moe.num_experts
                {
                    return Err(DistillGradError::Shape(format!(
                        "layer {layer_idx} has malformed MoE weights"
                    )));
                }
            } else if layer.ffn_gate.is_none() || layer.ffn_up.is_none() || layer.ffn_down.is_none()
            {
                return Err(DistillGradError::UnsupportedPath(format!(
                    "layer {layer_idx} has neither dense FFN nor MoE"
                )));
            }
        }
        if let Some(ref lm) = self.lora_manager {
            for (layer_idx, module, _) in lm.adapters_iter() {
                if !self.lora_module_supported(layer_idx, module) {
                    return Err(DistillGradError::UnsupportedLoraModule {
                        layer_idx,
                        module: module.to_string(),
                    });
                }
            }
        }
        Ok(())
    }

    fn lora_module_supported(&self, layer_idx: usize, module: &str) -> bool {
        match module {
            "q_proj" | "k_proj" | "v_proj" | "o_proj" => self.layers.get(layer_idx).is_some(),
            _ => {
                let parts: Vec<&str> = module.split('.').collect();
                if parts.len() == 4
                    && parts[0] == "moe"
                    && parts[1] == "expert"
                    && matches!(parts[3], "gate" | "up" | "down")
                {
                    let ei = match parts[2].parse::<usize>() {
                        Ok(e) => e,
                        Err(_) => return false,
                    };
                    return self
                        .layers
                        .get(layer_idx)
                        .and_then(|l| l.moe.as_ref())
                        .is_some_and(|m| ei < m.num_experts);
                }
                false
            }
        }
    }

    /// Compute gradients for every LoRA adapter and MoE router.
    ///
    /// `d_logits` is `dL/d(logits)` with shape `[seq, vocab_size]` and the same
    /// convention as [`TrainForwardOutput::logits`] (including any logit
    /// softcapping). The loss itself is not needed.
    pub fn compute_distill_gradients(
        &self,
        token_ids: &[u32],
        fwd: &TrainForwardOutput,
        d_logits: &[f32],
        extras: BackwardExtras<'_>,
    ) -> DistillGradResult<ModelGradients> {
        self.validate_distill_gradient()?;
        let hd = self.hidden_dim;
        let seq = token_ids.len();
        let vs = self.vocab_size;
        let num_layers = self.num_layers;
        if seq == 0 {
            return Ok(ModelGradients::default());
        }
        if d_logits.len() != seq * vs {
            return Err(DistillGradError::Shape(format!(
                "d_logits length {} != seq({seq}) * vocab({vs})",
                d_logits.len()
            )));
        }
        if fwd.activations.len() != num_layers || fwd.per_layer_hidden.len() != num_layers {
            return Err(DistillGradError::MissingActivations(format!(
                "expected {num_layers} layer activation sets, got {} / {}",
                fwd.activations.len(),
                fwd.per_layer_hidden.len()
            )));
        }
        if !extras.layer_output_grads.is_empty() && extras.layer_output_grads.len() != num_layers {
            return Err(DistillGradError::Shape(
                "layer_output_grads must be empty or one entry per layer".into(),
            ));
        }
        for l in 0..num_layers {
            if fwd.activations[l].pre_attn_normed.len() != seq * hd
                || fwd.activations[l].pre_ffn_normed.len() != seq * hd
                || fwd.per_layer_hidden[l].len() != seq * hd
            {
                return Err(DistillGradError::MissingActivations(format!(
                    "layer {l} activation shapes do not match seq={seq}, hidden={hd}"
                )));
            }
        }

        let boundaries = &self.block_config.boundary_layers;
        let has_blocks = !boundaries.is_empty();
        let lpb = self.block_config.layers_per_block.max(1);
        let num_entries = boundaries.len() + 1;
        let lora_m = self.lora_manager.as_ref();

        // ---- rebuild the causal block summaries -----------------------------
        let mut x_embed = vec![0.0f32; seq * hd];
        let sqrt_hd = (hd as f32).sqrt();
        for (t, &tid) in token_ids.iter().enumerate() {
            let id = tid as usize;
            if id * hd + hd <= self.embed_tokens.len() {
                for d in 0..hd {
                    x_embed[t * hd + d] = self.embed_tokens[id * hd + d] * sqrt_hd;
                }
            }
        }

        let mut prefix_sums: Vec<Vec<f32>> = if has_blocks {
            vec![vec![0.0f32; seq * hd]; num_entries]
        } else {
            Vec::new()
        };
        if has_blocks {
            prefix_sums[0] = embedding_prefix(&x_embed, seq, hd);
            for (l, x_out) in fwd.per_layer_hidden.iter().enumerate() {
                let bi = block_index_of_layer(boundaries, l);
                add_layer_prefix(&mut prefix_sums[bi + 1], x_out, seq, hd);
            }
        }

        let mut inter_out: Vec<Option<Vec<f32>>> = vec![None; num_layers];
        if has_blocks {
            for l in 0..num_layers {
                if self.is_block_boundary(l) {
                    let bi = block_index_of_layer(boundaries, l);
                    let means = prefix_means(&prefix_sums, bi + 1, seq, hd, lpb);
                    let inter = inter_block_attention_fwd(
                        &fwd.per_layer_hidden[l],
                        &means,
                        &self.block_config.attn_res_norm,
                        seq,
                        hd,
                        1e-6,
                    );
                    inter_out[l] = Some(inter.output);
                }
            }
        }

        let mut x_in_all: Vec<Vec<f32>> = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            if l == 0 {
                x_in_all.push(x_embed.clone());
            } else {
                let mut x_in = fwd.per_layer_hidden[l - 1].clone();
                if let Some(inter) = &inter_out[l - 1] {
                    for i in 0..x_in.len() {
                        x_in[i] += inter[i];
                    }
                }
                x_in_all.push(x_in);
            }
        }

        // PLE slices are deterministic from the initial hidden and token ids.
        let ple_dim = self.hidden_size_per_layer_input;
        let ple_precomputed = if ple_dim > 0 {
            self.precompute_ple(&x_embed, token_ids, seq, hd, ple_dim)
        } else {
            None
        };
        let ple_slices: Vec<Option<Vec<f32>>> = (0..num_layers)
            .map(|layer_idx| {
                ple_precomputed.as_ref().map(|pre| {
                    let mut slice = vec![0.0f32; seq * ple_dim];
                    for t in 0..seq {
                        let src = t * num_layers * ple_dim + layer_idx * ple_dim;
                        let dst = t * ple_dim;
                        for d in 0..ple_dim {
                            slice[dst + d] = pre[src + d];
                        }
                    }
                    slice
                })
            })
            .collect();

        let last = num_layers - 1;
        let mut x_final_in = fwd.per_layer_hidden[last].clone();
        if let Some(inter) = &inter_out[last] {
            for i in 0..x_final_in.len() {
                x_final_in[i] += inter[i];
            }
        }

        // ---- lm_head + final norm ------------------------------------------
        let mut d_logits_eff = d_logits.to_vec();
        if let Some(cap) = self.final_logit_softcapping {
            if cap != 0.0 {
                for i in 0..d_logits_eff.len() {
                    let t = fwd.logits[i] / cap;
                    d_logits_eff[i] *= 1.0 - t * t;
                }
            }
        }

        let mut dh_final = vec![0.0f32; seq * hd];
        if self.lm_head.is_empty() {
            for t in 0..seq {
                for v in 0..vs {
                    let dy = d_logits_eff[t * vs + v];
                    let emb = &self.embed_tokens[v * hd..(v + 1) * hd];
                    for d in 0..hd {
                        dh_final[t * hd + d] += dy * emb[d];
                    }
                }
            }
        } else {
            matmul_bwd_x_in_out(&d_logits_eff, &self.lm_head, &mut dh_final, seq, hd, vs);
        }

        let mut dx = vec![0.0f32; seq * hd];
        let mut dw_final = vec![0.0f32; hd];
        rmsnorm_bwd(
            &x_final_in,
            &self.final_norm,
            &dh_final,
            &mut dw_final,
            &mut dx,
            seq,
            hd,
            1e-6,
        );

        // ---- block-summary gradients ---------------------------------------
        let mut d_block_means: Vec<Vec<f32>> = if has_blocks {
            vec![vec![0.0f32; seq * hd]; num_entries]
        } else {
            Vec::new()
        };
        let mut d_layer_extra: Vec<Vec<f32>> = if has_blocks {
            vec![vec![0.0f32; seq * hd]; num_layers]
        } else {
            Vec::new()
        };

        let mut lora_acc: BTreeMap<(usize, String), LoraGradient> = BTreeMap::new();
        let mut router_acc: Vec<Option<Vec<f32>>> = vec![None; num_layers];

        // Shared KV gradients accumulate here keyed by the source layer.
        let first_shared_layer = num_layers.saturating_sub(self.num_kv_shared_layers);
        let mut pending_dkv: HashMap<usize, (Vec<f32>, Vec<f32>)> = HashMap::new();
        let mut kv_replay: Vec<Option<(Vec<f32>, Vec<f32>)>> = vec![None; num_layers];

        let balance_layers = fwd.routing_data.len().max(1) as f32;

        for l in (0..num_layers).rev() {
            let layer = &self.layers[l];
            let act = &fwd.activations[l];
            let x_in = &x_in_all[l];
            let x_out = &fwd.per_layer_hidden[l];
            let nh = layer.num_heads;
            let nkv = layer.num_kv_heads;
            let head_d = layer.head_dim;
            let q_dim = nh * head_d;
            let kv_dim = nkv * head_d;
            let eps = 1e-6;

            // Inter-block attention consumes this layer's output as its query.
            if has_blocks && self.is_block_boundary(l) {
                let bi = block_index_of_layer(boundaries, l);
                let n = bi + 2;
                let means = prefix_means(&prefix_sums, bi + 1, seq, hd, lpb);
                let normed_reps: Vec<Vec<f32>> = means
                    .iter()
                    .map(|rep| rms_norm(rep, &self.block_config.attn_res_norm, hd, eps))
                    .collect();
                let inter = inter_block_attention_fwd(
                    x_out,
                    &means,
                    &self.block_config.attn_res_norm,
                    seq,
                    hd,
                    eps,
                );
                let mut d_query = vec![0.0f32; seq * hd];
                let mut dw_res = vec![0.0f32; hd];
                inter_block_attention_bwd(
                    x_out,
                    &means,
                    &normed_reps,
                    &inter.weights,
                    &dx,
                    &self.block_config.attn_res_norm,
                    &mut dw_res,
                    &mut d_query,
                    &mut d_block_means[..n],
                    seq,
                    hd,
                    eps,
                );
                for i in 0..seq * hd {
                    dx[i] += d_query[i];
                }
                let mut d_block = vec![0.0f32; seq * hd];
                propagate_mean_grad(&d_block_means[bi + 1], seq, hd, lpb as f32, &mut d_block);
                let first = bi * lpb;
                for bl in first..=l {
                    for i in 0..seq * hd {
                        d_layer_extra[bl][i] += d_block[i];
                    }
                }
            }
            if has_blocks {
                for i in 0..seq * hd {
                    dx[i] += d_layer_extra[l][i];
                }
            }
            if !extras.layer_output_grads.is_empty() {
                let g = &extras.layer_output_grads[l];
                if g.len() != seq * hd {
                    return Err(DistillGradError::Shape(format!(
                        "layer_output_grads[{l}] length {} != {}",
                        g.len(),
                        seq * hd
                    )));
                }
                for i in 0..seq * hd {
                    dx[i] += g[i];
                }
            }

            // ---- replay attention forward needed by backward ----------------
            let pre_attn = &act.pre_attn_normed;
            let attn_raw = &act.post_attn_raw;
            let pre_ffn = &act.pre_ffn_normed;

            let q_raw = linear_forward_with_lora(&layer.q_proj, lora_m, l, "q_proj", pre_attn, seq);
            let mut q = per_head_rms_norm(&q_raw, layer.q_norm.weight(), seq, nh, head_d);
            apply_rope(
                &mut q,
                seq,
                nh,
                head_d,
                0,
                layer.rope_theta,
                layer.partial_rotary_factor,
            );

            let is_shared = l >= first_shared_layer && first_shared_layer > 0 && layer.kv_shared;
            let kv_source = if is_shared {
                Some(Self::kv_shared_source_layer(
                    l,
                    first_shared_layer,
                    &self.layers,
                ))
            } else {
                None
            };
            let kv_layer = kv_source.unwrap_or(l);
            if kv_replay[kv_layer].is_none() {
                let kl = &self.layers[kv_layer];
                let kpre = &fwd.activations[kv_layer].pre_attn_normed;
                let k_raw =
                    linear_forward_with_lora(&kl.k_proj, lora_m, kv_layer, "k_proj", kpre, seq);
                let mut k = per_head_rms_norm(&k_raw, kl.k_norm.weight(), seq, nkv, head_d);
                apply_rope_gqa(
                    &mut k,
                    seq,
                    nkv,
                    head_d,
                    0,
                    kl.rope_theta,
                    kl.partial_rotary_factor,
                );
                let v_raw =
                    linear_forward_with_lora(&kl.v_proj, lora_m, kv_layer, "v_proj", kpre, seq);
                let v = per_head_rms_norm_no_scale(&v_raw, seq, nkv, head_d);
                kv_replay[kv_layer] = Some((k, v));
            }
            let (k, v) = kv_replay[kv_layer].as_ref().unwrap().clone();

            let mut probs = vec![0.0f32; nh * seq * seq];
            let mut attn_concat = vec![0.0f32; seq * q_dim];
            attention_fwd_pub(
                &q,
                &k,
                &v,
                seq,
                nh,
                nkv,
                head_d,
                &mut probs,
                &mut attn_concat,
            );

            let attn_out_raw =
                linear_forward_with_lora(&layer.out_proj, lora_m, l, "o_proj", attn_raw, seq);
            let post_attn_normed = layer.post_attn_norm.forward(&attn_out_raw);
            let mut x_mid = vec![0.0f32; seq * hd];
            for i in 0..seq * hd {
                x_mid[i] = x_in[i] + post_attn_normed[i];
            }

            // ---- layer output: x_out = scalar * (x_ffn_res + ple_final) ------
            let scalar = layer.layer_scalar;
            let d_after_ple: Vec<f32> = dx.iter().map(|&v| v * scalar).collect();

            // ---- PLE backward -------------------------------------------------
            let ple_slice = ple_slices[l].as_deref();
            let has_ple = ple_slice.is_some()
                && layer.ple_input_gate.is_some()
                && layer.ple_projection.is_some()
                && layer.ple_post_norm.is_some();
            let pre_ple_hidden = if has_ple {
                let post_ffn_normed = layer.post_ffn_norm.forward(&act.ffn_out_raw);
                let mut h = x_mid.clone();
                for i in 0..seq * hd {
                    h[i] += post_ffn_normed[i];
                }
                h
            } else {
                x_mid.clone()
            };
            let mut d_ffn_residual = d_after_ple.clone();
            if has_ple {
                let ple_s = ple_slice.unwrap();
                let gate = layer.ple_input_gate.as_ref().unwrap();
                let proj = layer.ple_projection.as_ref().unwrap();
                let norm = layer.ple_post_norm.as_ref().unwrap();
                let gate_out = gate.forward(&pre_ple_hidden, seq);
                let gate_gelu: Vec<f32> = gate_out.iter().map(|&x| gelu_tanh(x)).collect();
                let mut gated = vec![0.0f32; seq * ple_dim];
                for i in 0..seq * ple_dim {
                    gated[i] = gate_gelu[i] * ple_s[i];
                }
                let proj_out = proj.forward(&gated, seq);

                let mut dw = vec![0.0f32; hd];
                let mut d_proj_out = vec![0.0f32; seq * hd];
                rmsnorm_bwd(
                    &proj_out,
                    norm.weight(),
                    &d_after_ple,
                    &mut dw,
                    &mut d_proj_out,
                    seq,
                    hd,
                    eps,
                );
                let mut d_gated = vec![0.0f32; seq * ple_dim];
                linear_input_grad(&d_proj_out, &proj.weight(), &mut d_gated, seq, ple_dim, hd);
                let mut d_gate_out = vec![0.0f32; seq * ple_dim];
                for i in 0..seq * ple_dim {
                    d_gate_out[i] = d_gated[i] * ple_s[i] * gelu_tanh_grad(gate_out[i]);
                }
                let mut d_h_ple = vec![0.0f32; seq * hd];
                linear_input_grad(&d_gate_out, &gate.weight(), &mut d_h_ple, seq, hd, ple_dim);
                for i in 0..seq * hd {
                    d_ffn_residual[i] += d_h_ple[i];
                }
            }

            // ---- FFN backward -------------------------------------------------
            let mut d_ffn_raw = vec![0.0f32; seq * hd];
            let mut dw = vec![0.0f32; hd];
            rmsnorm_bwd(
                &act.ffn_out_raw,
                layer.post_ffn_norm.weight(),
                &d_ffn_residual,
                &mut dw,
                &mut d_ffn_raw,
                seq,
                hd,
                eps,
            );
            let mut d_pre_ffn = vec![0.0f32; seq * hd];
            if let Some(ref moe) = layer.moe {
                let rd = fwd
                    .routing_data
                    .iter()
                    .find(|r| r.layer_idx == l)
                    .ok_or_else(|| {
                        DistillGradError::MissingActivations(format!(
                            "layer {l}: MoE routing data missing"
                        ))
                    })?;
                let ne = moe.num_experts;
                let tk = moe.top_k;
                let idim = moe.intermediate_dim;
                if rd.selected_experts.len() != seq * tk
                    || rd.expert_weights.len() != seq * tk
                    || rd.gate_probs.len() != seq * ne
                {
                    return Err(DistillGradError::MissingActivations(format!(
                        "layer {l}: MoE routing shapes do not match"
                    )));
                }
                let mut expert_w: HashMap<usize, (Vec<f32>, Vec<f32>, Vec<f32>)> = HashMap::new();
                let mut router_grad = vec![0.0f32; ne * hd];

                // Load-balance auxiliary loss gradient (if requested).
                let balance_scale = extras.balance_loss_weight / balance_layers;
                let balance_dlogit = if balance_scale != 0.0 {
                    let mut f = vec![0.0f32; ne];
                    for t in 0..seq {
                        for k in 0..tk {
                            let ei = rd.selected_experts[t * tk + k];
                            if ei < ne {
                                f[ei] += 1.0;
                            }
                        }
                    }
                    for x in f.iter_mut() {
                        *x /= seq as f32;
                    }
                    let mut out = vec![0.0f32; seq * ne];
                    for t in 0..seq {
                        let mut f_dot_p = 0.0f32;
                        for e in 0..ne {
                            f_dot_p += f[e] * rd.gate_probs[t * ne + e];
                        }
                        for e in 0..ne {
                            let p = rd.gate_probs[t * ne + e];
                            out[t * ne + e] =
                                balance_scale * ne as f32 * p * (f[e] - f_dot_p) / seq as f32;
                        }
                    }
                    out
                } else {
                    Vec::new()
                };

                for t in 0..seq {
                    let d_out_t = &d_ffn_raw[t * hd..(t + 1) * hd];
                    let mut dlogit = if balance_dlogit.is_empty() {
                        vec![0.0f32; ne]
                    } else {
                        balance_dlogit[t * ne..(t + 1) * ne].to_vec()
                    };
                    let mut d_weight_k = vec![0.0f32; tk];
                    let mut weights_k = vec![0.0f32; tk];

                    let expert_acts = act.expert_activations.get(t);
                    for k in 0..tk {
                        let ei = rd.selected_experts[t * tk + k];
                        let w = rd.expert_weights[t * tk + k];
                        weights_k[k] = w;
                        let ea = match expert_acts.and_then(|v| v.get(k)) {
                            Some(e)
                                if !e.gated.is_empty()
                                    && e.gate_pre.len() == idim
                                    && e.combined.len() == idim
                                    && e.input.len() == hd =>
                            {
                                e
                            }
                            _ => continue,
                        };
                        let (wg, wu, wd) = expert_w.entry(ei).or_insert_with(|| {
                            let name = |kind: &str| format!("moe.expert.{}.{}", ei, kind);
                            (
                                effective_weight_with_lora(
                                    &moe.expert_gate[ei],
                                    lora_m.and_then(|lm| lm.get(l, &name("gate"))),
                                    idim,
                                    hd,
                                ),
                                effective_weight_with_lora(
                                    &moe.expert_up[ei],
                                    lora_m.and_then(|lm| lm.get(l, &name("up"))),
                                    idim,
                                    hd,
                                ),
                                effective_weight_with_lora(
                                    &moe.expert_down[ei],
                                    lora_m.and_then(|lm| lm.get(l, &name("down"))),
                                    hd,
                                    idim,
                                ),
                            )
                        });

                        let d_expert_out: Vec<f32> = d_out_t.iter().map(|&v| v * w).collect();
                        // Expert output for the router gradient.
                        let mut expert_out = vec![0.0f32; hd];
                        for o in 0..hd {
                            let row = &wd[o * idim..(o + 1) * idim];
                            let mut acc = 0.0f32;
                            for i in 0..idim {
                                acc += row[i] * ea.combined[i];
                            }
                            expert_out[o] = acc;
                        }
                        d_weight_k[k] = dot(d_out_t, &expert_out);

                        if lora_m
                            .and_then(|lm| lm.get(l, &format!("moe.expert.{}.down", ei)))
                            .is_some()
                        {
                            let module = format!("moe.expert.{}.down", ei);
                            let e = lora_acc.entry((l, module.clone())).or_insert_with(|| {
                                LoraGradient {
                                    layer_idx: l,
                                    module,
                                    grad_output: vec![0.0f32; seq * hd],
                                    input: vec![0.0f32; seq * idim],
                                }
                            });
                            e.input[t * idim..(t + 1) * idim].copy_from_slice(&ea.combined);
                            for o in 0..hd {
                                e.grad_output[t * hd + o] += d_expert_out[o];
                            }
                        }

                        let mut d_combined = vec![0.0f32; idim];
                        for i in 0..idim {
                            let mut acc = 0.0f32;
                            for o in 0..hd {
                                acc += d_expert_out[o] * wd[o * idim + i];
                            }
                            d_combined[i] = acc;
                        }
                        let act_grad: Vec<f32> = ea
                            .gate_pre
                            .iter()
                            .map(|&x| {
                                if moe.use_gelu {
                                    gelu_tanh_grad(x)
                                } else {
                                    silu_grad(x)
                                }
                            })
                            .collect();
                        let mut d_gate_pre = vec![0.0f32; idim];
                        let mut d_up = vec![0.0f32; idim];
                        for i in 0..idim {
                            d_gate_pre[i] = d_combined[i] * ea.upped[i] * act_grad[i];
                            d_up[i] = d_combined[i] * ea.gated[i];
                        }

                        if lora_m
                            .and_then(|lm| lm.get(l, &format!("moe.expert.{}.gate", ei)))
                            .is_some()
                        {
                            let module = format!("moe.expert.{}.gate", ei);
                            let e = lora_acc.entry((l, module.clone())).or_insert_with(|| {
                                LoraGradient {
                                    layer_idx: l,
                                    module,
                                    grad_output: vec![0.0f32; seq * idim],
                                    input: pre_ffn.clone(),
                                }
                            });
                            for i in 0..idim {
                                e.grad_output[t * idim + i] += d_gate_pre[i];
                            }
                        }
                        if lora_m
                            .and_then(|lm| lm.get(l, &format!("moe.expert.{}.up", ei)))
                            .is_some()
                        {
                            let module = format!("moe.expert.{}.up", ei);
                            let e = lora_acc.entry((l, module.clone())).or_insert_with(|| {
                                LoraGradient {
                                    layer_idx: l,
                                    module,
                                    grad_output: vec![0.0f32; seq * idim],
                                    input: pre_ffn.clone(),
                                }
                            });
                            for i in 0..idim {
                                e.grad_output[t * idim + i] += d_up[i];
                            }
                        }

                        // Input gradient through the effective gate/up maps.
                        let p_off = t * hd;
                        for i in 0..hd {
                            let mut acc = 0.0f32;
                            for j in 0..idim {
                                acc += d_gate_pre[j] * wg[j * hd + i];
                                acc += d_up[j] * wu[j * hd + i];
                            }
                            d_pre_ffn[p_off + i] += acc;
                        }
                    }

                    // Router derivative: ffn_out = sum_k w_k * expert_out_k.
                    if moe.renormalize_topk {
                        let mut weighted = 0.0f32;
                        for k in 0..tk {
                            weighted += weights_k[k] * d_weight_k[k];
                        }
                        for k in 0..tk {
                            let ei = rd.selected_experts[t * tk + k];
                            dlogit[ei] += weights_k[k] * (d_weight_k[k] - weighted);
                        }
                    } else {
                        let mut tail = 0.0f32;
                        for k in 1..tk {
                            tail += weights_k[k] * d_weight_k[k];
                            let ei = rd.selected_experts[t * tk + k];
                            dlogit[ei] += weights_k[k] * d_weight_k[k];
                        }
                        let ei0 = rd.selected_experts[t * tk];
                        dlogit[ei0] -= tail;
                    }

                    // Gate logits also depend on the pre-FFN normed input.
                    let p_off = t * hd;
                    for e in 0..ne {
                        let dl = dlogit[e];
                        if dl == 0.0 {
                            continue;
                        }
                        for d in 0..hd {
                            router_grad[d * ne + e] += dl * pre_ffn[p_off + d];
                            d_pre_ffn[p_off + d] += dl * moe.gate_weights[d * ne + e];
                        }
                    }
                }
                router_acc[l] = Some(router_grad);
            } else {
                // Dense FFN.
                let gate = layer.ffn_gate.as_ref().unwrap();
                let up = layer.ffn_up.as_ref().unwrap();
                let down = layer.ffn_down.as_ref().unwrap();
                let idim = layer.intermediate_dim;
                let gate_pre = gate.forward(pre_ffn, seq);
                let upped = up.forward(pre_ffn, seq);
                let activated: Vec<f32> = gate_pre
                    .iter()
                    .map(|&x| {
                        if layer.use_gelu {
                            gelu_tanh(x)
                        } else {
                            silu(x)
                        }
                    })
                    .collect();
                let mut combined = vec![0.0f32; seq * idim];
                for i in 0..seq * idim {
                    combined[i] = activated[i] * upped[i];
                }
                let mut d_combined = vec![0.0f32; seq * idim];
                linear_input_grad(&d_ffn_raw, &down.weight(), &mut d_combined, seq, idim, hd);
                let mut d_gate_pre = vec![0.0f32; seq * idim];
                let mut d_up = vec![0.0f32; seq * idim];
                for i in 0..seq * idim {
                    let g = gate_pre[i];
                    let dact = if layer.use_gelu {
                        gelu_tanh_grad(g)
                    } else {
                        silu_grad(g)
                    };
                    d_gate_pre[i] = d_combined[i] * upped[i] * dact;
                    d_up[i] = d_combined[i] * activated[i];
                }
                let mut d_gate_in = vec![0.0f32; seq * hd];
                linear_input_grad(&d_gate_pre, &gate.weight(), &mut d_gate_in, seq, hd, idim);
                let mut d_up_in = vec![0.0f32; seq * hd];
                linear_input_grad(&d_up, &up.weight(), &mut d_up_in, seq, hd, idim);
                for i in 0..seq * hd {
                    d_pre_ffn[i] = d_gate_in[i] + d_up_in[i];
                }
                let _ = combined;
            }

            let mut d_x_mid_ffn = vec![0.0f32; seq * hd];
            let mut dw = vec![0.0f32; hd];
            rmsnorm_bwd(
                &x_mid,
                layer.pre_ffn_norm.weight(),
                &d_pre_ffn,
                &mut dw,
                &mut d_x_mid_ffn,
                seq,
                hd,
                layer.pre_ffn_norm.eps(),
            );
            let mut d_x_mid = d_ffn_residual;
            for i in 0..seq * hd {
                d_x_mid[i] += d_x_mid_ffn[i];
            }

            // ---- attention backward -------------------------------------------
            let mut d_attn_out = vec![0.0f32; seq * hd];
            let mut dw = vec![0.0f32; hd];
            rmsnorm_bwd(
                &attn_out_raw,
                layer.post_attn_norm.weight(),
                &d_x_mid,
                &mut dw,
                &mut d_attn_out,
                seq,
                hd,
                layer.post_attn_norm.eps(),
            );

            if lora_m.and_then(|lm| lm.get(l, "o_proj")).is_some() {
                add_lora_full(
                    &mut lora_acc,
                    l,
                    "o_proj",
                    seq,
                    hd,
                    q_dim,
                    &d_attn_out,
                    attn_raw,
                );
            }
            let lora_o = lora_m.and_then(|lm| lm.get(l, "o_proj"));
            let o_eff = linear_effective_weight(&layer.out_proj, lora_o, hd, q_dim);
            let mut d_attn_concat = vec![0.0f32; seq * q_dim];
            linear_input_grad(&d_attn_out, &o_eff, &mut d_attn_concat, seq, q_dim, hd);

            let mut dq = vec![0.0f32; seq * q_dim];
            let mut dk = vec![0.0f32; seq * kv_dim];
            let mut dv = vec![0.0f32; seq * kv_dim];
            attention_bwd(
                &d_attn_concat,
                &probs,
                &q,
                &k,
                &v,
                seq,
                nh,
                nkv,
                head_d,
                &mut dq,
                &mut dk,
                &mut dv,
            );

            if is_shared {
                let src = kv_source.unwrap();
                let entry = pending_dkv
                    .entry(src)
                    .or_insert_with(|| (vec![0.0f32; seq * kv_dim], vec![0.0f32; seq * kv_dim]));
                for i in 0..seq * kv_dim {
                    entry.0[i] += dk[i];
                    entry.1[i] += dv[i];
                }
                // Shared layers do not run their own K/V projections.
                let mut d_h_attn = vec![0.0f32; seq * hd];
                rope_backward(
                    &mut dq,
                    seq,
                    nh,
                    head_d,
                    layer.rope_theta,
                    layer.partial_rotary_factor,
                );
                let mut dq_proj = vec![0.0f32; seq * q_dim];
                let mut dw = vec![0.0f32; head_d];
                rmsnorm_bwd(
                    &q_raw,
                    layer.q_norm.weight(),
                    &dq,
                    &mut dw,
                    &mut dq_proj,
                    seq * nh,
                    head_d,
                    eps,
                );
                if lora_m.and_then(|lm| lm.get(l, "q_proj")).is_some() {
                    add_lora_full(
                        &mut lora_acc,
                        l,
                        "q_proj",
                        seq,
                        q_dim,
                        hd,
                        &dq_proj,
                        pre_attn,
                    );
                }
                let lora_q = lora_m.and_then(|lm| lm.get(l, "q_proj"));
                let q_eff = linear_effective_weight(&layer.q_proj, lora_q, q_dim, hd);
                linear_input_grad(&dq_proj, &q_eff, &mut d_h_attn, seq, hd, q_dim);
                let mut d_x_in = vec![0.0f32; seq * hd];
                let mut dw = vec![0.0f32; hd];
                rmsnorm_bwd(
                    x_in,
                    layer.attn_norm.weight(),
                    &d_h_attn,
                    &mut dw,
                    &mut d_x_in,
                    seq,
                    hd,
                    layer.attn_norm.eps(),
                );
                for i in 0..seq * hd {
                    dx[i] = d_x_mid[i] + d_x_in[i];
                }
            } else {
                if let Some((pdk, pdv)) = pending_dkv.remove(&l) {
                    for i in 0..seq * kv_dim {
                        dk[i] += pdk[i];
                        dv[i] += pdv[i];
                    }
                }
                rope_backward(
                    &mut dq,
                    seq,
                    nh,
                    head_d,
                    layer.rope_theta,
                    layer.partial_rotary_factor,
                );
                rope_backward(
                    &mut dk,
                    seq,
                    nkv,
                    head_d,
                    layer.rope_theta,
                    layer.partial_rotary_factor,
                );

                let k_raw =
                    linear_forward_with_lora(&layer.k_proj, lora_m, l, "k_proj", pre_attn, seq);
                let v_raw =
                    linear_forward_with_lora(&layer.v_proj, lora_m, l, "v_proj", pre_attn, seq);

                let mut dq_proj = vec![0.0f32; seq * q_dim];
                let mut dw = vec![0.0f32; head_d];
                rmsnorm_bwd(
                    &q_raw,
                    layer.q_norm.weight(),
                    &dq,
                    &mut dw,
                    &mut dq_proj,
                    seq * nh,
                    head_d,
                    eps,
                );
                let mut dk_proj = vec![0.0f32; seq * kv_dim];
                let mut dw = vec![0.0f32; head_d];
                rmsnorm_bwd(
                    &k_raw,
                    layer.k_norm.weight(),
                    &dk,
                    &mut dw,
                    &mut dk_proj,
                    seq * nkv,
                    head_d,
                    eps,
                );
                let mut dv_raw = vec![0.0f32; seq * kv_dim];
                rmsnorm_no_scale_bwd(&v_raw, &dv, &mut dv_raw, seq * nkv, head_d, eps);

                if lora_m.and_then(|lm| lm.get(l, "q_proj")).is_some() {
                    add_lora_full(
                        &mut lora_acc,
                        l,
                        "q_proj",
                        seq,
                        q_dim,
                        hd,
                        &dq_proj,
                        pre_attn,
                    );
                }
                if lora_m.and_then(|lm| lm.get(l, "k_proj")).is_some() {
                    add_lora_full(
                        &mut lora_acc,
                        l,
                        "k_proj",
                        seq,
                        kv_dim,
                        hd,
                        &dk_proj,
                        pre_attn,
                    );
                }
                if lora_m.and_then(|lm| lm.get(l, "v_proj")).is_some() {
                    add_lora_full(
                        &mut lora_acc,
                        l,
                        "v_proj",
                        seq,
                        kv_dim,
                        hd,
                        &dv_raw,
                        pre_attn,
                    );
                }
                let q_eff = linear_effective_weight(
                    &layer.q_proj,
                    lora_m.and_then(|lm| lm.get(l, "q_proj")),
                    q_dim,
                    hd,
                );
                let k_eff = linear_effective_weight(
                    &layer.k_proj,
                    lora_m.and_then(|lm| lm.get(l, "k_proj")),
                    kv_dim,
                    hd,
                );
                let v_eff = linear_effective_weight(
                    &layer.v_proj,
                    lora_m.and_then(|lm| lm.get(l, "v_proj")),
                    kv_dim,
                    hd,
                );
                let mut d_h_attn = vec![0.0f32; seq * hd];
                let mut d_h_attn_k = vec![0.0f32; seq * hd];
                let mut d_h_attn_v = vec![0.0f32; seq * hd];
                linear_input_grad(&dq_proj, &q_eff, &mut d_h_attn, seq, hd, q_dim);
                linear_input_grad(&dk_proj, &k_eff, &mut d_h_attn_k, seq, hd, kv_dim);
                linear_input_grad(&dv_raw, &v_eff, &mut d_h_attn_v, seq, hd, kv_dim);
                for i in 0..seq * hd {
                    d_h_attn[i] += d_h_attn_k[i] + d_h_attn_v[i];
                }

                let mut d_x_in = vec![0.0f32; seq * hd];
                let mut dw = vec![0.0f32; hd];
                rmsnorm_bwd(
                    x_in,
                    layer.attn_norm.weight(),
                    &d_h_attn,
                    &mut dw,
                    &mut d_x_in,
                    seq,
                    hd,
                    layer.attn_norm.eps(),
                );
                for i in 0..seq * hd {
                    dx[i] = d_x_mid[i] + d_x_in[i];
                }
            }
        }

        let routers = router_acc
            .into_iter()
            .enumerate()
            .filter_map(|(l, g)| {
                g.map(|grad_weights| RouterGradient {
                    layer_idx: l,
                    grad_weights,
                })
            })
            .collect();
        Ok(ModelGradients {
            lora: lora_acc.into_values().collect(),
            routers,
        })
    }
}

/// Apply a [`ModelGradients`] result to the model through `optimizer`.
/// Returns the squared L2 norm of the parameter gradients applied.
pub fn apply_model_gradients(
    model: &mut CpuBlockAttnResModel,
    grads: &ModelGradients,
    optimizer: &mut dyn WeightOptimizer,
) -> f32 {
    let mut norm_sq = 0.0f32;
    for g in &grads.lora {
        let seq = if g.input.is_empty() {
            0
        } else {
            let in_f = model
                .lora_manager
                .as_ref()
                .and_then(|lm| lm.get(g.layer_idx, &g.module))
                .map(|l| l.in_features())
                .unwrap_or(1);
            g.input.len() / in_f.max(1)
        };
        let (ga, gb) = match model
            .lora_manager
            .as_ref()
            .and_then(|lm| lm.get(g.layer_idx, &g.module))
        {
            Some(ll) => ll.backward_grads(&g.grad_output, &g.input, seq),
            None => continue,
        };
        norm_sq += ga.iter().chain(gb.iter()).map(|x| x * x).sum::<f32>();
        let name_a = format!("lora_a_{}_{}", g.layer_idx, g.module);
        let name_b = format!("lora_b_{}_{}", g.layer_idx, g.module);
        if let Some(ll) = model
            .lora_manager
            .as_mut()
            .and_then(|lm| lm.get_mut(g.layer_idx, &g.module))
        {
            optimizer.step(&name_a, &ga, ll.lora_a_mut());
            optimizer.step(&name_b, &gb, ll.lora_b_mut());
        }
    }
    for rg in &grads.routers {
        norm_sq += rg.grad_weights.iter().map(|x| x * x).sum::<f32>();
        if let Some(layer) = model.layers.get_mut(rg.layer_idx) {
            if let Some(ref mut moe) = layer.moe {
                let name = format!("router_{}", rg.layer_idx);
                optimizer.step(&name, &rg.grad_weights, &mut moe.gate_weights);
            }
        }
    }
    norm_sq
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn add_lora_full(
    acc: &mut BTreeMap<(usize, String), LoraGradient>,
    layer_idx: usize,
    module: &str,
    seq: usize,
    out_f: usize,
    in_f: usize,
    grad_output: &[f32],
    input: &[f32],
) {
    let e = acc
        .entry((layer_idx, module.to_string()))
        .or_insert_with(|| LoraGradient {
            layer_idx,
            module: module.to_string(),
            grad_output: vec![0.0f32; seq * out_f],
            input: vec![0.0f32; seq * in_f],
        });
    for (dst, src) in e.grad_output.iter_mut().zip(grad_output.iter()) {
        *dst += *src;
    }
    for (dst, src) in e.input.iter_mut().zip(input.iter()) {
        *dst = *src;
    }
}

fn linear_forward_with_lora(
    linear: &CpuLinear,
    lora_m: Option<&LoraManager>,
    layer_idx: usize,
    module: &str,
    input: &[f32],
    seq: usize,
) -> Vec<f32> {
    let mut out = linear.forward(input, seq);
    if let Some(lm) = lora_m {
        if let Some(lo) = lm.forward(layer_idx, module, input, seq) {
            for (a, b) in out.iter_mut().zip(lo) {
                *a += b;
            }
        }
    }
    out
}

fn add_lora_delta_to_weight(w: &mut [f32], lora: &LoraLayer, out_f: usize, in_f: usize) {
    if lora.is_merged() {
        return;
    }
    let rank = lora.rank();
    let a = lora.lora_a();
    let b = lora.lora_b();
    let scaling = lora.scaling();
    for o in 0..out_f {
        for r in 0..rank {
            let br = b[o * rank + r] * scaling;
            if br == 0.0 {
                continue;
            }
            let row = &mut w[o * in_f..(o + 1) * in_f];
            let ar = &a[r * in_f..(r + 1) * in_f];
            for i in 0..in_f {
                row[i] += br * ar[i];
            }
        }
    }
}

fn linear_effective_weight(
    linear: &CpuLinear,
    lora: Option<&LoraLayer>,
    out_f: usize,
    in_f: usize,
) -> Vec<f32> {
    let mut w = linear.weight();
    if let Some(l) = lora {
        add_lora_delta_to_weight(&mut w, l, out_f, in_f);
    }
    w
}

fn effective_weight_with_lora(
    expert: &TernaryExpert,
    lora: Option<&LoraLayer>,
    out_f: usize,
    in_f: usize,
) -> Vec<f32> {
    let mut w = expert.to_fp32();
    if let Some(l) = lora {
        add_lora_delta_to_weight(&mut w, l, out_f, in_f);
    }
    w
}

/// `dx[t, i] = sum_o dy[t, o] * w[o * in_dim + i]` for an `[out, in]` matrix.
fn linear_input_grad(
    dy: &[f32],
    w_out_in: &[f32],
    dx: &mut [f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) {
    debug_assert_eq!(dy.len(), rows * out_dim);
    debug_assert_eq!(w_out_in.len(), in_dim * out_dim);
    debug_assert_eq!(dx.len(), rows * in_dim);
    for t in 0..rows {
        let dyr = &dy[t * out_dim..(t + 1) * out_dim];
        let dxr = &mut dx[t * in_dim..(t + 1) * in_dim];
        for i in 0..in_dim {
            let mut acc = 0.0f32;
            for o in 0..out_dim {
                acc += dyr[o] * w_out_in[o * in_dim + i];
            }
            dxr[i] = acc;
        }
    }
}

/// `dx[t, i] = sum_o dy[t, o] * w[i * out_dim + o]` for an `[in, out]` matrix.
fn matmul_bwd_x_in_out(
    dy: &[f32],
    w_in_out: &[f32],
    dx: &mut [f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) {
    debug_assert_eq!(dy.len(), rows * out_dim);
    debug_assert_eq!(w_in_out.len(), in_dim * out_dim);
    debug_assert_eq!(dx.len(), rows * in_dim);
    for t in 0..rows {
        let dyr = &dy[t * out_dim..(t + 1) * out_dim];
        let dxr = &mut dx[t * in_dim..(t + 1) * in_dim];
        for i in 0..in_dim {
            let wr = &w_in_out[i * out_dim..(i + 1) * out_dim];
            let mut acc = 0.0f32;
            for o in 0..out_dim {
                acc += dyr[o] * wr[o];
            }
            dxr[i] = acc;
        }
    }
}

fn rope_backward(
    dx: &mut [f32],
    seq: usize,
    heads: usize,
    head_dim: usize,
    theta: f64,
    partial_rotary_factor: f32,
) {
    let rotary_dims = (head_dim as f32 * partial_rotary_factor) as usize;
    let half = rotary_dims / 2;
    if half == 0 {
        return;
    }
    for t in 0..seq {
        let pos = t as f64;
        for h in 0..heads {
            for d in 0..half {
                let freq = 1.0 / theta.powf((2 * d) as f64 / head_dim as f64);
                let angle = pos * freq;
                let cos_a = angle.cos() as f32;
                let sin_a = angle.sin() as f32;
                let base = t * heads * head_dim + h * head_dim;
                let d0 = dx[base + d];
                let d1 = dx[base + d + half];
                dx[base + d] = d0 * cos_a + d1 * sin_a;
                dx[base + d + half] = -d0 * sin_a + d1 * cos_a;
            }
        }
    }
}

fn gelu_tanh_grad(x: f32) -> f32 {
    let c = (2.0 / std::f32::consts::PI).sqrt();
    let inner = c * (x + 0.044715 * x * x * x);
    let tanh = inner.tanh();
    0.5 * (1.0 + tanh) + 0.5 * x * (1.0 - tanh * tanh) * c * (1.0 + 3.0 * 0.044715 * x * x)
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn silu_grad(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}
