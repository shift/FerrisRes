//! Convert an existing model into the FerrisRes-native `FRTRAIN1` checkpoint
//! so it can be reused with looped depth (`visits`).
//!
//! # What it does
//!
//! The inference model ([`CpuBlockAttnResModel`]) stores its projections as
//! ternary [`CpuLinear`] weights, while the trainer ([`F32Model`]) keeps the
//! same parameters as plain f32 tensors in `[in, out]` order. This module is
//! the CPU-side bridge between the two:
//!
//! * [`f32_model_from_cpu`] maps a loaded inference model into the training
//!   structure, preserving the stored layer stack, the Block AttnRes layout
//!   and every norm, and sets the looped depth to the requested `visits`.
//! * [`write_converted_checkpoint`] writes that structure as an `FRTRAIN1`
//!   checkpoint (`train --resume` and `infer` read it back).
//! * [`load_checkpoint_as_cpu_model`] is the inverse for inference: it reads
//!   an `FRTRAIN1` checkpoint and rebuilds the CPU inference model.
//!
//! A conversion is lossless for the tensors the inference structure stores:
//! the ternary weights are written as their dequantised f32 values
//! (`scale * value`), and [`cpu_model_from_f32`] recognises that shape and
//! recovers the exact ternary values and scale (`scale = max|w|`). Embedding,
//! head, final norm and the AttnRes norm are copied verbatim. A genuinely f32
//! tensor (a checkpoint trained at f32 precision) is quantised with the
//! repository's standard absmean quantiser instead.
//!
//! # What is refused
//!
//! Only the dense, full-attention, per-visit, single-expert shape the trainer
//! implements is mappable. MoE, GELU, PLE, KV sharing, hybrid linear
//! attention, softcapping, partial rotary factors, per-layer rope thetas and a
//! non-`1e-6` norm epsilon are refused by name ([`FerrisResError::Unsupported`])
//! instead of being silently dropped.
//!
//! # Looped depth
//!
//! `visits = 1` reproduces the source model exactly. `visits > 1` applies the
//! same stored weights more than once; the weights are shared, never copied,
//! so the parameter count does not grow. A model that was not trained looped
//! will usually degrade at `visits > 1`: fine-tune it first with
//! `ferrisres train --resume <checkpoint> ...` (see
//! `docs/loop-conversion.md`).

use std::path::Path;

use crate::error::{FerrisResError, Result};
use crate::model::cpu_block_attn_res::{
    BlockConfig, CpuBlockAttnResLayer, CpuBlockAttnResModel, KvSharing, MtpHead,
};
use crate::model::cpu_linear::{CpuLinear, CpuRmsNorm};
use crate::model::linear_attention::{AttentionKind, AttentionPattern};
use crate::training::f32_trainer::{
    Adam, F32BlockConfig, F32Config, F32Model, HaltingTrainParams, LayerParams,
};
use crate::training::ternary::Precision;
use crate::training::train_loop::{load_checkpoint, save_checkpoint};

/// Magic of the native training checkpoint, matching `train_loop`.
const CHECKPOINT_MAGIC: &[u8; 8] = b"FRTRAIN1";

/// The only norm epsilon the CPU inference path hardcodes.
const CPU_EPS: f32 = 1e-6;

fn conversion_error(code: &str, detail: String) -> FerrisResError {
    FerrisResError::Unsupported(format!("convert: {}: {}", code, detail))
}

/// True when `path` starts with the `FRTRAIN1` magic.
///
/// Used by `infer` to route a training checkpoint onto the native CPU model
/// path. A missing or unreadable file is simply not a checkpoint; the caller's
/// own open reports the real error.
pub fn is_checkpoint(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic).is_ok() && &magic == CHECKPOINT_MAGIC
}

/// `CpuLinear` stores `[out, in]`; the trainer stores `[in, out]`.
fn linear_to_f32(linear: &CpuLinear) -> Vec<f32> {
    let in_f = linear.in_features();
    let out_f = linear.out_features();
    let weight = linear.weight(); // [out, in]
    let mut out = vec![0.0f32; in_f * out_f];
    for o in 0..out_f {
        for i in 0..in_f {
            out[i * out_f + o] = weight[o * in_f + i];
        }
    }
    out
}

/// Trainer `[in, out]` -> `CpuLinear` `[out, in]`.
///
/// A tensor that is already ternary-dequantised (`w in {0, +s, -s}`) is rebuilt
/// exactly: `s = max|w|` recovers the stored scale, so the round trip through a
/// converted checkpoint is lossless. Any other f32 tensor is quantised with the
/// repository's standard absmean quantiser.
fn linear_from_f32(weight: &[f32], in_f: usize, out_f: usize) -> CpuLinear {
    let mut out = vec![0.0f32; out_f * in_f];
    for i in 0..in_f {
        for o in 0..out_f {
            out[o * in_f + i] = weight[i * out_f + o];
        }
    }
    let max_abs = out.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
    let ternary_shaped = max_abs > 0.0 && out.iter().all(|v| *v == 0.0 || v.abs() == max_abs);
    if ternary_shaped {
        let ternary: Vec<i8> = out
            .iter()
            .map(|v| {
                if *v == 0.0 {
                    0
                } else if *v > 0.0 {
                    1
                } else {
                    -1
                }
            })
            .collect();
        CpuLinear::from_ternary(ternary, max_abs, in_f, out_f)
    } else {
        CpuLinear::from_weight(out, in_f, out_f)
    }
}

fn require_block_layout(block: &BlockConfig, num_layers: usize) -> Result<()> {
    if block.boundary_layers.is_empty() {
        return Ok(());
    }
    if block.layers_per_block == 0 {
        return Err(conversion_error(
            "block_layout_invalid",
            "boundary_layers is non-empty but layers_per_block is 0".into(),
        ));
    }
    if block.num_blocks < block.boundary_layers.len() {
        return Err(conversion_error(
            "block_layout_invalid",
            format!(
                "num_blocks={} does not cover {} boundaries",
                block.num_blocks,
                block.boundary_layers.len()
            ),
        ));
    }
    for (j, &boundary) in block.boundary_layers.iter().enumerate() {
        let expected = (j + 1) * block.layers_per_block - 1;
        if boundary != expected || boundary >= num_layers {
            return Err(conversion_error(
                "block_layout_invalid",
                format!(
                    "boundary {} is layer {} but must be layer {} (the last layer of block {}, \
                     inside {} stored layers)",
                    j, boundary, expected, j, num_layers
                ),
            ));
        }
    }
    Ok(())
}

fn require_norm_eps(name: &str, norm: &CpuRmsNorm) -> Result<()> {
    if norm.eps() != CPU_EPS {
        return Err(conversion_error(
            "eps_not_representable".into(),
            format!(
                "{} has eps={} but the native f32 model uses {} everywhere",
                name,
                norm.eps(),
                CPU_EPS
            ),
        ));
    }
    Ok(())
}

/// Map a loaded inference model into the native f32 training structure.
///
/// The stored layer stack is preserved and `visits` sets how many times it is
/// applied. Everything the training structure cannot represent is refused by
/// name rather than dropped.
pub fn f32_model_from_cpu(
    model: &CpuBlockAttnResModel,
    visits: usize,
    max_seq: usize,
) -> Result<F32Model> {
    if visits == 0 {
        return Err(conversion_error(
            "visits_zero".into(),
            "--visits must be > 0".into(),
        ));
    }
    if max_seq == 0 {
        return Err(conversion_error(
            "max_seq_zero".into(),
            "the recorded maximum sequence length must be > 0".into(),
        ));
    }
    if model.layers.is_empty() {
        return Err(conversion_error(
            "empty_model".into(),
            "the source model has no layers".into(),
        ));
    }
    if model.attention != AttentionPattern::Full {
        return Err(conversion_error(
            "attention_not_mappable".into(),
            format!(
                "{} has no full-attention f32 equivalent",
                model.attention.name()
            ),
        ));
    }
    if model.kv_sharing != KvSharing::PerVisit || model.local_window != 0 {
        return Err(conversion_error(
            "kv_sharing_not_mappable".into(),
            format!(
                "kv_sharing={:?} local_window={} cannot be represented by the f32 trainer \
                 (it always runs per-visit attention)",
                model.kv_sharing, model.local_window
            ),
        ));
    }
    if model.num_kv_shared_layers != 0 {
        return Err(conversion_error(
            "kv_sharing_not_mappable".into(),
            format!(
                "{} KV-shared layers cannot be represented by the f32 trainer",
                model.num_kv_shared_layers
            ),
        ));
    }
    if model.final_logit_softcapping.is_some() {
        return Err(conversion_error(
            "softcapping_not_mappable".into(),
            "final logit softcapping has no f32 trainer equivalent".into(),
        ));
    }
    if model.hidden_size_per_layer_input != 0
        || model.ple_model_projection.is_some()
        || model.ple_projection_norm.is_some()
        || model.embed_tokens_per_layer.is_some()
    {
        return Err(conversion_error(
            "ple_not_mappable".into(),
            "per-layer embeddings (PLE) have no f32 trainer equivalent".into(),
        ));
    }
    if model.lora_manager.is_some() {
        return Err(conversion_error(
            "lora_not_mappable".into(),
            "a model with attached LoRA adapters must be merged before conversion".into(),
        ));
    }
    if model.mtp.is_some() {
        return Err(conversion_error(
            "mtp_not_mappable".into(),
            "the native MTP head is not carried into a converted checkpoint".into(),
        ));
    }
    if model.halting.is_some() != model.halting_head.is_some() {
        return Err(conversion_error(
            "halting_incomplete".into(),
            "adaptive halting needs both halting config and head; refusing to drop the \
             partial pair"
                .into(),
        ));
    }

    let hidden = model.hidden_dim;
    let vocab = model.vocab_size;
    if hidden == 0 || vocab == 0 {
        return Err(conversion_error(
            "empty_model".into(),
            format!(
                "hidden_dim={} vocab_size={} must both be > 0",
                hidden, vocab
            ),
        ));
    }
    if model.embed_tokens.len() != vocab * hidden {
        return Err(conversion_error(
            "embedding_shape".into(),
            format!(
                "embed_tokens has {} values, expected vocab*hidden={}",
                model.embed_tokens.len(),
                vocab * hidden
            ),
        ));
    }
    if !model.lm_head.is_empty() && model.lm_head.len() != hidden * vocab {
        return Err(conversion_error(
            "lm_head_shape".into(),
            format!(
                "lm_head has {} values, expected hidden*vocab={}",
                model.lm_head.len(),
                hidden * vocab
            ),
        ));
    }
    if model.final_norm.len() != hidden {
        return Err(conversion_error(
            "final_norm_shape".into(),
            format!(
                "final_norm has {} values, expected hidden={}",
                model.final_norm.len(),
                hidden
            ),
        ));
    }
    if model.block_config.attn_res_norm.len() != hidden {
        return Err(conversion_error(
            "attn_res_norm_shape".into(),
            format!(
                "attn_res_norm has {} values, expected hidden={}",
                model.block_config.attn_res_norm.len(),
                hidden
            ),
        ));
    }
    require_block_layout(&model.block_config, model.layers.len())?;

    let first = &model.layers[0];
    let num_heads = first.num_heads;
    let num_kv_heads = first.num_kv_heads;
    let head_dim = first.head_dim;
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let rope_theta = first.rope_theta;
    let intermediate = first
        .ffn_gate
        .as_ref()
        .map(|gate| gate.out_features())
        .unwrap_or(0);
    if num_heads == 0 || num_kv_heads == 0 || head_dim == 0 || intermediate == 0 {
        return Err(conversion_error(
            "empty_model".into(),
            format!(
                "heads={} kv_heads={} head_dim={} intermediate={} must all be > 0",
                num_heads, num_kv_heads, head_dim, intermediate
            ),
        ));
    }
    if num_heads % num_kv_heads != 0 {
        return Err(conversion_error(
            "head_layout_invalid".into(),
            format!(
                "num_heads={} is not a multiple of num_kv_heads={}",
                num_heads, num_kv_heads
            ),
        ));
    }

    let mut layers = Vec::with_capacity(model.layers.len());
    for (idx, layer) in model.layers.iter().enumerate() {
        if layer.hidden_dim != hidden
            || layer.num_heads != num_heads
            || layer.num_kv_heads != num_kv_heads
            || layer.head_dim != head_dim
            || layer.intermediate_dim != intermediate
        {
            return Err(conversion_error(
                "heterogeneous_layers".into(),
                format!(
                    "layer {} is hidden={} heads={} kv_heads={} head_dim={} intermediate={}; \
                     layer 0 is hidden={} heads={} kv_heads={} head_dim={} intermediate={}",
                    idx,
                    layer.hidden_dim,
                    layer.num_heads,
                    layer.num_kv_heads,
                    layer.head_dim,
                    layer.intermediate_dim,
                    hidden,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    intermediate
                ),
            ));
        }
        if layer.moe.is_some() {
            return Err(conversion_error(
                "moe_not_mappable".into(),
                format!("layer {} is a mixture-of-experts layer", idx),
            ));
        }
        if layer.use_gelu {
            return Err(conversion_error(
                "gelu_not_mappable".into(),
                format!(
                    "layer {} uses GELU; the f32 trainer implements SwiGLU only",
                    idx
                ),
            ));
        }
        if layer.partial_rotary_factor != 1.0 {
            return Err(conversion_error(
                "partial_rotary_not_mappable".into(),
                format!(
                    "layer {} has partial_rotary_factor={}; only full rotary is representable",
                    idx, layer.partial_rotary_factor
                ),
            ));
        }
        if layer.rope_theta != rope_theta {
            return Err(conversion_error(
                "per_layer_rope_not_mappable".into(),
                format!(
                    "layer {} has rope_theta={} but layer 0 has {}; the f32 config stores one value",
                    idx, layer.rope_theta, rope_theta
                ),
            ));
        }
        if layer.kv_shared {
            return Err(conversion_error(
                "kv_sharing_not_mappable".into(),
                format!("layer {} is KV-shared", idx),
            ));
        }
        if layer.ple_input_gate.is_some()
            || layer.ple_projection.is_some()
            || layer.ple_post_norm.is_some()
        {
            return Err(conversion_error(
                "ple_not_mappable".into(),
                format!("layer {} carries per-layer-embedding weights", idx),
            ));
        }
        let (Some(gate), Some(up), Some(down)) = (
            layer.ffn_gate.as_ref(),
            layer.ffn_up.as_ref(),
            layer.ffn_down.as_ref(),
        ) else {
            return Err(conversion_error(
                "dense_ffn_missing".into(),
                format!("layer {} has an incomplete dense FFN", idx),
            ));
        };
        if gate.in_features() != hidden
            || gate.out_features() != intermediate
            || up.in_features() != hidden
            || up.out_features() != intermediate
            || down.in_features() != intermediate
            || down.out_features() != hidden
        {
            return Err(conversion_error(
                "ffn_shape".into(),
                format!("layer {} FFN shapes do not match the model config", idx),
            ));
        }
        if layer.q_proj.in_features() != hidden
            || layer.q_proj.out_features() != q_dim
            || layer.k_proj.in_features() != hidden
            || layer.k_proj.out_features() != kv_dim
            || layer.v_proj.in_features() != hidden
            || layer.v_proj.out_features() != kv_dim
            || layer.out_proj.in_features() != q_dim
            || layer.out_proj.out_features() != hidden
        {
            return Err(conversion_error(
                "attention_shape".into(),
                format!(
                    "layer {} attention shapes do not match the model config",
                    idx
                ),
            ));
        }
        if layer.q_norm.weight().len() != head_dim || layer.k_norm.weight().len() != head_dim {
            return Err(conversion_error(
                "attention_shape".into(),
                format!(
                    "layer {} Q/K norm has {} / {} weights, expected head_dim={}",
                    idx,
                    layer.q_norm.weight().len(),
                    layer.k_norm.weight().len(),
                    head_dim
                ),
            ));
        }
        for (name, norm) in [
            ("attn_norm", &layer.attn_norm),
            ("post_attn_norm", &layer.post_attn_norm),
            ("pre_ffn_norm", &layer.pre_ffn_norm),
            ("post_ffn_norm", &layer.post_ffn_norm),
        ] {
            require_norm_eps(&format!("layer {}.{}", idx, name), norm)?;
            if norm.hidden_dim() != hidden {
                return Err(conversion_error(
                    "attention_shape".into(),
                    format!(
                        "layer {}.{} has {} weights, expected hidden={}",
                        idx,
                        name,
                        norm.hidden_dim(),
                        hidden
                    ),
                ));
            }
        }

        let q = linear_to_f32(&layer.q_proj);
        let k = linear_to_f32(&layer.k_proj);
        let v = linear_to_f32(&layer.v_proj);
        let o = linear_to_f32(&layer.out_proj);
        let gate_w = linear_to_f32(gate);
        let up_w = linear_to_f32(up);
        let down_w = linear_to_f32(down);

        layers.push(LayerParams {
            attn_norm_w: layer.attn_norm.weight().to_vec(),
            q,
            k,
            v,
            q_norm_w: layer.q_norm.weight().to_vec(),
            k_norm_w: layer.k_norm.weight().to_vec(),
            o,
            post_attn_norm_w: layer.post_attn_norm.weight().to_vec(),
            pre_ffn_norm_w: layer.pre_ffn_norm.weight().to_vec(),
            gate: gate_w,
            up: up_w,
            down: down_w,
            extra_experts: Vec::new(),
            router: Vec::new(),
            post_ffn_norm_w: layer.post_ffn_norm.weight().to_vec(),
            layer_scalar: layer.layer_scalar,
            attention_kind: AttentionKind::Full,
            linear_gate: Vec::new(),
        });
    }

    let config = F32Config {
        hidden,
        num_layers: layers.len(),
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate,
        vocab,
        max_seq,
        rope_theta: rope_theta as f32,
        eps: CPU_EPS,
        visits,
        experts: 1,
        tie_embeddings: model.lm_head.is_empty(),
        attention: AttentionPattern::Full,
    };
    // The trainer's own invariants (positive dims, heads divisible, ...) are
    // assertions inside `F32Config::validate`; every input here was checked
    // above, and `visits`/`max_seq` were checked at the top.

    Ok(F32Model {
        config,
        block_config: F32BlockConfig {
            num_blocks: model.block_config.num_blocks,
            layers_per_block: model.block_config.layers_per_block,
            boundary_layers: model.block_config.boundary_layers.clone(),
        },
        embed: model.embed_tokens.clone(),
        layers,
        final_norm_w: model.final_norm.clone(),
        lm_head: model.lm_head.clone(),
        attn_res_norm: model.block_config.attn_res_norm.clone(),
        rope_reindex: None,
        mtp: None,
        halting: match (&model.halting, &model.halting_head) {
            (Some(config), Some(head)) => Some(HaltingTrainParams {
                config: config.clone(),
                head: head.clone(),
            }),
            _ => None,
        },
        // Carry the source's loop scope through; `write_converted_checkpoint`
        // replaces it when `--loop-range` asks for a specific range.
        loop_groups: model.loop_groups.clone(),
    })
}

/// Rebuild the CPU inference model from a native f32 model.
///
/// This is the inverse of [`f32_model_from_cpu`]. The `visits` recorded in the
/// checkpoint are carried over; the model is otherwise dense, full attention
/// and per-visit, which is the only shape the conversion accepts.
pub fn cpu_model_from_f32(model: &F32Model) -> Result<CpuBlockAttnResModel> {
    let cfg = &model.config;
    if cfg.visits == 0 {
        return Err(conversion_error(
            "visits_zero".into(),
            "the checkpoint records visits=0".into(),
        ));
    }
    if cfg.attention != AttentionPattern::Full {
        return Err(conversion_error(
            "attention_not_mappable".into(),
            format!(
                "{} cannot be rebuilt as a CPU full-attention model",
                cfg.attention.name()
            ),
        ));
    }
    if cfg.experts != 1 {
        return Err(conversion_error(
            "moe_not_mappable".into(),
            format!(
                "experts={} is not supported by this conversion",
                cfg.experts
            ),
        ));
    }
    if model.rope_reindex.is_some() {
        return Err(conversion_error(
            "rirope_not_mappable".into(),
            "RiRoPE position reindexing is not implemented by CPU inference".into(),
        ));
    }
    if model.layers.len() != cfg.num_layers {
        return Err(conversion_error(
            "layer_count".into(),
            format!(
                "checkpoint has {} layers but its config says {}",
                model.layers.len(),
                cfg.num_layers
            ),
        ));
    }

    let hidden = cfg.hidden;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    if cfg.tie_embeddings != model.lm_head.is_empty() {
        return Err(conversion_error(
            "head_shape".into(),
            format!(
                "config says tie_embeddings={} but lm_head is {}",
                cfg.tie_embeddings,
                if model.lm_head.is_empty() {
                    "empty"
                } else {
                    "present"
                }
            ),
        ));
    }
    if model.embed.len() != cfg.vocab * hidden {
        return Err(conversion_error(
            "embedding_shape".into(),
            format!(
                "embed has {} values, expected vocab*hidden={}",
                model.embed.len(),
                cfg.vocab * hidden
            ),
        ));
    }
    if !model.lm_head.is_empty() && model.lm_head.len() != hidden * cfg.vocab {
        return Err(conversion_error(
            "head_shape".into(),
            format!(
                "lm_head has {} values, expected hidden*vocab={}",
                model.lm_head.len(),
                hidden * cfg.vocab
            ),
        ));
    }
    if model.final_norm_w.len() != hidden || model.attn_res_norm.len() != hidden {
        return Err(conversion_error(
            "norm_shape".into(),
            format!(
                "final_norm / attn_res_norm have {} / {} values, expected hidden={}",
                model.final_norm_w.len(),
                model.attn_res_norm.len(),
                hidden
            ),
        ));
    }
    require_block_layout(
        &BlockConfig {
            num_blocks: model.block_config.num_blocks,
            layers_per_block: model.block_config.layers_per_block,
            boundary_layers: model.block_config.boundary_layers.clone(),
            attn_res_proj: Vec::new(),
            attn_res_norm: Vec::new(),
        },
        model.layers.len(),
    )?;

    let mut layers = Vec::with_capacity(model.layers.len());
    for (idx, lp) in model.layers.iter().enumerate() {
        if !lp.extra_experts.is_empty() || !lp.router.is_empty() {
            return Err(conversion_error(
                "moe_not_mappable".into(),
                format!("layer {} carries mixture-of-experts weights", idx),
            ));
        }
        if !lp.linear_gate.is_empty() || lp.attention_kind != AttentionKind::Full {
            return Err(conversion_error(
                "linear_attention_not_mappable".into(),
                format!("layer {} uses linear attention", idx),
            ));
        }
        let expected: [(&str, usize, usize); 10] = [
            ("q", lp.q.len(), hidden * q_dim),
            ("k", lp.k.len(), hidden * kv_dim),
            ("v", lp.v.len(), hidden * kv_dim),
            ("o", lp.o.len(), q_dim * hidden),
            ("gate", lp.gate.len(), hidden * cfg.intermediate),
            ("up", lp.up.len(), hidden * cfg.intermediate),
            ("down", lp.down.len(), cfg.intermediate * hidden),
            ("q_norm", lp.q_norm_w.len(), cfg.head_dim),
            ("k_norm", lp.k_norm_w.len(), cfg.head_dim),
            ("attn_norm", lp.attn_norm_w.len(), hidden),
        ];
        for (name, got, want) in expected {
            if got != want {
                return Err(conversion_error(
                    "tensor_shape".into(),
                    format!(
                        "layer {}.{} has {} values, expected {}",
                        idx, name, got, want
                    ),
                ));
            }
        }
        for (name, values) in [
            ("post_attn_norm", &lp.post_attn_norm_w),
            ("pre_ffn_norm", &lp.pre_ffn_norm_w),
            ("post_ffn_norm", &lp.post_ffn_norm_w),
        ] {
            if values.len() != hidden {
                return Err(conversion_error(
                    "tensor_shape".into(),
                    format!(
                        "layer {}.{} has {} values, expected hidden={}",
                        idx,
                        name,
                        values.len(),
                        hidden
                    ),
                ));
            }
        }
        layers.push(CpuBlockAttnResLayer {
            layer_number: idx,
            hidden_dim: hidden,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            intermediate_dim: cfg.intermediate,
            attn_norm: CpuRmsNorm::from_weight(lp.attn_norm_w.clone(), cfg.eps),
            q_proj: linear_from_f32(&lp.q, hidden, q_dim),
            k_proj: linear_from_f32(&lp.k, hidden, kv_dim),
            v_proj: linear_from_f32(&lp.v, hidden, kv_dim),
            out_proj: linear_from_f32(&lp.o, q_dim, hidden),
            q_norm: CpuRmsNorm::from_weight(lp.q_norm_w.clone(), cfg.eps),
            k_norm: CpuRmsNorm::from_weight(lp.k_norm_w.clone(), cfg.eps),
            // V is normalised without a learned scale by both forwards.
            v_norm: CpuRmsNorm::new(cfg.head_dim, cfg.eps),
            post_attn_norm: CpuRmsNorm::from_weight(lp.post_attn_norm_w.clone(), cfg.eps),
            pre_ffn_norm: CpuRmsNorm::from_weight(lp.pre_ffn_norm_w.clone(), cfg.eps),
            ffn_gate: Some(linear_from_f32(&lp.gate, hidden, cfg.intermediate)),
            ffn_up: Some(linear_from_f32(&lp.up, hidden, cfg.intermediate)),
            ffn_down: Some(linear_from_f32(&lp.down, cfg.intermediate, hidden)),
            moe: None,
            post_ffn_norm: CpuRmsNorm::from_weight(lp.post_ffn_norm_w.clone(), cfg.eps),
            layer_scalar: lp.layer_scalar,
            ple_input_gate: None,
            ple_projection: None,
            ple_post_norm: None,
            rope_theta: cfg.rope_theta as f64,
            partial_rotary_factor: 1.0,
            use_gelu: false,
            kv_shared: false,
        });
    }

    Ok(CpuBlockAttnResModel {
        layers,
        embed_tokens: model.embed.clone(),
        lm_head: model.lm_head.clone(),
        final_norm: model.final_norm_w.clone(),
        hidden_dim: hidden,
        vocab_size: cfg.vocab,
        num_layers: cfg.num_layers,
        visits: cfg.visits,
        loop_groups: model.loop_groups.clone(),
        attention: AttentionPattern::Full,
        kv_sharing: KvSharing::PerVisit,
        local_window: 0,
        final_logit_softcapping: None,
        ple_model_projection: None,
        ple_projection_norm: None,
        embed_tokens_per_layer: None,
        hidden_size_per_layer_input: 0,
        num_kv_shared_layers: 0,
        block_config: BlockConfig {
            num_blocks: model.block_config.num_blocks,
            layers_per_block: model.block_config.layers_per_block,
            boundary_layers: model.block_config.boundary_layers.clone(),
            // The inference forward never reads the inter-block projection.
            attn_res_proj: vec![0.0; hidden * hidden],
            attn_res_norm: model.attn_res_norm.clone(),
        },
        lora_manager: None,
        halting: model.halting.as_ref().map(|h| h.config.clone()),
        halting_head: model.halting.as_ref().map(|h| h.head.clone()),
        mtp: model.mtp.as_ref().map(|mtp| MtpHead {
            norm_w: mtp.norm_w.clone(),
            proj: mtp.proj.clone(),
            loss_weight: mtp.loss_weight,
        }),
    })
}

/// Convert `model` and write it as an `FRTRAIN1` checkpoint at `output`.
///
/// Sets the looped depth to `visits` and records `max_seq` as the checkpoint's
/// context length. Refuses `visits == 0` and an existing `output` by name; the
/// file is written atomically by [`save_checkpoint`]. Returns the written
/// config so the CLI can print the matching `train --resume` flags.
pub fn write_converted_checkpoint(
    model: &CpuBlockAttnResModel,
    output: &Path,
    visits: usize,
    max_seq: usize,
) -> Result<F32Config> {
    write_converted_checkpoint_with_loop_range(model, output, visits, max_seq, None)
}

/// [`write_converted_checkpoint`] with an optional loop range: `Some((start,
/// end))` records a single loop group covering layers `start..end` that runs
/// `visits` times, replacing whatever scope the source model carried. The
/// range is validated against the layer count and the whole-stack `visits`
/// before anything is written.
pub fn write_converted_checkpoint_with_loop_range(
    model: &CpuBlockAttnResModel,
    output: &Path,
    visits: usize,
    max_seq: usize,
    loop_range: Option<(usize, usize)>,
) -> Result<F32Config> {
    if visits == 0 {
        return Err(conversion_error(
            "visits_zero".into(),
            "--visits must be > 0".into(),
        ));
    }
    if output.exists() {
        return Err(conversion_error(
            "output_exists".into(),
            format!(
                "{} already exists; refusing to overwrite it",
                output.display()
            ),
        ));
    }
    let mut converted = f32_model_from_cpu(model, visits, max_seq)?;
    if let Some((start, end)) = loop_range {
        let group = crate::model::cpu_block_attn_res::LoopGroup {
            start,
            end,
            visits,
            step_embedding: false,
            exit: false,
        };
        crate::model::cpu_block_attn_res::validate_loop_groups(
            std::slice::from_ref(&group),
            converted.config.num_layers,
            converted.config.visits,
        )?;
        converted.loop_groups = vec![group];
    }
    crate::model::cpu_block_attn_res::validate_loop_groups(
        &converted.loop_groups,
        converted.config.num_layers,
        converted.config.visits,
    )?;
    let adam = Adam::new(&converted);
    // Step 0, loss 0: a freshly converted checkpoint has no optimizer history.
    // F32 precision because the tensors are the trainer's plain f32 weights.
    save_checkpoint(
        output,
        &converted,
        &adam,
        0,
        0.0,
        Precision::F32,
        0,
        1,
        false,
        false,
    )?;
    Ok(converted.config)
}

/// Read an `FRTRAIN1` checkpoint and rebuild the CPU inference model.
pub fn load_checkpoint_as_cpu_model(path: &Path) -> Result<CpuBlockAttnResModel> {
    let (model, _adam, _step, _precision, _sampler_seed, _world_size) = load_checkpoint(path)?;
    cpu_model_from_f32(&model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::export_gguf::{export_checkpoint_gguf, GgufQuant};
    use crate::training::train_loop::load_checkpoint;
    use std::path::PathBuf;

    const HIDDEN: usize = 8;
    const HEADS: usize = 2;
    const KV_HEADS: usize = 1;
    const HEAD_DIM: usize = 4;
    const INTERMEDIATE: usize = 16;
    const VOCAB: usize = 32;
    const MAX_SEQ: usize = 8;

    fn pattern(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0
            })
            .collect()
    }

    fn norm_pattern(n: usize, seed: u64) -> Vec<f32> {
        pattern(n, seed)
            .into_iter()
            .map(|v| 1.0 + 0.1 * v)
            .collect()
    }

    fn tiny_layer(idx: usize) -> CpuBlockAttnResLayer {
        let q_dim = HEADS * HEAD_DIM;
        let kv_dim = KV_HEADS * HEAD_DIM;
        let seed = 10 + idx as u64 * 100;
        CpuBlockAttnResLayer {
            layer_number: idx,
            hidden_dim: HIDDEN,
            num_heads: HEADS,
            num_kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            intermediate_dim: INTERMEDIATE,
            attn_norm: CpuRmsNorm::from_weight(norm_pattern(HIDDEN, seed), 1e-6),
            q_proj: CpuLinear::from_weight(pattern(HIDDEN * q_dim, seed + 1), HIDDEN, q_dim),
            k_proj: CpuLinear::from_weight(pattern(HIDDEN * kv_dim, seed + 2), HIDDEN, kv_dim),
            v_proj: CpuLinear::from_weight(pattern(HIDDEN * kv_dim, seed + 3), HIDDEN, kv_dim),
            out_proj: CpuLinear::from_weight(pattern(q_dim * HIDDEN, seed + 4), q_dim, HIDDEN),
            q_norm: CpuRmsNorm::from_weight(norm_pattern(HEAD_DIM, seed + 5), 1e-6),
            k_norm: CpuRmsNorm::from_weight(norm_pattern(HEAD_DIM, seed + 6), 1e-6),
            v_norm: CpuRmsNorm::new(HEAD_DIM, 1e-6),
            post_attn_norm: CpuRmsNorm::from_weight(norm_pattern(HIDDEN, seed + 7), 1e-6),
            pre_ffn_norm: CpuRmsNorm::from_weight(norm_pattern(HIDDEN, seed + 8), 1e-6),
            ffn_gate: Some(CpuLinear::from_weight(
                pattern(HIDDEN * INTERMEDIATE, seed + 9),
                HIDDEN,
                INTERMEDIATE,
            )),
            ffn_up: Some(CpuLinear::from_weight(
                pattern(HIDDEN * INTERMEDIATE, seed + 10),
                HIDDEN,
                INTERMEDIATE,
            )),
            ffn_down: Some(CpuLinear::from_weight(
                pattern(INTERMEDIATE * HIDDEN, seed + 11),
                INTERMEDIATE,
                HIDDEN,
            )),
            moe: None,
            post_ffn_norm: CpuRmsNorm::from_weight(norm_pattern(HIDDEN, seed + 12), 1e-6),
            layer_scalar: 0.75 + 0.05 * idx as f32,
            ple_input_gate: None,
            ple_projection: None,
            ple_post_norm: None,
            rope_theta: 10_000.0,
            partial_rotary_factor: 1.0,
            use_gelu: false,
            kv_shared: false,
        }
    }

    fn tiny_model(visits: usize) -> CpuBlockAttnResModel {
        let num_layers = 2;
        CpuBlockAttnResModel {
            layers: (0..num_layers).map(tiny_layer).collect(),
            embed_tokens: pattern(VOCAB * HIDDEN, 1),
            lm_head: pattern(HIDDEN * VOCAB, 2),
            final_norm: norm_pattern(HIDDEN, 3),
            hidden_dim: HIDDEN,
            vocab_size: VOCAB,
            num_layers,
            visits,
            loop_groups: Vec::new(),
            attention: AttentionPattern::Full,
            kv_sharing: KvSharing::PerVisit,
            local_window: 0,
            final_logit_softcapping: None,
            ple_model_projection: None,
            ple_projection_norm: None,
            embed_tokens_per_layer: None,
            hidden_size_per_layer_input: 0,
            num_kv_shared_layers: 0,
            block_config: BlockConfig {
                num_blocks: 0,
                layers_per_block: 0,
                boundary_layers: Vec::new(),
                attn_res_proj: vec![0.0; HIDDEN * HIDDEN],
                attn_res_norm: norm_pattern(HIDDEN, 4),
            },
            lora_manager: None,
            halting: None,
            halting_head: None,
            mtp: None,
        }
    }

    fn test_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "frs-loop-conversion-{}-{}",
            name,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");
        dir
    }

    fn greedy(logits: &[f32], vocab: usize) -> Vec<usize> {
        logits
            .chunks(vocab)
            .map(|row| {
                row.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).expect("finite logits"))
                    .map(|(i, _)| i)
                    .expect("non-empty row")
            })
            .collect()
    }

    #[test]
    fn convert_round_trip_preserves_greedy_output() {
        let dir = test_dir("round-trip");
        let checkpoint = dir.join("model.frs");
        let model = tiny_model(1);
        let tokens = [1u32, 5, 7, 3];
        let original = model.forward(&tokens);

        write_converted_checkpoint(&model, &checkpoint, 1, MAX_SEQ).expect("convert");
        let loaded = load_checkpoint_as_cpu_model(&checkpoint).expect("load");

        assert_eq!(loaded.visits, 1, "visits must survive the checkpoint");
        let round_tripped = loaded.forward(&tokens);
        assert_eq!(
            greedy(&original, VOCAB),
            greedy(&round_tripped, VOCAB),
            "greedy tokens changed across the checkpoint round trip"
        );
        let max_diff = original
            .iter()
            .zip(&round_tripped)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-5,
            "logits moved by {} across the round trip",
            max_diff
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn convert_visits_round_trip_through_checkpoint() {
        let dir = test_dir("visits");
        let checkpoint = dir.join("looped.frs");
        let model = tiny_model(1);

        let written = write_converted_checkpoint(&model, &checkpoint, 3, MAX_SEQ).expect("convert");
        assert_eq!(written.visits, 3);

        let (f32_model, adam, step, _, _, world) = load_checkpoint(&checkpoint).expect("load");
        assert_eq!(
            f32_model.config.visits, 3,
            "checkpoint header/config visits"
        );
        assert_eq!(step, 0);
        assert_eq!(world, 1);
        assert!(adam.t == 0 && adam.m.iter().all(|&v| v == 0.0));

        let cpu = load_checkpoint_as_cpu_model(&checkpoint).expect("load as cpu");
        assert_eq!(cpu.visits, 3);
        let logits = cpu.forward(&[2, 4, 6]);
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "looped checkpoint produced non-finite logits"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `--loop-range` records a single group covering `START..END` that runs
    /// `visits` times; the group survives the checkpoint round trip and the
    /// loaded model computes with the grouped scope (docs/loop-scope-config.md
    /// acceptance #5).
    #[test]
    fn convert_loop_range_round_trip() {
        let dir = test_dir("loop-range");
        let checkpoint = dir.join("looped.frs");
        let model = tiny_model(1);

        let written = write_converted_checkpoint_with_loop_range(
            &model,
            &checkpoint,
            3,
            MAX_SEQ,
            Some((1, 2)),
        )
        .expect("convert with loop range");
        assert_eq!(written.visits, 3);

        let (f32_model, _, _, _, _, _) = load_checkpoint(&checkpoint).expect("load");
        assert_eq!(f32_model.loop_groups.len(), 1);
        assert_eq!(f32_model.loop_groups[0].start, 1);
        assert_eq!(f32_model.loop_groups[0].end, 2);
        assert_eq!(f32_model.loop_groups[0].visits, 3);

        let cpu = load_checkpoint_as_cpu_model(&checkpoint).expect("load as cpu");
        assert_eq!(cpu.loop_groups.len(), 1);
        assert_eq!(cpu.layer_visit_budgets(), vec![1, 3]);
        // Layer 0 runs once, layer 1 three times: fewer KV slots than the
        // whole-stack loop would need.
        assert_eq!(cpu.kv_cache_slots(), 1 + 3);
        let logits = cpu.forward(&[2, 4, 6]);
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "grouped checkpoint produced non-finite logits"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A loop range that does not fit the stored layers is refused by name
    /// before anything is written.
    #[test]
    fn convert_loop_range_out_of_bounds_is_refused() {
        let dir = test_dir("loop-range-oob");
        let checkpoint = dir.join("looped.frs");
        let model = tiny_model(1);
        let error = write_converted_checkpoint_with_loop_range(
            &model,
            &checkpoint,
            3,
            MAX_SEQ,
            Some((0, 5)),
        )
        .expect_err("out-of-bounds range must be refused");
        assert!(
            format!("{error}").contains("exceeds"),
            "error must name the problem: {error}"
        );
        assert!(!checkpoint.exists(), "nothing may be written on refusal");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn convert_looped_smoke_runs_two_visits() {
        let dir = test_dir("looped-smoke");
        let checkpoint = dir.join("looped.frs");
        let model = tiny_model(1);
        write_converted_checkpoint(&model, &checkpoint, 2, MAX_SEQ).expect("convert");
        let cpu = load_checkpoint_as_cpu_model(&checkpoint).expect("load");
        assert_eq!(cpu.visits, 2);
        // Two visits share the stored weights: no extra parameters.
        let one = tiny_model(1);
        assert_eq!(cpu.layers.len(), one.layers.len());
        let logits = cpu.forward(&[1, 2, 3, 4]);
        assert_eq!(logits.len(), 4 * VOCAB);
        assert!(logits.iter().all(|v| v.is_finite()));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn convert_checkpoint_resumes_in_train_loop() {
        use crate::training::train_loop::{run, TrainOptions};

        let dir = test_dir("resume");
        let checkpoint = dir.join("model.frs");
        let output = dir.join("resumed.frs");
        let model = tiny_model(1);
        // max_seq is the trainer's seq_len on resume: the CLI builds
        // F32Config.max_seq from --seq-len and refuses a mismatch.
        write_converted_checkpoint(&model, &checkpoint, 1, 4).expect("convert");
        let (converted, _, _, _, _, _) = load_checkpoint(&checkpoint).expect("load");

        let options = TrainOptions {
            loop_range: None,
            loop_schedule: None,
            config: converted.config,
            seq_len: 4,
            batch_size: 1,
            epochs: 1,
            tokens: None,
            val_data: None,
            val_every: 250,
            learning_rate: 1e-3,
            seed: 7,
            checkpoint_every: 0,
            output,
            resume: Some(checkpoint),
            log_every: 0,
            precision: Precision::F32,
            ternary_group_size: 64,
            ternary_refresh_every: 10,
            ternary_quantise_device: true,
            rirope_block_size: None,
            rirope_anchor_stride: None,
            mtp_loss_weight: None,
            moe_load_balance_weight: 0.0,
            rank: 0,
            world_size: 1,
            exchange_dir: None,
            average_every: 25,
            exchange_timeout: std::time::Duration::from_secs(60),
            grad_clip: 0.0,
            visit_sample: None,
            latent_bf16: false,
            adam_int8: false,
        };
        let report = run(&options, &[1, 2, 3, 4, 5]).expect("resume from a converted checkpoint");
        assert_eq!(report.resumed_from, 0, "a converted checkpoint is step 0");
        assert_eq!(report.steps_run, 1);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn convert_refuses_zero_visits() {
        let dir = test_dir("zero-visits");
        let checkpoint = dir.join("zero.frs");
        let error = write_converted_checkpoint(&tiny_model(1), &checkpoint, 0, MAX_SEQ)
            .expect_err("visits=0 must be refused");
        let text = error.to_string();
        assert!(text.contains("visits_zero"), "{text}");
        assert!(text.contains("--visits"), "{text}");
        assert!(!checkpoint.exists(), "a refused conversion writes nothing");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn convert_refuses_existing_output() {
        let dir = test_dir("existing");
        let checkpoint = dir.join("exists.frs");
        std::fs::write(&checkpoint, b"keep me").expect("seed output");
        let error = write_converted_checkpoint(&tiny_model(1), &checkpoint, 1, MAX_SEQ)
            .expect_err("an existing output must be refused");
        assert!(error.to_string().contains("output_exists"), "{error}");
        assert_eq!(
            std::fs::read(&checkpoint).expect("read"),
            b"keep me",
            "the existing file must be untouched"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn convert_refuses_unmappable_architectures_by_name() {
        let mut moe = tiny_model(1);
        moe.layers[1].moe = Some(crate::model::cpu_moe::CpuMoELayer::new(
            HIDDEN,
            INTERMEDIATE,
            2,
            1,
        ));
        let error = f32_model_from_cpu(&moe, 1, MAX_SEQ).expect_err("MoE must be refused");
        assert!(error.to_string().contains("moe_not_mappable"), "{error}");

        let mut gelu = tiny_model(1);
        gelu.layers[0].use_gelu = true;
        let error = f32_model_from_cpu(&gelu, 1, MAX_SEQ).expect_err("GELU must be refused");
        assert!(error.to_string().contains("gelu_not_mappable"), "{error}");

        let mut softcap = tiny_model(1);
        softcap.final_logit_softcapping = Some(30.0);
        let error = f32_model_from_cpu(&softcap, 1, MAX_SEQ).expect_err("softcap must be refused");
        assert!(
            error.to_string().contains("softcapping_not_mappable"),
            "{error}"
        );
    }

    #[test]
    fn convert_refuses_invalid_block_layout() {
        let mut model = tiny_model(1);
        model.block_config = BlockConfig {
            num_blocks: 1,
            layers_per_block: 2,
            // Layer 0 is not the last layer of block 0 (which is layer 1).
            boundary_layers: vec![0],
            attn_res_proj: vec![0.0; HIDDEN * HIDDEN],
            attn_res_norm: vec![1.0; HIDDEN],
        };
        let error = f32_model_from_cpu(&model, 1, MAX_SEQ).expect_err("bad layout");
        assert!(
            error.to_string().contains("block_layout_invalid"),
            "{error}"
        );
    }

    #[test]
    fn convert_gguf_round_trip_preserves_greedy_output() {
        let dir = test_dir("gguf");
        let checkpoint = dir.join("model.frs");
        let gguf_prefix = dir.join("model");
        let model = tiny_model(1);
        let tokens = [3u32, 1, 9, 4];
        let original = model.forward(&tokens);

        write_converted_checkpoint(&model, &checkpoint, 1, MAX_SEQ).expect("convert");
        export_checkpoint_gguf(&checkpoint, &gguf_prefix, GgufQuant::F32, None)
            .expect("export gguf");
        let gguf_path = gguf_prefix.with_extension("gguf");
        let from_gguf =
            crate::training::export_gguf::load_gguf_model(&gguf_path).expect("load gguf");

        let logits = from_gguf.forward(&tokens);
        assert_eq!(
            greedy(&original, VOCAB),
            greedy(&logits, VOCAB),
            "greedy tokens changed across the GGUF round trip"
        );

        // Converting the GGUF back again must stay stable.
        let second = dir.join("second.frs");
        write_converted_checkpoint(&from_gguf, &second, 1, MAX_SEQ).expect("re-convert");
        let loaded = load_checkpoint_as_cpu_model(&second).expect("load");
        assert_eq!(
            greedy(&original, VOCAB),
            greedy(&loaded.forward(&tokens), VOCAB)
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Loop groups survive the GGUF round trip: the export records them as
    /// `ferrisres.loop_groups` u64 triples and the loader rebuilds them, so a
    /// grouped checkpoint exported to GGUF keeps its per-layer scope.
    #[test]
    fn convert_gguf_round_trip_preserves_loop_groups() {
        let dir = test_dir("gguf-loop-groups");
        let checkpoint = dir.join("model.frs");
        let gguf_prefix = dir.join("model");
        let model = tiny_model(1);

        write_converted_checkpoint_with_loop_range(&model, &checkpoint, 3, MAX_SEQ, Some((1, 2)))
            .expect("convert with loop range");
        export_checkpoint_gguf(&checkpoint, &gguf_prefix, GgufQuant::F32, None)
            .expect("export gguf");
        let gguf_path = gguf_prefix.with_extension("gguf");
        let from_gguf =
            crate::training::export_gguf::load_gguf_model(&gguf_path).expect("load gguf");

        assert_eq!(from_gguf.loop_groups.len(), 1);
        assert_eq!(from_gguf.loop_groups[0].start, 1);
        assert_eq!(from_gguf.loop_groups[0].end, 2);
        assert_eq!(from_gguf.loop_groups[0].visits, 3);
        assert_eq!(from_gguf.layer_visit_budgets(), vec![1, 3]);

        // And the GGUF can be converted back to a native checkpoint without
        // losing the scope.
        let second = dir.join("second.frs");
        write_converted_checkpoint(&from_gguf, &second, 1, MAX_SEQ).expect("re-convert");
        let loaded = load_checkpoint_as_cpu_model(&second).expect("load");
        assert_eq!(loaded.loop_groups.len(), 1);
        assert_eq!(loaded.layer_visit_budgets(), vec![1, 3]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
