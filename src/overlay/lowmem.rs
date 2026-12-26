//! Memory-mapped BF16/F16 safetensors serving.
//!
//! The original safetensors loader materialises every tensor as f32, so a
//! 2.26B-parameter bfloat16 checkpoint needs ~9 GB of anonymous memory. That
//! does not fit on a 15 GB host that is also running other work.
//!
//! This path keeps the same `[out, in]` layout and reads each matrix straight
//! from the file mapping through [`QuantTensor`] (BF16/F16 are unquantised
//! 2-byte types, not lossy). Only the small norm vectors are copied to f32.
//! Overlay deltas are applied to an owned copy of the touched tensors only;
//! the untouched majority stays mapped.
//!
//! It supports the same dense-LLaMA stack as the quantised GGUF decode path.

use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use memmap2::Mmap;

use crate::model::gguf::GgmlType;
use crate::model::model_mapper::{
    AttnWeights, FfnWeights, LayerWeights, MappedModel, ModelConfig, QuantLayerWeights,
    QuantWeights,
};
use crate::model::quant_gemv::QuantTensor;
use crate::model::safetensors::MmapedSafetensors;

use super::apply::apply_deltas_to_bytes;
use super::manifest::VerifiedOverlay;

/// Whether the dense-LLaMA quantised decode path can run this architecture.
pub fn supported(config: &ModelConfig) -> bool {
    !config.sandwich_post_attn_norm
        && !config.qk_norm
        && !config.v_norm
        && config.hidden_size_per_layer_input.is_none()
        && config.num_kv_shared_layers == 0
        && config.moe_layers.is_empty()
        && config.num_experts <= 1
}

fn ggml_for(dtype: &str) -> Result<GgmlType> {
    match dtype {
        "BF16" => Ok(GgmlType::Bf16),
        "F16" => Ok(GgmlType::F16),
        "F32" => Ok(GgmlType::F32),
        other => bail!("mmap serving supports BF16, F16 and F32 tensors only, found {other:?}"),
    }
}

fn element_bytes(dtype: &str) -> Result<usize> {
    match dtype {
        "BF16" | "F16" => Ok(2),
        "F32" => Ok(4),
        other => bail!("unsupported tensor dtype {other:?}"),
    }
}

fn matrix(
    map: &Arc<Mmap>,
    reader: &MmapedSafetensors,
    name: &str,
    verified: Option<&VerifiedOverlay>,
) -> Result<QuantTensor> {
    let (dtype, shape, offset) = reader
        .tensor_layout(name)
        .with_context(|| format!("tensor {name:?} is missing from the safetensors base"))?;
    if shape.len() != 2 {
        bail!("tensor {name:?} is not a matrix: shape {shape:?}");
    }
    let (rows, cols) = (shape[0], shape[1]);
    let ggml = ggml_for(&dtype)?;
    let bytes = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(element_bytes(&dtype).unwrap_or(1)))
        .context("tensor dimensions overflow")?;
    if offset + bytes > map.len() {
        bail!("tensor {name:?} extends beyond the mapped file");
    }
    if let Some(deltas) = verified.and_then(|v| v.deltas.get(name)) {
        let mut owned = map[offset..offset + bytes].to_vec();
        apply_deltas_to_bytes(name, &dtype, &mut owned, deltas)?;
        QuantTensor::from_owned(owned, ggml, rows, cols).map_err(|e| anyhow::anyhow!("{e}"))
    } else {
        QuantTensor::from_mmap(map.clone(), offset, ggml, rows, cols)
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
}

fn vector(reader: &MmapedSafetensors, name: &str) -> Result<Vec<f32>> {
    reader
        .get_tensor_f32(name)
        .map_err(|e| anyhow::anyhow!("{e}"))
        .with_context(|| format!("tensor {name:?}"))
}

fn optional_vector(reader: &MmapedSafetensors, name: &str) -> Option<Vec<f32>> {
    reader.get_tensor_f32(name).ok()
}

/// Load a safetensors model as a matrix-per-tensor mapped view.
///
/// `verified` supplies the overlay deltas to bake into owned copies of the
/// affected tensors. Untouched tensors are never copied.
pub fn load(
    config: ModelConfig,
    base_path: &Path,
    verified: Option<&VerifiedOverlay>,
) -> Result<MappedModel> {
    if !supported(&config) {
        bail!(
            "mmap safetensors serving supports the dense-LLaMA stack only; this config uses \
             sandwich norms, Q/K/V norms, PLE, shared KV or MoE"
        );
    }
    let file = std::fs::File::open(base_path)
        .with_context(|| format!("open base {}", base_path.display()))?;
    // SAFETY: the base file is immutable for the lifetime of the mapping, and
    // every QuantTensor keeps its own Arc to it.
    let map = Arc::new(unsafe {
        Mmap::map(&file).with_context(|| format!("mmap base {}", base_path.display()))?
    });
    let reader = MmapedSafetensors::open(base_path)
        .map_err(|e| anyhow::anyhow!("read safetensors header: {e}"))?;

    let hidden = config.hidden_dim;
    let q_dim = config.num_heads * config.head_dim;
    let kv_dim = config.num_kv_heads * config.head_dim;

    let embed_tokens = matrix(&map, &reader, "model.embed_tokens.weight", verified)?;
    let lm_head = matrix(&map, &reader, "lm_head.weight", verified)
        .or_else(|_| Ok::<_, anyhow::Error>(embed_tokens.clone()))?;
    let final_norm = vector(&reader, "model.norm.weight")?;

    let mut layers = Vec::with_capacity(config.num_layers);
    let mut quant_layers = Vec::with_capacity(config.num_layers);
    for layer in 0..config.num_layers {
        let prefix = format!("model.layers.{layer}");
        let attn = AttnWeights {
            q_proj: Vec::new(),
            k_proj: Vec::new(),
            v_proj: Vec::new(),
            o_proj: Vec::new(),
            input_norm: vector(&reader, &format!("{prefix}.input_layernorm.weight"))?,
            post_attn_norm: vector(
                &reader,
                &format!("{prefix}.post_attention_layernorm.weight"),
            )?,
            q_bias: optional_vector(&reader, &format!("{prefix}.self_attn.q_proj.bias")),
            k_bias: optional_vector(&reader, &format!("{prefix}.self_attn.k_proj.bias")),
            v_bias: optional_vector(&reader, &format!("{prefix}.self_attn.v_proj.bias")),
            q_norm: vec![1.0f32; config.head_dim],
            k_norm: vec![1.0f32; config.head_dim],
            head_dim: config.head_dim,
            q_dim,
            kv_dim,
        };
        quant_layers.push(QuantLayerWeights {
            q_proj: matrix(
                &map,
                &reader,
                &format!("{prefix}.self_attn.q_proj.weight"),
                verified,
            )?,
            k_proj: matrix(
                &map,
                &reader,
                &format!("{prefix}.self_attn.k_proj.weight"),
                verified,
            )?,
            v_proj: matrix(
                &map,
                &reader,
                &format!("{prefix}.self_attn.v_proj.weight"),
                verified,
            )?,
            o_proj: matrix(
                &map,
                &reader,
                &format!("{prefix}.self_attn.o_proj.weight"),
                verified,
            )?,
            gate_proj: matrix(
                &map,
                &reader,
                &format!("{prefix}.mlp.gate_proj.weight"),
                verified,
            )?,
            up_proj: matrix(
                &map,
                &reader,
                &format!("{prefix}.mlp.up_proj.weight"),
                verified,
            )?,
            down_proj: matrix(
                &map,
                &reader,
                &format!("{prefix}.mlp.down_proj.weight"),
                verified,
            )?,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            attn_gate: None,
            moe: None,
        });
        layers.push(LayerWeights {
            attn,
            ffn: FfnWeights::Dense {
                gate_proj: Vec::new(),
                up_proj: Vec::new(),
                down_proj: Vec::new(),
            },
            pre_ffn_norm: vec![1.0f32; hidden],
            post_ffn_norm: vec![1.0f32; hidden],
            layer_scalar: 1.0,
            per_layer_input_gate: None,
            per_layer_projection: None,
            post_per_layer_input_norm: None,
            rope_theta: config.layer_rope_theta(layer),
            partial_rotary_factor: config.layer_partial_rotary_factor(layer),
            intermediate_dim: config.intermediate_dim,
        });
    }

    Ok(MappedModel {
        config,
        // The f32 copies stay empty; the LLaMA decode path reads the mapped
        // views. `/v1/embeddings` will therefore return 501 on this backend.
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
