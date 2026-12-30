//! Export an `FRTRAIN1` training checkpoint to GGUF, and load it back into the
//! native CPU Block AttnRes model.
//!
//! The file is GGUF v3. Metadata uses the standard `general.*` keys plus a
//! `ferrisres.*` namespace that records every `F32Config`/`F32BlockConfig`
//! field needed to rebuild the model. Tensors use the standard GGUF names from
//! [`crate::model::gguf::GgufFile::standard_name_map`] where one exists:
//!
//! | native (`block_config`/`load_model`) | GGUF |
//! |---|---|
//! | `embed_tokens` | `token_embd.weight` |
//! | `lm_head` (untied only) | `output.weight` |
//! | `final_norm` | `output_norm.weight` |
//! | `layers.N.q_proj` | `blk.N.attn_q.weight` |
//! | `layers.N.k_proj` | `blk.N.attn_k.weight` |
//! | `layers.N.v_proj` | `blk.N.attn_v.weight` |
//! | `layers.N.out_proj` | `blk.N.attn_output.weight` |
//! | `layers.N.attn_norm` | `blk.N.attn_norm.weight` |
//! | `layers.N.q_norm` / `k_norm` | `blk.N.attn_q_norm.weight` / `blk.N.attn_k_norm.weight` |
//! | `layers.N.post_attn_norm` | `blk.N.post_attention_norm.weight` |
//! | `layers.N.pre_ffn_norm` | `blk.N.pre_ffw_norm.weight` |
//! | `layers.N.post_ffn_norm` | `blk.N.post_ffw_norm.weight` |
//! | `layers.N.ffn_gate` / `ffn_up` / `ffn_down` | `blk.N.ffn_gate.weight` / `ffn_up.weight` / `ffn_down.weight` |
//! | `block_config.attn_res_norm` | `ferrisres.attn_res_norm` |
//! | `block_config.attn_res_proj` | `ferrisres.attn_res_proj` (synthetic identity) |
//! | `mtp.norm` / `mtp.proj` (optional) | `ferrisres.mtp.norm` / `ferrisres.mtp.proj` |
//!
//! GGUF dimensions are the reverse of the row-major shape: a row-major
//! `[rows, cols]` tensor is written with `dimensions = [cols, rows]`. The
//! `output.weight` head is stored in the standard GGUF `[vocab, hidden]`
//! row-major layout (dimensions `[hidden, vocab]`); the native loader transposes
//! it back to `[hidden, vocab]`. A tied checkpoint omits `output.weight`
//! entirely and sets `ferrisres.tie_embeddings = true`, so the loader derives
//! the head from `token_embd.weight` exactly like `checkpoint::load_model`.
//! `layer_scalar` is stored as the `ferrisres.layer_scalars` float32 array in
//! metadata, not as a tensor, matching the config-carried scalar convention.
//!
//! # Supported precision and quantisation
//!
//! `--quant` accepts:
//!
//! - `f32` (the default): every tensor is `F32`, lossless.
//! - `f16`: 2D matrices are `F16`; 1D norms stay `F32`.
//! - `q8_0`: 2D matrices are `Q8_0` (blocks of 32: one `f16` scale plus 32
//!   signed `i8` values, the same layout `gguf::dequantize_q8_0` reads); 1D
//!   norms stay `F32`.
//!
//! Quantisation is real, not a header label. The documented round-trip
//! tolerance is:
//!
//! - `q8_0`: per element in a block, `|dequant - original| <=
//!   0.01 * max(1, max_abs_in_block)`;
//! - `f16`: per element, `|dequant - original| <= 0.001 * max(1, |original|)`;
//! - `f32`: exact.
//!
//! Not implemented and refused by name:
//!
//! - `--quant q4_k_m` (or any other quantisation than `f32`/`f16`/`q8_0`);
//! - ternary checkpoints (`--precision ternary`) and ternary GGUF tensor types;
//! - looped checkpoints (`visits > 1`);
//! - MoE checkpoints (`experts > 1`).
//!
//! Tied embeddings are supported (no `output.weight` tensor is written).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::error::{FerrisResError, Result};
use crate::model::checkpoint::{BlockMoeResConfig, LayerConfig};
use crate::model::cpu_block_attn_res::{
    BlockConfig, CpuBlockAttnResLayer, CpuBlockAttnResModel, KvSharing,
};
use crate::model::cpu_linear::{CpuLinear, CpuRmsNorm};
use crate::model::cpu_moe::{CpuMoELayer, TernaryExpert};
use crate::model::gguf::{load_gguf, GgmlType, GgufFile, GgufValue};
use crate::model::safetensors::TensorToWrite;
use crate::model::ternary::ABSMEAN_NORM;
use crate::training::export::{build_export_tensors, read_checkpoint, TrainedCheckpoint};
use crate::training::ternary::{Precision, ScaleRule, TernaryConfig, TernaryTensor};

/// GGUF architecture name written to `general.architecture`.
pub const GGUF_ARCHITECTURE: &str = "ferrisres";
pub const GGUF_ALIGNMENT: u32 = 32;
/// `q8_0` documented tolerance factor: per-element error is at most
/// `factor * max(1, block_abs_max)`.
pub const Q8_0_TOLERANCE_FACTOR: f32 = 0.01;
/// `f16` documented tolerance factor: per-element error is at most
/// `factor * max(1, |value|)`.
pub const F16_TOLERANCE_FACTOR: f32 = 0.001;

const Q8_0_BLOCK: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 2 + Q8_0_BLOCK;

/// Output tensor storage for GGUF.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum GgufQuant {
    F32,
    F16,
    Q8_0,
    /// FerrisRes ternary: packed 2-bit codes + per-group f32 scales.
    Ternary,
}

impl GgufQuant {
    pub fn parse(text: &str) -> Result<Self> {
        match text.to_ascii_lowercase().as_str() {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "q8_0" => Ok(Self::Q8_0),
            "ternary" => Ok(Self::Ternary),
            other => Err(export_error(
                "quant_not_supported",
                format!(
                    "quant `{}` is not implemented; supported GGUF quantisations are f32, f16, q8_0 and ternary (q4_k_m is not implemented)",
                    other
                ),
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Ternary => "ternary",
        }
    }

    pub fn tolerance_factor(self) -> f32 {
        match self {
            Self::F32 => 0.0,
            Self::F16 => F16_TOLERANCE_FACTOR,
            Self::Q8_0 => Q8_0_TOLERANCE_FACTOR,
            // Ternary error is bounded by 0.5 * scale per element (half the
            // quantisation step); we report the Q8_0 factor as a conservative
            // proxy since the exact bound depends on the group scale.
            Self::Ternary => Q8_0_TOLERANCE_FACTOR,
        }
    }
}

/// Tokenizer metadata recorded in GGUF when a tokenizer artefact is supplied.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TokenizerMetadata {
    pub name: Option<String>,
    pub version: Option<String>,
    pub sha256: String,
    pub vocab_size: usize,
}

/// What one GGUF export wrote.
#[derive(Debug, Clone, Serialize)]
pub struct GgufExportReport {
    pub checkpoint: PathBuf,
    pub gguf_path: PathBuf,
    pub step: u64,
    pub format: String,
    pub quant: String,
    pub architecture: String,
    /// Tensors written, including the synthetic `ferrisres.attn_res_proj`.
    pub tensor_count: usize,
    /// Scalar values written, including the synthetic identity.
    pub parameter_count: usize,
    pub checkpoint_tensor_count: usize,
    pub checkpoint_parameter_count: usize,
    pub f32_tensors: usize,
    pub f16_tensors: usize,
    pub q8_0_tensors: usize,
    pub ternary_tensors: usize,
    pub bytes_written: u64,
    /// Documented relative tolerance factor for the chosen quantisation.
    pub tolerance: f32,
    /// Human-readable tolerance rule.
    pub tolerance_rule: String,
    pub tokenizer_name: Option<String>,
    pub tokenizer_version: Option<String>,
    pub tokenizer_sha256: Option<String>,
}

/// Read optional tokenizer metadata from a `tokenizer.json` file or artefact
/// directory. The SHA-256 is always over the exact file bytes.
pub fn read_tokenizer_metadata(path: &Path) -> Result<TokenizerMetadata> {
    let file = if path.is_dir() {
        path.join("tokenizer.json")
    } else {
        path.to_path_buf()
    };
    let bytes = fs::read(&file)
        .map_err(|e| export_error("tokenizer_read", format!("{}: {}", file.display(), e)))?;
    let sha256 = crate::tokenizer::sha256_hex(&bytes);
    let parsed = tokenizers::Tokenizer::from_bytes(&bytes)
        .map_err(|e| export_error("tokenizer_parse", format!("{}: {}", file.display(), e)))?;
    let vocab_size = parsed.get_vocab_size(true);

    // `frs-tokenizer-32k/0.1.0/tokenizer.json`: directory names carry the
    // artefact id and version. Other paths degrade to name-only.
    let dir = file.parent().unwrap_or_else(|| Path::new(""));
    let dir_name = dir.file_name().and_then(|s| s.to_str()).map(str::to_string);
    let looks_like_version = dir_name.as_deref().is_some_and(|name| {
        name.chars().next().is_some_and(|c| c.is_ascii_digit()) && name.contains('.')
    });
    let (name, version) = if looks_like_version {
        (
            dir.parent()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .map(str::to_string)
                .or(dir_name.clone()),
            dir_name,
        )
    } else {
        (dir_name, None)
    };

    Ok(TokenizerMetadata {
        name,
        version,
        sha256,
        vocab_size,
    })
}

/// Export an `FRTRAIN1` checkpoint to `<output_prefix>.gguf`.
pub fn export_checkpoint_gguf(
    checkpoint_path: &Path,
    output_prefix: &Path,
    quant: GgufQuant,
    tokenizer: Option<&TokenizerMetadata>,
) -> Result<GgufExportReport> {
    let checkpoint = read_checkpoint(checkpoint_path)?;
    validate_gguf_checkpoint(&checkpoint)?;

    let cfg = &checkpoint.config;
    if let Some(tok) = tokenizer {
        if tok.vocab_size != cfg.vocab {
            return Err(export_error(
                "tokenizer_vocab_mismatch",
                format!(
                    "tokenizer vocab_size={} but checkpoint vocab={}",
                    tok.vocab_size, cfg.vocab
                ),
            ));
        }
    }

    let (config, mapped) = build_export_tensors(&checkpoint)?;
    let gguf_tensors = map_tensors_to_gguf(&mapped)?;

    let mut metadata: Vec<(String, MetaValue)> = Vec::new();
    push_common_metadata(&mut metadata, &checkpoint, quant, &config);
    if let Some(tok) = tokenizer {
        metadata.push((
            "tokenizer.ggml.model".into(),
            MetaValue::String("gpt2".into()),
        ));
        metadata.push((
            "tokenizer.ferrisres.sha256".into(),
            MetaValue::String(tok.sha256.clone()),
        ));
        metadata.push((
            "tokenizer.ferrisres.vocab_size".into(),
            MetaValue::U64(tok.vocab_size as u64),
        ));
        if let Some(name) = &tok.name {
            metadata.push((
                "tokenizer.ferrisres.name".into(),
                MetaValue::String(name.clone()),
            ));
        }
        if let Some(version) = &tok.version {
            metadata.push((
                "tokenizer.ferrisres.version".into(),
                MetaValue::String(version.clone()),
            ));
        }
    }

    let gguf_path = with_suffix(output_prefix, ".gguf");
    if let Some(parent) = gguf_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let stored = write_gguf(&gguf_path, &metadata, &gguf_tensors, quant, None)?;

    let bytes_written = fs::metadata(&gguf_path)?.len();
    let parameter_count: usize = gguf_tensors.iter().map(|t| t.data.len()).sum();
    let checkpoint_parameter_count = checkpoint.tensors.iter().map(|(_, t)| t.len()).sum();
    let tolerance_rule = match quant {
        GgufQuant::F32 => "exact".to_string(),
        GgufQuant::F16 => {
            format!("|dequant - original| <= {F16_TOLERANCE_FACTOR} * max(1, |original|)")
        }
        GgufQuant::Q8_0 => {
            format!("|dequant - original| <= {Q8_0_TOLERANCE_FACTOR} * max(1, max_abs_in_block)")
        }
        GgufQuant::Ternary => {
            "|dequant - original| <= 0.5 * scale per element (ternary quantisation step)"
                .to_string()
        }
    };
    let report = GgufExportReport {
        checkpoint: checkpoint_path.to_path_buf(),
        gguf_path,
        step: checkpoint.step,
        format: "gguf".into(),
        quant: quant.as_str().into(),
        architecture: GGUF_ARCHITECTURE.into(),
        tensor_count: gguf_tensors.len(),
        parameter_count,
        checkpoint_tensor_count: checkpoint.tensors.len(),
        checkpoint_parameter_count,
        f32_tensors: stored.f32,
        f16_tensors: stored.f16,
        q8_0_tensors: stored.q8_0,
        ternary_tensors: stored.ternary,
        bytes_written,
        tolerance: quant.tolerance_factor(),
        tolerance_rule,
        tokenizer_name: tokenizer.and_then(|t| t.name.clone()),
        tokenizer_version: tokenizer.and_then(|t| t.version.clone()),
        tokenizer_sha256: tokenizer.map(|t| t.sha256.clone()),
    };

    tracing::info!(
        event = "checkpoint_exported_gguf",
        checkpoint = %report.checkpoint.display(),
        gguf = %report.gguf_path.display(),
        quant = %report.quant,
        tensors = report.tensor_count,
        parameters = report.parameter_count,
        bytes = report.bytes_written,
        tolerance = report.tolerance,
        "training checkpoint exported to GGUF"
    );

    Ok(report)
}

/// Export a ternary-trained checkpoint to a GGUF file with packed 2-bit codes
/// and per-group f32 scales.
///
/// This is a separate entry point from [`export_checkpoint_gguf`] so the
/// existing f32/f16/q8_0 paths remain untouched. The ternary format stores
/// each linear layer as a single tensor with type [`GgmlType::Ternary`]
/// (f32 scale per 128-element group + 32 packed bytes). The embedding and LM
/// head are stored as f16 (not quantised), matching the training-time policy.
///
/// # Errors
///
/// Returns an error if the checkpoint cannot be read, the output cannot be
/// written, or the checkpoint's attention spec cannot be honoured.
pub fn export_checkpoint_ternary(
    checkpoint_path: &Path,
    output_prefix: &Path,
    tokenizer: Option<&TokenizerMetadata>,
) -> Result<GgufExportReport> {
    export_checkpoint_ternary_with_awq(checkpoint_path, output_prefix, tokenizer, None, 0.0)
}

/// Export a ternary GGUF with activation-aware (AWQ-lite) group scales (M3.2).
///
/// `saliency` is the per-tensor mean-absolute input activation map keyed by
/// checkpoint tensor name (`layer0.q`, ...) as produced by
/// [`crate::training::f32_trainer::calibrate_activation_saliency`] or
/// [`calibration_saliency_from_checkpoint`]. `awq_alpha == 0.0` (or `None`)
/// reproduces [`export_checkpoint_ternary`] exactly.
pub fn export_checkpoint_ternary_with_awq(
    checkpoint_path: &Path,
    output_prefix: &Path,
    tokenizer: Option<&TokenizerMetadata>,
    saliency: Option<&HashMap<String, Vec<f32>>>,
    awq_alpha: f32,
) -> Result<GgufExportReport> {
    if !awq_alpha.is_finite() || !(0.0..=1.0).contains(&awq_alpha) {
        return Err(export_error(
            "awq_alpha_range",
            format!("--awq-alpha must be in [0, 1], got {awq_alpha}"),
        ));
    }
    let checkpoint = read_checkpoint(checkpoint_path)?;

    let cfg = &checkpoint.config;
    if let Some(tok) = tokenizer {
        if tok.vocab_size != cfg.vocab {
            return Err(export_error(
                "tokenizer_vocab_mismatch",
                format!(
                    "tokenizer vocab_size={} but checkpoint vocab={}",
                    tok.vocab_size, cfg.vocab
                ),
            ));
        }
    }

    let (config, mapped) = build_export_tensors(&checkpoint)?;
    let gguf_tensors = map_tensors_to_gguf(&mapped)?;
    let awq_map = match saliency {
        Some(saliency) if awq_alpha > 0.0 => Some(awq_saliency_by_gguf(&checkpoint, saliency)?),
        _ => None,
    };

    let mut metadata: Vec<(String, MetaValue)> = Vec::new();
    push_common_metadata(&mut metadata, &checkpoint, GgufQuant::Ternary, &config);
    if let Some(tok) = tokenizer {
        metadata.push((
            "tokenizer.ggml.model".into(),
            MetaValue::String("gpt2".into()),
        ));
        metadata.push((
            "tokenizer.ferrisres.sha256".into(),
            MetaValue::String(tok.sha256.clone()),
        ));
        metadata.push((
            "tokenizer.ferrisres.vocab_size".into(),
            MetaValue::U64(tok.vocab_size as u64),
        ));
        if let Some(name) = &tok.name {
            metadata.push((
                "tokenizer.ferrisres.name".into(),
                MetaValue::String(name.clone()),
            ));
        }
        if let Some(version) = &tok.version {
            metadata.push((
                "tokenizer.ferrisres.version".into(),
                MetaValue::String(version.clone()),
            ));
        }
    }

    let gguf_path = with_suffix(output_prefix, ".gguf");
    if let Some(parent) = gguf_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let stored = write_gguf(
        &gguf_path,
        &metadata,
        &gguf_tensors,
        GgufQuant::Ternary,
        awq_map.as_ref().map(|map| (map, awq_alpha)),
    )?;

    let bytes_written = fs::metadata(&gguf_path)?.len();
    let parameter_count: usize = gguf_tensors.iter().map(|t| t.data.len()).sum();
    let checkpoint_parameter_count = checkpoint.tensors.iter().map(|(_, t)| t.len()).sum();
    let tolerance_rule =
        "|dequant - original| <= 0.5 * scale per element (ternary quantisation step)".to_string();
    let report = GgufExportReport {
        checkpoint: checkpoint_path.to_path_buf(),
        gguf_path,
        step: checkpoint.step,
        format: "gguf".into(),
        quant: "ternary".into(),
        architecture: GGUF_ARCHITECTURE.into(),
        tensor_count: gguf_tensors.len(),
        parameter_count,
        checkpoint_tensor_count: checkpoint.tensors.len(),
        checkpoint_parameter_count,
        f32_tensors: stored.f32,
        f16_tensors: stored.f16,
        q8_0_tensors: stored.q8_0,
        ternary_tensors: stored.ternary,
        bytes_written,
        tolerance: 0.0, // Ternary error is bounded by quantisation step, not a tolerance factor.
        tolerance_rule,
        tokenizer_name: tokenizer.and_then(|t| t.name.clone()),
        tokenizer_version: tokenizer.and_then(|t| t.version.clone()),
        tokenizer_sha256: tokenizer.map(|t| t.sha256.clone()),
    };

    tracing::info!(
        event = "checkpoint_exported_ternary",
        checkpoint = %report.checkpoint.display(),
        gguf = %report.gguf_path.display(),
        tensors = report.tensor_count,
        parameters = report.parameter_count,
        bytes = report.bytes_written,
        "ternary checkpoint exported to GGUF"
    );

    Ok(report)
}

/// Map checkpoint-named per-input-channel saliency vectors to GGUF tensor
/// names, expanded to one weight per stored element in tensor layout order.
fn awq_saliency_by_gguf(
    checkpoint: &TrainedCheckpoint,
    saliency: &HashMap<String, Vec<f32>>,
) -> Result<HashMap<String, Vec<f32>>> {
    let cfg = &checkpoint.config;
    let mut out = HashMap::new();
    let mut push = |gguf: String,
                    src: String,
                    in_dim: usize,
                    out_dim: usize,
                    transposed: bool|
     -> Result<()> {
        let Some(raw) = saliency.get(&src) else {
            return Ok(());
        };
        if raw.len() != in_dim {
            return Err(export_error(
                "awq_saliency_shape",
                format!(
                    "saliency for `{src}` has {} entries, expected in_dim={in_dim}",
                    raw.len()
                ),
            ));
        }
        let total = in_dim * out_dim;
        let expanded: Vec<f32> = if transposed {
            // Exported layout is [out_dim, in_dim].
            (0..total).map(|idx| raw[idx % in_dim]).collect()
        } else {
            // Kept layout is [in_dim, out_dim].
            (0..total).map(|idx| raw[idx / out_dim]).collect()
        };
        out.insert(gguf, expanded);
        Ok(())
    };
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    for layer in 0..cfg.num_layers {
        let pfx = format!("blk.{layer}");
        let src = |suffix: &str| format!("layer{layer}.{suffix}");
        push(
            format!("{pfx}.attn_q.weight"),
            src("q"),
            cfg.hidden,
            q_dim,
            true,
        )?;
        push(
            format!("{pfx}.attn_k.weight"),
            src("k"),
            cfg.hidden,
            kv_dim,
            true,
        )?;
        push(
            format!("{pfx}.attn_v.weight"),
            src("v"),
            cfg.hidden,
            kv_dim,
            true,
        )?;
        push(
            format!("{pfx}.attn_output.weight"),
            src("o"),
            q_dim,
            cfg.hidden,
            true,
        )?;
        if cfg.experts > 1 {
            push(
                format!("{pfx}.moe.router.weight"),
                src("router"),
                cfg.hidden,
                cfg.experts,
                false,
            )?;
            for e in 0..cfg.experts {
                let esrc = |suffix: &str| {
                    if e == 0 {
                        format!("layer{layer}.{suffix}")
                    } else {
                        format!("layer{layer}.expert{e}.{suffix}")
                    }
                };
                let base = format!("{pfx}.moe.expert.{e}");
                push(
                    format!("{base}.gate.weight"),
                    esrc("gate"),
                    cfg.hidden,
                    cfg.intermediate,
                    true,
                )?;
                push(
                    format!("{base}.up.weight"),
                    esrc("up"),
                    cfg.hidden,
                    cfg.intermediate,
                    true,
                )?;
                push(
                    format!("{base}.down.weight"),
                    esrc("down"),
                    cfg.intermediate,
                    cfg.hidden,
                    true,
                )?;
            }
        } else {
            push(
                format!("{pfx}.ffn_gate.weight"),
                src("gate"),
                cfg.hidden,
                cfg.intermediate,
                true,
            )?;
            push(
                format!("{pfx}.ffn_up.weight"),
                src("up"),
                cfg.hidden,
                cfg.intermediate,
                true,
            )?;
            push(
                format!("{pfx}.ffn_down.weight"),
                src("down"),
                cfg.intermediate,
                cfg.hidden,
                true,
            )?;
        }
    }
    Ok(out)
}

/// Compute activation saliency for a checkpoint from a packed `u16` token shard.
///
/// Non-overlapping windows of `seq_len` tokens are run through the checkpoint's
/// CPU forward; `seq_len` defaults to `min(max_seq, 256)`. At most `windows`
/// whole windows are scored.
pub fn calibration_saliency_from_checkpoint(
    checkpoint_path: &Path,
    data_path: &Path,
    windows: usize,
    seq_len: Option<usize>,
) -> Result<HashMap<String, Vec<f32>>> {
    let (model, _adam, _step, _precision, _seed, world_size) =
        crate::training::train_loop::load_checkpoint(checkpoint_path)?;
    if world_size != 1 {
        return Err(export_error(
            "awq_calibration_sharded",
            format!(
                "checkpoint {} was written by a world_size={world_size} run; calibration needs one complete model",
                checkpoint_path.display()
            ),
        ));
    }
    let tokens = crate::training::validation::read_packed_tokens(data_path, model.config.vocab)?;
    let seq_len = seq_len.unwrap_or_else(|| model.config.max_seq.min(256));
    let seq_len = seq_len.min(model.config.max_seq);
    if seq_len == 0 || tokens.len() < seq_len {
        return Err(export_error(
            "awq_calibration_data_short",
            format!(
                "token shard {} has {} tokens, need at least one window of seq_len={seq_len}",
                data_path.display(),
                tokens.len()
            ),
        ));
    }
    let windows = windows.max(1);
    let mut inputs = Vec::new();
    for w in 0..windows {
        let start = w * seq_len;
        if start + seq_len > tokens.len() {
            break;
        }
        inputs.push(tokens[start..start + seq_len].to_vec());
    }
    Ok(crate::training::f32_trainer::calibrate_activation_saliency(
        &model, &inputs,
    ))
}

fn validate_gguf_checkpoint(checkpoint: &TrainedCheckpoint) -> Result<()> {
    if checkpoint.precision == Precision::Ternary {
        return Err(export_error(
            "ternary_not_supported",
            format!(
                "checkpoint {} was trained with --precision ternary; GGUF ternary tensor types \
                 (TQ1/TQ2) are not implemented and the f32 master is not silently substituted",
                checkpoint.step
            ),
        ));
    }
    let cfg = &checkpoint.config;
    // Looped checkpoints (visits > 1) are supported: the GGUF records
    // `ferrisres.visits`, and the loader's CpuBlockAttnResModel runs the visit
    // loop at decode time, so no special export-side layout is needed.
    if checkpoint.halting.is_some() || checkpoint.halting_head.is_some() {
        return Err(export_error(
            "halting_not_supported",
            "checkpoint carries adaptive-halting configuration/head; GGUF metadata has no \
             halting fields, so exporting would silently disable halting"
                .into(),
        ));
    }
    // MoE checkpoints (experts > 1) are supported: build_export_tensors emits
    // the router and per-expert tensors, and map_tensors_to_gguf names them
    // `blk.N.moe.router.weight` / `blk.N.moe.expert.{e}.{gate,up,down}.weight`.
    Ok(())
}

fn push_common_metadata(
    metadata: &mut Vec<(String, MetaValue)>,
    checkpoint: &TrainedCheckpoint,
    quant: GgufQuant,
    config: &BlockMoeResConfig,
) {
    let cfg = &checkpoint.config;
    let file_type: u32 = match quant {
        GgufQuant::F32 => 0,
        GgufQuant::F16 => 1,
        GgufQuant::Q8_0 => 7,
        GgufQuant::Ternary => 31,
    };
    metadata.push((
        "general.architecture".into(),
        MetaValue::String(GGUF_ARCHITECTURE.into()),
    ));
    metadata.push(("general.name".into(), MetaValue::String("FerrisRes".into())));
    metadata.push(("general.alignment".into(), MetaValue::U32(GGUF_ALIGNMENT)));
    metadata.push(("general.file_type".into(), MetaValue::U32(file_type)));
    if quant == GgufQuant::Q8_0 {
        metadata.push(("general.quantization_version".into(), MetaValue::U32(2)));
    }
    let a = |key: &str, value: u64, out: &mut Vec<(String, MetaValue)>| {
        out.push((format!("ferrisres.{key}"), MetaValue::U64(value)));
    };
    a("context_length", cfg.max_seq as u64, metadata);
    a("embedding_length", cfg.hidden as u64, metadata);
    a("block_count", cfg.num_layers as u64, metadata);
    a("feed_forward_length", cfg.intermediate as u64, metadata);
    a("vocab_size", cfg.vocab as u64, metadata);
    a("attention.head_count", cfg.num_heads as u64, metadata);
    a("attention.head_count_kv", cfg.num_kv_heads as u64, metadata);
    metadata.push((
        "ferrisres.attention.key_length".into(),
        MetaValue::U32(cfg.head_dim as u32),
    ));
    metadata.push((
        "ferrisres.attention.value_length".into(),
        MetaValue::U32(cfg.head_dim as u32),
    ));
    metadata.push((
        "ferrisres.attention.layer_norm_rms_epsilon".into(),
        MetaValue::F32(cfg.eps),
    ));
    a("rope.dimension_count", cfg.head_dim as u64, metadata);
    metadata.push((
        "ferrisres.rope.freq_base".into(),
        MetaValue::F32(cfg.rope_theta),
    ));
    metadata.push((
        "ferrisres.partial_rotary_factor".into(),
        MetaValue::F32(
            config
                .layer_configs
                .first()
                .map_or(1.0, |lc| lc.partial_rotary_factor),
        ),
    ));
    metadata.push((
        "ferrisres.use_gelu".into(),
        MetaValue::Bool(config.layer_configs.first().is_some_and(|lc| lc.use_gelu)),
    ));
    a("visits", cfg.visits as u64, metadata);
    if !checkpoint.loop_groups.is_empty() {
        // Loop groups ride as flat (start, end, visits) triples so the
        // existing u64-array metadata carries them.
        let mut triples = Vec::with_capacity(checkpoint.loop_groups.len() * 3);
        for group in &checkpoint.loop_groups {
            triples.push(group.start as u64);
            triples.push(group.end as u64);
            triples.push(group.visits as u64);
        }
        metadata.push(("ferrisres.loop_groups".into(), MetaValue::ArrU64(triples)));
    }
    a("experts", cfg.experts as u64, metadata);
    // Top-1 MoE: the trainer selects a single expert per token, scaled by its
    // raw softmax probability. Recorded so the loader does not have to guess.
    a("moe_top_k", 1, metadata);
    metadata.push((
        "ferrisres.tie_embeddings".into(),
        MetaValue::Bool(cfg.tie_embeddings),
    ));
    a(
        "num_blocks",
        checkpoint.block_config.num_blocks as u64,
        metadata,
    );
    a(
        "layers_per_block",
        checkpoint.block_config.layers_per_block as u64,
        metadata,
    );
    if !checkpoint.block_config.boundary_layers.is_empty() {
        metadata.push((
            "ferrisres.boundary_layers".into(),
            MetaValue::ArrU64(
                checkpoint
                    .block_config
                    .boundary_layers
                    .iter()
                    .map(|&v| v as u64)
                    .collect(),
            ),
        ));
    }
    metadata.push((
        "ferrisres.layer_scalars".into(),
        MetaValue::ArrF32(
            config
                .layer_configs
                .iter()
                .map(|lc| lc.layer_scalar)
                .collect(),
        ),
    ));
    metadata.push((
        "ferrisres.training_precision".into(),
        MetaValue::String(checkpoint.precision.as_str().into()),
    ));
    if quant == GgufQuant::Ternary {
        metadata.push(("ferrisres.ternary".into(), MetaValue::Bool(true)));
        metadata.push(("ferrisres.ternary_group_size".into(), MetaValue::U64(128)));
    }
    metadata.push((
        "ferrisres.mtp_present".into(),
        MetaValue::Bool(checkpoint.mtp_loss_weight.is_some()),
    ));
    if let Some(weight) = checkpoint.mtp_loss_weight {
        metadata.push(("ferrisres.mtp_loss_weight".into(), MetaValue::F32(weight)));
    }
    metadata.push((
        "ferrisres.checkpoint_step".into(),
        MetaValue::U64(checkpoint.step),
    ));
    metadata.push((
        "general.description".into(),
        MetaValue::String(format!(
            "FerrisRes Block AttnRes export from FRTRAIN1 step {} ({})",
            checkpoint.step,
            quant.as_str()
        )),
    ));
    let _ = config.final_logit_softcapping;
}

struct GgufTensorOut {
    name: String,
    /// Row-major shape (`[rows, cols]` for matrices, `[len]` for vectors).
    shape: Vec<usize>,
    data: Vec<f32>,
}

fn map_tensors_to_gguf(mapped: &[TensorToWrite]) -> Result<Vec<GgufTensorOut>> {
    let mut out = Vec::with_capacity(mapped.len());
    for tensor in mapped {
        let (name, mut shape, data) = match tensor.name.as_str() {
            "embed_tokens" => (
                "token_embd.weight".to_string(),
                tensor.shape.clone(),
                tensor.data_f32.clone(),
            ),
            "lm_head" => {
                if tensor.shape.len() != 2 {
                    return Err(export_error(
                        "tensor_shape_mismatch",
                        format!("lm_head must be 2D, got {:?}", tensor.shape),
                    ));
                }
                let hidden = tensor.shape[0];
                let vocab = tensor.shape[1];
                let mut transposed = vec![0.0f32; hidden * vocab];
                for h in 0..hidden {
                    for v in 0..vocab {
                        transposed[v * hidden + h] = tensor.data_f32[h * vocab + v];
                    }
                }
                ("output.weight".to_string(), vec![vocab, hidden], transposed)
            }
            "final_norm" => (
                "output_norm.weight".to_string(),
                tensor.shape.clone(),
                tensor.data_f32.clone(),
            ),
            "block_config.attn_res_norm" => (
                "ferrisres.attn_res_norm".to_string(),
                tensor.shape.clone(),
                tensor.data_f32.clone(),
            ),
            "block_config.attn_res_proj" => (
                "ferrisres.attn_res_proj".to_string(),
                tensor.shape.clone(),
                tensor.data_f32.clone(),
            ),
            "mtp.norm" => (
                "ferrisres.mtp.norm".to_string(),
                tensor.shape.clone(),
                tensor.data_f32.clone(),
            ),
            "mtp.proj" => (
                "ferrisres.mtp.proj".to_string(),
                tensor.shape.clone(),
                tensor.data_f32.clone(),
            ),
            other => {
                let (pfx, suffix) = split_layer_name(other).ok_or_else(|| {
                    export_error(
                        "tensor_unmapped",
                        format!("no GGUF name mapping for `{}`", other),
                    )
                })?;
                // MoE tensors keep their checkpoint suffix (`moe.router`,
                // `moe.expert.{e}.{gate,up,down}`) and gain a `.weight`
                // suffix, matching the dense convention.
                let gguf_name = if suffix == "moe.router" || suffix.starts_with("moe.expert.") {
                    format!("blk.{}.{}.weight", pfx, suffix)
                } else {
                    let gguf_suffix = match suffix {
                        "attn_norm" => "attn_norm.weight",
                        "q_proj" => "attn_q.weight",
                        "k_proj" => "attn_k.weight",
                        "v_proj" => "attn_v.weight",
                        "out_proj" => "attn_output.weight",
                        "q_norm" => "attn_q_norm.weight",
                        "k_norm" => "attn_k_norm.weight",
                        "post_attn_norm" => "post_attention_norm.weight",
                        "pre_ffn_norm" => "pre_ffw_norm.weight",
                        "post_ffn_norm" => "post_ffw_norm.weight",
                        "ffn_gate" => "ffn_gate.weight",
                        "ffn_up" => "ffn_up.weight",
                        "ffn_down" => "ffn_down.weight",
                        other => {
                            return Err(export_error(
                                "tensor_unmapped",
                                format!("no GGUF name mapping for `{}`", other),
                            ))
                        }
                    };
                    format!("blk.{}.{}", pfx, gguf_suffix)
                };
                (gguf_name, tensor.shape.clone(), tensor.data_f32.clone())
            }
        };
        if shape.is_empty() {
            shape = vec![data.len()];
        }
        out.push(GgufTensorOut { name, shape, data });
    }
    // Stable order: conventional base tensors first, then layers in order.
    out.sort_by_key(|t| tensor_sort_key(&t.name));
    Ok(out)
}

fn split_layer_name(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("layers.")?;
    let (idx, suffix) = rest.split_once('.')?;
    Some((idx.parse().ok()?, suffix))
}

fn tensor_sort_key(name: &str) -> (u8, usize, String) {
    if name == "token_embd.weight" {
        (0, 0, name.into())
    } else if name == "output.weight" {
        (1, 0, name.into())
    } else if name == "output_norm.weight" {
        (2, 0, name.into())
    } else if let Some(rest) = name.strip_prefix("blk.") {
        let idx = rest
            .split_once('.')
            .and_then(|(i, _)| i.parse::<usize>().ok())
            .unwrap_or(usize::MAX);
        (3, idx, name.into())
    } else {
        (4, 0, name.into())
    }
}

enum MetaValue {
    U32(u32),
    U64(u64),
    F32(f32),
    Bool(bool),
    String(String),
    ArrU64(Vec<u64>),
    ArrF32(Vec<f32>),
}

fn write_string<W: Write>(w: &mut W, s: &str) -> Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

fn write_meta_value<W: Write>(w: &mut W, value: &MetaValue) -> Result<()> {
    match value {
        MetaValue::U32(v) => {
            w.write_all(&4u32.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetaValue::U64(v) => {
            w.write_all(&10u32.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetaValue::F32(v) => {
            w.write_all(&6u32.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetaValue::Bool(v) => {
            w.write_all(&7u32.to_le_bytes())?;
            w.write_all(&[u8::from(*v)])?;
        }
        MetaValue::String(v) => {
            w.write_all(&8u32.to_le_bytes())?;
            write_string(w, v)?;
        }
        MetaValue::ArrU64(items) => {
            w.write_all(&9u32.to_le_bytes())?;
            w.write_all(&10u32.to_le_bytes())?; // element type UINT64
            w.write_all(&(items.len() as u64).to_le_bytes())?;
            for v in items {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        MetaValue::ArrF32(items) => {
            w.write_all(&9u32.to_le_bytes())?;
            w.write_all(&6u32.to_le_bytes())?; // element type FLOAT32
            w.write_all(&(items.len() as u64).to_le_bytes())?;
            for v in items {
                w.write_all(&v.to_le_bytes())?;
            }
        }
    }
    Ok(())
}

fn align_up(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

fn encoded_len(kind: GgmlType, elements: usize) -> usize {
    match kind {
        GgmlType::F32 => elements * 4,
        GgmlType::F16 => elements * 2,
        GgmlType::Q8_0 => elements.div_ceil(Q8_0_BLOCK) * Q8_0_BLOCK_BYTES,
        GgmlType::Ternary => elements.div_ceil(128) * 36,
        _ => unreachable!("unsupported output ggml type"),
    }
}

struct StoredCounts {
    f32: usize,
    f16: usize,
    q8_0: usize,
    ternary: usize,
}

fn choose_kind(quant: GgufQuant, shape: &[usize]) -> GgmlType {
    let is_matrix = shape.len() >= 2;
    match (quant, is_matrix) {
        (GgufQuant::F32, _) => GgmlType::F32,
        (GgufQuant::F16, true) => GgmlType::F16,
        (GgufQuant::Q8_0, true) => GgmlType::Q8_0,
        (GgufQuant::Ternary, true) => GgmlType::Ternary,
        (_, false) => GgmlType::F32,
    }
}

fn write_gguf(
    path: &Path,
    metadata: &[(String, MetaValue)],
    tensors: &[GgufTensorOut],
    quant: GgufQuant,
    awq: Option<(&HashMap<String, Vec<f32>>, f32)>,
) -> Result<StoredCounts> {
    let alignment = GGUF_ALIGNMENT as u64;
    let kinds: Vec<GgmlType> = tensors
        .iter()
        .map(|t| choose_kind(quant, &t.shape))
        .collect();
    let mut counts = StoredCounts {
        f32: 0,
        f16: 0,
        q8_0: 0,
        ternary: 0,
    };
    for kind in &kinds {
        match kind {
            GgmlType::F32 => counts.f32 += 1,
            GgmlType::F16 => counts.f16 += 1,
            GgmlType::Q8_0 => counts.q8_0 += 1,
            GgmlType::Ternary => counts.ternary += 1,
            _ => {}
        }
    }

    // Serialize the header into memory so every tensor offset can be computed
    // before the file is opened. Tensor data is streamed below.
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (key, value) in metadata {
        write_string(&mut header, key)?;
        write_meta_value(&mut header, value)?;
    }

    let mut offsets = Vec::with_capacity(tensors.len());
    let mut data_size = 0u64;
    for (tensor, kind) in tensors.iter().zip(&kinds) {
        let elements: usize = tensor.shape.iter().product();
        let bytes = encoded_len(*kind, elements) as u64;
        offsets.push(data_size);
        data_size += align_up(bytes, alignment);
    }
    for (i, tensor) in tensors.iter().enumerate() {
        let kind = kinds[i];
        write_string(&mut header, &tensor.name)?;
        header.extend_from_slice(&(tensor.shape.len() as u32).to_le_bytes());
        // GGUF ne[0] is the innermost/contiguous dimension: reverse row-major.
        for &dim in tensor.shape.iter().rev() {
            header.extend_from_slice(&(dim as u64).to_le_bytes());
        }
        header.extend_from_slice(&(kind as u32).to_le_bytes());
        header.extend_from_slice(&offsets[i].to_le_bytes());
    }
    let data_offset = align_up(header.len() as u64, alignment);
    let mut file = BufWriter::new(File::create(path)?);
    file.write_all(&header)?;
    let pad = data_offset as usize - header.len();
    if pad > 0 {
        file.write_all(&vec![0u8; pad])?;
    }
    for (tensor, kind) in tensors.iter().zip(&kinds) {
        match kind {
            GgmlType::F32 => {
                for v in &tensor.data {
                    file.write_all(&v.to_le_bytes())?;
                }
            }
            GgmlType::F16 => {
                for &v in &tensor.data {
                    let h = half::f16::from_f32(v).to_bits();
                    file.write_all(&h.to_le_bytes())?;
                }
            }
            GgmlType::Q8_0 => write_q8_0(&mut file, &tensor.data)?,
            GgmlType::Ternary => {
                let saliency = awq.and_then(|(map, alpha)| {
                    if alpha > 0.0 {
                        map.get(&tensor.name).map(|v| v.as_slice())
                    } else {
                        None
                    }
                });
                let alpha = awq.map(|(_, alpha)| alpha).unwrap_or(0.0);
                write_ternary(&mut file, &tensor.data, saliency, alpha)?;
            }
            _ => unreachable!(),
        }
        let elements = tensor.data.len();
        let bytes = encoded_len(*kind, elements);
        let padded = align_up(bytes as u64, alignment) as usize;
        if padded > bytes {
            file.write_all(&vec![0u8; padded - bytes])?;
        }
    }
    file.flush()?;
    file.get_ref().sync_all()?;
    Ok(counts)
}

fn write_q8_0<W: Write>(w: &mut W, data: &[f32]) -> Result<()> {
    for block in data.chunks(Q8_0_BLOCK) {
        let mut amax = 0.0f32;
        for &v in block {
            amax = amax.max(v.abs());
        }
        let raw_scale = amax / 127.0;
        let scale_f16 = half::f16::from_f32(raw_scale);
        let scale = scale_f16.to_f32();
        w.write_all(&scale_f16.to_bits().to_le_bytes())?;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let mut quants = [0u8; Q8_0_BLOCK];
        for (i, slot) in quants.iter_mut().enumerate() {
            if let Some(&v) = block.get(i) {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                *slot = q as u8;
            }
        }
        w.write_all(&quants)?;
    }
    Ok(())
}

/// Write ternary-quantised data: f32 scale per 128-element group + 32 packed
/// bytes (128 two-bit codes, 4 per byte). Codes: 0b00 = -1, 0b01 = 0, 0b10 = +1.
///
/// When `saliency` is supplied with `alpha > 0`, per-group scales are rescaled
/// by activation saliency exactly as
/// [`TernaryTensor::quantise_with_saliency`] defines (M3.2 AWQ-lite).
fn write_ternary<W: Write>(
    w: &mut W,
    data: &[f32],
    saliency: Option<&[f32]>,
    alpha: f32,
) -> Result<()> {
    const BLOCK: usize = 128;
    if let Some(saliency) = saliency.filter(|_| alpha > 0.0) {
        if saliency.len() != data.len() {
            return Err(export_error(
                "awq_saliency_length",
                format!(
                    "saliency has {} entries for {} weights",
                    saliency.len(),
                    data.len()
                ),
            ));
        }
        let config = TernaryConfig {
            group_size: BLOCK,
            scale_rule: ScaleRule::AbsMean,
        };
        let quantised = TernaryTensor::quantise_with_saliency(data, saliency, config, alpha);
        for (group_idx, group) in data.chunks(BLOCK).enumerate() {
            // quantise_with_saliency returns raw mean(|w|)*factor; the GGUF
            // format stores mean(|w|)/sqrt(2/pi)*factor.
            let sum_abs: f32 = group.iter().map(|v| v.abs()).sum();
            let scale = if sum_abs > 0.0 {
                quantised.scales[group_idx] / ABSMEAN_NORM
            } else {
                1.0
            };
            let scale = if scale.is_finite() && scale > 0.0 {
                scale
            } else {
                1.0
            };
            w.write_all(&scale.to_le_bytes())?;
            let mut codes = [0u8; BLOCK / 4];
            for (i, _) in group.iter().enumerate() {
                let q = quantised.values[group_idx * BLOCK + i];
                let code = match q {
                    -1 => 0u8,
                    0 => 1u8,
                    1 => 2u8,
                    _ => 1u8,
                };
                let byte_idx = i / 4;
                let shift = (i % 4) * 2;
                codes[byte_idx] |= code << shift;
            }
            w.write_all(&codes)?;
        }
        return Ok(());
    }
    for group in data.chunks(BLOCK) {
        // AbsMean scale rule, matching `crate::model::ternary::quantize_ternary`
        // (α = mean(|W|) / sqrt(2/π)) so a model loaded from this artefact
        // reproduces the training-time ternary weights exactly.
        let sum_abs: f32 = group.iter().map(|v| v.abs()).sum();
        let scale = if sum_abs > 0.0 {
            (sum_abs / group.len() as f32) / ABSMEAN_NORM
        } else {
            1.0
        };
        w.write_all(&scale.to_le_bytes())?;

        // Pack 4 codes per byte.
        let mut codes = [0u8; BLOCK / 4];
        for (i, &value) in group.iter().enumerate() {
            let q = (value / scale).round().clamp(-1.0, 1.0) as i8;
            let code = match q {
                -1 => 0u8,
                0 => 1u8,
                1 => 2u8,
                _ => 1u8,
            };
            let byte_idx = i / 4;
            let shift = (i % 4) * 2;
            codes[byte_idx] |= code << shift;
        }
        w.write_all(&codes)?;
    }
    Ok(())
}

fn with_suffix(prefix: &Path, suffix: &str) -> PathBuf {
    let mut path = prefix.as_os_str().to_os_string();
    path.push(suffix);
    PathBuf::from(path)
}

fn export_error(code: &str, detail: String) -> FerrisResError {
    FerrisResError::Unsupported(format!("export: {}: {}", code, detail))
}

fn loader_error(code: &str, detail: String) -> FerrisResError {
    FerrisResError::Unsupported(format!("gguf_native: {}: {}", code, detail))
}

/// Whether `path` is a GGUF with the FerrisRes native architecture metadata.
pub fn is_native_gguf(path: &Path) -> bool {
    load_gguf(path)
        .map(|f| f.architecture() == GGUF_ARCHITECTURE)
        .unwrap_or(false)
}

// ---------------------------------------------------------------------------
// Native loader
// ---------------------------------------------------------------------------

/// Parse `ferrisres.loop_groups` (flat start/end/visits triples) into groups.
/// Absent metadata means whole-stack `visits`, i.e. no groups.
fn meta_loop_groups(
    gguf: &GgufFile,
    num_layers: usize,
    visits: usize,
) -> Result<Vec<crate::model::cpu_block_attn_res::LoopGroup>> {
    let items = match meta_arr_u64(gguf, "ferrisres.loop_groups")? {
        Some(items) => items,
        None => return Ok(Vec::new()),
    };
    if items.len() % 3 != 0 {
        return Err(export_error(
            "loop_groups_metadata",
            format!(
                "ferrisres.loop_groups has {} values; expected triples of (start, end, visits)",
                items.len()
            ),
        ));
    }
    let groups = items
        .chunks(3)
        .map(|trip| crate::model::cpu_block_attn_res::LoopGroup {
            start: trip[0] as usize,
            end: trip[1] as usize,
            visits: trip[2] as usize,
            step_embedding: false,
            exit: false,
        })
        .collect::<Vec<_>>();
    crate::model::cpu_block_attn_res::validate_loop_groups(&groups, num_layers, visits)?;
    Ok(groups)
}

fn meta_u64(gguf: &GgufFile, key: &str) -> Result<u64> {
    match gguf.metadata.get(key) {
        Some(GgufValue::UInt64(v)) => Ok(*v),
        Some(GgufValue::UInt32(v)) => Ok(*v as u64),
        Some(_) => Err(loader_error(
            "metadata_type",
            format!("`{}` must be an integer", key),
        )),
        None => Err(loader_error(
            "metadata_missing",
            format!("required metadata `{}` is missing", key),
        )),
    }
}

fn meta_f32(gguf: &GgufFile, key: &str) -> Result<f32> {
    match gguf.metadata.get(key) {
        Some(GgufValue::Float32(v)) => Ok(*v),
        Some(GgufValue::Float64(v)) => Ok(*v as f32),
        Some(_) => Err(loader_error(
            "metadata_type",
            format!("`{}` must be a float", key),
        )),
        None => Err(loader_error(
            "metadata_missing",
            format!("required metadata `{}` is missing", key),
        )),
    }
}

fn meta_bool(gguf: &GgufFile, key: &str) -> Result<bool> {
    match gguf.metadata.get(key) {
        Some(GgufValue::Bool(v)) => Ok(*v),
        Some(_) => Err(loader_error(
            "metadata_type",
            format!("`{}` must be a bool", key),
        )),
        None => Err(loader_error(
            "metadata_missing",
            format!("required metadata `{}` is missing", key),
        )),
    }
}

fn meta_arr_u64(gguf: &GgufFile, key: &str) -> Result<Option<Vec<u64>>> {
    match gguf.metadata.get(key) {
        None => Ok(None),
        Some(GgufValue::Array(items)) => items
            .iter()
            .map(|v| match v {
                GgufValue::UInt64(n) => Ok(*n),
                GgufValue::UInt32(n) => Ok(*n as u64),
                _ => Err(loader_error(
                    "metadata_type",
                    format!("`{}` must be an array of integers", key),
                )),
            })
            .collect::<Result<Vec<_>>>()
            .map(Some),
        Some(_) => Err(loader_error(
            "metadata_type",
            format!("`{}` must be an array of integers", key),
        )),
    }
}

fn meta_arr_f32(gguf: &GgufFile, key: &str) -> Result<Option<Vec<f32>>> {
    match gguf.metadata.get(key) {
        None => Ok(None),
        Some(GgufValue::Array(items)) => items
            .iter()
            .map(|v| match v {
                GgufValue::Float32(n) => Ok(*n),
                GgufValue::Float64(n) => Ok(*n as f32),
                _ => Err(loader_error(
                    "metadata_type",
                    format!("`{}` must be an array of floats", key),
                )),
            })
            .collect::<Result<Vec<_>>>()
            .map(Some),
        Some(_) => Err(loader_error(
            "metadata_type",
            format!("`{}` must be an array of floats", key),
        )),
    }
}

fn load_named_tensor(gguf: &GgufFile, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let info = gguf.tensor_infos.get(name).ok_or_else(|| {
        loader_error(
            "tensor_missing",
            format!("required tensor `{}` is missing", name),
        )
    })?;
    let expected_dims: Vec<u64> = expected_shape.iter().rev().map(|&d| d as u64).collect();
    if info.dimensions != expected_dims {
        return Err(loader_error(
            "tensor_shape",
            format!(
                "tensor `{}` has GGUF dimensions {:?}, expected {:?} (row-major {:?})",
                name, info.dimensions, expected_dims, expected_shape
            ),
        ));
    }
    let loaded = gguf.load_tensor(name)?;
    let expected_len: usize = expected_shape.iter().product();
    if loaded.data.len() != expected_len {
        return Err(loader_error(
            "tensor_length",
            format!(
                "tensor `{}` loaded {} elements, expected {}",
                name,
                loaded.data.len(),
                expected_len
            ),
        ));
    }
    Ok(loaded.data)
}

fn transpose(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

/// Load a FerrisRes-native GGUF back into the CPU Block AttnRes model.
///
/// This is the inverse of [`export_checkpoint_gguf`] for the supported dense,
/// single-visit shape (tied or untied). It uses the shared GGUF reader
/// ([`crate::model::gguf::load_gguf`]) and dequantizes `F32`/`F16`/`Q8_0`
/// tensors on load.
pub fn load_gguf_model(path: &Path) -> Result<CpuBlockAttnResModel> {
    let gguf = load_gguf(path)?;
    let arch = gguf.architecture();
    if arch != GGUF_ARCHITECTURE {
        return Err(loader_error(
            "architecture_unsupported",
            format!(
                "`{}` has general.architecture={:?}, expected {:?}",
                path.display(),
                arch,
                GGUF_ARCHITECTURE
            ),
        ));
    }
    let hidden = meta_u64(&gguf, "ferrisres.embedding_length")? as usize;
    let vocab = meta_u64(&gguf, "ferrisres.vocab_size")? as usize;
    let num_layers = meta_u64(&gguf, "ferrisres.block_count")? as usize;
    let num_heads = meta_u64(&gguf, "ferrisres.attention.head_count")? as usize;
    let num_kv_heads = meta_u64(&gguf, "ferrisres.attention.head_count_kv")? as usize;
    let head_dim = meta_u64(&gguf, "ferrisres.attention.key_length")? as usize;
    let intermediate = meta_u64(&gguf, "ferrisres.feed_forward_length")? as usize;
    let max_seq = meta_u64(&gguf, "ferrisres.context_length")? as usize;
    let rope_theta = meta_f32(&gguf, "ferrisres.rope.freq_base")?;
    let eps = meta_f32(&gguf, "ferrisres.attention.layer_norm_rms_epsilon")?;
    let visits = meta_u64(&gguf, "ferrisres.visits")? as usize;
    let experts = meta_u64(&gguf, "ferrisres.experts")? as usize;
    let tie_embeddings = meta_bool(&gguf, "ferrisres.tie_embeddings")?;
    let num_blocks = meta_u64(&gguf, "ferrisres.num_blocks")? as usize;
    let layers_per_block = meta_u64(&gguf, "ferrisres.layers_per_block")? as usize;
    let boundary_layers = meta_arr_u64(&gguf, "ferrisres.boundary_layers")?
        .unwrap_or_default()
        .into_iter()
        .map(|v| v as usize)
        .collect::<Vec<_>>();
    let layer_scalars = meta_arr_f32(&gguf, "ferrisres.layer_scalars")?.ok_or_else(|| {
        loader_error(
            "metadata_missing",
            "required metadata `ferrisres.layer_scalars` is missing".into(),
        )
    })?;
    let partial_rotary_factor = meta_f32(&gguf, "ferrisres.partial_rotary_factor").unwrap_or(1.0);
    let use_gelu = meta_bool(&gguf, "ferrisres.use_gelu").unwrap_or(false);
    // Looped depth (visits > 1) and MoE (experts > 1) are both supported now:
    // the visit loops live in CpuBlockAttnResModel (visits is a clamp ceiling),
    // and expert tensors are read per layer below when experts > 1.
    let moe_top_k = meta_u64(&gguf, "ferrisres.moe_top_k").unwrap_or(1).max(1) as usize;
    if layer_scalars.len() != num_layers {
        return Err(loader_error(
            "layer_scalar_count",
            format!(
                "ferrisres.layer_scalars has {} values, expected num_layers={}",
                layer_scalars.len(),
                num_layers
            ),
        ));
    }
    if eps != 1e-6 {
        return Err(loader_error(
            "eps_not_representable",
            format!("eps={} differs from the CPU loader's hardcoded 1e-6", eps),
        ));
    }

    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;

    let embed_tokens = load_named_tensor(&gguf, "token_embd.weight", &[vocab, hidden])?;
    let lm_head = if tie_embeddings {
        Vec::new()
    } else {
        let raw = load_named_tensor(&gguf, "output.weight", &[vocab, hidden])?;
        // Stored as standard GGUF [vocab, hidden]; the native head is
        // row-major [hidden, vocab].
        transpose(&raw, vocab, hidden)
    };
    let final_norm = load_named_tensor(&gguf, "output_norm.weight", &[hidden])?;
    let attn_res_norm = load_named_tensor(&gguf, "ferrisres.attn_res_norm", &[hidden])?;
    let attn_res_proj = load_named_tensor(&gguf, "ferrisres.attn_res_proj", &[hidden, hidden])?;

    let mut layers = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let pfx = format!("blk.{}", i);
        let q_proj = CpuLinear::from_weight(
            load_named_tensor(&gguf, &format!("{}.attn_q.weight", pfx), &[q_dim, hidden])?,
            hidden,
            q_dim,
        );
        let k_proj = CpuLinear::from_weight(
            load_named_tensor(&gguf, &format!("{}.attn_k.weight", pfx), &[kv_dim, hidden])?,
            hidden,
            kv_dim,
        );
        let v_proj = CpuLinear::from_weight(
            load_named_tensor(&gguf, &format!("{}.attn_v.weight", pfx), &[kv_dim, hidden])?,
            hidden,
            kv_dim,
        );
        let out_proj = CpuLinear::from_weight(
            load_named_tensor(
                &gguf,
                &format!("{}.attn_output.weight", pfx),
                &[hidden, q_dim],
            )?,
            q_dim,
            hidden,
        );
        let attn_norm = CpuRmsNorm::from_weight(
            load_named_tensor(&gguf, &format!("{}.attn_norm.weight", pfx), &[hidden])?,
            1e-6,
        );
        let post_attn_norm = CpuRmsNorm::from_weight(
            load_named_tensor(
                &gguf,
                &format!("{}.post_attention_norm.weight", pfx),
                &[hidden],
            )?,
            1e-6,
        );
        let pre_ffn_norm = CpuRmsNorm::from_weight(
            load_named_tensor(&gguf, &format!("{}.pre_ffw_norm.weight", pfx), &[hidden])?,
            1e-6,
        );
        let post_ffn_norm = CpuRmsNorm::from_weight(
            load_named_tensor(&gguf, &format!("{}.post_ffw_norm.weight", pfx), &[hidden])?,
            1e-6,
        );
        let q_norm = CpuRmsNorm::from_weight(
            load_named_tensor(&gguf, &format!("{}.attn_q_norm.weight", pfx), &[head_dim])?,
            1e-6,
        );
        let k_norm = CpuRmsNorm::from_weight(
            load_named_tensor(&gguf, &format!("{}.attn_k_norm.weight", pfx), &[head_dim])?,
            1e-6,
        );
        let v_norm = CpuRmsNorm::from_weight(vec![1.0f32; kv_dim], 1e-6);
        let (ffn_gate, ffn_up, ffn_down, moe) = if experts > 1 {
            // MoE layer: FP32 router [hidden, experts] + ternary experts.
            let gate_weights = load_named_tensor(
                &gguf,
                &format!("{}.moe.router.weight", pfx),
                &[hidden, experts],
            )?;
            let mut expert_gate = Vec::with_capacity(experts);
            let mut expert_up = Vec::with_capacity(experts);
            let mut expert_down = Vec::with_capacity(experts);
            for e in 0..experts {
                expert_gate.push(TernaryExpert::from_fp32(
                    &load_named_tensor(
                        &gguf,
                        &format!("{}.moe.expert.{}.gate.weight", pfx, e),
                        &[intermediate, hidden],
                    )?,
                    intermediate,
                    hidden,
                ));
                expert_up.push(TernaryExpert::from_fp32(
                    &load_named_tensor(
                        &gguf,
                        &format!("{}.moe.expert.{}.up.weight", pfx, e),
                        &[intermediate, hidden],
                    )?,
                    intermediate,
                    hidden,
                ));
                expert_down.push(TernaryExpert::from_fp32(
                    &load_named_tensor(
                        &gguf,
                        &format!("{}.moe.expert.{}.down.weight", pfx, e),
                        &[hidden, intermediate],
                    )?,
                    hidden,
                    intermediate,
                ));
            }
            let moe_layer = CpuMoELayer {
                gate_weights,
                expert_gate,
                expert_up,
                expert_down,
                hidden_dim: hidden,
                intermediate_dim: intermediate,
                num_experts: experts,
                top_k: moe_top_k,
                // Trainer checkpoints scale the top-1 expert by its raw softmax
                // probability, so renormalisation is off for exported models.
                renormalize_topk: false,
                use_gelu,
                packed_experts: None,
                skip_bias: None,
                eda_router: None,
            };
            (None, None, None, Some(moe_layer))
        } else {
            let ffn_gate = CpuLinear::from_weight(
                load_named_tensor(
                    &gguf,
                    &format!("{}.ffn_gate.weight", pfx),
                    &[intermediate, hidden],
                )?,
                hidden,
                intermediate,
            );
            let ffn_up = CpuLinear::from_weight(
                load_named_tensor(
                    &gguf,
                    &format!("{}.ffn_up.weight", pfx),
                    &[intermediate, hidden],
                )?,
                hidden,
                intermediate,
            );
            let ffn_down = CpuLinear::from_weight(
                load_named_tensor(
                    &gguf,
                    &format!("{}.ffn_down.weight", pfx),
                    &[hidden, intermediate],
                )?,
                intermediate,
                hidden,
            );
            (Some(ffn_gate), Some(ffn_up), Some(ffn_down), None)
        };
        layers.push(CpuBlockAttnResLayer {
            layer_number: i,
            hidden_dim: hidden,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_dim: intermediate,
            attn_norm,
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            q_norm,
            k_norm,
            v_norm,
            post_attn_norm,
            pre_ffn_norm,
            ffn_gate,
            ffn_up,
            ffn_down,
            moe,
            post_ffn_norm,
            layer_scalar: layer_scalars[i],
            ple_input_gate: None,
            ple_projection: None,
            ple_post_norm: None,
            rope_theta: rope_theta as f64,
            partial_rotary_factor,
            use_gelu,
            kv_shared: false,
        });
    }

    let mtp_present = match gguf.metadata.get("ferrisres.mtp_present") {
        Some(GgufValue::Bool(v)) => *v,
        Some(_) => {
            return Err(loader_error(
                "metadata_type",
                "`ferrisres.mtp_present` must be a bool".into(),
            ))
        }
        None => false,
    };
    let mtp_loss_weight = match gguf.metadata.get("ferrisres.mtp_loss_weight") {
        Some(GgufValue::Float32(v)) => *v,
        Some(GgufValue::Float64(v)) => *v as f32,
        Some(_) => {
            return Err(loader_error(
                "metadata_type",
                "`ferrisres.mtp_loss_weight` must be a float".into(),
            ))
        }
        None => 0.0,
    };
    let mtp = if mtp_present {
        Some(crate::model::cpu_block_attn_res::MtpHead {
            norm_w: load_named_tensor(&gguf, "ferrisres.mtp.norm", &[2 * hidden])?,
            proj: load_named_tensor(&gguf, "ferrisres.mtp.proj", &[2 * hidden, hidden])?,
            loss_weight: mtp_loss_weight,
        })
    } else {
        None
    };

    let model = CpuBlockAttnResModel {
        halting: None,
        halting_head: None,
        embed_tokens,
        lm_head,
        final_norm,
        hidden_dim: hidden,
        vocab_size: vocab,
        num_layers,
        visits,
        loop_groups: meta_loop_groups(&gguf, num_layers, visits)?,
        attention: crate::model::linear_attention::AttentionPattern::Full,
        kv_sharing: KvSharing::PerVisit,
        local_window: 0,
        final_logit_softcapping: None,
        hidden_size_per_layer_input: 0,
        num_kv_shared_layers: 0,
        block_config: BlockConfig {
            num_blocks,
            layers_per_block,
            boundary_layers,
            attn_res_proj,
            attn_res_norm,
        },
        layers,
        ple_model_projection: None,
        ple_projection_norm: None,
        embed_tokens_per_layer: None,
        lora_manager: None,
        mtp,
    };
    let _ = max_seq;
    Ok(model)
}

/// Convert a native GGUF back into the `BlockMoeResConfig` fields it records.
/// Useful for validation/reporting without building the model.
pub fn gguf_config_from_metadata(gguf: &GgufFile) -> Result<BlockMoeResConfig> {
    if gguf.architecture() != GGUF_ARCHITECTURE {
        return Err(loader_error(
            "architecture_unsupported",
            format!(
                "general.architecture={:?}, expected {:?}",
                gguf.architecture(),
                GGUF_ARCHITECTURE
            ),
        ));
    }
    let hidden_dim = meta_u64(gguf, "ferrisres.embedding_length")? as usize;
    let vocab_size = meta_u64(gguf, "ferrisres.vocab_size")? as usize;
    let num_layers = meta_u64(gguf, "ferrisres.block_count")? as usize;
    let num_heads = meta_u64(gguf, "ferrisres.attention.head_count")? as usize;
    let num_kv_heads = meta_u64(gguf, "ferrisres.attention.head_count_kv")? as usize;
    let head_dim = meta_u64(gguf, "ferrisres.attention.key_length")? as usize;
    let intermediate = meta_u64(gguf, "ferrisres.feed_forward_length")? as usize;
    let rope_theta = meta_f32(gguf, "ferrisres.rope.freq_base")?;
    let partial_rotary_factor = meta_f32(gguf, "ferrisres.partial_rotary_factor").unwrap_or(1.0);
    let use_gelu = meta_bool(gguf, "ferrisres.use_gelu").unwrap_or(false);
    let visits = meta_u64(gguf, "ferrisres.visits")? as usize;
    let tie_embeddings = meta_bool(gguf, "ferrisres.tie_embeddings")?;
    let num_blocks = meta_u64(gguf, "ferrisres.num_blocks")? as usize;
    let layers_per_block = meta_u64(gguf, "ferrisres.layers_per_block")? as usize;
    let boundary_layers = meta_arr_u64(gguf, "ferrisres.boundary_layers")?
        .unwrap_or_default()
        .into_iter()
        .map(|v| v as usize)
        .collect::<Vec<_>>();
    let layer_scalars = meta_arr_f32(gguf, "ferrisres.layer_scalars")?.unwrap_or_default();
    if layer_scalars.len() != num_layers {
        return Err(loader_error(
            "layer_scalar_count",
            format!(
                "ferrisres.layer_scalars has {} values, expected num_layers={}",
                layer_scalars.len(),
                num_layers
            ),
        ));
    }
    let layer_configs = (0..num_layers)
        .map(|i| LayerConfig {
            use_gelu,
            kv_shared: false,
            is_full_attention: head_dim != hidden_dim / num_heads.max(1),
            rope_theta: rope_theta as f64,
            partial_rotary_factor,
            layer_scalar: layer_scalars[i],
            has_ple: false,
            has_moe: false,
            num_experts: 0,
            top_k: 0,
            moe_renormalize_topk: false,
            inter_dim: intermediate,
        })
        .collect();
    Ok(BlockMoeResConfig {
        hidden_dim,
        vocab_size,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        final_logit_softcapping: None,
        hidden_size_per_layer_input: 0,
        num_kv_shared_layers: 0,
        num_blocks,
        layers_per_block,
        boundary_layers,
        visits,
        loop_groups: meta_loop_groups(gguf, num_layers, visits)?,
        kv_sharing: KvSharing::PerVisit,
        local_window: 0,
        rirope: None,
        tie_embeddings,
        mtp_present: matches!(
            gguf.metadata.get("ferrisres.mtp_present"),
            Some(GgufValue::Bool(true))
        ),
        mtp_loss_weight: match gguf.metadata.get("ferrisres.mtp_loss_weight") {
            Some(GgufValue::Float32(v)) => Some(*v),
            Some(GgufValue::Float64(v)) => Some(*v as f32),
            _ => None,
        },
        use_packed_moe_experts: false,
        moe_skip_expert: false,
        moe_skip_bias: 0.0,
        use_eda_router: false,
        eda_router_hidden: 0,
        eda_router_state_dim: 0,
        router_states_scale: 1.0,
        tokenizer: None,
        tokenizer_version: None,
        tokenizer_sha256: None,
        special_tokens: Default::default(),
        // GGUF metadata has no halting fields; a converted model loads with
        // halting disabled.
        halting: None,
        halting_head: None,
        layer_configs,
    })
}
