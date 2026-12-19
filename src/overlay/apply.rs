//! Writing an overlaid safetensors file and building an overlaid model in RAM.
//!
//! The file path preserves every tensor's dtype and every byte that the
//! overlay does not touch: only the affected element ranges are decoded,
//! added to, and re-encoded. This is deliberately not the existing f32
//! writer, which would silently upcast a bfloat16 base and change the
//! artefact.
//!
//! The serve path does not write a copy. It applies the same deltas while the
//! mmap-backed getter hands each tensor to [`MappedModel`], so the base is
//! loaded once and the overlay is never merged into the base file.

use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::model::model_mapper::{MappedModel, ModelConfig};
use crate::model::safetensors::MmapedSafetensors;

use super::manifest::{file_sha256, OverlayEval, OverlayManifest, VerifiedOverlay, OVERLAY_FORMAT};

/// The identity of a file this command wrote.
#[derive(Debug, Clone)]
pub struct WrittenFile {
    pub sha256: String,
    pub bytes: u64,
}

/// Apply a verified overlay to a new safetensors file.
///
/// The header is copied byte-for-byte, so tensor offsets in the output stay
/// valid. Affected tensors are rewritten in their base dtype; every other
/// tensor is streamed through untouched.
pub fn apply_to_file(
    base_path: &Path,
    out_path: &Path,
    verified: &VerifiedOverlay,
) -> Result<WrittenFile> {
    if out_path == base_path {
        bail!("--out must differ from --base; the base is never modified in place");
    }
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create output directory {}", parent.display()))?;
        }
    }

    let super::manifest::BaseIndex::Safetensors(index) = &verified.index else {
        bail!(
            "overlay apply is safetensors-only: a GGUF overlay is applied to dequantised              tensors at load time and has no rewritten file form"
        );
    };
    let mut base =
        File::open(base_path).with_context(|| format!("open base {}", base_path.display()))?;
    let out_file =
        File::create(out_path).with_context(|| format!("create {}", out_path.display()))?;
    let mut out = BufWriter::with_capacity(8 * 1024 * 1024, out_file);

    out.write_all(&(index.header_bytes.len() as u64).to_le_bytes())?;
    out.write_all(&index.header_bytes)?;

    let mut order: Vec<(&String, &super::manifest::TensorInfo)> = index.tensors.iter().collect();
    order.sort_by_key(|(_, info)| info.start);

    // Data region starts at data_offset (the header is already written).
    let mut cursor = index.data_offset;
    let mut chunk = vec![0u8; 8 * 1024 * 1024];
    for (name, info) in order {
        if info.start < cursor || info.end > index.file_bytes {
            bail!("tensor {name:?} is not laid out monotonically; refusing to rewrite");
        }
        copy_range(&mut base, &mut out, cursor, info.start, &mut chunk)?;
        if let Some(deltas) = verified.deltas.get(name) {
            let mut bytes = super::manifest::read_tensor_bytes(base_path, info)?;
            apply_deltas_to_bytes(name, &info.dtype, &mut bytes, deltas)?;
            out.write_all(&bytes)?;
        } else {
            copy_range(&mut base, &mut out, info.start, info.end, &mut chunk)?;
        }
        cursor = info.end;
    }
    copy_range(&mut base, &mut out, cursor, index.file_bytes, &mut chunk)?;
    out.flush()?;
    drop(out);

    let bytes = std::fs::metadata(out_path)?.len();
    let sha256 = file_sha256(out_path)?;
    Ok(WrittenFile { sha256, bytes })
}

fn copy_range(
    base: &mut File,
    out: &mut impl Write,
    start: u64,
    end: u64,
    chunk: &mut [u8],
) -> Result<()> {
    if end < start {
        bail!("invalid copy range [{start}, {end})");
    }
    base.seek(SeekFrom::Start(start))?;
    let mut remaining = end - start;
    while remaining > 0 {
        let want = remaining.min(chunk.len() as u64) as usize;
        base.read_exact(&mut chunk[..want])?;
        out.write_all(&chunk[..want])?;
        remaining -= want as u64;
    }
    Ok(())
}

pub(crate) fn apply_deltas_to_bytes(
    name: &str,
    base_dtype: &str,
    bytes: &mut [u8],
    deltas: &[super::manifest::ResolvedDelta],
) -> Result<()> {
    match base_dtype {
        "F32" => {
            if bytes.len() % 4 != 0 {
                bail!("tensor {name:?} F32 data is not 4-byte aligned");
            }
            for delta in deltas {
                let mut at = delta.offset_elements * 4;
                for value in &delta.values {
                    let mut raw = [0u8; 4];
                    raw.copy_from_slice(&bytes[at..at + 4]);
                    let sum = f32::from_le_bytes(raw) + *value;
                    bytes[at..at + 4].copy_from_slice(&sum.to_le_bytes());
                    at += 4;
                }
            }
        }
        "F16" => {
            if bytes.len() % 2 != 0 {
                bail!("tensor {name:?} F16 data is not 2-byte aligned");
            }
            for delta in deltas {
                let mut at = delta.offset_elements * 2;
                for value in &delta.values {
                    let mut raw = [0u8; 2];
                    raw.copy_from_slice(&bytes[at..at + 2]);
                    let current = half::f16::from_bits(u16::from_le_bytes(raw)).to_f32();
                    let sum = half::f16::from_f32(current + *value);
                    bytes[at..at + 2].copy_from_slice(&sum.to_bits().to_le_bytes());
                    at += 2;
                }
            }
        }
        "BF16" => {
            if bytes.len() % 2 != 0 {
                bail!("tensor {name:?} BF16 data is not 2-byte aligned");
            }
            for delta in deltas {
                let mut at = delta.offset_elements * 2;
                for value in &delta.values {
                    let mut raw = [0u8; 2];
                    raw.copy_from_slice(&bytes[at..at + 2]);
                    let current = half::bf16::from_bits(u16::from_le_bytes(raw)).to_f32();
                    let sum = half::bf16::from_f32(current + *value);
                    bytes[at..at + 2].copy_from_slice(&sum.to_bits().to_le_bytes());
                    at += 2;
                }
            }
        }
        other => bail!("cannot apply a delta to base dtype {other:?}"),
    }
    Ok(())
}

/// Build the derived manifest for `overlay apply` output.
pub fn derived_manifest(
    source: &OverlayManifest,
    written: &WrittenFile,
    manifest_path: &Path,
) -> OverlayManifest {
    OverlayManifest {
        format: OVERLAY_FORMAT.to_string(),
        base: super::manifest::BaseRef {
            sha256: written.sha256.clone(),
            bytes: written.bytes,
            format: "safetensors".to_string(),
            tensors: Vec::new(),
        },
        deltas: Vec::new(),
        eval: OverlayEval {
            suite: source.eval.suite.clone(),
            result: source.eval.result.clone(),
            cases: source.eval.cases.clone(),
            recorded_at: source.eval.recorded_at.clone(),
            ppl: source.eval.ppl,
            base_ppl: source.eval.base_ppl,
            serving: source.eval.serving.clone(),
            applied_tensors: source.eval.applied_tensors.clone(),
        },
        created_by: "ferrisres overlay apply".to_string(),
        created_at: super::now_iso8601(),
        note: "Derived manifest: the deltas are already baked into this base file.".to_string(),
        derived_from: Some(manifest_path.display().to_string()),
    }
}

/// Load the base once, applying the verified overlay as tensors are read.
///
/// Refuses multimodal (`model.language_model.*`) base naming: the overlay
/// contract names tensors exactly, and this loader only maps the standard
/// `model.layers.*` stack.
pub fn load_overlaid_model(
    config: ModelConfig,
    base_path: &Path,
    verified: &VerifiedOverlay,
) -> Result<MappedModel> {
    if !matches!(verified.index, super::manifest::BaseIndex::Safetensors(_)) {
        bail!("load_overlaid_model is the safetensors path; GGUF uses the GGUF loader");
    }
    let mmaped = MmapedSafetensors::open(base_path)
        .map_err(|e| anyhow::anyhow!("mmap base {}: {}", base_path.display(), e))?;
    if mmaped
        .get_tensor_f32("model.language_model.embed_tokens.weight")
        .is_ok()
    {
        bail!(
            "overlay loading supports standard model.layers.* safetensors naming; \
             {} uses multimodal model.language_model.* naming",
            base_path.display()
        );
    }
    if base_dtype(&mmaped)
        .as_deref()
        .is_some_and(|d| matches!(d, "BF16" | "F16"))
        && super::lowmem::supported(&config)
    {
        tracing::info!(
            event = "overlay_lowmem_backend",
            "Serving the overlay from the safetensors mapping (no f32 copy)"
        );
        return super::lowmem::load(config, base_path, Some(verified));
    }
    let get = |name: &str| -> Option<Vec<f32>> {
        let mut values = mmaped.get_tensor_f32(name).ok()?;
        verified.apply_to_tensor(name, &mut values);
        Some(values)
    };
    MappedModel::build_from_getter(config, get)
        .map_err(|e| anyhow::anyhow!("load overlaid model: {e}"))
}

/// Load the base model unchanged (used by `overlay eval` and the base
/// throughput measurement). BF16/F16 dense-LLaMA checkpoints use the mapped
/// decode path so a 2B model does not need a 9 GB f32 copy.
pub fn load_plain_model(config: ModelConfig, base_path: &Path) -> Result<MappedModel> {
    let mmaped = MmapedSafetensors::open(base_path)
        .map_err(|e| anyhow::anyhow!("mmap base {}: {}", base_path.display(), e))?;
    if base_dtype(&mmaped)
        .as_deref()
        .is_some_and(|d| matches!(d, "BF16" | "F16"))
        && super::lowmem::supported(&config)
    {
        tracing::info!(
            event = "lowmem_backend",
            "Loading the base from the safetensors mapping (no f32 copy)"
        );
        return super::lowmem::load(config, base_path, None);
    }
    MappedModel::from_mmap(config, &mmaped).map_err(|e| anyhow::anyhow!("load base model: {e}"))
}

/// Dtype of the embedding tensor, used to choose the mapped decode path.
fn base_dtype(mmaped: &MmapedSafetensors) -> Option<String> {
    mmaped
        .tensor_layout("model.embed_tokens.weight")
        .map(|(dtype, _, _)| dtype)
}

/// Parse a standard HuggingFace LLaMA-family `config.json`.
///
/// `ModelConfig::from_config_file` expects the Gemma 4 `text_config` shape.
/// MiniCPM5-2B (and other external checkpoints) put these fields at the top
/// level, so the overlay commands read that shape directly.
pub fn config_from_hf_json(path: &Path) -> Result<ModelConfig> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("read model config {}", path.display()))?;
    let value: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("parse model config {}", path.display()))?;
    let get_usize = |key: &str| value.get(key).and_then(|v| v.as_u64()).map(|n| n as usize);
    let hidden_dim = get_usize("hidden_size").context("config.json: missing hidden_size")?;
    let num_layers =
        get_usize("num_hidden_layers").context("config.json: missing num_hidden_layers")?;
    let num_heads =
        get_usize("num_attention_heads").context("config.json: missing num_attention_heads")?;
    let intermediate_dim =
        get_usize("intermediate_size").context("config.json: missing intermediate_size")?;
    let vocab_size = get_usize("vocab_size").context("config.json: missing vocab_size")?;
    let num_kv_heads = get_usize("num_key_value_heads").unwrap_or(num_heads);
    let head_dim = get_usize("head_dim").unwrap_or(hidden_dim / num_heads.max(1));
    let max_position_embeddings = get_usize("max_position_embeddings").unwrap_or(4096).max(1);
    let rope_theta = value
        .get("rope_theta")
        .and_then(|v| v.as_f64())
        .unwrap_or(10_000.0);
    let activation = value
        .get("hidden_act")
        .and_then(|v| v.as_str())
        .unwrap_or("silu");
    if !matches!(activation, "silu" | "swish") {
        bail!(
            "overlay eval supports SwiGLU checkpoints only; config says hidden_act={activation:?}"
        );
    }
    let sliding_window = get_usize("sliding_window").unwrap_or(0);
    Ok(ModelConfig {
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
        max_position_embeddings,
        sliding_window,
        moe_layers: Vec::new(),
        block_boundaries: Vec::new(),
        hidden_size_per_layer_input: None,
        final_logit_softcapping: None,
        embedding_scale: 1.0,
        sandwich_post_attn_norm: false,
        ffn_activation: crate::model::model_mapper::FfnActivation::Silu,
        qk_norm: false,
        v_norm: false,
        attn_scale: 1.0 / (head_dim as f32).sqrt(),
        rope_interleaved: false,
        layer_types: vec!["full_attention".to_string(); num_layers],
        global_head_dim: head_dim,
        rope_theta_sliding: rope_theta,
        rope_theta_full: rope_theta,
        partial_rotary_factor_full: 1.0,
        num_kv_shared_layers: 0,
    })
}

/// Find `config.json` and `tokenizer.json` beside a model file.
pub fn sibling(base_path: &Path, name: &str) -> Option<PathBuf> {
    let dir = base_path.parent()?;
    let candidate = dir.join(name);
    candidate.is_file().then_some(candidate)
}

/// Total bytes touched by the overlay, for logging.
pub fn delta_bytes(verified: &VerifiedOverlay) -> usize {
    verified
        .deltas
        .values()
        .flatten()
        .map(|d| d.values.len() * 4)
        .sum()
}

/// A stable map of tensor -> delta count, for `overlay inspect` output.
pub fn tensor_summary(verified: &VerifiedOverlay) -> BTreeMap<String, usize> {
    verified
        .deltas
        .iter()
        .map(|(name, deltas)| (name.clone(), deltas.len()))
        .collect()
}
