//! Applying `ferrisres.overlay.v1` deltas to a quantised GGUF base.
//!
//! The base is loaded through the normal GGUF loader. On the CPU path the
//! edited tensor is dequantised to f32 once, the delta is added, and the
//! tensor is replaced with an owned f32 view; the rest of the model stays
//! quantised. On the GPU path the same f32 result is requantised to Q8_0 and
//! uploaded in place of the base tensor. Both are *tensor replacements*, not
//! patches into a packed block: a delta cannot be added inside a Q4_K block
//! without changing every scale, so refusing to pretend otherwise is part of
//! the contract.
//!
//! If the configured GGUF loader falls back to a pure f32 model (no quantised
//! views), this module refuses by name instead of silently serving the base.

use anyhow::{bail, Context, Result};
use std::path::Path;

use crate::model::gguf::{quantize_q8_0, GgmlType};
use crate::model::model_mapper::{MappedModel, ModelConfig, QuantWeights};
use crate::model::quant_gemv::QuantTensor;
use crate::tokenizer::sha256_hex;

use super::manifest::{AppliedTensor, BaseIndex, VerifiedOverlay};

/// How an edited tensor is served.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServingPath {
    /// Dequantise to f32, add the delta, keep the replacement in f32.
    CpuF32Delta,
    /// Dequantise, add, requantise to Q8_0, upload the replacement.
    GpuQ8Replacement,
}

impl ServingPath {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CpuF32Delta => "cpu_f32_delta",
            Self::GpuQ8Replacement => "gpu_q8_replacement",
        }
    }
}

/// Load a GGUF base and replace every tensor the overlay edits.
pub fn load(
    config: ModelConfig,
    base_path: &Path,
    verified: &VerifiedOverlay,
    path: ServingPath,
) -> Result<(MappedModel, Vec<AppliedTensor>)> {
    if !matches!(verified.index, BaseIndex::Gguf(_)) {
        bail!(
            "GGUF overlay loader received a {} manifest",
            verified.manifest.base.format
        );
    }
    let mut model = crate::model::model_mapper::load_gguf_model(base_path, config)
        .map_err(|e| anyhow::anyhow!("GGUF base load failed: {e}"))?;
    let Some(quant) = model.quant_weights.as_mut() else {
        bail!(
            "GGUF overlay refused: {} loaded without quantised views (f32 fallback), so the \
             overlay cannot be applied to a quantised tensor. Unset FERRISRES_F32_WEIGHTS=1 or \
             use a dense-LLaMA GGUF base.",
            base_path.display()
        );
    };

    let mut applied = Vec::with_capacity(verified.deltas.len());
    for name in verified.deltas.keys() {
        let base = tensor(quant, name)
            .with_context(|| format!("GGUF overlay: tensor {name:?} is not a supported role"))?
            .clone();
        let base_quant = base.ggml_type.name().to_string();
        let mut values = dequantise(&base)?;
        verified.apply_to_tensor(name, &mut values);

        let (bytes, replacement_type) = match path {
            ServingPath::CpuF32Delta => {
                let mut bytes = Vec::with_capacity(values.len() * 4);
                for value in &values {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                (bytes, GgmlType::F32)
            }
            ServingPath::GpuQ8Replacement => (
                quantize_q8_0(&values).map_err(|e| anyhow::anyhow!("{e}"))?,
                GgmlType::Q8_0,
            ),
        };
        let hash = sha256_hex(&bytes);
        let replacement = QuantTensor::from_owned(bytes, replacement_type, base.rows, base.cols)
            .map_err(|e| anyhow::anyhow!("replacement tensor {name:?}: {e}"))?;
        *tensor_mut(quant, name).expect("checked above") = replacement;
        applied.push(AppliedTensor {
            name: name.clone(),
            base_quant_type: base_quant,
            replacement_quant_type: replacement_type.name().to_string(),
            sha256: hash,
            serving: path.as_str().to_string(),
        });
    }

    Ok((model, applied))
}

fn dequantise(tensor: &QuantTensor) -> Result<Vec<f32>> {
    let mut values = vec![0.0f32; tensor.rows * tensor.cols];
    for row in 0..tensor.rows {
        let start = row * tensor.cols;
        tensor.row_f32_into(row, &mut values[start..start + tensor.cols]);
    }
    Ok(values)
}

fn layer_index(name: &str, suffix: &str) -> Option<usize> {
    name.strip_prefix("blk.")?
        .strip_suffix(suffix)?
        .trim_end_matches('.')
        .parse()
        .ok()
}

fn tensor<'a>(quant: &'a QuantWeights, name: &str) -> Option<&'a QuantTensor> {
    match name {
        "token_embd.weight" => Some(&quant.embed_tokens),
        "output.weight" => Some(&quant.lm_head),
        _ => {
            let (index, field) = projection(name)?;
            let layer = quant.layers.get(index)?;
            Some(match field {
                Projection::Q => &layer.q_proj,
                Projection::K => &layer.k_proj,
                Projection::V => &layer.v_proj,
                Projection::O => &layer.o_proj,
                Projection::Gate => &layer.gate_proj,
                Projection::Up => &layer.up_proj,
                Projection::Down => &layer.down_proj,
            })
        }
    }
}

fn tensor_mut<'a>(quant: &'a mut QuantWeights, name: &str) -> Option<&'a mut QuantTensor> {
    match name {
        "token_embd.weight" => Some(&mut quant.embed_tokens),
        "output.weight" => Some(&mut quant.lm_head),
        _ => {
            let (index, field) = projection(name)?;
            let layer = quant.layers.get_mut(index)?;
            Some(match field {
                Projection::Q => &mut layer.q_proj,
                Projection::K => &mut layer.k_proj,
                Projection::V => &mut layer.v_proj,
                Projection::O => &mut layer.o_proj,
                Projection::Gate => &mut layer.gate_proj,
                Projection::Up => &mut layer.up_proj,
                Projection::Down => &mut layer.down_proj,
            })
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Projection {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
}

fn projection(name: &str) -> Option<(usize, Projection)> {
    for (suffix, field) in [
        ("attn_q.weight", Projection::Q),
        ("attn_k.weight", Projection::K),
        ("attn_v.weight", Projection::V),
        ("attn_output.weight", Projection::O),
        ("ffn_gate.weight", Projection::Gate),
        ("ffn_up.weight", Projection::Up),
        ("ffn_down.weight", Projection::Down),
    ] {
        if let Some(index) = layer_index(name, suffix) {
            return Some((index, field));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_gguf_projection_names() {
        assert!(matches!(
            projection("blk.7.attn_q.weight"),
            Some((7, Projection::Q))
        ));
        assert!(matches!(
            projection("blk.41.ffn_down.weight"),
            Some((41, Projection::Down))
        ));
        assert!(projection("blk.0.attn_norm.weight").is_none());
    }

    #[test]
    fn serving_paths_are_recorded_verbatim() {
        assert_eq!(ServingPath::CpuF32Delta.as_str(), "cpu_f32_delta");
        assert_eq!(ServingPath::GpuQ8Replacement.as_str(), "gpu_q8_replacement");
    }
}
