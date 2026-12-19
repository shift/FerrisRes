//! Declarative model definitions.
//!
//! A [`ModelDefinition`] describes a checkpoint in FerrisRes terms: its
//! dimensions, optional runtime features and a regex-based map from the
//! checkpoint's tensor names to the canonical names the loader expects. This
//! lets users define their own shapes or map an existing unsupported model
//! without code changes.
//!
//! The on-disk format is JSON with a versioned `format` string
//! ([`MODEL_DEFINITION_FORMAT`]). See `docs/model-definition.md`.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::error::{FerrisResError, Result};
use crate::model::gguf::GgufFile;
use crate::model::model_mapper::{FfnActivation, ModelConfig};

/// The only accepted `format` value.
pub const MODEL_DEFINITION_FORMAT: &str = "ferrisres.model_definition.v1";

/// A complete declarative model definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelDefinition {
    /// Schema tag; must equal [`MODEL_DEFINITION_FORMAT`].
    pub format: String,
    /// Coarse architecture family.
    #[serde(default)]
    pub arch: DefinitionArch,
    /// Model dimensions.
    pub dims: DefinitionDims,
    /// Optional runtime features.
    #[serde(default)]
    pub features: DefinitionFeatures,
    /// Tensor-name mapping entries, applied in order.
    pub tensor_map: Vec<TensorMapEntry>,
    /// Optional tokenizer reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<TokenizerRef>,
}

/// Coarse architecture family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DefinitionArch {
    /// A plain transformer stack.
    #[default]
    Standard,
    /// A Block AttnRes stack.
    BlockAttnRes,
    /// A mix of attention families (for example alternating local/global).
    Hybrid,
}

/// Model dimensions. Every field must be non-zero.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DefinitionDims {
    /// Residual-stream width.
    pub hidden: usize,
    /// Number of transformer layers.
    pub layers: usize,
    /// Number of query heads.
    pub heads: usize,
    /// Number of key/value heads (equal to `heads` for MHA).
    pub kv_heads: usize,
    /// Per-head width.
    pub head_dim: usize,
    /// Feed-forward intermediate width.
    pub intermediate: usize,
    /// Vocabulary size.
    pub vocab: usize,
}

/// Optional runtime features. Every field has a default so a definition can
/// omit the whole object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DefinitionFeatures {
    /// RoPE base frequency.
    pub rope_theta: f64,
    /// RMSNorm epsilon (recorded for reference; the loader may own this value).
    pub rms_eps: f32,
    /// Whether the LM head shares the embedding table.
    pub tie_embeddings: bool,
    /// Feed-forward activation: `silu`, `swiglu`, `gelu`, `gelu_tanh` or `geglu`.
    pub activation: String,
    /// Loop depth (how many times the layer stack is applied per token).
    pub visits: usize,
    /// Latent attention width; 0 disables latent projections.
    pub latent_dim: usize,
    /// Attention family: `mha`, `gqa`, `mqa` or `mla`.
    pub attention: String,
    /// Mixture-of-experts routing, when the model has one.
    pub moe: Option<DefinitionMoe>,
}

impl Default for DefinitionFeatures {
    fn default() -> Self {
        Self {
            rope_theta: 10_000.0,
            rms_eps: 1e-6,
            tie_embeddings: false,
            activation: "silu".to_string(),
            visits: 1,
            latent_dim: 0,
            attention: "gqa".to_string(),
            moe: None,
        }
    }
}

/// Mixture-of-experts routing parameters.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DefinitionMoe {
    /// Number of routed experts.
    pub experts: usize,
    /// Experts selected per token.
    pub top_k: usize,
    /// Always-on shared experts.
    pub shared_experts: usize,
}

/// One tensor-name mapping entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorMapEntry {
    /// Regex matched against the checkpoint's tensor names. Anchor with
    /// `^...$` to match the whole name.
    pub pattern: String,
    /// Canonical target name. `$1`, `${name}` etc. expand to capture groups.
    pub to: String,
}

/// A reference to a tokenizer artefact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerRef {
    /// Path to a `tokenizer.json` (or GGUF file carrying tokenizer metadata).
    pub path: String,
    /// Optional chat template name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template: Option<String>,
}

impl ModelDefinition {
    /// Read and parse a definition from JSON. Does not validate; call
    /// [`Self::validate`] (the CLI does).
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            FerrisResError::Shape(format!(
                "model definition: cannot read {}: {}",
                path.display(),
                e
            ))
        })?;
        serde_json::from_str(&text).map_err(|e| {
            FerrisResError::Shape(format!(
                "model definition: cannot parse {}: {}",
                path.display(),
                e
            ))
        })
    }

    /// Check the schema tag, dimensions, mapping entries and regexes.
    pub fn validate(&self) -> Result<()> {
        if self.format != MODEL_DEFINITION_FORMAT {
            return Err(FerrisResError::Unsupported(format!(
                "model definition: format '{}' is not supported (expected '{}')",
                self.format, MODEL_DEFINITION_FORMAT
            )));
        }
        let d = &self.dims;
        for (name, value) in [
            ("hidden", d.hidden),
            ("layers", d.layers),
            ("heads", d.heads),
            ("kv_heads", d.kv_heads),
            ("head_dim", d.head_dim),
            ("intermediate", d.intermediate),
            ("vocab", d.vocab),
        ] {
            if value == 0 {
                return Err(FerrisResError::Shape(format!(
                    "model definition: dims.{} must be non-zero",
                    name
                )));
            }
        }
        if self.tensor_map.is_empty() {
            return Err(FerrisResError::Shape(
                "model definition: tensor_map must contain at least one entry".to_string(),
            ));
        }
        for (index, entry) in self.tensor_map.iter().enumerate() {
            Regex::new(&entry.pattern).map_err(|e| {
                FerrisResError::Shape(format!(
                    "model definition: tensor_map[{}] pattern '{}' is not a valid regex: {}",
                    index, entry.pattern, e
                ))
            })?;
        }
        if let Some(moe) = &self.features.moe {
            if moe.experts == 0 {
                return Err(FerrisResError::Shape(
                    "model definition: features.moe.experts must be non-zero when moe is set"
                        .to_string(),
                ));
            }
        }
        Ok(())
    }

    /// Build the [`ModelConfig`] the loader consumes.
    ///
    /// Unspecified runtime values (sliding window, max positions, norm
    /// placement) come from the neutral LLaMA base preset.
    pub fn to_model_config(&self) -> Result<ModelConfig> {
        self.validate()?;
        let d = &self.dims;
        let mut config = ModelConfig::llama3_8b();
        config.hidden_dim = d.hidden;
        config.num_layers = d.layers;
        config.num_heads = d.heads;
        config.num_kv_heads = d.kv_heads;
        config.head_dim = d.head_dim;
        config.global_head_dim = d.head_dim;
        config.intermediate_dim = d.intermediate;
        config.vocab_size = d.vocab;
        config.attn_scale = 1.0 / (d.head_dim as f32).sqrt();
        config.rope_theta_sliding = self.features.rope_theta;
        config.rope_theta_full = self.features.rope_theta;
        config.ffn_activation = match self.features.activation.to_ascii_lowercase().as_str() {
            "silu" | "swiglu" => FfnActivation::Silu,
            "gelu" | "gelu_tanh" | "geglu" => FfnActivation::GeluTanh,
            other => {
                return Err(FerrisResError::Unsupported(format!(
                    "model definition: unknown activation '{}' (expected silu or gelu)",
                    other
                )))
            }
        };
        if let Some(moe) = &self.features.moe {
            config.num_experts = moe.experts;
            config.top_k = moe.top_k.clamp(1, moe.experts);
            config.num_shared_experts = moe.shared_experts;
            config.moe_layers = (0..d.layers).collect();
        }
        Ok(config)
    }

    /// Canonical tensor names a loadable model must provide. Each is a
    /// `layers.{i}.` name for every declared layer.
    fn required_targets(&self) -> Vec<String> {
        let mut required = vec![
            "embedding.weight".to_string(),
            "final_norm.weight".to_string(),
        ];
        if !self.features.tie_embeddings {
            required.push("lm_head.weight".to_string());
        }
        for i in 0..self.dims.layers {
            for suffix in [
                "attn_norm.weight",
                "q_proj.weight",
                "k_proj.weight",
                "v_proj.weight",
                "out_proj.weight",
                "ff_norm.weight",
            ] {
                required.push(format!("layers.{}.{}", i, suffix));
            }
            if self.features.moe.is_some() {
                for suffix in [
                    "moe_router.weight",
                    "moe_expert_gate.weight",
                    "moe_expert_up.weight",
                    "moe_expert_down.weight",
                ] {
                    required.push(format!("layers.{}.{}", i, suffix));
                }
            } else {
                for suffix in ["ff_gate.weight", "ff_up.weight", "ff_down.weight"] {
                    required.push(format!("layers.{}.{}", i, suffix));
                }
            }
        }
        required
    }

    /// Apply the tensor map to `source_names`, returning source → canonical.
    ///
    /// Refuses when one source tensor matches more than one entry, or when a
    /// canonical tensor required by the dimensions is not produced.
    pub fn name_map(&self, source_names: &[String]) -> Result<HashMap<String, String>> {
        self.validate()?;
        let compiled: Vec<(&TensorMapEntry, Regex)> = self
            .tensor_map
            .iter()
            .map(|entry| {
                Regex::new(&entry.pattern)
                    .map(|re| (entry, re))
                    .map_err(|e| {
                        FerrisResError::Shape(format!(
                            "model definition: tensor_map pattern '{}' is not a valid regex: {}",
                            entry.pattern, e
                        ))
                    })
            })
            .collect::<Result<_>>()?;

        let mut map = HashMap::new();
        for source in source_names {
            let mut target: Option<String> = None;
            let mut claimed_by: Option<&str> = None;
            for (entry, re) in &compiled {
                let Some(caps) = re.captures(source) else {
                    continue;
                };
                if let Some(previous) = claimed_by {
                    return Err(FerrisResError::Shape(format!(
                        "model definition: source tensor '{}' is claimed by more than one \
                         tensor_map entry ('{}' and '{}')",
                        source, previous, entry.pattern
                    )));
                }
                let mut expanded = String::new();
                caps.expand(&entry.to, &mut expanded);
                claimed_by = Some(entry.pattern.as_str());
                target = Some(expanded);
            }
            if let Some(target) = target {
                map.insert(source.clone(), target);
            }
        }

        let mapped_targets: HashSet<&str> = map.values().map(String::as_str).collect();
        for required in self.required_targets() {
            if !mapped_targets.contains(required.as_str()) {
                return Err(FerrisResError::Shape(format!(
                    "model definition: required canonical tensor '{}' is not produced by any \
                     tensor_map entry (checked {} source tensors)",
                    required,
                    source_names.len()
                )));
            }
        }
        Ok(map)
    }

    /// Expected GGML dimensions (innermost first) for a canonical tensor, when
    /// the shape is unambiguous. `None` means "do not check".
    fn expected_ggml_dims(&self, target: &str) -> Option<Vec<usize>> {
        let d = &self.dims;
        let q_dim = d.heads * d.head_dim;
        let kv_dim = d.kv_heads * d.head_dim;
        match target {
            "embedding.weight" | "lm_head.weight" => Some(vec![d.hidden, d.vocab]),
            "final_norm.weight" => Some(vec![d.hidden]),
            _ => {
                let rest = target.strip_prefix("layers.")?;
                let (index, suffix) = rest.split_once('.')?;
                // Only validate the per-layer slots of declared layers.
                if index.parse::<usize>().ok()? >= d.layers {
                    return None;
                }
                match suffix {
                    "q_proj.weight" => Some(vec![d.hidden, q_dim]),
                    "k_proj.weight" | "v_proj.weight" => Some(vec![d.hidden, kv_dim]),
                    "out_proj.weight" => Some(vec![q_dim, d.hidden]),
                    "ff_gate.weight" | "ff_up.weight" => Some(vec![d.hidden, d.intermediate]),
                    "ff_down.weight" => Some(vec![d.intermediate, d.hidden]),
                    "attn_norm.weight" | "ff_norm.weight" | "post_attn_norm.weight" => {
                        Some(vec![d.hidden])
                    }
                    _ => None,
                }
            }
        }
    }

    /// Map the GGUF's tensors through this definition and check that the
    /// shapes the loader relies on agree with `dims`.
    ///
    /// Refuses, naming the tensor, on a shape mismatch. Tensors whose layout
    /// is not fixed by the definition (fused projections, stacked experts,
    /// biases) are passed through unchecked.
    pub fn validate_against_gguf(&self, gguf: &GgufFile) -> Result<()> {
        let sources: Vec<String> = gguf.tensor_infos.keys().cloned().collect();
        let map = self.name_map(&sources)?;
        for (source, target) in &map {
            let Some(expected) = self.expected_ggml_dims(target) else {
                continue;
            };
            let Some(info) = gguf.tensor_infos.get(source) else {
                continue;
            };
            let actual: Vec<usize> = info.dimensions.iter().map(|&d| d as usize).collect();
            if actual != expected {
                return Err(FerrisResError::Shape(format!(
                    "model definition: tensor '{}' (mapped to '{}') has shape {:?} but dims \
                     require {:?} (GGML order, innermost first)",
                    source, target, actual, expected
                )));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::gguf::{GgmlType, GgufTensorInfo, GgufValue};
    use std::path::PathBuf;

    fn base_definition() -> ModelDefinition {
        ModelDefinition {
            format: MODEL_DEFINITION_FORMAT.to_string(),
            arch: DefinitionArch::Standard,
            dims: DefinitionDims {
                hidden: 64,
                layers: 2,
                heads: 4,
                kv_heads: 2,
                head_dim: 16,
                intermediate: 128,
                vocab: 128,
            },
            features: DefinitionFeatures::default(),
            tensor_map: vec![
                TensorMapEntry {
                    pattern: r"^token_embd\.weight$".to_string(),
                    to: "embedding.weight".to_string(),
                },
                TensorMapEntry {
                    pattern: r"^output_norm\.weight$".to_string(),
                    to: "final_norm.weight".to_string(),
                },
                TensorMapEntry {
                    pattern: r"^output\.weight$".to_string(),
                    to: "lm_head.weight".to_string(),
                },
                TensorMapEntry {
                    pattern: r"^blk\.(\d+)\.attn_norm\.weight$".to_string(),
                    to: "layers.$1.attn_norm.weight".to_string(),
                },
                TensorMapEntry {
                    pattern: r"^blk\.(\d+)\.attn_q\.weight$".to_string(),
                    to: "layers.$1.q_proj.weight".to_string(),
                },
                TensorMapEntry {
                    pattern: r"^blk\.(\d+)\.attn_k\.weight$".to_string(),
                    to: "layers.$1.k_proj.weight".to_string(),
                },
                TensorMapEntry {
                    pattern: r"^blk\.(\d+)\.attn_v\.weight$".to_string(),
                    to: "layers.$1.v_proj.weight".to_string(),
                },
                TensorMapEntry {
                    pattern: r"^blk\.(\d+)\.attn_output\.weight$".to_string(),
                    to: "layers.$1.out_proj.weight".to_string(),
                },
                TensorMapEntry {
                    pattern: r"^blk\.(\d+)\.ffn_norm\.weight$".to_string(),
                    to: "layers.$1.ff_norm.weight".to_string(),
                },
                TensorMapEntry {
                    pattern: r"^blk\.(\d+)\.ffn_gate\.weight$".to_string(),
                    to: "layers.$1.ff_gate.weight".to_string(),
                },
                TensorMapEntry {
                    pattern: r"^blk\.(\d+)\.ffn_up\.weight$".to_string(),
                    to: "layers.$1.ff_up.weight".to_string(),
                },
                TensorMapEntry {
                    pattern: r"^blk\.(\d+)\.ffn_down\.weight$".to_string(),
                    to: "layers.$1.ff_down.weight".to_string(),
                },
            ],
            tokenizer: None,
        }
    }

    /// Source tensor names matching [`base_definition`].
    fn base_sources() -> Vec<String> {
        let mut names = vec![
            "token_embd.weight".to_string(),
            "output_norm.weight".to_string(),
            "output.weight".to_string(),
        ];
        for i in 0..2 {
            for suffix in [
                "attn_norm.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_norm.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                names.push(format!("blk.{}.{}", i, suffix));
            }
        }
        names
    }

    #[test]
    fn model_definition_json_round_trip_and_defaults() {
        let mut definition = base_definition();
        definition.arch = DefinitionArch::Hybrid;
        definition.features = DefinitionFeatures {
            rope_theta: 500_000.0,
            rms_eps: 1e-5,
            tie_embeddings: true,
            activation: "gelu".to_string(),
            visits: 2,
            latent_dim: 32,
            attention: "mla".to_string(),
            moe: Some(DefinitionMoe {
                experts: 8,
                top_k: 2,
                shared_experts: 1,
            }),
        };
        definition.tokenizer = Some(TokenizerRef {
            path: "tokenizer.json".to_string(),
            template: Some("chatml".to_string()),
        });
        let json = serde_json::to_string(&definition).expect("serialize");
        let back: ModelDefinition = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, definition);

        // Only the required fields: features and arch fall back to defaults.
        let minimal = r#"{
            "format": "ferrisres.model_definition.v1",
            "dims": {"hidden": 8, "layers": 1, "heads": 2, "kv_heads": 1,
                     "head_dim": 4, "intermediate": 16, "vocab": 32},
            "tensor_map": [{"pattern": "^w$", "to": "embedding.weight"}]
        }"#;
        let parsed: ModelDefinition = serde_json::from_str(minimal).expect("minimal parses");
        assert_eq!(parsed.arch, DefinitionArch::Standard);
        assert_eq!(parsed.features, DefinitionFeatures::default());
        assert_eq!(parsed.features.rope_theta, 10_000.0);
        assert_eq!(parsed.features.activation, "silu");
        assert_eq!(parsed.features.attention, "gqa");
        assert_eq!(parsed.features.visits, 1);
        assert!(parsed.features.moe.is_none());
        assert!(parsed.tokenizer.is_none());

        // `block_attn_res` is the snake_case wire name.
        let arch: DefinitionArch = serde_json::from_str("\"block_attn_res\"").expect("arch parses");
        assert_eq!(arch, DefinitionArch::BlockAttnRes);
    }

    #[test]
    fn model_definition_validate_refusals() {
        let good = base_definition();
        good.validate().expect("base is valid");

        let mut bad_format = good.clone();
        bad_format.format = "ferrisres.model_definition.v0".to_string();
        let err = bad_format.validate().expect_err("bad format");
        assert!(format!("{}", err).contains("format"), "{}", err);

        for field in [
            "hidden",
            "layers",
            "heads",
            "kv_heads",
            "head_dim",
            "intermediate",
            "vocab",
        ] {
            let mut zero = good.clone();
            match field {
                "hidden" => zero.dims.hidden = 0,
                "layers" => zero.dims.layers = 0,
                "heads" => zero.dims.heads = 0,
                "kv_heads" => zero.dims.kv_heads = 0,
                "head_dim" => zero.dims.head_dim = 0,
                "intermediate" => zero.dims.intermediate = 0,
                "vocab" => zero.dims.vocab = 0,
                _ => unreachable!(),
            }
            let err = zero.validate().expect_err("zero dim");
            assert!(format!("{}", err).contains(field), "{}", err);
        }

        let mut bad_regex = good.clone();
        bad_regex.tensor_map[0].pattern = "[".to_string();
        let err = bad_regex.validate().expect_err("bad regex");
        assert!(format!("{}", err).contains("regex"), "{}", err);

        let mut empty = good.clone();
        empty.tensor_map.clear();
        let err = empty.validate().expect_err("empty map");
        assert!(format!("{}", err).contains("tensor_map"), "{}", err);

        let mut zero_experts = good;
        zero_experts.features.moe = Some(DefinitionMoe::default());
        let err = zero_experts.validate().expect_err("zero experts");
        assert!(format!("{}", err).contains("experts"), "{}", err);
    }

    #[test]
    fn model_definition_name_map_substitutes_captures() {
        let definition = base_definition();
        let map = definition.name_map(&base_sources()).expect("maps");
        assert_eq!(
            map.get("token_embd.weight"),
            Some(&"embedding.weight".to_string())
        );
        assert_eq!(
            map.get("blk.1.attn_q.weight"),
            Some(&"layers.1.q_proj.weight".to_string())
        );
        assert_eq!(
            map.get("blk.0.ffn_down.weight"),
            Some(&"layers.0.ff_down.weight".to_string())
        );
        // Unmatched sources stay unmapped.
        assert!(!map.contains_key("blk.0.attn_q.bias"));
    }

    #[test]
    fn model_definition_name_map_refuses_duplicate_source() {
        let mut definition = base_definition();
        definition.tensor_map.push(TensorMapEntry {
            pattern: r"^blk\.(\d+)\.attn_q\.weight$".to_string(),
            to: "layers.$1.q_proj_alias.weight".to_string(),
        });
        let err = definition
            .name_map(&base_sources())
            .expect_err("duplicate source");
        let message = format!("{}", err);
        assert!(message.contains("blk.0.attn_q.weight"), "{}", message);
        assert!(message.contains("more than one"), "{}", message);
    }

    #[test]
    fn model_definition_name_map_refuses_missing_required_tensor() {
        let definition = base_definition();
        let mut sources = base_sources();
        sources.retain(|name| name != "blk.1.attn_v.weight");
        let err = definition.name_map(&sources).expect_err("missing v_proj");
        let message = format!("{}", err);
        assert!(message.contains("layers.1.v_proj.weight"), "{}", message);
    }

    #[test]
    fn model_definition_to_model_config_produces_expected_dims() {
        let mut definition = base_definition();
        definition.features.rope_theta = 500_000.0;
        definition.features.activation = "gelu".to_string();
        definition.features.moe = Some(DefinitionMoe {
            experts: 4,
            top_k: 2,
            shared_experts: 1,
        });
        let config = definition.to_model_config().expect("config");
        assert_eq!(config.hidden_dim, 64);
        assert_eq!(config.num_layers, 2);
        assert_eq!(config.num_heads, 4);
        assert_eq!(config.num_kv_heads, 2);
        assert_eq!(config.head_dim, 16);
        assert_eq!(config.intermediate_dim, 128);
        assert_eq!(config.vocab_size, 128);
        assert_eq!(config.rope_theta_sliding, 500_000.0);
        assert_eq!(config.rope_theta_full, 500_000.0);
        assert_eq!(config.ffn_activation, FfnActivation::GeluTanh);
        assert_eq!(config.num_experts, 4);
        assert_eq!(config.top_k, 2);
        assert_eq!(config.moe_layers, vec![0, 1]);

        let mut bad = base_definition();
        bad.features.activation = "relu".to_string();
        bad.to_model_config().expect_err("unknown activation");
    }

    /// Minimal synthetic GGUF inventory, mirroring the fixture style of
    /// `src/model/gguf.rs` unit tests.
    fn synthetic_gguf() -> GgufFile {
        let mut tensor_infos = HashMap::new();
        let mut add = |name: &str, dims: Vec<u64>| {
            tensor_infos.insert(
                name.to_string(),
                GgufTensorInfo {
                    name: name.to_string(),
                    n_dimensions: dims.len() as u32,
                    dimensions: dims,
                    ggml_type: GgmlType::F16,
                    offset: 0,
                },
            );
        };
        // dims: hidden 64, q_dim 4*16 = 64, kv_dim 2*16 = 32, inter 128, vocab 128.
        add("token_embd.weight", vec![64, 128]);
        add("output_norm.weight", vec![64]);
        add("output.weight", vec![64, 128]);
        for i in 0..2u64 {
            let p = format!("blk.{}.", i);
            add(&format!("{}attn_norm.weight", p), vec![64]);
            add(&format!("{}attn_q.weight", p), vec![64, 64]);
            add(&format!("{}attn_k.weight", p), vec![64, 32]);
            add(&format!("{}attn_v.weight", p), vec![64, 32]);
            add(&format!("{}attn_output.weight", p), vec![64, 64]);
            add(&format!("{}ffn_norm.weight", p), vec![64]);
            add(&format!("{}ffn_gate.weight", p), vec![64, 128]);
            add(&format!("{}ffn_up.weight", p), vec![64, 128]);
            add(&format!("{}ffn_down.weight", p), vec![128, 64]);
        }
        // A bias the built-in map derives from `blk.0.attn_q.weight`.
        add("blk.0.attn_q.bias", vec![64]);
        let mut metadata = HashMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            GgufValue::String("custom".to_string()),
        );
        GgufFile {
            version: 3,
            tensor_count: tensor_infos.len() as u64,
            metadata,
            tensor_infos,
            data_offset: 4096,
            alignment: 32,
            path: PathBuf::from("synthetic.gguf"),
        }
    }

    #[test]
    fn model_definition_end_to_end_with_synthetic_gguf() {
        let gguf = synthetic_gguf();
        let definition = base_definition();

        // Dims agree with the tensors present.
        definition
            .validate_against_gguf(&gguf)
            .expect("synthetic GGUF matches dims");

        // The definition's map wins over the built-in map when merged: the
        // built-in map derives `layers.0.q_proj.bias` for `blk.0.attn_q.bias`,
        // the definition renames it.
        let mut definition = base_definition();
        definition.tensor_map.push(TensorMapEntry {
            pattern: r"^blk\.0\.attn_q\.bias$".to_string(),
            to: "layers.0.custom_q_bias".to_string(),
        });
        let sources: Vec<String> = gguf.tensor_infos.keys().cloned().collect();
        let mut merged = gguf.standard_name_map();
        assert_eq!(
            merged.get("blk.0.attn_q.bias"),
            Some(&"layers.0.q_proj.bias".to_string())
        );
        merged.extend(definition.name_map(&sources).expect("definition map"));
        assert_eq!(
            merged.get("blk.0.attn_q.weight"),
            Some(&"layers.0.q_proj.weight".to_string())
        );
        assert_eq!(
            merged.get("blk.0.attn_q.bias"),
            Some(&"layers.0.custom_q_bias".to_string())
        );

        // The generated config has the definition's dims.
        let config = definition.to_model_config().expect("config");
        assert_eq!(config.hidden_dim, 64);
        assert_eq!(config.num_layers, 2);
        assert_eq!(config.vocab_size, 128);

        // A vocabulary mismatch is refused by name.
        let mut wrong = synthetic_gguf();
        wrong
            .tensor_infos
            .get_mut("token_embd.weight")
            .expect("embedding present")
            .dimensions = vec![64, 256];
        let err = definition
            .validate_against_gguf(&wrong)
            .expect_err("vocab mismatch");
        let message = format!("{}", err);
        assert!(message.contains("token_embd.weight"), "{}", message);
        assert!(message.contains("embedding.weight"), "{}", message);
    }

    #[test]
    fn model_definition_load_reads_json() {
        let path = std::env::temp_dir().join(format!(
            "ferrisres-model-definition-{}.json",
            std::process::id()
        ));
        let definition = base_definition();
        std::fs::write(&path, serde_json::to_vec(&definition).expect("serialize"))
            .expect("write definition");
        let loaded = ModelDefinition::load(&path).expect("load definition");
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded, definition);
    }
}
