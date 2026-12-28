//! Checkpoint serialization for Block-MoE-Res models.
//!
//! Format: standard safetensors with FerrisRes-specific tensor naming convention.
//!
//! Tensor naming:
//!   embed_tokens           [vocab_size, hidden_dim]
//!   lm_head                [hidden_dim, vocab_size]  (or tied to embed_tokens)
//!   final_norm             [hidden_dim]
//!   block_config.attn_res_proj   [hidden_dim, hidden_dim]
//!   block_config.attn_res_norm   [hidden_dim]
//!   layers.{i}.q_proj      [num_heads*head_dim, hidden_dim]
//!   layers.{i}.k_proj      [num_kv_heads*head_dim, hidden_dim]
//!   layers.{i}.v_proj      [num_kv_heads*head_dim, hidden_dim]
//!   layers.{i}.out_proj      [hidden_dim, num_heads*head_dim]
//!   layers.{i}.attn_norm   [hidden_dim]
//!   layers.{i}.post_attn_norm [q_dim]
//!   layers.{i}.ffn_norm / pre_ffn_norm [hidden_dim]
//!   layers.{i}.post_ffn_norm [hidden_dim]
//!   layers.{i}.q_norm      [num_heads, head_dim]
//!   layers.{i}.k_norm      [num_kv_heads, head_dim]
//!   layers.{i}.moe.router  [num_experts, hidden_dim]
//!   layers.{i}.moe.expert.{e}.gate  [inter_dim, hidden_dim]
//!   layers.{i}.moe.expert.{e}.up    [inter_dim, hidden_dim]
//!   layers.{i}.moe.expert.{e}.down  [hidden_dim, inter_dim]
//!   layers.{i}.ple_gate    [ple_dim, hidden_dim]
//!   layers.{i}.ple_proj    [hidden_dim, ple_dim]
//!   layers.{i}.ple_norm    [hidden_dim]
//!
//! Config is stored as a separate JSON file alongside the safetensors.

use std::collections::BTreeMap;
use std::path::Path;

use crate::error::{FerrisResError, Result};
use crate::model::cpu_block_attn_res::{CpuBlockAttnResModel, KvSharing};
use crate::model::safetensors::{write_safetensors, SafeDtype, TensorToWrite};

/// RiRoPE position-reindexing kind, as persisted in an exported config.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiRopeKind {
    /// Keys restart their phase at every block boundary.
    BlockLocal,
    /// Only the most recent `block_size` keys are attended.
    SlidingWindow,
}

impl RiRopeKind {
    /// Human-readable name used in errors and reports.
    pub fn name(self) -> &'static str {
        match self {
            RiRopeKind::BlockLocal => "block_local",
            RiRopeKind::SlidingWindow => "sliding_window",
        }
    }
}

/// The full RiRoPE attention spec that a checkpoint was trained with.
///
/// RiRoPE changes the rotation of every query/key pair, so the spec is part of
/// the model, not a decode-time option. An exported config records it so it
/// cannot be silently dropped; the current CPU inference path implements only
/// standard full-causal RoPE over absolute positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RiRopeConfig {
    pub kind: RiRopeKind,
    /// Attention budget: block size for [`RiRopeKind::BlockLocal`], window
    /// size for [`RiRopeKind::SlidingWindow`].
    pub block_size: usize,
    /// Anchor stride for block-local reindexing; `None` tiles blocks
    /// contiguously.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_stride: Option<usize>,
}

/// Model configuration stored as JSON alongside the safetensors weights.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct BlockMoeResConfig {
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub final_logit_softcapping: Option<f32>,
    pub hidden_size_per_layer_input: usize,
    pub num_kv_shared_layers: usize,
    // Block config
    pub num_blocks: usize,
    pub layers_per_block: usize,
    pub boundary_layers: Vec<usize>,
    /// How many times the stored layer stack is applied (looped depth).
    /// `1` is a plain transformer; the weights are shared, never copied.
    /// Used only when `loop_groups` is empty.
    #[serde(default = "default_visits")]
    pub visits: usize,
    /// Which layers loop and how: contiguous, non-overlapping layer ranges
    /// with per-group visit counts. Empty desugars to the whole-stack
    /// `visits` above, so old configs load unchanged. See
    /// `docs/loop-scope-config.md`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loop_groups: Vec<crate::model::cpu_block_attn_res::LoopGroup>,
    /// How loop visits share the KV cache. Persisted because it is learned
    /// behaviour: a per-visit model must not be decoded shared, and the reverse
    /// is equally wrong.
    #[serde(default)]
    pub kv_sharing: KvSharing,
    /// Positions each later visit keeps in a private ring in shared mode.
    #[serde(default)]
    pub local_window: usize,
    /// RiRoPE reindexing spec the checkpoint was trained with. `None` means
    /// standard full-causal RoPE over absolute positions, which is the default
    /// and the only mode the CPU inference path implements. Old configs have no
    /// field and load unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rirope: Option<RiRopeConfig>,
    /// The LM head is the transposed embedding table; no `lm_head` tensor is
    /// stored. Set by `export` for a checkpoint trained with `--tie-embeddings`.
    #[serde(default)]
    pub tie_embeddings: bool,
    /// Checkpoint carries the native MTP (`mtp.norm`/`mtp.proj`) tensors.
    /// Defaults to false so every pre-MTP checkpoint loads unchanged.
    #[serde(default)]
    pub mtp_present: bool,
    /// Auxiliary MTP loss weight from training, retained for reporting.
    #[serde(default)]
    pub mtp_loss_weight: Option<f32>,
    /// Opt-in: load MoE experts as packed 2-bit ternary blocks. Default false
    /// keeps the historical unpacked path; old JSON deserializes unchanged.
    #[serde(default)]
    pub use_packed_moe_experts: bool,
    /// Opt-in: append a zero-output skip route to CPU MoE routing.
    #[serde(default)]
    pub moe_skip_expert: bool,
    /// Constant bias on the skip route logit.
    #[serde(default)]
    pub moe_skip_bias: f32,
    /// Opt-in EDA router metadata (persisted for parity with BlockAttnResConfig).
    #[serde(default)]
    pub use_eda_router: bool,
    #[serde(default)]
    pub eda_router_hidden: usize,
    #[serde(default)]
    pub eda_router_state_dim: usize,
    #[serde(default = "default_router_states_scale")]
    pub router_states_scale: f32,
    /// Tokenizer artefact name recorded in the config (docs/tokenizer.md).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<String>,
    /// Tokenizer artefact version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_version: Option<String>,
    /// Lowercase hex SHA-256 of `tokenizer.json`; checked by
    /// `ferrisres tokenizer validate` and before held-out evaluation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
    /// Optional expected special-token ids (`token -> id`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub special_tokens: BTreeMap<String, u32>,
    /// Adaptive-depth halting configuration. `None` (the serde default) keeps
    /// the fixed-depth model, so every pre-halting checkpoint loads unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub halting: Option<crate::model::halting::HaltingConfig>,
    /// Learned halting head stored next to its configuration. Weights live in
    /// the JSON config because the head is a single `[hidden]` vector and a
    /// bias, and it is runtime-optional rather than part of the layer stack.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub halting_head: Option<crate::model::halting::HaltingHead>,
    // Per-layer config (compressed — only stores deviations from defaults)
    pub layer_configs: Vec<LayerConfig>,
}

fn default_router_states_scale() -> f32 {
    1.0
}

fn default_visits() -> usize {
    1
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LayerConfig {
    pub use_gelu: bool,
    pub kv_shared: bool,
    pub is_full_attention: bool,
    pub rope_theta: f64,
    pub partial_rotary_factor: f32,
    pub layer_scalar: f32,
    pub has_ple: bool,
    pub has_moe: bool,
    pub num_experts: usize,
    pub top_k: usize,
    /// Divide the selected experts' weights by their sum (standard top-k
    /// renormalisation). The reference trainer scales each top-1 expert by its
    /// raw softmax probability, so an exported trainer checkpoint sets this to
    /// false. Defaults to true for existing models.
    #[serde(default = "default_true")]
    pub moe_renormalize_topk: bool,
    pub inter_dim: usize,
}

/// Save a complete Block-MoE-Res model to disk.
///
/// Creates two files:
/// - `{path}.safetensors` — model weights
/// - `{path}.json` — model configuration
pub fn save_model(model: &CpuBlockAttnResModel, path: &str) -> Result<()> {
    if model.attention != crate::model::linear_attention::AttentionPattern::Full {
        return Err(crate::error::FerrisResError::Unsupported(format!(
            "save_model: {} has no constant-state layer tensors in the safetensors format",
            model.attention.name()
        )));
    }
    let st_path = format!("{}.safetensors", path);
    let json_path = format!("{}.json", path);

    let mut tensors = Vec::new();

    // Embedding
    tensors.push(TensorToWrite {
        name: "embed_tokens".into(),
        shape: vec![model.vocab_size, model.hidden_dim],
        dtype: SafeDtype::BF16,
        data_f32: model.embed_tokens.clone(),
    });

    // LM head
    tensors.push(TensorToWrite {
        name: "lm_head".into(),
        shape: vec![model.hidden_dim, model.vocab_size],
        dtype: SafeDtype::BF16,
        data_f32: model.lm_head.clone(),
    });

    // Final norm
    tensors.push(TensorToWrite {
        name: "final_norm".into(),
        shape: vec![model.hidden_dim],
        dtype: SafeDtype::BF16,
        data_f32: model.final_norm.clone(),
    });

    // Block config
    tensors.push(TensorToWrite {
        name: "block_config.attn_res_proj".into(),
        shape: vec![model.hidden_dim, model.hidden_dim],
        dtype: SafeDtype::BF16,
        data_f32: model.block_config.attn_res_proj.clone(),
    });
    tensors.push(TensorToWrite {
        name: "block_config.attn_res_norm".into(),
        shape: vec![model.hidden_dim],
        dtype: SafeDtype::BF16,
        data_f32: model.block_config.attn_res_norm.clone(),
    });

    // Per-layer weights
    for (i, layer) in model.layers.iter().enumerate() {
        let pfx = format!("layers.{}", i);

        // Attention projections
        tensors.push(TensorToWrite {
            name: format!("{}.q_proj", pfx),
            shape: vec![layer.q_proj.out_features(), layer.q_proj.in_features()],
            dtype: SafeDtype::BF16,
            data_f32: layer.q_proj.weight().to_vec(),
        });
        tensors.push(TensorToWrite {
            name: format!("{}.k_proj", pfx),
            shape: vec![layer.k_proj.out_features(), layer.k_proj.in_features()],
            dtype: SafeDtype::BF16,
            data_f32: layer.k_proj.weight().to_vec(),
        });
        tensors.push(TensorToWrite {
            name: format!("{}.v_proj", pfx),
            shape: vec![layer.v_proj.out_features(), layer.v_proj.in_features()],
            dtype: SafeDtype::BF16,
            data_f32: layer.v_proj.weight().to_vec(),
        });
        tensors.push(TensorToWrite {
            name: format!("{}.out_proj", pfx),
            shape: vec![layer.out_proj.out_features(), layer.out_proj.in_features()],
            dtype: SafeDtype::BF16,
            data_f32: layer.out_proj.weight().to_vec(),
        });

        // Norms
        tensors.push(TensorToWrite {
            name: format!("{}.attn_norm", pfx),
            shape: vec![model.hidden_dim],
            dtype: SafeDtype::BF16,
            data_f32: layer.attn_norm.weight().to_vec(),
        });
        tensors.push(TensorToWrite {
            name: format!("{}.post_attn_norm", pfx),
            shape: vec![layer.post_attn_norm.weight().len()],
            dtype: SafeDtype::BF16,
            data_f32: layer.post_attn_norm.weight().to_vec(),
        });
        tensors.push(TensorToWrite {
            name: format!("{}.pre_ffn_norm", pfx),
            shape: vec![model.hidden_dim],
            dtype: SafeDtype::BF16,
            data_f32: layer.pre_ffn_norm.weight().to_vec(),
        });
        tensors.push(TensorToWrite {
            name: format!("{}.post_ffn_norm", pfx),
            shape: vec![model.hidden_dim],
            dtype: SafeDtype::BF16,
            data_f32: layer.post_ffn_norm.weight().to_vec(),
        });

        // Per-head norms
        tensors.push(TensorToWrite {
            name: format!("{}.q_norm", pfx),
            shape: vec![layer.num_heads, layer.head_dim],
            dtype: SafeDtype::BF16,
            data_f32: layer.q_norm.weight().to_vec(),
        });
        tensors.push(TensorToWrite {
            name: format!("{}.k_norm", pfx),
            shape: vec![layer.num_kv_heads, layer.head_dim],
            dtype: SafeDtype::BF16,
            data_f32: layer.k_norm.weight().to_vec(),
        });

        // MoE or dense FFN
        if let Some(ref moe) = layer.moe {
            // Router
            tensors.push(TensorToWrite {
                name: format!("{}.moe.router", pfx),
                shape: vec![moe.num_experts, model.hidden_dim],
                dtype: SafeDtype::BF16,
                data_f32: moe.gate_weights.clone(),
            });
            // Experts (dequantize from ternary for saving)
            for (e, expert_gate) in moe.expert_gate.iter().enumerate() {
                tensors.push(TensorToWrite {
                    name: format!("{}.moe.expert.{}.gate", pfx, e),
                    shape: vec![moe.intermediate_dim, model.hidden_dim],
                    dtype: SafeDtype::BF16,
                    data_f32: expert_gate.to_fp32(),
                });
            }
            for (e, expert_up) in moe.expert_up.iter().enumerate() {
                tensors.push(TensorToWrite {
                    name: format!("{}.moe.expert.{}.up", pfx, e),
                    shape: vec![moe.intermediate_dim, model.hidden_dim],
                    dtype: SafeDtype::BF16,
                    data_f32: expert_up.to_fp32(),
                });
            }
            for (e, expert_down) in moe.expert_down.iter().enumerate() {
                tensors.push(TensorToWrite {
                    name: format!("{}.moe.expert.{}.down", pfx, e),
                    shape: vec![model.hidden_dim, moe.intermediate_dim],
                    dtype: SafeDtype::BF16,
                    data_f32: expert_down.to_fp32(),
                });
            }
        } else {
            // Dense FFN
            if let Some(ref w) = layer.ffn_gate {
                tensors.push(TensorToWrite {
                    name: format!("{}.ffn_gate", pfx),
                    shape: vec![w.out_features(), w.in_features()],
                    dtype: SafeDtype::BF16,
                    data_f32: w.weight().to_vec(),
                });
            }
            if let Some(ref w) = layer.ffn_up {
                tensors.push(TensorToWrite {
                    name: format!("{}.ffn_up", pfx),
                    shape: vec![w.out_features(), w.in_features()],
                    dtype: SafeDtype::BF16,
                    data_f32: w.weight().to_vec(),
                });
            }
            if let Some(ref w) = layer.ffn_down {
                tensors.push(TensorToWrite {
                    name: format!("{}.ffn_down", pfx),
                    shape: vec![w.out_features(), w.in_features()],
                    dtype: SafeDtype::BF16,
                    data_f32: w.weight().to_vec(),
                });
            }
        }

        // PLE
        if let Some(ref gate) = layer.ple_input_gate {
            tensors.push(TensorToWrite {
                name: format!("{}.ple_gate", pfx),
                shape: vec![gate.out_features(), gate.in_features()],
                dtype: SafeDtype::BF16,
                data_f32: gate.weight().to_vec(),
            });
        }
        if let Some(ref proj) = layer.ple_projection {
            tensors.push(TensorToWrite {
                name: format!("{}.ple_proj", pfx),
                shape: vec![proj.out_features(), proj.in_features()],
                dtype: SafeDtype::BF16,
                data_f32: proj.weight().to_vec(),
            });
        }
        if let Some(ref norm) = layer.ple_post_norm {
            tensors.push(TensorToWrite {
                name: format!("{}.ple_norm", pfx),
                shape: vec![model.hidden_dim],
                dtype: SafeDtype::BF16,
                data_f32: norm.weight().to_vec(),
            });
        }
    }

    // PLE model-level weights
    if let Some(ref proj) = model.ple_model_projection {
        tensors.push(TensorToWrite {
            name: "ple_model_projection".into(),
            shape: vec![
                model.hidden_dim,
                model.hidden_size_per_layer_input * model.num_layers,
            ],
            dtype: SafeDtype::BF16,
            data_f32: proj.clone(),
        });
    }
    if let Some(ref norm) = model.ple_projection_norm {
        tensors.push(TensorToWrite {
            name: "ple_projection_norm".into(),
            shape: vec![model.hidden_size_per_layer_input],
            dtype: SafeDtype::BF16,
            data_f32: norm.clone(),
        });
    }

    if let Some(ref mtp) = model.mtp {
        tensors.push(TensorToWrite {
            name: "mtp.norm".into(),
            shape: vec![mtp.norm_w.len()],
            dtype: SafeDtype::BF16,
            data_f32: mtp.norm_w.clone(),
        });
        tensors.push(TensorToWrite {
            name: "mtp.proj".into(),
            shape: vec![mtp.proj.len() / model.hidden_dim.max(1), model.hidden_dim],
            dtype: SafeDtype::BF16,
            data_f32: mtp.proj.clone(),
        });
    }

    // Write weights
    write_safetensors(Path::new(&st_path), &tensors)?;

    // Write config
    let config = serialize_config(model);
    let config_json = serde_json::to_string_pretty(&config)
        .map_err(|e| FerrisResError::Shape(format!("Failed to serialize config: {}", e)))?;
    std::fs::write(&json_path, config_json)
        .map_err(|e| FerrisResError::Shape(format!("Failed to write config: {}", e)))?;

    tracing::info!(
        event = "checkpoint_saved",
        path = %st_path,
        tensors = tensors.len(),
        "Block-MoE-Res model saved"
    );

    Ok(())
}

/// Load a complete Block-MoE-Res model from disk.
///
/// Reads:
/// - `{path}.safetensors` — model weights
/// - `{path}.json` — model configuration
///
/// The checkpoint's saved loop KV mode is honoured as-is. Use
/// [`load_model_with_kv_sharing`] when the run has its own configured mode and
/// a mismatch must fail.
pub fn load_model(path: &str) -> Result<CpuBlockAttnResModel> {
    load_model_impl(path, None)
}

/// Load a checkpoint and require its saved loop KV mode to match the runtime.
///
/// KV sharing is learned behaviour (`docs/looped-inference-memory.md` §5): a
/// per-visit-trained checkpoint decoded shared, or the reverse, evaluates a
/// different architecture. The mismatch is a named error, like
/// [`FerrisResError::ArchitectureMismatch`].
///
/// The expected mode comes from `--kv-sharing` / `--local-window` on `infer`.
/// The f32 trainer only produces per-visit checkpoints.
pub fn load_model_with_kv_sharing(
    path: &str,
    kv_sharing: KvSharing,
    local_window: usize,
) -> Result<CpuBlockAttnResModel> {
    load_model_impl(path, Some((kv_sharing, local_window)))
}

/// Refuse a packed-MoE checkpoint whose expert tensors are missing or
/// ambiguous instead of silently falling back to the unpacked path.
fn validate_packed_moe_tensors(
    mmap: &crate::model::safetensors::MmapedSafetensors,
    pfx: &str,
    layer_idx: usize,
    num_experts: usize,
) -> Result<()> {
    if num_experts == 0 {
        return Err(FerrisResError::CheckpointTensor(format!(
            "layer {} has use_packed_moe_experts=true but num_experts is 0",
            layer_idx
        )));
    }
    let prefix = format!("{}.moe.expert.", pfx);
    let mut actual: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for name in mmap.tensor_names() {
        if let Some(rest) = name.strip_prefix(&prefix) {
            actual.insert(rest.to_string());
        }
    }
    let mut expected: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for e in 0..num_experts {
        for proj in ["gate", "up", "down"] {
            expected.insert(format!("{}.{}", e, proj));
        }
    }
    let missing: Vec<&String> = expected.difference(&actual).collect();
    if !missing.is_empty() {
        return Err(FerrisResError::CheckpointTensor(format!(
            "layer {} has use_packed_moe_experts=true but tensor(s) are missing: {}",
            layer_idx,
            missing
                .iter()
                .map(|s| format!("'{}{}'", prefix, s))
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    let extra: Vec<&String> = actual.difference(&expected).collect();
    if !extra.is_empty() {
        return Err(FerrisResError::CheckpointTensor(format!(
            "layer {} has use_packed_moe_experts=true but has ambiguous extra expert tensor(s): {}",
            layer_idx,
            extra
                .iter()
                .map(|s| format!("'{}{}'", prefix, s))
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    Ok(())
}

fn load_model_impl(
    path: &str,
    expected_kv: Option<(KvSharing, usize)>,
) -> Result<CpuBlockAttnResModel> {
    use crate::model::cpu_block_attn_res::{BlockConfig, CpuBlockAttnResLayer};
    use crate::model::cpu_linear::{CpuLinear, CpuRmsNorm};
    use crate::model::cpu_moe::CpuMoELayer;
    use crate::model::safetensors::MmapedSafetensors;

    let st_path = format!("{}.safetensors", path);
    let json_path = format!("{}.json", path);

    // Read config
    let config_json = std::fs::read_to_string(&json_path).map_err(|e| {
        FerrisResError::Shape(format!("Failed to read config {}: {}", json_path, e))
    })?;
    let config: BlockMoeResConfig = serde_json::from_str(&config_json)
        .map_err(|e| FerrisResError::Shape(format!("Failed to parse config: {}", e)))?;
    if config.use_eda_router
        && (config.eda_router_hidden == 0 || config.eda_router_state_dim > config.eda_router_hidden)
    {
        return Err(FerrisResError::Shape(format!(
            "invalid EDA router config: hidden={} state_dim={} (need hidden > 0 and state_dim <= hidden)",
            config.eda_router_hidden, config.eda_router_state_dim
        )));
    }

    if let Some(spec) = config.rirope {
        tracing::warn!(
            event = "rirope_spec_not_honoured",
            path = %path,
            rirope_kind = spec.kind.name(),
            block_size = spec.block_size,
            anchor_stride = ?spec.anchor_stride,
            "checkpoint was trained with RiRoPE, but this inference path applies full-causal \
             absolute-position RoPE; generated tokens do not reproduce the trained attention \
             distribution"
        );
    }

    if let Some((expected_mode, expected_window)) = expected_kv {
        let window_differs =
            expected_mode == KvSharing::FirstVisitShared && config.local_window != expected_window;
        if config.kv_sharing != expected_mode || window_differs {
            return Err(FerrisResError::KvSharingMismatch(format!(
                "checkpoint '{}' was saved with kv_sharing={:?}, local_window={}; \
                 this run is configured for kv_sharing={:?}, local_window={}",
                path, config.kv_sharing, config.local_window, expected_mode, expected_window
            )));
        }
    }

    // Mmap safetensors
    let mmap = MmapedSafetensors::open(Path::new(&st_path))
        .map_err(|e| FerrisResError::Shape(format!("Failed to open {}: {:?}", st_path, e)))?;

    // Helper: load tensor as Vec<f32>
    let load = |name: &str| -> Result<Vec<f32>> {
        mmap.get_tensor_f32(name)
            .map_err(|e| FerrisResError::Shape(format!("Tensor '{}' not found: {:?}", name, e)))
    };

    // Helper: try loading a tensor (returns None if not found)
    let try_load = |name: &str| -> Option<Vec<f32>> { mmap.get_tensor_f32(name).ok() };

    // Embedding
    let embed_tokens = load("embed_tokens")?;
    // A tied head has no `lm_head` tensor: the forward pass multiplies by the
    // transposed embedding table directly.
    let lm_head = if config.tie_embeddings {
        Vec::new()
    } else {
        load("lm_head")?
    };
    let final_norm = load("final_norm")?;

    // Block config
    let attn_res_proj = load("block_config.attn_res_proj")?;
    let attn_res_norm = load("block_config.attn_res_norm")?;

    // PLE model-level
    let ple_model_projection = try_load("ple_model_projection");
    let ple_projection_norm = try_load("ple_projection_norm");

    // Per-layer
    let mut layers = Vec::with_capacity(config.num_layers);
    for (i, lc) in config.layer_configs.iter().enumerate() {
        let pfx = format!("layers.{}", i);

        let q_proj = CpuLinear::from_weight(
            load(&format!("{}.q_proj", pfx))?,
            config.hidden_dim,
            config.num_heads * config.head_dim,
        );
        let k_proj = CpuLinear::from_weight(
            load(&format!("{}.k_proj", pfx))?,
            config.hidden_dim,
            config.num_kv_heads * config.head_dim,
        );
        let v_proj = CpuLinear::from_weight(
            load(&format!("{}.v_proj", pfx))?,
            config.hidden_dim,
            config.num_kv_heads * config.head_dim,
        );
        let out_proj = CpuLinear::from_weight(
            load(&format!("{}.out_proj", pfx))?,
            config.num_heads * config.head_dim,
            config.hidden_dim,
        );

        let attn_norm = CpuRmsNorm::from_weight(load(&format!("{}.attn_norm", pfx))?, 1e-6);
        let post_attn_norm =
            CpuRmsNorm::from_weight(load(&format!("{}.post_attn_norm", pfx))?, 1e-6);
        let pre_ffn_norm = CpuRmsNorm::from_weight(load(&format!("{}.pre_ffn_norm", pfx))?, 1e-6);
        let post_ffn_norm = CpuRmsNorm::from_weight(load(&format!("{}.post_ffn_norm", pfx))?, 1e-6);

        let q_norm = CpuRmsNorm::from_weight(load(&format!("{}.q_norm", pfx))?, 1e-6);
        let k_norm = CpuRmsNorm::from_weight(load(&format!("{}.k_norm", pfx))?, 1e-6);
        // v_norm — may not be stored, create default
        let v_norm_data = mmap
            .get_tensor_f32(&format!("{}.v_norm", pfx))
            .unwrap_or_else(|_| vec![1.0f32; config.num_kv_heads * config.head_dim]);
        let v_norm = CpuRmsNorm::from_weight(v_norm_data, 1e-6);

        // MoE or dense FFN
        let moe = if lc.has_moe {
            if config.use_packed_moe_experts {
                validate_packed_moe_tensors(&mmap, &pfx, i, lc.num_experts)?;
            }
            let gate_weights = load(&format!("{}.moe.router", pfx))?;
            let mut expert_gate = Vec::with_capacity(lc.num_experts);
            let mut expert_up = Vec::with_capacity(lc.num_experts);
            let mut expert_down = Vec::with_capacity(lc.num_experts);
            let mut packed_up_fp32: Vec<Vec<f32>> = Vec::new();
            let mut packed_down_fp32: Vec<Vec<f32>> = Vec::new();
            let up_len = lc.inter_dim * config.hidden_dim;
            let down_len = config.hidden_dim * lc.inter_dim;
            for e in 0..lc.num_experts {
                let gate_name = format!("{}.moe.expert.{}.gate", pfx, e);
                let up_name = format!("{}.moe.expert.{}.up", pfx, e);
                let down_name = format!("{}.moe.expert.{}.down", pfx, e);
                let load_moe = |name: &str| -> Result<Vec<f32>> {
                    mmap.get_tensor_f32(name).map_err(|err| {
                        FerrisResError::CheckpointTensor(format!(
                            "layer {} tensor '{}' not found: {:?}",
                            i, name, err
                        ))
                    })
                };
                let gate_fp32: Vec<f32> = if config.use_packed_moe_experts {
                    load_moe(&gate_name)?
                } else {
                    load(&gate_name)?
                };
                let up_fp32: Vec<f32> = if config.use_packed_moe_experts {
                    load_moe(&up_name)?
                } else {
                    load(&up_name)?
                };
                let down_fp32: Vec<f32> = if config.use_packed_moe_experts {
                    load_moe(&down_name)?
                } else {
                    load(&down_name)?
                };
                if config.use_packed_moe_experts {
                    if gate_fp32.len() != up_len {
                        return Err(FerrisResError::CheckpointTensor(format!(
                            "tensor '{}' has {} elements, expected {}",
                            gate_name,
                            gate_fp32.len(),
                            up_len
                        )));
                    }
                    if up_fp32.len() != up_len {
                        return Err(FerrisResError::CheckpointTensor(format!(
                            "tensor '{}' has {} elements, expected {}",
                            up_name,
                            up_fp32.len(),
                            up_len
                        )));
                    }
                    if down_fp32.len() != down_len {
                        return Err(FerrisResError::CheckpointTensor(format!(
                            "tensor '{}' has {} elements, expected {}",
                            down_name,
                            down_fp32.len(),
                            down_len
                        )));
                    }
                    packed_up_fp32.push(up_fp32.clone());
                    packed_down_fp32.push(down_fp32.clone());
                }
                expert_gate.push(crate::model::cpu_moe::TernaryExpert::from_fp32(
                    &gate_fp32,
                    lc.inter_dim,
                    config.hidden_dim,
                ));
                expert_up.push(crate::model::cpu_moe::TernaryExpert::from_fp32(
                    &up_fp32,
                    lc.inter_dim,
                    config.hidden_dim,
                ));
                expert_down.push(crate::model::cpu_moe::TernaryExpert::from_fp32(
                    &down_fp32,
                    config.hidden_dim,
                    lc.inter_dim,
                ));
            }
            let packed_experts = if config.use_packed_moe_experts {
                Some(crate::model::moe_packed::PackedMoEExperts::from_fp32(
                    &packed_up_fp32,
                    &packed_down_fp32,
                    config.hidden_dim,
                    lc.inter_dim,
                    crate::model::ternary::DEFAULT_BLOCK_SIZE,
                ))
            } else {
                None
            };
            Some(CpuMoELayer {
                gate_weights,
                expert_gate,
                expert_up,
                expert_down,
                num_experts: lc.num_experts,
                top_k: lc.top_k,
                renormalize_topk: lc.moe_renormalize_topk,
                intermediate_dim: lc.inter_dim,
                hidden_dim: config.hidden_dim,
                use_gelu: lc.use_gelu,
                packed_experts,
                skip_bias: config.moe_skip_expert.then_some(config.moe_skip_bias),
                eda_router: if config.use_eda_router {
                    let mut cfg = crate::model::eda_router::EdaRouterConfig::new(
                        config.hidden_dim,
                        config.eda_router_hidden.max(config.eda_router_state_dim),
                        config.eda_router_state_dim,
                        lc.num_experts,
                    );
                    cfg.enabled = true;
                    cfg.router_states_scale = config.router_states_scale;
                    Some(std::sync::Mutex::new(
                        crate::model::eda_router::EdaRouter::new(cfg),
                    ))
                } else {
                    None
                },
            })
        } else {
            None
        };

        let ffn_gate = if !lc.has_moe {
            try_load(&format!("{}.ffn_gate", pfx))
                .map(|w| CpuLinear::from_weight(w, config.hidden_dim, lc.inter_dim))
        } else {
            None
        };
        let ffn_up = if !lc.has_moe {
            try_load(&format!("{}.ffn_up", pfx))
                .map(|w| CpuLinear::from_weight(w, config.hidden_dim, lc.inter_dim))
        } else {
            None
        };
        let ffn_down = if !lc.has_moe {
            try_load(&format!("{}.ffn_down", pfx))
                .map(|w| CpuLinear::from_weight(w, lc.inter_dim, config.hidden_dim))
        } else {
            None
        };

        // PLE
        let ple_input_gate = try_load(&format!("{}.ple_gate", pfx)).map(|w| {
            CpuLinear::from_weight(w, config.hidden_dim, config.hidden_size_per_layer_input)
        });
        let ple_projection = try_load(&format!("{}.ple_proj", pfx)).map(|w| {
            CpuLinear::from_weight(w, config.hidden_size_per_layer_input, config.hidden_dim)
        });
        let ple_post_norm =
            try_load(&format!("{}.ple_norm", pfx)).map(|w| CpuRmsNorm::from_weight(w, 1e-6));

        layers.push(CpuBlockAttnResLayer {
            layer_number: i,
            hidden_dim: config.hidden_dim,
            num_heads: config.num_heads,
            num_kv_heads: config.num_kv_heads,
            head_dim: config.head_dim,
            intermediate_dim: lc.inter_dim,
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
            layer_scalar: lc.layer_scalar,
            ple_input_gate,
            ple_projection,
            ple_post_norm,
            rope_theta: lc.rope_theta,
            partial_rotary_factor: lc.partial_rotary_factor,
            use_gelu: lc.use_gelu,
            kv_shared: lc.kv_shared,
        });
    }

    let mtp = if config.mtp_present {
        let norm_w = load("mtp.norm")?;
        let proj = load("mtp.proj")?;
        Some(crate::model::cpu_block_attn_res::MtpHead {
            norm_w,
            proj,
            loss_weight: config.mtp_loss_weight.unwrap_or(0.0),
        })
    } else {
        // A config that forgot to set the flag must not silently drop the
        // head: presence of either tensor is enough to load it.
        match (try_load("mtp.norm"), try_load("mtp.proj")) {
            (Some(norm_w), Some(proj)) => Some(crate::model::cpu_block_attn_res::MtpHead {
                norm_w,
                proj,
                loss_weight: config.mtp_loss_weight.unwrap_or(0.0),
            }),
            _ => None,
        }
    };

    crate::model::cpu_block_attn_res::validate_loop_groups(
        &config.loop_groups,
        config.num_layers,
        config.visits,
    )?;

    let model = CpuBlockAttnResModel {
        halting: config.halting.clone(),
        halting_head: config.halting_head.clone(),
        embed_tokens,
        lm_head,
        final_norm,
        hidden_dim: config.hidden_dim,
        vocab_size: config.vocab_size,
        num_layers: config.num_layers,
        visits: config.visits.max(1),
        loop_groups: config.loop_groups.clone(),
        attention: crate::model::linear_attention::AttentionPattern::Full,
        kv_sharing: config.kv_sharing,
        local_window: config.local_window,
        final_logit_softcapping: config.final_logit_softcapping,
        hidden_size_per_layer_input: config.hidden_size_per_layer_input,
        num_kv_shared_layers: config.num_kv_shared_layers,
        block_config: BlockConfig {
            num_blocks: config.num_blocks,
            layers_per_block: config.layers_per_block,
            boundary_layers: config.boundary_layers,
            attn_res_proj,
            attn_res_norm,
        },
        layers,
        ple_model_projection,
        ple_projection_norm,
        embed_tokens_per_layer: None,
        lora_manager: None,
        mtp,
    };

    tracing::info!(
        event = "checkpoint_loaded",
        path = %st_path,
        layers = model.num_layers,
        "Block-MoE-Res model loaded"
    );

    Ok(model)
}

/// Extract serializable config from model.
fn serialize_config(model: &CpuBlockAttnResModel) -> BlockMoeResConfig {
    let layer_configs: Vec<LayerConfig> = model
        .layers
        .iter()
        .map(|layer| LayerConfig {
            use_gelu: layer.use_gelu,
            kv_shared: layer.kv_shared,
            is_full_attention: layer.head_dim != model.hidden_dim / layer.num_heads,
            rope_theta: layer.rope_theta,
            partial_rotary_factor: layer.partial_rotary_factor,
            layer_scalar: layer.layer_scalar,
            has_ple: layer.ple_input_gate.is_some(),
            has_moe: layer.moe.is_some(),
            num_experts: layer.moe.as_ref().map(|m| m.num_experts).unwrap_or(0),
            top_k: layer.moe.as_ref().map(|m| m.top_k).unwrap_or(0),
            moe_renormalize_topk: layer
                .moe
                .as_ref()
                .map(|m| m.renormalize_topk)
                .unwrap_or(true),
            inter_dim: layer
                .moe
                .as_ref()
                .map(|m| m.intermediate_dim)
                .or(layer.ffn_gate.as_ref().map(|g| g.out_features()))
                .unwrap_or(0),
        })
        .collect();

    BlockMoeResConfig {
        hidden_dim: model.hidden_dim,
        vocab_size: model.vocab_size,
        num_layers: model.num_layers,
        num_heads: model.layers.first().map(|l| l.num_heads).unwrap_or(8),
        num_kv_heads: model.layers.first().map(|l| l.num_kv_heads).unwrap_or(1),
        head_dim: model.layers.first().map(|l| l.head_dim).unwrap_or(0),
        final_logit_softcapping: model.final_logit_softcapping,
        hidden_size_per_layer_input: model.hidden_size_per_layer_input,
        num_kv_shared_layers: model.num_kv_shared_layers,
        num_blocks: model.block_config.num_blocks,
        layers_per_block: model.block_config.layers_per_block,
        boundary_layers: model.block_config.boundary_layers.clone(),
        visits: model.visits,
        loop_groups: model.loop_groups.clone(),
        kv_sharing: model.kv_sharing,
        local_window: model.local_window,
        // The CPU model has no reindexed decode, so it cannot have been trained
        // with RiRoPE. Export writes this field directly from the training
        // checkpoint; save_model never invents a spec.
        rirope: None,
        tie_embeddings: model.lm_head.is_empty(),
        mtp_present: model.mtp.is_some(),
        mtp_loss_weight: model.mtp.as_ref().map(|m| m.loss_weight),
        use_packed_moe_experts: model
            .layers
            .iter()
            .any(|l| l.moe.as_ref().is_some_and(|m| m.packed_experts.is_some())),
        moe_skip_expert: model
            .layers
            .iter()
            .any(|l| l.moe.as_ref().is_some_and(|m| m.skip_bias.is_some())),
        moe_skip_bias: model
            .layers
            .iter()
            .find_map(|l| l.moe.as_ref().and_then(|m| m.skip_bias))
            .unwrap_or(0.0),
        use_eda_router: model
            .layers
            .iter()
            .any(|l| l.moe.as_ref().is_some_and(|m| m.eda_router.is_some())),
        eda_router_hidden: model
            .layers
            .iter()
            .find_map(|l| {
                l.moe.as_ref().and_then(|m| {
                    m.eda_router
                        .as_ref()
                        .map(|r| r.lock().unwrap().config.router_hidden)
                })
            })
            .unwrap_or(0),
        eda_router_state_dim: model
            .layers
            .iter()
            .find_map(|l| {
                l.moe.as_ref().and_then(|m| {
                    m.eda_router
                        .as_ref()
                        .map(|r| r.lock().unwrap().config.state_dim)
                })
            })
            .unwrap_or(0),
        router_states_scale: model
            .layers
            .iter()
            .find_map(|l| {
                l.moe.as_ref().and_then(|m| {
                    m.eda_router
                        .as_ref()
                        .map(|r| r.lock().unwrap().config.router_states_scale)
                })
            })
            .unwrap_or(1.0),
        tokenizer: None,
        tokenizer_version: None,
        tokenizer_sha256: None,
        special_tokens: BTreeMap::new(),
        halting: model.halting.clone(),
        halting_head: model.halting_head.clone(),
        layer_configs,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_config_serde_roundtrip() {
        use super::*;
        let config = BlockMoeResConfig {
            hidden_dim: 1536,
            vocab_size: 262144,
            num_layers: 35,
            num_heads: 8,
            num_kv_heads: 1,
            head_dim: 256,
            final_logit_softcapping: Some(30.0),
            hidden_size_per_layer_input: 256,
            num_kv_shared_layers: 20,
            num_blocks: 7,
            layers_per_block: 5,
            boundary_layers: vec![4, 9, 14, 19, 24, 29, 34],
            visits: 1,
            loop_groups: Vec::new(),
            kv_sharing: KvSharing::PerVisit,
            local_window: 0,
            rirope: None,
            tie_embeddings: false,
            mtp_present: false,
            mtp_loss_weight: None,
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
            halting: None,
            halting_head: None,
            layer_configs: vec![],
        };
        let json = serde_json::to_string(&config).unwrap();
        let recovered: BlockMoeResConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(recovered.hidden_dim, 1536);
        assert_eq!(recovered.boundary_layers.len(), 7);
    }

    /// Halting config and head survive a config round trip, and a config
    /// written before the fields existed still loads with halting disabled.
    #[test]
    fn test_halting_config_roundtrip_and_serde_defaults() {
        use super::*;
        use crate::model::halting::{HaltingConfig, HaltingHead};

        let mut config: BlockMoeResConfig = serde_json::from_str(
            &serde_json::json!({
                "hidden_dim": 8,
                "vocab_size": 16,
                "num_layers": 1,
                "num_heads": 2,
                "num_kv_heads": 1,
                "head_dim": 4,
                "final_logit_softcapping": null,
                "hidden_size_per_layer_input": 0,
                "num_kv_shared_layers": 0,
                "num_blocks": 1,
                "layers_per_block": 1,
                "boundary_layers": [],
                "layer_configs": [],
            })
            .to_string(),
        )
        .unwrap();
        // No fields: defaults are "halting disabled".
        assert!(config.halting.is_none());
        assert!(config.halting_head.is_none());

        config.halting = Some(HaltingConfig {
            max_visits: 3,
            threshold: 0.75,
            ponder_weight: 0.02,
            min_visits: 2,
        });
        config.halting_head = Some(HaltingHead {
            weight: vec![0.1, -0.2, 0.3, 0.0],
            bias: 0.5,
        });
        let json = serde_json::to_string(&config).unwrap();
        let recovered: BlockMoeResConfig = serde_json::from_str(&json).unwrap();
        let halting = recovered.halting.expect("halting config survives");
        assert_eq!(halting.max_visits, 3);
        assert_eq!(halting.threshold, 0.75);
        assert_eq!(halting.min_visits, 2);
        let head = recovered.halting_head.expect("halting head survives");
        assert_eq!(head.weight, vec![0.1, -0.2, 0.3, 0.0]);
        assert_eq!(head.bias, 0.5);
    }
}
