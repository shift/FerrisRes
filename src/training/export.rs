//! Export an `FRTRAIN1` training checkpoint to an inference-ready model.
//!
//! `train` writes a flat f32 checkpoint ([`super::train_loop`]) whose tensor
//! names are the trainer's internal layout (`embed`, `layer0.q`, ...). The CPU
//! Block AttnRes loader reads the safetensors + JSON convention defined in
//! [`crate::model::checkpoint`] (`embed_tokens`, `layers.0.q_proj`, ...).
//!
//! This module is the bridge. It reads the checkpoint, maps every tensor by
//! name and shape, and writes:
//!
//! - `<output>.safetensors` — f32 tensors in the `load_model` convention
//! - `<output>.json` — [`BlockMoeResConfig`] in the `load_model` convention
//!
//! # Why f32 and not bf16
//!
//! [`crate::model::checkpoint::save_model`] writes bf16, which is the right
//! choice for shipping a large model. An export of a reference checkpoint must
//! be lossless instead: the round-trip test compares tensors exactly, so this
//! path writes `F32`. The naming and config conventions are the same.
//!
//! # Explicit differences from the trainer
//!
//! # Linear weight orientation
//!
//! The trainer stores a linear weight as `[in_features, out_features]` and
//! computes `y[o] = sum_i x[i] * W[i, o]`. [`CpuLinear`] stores
//! `[out_features, in_features]` and quantises that layout. Export therefore
//! transposes every `CpuLinear` weight (Q/K/V/O, dense FFN and MoE experts).
//! The embedding table, the LM head (`[hidden, vocab]` for the loader's
//! `matmul`) and the router (`[hidden, experts]`) are already in loader order
//! and are copied as-is.
//!
//! - `F32Model` has a single per-head Q/K norm of length `head_dim`; the CPU
//!   loader applies the first `head_dim` weights of each head, so the tensor is
//!   copied as-is (not broadcast and not dropped).
//! - `F32Model` has `layer_scalar` as a tensor; [`BlockMoeResConfig`] carries
//!   it per layer, so it is written to the config and not to the weights.
//! - The CPU loader requires `block_config.attn_res_proj`, which the reference
//!   trainer does not train and never reads. It is written as the identity so
//!   the loader has a valid tensor; it is counted as a synthetic tensor.
//! - The CPU loader hardcodes RMSNorm `eps = 1e-6`. A checkpoint with another
//!   `eps` cannot be represented, so export refuses with a named error instead
//!   of silently changing the maths.
//! - The CPU loader applies full-causal RoPE over absolute positions and has no
//!   block-local reindexed decode. A RiRoPE-trained checkpoint is therefore
//!   refused by default; `--allow-attention-mismatch` writes the weights and
//!   records the full spec, with a warning that generation will not reproduce
//!   the trained attention distribution.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::error::{FerrisResError, Result};
use crate::model::checkpoint::{BlockMoeResConfig, LayerConfig, RiRopeConfig, RiRopeKind};
use crate::model::halting::{HaltingConfig, HaltingHead};
use crate::model::safetensors::{write_safetensors, SafeDtype, TensorToWrite};
use crate::training::f32_trainer::{F32BlockConfig, F32Config};
use crate::training::rirope::{ReindexKind, RopeReindexSpec};
use crate::training::ternary::Precision;

const CHECKPOINT_MAGIC: &[u8; 8] = b"FRTRAIN1";
const CHECKPOINT_VERSION: u32 = 10;
/// The CPU Block AttnRes loader constructs every `CpuRmsNorm` with this value.
const CPU_RMS_EPS: f32 = 1e-6;

/// A parsed `FRTRAIN1` checkpoint. The Adam state is deliberately not kept:
/// export is an inference operation.
#[derive(Debug, Clone)]
pub struct TrainedCheckpoint {
    pub step: u64,
    /// Precision recorded in the checkpoint header (v2+; v1 is `F32`). The
    /// stored tensors are always the f32 master weights.
    pub precision: Precision,
    pub config: F32Config,
    pub block_config: F32BlockConfig,
    /// Auxiliary MTP loss weight when the checkpoint carries `mtp.norm`/`mtp.proj`.
    pub mtp_loss_weight: Option<f32>,
    /// RiRoPE reindexing spec recorded in a version 6 checkpoint. `None` means
    /// the model was trained with standard absolute-position RoPE.
    pub rirope: Option<RopeReindexSpec>,
    /// Adaptive-halting configuration recorded in a version 8 checkpoint.
    pub halting: Option<HaltingConfig>,
    /// Adaptive-halting head rebuilt from the checkpoint's `halting_head.*`
    /// tensors when [`Self::halting`] is set.
    pub halting_head: Option<HaltingHead>,
    /// Per-group loop scope recorded in a version 10 checkpoint. Empty means
    /// the whole-stack `config.visits` loop.
    pub loop_groups: Vec<crate::model::cpu_block_attn_res::LoopGroup>,
    /// Tensors in the checkpoint's declared order, with flat f32 data.
    pub tensors: Vec<(String, Vec<f32>)>,
}

/// Export policy for an attention spec the inference path cannot honour.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExportOptions {
    /// Write the checkpoint anyway when it was trained with RiRoPE. The spec is
    /// still recorded in the config, but the CPU inference path applies
    /// full-causal absolute-position RoPE, so sampling will not reproduce the
    /// trained attention distribution. Off by default: export refuses.
    pub allow_attention_mismatch: bool,
}

/// What one export wrote. Serialized as the CLI's JSON summary.
#[derive(Debug, Clone, Serialize)]
pub struct ExportReport {
    pub checkpoint: PathBuf,
    pub safetensors_path: PathBuf,
    pub config_path: PathBuf,
    pub step: u64,
    /// Tensors written, including the synthetic `block_config.attn_res_proj`.
    pub tensor_count: usize,
    /// Scalar values written, including the synthetic identity.
    pub parameter_count: usize,
    /// Tensors read from the `FRTRAIN1` checkpoint.
    pub checkpoint_tensor_count: usize,
    /// Scalar values read from the `FRTRAIN1` checkpoint.
    pub checkpoint_parameter_count: usize,
    pub bytes_written: u64,
}

/// Read an `FRTRAIN1` checkpoint without touching the trainer.
///
/// The tensor order and lengths are derived from the config, then checked
/// against the file. The trailing Adam state is ignored.
pub fn read_checkpoint(path: &Path) -> Result<TrainedCheckpoint> {
    let file = File::open(path)
        .map_err(|e| export_error("checkpoint_open", format!("{}: {}", path.display(), e)))?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != CHECKPOINT_MAGIC {
        return Err(export_error(
            "checkpoint_magic",
            format!("{} is not a FerrisRes FRTRAIN1 checkpoint", path.display()),
        ));
    }
    let version = read_u32(&mut r)?;
    if !(1..=CHECKPOINT_VERSION).contains(&version) {
        return Err(export_error(
            "checkpoint_version",
            format!(
                "version {} is not supported (expected 1, 2 or {})",
                version, CHECKPOINT_VERSION
            ),
        ));
    }
    let step = read_u64(&mut r)?;
    let precision = if version >= 2 {
        let code = read_u32(&mut r)?;
        Precision::from_code(code).ok_or_else(|| {
            export_error(
                "checkpoint_precision",
                format!("unknown precision code {}", code),
            )
        })?
    } else {
        Precision::F32
    };
    if version >= 3 {
        // stored layers, visits, experts, tie_embeddings; the config repeats
        // them and is checked below by the layout.
        let _stored_layers = read_u64(&mut r)?;
        let _visits = read_u64(&mut r)?;
        let _experts = read_u64(&mut r)?;
        let _tied = read_u32(&mut r)?;
    }
    // Version 4 header carries the attention pattern, which read_config also
    // reads. Nothing here needs it; export refuses hybrid models below.
    if version >= 4 {
        let code = read_u32(&mut r)?;
        if crate::model::linear_attention::AttentionPattern::from_code(code).is_none() {
            return Err(export_error(
                "checkpoint_attention",
                format!("unknown attention code {code}"),
            ));
        }
    }
    let config = read_config(&mut r, version)?;
    if config.attention != crate::model::linear_attention::AttentionPattern::Full {
        return Err(export_error(
            "hybrid_attention_not_exportable",
            format!(
                "{} is a training-side architecture; the CPU inference checkpoint has no constant-state linear layers",
                config.attention.name()
            ),
        ));
    }
    let block_config = F32BlockConfig {
        num_blocks: read_u64(&mut r)? as usize,
        layers_per_block: read_u64(&mut r)? as usize,
        boundary_layers: {
            let n = read_u64(&mut r)? as usize;
            let mut boundaries = Vec::with_capacity(n);
            for _ in 0..n {
                boundaries.push(read_u64(&mut r)? as usize);
            }
            boundaries
        },
    };

    // Version 6 feature block: MTP presence + loss weight and the RiRoPE
    // spec. The MTP tensors follow the normal tensor section; this header is
    // what tells the layout to expect them.
    let mut mtp_loss_weight = None;
    let mut rirope = None;
    if version >= 6 {
        match read_u32(&mut r)? {
            0 => {}
            1 => {
                mtp_loss_weight = Some(read_f32(&mut r)?);
            }
            other => {
                return Err(export_error(
                    "checkpoint_mtp_presence",
                    format!("invalid MTP presence {other}"),
                ))
            }
        }
        match read_u32(&mut r)? {
            0 => {}
            1 => {
                let code = read_u32(&mut r)?;
                let kind = ReindexKind::from_code(code).ok_or_else(|| {
                    export_error(
                        "checkpoint_rirope_kind",
                        format!("unknown RiRoPE kind code {code}"),
                    )
                })?;
                let block_size = read_u64(&mut r)? as usize;
                if block_size == 0 {
                    return Err(export_error(
                        "checkpoint_rirope_block_size",
                        "RiRoPE block size must be positive".into(),
                    ));
                }
                let anchor_stride = match read_u32(&mut r)? {
                    0 => None,
                    1 => {
                        let stride = read_u64(&mut r)? as usize;
                        if stride == 0 {
                            return Err(export_error(
                                "checkpoint_rirope_anchor",
                                "RiRoPE anchor stride must be positive".into(),
                            ));
                        }
                        Some(stride)
                    }
                    other => {
                        return Err(export_error(
                            "checkpoint_rirope_anchor",
                            format!("invalid RiRoPE anchor presence {other}"),
                        ))
                    }
                };
                rirope = Some(RopeReindexSpec {
                    kind,
                    block_size,
                    anchor_stride,
                });
            }
            other => {
                return Err(export_error(
                    "checkpoint_rirope_presence",
                    format!("invalid RiRoPE presence {other}"),
                ))
            }
        }
    }
    let halting = if version >= 8 {
        match read_u32(&mut r)? {
            0 => None,
            1 => Some(HaltingConfig {
                max_visits: read_u64(&mut r)? as usize,
                threshold: read_f32(&mut r)?,
                ponder_weight: read_f32(&mut r)?,
                min_visits: read_u64(&mut r)? as usize,
            }),
            other => {
                return Err(export_error(
                    "checkpoint_halting_presence",
                    format!("invalid halting presence {other}"),
                ))
            }
        }
    } else {
        None
    };

    // Version 9 stores the latent/Adam dtypes; version 10 appends the loop
    // groups. Both blocks sit between the halting block and the tensor count.
    let latent_bf16 = if version >= 9 {
        let latent = read_u32(&mut r)? == 1;
        let _adam_int8 = read_u32(&mut r)? == 1;
        latent
    } else {
        false
    };
    let loop_groups = if version >= 10 {
        let count = read_u32(&mut r)? as usize;
        let mut groups = Vec::with_capacity(count);
        for _ in 0..count {
            let start = read_u64(&mut r)? as usize;
            let end = read_u64(&mut r)? as usize;
            let visits = read_u64(&mut r)? as usize;
            let step_embedding = read_u32(&mut r)? != 0;
            let exit = read_u32(&mut r)? != 0;
            groups.push(crate::model::cpu_block_attn_res::LoopGroup {
                start,
                end,
                visits,
                step_embedding,
                exit,
            });
        }
        groups
    } else {
        Vec::new()
    };
    crate::model::cpu_block_attn_res::validate_loop_groups(
        &loop_groups,
        config.num_layers,
        config.visits,
    )?;

    let mut layout = tensor_layout(&config);
    if mtp_loss_weight.is_some() {
        layout.push(("mtp.norm".to_string(), 2 * config.hidden));
        layout.push(("mtp.proj".to_string(), 2 * config.hidden * config.hidden));
    }
    if halting.is_some() {
        layout.push(("halting_head.weight".to_string(), config.hidden));
        layout.push(("halting_head.bias".to_string(), 1));
    }
    let tensor_count = read_u64(&mut r)? as usize;
    if tensor_count != layout.len() {
        return Err(export_error(
            "checkpoint_tensor_count",
            format!(
                "checkpoint has {} tensors, config implies {}",
                tensor_count,
                layout.len()
            ),
        ));
    }

    let mut halting_weight: Option<Vec<f32>> = None;
    let mut halting_bias: Option<f32> = None;
    let mut tensors = Vec::with_capacity(tensor_count);
    for (expected_name, expected_len) in layout {
        let name_len = read_u64(&mut r)? as usize;
        let mut name = vec![0u8; name_len];
        r.read_exact(&mut name)?;
        let name = String::from_utf8(name)
            .map_err(|_| export_error("checkpoint_name", "tensor name is not UTF-8".into()))?;
        if name != expected_name {
            return Err(export_error(
                "checkpoint_tensor_name",
                format!("expected `{}`, found `{}`", expected_name, name),
            ));
        }
        let len = read_u64(&mut r)? as usize;
        if len != expected_len {
            return Err(export_error(
                "checkpoint_tensor_length",
                format!(
                    "`{}` has {} elements, config implies {}",
                    name, len, expected_len
                ),
            ));
        }
        let mut values = vec![0.0f32; len];
        if latent_bf16 {
            let count = read_u64(&mut r)? as usize;
            if count != len {
                return Err(export_error(
                    "checkpoint_tensor_length",
                    format!("`{}` has {} elements, config implies {}", name, len, count),
                ));
            }
            let mut buf = vec![0u8; len * 2];
            r.read_exact(&mut buf)?;
            for (i, value) in values.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]) as u32;
                *value = f32::from_bits(bits << 16);
            }
        } else {
            for value in values.iter_mut() {
                *value = read_f32(&mut r)?;
            }
        }
        if name == "halting_head.weight" {
            halting_weight = Some(values.clone());
        } else if name == "halting_head.bias" {
            halting_bias = values.first().copied();
            if halting_bias.is_none() {
                return Err(export_error(
                    "checkpoint_halting_bias",
                    "halting_head.bias must have one element".into(),
                ));
            }
        }
        tensors.push((name, values));
    }

    let halting_head = match (&halting, halting_weight, halting_bias) {
        (Some(_), Some(weight), Some(bias)) => Some(HaltingHead { weight, bias }),
        (Some(_), _, _) => {
            return Err(export_error(
                "checkpoint_halting_head",
                "halting checkpoint is missing its halting_head tensors".into(),
            ))
        }
        _ => None,
    };

    Ok(TrainedCheckpoint {
        step,
        precision,
        config,
        block_config,
        mtp_loss_weight,
        rirope,
        halting,
        halting_head,
        loop_groups,
        tensors,
    })
}

/// Map an `FRTRAIN1` checkpoint into the `load_model` tensor set and config.
///
/// Shared by the safetensors writer and the GGUF writer so both apply the same
/// orientation rules, synthetic identity `attn_res_proj`, tied-head handling
/// and validation.
pub(crate) fn build_export_tensors(
    checkpoint: &TrainedCheckpoint,
) -> Result<(BlockMoeResConfig, Vec<TensorToWrite>)> {
    validate_mapping(checkpoint)?;
    let cfg = &checkpoint.config;
    let mut by_name: HashMap<&str, &[f32]> = HashMap::with_capacity(checkpoint.tensors.len());
    for (name, values) in &checkpoint.tensors {
        if by_name.insert(name.as_str(), values.as_slice()).is_some() {
            return Err(export_error(
                "checkpoint_duplicate_tensor",
                format!("`{}` appears more than once", name),
            ));
        }
    }

    let take = |name: &str| -> Result<&[f32]> {
        by_name.get(name).copied().ok_or_else(|| {
            export_error(
                "checkpoint_missing_tensor",
                format!("`{}` is missing", name),
            )
        })
    };

    let mut consumed: HashSet<String> = HashSet::new();
    let mut tensors: Vec<TensorToWrite> = Vec::new();

    let mut push = |name: String, shape: Vec<usize>, data: &[f32]| -> Result<()> {
        let expected: usize = shape.iter().product();
        if data.len() != expected {
            return Err(export_error(
                "tensor_shape_mismatch",
                format!(
                    "`{}` has {} elements but shape {:?} needs {}",
                    name,
                    data.len(),
                    shape,
                    expected
                ),
            ));
        }
        tensors.push(TensorToWrite {
            name,
            shape,
            dtype: SafeDtype::F32,
            data_f32: data.to_vec(),
        });
        Ok(())
    };

    // Embedding, LM head and final norm. A tied checkpoint has no `lm_head`
    // tensor; the loader derives `h @ embed^T` from this table.
    consumed.insert("embed".to_string());
    push(
        "embed_tokens".into(),
        vec![cfg.vocab, cfg.hidden],
        take("embed")?,
    )?;
    if !cfg.tie_embeddings {
        consumed.insert("lm_head".to_string());
        push(
            "lm_head".into(),
            vec![cfg.hidden, cfg.vocab],
            take("lm_head")?,
        )?;
    }
    consumed.insert("final_norm".to_string());
    push("final_norm".into(), vec![cfg.hidden], take("final_norm")?)?;

    // Inter-block attention norm; the projection is not trained and not read.
    consumed.insert("attn_res_norm".to_string());
    push(
        "block_config.attn_res_norm".into(),
        vec![cfg.hidden],
        take("attn_res_norm")?,
    )?;
    let mut identity = vec![0.0f32; cfg.hidden * cfg.hidden];
    for i in 0..cfg.hidden {
        identity[i * cfg.hidden + i] = 1.0;
    }
    push(
        "block_config.attn_res_proj".into(),
        vec![cfg.hidden, cfg.hidden],
        &identity,
    )?;

    // Optional native MTP head. The trainer stores the projection as
    // `[2h, h]` (row-major `[in, out]`), which is exactly what the inference
    // side consumes, so no transpose is needed.
    if checkpoint.mtp_loss_weight.is_some() {
        consumed.insert("mtp.norm".to_string());
        push("mtp.norm".into(), vec![2 * cfg.hidden], take("mtp.norm")?)?;
        consumed.insert("mtp.proj".to_string());
        push(
            "mtp.proj".into(),
            vec![2 * cfg.hidden, cfg.hidden],
            take("mtp.proj")?,
        )?;
    }

    // Adaptive-halting head. The inference loader carries the head in the
    // config JSON next to the halting configuration, so these trainer
    // tensors are consumed here and written by `build_config` rather than
    // into the safetensors file.
    if checkpoint.halting_head.is_some() {
        consumed.insert("halting_head.weight".to_string());
        consumed.insert("halting_head.bias".to_string());
    }

    // Per-layer weights. Every linear weight is `[in_features, out_features]`
    // in the trainer and in `CpuLinear::from_weight`.
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    for layer in 0..cfg.num_layers {
        let pfx = format!("layers.{}", layer);
        let src = |suffix: &str| format!("layer{}.{}", layer, suffix);

        // Norms are `[hidden]`/`[head_dim]` in both layouts.
        for (suffix, dst, shape) in [
            ("attn_norm", "attn_norm", vec![cfg.hidden]),
            ("q_norm", "q_norm", vec![cfg.head_dim]),
            ("k_norm", "k_norm", vec![cfg.head_dim]),
            ("post_attn_norm", "post_attn_norm", vec![cfg.hidden]),
            ("pre_ffn_norm", "pre_ffn_norm", vec![cfg.hidden]),
            ("post_ffn_norm", "post_ffn_norm", vec![cfg.hidden]),
        ] {
            let name = src(suffix);
            consumed.insert(name.clone());
            push(format!("{}.{}", pfx, dst), shape, take(&name)?)?;
        }

        // `CpuLinear` stores `[out, in]`; the trainer stores `[in, out]`.
        for (suffix, dst, in_dim, out_dim) in [
            ("q", "q_proj", cfg.hidden, q_dim),
            ("k", "k_proj", cfg.hidden, kv_dim),
            ("v", "v_proj", cfg.hidden, kv_dim),
            ("o", "out_proj", q_dim, cfg.hidden),
        ] {
            let name = src(suffix);
            consumed.insert(name.clone());
            push_transposed(
                &mut push,
                &format!("{}.{}", pfx, dst),
                take(&name)?,
                in_dim,
                out_dim,
            )?;
        }

        if cfg.experts > 1 {
            // Router stays `[hidden, experts]`: the loader's `matmul` consumes
            // it in the same orientation the trainer trains it in.
            let router = src("router");
            consumed.insert(router.clone());
            push(
                format!("{}.moe.router", pfx),
                vec![cfg.hidden, cfg.experts],
                take(&router)?,
            )?;
            for e in 0..cfg.experts {
                let expert_src = |suffix: &str| {
                    if e == 0 {
                        src(suffix)
                    } else {
                        format!("layer{}.expert{}.{}", layer, e, suffix)
                    }
                };
                for (suffix, dst, in_dim, out_dim) in [
                    ("gate", "gate", cfg.hidden, cfg.intermediate),
                    ("up", "up", cfg.hidden, cfg.intermediate),
                    ("down", "down", cfg.intermediate, cfg.hidden),
                ] {
                    let name = expert_src(suffix);
                    consumed.insert(name.clone());
                    push_transposed(
                        &mut push,
                        &format!("{}.moe.expert.{}.{}", pfx, e, dst),
                        take(&name)?,
                        in_dim,
                        out_dim,
                    )?;
                }
            }
        } else {
            for (suffix, dst, in_dim, out_dim) in [
                ("gate", "ffn_gate", cfg.hidden, cfg.intermediate),
                ("up", "ffn_up", cfg.hidden, cfg.intermediate),
                ("down", "ffn_down", cfg.intermediate, cfg.hidden),
            ] {
                let name = src(suffix);
                consumed.insert(name.clone());
                push_transposed(
                    &mut push,
                    &format!("{}.{}", pfx, dst),
                    take(&name)?,
                    in_dim,
                    out_dim,
                )?;
            }
        }

        // `layer_scalar` lives in the config, not in the weights.
        let scalar_name = src("layer_scalar");
        consumed.insert(scalar_name.clone());
        let scalar = take(&scalar_name)?;
        if scalar.len() != 1 {
            return Err(export_error(
                "layer_scalar_length",
                format!(
                    "`{}` must have one element, got {}",
                    scalar_name,
                    scalar.len()
                ),
            ));
        }
    }

    // Every tensor that was read must be represented somewhere. `layer_scalar`
    // is represented by the config, which is checked above.
    if consumed.len() != by_name.len() {
        let missing: Vec<&str> = by_name
            .keys()
            .copied()
            .filter(|name| !consumed.contains(*name))
            .collect();
        return Err(export_error(
            "checkpoint_tensor_unmapped",
            format!("no export mapping for {:?}", missing),
        ));
    }

    let config = build_config(checkpoint)?;
    Ok((config, tensors))
}

/// Convert an `FRTRAIN1` checkpoint into `<output>.safetensors` + `<output>.json`.
///
/// Every checkpoint tensor is either written under its `load_model` name or
/// carried by the config (`layer_scalar`). An unmapped tensor is an error, not
/// a warning.
pub fn export_checkpoint(checkpoint_path: &Path, output_prefix: &Path) -> Result<ExportReport> {
    export_checkpoint_with_options(checkpoint_path, output_prefix, ExportOptions::default())
}

/// [`export_checkpoint`] with an explicit policy for an attention mismatch.
///
/// A checkpoint trained with RiRoPE is refused by default: the CPU inference
/// path applies full-causal absolute-position RoPE, so exporting it would
/// silently evaluate a different attention distribution. Use
/// [`ExportOptions::allow_attention_mismatch`] to write the weights and the
/// spec anyway.
pub fn export_checkpoint_with_options(
    checkpoint_path: &Path,
    output_prefix: &Path,
    options: ExportOptions,
) -> Result<ExportReport> {
    let checkpoint = read_checkpoint(checkpoint_path)?;

    if let Some(spec) = checkpoint.rirope {
        if !options.allow_attention_mismatch {
            return Err(export_error(
                "rirope_attention_not_representable",
                format!(
                    "{} was trained with RiRoPE {:?} (block_size {}, anchor_stride {:?}), but \
                     the CPU inference path applies full-causal RoPE over absolute positions; \
                     exporting would silently sample a different attention distribution. Pass \
                     --allow-attention-mismatch to export the weights and record the spec anyway",
                    checkpoint_path.display(),
                    spec.kind,
                    spec.block_size,
                    spec.anchor_stride
                ),
            ));
        }
        tracing::warn!(
            event = "export_attention_mismatch_forced",
            checkpoint = %checkpoint_path.display(),
            rirope_kind = spec.kind.code(),
            block_size = spec.block_size,
            anchor_stride = ?spec.anchor_stride,
            "exporting a RiRoPE-trained checkpoint although CPU inference applies full-causal \
             absolute-position RoPE; the spec is recorded in the config but generation will not \
             reproduce the trained attention distribution"
        );
    }

    let (config, tensors) = build_export_tensors(&checkpoint)?;

    let safetensors_path = with_suffix(output_prefix, ".safetensors");
    let config_path = with_suffix(output_prefix, ".json");
    if let Some(parent) = safetensors_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    write_safetensors(&safetensors_path, &tensors)?;
    let config_json = serde_json::to_string_pretty(&config)
        .map_err(|e| export_error("config_serialize", e.to_string()))?;
    fs::write(&config_path, config_json)
        .map_err(|e| export_error("config_write", format!("{}: {}", config_path.display(), e)))?;

    let bytes_written = fs::metadata(&safetensors_path)?.len() + fs::metadata(&config_path)?.len();
    let parameter_count = tensors.iter().map(|t| t.data_f32.len()).sum();
    let checkpoint_parameter_count = checkpoint.tensors.iter().map(|(_, t)| t.len()).sum();

    let report = ExportReport {
        checkpoint: checkpoint_path.to_path_buf(),
        safetensors_path,
        config_path,
        step: checkpoint.step,
        tensor_count: tensors.len(),
        parameter_count,
        checkpoint_tensor_count: checkpoint.tensors.len(),
        checkpoint_parameter_count,
        bytes_written,
    };

    tracing::info!(
        event = "checkpoint_exported",
        checkpoint = %report.checkpoint.display(),
        safetensors = %report.safetensors_path.display(),
        config = %report.config_path.display(),
        tensors = report.tensor_count,
        parameters = report.parameter_count,
        bytes = report.bytes_written,
        "training checkpoint exported for inference"
    );

    Ok(report)
}

fn validate_mapping(checkpoint: &TrainedCheckpoint) -> Result<()> {
    let cfg = &checkpoint.config;
    if cfg.visits == 0 {
        return Err(export_error(
            "visits_zero",
            "a looped checkpoint must have visits >= 1".into(),
        ));
    }
    if cfg.experts == 0 {
        return Err(export_error(
            "experts_zero",
            "a checkpoint must have at least one expert".into(),
        ));
    }
    if cfg.visits > 1 && !checkpoint.block_config.boundary_layers.is_empty() {
        return Err(export_error(
            "looped_blocks_not_representable",
            format!(
                "checkpoint has visits={} with Block AttnRes boundaries {:?}; the incremental \
                 inference paths process visits per layer, which would make each boundary's \
                 running summary differ from the trainer's outer-visit order",
                cfg.visits, checkpoint.block_config.boundary_layers
            ),
        ));
    }
    if cfg.eps != CPU_RMS_EPS {
        return Err(export_error(
            "eps_not_representable",
            format!(
                "F32Config.eps={} differs from the CPU loader's hardcoded {}",
                cfg.eps, CPU_RMS_EPS
            ),
        ));
    }
    if cfg.num_heads == 0 || cfg.num_kv_heads == 0 {
        return Err(export_error(
            "head_count_zero",
            "num_heads and num_kv_heads must be positive".into(),
        ));
    }
    if cfg.num_heads % cfg.num_kv_heads != 0 {
        return Err(export_error(
            "head_count_indivisible",
            format!(
                "num_heads ({}) is not a multiple of num_kv_heads ({})",
                cfg.num_heads, cfg.num_kv_heads
            ),
        ));
    }
    if cfg.head_dim % 2 != 0 {
        return Err(export_error(
            "head_dim_odd",
            format!("head_dim ({}) must be even for RoPE", cfg.head_dim),
        ));
    }
    if cfg.intermediate == 0 || cfg.hidden == 0 || cfg.vocab == 0 {
        return Err(export_error(
            "dimension_zero",
            "hidden, intermediate and vocab must be positive".into(),
        ));
    }
    Ok(())
}

fn build_config(checkpoint: &TrainedCheckpoint) -> Result<BlockMoeResConfig> {
    let cfg = &checkpoint.config;
    let by_name: HashMap<&str, &[f32]> = checkpoint
        .tensors
        .iter()
        .map(|(name, values)| (name.as_str(), values.as_slice()))
        .collect();

    let mut layer_configs = Vec::with_capacity(cfg.num_layers);
    for layer in 0..cfg.num_layers {
        let name = format!("layer{}.layer_scalar", layer);
        let values = by_name.get(name.as_str()).ok_or_else(|| {
            export_error(
                "checkpoint_missing_tensor",
                format!("`{}` is missing", name),
            )
        })?;
        if values.len() != 1 {
            return Err(export_error(
                "layer_scalar_length",
                format!("`{}` must have one element, got {}", name, values.len()),
            ));
        }
        layer_configs.push(LayerConfig {
            // The f32 reference trainer uses SwiGLU (`silu(gate) * up`).
            use_gelu: false,
            kv_shared: false,
            is_full_attention: cfg.head_dim != cfg.hidden / cfg.num_heads,
            rope_theta: cfg.rope_theta as f64,
            partial_rotary_factor: 1.0,
            layer_scalar: values[0],
            has_ple: false,
            has_moe: cfg.experts > 1,
            num_experts: if cfg.experts > 1 { cfg.experts } else { 0 },
            top_k: if cfg.experts > 1 { 1 } else { 0 },
            // The reference trainer scales a top-1 expert by its raw softmax
            // probability; renormalising a single selected weight would make it
            // exactly 1 and silently drop the router from the function.
            moe_renormalize_topk: false,
            inter_dim: cfg.intermediate,
        });
    }

    Ok(BlockMoeResConfig {
        hidden_dim: cfg.hidden,
        vocab_size: cfg.vocab,
        num_layers: cfg.num_layers,
        num_heads: cfg.num_heads,
        num_kv_heads: cfg.num_kv_heads,
        head_dim: cfg.head_dim,
        final_logit_softcapping: None,
        hidden_size_per_layer_input: 0,
        num_kv_shared_layers: 0,
        num_blocks: checkpoint.block_config.num_blocks,
        layers_per_block: checkpoint.block_config.layers_per_block,
        boundary_layers: checkpoint.block_config.boundary_layers.clone(),
        loop_groups: checkpoint.loop_groups.clone(),
        visits: cfg.visits,
        // The f32 trainer still runs per-visit attention; shared KV is not a
        // trainer feature yet, so an exported checkpoint is per-visit.
        kv_sharing: crate::model::cpu_block_attn_res::KvSharing::PerVisit,
        local_window: 0,
        rirope: checkpoint.rirope.map(rirope_config),
        tie_embeddings: cfg.tie_embeddings,
        mtp_present: checkpoint.mtp_loss_weight.is_some(),
        mtp_loss_weight: checkpoint.mtp_loss_weight,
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
        halting: checkpoint.halting.clone(),
        halting_head: checkpoint.halting_head.clone(),
        layer_configs,
    })
}

/// Translate the trainer's RiRoPE spec into the inference config's vocabulary.
fn rirope_config(spec: RopeReindexSpec) -> RiRopeConfig {
    RiRopeConfig {
        kind: match spec.kind {
            ReindexKind::BlockLocal => RiRopeKind::BlockLocal,
            ReindexKind::SlidingWindow => RiRopeKind::SlidingWindow,
        },
        block_size: spec.block_size,
        anchor_stride: spec.anchor_stride,
    }
}

/// Names and flat lengths of every tensor the trainer writes, in its order.
fn tensor_layout(cfg: &F32Config) -> Vec<(String, usize)> {
    let h = cfg.hidden;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let inter = cfg.intermediate;

    let mut layout = Vec::with_capacity(4 + cfg.num_layers * (14 + 3 * cfg.experts));
    layout.push(("embed".to_string(), cfg.vocab * h));
    for layer in 0..cfg.num_layers {
        let n = |suffix: &str| format!("layer{}.{}", layer, suffix);
        for (suffix, len) in [
            ("attn_norm", h),
            ("q", h * q_dim),
            ("k", h * kv_dim),
            ("v", h * kv_dim),
            ("q_norm", cfg.head_dim),
            ("k_norm", cfg.head_dim),
            ("o", q_dim * h),
            ("post_attn_norm", h),
            ("pre_ffn_norm", h),
            ("gate", h * inter),
            ("up", h * inter),
            ("down", inter * h),
        ] {
            layout.push((n(suffix), len));
        }
        for e in 1..cfg.experts {
            let en = |suffix: &str| format!("layer{}.expert{}.{}", layer, e, suffix);
            layout.push((en("gate"), h * inter));
            layout.push((en("up"), h * inter));
            layout.push((en("down"), inter * h));
        }
        if cfg.experts > 1 {
            layout.push((n("router"), h * cfg.experts));
        }
        layout.push((n("post_ffn_norm"), h));
        layout.push((n("layer_scalar"), 1));
    }
    layout.push(("final_norm".to_string(), h));
    if !cfg.tie_embeddings {
        layout.push(("lm_head".to_string(), h * cfg.vocab));
    }
    layout.push(("attn_res_norm".to_string(), h));
    layout
}

/// Write one `CpuLinear` weight, translating the trainer's `[in, out]` layout
/// to the loader's `[out, in]` layout.
fn push_transposed(
    push: &mut impl FnMut(String, Vec<usize>, &[f32]) -> Result<()>,
    name: &str,
    data: &[f32],
    in_dim: usize,
    out_dim: usize,
) -> Result<()> {
    if data.len() != in_dim * out_dim {
        return Err(export_error(
            "tensor_shape_mismatch",
            format!(
                "`{}` has {} elements but [in={}, out={}] needs {}",
                name,
                data.len(),
                in_dim,
                out_dim,
                in_dim * out_dim
            ),
        ));
    }
    let mut transposed = vec![0.0f32; data.len()];
    for i in 0..in_dim {
        for o in 0..out_dim {
            transposed[o * in_dim + i] = data[i * out_dim + o];
        }
    }
    push(name.to_string(), vec![out_dim, in_dim], &transposed)
}

fn with_suffix(prefix: &Path, suffix: &str) -> PathBuf {
    let mut path = prefix.as_os_str().to_os_string();
    path.push(suffix);
    PathBuf::from(path)
}

fn export_error(code: &str, detail: String) -> FerrisResError {
    FerrisResError::Unsupported(format!("export: {}: {}", code, detail))
}

fn read_config<R: Read>(r: &mut R, version: u32) -> Result<F32Config> {
    let mut cfg = F32Config {
        hidden: read_u64(r)? as usize,
        num_layers: read_u64(r)? as usize,
        num_heads: read_u64(r)? as usize,
        num_kv_heads: read_u64(r)? as usize,
        head_dim: read_u64(r)? as usize,
        intermediate: read_u64(r)? as usize,
        vocab: read_u64(r)? as usize,
        max_seq: read_u64(r)? as usize,
        rope_theta: read_f32(r)?,
        eps: read_f32(r)?,
        visits: 1,
        experts: 1,
        tie_embeddings: false,
        attention: crate::model::linear_attention::AttentionPattern::Full,
    };
    if version >= 3 {
        cfg.visits = read_u64(r)? as usize;
        cfg.experts = read_u64(r)? as usize;
        cfg.tie_embeddings = read_u32(r)? != 0;
    }
    if version >= 4 {
        let code = read_u32(r)?;
        cfg.attention = crate::model::linear_attention::AttentionPattern::from_code(code)
            .ok_or_else(|| {
                export_error(
                    "checkpoint_attention",
                    format!("unknown attention code {code}"),
                )
            })?;
    }
    Ok(cfg)
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut bytes = [0u8; 4];
    r.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut bytes = [0u8; 8];
    r.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut bytes = [0u8; 4];
    r.read_exact(&mut bytes)?;
    Ok(f32::from_le_bytes(bytes))
}
