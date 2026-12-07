//! Qwen4-Exp (`qwen4exp`) hyperparameters, validation and tensor names.
//!
//! This is the metadata layer for the port described in
//! `docs/research/qwen4exp-port.md`. It mirrors `load_arch_hparams` in
//! `src/models/qwen4exp.cpp`: every required key is read, every range check the
//! reference performs is repeated here, and malformed metadata fails before any
//! weight is touched.
//!
//! The tensor map uses the GGUF names from `src/llama-arch.cpp` (and
//! `gguf-py/gguf/constants.py`). Merged tensors are listed first; the separate
//! fallbacks are included because the loader accepts either layout.

use crate::error::{FerrisResError, Result};
use crate::model::gguf::{GgufFile, GgufValue};
use crate::model::qwen4_ple::PleConfig;

/// GGUF `general.architecture` value.
pub const QWEN4EXP_ARCH: &str = "qwen4exp";

/// Everything `load_arch_hparams` stores for a qwen4exp model.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4ExpConfig {
    /// `block_count`, including the MTP block.
    pub n_layer_all: usize,
    /// Number of trunk blocks (`block_count - nextn_predict_layers`).
    pub n_layer: usize,
    /// `nextn_predict_layers` (0 or 1 for this architecture).
    pub n_nextn: usize,

    pub n_embd: usize,
    pub n_embd_out: usize, // hc * n_embd
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_embd_head_k: usize,
    pub n_embd_head_v: usize,

    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,

    pub ssm_d_conv: usize,
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    pub ssm_dt_rank: usize,
    pub ssm_n_group: usize,

    pub hc_mult: usize,
    pub hc_low_rank: usize,

    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_top_k: usize,
    /// `attention.compress_ratios`, one per stored block.
    pub compress_ratios: Vec<u32>,
    /// Derived from the non-zero compress ratios; 0 disables QSA.
    pub indexer_kpool: u32,

    /// `attention.recurrent_layers`, one per stored block.
    pub recurrent_layers: Vec<bool>,
    pub full_attention_interval: usize,

    /// PLE module, when the GGUF carries the key group.
    pub ple: Option<PleConfig>,

    pub rope_dimension_count: usize,
    pub rope_sections: [usize; 4],
    pub rope_freq_base: f32,

    pub norm_rms_eps: f32,
}

impl Qwen4ExpConfig {
    /// Parse the qwen4exp metadata, or return `None` when this is a different
    /// architecture.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Option<Self>> {
        if gguf.architecture() != QWEN4EXP_ARCH {
            return Ok(None);
        }

        let arch = QWEN4EXP_ARCH;
        let key = |suffix: &str| format!("{}.{}", arch, suffix);

        let n_layer_all = scalar_u64(gguf, &key("block_count"))? as usize;
        let n_nextn =
            optional_scalar_u64(gguf, &key("nextn_predict_layers"))?.unwrap_or(0) as usize;
        if n_nextn > n_layer_all {
            return Err(FerrisResError::Shape(format!(
                "nextn_predict_layers {} exceeds block_count {}",
                n_nextn, n_layer_all
            )));
        }
        let n_layer = n_layer_all - n_nextn;

        let n_embd = scalar_u64(gguf, &key("embedding_length"))? as usize;
        let n_head = scalar_u64(gguf, &key("attention.head_count"))? as usize;
        let n_head_kv = scalar_u64(gguf, &key("attention.head_count_kv"))? as usize;
        let n_embd_head_k = scalar_u64(gguf, &key("attention.key_length"))? as usize;
        let n_embd_head_v = scalar_u64(gguf, &key("attention.value_length"))? as usize;

        let n_expert = optional_scalar_u64(gguf, &key("expert_count"))?.unwrap_or(0) as usize;
        let n_expert_used =
            optional_scalar_u64(gguf, &key("expert_used_count"))?.unwrap_or(0) as usize;
        let n_ff_exp = optional_scalar_or_uniform_u64(gguf, &key("expert_feed_forward_length"))?
            .unwrap_or(0) as usize;
        let n_ff_shexp = optional_scalar_u64(gguf, &key("expert_shared_feed_forward_length"))?
            .unwrap_or(0) as usize;

        let ssm_d_conv = scalar_u64(gguf, &key("ssm.conv_kernel"))? as usize;
        let ssm_d_inner = scalar_u64(gguf, &key("ssm.inner_size"))? as usize;
        let ssm_d_state = scalar_u64(gguf, &key("ssm.state_size"))? as usize;
        let ssm_dt_rank = scalar_u64(gguf, &key("ssm.time_step_rank"))? as usize;
        let ssm_n_group = scalar_u64(gguf, &key("ssm.group_count"))? as usize;

        let hc_mult = scalar_u64(gguf, &key("hyper_connection.count"))? as usize;
        let hc_low_rank = scalar_u64(gguf, &key("hyper_connection.low_rank"))? as usize;

        let indexer_n_head = scalar_u64(gguf, &key("attention.indexer.head_count"))? as usize;
        let indexer_head_size = scalar_u64(gguf, &key("attention.indexer.key_length"))? as usize;
        let indexer_top_k = scalar_u64(gguf, &key("attention.indexer.top_k"))? as usize;

        let compress_ratios = match gguf.metadata.get(&key("attention.compress_ratios")) {
            Some(v) => array_u64(v, "attention.compress_ratios")?
                .into_iter()
                .map(|x| x as u32)
                .collect(),
            None => vec![0; n_layer_all],
        };

        let full_attention_interval =
            optional_scalar_u64(gguf, &key("full_attention_interval"))?.unwrap_or(4) as usize;
        if full_attention_interval == 0
            && !gguf
                .metadata
                .contains_key(&key("attention.recurrent_layers"))
        {
            return Err(FerrisResError::Shape(
                "full_attention_interval must be greater than zero".into(),
            ));
        }

        let recurrent_layers = match gguf.metadata.get(&key("attention.recurrent_layers")) {
            Some(v) => array_bool(v, "attention.recurrent_layers")?,
            None => (0..n_layer_all)
                .map(|i| i < n_layer && (i + 1) % full_attention_interval != 0)
                .collect(),
        };

        let ple = PleConfig::from_gguf(gguf)?;

        let rope_dimension_count = scalar_u64(gguf, &key("rope.dimension_count"))? as usize;
        let sections = array_i64(
            gguf.metadata
                .get(&key("rope.dimension_sections"))
                .ok_or_else(|| missing(&key("rope.dimension_sections")))?,
            "rope.dimension_sections",
        )?;
        if sections.len() != 4 {
            return Err(FerrisResError::Shape(format!(
                "rope.dimension_sections has {} entries, expected 4",
                sections.len()
            )));
        }
        let mut rope_sections = [0usize; 4];
        for (dst, &src) in rope_sections.iter_mut().zip(sections.iter()) {
            *dst = usize::try_from(src).map_err(|_| {
                FerrisResError::Shape(format!(
                    "negative rope section {} in rope.dimension_sections",
                    src
                ))
            })?;
        }
        let rope_freq_base =
            optional_scalar_f64(gguf, &key("rope.freq_base"))?.unwrap_or(10000.0) as f32;

        let norm_rms_eps = scalar_f64(gguf, &key("attention.layer_norm_rms_epsilon"))? as f32;

        let indexer_kpool = derive_kpool(&compress_ratios, indexer_top_k)?;

        let cfg = Self {
            n_layer_all,
            n_layer,
            n_nextn,
            n_embd,
            n_embd_out: hc_mult * n_embd,
            n_head,
            n_head_kv,
            n_embd_head_k,
            n_embd_head_v,
            n_ff_exp,
            n_ff_shexp,
            n_expert,
            n_expert_used,
            ssm_d_conv,
            ssm_d_inner,
            ssm_d_state,
            ssm_dt_rank,
            ssm_n_group,
            hc_mult,
            hc_low_rank,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            compress_ratios,
            indexer_kpool,
            recurrent_layers,
            full_attention_interval,
            ple,
            rope_dimension_count,
            rope_sections,
            rope_freq_base,
            norm_rms_eps,
        };
        cfg.validate()?;
        Ok(Some(cfg))
    }

    /// Every range relationship the reference asserts. Called after parsing and
    /// usable directly on hand-built configs in tests.
    pub fn validate(&self) -> Result<()> {
        if self.n_layer_all == 0 || self.n_layer == 0 {
            return Err(FerrisResError::Shape(
                "qwen4exp needs at least one trunk block".into(),
            ));
        }
        if self.n_nextn > 1 {
            return Err(FerrisResError::Shape(format!(
                "nextn_predict_layers {} is unsupported; the MTP block is a single layer",
                self.n_nextn
            )));
        }
        if self.n_embd == 0 || self.n_embd_out != self.hc_mult * self.n_embd {
            return Err(FerrisResError::Shape(format!(
                "invalid embedding width: n_embd={}, n_embd_out={}, hc={}",
                self.n_embd, self.n_embd_out, self.hc_mult
            )));
        }
        if self.n_head == 0 || self.n_head_kv == 0 || self.n_head % self.n_head_kv != 0 {
            return Err(FerrisResError::Shape(format!(
                "invalid attention heads: {} query heads, {} KV heads",
                self.n_head, self.n_head_kv
            )));
        }
        if self.n_embd_head_k == 0 || self.n_embd_head_v == 0 {
            return Err(FerrisResError::Shape(
                "attention key/value length must be greater than zero".into(),
            ));
        }
        if self.n_expert > 0 {
            if self.n_expert_used == 0 || self.n_expert_used > self.n_expert {
                return Err(FerrisResError::Shape(format!(
                    "expert_used_count {} is outside 1..={}",
                    self.n_expert_used, self.n_expert
                )));
            }
            if self.n_ff_exp == 0 || self.n_ff_shexp == 0 {
                return Err(FerrisResError::Shape(
                    "expert and shared-expert feed-forward widths must be greater than zero".into(),
                ));
            }
        }

        if self.ssm_d_conv == 0
            || self.ssm_d_inner == 0
            || self.ssm_d_state == 0
            || self.ssm_dt_rank == 0
            || self.ssm_n_group == 0
        {
            return Err(FerrisResError::Shape(
                "SSM conv/inner/state/dt-rank/group counts must be greater than zero".into(),
            ));
        }
        if self.ssm_d_inner != self.ssm_d_state * self.ssm_dt_rank {
            return Err(FerrisResError::Shape(format!(
                "SSM inner size {} != state {} * dt rank {}",
                self.ssm_d_inner, self.ssm_d_state, self.ssm_dt_rank
            )));
        }
        if self.ssm_dt_rank % self.ssm_n_group != 0 {
            return Err(FerrisResError::Shape(format!(
                "SSM value-head count {} is not a multiple of the key-group count {}",
                self.ssm_dt_rank, self.ssm_n_group
            )));
        }

        if self.hc_mult <= 1 {
            return Err(FerrisResError::Shape(format!(
                "hyper_connection.count must be greater than one, got {}",
                self.hc_mult
            )));
        }
        if self.hc_low_rank == 0 {
            return Err(FerrisResError::Shape(
                "hyper_connection.low_rank must be greater than zero".into(),
            ));
        }

        if self.indexer_n_head == 0 || self.indexer_head_size == 0 || self.indexer_top_k == 0 {
            return Err(FerrisResError::Shape(
                "indexer head count, key length and top_k must be greater than zero".into(),
            ));
        }
        if self.compress_ratios.len() != self.n_layer_all {
            return Err(FerrisResError::Shape(format!(
                "attention.compress_ratios has {} entries, expected block_count {}",
                self.compress_ratios.len(),
                self.n_layer_all
            )));
        }
        let kpool = derive_kpool(&self.compress_ratios, self.indexer_top_k)?;
        if kpool != self.indexer_kpool {
            return Err(FerrisResError::Shape(format!(
                "indexer kpool {} disagrees with compress ratios {}",
                self.indexer_kpool, kpool
            )));
        }

        if self.recurrent_layers.len() != self.n_layer_all {
            return Err(FerrisResError::Shape(format!(
                "attention.recurrent_layers has {} entries, expected block_count {}",
                self.recurrent_layers.len(),
                self.n_layer_all
            )));
        }
        if self.full_attention_interval == 0 {
            return Err(FerrisResError::Shape(
                "full_attention_interval must be greater than zero".into(),
            ));
        }
        if self.n_nextn > 0 && self.is_recurrent(self.n_layer_all - 1) {
            return Err(FerrisResError::Shape(
                "the nextn/MTP block must be a full-attention layer".into(),
            ));
        }
        for il in 0..self.n_layer_all {
            let ratio = self.compress_ratios[il];
            if ratio > 0 && self.is_recurrent(il) {
                return Err(FerrisResError::Shape(format!(
                    "layer {} is recurrent but has compress ratio {}",
                    il, ratio
                )));
            }
        }

        if let Some(ple) = &self.ple {
            ple.validate()?;
            let layer = *ple
                .layers
                .first()
                .ok_or_else(|| FerrisResError::Shape("PLE module has no layer index".into()))?;
            if layer >= self.n_layer_all {
                return Err(FerrisResError::Shape(format!(
                    "PLE layer {} is out of range for {} blocks",
                    layer, self.n_layer_all
                )));
            }
            if !self.is_recurrent(layer) {
                return Err(FerrisResError::Shape(format!(
                    "PLE layer {} is not a recurrent (linear-attention) layer",
                    layer
                )));
            }
        }

        if self.rope_dimension_count == 0
            || self.rope_dimension_count % 2 != 0
            || self.rope_dimension_count > self.n_embd_head_k
        {
            return Err(FerrisResError::Shape(format!(
                "rope.dimension_count {} is not an even value in 1..={}",
                self.rope_dimension_count, self.n_embd_head_k
            )));
        }
        let section_sum: usize = self.rope_sections.iter().sum();
        if section_sum == 0 {
            return Err(FerrisResError::Shape(
                "rope.dimension_sections must not all be zero".into(),
            ));
        }
        if section_sum * 2 != self.rope_dimension_count {
            return Err(FerrisResError::Shape(format!(
                "rope.dimension_sections sum to {} pairs, but dimension_count is {}",
                section_sum, self.rope_dimension_count
            )));
        }
        if !(self.rope_freq_base.is_finite() && self.rope_freq_base > 0.0) {
            return Err(FerrisResError::Shape(format!(
                "rope.freq_base must be positive and finite, got {}",
                self.rope_freq_base
            )));
        }
        if !(self.norm_rms_eps.is_finite() && self.norm_rms_eps > 0.0) {
            return Err(FerrisResError::Shape(format!(
                "attention.layer_norm_rms_epsilon must be positive and finite, got {}",
                self.norm_rms_eps
            )));
        }
        Ok(())
    }

    pub fn is_recurrent(&self, il: usize) -> bool {
        self.recurrent_layers.get(il).copied().unwrap_or(false)
    }

    pub fn is_full_attention(&self, il: usize) -> bool {
        !self.is_recurrent(il)
    }

    pub fn has_ple(&self, il: usize) -> bool {
        self.ple
            .as_ref()
            .is_some_and(|ple| ple.layers.first() == Some(&il))
    }

    pub fn compress_ratio(&self, il: usize) -> u32 {
        self.compress_ratios.get(il).copied().unwrap_or(0)
    }

    pub fn hc_dim(&self) -> usize {
        self.n_embd * self.hc_mult
    }

    /// SSM key width (`d_state * n_group`).
    pub fn ssm_key_dim(&self) -> usize {
        self.ssm_d_state * self.ssm_n_group
    }

    /// SSM value width (`d_state * dt_rank`).
    pub fn ssm_value_dim(&self) -> usize {
        self.ssm_d_state * self.ssm_dt_rank
    }

    /// SSM conv channels: `[q | k | v]`.
    pub fn ssm_conv_dim(&self) -> usize {
        2 * self.ssm_key_dim() + self.ssm_value_dim()
    }

    pub fn n_embd_k_gqa(&self) -> usize {
        self.n_head_kv * self.n_embd_head_k
    }

    pub fn n_embd_v_gqa(&self) -> usize {
        self.n_head_kv * self.n_embd_head_v
    }

    /// Full-attention Q+gate projection width.
    pub fn wq_rows(&self) -> usize {
        self.n_embd_head_k * self.n_head * 2
    }
}

fn derive_kpool(compress_ratios: &[u32], top_k: usize) -> Result<u32> {
    let mut kpool = 0u32;
    for &r in compress_ratios {
        if r == 0 {
            continue;
        }
        if kpool != 0 && r != kpool {
            return Err(FerrisResError::Shape(format!(
                "QSA layers must share one compress ratio, got {} and {}",
                kpool, r
            )));
        }
        kpool = r;
    }
    if kpool == 1 {
        return Err(FerrisResError::Shape(
            "QSA needs a compress ratio above 1".into(),
        ));
    }
    if kpool > 0 && top_k % kpool as usize != 0 {
        return Err(FerrisResError::Shape(format!(
            "indexer top_k {} is not divisible by compress ratio {}",
            top_k, kpool
        )));
    }
    Ok(kpool)
}

fn missing(key: &str) -> FerrisResError {
    FerrisResError::Shape(format!("missing GGUF metadata key '{}'", key))
}

fn scalar_u64(gguf: &GgufFile, key: &str) -> Result<u64> {
    let v = gguf.metadata.get(key).ok_or_else(|| missing(key))?;
    scalar_u64_value(v, key)
}

fn optional_scalar_u64(gguf: &GgufFile, key: &str) -> Result<Option<u64>> {
    gguf.metadata
        .get(key)
        .map(|v| scalar_u64_value(v, key))
        .transpose()
}

/// Accept either a scalar or an array whose entries all agree. The reference
/// stores expert widths per layer (`get_key_or_arr`); qwen4exp checkpoints use
/// one width, so a non-uniform array is a hard error rather than a silent pick.
fn optional_scalar_or_uniform_u64(gguf: &GgufFile, key: &str) -> Result<Option<u64>> {
    let Some(v) = gguf.metadata.get(key) else {
        return Ok(None);
    };
    match v {
        GgufValue::Array(items) => {
            let values = items
                .iter()
                .map(|x| scalar_u64_value(x, key))
                .collect::<Result<Vec<_>>>()?;
            let first = *values.first().ok_or_else(|| {
                FerrisResError::Shape(format!("GGUF key '{}' is an empty array", key))
            })?;
            if values.iter().any(|&x| x != first) {
                return Err(FerrisResError::Shape(format!(
                    "GGUF key '{}' has per-layer values; this port expects one width",
                    key
                )));
            }
            Ok(Some(first))
        }
        _ => scalar_u64_value(v, key).map(Some),
    }
}

fn scalar_f64(gguf: &GgufFile, key: &str) -> Result<f64> {
    let v = gguf.metadata.get(key).ok_or_else(|| missing(key))?;
    scalar_f64_value(v, key)
}

fn optional_scalar_f64(gguf: &GgufFile, key: &str) -> Result<Option<f64>> {
    gguf.metadata
        .get(key)
        .map(|v| scalar_f64_value(v, key))
        .transpose()
}

fn scalar_u64_value(v: &GgufValue, key: &str) -> Result<u64> {
    match v {
        GgufValue::UInt8(x) => Ok(*x as u64),
        GgufValue::UInt16(x) => Ok(*x as u64),
        GgufValue::UInt32(x) => Ok(*x as u64),
        GgufValue::UInt64(x) => Ok(*x),
        GgufValue::Int8(x) if *x >= 0 => Ok(*x as u64),
        GgufValue::Int16(x) if *x >= 0 => Ok(*x as u64),
        GgufValue::Int32(x) if *x >= 0 => Ok(*x as u64),
        GgufValue::Int64(x) if *x >= 0 => Ok(*x as u64),
        _ => Err(FerrisResError::Shape(format!(
            "GGUF key '{}' is not a non-negative integer",
            key
        ))),
    }
}

fn scalar_f64_value(v: &GgufValue, key: &str) -> Result<f64> {
    match v {
        GgufValue::Float32(x) => Ok(*x as f64),
        GgufValue::Float64(x) => Ok(*x),
        GgufValue::UInt8(x) => Ok(*x as f64),
        GgufValue::UInt16(x) => Ok(*x as f64),
        GgufValue::UInt32(x) => Ok(*x as f64),
        GgufValue::UInt64(x) => Ok(*x as f64),
        GgufValue::Int8(x) => Ok(*x as f64),
        GgufValue::Int16(x) => Ok(*x as f64),
        GgufValue::Int32(x) => Ok(*x as f64),
        GgufValue::Int64(x) => Ok(*x as f64),
        _ => Err(FerrisResError::Shape(format!(
            "GGUF key '{}' is not a number",
            key
        ))),
    }
}

fn array_u64(v: &GgufValue, key: &str) -> Result<Vec<u64>> {
    let items = match v {
        GgufValue::Array(items) => items,
        _ => {
            return Err(FerrisResError::Shape(format!(
                "GGUF key '{}' is not an array",
                key
            )))
        }
    };
    items.iter().map(|x| scalar_u64_value(x, key)).collect()
}

fn array_i64(v: &GgufValue, key: &str) -> Result<Vec<i64>> {
    let items = match v {
        GgufValue::Array(items) => items,
        _ => {
            return Err(FerrisResError::Shape(format!(
                "GGUF key '{}' is not an array",
                key
            )))
        }
    };
    items
        .iter()
        .map(|x| match x {
            GgufValue::Int8(n) => Ok(*n as i64),
            GgufValue::Int16(n) => Ok(*n as i64),
            GgufValue::Int32(n) => Ok(*n as i64),
            GgufValue::Int64(n) => Ok(*n),
            GgufValue::UInt8(n) => Ok(*n as i64),
            GgufValue::UInt16(n) => Ok(*n as i64),
            GgufValue::UInt32(n) => Ok(*n as i64),
            GgufValue::UInt64(n) => Ok(*n as i64),
            _ => Err(FerrisResError::Shape(format!(
                "GGUF key '{}' contains a non-integer",
                key
            ))),
        })
        .collect()
}

fn array_bool(v: &GgufValue, key: &str) -> Result<Vec<bool>> {
    let items = match v {
        GgufValue::Array(items) => items,
        _ => {
            return Err(FerrisResError::Shape(format!(
                "GGUF key '{}' is not an array",
                key
            )))
        }
    };
    items
        .iter()
        .map(|x| match x {
            GgufValue::Bool(b) => Ok(*b),
            GgufValue::UInt8(n) => Ok(*n != 0),
            GgufValue::Int8(n) => Ok(*n != 0),
            GgufValue::UInt32(n) => Ok(*n != 0),
            GgufValue::Int32(n) => Ok(*n != 0),
            _ => Err(FerrisResError::Shape(format!(
                "GGUF key '{}' contains a non-boolean",
                key
            ))),
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Tensor names
// ---------------------------------------------------------------------------

/// Every tensor the qwen4exp loader knows about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Qwen4ExpTensor {
    TokenEmbd,
    Output,
    OutputHcNorm,
    OutputHcDown,
    OutputHcUp,
    PerLayerTokenEmbd,

    HcAttnNorm,
    HcAttnDown,
    HcAttnUp,
    HcAttnInject,
    HcAttnDownInject,
    HcFfnNorm,
    HcFfnDown,
    HcFfnUp,
    HcFfnInject,
    HcFfnDownInject,

    AttnQ,
    AttnK,
    AttnV,
    AttnOutput,
    AttnQNorm,
    AttnKNorm,

    IndexerQProj,
    IndexerKProj,
    IndexerQNorm,
    IndexerKNorm,

    AttnQkvGate,
    AttnQkv,
    AttnGate,

    SsmConv1d,
    SsmDt,
    SsmA,
    SsmBetaAlpha,
    SsmBeta,
    SsmAlpha,
    SsmNorm,
    SsmOut,

    PleKey,
    PleValue,
    PleNormKey,
    PleNormQuery,
    PleNormConv,
    PleConv1d,

    FfnGateInp,
    FfnGateExps,
    FfnUpExps,
    FfnDownExps,
    FfnGateUpExps,
    FfnGateInpShexp,
    FfnGateShexp,
    FfnUpShexp,
    FfnDownShexp,

    NextnEhProj,
    NextnEnorm,
    NextnHnorm,
    NextnHcHeadNorm,
    NextnHcHeadDown,
    NextnHcHeadUp,
}

impl Qwen4ExpTensor {
    /// GGUF name. `layer` is required for repeating tensors and ignored for
    /// output/embedding tensors.
    pub fn name(self, layer: Option<usize>) -> Result<String> {
        use Qwen4ExpTensor::*;

        let global = |name: &str| Ok(name.to_string());
        let block = |suffix: &str| -> Result<String> {
            let il = layer.ok_or_else(|| {
                FerrisResError::Shape(format!(
                    "tensor {:?} is per-layer but no layer index was given",
                    self
                ))
            })?;
            Ok(format!("blk.{}.{}", il, suffix))
        };

        match self {
            TokenEmbd => global("token_embd.weight"),
            Output => global("output.weight"),
            OutputHcNorm => global("output_hc_norm.weight"),
            OutputHcDown => global("output_hc_down.weight"),
            OutputHcUp => global("output_hc_up.weight"),
            PerLayerTokenEmbd => global("per_layer_token_embd.weight"),

            HcAttnNorm => block("hc_attn_norm.weight"),
            HcAttnDown => block("hc_attn_down.weight"),
            HcAttnUp => block("hc_attn_up.weight"),
            HcAttnInject => block("hc_attn_inject.weight"),
            HcAttnDownInject => block("hc_attn_down_inject.weight"),
            HcFfnNorm => block("hc_ffn_norm.weight"),
            HcFfnDown => block("hc_ffn_down.weight"),
            HcFfnUp => block("hc_ffn_up.weight"),
            HcFfnInject => block("hc_ffn_inject.weight"),
            HcFfnDownInject => block("hc_ffn_down_inject.weight"),

            AttnQ => block("attn_q.weight"),
            AttnK => block("attn_k.weight"),
            AttnV => block("attn_v.weight"),
            AttnOutput => block("attn_output.weight"),
            AttnQNorm => block("attn_q_norm.weight"),
            AttnKNorm => block("attn_k_norm.weight"),

            IndexerQProj => block("indexer.q_proj.weight"),
            IndexerKProj => block("indexer.k_proj.weight"),
            IndexerQNorm => block("indexer.q_norm.weight"),
            IndexerKNorm => block("indexer.k_norm.weight"),

            AttnQkvGate => block("attn_qkv_gate.weight"),
            AttnQkv => block("attn_qkv.weight"),
            AttnGate => block("attn_gate.weight"),

            SsmConv1d => block("ssm_conv1d.weight"),
            SsmDt => block("ssm_dt.bias"),
            SsmA => block("ssm_a"),
            SsmBetaAlpha => block("ssm_beta_alpha.weight"),
            SsmBeta => block("ssm_beta.weight"),
            SsmAlpha => block("ssm_alpha.weight"),
            SsmNorm => block("ssm_norm.weight"),
            SsmOut => block("ssm_out.weight"),

            PleKey => block("ple_key.weight"),
            PleValue => block("ple_value.weight"),
            PleNormKey => block("ple_norm_key.weight"),
            PleNormQuery => block("ple_norm_query.weight"),
            PleNormConv => block("ple_norm_conv.weight"),
            PleConv1d => block("ple_conv1d.weight"),

            FfnGateInp => block("ffn_gate_inp.weight"),
            FfnGateExps => block("ffn_gate_exps.weight"),
            FfnUpExps => block("ffn_up_exps.weight"),
            FfnDownExps => block("ffn_down_exps.weight"),
            FfnGateUpExps => block("ffn_gate_up_exps.weight"),
            FfnGateInpShexp => block("ffn_gate_inp_shexp.weight"),
            FfnGateShexp => block("ffn_gate_shexp.weight"),
            FfnUpShexp => block("ffn_up_shexp.weight"),
            FfnDownShexp => block("ffn_down_shexp.weight"),

            NextnEhProj => block("nextn.eh_proj.weight"),
            NextnEnorm => block("nextn.enorm.weight"),
            NextnHnorm => block("nextn.hnorm.weight"),
            NextnHcHeadNorm => block("nextn.hc_head_norm.weight"),
            NextnHcHeadDown => block("nextn.hc_head_down.weight"),
            NextnHcHeadUp => block("nextn.hc_head_up.weight"),
        }
    }

    /// Whether this tensor repeats per block.
    pub fn is_per_layer(self) -> bool {
        !matches!(
            self,
            Self::TokenEmbd
                | Self::Output
                | Self::OutputHcNorm
                | Self::OutputHcDown
                | Self::OutputHcUp
                | Self::PerLayerTokenEmbd
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::PathBuf;

    fn push_u32(m: &mut HashMap<String, GgufValue>, key: &str, v: u32) {
        m.insert(key.into(), GgufValue::UInt32(v));
    }

    fn qwen4_metadata() -> HashMap<String, GgufValue> {
        let mut m = HashMap::new();
        m.insert(
            "general.architecture".into(),
            GgufValue::String(QWEN4EXP_ARCH.into()),
        );
        push_u32(&mut m, "qwen4exp.block_count", 41);
        push_u32(&mut m, "qwen4exp.embedding_length", 2048);
        push_u32(&mut m, "qwen4exp.attention.head_count", 16);
        push_u32(&mut m, "qwen4exp.attention.head_count_kv", 2);
        push_u32(&mut m, "qwen4exp.attention.key_length", 256);
        push_u32(&mut m, "qwen4exp.attention.value_length", 256);
        push_u32(&mut m, "qwen4exp.expert_count", 256);
        push_u32(&mut m, "qwen4exp.expert_used_count", 8);
        push_u32(&mut m, "qwen4exp.expert_feed_forward_length", 512);
        push_u32(&mut m, "qwen4exp.expert_shared_feed_forward_length", 512);
        push_u32(&mut m, "qwen4exp.ssm.conv_kernel", 4);
        push_u32(&mut m, "qwen4exp.ssm.inner_size", 4096);
        push_u32(&mut m, "qwen4exp.ssm.state_size", 128);
        push_u32(&mut m, "qwen4exp.ssm.time_step_rank", 32);
        push_u32(&mut m, "qwen4exp.ssm.group_count", 16);
        push_u32(&mut m, "qwen4exp.hyper_connection.count", 4);
        push_u32(&mut m, "qwen4exp.hyper_connection.low_rank", 256);
        push_u32(&mut m, "qwen4exp.attention.indexer.head_count", 4);
        push_u32(&mut m, "qwen4exp.attention.indexer.key_length", 128);
        push_u32(&mut m, "qwen4exp.attention.indexer.top_k", 2048);
        push_u32(&mut m, "qwen4exp.full_attention_interval", 4);
        push_u32(&mut m, "qwen4exp.rope.dimension_count", 64);
        m.insert(
            "qwen4exp.rope.dimension_sections".into(),
            GgufValue::Array(vec![
                GgufValue::UInt32(11),
                GgufValue::UInt32(11),
                GgufValue::UInt32(10),
                GgufValue::UInt32(0),
            ]),
        );
        m.insert(
            "qwen4exp.rope.freq_base".into(),
            GgufValue::Float32(10_000_000.0),
        );
        m.insert(
            "qwen4exp.attention.layer_norm_rms_epsilon".into(),
            GgufValue::Float32(1e-6),
        );
        push_u32(&mut m, "qwen4exp.nextn_predict_layers", 1);

        m.insert(
            "qwen4exp.attention.recurrent_layers".into(),
            GgufValue::Array(
                (0..41)
                    .map(|i| GgufValue::Bool((i + 1) % 4 != 0 && i < 40))
                    .collect(),
            ),
        );
        m.insert(
            "qwen4exp.attention.compress_ratios".into(),
            GgufValue::Array(
                (0..41)
                    .map(|i| GgufValue::UInt32(if (i + 1) % 4 == 0 || i == 40 { 4 } else { 0 }))
                    .collect(),
            ),
        );

        // PLE keys
        m.insert(
            "qwen4exp.ple.layers".into(),
            GgufValue::Array(vec![GgufValue::UInt32(1)]),
        );
        push_u32(&mut m, "qwen4exp.ple.ngram_size", 3);
        push_u32(&mut m, "qwen4exp.ple.heads_per_ngram", 8);
        push_u32(&mut m, "qwen4exp.ple.conv_kernel", 4);
        push_u32(&mut m, "qwen4exp.ple.eos_token_id", 248044);
        push_u32(&mut m, "qwen4exp.ple.image_token_id", 248056);
        push_u32(&mut m, "qwen4exp.embedding_length_per_layer_input", 128);
        let mults = [23703573157769u64, 20109073645365, 8052911324071];
        m.insert(
            "qwen4exp.ple.layer_multipliers".into(),
            GgufValue::Array(mults.iter().map(|&x| GgufValue::UInt64(x)).collect()),
        );
        let offsets = [
            0u64, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960,
            90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
        ];
        m.insert(
            "qwen4exp.ple.head_offsets".into(),
            GgufValue::Array(offsets.iter().map(|&x| GgufValue::UInt64(x)).collect()),
        );
        let vocabs = [
            10000019u64,
            10000079,
            10000103,
            10000121,
            10000139,
            10000141,
            10000169,
            10000189,
            10000223,
            10000229,
            10000247,
            10000253,
            10000261,
            10000271,
            10000303,
            10000339,
        ];
        m.insert(
            "qwen4exp.ple.head_vocab_sizes".into(),
            GgufValue::Array(vocabs.iter().map(|&x| GgufValue::UInt64(x)).collect()),
        );
        m
    }

    fn gguf(metadata: HashMap<String, GgufValue>) -> GgufFile {
        GgufFile {
            version: 3,
            tensor_count: 0,
            metadata,
            tensor_infos: HashMap::new(),
            data_offset: 0,
            alignment: 32,
            path: PathBuf::from("/nonexistent"),
        }
    }

    #[test]
    fn parses_full_qwen4exp_header() {
        let cfg = Qwen4ExpConfig::from_gguf(&gguf(qwen4_metadata()))
            .unwrap()
            .unwrap();
        assert_eq!(cfg.n_layer_all, 41);
        assert_eq!(cfg.n_layer, 40);
        assert_eq!(cfg.n_nextn, 1);
        assert_eq!(cfg.n_embd, 2048);
        assert_eq!(cfg.n_embd_out, 8192);
        assert_eq!(cfg.n_head, 16);
        assert_eq!(cfg.n_head_kv, 2);
        assert_eq!(cfg.n_embd_head_k, 256);
        assert_eq!(cfg.n_embd_head_v, 256);
        assert_eq!(cfg.n_expert, 256);
        assert_eq!(cfg.n_expert_used, 8);
        assert_eq!(cfg.ssm_d_inner, 4096);
        assert_eq!(cfg.ssm_d_state, 128);
        assert_eq!(cfg.ssm_dt_rank, 32);
        assert_eq!(cfg.ssm_conv_dim(), 8192);
        assert_eq!(cfg.ssm_key_dim(), 2048);
        assert_eq!(cfg.ssm_value_dim(), 4096);
        assert_eq!(cfg.hc_dim(), 8192);
        assert_eq!(cfg.indexer_kpool, 4);
        assert_eq!(cfg.rope_sections, [11, 11, 10, 0]);
        assert_eq!(cfg.rope_dimension_count, 64);
        assert!((cfg.rope_freq_base - 10_000_000.0).abs() < 1.0);
        assert_eq!(cfg.wq_rows(), 8192);
        assert_eq!(cfg.n_embd_k_gqa(), 512);

        let ple = cfg.ple.as_ref().unwrap();
        assert_eq!(ple.layers, vec![1]);
        assert_eq!(ple.n_heads(), 16);
        assert_eq!(ple.head_dim, 128);
        assert!(cfg.has_ple(1));
        assert!(cfg.is_recurrent(0));
        assert!(cfg.is_full_attention(3));
        assert!(cfg.is_full_attention(40));
        assert_eq!(cfg.compress_ratio(3), 4);
        assert_eq!(cfg.compress_ratio(0), 0);
    }

    #[test]
    fn derives_recurrent_mask_when_absent() {
        let mut m = qwen4_metadata();
        m.remove("qwen4exp.attention.recurrent_layers");
        let cfg = Qwen4ExpConfig::from_gguf(&gguf(m)).unwrap().unwrap();
        for il in 0..41 {
            let expected = il < 40 && (il + 1) % 4 != 0;
            assert_eq!(cfg.recurrent_layers[il], expected, "layer {}", il);
        }
    }

    #[test]
    fn accepts_uniform_expert_width_array() {
        let mut m = qwen4_metadata();
        m.insert(
            "qwen4exp.expert_feed_forward_length".into(),
            GgufValue::Array((0..41).map(|_| GgufValue::UInt32(512)).collect()),
        );
        let cfg = Qwen4ExpConfig::from_gguf(&gguf(m)).unwrap().unwrap();
        assert_eq!(cfg.n_ff_exp, 512);

        let mut m = qwen4_metadata();
        m.insert(
            "qwen4exp.expert_feed_forward_length".into(),
            GgufValue::Array(
                (0..41)
                    .map(|i| GgufValue::UInt32(if i == 0 { 512 } else { 640 }))
                    .collect(),
            ),
        );
        assert!(Qwen4ExpConfig::from_gguf(&gguf(m)).is_err());
    }

    #[test]
    fn rejects_bad_metadata() {
        // missing required key
        let mut m = qwen4_metadata();
        m.remove("qwen4exp.ssm.state_size");
        assert!(Qwen4ExpConfig::from_gguf(&gguf(m)).is_err());

        // SSM inner mismatch
        let mut m = qwen4_metadata();
        push_u32(&mut m, "qwen4exp.ssm.inner_size", 4097);
        assert!(Qwen4ExpConfig::from_gguf(&gguf(m)).is_err());

        // HC count must be > 1
        let mut m = qwen4_metadata();
        push_u32(&mut m, "qwen4exp.hyper_connection.count", 1);
        assert!(Qwen4ExpConfig::from_gguf(&gguf(m)).is_err());

        // QSA ratios must agree
        let mut m = qwen4_metadata();
        m.insert(
            "qwen4exp.attention.compress_ratios".into(),
            GgufValue::Array(
                (0..41)
                    .map(|i| {
                        GgufValue::UInt32(if i == 3 {
                            4
                        } else if i == 7 {
                            8
                        } else {
                            0
                        })
                    })
                    .collect(),
            ),
        );
        assert!(Qwen4ExpConfig::from_gguf(&gguf(m)).is_err());

        // top_k must divide by kpool
        let mut m = qwen4_metadata();
        push_u32(&mut m, "qwen4exp.attention.indexer.top_k", 2050);
        assert!(Qwen4ExpConfig::from_gguf(&gguf(m)).is_err());

        // PLE layer must be recurrent
        let mut m = qwen4_metadata();
        m.insert(
            "qwen4exp.ple.layers".into(),
            GgufValue::Array(vec![GgufValue::UInt32(3)]),
        );
        assert!(Qwen4ExpConfig::from_gguf(&gguf(m)).is_err());

        // rope sections must account for all rotary pairs
        let mut m = qwen4_metadata();
        m.insert(
            "qwen4exp.rope.dimension_sections".into(),
            GgufValue::Array(vec![
                GgufValue::UInt32(10),
                GgufValue::UInt32(10),
                GgufValue::UInt32(10),
                GgufValue::UInt32(0),
            ]),
        );
        assert!(Qwen4ExpConfig::from_gguf(&gguf(m)).is_err());

        // >1 MTP block is unsupported
        let mut m = qwen4_metadata();
        push_u32(&mut m, "qwen4exp.nextn_predict_layers", 2);
        assert!(Qwen4ExpConfig::from_gguf(&gguf(m)).is_err());
    }

    #[test]
    fn ignores_other_architectures() {
        let mut m = qwen4_metadata();
        m.insert(
            "general.architecture".into(),
            GgufValue::String("llama".into()),
        );
        assert!(Qwen4ExpConfig::from_gguf(&gguf(m)).unwrap().is_none());
    }

    #[test]
    fn tensor_names_match_gguf_map() {
        assert_eq!(
            Qwen4ExpTensor::TokenEmbd.name(None).unwrap(),
            "token_embd.weight"
        );
        assert_eq!(
            Qwen4ExpTensor::PerLayerTokenEmbd.name(None).unwrap(),
            "per_layer_token_embd.weight"
        );
        assert_eq!(
            Qwen4ExpTensor::AttnQkvGate.name(Some(0)).unwrap(),
            "blk.0.attn_qkv_gate.weight"
        );
        assert_eq!(
            Qwen4ExpTensor::SsmBetaAlpha.name(Some(7)).unwrap(),
            "blk.7.ssm_beta_alpha.weight"
        );
        assert_eq!(
            Qwen4ExpTensor::SsmDt.name(Some(4)).unwrap(),
            "blk.4.ssm_dt.bias"
        );
        assert_eq!(Qwen4ExpTensor::SsmA.name(Some(4)).unwrap(), "blk.4.ssm_a");
        assert_eq!(
            Qwen4ExpTensor::IndexerQProj.name(Some(3)).unwrap(),
            "blk.3.indexer.q_proj.weight"
        );
        assert_eq!(
            Qwen4ExpTensor::PleNormConv.name(Some(1)).unwrap(),
            "blk.1.ple_norm_conv.weight"
        );
        assert_eq!(
            Qwen4ExpTensor::NextnEhProj.name(Some(40)).unwrap(),
            "blk.40.nextn.eh_proj.weight"
        );
        assert_eq!(
            Qwen4ExpTensor::OutputHcNorm.name(None).unwrap(),
            "output_hc_norm.weight"
        );
        assert!(Qwen4ExpTensor::AttnQ.name(None).is_err());
        assert!(!Qwen4ExpTensor::TokenEmbd.is_per_layer());
        assert!(Qwen4ExpTensor::AttnQ.is_per_layer());
    }
}
