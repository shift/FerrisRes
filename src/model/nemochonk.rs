//! NemoChonk-Nano-95B-A7B (`nemochonk`) hyperparameters, validation and tensor names.
//!
//! Mirrors `llama_model_nemochonk::load_arch_hparams` and
//! `load_arch_tensors` in llama.cpp commit `80ca635e` (`src/models/nemochonk.cpp`).
//! The metadata is authoritative: the Mistral-format source config has more
//! layers (including MTP) than the released GGUF, so nothing here is inferred
//! from a sibling `params.json`.
//!
//! The architecture is a hybrid stack:
//!
//! * every block runs a 3-stream hyper-connection read/write around attention;
//! * a layer with `attention.head_count_kv == 0` is GDP (gated DeltaNet with
//!   three Householder updates per token); any other value is dense MQA with a
//!   lightning indexer that only activates once the cache exceeds `top_k`;
//! * a layer with a non-zero `expert_feed_forward_length` is latent MoE;
//!   a non-zero `feed_forward_length` is a dense squared-ReLU FFN; both zero
//!   means the block has no FFN at all.
//!
//! NemoChonk has no position embedding (`n_rot` is unused); the released
//! checkpoint also has no MTP head, but the metadata validates an MTP block
//! when `nextn_predict_layers` is present.

use std::collections::HashSet;

use crate::error::{FerrisResError, Result};
use crate::model::gguf::{GgufFile, GgufValue};

/// GGUF `general.architecture` value.
pub const NEMOCHONK_ARCH: &str = "nemochonk";

/// Householder updates per token in a GDP layer (the reference fixes it).
pub const NEMOCHONK_HOUSEHOLDER_COUNT: usize = 3;
/// Activation clamp for the squared ReLU (`relu_clamp` in the reference).
pub const NEMOCHONK_RELU_CLAMP: f32 = 16.0;
/// Hyper-connection stream count (the reference requires exactly three).
pub const NEMOCHONK_HC_MULT: usize = 3;
/// `ssm.state_size` (reference requires 128).
pub const NEMOCHONK_SSM_STATE_SIZE: usize = 128;
/// `ssm.conv_kernel` (reference requires 4).
pub const NEMOCHONK_SSM_CONV_KERNEL: usize = 4;
/// `expert_shared_count` (reference requires one shared expert).
pub const NEMOCHONK_EXPERT_SHARED_COUNT: usize = 1;
/// `expert_gating_func == 2` means sigmoid in llama.cpp.
pub const NEMOCHONK_GATING_SIGMOID: u32 = 2;

/// Everything `load_arch_hparams` stores for a nemochonk model.
#[derive(Debug, Clone, PartialEq)]
pub struct NemoChonkConfig {
    /// `block_count`, including any MTP block.
    pub n_layer_all: usize,
    /// `nextn_predict_layers` (0 or 1).
    pub n_nextn: usize,
    /// Trunk blocks: `block_count - nextn_predict_layers`.
    pub n_layer: usize,

    pub n_embd: usize,
    pub n_ctx: usize,
    /// `nemochonk.vocab_size`, when the header carries it. Tensor row counts
    /// stay authoritative for the embedding and output matrices.
    pub vocab_size: Option<usize>,

    /// `attention.head_count`, one per stored block (scalar expanded).
    pub head_count: Vec<usize>,
    /// `attention.head_count_kv`, one per stored block. Zero marks a GDP
    /// layer, one marks dense MQA.
    pub head_count_kv: Vec<usize>,
    pub n_embd_head_k: usize,
    pub n_embd_head_v: usize,

    /// `feed_forward_length` per block: dense FFN width, or zero.
    pub feed_forward_length: Vec<usize>,
    /// `expert_feed_forward_length` per block: MoE width, or zero.
    pub expert_feed_forward_length: Vec<usize>,
    /// `expert_used_count` per block (scalar expanded).
    pub expert_used_count: Vec<usize>,
    pub n_expert: usize,
    pub n_expert_shared: usize,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub expert_gating_func: u32,
    pub moe_latent_size: usize,
    /// `router_bias_space`: `"score"` or `"logit"`.
    pub router_bias_space: String,
    /// True when the router bias is added to logits before softmax.
    pub router_bias_on_logits: bool,

    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_top_k: usize,

    pub ssm_d_conv: usize,
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    pub ssm_dt_rank: usize,
    pub ssm_n_group: usize,
    /// Optional `ssm.decay_min`; negative values clamp the decay.
    pub ssm_decay_min: f32,
    pub ssm_householder_count: usize,

    /// Hyper-connection stream count (always 3 for this architecture).
    pub hc_mult: usize,
    /// Fixed squared-ReLU clamp (always 16 for this architecture).
    pub relu_clamp: f32,

    pub rope_freq_base: f32,
    pub norm_rms_eps: f32,
    pub norm_eps: f32,

    /// Derived `head_count_kv == 0` mask, one per stored block.
    pub is_recr_impl: Vec<bool>,
}

impl NemoChonkConfig {
    /// Parse the nemochonk metadata, or return `None` when this is a different
    /// architecture.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Option<Self>> {
        if gguf.architecture() != NEMOCHONK_ARCH {
            return Ok(None);
        }

        let key = |suffix: &str| format!("{}.{}", NEMOCHONK_ARCH, suffix);

        let n_layer_all = scalar_u64(gguf, &key("block_count"))? as usize;
        if n_layer_all == 0 {
            return Err(FerrisResError::Shape(
                "nemochonk.block_count must be greater than zero".into(),
            ));
        }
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
        let n_ctx = scalar_u64(gguf, &key("context_length"))? as usize;
        let vocab_size = optional_scalar_u64(gguf, &key("vocab_size"))?.map(|v| v as usize);

        let head_count = per_layer_u64(gguf, &key("attention.head_count"), n_layer_all, false, 0)?;
        let head_count_kv_missing = !gguf.metadata.contains_key(&key("attention.head_count_kv"));
        let head_count_kv =
            per_layer_u64(gguf, &key("attention.head_count_kv"), n_layer_all, false, 0)?;
        let head_count_kv = if head_count_kv_missing {
            head_count.clone()
        } else {
            head_count_kv
        };

        let n_embd_head_k = scalar_u64(gguf, &key("attention.key_length"))? as usize;
        let n_embd_head_v = scalar_u64(gguf, &key("attention.value_length"))? as usize;

        let n_expert = optional_scalar_u64(gguf, &key("expert_count"))?.unwrap_or(0) as usize;
        let n_expert_shared = scalar_u64(gguf, &key("expert_shared_count"))? as usize;
        let expert_used_count =
            per_layer_u64(gguf, &key("expert_used_count"), n_layer_all, false, 0)?;
        let feed_forward_length =
            per_layer_u64(gguf, &key("feed_forward_length"), n_layer_all, false, 0)?;
        let expert_feed_forward_length = per_layer_u64(
            gguf,
            &key("expert_feed_forward_length"),
            n_layer_all,
            true,
            0,
        )?;

        let expert_weights_scale = scalar_f64(gguf, &key("expert_weights_scale"))? as f32;
        let expert_weights_norm = scalar_bool(gguf, &key("expert_weights_norm"))?;
        let expert_gating_func = scalar_u64(gguf, &key("expert_gating_func"))? as u32;
        let moe_latent_size =
            optional_scalar_u64(gguf, &key("moe_latent_size"))?.unwrap_or(0) as usize;

        let router_bias_space = match gguf.metadata.get(&key("router_bias_space")) {
            Some(GgufValue::String(s)) => s.clone(),
            Some(_) => {
                return Err(FerrisResError::Shape(format!(
                    "GGUF key '{}' is not a string",
                    key("router_bias_space")
                )))
            }
            None => "score".to_string(),
        };
        if router_bias_space != "score" && router_bias_space != "logit" {
            return Err(FerrisResError::Shape(format!(
                "unsupported NemoChonk router_bias_space '{}'; expected 'score' or 'logit'",
                router_bias_space
            )));
        }
        let router_bias_on_logits = router_bias_space == "logit";

        let indexer_n_head = scalar_u64(gguf, &key("attention.indexer.head_count"))? as usize;
        let indexer_head_size = scalar_u64(gguf, &key("attention.indexer.key_length"))? as usize;
        let indexer_top_k = scalar_u64(gguf, &key("attention.indexer.top_k"))? as usize;

        let ssm_d_conv = scalar_u64(gguf, &key("ssm.conv_kernel"))? as usize;
        let ssm_d_inner = scalar_u64(gguf, &key("ssm.inner_size"))? as usize;
        let ssm_d_state = scalar_u64(gguf, &key("ssm.state_size"))? as usize;
        let ssm_dt_rank = scalar_u64(gguf, &key("ssm.time_step_rank"))? as usize;
        let ssm_n_group = scalar_u64(gguf, &key("ssm.group_count"))? as usize;
        let ssm_decay_min = optional_scalar_f64(gguf, &key("ssm.decay_min"))?.unwrap_or(0.0) as f32;

        let hc_mult = scalar_u64(gguf, &key("hyper_connection.count"))? as usize;

        let rope_freq_base =
            optional_scalar_f64(gguf, &key("rope.freq_base"))?.unwrap_or(10_000.0) as f32;
        let norm_rms_eps = scalar_f64(gguf, &key("attention.layer_norm_rms_epsilon"))? as f32;
        let norm_eps = scalar_f64(gguf, &key("attention.layer_norm_epsilon"))? as f32;

        let is_recr_impl = head_count_kv.iter().map(|&kv| kv == 0).collect();

        let cfg = Self {
            n_layer_all,
            n_nextn,
            n_layer,
            n_embd,
            n_ctx,
            vocab_size,
            head_count,
            head_count_kv,
            n_embd_head_k,
            n_embd_head_v,
            feed_forward_length,
            expert_feed_forward_length,
            expert_used_count,
            n_expert,
            n_expert_shared,
            expert_weights_scale,
            expert_weights_norm,
            expert_gating_func,
            moe_latent_size,
            router_bias_space,
            router_bias_on_logits,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            ssm_d_conv,
            ssm_d_inner,
            ssm_d_state,
            ssm_dt_rank,
            ssm_n_group,
            ssm_decay_min,
            ssm_householder_count: NEMOCHONK_HOUSEHOLDER_COUNT,
            hc_mult,
            relu_clamp: NEMOCHONK_RELU_CLAMP,
            rope_freq_base,
            norm_rms_eps,
            norm_eps,
            is_recr_impl,
        };
        cfg.validate()?;
        Ok(Some(cfg))
    }

    /// Every relationship `llama_model_nemochonk::load_arch_hparams` checks.
    pub fn validate(&self) -> Result<()> {
        if self.n_layer_all == 0 {
            return Err(FerrisResError::Shape(
                "nemochonk.block_count must be greater than zero".into(),
            ));
        }
        if self.n_nextn > 1 {
            return Err(FerrisResError::Shape(format!(
                "nextn_predict_layers {} is unsupported; NemoChonk has at most one MTP block",
                self.n_nextn
            )));
        }
        if self.n_nextn > self.n_layer_all || self.n_layer != self.n_layer_all - self.n_nextn {
            return Err(FerrisResError::Shape(format!(
                "invalid NemoChonk layer counts: block_count={}, nextn={}, trunk={}",
                self.n_layer_all, self.n_nextn, self.n_layer
            )));
        }
        if self.n_layer == 0 {
            return Err(FerrisResError::Shape(
                "NemoChonk needs at least one trunk block".into(),
            ));
        }
        if self.n_embd == 0 {
            return Err(FerrisResError::Shape(
                "invalid NemoChonk embedding_length 0".into(),
            ));
        }

        if self.indexer_n_head == 0 || self.indexer_head_size == 0 || self.indexer_top_k == 0 {
            return Err(FerrisResError::Shape(format!(
                "invalid NemoChonk indexer dimensions: attention.indexer.head_count={}, \
                 attention.indexer.key_length={}, attention.indexer.top_k={}",
                self.indexer_n_head, self.indexer_head_size, self.indexer_top_k
            )));
        }

        if self.ssm_d_state != NEMOCHONK_SSM_STATE_SIZE {
            return Err(FerrisResError::Shape(format!(
                "unsupported NemoChonk ssm.state_size {}; expected {}",
                self.ssm_d_state, NEMOCHONK_SSM_STATE_SIZE
            )));
        }
        if self.ssm_dt_rank != self.ssm_n_group {
            return Err(FerrisResError::Shape(format!(
                "unsupported NemoChonk ssm.time_step_rank {} != ssm.group_count {}",
                self.ssm_dt_rank, self.ssm_n_group
            )));
        }
        if self.ssm_n_group == 0 || self.ssm_n_group > 256 {
            return Err(FerrisResError::Shape(format!(
                "unsupported NemoChonk ssm.group_count {}; expected 1..=256",
                self.ssm_n_group
            )));
        }
        if self.ssm_d_inner != 64 * self.ssm_n_group {
            return Err(FerrisResError::Shape(format!(
                "unsupported NemoChonk ssm.inner_size {}; expected 64 * group_count = {}",
                self.ssm_d_inner,
                64 * self.ssm_n_group
            )));
        }
        if self.ssm_d_conv != NEMOCHONK_SSM_CONV_KERNEL {
            return Err(FerrisResError::Shape(format!(
                "unsupported NemoChonk ssm.conv_kernel {}; expected {}",
                self.ssm_d_conv, NEMOCHONK_SSM_CONV_KERNEL
            )));
        }
        if self.ssm_householder_count != NEMOCHONK_HOUSEHOLDER_COUNT {
            return Err(FerrisResError::Shape(format!(
                "unsupported NemoChonk householder count {}; expected {}",
                self.ssm_householder_count, NEMOCHONK_HOUSEHOLDER_COUNT
            )));
        }
        if self.hc_mult != NEMOCHONK_HC_MULT {
            return Err(FerrisResError::Shape(format!(
                "unsupported NemoChonk hyper_connection.count {}; expected {}",
                self.hc_mult, NEMOCHONK_HC_MULT
            )));
        }
        if self.relu_clamp != NEMOCHONK_RELU_CLAMP {
            return Err(FerrisResError::Shape(format!(
                "unsupported NemoChonk relu clamp {}; expected {}",
                self.relu_clamp, NEMOCHONK_RELU_CLAMP
            )));
        }

        if self.expert_gating_func != NEMOCHONK_GATING_SIGMOID {
            return Err(FerrisResError::Shape(format!(
                "unsupported NemoChonk expert_gating_func {}; expected {} (sigmoid)",
                self.expert_gating_func, NEMOCHONK_GATING_SIGMOID
            )));
        }
        if self.n_expert_shared != NEMOCHONK_EXPERT_SHARED_COUNT {
            return Err(FerrisResError::Shape(format!(
                "unsupported NemoChonk expert_shared_count {}; expected {}",
                self.n_expert_shared, NEMOCHONK_EXPERT_SHARED_COUNT
            )));
        }
        if !(self.norm_rms_eps.is_finite() && self.norm_rms_eps > 0.0) {
            return Err(FerrisResError::Shape(format!(
                "attention.layer_norm_rms_epsilon must be positive and finite, got {}",
                self.norm_rms_eps
            )));
        }
        if !(self.norm_eps.is_finite() && self.norm_eps > 0.0) {
            return Err(FerrisResError::Shape(format!(
                "attention.layer_norm_epsilon must be positive and finite, got {}",
                self.norm_eps
            )));
        }
        if !(self.rope_freq_base.is_finite() && self.rope_freq_base > 0.0) {
            return Err(FerrisResError::Shape(format!(
                "rope.freq_base must be positive and finite, got {}",
                self.rope_freq_base
            )));
        }

        for (name, len) in [
            ("attention.head_count", self.head_count.len()),
            ("attention.head_count_kv", self.head_count_kv.len()),
            ("feed_forward_length", self.feed_forward_length.len()),
            (
                "expert_feed_forward_length",
                self.expert_feed_forward_length.len(),
            ),
            ("expert_used_count", self.expert_used_count.len()),
            ("is_recr_impl", self.is_recr_impl.len()),
        ] {
            if len != self.n_layer_all {
                return Err(FerrisResError::Shape(format!(
                    "nemochonk.{} has {} entries, expected block_count {}",
                    name, len, self.n_layer_all
                )));
            }
        }

        let head_count_0 = self.head_count[0];
        if head_count_0 == 0 || self.n_embd_head_k == 0 || self.n_embd_head_v == 0 {
            return Err(FerrisResError::Shape(format!(
                "invalid NemoChonk attention dimensions: attention.head_count={}, \
                 attention.key_length={}, attention.value_length={}",
                head_count_0, self.n_embd_head_k, self.n_embd_head_v
            )));
        }
        if self.n_embd_head_k != self.n_embd_head_v {
            return Err(FerrisResError::Shape(format!(
                "invalid NemoChonk attention dimensions: attention.key_length {} != \
                 attention.value_length {}",
                self.n_embd_head_k, self.n_embd_head_v
            )));
        }

        for il in 0..self.n_layer_all {
            let recurrent = self.is_recr_impl[il];
            let expected_recurrent = self.head_count_kv[il] == 0;
            if recurrent != expected_recurrent {
                return Err(FerrisResError::Shape(format!(
                    "NemoChonk layer {} recurrent mask disagrees with head_count_kv {}",
                    il, self.head_count_kv[il]
                )));
            }

            if il >= self.n_layer
                && (recurrent
                    || self.expert_feed_forward_length[il] == 0
                    || self.feed_forward_length[il] != 0)
            {
                return Err(FerrisResError::Shape(format!(
                    "expected a NemoChonk MTP attention and MoE layer at block {} \
                     (head_count_kv={}, feed_forward_length={}, expert_feed_forward_length={})",
                    il,
                    self.head_count_kv[il],
                    self.feed_forward_length[il],
                    self.expert_feed_forward_length[il]
                )));
            }

            if !recurrent && (self.head_count_kv[il] != 1 || self.head_count[il] != head_count_0) {
                return Err(FerrisResError::Shape(format!(
                    "invalid NemoChonk attention head counts in layer {}: \
                     attention.head_count={}, attention.head_count_kv={} (expected {} and 1)",
                    il, self.head_count[il], self.head_count_kv[il], head_count_0
                )));
            }

            if self.expert_feed_forward_length[il] == 0 {
                continue;
            }
            let used = self.expert_used_count[il];
            if self.n_expert == 0 || used == 0 || used > self.n_expert {
                return Err(FerrisResError::Shape(format!(
                    "invalid NemoChonk expert_used_count in layer {}: {} of {} experts",
                    il, used, self.n_expert
                )));
            }
            if self.moe_latent_size == 0 {
                return Err(FerrisResError::Shape(format!(
                    "invalid NemoChonk expert dimensions in layer {}: moe_latent_size 0",
                    il
                )));
            }
        }

        Ok(())
    }

    /// Trunk block count (`block_count - nextn_predict_layers`).
    pub fn n_layer(&self) -> usize {
        self.n_layer
    }

    /// `attention.head_count` of the first block, matching `hparams.n_head()`.
    pub fn n_head(&self) -> usize {
        self.head_count.first().copied().unwrap_or(0)
    }

    pub fn n_head_at(&self, il: usize) -> usize {
        self.head_count.get(il).copied().unwrap_or(0)
    }

    pub fn n_head_kv(&self, il: usize) -> usize {
        self.head_count_kv.get(il).copied().unwrap_or(0)
    }

    pub fn n_ff(&self, il: usize) -> usize {
        self.feed_forward_length.get(il).copied().unwrap_or(0)
    }

    pub fn n_ff_exp(&self, il: usize) -> usize {
        self.expert_feed_forward_length
            .get(il)
            .copied()
            .unwrap_or(0)
    }

    pub fn n_expert_used(&self, il: usize) -> usize {
        self.expert_used_count.get(il).copied().unwrap_or(0)
    }

    /// GDP layers (`attention.head_count_kv == 0`).
    pub fn is_recurrent(&self, il: usize) -> bool {
        self.is_recr_impl.get(il).copied().unwrap_or(false)
    }

    /// Dense MQA layers (`attention.head_count_kv != 0`).
    pub fn is_full_attention(&self, il: usize) -> bool {
        !self.is_recurrent(il)
    }

    /// Whether the block has any FFN at all (dense or MoE).
    pub fn has_ffn(&self, il: usize) -> bool {
        self.n_ff(il) > 0 || self.n_ff_exp(il) > 0
    }

    /// Whether the block is a latent MoE block.
    pub fn is_moe(&self, il: usize) -> bool {
        self.n_ff_exp(il) > 0
    }

    /// Whether the block is a dense squared-ReLU FFN block.
    pub fn is_dense_ffn(&self, il: usize) -> bool {
        self.n_ff_exp(il) == 0 && self.n_ff(il) > 0
    }

    /// SSM key width (`d_state * n_group`).
    pub fn ssm_key_dim(&self) -> usize {
        self.ssm_d_state * self.ssm_n_group
    }

    /// SSM value width (`ssm.inner_size`, i.e. `v_head_dim * n_group`).
    pub fn ssm_value_dim(&self) -> usize {
        self.ssm_d_inner
    }

    /// Value head width (`v` in the GDP graph).
    pub fn ssm_value_head_dim(&self) -> usize {
        if self.ssm_n_group == 0 {
            0
        } else {
            self.ssm_d_inner / self.ssm_n_group
        }
    }

    /// SSM convolution channels: `h * (d + r * (d + v))`.
    pub fn ssm_conv_dim(&self) -> usize {
        self.ssm_n_group
            * (self.ssm_d_state
                + self.ssm_householder_count * (self.ssm_d_state + self.ssm_value_head_dim()))
    }

    /// Rows of the query projection in layer `il`.
    pub fn attn_q_rows(&self, il: usize) -> usize {
        if self.is_recurrent(il) {
            self.ssm_n_group * self.ssm_d_state
        } else {
            self.n_head_at(il) * self.n_embd_head_k
        }
    }

    /// Rows of the key projection in layer `il`.
    pub fn attn_k_rows(&self, il: usize) -> usize {
        if self.is_recurrent(il) {
            self.ssm_n_group * self.ssm_d_state * self.ssm_householder_count
        } else {
            self.n_head_kv(il) * self.n_embd_head_k
        }
    }

    /// Rows of the value projection in layer `il`.
    pub fn attn_v_rows(&self, il: usize) -> usize {
        if self.is_recurrent(il) {
            self.ssm_n_group * self.ssm_value_head_dim() * self.ssm_householder_count
        } else {
            self.n_head_kv(il) * self.n_embd_head_v
        }
    }

    /// Rows of the attention output projection in layer `il`.
    pub fn attn_out_rows(&self, il: usize) -> usize {
        if self.is_recurrent(il) {
            self.ssm_value_dim()
        } else {
            self.n_head_at(il) * self.n_embd_head_v
        }
    }
}

pub(crate) fn missing(key: &str) -> FerrisResError {
    FerrisResError::Shape(format!("missing GGUF metadata key '{}'", key))
}

pub(crate) fn scalar_u64(gguf: &GgufFile, key: &str) -> Result<u64> {
    let v = gguf.metadata.get(key).ok_or_else(|| missing(key))?;
    scalar_u64_value(v, key)
}

pub(crate) fn optional_scalar_u64(gguf: &GgufFile, key: &str) -> Result<Option<u64>> {
    gguf.metadata
        .get(key)
        .map(|v| scalar_u64_value(v, key))
        .transpose()
}

pub(crate) fn scalar_f64(gguf: &GgufFile, key: &str) -> Result<f64> {
    let v = gguf.metadata.get(key).ok_or_else(|| missing(key))?;
    scalar_f64_value(v, key)
}

pub(crate) fn optional_scalar_f64(gguf: &GgufFile, key: &str) -> Result<Option<f64>> {
    gguf.metadata
        .get(key)
        .map(|v| scalar_f64_value(v, key))
        .transpose()
}

pub(crate) fn scalar_bool(gguf: &GgufFile, key: &str) -> Result<bool> {
    let v = gguf.metadata.get(key).ok_or_else(|| missing(key))?;
    match v {
        GgufValue::Bool(b) => Ok(*b),
        GgufValue::UInt8(n) => Ok(*n != 0),
        GgufValue::Int8(n) => Ok(*n != 0),
        GgufValue::UInt16(n) => Ok(*n != 0),
        GgufValue::Int16(n) => Ok(*n != 0),
        GgufValue::UInt32(n) => Ok(*n != 0),
        GgufValue::Int32(n) => Ok(*n != 0),
        GgufValue::UInt64(n) => Ok(*n != 0),
        GgufValue::Int64(n) => Ok(*n != 0),
        _ => Err(FerrisResError::Shape(format!(
            "GGUF key '{}' is not a boolean",
            key
        ))),
    }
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

/// Read a scalar or a per-layer array. A scalar repeats for every block; an
/// array must have exactly `n_layer` entries, matching `ml.get_key_or_arr`.
pub(crate) fn per_layer_u64(
    gguf: &GgufFile,
    key: &str,
    n_layer: usize,
    required: bool,
    default: u64,
) -> Result<Vec<usize>> {
    let Some(v) = gguf.metadata.get(key) else {
        if required {
            return Err(missing(key));
        }
        return Ok(vec![default as usize; n_layer]);
    };
    match v {
        GgufValue::Array(items) => {
            if items.len() != n_layer {
                return Err(FerrisResError::Shape(format!(
                    "GGUF key '{}' has {} array entries, expected block_count {}",
                    key,
                    items.len(),
                    n_layer
                )));
            }
            items
                .iter()
                .map(|x| scalar_u64_value(x, key).map(|n| n as usize))
                .collect()
        }
        _ => {
            let value = scalar_u64_value(v, key)? as usize;
            Ok(vec![value; n_layer])
        }
    }
}

// ---------------------------------------------------------------------------
// Tensor names
// ---------------------------------------------------------------------------

/// Every tensor the nemochonk loaders know about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NemoChonkTensor {
    TokenEmbd,
    Output,
    OutputNorm,
    HcHeadRead,

    AttnNorm,
    HcAttnRead,
    HcAttnWrite,
    HcAttnMix,

    AttnQ,
    AttnK,
    AttnV,
    AttnOutput,
    AttnGate,

    SsmConv1d,
    SsmAlpha,
    SsmBeta,
    SsmA,
    SsmDt,
    SsmNorm,

    IndexerQNorm,
    IndexerQNormBias,
    IndexerKNorm,
    IndexerKNormBias,
    IndexerAttnQB,
    IndexerAttnK,
    IndexerProj,

    FfnNorm,
    HcFfnRead,
    HcFfnWrite,
    HcFfnMix,
    FfnUp,
    FfnDown,

    HcMoeRead,
    FfnPreExpNorm,
    FfnGateInp,
    FfnExpProbsB,
    FfnLatentDown,
    FfnLatentUp,
    FfnRoutedNorm,
    FfnUpExps,
    FfnDownExps,
    FfnUpShexp,
    FfnDownShexp,

    NextnEhProj,
    NextnEnorm,
    NextnHnorm,
    NextnSharedHeadNorm,
}

impl NemoChonkTensor {
    /// GGUF name. `layer` is required for repeating tensors and ignored for
    /// global embedding/output tensors.
    pub fn name(self, layer: Option<usize>) -> Result<String> {
        use NemoChonkTensor::*;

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
            OutputNorm => global("output_norm.weight"),
            HcHeadRead => global("hc_head_read.weight"),

            AttnNorm => block("attn_norm.weight"),
            HcAttnRead => block("hc_attn_read.weight"),
            HcAttnWrite => block("hc_attn_write.weight"),
            HcAttnMix => block("hc_attn_mix.weight"),

            AttnQ => block("attn_q.weight"),
            AttnK => block("attn_k.weight"),
            AttnV => block("attn_v.weight"),
            AttnOutput => block("attn_output.weight"),
            AttnGate => block("attn_gate.weight"),

            SsmConv1d => block("ssm_conv1d.weight"),
            SsmAlpha => block("ssm_alpha.weight"),
            SsmBeta => block("ssm_beta.weight"),
            SsmA => block("ssm_a.weight"),
            SsmDt => block("ssm_dt.bias"),
            SsmNorm => block("ssm_norm.weight"),

            IndexerQNorm => block("indexer.q_norm.weight"),
            IndexerQNormBias => block("indexer.q_norm.bias"),
            IndexerKNorm => block("indexer.k_norm.weight"),
            IndexerKNormBias => block("indexer.k_norm.bias"),
            IndexerAttnQB => block("indexer.attn_q_b.weight"),
            IndexerAttnK => block("indexer.attn_k.weight"),
            IndexerProj => block("indexer.proj.weight"),

            FfnNorm => block("ffn_norm.weight"),
            HcFfnRead => block("hc_ffn_read.weight"),
            HcFfnWrite => block("hc_ffn_write.weight"),
            HcFfnMix => block("hc_ffn_mix.weight"),
            FfnUp => block("ffn_up.weight"),
            FfnDown => block("ffn_down.weight"),

            HcMoeRead => block("hc_moe_read.weight"),
            FfnPreExpNorm => block("ffn_pre_exp_norm.weight"),
            FfnGateInp => block("ffn_gate_inp.weight"),
            FfnExpProbsB => block("exp_probs_b.bias"),
            FfnLatentDown => block("ffn_latent_down.weight"),
            FfnLatentUp => block("ffn_latent_up.weight"),
            FfnRoutedNorm => block("ffn_routed_norm.weight"),
            FfnUpExps => block("ffn_up_exps.weight"),
            FfnDownExps => block("ffn_down_exps.weight"),
            FfnUpShexp => block("ffn_up_shexp.weight"),
            FfnDownShexp => block("ffn_down_shexp.weight"),

            NextnEhProj => block("nextn.eh_proj.weight"),
            NextnEnorm => block("nextn.enorm.weight"),
            NextnHnorm => block("nextn.hnorm.weight"),
            NextnSharedHeadNorm => block("nextn.shared_head_norm.weight"),
        }
    }

    /// Whether this tensor repeats per block.
    pub fn is_per_layer(self) -> bool {
        !matches!(
            self,
            Self::TokenEmbd | Self::Output | Self::OutputNorm | Self::HcHeadRead
        )
    }
}

/// Validate a set of GGUF tensor names against the model's per-layer layout,
/// returning every missing or unexpected tensor in a single error.
///
/// The reference only checks tensor shapes while loading; this helper makes
/// header-only validation possible (the 95B checkpoint cannot fit on small
/// machines) and gives the same refusal for a mismatched tensor map.
pub fn validate_tensor_names(cfg: &NemoChonkConfig, names: &[&str]) -> Result<()> {
    let mut present: HashSet<&str> = names.iter().copied().collect();
    let mut missing = Vec::new();
    let mut expected = Vec::new();

    let mut expect = |t: NemoChonkTensor, layer: Option<usize>| -> Result<()> {
        let name = t.name(layer)?;
        if !present.remove(name.as_str()) {
            missing.push(name.clone());
        }
        expected.push(name);
        Ok(())
    };

    expect(NemoChonkTensor::TokenEmbd, None)?;
    expect(NemoChonkTensor::Output, None)?;
    if cfg.n_nextn == 0 {
        expect(NemoChonkTensor::OutputNorm, None)?;
        expect(NemoChonkTensor::HcHeadRead, None)?;
    }

    for il in 0..cfg.n_layer_all {
        let il = Some(il);
        let draft = il.unwrap_or(0) >= cfg.n_layer;
        expect(NemoChonkTensor::AttnNorm, il)?;
        if !draft {
            expect(NemoChonkTensor::HcAttnRead, il)?;
            expect(NemoChonkTensor::HcAttnWrite, il)?;
            expect(NemoChonkTensor::HcAttnMix, il)?;
        } else {
            expect(NemoChonkTensor::NextnEhProj, il)?;
            expect(NemoChonkTensor::NextnEnorm, il)?;
            expect(NemoChonkTensor::NextnHnorm, il)?;
            expect(NemoChonkTensor::NextnSharedHeadNorm, il)?;
        }

        let layer = il.unwrap_or(0);
        if cfg.is_recurrent(layer) {
            expect(NemoChonkTensor::AttnQ, il)?;
            expect(NemoChonkTensor::AttnK, il)?;
            expect(NemoChonkTensor::AttnV, il)?;
            expect(NemoChonkTensor::AttnOutput, il)?;
            expect(NemoChonkTensor::AttnGate, il)?;
            expect(NemoChonkTensor::SsmConv1d, il)?;
            expect(NemoChonkTensor::SsmAlpha, il)?;
            expect(NemoChonkTensor::SsmBeta, il)?;
            expect(NemoChonkTensor::SsmA, il)?;
            expect(NemoChonkTensor::SsmDt, il)?;
            expect(NemoChonkTensor::SsmNorm, il)?;
        } else {
            expect(NemoChonkTensor::AttnQ, il)?;
            expect(NemoChonkTensor::AttnK, il)?;
            expect(NemoChonkTensor::AttnV, il)?;
            expect(NemoChonkTensor::AttnOutput, il)?;
            expect(NemoChonkTensor::IndexerQNorm, il)?;
            expect(NemoChonkTensor::IndexerQNormBias, il)?;
            expect(NemoChonkTensor::IndexerKNorm, il)?;
            expect(NemoChonkTensor::IndexerKNormBias, il)?;
            expect(NemoChonkTensor::IndexerAttnQB, il)?;
            expect(NemoChonkTensor::IndexerAttnK, il)?;
            expect(NemoChonkTensor::IndexerProj, il)?;
        }

        if !cfg.has_ffn(layer) {
            continue;
        }
        expect(NemoChonkTensor::FfnNorm, il)?;
        if !draft {
            expect(NemoChonkTensor::HcFfnRead, il)?;
            expect(NemoChonkTensor::HcFfnWrite, il)?;
            expect(NemoChonkTensor::HcFfnMix, il)?;
        }
        if cfg.is_dense_ffn(layer) {
            expect(NemoChonkTensor::FfnUp, il)?;
            expect(NemoChonkTensor::FfnDown, il)?;
        } else {
            if !draft {
                expect(NemoChonkTensor::HcMoeRead, il)?;
            }
            expect(NemoChonkTensor::FfnPreExpNorm, il)?;
            expect(NemoChonkTensor::FfnGateInp, il)?;
            expect(NemoChonkTensor::FfnExpProbsB, il)?;
            expect(NemoChonkTensor::FfnLatentDown, il)?;
            expect(NemoChonkTensor::FfnLatentUp, il)?;
            expect(NemoChonkTensor::FfnRoutedNorm, il)?;
            expect(NemoChonkTensor::FfnUpExps, il)?;
            expect(NemoChonkTensor::FfnDownExps, il)?;
            expect(NemoChonkTensor::FfnUpShexp, il)?;
            expect(NemoChonkTensor::FfnDownShexp, il)?;
        }
    }

    let mut unexpected: Vec<&str> = present.into_iter().collect();
    unexpected.sort_unstable();
    if !missing.is_empty() || !unexpected.is_empty() {
        let mut parts = Vec::new();
        if !missing.is_empty() {
            missing.sort();
            parts.push(format!("missing: {}", missing.join(", ")));
        }
        if !unexpected.is_empty() {
            parts.push(format!("unexpected: {}", unexpected.join(", ")));
        }
        return Err(FerrisResError::Shape(format!(
            "NemoChonk tensor map does not match metadata (expected {} tensors): {}",
            expected.len(),
            parts.join("; ")
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::PathBuf;

    fn push_u32(m: &mut HashMap<String, GgufValue>, key: &str, v: u32) {
        m.insert(key.into(), GgufValue::UInt32(v));
    }

    fn push_f32(m: &mut HashMap<String, GgufValue>, key: &str, v: f32) {
        m.insert(key.into(), GgufValue::Float32(v));
    }

    fn push_arr_u32(m: &mut HashMap<String, GgufValue>, key: &str, values: &[u32]) {
        m.insert(
            key.into(),
            GgufValue::Array(values.iter().map(|&v| GgufValue::UInt32(v)).collect()),
        );
    }

    fn head_count_kv() -> Vec<u32> {
        // Captured AtomicChat header: GDP recurrent layers use 0, full MQA
        // layers use 1.
        let mut kv = vec![0u32; 40];
        for il in [3, 7, 12, 17, 22, 27, 32, 36] {
            kv[il] = 1;
        }
        kv
    }

    fn is_full_attention_layer(il: usize) -> bool {
        matches!(il, 3 | 7 | 12 | 17 | 22 | 27 | 32 | 36)
    }

    fn expert_ffn() -> Vec<u32> {
        #[rustfmt::skip]
        let widths = [
            0, 0, 0, 4096, 4096, 4096, 0, 4096, 4096, 4096,
            4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096,
            4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096,
            4096, 0, 4096, 4096, 4096, 0, 4096, 4096, 0, 0,
        ];
        widths.to_vec()
    }

    fn feed_forward() -> Vec<u32> {
        (0..40)
            .map(|il| {
                if matches!(il, 0 | 1 | 38 | 39) {
                    12288
                } else {
                    0
                }
            })
            .collect()
    }

    /// Metadata keys and values from the AtomicChat IQ2_XXS header.
    fn nemochonk_metadata() -> HashMap<String, GgufValue> {
        let mut m = HashMap::new();
        m.insert(
            "general.architecture".into(),
            GgufValue::String(NEMOCHONK_ARCH.into()),
        );
        push_u32(&mut m, "nemochonk.block_count", 40);
        push_u32(&mut m, "nemochonk.context_length", 1_048_576);
        push_u32(&mut m, "nemochonk.embedding_length", 3072);
        push_arr_u32(&mut m, "nemochonk.feed_forward_length", &feed_forward());
        push_u32(&mut m, "nemochonk.attention.head_count", 16);
        push_arr_u32(
            &mut m,
            "nemochonk.attention.head_count_kv",
            &head_count_kv(),
        );
        push_f32(&mut m, "nemochonk.rope.freq_base", 10_000.0);
        push_f32(
            &mut m,
            "nemochonk.attention.layer_norm_rms_epsilon",
            9.999_999_747_378_752e-6,
        );
        push_u32(&mut m, "nemochonk.attention.key_length", 256);
        push_u32(&mut m, "nemochonk.attention.value_length", 256);
        push_u32(&mut m, "nemochonk.expert_count", 512);
        push_u32(&mut m, "nemochonk.expert_used_count", 10);
        push_u32(&mut m, "nemochonk.expert_shared_count", 1);
        push_arr_u32(
            &mut m,
            "nemochonk.expert_feed_forward_length",
            &expert_ffn(),
        );
        push_f32(&mut m, "nemochonk.expert_weights_scale", 3.16);
        m.insert(
            "nemochonk.expert_weights_norm".into(),
            GgufValue::Bool(true),
        );
        push_u32(&mut m, "nemochonk.expert_gating_func", 2);
        push_u32(&mut m, "nemochonk.moe_latent_size", 768);
        push_u32(&mut m, "nemochonk.attention.indexer.head_count", 4);
        push_u32(&mut m, "nemochonk.attention.indexer.key_length", 128);
        push_u32(&mut m, "nemochonk.attention.indexer.top_k", 2048);
        push_f32(
            &mut m,
            "nemochonk.attention.layer_norm_epsilon",
            9.999_999_974_752_427e-7,
        );
        push_u32(&mut m, "nemochonk.ssm.conv_kernel", 4);
        push_u32(&mut m, "nemochonk.ssm.group_count", 24);
        push_u32(&mut m, "nemochonk.ssm.state_size", 128);
        push_u32(&mut m, "nemochonk.ssm.time_step_rank", 24);
        push_u32(&mut m, "nemochonk.ssm.inner_size", 1536);
        m.insert(
            "nemochonk.router_bias_space".into(),
            GgufValue::String("score".into()),
        );
        push_u32(&mut m, "nemochonk.hyper_connection.count", 3);
        push_u32(&mut m, "nemochonk.vocab_size", 262_144);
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

    fn cfg_of(m: HashMap<String, GgufValue>) -> NemoChonkConfig {
        match NemoChonkConfig::from_gguf(&gguf(m)) {
            Ok(Some(cfg)) => cfg,
            other => panic!("expected parsed NemoChonk config, got {:?}", other),
        }
    }

    #[test]
    fn parses_full_nemochonk_header() {
        let cfg = cfg_of(nemochonk_metadata());
        assert_eq!(cfg.n_layer_all, 40);
        assert_eq!(cfg.n_nextn, 0);
        assert_eq!(cfg.n_layer, 40);
        assert_eq!(cfg.n_embd, 3072);
        assert_eq!(cfg.n_ctx, 1_048_576);
        assert_eq!(cfg.vocab_size, Some(262_144));
        assert_eq!(cfg.n_head(), 16);
        assert_eq!(cfg.n_embd_head_k, 256);
        assert_eq!(cfg.n_embd_head_v, 256);

        assert_eq!(cfg.n_expert, 512);
        assert_eq!(cfg.n_expert_used(3), 10);
        assert_eq!(cfg.n_expert_shared, 1);
        assert!((cfg.expert_weights_scale - 3.16).abs() < 1e-5);
        assert!(cfg.expert_weights_norm);
        assert_eq!(cfg.expert_gating_func, 2);
        assert_eq!(cfg.moe_latent_size, 768);
        assert_eq!(cfg.router_bias_space, "score");
        assert!(!cfg.router_bias_on_logits);

        assert_eq!(cfg.indexer_n_head, 4);
        assert_eq!(cfg.indexer_head_size, 128);
        assert_eq!(cfg.indexer_top_k, 2048);

        assert_eq!(cfg.ssm_d_conv, 4);
        assert_eq!(cfg.ssm_d_state, 128);
        assert_eq!(cfg.ssm_dt_rank, 24);
        assert_eq!(cfg.ssm_n_group, 24);
        assert_eq!(cfg.ssm_d_inner, 1536);
        assert_eq!(cfg.ssm_householder_count, 3);
        assert_eq!(cfg.ssm_key_dim(), 3072);
        assert_eq!(cfg.ssm_value_dim(), 1536);
        assert_eq!(cfg.ssm_value_head_dim(), 64);
        assert_eq!(cfg.ssm_conv_dim(), 16_896);
        assert_eq!(cfg.ssm_decay_min, 0.0);

        assert_eq!(cfg.hc_mult, 3);
        assert_eq!(cfg.relu_clamp, 16.0);
        assert!((cfg.norm_rms_eps - 1e-5).abs() < 1e-7);
        assert!((cfg.norm_eps - 1e-6).abs() < 1e-7);
        assert!((cfg.rope_freq_base - 10_000.0).abs() < 1e-3);

        // Recurrent / full attention layout.
        for il in 0..40 {
            assert_eq!(
                cfg.is_recurrent(il),
                !is_full_attention_layer(il),
                "layer {}",
                il
            );
            assert_eq!(
                cfg.is_full_attention(il),
                is_full_attention_layer(il),
                "layer {}",
                il
            );
        }
        // FFN layout: dense 0/1/38/39, MoE on expert width, attention-only else.
        for il in 0..40 {
            assert_eq!(cfg.is_dense_ffn(il), matches!(il, 0 | 1 | 38 | 39));
            assert_eq!(cfg.is_moe(il), expert_ffn()[il] != 0);
            assert_eq!(cfg.has_ffn(il), cfg.is_dense_ffn(il) || cfg.is_moe(il));
        }
        assert!(!cfg.has_ffn(2));
        assert!(!cfg.has_ffn(6));
        assert!(cfg.is_moe(3));
        assert!(cfg.is_dense_ffn(38));

        assert_eq!(cfg.attn_q_rows(0), 24 * 128);
        assert_eq!(cfg.attn_k_rows(0), 24 * 128 * 3);
        assert_eq!(cfg.attn_v_rows(0), 24 * 64 * 3);
        assert_eq!(cfg.attn_out_rows(0), 1536);
        assert_eq!(cfg.attn_q_rows(3), 16 * 256);
        assert_eq!(cfg.attn_k_rows(3), 256);
        assert_eq!(cfg.attn_v_rows(3), 256);
        assert_eq!(cfg.attn_out_rows(3), 16 * 256);
    }

    #[test]
    fn expands_scalar_per_layer_keys() {
        let mut m = nemochonk_metadata();
        // head_count_kv scalar 1 would make every layer full attention; use an
        // all-full-attention layout to exercise scalar expansion.
        push_u32(&mut m, "nemochonk.attention.head_count_kv", 1);
        push_u32(&mut m, "nemochonk.expert_used_count", 10);
        let cfg = cfg_of(m);
        assert!(cfg.head_count_kv.iter().all(|&kv| kv == 1));
        assert!(cfg.is_recr_impl.iter().all(|&r| !r));
        assert!(cfg.expert_used_count.iter().all(|&n| n == 10));

        // head_count_kv defaults to head_count when absent; a one-head
        // all-full-attention model is the valid shape of that default.
        let mut m = nemochonk_metadata();
        m.remove("nemochonk.attention.head_count_kv");
        push_u32(&mut m, "nemochonk.attention.head_count", 1);
        m.remove("nemochonk.feed_forward_length");
        let cfg = cfg_of(m);
        assert!(cfg.head_count_kv.iter().all(|&kv| kv == 1));
        assert!(cfg.feed_forward_length.iter().all(|&n| n == 0));
        assert!(cfg.is_recr_impl.iter().all(|&r| !r));
    }

    #[test]
    fn accepts_logit_router_bias_and_optional_decay() {
        let mut m = nemochonk_metadata();
        m.insert(
            "nemochonk.router_bias_space".into(),
            GgufValue::String("logit".into()),
        );
        push_f32(&mut m, "nemochonk.ssm.decay_min", -4.0);
        let cfg = cfg_of(m);
        assert_eq!(cfg.router_bias_space, "logit");
        assert!(cfg.router_bias_on_logits);
        assert_eq!(cfg.ssm_decay_min, -4.0);
    }

    #[test]
    fn rejects_unsupported_metadata_by_name() {
        let cases: Vec<(&str, Box<dyn Fn(&mut HashMap<String, GgufValue>)>)> = vec![
            (
                "ssm.state_size",
                Box::new(|m| push_u32(m, "nemochonk.ssm.state_size", 64)),
            ),
            (
                "ssm.time_step_rank",
                Box::new(|m| push_u32(m, "nemochonk.ssm.time_step_rank", 16)),
            ),
            (
                "ssm.group_count",
                Box::new(|m| push_u32(m, "nemochonk.ssm.group_count", 257)),
            ),
            (
                "ssm.inner_size",
                Box::new(|m| push_u32(m, "nemochonk.ssm.inner_size", 1024)),
            ),
            (
                "ssm.conv_kernel",
                Box::new(|m| push_u32(m, "nemochonk.ssm.conv_kernel", 3)),
            ),
            (
                "hyper_connection.count",
                Box::new(|m| push_u32(m, "nemochonk.hyper_connection.count", 4)),
            ),
            (
                "expert_gating_func",
                Box::new(|m| push_u32(m, "nemochonk.expert_gating_func", 1)),
            ),
            (
                "expert_shared_count",
                Box::new(|m| push_u32(m, "nemochonk.expert_shared_count", 2)),
            ),
            (
                "indexer.top_k",
                Box::new(|m| push_u32(m, "nemochonk.attention.indexer.top_k", 0)),
            ),
            (
                "indexer.head_count",
                Box::new(|m| push_u32(m, "nemochonk.attention.indexer.head_count", 0)),
            ),
            (
                "router_bias_space",
                Box::new(|m| {
                    m.insert(
                        "nemochonk.router_bias_space".into(),
                        GgufValue::String("logits".into()),
                    );
                }),
            ),
            (
                "nextn_predict_layers",
                Box::new(|m| push_u32(m, "nemochonk.nextn_predict_layers", 2)),
            ),
            (
                "attention.head_count_kv",
                Box::new(|m| {
                    push_u32(m, "nemochonk.attention.head_count_kv", 2);
                }),
            ),
            (
                "expert_used_count",
                Box::new(|m| {
                    // Every block gets 0 active experts, including MoE layers.
                    push_u32(m, "nemochonk.expert_used_count", 0);
                }),
            ),
            (
                "moe_latent_size",
                Box::new(|m| push_u32(m, "nemochonk.moe_latent_size", 0)),
            ),
            (
                "attention.key_length",
                Box::new(|m| push_u32(m, "nemochonk.attention.key_length", 128)),
            ),
        ];

        for (expected, mutate) in cases {
            let mut m = nemochonk_metadata();
            mutate(&mut m);
            let err = NemoChonkConfig::from_gguf(&gguf(m))
                .expect_err(&format!("expected invalid {}", expected))
                .to_string();
            assert!(
                err.contains(expected),
                "error for {} did not mention it: {}",
                expected,
                err
            );
        }
    }

    #[test]
    fn rejects_missing_and_wrong_length_keys() {
        let mut m = nemochonk_metadata();
        m.remove("nemochonk.attention.layer_norm_epsilon");
        assert!(NemoChonkConfig::from_gguf(&gguf(m)).is_err());

        let mut m = nemochonk_metadata();
        m.remove("nemochonk.expert_gating_func");
        assert!(NemoChonkConfig::from_gguf(&gguf(m)).is_err());

        let mut m = nemochonk_metadata();
        m.insert(
            "nemochonk.expert_feed_forward_length".into(),
            GgufValue::Array(vec![GgufValue::UInt32(4096); 39]),
        );
        assert!(NemoChonkConfig::from_gguf(&gguf(m)).is_err());

        let mut m = nemochonk_metadata();
        m.insert(
            "nemochonk.attention.head_count_kv".into(),
            GgufValue::Array(vec![GgufValue::UInt32(1); 41]),
        );
        assert!(NemoChonkConfig::from_gguf(&gguf(m)).is_err());

        let mut m = nemochonk_metadata();
        m.insert(
            "nemochonk.attention.head_count".into(),
            GgufValue::Array(vec![GgufValue::UInt32(16); 40]),
        );
        // Recurrent and full-attention layers all agree on 16 heads.
        let cfg = cfg_of(m);
        assert!(cfg.head_count.iter().all(|&n| n == 16));
    }

    #[test]
    fn validates_mtp_block_shape() {
        let mut m = nemochonk_metadata();
        push_u32(&mut m, "nemochonk.nextn_predict_layers", 1);
        // Add one MTP block (layer 40), full-attention MoE.
        push_u32(&mut m, "nemochonk.block_count", 41);
        let mut kv = head_count_kv();
        kv.push(1);
        push_arr_u32(&mut m, "nemochonk.attention.head_count_kv", &kv);
        let mut ff = feed_forward();
        ff.push(0);
        push_arr_u32(&mut m, "nemochonk.feed_forward_length", &ff);
        let mut exp = expert_ffn();
        exp.push(4096);
        push_arr_u32(&mut m, "nemochonk.expert_feed_forward_length", &exp);
        let cfg = cfg_of(m.clone());
        assert_eq!(cfg.n_nextn, 1);
        assert_eq!(cfg.n_layer, 40);
        assert_eq!(cfg.n_layer_all, 41);
        assert!(cfg.is_full_attention(40));
        assert!(cfg.is_moe(40));

        // The MTP block must be full attention and MoE with no dense FFN.
        let mut bad = m.clone();
        let mut kv = head_count_kv();
        kv.push(0);
        push_arr_u32(&mut bad, "nemochonk.attention.head_count_kv", &kv);
        assert!(NemoChonkConfig::from_gguf(&gguf(bad)).is_err());

        let mut bad = m.clone();
        let mut ff = feed_forward();
        ff.push(12288);
        push_arr_u32(&mut bad, "nemochonk.feed_forward_length", &ff);
        assert!(NemoChonkConfig::from_gguf(&gguf(bad)).is_err());

        let mut bad = m;
        let mut exp = expert_ffn();
        exp.push(0);
        push_arr_u32(&mut bad, "nemochonk.expert_feed_forward_length", &exp);
        assert!(NemoChonkConfig::from_gguf(&gguf(bad)).is_err());
    }

    #[test]
    fn ignores_other_architectures() {
        let mut m = nemochonk_metadata();
        m.insert(
            "general.architecture".into(),
            GgufValue::String("qwen4exp".into()),
        );
        assert!(NemoChonkConfig::from_gguf(&gguf(m)).unwrap().is_none());
    }

    #[test]
    fn tensor_names_match_gguf_map() {
        assert_eq!(
            NemoChonkTensor::TokenEmbd.name(None).unwrap(),
            "token_embd.weight"
        );
        assert_eq!(NemoChonkTensor::Output.name(None).unwrap(), "output.weight");
        assert_eq!(
            NemoChonkTensor::OutputNorm.name(None).unwrap(),
            "output_norm.weight"
        );
        assert_eq!(
            NemoChonkTensor::HcHeadRead.name(None).unwrap(),
            "hc_head_read.weight"
        );

        let expect = [
            (NemoChonkTensor::AttnNorm, "blk.3.attn_norm.weight"),
            (NemoChonkTensor::HcAttnRead, "blk.3.hc_attn_read.weight"),
            (NemoChonkTensor::HcAttnWrite, "blk.3.hc_attn_write.weight"),
            (NemoChonkTensor::HcAttnMix, "blk.3.hc_attn_mix.weight"),
            (NemoChonkTensor::AttnQ, "blk.3.attn_q.weight"),
            (NemoChonkTensor::AttnK, "blk.3.attn_k.weight"),
            (NemoChonkTensor::AttnV, "blk.3.attn_v.weight"),
            (NemoChonkTensor::AttnOutput, "blk.3.attn_output.weight"),
            (NemoChonkTensor::AttnGate, "blk.3.attn_gate.weight"),
            (NemoChonkTensor::SsmConv1d, "blk.3.ssm_conv1d.weight"),
            (NemoChonkTensor::SsmAlpha, "blk.3.ssm_alpha.weight"),
            (NemoChonkTensor::SsmBeta, "blk.3.ssm_beta.weight"),
            (NemoChonkTensor::SsmA, "blk.3.ssm_a.weight"),
            (NemoChonkTensor::SsmDt, "blk.3.ssm_dt.bias"),
            (NemoChonkTensor::SsmNorm, "blk.3.ssm_norm.weight"),
            (NemoChonkTensor::IndexerQNorm, "blk.3.indexer.q_norm.weight"),
            (
                NemoChonkTensor::IndexerQNormBias,
                "blk.3.indexer.q_norm.bias",
            ),
            (NemoChonkTensor::IndexerKNorm, "blk.3.indexer.k_norm.weight"),
            (
                NemoChonkTensor::IndexerKNormBias,
                "blk.3.indexer.k_norm.bias",
            ),
            (
                NemoChonkTensor::IndexerAttnQB,
                "blk.3.indexer.attn_q_b.weight",
            ),
            (NemoChonkTensor::IndexerAttnK, "blk.3.indexer.attn_k.weight"),
            (NemoChonkTensor::IndexerProj, "blk.3.indexer.proj.weight"),
            (NemoChonkTensor::FfnNorm, "blk.3.ffn_norm.weight"),
            (NemoChonkTensor::HcFfnRead, "blk.3.hc_ffn_read.weight"),
            (NemoChonkTensor::HcFfnWrite, "blk.3.hc_ffn_write.weight"),
            (NemoChonkTensor::HcFfnMix, "blk.3.hc_ffn_mix.weight"),
            (NemoChonkTensor::FfnUp, "blk.3.ffn_up.weight"),
            (NemoChonkTensor::FfnDown, "blk.3.ffn_down.weight"),
            (NemoChonkTensor::HcMoeRead, "blk.3.hc_moe_read.weight"),
            (
                NemoChonkTensor::FfnPreExpNorm,
                "blk.3.ffn_pre_exp_norm.weight",
            ),
            (NemoChonkTensor::FfnGateInp, "blk.3.ffn_gate_inp.weight"),
            (NemoChonkTensor::FfnExpProbsB, "blk.3.exp_probs_b.bias"),
            (
                NemoChonkTensor::FfnLatentDown,
                "blk.3.ffn_latent_down.weight",
            ),
            (NemoChonkTensor::FfnLatentUp, "blk.3.ffn_latent_up.weight"),
            (
                NemoChonkTensor::FfnRoutedNorm,
                "blk.3.ffn_routed_norm.weight",
            ),
            (NemoChonkTensor::FfnUpExps, "blk.3.ffn_up_exps.weight"),
            (NemoChonkTensor::FfnDownExps, "blk.3.ffn_down_exps.weight"),
            (NemoChonkTensor::FfnUpShexp, "blk.3.ffn_up_shexp.weight"),
            (NemoChonkTensor::FfnDownShexp, "blk.3.ffn_down_shexp.weight"),
            (NemoChonkTensor::NextnEhProj, "blk.3.nextn.eh_proj.weight"),
            (NemoChonkTensor::NextnEnorm, "blk.3.nextn.enorm.weight"),
            (NemoChonkTensor::NextnHnorm, "blk.3.nextn.hnorm.weight"),
            (
                NemoChonkTensor::NextnSharedHeadNorm,
                "blk.3.nextn.shared_head_norm.weight",
            ),
        ];
        for (tensor, name) in expect {
            assert_eq!(tensor.name(Some(3)).unwrap(), name);
        }
        assert!(NemoChonkTensor::AttnQ.name(None).is_err());
        assert!(!NemoChonkTensor::TokenEmbd.is_per_layer());
        assert!(NemoChonkTensor::AttnQ.is_per_layer());
    }

    #[test]
    fn validates_captured_atomicchat_header_when_present() {
        let Ok(path) = std::env::var("FERRISRES_NEMOCHONK_HEADER") else {
            return;
        };
        let path = std::path::Path::new(&path);
        if !path.exists() {
            return;
        }
        let gguf = crate::model::gguf::load_gguf(path).unwrap();
        let cfg = NemoChonkConfig::from_gguf(&gguf).unwrap().unwrap();
        assert_eq!(cfg.n_layer, 40);
        assert_eq!(cfg.n_embd, 3072);
        assert_eq!(cfg.n_head(), 16);
        assert_eq!(cfg.n_expert, 512);
        assert_eq!(cfg.ssm_conv_dim(), 16_896);
        assert_eq!(gguf.tensor_infos.len(), 1048);
        let names: Vec<&str> = gguf.tensor_infos.keys().map(String::as_str).collect();
        validate_tensor_names(&cfg, &names).unwrap();
    }

    #[test]
    fn tensor_map_validation_catches_gaps_for_tiny_config() {
        // Tiny 2-block model: block 0 dense recurrent, block 1 sparse MoE.
        let cfg = NemoChonkConfig {
            n_layer_all: 2,
            n_nextn: 0,
            n_layer: 2,
            n_embd: 16,
            n_ctx: 64,
            vocab_size: Some(32),
            head_count: vec![2, 2],
            head_count_kv: vec![0, 1],
            n_embd_head_k: 8,
            n_embd_head_v: 8,
            feed_forward_length: vec![32, 0],
            expert_feed_forward_length: vec![0, 24],
            expert_used_count: vec![0, 2],
            n_expert: 4,
            n_expert_shared: 1,
            expert_weights_scale: 3.16,
            expert_weights_norm: true,
            expert_gating_func: 2,
            moe_latent_size: 8,
            router_bias_space: "score".into(),
            router_bias_on_logits: false,
            indexer_n_head: 2,
            indexer_head_size: 8,
            indexer_top_k: 4,
            ssm_d_conv: 4,
            ssm_d_inner: 128,
            ssm_d_state: 128,
            ssm_dt_rank: 2,
            ssm_n_group: 2,
            ssm_decay_min: 0.0,
            ssm_householder_count: 3,
            hc_mult: 3,
            relu_clamp: 16.0,
            rope_freq_base: 10_000.0,
            norm_rms_eps: 1e-5,
            norm_eps: 1e-6,
            is_recr_impl: vec![true, false],
        };
        cfg.validate().unwrap();

        let mut names: Vec<String> = Vec::new();
        let mut add = |t: NemoChonkTensor, il: Option<usize>| {
            names.push(t.name(il).unwrap());
        };
        for t in [
            NemoChonkTensor::TokenEmbd,
            NemoChonkTensor::Output,
            NemoChonkTensor::OutputNorm,
            NemoChonkTensor::HcHeadRead,
        ] {
            add(t, None);
        }
        for t in [
            NemoChonkTensor::AttnNorm,
            NemoChonkTensor::HcAttnRead,
            NemoChonkTensor::HcAttnWrite,
            NemoChonkTensor::HcAttnMix,
            NemoChonkTensor::AttnQ,
            NemoChonkTensor::AttnK,
            NemoChonkTensor::AttnV,
            NemoChonkTensor::AttnOutput,
            NemoChonkTensor::AttnGate,
            NemoChonkTensor::SsmConv1d,
            NemoChonkTensor::SsmAlpha,
            NemoChonkTensor::SsmBeta,
            NemoChonkTensor::SsmA,
            NemoChonkTensor::SsmDt,
            NemoChonkTensor::SsmNorm,
            NemoChonkTensor::FfnNorm,
            NemoChonkTensor::HcFfnRead,
            NemoChonkTensor::HcFfnWrite,
            NemoChonkTensor::HcFfnMix,
            NemoChonkTensor::FfnUp,
            NemoChonkTensor::FfnDown,
        ] {
            add(t, Some(0));
        }
        for t in [
            NemoChonkTensor::AttnNorm,
            NemoChonkTensor::HcAttnRead,
            NemoChonkTensor::HcAttnWrite,
            NemoChonkTensor::HcAttnMix,
            NemoChonkTensor::AttnQ,
            NemoChonkTensor::AttnK,
            NemoChonkTensor::AttnV,
            NemoChonkTensor::AttnOutput,
            NemoChonkTensor::IndexerQNorm,
            NemoChonkTensor::IndexerQNormBias,
            NemoChonkTensor::IndexerKNorm,
            NemoChonkTensor::IndexerKNormBias,
            NemoChonkTensor::IndexerAttnQB,
            NemoChonkTensor::IndexerAttnK,
            NemoChonkTensor::IndexerProj,
            NemoChonkTensor::FfnNorm,
            NemoChonkTensor::HcFfnRead,
            NemoChonkTensor::HcFfnWrite,
            NemoChonkTensor::HcFfnMix,
            NemoChonkTensor::HcMoeRead,
            NemoChonkTensor::FfnPreExpNorm,
            NemoChonkTensor::FfnGateInp,
            NemoChonkTensor::FfnExpProbsB,
            NemoChonkTensor::FfnLatentDown,
            NemoChonkTensor::FfnLatentUp,
            NemoChonkTensor::FfnRoutedNorm,
            NemoChonkTensor::FfnUpExps,
            NemoChonkTensor::FfnDownExps,
            NemoChonkTensor::FfnUpShexp,
            NemoChonkTensor::FfnDownShexp,
        ] {
            add(t, Some(1));
        }

        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        validate_tensor_names(&cfg, &refs).unwrap();

        // Dropping a required tensor names the missing entry.
        let without_indexer: Vec<&str> = refs
            .iter()
            .copied()
            .filter(|n| *n != "blk.1.indexer.proj.weight")
            .collect();
        let err = validate_tensor_names(&cfg, &without_indexer)
            .unwrap_err()
            .to_string();
        assert!(err.contains("blk.1.indexer.proj.weight"), "{}", err);

        // Extra tensors are refused too instead of ignored.
        let mut extra = refs.clone();
        extra.push("blk.0.ffn_up_shexp.weight");
        let err = validate_tensor_names(&cfg, &extra).unwrap_err().to_string();
        assert!(
            err.contains("unexpected: blk.0.ffn_up_shexp.weight"),
            "{}",
            err
        );
    }
}
