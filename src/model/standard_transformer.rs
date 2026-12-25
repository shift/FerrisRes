//! Standard transformer layer — O(n²) full self-attention compatibility mode.
//!
//! This module implements a standard pre-norm transformer layer that can load
//! and run models like LLaMA, Mistral, Gemma, etc. within FerrisRes's GPU
//! runtime. It reuses all existing WGSL kernels and gains access to FerrisRes
//! optimizations (TurboQuant, YaRN, ToMe, iGPU support).
//!
//! Architecture: Pre-norm → Q/K/V → RoPE → Full self-attention → residual → FFN
//!
//! Compare with BlockAttnResLayer which partitions attention into blocks for O(n).

use std::sync::Arc;
use wgpu::{Device, Queue};

use crate::compute::buffer::GpuBuffer;
use crate::compute::kernels::elementwise::ElementWiseOp;
use crate::compute::kernels::flash_decode::FlashDecodeOp;
use crate::compute::kernels::prefill_attn::PrefillAttnOp;
use crate::compute::kernels::rmsnorm::RmsNormOp;
use crate::compute::kernels::rope::RopeOp;
use crate::error::Result;
use crate::inference::kv_cache::LayerKVCache;
use crate::model::linear::Linear;
use crate::model::safetensors::LoadedWeights;

/// Configuration for a standard transformer model.
#[derive(Debug, Clone)]
pub struct StandardTransformerConfig {
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub intermediate_dim: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub use_bias: bool,
    /// If `Some(d)`, the model uses Multi-Head Latent Attention (MLA).
    /// The latent dimension `d` is typically 1/8–1/16 of `hidden_dim`.
    pub latent_dim: Option<usize>,
    /// Enable the attention residual branch: after the attention output
    /// projection, add `input @ residual_proj` to the attention output.
    pub attention_residual: bool,
    /// Grouped-Tied Attention: K/V projections share the Q projection's
    /// weight allocation across head groups (fewer buffers, less bandwidth).
    /// Weight loading should target `q_proj` (a checkpoint providing distinct
    /// q/k/v tensors would have the last upload win).
    pub grouped_tied_attention: bool,
    /// Hyper-connection / manifold skip projection rank. When `Some(r)`, a
    /// learned low-rank skip `up(down(x))` (hidden → r → hidden) is added to
    /// the layer output.
    pub hyper_connection_rank: Option<usize>,
}

impl StandardTransformerConfig {
    pub fn new(hidden_dim: usize, num_heads: usize, num_layers: usize) -> Self {
        let head_dim = hidden_dim / num_heads;
        let intermediate_dim = hidden_dim * 4; // standard 4× expansion
        Self {
            hidden_dim,
            num_heads,
            num_layers,
            intermediate_dim,
            head_dim,
            vocab_size: 32000,
            use_bias: false,
            latent_dim: None,
            attention_residual: false,
            grouped_tied_attention: false,
            hyper_connection_rank: None,
        }
    }

    /// Create config matching LLaMA-7B architecture.
    pub fn llama_7b() -> Self {
        Self {
            hidden_dim: 4096,
            num_heads: 32,
            num_layers: 32,
            intermediate_dim: 11008,
            head_dim: 128,
            vocab_size: 32000,
            use_bias: false,
            latent_dim: None,
            attention_residual: false,
            grouped_tied_attention: false,
            hyper_connection_rank: None,
        }
    }

    /// Create config matching Mistral-7B architecture.
    pub fn mistral_7b() -> Self {
        Self {
            hidden_dim: 4096,
            num_heads: 32,
            num_layers: 32,
            intermediate_dim: 14336,
            head_dim: 128,
            vocab_size: 32000,
            use_bias: false,
            latent_dim: None,
            attention_residual: false,
            grouped_tied_attention: false,
            hyper_connection_rank: None,
        }
    }

    /// Create config from loaded weight metadata.
    pub fn from_inferred(
        hidden_dim: usize,
        num_heads: usize,
        num_layers: usize,
        vocab_size: usize,
    ) -> Self {
        let head_dim = hidden_dim / num_heads;
        Self {
            hidden_dim,
            num_heads,
            num_layers,
            intermediate_dim: hidden_dim * 4,
            head_dim,
            vocab_size,
            use_bias: false,
            latent_dim: None,
            attention_residual: false,
            grouped_tied_attention: false,
            hyper_connection_rank: None,
        }
    }
}

/// A single standard transformer layer with full O(n²) self-attention.
///
/// This is the compatibility-mode counterpart to [`BlockAttnResLayer`].
/// It implements the same forward interface (forward_prefill,
/// forward_decode_token, forward_decode_token_direct) so it can be used
/// as a drop-in replacement in the TokenGenerator pipeline.
///
/// Structure:
///   input → RMSNorm → Q/K/V projection → RoPE → full attention →
///   out_proj → residual_add → RMSNorm → FFN (gate+up → silu → down) → residual_add → output
pub struct StandardTransformerLayer {
    // Dimensions
    hidden_dim: usize,
    num_heads: usize,
    head_dim: usize,
    intermediate_dim: usize,

    // Attention
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    attn_norm: RmsNormOp,
    rope: RopeOp,

    // Decode
    flash_decode: FlashDecodeOp,

    // Prefill
    prefill_attn: PrefillAttnOp,

    // FFN
    ff_gate: Linear,
    ff_up: Linear,
    ff_down: Linear,
    ff_norm: RmsNormOp,

    // Elementwise
    elementwise: ElementWiseOp,

    // MLA latent projection weights (only created when latent_dim is Some)
    q_latent: Option<Linear>,
    k_latent: Option<Linear>,
    v_latent: Option<Linear>,
    out_latent: Option<Linear>,

    // MLA latent dimension (0 when disabled)
    latent_dim: usize,

    // Attention residual branch projection (created only when enabled)
    residual_proj: Option<Linear>,
    attention_residual: bool,

    // Grouped-Tied Attention (K/V share Q's weights)
    grouped_tied_attention: bool,

    // Hyper-connection low-rank skip (hidden → rank → hidden)
    skip_down: Option<Linear>,
    skip_up: Option<Linear>,
    hyper_connection_rank: usize,

    // Device refs
    device: Arc<Device>,
    queue: Arc<Queue>,
}

impl StandardTransformerLayer {
    /// Project Q/K/V from hidden_dim → latent_dim through the MLA latent
    /// projection layers (`q_latent`, `k_latent`, `v_latent`). Returns the
    /// latent-space buffers `[seq_len, latent_dim]`. When `latent_dim == 0`
    /// (MLA disabled) returns copies of the inputs unchanged.
    fn project_latent(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
    ) -> Result<(GpuBuffer, GpuBuffer, GpuBuffer)> {
        let seq_len = q.size() / (self.hidden_dim * std::mem::size_of::<f32>());
        let latent_dim = self.latent_dim;
        let f32_size = std::mem::size_of::<f32>();
        let seq_len_u32 = seq_len as u32;
        let q_lat_buf = GpuBuffer::new(
            &self.device,
            seq_len * latent_dim * f32_size,
            Some("std_prefill_q_latent"),
        )?;
        let k_lat_buf = GpuBuffer::new(
            &self.device,
            seq_len * latent_dim * f32_size,
            Some("std_prefill_k_latent"),
        )?;
        let v_lat_buf = GpuBuffer::new(
            &self.device,
            seq_len * latent_dim * f32_size,
            Some("std_prefill_v_latent"),
        )?;

        if let Some(ref q_lat) = self.q_latent {
            q_lat.forward(encoder, q, &q_lat_buf, seq_len_u32)?;
        }
        if let Some(ref k_lat) = self.k_latent {
            k_lat.forward(encoder, k, &k_lat_buf, seq_len_u32)?;
        }
        if let Some(ref v_lat) = self.v_latent {
            v_lat.forward(encoder, v, &v_lat_buf, seq_len_u32)?;
        }

        Ok((q_lat_buf, k_lat_buf, v_lat_buf))
    }

    /// De-project attention output from latent_dim → hidden_dim via the
    /// `out_latent` projection layer. Returns the hidden-space buffer.
    fn deproject_latent(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        attn_out: &GpuBuffer,
    ) -> Result<GpuBuffer> {
        let seq_len = attn_out.size() / (self.latent_dim * std::mem::size_of::<f32>());
        let hidden_dim = self.hidden_dim;
        let f32_size = std::mem::size_of::<f32>();
        let seq_len_u32 = seq_len as u32;
        let out_buf = GpuBuffer::new(
            &self.device,
            seq_len * hidden_dim * f32_size,
            Some("std_deproject_out"),
        )?;

        if let Some(ref out_lat) = self.out_latent {
            out_lat.forward(encoder, attn_out, &out_buf, seq_len_u32)?;
        }

        Ok(out_buf)
    }

    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        config: &StandardTransformerConfig,
    ) -> Result<Self> {
        let hidden_dim = config.hidden_dim;
        let num_heads = config.num_heads;
        let head_dim = config.head_dim;
        let intermediate_dim = config.intermediate_dim;
        let latent_dim = config.latent_dim.unwrap_or(0);

        let q_proj = Linear::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            hidden_dim,
            hidden_dim,
            config.use_bias,
        )?;
        // Grouped-Tied Attention: K/V reuse the Q weight allocation.
        let (k_proj, v_proj) = if config.grouped_tied_attention {
            (
                Linear::from_shared_weight(
                    &q_proj,
                    Arc::clone(&device),
                    Arc::clone(&queue),
                    config.use_bias,
                )?,
                Linear::from_shared_weight(
                    &q_proj,
                    Arc::clone(&device),
                    Arc::clone(&queue),
                    config.use_bias,
                )?,
            )
        } else {
            (
                Linear::new(
                    Arc::clone(&device),
                    Arc::clone(&queue),
                    hidden_dim,
                    hidden_dim,
                    config.use_bias,
                )?,
                Linear::new(
                    Arc::clone(&device),
                    Arc::clone(&queue),
                    hidden_dim,
                    hidden_dim,
                    config.use_bias,
                )?,
            )
        };
        let out_proj = Linear::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            hidden_dim,
            hidden_dim,
            config.use_bias,
        )?;

        // MLA latent projection modules (constructed only when latent_dim > 0)
        let q_latent = if latent_dim > 0 {
            Some(Linear::new(
                Arc::clone(&device),
                Arc::clone(&queue),
                hidden_dim,
                latent_dim,
                config.use_bias,
            )?)
        } else {
            None
        };
        let k_latent = if latent_dim > 0 {
            Some(Linear::new(
                Arc::clone(&device),
                Arc::clone(&queue),
                hidden_dim,
                latent_dim,
                config.use_bias,
            )?)
        } else {
            None
        };
        let v_latent = if latent_dim > 0 {
            Some(Linear::new(
                Arc::clone(&device),
                Arc::clone(&queue),
                hidden_dim,
                latent_dim,
                config.use_bias,
            )?)
        } else {
            None
        };
        let out_latent = if latent_dim > 0 {
            Some(Linear::new(
                Arc::clone(&device),
                Arc::clone(&queue),
                latent_dim,
                hidden_dim,
                config.use_bias,
            )?)
        } else {
            None
        };

        // Attention residual branch: hidden_dim → hidden_dim projection.
        let residual_proj = if config.attention_residual {
            Some(Linear::new(
                Arc::clone(&device),
                Arc::clone(&queue),
                hidden_dim,
                hidden_dim,
                config.use_bias,
            )?)
        } else {
            None
        };

        // Hyper-connection / manifold skip: low-rank bottleneck
        // (hidden → rank → hidden) added to the layer output.
        let hyper_connection_rank = config.hyper_connection_rank.unwrap_or(0);
        let (skip_down, skip_up) = if hyper_connection_rank > 0 {
            (
                Some(Linear::new(
                    Arc::clone(&device),
                    Arc::clone(&queue),
                    hidden_dim,
                    hyper_connection_rank,
                    false,
                )?),
                Some(Linear::new(
                    Arc::clone(&device),
                    Arc::clone(&queue),
                    hyper_connection_rank,
                    hidden_dim,
                    false,
                )?),
            )
        } else {
            (None, None)
        };

        let ff_gate = Linear::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            hidden_dim,
            intermediate_dim,
            config.use_bias,
        )?;
        let ff_up = Linear::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            hidden_dim,
            intermediate_dim,
            config.use_bias,
        )?;
        let ff_down = Linear::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            intermediate_dim,
            hidden_dim,
            config.use_bias,
        )?;

        let attn_norm = RmsNormOp::new(&device)?;
        let ff_norm = RmsNormOp::new(&device)?;
        let elementwise = ElementWiseOp::new(&device, &queue);
        let rope = RopeOp::new(&device)?;
        let flash_decode = FlashDecodeOp::new(&device, &queue)?;
        let prefill_attn = PrefillAttnOp::new(&device)?;

        Ok(Self {
            hidden_dim,
            num_heads,
            head_dim,
            latent_dim,
            intermediate_dim,
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            q_latent,
            k_latent,
            v_latent,
            out_latent,
            attn_norm,
            rope,
            flash_decode,
            prefill_attn,
            ff_gate,
            ff_up,
            ff_down,
            ff_norm,
            elementwise,
            residual_proj,
            attention_residual: config.attention_residual,
            grouped_tied_attention: config.grouped_tied_attention,
            skip_down,
            skip_up,
            hyper_connection_rank,
            device,
            queue,
        })
    }

    /// Prefill: process a batch of tokens with full O(n²) self-attention.
    ///
    /// Uses the existing prefill_attn kernel for batched multi-head attention
    /// with causal masking.
    pub fn forward_prefill(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        hidden_states: &GpuBuffer,
        kv_cache: &LayerKVCache,
        seq_len: u32,
    ) -> Result<GpuBuffer> {
        let hidden_dim = self.hidden_dim;
        let num_heads = self.num_heads as u32;
        let head_dim = self.head_dim as u32;
        let f32_size = std::mem::size_of::<f32>();
        let numel = seq_len * hidden_dim as u32;
        // MLA: attention runs in latent space when `latent_dim` is set.
        let use_mla = self.latent_dim > 0;
        // Effective head dimension used by RoPE / attention kernels.
        let attn_head_dim: u32 = if use_mla {
            (self.latent_dim / self.num_heads) as u32
        } else {
            head_dim
        };
        // Total per-position dimension in the attention/KV space.
        let attn_dim: usize = num_heads as usize * attn_head_dim as usize;

        // RMSNorm on input
        let normed = GpuBuffer::new(
            &self.device,
            seq_len as usize * hidden_dim * f32_size,
            Some("std_prefill_normed"),
        )?;
        self.attn_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            hidden_states,
            &normed,
            seq_len,
            hidden_dim as u32,
        )?;

        // Q/K/V projections (hidden_dim → hidden_dim)
        let q_buf = GpuBuffer::new(
            &self.device,
            numel as usize * f32_size,
            Some("std_prefill_q"),
        )?;
        let k_buf = GpuBuffer::new(
            &self.device,
            numel as usize * f32_size,
            Some("std_prefill_k"),
        )?;
        let v_buf = GpuBuffer::new(
            &self.device,
            numel as usize * f32_size,
            Some("std_prefill_v"),
        )?;
        self.q_proj.forward(encoder, &normed, &q_buf, seq_len)?;
        self.k_proj.forward(encoder, &normed, &k_buf, seq_len)?;
        self.v_proj.forward(encoder, &normed, &v_buf, seq_len)?;

        // MLA latent projections: hidden_dim → latent_dim for Q/K/V.
        let (q_attn, k_attn, v_attn) = if use_mla {
            self.project_latent(encoder, &q_buf, &k_buf, &v_buf)?
        } else {
            (q_buf.clone(), k_buf.clone(), v_buf.clone())
        };

        // RoPE on Q and K (start_pos=0 for prefill).
        // Operates in latent space when MLA is enabled.
        let rope_q = GpuBuffer::new(
            &self.device,
            seq_len as usize * attn_dim * f32_size,
            Some("std_prefill_rope_q"),
        )?;
        let rope_k = GpuBuffer::new(
            &self.device,
            seq_len as usize * attn_dim * f32_size,
            Some("std_prefill_rope_k"),
        )?;
        self.rope.dispatch_with_offset(
            encoder,
            &q_attn,
            &rope_q,
            seq_len,
            num_heads,
            attn_head_dim,
            0,
        )?;
        self.rope.dispatch_with_offset(
            encoder,
            &k_attn,
            &rope_k,
            seq_len,
            num_heads,
            attn_head_dim,
            0,
        )?;

        // Update KV cache with all prefill K/V.
        // KV cache stores latent_dim vectors when MLA is enabled.
        let _ = kv_cache.update_batch(encoder, &rope_k, &v_attn, seq_len)?;

        // Full O(n²) self-attention via prefill kernel.
        // Attention runs in latent space when MLA is enabled.
        let attn_out = GpuBuffer::new(
            &self.device,
            seq_len as usize * attn_dim * f32_size,
            Some("std_prefill_attn"),
        )?;
        // Read K/V from the KV cache (which now contains all prefill positions).
        self.prefill_attn.dispatch(
            encoder,
            &rope_q,
            kv_cache.key_buffer(),
            kv_cache.value_buffer(),
            &attn_out,
            seq_len,
            num_heads,
            attn_head_dim,
        )?;

        // Output projection.
        // MLA: de-project attn_out (latent_dim → hidden_dim) via out_latent.
        // Non-MLA: standard out_proj (hidden_dim → hidden_dim).
        let proj_out: GpuBuffer = if use_mla {
            self.deproject_latent(encoder, &attn_out)?
        } else {
            let proj_out = GpuBuffer::new(
                &self.device,
                seq_len as usize * hidden_dim * f32_size,
                Some("std_prefill_proj"),
            )?;
            self.out_proj
                .forward(encoder, &attn_out, &proj_out, seq_len)?;
            proj_out
        };

        // Attention residual branch: proj_out + normed @ W_resid
        let proj_out = if self.attention_residual {
            let residual_out = GpuBuffer::new(
                &self.device,
                seq_len as usize * hidden_dim * f32_size,
                Some("std_prefill_residual_out"),
            )?;
            self.residual_proj.as_ref().unwrap().forward(
                encoder,
                &normed,
                &residual_out,
                seq_len,
            )?;
            let combined = GpuBuffer::new(
                &self.device,
                seq_len as usize * hidden_dim * f32_size,
                Some("std_prefill_attn_res_combined"),
            )?;
            self.elementwise
                .dispatch_add(encoder, &proj_out, &residual_out, &combined, numel)?;
            combined
        } else {
            proj_out
        };

        // Residual add
        let residual1 = GpuBuffer::new(
            &self.device,
            seq_len as usize * hidden_dim * f32_size,
            Some("std_prefill_res1"),
        )?;
        self.elementwise
            .dispatch_add(encoder, hidden_states, &proj_out, &residual1, numel)?;

        // FFN
        let ff_normed = GpuBuffer::new(
            &self.device,
            seq_len as usize * hidden_dim * f32_size,
            Some("std_prefill_ff_norm"),
        )?;
        self.ff_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            &residual1,
            &ff_normed,
            seq_len,
            hidden_dim as u32,
        )?;

        let ff_gate = GpuBuffer::new(
            &self.device,
            seq_len as usize * self.intermediate_dim * f32_size,
            Some("std_prefill_gate"),
        )?;
        let ff_up = GpuBuffer::new(
            &self.device,
            seq_len as usize * self.intermediate_dim * f32_size,
            Some("std_prefill_up"),
        )?;
        self.ff_gate
            .forward(encoder, &ff_normed, &ff_gate, seq_len)?;
        self.ff_up.forward(encoder, &ff_normed, &ff_up, seq_len)?;

        // FFN activation: ReLU(gate) then elementwise multiply with up
        self.elementwise.dispatch_relu(
            encoder,
            &ff_gate,
            &ff_gate,
            seq_len * self.intermediate_dim as u32,
        )?;
        self.elementwise.dispatch_add(
            encoder,
            &ff_gate,
            &ff_up,
            &ff_gate,
            seq_len * self.intermediate_dim as u32,
        )?;

        let ff_down = GpuBuffer::new(
            &self.device,
            seq_len as usize * hidden_dim * f32_size,
            Some("std_prefill_down"),
        )?;
        self.ff_down.forward(encoder, &ff_gate, &ff_down, seq_len)?;

        // Final residual
        let output = GpuBuffer::new(
            &self.device,
            seq_len as usize * hidden_dim * f32_size,
            Some("std_prefill_output"),
        )?;
        self.elementwise
            .dispatch_add(encoder, &residual1, &ff_down, &output, numel)?;

        // Hyper-connection / manifold skip: output += up(down(hidden_states))
        let output = if self.hyper_connection_rank > 0 {
            let low = GpuBuffer::new(
                &self.device,
                seq_len as usize * self.hyper_connection_rank * f32_size,
                Some("std_prefill_hc_low"),
            )?;
            self.skip_down
                .as_ref()
                .unwrap()
                .forward(encoder, hidden_states, &low, seq_len)?;
            let skip = GpuBuffer::new(
                &self.device,
                seq_len as usize * hidden_dim * f32_size,
                Some("std_prefill_hc_skip"),
            )?;
            self.skip_up
                .as_ref()
                .unwrap()
                .forward(encoder, &low, &skip, seq_len)?;
            let combined = GpuBuffer::new(
                &self.device,
                seq_len as usize * hidden_dim * f32_size,
                Some("std_prefill_hc_out"),
            )?;
            self.elementwise
                .dispatch_add(encoder, &output, &skip, &combined, numel)?;
            combined
        } else {
            output
        };

        Ok(output)
    }

    /// Decode a single token (legacy, no position override).
    pub fn forward_decode_token(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        hidden_states: &GpuBuffer,
        kv_cache: &LayerKVCache,
    ) -> Result<GpuBuffer> {
        self.forward_decode_token_with_pos(encoder, hidden_states, kv_cache, None)
    }

    /// Decode a single token with optional position override for YaRN/StreamingLLM.
    pub fn forward_decode_token_with_pos(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        hidden_states: &GpuBuffer,
        kv_cache: &LayerKVCache,
        effective_pos: Option<u32>,
    ) -> Result<GpuBuffer> {
        self.forward_decode_token_direct(encoder, hidden_states, kv_cache, effective_pos)
    }

    /// Optimized decode: direct K write + in-place RoPE.
    pub fn forward_decode_token_direct(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        hidden_states: &GpuBuffer,
        kv_cache: &LayerKVCache,
        effective_pos: Option<u32>,
    ) -> Result<GpuBuffer> {
        let hidden_dim = self.hidden_dim;
        let num_heads = self.num_heads as u32;
        let head_dim = self.head_dim as u32;
        let intermediate_dim = self.intermediate_dim as u32;
        let f32_size = std::mem::size_of::<f32>();
        // MLA: attention runs in latent space when `latent_dim` is set.
        let use_mla = self.latent_dim > 0;
        // Effective head dimension used by RoPE / flash_decode kernels.
        let attn_head_dim: u32 = if use_mla {
            (self.latent_dim / self.num_heads) as u32
        } else {
            head_dim
        };
        // Total per-position dimension in the attention/KV space.
        let attn_dim: usize = num_heads as usize * attn_head_dim as usize;

        // RMSNorm
        let normed = GpuBuffer::new(
            &self.device,
            hidden_dim * f32_size,
            Some("std_decode_normed"),
        )?;
        self.attn_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            hidden_states,
            &normed,
            1u32,
            hidden_dim as u32,
        )?;

        // Q projection → temp buffer
        let q_buf = GpuBuffer::new(&self.device, hidden_dim * f32_size, Some("std_decode_q"))?;
        self.q_proj.forward(encoder, &normed, &q_buf, 1u32)?;

        // K projection → temp buffer
        let k_buf = GpuBuffer::new(&self.device, hidden_dim * f32_size, Some("std_decode_k"))?;
        self.k_proj.forward(encoder, &normed, &k_buf, 1u32)?;

        // V projection → temp buffer
        let v_buf = GpuBuffer::new(&self.device, hidden_dim * f32_size, Some("std_decode_v"))?;
        self.v_proj.forward(encoder, &normed, &v_buf, 1u32)?;

        // MLA latent projections: hidden_dim → latent_dim for Q/K/V.
        let (q_attn, k_attn, v_attn) = if use_mla {
            self.project_latent(encoder, &q_buf, &k_buf, &v_buf)?
        } else {
            (q_buf.clone(), k_buf.clone(), v_buf.clone())
        };

        // RoPE on Q and K
        let pos = effective_pos.unwrap_or_else(|| kv_cache.current_len());
        let rope_q = GpuBuffer::new(&self.device, attn_dim * f32_size, Some("std_decode_rope_q"))?;
        let rope_k = GpuBuffer::new(&self.device, attn_dim * f32_size, Some("std_decode_rope_k"))?;
        self.rope.dispatch_with_offset(
            encoder,
            &q_attn,
            &rope_q,
            1u32,
            num_heads,
            attn_head_dim,
            pos,
        )?;
        self.rope.dispatch_with_offset(
            encoder,
            &k_attn,
            &rope_k,
            1u32,
            num_heads,
            attn_head_dim,
            pos,
        )?;

        // Update KV cache (K+V). Cache stores latent_dim vectors when MLA is enabled.
        let _new_len = kv_cache.update(encoder, &rope_k, &v_attn)?;

        // Flash decode attention (single-query).
        // Runs in latent space when MLA is enabled.
        let attn_out = GpuBuffer::new(&self.device, attn_dim * f32_size, Some("std_decode_attn"))?;
        self.flash_decode.dispatch(
            encoder,
            &rope_q,
            kv_cache.key_buffer(),
            kv_cache.value_buffer(),
            &attn_out,
            kv_cache.current_len(),
            num_heads,
            attn_head_dim,
        )?;

        // Output projection.
        // MLA: de-project attn_out (latent_dim → hidden_dim) via out_latent.
        // Non-MLA: standard out_proj (hidden_dim → hidden_dim).
        let proj_out: GpuBuffer = if use_mla {
            self.deproject_latent(encoder, &attn_out)?
        } else {
            let proj_out =
                GpuBuffer::new(&self.device, hidden_dim * f32_size, Some("std_decode_proj"))?;
            self.out_proj.forward(encoder, &attn_out, &proj_out, 1u32)?;
            proj_out
        };

        // Attention residual branch: proj_out + normed @ W_resid
        let proj_out = if self.attention_residual {
            let residual_out = GpuBuffer::new(
                &self.device,
                hidden_dim * f32_size,
                Some("std_decode_residual_out"),
            )?;
            self.residual_proj
                .as_ref()
                .unwrap()
                .forward(encoder, &normed, &residual_out, 1u32)?;
            let combined = GpuBuffer::new(
                &self.device,
                hidden_dim * f32_size,
                Some("std_decode_attn_res_combined"),
            )?;
            self.elementwise.dispatch_add(
                encoder,
                &proj_out,
                &residual_out,
                &combined,
                hidden_dim as u32,
            )?;
            combined
        } else {
            proj_out
        };

        let residual1 =
            GpuBuffer::new(&self.device, hidden_dim * f32_size, Some("std_decode_res1"))?;
        self.elementwise.dispatch_add(
            encoder,
            hidden_states,
            &proj_out,
            &residual1,
            hidden_dim as u32,
        )?;

        // FFN
        let ff_normed = GpuBuffer::new(
            &self.device,
            hidden_dim * f32_size,
            Some("std_decode_ff_norm"),
        )?;
        self.ff_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            &residual1,
            &ff_normed,
            1u32,
            hidden_dim as u32,
        )?;

        let ff_gate = GpuBuffer::new(
            &self.device,
            intermediate_dim as usize * f32_size,
            Some("std_decode_gate"),
        )?;
        let ff_up = GpuBuffer::new(
            &self.device,
            intermediate_dim as usize * f32_size,
            Some("std_decode_up"),
        )?;
        self.ff_gate.forward(encoder, &ff_normed, &ff_gate, 1u32)?;
        self.ff_up.forward(encoder, &ff_normed, &ff_up, 1u32)?;

        self.elementwise
            .dispatch_relu(encoder, &ff_gate, &ff_gate, intermediate_dim)?;
        self.elementwise
            .dispatch_add(encoder, &ff_gate, &ff_up, &ff_gate, intermediate_dim)?;

        let ff_down = GpuBuffer::new(&self.device, hidden_dim * f32_size, Some("std_decode_down"))?;
        self.ff_down.forward(encoder, &ff_gate, &ff_down, 1u32)?;

        let output = GpuBuffer::new(
            &self.device,
            hidden_dim * f32_size,
            Some("std_decode_output"),
        )?;
        self.elementwise
            .dispatch_add(encoder, &residual1, &ff_down, &output, hidden_dim as u32)?;

        // Hyper-connection / manifold skip: output += up(down(hidden_states))
        let output = if self.hyper_connection_rank > 0 {
            let low = GpuBuffer::new(
                &self.device,
                self.hyper_connection_rank * f32_size,
                Some("std_decode_hc_low"),
            )?;
            self.skip_down
                .as_ref()
                .unwrap()
                .forward(encoder, hidden_states, &low, 1u32)?;
            let skip = GpuBuffer::new(
                &self.device,
                hidden_dim * f32_size,
                Some("std_decode_hc_skip"),
            )?;
            self.skip_up
                .as_ref()
                .unwrap()
                .forward(encoder, &low, &skip, 1u32)?;
            let combined = GpuBuffer::new(
                &self.device,
                hidden_dim * f32_size,
                Some("std_decode_hc_out"),
            )?;
            self.elementwise
                .dispatch_add(encoder, &output, &skip, &combined, hidden_dim as u32)?;
            combined
        } else {
            output
        };

        Ok(output)
    }

    /// Get the hidden dimension.
    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    /// Get the number of attention heads.
    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    /// Get the head dimension.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Access the Q projection layer (for weight loading).
    pub fn q_proj(&self) -> &Linear {
        &self.q_proj
    }
    /// Access the K projection layer.
    pub fn k_proj(&self) -> &Linear {
        &self.k_proj
    }
    /// Access the V projection layer.
    pub fn v_proj(&self) -> &Linear {
        &self.v_proj
    }
    /// Access the output projection layer.
    pub fn out_proj(&self) -> &Linear {
        &self.out_proj
    }
    /// Access the FFN gate layer.
    pub fn ff_gate(&self) -> &Linear {
        &self.ff_gate
    }
    /// Access the FFN up layer.
    pub fn ff_up(&self) -> &Linear {
        &self.ff_up
    }
    /// Access the FFN down layer.
    pub fn ff_down(&self) -> &Linear {
        &self.ff_down
    }
    /// Access the Q latent projection layer (for weight loading).
    pub fn q_latent(&self) -> Option<&Linear> {
        self.q_latent.as_ref()
    }
    /// Access the K latent projection layer.
    pub fn k_latent(&self) -> Option<&Linear> {
        self.k_latent.as_ref()
    }
    /// Access the V latent projection layer.
    pub fn v_latent(&self) -> Option<&Linear> {
        self.v_latent.as_ref()
    }
    /// Access the out latent projection layer.
    /// Access the out latent projection layer.
    pub fn out_latent(&self) -> Option<&Linear> {
        self.out_latent.as_ref()
    }
    /// Get the latent dimension (0 when MLA is disabled).
    pub fn latent_dim(&self) -> usize {
        self.latent_dim
    }
    /// Access the attention residual projection (for weight loading).
    pub fn residual_proj(&self) -> Option<&Linear> {
        self.residual_proj.as_ref()
    }
    /// Whether the attention residual branch is enabled.
    pub fn attention_residual(&self) -> bool {
        self.attention_residual
    }
    /// Whether K/V share the Q projection weights (Grouped-Tied Attention).
    pub fn grouped_tied_attention(&self) -> bool {
        self.grouped_tied_attention
    }
    /// Access the hyper-connection down-projection (for weight loading).
    pub fn skip_down(&self) -> Option<&Linear> {
        self.skip_down.as_ref()
    }
    /// Access the hyper-connection up-projection (for weight loading).
    pub fn skip_up(&self) -> Option<&Linear> {
        self.skip_up.as_ref()
    }
    /// Load MLA latent projection weights from loaded safetensors weights.
    /// Loads q_latent, k_latent, v_latent, and out_latent weights from the weights
    /// and assigns them to the corresponding Linear modules.
    pub fn load_latent_weights(&mut self, weights: &LoadedWeights, queue: &Queue) -> Result<()> {
        // q_latent
        if let Some(q_tensor) = weights.find_latent_tensor("q") {
            if let Some(ref mut linear) = self.q_latent {
                linear.set_weight(queue, &q_tensor.data);
            }
        }
        // k_latent
        if let Some(k_tensor) = weights.find_latent_tensor("k") {
            if let Some(ref mut linear) = self.k_latent {
                linear.set_weight(queue, &k_tensor.data);
            }
        }
        // v_latent
        if let Some(v_tensor) = weights.find_latent_tensor("v") {
            if let Some(ref mut linear) = self.v_latent {
                linear.set_weight(queue, &v_tensor.data);
            }
        }
        // out_latent
        if let Some(out_tensor) = weights.find_latent_tensor("out") {
            if let Some(ref mut linear) = self.out_latent {
                linear.set_weight(queue, &out_tensor.data);
            }
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// StandardTransformerModel
// ---------------------------------------------------------------------------

/// A standard transformer model (O(n²) attention) for compatibility mode.
///
/// This is the counterpart to [`BlockAttnResModel`] but uses
/// [`StandardTransformerLayer`] for full self-attention. It shares the
/// same external interface so TokenGenerator can work with either model type.
pub struct StandardTransformerModel {
    layers: Vec<StandardTransformerLayer>,
    config: StandardTransformerConfig,
    _device: Arc<Device>,
    _queue: Arc<Queue>,
}

impl StandardTransformerModel {
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        config: StandardTransformerConfig,
    ) -> Result<Self> {
        let num_layers = config.num_layers;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(StandardTransformerLayer::new(
                Arc::clone(&device),
                Arc::clone(&queue),
                &config,
            )?);
        }

        Ok(Self {
            layers,
            config,
            _device: device,
            _queue: queue,
        })
    }

    pub fn layers(&self) -> &[StandardTransformerLayer] {
        &self.layers
    }

    pub fn config(&self) -> &StandardTransformerConfig {
        &self.config
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_standard_config_new() {
        let config = StandardTransformerConfig::new(512, 8, 6);
        assert_eq!(config.hidden_dim, 512);
        assert_eq!(config.num_heads, 8);
        assert_eq!(config.num_layers, 6);
        assert_eq!(config.head_dim, 64);
        assert_eq!(config.intermediate_dim, 2048);
    }

    #[test]
    fn test_llama_7b_config() {
        let config = StandardTransformerConfig::llama_7b();
        assert_eq!(config.hidden_dim, 4096);
        assert_eq!(config.num_heads, 32);
        assert_eq!(config.num_layers, 32);
        assert_eq!(config.head_dim, 128);
    }

    #[test]
    fn test_mistral_7b_config() {
        let config = StandardTransformerConfig::mistral_7b();
        assert_eq!(config.hidden_dim, 4096);
        assert_eq!(config.intermediate_dim, 14336);
    }

    #[test]
    fn test_from_inferred() {
        let config = StandardTransformerConfig::from_inferred(1024, 16, 12, 50000);
        assert_eq!(config.head_dim, 64);
        assert_eq!(config.intermediate_dim, 4096);
        assert_eq!(config.vocab_size, 50000);
    }

    #[test]
    fn test_config_latent_dim_default_none() {
        let config = StandardTransformerConfig::new(512, 8, 6);
        assert_eq!(config.latent_dim, None);
    }

    #[test]
    fn test_config_latent_dim_some() {
        let mut config = StandardTransformerConfig::new(512, 8, 6);
        config.latent_dim = Some(64);
        assert_eq!(config.latent_dim, Some(64));
    }

    #[test]
    fn test_config_experimental_flags_default_off() {
        let config = StandardTransformerConfig::new(512, 8, 6);
        assert!(!config.attention_residual);
        assert!(!config.grouped_tied_attention);
        assert_eq!(config.hyper_connection_rank, None);
    }

    #[test]
    fn test_config_experimental_flags_enabled() {
        let mut config = StandardTransformerConfig::new(512, 8, 6);
        config.grouped_tied_attention = true;
        config.hyper_connection_rank = Some(16);
        assert!(config.grouped_tied_attention);
        assert_eq!(config.hyper_connection_rank, Some(16));
    }
}
