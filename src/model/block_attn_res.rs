use crate::compute::kernels::causal_conv1d::CausalConv1d;
use crate::compute::kernels::causal_mask::CausalMaskOp;
use crate::compute::kernels::elementwise::ElementWiseOp;
use crate::compute::kernels::flash_decode::FlashDecodeOp;
use crate::compute::kernels::inter_block::InterBlockAttentionOp;
use crate::compute::kernels::matmul::MatMulOp;
use crate::compute::kernels::prefill_attn::PrefillAttnOp;
use crate::compute::kernels::rmsnorm::RmsNormOp;
use crate::compute::kernels::rope::RopeOp;
use crate::compute::kernels::softmax::SoftmaxOp;
use crate::compute::GpuBuffer;
use crate::error::Result;
use crate::inference::kv_cache::LayerKVCache;
use crate::model::config::BlockAttnResConfig;
use crate::model::linear::Linear;
use crate::model::moe_linear::{MoELinear, MoELinearOptions, MoeExpertFormat};
use crate::training::{CheckpointGranularity, CheckpointStore};
use std::cell::RefCell;
use std::sync::Arc;
use wgpu::{Device, Queue};

const HEAD_WEIGHT_MUL_WGSL: &str = r#"
    struct Params {
        batch_size: u32,
        num_heads: u32,
        head_dim: u32,
    }

    @group(0) @binding(0) var<storage, read> weights: array<f32>;
    @group(0) @binding(1) var<storage, read> values: array<f32>;
    @group(0) @binding(2) var<storage, read_write> output: array<f32>;
    @group(0) @binding(3) var<uniform> p: Params;

    @compute @workgroup_size(256)
    fn head_weight_mul(@builtin(global_invocation_id) gid: vec3<u32>) {
        let idx = gid.x;
        let total = p.batch_size * p.num_heads * p.head_dim;
        if (idx >= total) {
            return;
        }

        let b = idx / (p.num_heads * p.head_dim);
        let remainder = idx % (p.num_heads * p.head_dim);
        let h = remainder / p.head_dim;

        let w = weights[b * p.num_heads + h];
        output[idx] = w * values[idx];
    }
    "#;

struct HeadWeightMulOp {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl HeadWeightMulOp {
    fn new(device: &Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Head Weight Mul Shader"),
            source: wgpu::ShaderSource::Wgsl(HEAD_WEIGHT_MUL_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Head Weight Mul BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Head Weight Mul Pipeline Layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Head Weight Mul Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("head_weight_mul"),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        Self {
            pipeline,
            bind_group_layout,
        }
    }
}

pub struct BlockAttnResLayer {
    layer_number: usize,
    hidden_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate_dim: usize,

    // Attention
    attn_norm: RmsNormOp,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    /// Per-head Q RMSNorm (Gemma 4 feature 3)
    q_norm: RmsNormOp,
    /// Per-head K RMSNorm (Gemma 4 feature 3)
    k_norm: RmsNormOp,
    /// Per-head V RMSNorm (Gemma 4 feature 4)
    v_norm: RmsNormOp,
    /// Post-attention RMSNorm (Gemma 4 feature 1)
    post_attn_norm: RmsNormOp,

    // FFN
    ff_norm: RmsNormOp,
    ff_up: Option<Linear>,
    ff_gate: Option<Linear>,
    ff_down: Option<Linear>,
    moe_linear: Option<RefCell<MoELinear>>,
    /// Post-FFN RMSNorm (Gemma 4 feature 2)
    post_ffn_norm: RmsNormOp,

    // Layer scalar (Gemma 4 feature 5)
    layer_scalar: f32,

    // PLE (Gemma 4 feature 6)
    ple_input_gate: Option<Linear>,
    ple_projection: Option<Linear>,
    ple_post_norm: Option<RmsNormOp>,

    // RoPE parameters (Gemma 4 feature 8)
    rope_theta: f64,
    partial_rotary_factor: f32,

    // Activation (Gemma 4 feature 10)
    use_gelu: bool,

    // KV sharing (Gemma 4 feature 7)
    kv_shared: bool,

    /// Optional causal conv mixer on Q (after projection, before norm/RoPE).
    q_conv: Option<CausalConv1d>,
    /// Optional causal conv mixer on K (after projection, before norm/RoPE).
    k_conv: Option<CausalConv1d>,

    // MLA latent projection weights (only created when latent_dim is Some)
    q_latent: Option<Linear>,
    k_latent: Option<Linear>,
    v_latent: Option<Linear>,
    out_latent: Option<Linear>,

    /// MLA latent dimension (0 when disabled).
    latent_dim: usize,

    #[allow(dead_code)]
    pseudo_query: GpuBuffer,
    #[allow(dead_code)]
    attn_res_proj: Linear,
    attn_res_norm: RmsNormOp,

    // Value residual learning (ResFormer / SVFormer)
    value_residual_proj: Option<Linear>,
    value_residual: bool,

    elementwise: ElementWiseOp,
    matmul: MatMulOp,
    head_weight_mul: HeadWeightMulOp,
    softmax: SoftmaxOp,
    rope: RopeOp,
    #[allow(dead_code)]
    causal_mask: CausalMaskOp,
    flash_decode: FlashDecodeOp,
    prefill_attn: PrefillAttnOp,
    inter_block_attn: InterBlockAttentionOp,

    device: Arc<Device>,
    queue: Arc<Queue>,
}

impl BlockAttnResLayer {
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        config: &BlockAttnResConfig,
        layer_number: usize,
    ) -> Result<Self> {
        Self::new_with_params(
            device,
            queue,
            config,
            layer_number,
            1,                                          // num_kv_heads
            config.hidden_dim / config.attention_heads, // head_dim
            config.intermediate_dim,
            10000.0, // rope_theta
            1.0,     // partial_rotary_factor
            false,   // use_gelu
            false,   // kv_shared
        )
    }

    /// Create a layer with per-layer Gemma 4 parameters.
    pub fn new_with_params(
        device: Arc<Device>,
        queue: Arc<Queue>,
        config: &BlockAttnResConfig,
        layer_number: usize,
        num_kv_heads: usize,
        head_dim: usize,
        intermediate_dim: usize,
        rope_theta: f64,
        partial_rotary_factor: f32,
        use_gelu: bool,
        kv_shared: bool,
    ) -> Result<Self> {
        let num_heads = config.attention_heads;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        // MLA: optional latent attention path. `latent_dim == 0` disables it
        // and leaves every dimension below identical to the non-MLA path.
        let latent_dim = config.latent_dim.unwrap_or(0);
        if latent_dim > 0
            && (num_heads == 0 || latent_dim % num_heads != 0 || latent_dim / num_heads == 0)
        {
            return Err(crate::error::FerrisResError::Shape(format!(
                "latent_dim {} must be a positive multiple of attention_heads {}",
                latent_dim, num_heads
            )));
        }
        let use_mla = latent_dim > 0;
        // Per-head width used by the norms/RoPE/attention kernels. In MLA mode
        // attention runs on latent vectors, so each head carries
        // `latent_dim / num_heads` values.
        let attn_head_dim = if use_mla {
            latent_dim / num_heads
        } else {
            head_dim
        };
        let attn_dim = num_heads * attn_head_dim;
        // Q/K/V projection output widths. In MLA mode the projections feed the
        // hidden_dim -> latent_dim down-projections, so they output hidden_dim
        // (mirroring StandardTransformerLayer).
        let proj_q_dim = if use_mla { config.hidden_dim } else { q_dim };
        let proj_kv_dim = if use_mla { config.hidden_dim } else { kv_dim };

        let (q_conv, k_conv) = match &config.qk_conv_mixer {
            Some(mixer) => {
                if mixer.kernel_size == 0 {
                    return Err(crate::error::FerrisResError::Shape(
                        "qk_conv_mixer: kernel_size must be >= 1".into(),
                    ));
                }
                let q = if mixer.apply_q {
                    Some(CausalConv1d::new(
                        Arc::clone(&device),
                        Arc::clone(&queue),
                        proj_q_dim,
                        mixer.groups,
                        mixer.kernel_size,
                    )?)
                } else {
                    None
                };
                let k = if mixer.apply_k {
                    Some(CausalConv1d::new(
                        Arc::clone(&device),
                        Arc::clone(&queue),
                        proj_kv_dim,
                        mixer.groups,
                        mixer.kernel_size,
                    )?)
                } else {
                    None
                };
                (q, k)
            }
            None => (None, None),
        };

        tracing::info!(
            "Creating BlockAttnResLayer {}: hidden={} q_dim={} kv_dim={} intermediate={} heads={} kv_heads={} head_dim={} theta={} rotary={} gelu={} kv_shared={} latent_dim={}",
            layer_number, config.hidden_dim, q_dim, kv_dim, intermediate_dim,
            num_heads, num_kv_heads, head_dim, rope_theta, partial_rotary_factor, use_gelu, kv_shared, latent_dim
        );

        let attn_norm = RmsNormOp::new(&device)?;
        let ff_norm = RmsNormOp::new(&device)?;
        let attn_res_norm = RmsNormOp::new(&device)?;

        // Per-head Q/K/V norms (Gemma 4 features 3-4)
        let q_norm = RmsNormOp::new(&device)?;
        let k_norm = RmsNormOp::new(&device)?;
        let v_norm = RmsNormOp::new(&device)?;

        // Post-attention and post-FFN norms (Gemma 4 features 1-2)
        let post_attn_norm = RmsNormOp::new(&device)?;
        let post_ffn_norm = RmsNormOp::new(&device)?;

        let q_proj = Linear::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            config.hidden_dim,
            proj_q_dim,
            false,
        )?;
        let k_proj = Linear::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            config.hidden_dim,
            proj_kv_dim,
            false,
        )?;
        let v_proj = Linear::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            config.hidden_dim,
            proj_kv_dim,
            false,
        )?;
        let out_proj = Linear::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            q_dim,
            config.hidden_dim,
            false,
        )?;

        // MLA latent projection modules (constructed only when latent_dim > 0).
        // Q/K/V: hidden_dim -> latent_dim, de-projection: latent_dim -> q_dim so
        // the existing `out_proj` stays unchanged.
        let (q_latent, k_latent, v_latent, out_latent) = if use_mla {
            (
                Some(Linear::new(
                    Arc::clone(&device),
                    Arc::clone(&queue),
                    config.hidden_dim,
                    latent_dim,
                    false,
                )?),
                Some(Linear::new(
                    Arc::clone(&device),
                    Arc::clone(&queue),
                    config.hidden_dim,
                    latent_dim,
                    false,
                )?),
                Some(Linear::new(
                    Arc::clone(&device),
                    Arc::clone(&queue),
                    config.hidden_dim,
                    latent_dim,
                    false,
                )?),
                Some(Linear::new(
                    Arc::clone(&device),
                    Arc::clone(&queue),
                    latent_dim,
                    q_dim,
                    false,
                )?),
            )
        } else {
            (None, None, None, None)
        };

        let (ff_up, ff_gate, ff_down, moe_linear) = if config.use_moe {
            let moe = if config.use_packed_moe_experts
                && !config.moe_skip_expert
                && !config.use_eda_router
            {
                MoELinear::new_packed(
                    &device,
                    &queue,
                    config.hidden_dim,
                    intermediate_dim,
                    config.num_experts,
                    config.top_k,
                    crate::model::ternary::DEFAULT_BLOCK_SIZE,
                )?
            } else {
                MoELinear::new_with_options(
                    &device,
                    &queue,
                    config.hidden_dim,
                    intermediate_dim,
                    config.num_experts,
                    config.top_k,
                    MoELinearOptions {
                        format: if config.use_packed_moe_experts {
                            MoeExpertFormat::Packed2Bit
                        } else {
                            MoeExpertFormat::F32
                        },
                        skip_expert: config.moe_skip_expert,
                        skip_bias: config.moe_skip_bias,
                        use_eda_router: config.use_eda_router,
                        eda_router_hidden: config.eda_router_hidden,
                        eda_router_state_dim: config.eda_router_state_dim,
                        router_states_scale: config.router_states_scale,
                        ..Default::default()
                    },
                )?
            };
            (None, None, None, Some(RefCell::new(moe)))
        } else {
            let gate = Linear::new(
                Arc::clone(&device),
                Arc::clone(&queue),
                config.hidden_dim,
                intermediate_dim,
                false,
            )?;
            let up = Linear::new(
                Arc::clone(&device),
                Arc::clone(&queue),
                config.hidden_dim,
                intermediate_dim,
                false,
            )?;
            let down = Linear::new(
                Arc::clone(&device),
                Arc::clone(&queue),
                intermediate_dim,
                config.hidden_dim,
                false,
            )?;
            (Some(up), Some(gate), Some(down), None)
        };

        let pseudo_query_bytes = config.hidden_dim * std::mem::size_of::<f32>();
        let pseudo_query =
            GpuBuffer::zeros(&device, &queue, pseudo_query_bytes, Some("Pseudo Query"))?;

        let attn_res_proj = Linear::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            config.hidden_dim,
            2 * config.hidden_dim,
            false,
        )?;

        // Value residual projection (only when enabled). It maps the V stream
        // into the attention-output space: kv_dim -> q_dim normally, and
        // hidden_dim -> attention width in MLA mode.
        let (value_residual_in, value_residual_out) = if use_mla {
            (proj_kv_dim, attn_dim)
        } else {
            (kv_dim, q_dim)
        };
        let value_residual_proj = if config.value_residual {
            Some(Linear::new(
                Arc::clone(&device),
                Arc::clone(&queue),
                value_residual_in,
                value_residual_out,
                false,
            )?)
        } else {
            None
        };

        let elementwise = ElementWiseOp::new(&device, &queue);
        let softmax = SoftmaxOp::new(&device, &queue)?;
        let matmul = MatMulOp::new(&device, &queue);
        let head_weight_mul = HeadWeightMulOp::new(&device);
        let rope = RopeOp::new(&device)?;
        let causal_mask = CausalMaskOp::new(&device)?;
        let flash_decode = FlashDecodeOp::new(&device, &queue)?;
        let prefill_attn = PrefillAttnOp::new(&device)?;
        let inter_block_attn = InterBlockAttentionOp::new(&device, &queue)?;

        tracing::info!(
            "BlockAttnResLayer {} created: heads={} kv_heads={} head_dim={}",
            layer_number,
            num_heads,
            num_kv_heads,
            head_dim
        );

        Ok(Self {
            layer_number,
            hidden_dim: config.hidden_dim,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_dim,

            // Attention
            attn_norm,
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            q_norm,
            k_norm,
            v_norm,
            post_attn_norm,

            // FFN
            ff_norm,
            ff_up,
            ff_gate,
            ff_down,
            moe_linear,
            post_ffn_norm,

            // Layer scalar
            layer_scalar: 1.0,

            // PLE — none by default, set via setter
            ple_input_gate: None,
            ple_projection: None,
            ple_post_norm: None,

            // RoPE
            rope_theta,
            partial_rotary_factor,

            // Activation
            use_gelu,

            // KV sharing
            kv_shared,

            q_conv,
            k_conv,

            q_latent,
            k_latent,
            v_latent,
            out_latent,
            latent_dim,

            pseudo_query,
            attn_res_proj,
            attn_res_norm,
            value_residual_proj,
            value_residual: config.value_residual,
            elementwise,
            matmul,
            head_weight_mul,
            softmax,
            rope,
            causal_mask,
            flash_decode,
            prefill_attn,
            inter_block_attn,
            device,
            queue,
        })
    }

    // --- Setters for per-layer weights (for Gemma 4 weight loading) ---

    /// Set the layer scalar (feature 5).
    pub fn set_layer_scalar(&mut self, scalar: f32) {
        self.layer_scalar = scalar;
    }

    /// Set PLE weights (feature 6).
    pub fn set_ple(&mut self, gate: Linear, projection: Linear, post_norm: RmsNormOp) {
        self.ple_input_gate = Some(gate);
        self.ple_projection = Some(projection);
        self.ple_post_norm = Some(post_norm);
    }

    /// Get per-layer RoPE parameters.
    pub fn rope_params(&self) -> (f64, f32) {
        (self.rope_theta, self.partial_rotary_factor)
    }

    /// Whether this layer uses shared KV.
    pub fn is_kv_shared(&self) -> bool {
        self.kv_shared
    }

    /// The optional Q causal conv mixer (present only when configured).
    pub fn q_conv_mixer(&self) -> Option<&CausalConv1d> {
        self.q_conv.as_ref()
    }

    /// The optional K causal conv mixer (present only when configured).
    pub fn k_conv_mixer(&self) -> Option<&CausalConv1d> {
        self.k_conv.as_ref()
    }

    /// Zero both mixer histories. Call between sequences (the KV cache is
    /// reset for the same reason).
    pub fn reset_conv_state(&self) {
        if let Some(c) = &self.q_conv {
            c.reset_state();
        }
        if let Some(c) = &self.k_conv {
            c.reset_state();
        }
    }

    /// Prefill-time conv application: `Some(new buffer)` only when enabled.
    fn conv_prefill_opt(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        conv: &Option<CausalConv1d>,
        input: &GpuBuffer,
        seq_len: u32,
        label: &str,
    ) -> Result<Option<GpuBuffer>> {
        match conv {
            Some(c) => Ok(Some(c.prefill_into(encoder, input, seq_len, label)?)),
            None => Ok(None),
        }
    }

    /// Decode-time conv application: `Some(new buffer)` only when enabled.
    fn conv_decode_opt(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        conv: &Option<CausalConv1d>,
        input: &GpuBuffer,
        label: &str,
    ) -> Result<Option<GpuBuffer>> {
        match conv {
            Some(c) => Ok(Some(c.decode_into(encoder, input, label)?)),
            None => Ok(None),
        }
    }

    // --- Weight accessors for upload (used by upload.rs) ---

    pub fn q_proj_accessor(&self) -> &Linear {
        &self.q_proj
    }

    pub fn k_proj_accessor(&self) -> &Linear {
        &self.k_proj
    }

    pub fn v_proj_accessor(&self) -> &Linear {
        &self.v_proj
    }

    pub fn out_proj_accessor(&self) -> &Linear {
        &self.out_proj
    }

    pub fn value_residual_proj_accessor(&self) -> Option<&Linear> {
        self.value_residual_proj.as_ref()
    }

    pub fn ffn_gate_accessor(&self) -> Option<&Linear> {
        self.ff_gate.as_ref()
    }

    pub fn ffn_up_accessor(&self) -> Option<&Linear> {
        self.ff_up.as_ref()
    }

    pub fn ffn_down_accessor(&self) -> Option<&Linear> {
        self.ff_down.as_ref()
    }

    pub fn moe_accessor(&self) -> Option<&RefCell<crate::model::moe_linear::MoELinear>> {
        self.moe_linear.as_ref()
    }

    pub fn ple_input_gate_accessor(&self) -> Option<&Linear> {
        self.ple_input_gate.as_ref()
    }

    pub fn ple_projection_accessor(&self) -> Option<&Linear> {
        self.ple_projection.as_ref()
    }

    // --- MLA accessors (for weight loading) ---

    /// Access the Q latent down-projection (present only in MLA mode).
    pub fn q_latent(&self) -> Option<&Linear> {
        self.q_latent.as_ref()
    }

    /// Access the K latent down-projection (present only in MLA mode).
    pub fn k_latent(&self) -> Option<&Linear> {
        self.k_latent.as_ref()
    }

    /// Access the V latent down-projection (present only in MLA mode).
    pub fn v_latent(&self) -> Option<&Linear> {
        self.v_latent.as_ref()
    }

    /// Access the latent de-projection (present only in MLA mode).
    pub fn out_latent(&self) -> Option<&Linear> {
        self.out_latent.as_ref()
    }

    /// Latent dimension (0 when MLA is disabled).
    pub fn latent_dim(&self) -> usize {
        self.latent_dim
    }

    /// Whether the MLA latent attention path is active.
    fn use_mla(&self) -> bool {
        self.latent_dim > 0
    }

    /// Per-head width used by the norms/RoPE/attention kernels.
    fn attn_head_dim(&self) -> usize {
        if self.use_mla() {
            self.latent_dim / self.num_heads
        } else {
            self.head_dim
        }
    }

    /// Total per-position width in the attention/KV space.
    fn attn_dim(&self) -> usize {
        self.num_heads * self.attn_head_dim()
    }

    /// Q projection output width (hidden_dim in MLA mode).
    fn proj_q_dim(&self) -> usize {
        if self.use_mla() {
            self.hidden_dim
        } else {
            self.num_heads * self.head_dim
        }
    }

    /// K/V projection output width (hidden_dim in MLA mode).
    fn proj_kv_dim(&self) -> usize {
        if self.use_mla() {
            self.hidden_dim
        } else {
            self.num_kv_heads * self.head_dim
        }
    }

    /// Project Q/K/V into latent space through the MLA down-projections.
    /// Buffers are `[seq_len, hidden_dim]`; the result is
    /// `[seq_len, latent_dim]` each. Mirrors `StandardTransformerLayer::project_latent`.
    fn project_latent(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        seq_len: u32,
    ) -> Result<(GpuBuffer, GpuBuffer, GpuBuffer)> {
        let f32_size = std::mem::size_of::<f32>();
        let bytes = seq_len as usize * self.latent_dim * f32_size;
        let q_lat = GpuBuffer::new(&self.device, bytes, Some("block_q_latent"))?;
        let k_lat = GpuBuffer::new(&self.device, bytes, Some("block_k_latent"))?;
        let v_lat = GpuBuffer::new(&self.device, bytes, Some("block_v_latent"))?;

        if let Some(ref q_latent) = self.q_latent {
            q_latent.forward(encoder, q, &q_lat, seq_len)?;
        }
        if let Some(ref k_latent) = self.k_latent {
            k_latent.forward(encoder, k, &k_lat, seq_len)?;
        }
        if let Some(ref v_latent) = self.v_latent {
            v_latent.forward(encoder, v, &v_lat, seq_len)?;
        }

        Ok((q_lat, k_lat, v_lat))
    }

    /// De-project the latent attention output back to `q_dim` through
    /// `out_latent`, ready for the existing `out_proj`.
    /// Mirrors `StandardTransformerLayer::deproject_latent`.
    fn deproject_latent(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        attn_out: &GpuBuffer,
        seq_len: u32,
    ) -> Result<GpuBuffer> {
        let q_dim = self.num_heads * self.head_dim;
        let f32_size = std::mem::size_of::<f32>();
        let out_buf = GpuBuffer::new(
            &self.device,
            seq_len as usize * q_dim * f32_size,
            Some("block_deproject_out"),
        )?;

        if let Some(ref out_latent) = self.out_latent {
            out_latent.forward(encoder, attn_out, &out_buf, seq_len)?;
        }

        Ok(out_buf)
    }

    pub fn forward_intra_block(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        hidden_states: &GpuBuffer,
        output: &GpuBuffer,
        partial_sum: &GpuBuffer,
        batch_size: u32,
        checkpoint_granularity: CheckpointGranularity,
        checkpoint_store: Option<&mut CheckpointStore>,
    ) -> Result<()> {
        tracing::debug!(
            "BlockAttnResLayer::forward_intra_block layer={} batch={} heads={}",
            self.layer_number,
            batch_size,
            self.num_heads
        );

        if checkpoint_granularity == CheckpointGranularity::PerBlock {
            if let Some(store) = checkpoint_store {
                store.save(
                    encoder,
                    self.layer_number,
                    "hidden_states_input",
                    hidden_states,
                )?;
            }
        }

        let hidden_dim = self.hidden_dim as u32;
        let intermediate_dim = self.intermediate_dim as u32;
        let numel = batch_size * hidden_dim;

        // --- Self-Attention ---

        // 1. Pre-attention RMSNorm
        let normed = GpuBuffer::new(
            &self.device,
            numel as usize * std::mem::size_of::<f32>(),
            Some("intra_normed"),
        )?;
        self.attn_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            hidden_states,
            &normed,
            batch_size,
            hidden_dim,
        )?;

        // 2. Q, K, V projections (with per-layer dims)
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let use_mla = self.use_mla();
        let attn_head_dim = self.attn_head_dim();
        let attn_dim = self.attn_dim();
        let proj_q_dim = self.proj_q_dim();
        let proj_kv_dim = self.proj_kv_dim();
        // Width of the tensors entering the per-head norms. In MLA mode Q, K
        // and V all live in latent space.
        let kv_width = if use_mla { attn_dim } else { kv_dim };
        // Width of the attention output (before the output projection).
        let out_width = if use_mla { attn_dim } else { q_dim };
        let f32_size = std::mem::size_of::<f32>();

        let q_buf = GpuBuffer::new(
            &self.device,
            batch_size as usize * proj_q_dim * f32_size,
            Some("intra_q"),
        )?;
        let k_buf = GpuBuffer::new(
            &self.device,
            batch_size as usize * proj_kv_dim * f32_size,
            Some("intra_k"),
        )?;
        let v_buf = GpuBuffer::new(
            &self.device,
            batch_size as usize * proj_kv_dim * f32_size,
            Some("intra_v"),
        )?;
        self.q_proj.forward(encoder, &normed, &q_buf, batch_size)?;
        self.k_proj.forward(encoder, &normed, &k_buf, batch_size)?;
        self.v_proj.forward(encoder, &normed, &v_buf, batch_size)?;

        // MLA: down-project Q/K/V into latent space before the per-head norms.
        let (q_attn, k_attn, v_attn) = if use_mla {
            self.project_latent(encoder, &q_buf, &k_buf, &v_buf, batch_size)?
        } else {
            (q_buf.clone(), k_buf.clone(), v_buf.clone())
        };

        // 3. Per-head Q/K/V RMSNorm (Gemma 4 features 3-4)
        let q_normed =
            GpuBuffer::new(&self.device, q_attn.size() as usize, Some("intra_q_normed"))?;
        let k_normed =
            GpuBuffer::new(&self.device, k_attn.size() as usize, Some("intra_k_normed"))?;
        let v_normed =
            GpuBuffer::new(&self.device, v_attn.size() as usize, Some("intra_v_normed"))?;
        self.q_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            &q_attn,
            &q_normed,
            batch_size,
            attn_dim as u32,
        )?;
        self.k_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            &k_attn,
            &k_normed,
            batch_size,
            kv_width as u32,
        )?;
        self.v_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            &v_attn,
            &v_normed,
            batch_size,
            kv_width as u32,
        )?;

        // 4. Scaled dot-product attention (seq_len=1 intra-block)
        let head_dim = attn_head_dim as u32;
        let num_heads = self.num_heads as u32;

        let scores = GpuBuffer::new(
            &self.device,
            batch_size as usize * self.num_heads * std::mem::size_of::<f32>(),
            Some("intra_attn_scores"),
        )?;
        self.matmul.dispatch(
            encoder,
            &q_normed,
            &k_normed,
            &scores,
            batch_size * num_heads,
            head_dim,
            1u32,
        )?;

        let scale_factor = 1.0f32 / (head_dim as f32).sqrt();
        self.elementwise.dispatch_scale(
            encoder,
            &scores,
            &scores,
            scale_factor,
            batch_size * num_heads,
        )?;

        let attn_weights = GpuBuffer::new(
            &self.device,
            batch_size as usize * self.num_heads * std::mem::size_of::<f32>(),
            Some("intra_attn_weights"),
        )?;
        self.softmax
            .dispatch(encoder, &scores, &attn_weights, batch_size, num_heads)?;

        let attn_out = GpuBuffer::new(
            &self.device,
            batch_size as usize * out_width * f32_size,
            Some("intra_attn_out"),
        )?;
        self.dispatch_head_weight_mul(
            encoder,
            &attn_weights,
            &v_normed,
            &attn_out,
            batch_size,
            num_heads,
            head_dim,
        )?;

        // Value residual learning: fuse V @ W_resid into attention tail
        if self.value_residual {
            let value_residual_out = GpuBuffer::new(
                &self.device,
                batch_size as usize * out_width * f32_size,
                Some("intra_value_residual"),
            )?;
            self.value_residual_proj.as_ref().unwrap().forward(
                encoder,
                &v_buf,
                &value_residual_out,
                batch_size,
            )?;
            self.elementwise.dispatch_add(
                encoder,
                &attn_out,
                &value_residual_out,
                &attn_out,
                batch_size * out_width as u32,
            )?;
        }

        // 5. Output projection (MLA de-projects latent -> q_dim first)
        let proj_out = GpuBuffer::new(
            &self.device,
            numel as usize * std::mem::size_of::<f32>(),
            Some("intra_proj_out"),
        )?;
        let proj_in = if use_mla {
            self.deproject_latent(encoder, &attn_out, batch_size)?
        } else {
            attn_out.clone()
        };
        self.out_proj
            .forward(encoder, &proj_in, &proj_out, batch_size)?;

        // 6. Post-attention RMSNorm + layer scalar + residual (features 1, 5)
        let post_attn = GpuBuffer::new(
            &self.device,
            proj_out.size() as usize,
            Some("intra_post_attn"),
        )?;
        self.post_attn_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            &proj_out,
            &post_attn,
            batch_size,
            hidden_dim,
        )?;
        if (self.layer_scalar - 1.0).abs() > 1e-8 {
            self.elementwise.dispatch_scale(
                encoder,
                &post_attn,
                &post_attn,
                self.layer_scalar,
                numel,
            )?;
        }
        self.elementwise
            .dispatch_add(encoder, hidden_states, &post_attn, output, numel)?;

        // --- Feed-Forward Network ---

        // 7. Pre-FFN RMSNorm
        let ff_normed = GpuBuffer::new(
            &self.device,
            numel as usize * std::mem::size_of::<f32>(),
            Some("intra_ff_normed"),
        )?;
        self.ff_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            output,
            &ff_normed,
            batch_size,
            hidden_dim,
        )?;

        // 8. FFN with gated activation (feature 10: GELU vs ReLU)
        if let Some(ref moe) = self.moe_linear {
            let mut moe_ref = moe.borrow_mut();
            let ff_out = moe_ref.forward(encoder, &ff_normed, batch_size as usize)?;

            let post_ffn = GpuBuffer::new(
                &self.device,
                ff_out.size() as usize,
                Some("intra_post_ffn_moe"),
            )?;
            self.post_ffn_norm.dispatch(
                &self.device,
                &self.queue,
                encoder,
                ff_out,
                &post_ffn,
                batch_size,
                hidden_dim,
            )?;
            if (self.layer_scalar - 1.0).abs() > 1e-8 {
                self.elementwise.dispatch_scale(
                    encoder,
                    &post_ffn,
                    &post_ffn,
                    self.layer_scalar,
                    numel,
                )?;
            }
            self.elementwise
                .dispatch_add(encoder, output, &post_ffn, output, numel)?;
        } else {
            let ff_gate_buf = GpuBuffer::new(
                &self.device,
                batch_size as usize * self.intermediate_dim * std::mem::size_of::<f32>(),
                Some("intra_ff_gate"),
            )?;
            let ff_up_buf = GpuBuffer::new(
                &self.device,
                batch_size as usize * self.intermediate_dim * std::mem::size_of::<f32>(),
                Some("intra_ff_up"),
            )?;

            self.ff_gate.as_ref().unwrap().forward(
                encoder,
                &ff_normed,
                &ff_gate_buf,
                batch_size,
            )?;
            self.ff_up
                .as_ref()
                .unwrap()
                .forward(encoder, &ff_normed, &ff_up_buf, batch_size)?;

            // Activation: act(up). Use a separate buffer: a read-only and a
            // read-write binding of the same buffer in one dispatch is invalid.
            let ff_act = GpuBuffer::new(
                &self.device,
                ff_up_buf.size() as usize,
                Some("intra_ff_act"),
            )?;
            if self.use_gelu {
                self.elementwise.dispatch_gelu(
                    encoder,
                    &ff_up_buf,
                    &ff_act,
                    batch_size * intermediate_dim,
                )?;
            } else {
                self.elementwise.dispatch_relu(
                    encoder,
                    &ff_up_buf,
                    &ff_act,
                    batch_size * intermediate_dim,
                )?;
            }
            // Gated: gate * act(up), written back into ff_up_buf (not read here).
            self.elementwise.dispatch_mul(
                encoder,
                &ff_gate_buf,
                &ff_act,
                &ff_up_buf,
                batch_size * intermediate_dim,
            )?;

            let ff_out = GpuBuffer::new(
                &self.device,
                numel as usize * std::mem::size_of::<f32>(),
                Some("intra_ff_out"),
            )?;
            self.ff_down
                .as_ref()
                .unwrap()
                .forward(encoder, &ff_up_buf, &ff_out, batch_size)?;

            // Post-FFN RMSNorm + layer scalar + residual (features 2, 5)
            let post_ffn =
                GpuBuffer::new(&self.device, ff_out.size() as usize, Some("intra_post_ffn"))?;
            self.post_ffn_norm.dispatch(
                &self.device,
                &self.queue,
                encoder,
                &ff_out,
                &post_ffn,
                batch_size,
                hidden_dim,
            )?;
            if (self.layer_scalar - 1.0).abs() > 1e-8 {
                self.elementwise.dispatch_scale(
                    encoder,
                    &post_ffn,
                    &post_ffn,
                    self.layer_scalar,
                    numel,
                )?;
            }
            self.elementwise
                .dispatch_add(encoder, output, &post_ffn, output, numel)?;
        }

        self.elementwise
            .dispatch_add(encoder, partial_sum, output, partial_sum, numel)?;

        tracing::debug!(
            "BlockAttnResLayer::forward_intra_block layer={} complete",
            self.layer_number
        );

        Ok(())
    }

    pub fn forward_decode_token(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        hidden_states: &GpuBuffer,
        kv_cache: &LayerKVCache,
    ) -> Result<GpuBuffer> {
        self.forward_decode_token_with_pos(encoder, hidden_states, kv_cache, None)
    }

    /// Decode a single token with optional position override for YaRN/StreamingLLM.
    /// When `effective_pos` is `Some(pos)`, uses that position for RoPE instead of
    /// the KV cache length. This enables context extension methods to remap
    /// positions without modifying the cache structure.
    pub fn forward_decode_token_with_pos(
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
        let use_mla = self.use_mla();
        let attn_head_dim = self.attn_head_dim() as u32;
        // MLA attention width (latent_dim); legacy buffers stay hidden-sized.
        let attn_width = if use_mla { self.attn_dim() } else { hidden_dim };

        let normed = GpuBuffer::new(&self.device, hidden_dim * f32_size, Some("decode_normed"))?;
        self.attn_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            hidden_states,
            &normed,
            1u32,
            hidden_dim as u32,
        )?;

        let q_buf = GpuBuffer::new(&self.device, hidden_dim * f32_size, Some("decode_q"))?;
        let k_buf = GpuBuffer::new(&self.device, hidden_dim * f32_size, Some("decode_k"))?;
        let v_buf = GpuBuffer::new(&self.device, hidden_dim * f32_size, Some("decode_v"))?;
        self.q_proj.forward(encoder, &normed, &q_buf, 1u32)?;
        self.k_proj.forward(encoder, &normed, &k_buf, 1u32)?;
        self.v_proj.forward(encoder, &normed, &v_buf, 1u32)?;

        let pos = effective_pos.unwrap_or_else(|| kv_cache.current_len());

        // Optional causal Q/K conv mixer, before RoPE.
        let q_conv_buf = self.conv_decode_opt(encoder, &self.q_conv, &q_buf, "decode_q_conv")?;
        let k_conv_buf = self.conv_decode_opt(encoder, &self.k_conv, &k_buf, "decode_k_conv")?;
        let q_for_rope = q_conv_buf.as_ref().unwrap_or(&q_buf);
        let k_for_rope = k_conv_buf.as_ref().unwrap_or(&k_buf);

        // MLA: down-project Q/K/V into latent space before RoPE.
        let (q_attn, k_attn, v_attn) = if use_mla {
            self.project_latent(encoder, q_for_rope, k_for_rope, &v_buf, 1u32)?
        } else {
            (q_for_rope.clone(), k_for_rope.clone(), v_buf.clone())
        };

        let rope_q = GpuBuffer::new(&self.device, attn_width * f32_size, Some("decode_rope_q"))?;
        let rope_k = GpuBuffer::new(&self.device, attn_width * f32_size, Some("decode_rope_k"))?;
        let rope_head_dim = if use_mla { attn_head_dim } else { head_dim };
        self.rope.dispatch_with_offset(
            encoder,
            &q_attn,
            &rope_q,
            1u32,
            num_heads,
            rope_head_dim,
            pos,
        )?;
        self.rope.dispatch_with_offset(
            encoder,
            &k_attn,
            &rope_k,
            1u32,
            num_heads,
            rope_head_dim,
            pos,
        )?;

        let new_len = kv_cache.update(encoder, &rope_k, &v_attn)?;

        let attn_out =
            GpuBuffer::new(&self.device, attn_width * f32_size, Some("decode_attn_out"))?;
        self.flash_decode.dispatch(
            encoder,
            &rope_q,
            kv_cache.key_buffer(),
            kv_cache.value_buffer(),
            &attn_out,
            new_len,
            num_heads,
            rope_head_dim,
        )?;

        let proj_out =
            GpuBuffer::new(&self.device, hidden_dim * f32_size, Some("decode_proj_out"))?;
        let proj_in = if use_mla {
            self.deproject_latent(encoder, &attn_out, 1u32)?
        } else {
            attn_out.clone()
        };
        self.out_proj.forward(encoder, &proj_in, &proj_out, 1u32)?;

        let residual1 = GpuBuffer::new(
            &self.device,
            hidden_dim * f32_size,
            Some("decode_residual1"),
        )?;
        self.elementwise.dispatch_add(
            encoder,
            hidden_states,
            &proj_out,
            &residual1,
            hidden_dim as u32,
        )?;

        let ff_normed = GpuBuffer::new(
            &self.device,
            hidden_dim * f32_size,
            Some("decode_ff_normed"),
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

        let output = GpuBuffer::new(&self.device, hidden_dim * f32_size, Some("decode_output"))?;

        if let Some(ref moe) = self.moe_linear {
            let mut moe_ref = moe.borrow_mut();
            let ff_out = moe_ref.forward(encoder, &ff_normed, 1)?;
            self.elementwise.dispatch_add(
                encoder,
                &residual1,
                ff_out,
                &output,
                hidden_dim as u32,
            )?;
        } else {
            let ff_hidden = GpuBuffer::new(
                &self.device,
                self.intermediate_dim * f32_size,
                Some("decode_ff_hidden"),
            )?;
            self.ff_up
                .as_ref()
                .unwrap()
                .forward(encoder, &ff_normed, &ff_hidden, 1u32)?;

            let ff_relu = GpuBuffer::new(
                &self.device,
                self.intermediate_dim * f32_size,
                Some("decode_ff_relu"),
            )?;
            self.elementwise
                .dispatch_relu(encoder, &ff_hidden, &ff_relu, intermediate_dim)?;

            let ff_out =
                GpuBuffer::new(&self.device, hidden_dim * f32_size, Some("decode_ff_out"))?;
            self.ff_down
                .as_ref()
                .unwrap()
                .forward(encoder, &ff_relu, &ff_out, 1u32)?;

            self.elementwise.dispatch_add(
                encoder,
                &residual1,
                &ff_out,
                &output,
                hidden_dim as u32,
            )?;
        }

        Ok(output)
    }

    /// Optimized decode: project K directly into KV cache, apply RoPE in-place.
    ///
    /// Eliminates the per-step `copy_buffer_to_buffer` by writing the K
    /// projection directly into the cache slot and applying RoPE in-place.
    /// The V projection still uses the regular path since V doesn't need RoPE.
    ///
    /// Callers should prefer this over `forward_decode_token_with_pos` for
    /// single-token decode steps.
    /// Optimized decode: project K directly into KV cache, apply RoPE in-place.
    ///
    /// Full Gemma 4 decode path with all features:
    /// - Per-head Q/K/V RMSNorm
    /// - Post-attention RMSNorm + layer scalar
    /// - Gated FFN (gate * act(up)) with GELU
    /// - Post-FFN RMSNorm + layer scalar
    pub fn forward_decode_token_direct(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        hidden_states: &GpuBuffer,
        kv_cache: &LayerKVCache,
        effective_pos: Option<u32>,
    ) -> Result<GpuBuffer> {
        let hidden_dim = self.hidden_dim;
        let num_heads = self.num_heads as u32;
        let num_kv_heads = self.num_kv_heads as u32;
        let head_dim = self.head_dim as u32;
        let intermediate_dim = self.intermediate_dim as u32;
        let f32_size = std::mem::size_of::<f32>();
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let use_mla = self.use_mla();
        let attn_head_dim = self.attn_head_dim() as u32;
        let attn_dim = self.attn_dim();
        let proj_q_dim = self.proj_q_dim();
        let proj_kv_dim = self.proj_kv_dim();
        // Width entering the per-head norms / KV cache. In MLA mode K and V are
        // latent vectors; Q is `attn_dim` in both modes.
        let q_width = attn_dim;
        let kv_width = if use_mla { attn_dim } else { kv_dim };
        let out_width = if use_mla { attn_dim } else { q_dim };
        let q_rope_head_dim = if use_mla { attn_head_dim } else { head_dim };
        let (k_rope_heads, k_rope_head_dim) = if use_mla {
            (num_heads, attn_head_dim)
        } else {
            (num_kv_heads, head_dim)
        };

        // RMSNorm on input
        let normed = GpuBuffer::new(
            &self.device,
            hidden_dim * f32_size,
            Some("decode_direct_normed"),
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
        let q_buf = GpuBuffer::new(&self.device, proj_q_dim * f32_size, Some("decode_direct_q"))?;
        self.q_proj.forward(encoder, &normed, &q_buf, 1u32)?;

        // Optional causal Q conv mixer, before the per-head norm.
        let q_conv_buf =
            self.conv_decode_opt(encoder, &self.q_conv, &q_buf, "decode_direct_q_conv")?;
        let q_for_norm = q_conv_buf.as_ref().unwrap_or(&q_buf);

        // MLA: down-project Q into latent space before the per-head norm.
        let q_attn = if use_mla {
            let out = GpuBuffer::new(
                &self.device,
                q_width * f32_size,
                Some("decode_direct_q_latent"),
            )?;
            self.q_latent
                .as_ref()
                .unwrap()
                .forward(encoder, q_for_norm, &out, 1u32)?;
            out
        } else {
            q_for_norm.clone()
        };

        // Per-head Q RMSNorm
        let q_normed = GpuBuffer::new(
            &self.device,
            q_width * f32_size,
            Some("decode_direct_q_normed"),
        )?;
        self.q_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            &q_attn,
            &q_normed,
            1u32,
            q_width as u32,
        )?;

        // K projection → temp buffer → K RMSNorm → cache slot
        let k_buf = GpuBuffer::new(
            &self.device,
            proj_kv_dim * f32_size,
            Some("decode_direct_k"),
        )?;
        self.k_proj.forward(encoder, &normed, &k_buf, 1u32)?;

        // Optional causal K conv mixer, before the per-head norm.
        let k_conv_buf =
            self.conv_decode_opt(encoder, &self.k_conv, &k_buf, "decode_direct_k_conv")?;
        let k_for_norm = k_conv_buf.as_ref().unwrap_or(&k_buf);

        // MLA: down-project K into latent space before the per-head norm.
        let k_attn = if use_mla {
            let out = GpuBuffer::new(
                &self.device,
                kv_width * f32_size,
                Some("decode_direct_k_latent"),
            )?;
            self.k_latent
                .as_ref()
                .unwrap()
                .forward(encoder, k_for_norm, &out, 1u32)?;
            out
        } else {
            k_for_norm.clone()
        };

        // Per-head K RMSNorm
        let k_normed = GpuBuffer::new(
            &self.device,
            kv_width * f32_size,
            Some("decode_direct_k_normed"),
        )?;
        self.k_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            &k_attn,
            &k_normed,
            1u32,
            kv_width as u32,
        )?;

        // Copy K into cache slot then apply RoPE in-place
        let pos = effective_pos.unwrap_or_else(|| kv_cache.current_len());
        let per_pos_bytes = if use_mla {
            attn_dim as u64 * f32_size as u64
        } else {
            num_kv_heads as u64 * head_dim as u64 * f32_size as u64
        };
        let slot_offset = kv_cache.current_len() as u64 * per_pos_bytes;
        let kv_row_bytes = kv_width as u64 * f32_size as u64;

        encoder.copy_buffer_to_buffer(
            k_normed.buffer(),
            0,
            kv_cache.key_buffer().buffer(),
            slot_offset,
            kv_row_bytes,
        );

        // RoPE in-place on the cache slot (after K norm)
        self.rope.dispatch_inplace_at_offset(
            encoder,
            kv_cache.key_buffer().buffer(),
            slot_offset,
            kv_row_bytes,
            1u32,
            k_rope_heads,
            k_rope_head_dim,
            pos,
        )?;

        // V projection → temp → V norm → cache
        let v_buf = GpuBuffer::new(
            &self.device,
            proj_kv_dim * f32_size,
            Some("decode_direct_v"),
        )?;
        self.v_proj.forward(encoder, &normed, &v_buf, 1u32)?;

        // MLA: down-project V into latent space before the per-head norm.
        let v_attn = if use_mla {
            let out = GpuBuffer::new(
                &self.device,
                kv_width * f32_size,
                Some("decode_direct_v_latent"),
            )?;
            self.v_latent
                .as_ref()
                .unwrap()
                .forward(encoder, &v_buf, &out, 1u32)?;
            out
        } else {
            v_buf.clone()
        };

        let v_normed = GpuBuffer::new(
            &self.device,
            kv_width * f32_size,
            Some("decode_direct_v_normed"),
        )?;
        self.v_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            &v_attn,
            &v_normed,
            1u32,
            kv_width as u32,
        )?;

        // RoPE on Q (needs its own buffer)
        let rope_q = GpuBuffer::new(
            &self.device,
            q_width * f32_size,
            Some("decode_direct_rope_q"),
        )?;
        self.rope.dispatch_with_offset(
            encoder,
            &q_normed,
            &rope_q,
            1u32,
            num_heads,
            q_rope_head_dim,
            pos,
        )?;

        // V: copy into cache (no RoPE needed for V)
        let v_slot_offset = kv_cache.current_len() as u64 * per_pos_bytes;
        encoder.copy_buffer_to_buffer(
            v_normed.buffer(),
            0,
            kv_cache.value_buffer().buffer(),
            v_slot_offset,
            (v_normed.size() as u64).min(per_pos_bytes),
        );
        kv_cache.increment_len();
        let new_len = kv_cache.current_len();

        // Flash decode attention
        let attn_out = GpuBuffer::new(
            &self.device,
            out_width * f32_size,
            Some("decode_direct_attn_out"),
        )?;

        self.flash_decode.dispatch(
            encoder,
            &rope_q,
            kv_cache.key_buffer(),
            kv_cache.value_buffer(),
            &attn_out,
            new_len,
            num_heads,
            q_rope_head_dim,
        )?;

        // Value residual learning: fuse V @ W_resid into attention tail
        if self.value_residual {
            let value_residual_out = GpuBuffer::new(
                &self.device,
                out_width * f32_size,
                Some("decode_direct_value_residual"),
            )?;
            self.value_residual_proj.as_ref().unwrap().forward(
                encoder,
                &v_buf,
                &value_residual_out,
                1u32,
            )?;
            self.elementwise.dispatch_add(
                encoder,
                &attn_out,
                &value_residual_out,
                &attn_out,
                out_width as u32,
            )?;
        }

        // Output projection (MLA de-projects latent -> q_dim first)
        let proj_out = GpuBuffer::new(
            &self.device,
            hidden_dim * f32_size,
            Some("decode_direct_proj"),
        )?;
        let proj_in = if use_mla {
            self.deproject_latent(encoder, &attn_out, 1u32)?
        } else {
            attn_out.clone()
        };
        self.out_proj.forward(encoder, &proj_in, &proj_out, 1u32)?;

        // Post-attention RMSNorm + layer scalar + residual
        let post_attn = GpuBuffer::new(
            &self.device,
            hidden_dim * f32_size,
            Some("decode_direct_post_attn"),
        )?;
        self.post_attn_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            &proj_out,
            &post_attn,
            1u32,
            hidden_dim as u32,
        )?;
        if (self.layer_scalar - 1.0).abs() > 1e-8 {
            self.elementwise.dispatch_scale(
                encoder,
                &post_attn,
                &post_attn,
                self.layer_scalar,
                hidden_dim as u32,
            )?;
        }
        let residual1 = GpuBuffer::new(
            &self.device,
            hidden_dim * f32_size,
            Some("decode_direct_res1"),
        )?;
        self.elementwise.dispatch_add(
            encoder,
            hidden_states,
            &post_attn,
            &residual1,
            hidden_dim as u32,
        )?;

        // Pre-FFN RMSNorm
        let ff_normed = GpuBuffer::new(
            &self.device,
            hidden_dim * f32_size,
            Some("decode_direct_ff_norm"),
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

        let output = GpuBuffer::new(
            &self.device,
            hidden_dim * f32_size,
            Some("decode_direct_output"),
        )?;

        // FFN: MoE or gated dense
        if let Some(ref moe) = self.moe_linear {
            let mut moe_ref = moe.borrow_mut();
            let ff_out = moe_ref.forward(encoder, &ff_normed, 1)?;

            let post_ffn = GpuBuffer::new(
                &self.device,
                hidden_dim * f32_size,
                Some("decode_direct_post_ffn"),
            )?;
            self.post_ffn_norm.dispatch(
                &self.device,
                &self.queue,
                encoder,
                ff_out,
                &post_ffn,
                1u32,
                hidden_dim as u32,
            )?;
            if (self.layer_scalar - 1.0).abs() > 1e-8 {
                self.elementwise.dispatch_scale(
                    encoder,
                    &post_ffn,
                    &post_ffn,
                    self.layer_scalar,
                    hidden_dim as u32,
                )?;
            }
            self.elementwise.dispatch_add(
                encoder,
                &residual1,
                &post_ffn,
                &output,
                hidden_dim as u32,
            )?;
        } else {
            let ff_gate = GpuBuffer::new(
                &self.device,
                self.intermediate_dim * f32_size,
                Some("decode_direct_ff_gate"),
            )?;
            let ff_up = GpuBuffer::new(
                &self.device,
                self.intermediate_dim * f32_size,
                Some("decode_direct_ff_up"),
            )?;

            self.ff_gate
                .as_ref()
                .unwrap()
                .forward(encoder, &ff_normed, &ff_gate, 1u32)?;
            self.ff_up
                .as_ref()
                .unwrap()
                .forward(encoder, &ff_normed, &ff_up, 1u32)?;

            let ff_act = GpuBuffer::new(
                &self.device,
                self.intermediate_dim * f32_size,
                Some("decode_direct_ff_act"),
            )?;
            if self.use_gelu {
                self.elementwise
                    .dispatch_gelu(encoder, &ff_up, &ff_act, intermediate_dim)?;
            } else {
                self.elementwise
                    .dispatch_relu(encoder, &ff_up, &ff_act, intermediate_dim)?;
            }
            self.elementwise
                .dispatch_mul(encoder, &ff_gate, &ff_act, &ff_up, intermediate_dim)?;

            let ff_out = GpuBuffer::new(
                &self.device,
                hidden_dim * f32_size,
                Some("decode_direct_ff_out"),
            )?;
            self.ff_down
                .as_ref()
                .unwrap()
                .forward(encoder, &ff_up, &ff_out, 1u32)?;

            let post_ffn = GpuBuffer::new(
                &self.device,
                hidden_dim * f32_size,
                Some("decode_direct_post_ffn"),
            )?;
            self.post_ffn_norm.dispatch(
                &self.device,
                &self.queue,
                encoder,
                &ff_out,
                &post_ffn,
                1u32,
                hidden_dim as u32,
            )?;
            if (self.layer_scalar - 1.0).abs() > 1e-8 {
                self.elementwise.dispatch_scale(
                    encoder,
                    &post_ffn,
                    &post_ffn,
                    self.layer_scalar,
                    hidden_dim as u32,
                )?;
            }
            self.elementwise.dispatch_add(
                encoder,
                &residual1,
                &post_ffn,
                &output,
                hidden_dim as u32,
            )?;
        }

        Ok(output)
    }

    pub fn forward_prefill(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        hidden_states: &GpuBuffer,
        kv_cache: &LayerKVCache,
        seq_len: u32,
    ) -> Result<GpuBuffer> {
        let hidden_dim = self.hidden_dim;
        let num_heads = self.num_heads as u32;
        let num_kv_heads = self.num_kv_heads as u32;
        let head_dim = self.head_dim as u32;
        let intermediate_dim = self.intermediate_dim as u32;
        let f32_size = std::mem::size_of::<f32>();
        let numel = seq_len * hidden_dim as u32;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let use_mla = self.use_mla();
        let attn_head_dim = self.attn_head_dim() as u32;
        let attn_dim = self.attn_dim();
        let proj_q_dim = self.proj_q_dim();
        let proj_kv_dim = self.proj_kv_dim();
        // Width entering the per-head norms. MLA runs attention on latent
        // vectors; Q is `attn_dim` in both modes (q_dim == heads * head_dim).
        let kv_width = if use_mla { attn_dim } else { kv_dim };
        let out_width = if use_mla { attn_dim } else { q_dim };
        let attn_head_dim_all = if use_mla { attn_head_dim } else { head_dim };

        // Pre-attention RMSNorm
        let normed = GpuBuffer::new(
            &self.device,
            seq_len as usize * hidden_dim * f32_size,
            Some("prefill_normed"),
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

        // Q, K, V projections
        let q_buf = GpuBuffer::new(
            &self.device,
            seq_len as usize * proj_q_dim * f32_size,
            Some("prefill_q"),
        )?;
        let k_buf = GpuBuffer::new(
            &self.device,
            seq_len as usize * proj_kv_dim * f32_size,
            Some("prefill_k"),
        )?;
        let v_buf = GpuBuffer::new(
            &self.device,
            seq_len as usize * proj_kv_dim * f32_size,
            Some("prefill_v"),
        )?;
        self.q_proj.forward(encoder, &normed, &q_buf, seq_len)?;
        self.k_proj.forward(encoder, &normed, &k_buf, seq_len)?;
        self.v_proj.forward(encoder, &normed, &v_buf, seq_len)?;

        // Optional causal Q/K conv mixer, before the per-head norms.
        let q_conv_buf =
            self.conv_prefill_opt(encoder, &self.q_conv, &q_buf, seq_len, "prefill_q_conv")?;
        let k_conv_buf =
            self.conv_prefill_opt(encoder, &self.k_conv, &k_buf, seq_len, "prefill_k_conv")?;
        let q_for_norm = q_conv_buf.as_ref().unwrap_or(&q_buf);
        let k_for_norm = k_conv_buf.as_ref().unwrap_or(&k_buf);

        // MLA: down-project Q/K/V into latent space before the per-head norms.
        let (q_attn, k_attn, v_attn) = if use_mla {
            self.project_latent(encoder, q_for_norm, k_for_norm, &v_buf, seq_len)?
        } else {
            (q_for_norm.clone(), k_for_norm.clone(), v_buf.clone())
        };

        // Per-head Q/K/V RMSNorm
        let q_normed = GpuBuffer::new(
            &self.device,
            q_attn.size() as usize,
            Some("prefill_q_normed"),
        )?;
        let k_normed = GpuBuffer::new(
            &self.device,
            k_attn.size() as usize,
            Some("prefill_k_normed"),
        )?;
        let v_normed = GpuBuffer::new(
            &self.device,
            v_attn.size() as usize,
            Some("prefill_v_normed"),
        )?;
        self.q_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            &q_attn,
            &q_normed,
            seq_len,
            attn_dim as u32,
        )?;
        self.k_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            &k_attn,
            &k_normed,
            seq_len,
            kv_width as u32,
        )?;
        self.v_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            &v_attn,
            &v_normed,
            seq_len,
            kv_width as u32,
        )?;

        // RoPE
        let pos = kv_cache.current_len();
        let rope_q = GpuBuffer::new(
            &self.device,
            q_normed.size() as usize,
            Some("prefill_rope_q"),
        )?;
        let rope_k = GpuBuffer::new(
            &self.device,
            k_normed.size() as usize,
            Some("prefill_rope_k"),
        )?;
        let (k_rope_heads, k_rope_head_dim) = if use_mla {
            (num_heads, attn_head_dim)
        } else {
            (num_kv_heads, head_dim)
        };
        self.rope.dispatch_with_offset(
            encoder,
            &q_normed,
            &rope_q,
            seq_len,
            num_heads,
            attn_head_dim_all,
            pos,
        )?;
        self.rope.dispatch_with_offset(
            encoder,
            &k_normed,
            &rope_k,
            seq_len,
            k_rope_heads,
            k_rope_head_dim,
            pos,
        )?;

        // KV cache update
        let _new_len = kv_cache.update_batch(encoder, &rope_k, &v_normed, seq_len)?;

        // Prefill attention (causal)
        let attn_out = GpuBuffer::new(
            &self.device,
            seq_len as usize * out_width * f32_size,
            Some("prefill_attn_out"),
        )?;
        self.prefill_attn.dispatch(
            encoder,
            &rope_q,
            &rope_k,
            &v_normed,
            &attn_out,
            seq_len,
            num_heads,
            attn_head_dim_all,
        )?;

        // Value residual learning: add V @ W_resid to attn_out
        if self.value_residual {
            let value_residual_out = GpuBuffer::new(
                &self.device,
                seq_len as usize * out_width * f32_size,
                Some("prefill_value_residual"),
            )?;
            // Non-MLA keeps feeding the normed V (as before); MLA feeds the
            // pre-latent V because the residual projection is hidden-sized.
            let vr_input = if use_mla { &v_buf } else { &v_normed };
            self.value_residual_proj.as_ref().unwrap().forward(
                encoder,
                vr_input,
                &value_residual_out,
                seq_len,
            )?;
            self.elementwise.dispatch_add(
                encoder,
                &attn_out,
                &value_residual_out,
                &attn_out,
                seq_len * out_width as u32,
            )?;
        }

        // Output projection (MLA de-projects latent -> q_dim first)
        let proj_out = GpuBuffer::new(
            &self.device,
            seq_len as usize * hidden_dim * f32_size,
            Some("prefill_proj_out"),
        )?;
        let proj_in = if use_mla {
            self.deproject_latent(encoder, &attn_out, seq_len)?
        } else {
            attn_out.clone()
        };
        self.out_proj
            .forward(encoder, &proj_in, &proj_out, seq_len)?;

        // Post-attention RMSNorm + layer scalar + residual
        let post_attn = GpuBuffer::new(
            &self.device,
            proj_out.size() as usize,
            Some("prefill_post_attn"),
        )?;
        self.post_attn_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            &proj_out,
            &post_attn,
            seq_len,
            hidden_dim as u32,
        )?;
        if (self.layer_scalar - 1.0).abs() > 1e-8 {
            self.elementwise.dispatch_scale(
                encoder,
                &post_attn,
                &post_attn,
                self.layer_scalar,
                numel,
            )?;
        }
        let residual1 = GpuBuffer::new(
            &self.device,
            seq_len as usize * hidden_dim * f32_size,
            Some("prefill_residual1"),
        )?;
        self.elementwise
            .dispatch_add(encoder, hidden_states, &post_attn, &residual1, numel)?;

        // Pre-FFN RMSNorm
        let ff_normed = GpuBuffer::new(
            &self.device,
            seq_len as usize * hidden_dim * f32_size,
            Some("prefill_ff_normed"),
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

        let output = GpuBuffer::new(
            &self.device,
            seq_len as usize * hidden_dim * f32_size,
            Some("prefill_output"),
        )?;

        // FFN
        if let Some(ref moe) = self.moe_linear {
            let mut moe_ref = moe.borrow_mut();
            let ff_out = moe_ref.forward(encoder, &ff_normed, seq_len as usize)?;

            let post_ffn = GpuBuffer::new(
                &self.device,
                ff_out.size() as usize,
                Some("prefill_post_ffn_moe"),
            )?;
            self.post_ffn_norm.dispatch(
                &self.device,
                &self.queue,
                encoder,
                ff_out,
                &post_ffn,
                seq_len,
                hidden_dim as u32,
            )?;
            if (self.layer_scalar - 1.0).abs() > 1e-8 {
                self.elementwise.dispatch_scale(
                    encoder,
                    &post_ffn,
                    &post_ffn,
                    self.layer_scalar,
                    numel,
                )?;
            }
            self.elementwise
                .dispatch_add(encoder, &residual1, &post_ffn, &output, numel)?;
        } else {
            let ff_gate = GpuBuffer::new(
                &self.device,
                seq_len as usize * self.intermediate_dim * f32_size,
                Some("prefill_ff_gate"),
            )?;
            let ff_up = GpuBuffer::new(
                &self.device,
                seq_len as usize * self.intermediate_dim * f32_size,
                Some("prefill_ff_up"),
            )?;

            self.ff_gate
                .as_ref()
                .unwrap()
                .forward(encoder, &ff_normed, &ff_gate, seq_len)?;
            self.ff_up
                .as_ref()
                .unwrap()
                .forward(encoder, &ff_normed, &ff_up, seq_len)?;

            let ff_act = GpuBuffer::new(
                &self.device,
                seq_len as usize * self.intermediate_dim * f32_size,
                Some("prefill_ff_act"),
            )?;
            if self.use_gelu {
                self.elementwise.dispatch_gelu(
                    encoder,
                    &ff_up,
                    &ff_act,
                    seq_len * intermediate_dim,
                )?;
            } else {
                self.elementwise.dispatch_relu(
                    encoder,
                    &ff_up,
                    &ff_act,
                    seq_len * intermediate_dim,
                )?;
            }
            self.elementwise.dispatch_mul(
                encoder,
                &ff_gate,
                &ff_act,
                &ff_up,
                seq_len * intermediate_dim,
            )?;

            let ff_out = GpuBuffer::new(
                &self.device,
                seq_len as usize * hidden_dim * f32_size,
                Some("prefill_ff_out"),
            )?;
            self.ff_down
                .as_ref()
                .unwrap()
                .forward(encoder, &ff_up, &ff_out, seq_len)?;

            let post_ffn = GpuBuffer::new(
                &self.device,
                ff_out.size() as usize,
                Some("prefill_post_ffn"),
            )?;
            self.post_ffn_norm.dispatch(
                &self.device,
                &self.queue,
                encoder,
                &ff_out,
                &post_ffn,
                seq_len,
                hidden_dim as u32,
            )?;
            if (self.layer_scalar - 1.0).abs() > 1e-8 {
                self.elementwise.dispatch_scale(
                    encoder,
                    &post_ffn,
                    &post_ffn,
                    self.layer_scalar,
                    numel,
                )?;
            }
            self.elementwise
                .dispatch_add(encoder, &residual1, &post_ffn, &output, numel)?;
        }

        Ok(output)
    }

    fn dispatch_head_weight_mul(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        weights: &GpuBuffer,
        values: &GpuBuffer,
        output: &GpuBuffer,
        batch_size: u32,
        num_heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        let params_data: [u32; 3] = [batch_size, num_heads, head_dim];
        let params_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Head Weight Mul Params"),
            size: 12,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        params_buffer
            .slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(bytemuck::cast_slice(&params_data));
        params_buffer.unmap();

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Head Weight Mul Bind Group"),
            layout: &self.head_weight_mul.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: weights.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: values.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });

        let total_elements = batch_size * num_heads * head_dim;
        let workgroup_count = (total_elements + 255) / 256;

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Head Weight Mul Compute Pass"),
            timestamp_writes: None,
        });

        pass.set_pipeline(&self.head_weight_mul.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(workgroup_count, 1, 1);

        drop(pass);

        Ok(())
    }

    /// Causal inter-block attention.
    ///
    /// `block_reps` holds `[num_entries, batch, hidden]` per-position causal
    /// means (built by [`CausalPrefixOp`] in the model forward). `query` is the
    /// current block output, `[batch, hidden]`, one row per position. Each
    /// position attends only to its own summary row, so no position can see a
    /// later token.
    pub fn forward_inter_block(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        block_reps: &GpuBuffer,
        query: &GpuBuffer,
        attn_output: &GpuBuffer,
        num_entries: u32,
        batch_size: u32,
    ) -> Result<()> {
        tracing::debug!(
            "BlockAttnResLayer::forward_inter_block layer={} num_entries={} batch={}",
            self.layer_number,
            num_entries,
            batch_size
        );

        let hidden_dim = self.hidden_dim as u32;
        if num_entries == 0 || batch_size == 0 {
            return Ok(());
        }

        // Norm each (entry, position) row with attn_res_norm.
        let normed_keys = GpuBuffer::new(
            &self.device,
            num_entries as usize
                * batch_size as usize
                * self.hidden_dim
                * std::mem::size_of::<f32>(),
            Some("inter_normed_keys"),
        )?;
        self.attn_res_norm.dispatch(
            &self.device,
            &self.queue,
            encoder,
            block_reps,
            &normed_keys,
            num_entries * batch_size,
            hidden_dim,
        )?;

        let scale = 1.0f32 / (self.hidden_dim as f32).sqrt();
        if self.use_mla() {
            let latent_dim = self.latent_dim;
            let f32_size = std::mem::size_of::<f32>();
            // Operate the inter-block attention in latent space: block summary
            // keys and the current block query are down-projected first.
            let latent_keys = GpuBuffer::new(
                &self.device,
                num_entries as usize * batch_size as usize * latent_dim * f32_size,
                Some("inter_latent_keys"),
            )?;
            self.k_latent.as_ref().unwrap().forward(
                encoder,
                &normed_keys,
                &latent_keys,
                num_entries * batch_size,
            )?;
            let latent_query = GpuBuffer::new(
                &self.device,
                batch_size as usize * latent_dim * f32_size,
                Some("inter_latent_query"),
            )?;
            self.q_latent
                .as_ref()
                .unwrap()
                .forward(encoder, query, &latent_query, batch_size)?;

            let latent_out = GpuBuffer::new(
                &self.device,
                batch_size as usize * latent_dim * f32_size,
                Some("inter_latent_out"),
            )?;
            let latent_scale = 1.0f32 / (latent_dim as f32).sqrt();
            self.inter_block_attn.dispatch(
                encoder,
                &latent_query,
                &latent_keys,
                &latent_out,
                batch_size,
                num_entries,
                latent_dim as u32,
                latent_scale,
            )?;

            // De-project latent -> q_dim, then through the existing out_proj
            // back to hidden space for the residual add.
            let q_dim = self.num_heads * self.head_dim;
            let deproj = GpuBuffer::new(
                &self.device,
                batch_size as usize * q_dim * f32_size,
                Some("inter_deproject"),
            )?;
            self.out_latent
                .as_ref()
                .unwrap()
                .forward(encoder, &latent_out, &deproj, batch_size)?;
            let proj = GpuBuffer::new(
                &self.device,
                batch_size as usize * self.hidden_dim * f32_size,
                Some("inter_out_proj"),
            )?;
            self.out_proj.forward(encoder, &deproj, &proj, batch_size)?;
            encoder.copy_buffer_to_buffer(
                proj.buffer(),
                0,
                attn_output.buffer(),
                0,
                proj.size() as u64,
            );
        } else {
            self.inter_block_attn.dispatch(
                encoder,
                query,
                &normed_keys,
                attn_output,
                batch_size,
                num_entries,
                hidden_dim,
                scale,
            )?;
        }

        tracing::debug!(
            "BlockAttnResLayer::forward_inter_block layer={} complete",
            self.layer_number
        );

        Ok(())
    }
}
