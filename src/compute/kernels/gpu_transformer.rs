//! GPU compute shaders for the full transformer forward pass.
//! All operations run on GPU with zero intermediate CPU transfers.
//!
//! Shaders:
//! - rmsnorm_weighted: RMSNorm with learned weight (scale) parameter
//! - silu_multiply: SiLU(x) * y (gate activation)
//! - residual_add: a + b (elementwise)
//! - embedding_gather: token_ids → hidden states
//! - causal_attention: self-attention with causal mask + GQA

use crate::compute::GpuBuffer;
use crate::error::Result;
use wgpu::{
    BindGroupLayout, BufferDescriptor, BufferUsages, CommandEncoder, ComputePipeline, Device,
    PipelineLayoutDescriptor, Queue, ShaderModuleDescriptor, ShaderSource,
};

// ========================================================================
// WGSL Shaders
// ========================================================================

/// RMSNorm with learned weight: output[i] = input[i] * inv_rms * weight[i]
const RMSNORM_WEIGHTED_WGSL: &str = r#"
struct Params {
    hidden_dim: u32,
    rows: u32,
}

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> wg_data: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let row = wid.x;
    let col = lid.x;
    let hidden_dim = params.hidden_dim;

    // Phase 1: partial sum of squares
    var partial = 0.0;
    for (var c = col; c < hidden_dim; c = c + 256u) {
        let v = input[row * hidden_dim + c];
        partial = partial + v * v;
    }
    wg_data[col] = partial;
    workgroupBarrier();

    // Phase 2: parallel reduction
    var stride = 128u;
    while (stride > 0u) {
        if (col < stride) {
            wg_data[col] = wg_data[col] + wg_data[col + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }

    // Phase 3: broadcast inv_rms, apply norm + weight
    var inv_rms = 1.0;
    if (col == 0u) {
        inv_rms = inverseSqrt(wg_data[0u] / f32(hidden_dim) + 1e-6);
        wg_data[0u] = inv_rms;
    }
    workgroupBarrier();
    inv_rms = wg_data[0u];

    for (var c = col; c < hidden_dim; c = c + 256u) {
        let idx = row * hidden_dim + c;
        output[idx] = input[idx] * inv_rms * weight[c];
    }
}
"#;

/// SiLU activation followed by elementwise multiply: silu(x) * y
/// Used for SwiGLU: gate_proj output is SiLU'd, then multiplied by up_proj output.
const SILU_MULTIPLY_WGSL: &str = r#"
struct Params {
    n: u32,
}

@group(0) @binding(0) var<storage, read> gated: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n) { return; }
    let x = gated[i];
    let silu_x = x / (1.0 + exp(-x));
    output[i] = silu_x * up[i];
}
"#;

/// Elementwise residual add: output = a + b
const RESIDUAL_ADD_WGSL: &str = r#"
struct Params {
    n: u32,
}

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n) { return; }
    output[i] = a[i] + b[i];
}
"#;

/// Embedding gather: token_ids → hidden states, scaled by sqrt(hidden_dim)
/// Each invocation handles one (token, dim) pair.
const EMBEDDING_GATHER_WGSL: &str = r#"
struct Params {
    seq_len: u32,
    hidden_dim: u32,
    vocab_size: u32,
}

@group(0) @binding(0) var<storage, read> token_ids: array<u32>;
@group(0) @binding(1) var<storage, read> embed_table: array<f32>;  // [vocab_size × hidden_dim]
@group(0) @binding(2) var<storage, read_write> output: array<f32>; // [seq_len × hidden_dim]
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat = gid.x;
    let seq_len = params.seq_len;
    let hidden_dim = params.hidden_dim;
    let total = seq_len * hidden_dim;
    if (flat >= total) { return; }

    let t = flat / hidden_dim;
    let d = flat % hidden_dim;
    let tid = token_ids[t];

    let scale = sqrt(f32(hidden_dim));
    let idx = tid * hidden_dim + d;
    if (idx < params.vocab_size * hidden_dim) {
        output[flat] = embed_table[idx] * scale;
    } else {
        output[flat] = 0.0;
    }
}
"#;

/// Causal self-attention with GQA.
/// Q: [seq × num_heads × head_dim], K: [seq × num_kv_heads × head_dim], V: same as K
/// Output: [seq × num_heads × head_dim]
/// Uses online softmax for numerical stability.
const CAUSAL_ATTENTION_GQA_WGSL: &str = r#"
struct Params {
    seq_len: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    kv_group_size: u32,  // num_heads / num_kv_heads
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(16, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let seq = params.seq_len;
    let nh = params.num_heads;
    let nkv = params.num_kv_heads;
    let hd = params.head_dim;
    let kv_group = params.kv_group_size;

    let t = gid.x;  // query token position
    let h = gid.y;  // query head index

    if (t >= seq || h >= nh) { return; }

    // Map query head to KV head
    let kv_h = h / kv_group;

    let q_offset = t * nh * hd + h * hd;
    let scale = 1.0 / sqrt(f32(hd));

    // Online softmax: track max and sum.
    //
    // This used a fixed `array<f32, 256>` to keep the scores between passes,
    // with a comment claiming 256 was the maximum sequence length. The model is
    // configured with `max_seq = 1024`, so every position past 255 indexed the
    // array out of bounds. Recomputing the dot product is stateless, costs no
    // memory, and is correct at any length.
    var max_val = -1e30;
    var sum_val = 0.0;

    // First pass: maximum, for numerical stability.
    for (var s = 0u; s <= t; s = s + 1u) {
        let k_offset = s * nkv * hd + kv_h * hd;
        var dot = 0.0;
        for (var d = 0u; d < hd; d = d + 1u) {
            dot = dot + q[q_offset + d] * k[k_offset + d];
        }
        let score = dot * scale;
        if (score > max_val) {
            max_val = score;
        }
    }

    // Second pass: sum of exp(score - max).
    for (var s = 0u; s <= t; s = s + 1u) {
        let k_offset = s * nkv * hd + kv_h * hd;
        var dot = 0.0;
        for (var d = 0u; d < hd; d = d + 1u) {
            dot = dot + q[q_offset + d] * k[k_offset + d];
        }
        sum_val = sum_val + exp(dot * scale - max_val);
    }

    // Third pass: weighted sum of V. The QK dot is computed once per key
    // position and accumulated into every output dimension; computing it in
    // the inner `d` loop instead makes this pass O(seq·hd²) rather than
    // O(seq·hd). `acc` replaces the removed score array and is bounded by the
    // largest head_dim the models use (256).
    var acc: array<f32, 256>;
    for (var d = 0u; d < hd; d = d + 1u) {
        acc[d] = 0.0;
    }
    for (var s = 0u; s <= t; s = s + 1u) {
        let k_offset = s * nkv * hd + kv_h * hd;
        var dot = 0.0;
        for (var dd = 0u; dd < hd; dd = dd + 1u) {
            dot = dot + q[q_offset + dd] * k[k_offset + dd];
        }
        let weight = exp(dot * scale - max_val) / sum_val;
        let v_offset = s * nkv * hd + kv_h * hd;
        for (var d = 0u; d < hd; d = d + 1u) {
            acc[d] = acc[d] + weight * v[v_offset + d];
        }
    }
    let out_offset = t * nh * hd + h * hd;
    for (var d = 0u; d < hd; d = d + 1u) {
        output[out_offset + d] = acc[d];
    }
}
"#;

/// RoPE (Rotary Position Embeddings) applied to Q or K.
/// Each invocation handles one (token, head, dim_pair).
const ROPE_WGSL: &str = r#"
struct Params {
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    offset: u32,
    rope_theta: f32,
    partial_rotary_factor: f32,
    interleaved: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read_write> data: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat = gid.x;
    let seq = params.seq_len;
    let nh = params.num_heads;
    let hd = params.head_dim;
    let total = seq * nh * hd;

    if (flat >= total) { return; }

    let t = flat / (nh * hd);
    let remainder = flat % (nh * hd);
    let d = remainder % hd;
    let head = remainder / hd;

    // Rotate the first `partial_rotary_factor` of each head. Half-split is
    // the safetensors/CPU layout `(d, d + half)`; interleaved is the GGUF
    // layout `(2d, 2d + 1)`.
    let rotary_dims = u32(f32(hd) * params.partial_rotary_factor);
    let pairs = rotary_dims / 2u;
    if (d >= pairs) { return; }

    let freq = 1.0 / pow(params.rope_theta, f32(2u * d) / f32(hd));
    let angle = f32(t + params.offset) * freq;
    let cos_a = cos(angle);
    let sin_a = sin(angle);

    let base = (t * nh + head) * hd;
    var idx_d = base + d;
    var idx_d1 = base + d + pairs;
    if (params.interleaved != 0u) {
        idx_d = base + 2u * d;
        idx_d1 = base + 2u * d + 1u;
    }
    let x0 = data[idx_d];
    let x1 = data[idx_d1];
    data[idx_d] = x0 * cos_a - x1 * sin_a;
    data[idx_d1] = x0 * sin_a + x1 * cos_a;
}
"#;

// ========================================================================
// Rust: Pipeline wrappers
// ========================================================================

/// GPU compute pipeline for the full transformer forward pass.
/// All shaders are compiled once at init, dispatched per-layer.
pub struct GpuTransformerPipeline {
    rmsnorm: ComputePipeline,
    rmsnorm_layout: BindGroupLayout,
    silu_mul: ComputePipeline,
    silu_mul_layout: BindGroupLayout,
    residual: ComputePipeline,
    residual_layout: BindGroupLayout,
    embed: ComputePipeline,
    embed_layout: BindGroupLayout,
    attention: ComputePipeline,
    attention_layout: BindGroupLayout,
    rope: ComputePipeline,
    rope_layout: BindGroupLayout,
}

impl GpuTransformerPipeline {
    pub fn new(device: &Device) -> Result<Self> {
        let (rmsnorm, rmsnorm_layout) = Self::create_rmsnorm_pipeline(device)?;
        let (silu_mul, silu_mul_layout) = Self::create_silu_mul_pipeline(device)?;
        let (residual, residual_layout) = Self::create_residual_pipeline(device)?;
        let (embed, embed_layout) = Self::create_embed_pipeline(device)?;
        let (attention, attention_layout) = Self::create_attention_pipeline(device)?;
        let (rope, rope_layout) = Self::create_rope_pipeline(device)?;

        Ok(Self {
            rmsnorm,
            rmsnorm_layout,
            silu_mul,
            silu_mul_layout,
            residual,
            residual_layout,
            embed,
            embed_layout,
            attention,
            attention_layout,
            rope,
            rope_layout,
        })
    }

    fn create_rmsnorm_pipeline(device: &Device) -> Result<(ComputePipeline, BindGroupLayout)> {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rmsnorm_weighted_layout"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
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

        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("rmsnorm_weighted"),
            source: ShaderSource::Wgsl(RMSNORM_WEIGHTED_WGSL.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("rmsnorm_weighted_pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rmsnorm_weighted"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Ok((pipeline, layout))
    }

    fn create_silu_mul_pipeline(device: &Device) -> Result<(ComputePipeline, BindGroupLayout)> {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("silu_mul_layout"),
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

        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("silu_mul"),
            source: ShaderSource::Wgsl(SILU_MULTIPLY_WGSL.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("silu_mul_pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("silu_mul"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Ok((pipeline, layout))
    }

    fn create_residual_pipeline(device: &Device) -> Result<(ComputePipeline, BindGroupLayout)> {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("residual_layout"),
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

        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("residual_add"),
            source: ShaderSource::Wgsl(RESIDUAL_ADD_WGSL.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("residual_pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("residual_add"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Ok((pipeline, layout))
    }

    fn create_embed_pipeline(device: &Device) -> Result<(ComputePipeline, BindGroupLayout)> {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("embed_layout"),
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

        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("embedding_gather"),
            source: ShaderSource::Wgsl(EMBEDDING_GATHER_WGSL.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("embed_pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("embedding_gather"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Ok((pipeline, layout))
    }

    fn create_attention_pipeline(device: &Device) -> Result<(ComputePipeline, BindGroupLayout)> {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("attention_layout"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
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

        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("causal_attention_gqa"),
            source: ShaderSource::Wgsl(CAUSAL_ATTENTION_GQA_WGSL.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("attention_pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("causal_attention_gqa"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Ok((pipeline, layout))
    }

    fn create_rope_pipeline(device: &Device) -> Result<(ComputePipeline, BindGroupLayout)> {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rope_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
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

        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("rope"),
            source: ShaderSource::Wgsl(ROPE_WGSL.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("rope_pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rope"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Ok((pipeline, layout))
    }

    // ========================================================================
    // Dispatch helpers — each appends to the encoder, NO sync
    // ========================================================================

    /// RMSNorm with learned weight: output = input * inv_rms(hidden) * weight
    pub fn dispatch_rmsnorm(
        &self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        input: &GpuBuffer,
        output: &GpuBuffer,
        weight: &GpuBuffer,
        rows: u32,
        hidden_dim: u32,
    ) -> Result<()> {
        let params_data: [u32; 2] = [hidden_dim, rows];
        let params_buf = device.create_buffer(&BufferDescriptor {
            label: Some("rmsnorm_params"),
            size: 8,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&params_buf, 0, bytemuck::cast_slice(&params_data));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rmsnorm_bg"),
            layout: &self.rmsnorm_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: weight.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("rmsnorm"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.rmsnorm);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(rows, 1, 1);
        Ok(())
    }

    /// SiLU(gated) * up → output
    pub fn dispatch_silu_multiply(
        &self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        gated: &GpuBuffer,
        up: &GpuBuffer,
        output: &GpuBuffer,
        n: u32,
    ) -> Result<()> {
        let params_data: [u32; 1] = [n];
        let params_buf = device.create_buffer(&BufferDescriptor {
            label: Some("silu_mul_params"),
            size: 4,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&params_buf, 0, bytemuck::cast_slice(&params_data));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("silu_mul_bg"),
            layout: &self.silu_mul_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gated.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: up.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("silu_mul"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.silu_mul);
        pass.set_bind_group(0, &bg, &[]);
        let wg = (n + 255) / 256;
        pass.dispatch_workgroups(wg, 1, 1);
        Ok(())
    }

    /// residual: output = a + b
    pub fn dispatch_residual_add(
        &self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        a: &GpuBuffer,
        b: &GpuBuffer,
        output: &GpuBuffer,
        n: u32,
    ) -> Result<()> {
        let params_data: [u32; 1] = [n];
        let params_buf = device.create_buffer(&BufferDescriptor {
            label: Some("residual_params"),
            size: 4,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&params_buf, 0, bytemuck::cast_slice(&params_data));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("residual_bg"),
            layout: &self.residual_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("residual_add"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.residual);
        pass.set_bind_group(0, &bg, &[]);
        let wg = (n + 255) / 256;
        pass.dispatch_workgroups(wg, 1, 1);
        Ok(())
    }

    /// Embedding gather: token_ids → hidden states
    pub fn dispatch_embedding(
        &self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        token_ids: &GpuBuffer,
        embed_table: &GpuBuffer,
        output: &GpuBuffer,
        seq_len: u32,
        hidden_dim: u32,
        vocab_size: u32,
    ) -> Result<()> {
        let params_data: [u32; 3] = [seq_len, hidden_dim, vocab_size];
        let params_buf = device.create_buffer(&BufferDescriptor {
            label: Some("embed_params"),
            size: 12,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&params_buf, 0, bytemuck::cast_slice(&params_data));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("embed_bg"),
            layout: &self.embed_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: token_ids.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: embed_table.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("embed_gather"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.embed);
        pass.set_bind_group(0, &bg, &[]);
        let total = seq_len * hidden_dim;
        let wg = (total + 255) / 256;
        pass.dispatch_workgroups(wg, 1, 1);
        Ok(())
    }

    /// Causal self-attention with GQA
    pub fn dispatch_attention(
        &self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        output: &GpuBuffer,
        seq_len: u32,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        if head_dim > 256 {
            return Err(crate::error::FerrisResError::Device(format!(
                "attention head_dim {head_dim} exceeds the 256 accumulator slots"
            )));
        }

        let kv_group_size = num_heads / num_kv_heads;
        let params_data: [u32; 5] = [seq_len, num_heads, num_kv_heads, head_dim, kv_group_size];
        let params_buf = device.create_buffer(&BufferDescriptor {
            label: Some("attn_params"),
            size: 20,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&params_buf, 0, bytemuck::cast_slice(&params_data));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("attn_bg"),
            layout: &self.attention_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: q.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: k.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: v.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: output.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("causal_attention"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.attention);
        pass.set_bind_group(0, &bg, &[]);
        // One workgroup per (token, head) pair
        pass.dispatch_workgroups(seq_len, num_heads, 1);
        Ok(())
    }

    /// RoPE: in-place rotation of Q or K with the default theta and full heads.
    pub fn dispatch_rope(
        &self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        data: &GpuBuffer,
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        self.dispatch_rope_configured(
            device, queue, encoder, data, seq_len, num_heads, head_dim, 0, 10000.0, 1.0, false,
        )
    }

    /// RoPE: in-place rotation of Q or K.
    ///
    /// Matches the CPU `apply_rope`/`apply_rope_gqa` convention: for each head,
    /// dimension `d < rotary_dims/2` is rotated with `d + rotary_dims/2`, with
    /// `freq[d] = 1 / theta^(2d/head_dim)` and angle `(t + offset) * freq`.
    /// With `interleaved = true` it matches `apply_rope_configured(..., true)`
    /// (adjacent pairs `(2d, 2d + 1)`, used by GGUF checkpoints).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_rope_configured(
        &self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        data: &GpuBuffer,
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
        offset: u32,
        rope_theta: f32,
        partial_rotary_factor: f32,
        interleaved: bool,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct RopeParams {
            seq_len: u32,
            num_heads: u32,
            head_dim: u32,
            offset: u32,
            rope_theta: f32,
            partial_rotary_factor: f32,
            interleaved: u32,
            _pad: u32,
        }
        let params = RopeParams {
            seq_len,
            num_heads,
            head_dim,
            offset,
            rope_theta,
            partial_rotary_factor,
            interleaved: if interleaved { 1 } else { 0 },
            _pad: 0,
        };
        let params_buf = device.create_buffer(&BufferDescriptor {
            label: Some("rope_params"),
            size: std::mem::size_of::<RopeParams>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&params_buf, 0, bytemuck::cast_slice(&[params]));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rope_bg"),
            layout: &self.rope_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: data.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("rope"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.rope);
        pass.set_bind_group(0, &bg, &[]);
        let total = seq_len * num_heads * head_dim;
        let wg = (total + 255) / 256;
        pass.dispatch_workgroups(wg, 1, 1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gpu_rope_matches_cpu_apply_rope() {
        use crate::model::model_mapper::{apply_rope_configured, apply_rope_gqa_configured};

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
        });
        let adapter =
            match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })) {
                Ok(a) => a,
                Err(_) => {
                    eprintln!("No GPU adapter, skipping GPU RoPE parity test");
                    return;
                }
            };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("rope_parity"),
            required_features: wgpu::Features::empty(),
            required_limits: crate::compute::pipeline::device_limits(
                &adapter.limits(),
                wgpu::Features::empty(),
            ),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .unwrap();
        let pipeline = GpuTransformerPipeline::new(&device).unwrap();

        let seq = 4usize;
        let num_heads = 4usize;
        let num_kv_heads = 2usize;
        let head_dim = 8usize;
        let offset = 3usize;
        let q_input: Vec<f32> = (0..seq * num_heads * head_dim)
            .map(|i| (i as f32 * 0.17).sin() * 1.5)
            .collect();
        let k_input: Vec<f32> = (0..seq * num_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.23).cos() * 1.5)
            .collect();

        for &(theta, partial, interleaved) in &[
            (10_000.0f64, 1.0f32, false),
            (500_000.0, 0.25, false),
            (5_000_000.0, 0.5, true),
        ] {
            let q_buf = GpuBuffer::new_device_local(
                &device,
                &queue,
                bytemuck::cast_slice(&q_input),
                Some("rope_q"),
            )
            .unwrap();
            let k_buf = GpuBuffer::new_device_local(
                &device,
                &queue,
                bytemuck::cast_slice(&k_input),
                Some("rope_k"),
            )
            .unwrap();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rope_parity"),
            });
            pipeline
                .dispatch_rope_configured(
                    &device,
                    &queue,
                    &mut enc,
                    &q_buf,
                    seq as u32,
                    num_heads as u32,
                    head_dim as u32,
                    offset as u32,
                    theta as f32,
                    partial,
                    interleaved,
                )
                .unwrap();
            pipeline
                .dispatch_rope_configured(
                    &device,
                    &queue,
                    &mut enc,
                    &k_buf,
                    seq as u32,
                    num_kv_heads as u32,
                    head_dim as u32,
                    offset as u32,
                    theta as f32,
                    partial,
                    interleaved,
                )
                .unwrap();
            queue.submit(std::iter::once(enc.finish()));

            let mut q_gpu = vec![0.0f32; q_input.len()];
            let mut k_gpu = vec![0.0f32; k_input.len()];
            q_buf
                .read(&device, &queue, bytemuck::cast_slice_mut(&mut q_gpu))
                .unwrap();
            k_buf
                .read(&device, &queue, bytemuck::cast_slice_mut(&mut k_gpu))
                .unwrap();

            let mut q_cpu = q_input.clone();
            let mut k_cpu = k_input.clone();
            apply_rope_configured(
                &mut q_cpu,
                seq,
                num_heads,
                head_dim,
                offset,
                theta,
                partial,
                interleaved,
            );
            apply_rope_gqa_configured(
                &mut k_cpu,
                seq,
                num_kv_heads,
                head_dim,
                offset,
                theta,
                partial,
                interleaved,
            );

            for (label, gpu, cpu) in [("q", &q_gpu, &q_cpu), ("k", &k_gpu, &k_cpu)] {
                for (i, (a, b)) in gpu.iter().zip(cpu.iter()).enumerate() {
                    assert!(
                        (a - b).abs() < 2e-4,
                        "{label}[{i}] GPU RoPE {a} != CPU {b} for theta={theta} partial={partial} interleaved={interleaved}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_gpu_transformer_pipeline_creation() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
        });

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }));

        match adapter {
            Ok(adapter) => {
                let (device, _queue) =
                    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                        label: Some("test"),
                        required_features: wgpu::Features::empty(),
                        required_limits: crate::compute::pipeline::device_limits(
                            &adapter.limits(),
                            wgpu::Features::empty(),
                        ),
                        memory_hints: wgpu::MemoryHints::default(),
                        trace: wgpu::Trace::Off,
                        experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    }))
                    .unwrap();

                // If this compiles, all 6 WGSL shaders are valid
                let pipeline = GpuTransformerPipeline::new(&device);
                assert!(
                    pipeline.is_ok(),
                    "Pipeline creation failed: {:?}",
                    pipeline.err()
                );
            }
            Err(_) => {
                eprintln!("No GPU adapter, skipping shader compilation test");
            }
        }
    }
}

#[cfg(test)]
mod attention_bounds_tests {
    use super::*;

    /// The model runs with `max_seq = 1024`; the shader kept scores in a
    /// 256-element array, so every position past 255 was out of bounds.
    #[test]
    fn attention_does_not_keep_scores_in_a_fixed_256_slot_array() {
        assert!(
            !CAUSAL_ATTENTION_GQA_WGSL.contains("array<f32, 256>;  // max seq_len"),
            "the fixed score buffer is back; it cannot hold max_seq=1024"
        );
    }
}
