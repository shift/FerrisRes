use crate::autodiff::gpu_ops::TrainOps;
use crate::autodiff::graph::{ComputationGraph, NodeId, NodeKind};
use crate::compute::buffer::GpuBuffer;
use crate::compute::kernels::elementwise::ElementWiseOp;
use crate::compute::kernels::sgemm4::Sgemm4Op;
use crate::error::{FerrisResError, Result};
use std::sync::Arc;
use wgpu::{Device, Queue};

/// The WebGPU spec caps each dispatch dimension at 65,535 workgroups. The loss
/// gradient is `batch x vocab` elements; at 32k vocab that exceeds the fast
/// dimension alone, which made the "2D grid so a 32k vocabulary trains" fix
/// incomplete for the one tensor the head produces. These shaders read
/// `num_workgroups` and flatten the 2D grid themselves, so no params change is
/// needed and the host and shader cannot disagree about `grid_x`.
const MAX_WORKGROUPS: u32 = 65_535;

fn grid(groups: u32) -> (u32, u32) {
    if groups == 0 {
        return (0, 0);
    }
    let gx = groups.min(MAX_WORKGROUPS);
    let gy = (groups + MAX_WORKGROUPS - 1) / MAX_WORKGROUPS;
    (gx, gy)
}

const MATMUL_GRAD_A_WGSL: &str = r#"
struct Params {
    M: u32,
    K: u32,
    N: u32,
}

@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> b_transposed: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_a: array<f32>;

var<immediate> params: Params;

@compute @workgroup_size(8, 8)
fn matmul_grad_a(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let col = gid.y;
    if (row >= params.M || col >= params.K) {
        return;
    }
    var acc: f32 = 0.0;
    for (var i: u32 = 0u; i < params.N; i = i + 1u) {
        acc = acc + grad_output[row * params.N + i] * b_transposed[col * params.N + i];
    }
    // Accumulate: an activation can feed several consumers (h_attn feeds Q,
    // K and V; x feeds the attention residual and the MLP residual).
    grad_a[row * params.K + col] = grad_a[row * params.K + col] + acc;
}
"#;

const MATMUL_GRAD_B_WGSL: &str = r#"
struct Params {
    M: u32,
    K: u32,
    N: u32,
}

@group(0) @binding(0) var<storage, read> a_transposed: array<f32>;
@group(0) @binding(1) var<storage, read> grad_output: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_b: array<f32>;

var<immediate> params: Params;

@compute @workgroup_size(8, 8)
fn matmul_grad_b(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let col = gid.y;
    if (row >= params.K || col >= params.N) {
        return;
    }
    var acc: f32 = 0.0;
    for (var i: u32 = 0u; i < params.M; i = i + 1u) {
        // `a_transposed` is the raw row-major A [M, K]. The original shader
        // indexed it as [K, M], so every parameter gradient from a matmul was
        // wrong until the parity test caught it.
        acc = acc + a_transposed[i * params.K + row] * grad_output[i * params.N + col];
    }
    grad_b[row * params.N + col] = grad_b[row * params.N + col] + acc;
}
"#;

const SOFTMAX_GRAD_WGSL: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
}

@group(0) @binding(0) var<storage, read> softmax_output: array<f32>;
@group(0) @binding(1) var<storage, read> grad_output: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_input: array<f32>;

var<immediate> params: Params;

@compute @workgroup_size(256)
fn softmax_grad(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = (wid.y * nwg.x + wid.x) * 256u + lid.x;
    let row = idx / params.cols;
    let col = idx % params.cols;
    if (row >= params.rows) {
        return;
    }
    let row_offset = row * params.cols;
    let s_i = softmax_output[row_offset + col];
    var dot: f32 = 0.0;
    for (var j: u32 = 0u; j < params.cols; j = j + 1u) {
        dot = dot + grad_output[row_offset + j] * softmax_output[row_offset + j];
    }
    grad_input[row_offset + col] = s_i * (grad_output[row_offset + col] - dot);
}
"#;

const RELU_GRAD_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> input_val: array<f32>;
@group(0) @binding(1) var<storage, read> grad_output: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_input: array<f32>;

@compute @workgroup_size(256)
fn relu_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let mask = select(0.0, 1.0, input_val[idx] > 0.0);
    grad_input[idx] = grad_output[idx] * mask;
}
"#;

const RMSNORM_GRAD_WGSL: &str = r#"
struct Params {
    hidden_dim: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> input_val: array<f32>;
@group(0) @binding(1) var<storage, read> output_val: array<f32>;
@group(0) @binding(2) var<storage, read> grad_output: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad_input: array<f32>;

var<immediate> params: Params;

@compute @workgroup_size(256)
fn rmsnorm_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.hidden_dim) {
        return;
    }
    let x_i = input_val[idx];
    let y_i = output_val[idx];
    let g_i = grad_output[idx];

    var ss: f32 = 0.0;
    for (var j: u32 = 0u; j < params.hidden_dim; j = j + 1u) {
        ss = ss + input_val[j] * input_val[j];
    }
    let rms = sqrt(ss / f32(params.hidden_dim) + params.eps);
    let inv_rms = 1.0 / rms;

    var dot_gy: f32 = 0.0;
    for (var j: u32 = 0u; j < params.hidden_dim; j = j + 1u) {
        dot_gy = dot_gy + grad_output[j] * output_val[j];
    }

    grad_input[idx] = inv_rms / f32(params.hidden_dim) * (g_i - y_i * dot_gy);
}
"#;

const LOSS_STATS_WGSL: &str = r#"
struct P { vocab: u32, _a: u32, _b: u32, _c: u32 }

@group(0) @binding(0) var<storage, read>       logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> stats: array<f32>;
var<immediate> params: P;

var<workgroup> red: array<f32, 256>;
var<workgroup> max_shared: f32;

// One workgroup per row. The old loss gradient recomputed this max and sum for
// every one of the batch * vocab elements, i.e. O(batch * vocab^2); at batch
// 1024 and vocab 32768 that was 2.2e12 operations and 5.3 s of the T4 step.
@compute @workgroup_size(256)
fn loss_stats(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    let base = row * params.vocab;

    var mx = -1.0e30;
    for (var i = lid.x; i < params.vocab; i = i + 256u) {
        mx = max(mx, logits[base + i]);
    }
    red[lid.x] = mx;
    workgroupBarrier();
    var stride = 128u;
    while (stride > 0u) {
        if (lid.x < stride) { red[lid.x] = max(red[lid.x], red[lid.x + stride]); }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (lid.x == 0u) { max_shared = red[0]; }
    workgroupBarrier();

    var sum = 0.0;
    for (var i = lid.x; i < params.vocab; i = i + 256u) {
        sum = sum + exp(logits[base + i] - max_shared);
    }
    red[lid.x] = sum;
    workgroupBarrier();
    stride = 128u;
    while (stride > 0u) {
        if (lid.x < stride) { red[lid.x] = red[lid.x] + red[lid.x + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (lid.x == 0u) {
        stats[row * 2u] = max_shared;
        stats[row * 2u + 1u] = 1.0 / red[0];
    }
}
"#;

const LOSS_GRAD_WGSL: &str = r#"
struct Params {
    batch_size: u32,
    vocab_size: u32,
    scale: f32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> targets: array<u32>;
@group(0) @binding(2) var<storage, read_write> grad_input: array<f32>;
@group(0) @binding(3) var<storage, read> stats: array<f32>;

var<immediate> params: Params;

@compute @workgroup_size(256)
fn loss_grad(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = (wid.y * nwg.x + wid.x) * 256u + lid.x;
    let row = idx / params.vocab_size;
    let col = idx % params.vocab_size;
    if (row >= params.batch_size) {
        return;
    }
    let row_offset = row * params.vocab_size;
    let mx = stats[row * 2u];
    let inv_sum = stats[row * 2u + 1u];
    let prob = exp(logits[row_offset + col] - mx) * inv_sum;
    let target_idx = targets[row];
    let is_target = select(0.0, 1.0, col == target_idx);
    grad_input[row_offset + col] =
        (prob - is_target) / f32(params.batch_size) * params.scale;
}
"#;

/// Wall-clock split of one profiling backward pass. Times include the
/// per-op submit/poll overhead, so they compare products against each other
/// rather than predicting a normal step exactly.
#[derive(Debug, Clone, Default)]
pub struct BackwardSplit {
    pub da_ms: f64,
    pub dw_ms: f64,
    pub other_ms: f64,
    pub da_calls: usize,
    pub dw_calls: usize,
    pub other_calls: usize,
    /// `(label, ms, calls)` for each non-MatMul node category.
    pub by_kind: Vec<(&'static str, f64, usize)>,
}

impl BackwardSplit {
    fn add_kind(&mut self, label: &'static str, ms: f64) {
        if let Some(entry) = self.by_kind.iter_mut().find(|e| e.0 == label) {
            entry.1 += ms;
            entry.2 += 1;
        } else {
            self.by_kind.push((label, ms, 1));
        }
    }
}

pub struct BackwardPass {
    device: Arc<Device>,
    #[allow(dead_code)]
    queue: Arc<Queue>,
    elementwise: ElementWiseOp,
    matmul_grad_a_pipeline: wgpu::ComputePipeline,
    matmul_grad_a_layout: wgpu::BindGroupLayout,
    matmul_grad_b_pipeline: wgpu::ComputePipeline,
    matmul_grad_b_layout: wgpu::BindGroupLayout,
    /// 4x4-register-blocked products for the MatMul node. Forward stays on the
    /// 2x2 `MatMulOp`; backward is where the blocked kernel is measured.
    sgemm: Sgemm4Op,
    /// Packed ternary product for dA when the weight parameter has a packed
    /// view. dW never needs the weights, so it stays on `sgemm`.
    ternary: crate::compute::kernels::ternary_matmul::TernaryMatMulOp,
    softmax_grad_pipeline: wgpu::ComputePipeline,
    softmax_grad_layout: wgpu::BindGroupLayout,
    relu_grad_pipeline: wgpu::ComputePipeline,
    relu_grad_layout: wgpu::BindGroupLayout,
    rmsnorm_grad_pipeline: wgpu::ComputePipeline,
    rmsnorm_grad_layout: wgpu::BindGroupLayout,
    loss_grad_pipeline: wgpu::ComputePipeline,
    loss_grad_layout: wgpu::BindGroupLayout,
    loss_stats_pipeline: wgpu::ComputePipeline,
    loss_stats_layout: wgpu::BindGroupLayout,
    /// Reused `[head_chunk, seq, seq]` scratch for the attention backward.
    /// Allocated once and grown, not per layer: at seq 4096 a full
    /// `[heads, seq, seq]` block is 1 GiB, and 16 layer applications would
    /// otherwise keep 16 pairs alive until the encoder is submitted.
    attention_scratch: std::sync::Mutex<Option<(GpuBuffer, GpuBuffer, usize)>>,
    /// Expanded-layout dK/dV scratch for direct-GQA attention backward. The
    /// kernels write `[seq, heads, head_dim]`; `gqa_expand_backward` then
    /// reduces it into the `[seq, kv_heads, head_dim]` K/V gradient buffers.
    attention_gqa_grad_scratch: std::sync::Mutex<Option<(GpuBuffer, GpuBuffer, usize)>>,
    /// Transformer ops (RoPE, attention, SwiGLU, GQA, norms) added for the GPU
    /// training loop. Constructing them here keeps one set of pipelines per
    /// model, and the graph arms below just dispatch.
    ops: TrainOps,
}

impl BackwardPass {
    pub fn new(device: Arc<Device>, queue: Arc<Queue>) -> Self {
        tracing::info!(
            event = "creating_backwardpass_gradient_pipelines",
            "Creating BackwardPass gradient pipelines"
        );

        crate::compute::profile::init(&device);
        let elementwise = ElementWiseOp::new(&device, &queue);
        let sgemm = Sgemm4Op::new(&device, &queue).expect("SGEMM4 pipelines");
        let ternary =
            crate::compute::kernels::ternary_matmul::TernaryMatMulOp::new(&device, &queue)
                .expect("packed ternary pipelines");

        let matmul_grad_a_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("MatMul Grad A Shader"),
            source: wgpu::ShaderSource::Wgsl(MATMUL_GRAD_A_WGSL.into()),
        });

        let matmul_grad_b_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("MatMul Grad B Shader"),
            source: wgpu::ShaderSource::Wgsl(MATMUL_GRAD_B_WGSL.into()),
        });

        let softmax_grad_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Softmax Grad Shader"),
            source: wgpu::ShaderSource::Wgsl(SOFTMAX_GRAD_WGSL.into()),
        });

        let relu_grad_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ReLU Grad Shader"),
            source: wgpu::ShaderSource::Wgsl(RELU_GRAD_WGSL.into()),
        });

        let rmsnorm_grad_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("RmsNorm Grad Shader"),
            source: wgpu::ShaderSource::Wgsl(RMSNORM_GRAD_WGSL.into()),
        });

        let loss_grad_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Loss Grad Shader"),
            source: wgpu::ShaderSource::Wgsl(LOSS_GRAD_WGSL.into()),
        });

        let loss_stats_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Loss Stats Shader"),
            source: wgpu::ShaderSource::Wgsl(LOSS_STATS_WGSL.into()),
        });

        let read_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let read_entry_b = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let rw_entry = wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let rmsnorm_read_c = wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let matmul_grad_a_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("MatMul Grad A Layout"),
                entries: &[read_entry.clone(), read_entry_b.clone(), rw_entry.clone()],
            });

        let matmul_grad_a_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("MatMul Grad A Pipeline Layout"),
                bind_group_layouts: &[Some(&matmul_grad_a_layout)],
                immediate_size: 12,
            });

        let matmul_grad_a_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("MatMul Grad A Pipeline"),
                layout: Some(&matmul_grad_a_pipeline_layout),
                module: &matmul_grad_a_shader,
                entry_point: Some("matmul_grad_a"),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            });

        let matmul_grad_b_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("MatMul Grad B Layout"),
                entries: &[read_entry.clone(), read_entry_b.clone(), rw_entry.clone()],
            });

        let matmul_grad_b_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("MatMul Grad B Pipeline Layout"),
                bind_group_layouts: &[Some(&matmul_grad_b_layout)],
                immediate_size: 12,
            });

        let matmul_grad_b_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("MatMul Grad B Pipeline"),
                layout: Some(&matmul_grad_b_pipeline_layout),
                module: &matmul_grad_b_shader,
                entry_point: Some("matmul_grad_b"),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            });

        let softmax_grad_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Softmax Grad Layout"),
                entries: &[read_entry.clone(), read_entry_b.clone(), rw_entry.clone()],
            });

        let softmax_grad_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Softmax Grad Pipeline Layout"),
                bind_group_layouts: &[Some(&softmax_grad_layout)],
                immediate_size: 8,
            });

        let softmax_grad_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Softmax Grad Pipeline"),
                layout: Some(&softmax_grad_pipeline_layout),
                module: &softmax_grad_shader,
                entry_point: Some("softmax_grad"),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            });

        let relu_grad_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ReLU Grad Layout"),
            entries: &[read_entry.clone(), read_entry_b.clone(), rw_entry.clone()],
        });

        let relu_grad_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("ReLU Grad Pipeline Layout"),
                bind_group_layouts: &[Some(&relu_grad_layout)],
                immediate_size: 0,
            });

        let relu_grad_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ReLU Grad Pipeline"),
            layout: Some(&relu_grad_pipeline_layout),
            module: &relu_grad_shader,
            entry_point: Some("relu_grad"),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        let rmsnorm_grad_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("RmsNorm Grad Layout"),
                entries: &[
                    read_entry.clone(),
                    read_entry_b.clone(),
                    // `grad_output` is read-only in RMSNORM_GRAD_WGSL; only the
                    // fourth binding (grad_input) is written. Using the shared
                    // read-write entry here fails pipeline validation, which is
                    // why this pipeline had never been created by a test.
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
                    rmsnorm_read_c,
                ],
            });

        let rmsnorm_grad_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("RmsNorm Grad Pipeline Layout"),
                bind_group_layouts: &[Some(&rmsnorm_grad_layout)],
                immediate_size: 16,
            });

        let rmsnorm_grad_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("RmsNorm Grad Pipeline"),
                layout: Some(&rmsnorm_grad_pipeline_layout),
                module: &rmsnorm_grad_shader,
                entry_point: Some("rmsnorm_grad"),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            });

        let read_entry_3 = wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let loss_grad_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Loss Grad Layout"),
            entries: &[
                read_entry.clone(),
                read_entry_b.clone(),
                rw_entry.clone(),
                read_entry_3,
            ],
        });

        let rw_entry_1 = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let loss_stats_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Loss Stats Layout"),
            entries: &[read_entry.clone(), rw_entry_1],
        });
        let loss_stats_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Loss Stats Pipeline Layout"),
                bind_group_layouts: &[Some(&loss_stats_layout)],
                immediate_size: 16,
            });
        let loss_stats_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Loss Stats Pipeline"),
                layout: Some(&loss_stats_pipeline_layout),
                module: &loss_stats_shader,
                entry_point: Some("loss_stats"),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            });

        let loss_grad_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Loss Grad Pipeline Layout"),
                bind_group_layouts: &[Some(&loss_grad_layout)],
                immediate_size: 16,
            });

        let loss_grad_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Loss Grad Pipeline"),
            layout: Some(&loss_grad_pipeline_layout),
            module: &loss_grad_shader,
            entry_point: Some("loss_grad"),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        tracing::info!(
            event = "backwardpass_all_gradient_pipelines_created",
            "BackwardPass: all gradient pipelines created"
        );

        let ops = TrainOps::new(Arc::clone(&device), Arc::clone(&queue));

        Self {
            device,
            queue,
            elementwise,
            matmul_grad_a_pipeline,
            matmul_grad_a_layout,
            matmul_grad_b_pipeline,
            matmul_grad_b_layout,
            sgemm,
            ternary,
            softmax_grad_pipeline,
            softmax_grad_layout,
            relu_grad_pipeline,
            relu_grad_layout,
            rmsnorm_grad_pipeline,
            rmsnorm_grad_layout,
            loss_grad_pipeline,
            loss_grad_layout,
            loss_stats_pipeline,
            loss_stats_layout,
            attention_scratch: std::sync::Mutex::new(None),
            attention_gqa_grad_scratch: std::sync::Mutex::new(None),
            ops,
        }
    }

    /// Run the backward pass.
    ///
    /// `zero_grads` clears every parameter gradient before propagating, which is
    /// right for the first window of a step. Later windows pass `false` so their
    /// gradients add to the ones already accumulated, the same way the CPU
    /// trainer sums a batch. Clearing on every window silently reduces a batch
    /// to its last window.
    pub fn run(
        &self,
        graph: &mut ComputationGraph,
        encoder: &mut wgpu::CommandEncoder,
        loss_id: NodeId,
        zero_grads: bool,
    ) -> Result<()> {
        tracing::info!(
            event = "backwardpass_run_starting_from_loss_node",
            "BackwardPass::run starting from loss node {:?}",
            loss_id
        );

        if zero_grads {
            graph.zero_all_grads(encoder)?;
        }

        let loss_node = graph.get_node(loss_id).ok_or_else(|| {
            FerrisResError::Device(format!("loss node {:?} not found in graph", loss_id))
        })?;

        self.elementwise.dispatch_scale(
            encoder,
            &loss_node.grad,
            &loss_node.grad,
            1.0,
            loss_node.buf.size() as u32 / std::mem::size_of::<f32>() as u32,
        )?;

        // Walk the full tape in reverse topological order.
        // The tape is recorded in forward (topological) order, so reversing it
        // gives the correct gradient accumulation order for backprop.
        let tape_snapshot: Vec<(NodeId, NodeKind, Vec<NodeId>)> = graph
            .tape()
            .iter()
            .map(|e| (e.output_id(), e.op().clone(), e.inputs().to_vec()))
            .collect();

        for (output_id, op, inputs) in tape_snapshot.iter().rev() {
            self.backward_entry(graph, encoder, *output_id, op, inputs)?;
        }

        tracing::info!(
            event = "backwardpass_run_complete",
            "BackwardPass::run complete"
        );
        Ok(())
    }

    /// Profile one backward pass by submitting each product separately and
    /// waiting for it, so `dA` and `dW` are attributed rather than summed.
    ///
    /// This is deliberately slow (one submit/poll per op) and is only used on
    /// the first step when `FERRISRES_PROFILE_BWD_SPLIT` is set. It computes the
    /// same gradients as [`Self::run`].
    pub fn profile_split(
        &self,
        graph: &mut ComputationGraph,
        loss_id: NodeId,
    ) -> Result<BackwardSplit> {
        let mut stats = BackwardSplit::default();
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bwd_split_zero"),
            });
        graph.zero_all_grads(&mut enc)?;
        let loss_node = graph
            .get_node(loss_id)
            .ok_or_else(|| FerrisResError::Device(format!("node {:?} not found", loss_id)))?;
        self.elementwise.dispatch_scale(
            &mut enc,
            &loss_node.grad,
            &loss_node.grad,
            1.0,
            loss_node.buf.size() as u32 / std::mem::size_of::<f32>() as u32,
        )?;
        self.queue.submit(std::iter::once(enc.finish()));
        self.device.poll(wgpu::PollType::wait_indefinitely()).ok();

        let tape_snapshot: Vec<(NodeId, NodeKind, Vec<NodeId>)> = graph
            .tape()
            .iter()
            .map(|e| (e.output_id(), e.op().clone(), e.inputs().to_vec()))
            .collect();
        for (output_id, op, inputs) in tape_snapshot.iter().rev() {
            match op {
                NodeKind::MatMul { m, k, n } => {
                    let mut enc =
                        self.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("bwd_split_da"),
                            });
                    let t = std::time::Instant::now();
                    self.matmul_grad_a(
                        graph, &mut enc, *output_id, inputs[0], inputs[1], *m, *n, *k,
                    )?;
                    self.queue.submit(std::iter::once(enc.finish()));
                    self.device.poll(wgpu::PollType::wait_indefinitely()).ok();
                    stats.da_ms += t.elapsed().as_secs_f64() * 1e3;
                    stats.da_calls += 1;

                    let mut enc =
                        self.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("bwd_split_dw"),
                            });
                    let t = std::time::Instant::now();
                    self.matmul_grad_b(
                        graph, &mut enc, inputs[0], inputs[1], *output_id, *m, *k, *n,
                    )?;
                    self.queue.submit(std::iter::once(enc.finish()));
                    self.device.poll(wgpu::PollType::wait_indefinitely()).ok();
                    stats.dw_ms += t.elapsed().as_secs_f64() * 1e3;
                    stats.dw_calls += 1;
                }
                _ => {
                    let label = match op {
                        NodeKind::Attention { .. } => "attention",
                        NodeKind::RmsNormNoScale { .. } => "rmsnorm",
                        NodeKind::MulBroadcast { .. } => "mul_broadcast",
                        NodeKind::Add { .. } => "add",
                        NodeKind::Rope { .. } | NodeKind::RopeReindexed { .. } => "rope",
                        NodeKind::GqaExpand { .. } => "gqa",
                        NodeKind::SiluMul { .. } => "silu",
                        NodeKind::LayerScale { .. } => "layer_scale",
                        NodeKind::EmbeddingGather { .. } => "embedding",
                        NodeKind::Loss { .. } => "loss",
                        NodeKind::Scale { .. } => "scale",
                        _ => "other",
                    };
                    let mut enc =
                        self.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("bwd_split_other"),
                            });
                    let t = std::time::Instant::now();
                    self.backward_entry(graph, &mut enc, *output_id, op, inputs)?;
                    self.queue.submit(std::iter::once(enc.finish()));
                    self.device.poll(wgpu::PollType::wait_indefinitely()).ok();
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    stats.other_ms += ms;
                    stats.other_calls += 1;
                    stats.add_kind(label, ms);
                }
            }
        }
        Ok(stats)
    }

    /// Backpropagate from an explicit seed gradient on `output_id` instead of
    /// from a scalar loss. Used by visit-level checkpointing: a rebuilt visit
    /// is seeded with `dL/dx_out` from the next visit.
    ///
    /// Unlike [`Self::run`], this does **not** zero any gradient: the parameter
    /// gradients already hold the contributions from later visits and must be
    /// accumulated into, and the newly rebuilt nodes' buffers start at zero.
    pub fn run_seeded(
        &self,
        graph: &mut ComputationGraph,
        encoder: &mut wgpu::CommandEncoder,
        output_id: NodeId,
        seed: &GpuBuffer,
    ) -> Result<()> {
        let output = graph
            .get_node(output_id)
            .ok_or_else(|| FerrisResError::Device(format!("node {:?} not found", output_id)))?;
        let grad = output.grad().buffer().clone();
        let grad_size = output.grad().size();
        let seed_buf = seed.buffer().clone();
        let seed_size = seed.size();
        let copy = grad_size.min(seed_size);
        encoder.copy_buffer_to_buffer(&seed_buf, 0, &grad, 0, copy as u64);

        let tape_snapshot: Vec<(NodeId, NodeKind, Vec<NodeId>)> = graph
            .tape()
            .iter()
            .map(|e| (e.output_id(), e.op().clone(), e.inputs().to_vec()))
            .collect();
        for (id, op, inputs) in tape_snapshot.iter().rev() {
            self.backward_entry(graph, encoder, *id, op, inputs)?;
        }
        Ok(())
    }

    fn node_buf_info(graph: &ComputationGraph, id: NodeId) -> Result<(wgpu::Buffer, usize)> {
        let node = graph
            .get_node(id)
            .ok_or_else(|| FerrisResError::Device(format!("node {:?} not found", id)))?;
        Ok((node.buf.buffer().clone(), node.buf.size()))
    }

    fn node_grad_info(graph: &ComputationGraph, id: NodeId) -> Result<(wgpu::Buffer, usize)> {
        let node = graph
            .get_node(id)
            .ok_or_else(|| FerrisResError::Device(format!("node {:?} not found", id)))?;
        Ok((node.grad.buffer().clone(), node.grad.size()))
    }

    /// dA[m,k] = dC[m,n] . W[k,n]^T. Kept separate from dW so the profiling
    /// path can time the two products independently.
    fn matmul_grad_a(
        &self,
        graph: &ComputationGraph,
        encoder: &mut wgpu::CommandEncoder,
        output_id: NodeId,
        a_id: NodeId,
        b_id: NodeId,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        let (grad_buf, grad_size) = Self::node_grad_info(graph, output_id)?;
        let (a_grad, a_grad_size) = Self::node_grad_info(graph, a_id)?;
        let (b_buf, b_size) = Self::node_buf_info(graph, b_id)?;
        let grad_ref = GpuBuffer::from_existing(grad_buf, grad_size);
        let a_grad_ref = GpuBuffer::from_existing(a_grad, a_grad_size);
        if let Some(packed) = graph.packed_weight(b_id) {
            // Packed dA: reduction is the weight's column dimension, output is
            // its row dimension; the stored tensor is `[out, in]` here because
            // the f32 trainer stores every linear as `[in, out]` and dA needs
            // its transpose.
            return self.ternary.dispatch_grouped_nt(
                encoder,
                &packed.packed,
                &packed.scales,
                &grad_ref,
                &a_grad_ref,
                m,
                n,
                k,
                packed.rows,
                packed.cols,
                packed.group_size,
            );
        }
        let b_ref = GpuBuffer::from_existing(b_buf, b_size);
        self.sgemm
            .dispatch_nt(encoder, &grad_ref, &b_ref, &a_grad_ref, m, n, k)
    }

    /// dW[k,n] = A[m,k]^T . dC[m,n]: the reduction runs over rows of both
    /// operands, which the TN product handles.
    fn matmul_grad_b(
        &self,
        graph: &ComputationGraph,
        encoder: &mut wgpu::CommandEncoder,
        a_id: NodeId,
        b_id: NodeId,
        output_id: NodeId,
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<()> {
        let (grad_buf, grad_size) = Self::node_grad_info(graph, output_id)?;
        let (a_buf, a_size) = Self::node_buf_info(graph, a_id)?;
        let (b_grad, b_grad_size) = Self::node_grad_info(graph, b_id)?;
        let grad_ref = GpuBuffer::from_existing(grad_buf, grad_size);
        let a_ref = GpuBuffer::from_existing(a_buf, a_size);
        let b_grad_ref = GpuBuffer::from_existing(b_grad, b_grad_size);
        self.sgemm
            .dispatch_tn(encoder, &a_ref, &grad_ref, &b_grad_ref, m, k, n)
    }

    fn backward_entry(
        &self,
        graph: &mut ComputationGraph,
        encoder: &mut wgpu::CommandEncoder,
        output_id: NodeId,
        op: &NodeKind,
        inputs: &[NodeId],
    ) -> Result<()> {
        match op {
            NodeKind::MatMul { m, k, n } => {
                self.matmul_grad_a(graph, encoder, output_id, inputs[0], inputs[1], *m, *n, *k)?;
                self.matmul_grad_b(graph, encoder, inputs[0], inputs[1], output_id, *m, *k, *n)?;
            }

            NodeKind::Add { numel } => {
                let a_id = inputs[0];
                let b_id = inputs[1];

                let (grad_buf, grad_size) = Self::node_grad_info(graph, output_id)?;
                let (a_grad, a_grad_size) = Self::node_grad_info(graph, a_id)?;
                let (b_grad, b_grad_size) = Self::node_grad_info(graph, b_id)?;

                let grad_ref = GpuBuffer::from_existing(grad_buf, grad_size);
                let a_grad_ref = GpuBuffer::from_existing(a_grad, a_grad_size);
                let b_grad_ref = GpuBuffer::from_existing(b_grad, b_grad_size);

                self.elementwise.dispatch_add(
                    encoder,
                    &a_grad_ref,
                    &grad_ref,
                    &a_grad_ref,
                    *numel,
                )?;
                self.elementwise.dispatch_add(
                    encoder,
                    &b_grad_ref,
                    &grad_ref,
                    &b_grad_ref,
                    *numel,
                )?;

                tracing::debug!(
                    event = "backward_add_grad_numel",
                    "Backward: add grad numel={}",
                    numel
                );
            }

            NodeKind::Scale { scale, numel } => {
                let input_id = inputs[0];

                let (grad_buf, grad_size) = Self::node_grad_info(graph, output_id)?;
                let (input_grad, input_grad_size) = Self::node_grad_info(graph, input_id)?;

                let temp = GpuBuffer::new(&self.device, grad_size, Some("grad_scale_temp"))?;
                let grad_ref = GpuBuffer::from_existing(grad_buf, grad_size);
                let input_grad_ref = GpuBuffer::from_existing(input_grad, input_grad_size);

                self.elementwise
                    .dispatch_scale(encoder, &grad_ref, &temp, *scale, *numel)?;
                self.elementwise.dispatch_add(
                    encoder,
                    &input_grad_ref,
                    &temp,
                    &input_grad_ref,
                    *numel,
                )?;

                tracing::debug!(
                    event = "backward_scale_grad_scale_numel",
                    "Backward: scale grad scale={} numel={}",
                    scale,
                    numel
                );
            }

            NodeKind::ReLU { numel } => {
                let input_id = inputs[0];

                let (grad_buf, grad_size) = Self::node_grad_info(graph, output_id)?;
                let (input_buf, _) = Self::node_buf_info(graph, input_id)?;
                let (input_grad, input_grad_size) = Self::node_grad_info(graph, input_id)?;

                let wg = (*numel + 255) / 256;

                let grad_ref = GpuBuffer::from_existing(grad_buf, grad_size);
                let input_buf_ref = GpuBuffer::from_existing(input_buf, grad_size);
                let input_grad_ref = GpuBuffer::from_existing(input_grad, input_grad_size);

                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ReLU Grad Bind Group"),
                    layout: &self.relu_grad_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: input_buf_ref.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: grad_ref.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: input_grad_ref.buffer().as_entire_binding(),
                        },
                    ],
                });

                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ReLU Grad"),
                    timestamp_writes: crate::compute::profile::writes(
                        crate::compute::profile::begin("bwd_relu_grad", (0, 0, 0), false),
                    ),
                });
                pass.set_pipeline(&self.relu_grad_pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg, 1, 1);
                drop(pass);

                tracing::debug!(
                    event = "backward_relu_grad_numel",
                    "Backward: relu grad numel={}",
                    numel
                );
            }

            NodeKind::Softmax { rows, cols } => {
                let input_id = inputs[0];

                let (output_buf, output_size) = Self::node_buf_info(graph, output_id)?;
                let (grad_buf, grad_size) = Self::node_grad_info(graph, output_id)?;
                let (input_grad, input_grad_size) = Self::node_grad_info(graph, input_id)?;

                let total = rows * cols;
                let (gx, gy) = grid((total + 255) / 256);

                let output_ref = GpuBuffer::from_existing(output_buf, output_size);
                let grad_ref = GpuBuffer::from_existing(grad_buf, grad_size);
                let input_grad_ref = GpuBuffer::from_existing(input_grad, input_grad_size);

                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Softmax Grad Bind Group"),
                    layout: &self.softmax_grad_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: output_ref.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: grad_ref.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: input_grad_ref.buffer().as_entire_binding(),
                        },
                    ],
                });

                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Softmax Grad"),
                    timestamp_writes: crate::compute::profile::writes(
                        crate::compute::profile::begin("bwd_softmax_grad", (0, 0, 0), false),
                    ),
                });
                pass.set_pipeline(&self.softmax_grad_pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.set_immediates(0, &[rows.to_le_bytes(), cols.to_le_bytes()].concat());
                pass.dispatch_workgroups(gx, gy, 1);
                drop(pass);

                tracing::debug!(
                    event = "backward_softmax_grad_rows_cols",
                    "Backward: softmax grad rows={} cols={}",
                    rows,
                    cols
                );
            }

            NodeKind::RmsNorm { hidden_dim, eps: _ } => {
                let input_id = inputs[0];

                let (input_buf, input_size) = Self::node_buf_info(graph, input_id)?;
                let (output_buf, output_size) = Self::node_buf_info(graph, output_id)?;
                let (grad_buf, grad_size) = Self::node_grad_info(graph, output_id)?;
                let (input_grad, input_grad_size) = Self::node_grad_info(graph, input_id)?;

                let wg = (*hidden_dim + 255) / 256;

                let input_ref = GpuBuffer::from_existing(input_buf, input_size);
                let output_ref = GpuBuffer::from_existing(output_buf, output_size);
                let grad_ref = GpuBuffer::from_existing(grad_buf, grad_size);
                let input_grad_ref = GpuBuffer::from_existing(input_grad, input_grad_size);

                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("RmsNorm Grad Bind Group"),
                    layout: &self.rmsnorm_grad_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: input_ref.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: output_ref.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: grad_ref.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: input_grad_ref.buffer().as_entire_binding(),
                        },
                    ],
                });

                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("RmsNorm Grad"),
                    timestamp_writes: crate::compute::profile::writes(
                        crate::compute::profile::begin("bwd_rmsnorm_grad", (0, 0, 0), false),
                    ),
                });
                pass.set_pipeline(&self.rmsnorm_grad_pipeline);
                pass.set_bind_group(0, &bg, &[]);
                let eps_bytes = 1e-5_f32.to_le_bytes();
                pass.set_immediates(
                    0,
                    &[
                        hidden_dim.to_le_bytes(),
                        eps_bytes,
                        0u32.to_le_bytes(),
                        0u32.to_le_bytes(),
                    ]
                    .concat(),
                );
                pass.dispatch_workgroups(wg, 1, 1);
                drop(pass);

                tracing::debug!(
                    event = "backward_rmsnorm_grad_hidden_dim",
                    "Backward: rmsnorm grad hidden_dim={}",
                    hidden_dim
                );
            }

            NodeKind::Linear {
                in_features,
                out_features,
                has_bias,
            } => {
                let input_id = inputs[0];
                let weight_id = inputs[1];
                let bias_id = if *has_bias { Some(inputs[2]) } else { None };

                let (grad_buf, grad_size) = Self::node_grad_info(graph, output_id)?;
                let (input_buf, _) = Self::node_buf_info(graph, input_id)?;
                let (weight_buf, _) = Self::node_buf_info(graph, weight_id)?;
                let (input_grad, input_grad_size) = Self::node_grad_info(graph, input_id)?;
                let (weight_grad, weight_grad_size) = Self::node_grad_info(graph, weight_id)?;

                let batch_m =
                    grad_size as u32 / (*out_features * std::mem::size_of::<f32>() as u32);

                let grad_ref = GpuBuffer::from_existing(grad_buf, grad_size);
                let input_ref = GpuBuffer::from_existing(input_buf, input_size(graph, input_id)?);
                let weight_ref =
                    GpuBuffer::from_existing(weight_buf, input_size(graph, weight_id)?);
                let input_grad_ref = GpuBuffer::from_existing(input_grad, input_grad_size);
                let weight_grad_ref = GpuBuffer::from_existing(weight_grad, weight_grad_size);

                self.dispatch_matmul_grad_a(
                    encoder,
                    &grad_ref,
                    &weight_ref,
                    &input_grad_ref,
                    batch_m,
                    *out_features,
                    *in_features,
                )?;
                self.dispatch_matmul_grad_b(
                    encoder,
                    &input_ref,
                    &grad_ref,
                    &weight_grad_ref,
                    batch_m,
                    *in_features,
                    *out_features,
                )?;

                if let Some(bid) = bias_id {
                    let (bias_grad, bias_grad_size) = Self::node_grad_info(graph, bid)?;
                    let bias_grad_ref = GpuBuffer::from_existing(bias_grad, bias_grad_size);
                    self.dispatch_bias_grad_sum(
                        encoder,
                        &grad_ref,
                        &bias_grad_ref,
                        batch_m,
                        *out_features,
                    )?;
                }

                tracing::debug!(
                    event = "backward_linear_grad_in_out_has",
                    "Backward: linear grad in={} out={} has_bias={}",
                    in_features,
                    out_features,
                    has_bias
                );
            }

            NodeKind::Concat { rows, half } => {
                let (dout_buf, dout_size) = Self::node_grad_info(graph, output_id)?;
                let (da_buf, da_size) = Self::node_grad_info(graph, inputs[0])?;
                let (db_buf, db_size) = Self::node_grad_info(graph, inputs[1])?;
                let dout_ref = GpuBuffer::from_existing(dout_buf, dout_size);
                let da_ref = GpuBuffer::from_existing(da_buf, da_size);
                let db_ref = GpuBuffer::from_existing(db_buf, db_size);
                self.ops
                    .concat_backward(encoder, &dout_ref, &da_ref, &db_ref, *rows, *half)?;
            }

            NodeKind::Loss {
                batch_size,
                vocab_size,
                scale,
            } => {
                let logits_id = inputs[0];
                let targets_id = inputs[1];

                let (logits_buf, logits_size) = Self::node_buf_info(graph, logits_id)?;
                let (targets_buf, targets_size) = Self::node_buf_info(graph, targets_id)?;
                let (logits_grad, logits_grad_size) = Self::node_grad_info(graph, logits_id)?;

                let total = batch_size * vocab_size;
                let (gx, gy) = grid((total + 255) / 256);

                let logits_ref = GpuBuffer::from_existing(logits_buf, logits_size);
                let targets_ref = GpuBuffer::from_existing(targets_buf, targets_size);
                let logits_grad_ref = GpuBuffer::from_existing(logits_grad, logits_grad_size);
                // The forward pass already reduced this row's logits for the loss
                // it logs. Reuse those numbers when they are still attached to
                // this node: recomputing them costs a second full read of the
                // `[batch, vocab]` block, which is the largest single read in a
                // step. A graph recorded without them (the parity tests build
                // their own) falls back to computing them here.
                let stats = match graph.loss_stats(output_id).cloned() {
                    Some(cached)
                        if cached.size()
                            == (*batch_size as usize) * 2 * std::mem::size_of::<f32>() =>
                    {
                        cached
                    }
                    _ => {
                        let stats = GpuBuffer::new(
                            &self.device,
                            (*batch_size as usize) * 2 * std::mem::size_of::<f32>(),
                            Some("loss_softmax_stats"),
                        )?;

                        // Pass 1: one workgroup per row computes max and 1/sum(exp).
                        let stats_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("Loss Stats Bind Group"),
                            layout: &self.loss_stats_layout,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: logits_ref.buffer().as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: stats.buffer().as_entire_binding(),
                                },
                            ],
                        });
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("Loss Stats"),
                            timestamp_writes: crate::compute::profile::writes(
                                crate::compute::profile::begin("bwd_loss_stats", (0, 0, 0), false),
                            ),
                        });
                        pass.set_pipeline(&self.loss_stats_pipeline);
                        pass.set_bind_group(0, &stats_bg, &[]);
                        pass.set_immediates(
                            0,
                            &[
                                vocab_size.to_le_bytes(),
                                0u32.to_le_bytes(),
                                0u32.to_le_bytes(),
                                0u32.to_le_bytes(),
                            ]
                            .concat(),
                        );
                        pass.dispatch_workgroups(*batch_size, 1, 1);
                        drop(pass);
                        stats
                    }
                };

                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Loss Grad Bind Group"),
                    layout: &self.loss_grad_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: logits_ref.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: targets_ref.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: logits_grad_ref.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: stats.buffer().as_entire_binding(),
                        },
                    ],
                });

                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Loss Grad"),
                    timestamp_writes: crate::compute::profile::writes(
                        crate::compute::profile::begin("bwd_loss_grad", (0, 0, 0), false),
                    ),
                });
                pass.set_pipeline(&self.loss_grad_pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.set_immediates(
                    0,
                    &[
                        batch_size.to_le_bytes(),
                        vocab_size.to_le_bytes(),
                        scale.to_bits().to_le_bytes(),
                        0u32.to_le_bytes(),
                    ]
                    .concat(),
                );
                pass.dispatch_workgroups(gx, gy, 1);
                drop(pass);

                tracing::debug!(
                    event = "backward_loss_grad_batch_vocab",
                    "Backward: loss grad batch={} vocab={}",
                    batch_size,
                    vocab_size
                );
            }

            NodeKind::Embedding {
                vocab_size,
                hidden_dim,
            } => {
                let token_ids_id = inputs[0];

                let (grad_buf, grad_size) = Self::node_grad_info(graph, output_id)?;
                let (token_ids_buf, token_ids_size) = Self::node_buf_info(graph, token_ids_id)?;

                let grad_ref = GpuBuffer::from_existing(grad_buf, grad_size);
                let token_ids_ref = GpuBuffer::from_existing(token_ids_buf, token_ids_size);

                let seq_len = grad_size as u32 / (*hidden_dim * std::mem::size_of::<f32>() as u32);

                let emb_grad_wgsl = r#"
                    struct EP {
                        vocab: u32,
                        dim: u32,
                        seq: u32,
                        _pad: u32,
                    }
                    @group(0) @binding(0) var<storage, read> token_ids: array<u32>;
                    @group(0) @binding(1) var<storage, read> grad_out: array<f32>;
                    @group(0) @binding(2) var<storage, read_write> grad_emb: array<f32>;
                    var<immediate> p: EP;

                    @compute @workgroup_size(256)
                    fn scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
                        let seq_idx = gid.x;
                        if (seq_idx >= p.seq) { return; }
                        let token_id = token_ids[seq_idx];
                        let grad_offset = seq_idx * p.dim;
                        let emb_offset = token_id * p.dim;
                        for (var d: u32 = 0u; d < p.dim; d = d + 1u) {
                            grad_emb[emb_offset + d] = grad_emb[emb_offset + d] + grad_out[grad_offset + d];
                        }
                    }
                "#;

                let shader = self
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("Embedding Grad Scatter Shader"),
                        source: wgpu::ShaderSource::Wgsl(emb_grad_wgsl.into()),
                    });

                let emb_read = wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                };

                let emb_read_b = wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                };

                let emb_rw = wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                };

                let emb_grad_layout =
                    self.device
                        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                            label: Some("Embedding Grad Layout"),
                            entries: &[emb_read, emb_read_b, emb_rw],
                        });

                let emb_grad_pipeline_layout =
                    self.device
                        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some("Embedding Grad Pipeline Layout"),
                            bind_group_layouts: &[Some(&emb_grad_layout)],
                            immediate_size: 16,
                        });

                let emb_grad_pipeline =
                    self.device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("Embedding Grad Pipeline"),
                            layout: Some(&emb_grad_pipeline_layout),
                            module: &shader,
                            entry_point: Some("scatter"),
                            cache: None,
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                        });

                let wg = (seq_len + 255) / 256;

                let grad_emb_size =
                    (*vocab_size as usize) * (*hidden_dim as usize) * std::mem::size_of::<f32>();
                let grad_emb =
                    GpuBuffer::new(&self.device, grad_emb_size, Some("grad_embedding_table"))?;

                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Embedding Grad Bind Group"),
                    layout: &emb_grad_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: token_ids_ref.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: grad_ref.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: grad_emb.buffer().as_entire_binding(),
                        },
                    ],
                });

                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Embedding Grad Scatter"),
                    timestamp_writes: crate::compute::profile::writes(
                        crate::compute::profile::begin("bwd_embed_scatter", (0, 0, 0), false),
                    ),
                });
                pass.set_pipeline(&emb_grad_pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.set_immediates(
                    0,
                    &[
                        vocab_size.to_le_bytes(),
                        hidden_dim.to_le_bytes(),
                        seq_len.to_le_bytes(),
                        0u32.to_le_bytes(),
                    ]
                    .concat(),
                );
                pass.dispatch_workgroups(wg, 1, 1);
                drop(pass);

                tracing::debug!(
                    event = "backward_embedding_grad_vocab_dim_seq",
                    "Backward: embedding grad vocab={} dim={} seq={}",
                    vocab_size,
                    hidden_dim,
                    seq_len
                );
            }

            NodeKind::BlockSummaryCrossAttn {
                num_queries,
                hidden_dim,
                block_size,
            } => {
                // Block Summary backward: dispatch GPU backward shader to compute
                // d_queries and d_tokens from d_output (upstream gradient).
                let hd = *hidden_dim as usize;
                let nq = *num_queries as usize;
                let bs = *block_size as usize;

                let tokens_id = inputs[0];
                let queries_id = inputs[1];
                let output_id = output_id;

                // Allocate gradient buffers if needed
                let tokens_grad_size = bs * hd * std::mem::size_of::<f32>();
                let queries_grad_size = nq * hd * std::mem::size_of::<f32>();

                {
                    let t_node = graph.get_node_mut(tokens_id).ok_or_else(|| {
                        FerrisResError::Device("block_summary tokens node not found".to_string())
                    })?;
                    if t_node.grad.size() == 0 {
                        t_node.grad = GpuBuffer::zeros(
                            &self.device,
                            &self.queue,
                            tokens_grad_size,
                            Some("bs_tokens_grad"),
                        )?;
                    }
                }

                {
                    let q_node = graph.get_node_mut(queries_id).ok_or_else(|| {
                        FerrisResError::Device("block_summary queries node not found".to_string())
                    })?;
                    if q_node.grad.size() == 0 {
                        q_node.grad = GpuBuffer::zeros(
                            &self.device,
                            &self.queue,
                            queries_grad_size,
                            Some("bs_queries_grad"),
                        )?;
                    }
                }

                // Get buffer references for dispatch
                let d_output_buf = {
                    let n = graph.get_node(output_id).ok_or_else(|| {
                        FerrisResError::Device("block_summary output node not found".to_string())
                    })?;
                    n.grad.buffer().clone()
                };
                let d_output_gpu = GpuBuffer::from_existing(d_output_buf, tokens_grad_size);

                let tokens_buf = {
                    let n = graph.get_node(tokens_id).ok_or_else(|| {
                        FerrisResError::Device("block_summary tokens node not found".to_string())
                    })?;
                    n.buf.buffer().clone()
                };
                let tokens_gpu = GpuBuffer::from_existing(tokens_buf, tokens_grad_size);

                let queries_buf = {
                    let n = graph.get_node(queries_id).ok_or_else(|| {
                        FerrisResError::Device("block_summary queries node not found".to_string())
                    })?;
                    n.buf.buffer().clone()
                };
                let queries_gpu = GpuBuffer::from_existing(queries_buf, queries_grad_size);

                let d_tokens_buf = {
                    let n = graph.get_node(tokens_id).ok_or_else(|| {
                        FerrisResError::Device("block_summary tokens node not found".to_string())
                    })?;
                    n.grad.buffer().clone()
                };
                let d_tokens_gpu = GpuBuffer::from_existing(d_tokens_buf, tokens_grad_size);

                let d_queries_buf = {
                    let n = graph.get_node(queries_id).ok_or_else(|| {
                        FerrisResError::Device("block_summary queries node not found".to_string())
                    })?;
                    n.grad.buffer().clone()
                };
                let d_queries_gpu = GpuBuffer::from_existing(d_queries_buf, queries_grad_size);

                // Dispatch GPU backward pass
                let gpu_op = crate::model::model_mapper::BlockSummaryGpuOp::new(
                    self.device.clone(),
                    self.queue.clone(),
                    nq,
                    hd,
                    bs,
                );
                let mut bs_encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("BlockSummary Backward"),
                        });
                gpu_op.dispatch_backward(
                    &mut bs_encoder,
                    &d_output_gpu,
                    &queries_gpu,
                    &tokens_gpu,
                    &d_queries_gpu,
                    &d_tokens_gpu,
                )?;
                self.queue.submit(std::iter::once(bs_encoder.finish()));

                tracing::debug!(
                    event = "backward_block_summary_gpu_dispatch_nq",
                    "Backward: block_summary GPU dispatch nq={} hd={} bs={}",
                    nq,
                    hd,
                    bs
                );
            }

            NodeKind::RmsNormNoScale { rows, dim, eps } => {
                let input_id = inputs[0];
                let (dy, dy_size) = Self::node_grad_info(graph, output_id)?;
                let (x, x_size) = Self::node_buf_info(graph, input_id)?;
                let (dx, dx_size) = Self::node_grad_info(graph, input_id)?;
                let dy = GpuBuffer::from_existing(dy, dy_size);
                let x = GpuBuffer::from_existing(x, x_size);
                let dx = GpuBuffer::from_existing(dx, dx_size);
                self.ops
                    .rmsnorm_backward(encoder, &dy, &x, &dx, *rows, *dim, *eps)?;
            }

            NodeKind::MulBroadcast { rows, cols } => {
                let a_id = inputs[0];
                let w_id = inputs[1];
                let (dout, dout_size) = Self::node_grad_info(graph, output_id)?;
                let (a, a_size) = Self::node_buf_info(graph, a_id)?;
                let (w, w_size) = Self::node_buf_info(graph, w_id)?;
                let (da, da_size) = Self::node_grad_info(graph, a_id)?;
                let (dw, dw_size) = Self::node_grad_info(graph, w_id)?;
                self.ops.mul_broadcast_backward(
                    encoder,
                    &GpuBuffer::from_existing(dout, dout_size),
                    &GpuBuffer::from_existing(a, a_size),
                    &GpuBuffer::from_existing(w, w_size),
                    &GpuBuffer::from_existing(da, da_size),
                    &GpuBuffer::from_existing(dw, dw_size),
                    *rows,
                    *cols,
                )?;
            }

            NodeKind::SiluMul { numel } => {
                let gate_id = inputs[0];
                let up_id = inputs[1];
                let (dout, dout_size) = Self::node_grad_info(graph, output_id)?;
                let (gate, gate_size) = Self::node_buf_info(graph, gate_id)?;
                let (up, up_size) = Self::node_buf_info(graph, up_id)?;
                let (dgate, dgate_size) = Self::node_grad_info(graph, gate_id)?;
                let (dup, dup_size) = Self::node_grad_info(graph, up_id)?;
                self.ops.silu_mul_backward(
                    encoder,
                    &GpuBuffer::from_existing(gate, gate_size),
                    &GpuBuffer::from_existing(up, up_size),
                    &GpuBuffer::from_existing(dout, dout_size),
                    &GpuBuffer::from_existing(dgate, dgate_size),
                    &GpuBuffer::from_existing(dup, dup_size),
                    *numel,
                )?;
            }

            NodeKind::Rope {
                seq,
                heads,
                head_dim,
                theta,
                offset,
            } => {
                let input_id = inputs[0];
                let (dx, dx_size) = Self::node_grad_info(graph, output_id)?;
                let (dout, dout_size) = Self::node_grad_info(graph, input_id)?;
                self.ops.rope_backward(
                    encoder,
                    &GpuBuffer::from_existing(dx, dx_size),
                    &GpuBuffer::from_existing(dout, dout_size),
                    *seq,
                    *heads,
                    *head_dim,
                    *theta,
                    *offset,
                )?;
            }

            NodeKind::RopeReindexed {
                seq,
                heads,
                head_dim,
                theta,
                block_size,
                anchor_stride,
                pos_mode,
            } => {
                let input_id = inputs[0];
                let (dx, dx_size) = Self::node_grad_info(graph, output_id)?;
                let (dout, dout_size) = Self::node_grad_info(graph, input_id)?;
                self.ops.rirope_backward(
                    encoder,
                    &GpuBuffer::from_existing(dx, dx_size),
                    &GpuBuffer::from_existing(dout, dout_size),
                    *seq,
                    *heads,
                    *head_dim,
                    *block_size,
                    *anchor_stride,
                    *theta,
                    *pos_mode,
                )?;
            }

            NodeKind::GqaExpand {
                seq,
                heads,
                kv_heads,
                head_dim,
            } => {
                let input_id = inputs[0];
                let (dout, dout_size) = Self::node_grad_info(graph, output_id)?;
                let (dkv, dkv_size) = Self::node_grad_info(graph, input_id)?;
                self.ops.gqa_expand_backward(
                    encoder,
                    &GpuBuffer::from_existing(dout, dout_size),
                    &GpuBuffer::from_existing(dkv, dkv_size),
                    *seq,
                    *heads,
                    *kv_heads,
                    *head_dim,
                )?;
            }

            NodeKind::Attention {
                seq,
                heads,
                kv_heads,
                head_dim,
                scale,
                block_size,
            } => {
                let (q_id, k_id, v_id) = (inputs[0], inputs[1], inputs[2]);
                let (dout, dout_size) = Self::node_grad_info(graph, output_id)?;
                let (q, q_size) = Self::node_buf_info(graph, q_id)?;
                let (k, k_size) = Self::node_buf_info(graph, k_id)?;
                let (v, v_size) = Self::node_buf_info(graph, v_id)?;
                let (dq, dq_size) = Self::node_grad_info(graph, q_id)?;
                let (dk, dk_size) = Self::node_grad_info(graph, k_id)?;
                let (dv, dv_size) = Self::node_grad_info(graph, v_id)?;

                // Softmax probabilities and d(score) for the generic attention
                // backward. Both are per-call scratch; only the attention op
                // needs them and they do not belong in the tape. They are
                // chunked over heads and reused across layer applications: a
                // full [heads, seq, seq] block is 1 GiB at seq 4096, and the
                // backward encoder is submitted only at the end, so a fresh
                // pair per layer kept 16 pairs (32 GiB) alive on the device.
                const ATTENTION_SCRATCH_CAP: usize = 64 * 1024 * 1024;
                let per_head = (*seq as usize) * (*seq as usize) * std::mem::size_of::<f32>();
                let head_chunk =
                    ((ATTENTION_SCRATCH_CAP / per_head.max(1)).max(1)).min(*heads as usize) as u32;
                let scratch_bytes = head_chunk as usize * per_head;
                let (probs, ds) = {
                    let mut slot = self
                        .attention_scratch
                        .lock()
                        .expect("attention scratch mutex");
                    let grow = slot
                        .as_ref()
                        .map_or(true, |(_, _, allocated)| *allocated < scratch_bytes);
                    if grow {
                        *slot = Some((
                            GpuBuffer::zeros(
                                &self.device,
                                &self.queue,
                                scratch_bytes,
                                Some("attn_probs"),
                            )?,
                            GpuBuffer::zeros(
                                &self.device,
                                &self.queue,
                                scratch_bytes,
                                Some("attn_ds"),
                            )?,
                            scratch_bytes,
                        ));
                    }
                    let (probs, ds, _) = slot.as_ref().expect("attention scratch");
                    (probs.clone(), ds.clone())
                };

                let lse = graph.attention_lse(output_id).cloned();
                let (out, out_size) = Self::node_buf_info(graph, output_id)?;
                let direct_gqa = *kv_heads < *heads;
                let dk_grad = GpuBuffer::from_existing(dk, dk_size);
                let dv_grad = GpuBuffer::from_existing(dv, dv_size);
                // Direct-GQA attention kernels still write per-query-head dK/dV;
                // reduce those into the KV-head gradient buffers afterwards.
                let (dk_target, dv_target) = if direct_gqa {
                    let expanded_bytes = *seq as usize * *heads as usize * *head_dim as usize * 4;
                    let mut slot = self
                        .attention_gqa_grad_scratch
                        .lock()
                        .expect("attention gqa grad scratch mutex");
                    let grow = slot
                        .as_ref()
                        .map_or(true, |(_, _, allocated)| *allocated < expanded_bytes);
                    if grow {
                        *slot = Some((
                            GpuBuffer::zeros(
                                &self.device,
                                &self.queue,
                                expanded_bytes,
                                Some("attn_dk_expanded"),
                            )?,
                            GpuBuffer::zeros(
                                &self.device,
                                &self.queue,
                                expanded_bytes,
                                Some("attn_dv_expanded"),
                            )?,
                            expanded_bytes,
                        ));
                    }
                    let (dk_scratch, dv_scratch, _) = slot.as_ref().expect("gqa grad scratch");
                    encoder.clear_buffer(dk_scratch.buffer(), 0, Some(expanded_bytes as u64));
                    encoder.clear_buffer(dv_scratch.buffer(), 0, Some(expanded_bytes as u64));
                    (dk_scratch.clone(), dv_scratch.clone())
                } else {
                    (dk_grad.clone(), dv_grad.clone())
                };
                self.ops.attention_backward_block_lse_kv(
                    encoder,
                    &GpuBuffer::from_existing(dout, dout_size),
                    &GpuBuffer::from_existing(q, q_size),
                    &GpuBuffer::from_existing(k, k_size),
                    &GpuBuffer::from_existing(v, v_size),
                    &GpuBuffer::from_existing(dq, dq_size),
                    &dk_target,
                    &dv_target,
                    &probs,
                    &ds,
                    lse.as_ref(),
                    Some(&GpuBuffer::from_existing(out, out_size)),
                    *seq,
                    *heads,
                    *kv_heads,
                    *head_dim,
                    *scale,
                    *block_size,
                    head_chunk,
                )?;
                if direct_gqa {
                    self.ops.gqa_expand_backward(
                        encoder, &dk_target, &dk_grad, *seq, *heads, *kv_heads, *head_dim,
                    )?;
                    self.ops.gqa_expand_backward(
                        encoder, &dv_target, &dv_grad, *seq, *heads, *kv_heads, *head_dim,
                    )?;
                }
            }

            NodeKind::EmbeddingGather { vocab, hidden } => {
                let ids_id = inputs[0];
                let weight_id = inputs[1];
                let (ids, ids_size) = Self::node_buf_info(graph, ids_id)?;
                let (dout, dout_size) = Self::node_grad_info(graph, output_id)?;
                let (dweight, dweight_size) = Self::node_grad_info(graph, weight_id)?;
                let seq = dout_size as u32 / (*hidden * std::mem::size_of::<f32>() as u32);
                self.ops.embedding_backward(
                    encoder,
                    &GpuBuffer::from_existing(ids, ids_size),
                    &GpuBuffer::from_existing(dout, dout_size),
                    &GpuBuffer::from_existing(dweight, dweight_size),
                    seq,
                    *vocab,
                    *hidden,
                )?;
            }

            NodeKind::LayerScale { numel } => {
                let x_id = inputs[0];
                let scalar_id = inputs[1];
                let (dout, dout_size) = Self::node_grad_info(graph, output_id)?;
                let (x, x_size) = Self::node_buf_info(graph, x_id)?;
                let (scalar, scalar_size) = Self::node_buf_info(graph, scalar_id)?;
                let (dx, dx_size) = Self::node_grad_info(graph, x_id)?;
                let (dscalar, dscalar_size) = Self::node_grad_info(graph, scalar_id)?;
                self.ops.layer_scale_backward(
                    encoder,
                    &GpuBuffer::from_existing(dout, dout_size),
                    &GpuBuffer::from_existing(x, x_size),
                    &GpuBuffer::from_existing(scalar, scalar_size),
                    &GpuBuffer::from_existing(dx, dx_size),
                    &GpuBuffer::from_existing(dscalar, dscalar_size),
                    *numel,
                )?;
            }

            NodeKind::RowGather {
                rows,
                cols,
                indices,
            } => {
                let input_id = inputs[0];
                let (dout, dout_size) = Self::node_grad_info(graph, output_id)?;
                let (dinput, dinput_size) = Self::node_grad_info(graph, input_id)?;
                let idx = GpuBuffer::new_device_local(
                    &self.device,
                    &self.queue,
                    bytemuck::cast_slice(indices),
                    Some("row_gather_bwd_indices"),
                )?;
                self.ops.row_gather_backward(
                    encoder,
                    &idx,
                    &GpuBuffer::from_existing(dout, dout_size),
                    &GpuBuffer::from_existing(dinput, dinput_size),
                    *rows,
                    *cols,
                )?;
            }

            NodeKind::RowScatterScale {
                rows,
                cols,
                indices,
            } => {
                let values_id = inputs[0];
                let scale_id = inputs[1];
                let (dout, dout_size) = Self::node_grad_info(graph, output_id)?;
                let (values, values_size) = Self::node_buf_info(graph, values_id)?;
                let (scale, scale_size) = Self::node_buf_info(graph, scale_id)?;
                let (dvalues, dvalues_size) = Self::node_grad_info(graph, values_id)?;
                let (dscale, dscale_size) = Self::node_grad_info(graph, scale_id)?;
                let idx = GpuBuffer::new_device_local(
                    &self.device,
                    &self.queue,
                    bytemuck::cast_slice(indices),
                    Some("row_scatter_bwd_indices"),
                )?;
                self.ops.row_scatter_scale_backward(
                    encoder,
                    &idx,
                    &GpuBuffer::from_existing(values, values_size),
                    &GpuBuffer::from_existing(scale, scale_size),
                    &GpuBuffer::from_existing(dout, dout_size),
                    &GpuBuffer::from_existing(dvalues, dvalues_size),
                    &GpuBuffer::from_existing(dscale, dscale_size),
                    *rows,
                    *cols,
                )?;
            }

            NodeKind::RouterTop1Gpu { rows, experts } => {
                let logits_id = inputs[0];
                let probs_id = inputs[1];
                let selected_id = inputs[2];
                let (dgate, dgate_size) = Self::node_grad_info(graph, output_id)?;
                let (dlogits, dlogits_size) = Self::node_grad_info(graph, logits_id)?;
                let (probs, probs_size) = Self::node_buf_info(graph, probs_id)?;
                let (selected, selected_size) = Self::node_buf_info(graph, selected_id)?;
                self.ops.router_top1_backward(
                    encoder,
                    &GpuBuffer::from_existing(dgate, dgate_size),
                    &GpuBuffer::from_existing(probs, probs_size),
                    &GpuBuffer::from_existing(selected, selected_size),
                    &GpuBuffer::from_existing(dlogits, dlogits_size),
                    *rows,
                    *experts,
                )?;
            }

            NodeKind::RouterMask { rows, expert } => {
                let gate_id = inputs[0];
                let selected_id = inputs[1];
                let (dmask, dmask_size) = Self::node_grad_info(graph, output_id)?;
                let (dgate, dgate_size) = Self::node_grad_info(graph, gate_id)?;
                let (selected, selected_size) = Self::node_buf_info(graph, selected_id)?;
                self.ops.router_mask_backward(
                    encoder,
                    &GpuBuffer::from_existing(dmask, dmask_size),
                    &GpuBuffer::from_existing(selected, selected_size),
                    &GpuBuffer::from_existing(dgate, dgate_size),
                    *rows,
                    *expert,
                )?;
            }

            NodeKind::RouterTop1 {
                rows,
                experts,
                selected,
                probs,
                balance_weight,
                balance_fractions,
            } => {
                let logits_id = inputs[0];
                let (dgate, dgate_size) = Self::node_grad_info(graph, output_id)?;
                let (dlogits, dlogits_size) = Self::node_grad_info(graph, logits_id)?;
                let probs_buf = GpuBuffer::new_device_local(
                    &self.device,
                    &self.queue,
                    bytemuck::cast_slice(probs),
                    Some("router_top1_probs"),
                )?;
                let selected_buf = GpuBuffer::new_device_local(
                    &self.device,
                    &self.queue,
                    bytemuck::cast_slice(selected),
                    Some("router_top1_selected"),
                )?;
                self.ops.router_top1_backward(
                    encoder,
                    &GpuBuffer::from_existing(dgate, dgate_size),
                    &probs_buf,
                    &selected_buf,
                    &GpuBuffer::from_existing(dlogits.clone(), dlogits_size),
                    *rows,
                    *experts,
                )?;
                if *balance_weight > 0.0 {
                    if balance_fractions.len() != *experts as usize {
                        return Err(FerrisResError::Shape(format!(
                            "router balance fractions has {} entries for {} experts",
                            balance_fractions.len(),
                            experts
                        )));
                    }
                    let fractions_buf = GpuBuffer::new_device_local(
                        &self.device,
                        &self.queue,
                        bytemuck::cast_slice(balance_fractions),
                        Some("router_balance_fractions"),
                    )?;
                    self.ops.router_balance_backward(
                        encoder,
                        &probs_buf,
                        &fractions_buf,
                        &GpuBuffer::from_existing(dlogits, dlogits_size),
                        *rows,
                        *experts,
                        *balance_weight,
                    )?;
                }
            }

            NodeKind::TiedHead { m, k, n } => {
                let hidden_id = inputs[0];
                let embed_id = inputs[1];
                let (dlogits, dlogits_size) = Self::node_grad_info(graph, output_id)?;
                let (hidden, hidden_size) = Self::node_buf_info(graph, hidden_id)?;
                let (embed, embed_size) = Self::node_buf_info(graph, embed_id)?;
                let (dh, dh_size) = Self::node_grad_info(graph, hidden_id)?;
                let (dembed, dembed_size) = Self::node_grad_info(graph, embed_id)?;
                self.ops.tied_head_backward(
                    encoder,
                    &GpuBuffer::from_existing(dlogits, dlogits_size),
                    &GpuBuffer::from_existing(embed, embed_size),
                    &GpuBuffer::from_existing(hidden, hidden_size),
                    &GpuBuffer::from_existing(dh, dh_size),
                    &GpuBuffer::from_existing(dembed, dembed_size),
                    *m,
                    *k,
                    *n,
                )?;
            }

            NodeKind::Parameter { .. } | NodeKind::Input { .. } => {
                tracing::debug!(
                    event = "backward_skipping_leaf_node",
                    "Backward: skipping leaf node"
                );
            }
        }

        Ok(())
    }

    fn dispatch_matmul_grad_a(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        grad_output: &GpuBuffer,
        b: &GpuBuffer,
        grad_a: &GpuBuffer,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        let wg_x = (m + 7) / 8;
        let wg_y = (k + 7) / 8;

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("MatMul Grad A Bind Group"),
            layout: &self.matmul_grad_a_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: grad_output.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: grad_a.buffer().as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("MatMul Grad A"),
            timestamp_writes: crate::compute::profile::writes(crate::compute::profile::begin(
                "bwd_matmul_grad_a",
                (0, 0, 0),
                false,
            )),
        });
        pass.set_pipeline(&self.matmul_grad_a_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.set_immediates(
            0,
            &[m.to_le_bytes(), n.to_le_bytes(), k.to_le_bytes()].concat(),
        );
        pass.dispatch_workgroups(wg_x, wg_y, 1);
        drop(pass);

        Ok(())
    }

    fn dispatch_matmul_grad_b(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        a: &GpuBuffer,
        grad_output: &GpuBuffer,
        grad_b: &GpuBuffer,
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<()> {
        let wg_x = (k + 7) / 8;
        let wg_y = (n + 7) / 8;

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("MatMul Grad B Bind Group"),
            layout: &self.matmul_grad_b_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: grad_output.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: grad_b.buffer().as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("MatMul Grad B"),
            timestamp_writes: crate::compute::profile::writes(crate::compute::profile::begin(
                "bwd_matmul_grad_b",
                (0, 0, 0),
                false,
            )),
        });
        pass.set_pipeline(&self.matmul_grad_b_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.set_immediates(
            0,
            &[m.to_le_bytes(), k.to_le_bytes(), n.to_le_bytes()].concat(),
        );
        pass.dispatch_workgroups(wg_x, wg_y, 1);
        drop(pass);

        Ok(())
    }

    fn dispatch_bias_grad_sum(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        grad_output: &GpuBuffer,
        grad_bias: &GpuBuffer,
        batch: u32,
        out_features: u32,
    ) -> Result<()> {
        let wg = (out_features + 255) / 256;

        let bias_grad_wgsl = r#"
            struct BP {
                batch: u32,
                out: u32,
            }
            @group(0) @binding(0) var<storage, read> grad_out: array<f32>;
            @group(0) @binding(1) var<storage, read_write> grad_bias: array<f32>;
            var<immediate> p: BP;

            @compute @workgroup_size(256)
            fn sum_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
                let col = gid.x;
                if (col >= p.out) { return; }
                var s: f32 = 0.0;
                for (var r: u32 = 0u; r < p.batch; r = r + 1u) {
                    s = s + grad_out[r * p.out + col];
                }
                grad_bias[col] = s;
            }
        "#;

        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Bias Grad Sum Shader"),
                source: wgpu::ShaderSource::Wgsl(bias_grad_wgsl.into()),
            });

        let bias_read = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bias_rw = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bias_grad_layout =
            self.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("Bias Grad Sum Layout"),
                    entries: &[bias_read, bias_rw],
                });

        let bias_grad_pipeline_layout =
            self.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("Bias Grad Sum Pipeline Layout"),
                    bind_group_layouts: &[Some(&bias_grad_layout)],
                    immediate_size: 8,
                });

        let bias_grad_pipeline =
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("Bias Grad Sum Pipeline"),
                    layout: Some(&bias_grad_pipeline_layout),
                    module: &shader,
                    entry_point: Some("sum_rows"),
                    cache: None,
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Bias Grad Sum Bind Group"),
            layout: &bias_grad_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: grad_output.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: grad_bias.buffer().as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Bias Grad Sum"),
            timestamp_writes: crate::compute::profile::writes(crate::compute::profile::begin(
                "bwd_bias_grad",
                (0, 0, 0),
                false,
            )),
        });
        pass.set_pipeline(&bias_grad_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.set_immediates(
            0,
            &[batch.to_le_bytes(), out_features.to_le_bytes()].concat(),
        );
        pass.dispatch_workgroups(wg, 1, 1);
        drop(pass);

        Ok(())
    }
}

fn input_size(graph: &ComputationGraph, id: NodeId) -> Result<usize> {
    let node = graph
        .get_node(id)
        .ok_or_else(|| FerrisResError::Device(format!("node {:?} not found", id)))?;
    Ok(node.buf.size())
}

#[cfg(test)]
mod grid_tests {
    use super::*;

    /// The seq-1024, 32k-vocab case: 33,521,664 elements needs 130,944 groups,
    /// which the 1D dispatch could not express. The old code would have been
    /// rejected by WebGPU validation; this asserts the fold covers the tensor.
    #[test]
    fn a_32k_vocabulary_loss_gradient_fits_a_2d_grid() {
        let total = 1023u32 * 32_768;
        let groups = (total + 255) / 256;
        assert!(groups > MAX_WORKGROUPS, "the case must actually overflow");
        let (gx, gy) = grid(groups);
        assert!(gx <= MAX_WORKGROUPS);
        assert!(gy <= MAX_WORKGROUPS);
        assert!(gx * gy * 256 >= total, "the grid must cover every element");
    }

    /// Catches a future revert of the shader to `global_invocation_id`, which
    /// would silently reintroduce the 1D limit while the host still dispatches
    /// a 2D grid.
    #[test]
    fn the_loss_and_softmax_shaders_read_the_grid_width() {
        assert!(LOSS_GRAD_WGSL.contains("num_workgroups"));
        assert!(LOSS_GRAD_WGSL.contains("workgroup_id"));
        assert!(SOFTMAX_GRAD_WGSL.contains("num_workgroups"));
        assert!(SOFTMAX_GRAD_WGSL.contains("workgroup_id"));
    }
}
