//! GPU kernels for the graph ops the reference transformer needs.
//!
//! Every op here has a CPU-reference test (`tests/gpu_train_ops.rs`). The
//! backward shaders are the transpose of the forward data flow, not a copy of
//! an untested kernel: the parity test in `tests/gpu_train_parity.rs` checks
//! the whole graph against [`crate::training::f32_trainer`].
//!
//! Layout conventions match the CPU reference:
//! * activations are row-major `[rows, cols]`, weights `[in, out]`,
//! * Q/K/V heads are time-major: row `t * heads + h`, then `head_dim`,
//! * RoPE is the half-split rotation `(d, d + head_dim/2)`.

use std::sync::Arc;

use wgpu::{BindGroupLayout, ComputePipeline, Device, Queue};

use crate::compute::buffer::GpuBuffer;
use crate::error::Result;

struct Kernel {
    pipeline: ComputePipeline,
    label: &'static str,
    layout: BindGroupLayout,
    /// Number of storage bindings; the uniform params buffer, when present,
    /// always takes the next binding.
    storage: usize,
}

fn kernel(
    device: &Device,
    label: &'static str,
    wgsl: &str,
    entry: &str,
    storage: &[bool],
    has_params: bool,
) -> Kernel {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });

    let mut entries = Vec::with_capacity(storage.len() + 1);
    for (binding, read_only) in storage.iter().enumerate() {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: binding as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage {
                    read_only: *read_only,
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }
    if has_params {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: storage.len() as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }

    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some(entry),
        cache: None,
        compilation_options: wgpu::PipelineCompilationOptions::default(),
    });

    Kernel {
        pipeline,
        label,
        layout,
        storage: storage.len(),
    }
}

/// `FERRISRES_SCALAR_FALLBACK=1` forces the pre-optimisation kernels so the
/// old path stays available (and bit-identical) for debugging and A/B runs.
fn scalar_fallback() -> bool {
    std::env::var_os("FERRISRES_SCALAR_FALLBACK").is_some_and(|v| v != "0")
}

/// `FERRISRES_ATTN_TILED=1` opts into the tiled attention kernels (forward
/// and both backward stages). They are off by default until the T4 seq-4096
/// performance gate is measured, so a run without the variable is bit-identical
/// to the pre-tiled row path. `=0`, `=false` and `=off` also leave the row
/// kernels in place; the build and shape gates still apply when it is on.
fn attention_tiled_enabled() -> bool {
    match std::env::var_os("FERRISRES_ATTN_TILED") {
        None => false,
        Some(v) => {
            let s = v.to_string_lossy();
            !(s.is_empty() || s == "0" || s == "false" || s == "off")
        }
    }
}

fn groups(n: u32, size: u32) -> u32 {
    if n == 0 {
        0
    } else {
        (n + size - 1) / size
    }
}

/// The WebGPU spec caps every dispatch dimension at 65,535 workgroups. A
/// vocabulary x hidden tensor (the 32k head gradient is 25.2M elements) needs
/// more than that in the fast dimension alone, so the flat workgroup count is
/// folded into a 2D grid and each shader flattens it again with `grid_x`.
const MAX_WORKGROUPS: u32 = 65_535;

/// Split a flat workgroup count over a 2D grid. `gx` is the fast dimension and
/// must be passed to the shader in its params; `gy` is the slow dimension.
fn grid(groups: u32) -> (u32, u32) {
    let gx = groups.min(MAX_WORKGROUPS);
    let gy = if groups == 0 {
        0
    } else {
        (groups + MAX_WORKGROUPS - 1) / MAX_WORKGROUPS
    };
    (gx, gy)
}

// ---------------------------------------------------------------------------
// WGSL
// ---------------------------------------------------------------------------

const RMSNORM_FWD: &str = r#"
// `grid_x` flattens the 2-D workgroup grid: a row index above 65,535 (seq
// 8192 x 12 KV heads = 98,304) cannot be dispatched in one dimension, so the
// host folds it and this shader recovers the row.
struct P { dim: u32, rows: u32, eps: f32, _pad: u32, grid_x: u32, _pad2: u32, _pad3: u32, _pad4: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let row = wg.y * p.grid_x + wg.x;
    let c = lid.x;
    var ss = 0.0;
    for (var i = c; i < p.dim; i = i + 256u) {
        let v = x[row * p.dim + i];
        ss = ss + v * v;
    }
    sh[c] = ss;
    workgroupBarrier();
    var stride = 128u;
    while (stride > 0u) {
        if (c < stride) { sh[c] = sh[c] + sh[c + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let inv = inverseSqrt(sh[0] / f32(p.dim) + p.eps);
    for (var i = c; i < p.dim; i = i + 256u) {
        let idx = row * p.dim + i;
        y[idx] = x[idx] * inv;
    }
}
"#;

const RMSNORM_BWD: &str = r#"
struct P { dim: u32, rows: u32, eps: f32, _pad: u32, grid_x: u32, _pad2: u32, _pad3: u32, _pad4: u32 }
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> dx: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> ssq: array<f32, 256>;
var<workgroup> sdx: array<f32, 256>;
var<workgroup> inv_shared: f32;
var<workgroup> c_shared: f32;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let row = wg.y * p.grid_x + wg.x;
    let c = lid.x;
    var a = 0.0;
    var b = 0.0;
    for (var i = c; i < p.dim; i = i + 256u) {
        let idx = row * p.dim + i;
        let v = x[idx];
        a = a + v * v;
        b = b + dy[idx] * v;
    }
    ssq[c] = a;
    sdx[c] = b;
    workgroupBarrier();
    var stride = 128u;
    while (stride > 0u) {
        if (c < stride) {
            ssq[c] = ssq[c] + ssq[c + stride];
            sdx[c] = sdx[c] + sdx[c + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (c == 0u) {
        let inv = inverseSqrt(ssq[0] / f32(p.dim) + p.eps);
        inv_shared = inv;
        // mean(dy * x_hat) = inv * mean(dy * x)
        c_shared = inv * inv * inv * sdx[0] / f32(p.dim);
    }
    workgroupBarrier();
    let inv = inv_shared;
    let cc = c_shared;
    for (var i = c; i < p.dim; i = i + 256u) {
        let idx = row * p.dim + i;
        dx[idx] = dx[idx] + inv * dy[idx] - cc * x[idx];
    }
}
"#;

const MUL_BCAST_FWD: &str = r#"
struct P { numel: u32, cols: u32, rows: u32, _pad: u32, grid_x: u32, _pad2: u32, _pad3: u32, _pad4: u32 }
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    if (i >= p.numel) { return; }
    out[i] = a[i] * w[i % p.cols];
}
"#;

const MUL_BCAST_GRAD_A: &str = r#"
struct P { numel: u32, cols: u32, rows: u32, _pad: u32, grid_x: u32, _pad2: u32, _pad3: u32, _pad4: u32 }
@group(0) @binding(0) var<storage, read> dout: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> da: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    if (i >= p.numel) { return; }
    da[i] = da[i] + dout[i] * w[i % p.cols];
}
"#;

const MUL_BCAST_GRAD_W: &str = r#"
struct P { numel: u32, cols: u32, rows: u32, _pad: u32, grid_x: u32, _pad2: u32, _pad3: u32, _pad4: u32 }
@group(0) @binding(0) var<storage, read> dout: array<f32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> dw: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let c = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    if (c >= p.cols) { return; }
    var s = 0.0;
    for (var r = 0u; r < p.rows; r = r + 1u) {
        s = s + dout[r * p.cols + c] * a[r * p.cols + c];
    }
    dw[c] = dw[c] + s;
}
"#;

const CONCAT_FWD: &str = r#"
struct P { rows: u32, half: u32, _pad: u32, _pad2: u32, grid_x: u32, _pad3: u32, _pad4: u32, _pad5: u32 }
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    let total = p.rows * p.half * 2u;
    if (i >= total) { return; }
    let row = i / (p.half * 2u);
    let col = i % (p.half * 2u);
    if (col < p.half) {
        out[i] = a[row * p.half + col];
    } else {
        out[i] = b[row * p.half + (col - p.half)];
    }
}
"#;

const CONCAT_BWD: &str = r#"
struct P { rows: u32, half: u32, _pad: u32, _pad2: u32, grid_x: u32, _pad3: u32, _pad4: u32, _pad5: u32 }
@group(0) @binding(0) var<storage, read> dout: array<f32>;
@group(0) @binding(1) var<storage, read_write> da: array<f32>;
@group(0) @binding(2) var<storage, read_write> db: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    let total = p.rows * p.half * 2u;
    if (i >= total) { return; }
    let row = i / (p.half * 2u);
    let col = i % (p.half * 2u);
    if (col < p.half) {
        da[row * p.half + col] = da[row * p.half + col] + dout[i];
    } else {
        db[row * p.half + (col - p.half)] = db[row * p.half + (col - p.half)] + dout[i];
    }
}
"#;

const SILU_MUL_FWD: &str = r#"
struct P { numel: u32, _a: u32, _b: u32, _c: u32, grid_x: u32, _d: u32, _e: u32, _f: u32 }
@group(0) @binding(0) var<storage, read> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    if (i >= p.numel) { return; }
    let g = gate[i];
    out[i] = (g / (1.0 + exp(-g))) * up[i];
}
"#;

const SILU_MUL_BWD: &str = r#"
struct P { numel: u32, _a: u32, _b: u32, _c: u32, grid_x: u32, _d: u32, _e: u32, _f: u32 }
@group(0) @binding(0) var<storage, read> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<storage, read> dout: array<f32>;
@group(0) @binding(3) var<storage, read_write> dgate: array<f32>;
@group(0) @binding(4) var<storage, read_write> dup: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    if (i >= p.numel) { return; }
    let g = gate[i];
    let s = 1.0 / (1.0 + exp(-g));
    let silu = g * s;
    // silu'(g) = s * (1 + g * (1 - s))
    dgate[i] = dgate[i] + dout[i] * up[i] * s * (1.0 + g * (1.0 - s));
    dup[i] = dup[i] + dout[i] * silu;
}
"#;

const ROPE_FWD: &str = r#"
struct P { seq: u32, heads: u32, head_dim: u32, offset: u32, theta: f32, grid_x: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let half = p.head_dim / 2u;
    let total = p.seq * p.heads * half;
    let i = (wid.y * p.grid_x + wid.x) * 64u + lid.x;
    if (i >= total) { return; }
    let d = i % half;
    let rest = i / half;
    let h = rest % p.heads;
    let t = rest / p.heads;
    let base = (t * p.heads + h) * p.head_dim;
    let freq = pow(p.theta, -2.0 * f32(d) / f32(p.head_dim));
    let angle = (f32(t) + f32(p.offset)) * freq;
    let c = cos(angle);
    let s = sin(angle);
    let a = x[base + d];
    let b = x[base + d + half];
    out[base + d] = a * c - b * s;
    out[base + d + half] = b * c + a * s;
}
"#;

const ROPE_BWD: &str = r#"
struct P { seq: u32, heads: u32, head_dim: u32, offset: u32, theta: f32, grid_x: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read> dx: array<f32>;
@group(0) @binding(1) var<storage, read_write> dout: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let half = p.head_dim / 2u;
    let total = p.seq * p.heads * half;
    let i = (wid.y * p.grid_x + wid.x) * 64u + lid.x;
    if (i >= total) { return; }
    let d = i % half;
    let rest = i / half;
    let h = rest % p.heads;
    let t = rest / p.heads;
    let base = (t * p.heads + h) * p.head_dim;
    let freq = pow(p.theta, -2.0 * f32(d) / f32(p.head_dim));
    let angle = (f32(t) + f32(p.offset)) * freq;
    let c = cos(angle);
    let s = sin(angle);
    let da = dx[base + d];
    let db = dx[base + d + half];
    dout[base + d] = dout[base + d] + da * c + db * s;
    dout[base + d + half] = dout[base + d + half] - da * s + db * c;
}
"#;

/// RiRoPE forward: rotate with per-token reindexed positions instead of the
/// absolute token index. `pos_mode` 0 = query position
/// `(t/block)*stride + t%block`, 1 = key position `t%block` (the key's rank
/// within its own block's selection set).
const RIROPE_FWD: &str = r#"
struct P { seq: u32, heads: u32, head_dim: u32, block_size: u32, anchor_stride: u32, theta: f32, pos_mode: u32, grid_x: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let half = p.head_dim / 2u;
    let total = p.seq * p.heads * half;
    let i = (wid.y * p.grid_x + wid.x) * 64u + lid.x;
    if (i >= total) { return; }
    let d = i % half;
    let rest = i / half;
    let h = rest % p.heads;
    let t = rest / p.heads;
    let base = (t * p.heads + h) * p.head_dim;
    let pos = select(f32(t % p.block_size), f32((t / p.block_size) * p.anchor_stride + t % p.block_size), p.pos_mode == 0u);
    let freq = pow(p.theta, -2.0 * f32(d) / f32(p.head_dim));
    let angle = pos * freq;
    let c = cos(angle);
    let s = sin(angle);
    let a = x[base + d];
    let b = x[base + d + half];
    out[base + d] = a * c - b * s;
    out[base + d + half] = b * c + a * s;
}
"#;

/// RiRoPE backward: transpose rotation at the same reindexed positions.
const RIROPE_BWD: &str = r#"
struct P { seq: u32, heads: u32, head_dim: u32, block_size: u32, anchor_stride: u32, theta: f32, pos_mode: u32, grid_x: u32 }
@group(0) @binding(0) var<storage, read> dx: array<f32>;
@group(0) @binding(1) var<storage, read_write> dout: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let half = p.head_dim / 2u;
    let total = p.seq * p.heads * half;
    let i = (wid.y * p.grid_x + wid.x) * 64u + lid.x;
    if (i >= total) { return; }
    let d = i % half;
    let rest = i / half;
    let h = rest % p.heads;
    let t = rest / p.heads;
    let base = (t * p.heads + h) * p.head_dim;
    let pos = select(f32(t % p.block_size), f32((t / p.block_size) * p.anchor_stride + t % p.block_size), p.pos_mode == 0u);
    let freq = pow(p.theta, -2.0 * f32(d) / f32(p.head_dim));
    let angle = pos * freq;
    let c = cos(angle);
    let s = sin(angle);
    let da = dx[base + d];
    let db = dx[base + d + half];
    dout[base + d] = dout[base + d] + da * c + db * s;
    dout[base + d + half] = dout[base + d + half] - da * s + db * c;
}
"#;

const GQA_EXPAND_FWD: &str = r#"
struct P { seq: u32, heads: u32, kv_heads: u32, head_dim: u32, grid_x: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read> kv: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let total = p.seq * p.heads * p.head_dim;
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    if (i >= total) { return; }
    let d = i % p.head_dim;
    let rest = i / p.head_dim;
    let h = rest % p.heads;
    let t = rest / p.heads;
    let group = p.heads / p.kv_heads;
    let kvh = h / group;
    out[i] = kv[(t * p.kv_heads + kvh) * p.head_dim + d];
}
"#;

const GQA_EXPAND_BWD: &str = r#"
struct P { seq: u32, heads: u32, kv_heads: u32, head_dim: u32, grid_x: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read> dout: array<f32>;
@group(0) @binding(1) var<storage, read_write> dkv: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let total = p.seq * p.kv_heads * p.head_dim;
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    if (i >= total) { return; }
    let d = i % p.head_dim;
    let rest = i / p.head_dim;
    let kvh = rest % p.kv_heads;
    let t = rest / p.kv_heads;
    let group = p.heads / p.kv_heads;
    var s = 0.0;
    for (var g = 0u; g < group; g = g + 1u) {
        let h = kvh * group + g;
        s = s + dout[(t * p.heads + h) * p.head_dim + d];
    }
    dkv[i] = dkv[i] + s;
}
"#;

const ATTENTION_FWD: &str = r#"
struct P { seq: u32, heads: u32, head_dim: u32, scale: f32, block_size: u32, head_offset: u32, kv_heads: u32, _pad: u32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> p: P;

// One key tile in shared memory, so the workgroup footprint is a few hundred
// bytes instead of a seq-sized score row (32 KiB at seq 8192, which limited
// occupancy to one or two workgroups per compute unit). Keys are visited twice
// and the QK dot is recomputed for the second visit: two 48-FMA dots are much
// cheaper than a memory-bound re-read, and it keeps the footprint constant.
var<workgroup> tile: array<f32, 64>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wid.x;
    let h = wid.y;
    let lane = lid.x;
    if (t >= p.seq || h >= p.heads) { return; }
    let dim = p.head_dim;
    let base = (t * p.heads + h) * p.head_dim;
    let kh = h / (p.heads / p.kv_heads);

    // Pass 1: online max and normaliser, one tile of 64 keys at a time.
    // block_size > 0 restricts query t to the keys of its own block (RiRoPE
    // block-local attention); 0 keeps plain causal attention bit-identical.
    var k0 = 0u;
    if (p.block_size > 0u) { k0 = (t / p.block_size) * p.block_size; }
    var m_run = -1.0e30;
    var s_run = 0.0;
    loop {
        if (k0 > t) { break; }
        let s = k0 + lane;
        var score = -1.0e30;
        if (allowed(s, t)) {
            let kb = (s * p.kv_heads + kh) * p.head_dim;
            var acc = 0.0;
            for (var d = 0u; d < dim; d = d + 1u) { acc = acc + q[base + d] * k[kb + d]; }
            score = acc * p.scale;
        }
        red[lane] = score;
        workgroupBarrier();
        var stride = 32u;
        while (stride > 0u) {
            if (lane < stride) { red[lane] = max(red[lane], red[lane + stride]); }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let mt = red[0];
        workgroupBarrier();
        var e = 0.0;
        if (allowed(s, t)) { e = exp(score - mt); }
        red[lane] = e;
        workgroupBarrier();
        stride = 32u;
        while (stride > 0u) {
            if (lane < stride) { red[lane] = red[lane] + red[lane + stride]; }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let st = red[0];
        workgroupBarrier();
        let nm = max(m_run, mt);
        s_run = s_run * exp(m_run - nm) + st * exp(mt - nm);
        m_run = nm;
        k0 = k0 + 64u;
    }
    let inv = 1.0 / s_run;

    // Pass 2: recompute the tile, normalise, accumulate the weighted V.
    // The output-element loop is bounded by a count every lane computes, not
    // by `lane < dim`: a barrier (or `workgroupBarrier`) executed inside a
    // lane-divergent loop deadlocks the workgroup, which is exactly what a
    // head_dim below 64 did on the first version of this kernel.
    let chunks = (dim + 63u) / 64u;
    var di = 0u;
    loop {
        if (di >= chunks) { break; }
        let d0 = di * 64u + lane;
        var acc = 0.0;
        var j0 = 0u;
        if (p.block_size > 0u) { j0 = (t / p.block_size) * p.block_size; }
        loop {
            if (j0 > t) { break; }
            let s = j0 + lane;
            var pv = 0.0;
            if (allowed(s, t)) {
                let kb = (s * p.kv_heads + kh) * p.head_dim;
                var dot = 0.0;
                for (var d = 0u; d < dim; d = d + 1u) { dot = dot + q[base + d] * k[kb + d]; }
                pv = exp(dot * p.scale - m_run) * inv;
            }
            tile[lane] = pv;
            workgroupBarrier();
            if (d0 < dim) {
                // `s` ascends, the CPU reference's accumulation order.
                for (var j = 0u; j < 64u; j = j + 1u) {
                    let key = j0 + j;
                    if (allowed(key, t)) {
                        acc = acc + tile[j] * v[(key * p.kv_heads + kh) * p.head_dim + d0];
                    }
                }
            }
            workgroupBarrier();
            j0 = j0 + 64u;
        }
        if (d0 < dim) { out[base + d0] = acc; }
        di = di + 1u;
    }
}

fn allowed(s: u32, t: u32) -> bool {
    if (s > t) { return false; }
    if (p.block_size > 0u) { return (s / p.block_size) == (t / p.block_size); }
    return true;
}
"#;

// Subgroup-optimised forward attention.
//
// The scalar kernel below makes two full passes over every causal row: the
// first finds the row maximum/normaliser, the second recomputes every QK dot to
// weight V. This variant keeps a single online-softmax pass (the standard flash
// update), so each QK dot is computed once, and replaces the 6-barrier
// shared-memory tree reduction with `subgroupMax`/`subgroupAdd` plus one
// workgroup array of per-subgroup results. The reduction is size-agnostic: it
// uses the `num_subgroups` built-in, so wave32 NVIDIA / Intel and wave64 AMD
// all work without a hard-coded lane count. Naga 29 implements the built-ins
// but rejects the standard `enable subgroups;` directive ("not yet supported",
// issue #5555), so the shader omits the directive and relies on the built-ins
// alone.
//
// `head_dim` is covered in 64-wide chunks by four register accumulators, which
// is the same bound as the scalar kernel's 256-slot accumulator. Selected only
// when the device exposes `SUBGROUP`; `FERRISRES_SCALAR_FALLBACK=1` forces the
// old kernel.
const ATTENTION_FWD_SUBGROUP: &str = r#"
struct P { seq: u32, heads: u32, head_dim: u32, scale: f32, block_size: u32, head_offset: u32, kv_heads: u32, _pad: u32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> p: P;

const WG: u32 = 64u;

var<workgroup> tile: array<f32, WG>;
var<workgroup> red: array<f32, WG>;
var<workgroup> qs: array<f32, 256>;

fn reduce_max(x: f32, sg_id: u32, sg_lane: u32, n_sg: u32) -> f32 {
    let local = subgroupMax(x);
    if (sg_lane == 0u) { red[sg_id] = local; }
    workgroupBarrier();
    var m = red[0];
    for (var i = 1u; i < n_sg; i = i + 1u) { m = max(m, red[i]); }
    workgroupBarrier();
    return m;
}

fn reduce_sum(x: f32, sg_id: u32, sg_lane: u32, n_sg: u32) -> f32 {
    let local = subgroupAdd(x);
    if (sg_lane == 0u) { red[sg_id] = local; }
    workgroupBarrier();
    var s = red[0];
    for (var i = 1u; i < n_sg; i = i + 1u) { s = s + red[i]; }
    workgroupBarrier();
    return s;
}

fn allowed(s: u32, t: u32) -> bool {
    if (s > t) { return false; }
    if (p.block_size > 0u) { return (s / p.block_size) == (t / p.block_size); }
    return true;
}

@compute @workgroup_size(WG, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(num_subgroups) n_sg: u32,
) {
    let t = wid.x;
    let h = wid.y;
    let lane = lid.x;
    if (t >= p.seq || h >= p.heads) { return; }
    let dim = p.head_dim;
    let base = (t * p.heads + h) * p.head_dim;
    let kh = h / (p.heads / p.kv_heads);
    let chunks = (dim + 63u) / 64u;

    // Q is constant for the whole workgroup; read it once instead of once per
    // key tile per lane.
    for (var d = lane; d < dim; d = d + WG) { qs[d] = q[base + d]; }
    workgroupBarrier();

    var m_run = -1.0e30;
    var s_run = 0.0;
    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;

    var k0 = 0u;
    if (p.block_size > 0u) { k0 = (t / p.block_size) * p.block_size; }
    loop {
        if (k0 > t) { break; }
        let s = k0 + lane;
        var score = -1.0e30;
        if (allowed(s, t)) {
            let kb = (s * p.kv_heads + kh) * p.head_dim;
            var acc = 0.0;
            for (var d = 0u; d < dim; d = d + 1u) { acc = acc + qs[d] * k[kb + d]; }
            score = acc * p.scale;
        }

        let mt = reduce_max(score, sg_id, sg_lane, n_sg);
        var e = 0.0;
        if (allowed(s, t)) { e = exp(score - mt); }
        let st = reduce_sum(e, sg_id, sg_lane, n_sg);

        let nm = max(m_run, mt);
        let corr = exp(m_run - nm);
        let tile_corr = exp(mt - nm);
        s_run = s_run * corr + st * tile_corr;
        m_run = nm;

        tile[lane] = e * tile_corr;
        workgroupBarrier();

        // Weighted V accumulation. `corr` rescales the running accumulators
        // once per tile; the keys inside a tile are visited in ascending order.
        if (chunks > 0u) {
            var a = 0.0;
            if (lane < dim) {
                for (var j = 0u; j < WG; j = j + 1u) {
                    let key = k0 + j;
                    if (allowed(key, t)) {
                        a = a + tile[j] * v[(key * p.kv_heads + kh) * p.head_dim + lane];
                    }
                }
            }
            acc0 = acc0 * corr + a;
        }
        if (chunks > 1u) {
            let d0 = lane + 64u;
            var a = 0.0;
            if (d0 < dim) {
                for (var j = 0u; j < WG; j = j + 1u) {
                    let key = k0 + j;
                    if (allowed(key, t)) {
                        a = a + tile[j] * v[(key * p.kv_heads + kh) * p.head_dim + d0];
                    }
                }
            }
            acc1 = acc1 * corr + a;
        }
        if (chunks > 2u) {
            let d0 = lane + 128u;
            var a = 0.0;
            if (d0 < dim) {
                for (var j = 0u; j < WG; j = j + 1u) {
                    let key = k0 + j;
                    if (allowed(key, t)) {
                        a = a + tile[j] * v[(key * p.kv_heads + kh) * p.head_dim + d0];
                    }
                }
            }
            acc2 = acc2 * corr + a;
        }
        if (chunks > 3u) {
            let d0 = lane + 192u;
            var a = 0.0;
            if (d0 < dim) {
                for (var j = 0u; j < WG; j = j + 1u) {
                    let key = k0 + j;
                    if (allowed(key, t)) {
                        a = a + tile[j] * v[(key * p.kv_heads + kh) * p.head_dim + d0];
                    }
                }
            }
            acc3 = acc3 * corr + a;
        }
        workgroupBarrier();
        k0 = k0 + WG;
    }

    let inv = 1.0 / s_run;
    var d = lane;
    if (d < dim) { out[base + d] = acc0 * inv; }
    d = lane + 64u;
    if (d < dim) { out[base + d] = acc1 * inv; }
    d = lane + 128u;
    if (d < dim) { out[base + d] = acc2 * inv; }
    d = lane + 192u;
    if (d < dim) { out[base + d] = acc3 * inv; }
}
"#;

// Tiled, K/V-reuse forward attention (docs/design/tiled-attention-wgsl.md §2).
//
// One workgroup owns a 16-row query block for one head. The 256 lanes are 16
// row groups of 16 lanes; each lane holds its row's 48 Q values in registers,
// owns 4 of the 64 keys in a tile (for the QK dot and softmax) and 3 of the
// 48 output dims (for P*V). K/V tiles are staged once in padded shared memory
// (stride 52) and reused by all 16 rows, cutting K/V traffic 16x and barriers
// 2x. Reductions stay inside one warp via 16-lane `subgroupShuffleXor` (xor
// masks 1/2/4/8 never cross a 16-lane boundary, so wave32 and wave64 both
// work), so no workgroup reduction or barrier is needed for softmax.
//
// Shared memory: sK 13,312 + sV 13,312 + sP 4,096 = 30,720 bytes (< 32 KiB).
// Only selected when `SUBGROUP` is present, the device reports at least 32 KiB
// workgroup storage, block_size == 0 (causal only; RiRoPE stays on the row
// kernel) and head_dim == 48. `FERRISRES_ATTN_TILED=0` forces the row kernel
// for A/B runs; `=1` leaves the tiled path enabled subject to those gates.
//
// `lse` is [heads, seq] f32: `m_run + log(l_run)` per (head, query row).
const ATTENTION_FWD_TILED: &str = r#"
struct P { seq: u32, heads: u32, head_dim: u32, scale: f32, block_size: u32, head_offset: u32, kv_heads: u32, _pad: u32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read_write> lse: array<f32>;
@group(0) @binding(5) var<uniform> p: P;

const BR: u32 = 16u;
const BC: u32 = 64u;
const DIM: u32 = 48u;
const PAD: u32 = 52u;
const LANES: u32 = 256u;

var<workgroup> sK: array<f32, 3328>;
var<workgroup> sV: array<f32, 3328>;
var<workgroup> sP: array<f32, 1024>;

fn half_max(v: f32) -> f32 {
    var r = v;
    r = max(r, subgroupShuffleXor(r, 1u));
    r = max(r, subgroupShuffleXor(r, 2u));
    r = max(r, subgroupShuffleXor(r, 4u));
    r = max(r, subgroupShuffleXor(r, 8u));
    return r;
}

fn half_sum(v: f32) -> f32 {
    var r = v;
    r = r + subgroupShuffleXor(r, 1u);
    r = r + subgroupShuffleXor(r, 2u);
    r = r + subgroupShuffleXor(r, 4u);
    r = r + subgroupShuffleXor(r, 8u);
    return r;
}

@compute @workgroup_size(LANES, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let q0 = wid.x * BR;
    let h = wid.y;
    if (q0 >= p.seq || h >= p.heads) { return; }

    let lane = lid.x;
    let row_local = lane / 16u;
    let half = lane % 16u;
    let t = q0 + row_local;
    let q1 = min(q0 + BR - 1u, p.seq - 1u);
    let base = (t * p.heads + h) * DIM;
    let kh = h / (p.heads / p.kv_heads);

    var qreg: array<f32, 48>;
    if (t < p.seq) {
        for (var d = 0u; d < DIM; d = d + 1u) {
            qreg[d] = q[base + d];
        }
    } else {
        for (var d = 0u; d < DIM; d = d + 1u) {
            qreg[d] = 0.0;
        }
    }

    var m_run = -1.0e30;
    var l_run = 0.0;
    var o0 = 0.0;
    var o1 = 0.0;
    var o2 = 0.0;
    let d0 = half * 3u;
    let d1 = d0 + 1u;
    let d2 = d0 + 2u;
    let key_local = half * 4u;

    var k0 = 0u;
    loop {
        if (k0 > q1) { break; }
        let k1 = k0 + BC - 1u;
        let full = k1 <= q0;

        // Stage this K/V tile into padded shared memory with coalesced flat
        // loads; out-of-range keys are zero-filled so the full tile loop can
        // run without per-key branches.
        for (var i = lane; i < BC * DIM; i = i + LANES) {
            let j = i / DIM;
            let d = i - j * DIM;
            let key = k0 + j;
            var kv = 0.0;
            var vv = 0.0;
            if (key < p.seq) {
                let g = (key * p.kv_heads + kh) * p.head_dim + d;
                kv = k[g];
                vv = v[g];
            }
            sK[j * PAD + d] = kv;
            sV[j * PAD + d] = vv;
        }
        workgroupBarrier();

        // Scores: each lane owns 4 keys of its row; dot against the shared K
        // tile using the row's Q copy held in registers.
        var dot0 = 0.0;
        var dot1 = 0.0;
        var dot2 = 0.0;
        var dot3 = 0.0;
        for (var d = 0u; d < DIM; d = d + 1u) {
            let qv = qreg[d];
            dot0 = dot0 + qv * sK[(key_local + 0u) * PAD + d];
            dot1 = dot1 + qv * sK[(key_local + 1u) * PAD + d];
            dot2 = dot2 + qv * sK[(key_local + 2u) * PAD + d];
            dot3 = dot3 + qv * sK[(key_local + 3u) * PAD + d];
        }
        let gkey = k0 + key_local;
        var s0 = -1.0e30;
        var s1 = -1.0e30;
        var s2 = -1.0e30;
        var s3 = -1.0e30;
        if (full || gkey + 0u <= t) { s0 = dot0 * p.scale; }
        if (full || gkey + 1u <= t) { s1 = dot1 * p.scale; }
        if (full || gkey + 2u <= t) { s2 = dot2 * p.scale; }
        if (full || gkey + 3u <= t) { s3 = dot3 * p.scale; }

        let lmax = max(max(s0, s1), max(s2, s3));
        let rmax = half_max(lmax);
        let m_new = max(m_run, rmax);
        let alpha = exp(m_run - m_new);

        var e0 = 0.0;
        var e1 = 0.0;
        var e2 = 0.0;
        var e3 = 0.0;
        if (full || gkey + 0u <= t) { e0 = exp(s0 - m_new); }
        if (full || gkey + 1u <= t) { e1 = exp(s1 - m_new); }
        if (full || gkey + 2u <= t) { e2 = exp(s2 - m_new); }
        if (full || gkey + 3u <= t) { e3 = exp(s3 - m_new); }
        let lsum = half_sum(e0 + e1 + e2 + e3);
        l_run = l_run * alpha + lsum;
        m_run = m_new;

        let prow = row_local * BC + key_local;
        sP[prow + 0u] = e0;
        sP[prow + 1u] = e1;
        sP[prow + 2u] = e2;
        sP[prow + 3u] = e3;
        workgroupBarrier();

        // P*V: each lane owns 3 output dims for its row and walks all 64 keys.
        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        let srow = row_local * BC;
        for (var j = 0u; j < BC; j = j + 1u) {
            let pv = sP[srow + j];
            a0 = a0 + pv * sV[j * PAD + d0];
            a1 = a1 + pv * sV[j * PAD + d1];
            a2 = a2 + pv * sV[j * PAD + d2];
        }
        o0 = o0 * alpha + a0;
        o1 = o1 * alpha + a1;
        o2 = o2 * alpha + a2;
        workgroupBarrier();

        k0 = k0 + BC;
    }

    if (t < p.seq) {
        let inv = 1.0 / l_run;
        out[base + d0] = o0 * inv;
        out[base + d1] = o1 * inv;
        out[base + d2] = o2 * inv;
        if (half == 0u) {
            lse[h * p.seq + t] = m_run + log(l_run);
        }
    }
}
"#;

// f16 variant of ATTENTION_FWD_TILED: storage buffers for q/k/v/out (and dq/dk/dv where
// present) are f16; accumulators stay f32 via f32(x) conversions in the
// kernel body. Selected only when FERRISRES_ATTN_F16=1 and SHADER_F16 is
// available.
const ATTENTION_FWD_TILED_F16: &str = r#"
enable f16;
struct P { seq: u32, heads: u32, head_dim: u32, scale: f32, block_size: u32, head_offset: u32, kv_heads: u32, _pad: u32 }
@group(0) @binding(0) var<storage, read> q: array<f16>;
@group(0) @binding(1) var<storage, read> k: array<f16>;
@group(0) @binding(2) var<storage, read> v: array<f16>;
@group(0) @binding(3) var<storage, read_write> out: array<f16>;
@group(0) @binding(4) var<storage, read_write> lse: array<f32>;
@group(0) @binding(5) var<uniform> p: P;

const BR: u32 = 16u;
const BC: u32 = 64u;
const DIM: u32 = 48u;
const PAD: u32 = 52u;
const LANES: u32 = 256u;

var<workgroup> sK: array<f32, 3328>;
var<workgroup> sV: array<f32, 3328>;
var<workgroup> sP: array<f32, 1024>;

fn half_max(v: f32) -> f32 {
    var r = v;
    r = max(r, subgroupShuffleXor(r, 1u));
    r = max(r, subgroupShuffleXor(r, 2u));
    r = max(r, subgroupShuffleXor(r, 4u));
    r = max(r, subgroupShuffleXor(r, 8u));
    return r;
}

fn half_sum(v: f32) -> f32 {
    var r = v;
    r = r + subgroupShuffleXor(r, 1u);
    r = r + subgroupShuffleXor(r, 2u);
    r = r + subgroupShuffleXor(r, 4u);
    r = r + subgroupShuffleXor(r, 8u);
    return r;
}

@compute @workgroup_size(LANES, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let q0 = wid.x * BR;
    let h = wid.y;
    if (q0 >= p.seq || h >= p.heads) { return; }

    let lane = lid.x;
    let row_local = lane / 16u;
    let half = lane % 16u;
    let t = q0 + row_local;
    let q1 = min(q0 + BR - 1u, p.seq - 1u);
    let base = (t * p.heads + h) * DIM;
    let kh = h / (p.heads / p.kv_heads);

    var qreg: array<f32, 48>;
    if (t < p.seq) {
        for (var d = 0u; d < DIM; d = d + 1u) {
            qreg[d] = f32(q[base + d]);
        }
    } else {
        for (var d = 0u; d < DIM; d = d + 1u) {
            qreg[d] = 0.0;
        }
    }

    var m_run = -1.0e30;
    var l_run = 0.0;
    var o0 = 0.0;
    var o1 = 0.0;
    var o2 = 0.0;
    let d0 = half * 3u;
    let d1 = d0 + 1u;
    let d2 = d0 + 2u;
    let key_local = half * 4u;

    var k0 = 0u;
    loop {
        if (k0 > q1) { break; }
        let k1 = k0 + BC - 1u;
        let full = k1 <= q0;

        // Stage this K/V tile into padded shared memory with coalesced flat
        // loads; out-of-range keys are zero-filled so the full tile loop can
        // run without per-key branches.
        for (var i = lane; i < BC * DIM; i = i + LANES) {
            let j = i / DIM;
            let d = i - j * DIM;
            let key = k0 + j;
            var kv = 0.0;
            var vv = 0.0;
            if (key < p.seq) {
                let g = (key * p.kv_heads + kh) * p.head_dim + d;
                kv = f32(k[g]);
                vv = f32(v[g]);
            }
            sK[j * PAD + d] = kv;
            sV[j * PAD + d] = vv;
        }
        workgroupBarrier();

        // Scores: each lane owns 4 keys of its row; dot against the shared K
        // tile using the row's Q copy held in registers.
        var dot0 = 0.0;
        var dot1 = 0.0;
        var dot2 = 0.0;
        var dot3 = 0.0;
        for (var d = 0u; d < DIM; d = d + 1u) {
            let qv = qreg[d];
            dot0 = dot0 + qv * sK[(key_local + 0u) * PAD + d];
            dot1 = dot1 + qv * sK[(key_local + 1u) * PAD + d];
            dot2 = dot2 + qv * sK[(key_local + 2u) * PAD + d];
            dot3 = dot3 + qv * sK[(key_local + 3u) * PAD + d];
        }
        let gkey = k0 + key_local;
        var s0 = -1.0e30;
        var s1 = -1.0e30;
        var s2 = -1.0e30;
        var s3 = -1.0e30;
        if (full || gkey + 0u <= t) { s0 = dot0 * p.scale; }
        if (full || gkey + 1u <= t) { s1 = dot1 * p.scale; }
        if (full || gkey + 2u <= t) { s2 = dot2 * p.scale; }
        if (full || gkey + 3u <= t) { s3 = dot3 * p.scale; }

        let lmax = max(max(s0, s1), max(s2, s3));
        let rmax = half_max(lmax);
        let m_new = max(m_run, rmax);
        let alpha = exp(m_run - m_new);

        var e0 = 0.0;
        var e1 = 0.0;
        var e2 = 0.0;
        var e3 = 0.0;
        if (full || gkey + 0u <= t) { e0 = exp(s0 - m_new); }
        if (full || gkey + 1u <= t) { e1 = exp(s1 - m_new); }
        if (full || gkey + 2u <= t) { e2 = exp(s2 - m_new); }
        if (full || gkey + 3u <= t) { e3 = exp(s3 - m_new); }
        let lsum = half_sum(e0 + e1 + e2 + e3);
        l_run = l_run * alpha + lsum;
        m_run = m_new;

        let prow = row_local * BC + key_local;
        sP[prow + 0u] = e0;
        sP[prow + 1u] = e1;
        sP[prow + 2u] = e2;
        sP[prow + 3u] = e3;
        workgroupBarrier();

        // P*V: each lane owns 3 output dims for its row and walks all 64 keys.
        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        let srow = row_local * BC;
        for (var j = 0u; j < BC; j = j + 1u) {
            let pv = sP[srow + j];
            a0 = a0 + pv * sV[j * PAD + d0];
            a1 = a1 + pv * sV[j * PAD + d1];
            a2 = a2 + pv * sV[j * PAD + d2];
        }
        o0 = o0 * alpha + a0;
        o1 = o1 * alpha + a1;
        o2 = o2 * alpha + a2;
        workgroupBarrier();

        k0 = k0 + BC;
    }

    if (t < p.seq) {
        let inv = 1.0 / l_run;
        out[base + d0] = f16(o0 * inv);
        out[base + d1] = f16(o1 * inv);
        out[base + d2] = f16(o2 * inv);
        if (half == 0u) {
            lse[h * p.seq + t] = m_run + log(l_run);
        }
    }
}
"#;

// The backward pass recomputes the row instead of reading a stored score
// matrix: same tile structure as the forward kernel, and it still writes the
// probabilities and d(score) the dk/dv kernel transposes over.
const ATTENTION_BWD_A: &str = r#"
struct P { seq: u32, heads: u32, head_dim: u32, scale: f32, block_size: u32, head_offset: u32, kv_heads: u32, _pad: u32 }
@group(0) @binding(0) var<storage, read> dout: array<f32>;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> dq: array<f32>;
@group(0) @binding(5) var<storage, read_write> probs: array<f32>;
@group(0) @binding(6) var<storage, read_write> ds: array<f32>;
@group(0) @binding(7) var<uniform> p: P;

var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wid.x;
    let hl = wid.y;
    let h = hl + p.head_offset;
    let lane = lid.x;
    if (t >= p.seq || h >= p.heads) { return; }
    let dim = p.head_dim;
    let base = (t * p.heads + h) * p.head_dim;
    let kh = h / (p.heads / p.kv_heads);
    let row = (hl * p.seq + t) * p.seq;

    var k0 = 0u;
    if (p.block_size > 0u) { k0 = (t / p.block_size) * p.block_size; }
    var m_run = -1.0e30;
    var s_run = 0.0;
    loop {
        if (k0 > t) { break; }
        let s = k0 + lane;
        var score = -1.0e30;
        if (allowed(s, t)) {
            let kb = (s * p.kv_heads + kh) * p.head_dim;
            var acc = 0.0;
            for (var d = 0u; d < dim; d = d + 1u) { acc = acc + q[base + d] * k[kb + d]; }
            score = acc * p.scale;
        }
        red[lane] = score;
        workgroupBarrier();
        var stride = 32u;
        while (stride > 0u) {
            if (lane < stride) { red[lane] = max(red[lane], red[lane + stride]); }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let mt = red[0];
        workgroupBarrier();
        var e = 0.0;
        if (allowed(s, t)) { e = exp(score - mt); }
        red[lane] = e;
        workgroupBarrier();
        stride = 32u;
        while (stride > 0u) {
            if (lane < stride) { red[lane] = red[lane] + red[lane + stride]; }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let st = red[0];
        workgroupBarrier();
        let nm = max(m_run, mt);
        s_run = s_run * exp(m_run - nm) + st * exp(mt - nm);
        m_run = nm;
        k0 = k0 + 64u;
    }
    let inv = 1.0 / s_run;

    // Recompute the probabilities, and dp[s] = dout[t] . v[s] in the same
    // pass. weighted = sum_s p[s] * dp[s] accumulates while the keys go by.
    var weighted_run = 0.0;
    var j0 = 0u;
    if (p.block_size > 0u) { j0 = (t / p.block_size) * p.block_size; }
    loop {
        if (j0 > t) { break; }
        let s = j0 + lane;
        if (allowed(s, t)) {
            let kb = (s * p.kv_heads + kh) * p.head_dim;
            var dot = 0.0;
            var dp = 0.0;
            for (var d = 0u; d < dim; d = d + 1u) {
                dot = dot + q[base + d] * k[kb + d];
                dp = dp + dout[base + d] * v[kb + d];
            }
            let pv = exp(dot * p.scale - m_run) * inv;
            probs[row + s] = pv;
            ds[row + s] = dp;
            weighted_run = weighted_run + pv * dp;
        }
        j0 = j0 + 64u;
    }
    red[lane] = weighted_run;
    workgroupBarrier();
    var stride = 32u;
    while (stride > 0u) {
        if (lane < stride) { red[lane] = red[lane] + red[lane + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let w = red[0];
    workgroupBarrier();

    // ds[s] = p[s] * (dp[s] - weighted), then dq from the finished row.
    var s0 = 0u;
    if (p.block_size > 0u) { s0 = (t / p.block_size) * p.block_size; }
    loop {
        if (s0 > t) { break; }
        let s = s0 + lane;
        if (allowed(s, t)) {
            ds[row + s] = probs[row + s] * (ds[row + s] - w);
        }
        s0 = s0 + 64u;
    }
    storageBarrier();

    for (var d0 = lane; d0 < dim; d0 = d0 + 64u) {
        var acc = 0.0;
        for (var s = 0u; s <= t; s = s + 1u) {
            if (allowed(s, t)) {
                let kb = (s * p.kv_heads + kh) * p.head_dim;
                acc = acc + ds[row + s] * p.scale * k[kb + d0];
            }
        }
        dq[base + d0] = dq[base + d0] + acc;
    }
}

fn allowed(s: u32, t: u32) -> bool {
    if (s > t) { return false; }
    if (p.block_size > 0u) { return (s / p.block_size) == (t / p.block_size); }
    return true;
}
"#;

// Subgroup-optimised backward-A.
//
// Same two roles as the scalar kernel (row softmax/probabilities and dq), but:
//  * the row max/normaliser and the `weighted` reduction use subgroup
//    reductions instead of a 6-barrier shared-memory tree;
//  * the first pass stores the scaled QK score into `probs` instead of throwing
//    it away, so the second pass reads one float per key instead of re-reading
//    the full Q and K rows and recomputing the dot (the buffer is scratch and
//    is overwritten with the probabilities in pass 2 before `bwd_b` reads it);
//  * the final dq read waits on a workgroup barrier, not a storage barrier: the
//    `ds` row is written and consumed by this same workgroup.
const ATTENTION_BWD_A_SUBGROUP: &str = r#"
struct P { seq: u32, heads: u32, head_dim: u32, scale: f32, block_size: u32, head_offset: u32, kv_heads: u32, _pad: u32 }
@group(0) @binding(0) var<storage, read> dout: array<f32>;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> dq: array<f32>;
@group(0) @binding(5) var<storage, read_write> probs: array<f32>;
@group(0) @binding(6) var<storage, read_write> ds: array<f32>;
@group(0) @binding(7) var<uniform> p: P;

const WG: u32 = 64u;

var<workgroup> red: array<f32, WG>;
var<workgroup> qs: array<f32, 256>;
var<workgroup> douts: array<f32, 256>;

fn reduce_max(x: f32, sg_id: u32, sg_lane: u32, n_sg: u32) -> f32 {
    let local = subgroupMax(x);
    if (sg_lane == 0u) { red[sg_id] = local; }
    workgroupBarrier();
    var m = red[0];
    for (var i = 1u; i < n_sg; i = i + 1u) { m = max(m, red[i]); }
    workgroupBarrier();
    return m;
}

fn reduce_sum(x: f32, sg_id: u32, sg_lane: u32, n_sg: u32) -> f32 {
    let local = subgroupAdd(x);
    if (sg_lane == 0u) { red[sg_id] = local; }
    workgroupBarrier();
    var s = red[0];
    for (var i = 1u; i < n_sg; i = i + 1u) { s = s + red[i]; }
    workgroupBarrier();
    return s;
}

fn allowed(s: u32, t: u32) -> bool {
    if (s > t) { return false; }
    if (p.block_size > 0u) { return (s / p.block_size) == (t / p.block_size); }
    return true;
}

@compute @workgroup_size(WG, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(num_subgroups) n_sg: u32,
) {
    let t = wid.x;
    let hl = wid.y;
    let h = hl + p.head_offset;
    let lane = lid.x;
    if (t >= p.seq || h >= p.heads) { return; }
    let dim = p.head_dim;
    let base = (t * p.heads + h) * p.head_dim;
    let kh = h / (p.heads / p.kv_heads);
    let row = (hl * p.seq + t) * p.seq;

    // Q and dout are constant for the whole workgroup; stage them once so the
    // per-tile loops read shared memory instead of the full rows from global.
    for (var d = lane; d < dim; d = d + WG) {
        qs[d] = q[base + d];
        douts[d] = dout[base + d];
    }
    workgroupBarrier();

    // Pass 1: running max / normaliser; keep the scaled score in prob's slot.
    var k0 = 0u;
    if (p.block_size > 0u) { k0 = (t / p.block_size) * p.block_size; }
    var m_run = -1.0e30;
    var s_run = 0.0;
    loop {
        if (k0 > t) { break; }
        let s = k0 + lane;
        var score = -1.0e30;
        if (allowed(s, t)) {
            let kb = (s * p.kv_heads + kh) * p.head_dim;
            var acc = 0.0;
            for (var d = 0u; d < dim; d = d + 1u) { acc = acc + qs[d] * k[kb + d]; }
            score = acc * p.scale;
            probs[row + s] = score;
        }
        let mt = reduce_max(score, sg_id, sg_lane, n_sg);
        var e = 0.0;
        if (allowed(s, t)) { e = exp(score - mt); }
        let st = reduce_sum(e, sg_id, sg_lane, n_sg);
        let nm = max(m_run, mt);
        s_run = s_run * exp(m_run - nm) + st * exp(mt - nm);
        m_run = nm;
        k0 = k0 + WG;
    }
    let inv = 1.0 / s_run;

    // Pass 2: probability and dp from the retained score; weighted reduction.
    var weighted_run = 0.0;
    var j0 = 0u;
    if (p.block_size > 0u) { j0 = (t / p.block_size) * p.block_size; }
    loop {
        if (j0 > t) { break; }
        let s = j0 + lane;
        if (allowed(s, t)) {
            let kb = (s * p.kv_heads + kh) * p.head_dim;
            var dp = 0.0;
            for (var d = 0u; d < dim; d = d + 1u) {
                dp = dp + douts[d] * v[kb + d];
            }
            let pv = exp(probs[row + s] - m_run) * inv;
            probs[row + s] = pv;
            ds[row + s] = dp;
            weighted_run = weighted_run + pv * dp;
        }
        j0 = j0 + WG;
    }
    let w = reduce_sum(weighted_run, sg_id, sg_lane, n_sg);

    // ds[s] = p[s] * (dp[s] - weighted).
    var s0 = 0u;
    if (p.block_size > 0u) { s0 = (t / p.block_size) * p.block_size; }
    loop {
        if (s0 > t) { break; }
        let s = s0 + lane;
        if (allowed(s, t)) {
            ds[row + s] = probs[row + s] * (ds[row + s] - w);
        }
        s0 = s0 + WG;
    }
    // ds is written by every lane and then read by all lanes in the dq loop,
    // so this must be a storage barrier, not a workgroup barrier.
    storageBarrier();

    for (var d0 = lane; d0 < dim; d0 = d0 + WG) {
        var acc = 0.0;
        for (var s = 0u; s <= t; s = s + 1u) {
            if (allowed(s, t)) {
                let kb = (s * p.kv_heads + kh) * p.head_dim;
                acc = acc + ds[row + s] * p.scale * k[kb + d0];
            }
        }
        dq[base + d0] = dq[base + d0] + acc;
    }
}
"#;

// Tiled backward-A using the forward's `lse` (docs/design/tiled-attention-wgsl.md
// §3.2). Same Br=16/Bc=64 tiling as the tiled forward: one workgroup per
// 16-row query block and head. The forward logsumexp replaces the recomputed
// row max/denominator pass, while P and dS are still written to the existing
// per-head scratch for the unchanged dK/dV kernel.
//
// Shared memory: sQ/sdO (16 x 52 each) + sK/sV (64 x 52 each) + sP/dS (16 x 64)
// = 37,376 bytes. Only selected when the forward was tiled (so `lse` exists),
// `SUBGROUP` is present, the device reports at least this much workgroup
// storage, `block_size == 0` and `head_dim == 48`.
const ATTENTION_BWD_A_TILED_SHARED_BYTES: u32 = (2 * 16 * 52 + 2 * 64 * 52 + 16 * 64) * 4;

const ATTENTION_BWD_A_TILED: &str = r#"
struct P { seq: u32, heads: u32, head_dim: u32, scale: f32, block_size: u32, head_offset: u32, kv_heads: u32, _pad: u32 }
@group(0) @binding(0) var<storage, read> dout: array<f32>;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> dq: array<f32>;
@group(0) @binding(5) var<storage, read_write> probs: array<f32>;
@group(0) @binding(6) var<storage, read_write> ds: array<f32>;
@group(0) @binding(7) var<storage, read> lse: array<f32>;
@group(0) @binding(8) var<storage, read> out: array<f32>;
@group(0) @binding(9) var<uniform> p: P;

const BR: u32 = 16u;
const BC: u32 = 64u;
const DIM: u32 = 48u;
const PAD: u32 = 52u;
const LANES: u32 = 256u;

var<workgroup> sQ: array<f32, 832>;
var<workgroup> sdO: array<f32, 832>;
var<workgroup> sK: array<f32, 3328>;
var<workgroup> sV: array<f32, 3328>;
var<workgroup> sP: array<f32, 1024>;

fn half_sum(v: f32) -> f32 {
    var r = v;
    r = r + subgroupShuffleXor(r, 1u);
    r = r + subgroupShuffleXor(r, 2u);
    r = r + subgroupShuffleXor(r, 4u);
    r = r + subgroupShuffleXor(r, 8u);
    return r;
}

@compute @workgroup_size(LANES, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let q0 = wid.x * BR;
    let hl = wid.y;
    let h = hl + p.head_offset;
    let kh = h / (p.heads / p.kv_heads);
    if (q0 >= p.seq || h >= p.heads) { return; }

    let lane = lid.x;
    let row_local = lane / 16u;
    let half = lane % 16u;
    let t = q0 + row_local;
    let valid_row = t < p.seq;
    let q1 = min(q0 + BR - 1u, p.seq - 1u);

    // Stage the Q and dO tiles once; every lane reads its row's copy while
    // walking each K/V tile.
    for (var i = lane; i < BR * DIM; i = i + LANES) {
        let r = i / DIM;
        let d = i - r * DIM;
        let tt = q0 + r;
        var qv = 0.0;
        var dv = 0.0;
        if (tt < p.seq) {
            let idx = (tt * p.heads + h) * DIM + d;
            qv = q[idx];
            dv = dout[idx];
        }
        sQ[r * PAD + d] = qv;
        sdO[r * PAD + d] = dv;
    }
    var lse_row = 0.0;
    if (valid_row) { lse_row = lse[h * p.seq + t]; }
    workgroupBarrier();

    let d0 = half * 3u;
    let d1 = d0 + 1u;
    let d2 = d0 + 2u;
    let key_local = half * 4u;
    let qrow = row_local * PAD;
    // Delta = rowsum(dO * O) = sum_s P * dP. Using the forward output avoids a
    // first pass over the key tiles; each lane owns 3 dims, so the 16-lane
    // half-sum covers all 48.
    var delta_partial = 0.0;
    if (valid_row) {
        let ob = (t * p.heads + h) * p.head_dim;
        delta_partial = sdO[qrow + d0] * out[ob + d0]
            + sdO[qrow + d1] * out[ob + d1]
            + sdO[qrow + d2] * out[ob + d2];
    }
    let delta = half_sum(delta_partial);
    var dq0 = 0.0;
    var dq1 = 0.0;
    var dq2 = 0.0;

    var k0 = 0u;
    loop {
        if (k0 > q1) { break; }

        for (var i = lane; i < BC * DIM; i = i + LANES) {
            let j = i / DIM;
            let d = i - j * DIM;
            let key = k0 + j;
            var kv = 0.0;
            var vv = 0.0;
            if (key < p.seq) {
                let g = (key * p.kv_heads + kh) * DIM + d;
                kv = k[g];
                vv = v[g];
            }
            sK[j * PAD + d] = kv;
            sV[j * PAD + d] = vv;
        }
        workgroupBarrier();

        // S = Q K^T * scale and dP = dO V^T for this lane's 4 keys.
        var dot0 = 0.0;
        var dot1 = 0.0;
        var dot2 = 0.0;
        var dot3 = 0.0;
        var dp0 = 0.0;
        var dp1 = 0.0;
        var dp2 = 0.0;
        var dp3 = 0.0;
        let kbase = key_local * PAD;
        for (var d = 0u; d < DIM; d = d + 1u) {
            let qv = sQ[qrow + d];
            let dv = sdO[qrow + d];
            let k0v = sK[kbase + d];
            let k1v = sK[kbase + PAD + d];
            let k2v = sK[kbase + 2u * PAD + d];
            let k3v = sK[kbase + 3u * PAD + d];
            let v0v = sV[kbase + d];
            let v1v = sV[kbase + PAD + d];
            let v2v = sV[kbase + 2u * PAD + d];
            let v3v = sV[kbase + 3u * PAD + d];
            dot0 = dot0 + qv * k0v;
            dot1 = dot1 + qv * k1v;
            dot2 = dot2 + qv * k2v;
            dot3 = dot3 + qv * k3v;
            dp0 = dp0 + dv * v0v;
            dp1 = dp1 + dv * v1v;
            dp2 = dp2 + dv * v2v;
            dp3 = dp3 + dv * v3v;
        }

        let gkey = k0 + key_local;
        var p0 = 0.0;
        var p1 = 0.0;
        var p2 = 0.0;
        var p3 = 0.0;
        if (valid_row) {
            if (gkey + 0u <= t) { p0 = exp(dot0 * p.scale - lse_row); }
            if (gkey + 1u <= t) { p1 = exp(dot1 * p.scale - lse_row); }
            if (gkey + 2u <= t) { p2 = exp(dot2 * p.scale - lse_row); }
            if (gkey + 3u <= t) { p3 = exp(dot3 * p.scale - lse_row); }
        }

        let ds0 = p0 * (dp0 - delta);
        let ds1 = p1 * (dp1 - delta);
        let ds2 = p2 * (dp2 - delta);
        let ds3 = p3 * (dp3 - delta);

        let prow = row_local * BC + key_local;
        sP[prow + 0u] = ds0;
        sP[prow + 1u] = ds1;
        sP[prow + 2u] = ds2;
        sP[prow + 3u] = ds3;

        if (valid_row) {
            let row = (hl * p.seq + t) * p.seq;
            if (gkey + 0u < p.seq && gkey + 0u <= t) {
                probs[row + gkey + 0u] = p0;
                ds[row + gkey + 0u] = ds0;
            }
            if (gkey + 1u < p.seq && gkey + 1u <= t) {
                probs[row + gkey + 1u] = p1;
                ds[row + gkey + 1u] = ds1;
            }
            if (gkey + 2u < p.seq && gkey + 2u <= t) {
                probs[row + gkey + 2u] = p2;
                ds[row + gkey + 2u] = ds2;
            }
            if (gkey + 3u < p.seq && gkey + 3u <= t) {
                probs[row + gkey + 3u] = p3;
                ds[row + gkey + 3u] = ds3;
            }
        }
        workgroupBarrier();

        // dQ += scale * dS * K. Each lane owns 3 of the 48 output dims.
        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        let srow = row_local * BC;
        for (var j = 0u; j < BC; j = j + 1u) {
            let dsv = sP[srow + j];
            a0 = a0 + dsv * sK[j * PAD + d0];
            a1 = a1 + dsv * sK[j * PAD + d1];
            a2 = a2 + dsv * sK[j * PAD + d2];
        }
        dq0 = dq0 + a0;
        dq1 = dq1 + a1;
        dq2 = dq2 + a2;
        workgroupBarrier();

        k0 = k0 + BC;
    }

    if (valid_row) {
        let base = (t * p.heads + h) * p.head_dim;
        dq[base + d0] = dq[base + d0] + dq0 * p.scale;
        dq[base + d1] = dq[base + d1] + dq1 * p.scale;
        dq[base + d2] = dq[base + d2] + dq2 * p.scale;
    }
}
"#;

// f16 variant of ATTENTION_BWD_A_TILED: storage buffers for q/k/v/out (and dq/dk/dv where
// present) are f16; accumulators stay f32 via f32(x) conversions in the
// kernel body. Selected only when FERRISRES_ATTN_F16=1 and SHADER_F16 is
// available.
const ATTENTION_BWD_A_TILED_F16: &str = r#"
enable f16;
struct P { seq: u32, heads: u32, head_dim: u32, scale: f32, block_size: u32, head_offset: u32, kv_heads: u32, _pad: u32 }
@group(0) @binding(0) var<storage, read> dout: array<f32>;
@group(0) @binding(1) var<storage, read> q: array<f16>;
@group(0) @binding(2) var<storage, read> k: array<f16>;
@group(0) @binding(3) var<storage, read> v: array<f16>;
@group(0) @binding(4) var<storage, read_write> dq: array<f16>;
@group(0) @binding(5) var<storage, read_write> probs: array<f32>;
@group(0) @binding(6) var<storage, read_write> ds: array<f32>;
@group(0) @binding(7) var<storage, read> lse: array<f32>;
@group(0) @binding(8) var<storage, read> out: array<f16>;
@group(0) @binding(9) var<uniform> p: P;

const BR: u32 = 16u;
const BC: u32 = 64u;
const DIM: u32 = 48u;
const PAD: u32 = 52u;
const LANES: u32 = 256u;

var<workgroup> sQ: array<f32, 832>;
var<workgroup> sdO: array<f32, 832>;
var<workgroup> sK: array<f32, 3328>;
var<workgroup> sV: array<f32, 3328>;
var<workgroup> sP: array<f32, 1024>;

fn half_sum(v: f32) -> f32 {
    var r = v;
    r = r + subgroupShuffleXor(r, 1u);
    r = r + subgroupShuffleXor(r, 2u);
    r = r + subgroupShuffleXor(r, 4u);
    r = r + subgroupShuffleXor(r, 8u);
    return r;
}

@compute @workgroup_size(LANES, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let q0 = wid.x * BR;
    let hl = wid.y;
    let h = hl + p.head_offset;
    let kh = h / (p.heads / p.kv_heads);
    if (q0 >= p.seq || h >= p.heads) { return; }

    let lane = lid.x;
    let row_local = lane / 16u;
    let half = lane % 16u;
    let t = q0 + row_local;
    let valid_row = t < p.seq;
    let q1 = min(q0 + BR - 1u, p.seq - 1u);

    // Stage the Q and dO tiles once; every lane reads its row's copy while
    // walking each K/V tile.
    for (var i = lane; i < BR * DIM; i = i + LANES) {
        let r = i / DIM;
        let d = i - r * DIM;
        let tt = q0 + r;
        var qv = 0.0;
        var dv = 0.0;
        if (tt < p.seq) {
            let idx = (tt * p.heads + h) * DIM + d;
            qv = f32(q[idx]);
            dv = f32(dout[idx]);
        }
        sQ[r * PAD + d] = qv;
        sdO[r * PAD + d] = dv;
    }
    var lse_row = 0.0;
    if (valid_row) { lse_row = lse[h * p.seq + t]; }
    workgroupBarrier();

    let d0 = half * 3u;
    let d1 = d0 + 1u;
    let d2 = d0 + 2u;
    let key_local = half * 4u;
    let qrow = row_local * PAD;
    // Delta = rowsum(dO * O) = sum_s P * dP. Using the forward output avoids a
    // first pass over the key tiles; each lane owns 3 dims, so the 16-lane
    // half-sum covers all 48.
    var delta_partial = 0.0;
    if (valid_row) {
        let ob = (t * p.heads + h) * p.head_dim;
        delta_partial = sdO[qrow + d0] * f32(out[ob + d0])
            + sdO[qrow + d1] * f32(out[ob + d1])
            + sdO[qrow + d2] * f32(out[ob + d2]);
    }
    let delta = half_sum(delta_partial);
    var dq0 = 0.0;
    var dq1 = 0.0;
    var dq2 = 0.0;

    var k0 = 0u;
    loop {
        if (k0 > q1) { break; }

        for (var i = lane; i < BC * DIM; i = i + LANES) {
            let j = i / DIM;
            let d = i - j * DIM;
            let key = k0 + j;
            var kv = 0.0;
            var vv = 0.0;
            if (key < p.seq) {
                let g = (key * p.kv_heads + kh) * DIM + d;
                kv = f32(k[g]);
                vv = f32(v[g]);
            }
            sK[j * PAD + d] = kv;
            sV[j * PAD + d] = vv;
        }
        workgroupBarrier();

        // S = Q K^T * scale and dP = dO V^T for this lane's 4 keys.
        var dot0 = 0.0;
        var dot1 = 0.0;
        var dot2 = 0.0;
        var dot3 = 0.0;
        var dp0 = 0.0;
        var dp1 = 0.0;
        var dp2 = 0.0;
        var dp3 = 0.0;
        let kbase = key_local * PAD;
        for (var d = 0u; d < DIM; d = d + 1u) {
            let qv = sQ[qrow + d];
            let dv = sdO[qrow + d];
            let k0v = sK[kbase + d];
            let k1v = sK[kbase + PAD + d];
            let k2v = sK[kbase + 2u * PAD + d];
            let k3v = sK[kbase + 3u * PAD + d];
            let v0v = sV[kbase + d];
            let v1v = sV[kbase + PAD + d];
            let v2v = sV[kbase + 2u * PAD + d];
            let v3v = sV[kbase + 3u * PAD + d];
            dot0 = dot0 + qv * k0v;
            dot1 = dot1 + qv * k1v;
            dot2 = dot2 + qv * k2v;
            dot3 = dot3 + qv * k3v;
            dp0 = dp0 + dv * v0v;
            dp1 = dp1 + dv * v1v;
            dp2 = dp2 + dv * v2v;
            dp3 = dp3 + dv * v3v;
        }

        let gkey = k0 + key_local;
        var p0 = 0.0;
        var p1 = 0.0;
        var p2 = 0.0;
        var p3 = 0.0;
        if (valid_row) {
            if (gkey + 0u <= t) { p0 = exp(dot0 * p.scale - lse_row); }
            if (gkey + 1u <= t) { p1 = exp(dot1 * p.scale - lse_row); }
            if (gkey + 2u <= t) { p2 = exp(dot2 * p.scale - lse_row); }
            if (gkey + 3u <= t) { p3 = exp(dot3 * p.scale - lse_row); }
        }

        let ds0 = p0 * (dp0 - delta);
        let ds1 = p1 * (dp1 - delta);
        let ds2 = p2 * (dp2 - delta);
        let ds3 = p3 * (dp3 - delta);

        let prow = row_local * BC + key_local;
        sP[prow + 0u] = ds0;
        sP[prow + 1u] = ds1;
        sP[prow + 2u] = ds2;
        sP[prow + 3u] = ds3;

        if (valid_row) {
            let row = (hl * p.seq + t) * p.seq;
            if (gkey + 0u < p.seq && gkey + 0u <= t) {
                probs[row + gkey + 0u] = p0;
                ds[row + gkey + 0u] = ds0;
            }
            if (gkey + 1u < p.seq && gkey + 1u <= t) {
                probs[row + gkey + 1u] = p1;
                ds[row + gkey + 1u] = ds1;
            }
            if (gkey + 2u < p.seq && gkey + 2u <= t) {
                probs[row + gkey + 2u] = p2;
                ds[row + gkey + 2u] = ds2;
            }
            if (gkey + 3u < p.seq && gkey + 3u <= t) {
                probs[row + gkey + 3u] = p3;
                ds[row + gkey + 3u] = ds3;
            }
        }
        workgroupBarrier();

        // dQ += scale * dS * K. Each lane owns 3 of the 48 output dims.
        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        let srow = row_local * BC;
        for (var j = 0u; j < BC; j = j + 1u) {
            let dsv = sP[srow + j];
            a0 = a0 + dsv * sK[j * PAD + d0];
            a1 = a1 + dsv * sK[j * PAD + d1];
            a2 = a2 + dsv * sK[j * PAD + d2];
        }
        dq0 = dq0 + a0;
        dq1 = dq1 + a1;
        dq2 = dq2 + a2;
        workgroupBarrier();

        k0 = k0 + BC;
    }

    if (valid_row) {
        let base = (t * p.heads + h) * p.head_dim;
        dq[base + d0] = dq[base + d0] + f16(dq0 * p.scale);
        dq[base + d1] = dq[base + d1] + f16(dq1 * p.scale);
        dq[base + d2] = dq[base + d2] + f16(dq2 * p.scale);
    }
}
"#;

// Stage 3: tiled dK/dV, key-block outer (docs/design/tiled-attention-wgsl.md
// §3.3). One workgroup owns a 64-key block for one head and loops over causal
// 16-row query blocks, accumulating dK/dV in registers so each output element is
// written once with no atomics. It reads `probs`/`ds` written by backward-A
// (strategy A, so this kernel does not recompute S/dP), staged through shared
// memory, and stages Q/dO per query tile.
//
// Shared memory: sQ/sdO 2*16*52 + sP/sD 2*16*64 floats = 14,848 bytes.
const ATTENTION_BWD_B_TILED_SHARED_BYTES: u32 = (2 * 16 * 52 + 2 * 16 * 64) * 4;

const ATTENTION_BWD_B_TILED: &str = r#"
struct P { seq: u32, heads: u32, head_dim: u32, scale: f32, block_size: u32, head_offset: u32, kv_heads: u32, _pad: u32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> dout: array<f32>;
@group(0) @binding(2) var<storage, read> probs: array<f32>;
@group(0) @binding(3) var<storage, read> ds: array<f32>;
@group(0) @binding(4) var<storage, read_write> dk: array<f32>;
@group(0) @binding(5) var<storage, read_write> dv: array<f32>;
@group(0) @binding(6) var<uniform> p: P;

const BR: u32 = 16u;
const BC: u32 = 64u;
const DIM: u32 = 48u;
const PAD: u32 = 52u;
const LANES: u32 = 256u;

var<workgroup> sQ: array<f32, 832>;
var<workgroup> sdO: array<f32, 832>;
var<workgroup> sP: array<f32, 1024>;
var<workgroup> sD: array<f32, 1024>;

@compute @workgroup_size(LANES, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let k0 = wid.x * BC;
    let hl = wid.y;
    let h = hl + p.head_offset;
    if (k0 >= p.seq || h >= p.heads) { return; }

    let lane = lid.x;
    // Packed output mapping: 4 lanes per key, each owns 12 of the 48 dims.
    let key_local = lane / 4u;
    let dbase = (lane % 4u) * 12u;

    var dk_acc: array<f32, 12>;
    var dv_acc: array<f32, 12>;
    for (var i = 0u; i < 12u; i = i + 1u) {
        dk_acc[i] = 0.0;
        dv_acc[i] = 0.0;
    }

    // Causal attention: queries before the key block cannot see any key in it,
    // and k0 is a multiple of BR, so start at the query tile containing k0.
    var q0 = k0;
    loop {
        if (q0 >= p.seq) { break; }

        // Stage Q and dO for this 16-row query tile.
        for (var i = lane; i < BR * DIM; i = i + LANES) {
            let r = i / DIM;
            let d = i - r * DIM;
            let tt = q0 + r;
            var qv = 0.0;
            var dv = 0.0;
            if (tt < p.seq) {
                let idx = (tt * p.heads + h) * DIM + d;
                qv = q[idx];
                dv = dout[idx];
            }
            sQ[r * PAD + d] = qv;
            sdO[r * PAD + d] = dv;
        }

        // Stage the P and dS tiles from the per-chunk scratch. Non-causal and
        // out-of-range entries are zero-filled so the accumulation has no
        // per-element branches.
        for (var i = lane; i < BR * BC; i = i + LANES) {
            let r = i / BC;
            let key = i - r * BC;
            let tt = q0 + r;
            let kg = k0 + key;
            var pv = 0.0;
            var dsv = 0.0;
            if (tt < p.seq && kg < p.seq && kg <= tt) {
                let row = (hl * p.seq + tt) * p.seq;
                pv = probs[row + kg];
                dsv = ds[row + kg];
            }
            sP[r * BC + key] = pv;
            sD[r * BC + key] = dsv;
        }
        workgroupBarrier();

        // dK[s,d] += scale * sum_t dS[t,s] Q[t,d]
        // dV[s,d] +=         sum_t  P[t,s] dO[t,d]
        for (var r = 0u; r < BR; r = r + 1u) {
            let dsv = sD[r * BC + key_local];
            let pv = sP[r * BC + key_local];
            let qoff = r * PAD + dbase;
            for (var i = 0u; i < 12u; i = i + 1u) {
                dk_acc[i] = dk_acc[i] + dsv * sQ[qoff + i];
                dv_acc[i] = dv_acc[i] + pv * sdO[qoff + i];
            }
        }
        workgroupBarrier();

        q0 = q0 + BR;
    }

    let s = k0 + key_local;
    if (s < p.seq) {
        let base = (s * p.heads + h) * p.head_dim;
        for (var i = 0u; i < 12u; i = i + 1u) {
            let d = dbase + i;
            dk[base + d] = dk[base + d] + dk_acc[i] * p.scale;
            dv[base + d] = dv[base + d] + dv_acc[i];
        }
    }
}
"#;

// f16 variant of ATTENTION_BWD_B_TILED: storage buffers for q/k/v/out (and dq/dk/dv where
// present) are f16; accumulators stay f32 via f32(x) conversions in the
// kernel body. Selected only when FERRISRES_ATTN_F16=1 and SHADER_F16 is
// available.
const ATTENTION_BWD_B_TILED_F16: &str = r#"
enable f16;
struct P { seq: u32, heads: u32, head_dim: u32, scale: f32, block_size: u32, head_offset: u32, kv_heads: u32, _pad: u32 }
@group(0) @binding(0) var<storage, read> q: array<f16>;
@group(0) @binding(1) var<storage, read> dout: array<f32>;
@group(0) @binding(2) var<storage, read> probs: array<f32>;
@group(0) @binding(3) var<storage, read> ds: array<f32>;
@group(0) @binding(4) var<storage, read_write> dk: array<f16>;
@group(0) @binding(5) var<storage, read_write> dv: array<f16>;
@group(0) @binding(6) var<uniform> p: P;

const BR: u32 = 16u;
const BC: u32 = 64u;
const DIM: u32 = 48u;
const PAD: u32 = 52u;
const LANES: u32 = 256u;

var<workgroup> sQ: array<f32, 832>;
var<workgroup> sdO: array<f32, 832>;
var<workgroup> sP: array<f32, 1024>;
var<workgroup> sD: array<f32, 1024>;

@compute @workgroup_size(LANES, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let k0 = wid.x * BC;
    let hl = wid.y;
    let h = hl + p.head_offset;
    if (k0 >= p.seq || h >= p.heads) { return; }

    let lane = lid.x;
    // Packed output mapping: 4 lanes per key, each owns 12 of the 48 dims.
    let key_local = lane / 4u;
    let dbase = (lane % 4u) * 12u;

    var dk_acc: array<f32, 12>;
    var dv_acc: array<f32, 12>;
    for (var i = 0u; i < 12u; i = i + 1u) {
        dk_acc[i] = 0.0;
        dv_acc[i] = 0.0;
    }

    // Causal attention: queries before the key block cannot see any key in it,
    // and k0 is a multiple of BR, so start at the query tile containing k0.
    var q0 = k0;
    loop {
        if (q0 >= p.seq) { break; }

        // Stage Q and dO for this 16-row query tile.
        for (var i = lane; i < BR * DIM; i = i + LANES) {
            let r = i / DIM;
            let d = i - r * DIM;
            let tt = q0 + r;
            var qv = 0.0;
            var dv = 0.0;
            if (tt < p.seq) {
                let idx = (tt * p.heads + h) * DIM + d;
                qv = f32(q[idx]);
                dv = f32(dout[idx]);
            }
            sQ[r * PAD + d] = qv;
            sdO[r * PAD + d] = dv;
        }

        // Stage the P and dS tiles from the per-chunk scratch. Non-causal and
        // out-of-range entries are zero-filled so the accumulation has no
        // per-element branches.
        for (var i = lane; i < BR * BC; i = i + LANES) {
            let r = i / BC;
            let key = i - r * BC;
            let tt = q0 + r;
            let kg = k0 + key;
            var pv = 0.0;
            var dsv = 0.0;
            if (tt < p.seq && kg < p.seq && kg <= tt) {
                let row = (hl * p.seq + tt) * p.seq;
                pv = probs[row + kg];
                dsv = ds[row + kg];
            }
            sP[r * BC + key] = pv;
            sD[r * BC + key] = dsv;
        }
        workgroupBarrier();

        // dK[s,d] += scale * sum_t dS[t,s] Q[t,d]
        // dV[s,d] +=         sum_t  P[t,s] dO[t,d]
        for (var r = 0u; r < BR; r = r + 1u) {
            let dsv = sD[r * BC + key_local];
            let pv = sP[r * BC + key_local];
            let qoff = r * PAD + dbase;
            for (var i = 0u; i < 12u; i = i + 1u) {
                dk_acc[i] = dk_acc[i] + dsv * sQ[qoff + i];
                dv_acc[i] = dv_acc[i] + pv * sdO[qoff + i];
            }
        }
        workgroupBarrier();

        q0 = q0 + BR;
    }

    let s = k0 + key_local;
    if (s < p.seq) {
        let base = (s * p.heads + h) * p.head_dim;
        for (var i = 0u; i < 12u; i = i + 1u) {
            let d = dbase + i;
            dk[base + d] = dk[base + d] + f16(dk_acc[i] * p.scale);
            dv[base + d] = dv[base + d] + f16(dv_acc[i]);
        }
    }
}
"#;
const ATTENTION_CAST_F32_TO_F16: &str = r#"
enable f16;
struct P { numel: u32, _pad: u32, _pad2: u32, _pad3: u32 }
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f16>;
@group(0) @binding(2) var<uniform> p: P;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let i = gid.x;
    if (i >= p.numel) { return; }
    dst[i] = f16(src[i]);
}
"#;

const ATTENTION_CAST_F16_TO_F32: &str = r#"
enable f16;
struct P { numel: u32, _pad: u32, _pad2: u32, _pad3: u32 }
@group(0) @binding(0) var<storage, read> src: array<f16>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> p: P;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let i = gid.x;
    if (i >= p.numel) { return; }
    dst[i] = f32(src[i]);
}
"#;

const ATTENTION_BWD_B: &str = r#"
struct P { seq: u32, heads: u32, head_dim: u32, scale: f32, block_size: u32, head_offset: u32, kv_heads: u32, _pad: u32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> dout: array<f32>;
@group(0) @binding(2) var<storage, read> probs: array<f32>;
@group(0) @binding(3) var<storage, read> ds: array<f32>;
@group(0) @binding(4) var<storage, read_write> dk: array<f32>;
@group(0) @binding(5) var<storage, read_write> dv: array<f32>;
@group(0) @binding(6) var<uniform> p: P;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let s = wid.x;
    let hl = wid.y;
    let h = hl + p.head_offset;
    let lane = lid.x;
    if (s >= p.seq || h >= p.heads) { return; }
    let base = (s * p.heads + h) * p.head_dim;
    // dk[s,h,d] and dv[s,h,d] only sum over t, so every lane owns a distinct
    // d. Chunking by 64 covers head_dim 128/256; the t order is unchanged and
    // each lane still writes its own element, so no atomics are involved.
    var t_end = p.seq;
    if (p.block_size > 0u) { t_end = min(p.seq, (s / p.block_size + 1u) * p.block_size); }
    for (var d = lane; d < p.head_dim; d = d + 64u) {
        var dk_acc = 0.0;
        var dv_acc = 0.0;
        for (var t = s; t < t_end; t = t + 1u) {
            let tb = (t * p.heads + h) * p.head_dim;
            let row = (hl * p.seq + t) * p.seq;
            dk_acc = dk_acc + ds[row + s] * p.scale * q[tb + d];
            dv_acc = dv_acc + probs[row + s] * dout[tb + d];
        }
        dk[base + d] = dk[base + d] + dk_acc;
        dv[base + d] = dv[base + d] + dv_acc;
    }
}
"#;

const EMBEDDING_FWD: &str = r#"
struct P { seq: u32, vocab: u32, hidden: u32, _pad: u32, grid_x: u32, _pad2: u32, _pad3: u32, _pad4: u32 }
@group(0) @binding(0) var<storage, read> ids: array<u32>;
@group(0) @binding(1) var<storage, read> table: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let total = p.seq * p.hidden;
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    if (i >= total) { return; }
    let d = i % p.hidden;
    let t = i / p.hidden;
    out[i] = table[ids[t] * p.hidden + d];
}
"#;

const EMBEDDING_BWD: &str = r#"
struct P { seq: u32, vocab: u32, hidden: u32, _pad: u32, grid_x: u32, _pad2: u32, _pad3: u32, _pad4: u32 }
@group(0) @binding(0) var<storage, read> ids: array<u32>;
@group(0) @binding(1) var<storage, read> dout: array<f32>;
@group(0) @binding(2) var<storage, read_write> dtable: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> p: P;

// Scatter, not gather. The old kernel dispatched over the whole vocab x hidden
// table (25.2M elements) and looped over all seq tokens inside each element:
// 25.8 billion comparisons per step at seq 1024. Scatter each token position
// once and add into the table with a CAS float atomic. Duplicate tokens in the
// window therefore accumulate instead of racing.
fn atomic_add_f32(idx: u32, value: f32) {
    var old = atomicLoad(&dtable[idx]);
    loop {
        let current = bitcast<f32>(old);
        let next = bitcast<u32>(current + value);
        let result = atomicCompareExchangeWeak(&dtable[idx], old, next);
        if (result.exchanged) { break; }
        old = result.old_value;
    }
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let total = p.seq * p.hidden;
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    if (i >= total) { return; }
    let t = i / p.hidden;
    let d = i % p.hidden;
    let v = ids[t];
    atomic_add_f32(v * p.hidden + d, dout[i]);
}
"#;

const LAYER_SCALE_FWD: &str = r#"
struct P { numel: u32, _a: u32, _b: u32, _c: u32, grid_x: u32, _d: u32, _e: u32, _f: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> scalar: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    if (i >= p.numel) { return; }
    out[i] = x[i] * scalar[0];
}
"#;

const LAYER_SCALE_BWD_X: &str = r#"
struct P { numel: u32, _a: u32, _b: u32, _c: u32, grid_x: u32, _d: u32, _e: u32, _f: u32 }
@group(0) @binding(0) var<storage, read> dout: array<f32>;
@group(0) @binding(1) var<storage, read> scalar: array<f32>;
@group(0) @binding(2) var<storage, read_write> dx: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    if (i >= p.numel) { return; }
    dx[i] = dx[i] + dout[i] * scalar[0];
}
"#;

const LAYER_SCALE_BWD_S: &str = r#"
struct P { numel: u32, _a: u32, _b: u32, _c: u32, grid_x: u32, _d: u32, _e: u32, _f: u32 }
@group(0) @binding(0) var<storage, read> dout: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> dscalar: array<f32>;
@group(0) @binding(3) var<uniform> p: P;

var<workgroup> red: array<f32, 256>;

// One thread over seq * hidden per layer was 513 ms of a 10 s backward: it is
// a memory-latency-bound serial scan of two 3 MiB buffers. Reduce with 256
// lanes per layer instead; the tree order differs from the old sequential
// order, so this is a tolerance-level change.
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    var sum = 0.0;
    for (var i = lane; i < p.numel; i = i + 256u) {
        sum = sum + dout[i] * x[i];
    }
    red[lane] = sum;
    workgroupBarrier();
    var stride = 128u;
    while (stride > 0u) {
        if (lane < stride) { red[lane] = red[lane] + red[lane + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (lane == 0u) {
        dscalar[0] = dscalar[0] + red[0];
    }
}
"#;

// ---------------------------------------------------------------------------
// MoE row routing and tied-head kernels
// ---------------------------------------------------------------------------

const ROW_GATHER_FWD: &str = r#"
struct P { numel: u32, cols: u32, rows: u32, _pad: u32, grid_x: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    if (i >= p.numel) { return; }
    let r = i / p.cols;
    let c = i % p.cols;
    out[i] = input[indices[r] * p.cols + c];
}
"#;

const ROW_GATHER_BWD: &str = r#"
struct P { numel: u32, cols: u32, rows: u32, _pad: u32, grid_x: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read> indices: array<u32>;
@group(0) @binding(1) var<storage, read> dout: array<f32>;
@group(0) @binding(2) var<storage, read_write> dinput: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    if (i >= p.numel) { return; }
    let r = i / p.cols;
    let c = i % p.cols;
    // Row indices within one gather are unique, so this accumulation has no
    // write-write race.
    let dst = indices[r] * p.cols + c;
    dinput[dst] = dinput[dst] + dout[i];
}
"#;

const ROW_SCATTER_SCALE_FWD: &str = r#"
struct P { numel: u32, cols: u32, rows: u32, _pad: u32, grid_x: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read> values: array<f32>;
@group(0) @binding(1) var<storage, read> scale: array<f32>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    if (i >= p.numel) { return; }
    let r = i / p.cols;
    let c = i % p.cols;
    out[indices[r] * p.cols + c] = values[i] * scale[r];
}
"#;

const ROW_SCATTER_SCALE_BWD_A: &str = r#"
struct P { numel: u32, cols: u32, rows: u32, _pad: u32, grid_x: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read> dout: array<f32>;
@group(0) @binding(1) var<storage, read> scale: array<f32>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> dvalues: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    if (i >= p.numel) { return; }
    let r = i / p.cols;
    let c = i % p.cols;
    dvalues[i] = dout[indices[r] * p.cols + c] * scale[r];
}
"#;

const ROW_SCATTER_SCALE_BWD_S: &str = r#"
struct P { rows: u32, cols: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<storage, read> dout: array<f32>;
@group(0) @binding(1) var<storage, read> values: array<f32>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> dscale: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let r = wid.x * 256u + lid.x;
    if (r >= p.rows) { return; }
    let base = indices[r] * p.cols;
    var acc: f32 = 0.0;
    for (var c: u32 = 0u; c < p.cols; c = c + 1u) {
        acc = acc + dout[base + c] * values[r * p.cols + c];
    }
    dscale[r] = acc;
}
"#;

const ROUTER_TOP1_FWD: &str = r#"
struct P { rows: u32, experts: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> probs: array<f32>;
@group(0) @binding(2) var<storage, read_write> selected: array<u32>;
@group(0) @binding(3) var<storage, read_write> gate: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wid.x * 256u + lid.x;
    if (t >= p.rows) { return; }
    let base = t * p.experts;
    var m = -3.0e38;
    for (var e: u32 = 0u; e < p.experts; e = e + 1u) {
        m = max(m, logits[base + e]);
    }
    var total = 0.0;
    for (var e: u32 = 0u; e < p.experts; e = e + 1u) {
        total = total + exp(logits[base + e] - m);
    }
    var best: u32 = 0u;
    var best_p = -1.0;
    for (var e: u32 = 0u; e < p.experts; e = e + 1u) {
        let pr = exp(logits[base + e] - m) / total;
        probs[base + e] = pr;
        // Strict `>` keeps the first index on a tie, exactly as the CPU
        // `top1_routing` does.
        if (pr > best_p) {
            best_p = pr;
            best = e;
        }
    }
    selected[t] = best;
    gate[t] = best_p;
}
"#;

const ROUTER_MASK_FWD: &str = r#"
struct P { rows: u32, expert: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<storage, read> selected: array<u32>;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read_write> mask: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wid.x * 256u + lid.x;
    if (t >= p.rows) { return; }
    mask[t] = select(0.0, gate[t], selected[t] == p.expert);
}
"#;

const ROUTER_MASK_BWD: &str = r#"
struct P { rows: u32, expert: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<storage, read> dmask: array<f32>;
@group(0) @binding(1) var<storage, read> selected: array<u32>;
@group(0) @binding(2) var<storage, read_write> dgate: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wid.x * 256u + lid.x;
    if (t >= p.rows) { return; }
    if (selected[t] == p.expert) {
        dgate[t] = dgate[t] + dmask[t];
    }
}
"#;

const ROUTER_TOP1_BWD: &str = r#"
struct P { numel: u32, experts: u32, _pad: u32, _pad2: u32, grid_x: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read> dgate: array<f32>;
@group(0) @binding(1) var<storage, read> probs: array<f32>;
@group(0) @binding(2) var<storage, read> selected: array<u32>;
@group(0) @binding(3) var<storage, read_write> dlogits: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    if (i >= p.numel) { return; }
    let t = i / p.experts;
    let j = i % p.experts;
    let s = selected[t];
    let ds = dgate[t];
    let ps = probs[t * p.experts + s];
    var onehot = 0.0;
    if (j == s) { onehot = 1.0; }
    // d logit_j = ds * p_s * (1[j=s] - p_j)
    dlogits[i] = dlogits[i] + ds * ps * (onehot - probs[i]);
}
"#;

/// Gradient of the Switch-style top-1 MoE load-balance loss
/// `experts * sum_e(f_e * P_e)` with respect to router logits. `f_e` is the
/// fraction of tokens routed to expert e and `P_e` the mean router probability.
/// The site weight and site averaging are folded into `weight` by the caller.
const ROUTER_BALANCE_BWD: &str = r#"
struct P { numel: u32, experts: u32, weight: f32, rows: u32, grid_x: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read> probs: array<f32>;
@group(0) @binding(1) var<storage, read> fractions: array<f32>;
@group(0) @binding(2) var<storage, read_write> dlogits: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    if (i >= p.numel) { return; }
    let t = i / p.experts;
    let j = i % p.experts;
    let base = t * p.experts;
    var f_dot_p = 0.0;
    for (var e: u32 = 0u; e < p.experts; e = e + 1u) {
        f_dot_p = f_dot_p + fractions[e] * probs[base + e];
    }
    // dL/dz_j = weight * experts / rows * p_j * (f_j - sum_e f_e p_e)
    let scale = p.weight * f32(p.experts) / f32(max(p.rows, 1u));
    dlogits[i] = dlogits[i] + scale * probs[i] * (fractions[j] - f_dot_p);
}
"#;

/// Mean cross-entropy of a row-major `[batch, vocab]` logit block, written as
/// one `f32` so the training loop can log the loss without copying the logits
/// back to the host. The backward pass uses the same log-sum-exp; this is the
/// forward value the loop reports.
const LOSS_ROWS: &str = r#"
struct P { vocab: u32, batch: u32, _pad0: u32, _pad1: u32, _pad2: u32, _pad3: u32, _pad4: u32, _pad5: u32 }
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> targets: array<u32>;
@group(0) @binding(2) var<storage, read_write> row_loss: array<f32>;
// [row_max, 1/sum(exp(x - row_max))] per row. The backward pass needs the same
// two numbers to build the softmax gradient; writing them here means it does not
// have to read the whole logit block a second time.
@group(0) @binding(3) var<storage, read_write> row_stats: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let row = wg.x;
    if (row >= p.batch) { return; }
    let base = row * p.vocab;
    let c = lid.x;
    // Pass 1: row max, so exp() cannot overflow.
    var m = -3.0e38;
    for (var i = c; i < p.vocab; i = i + 256u) {
        m = max(m, logits[base + i]);
    }
    sh[c] = m;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (c < s) { sh[c] = max(sh[c], sh[c + s]); }
        workgroupBarrier();
    }
    let row_max = sh[0];
    workgroupBarrier();
    // Pass 2: sum of exp(x - max), reduced again.
    var total = 0.0;
    for (var i = c; i < p.vocab; i = i + 256u) {
        total = total + exp(logits[base + i] - row_max);
    }
    sh[c] = total;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (c < s) { sh[c] = sh[c] + sh[c + s]; }
        workgroupBarrier();
    }
    if (c == 0u) {
        // log-sum-exp minus the target logit: the per-row cross-entropy.
        row_loss[row] = log(sh[0]) + row_max - logits[base + targets[row]];
        row_stats[row * 2u] = row_max;
        row_stats[row * 2u + 1u] = 1.0 / sh[0];
    }
}
"#;

/// Mean over `batch` row losses. One workgroup, so `batch` can be any size.
const LOSS_MEAN: &str = r#"
struct P { batch: u32, _pad0: u32, _pad1: u32, _pad2: u32, _pad3: u32, _pad4: u32, _pad5: u32, _pad6: u32 }
@group(0) @binding(0) var<storage, read> row_loss: array<f32>;
@group(0) @binding(1) var<storage, read_write> loss: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let c = lid.x;
    var total = 0.0;
    for (var i = c; i < p.batch; i = i + 256u) {
        total = total + row_loss[i];
    }
    sh[c] = total;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (c < s) { sh[c] = sh[c] + sh[c + s]; }
        workgroupBarrier();
    }
    if (c == 0u) {
        loss[0] = sh[0] / f32(p.batch);
    }
}
"#;

// ---------------------------------------------------------------------------
// TrainOps
// ---------------------------------------------------------------------------

/// Pipelines for the transformer-specific graph ops. Constructing once per
/// model keeps shader compilation out of the training step.
pub struct TrainOps {
    device: Arc<Device>,
    queue: Arc<Queue>,
    rmsnorm_fwd: Kernel,
    rmsnorm_bwd: Kernel,
    mul_bcast_fwd: Kernel,
    mul_bcast_grad_a: Kernel,
    mul_bcast_grad_w: Kernel,
    concat_fwd: Kernel,
    concat_bwd: Kernel,
    silu_mul_fwd: Kernel,
    silu_mul_bwd: Kernel,
    rope_fwd: Kernel,
    rope_bwd: Kernel,
    rirope_fwd: Kernel,
    rirope_bwd: Kernel,
    gqa_fwd: Kernel,
    gqa_bwd: Kernel,
    attention_fwd: Kernel,
    /// Tiled K/V-reuse forward: present only on subgroup-capable devices with
    /// at least 32 KiB of workgroup storage and without scalar fallback.
    attention_fwd_tiled: Option<Kernel>,
    attention_bwd_a: Kernel,
    /// Tiled backward-A using the forward's `lse`: present only on
    /// subgroup-capable devices with enough workgroup storage and without
    /// scalar fallback.
    attention_bwd_a_tiled: Option<Kernel>,
    /// Tiled dK/dV reading backward-A's `probs`/`ds` scratch: present when the
    /// device has enough workgroup storage and no scalar fallback.
    attention_bwd_b_tiled: Option<Kernel>,
    /// Stage 4 opt-in f16 tiled forward: present only when `SHADER_F16` is
    /// available, `FERRISRES_ATTN_F16` is set, and the tiled gates pass.
    attention_fwd_tiled_f16: Option<Kernel>,
    /// Stage 4 opt-in f16 tiled backward-A.
    attention_bwd_a_tiled_f16: Option<Kernel>,
    /// Stage 4 opt-in f16 tiled backward-B.
    attention_bwd_b_tiled_f16: Option<Kernel>,
    /// Stage 4 f32→f16 cast kernel, present with the f16 attention kernels.
    cast_f32_to_f16: Option<Kernel>,
    /// Stage 4 f16→f32 cast kernel, present with the f16 attention kernels.
    cast_f16_to_f32: Option<Kernel>,
    attention_bwd_b: Kernel,
    embedding_fwd: Kernel,
    embedding_bwd: Kernel,
    layer_scale_fwd: Kernel,
    layer_scale_bwd_x: Kernel,
    layer_scale_bwd_s: Kernel,
    row_gather_fwd: Kernel,
    row_gather_bwd: Kernel,
    row_scatter_scale_fwd: Kernel,
    row_scatter_scale_bwd_a: Kernel,
    row_scatter_scale_bwd_s: Kernel,
    router_top1_fwd: Kernel,
    router_mask_fwd: Kernel,
    router_mask_bwd: Kernel,
    router_top1_bwd: Kernel,
    router_balance_bwd: Kernel,
    loss_rows: Kernel,
    loss_mean: Kernel,
    /// Tiled products for the LM head and its gradients.
    sgemm: crate::compute::kernels::sgemm4::Sgemm4Op,
    params_pool: crate::compute::params_pool::ParamsPool,
}

impl TrainOps {
    pub fn new(device: Arc<Device>, queue: Arc<Queue>) -> Self {
        let d = device.as_ref();
        crate::compute::profile::init(d);
        let params_pool = crate::compute::params_pool::ParamsPool::new(&device, &queue, 32, 4096)
            .expect("train ops params pool");
        let f16_attn = match std::env::var_os("FERRISRES_ATTN_F16") {
            None => false,
            Some(v) => v != "0" && v != "false" && v != "off",
        };
        Self {
            rmsnorm_fwd: kernel(
                d,
                "rmsnorm_no_scale_fwd",
                RMSNORM_FWD,
                "main",
                &[true, false],
                true,
            ),
            rmsnorm_bwd: kernel(
                d,
                "rmsnorm_no_scale_bwd",
                RMSNORM_BWD,
                "main",
                &[true, true, false],
                true,
            ),
            mul_bcast_fwd: kernel(
                d,
                "mul_bcast_fwd",
                MUL_BCAST_FWD,
                "main",
                &[true, true, false],
                true,
            ),
            mul_bcast_grad_a: kernel(
                d,
                "mul_bcast_grad_a",
                MUL_BCAST_GRAD_A,
                "main",
                &[true, true, false],
                true,
            ),
            mul_bcast_grad_w: kernel(
                d,
                "mul_bcast_grad_w",
                MUL_BCAST_GRAD_W,
                "main",
                &[true, true, false],
                true,
            ),
            concat_fwd: kernel(
                d,
                "concat_fwd",
                CONCAT_FWD,
                "main",
                &[true, true, false],
                true,
            ),
            concat_bwd: kernel(
                d,
                "concat_bwd",
                CONCAT_BWD,
                "main",
                &[true, false, false],
                true,
            ),
            silu_mul_fwd: kernel(
                d,
                "silu_mul_fwd",
                SILU_MUL_FWD,
                "main",
                &[true, true, false],
                true,
            ),
            silu_mul_bwd: kernel(
                d,
                "silu_mul_bwd",
                SILU_MUL_BWD,
                "main",
                &[true, true, true, false, false],
                true,
            ),
            rope_fwd: kernel(d, "rope_fwd", ROPE_FWD, "main", &[true, false], true),
            rope_bwd: kernel(d, "rope_bwd", ROPE_BWD, "main", &[true, false], true),
            rirope_fwd: kernel(d, "rirope_fwd", RIROPE_FWD, "main", &[true, false], true),
            rirope_bwd: kernel(d, "rirope_bwd", RIROPE_BWD, "main", &[true, false], true),
            gqa_fwd: kernel(
                d,
                "gqa_expand_fwd",
                GQA_EXPAND_FWD,
                "main",
                &[true, false],
                true,
            ),
            gqa_bwd: kernel(
                d,
                "gqa_expand_bwd",
                GQA_EXPAND_BWD,
                "main",
                &[true, false],
                true,
            ),
            attention_fwd: kernel(
                d,
                "attention_fwd",
                if d.features().contains(wgpu::Features::SUBGROUP) && !scalar_fallback() {
                    ATTENTION_FWD_SUBGROUP
                } else {
                    ATTENTION_FWD
                },
                "main",
                &[true, true, true, false],
                true,
            ),
            attention_fwd_tiled: if d.features().contains(wgpu::Features::SUBGROUP)
                && d.limits().max_compute_workgroup_storage_size >= 32 * 1024
                && !scalar_fallback()
            {
                Some(kernel(
                    d,
                    "attention_fwd_tiled",
                    ATTENTION_FWD_TILED,
                    "main",
                    &[true, true, true, false, false],
                    true,
                ))
            } else {
                None
            },
            attention_bwd_a: kernel(
                d,
                "attention_bwd_a",
                if d.features().contains(wgpu::Features::SUBGROUP) && !scalar_fallback() {
                    ATTENTION_BWD_A_SUBGROUP
                } else {
                    ATTENTION_BWD_A
                },
                "main",
                &[true, true, true, true, false, false, false],
                true,
            ),
            attention_bwd_a_tiled: if d.features().contains(wgpu::Features::SUBGROUP)
                && d.limits().max_compute_workgroup_storage_size
                    >= ATTENTION_BWD_A_TILED_SHARED_BYTES
                && !scalar_fallback()
            {
                Some(kernel(
                    d,
                    "attention_bwd_a_tiled",
                    ATTENTION_BWD_A_TILED,
                    "main",
                    &[true, true, true, true, false, false, false, true, true],
                    true,
                ))
            } else {
                None
            },
            attention_bwd_b_tiled: if d.limits().max_compute_workgroup_storage_size
                >= ATTENTION_BWD_B_TILED_SHARED_BYTES
                && !scalar_fallback()
            {
                Some(kernel(
                    d,
                    "attention_bwd_b_tiled",
                    ATTENTION_BWD_B_TILED,
                    "main",
                    &[true, true, true, true, false, false],
                    true,
                ))
            } else {
                None
            },
            attention_fwd_tiled_f16: if d.features().contains(wgpu::Features::SHADER_F16)
                && f16_attn
            {
                Some(kernel(
                    d,
                    "attention_fwd_tiled_f16",
                    ATTENTION_FWD_TILED_F16,
                    "main",
                    &[true, true, true, false, false],
                    true,
                ))
            } else {
                None
            },
            attention_bwd_a_tiled_f16: if d.features().contains(wgpu::Features::SHADER_F16)
                && f16_attn
            {
                Some(kernel(
                    d,
                    "attention_bwd_a_tiled_f16",
                    ATTENTION_BWD_A_TILED_F16,
                    "main",
                    &[true, true, true, true, false, false, false, true, true],
                    true,
                ))
            } else {
                None
            },
            cast_f32_to_f16: if d.features().contains(wgpu::Features::SHADER_F16) && f16_attn {
                Some(kernel(
                    d,
                    "cast_f32_to_f16",
                    ATTENTION_CAST_F32_TO_F16,
                    "main",
                    &[true, false],
                    true,
                ))
            } else {
                None
            },

            cast_f16_to_f32: if d.features().contains(wgpu::Features::SHADER_F16) && f16_attn {
                Some(kernel(
                    d,
                    "cast_f16_to_f32",
                    ATTENTION_CAST_F16_TO_F32,
                    "main",
                    &[true, false],
                    true,
                ))
            } else {
                None
            },
            attention_bwd_b_tiled_f16: if d.features().contains(wgpu::Features::SHADER_F16)
                && f16_attn
            {
                Some(kernel(
                    d,
                    "attention_bwd_b_tiled_f16",
                    ATTENTION_BWD_B_TILED_F16,
                    "main",
                    &[true, true, true, true, false, false],
                    true,
                ))
            } else {
                None
            },
            attention_bwd_b: kernel(
                d,
                "attention_bwd_b",
                ATTENTION_BWD_B,
                "main",
                &[true, true, true, true, false, false],
                true,
            ),
            embedding_fwd: kernel(
                d,
                "embedding_fwd",
                EMBEDDING_FWD,
                "main",
                &[true, true, false],
                true,
            ),
            embedding_bwd: kernel(
                d,
                "embedding_bwd",
                EMBEDDING_BWD,
                "main",
                &[true, true, false],
                true,
            ),
            layer_scale_fwd: kernel(
                d,
                "layer_scale_fwd",
                LAYER_SCALE_FWD,
                "main",
                &[true, true, false],
                true,
            ),
            layer_scale_bwd_x: kernel(
                d,
                "layer_scale_bwd_x",
                LAYER_SCALE_BWD_X,
                "main",
                &[true, true, false],
                true,
            ),
            layer_scale_bwd_s: kernel(
                d,
                "layer_scale_bwd_s",
                LAYER_SCALE_BWD_S,
                "main",
                &[true, true, false],
                true,
            ),
            row_gather_fwd: kernel(
                d,
                "row_gather_fwd",
                ROW_GATHER_FWD,
                "main",
                &[true, true, false],
                true,
            ),
            row_gather_bwd: kernel(
                d,
                "row_gather_bwd",
                ROW_GATHER_BWD,
                "main",
                &[true, true, false],
                true,
            ),
            row_scatter_scale_fwd: kernel(
                d,
                "row_scatter_scale_fwd",
                ROW_SCATTER_SCALE_FWD,
                "main",
                &[true, true, true, false],
                true,
            ),
            row_scatter_scale_bwd_a: kernel(
                d,
                "row_scatter_scale_bwd_a",
                ROW_SCATTER_SCALE_BWD_A,
                "main",
                &[true, true, true, false],
                true,
            ),
            row_scatter_scale_bwd_s: kernel(
                d,
                "row_scatter_scale_bwd_s",
                ROW_SCATTER_SCALE_BWD_S,
                "main",
                &[true, true, true, false],
                true,
            ),
            router_top1_fwd: kernel(
                d,
                "router_top1_fwd",
                ROUTER_TOP1_FWD,
                "main",
                &[true, false, false, false],
                true,
            ),
            router_mask_fwd: kernel(
                d,
                "router_mask_fwd",
                ROUTER_MASK_FWD,
                "main",
                &[true, true, false],
                true,
            ),
            router_mask_bwd: kernel(
                d,
                "router_mask_bwd",
                ROUTER_MASK_BWD,
                "main",
                &[true, true, false],
                true,
            ),
            router_top1_bwd: kernel(
                d,
                "router_top1_bwd",
                ROUTER_TOP1_BWD,
                "main",
                &[true, true, true, false],
                true,
            ),
            router_balance_bwd: kernel(
                d,
                "router_balance_bwd",
                ROUTER_BALANCE_BWD,
                "main",
                &[true, true, false],
                true,
            ),
            loss_rows: kernel(
                d,
                "loss_rows",
                LOSS_ROWS,
                "main",
                &[true, true, false, false],
                true,
            ),
            loss_mean: kernel(d, "loss_mean", LOSS_MEAN, "main", &[true, false], true),
            sgemm: crate::compute::kernels::sgemm4::Sgemm4Op::new(&device, &queue)
                .expect("train ops sgemm"),
            device,
            queue,
            params_pool,
        }
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    /// Mean cross-entropy of a `[batch, vocab]` logit block into `loss[0]`.
    ///
    /// `row_loss` is scratch of `batch` floats and `row_stats` is scratch of
    /// `batch * 2` floats holding `[row_max, 1/sum(exp)]` for the backward pass,
    /// which reuses them instead of reading the logits again. The training loop
    /// reads `loss` with `GpuModel::read_scalar`, so a step no longer copies
    /// every logit back to the host to compute the number it logs.
    pub fn loss_value(
        &self,
        enc: &mut wgpu::CommandEncoder,
        logits: &GpuBuffer,
        targets: &GpuBuffer,
        row_loss: &GpuBuffer,
        row_stats: &GpuBuffer,
        loss: &GpuBuffer,
        batch: u32,
        vocab: u32,
    ) -> Result<()> {
        self.dispatch(
            &self.loss_rows,
            enc,
            &[logits, targets, row_loss, row_stats],
            &params_loss_rows(vocab, batch),
            batch * vocab,
            (batch, 1, 1),
        )?;
        self.dispatch(
            &self.loss_mean,
            enc,
            &[row_loss, loss],
            &params_loss_mean(batch),
            batch,
            (1, 1, 1),
        )
    }

    fn params(&self, bytes: &[u8]) -> GpuBuffer {
        self.params_pool.write(bytes)
    }

    fn dispatch(
        &self,
        kernel: &Kernel,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &[&GpuBuffer],
        params: &[u8],
        elements: u32,
        workgroups: (u32, u32, u32),
    ) -> Result<()> {
        assert_eq!(buffers.len(), kernel.storage);
        assert!(
            workgroups.0 <= MAX_WORKGROUPS
                && workgroups.1 <= MAX_WORKGROUPS
                && workgroups.2 <= MAX_WORKGROUPS,
            "kernel '{}': {} elements dispatch workgroups {:?}, but every dimension is capped at {}",
            kernel.label,
            elements,
            workgroups,
            MAX_WORKGROUPS,
        );
        let params_buf = self.params(params);
        let mut entries: Vec<wgpu::BindGroupEntry> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.buffer().as_entire_binding(),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: kernel.storage as u32,
            resource: params_buf.buffer().as_entire_binding(),
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("train_op_bind_group"),
            layout: &kernel.layout,
            entries: &entries,
        });
        let token = crate::compute::profile::begin(kernel.label, (elements, 0, 0), false);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("train_op"),
            timestamp_writes: crate::compute::profile::writes(token),
        });
        pass.set_pipeline(&kernel.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
        drop(pass);
        Ok(())
    }

    pub fn rmsnorm_forward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        x: &GpuBuffer,
        y: &GpuBuffer,
        rows: u32,
        dim: u32,
        eps: f32,
    ) -> Result<()> {
        let (gx, gy) = grid(rows);
        let p = params_rms(dim, rows, eps, gx);
        self.dispatch(&self.rmsnorm_fwd, enc, &[x, y], &p, rows * dim, (gx, gy, 1))
    }

    pub fn rmsnorm_backward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dy: &GpuBuffer,
        x: &GpuBuffer,
        dx: &GpuBuffer,
        rows: u32,
        dim: u32,
        eps: f32,
    ) -> Result<()> {
        let (gx, gy) = grid(rows);
        let p = params_rms(dim, rows, eps, gx);
        self.dispatch(
            &self.rmsnorm_bwd,
            enc,
            &[dy, x, dx],
            &p,
            rows * dim,
            (gx, gy, 1),
        )
    }

    pub fn mul_broadcast_forward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        a: &GpuBuffer,
        w: &GpuBuffer,
        out: &GpuBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        let numel = rows * cols;
        let g = groups(numel, 256);
        let (gx, gy) = grid(g);
        let p = params_mul(numel, cols, rows, gx);
        self.dispatch(
            &self.mul_bcast_fwd,
            enc,
            &[a, w, out],
            &p,
            numel,
            (gx, gy, 1),
        )
    }

    pub fn mul_broadcast_backward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dout: &GpuBuffer,
        a: &GpuBuffer,
        w: &GpuBuffer,
        da: &GpuBuffer,
        dw: &GpuBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        let numel = rows * cols;
        let g_a = groups(numel, 256);
        let (gx_a, gy_a) = grid(g_a);
        let p_a = params_mul(numel, cols, rows, gx_a);
        self.dispatch(
            &self.mul_bcast_grad_a,
            enc,
            &[dout, w, da],
            &p_a,
            numel,
            (gx_a, gy_a, 1),
        )?;
        let g_w = groups(cols, 256);
        let (gx_w, gy_w) = grid(g_w);
        let p_w = params_mul(numel, cols, rows, gx_w);
        self.dispatch(
            &self.mul_bcast_grad_w,
            enc,
            &[dout, a, dw],
            &p_w,
            cols,
            (gx_w, gy_w, 1),
        )
    }

    /// `out = [a; b]` row-wise: each output row is `a`'s row followed by `b`'s
    /// row, laid out `[rows, 2 * half]`. The MTP head uses it to feed
    /// `[h_t, emb(t+1)]` into the projection.
    pub fn concat_forward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        a: &GpuBuffer,
        b: &GpuBuffer,
        out: &GpuBuffer,
        rows: u32,
        half: u32,
    ) -> Result<()> {
        let total = rows * half * 2;
        let g = groups(total, 256);
        let (gx, gy) = grid(g);
        let p = params_concat(rows, half, gx);
        self.dispatch(&self.concat_fwd, enc, &[a, b, out], &p, total, (gx, gy, 1))
    }

    /// Transpose of [`Self::concat_forward`]: accumulate `dout`'s first half
    /// into `da` and its second half into `db`.
    pub fn concat_backward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dout: &GpuBuffer,
        da: &GpuBuffer,
        db: &GpuBuffer,
        rows: u32,
        half: u32,
    ) -> Result<()> {
        let total = rows * half * 2;
        let g = groups(total, 256);
        let (gx, gy) = grid(g);
        let p = params_concat(rows, half, gx);
        self.dispatch(
            &self.concat_bwd,
            enc,
            &[dout, da, db],
            &p,
            total,
            (gx, gy, 1),
        )
    }

    pub fn silu_mul_forward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        gate: &GpuBuffer,
        up: &GpuBuffer,
        out: &GpuBuffer,
        numel: u32,
    ) -> Result<()> {
        let g = groups(numel, 256);
        let (gx, gy) = grid(g);
        let p = params_n(numel, gx);
        self.dispatch(
            &self.silu_mul_fwd,
            enc,
            &[gate, up, out],
            &p,
            numel,
            (gx, gy, 1),
        )
    }

    pub fn silu_mul_backward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        gate: &GpuBuffer,
        up: &GpuBuffer,
        dout: &GpuBuffer,
        dgate: &GpuBuffer,
        dup: &GpuBuffer,
        numel: u32,
    ) -> Result<()> {
        let g = groups(numel, 256);
        let (gx, gy) = grid(g);
        let p = params_n(numel, gx);
        self.dispatch(
            &self.silu_mul_bwd,
            enc,
            &[gate, up, dout, dgate, dup],
            &p,
            numel,
            (gx, gy, 1),
        )
    }

    pub fn rope_forward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        x: &GpuBuffer,
        out: &GpuBuffer,
        seq: u32,
        heads: u32,
        head_dim: u32,
        theta: f32,
        offset: u32,
    ) -> Result<()> {
        let total = seq * heads * (head_dim / 2);
        let g = groups(total, 64);
        let (gx, gy) = grid(g);
        let p = params_rope(seq, heads, head_dim, theta, offset, gx);
        self.dispatch(&self.rope_fwd, enc, &[x, out], &p, total, (gx, gy, 1))
    }

    pub fn rope_backward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dx: &GpuBuffer,
        dout: &GpuBuffer,
        seq: u32,
        heads: u32,
        head_dim: u32,
        theta: f32,
        offset: u32,
    ) -> Result<()> {
        let total = seq * heads * (head_dim / 2);
        let g = groups(total, 64);
        let (gx, gy) = grid(g);
        let p = params_rope(seq, heads, head_dim, theta, offset, gx);
        self.dispatch(&self.rope_bwd, enc, &[dx, dout], &p, total, (gx, gy, 1))
    }

    /// RiRoPE forward: rotate with reindexed per-token positions.
    /// `pos_mode` 0 = query `(t/B)*S + t%B`, 1 = key `t%B`.
    #[allow(clippy::too_many_arguments)]
    pub fn rirope_forward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        x: &GpuBuffer,
        out: &GpuBuffer,
        seq: u32,
        heads: u32,
        head_dim: u32,
        block_size: u32,
        anchor_stride: u32,
        theta: f32,
        pos_mode: u32,
    ) -> Result<()> {
        let total = seq * heads * (head_dim / 2);
        let g = groups(total, 64);
        let (gx, gy) = grid(g);
        let p = params_rirope(
            seq,
            heads,
            head_dim,
            block_size,
            anchor_stride,
            theta,
            pos_mode,
            gx,
        );
        self.dispatch(&self.rirope_fwd, enc, &[x, out], &p, total, (gx, gy, 1))
    }

    /// RiRoPE backward: transpose rotation at the same reindexed positions.
    #[allow(clippy::too_many_arguments)]
    pub fn rirope_backward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dx: &GpuBuffer,
        dout: &GpuBuffer,
        seq: u32,
        heads: u32,
        head_dim: u32,
        block_size: u32,
        anchor_stride: u32,
        theta: f32,
        pos_mode: u32,
    ) -> Result<()> {
        let total = seq * heads * (head_dim / 2);
        let g = groups(total, 64);
        let (gx, gy) = grid(g);
        let p = params_rirope(
            seq,
            heads,
            head_dim,
            block_size,
            anchor_stride,
            theta,
            pos_mode,
            gx,
        );
        self.dispatch(&self.rirope_bwd, enc, &[dx, dout], &p, total, (gx, gy, 1))
    }

    pub fn gqa_expand_forward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        kv: &GpuBuffer,
        out: &GpuBuffer,
        seq: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        let total = seq * heads * head_dim;
        let g = groups(total, 256);
        let (gx, gy) = grid(g);
        let p = params_gqa(seq, heads, kv_heads, head_dim, gx);
        self.dispatch(&self.gqa_fwd, enc, &[kv, out], &p, total, (gx, gy, 1))
    }

    pub fn gqa_expand_backward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dout: &GpuBuffer,
        dkv: &GpuBuffer,
        seq: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        let total = seq * kv_heads * head_dim;
        let g = groups(total, 256);
        let (gx, gy) = grid(g);
        let p = params_gqa(seq, heads, kv_heads, head_dim, gx);
        self.dispatch(&self.gqa_bwd, enc, &[dout, dkv], &p, total, (gx, gy, 1))
    }

    pub fn attention_forward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        out: &GpuBuffer,
        seq: u32,
        heads: u32,
        head_dim: u32,
        scale: f32,
    ) -> Result<()> {
        self.attention_forward_block(enc, q, k, v, out, seq, heads, head_dim, scale, 0)
    }

    /// Attention forward with an optional block-local mask: `block_size > 0`
    /// restricts query `t` to keys in its own block of `block_size` tokens
    /// (RiRoPE). `block_size == 0` is plain causal attention.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_forward_block(
        &self,
        enc: &mut wgpu::CommandEncoder,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        out: &GpuBuffer,
        seq: u32,
        heads: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
    ) -> Result<()> {
        self.attention_forward_block_lse_inner(
            enc, q, k, v, out, None, seq, heads, head_dim, scale, block_size, heads,
        )?;
        Ok(())
    }

    /// Attention forward that reads K/V directly in GQA layout `[seq, kv_heads,
    /// head_dim]` instead of pre-expanded `[seq, heads, head_dim]`, mapping head
    /// `h` to KV head `h / (heads / kv_heads)`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_forward_block_kv(
        &self,
        enc: &mut wgpu::CommandEncoder,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        out: &GpuBuffer,
        seq: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
    ) -> Result<()> {
        self.attention_forward_block_lse_inner(
            enc, q, k, v, out, None, seq, heads, head_dim, scale, block_size, kv_heads,
        )?;
        Ok(())
    }

    /// Same as [`Self::attention_forward_block`], and writes the tiled
    /// forward's `[heads, seq]` logsumexp (row-major by head) into `lse`.
    /// Returns whether the tiled kernel actually ran; the row kernel leaves
    /// `lse` untouched. The tiled path is used only when the device passed the
    /// subgroup/32 KiB gate, `block_size == 0`, `head_dim == 48`, and
    /// `FERRISRES_ATTN_TILED` is not `0`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_forward_block_lse(
        &self,
        enc: &mut wgpu::CommandEncoder,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        out: &GpuBuffer,
        lse: &GpuBuffer,
        seq: u32,
        heads: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
    ) -> Result<bool> {
        self.attention_forward_block_lse_inner(
            enc,
            q,
            k,
            v,
            out,
            Some(lse),
            seq,
            heads,
            head_dim,
            scale,
            block_size,
            heads,
        )
    }

    /// Same as [`Self::attention_forward_block_lse`], with K/V in direct GQA
    /// layout `[seq, kv_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_forward_block_lse_kv(
        &self,
        enc: &mut wgpu::CommandEncoder,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        out: &GpuBuffer,
        lse: &GpuBuffer,
        seq: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
    ) -> Result<bool> {
        self.attention_forward_block_lse_inner(
            enc,
            q,
            k,
            v,
            out,
            Some(lse),
            seq,
            heads,
            head_dim,
            scale,
            block_size,
            kv_heads,
        )
    }

    /// Whether the tiled forward kernel will be selected for this shape when
    /// the device gates and `FERRISRES_ATTN_TILED` allow it. The trainer uses
    /// this to decide whether to allocate an `lse` buffer for the backward.
    pub fn f16_attention_available(&self) -> bool {
        self.attention_fwd_tiled_f16.is_some()
            && self.attention_bwd_a_tiled_f16.is_some()
            && self.attention_bwd_b_tiled_f16.is_some()
            && self.cast_f32_to_f16.is_some()
            && self.cast_f16_to_f32.is_some()
    }

    /// Whether tiled backward-A can run for this shape. It also requires an
    /// `lse` buffer written by the tiled forward.
    pub fn tiled_attention_eligible(&self, block_size: u32, head_dim: u32) -> bool {
        self.attention_fwd_tiled.is_some()
            && attention_tiled_enabled()
            && block_size == 0
            && head_dim == 48
    }

    /// Whether tiled backward-A can run for this shape. It also requires an
    /// `lse` buffer written by the tiled forward.
    pub fn tiled_backward_a_eligible(&self, block_size: u32, head_dim: u32) -> bool {
        self.attention_bwd_a_tiled.is_some()
            && attention_tiled_enabled()
            && block_size == 0
            && head_dim == 48
    }

    /// Whether tiled backward-B (dK/dV) can run for this shape. The caller
    /// also needs the `probs`/`ds` scratch written by a tiled backward-A.
    pub fn tiled_backward_b_eligible(&self, block_size: u32, head_dim: u32) -> bool {
        self.attention_bwd_b_tiled.is_some()
            && attention_tiled_enabled()
            && block_size == 0
            && head_dim == 48
    }

    /// Explicit pre-tiled row-kernel dispatch, kept for parity tests and A/B
    /// runs where both paths must be used in the same process.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_forward_block_row(
        &self,
        enc: &mut wgpu::CommandEncoder,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        out: &GpuBuffer,
        seq: u32,
        heads: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
    ) -> Result<()> {
        self.attention_forward_row_dispatch(
            enc, q, k, v, out, seq, heads, head_dim, scale, block_size, heads,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_forward_block_lse_inner(
        &self,
        enc: &mut wgpu::CommandEncoder,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        out: &GpuBuffer,
        lse: Option<&GpuBuffer>,
        seq: u32,
        heads: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
        kv_heads: u32,
    ) -> Result<bool> {
        if head_dim > 256 {
            return Err(crate::error::FerrisResError::Device(format!(
                "attention head_dim {head_dim} exceeds the 256 accumulator slots"
            )));
        }
        if kv_heads == 0 || heads % kv_heads != 0 {
            return Err(crate::error::FerrisResError::Device(format!(
                "attention heads {heads} must be a positive multiple of kv_heads {kv_heads}"
            )));
        }
        if self.fwd_f16_eligible(block_size, head_dim) {
            return self.attention_forward_block_lse_kv_f16(
                enc, q, k, v, out, lse, seq, heads, kv_heads, head_dim, scale, block_size,
            );
        }
        let use_tiled = self.tiled_attention_eligible(block_size, head_dim);
        if !use_tiled {
            self.attention_forward_row_dispatch(
                enc, q, k, v, out, seq, heads, head_dim, scale, block_size, kv_heads,
            )?;
            return Ok(false);
        }
        let tiled = self.attention_fwd_tiled.as_ref().expect("tiled kernel");
        let scratch = if lse.is_none() {
            let bytes = (heads as usize)
                .saturating_mul(seq as usize)
                .saturating_mul(std::mem::size_of::<f32>());
            Some(GpuBuffer::new(
                self.device.as_ref(),
                bytes,
                Some("attention_lse"),
            )?)
        } else {
            None
        };
        let lse_buf = lse.unwrap_or_else(|| scratch.as_ref().expect("lse scratch"));
        let p = params_attn(seq, heads, head_dim, scale, 0, 0, kv_heads);
        let elements = seq * heads * head_dim;
        let blocks = groups(seq, 16);
        self.dispatch(
            tiled,
            enc,
            &[q, k, v, out, lse_buf],
            &p,
            elements,
            (blocks, heads, 1),
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_forward_row_dispatch(
        &self,
        enc: &mut wgpu::CommandEncoder,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        out: &GpuBuffer,
        seq: u32,
        heads: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
        kv_heads: u32,
    ) -> Result<()> {
        if head_dim > 256 {
            return Err(crate::error::FerrisResError::Device(format!(
                "attention head_dim {head_dim} exceeds the 256 accumulator slots"
            )));
        }
        let p = params_attn(seq, heads, head_dim, scale, block_size, 0, kv_heads);
        let elements = seq * heads * head_dim;
        self.dispatch(
            &self.attention_fwd,
            enc,
            &[q, k, v, out],
            &p,
            elements,
            (seq, heads, 1),
        )
    }

    /// Backward over pre-expanded K/V. `probs` and `ds` are scratch buffers of
    /// `heads * seq * seq` floats; the caller owns them.
    ///
    /// Both entry points use 64 lanes per `(position, head)` and stride the
    /// head dimension by 64, so `head_dim` 128/256 is covered in several
    /// iterations instead of being truncated. One lane still computes the
    /// shared softmax rows in `bwd_a`; every lane computes its own `dq`, `dk`
    /// or `dv` element.
    pub fn attention_backward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dout: &GpuBuffer,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        dq: &GpuBuffer,
        dk: &GpuBuffer,
        dv: &GpuBuffer,
        probs: &GpuBuffer,
        ds: &GpuBuffer,
        seq: u32,
        heads: u32,
        head_dim: u32,
        scale: f32,
    ) -> Result<()> {
        self.attention_backward_block(
            enc, dout, q, k, v, dq, dk, dv, probs, ds, seq, heads, head_dim, scale, 0, heads,
        )
    }

    /// Backward for one attention block, split over `head_chunk` heads.
    ///
    /// `probs`/`ds` are caller-owned scratch sized for `head_chunk` heads, not
    /// all `heads`: at seq 4096 a full `[heads, seq, seq]` block is 1 GiB each,
    /// and materialising both per layer application exhausted a 16 GB T4. A
    /// chunk writes only its own local rows, and every `(t, h)` row is
    /// independent in A and every `(s, h)` output in B, so the result is
    /// identical to one full-head dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_backward_block(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dout: &GpuBuffer,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        dq: &GpuBuffer,
        dk: &GpuBuffer,
        dv: &GpuBuffer,
        probs: &GpuBuffer,
        ds: &GpuBuffer,
        seq: u32,
        heads: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
        head_chunk: u32,
    ) -> Result<()> {
        self.attention_backward_block_lse_inner(
            enc, dout, q, k, v, dq, dk, dv, probs, ds, None, None, seq, heads, head_dim, scale,
            block_size, head_chunk, heads,
        )?;
        Ok(())
    }

    /// Same as [`Self::attention_backward_block`] with K/V read directly in GQA
    /// layout `[seq, kv_heads, head_dim]`.
    ///
    /// `dk`/`dv` are still written in expanded `[seq, heads, head_dim]` layout;
    /// the caller reduces them to `[seq, kv_heads, head_dim]` (for example with
    /// [`Self::gqa_expand_backward`]) when `kv_heads < heads`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_backward_block_kv(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dout: &GpuBuffer,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        dq: &GpuBuffer,
        dk: &GpuBuffer,
        dv: &GpuBuffer,
        probs: &GpuBuffer,
        ds: &GpuBuffer,
        seq: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
        head_chunk: u32,
    ) -> Result<()> {
        self.attention_backward_block_lse_inner(
            enc, dout, q, k, v, dq, dk, dv, probs, ds, None, None, seq, heads, head_dim, scale,
            block_size, head_chunk, kv_heads,
        )?;
        Ok(())
    }

    /// Same as [`Self::attention_backward_block`], and uses `lse` (the
    /// `[heads, seq]` logsumexp written by [`Self::attention_forward_block_lse`])
    /// and `out` (the forward output) for the tiled backward-A kernel when the
    /// shape and device allow it.
    /// Returns whether the tiled backward-A kernel ran.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_backward_block_lse(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dout: &GpuBuffer,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        dq: &GpuBuffer,
        dk: &GpuBuffer,
        dv: &GpuBuffer,
        probs: &GpuBuffer,
        ds: &GpuBuffer,
        lse: Option<&GpuBuffer>,
        out: Option<&GpuBuffer>,
        seq: u32,
        heads: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
        head_chunk: u32,
    ) -> Result<bool> {
        self.attention_backward_block_lse_inner(
            enc, dout, q, k, v, dq, dk, dv, probs, ds, lse, out, seq, heads, head_dim, scale,
            block_size, head_chunk, heads,
        )
    }

    /// Same as [`Self::attention_backward_block_lse`] with K/V read directly in
    /// GQA layout `[seq, kv_heads, head_dim]`; `dk`/`dv` are expanded output
    /// buffers, to be reduced by the caller when `kv_heads < heads`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_backward_block_lse_kv(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dout: &GpuBuffer,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        dq: &GpuBuffer,
        dk: &GpuBuffer,
        dv: &GpuBuffer,
        probs: &GpuBuffer,
        ds: &GpuBuffer,
        lse: Option<&GpuBuffer>,
        out: Option<&GpuBuffer>,
        seq: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
        head_chunk: u32,
    ) -> Result<bool> {
        self.attention_backward_block_lse_inner(
            enc, dout, q, k, v, dq, dk, dv, probs, ds, lse, out, seq, heads, head_dim, scale,
            block_size, head_chunk, kv_heads,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_backward_block_lse_inner(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dout: &GpuBuffer,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        dq: &GpuBuffer,
        dk: &GpuBuffer,
        dv: &GpuBuffer,
        probs: &GpuBuffer,
        ds: &GpuBuffer,
        lse: Option<&GpuBuffer>,
        out: Option<&GpuBuffer>,
        seq: u32,
        heads: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
        head_chunk: u32,
        kv_heads: u32,
    ) -> Result<bool> {
        if head_dim == 0 {
            return Err(crate::error::FerrisResError::Device(
                "attention head_dim must be non-zero".into(),
            ));
        }
        if kv_heads == 0 || heads % kv_heads != 0 {
            return Err(crate::error::FerrisResError::Device(format!(
                "attention heads {heads} must be a positive multiple of kv_heads {kv_heads}"
            )));
        }
        if lse.is_some() && out.is_some() && self.bwd_a_f16_eligible(block_size, head_dim) {
            return self.attention_backward_block_kv_f16(
                enc, dout, q, k, v, dq, dk, dv, probs, ds, lse, out, seq, heads, kv_heads,
                head_dim, scale, block_size, head_chunk,
            );
        }
        let use_tiled_a =
            lse.is_some() && out.is_some() && self.tiled_backward_a_eligible(block_size, head_dim);
        let use_tiled_b = use_tiled_a && self.tiled_backward_b_eligible(block_size, head_dim);
        let chunk = head_chunk.max(1);
        let mut head_offset = 0;
        while head_offset < heads {
            let this_chunk = chunk.min(heads - head_offset);
            let p = params_attn(
                seq,
                heads,
                head_dim,
                scale,
                block_size,
                head_offset,
                kv_heads,
            );
            let elements = seq * this_chunk * head_dim;
            if use_tiled_a {
                let tiled = self
                    .attention_bwd_a_tiled
                    .as_ref()
                    .expect("tiled backward-A kernel");
                self.dispatch(
                    tiled,
                    enc,
                    &[
                        dout,
                        q,
                        k,
                        v,
                        dq,
                        probs,
                        ds,
                        lse.expect("tiled backward-A lse"),
                        out.expect("tiled backward-A out"),
                    ],
                    &p,
                    elements,
                    (groups(seq, 16), this_chunk, 1),
                )?;
            } else {
                self.dispatch(
                    &self.attention_bwd_a,
                    enc,
                    &[dout, q, k, v, dq, probs, ds],
                    &p,
                    elements,
                    (seq, this_chunk, 1),
                )?;
            }
            if use_tiled_b {
                let tiled = self
                    .attention_bwd_b_tiled
                    .as_ref()
                    .expect("tiled backward-B kernel");
                self.dispatch(
                    tiled,
                    enc,
                    &[q, dout, probs, ds, dk, dv],
                    &p,
                    elements,
                    (groups(seq, 64), this_chunk, 1),
                )?;
            } else {
                self.dispatch(
                    &self.attention_bwd_b,
                    enc,
                    &[q, dout, probs, ds, dk, dv],
                    &p,
                    elements,
                    (seq, this_chunk, 1),
                )?;
            }
            head_offset += this_chunk;
        }
        Ok(use_tiled_a)
    }

    /// Cast f32 storage `src` (numel f32 elements) into f16 storage `dst` (numel * 2 bytes).
    /// `dst` must be sized `numel * 2` bytes before dispatch.
    fn cast_f32_to_f16(
        &self,
        enc: &mut wgpu::CommandEncoder,
        src: &GpuBuffer,
        dst: &GpuBuffer,
        numel: u32,
    ) -> Result<()> {
        let kernel = self.cast_f32_to_f16.as_ref().expect("cast f32→f16 kernel");
        let p = numel.to_le_bytes();
        let blocks = groups(numel, 256);
        assert!(
            blocks <= MAX_WORKGROUPS,
            "cast kernel element count too large for one-dimensional dispatch"
        );
        self.dispatch(kernel, enc, &[src, dst], &p, numel, (blocks, 1, 1))
    }

    /// Cast f16 storage `src` (numel elements) into f32 storage `dst` (numel * 4 bytes).
    fn cast_f16_to_f32(
        &self,
        enc: &mut wgpu::CommandEncoder,
        src: &GpuBuffer,
        dst: &GpuBuffer,
        numel: u32,
    ) -> Result<()> {
        let kernel = self.cast_f16_to_f32.as_ref().expect("cast f16→f32 kernel");
        let p = numel.to_le_bytes();
        let blocks = groups(numel, 256);
        assert!(
            blocks <= MAX_WORKGROUPS,
            "cast kernel element count too large for one-dimensional dispatch"
        );
        self.dispatch(kernel, enc, &[src, dst], &p, numel, (blocks, 1, 1))
    }

    fn fwd_f16_eligible(&self, block_size: u32, head_dim: u32) -> bool {
        self.attention_fwd_tiled_f16.is_some() && block_size == 0 && head_dim == 48
    }

    fn bwd_a_f16_eligible(&self, block_size: u32, head_dim: u32) -> bool {
        self.attention_bwd_a_tiled_f16.is_some()
            && self.attention_bwd_b_tiled_f16.is_some()
            && self.cast_f32_to_f16.is_some()
            && self.cast_f16_to_f32.is_some()
            && block_size == 0
            && head_dim == 48
    }

    /// Forward attention using the f16 tiled kernel.
    ///
    /// Converts q/k/v from f32→f16 at the boundary, dispatches the f16 tiled
    /// forward kernel, then converts out back f16→f32. `lse` stays f32.
    pub fn attention_forward_block_lse_kv_f16(
        &self,
        enc: &mut wgpu::CommandEncoder,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        out: &GpuBuffer,
        lse: Option<&GpuBuffer>,
        seq: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
    ) -> Result<bool> {
        if head_dim > 256 {
            return Err(crate::error::FerrisResError::Device(format!(
                "attention head_dim {head_dim} exceeds the 256 accumulator slots"
            )));
        }
        if kv_heads == 0 || heads % kv_heads != 0 {
            return Err(crate::error::FerrisResError::Device(format!(
                "attention heads {heads} must be a positive multiple of kv_heads {kv_heads}"
            )));
        }
        let q_numel = seq.saturating_mul(heads).saturating_mul(head_dim);
        let kv_numel = seq.saturating_mul(kv_heads).saturating_mul(head_dim);
        // f16 scratch buffers sized numel*2 bytes
        let q16 = GpuBuffer::new(
            self.device.as_ref(),
            (q_numel as usize).saturating_mul(2),
            Some("attention_q16"),
        )?;
        let k16 = GpuBuffer::new(
            self.device.as_ref(),
            (kv_numel as usize).saturating_mul(2),
            Some("attention_k16"),
        )?;
        let v16 = GpuBuffer::new(
            self.device.as_ref(),
            (kv_numel as usize).saturating_mul(2),
            Some("attention_v16"),
        )?;
        let out16 = GpuBuffer::new(
            self.device.as_ref(),
            (q_numel as usize).saturating_mul(2),
            Some("attention_out16"),
        )?;
        self.cast_f32_to_f16(enc, q, &q16, q_numel)?;
        self.cast_f32_to_f16(enc, k, &k16, kv_numel)?;
        self.cast_f32_to_f16(enc, v, &v16, kv_numel)?;
        let kernel = self
            .attention_fwd_tiled_f16
            .as_ref()
            .expect("fwd f16 kernel");
        let p = params_attn(seq, heads, head_dim, scale, block_size, 0, kv_heads);
        let blocks = groups(seq, 16);
        let scratch = if lse.is_none() {
            let bytes = (heads as usize)
                .saturating_mul(seq as usize)
                .saturating_mul(std::mem::size_of::<f32>());
            Some(GpuBuffer::new(
                self.device.as_ref(),
                bytes,
                Some("attention_lse"),
            )?)
        } else {
            None
        };
        let lse_buf = lse.unwrap_or_else(|| scratch.as_ref().expect("lse scratch"));
        self.dispatch(
            kernel,
            enc,
            &[&q16, &k16, &v16, &out16, lse_buf],
            &p,
            seq.saturating_mul(heads).saturating_mul(head_dim),
            (blocks, heads, 1),
        )?;
        self.cast_f16_to_f32(enc, &out16, out, q_numel)?;
        Ok(true)
    }

    /// Backward attention using the f16 tiled kernels.
    ///
    /// Converts q/k/v/out from f32→f16, dispatches f16 backward-A and backward-B,
    /// then converts dq/dk/dv back f16→f32. `dk`/`dv` target expanded `[seq, heads,
    /// head_dim]` buffers, to be reduced by `gqa_expand_backward` when `kv_heads < heads`.
    pub fn attention_backward_block_kv_f16(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dout: &GpuBuffer,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        dq: &GpuBuffer,
        dk: &GpuBuffer,
        dv: &GpuBuffer,
        probs: &GpuBuffer,
        ds: &GpuBuffer,
        lse: Option<&GpuBuffer>,
        out: Option<&GpuBuffer>,
        seq: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
        head_chunk: u32,
    ) -> Result<bool> {
        if head_dim == 0 {
            return Err(crate::error::FerrisResError::Device(
                "attention head_dim must be non-zero".into(),
            ));
        }
        if kv_heads == 0 || heads % kv_heads != 0 {
            return Err(crate::error::FerrisResError::Device(format!(
                "attention heads {heads} must be a positive multiple of kv_heads {kv_heads}"
            )));
        }
        let q_numel = seq.saturating_mul(heads).saturating_mul(head_dim);
        let kv_numel = seq.saturating_mul(kv_heads).saturating_mul(head_dim);
        let q16 = GpuBuffer::new(
            self.device.as_ref(),
            (q_numel as usize).saturating_mul(2),
            Some("attention_q16"),
        )?;
        let k16 = GpuBuffer::new(
            self.device.as_ref(),
            (kv_numel as usize).saturating_mul(2),
            Some("attention_k16"),
        )?;
        let v16 = GpuBuffer::new(
            self.device.as_ref(),
            (kv_numel as usize).saturating_mul(2),
            Some("attention_v16"),
        )?;
        let out16 = GpuBuffer::new(
            self.device.as_ref(),
            (q_numel as usize).saturating_mul(2),
            Some("attention_out16"),
        )?;
        let dq16 = GpuBuffer::new(
            self.device.as_ref(),
            (q_numel as usize).saturating_mul(2),
            Some("attention_dq16"),
        )?;
        let dk16 = GpuBuffer::new(
            self.device.as_ref(),
            (q_numel as usize).saturating_mul(2),
            Some("attention_dk16"),
        )?;
        let dv16 = GpuBuffer::new(
            self.device.as_ref(),
            (q_numel as usize).saturating_mul(2),
            Some("attention_dv16"),
        )?;
        self.cast_f32_to_f16(enc, q, &q16, q_numel)?;
        self.cast_f32_to_f16(enc, k, &k16, kv_numel)?;
        self.cast_f32_to_f16(enc, v, &v16, kv_numel)?;
        self.cast_f32_to_f16(enc, out.expect("f16 backward out"), &out16, q_numel)?;
        // zero expanded f16 scratch before accumulation
        enc.clear_buffer(dk16.buffer(), 0, Some((q_numel * 2) as u64));
        enc.clear_buffer(dv16.buffer(), 0, Some((q_numel * 2) as u64));
        let bwd_a_kernel = self
            .attention_bwd_a_tiled_f16
            .as_ref()
            .expect("bwd_a f16 kernel");
        let bwd_b_kernel = self
            .attention_bwd_b_tiled_f16
            .as_ref()
            .expect("bwd_b f16 kernel");
        let lse_buf = lse.expect("fwd f16 lse buffer");
        let chunk = head_chunk.max(1);
        let mut head_offset = 0u32;
        while head_offset < heads {
            let this_chunk = chunk.min(heads - head_offset);
            let p = params_attn(
                seq,
                heads,
                head_dim,
                scale,
                block_size,
                head_offset,
                kv_heads,
            );
            let elements = seq.saturating_mul(this_chunk).saturating_mul(head_dim);
            let blocks_a = groups(seq, 16);
            let blocks_b = groups(seq, 64);
            self.dispatch(
                bwd_a_kernel,
                enc,
                &[dout, &q16, &k16, &v16, &dq16, probs, ds, lse_buf, &out16],
                &p,
                elements,
                (blocks_a, this_chunk, 1),
            )?;
            self.dispatch(
                bwd_b_kernel,
                enc,
                &[&q16, dout, probs, ds, &dk16, &dv16],
                &p,
                elements,
                (blocks_b, this_chunk, 1),
            )?;
            head_offset += this_chunk;
        }
        self.cast_f16_to_f32(enc, &dq16, dq, q_numel)?;
        self.cast_f16_to_f32(enc, &dk16, dk, q_numel)?;
        self.cast_f16_to_f32(enc, &dv16, dv, q_numel)?;
        Ok(true)
    }

    pub fn embedding_forward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        ids: &GpuBuffer,
        table: &GpuBuffer,
        out: &GpuBuffer,
        seq: u32,
        vocab: u32,
        hidden: u32,
    ) -> Result<()> {
        let total = seq * hidden;
        let g = groups(total, 256);
        let (gx, gy) = grid(g);
        let p = params_emb(seq, vocab, hidden, gx);
        self.dispatch(
            &self.embedding_fwd,
            enc,
            &[ids, table, out],
            &p,
            total,
            (gx, gy, 1),
        )
    }

    pub fn embedding_backward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        ids: &GpuBuffer,
        dout: &GpuBuffer,
        dtable: &GpuBuffer,
        seq: u32,
        vocab: u32,
        hidden: u32,
    ) -> Result<()> {
        let total = seq * hidden;
        let g = groups(total, 256);
        let (gx, gy) = grid(g);
        let p = params_emb(seq, vocab, hidden, gx);
        self.dispatch(
            &self.embedding_bwd,
            enc,
            &[ids, dout, dtable],
            &p,
            total,
            (gx, gy, 1),
        )
    }

    pub fn layer_scale_forward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        x: &GpuBuffer,
        scalar: &GpuBuffer,
        out: &GpuBuffer,
        numel: u32,
    ) -> Result<()> {
        let g = groups(numel, 256);
        let (gx, gy) = grid(g);
        let p = params_n(numel, gx);
        self.dispatch(
            &self.layer_scale_fwd,
            enc,
            &[x, scalar, out],
            &p,
            numel,
            (gx, gy, 1),
        )
    }

    pub fn layer_scale_backward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dout: &GpuBuffer,
        x: &GpuBuffer,
        scalar: &GpuBuffer,
        dx: &GpuBuffer,
        dscalar: &GpuBuffer,
        numel: u32,
    ) -> Result<()> {
        let g = groups(numel, 256);
        let (gx, gy) = grid(g);
        let p = params_n(numel, gx);
        self.dispatch(
            &self.layer_scale_bwd_x,
            enc,
            &[dout, scalar, dx],
            &p,
            numel,
            (gx, gy, 1),
        )?;
        let p_s = params_n(numel, 1);
        self.dispatch(
            &self.layer_scale_bwd_s,
            enc,
            &[dout, x, dscalar],
            &p_s,
            numel,
            (1, 1, 1),
        )
    }

    pub fn row_gather_forward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        input: &GpuBuffer,
        indices: &GpuBuffer,
        out: &GpuBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        let total = rows * cols;
        let g = groups(total, 256);
        let (gx, gy) = grid(g);
        let p = params_mul(total, cols, rows, gx);
        self.dispatch(
            &self.row_gather_fwd,
            enc,
            &[input, indices, out],
            &p,
            total,
            (gx, gy, 1),
        )
    }

    pub fn row_gather_backward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        indices: &GpuBuffer,
        dout: &GpuBuffer,
        dinput: &GpuBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        let total = rows * cols;
        let g = groups(total, 256);
        let (gx, gy) = grid(g);
        let p = params_mul(total, cols, rows, gx);
        self.dispatch(
            &self.row_gather_bwd,
            enc,
            &[indices, dout, dinput],
            &p,
            total,
            (gx, gy, 1),
        )
    }

    pub fn row_scatter_scale_forward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        values: &GpuBuffer,
        scale: &GpuBuffer,
        indices: &GpuBuffer,
        out: &GpuBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        let total = rows * cols;
        let g = groups(total, 256);
        let (gx, gy) = grid(g);
        let p = params_mul(total, cols, rows, gx);
        self.dispatch(
            &self.row_scatter_scale_fwd,
            enc,
            &[values, scale, indices, out],
            &p,
            total,
            (gx, gy, 1),
        )
    }

    pub fn row_scatter_scale_backward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        indices: &GpuBuffer,
        values: &GpuBuffer,
        scale: &GpuBuffer,
        dout: &GpuBuffer,
        dvalues: &GpuBuffer,
        dscale: &GpuBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        let total = rows * cols;
        let g = groups(total, 256);
        let (gx, gy) = grid(g);
        let p = params_mul(total, cols, rows, gx);
        self.dispatch(
            &self.row_scatter_scale_bwd_a,
            enc,
            &[dout, scale, indices, dvalues],
            &p,
            total,
            (gx, gy, 1),
        )?;
        let p_rows = params_mul(rows, cols, 0, 1);
        let g_rows = groups(rows, 256);
        self.dispatch(
            &self.row_scatter_scale_bwd_s,
            enc,
            &[dout, values, indices, dscale],
            &p_rows,
            rows,
            (g_rows, 1, 1),
        )
    }

    pub fn router_top1_forward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        logits: &GpuBuffer,
        probs: &GpuBuffer,
        selected: &GpuBuffer,
        gate: &GpuBuffer,
        rows: u32,
        experts: u32,
    ) -> Result<()> {
        let gx = rows.div_ceil(256).max(1);
        let p = params_router_fwd(rows, experts);
        self.dispatch(
            &self.router_top1_fwd,
            enc,
            &[logits, probs, selected, gate],
            &p,
            rows,
            (gx, 1, 1),
        )
    }

    pub fn router_mask_forward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        selected: &GpuBuffer,
        gate: &GpuBuffer,
        mask: &GpuBuffer,
        rows: u32,
        expert: u32,
    ) -> Result<()> {
        let gx = rows.div_ceil(256).max(1);
        let p = params_router_mask(rows, expert);
        self.dispatch(
            &self.router_mask_fwd,
            enc,
            &[selected, gate, mask],
            &p,
            rows,
            (gx, 1, 1),
        )
    }

    pub fn router_mask_backward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dmask: &GpuBuffer,
        selected: &GpuBuffer,
        dgate: &GpuBuffer,
        rows: u32,
        expert: u32,
    ) -> Result<()> {
        let gx = rows.div_ceil(256).max(1);
        let p = params_router_mask(rows, expert);
        self.dispatch(
            &self.router_mask_bwd,
            enc,
            &[dmask, selected, dgate],
            &p,
            rows,
            (gx, 1, 1),
        )
    }

    pub fn router_top1_backward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dgate: &GpuBuffer,
        probs: &GpuBuffer,
        selected: &GpuBuffer,
        dlogits: &GpuBuffer,
        rows: u32,
        experts: u32,
    ) -> Result<()> {
        let total = rows * experts;
        let g = groups(total, 256);
        let (gx, gy) = grid(g);
        let p = params_router(total, experts, gx);
        self.dispatch(
            &self.router_top1_bwd,
            enc,
            &[dgate, probs, selected, dlogits],
            &p,
            total,
            (gx, gy, 1),
        )
    }

    pub fn router_balance_backward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        probs: &GpuBuffer,
        fractions: &GpuBuffer,
        dlogits: &GpuBuffer,
        rows: u32,
        experts: u32,
        weight: f32,
    ) -> Result<()> {
        let total = rows * experts;
        let g = groups(total, 256);
        let (gx, gy) = grid(g);
        let p = params_router_balance(total, experts, weight, rows, gx);
        self.dispatch(
            &self.router_balance_bwd,
            enc,
            &[probs, fractions, dlogits],
            &p,
            total,
            (gx, gy, 1),
        )
    }

    pub fn tied_head_forward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        hidden: &GpuBuffer,
        embed: &GpuBuffer,
        out: &GpuBuffer,
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<()> {
        // `logits[M,N] = hidden[M,K] · embed[N,K]^T`. This was a scalar kernel
        // with one invocation per logit and a strided global read per FMA; at
        // the real shape it was the second largest forward term. It is the
        // blocked NT product, so the tiled kernel runs it.
        self.sgemm
            .dispatch_nt_overwrite(enc, hidden, embed, out, m, k, n)
    }

    pub fn tied_head_backward(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dlogits: &GpuBuffer,
        embed: &GpuBuffer,
        hidden: &GpuBuffer,
        dh: &GpuBuffer,
        dembed: &GpuBuffer,
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<()> {
        // dh[M,K] = dlogits[M,N] · embed[N,K]   (NN; embed is already [K,N])
        self.sgemm.dispatch_nn(enc, dlogits, embed, dh, m, n, k)?;
        // dembed[N,K] += dlogits[M,N]^T · hidden[M,K]   (TN, accumulating:
        // the token-gather scatter writes the same table).
        self.sgemm
            .dispatch_tn(enc, dlogits, hidden, dembed, m, n, k)
    }
}

fn params_router_fwd(rows: u32, experts: u32) -> Vec<u8> {
    [
        rows.to_le_bytes(),
        experts.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
    ]
    .concat()
}

fn params_router_mask(rows: u32, expert: u32) -> Vec<u8> {
    [
        rows.to_le_bytes(),
        expert.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
    ]
    .concat()
}

fn params_router(numel: u32, experts: u32, grid_x: u32) -> Vec<u8> {
    [
        numel.to_le_bytes(),
        experts.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        grid_x.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
    ]
    .concat()
}

fn params_router_balance(numel: u32, experts: u32, weight: f32, rows: u32, grid_x: u32) -> Vec<u8> {
    [
        numel.to_le_bytes(),
        experts.to_le_bytes(),
        weight.to_le_bytes(),
        rows.to_le_bytes(),
        grid_x.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
    ]
    .concat()
}

fn params_loss_rows(vocab: u32, batch: u32) -> Vec<u8> {
    [
        vocab.to_le_bytes(),
        batch.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
    ]
    .concat()
}

fn params_loss_mean(batch: u32) -> Vec<u8> {
    [
        batch.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
    ]
    .concat()
}

fn params_rms(dim: u32, rows: u32, eps: f32, grid_x: u32) -> Vec<u8> {
    [
        dim.to_le_bytes(),
        rows.to_le_bytes(),
        eps.to_le_bytes(),
        0u32.to_le_bytes(),
        grid_x.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
    ]
    .concat()
}

fn params_mul(numel: u32, cols: u32, rows: u32, grid_x: u32) -> Vec<u8> {
    [
        numel.to_le_bytes(),
        cols.to_le_bytes(),
        rows.to_le_bytes(),
        0u32.to_le_bytes(),
        grid_x.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
    ]
    .concat()
}
fn params_concat(rows: u32, half: u32, grid_x: u32) -> Vec<u8> {
    [
        rows.to_le_bytes(),
        half.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        grid_x.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
    ]
    .concat()
}

fn params_n(numel: u32, grid_x: u32) -> Vec<u8> {
    [
        numel.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        grid_x.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
    ]
    .concat()
}

fn params_rope(
    seq: u32,
    heads: u32,
    head_dim: u32,
    theta: f32,
    offset: u32,
    grid_x: u32,
) -> Vec<u8> {
    [
        seq.to_le_bytes(),
        heads.to_le_bytes(),
        head_dim.to_le_bytes(),
        offset.to_le_bytes(),
        theta.to_le_bytes(),
        grid_x.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
    ]
    .concat()
}

fn params_gqa(seq: u32, heads: u32, kv_heads: u32, head_dim: u32, grid_x: u32) -> Vec<u8> {
    [
        seq.to_le_bytes(),
        heads.to_le_bytes(),
        kv_heads.to_le_bytes(),
        head_dim.to_le_bytes(),
        grid_x.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
    ]
    .concat()
}

fn params_attn(
    seq: u32,
    heads: u32,
    head_dim: u32,
    scale: f32,
    block_size: u32,
    head_offset: u32,
    kv_heads: u32,
) -> Vec<u8> {
    [
        seq.to_le_bytes(),
        heads.to_le_bytes(),
        head_dim.to_le_bytes(),
        scale.to_bits().to_le_bytes(),
        block_size.to_le_bytes(),
        head_offset.to_le_bytes(),
        kv_heads.to_le_bytes(),
        0u32.to_le_bytes(),
    ]
    .concat()
}

fn params_rirope(
    seq: u32,
    heads: u32,
    head_dim: u32,
    block_size: u32,
    anchor_stride: u32,
    theta: f32,
    pos_mode: u32,
    grid_x: u32,
) -> Vec<u8> {
    [
        seq.to_le_bytes(),
        heads.to_le_bytes(),
        head_dim.to_le_bytes(),
        block_size.to_le_bytes(),
        anchor_stride.to_le_bytes(),
        theta.to_bits().to_le_bytes(),
        pos_mode.to_le_bytes(),
        grid_x.to_le_bytes(),
    ]
    .concat()
}

fn params_emb(seq: u32, vocab: u32, hidden: u32, grid_x: u32) -> Vec<u8> {
    [
        seq.to_le_bytes(),
        vocab.to_le_bytes(),
        hidden.to_le_bytes(),
        0u32.to_le_bytes(),
        grid_x.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
        0u32.to_le_bytes(),
    ]
    .concat()
}

#[cfg(test)]
mod tests {
    use super::{
        grid, ATTENTION_BWD_A_TILED, ATTENTION_BWD_A_TILED_F16, ATTENTION_BWD_A_TILED_SHARED_BYTES,
        ATTENTION_BWD_B_TILED, ATTENTION_BWD_B_TILED_F16, ATTENTION_BWD_B_TILED_SHARED_BYTES,
        ATTENTION_FWD_TILED, ATTENTION_FWD_TILED_F16, MAX_WORKGROUPS,
    };

    /// The 8k-context panic: 8192 positions x 12 KV heads is 98,304 rows, over
    /// the 65,535-per-dimension cap. Folding over two dimensions must cover
    /// every row exactly once.
    #[test]
    fn rmsnorm_rows_above_the_grid_cap_fold_into_two_dimensions() {
        let rows = 8192u32 * 12;
        assert!(rows > MAX_WORKGROUPS);
        let (gx, gy) = grid(rows);
        assert_eq!(gx, MAX_WORKGROUPS);
        assert_eq!(gy, 2);
        let mut seen = vec![false; rows as usize];
        for y in 0..gy {
            for x in 0..gx {
                let row = y * gx + x;
                if row < rows {
                    assert!(!seen[row as usize], "row {row} dispatched twice");
                    seen[row as usize] = true;
                }
            }
        }
        assert!(seen.iter().all(|&s| s), "some rows were never dispatched");
    }

    #[test]
    fn grid_arithmetic_covers_every_element() {
        let cases = [
            1u32,
            256,
            MAX_WORKGROUPS * 256 - 1,
            MAX_WORKGROUPS * 256,
            MAX_WORKGROUPS * 256 + 1,
            25_165_824,
        ];
        for numel in cases {
            let g = (numel + 255) / 256;
            let (gx, gy) = grid(g);
            assert!(
                gx <= MAX_WORKGROUPS,
                "numel {numel}: gx {gx} exceeds the spec limit"
            );
            assert!(
                gy <= MAX_WORKGROUPS,
                "numel {numel}: gy {gy} exceeds the spec limit"
            );
            assert!(
                gx as u64 * gy as u64 * 256 >= numel as u64,
                "numel {numel}: grid {gx}x{gy}x256 covers less than the tensor"
            );
        }
    }

    #[test]
    fn tiled_attention_wgsl_parses_and_validates() {
        let src = ATTENTION_FWD_TILED;
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(src)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|error| panic!("{error:?}"));
    }

    #[test]
    fn tiled_attention_stays_under_32k_shared_memory() {
        // sK/sV 64*52 + sP 16*64, all f32.
        let words = 2 * 64 * 52 + 16 * 64;
        assert_eq!(words * 4, 30_720);
        assert!(words * 4 <= 32 * 1024);
    }

    #[test]
    fn tiled_backward_a_wgsl_parses_and_validates() {
        let src = ATTENTION_BWD_A_TILED;
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(src)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|error| panic!("{error:?}"));
    }

    #[test]
    fn tiled_backward_a_shared_memory_matches_declared_budget() {
        // sQ/sdO 2*16*52 + sK/sV 2*64*52 + sP 16*64, all f32.
        let words = 2 * 16 * 52 + 2 * 64 * 52 + 16 * 64;
        assert_eq!(words * 4, 37_376);
        assert_eq!(words * 4, ATTENTION_BWD_A_TILED_SHARED_BYTES);
        // Fits the T4's 64 KiB class and a 48 KiB device, so it is gated on
        // the reported workgroup storage limit rather than assumed.
        assert!(words * 4 < 48 * 1024);
    }

    #[test]
    fn tiled_backward_b_wgsl_parses_and_validates() {
        let src = ATTENTION_BWD_B_TILED;
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(src)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|error| panic!("{error:?}"));
    }

    #[test]
    fn tiled_backward_b_shared_memory_matches_declared_budget() {
        // sQ/sdO 2*16*52 + sP/sD 2*16*64, all f32.
        let words = 2 * 16 * 52 + 2 * 16 * 64;
        assert_eq!(words * 4, 14_848);
        assert_eq!(words * 4, ATTENTION_BWD_B_TILED_SHARED_BYTES);
        // Fits the portable 16 KiB WebGPU default, so only devices below that
        // fall back to the row dK/dV kernel.
        assert!(words * 4 <= 16 * 1024);
    }
    #[test]
    fn attention_fwd_tiled_f16_parses_and_validates() {
        let src = ATTENTION_FWD_TILED_F16;
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(src)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|error| panic!("{error:?}"));
    }

    #[test]
    fn attention_bwd_a_tiled_f16_parses_and_validates() {
        let src = ATTENTION_BWD_A_TILED_F16;
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(src)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|error| panic!("{error:?}"));
    }

    #[test]
    fn attention_bwd_b_tiled_f16_parses_and_validates() {
        let src = ATTENTION_BWD_B_TILED_F16;
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(src)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|error| panic!("{error:?}"));
    }
}
