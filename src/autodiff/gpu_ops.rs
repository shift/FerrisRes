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
struct P { seq: u32, heads: u32, head_dim: u32, scale: f32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> p: P;

// One workgroup per (t, h), 64 lanes. The QK dot and the weighted V sum are
// reductions over d, so every lane owns a strided slice of d; earlier versions
// ran the whole row on one invocation, which left 63 of 64 lanes idle at seq
// 1024. `scores` holds the normalised row so the V pass reads it instead of
// recomputing the dot a third time.
var<workgroup> scores: array<f32, 8192>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wid.x;
    let h = wid.y;
    let lane = lid.x;
    if (t >= p.seq || h >= p.heads) { return; }
    let base = (t * p.heads + h) * p.head_dim;

    for (var s = 0u; s <= t; s = s + 1u) {
        let kb = (s * p.heads + h) * p.head_dim;
        var partial = 0.0;
        for (var d = lane; d < p.head_dim; d = d + 64u) {
            partial = partial + q[base + d] * k[kb + d];
        }
        red[lane] = partial;
        workgroupBarrier();
        var stride = 32u;
        while (stride > 0u) {
            if (lane < stride) { red[lane] = red[lane] + red[lane + stride]; }
            workgroupBarrier();
            stride = stride / 2u;
        }
        if (lane == 0u) { scores[s] = red[0] * p.scale; }
        workgroupBarrier();
    }

    if (lane == 0u) {
        var mx = -1.0e30;
        for (var s = 0u; s <= t; s = s + 1u) { mx = max(mx, scores[s]); }
        var sum = 0.0;
        for (var s = 0u; s <= t; s = s + 1u) {
            let e = exp(scores[s] - mx);
            scores[s] = e;
            sum = sum + e;
        }
        for (var s = 0u; s <= t; s = s + 1u) { scores[s] = scores[s] / sum; }
    }
    workgroupBarrier();

    for (var d = lane; d < p.head_dim; d = d + 64u) {
        var acc = 0.0;
        for (var s = 0u; s <= t; s = s + 1u) {
            let kb = (s * p.heads + h) * p.head_dim;
            acc = acc + scores[s] * v[kb + d];
        }
        out[base + d] = acc;
    }
}
"#;

const ATTENTION_BWD_A: &str = r#"
struct P { seq: u32, heads: u32, head_dim: u32, scale: f32 }
@group(0) @binding(0) var<storage, read> dout: array<f32>;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> dq: array<f32>;
@group(0) @binding(5) var<storage, read_write> probs: array<f32>;
@group(0) @binding(6) var<storage, read_write> ds: array<f32>;
@group(0) @binding(7) var<uniform> p: P;

// One workgroup per (t, h). QK scores and the DO*V dots are reductions over d,
// so all 64 lanes work; only the row scalars (max, sum, weighted) stay on
// lane 0. The previous version computed both dots on one invocation, twice for
// QK, which is what made backward the largest phase.
var<workgroup> probs_s: array<f32, 8192>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wid.x;
    let h = wid.y;
    let lane = lid.x;
    if (t >= p.seq || h >= p.heads) { return; }
    let base = (t * p.heads + h) * p.head_dim;
    let row = (h * p.seq + t) * p.seq;

    // Pass 1: raw QK scores, then normalise on lane 0.
    for (var s = 0u; s <= t; s = s + 1u) {
        let kb = (s * p.heads + h) * p.head_dim;
        var partial = 0.0;
        for (var d = lane; d < p.head_dim; d = d + 64u) {
            partial = partial + q[base + d] * k[kb + d];
        }
        red[lane] = partial;
        workgroupBarrier();
        var stride = 32u;
        while (stride > 0u) {
            if (lane < stride) { red[lane] = red[lane] + red[lane + stride]; }
            workgroupBarrier();
            stride = stride / 2u;
        }
        if (lane == 0u) { probs_s[s] = red[0] * p.scale; }
        workgroupBarrier();
    }
    if (lane == 0u) {
        var mx = -1.0e30;
        for (var s = 0u; s <= t; s = s + 1u) { mx = max(mx, probs_s[s]); }
        var sum = 0.0;
        for (var s = 0u; s <= t; s = s + 1u) {
            let e = exp(probs_s[s] - mx);
            probs_s[s] = e;
            sum = sum + e;
        }
        for (var s = 0u; s <= t; s = s + 1u) {
            probs_s[s] = probs_s[s] / sum;
            probs[row + s] = probs_s[s];
        }
        for (var s = t + 1u; s < p.seq; s = s + 1u) { probs[row + s] = 0.0; }
    }
    workgroupBarrier();

    // Pass 2: dpv[s] = dout . v[s], reduced over d, kept in ds for pass 3.
    for (var s = 0u; s <= t; s = s + 1u) {
        let kb = (s * p.heads + h) * p.head_dim;
        var partial = 0.0;
        for (var d = lane; d < p.head_dim; d = d + 64u) {
            partial = partial + dout[base + d] * v[kb + d];
        }
        red[lane] = partial;
        workgroupBarrier();
        var stride = 32u;
        while (stride > 0u) {
            if (lane < stride) { red[lane] = red[lane] + red[lane + stride]; }
            workgroupBarrier();
            stride = stride / 2u;
        }
        if (lane == 0u) { ds[row + s] = red[0]; }
        workgroupBarrier();
    }
    storageBarrier();
    if (lane == 0u) {
        var weighted = 0.0;
        for (var s = 0u; s <= t; s = s + 1u) { weighted = weighted + probs_s[s] * ds[row + s]; }
        for (var s = 0u; s <= t; s = s + 1u) {
            ds[row + s] = probs_s[s] * (ds[row + s] - weighted);
        }
        for (var s = t + 1u; s < p.seq; s = s + 1u) { ds[row + s] = 0.0; }
    }
    storageBarrier();

    // Pass 3: dq[t,h,d] = sum_s ds[t,s] * scale * k[s,h,d].
    for (var d = lane; d < p.head_dim; d = d + 64u) {
        var acc = 0.0;
        for (var s = 0u; s <= t; s = s + 1u) {
            let kb = (s * p.heads + h) * p.head_dim;
            acc = acc + ds[row + s] * p.scale * k[kb + d];
        }
        dq[base + d] = dq[base + d] + acc;
    }
}
"#;

const ATTENTION_BWD_B: &str = r#"
struct P { seq: u32, heads: u32, head_dim: u32, scale: f32 }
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
    let h = wid.y;
    let lane = lid.x;
    if (s >= p.seq || h >= p.heads) { return; }
    let base = (s * p.heads + h) * p.head_dim;
    // dk[s,h,d] and dv[s,h,d] only sum over t, so every lane owns a distinct
    // d. Chunking by 64 covers head_dim 128/256; the t order is unchanged and
    // each lane still writes its own element, so no atomics are involved.
    for (var d = lane; d < p.head_dim; d = d + 64u) {
        var dk_acc = 0.0;
        var dv_acc = 0.0;
        for (var t = s; t < p.seq; t = t + 1u) {
            let tb = (t * p.heads + h) * p.head_dim;
            let row = (h * p.seq + t) * p.seq;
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

const TIED_HEAD_FWD: &str = r#"
struct P { m: u32, k: u32, n: u32, _pad: u32, grid_x: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read> hidden: array<f32>;
@group(0) @binding(1) var<storage, read> embed: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    let total = p.m * p.n;
    if (i >= total) { return; }
    let row = i / p.n;
    let col = i % p.n;
    var acc: f32 = 0.0;
    for (var c: u32 = 0u; c < p.k; c = c + 1u) {
        acc = acc + hidden[row * p.k + c] * embed[col * p.k + c];
    }
    out[i] = acc;
}
"#;

const TIED_HEAD_GRAD_A: &str = r#"
struct P { m: u32, k: u32, n: u32, _pad: u32, grid_x: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read> dlogits: array<f32>;
@group(0) @binding(1) var<storage, read> embed: array<f32>;
@group(0) @binding(2) var<storage, read_write> dh: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    let total = p.m * p.k;
    if (i >= total) { return; }
    let row = i / p.k;
    let col = i % p.k;
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < p.n; j = j + 1u) {
        // embed is [vocab=n, hidden=k].
        acc = acc + dlogits[row * p.n + j] * embed[j * p.k + col];
    }
    dh[i] = dh[i] + acc;
}
"#;

const TIED_HEAD_GRAD_B: &str = r#"
struct P { m: u32, k: u32, n: u32, _pad: u32, grid_x: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read> dlogits: array<f32>;
@group(0) @binding(1) var<storage, read> hidden: array<f32>;
@group(0) @binding(2) var<storage, read_write> dembed: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wid.y * p.grid_x + wid.x) * 256u + lid.x;
    let total = p.n * p.k;
    if (i >= total) { return; }
    let j = i / p.k;
    let col = i % p.k;
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < p.m; t = t + 1u) {
        acc = acc + dlogits[t * p.n + j] * hidden[t * p.k + col];
    }
    dembed[i] = dembed[i] + acc;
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
    silu_mul_fwd: Kernel,
    silu_mul_bwd: Kernel,
    rope_fwd: Kernel,
    rope_bwd: Kernel,
    gqa_fwd: Kernel,
    gqa_bwd: Kernel,
    attention_fwd: Kernel,
    attention_bwd_a: Kernel,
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
    router_top1_bwd: Kernel,
    tied_head_fwd: Kernel,
    tied_head_grad_a: Kernel,
    tied_head_grad_b: Kernel,
    params_pool: crate::compute::params_pool::ParamsPool,
}

impl TrainOps {
    pub fn new(device: Arc<Device>, queue: Arc<Queue>) -> Self {
        let d = device.as_ref();
        let params_pool = crate::compute::params_pool::ParamsPool::new(&device, &queue, 32, 4096)
            .expect("train ops params pool");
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
                ATTENTION_FWD,
                "main",
                &[true, true, true, false],
                true,
            ),
            attention_bwd_a: kernel(
                d,
                "attention_bwd_a",
                ATTENTION_BWD_A,
                "main",
                &[true, true, true, true, false, false, false],
                true,
            ),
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
            router_top1_bwd: kernel(
                d,
                "router_top1_bwd",
                ROUTER_TOP1_BWD,
                "main",
                &[true, true, true, false],
                true,
            ),
            tied_head_fwd: kernel(
                d,
                "tied_head_fwd",
                TIED_HEAD_FWD,
                "main",
                &[true, true, false],
                true,
            ),
            tied_head_grad_a: kernel(
                d,
                "tied_head_grad_a",
                TIED_HEAD_GRAD_A,
                "main",
                &[true, true, false],
                true,
            ),
            tied_head_grad_b: kernel(
                d,
                "tied_head_grad_b",
                TIED_HEAD_GRAD_B,
                "main",
                &[true, true, false],
                true,
            ),
            device,
            queue,
            params_pool,
        }
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.device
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
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("train_op"),
            timestamp_writes: None,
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
        if head_dim > 256 {
            return Err(crate::error::FerrisResError::Device(format!(
                "attention head_dim {head_dim} exceeds the 256 accumulator slots"
            )));
        }
        let p = params_attn(seq, heads, head_dim, scale);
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
        if head_dim == 0 {
            return Err(crate::error::FerrisResError::Device(
                "attention head_dim must be non-zero".into(),
            ));
        }
        let p = params_attn(seq, heads, head_dim, scale);
        let elements = seq * heads * head_dim;
        self.dispatch(
            &self.attention_bwd_a,
            enc,
            &[dout, q, k, v, dq, probs, ds],
            &p,
            elements,
            (seq, heads, 1),
        )?;
        self.dispatch(
            &self.attention_bwd_b,
            enc,
            &[q, dout, probs, ds, dk, dv],
            &p,
            elements,
            (seq, heads, 1),
        )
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
        let total = m * n;
        let g = groups(total, 256);
        let (gx, gy) = grid(g);
        let p = params_tied(m, k, n, gx);
        self.dispatch(
            &self.tied_head_fwd,
            enc,
            &[hidden, embed, out],
            &p,
            total,
            (gx, gy, 1),
        )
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
        let a_total = m * k;
        let ga = groups(a_total, 256);
        let (gx, gy) = grid(ga);
        let p = params_tied(m, k, n, gx);
        self.dispatch(
            &self.tied_head_grad_a,
            enc,
            &[dlogits, embed, dh],
            &p,
            a_total,
            (gx, gy, 1),
        )?;
        let b_total = n * k;
        let gb = groups(b_total, 256);
        let (gx, gy) = grid(gb);
        let p = params_tied(m, k, n, gx);
        self.dispatch(
            &self.tied_head_grad_b,
            enc,
            &[dlogits, hidden, dembed],
            &p,
            b_total,
            (gx, gy, 1),
        )
    }
}

fn params_tied(m: u32, k: u32, n: u32, grid_x: u32) -> Vec<u8> {
    [
        m.to_le_bytes(),
        k.to_le_bytes(),
        n.to_le_bytes(),
        0u32.to_le_bytes(),
        grid_x.to_le_bytes(),
        0u32.to_le_bytes(),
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

fn params_attn(seq: u32, heads: u32, head_dim: u32, scale: f32) -> Vec<u8> {
    [
        seq.to_le_bytes(),
        heads.to_le_bytes(),
        head_dim.to_le_bytes(),
        scale.to_le_bytes(),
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
    use super::{grid, MAX_WORKGROUPS};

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
}
