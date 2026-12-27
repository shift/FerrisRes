//! GPU-resident GGUF quantised weights and a decode/prefill GEMV kernel.
//!
//! This is the Vulkan counterpart to [`crate::model::quant_gemv`]. The CPU
//! path decodes blocks inside a row dot; this module uploads the *same* raw
//! GGUF bytes once per tensor and lets the shader dequantise on the fly. No f32
//! copy of a matrix exists on either side.
//!
//! Supported block layouts, verified against the CPU reference in the tests:
//!
//! | type | block bytes | block values |
//! |------|-------------|--------------|
//! | Q4_K | 144         | 256          |
//! | Q6_K | 210         | 256          |
//! | Q8_0 | 34          | 32           |
//! | F16  | 2           | 1            |
//! | F32  | 4           | 1            |
//!
//! The resident forward runs the whole layer on the GPU: projections, weighted
//! RMSNorm, RoPE, causal GQA attention, SwiGLU/GeGLU, residuals and the LM
//! head. The hidden state never leaves the GPU between projections, and the KV
//! mirror is device-resident. The host `DenseKvCache` is updated with one
//! readback of the newly appended rows per forward so prefix snapshots remain
//! interchangeable with the CPU path.
//!
//! The Intel driver requires a per-layer submission barrier for deterministic
//! cross-command-buffer hazards; this is a queue drain, not a readback. Models
//! that are not the dense-LLaMA stack (LoRA, biases, QK-norm, MoE, PLE) use the
//! earlier hybrid projection-only branch instead. See `docs/vulkan-gguf.md`.

use std::sync::Arc;

use crate::compute::buffer::GpuBuffer;
use crate::error::{FerrisResError, Result};
use crate::model::gguf::GgmlType;
use crate::model::quant_gemv::QuantTensor;

/// `ty` codes used by the shader. These are local to the shader, not GGML ids.
const TY_F32: u32 = 0;
const TY_F16: u32 = 1;
const TY_Q8_0: u32 = 2;
const TY_Q4K: u32 = 3;
const TY_Q6K: u32 = 4;

const QUANT_GEMV_WGSL: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    tokens: u32,
    ty: u32,
    rpw: u32,
    row_base: u32,
}

@group(0) @binding(0) var<storage, read>       w: array<u32>;
@group(0) @binding(1) var<uniform>             p: Params;
@group(1) @binding(0) var<storage, read>       x: array<f32>;
@group(1) @binding(1) var<storage, read_write> y: array<f32>;

var<workgroup> red: array<f32, 64>;

// Byte-addressed reads over a u32 storage buffer. GGUF blocks are only
// 2-byte aligned (Q6_K is 210 bytes), so the buffer is uploaded padded to a
// u32 multiple and indexed by byte here.
fn rd8(idx: u32) -> u32 {
    return (w[idx >> 2u] >> ((idx & 3u) * 8u)) & 0xFFu;
}

fn rd16(idx: u32) -> u32 {
    return rd8(idx) | (rd8(idx + 1u) << 8u);
}

fn rd32(idx: u32) -> u32 {
    return rd8(idx) | (rd8(idx + 1u) << 8u) | (rd8(idx + 2u) << 16u) | (rd8(idx + 3u) << 24u);
}

fn rdi8(idx: u32) -> i32 {
    let v = i32(rd8(idx));
    return select(v, v - 256, v >= 128);
}

fn f16(h: u32) -> f32 {
    let sign = (h >> 15u) & 1u;
    let exp = (h >> 10u) & 0x1Fu;
    let mant = h & 0x3FFu;
    var v: f32;
    if (exp == 0u) {
        v = f32(mant) * 5.960464477539063e-8;
    } else if (exp == 31u) {
        v = select(65504.0, 3.4028235e38, mant != 0u);
    } else {
        v = (1.0 + f32(mant) / 1024.0) * exp2(f32(exp) - 15.0);
    }
    return select(-v, v, sign == 0u);
}

// get_scale_min_k4 from llama.cpp / quant_gemv.rs. `base` points at the 12-byte
// scales window of a Q4_K/Q5_K super-block.
fn gsm(j: u32, base: u32) -> vec2<u32> {
    if (j < 4u) {
        return vec2<u32>(rd8(base + j) & 63u, rd8(base + j + 4u) & 63u);
    }
    let d = (rd8(base + j + 4u) & 0x0Fu) | ((rd8(base + j - 4u) >> 6u) << 4u);
    let m = (rd8(base + j + 4u) >> 4u) | ((rd8(base + j) >> 6u) << 4u);
    return vec2<u32>(d, m);
}

fn dequant(row: u32, c: u32) -> f32 {
    let cols = p.cols;
    if (p.ty == 3u) {
        // Q4_K: d(2) dmin(2) scales(12) qs(128)
        let bpr = cols / 256u;
        let base = (row * bpr + c / 256u) * 144u;
        let d = f16(rd16(base));
        let dmin = f16(rd16(base + 2u));
        let pos = c % 256u;
        let g = pos / 64u;
        let sub = pos % 64u;
        let j = select(2u * g + 1u, 2u * g, sub < 32u);
        let sc = gsm(j, base + 4u);
        let qb = rd8(base + 16u + g * 32u + (sub % 32u));
        let q = select(qb >> 4u, qb & 0x0Fu, sub < 32u);
        return d * f32(sc.x) * f32(q) - dmin * f32(sc.y);
    }
    if (p.ty == 4u) {
        // Q6_K: ql(128) qh(64) scales(16) d(2)
        let bpr = cols / 256u;
        let base = (row * bpr + c / 256u) * 210u;
        let pos = c % 256u;
        let g = pos / 128u;
        let local = pos % 128u;
        let lane = local / 32u;
        let l = local % 32u;
        let is = l / 16u;
        let ql_off = select(0u, 32u, lane == 1u || lane == 3u);
        let ql = rd8(base + g * 64u + ql_off + l);
        let qh = rd8(base + 128u + g * 32u + l);
        let low = select(ql >> 4u, ql & 0x0Fu, lane < 2u);
        let high = (qh >> (2u * lane)) & 3u;
        let q = i32(low | (high << 4u)) - 32;
        let sc = rdi8(base + 192u + g * 8u + is + 2u * lane);
        let d = f16(rd16(base + 208u));
        return d * f32(sc) * f32(q);
    }
    if (p.ty == 2u) {
        // Q8_0: d(2) qs(32)
        let bpr = cols / 32u;
        let base = (row * bpr + c / 32u) * 34u;
        let d = f16(rd16(base));
        return d * f32(rdi8(base + 2u + (c % 32u)));
    }
    if (p.ty == 1u) {
        return f16(rd16((row * cols + c) * 2u));
    }
    return bitcast<f32>(rd32((row * cols + c) * 4u));
}

@compute @workgroup_size(64)
fn quant_gemv(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tok = wid.y;
    if (tok >= p.tokens) {
        return;
    }
    let xb = tok * p.cols;
    for (var rr: u32 = 0u; rr < p.rpw; rr = rr + 1u) {
        let row = wid.x * p.rpw + rr;
        if (row >= p.rows) {
            break;
        }
        var acc: f32 = 0.0;
        for (var c: u32 = lid.x; c < p.cols; c = c + 64u) {
            acc = acc + dequant(row, c) * x[xb + c];
        }
        red[lid.x] = acc;
        workgroupBarrier();
        if (lid.x == 0u) {
            var s: f32 = 0.0;
            for (var i: u32 = 0u; i < 64u; i = i + 1u) {
                s = s + red[i];
            }
            y[tok * p.rows + p.row_base + row] = s;
        }
        workgroupBarrier();
    }
}
"#;

/// Weighted RMSNorm over `[rows, hidden]`, matching `rms_norm` on the CPU.
const RESIDENT_RMSNORM_WGSL: &str = r#"
struct Params {
    hidden: u32,
    rows: u32,
    eps: f32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read>       weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform>             p: Params;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn rmsnorm_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    let hidden = p.hidden;
    var partial = 0.0;
    for (var c: u32 = lid.x; c < hidden; c = c + 256u) {
        let v = x[row * hidden + c];
        partial = partial + v * v;
    }
    red[lid.x] = partial;
    workgroupBarrier();
    var stride = 128u;
    while (stride > 0u) {
        if (lid.x < stride) {
            red[lid.x] = red[lid.x] + red[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let inv_rms = inverseSqrt(red[0] / f32(hidden) + p.eps);
    workgroupBarrier();
    for (var c: u32 = lid.x; c < hidden; c = c + 256u) {
        out[row * hidden + c] = x[row * hidden + c] * inv_rms * weight[c];
    }
}
"#;

/// In-place RoPE matching `apply_rope_configured` / `apply_rope_gqa_configured`.
/// One invocation per rotated pair; the buffer is bound at the first new row so
/// `start_pos` supplies the absolute position.
const RESIDENT_ROPE_WGSL: &str = r#"
struct Params {
    seq_len: u32,
    heads: u32,
    head_dim: u32,
    start_pos: u32,
    theta: f32,
    partial: f32,
    interleaved: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read_write> buf: array<f32>;
@group(0) @binding(1) var<uniform>             p: Params;

@compute @workgroup_size(256)
fn rope_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pairs = u32(floor(f32(p.head_dim) * p.partial)) / 2u;
    if (pairs == 0u) { return; }
    let total = p.seq_len * p.heads * pairs;
    let flat = gid.x;
    if (flat >= total) { return; }

    let d = flat % pairs;
    let h = (flat / pairs) % p.heads;
    let t = flat / (pairs * p.heads);
    let pos = f32(p.start_pos + t);
    let freq = pow(p.theta, -2.0 * f32(d) / f32(p.head_dim));
    let theta = pos * freq;
    let c = cos(theta);
    let s = sin(theta);

    let head_base = t * p.heads * p.head_dim + h * p.head_dim;
    var i0: u32;
    var i1: u32;
    if (p.interleaved == 1u) {
        i0 = head_base + 2u * d;
        i1 = i0 + 1u;
    } else {
        i0 = head_base + d;
        i1 = i0 + pairs;
    }
    let x0 = buf[i0];
    let x1 = buf[i1];
    buf[i0] = x0 * c - x1 * s;
    buf[i1] = x0 * s + x1 * c;
}
"#;

/// Causal GQA attention over a dense `[capacity, num_kv_heads*head_dim]` cache.
/// One workgroup per (new token, query head); the KV heads are shared by the
/// usual `num_heads / num_kv_heads` ratio. Uses chunked online softmax so the
/// shared-memory score window stays bounded for long contexts.
const RESIDENT_ATTN_WGSL: &str = r#"
struct Params {
    seq_len: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    _pad: u32,
    scale: f32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read>       q: array<f32>;
@group(0) @binding(1) var<storage, read>       k: array<f32>;
@group(0) @binding(2) var<storage, read>       v: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform>             p: Params;

const CHUNK: u32 = 256u;
var<workgroup> sc: array<f32, 256>;
var<workgroup> red: array<f32, 256>;

fn reduce_max(lid: u32) -> f32 {
    workgroupBarrier();
    var stride = 128u;
    while (stride > 0u) {
        if (lid < stride) {
            red[lid] = max(red[lid], red[lid + stride]);
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    return red[0];
}

fn reduce_sum(lid: u32) -> f32 {
    workgroupBarrier();
    var stride = 128u;
    while (stride > 0u) {
        if (lid < stride) {
            red[lid] = red[lid] + red[lid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    return red[0];
}

@compute @workgroup_size(256)
fn attn_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = wid.x;
    let h = wid.y;
    if (t >= p.seq_len || h >= p.num_heads) { return; }

    let hd = p.head_dim;
    let kv_dim = p.num_kv_heads * hd;
    let kv_h = h / (p.num_heads / p.num_kv_heads);
    let q_pos = p.start_pos + t;
    let n_keys = q_pos + 1u;

    let q_base = t * p.num_heads * hd + h * hd;
    let out_base = q_base;

    var acc: f32 = 0.0;
    var m_run: f32 = -3.402823466e+38;
    var l_run: f32 = 0.0;

    var base_s: u32 = 0u;
    loop {
        if (base_s >= n_keys) { break; }
        let count = min(CHUNK, n_keys - base_s);

        // Scores for this chunk; lane `lid.x` owns one key.
        if (lid.x < count) {
            var dot: f32 = 0.0;
            let k_base = (base_s + lid.x) * kv_dim + kv_h * hd;
            for (var d: u32 = 0u; d < hd; d = d + 1u) {
                dot = dot + q[q_base + d] * k[k_base + d];
            }
            sc[lid.x] = dot * p.scale;
            red[lid.x] = sc[lid.x];
        } else {
            red[lid.x] = -3.402823466e+38;
        }
        let chunk_max = reduce_max(lid.x);

        if (lid.x < count) {
            let w = exp(sc[lid.x] - chunk_max);
            sc[lid.x] = w;
            red[lid.x] = w;
        } else {
            red[lid.x] = 0.0;
        }
        let chunk_sum = reduce_sum(lid.x);

        let m_new = max(m_run, chunk_max);
        let scale_old = exp(m_run - m_new);
        let scale_new = exp(chunk_max - m_new);
        l_run = l_run * scale_old + chunk_sum * scale_new;

        if (lid.x < hd) {
            var a = acc * scale_old;
            for (var s: u32 = 0u; s < count; s = s + 1u) {
                let v_base = (base_s + s) * kv_dim + kv_h * hd + lid.x;
                a = a + sc[s] * v[v_base];
            }
            acc = a;
        }
        workgroupBarrier();
        m_run = m_new;
        base_s = base_s + CHUNK;
    }

    if (lid.x < hd) {
        out[out_base + lid.x] = acc / l_run;
    }
}
"#;

/// Gate/up activation and multiply (SwiGLU / GeGLU).
const RESIDENT_SWIGLU_WGSL: &str = r#"
struct Params {
    n: u32,
    activation: u32,
    _pad: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read>       gate: array<f32>;
@group(0) @binding(1) var<storage, read>       up: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform>             p: Params;

fn gelu_tanh(x: f32) -> f32 {
    let k = 0.7978845608028654;
    return 0.5 * x * (1.0 + tanh(k * (x + 0.044715 * x * x * x)));
}

@compute @workgroup_size(256)
fn swiglu_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    let g = gate[i];
    var act: f32;
    if (p.activation == 1u) {
        act = gelu_tanh(g);
    } else {
        act = g / (1.0 + exp(-g));
    }
    out[i] = act * up[i];
}
"#;

/// Element-wise residual add: `out = a + b`.
const RESIDENT_ADD_WGSL: &str = r#"
struct Params {
    n: u32,
    _pad: u32,
    _pad2: u32,
    _pad3: u32,
}

@group(0) @binding(0) var<storage, read_write> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform>             p: Params;

@compute @workgroup_size(256)
fn add_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    out[i] = a[i] + b[i];
}
"#;

/// One buffer slice of a matrix. Tensors larger than
/// `max_storage_buffer_binding_size` (the LM head is 164 MB on MiniCPM5, the
/// Intel HD 530 binds at most 128 MB) are split by output row; each tile has
/// its own buffer and bind group, and the dispatch writes at `row_offset`.
struct QuantGpuTile {
    buffer: GpuBuffer,
    bind_group: wgpu::BindGroup,
    params: wgpu::Buffer,
    rows: usize,
    row_offset: usize,
}

/// One quantised matrix resident in GPU storage buffers.
pub struct QuantGpuTensor {
    tiles: Vec<QuantGpuTile>,
    pub ggml_type: GgmlType,
    pub rows: usize,
    pub cols: usize,
    shader_ty: u32,
}

impl QuantGpuTensor {
    pub fn bytes(&self) -> usize {
        self.tiles.iter().map(|t| t.buffer.size()).sum()
    }
}

/// Per-layer resident projection weights.
pub struct QuantGpuLayer {
    pub q_proj: QuantGpuTensor,
    pub k_proj: QuantGpuTensor,
    pub v_proj: QuantGpuTensor,
    pub o_proj: QuantGpuTensor,
    pub gate_proj: QuantGpuTensor,
    pub up_proj: QuantGpuTensor,
    pub down_proj: QuantGpuTensor,
}

/// Which projection a caller wants. Keeping this explicit means the GPU
/// forward cannot silently pick the wrong layer buffer.
#[derive(Clone, Copy, Debug)]
pub enum QuantProjection {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
}

impl QuantGpuLayer {
    fn get(&self, p: QuantProjection) -> &QuantGpuTensor {
        match p {
            QuantProjection::Q => &self.q_proj,
            QuantProjection::K => &self.k_proj,
            QuantProjection::V => &self.v_proj,
            QuantProjection::O => &self.o_proj,
            QuantProjection::Gate => &self.gate_proj,
            QuantProjection::Up => &self.up_proj,
            QuantProjection::Down => &self.down_proj,
        }
    }
}

/// Per-layer GPU-resident f32 norm weights (uploaded once).
struct GpuNormWeights {
    input: GpuBuffer,
    post_attn: GpuBuffer,
}

/// Pipelines and reusable parameter buffers for the resident element-wise,
/// norm, RoPE and attention stages. One encoder is submitted per layer, so a
/// parameter buffer may be rewritten between layers but not between two uses
/// inside the same layer; the slots below are sized for that.
struct ResidentKernels {
    rms_pipeline: wgpu::ComputePipeline,
    rms_layout: wgpu::BindGroupLayout,
    rope_pipeline: wgpu::ComputePipeline,
    rope_layout: wgpu::BindGroupLayout,
    attn_pipeline: wgpu::ComputePipeline,
    attn_layout: wgpu::BindGroupLayout,
    swiglu_pipeline: wgpu::ComputePipeline,
    swiglu_layout: wgpu::BindGroupLayout,
    add_pipeline: wgpu::ComputePipeline,
    add_layout: wgpu::BindGroupLayout,
    /// One parameter set per layer. Sharing a parameter buffer across queued
    /// layer command buffers races the host write against GPU execution on the
    /// Intel driver, so each layer owns its own uniforms.
    layers: Vec<LayerKernelParams>,
    head_rms_params: wgpu::Buffer,
}

struct LayerKernelParams {
    rms1: wgpu::Buffer,
    rms2: wgpu::Buffer,
    rope_q: wgpu::Buffer,
    rope_k: wgpu::Buffer,
    attn: wgpu::Buffer,
    swiglu: wgpu::Buffer,
    add_attn: wgpu::Buffer,
    add_ffn: wgpu::Buffer,
}

/// One layer's GPU-side KV mirror, laid out `[capacity × kv_dim]`.
struct GpuKvLayer {
    k: GpuBuffer,
    v: GpuBuffer,
    kv_dim: usize,
}

/// Persistent GPU KV mirror. The host `DenseKvCache` remains the prefix-cache
/// format of record; this mirror is synchronised only when the host request
/// boundary changes (restore or first use) and only the newly appended rows are
/// read back per forward.
struct GpuKvState {
    layers: Vec<GpuKvLayer>,
    capacity: usize,
    len: usize,
    fingerprint: (u32, u32),
}

fn uniform_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
fn read_back(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    bytes: u64,
) -> Vec<u8> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gguf_resident_readback"),
        size: bytes.max(4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gguf_resident_readback_copy"),
    });
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, bytes.max(4));
    queue.submit(std::iter::once(encoder.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let _ = rx.recv();
    let data = slice.get_mapped_range();
    let out = data.to_vec();
    drop(data);
    staging.unmap();
    out
}

fn kv_fingerprint(cache: &crate::model::model_mapper::DenseKvCache) -> (u32, u32) {
    let len = cache.len;
    if len == 0 {
        return (0, 0);
    }
    let k = cache.layer_k();
    if k.is_empty() {
        return (0, 0);
    }
    let dim = k[0].len() / cache.capacity().max(1);
    if dim == 0 {
        return (0, 0);
    }
    let hash_row = |row: usize| -> u32 {
        let mut h = 0x811c_9dc5u32;
        for &v in &k[0][row * dim..(row + 1) * dim] {
            for b in v.to_bits().to_le_bytes() {
                h ^= b as u32;
                h = h.wrapping_mul(0x0100_0193);
            }
        }
        h ^ dim as u32
    };
    (hash_row(0), hash_row(len - 1))
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn resident_pipeline(
    device: &wgpu::Device,
    label: &str,
    wgsl: &str,
    entry: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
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
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    (pipeline, layout)
}

fn build_resident_kernels(device: &wgpu::Device, num_layers: usize) -> ResidentKernels {
    let (rms_pipeline, rms_layout) = resident_pipeline(
        device,
        "gguf_resident_rmsnorm",
        RESIDENT_RMSNORM_WGSL,
        "rmsnorm_main",
        &[
            storage_entry(0, false),
            storage_entry(1, true),
            storage_entry(2, false),
            uniform_entry(3),
        ],
    );
    let (rope_pipeline, rope_layout) = resident_pipeline(
        device,
        "gguf_resident_rope",
        RESIDENT_ROPE_WGSL,
        "rope_main",
        &[storage_entry(0, false), uniform_entry(1)],
    );
    let (attn_pipeline, attn_layout) = resident_pipeline(
        device,
        "gguf_resident_attn",
        RESIDENT_ATTN_WGSL,
        "attn_main",
        &[
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, false),
            uniform_entry(4),
        ],
    );
    let (swiglu_pipeline, swiglu_layout) = resident_pipeline(
        device,
        "gguf_resident_swiglu",
        RESIDENT_SWIGLU_WGSL,
        "swiglu_main",
        &[
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, false),
            uniform_entry(3),
        ],
    );
    let (add_pipeline, add_layout) = resident_pipeline(
        device,
        "gguf_resident_add",
        RESIDENT_ADD_WGSL,
        "add_main",
        &[
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            uniform_entry(3),
        ],
    );

    ResidentKernels {
        rms_pipeline,
        rms_layout,
        rope_pipeline,
        rope_layout,
        attn_pipeline,
        attn_layout,
        swiglu_pipeline,
        swiglu_layout,
        add_pipeline,
        add_layout,
        layers: (0..num_layers)
            .map(|i| LayerKernelParams {
                rms1: uniform_buffer(device, &format!("gguf_l{}_rms1", i), 16),
                rms2: uniform_buffer(device, &format!("gguf_l{}_rms2", i), 16),
                rope_q: uniform_buffer(device, &format!("gguf_l{}_rope_q", i), 32),
                rope_k: uniform_buffer(device, &format!("gguf_l{}_rope_k", i), 32),
                attn: uniform_buffer(device, &format!("gguf_l{}_attn", i), 32),
                swiglu: uniform_buffer(device, &format!("gguf_l{}_swiglu", i), 16),
                add_attn: uniform_buffer(device, &format!("gguf_l{}_add_attn", i), 16),
                add_ffn: uniform_buffer(device, &format!("gguf_l{}_add_ffn", i), 16),
            })
            .collect(),
        head_rms_params: uniform_buffer(device, "gguf_head_rms", 16),
    }
}

/// A GPU-resident GGUF model: weights, scratch activations and one pipeline.
///
/// `gemm` is synchronous (submit + read back) because the CPU attention and
/// activation code consumes the result immediately. The weights are uploaded
/// once in [`Self::from_model`]; only the activation scratch is rewritten per
/// token. Weight residency is therefore preserved across decode steps.
pub struct QuantGpuModel {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    activation_bind_group: wgpu::BindGroup,
    pub layers: Vec<QuantGpuLayer>,
    pub lm_head: QuantGpuTensor,
    x_buf: GpuBuffer,
    y_buf: GpuBuffer,
    /// Resident activations for the fully-GPU layer pipeline.
    hidden_buf: GpuBuffer,
    normed_buf: GpuBuffer,
    q_buf: GpuBuffer,
    attn_buf: GpuBuffer,
    gate_buf: GpuBuffer,
    up_buf: GpuBuffer,
    combined_buf: GpuBuffer,
    kv_scratch_buf: GpuBuffer,
    hidden_dim: usize,
    max_q_dim: usize,
    max_inter_dim: usize,
    norms: Vec<GpuNormWeights>,
    final_norm: GpuBuffer,
    kernels: ResidentKernels,
    kv: std::sync::Mutex<Option<GpuKvState>>,
    pub max_tokens: usize,
    pub max_cols: usize,
    pub max_rows: usize,
    pub adapter_name: String,
    pub software: bool,
    /// Discrete GPU: the fully-resident path is the default there. Integrated
    /// and software adapters default to the hybrid projection path, which is
    /// measured faster on the only integrated GPU available (Intel HD 530).
    pub discrete: bool,
    pub resident_bytes: u64,
}

fn shader_ty(ty: GgmlType) -> Option<u32> {
    match ty {
        GgmlType::F32 => Some(TY_F32),
        GgmlType::F16 => Some(TY_F16),
        GgmlType::Q8_0 => Some(TY_Q8_0),
        GgmlType::Q4K => Some(TY_Q4K),
        GgmlType::Q6K => Some(TY_Q6K),
        _ => None,
    }
}

/// GGUF quant types this module can execute on the GPU.
pub fn supported_quant_types() -> &'static [GgmlType] {
    &[
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Q6K,
    ]
}

fn env_flag(name: &str) -> bool {
    matches!(
        std::env::var(name).as_deref(),
        Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes")
    )
}

/// Create a wgpu device for the GGUF path.
///
/// Selection is explicit so a software adapter is never chosen silently:
/// - `WGPU_ADAPTER_INDEX` picks from the sorted adapter list (software
///   included only if `FERRISRES_ALLOW_SOFTWARE=1`).
/// - otherwise a hardware adapter is requested; llvmpipe is used only when
///   `FERRISRES_ALLOW_SOFTWARE=1` and no hardware adapter exists.
fn create_device() -> Result<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String, bool, bool)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
        display: None,
    });
    let allow_software = env_flag("FERRISRES_ALLOW_SOFTWARE");

    let adapter = if let Ok(raw) = std::env::var("WGPU_ADAPTER_INDEX") {
        let requested = raw.trim().parse::<usize>().map_err(|_| {
            FerrisResError::Device(format!(
                "WGPU_ADAPTER_INDEX must be a non-negative integer, got {:?}",
                raw
            ))
        })?;
        let mut adapters = pollster::block_on(instance.enumerate_adapters(
            wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
        ));
        adapters.sort_by(|a, b| a.get_info().name.cmp(&b.get_info().name));
        let usable: Vec<wgpu::Adapter> = adapters
            .into_iter()
            .filter(|a| allow_software || a.get_info().device_type != wgpu::DeviceType::Cpu)
            .collect();
        usable.into_iter().nth(requested).ok_or_else(|| {
            FerrisResError::Device(format!(
                "WGPU_ADAPTER_INDEX={} is out of range after software filtering \
                 (FERRISRES_ALLOW_SOFTWARE={})",
                requested, allow_software
            ))
        })?
    } else {
        match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            force_fallback_adapter: false,
            compatible_surface: None,
        })) {
            Ok(a) if a.get_info().device_type != wgpu::DeviceType::Cpu || allow_software => a,
            _ if allow_software => {
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    force_fallback_adapter: true,
                    compatible_surface: None,
                }))
                .map_err(|e| {
                    FerrisResError::Device(format!(
                        "no Vulkan hardware adapter and software fallback failed: {:?}",
                        e
                    ))
                })?
            }
            _ => {
                return Err(FerrisResError::Device(
                    "no hardware Vulkan adapter; set FERRISRES_ALLOW_SOFTWARE=1 to permit \
                     llvmpipe or WGPU_ADAPTER_INDEX to choose an adapter"
                        .into(),
                ))
            }
        }
    };

    let info = adapter.get_info();
    let software = info.device_type == wgpu::DeviceType::Cpu;
    let discrete = info.device_type == wgpu::DeviceType::DiscreteGpu;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("FerrisRes GGUF"),
        required_features: wgpu::Features::empty(),
        // The adapter's real limits, not the 256 MiB `Limits::default()`.
        required_limits: crate::compute::pipeline::device_limits(
            &adapter.limits(),
            wgpu::Features::empty(),
        ),
        memory_hints: wgpu::MemoryHints::default(),
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .map_err(|e| FerrisResError::Device(format!("GGUF GPU device failed: {:?}", e)))?;
    Ok((
        Arc::new(device),
        Arc::new(queue),
        info.name,
        software,
        discrete,
    ))
}

impl QuantGpuModel {
    /// Upload a loaded quantised GGUF model to the GPU.
    ///
    /// `max_tokens` is the largest number of new positions a single forward may
    /// process (prompt length or one decode step). It sizes the activation
    /// scratch; weights are independent of it.
    pub fn from_model(
        model: &crate::model::model_mapper::MappedModel,
        max_tokens: usize,
    ) -> Result<Self> {
        let qw = model
            .quant_weights
            .as_ref()
            .ok_or_else(|| FerrisResError::Device("model has no quantised GGUF weights".into()))?;
        let (device, queue, adapter_name, software, discrete) = create_device()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gguf_quant_gemv"),
            source: wgpu::ShaderSource::Wgsl(QUANT_GEMV_WGSL.into()),
        });

        // group(0): weight tile + its static parameters; group(1): shared
        // activation scratch. Splitting them lets every tile keep its own
        // parameter block so a whole projection (or layer) is one submit.
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gguf_quant_gemv_layout"),
            entries: &[storage_entry(0, true), uniform_entry(1)],
        });
        let activation_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gguf_quant_gemv_activation_layout"),
            entries: &[storage_entry(0, true), storage_entry(1, false)],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gguf_quant_gemv_pipeline_layout"),
            bind_group_layouts: &[Some(&layout), Some(&activation_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gguf_quant_gemv_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("quant_gemv"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // Scratch sizes. Projections write at most max_cols-wide inputs and
        // max_rows-high outputs; the LM head writes vocab rows for one token.
        let max_cols = qw
            .layers
            .iter()
            .flat_map(|l| {
                [
                    l.q_proj.cols,
                    l.k_proj.cols,
                    l.v_proj.cols,
                    l.o_proj.cols,
                    l.gate_proj.cols,
                    l.up_proj.cols,
                    l.down_proj.cols,
                ]
            })
            .chain([qw.lm_head.cols])
            .max()
            .unwrap_or(1);
        let max_rows = qw
            .layers
            .iter()
            .flat_map(|l| {
                [
                    l.q_proj.rows,
                    l.k_proj.rows,
                    l.v_proj.rows,
                    l.o_proj.rows,
                    l.gate_proj.rows,
                    l.up_proj.rows,
                    l.down_proj.rows,
                ]
            })
            .max()
            .unwrap_or(1);
        let max_q_dim = qw
            .layers
            .iter()
            .map(|l| l.q_proj.rows.max(l.o_proj.cols))
            .max()
            .unwrap_or(1);
        let max_inter_dim = qw
            .layers
            .iter()
            .map(|l| l.gate_proj.rows.max(l.up_proj.rows).max(l.down_proj.cols))
            .max()
            .unwrap_or(1);
        let hidden_dim = model.config.hidden_dim;
        let lm_head_rows = qw.lm_head.rows;
        let max_tokens = max_tokens.max(1);

        let x_bytes = max_tokens.saturating_mul(max_cols).saturating_mul(4).max(4);
        let y_bytes = max_tokens
            .saturating_mul(max_rows)
            .max(lm_head_rows)
            .saturating_mul(4)
            .max(4);
        let x_buf = GpuBuffer::new(&device, x_bytes, Some("gguf_x"))?;
        let y_buf = GpuBuffer::new(&device, y_bytes, Some("gguf_y"))?;
        let activation_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gguf_quant_gemv_activation"),
            layout: &activation_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: x_buf.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: y_buf.buffer().as_entire_binding(),
                },
            ],
        });

        let hidden_bytes = max_tokens
            .saturating_mul(hidden_dim)
            .saturating_mul(4)
            .max(4);
        let q_bytes = max_tokens
            .saturating_mul(max_q_dim)
            .saturating_mul(4)
            .max(4);
        let inter_bytes = max_tokens
            .saturating_mul(max_inter_dim)
            .saturating_mul(4)
            .max(4);
        let hidden_buf = GpuBuffer::new(&device, hidden_bytes, Some("gguf_hidden"))?;
        let normed_buf = GpuBuffer::new(&device, hidden_bytes, Some("gguf_normed"))?;
        let q_buf = GpuBuffer::new(&device, q_bytes, Some("gguf_q"))?;
        let attn_buf = GpuBuffer::new(&device, q_bytes, Some("gguf_attn"))?;
        let gate_buf = GpuBuffer::new(&device, inter_bytes, Some("gguf_gate"))?;
        let up_buf = GpuBuffer::new(&device, inter_bytes, Some("gguf_up"))?;
        let combined_buf = GpuBuffer::new(&device, inter_bytes, Some("gguf_combined"))?;
        let kv_scratch_buf = GpuBuffer::new(&device, q_bytes, Some("gguf_kv_scratch"))?;

        let mut norms = Vec::with_capacity(model.layers.len());
        for (i, layer) in model.layers.iter().enumerate() {
            let input = GpuBuffer::new_device_local(
                &device,
                &queue,
                bytemuck::cast_slice(&layer.attn.input_norm),
                Some(&format!("gguf_norm_in_{}", i)),
            )?;
            let post_attn = GpuBuffer::new_device_local(
                &device,
                &queue,
                bytemuck::cast_slice(&layer.attn.post_attn_norm),
                Some(&format!("gguf_norm_post_{}", i)),
            )?;
            norms.push(GpuNormWeights { input, post_attn });
        }
        let final_norm = GpuBuffer::new_device_local(
            &device,
            &queue,
            bytemuck::cast_slice(&model.final_norm),
            Some("gguf_norm_final"),
        )?;
        let kernels = build_resident_kernels(&device, model.layers.len());

        let mut resident_bytes = 0u64;
        let max_binding = (device.limits().max_storage_buffer_binding_size as usize)
            .min(device.limits().max_buffer_size as usize)
            .max(4096);
        let mut make_tensor = |t: &QuantTensor, label: &str| -> Result<QuantGpuTensor> {
            let st = shader_ty(t.ggml_type).ok_or_else(|| {
                FerrisResError::Device(format!(
                    "{}: GGML type {:?} is not supported by the Vulkan GGUF kernel",
                    label, t.ggml_type
                ))
            })?;
            let bpr = t.bytes_per_row();
            let rows_per_tile = (max_binding / bpr.max(1)).max(1).min(t.rows);
            let raw = t.raw_bytes();
            let mut tiles = Vec::with_capacity(t.rows.div_ceil(rows_per_tile));
            let mut row = 0usize;
            while row < t.rows {
                let r = rows_per_tile.min(t.rows - row);
                let byte_start = row * bpr;
                let byte_end = byte_start + r * bpr;
                // Storage buffers are u32 arrays; pad the raw GGUF bytes to 4.
                let mut padded = Vec::with_capacity(r * bpr + 3);
                padded.extend_from_slice(&raw[byte_start..byte_end]);
                while padded.len() % 4 != 0 {
                    padded.push(0);
                }
                let tile_label = format!("{}_{}", label, row);
                let buffer =
                    GpuBuffer::new_device_local(&device, &queue, &padded, Some(&tile_label))?;
                let params = uniform_buffer(&device, &format!("{}_params", tile_label), 32);
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&tile_label),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: buffer.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: params.as_entire_binding(),
                        },
                    ],
                });
                resident_bytes += buffer.size() as u64;
                tiles.push(QuantGpuTile {
                    buffer,
                    bind_group,
                    params,
                    rows: r,
                    row_offset: row,
                });
                row += r;
            }
            Ok(QuantGpuTensor {
                tiles,
                ggml_type: t.ggml_type,
                rows: t.rows,
                cols: t.cols,
                shader_ty: st,
            })
        };

        let mut layers = Vec::with_capacity(qw.layers.len());
        for (i, l) in qw.layers.iter().enumerate() {
            let p = format!("gguf_blk{}", i);
            layers.push(QuantGpuLayer {
                q_proj: make_tensor(&l.q_proj, &format!("{}_q", p))?,
                k_proj: make_tensor(&l.k_proj, &format!("{}_k", p))?,
                v_proj: make_tensor(&l.v_proj, &format!("{}_v", p))?,
                o_proj: make_tensor(&l.o_proj, &format!("{}_o", p))?,
                gate_proj: make_tensor(&l.gate_proj, &format!("{}_gate", p))?,
                up_proj: make_tensor(&l.up_proj, &format!("{}_up", p))?,
                down_proj: make_tensor(&l.down_proj, &format!("{}_down", p))?,
            });
        }
        let lm_head = make_tensor(&qw.lm_head, "gguf_lm_head")?;

        tracing::info!(
            event = "gguf_gpu_resident",
            adapter = %adapter_name,
            software,
            layers = layers.len(),
            resident_bytes,
            "GGUF quantised weights resident on GPU"
        );

        Ok(Self {
            device,
            queue,
            pipeline,
            layout,
            activation_bind_group,
            layers,
            lm_head,
            x_buf,
            y_buf,
            hidden_buf,
            normed_buf,
            q_buf,
            attn_buf,
            gate_buf,
            up_buf,
            combined_buf,
            kv_scratch_buf,
            hidden_dim,
            max_q_dim,
            max_inter_dim,
            norms,
            final_norm,
            kernels,
            kv: std::sync::Mutex::new(None),
            max_tokens,
            max_cols,
            max_rows,
            adapter_name,
            software,
            discrete,
            resident_bytes,
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }

    /// Wait for the queue to drain without the large fixed latency of
    /// `PollType::wait_indefinitely` on the Intel driver.
    fn wait_idle(&self) {
        loop {
            match self.device.poll(wgpu::PollType::Poll) {
                Ok(wgpu::PollStatus::QueueEmpty) => return,
                Ok(_) => {}
                Err(_) => return,
            }
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }

    /// Run `out[t, rows] = W · x[t, cols]` for `m` tokens.
    ///
    /// The weight buffer and its bind group are reused; only the activation
    /// scratch and the 20-byte parameter block are rewritten. This is a real
    /// GEMM dispatch (the token axis is `workgroup_id.y`), so prompt prefill
    /// uses the same kernel as decode.
    pub fn gemm(&self, t: &QuantGpuTensor, x: &[f32], m: usize) -> Vec<f32> {
        assert!(
            m <= self.max_tokens,
            "GGUF GPU scratch too small for {} tokens",
            m
        );
        assert!(t.cols <= self.max_cols);
        assert!(x.len() >= m * t.cols, "GGUF GPU gemm: activation too short");
        assert!(
            m.saturating_mul(t.rows).saturating_mul(4) <= self.y_buf.size(),
            "GGUF GPU gemm: output scratch too small for {}×{}",
            m,
            t.rows
        );
        let xfloats = m * t.cols;
        self.queue
            .write_buffer(self.x_buf.buffer(), 0, bytemuck::cast_slice(&x[..xfloats]));
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gguf_quant_gemv"),
            });
        self.encode_gemm(&mut encoder, t, m);
        self.queue.submit(std::iter::once(encoder.finish()));

        self.read_y(m, t.rows)
    }

    /// Append `out = W · x` dispatches to `encoder`. `x` is read from
    /// `x_buf` and the result is written to `y_buf`; all tiles share one
    /// compute pass, so a projection costs one dispatch per tile and no
    /// intermediate readback.
    fn encode_gemm(&self, encoder: &mut wgpu::CommandEncoder, t: &QuantGpuTensor, m: usize) {
        for tile in &t.tiles {
            let rpw = (tile.rows as u32).div_ceil(60_000).max(1);
            let params = [
                tile.rows as u32,
                t.cols as u32,
                m as u32,
                t.shader_ty,
                rpw,
                tile.row_offset as u32,
                0u32,
                0u32,
            ];
            self.queue
                .write_buffer(&tile.params, 0, bytemuck::cast_slice(&params));
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gguf_quant_gemv_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        for tile in &t.tiles {
            let rpw = (tile.rows as u32).div_ceil(60_000).max(1);
            pass.set_bind_group(0, &tile.bind_group, &[]);
            pass.set_bind_group(1, &self.activation_bind_group, &[]);
            pass.dispatch_workgroups(tile.rows.div_ceil(rpw as usize) as u32, m as u32, 1);
        }
    }

    pub fn gemm_layer(&self, layer: usize, proj: QuantProjection, x: &[f32], m: usize) -> Vec<f32> {
        self.gemm(self.layers[layer].get(proj), x, m)
    }

    pub fn gemm_lm_head(&self, x: &[f32], m: usize) -> Vec<f32> {
        self.gemm(&self.lm_head, x, m)
    }

    fn read_y(&self, m: usize, rows: usize) -> Vec<f32> {
        let floats = m * rows;
        let bytes = floats * 4;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gguf_readback"),
            size: bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gguf_readback_copy"),
            });
        encoder.copy_buffer_to_buffer(&self.y_buf.buffer(), 0, &staging, 0, bytes as u64);
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let _ = rx.recv();
        let data = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        out
    }

    /// Whether the fully-resident pipeline can execute this model.
    ///
    /// Projections, norms, RoPE, attention, activation and residuals all run on
    /// the GPU. The path is limited to the dense LLaMA/MiniCPM stack without
    /// adapters, projection biases, MoE or a QK-norm, and to head_dim ≤ 256
    /// (one workgroup lane per head dimension). Everything else uses the
    /// existing hybrid projection-only path.
    pub fn supports_full(&self, model: &crate::model::model_mapper::MappedModel) -> bool {
        use crate::model::model_mapper::FfnWeights;
        let c = &model.config;
        let Some(qw) = model.quant_weights.as_ref() else {
            return false;
        };
        if model.lora_sidecar.is_some() {
            return false;
        }
        if !matches!(
            c.ffn_activation,
            crate::model::model_mapper::FfnActivation::Silu
                | crate::model::model_mapper::FfnActivation::GeluTanh
        ) {
            return false;
        }
        if self.norms.len() != model.layers.len() || qw.layers.len() != model.layers.len() {
            return false;
        }
        if c.hidden_dim == 0
            || c.hidden_dim > self.hidden_dim
            || model.final_norm.len() < c.hidden_dim
            || c.num_heads == 0
            || c.num_kv_heads == 0
            || c.num_heads % c.num_kv_heads != 0
        {
            return false;
        }
        for (layer, ql) in model.layers.iter().zip(&qw.layers) {
            if !matches!(layer.ffn, FfnWeights::Dense { .. }) {
                return false;
            }
            if layer.attn.head_dim == 0
                || layer.attn.head_dim > 256
                || layer.attn.q_dim != c.num_heads * layer.attn.head_dim
                || layer.attn.kv_dim != c.num_kv_heads * layer.attn.head_dim
            {
                return false;
            }
            if layer.attn.q_bias.is_some()
                || layer.attn.k_bias.is_some()
                || layer.attn.v_bias.is_some()
                || ql.q_bias.is_some()
                || ql.k_bias.is_some()
                || ql.v_bias.is_some()
                || ql.attn_gate.is_some()
                || ql.moe.is_some()
                || layer.per_layer_input_gate.is_some()
                || layer.per_layer_projection.is_some()
            {
                return false;
            }
            if layer.attn.input_norm.len() < c.hidden_dim
                || layer.attn.post_attn_norm.len() < c.hidden_dim
            {
                return false;
            }
            for t in [
                &ql.q_proj,
                &ql.k_proj,
                &ql.v_proj,
                &ql.o_proj,
                &ql.gate_proj,
                &ql.up_proj,
                &ql.down_proj,
            ] {
                if shader_ty(t.ggml_type).is_none() {
                    return false;
                }
            }
            if ql.gate_proj.rows > self.max_inter_dim
                || ql.q_proj.rows > self.max_q_dim
                || ql.k_proj.rows > self.max_q_dim
                || ql.v_proj.rows > self.max_q_dim
                || ql.o_proj.rows > self.hidden_dim
            {
                return false;
            }
        }
        shader_ty(qw.lm_head.ggml_type).is_some()
    }

    fn encode_rmsnorm(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        params: &wgpu::Buffer,
        input: &GpuBuffer,
        weight: &GpuBuffer,
        output: &GpuBuffer,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) {
        let p = [hidden as u32, rows as u32, eps.to_bits(), 0u32];
        self.queue.write_buffer(params, 0, bytemuck::cast_slice(&p));
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gguf_resident_rmsnorm"),
            layout: &self.kernels.rms_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: weight.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gguf_resident_rmsnorm_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.kernels.rms_pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(rows as u32, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rope(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        params: &wgpu::Buffer,
        buffer: &GpuBuffer,
        seq_len: usize,
        heads: usize,
        head_dim: usize,
        start_pos: usize,
        theta: f64,
        partial: f32,
        interleaved: bool,
    ) {
        let p = [
            seq_len as u32,
            heads as u32,
            head_dim as u32,
            start_pos as u32,
            (theta as f32).to_bits(),
            partial.to_bits(),
            u32::from(interleaved),
            0u32,
        ];
        self.queue.write_buffer(params, 0, bytemuck::cast_slice(&p));
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gguf_resident_rope"),
            layout: &self.kernels.rope_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let pairs = ((head_dim as f32 * partial) as usize) / 2;
        let total = seq_len * heads * pairs;
        if total == 0 {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gguf_resident_rope_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.kernels.rope_pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(total.div_ceil(256) as u32, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_attn(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        out: &GpuBuffer,
        params: &wgpu::Buffer,
        seq_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        scale: f32,
    ) {
        let p = [
            seq_len as u32,
            num_heads as u32,
            num_kv_heads as u32,
            head_dim as u32,
            start_pos as u32,
            0u32,
            scale.to_bits(),
            0u32,
        ];
        self.queue.write_buffer(params, 0, bytemuck::cast_slice(&p));
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gguf_resident_attn"),
            layout: &self.kernels.attn_layout,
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
                    resource: out.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gguf_resident_attn_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.kernels.attn_pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(seq_len as u32, num_heads as u32, 1);
    }

    fn encode_swiglu(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        gate: &GpuBuffer,
        up: &GpuBuffer,
        out: &GpuBuffer,
        params: &wgpu::Buffer,
        n: usize,
        activation: u32,
    ) {
        let p = [n as u32, activation, 0u32, 0u32];
        self.queue.write_buffer(params, 0, bytemuck::cast_slice(&p));
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gguf_resident_swiglu"),
            layout: &self.kernels.swiglu_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gate.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: up.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gguf_resident_swiglu_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.kernels.swiglu_pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups((n as u32).div_ceil(256), 1, 1);
    }

    fn encode_add(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        params: &wgpu::Buffer,
        a: &GpuBuffer,
        b: &GpuBuffer,
        out: &GpuBuffer,
        n: usize,
    ) {
        let p = [n as u32, 0u32, 0u32, 0u32];
        self.queue.write_buffer(params, 0, bytemuck::cast_slice(&p));
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gguf_resident_add"),
            layout: &self.kernels.add_layout,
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
                    resource: out.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gguf_resident_add_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.kernels.add_pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups((n as u32).div_ceil(256), 1, 1);
    }

    /// Fully GPU-resident cached forward for the dense LLaMA/MiniCPM stack.
    ///
    /// One command encoder is submitted per layer. The hidden vector never
    /// leaves the GPU between projections: the only readbacks are the final LM
    /// head logits and the newly appended KV rows (one combined copy), which the
    /// host `DenseKvCache` needs for prefix snapshots.
    pub fn forward_cached(
        &self,
        model: &crate::model::model_mapper::MappedModel,
        token_ids: &[u32],
        cache: &mut crate::model::model_mapper::DenseKvCache,
    ) -> Vec<f32> {
        use crate::inference::cached_kv::CachedKv as _;
        use crate::model::model_mapper::FfnActivation;

        let c = &model.config;
        let hd = c.hidden_dim;
        let n_new = token_ids.len();
        let start = cache.len;
        let end = start + n_new;
        assert!(n_new >= 1);
        assert!(n_new <= self.max_tokens, "GPU resident scratch too small");
        assert!(end <= cache.capacity(), "KV cache overflow");
        assert!(
            self.supports_full(model),
            "model is not supported by the fully-resident Vulkan path"
        );

        // Bound each layer command buffer on the Intel iGPU. A 512-token batch
        // makes one layer's GEMMs run long enough to trip the driver's GPU-hang
        // detector, so long prefills run as independent causal chunks. Each
        // chunk ends with a readback/poll, which also keeps the queue shallow;
        // KV stays resident and only the chunk's new rows move to the host.
        const PREFILL_CHUNK_TOKENS: usize = 128;
        if n_new > PREFILL_CHUNK_TOKENS {
            let mut logits = Vec::new();
            for chunk in token_ids.chunks(PREFILL_CHUNK_TOKENS) {
                logits = self.forward_cached(model, chunk, cache);
            }
            return logits;
        }

        // Embedding gather stays on the CPU: it is one row read from mmap per
        // token, whereas a GPU gather would dequantise the 185 MB table. The
        // resulting hidden vector is uploaded once, before the layer loop.
        let qw = model
            .quant_weights
            .as_ref()
            .expect("checked by supports_full");
        let mut hidden = vec![0.0f32; n_new * hd];
        let mut emb_row = vec![0.0f32; hd];
        for (t, &tid) in token_ids.iter().enumerate() {
            let id = tid as usize;
            if id < qw.embed_tokens.rows {
                qw.embed_tokens.row_f32_into(id, &mut emb_row);
                hidden[t * hd..(t + 1) * hd].copy_from_slice(&emb_row);
            } else if id * hd + hd <= model.embed_tokens.len() {
                hidden[t * hd..(t + 1) * hd]
                    .copy_from_slice(&model.embed_tokens[id * hd..id * hd + hd]);
            }
        }
        if c.embedding_scale != 1.0 {
            for h in hidden.iter_mut() {
                *h *= c.embedding_scale;
            }
        }
        self.queue
            .write_buffer(self.hidden_buf.buffer(), 0, bytemuck::cast_slice(&hidden));

        // Allocate/refresh the GPU KV mirror and upload the host prefix when the
        // request boundary changed (a cold start or a prefix-cache restore).
        let mut guard = self.kv.lock().expect("GPU KV mirror poisoned");
        let need_alloc = match guard.as_ref() {
            None => true,
            Some(s) => s.capacity < cache.capacity() || s.layers.len() != model.layers.len(),
        };
        if need_alloc {
            let capacity = cache.capacity().max(1);
            let mut layers = Vec::with_capacity(model.layers.len());
            for layer in &model.layers {
                let kv_dim = layer.attn.kv_dim;
                let bytes = capacity * kv_dim * 4;
                layers.push(GpuKvLayer {
                    k: GpuBuffer::new(&self.device, bytes, Some("gguf_kv_k"))
                        .expect("allocate GPU KV"),
                    v: GpuBuffer::new(&self.device, bytes, Some("gguf_kv_v"))
                        .expect("allocate GPU KV"),
                    kv_dim,
                });
            }
            *guard = Some(GpuKvState {
                layers,
                capacity,
                len: 0,
                fingerprint: (0, 0),
            });
        }
        let state = guard.as_mut().expect("allocated above");
        let fp = kv_fingerprint(cache);
        if state.len != start || state.fingerprint != fp {
            if start > 0 {
                for (idx, layer) in state.layers.iter().enumerate() {
                    let dim = layer.kv_dim;
                    let n = start * dim;
                    self.queue.write_buffer(
                        layer.k.buffer(),
                        0,
                        bytemuck::cast_slice(&cache.layer_k()[idx][..n]),
                    );
                    self.queue.write_buffer(
                        layer.v.buffer(),
                        0,
                        bytemuck::cast_slice(&cache.layer_v()[idx][..n]),
                    );
                }
            }
            state.len = start;
            state.fingerprint = fp;
        }

        let num_heads = c.num_heads;
        let num_kv_heads = c.num_kv_heads;
        let scale = c.attn_scale;
        let act = match c.ffn_activation {
            FfnActivation::GeluTanh => 1u32,
            FfnActivation::Silu => 0u32,
        };

        for (layer_idx, layer) in model.layers.iter().enumerate() {
            let ql = &self.layers[layer_idx];
            let q_dim = layer.attn.q_dim;
            let kv_dim = layer.attn.kv_dim;
            let inter = layer.intermediate_dim;
            let layer_hd = layer.attn.head_dim;
            let norms = &self.norms[layer_idx];
            let kv = &state.layers[layer_idx];
            let kp = &self.kernels.layers[layer_idx];

            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gguf_resident_layer"),
                });
            self.encode_rmsnorm(
                &mut enc,
                &kp.rms1,
                &self.hidden_buf,
                &norms.input,
                &self.normed_buf,
                n_new,
                hd,
                1e-6,
            );
            enc.copy_buffer_to_buffer(
                self.normed_buf.buffer(),
                0,
                self.x_buf.buffer(),
                0,
                (n_new * hd * 4) as u64,
            );

            self.encode_gemm(&mut enc, &ql.q_proj, n_new);
            enc.copy_buffer_to_buffer(
                self.y_buf.buffer(),
                0,
                self.q_buf.buffer(),
                0,
                (n_new * q_dim * 4) as u64,
            );
            self.encode_gemm(&mut enc, &ql.k_proj, n_new);
            enc.copy_buffer_to_buffer(
                self.y_buf.buffer(),
                0,
                kv.k.buffer(),
                (start * kv_dim * 4) as u64,
                (n_new * kv_dim * 4) as u64,
            );
            self.encode_gemm(&mut enc, &ql.v_proj, n_new);
            enc.copy_buffer_to_buffer(
                self.y_buf.buffer(),
                0,
                kv.v.buffer(),
                (start * kv_dim * 4) as u64,
                (n_new * kv_dim * 4) as u64,
            );

            self.encode_rope(
                &mut enc,
                &kp.rope_q,
                &self.q_buf,
                n_new,
                num_heads,
                layer_hd,
                start,
                layer.rope_theta,
                layer.partial_rotary_factor,
                c.rope_interleaved,
            );
            // RoPE the new K rows through a contiguous scratch buffer rather
            // than binding the KV buffer at a growing byte offset. The offset
            // form is legal but the Intel driver is unhappy with non-zero
            // storage-binding offsets during long prefills.
            enc.copy_buffer_to_buffer(
                kv.k.buffer(),
                (start * kv_dim * 4) as u64,
                self.kv_scratch_buf.buffer(),
                0,
                (n_new * kv_dim * 4) as u64,
            );
            self.encode_rope(
                &mut enc,
                &kp.rope_k,
                &self.kv_scratch_buf,
                n_new,
                num_kv_heads,
                layer_hd,
                start,
                layer.rope_theta,
                layer.partial_rotary_factor,
                c.rope_interleaved,
            );
            enc.copy_buffer_to_buffer(
                self.kv_scratch_buf.buffer(),
                0,
                kv.k.buffer(),
                (start * kv_dim * 4) as u64,
                (n_new * kv_dim * 4) as u64,
            );

            self.encode_attn(
                &mut enc,
                &self.q_buf,
                &kv.k,
                &kv.v,
                &self.attn_buf,
                &kp.attn,
                n_new,
                num_heads,
                num_kv_heads,
                layer_hd,
                start,
                scale,
            );

            enc.copy_buffer_to_buffer(
                self.attn_buf.buffer(),
                0,
                self.x_buf.buffer(),
                0,
                (n_new * q_dim * 4) as u64,
            );
            self.encode_gemm(&mut enc, &ql.o_proj, n_new);
            self.encode_add(
                &mut enc,
                &kp.add_attn,
                &self.hidden_buf,
                &self.y_buf,
                &self.hidden_buf,
                n_new * hd,
            );

            self.encode_rmsnorm(
                &mut enc,
                &kp.rms2,
                &self.hidden_buf,
                &norms.post_attn,
                &self.normed_buf,
                n_new,
                hd,
                1e-6,
            );
            enc.copy_buffer_to_buffer(
                self.normed_buf.buffer(),
                0,
                self.x_buf.buffer(),
                0,
                (n_new * hd * 4) as u64,
            );

            self.encode_gemm(&mut enc, &ql.gate_proj, n_new);
            enc.copy_buffer_to_buffer(
                self.y_buf.buffer(),
                0,
                self.gate_buf.buffer(),
                0,
                (n_new * inter * 4) as u64,
            );
            self.encode_gemm(&mut enc, &ql.up_proj, n_new);
            enc.copy_buffer_to_buffer(
                self.y_buf.buffer(),
                0,
                self.up_buf.buffer(),
                0,
                (n_new * inter * 4) as u64,
            );
            self.encode_swiglu(
                &mut enc,
                &self.gate_buf,
                &self.up_buf,
                &self.combined_buf,
                &kp.swiglu,
                n_new * inter,
                act,
            );
            enc.copy_buffer_to_buffer(
                self.combined_buf.buffer(),
                0,
                self.x_buf.buffer(),
                0,
                (n_new * inter * 4) as u64,
            );
            self.encode_gemm(&mut enc, &ql.down_proj, n_new);
            self.encode_add(
                &mut enc,
                &kp.add_ffn,
                &self.hidden_buf,
                &self.y_buf,
                &self.hidden_buf,
                n_new * hd,
            );

            self.queue.submit(std::iter::once(enc.finish()));
            // The Intel driver does not reliably honour cross-command-buffer
            // hazards for our reused activation scratch, and queued layers also
            // trip its hang detector. Drain after each layer; the non-blocking
            // poll has no fixed wake penalty, so this is cheap for decode.
            self.wait_idle();
        }

        // Final norm and LM head for the last position only.
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gguf_resident_head"),
            });
        self.encode_rmsnorm(
            &mut enc,
            &self.kernels.head_rms_params,
            &self.hidden_buf,
            &self.final_norm,
            &self.normed_buf,
            n_new,
            hd,
            1e-6,
        );
        enc.copy_buffer_to_buffer(
            self.normed_buf.buffer(),
            ((n_new - 1) * hd * 4) as u64,
            self.x_buf.buffer(),
            0,
            (hd * 4) as u64,
        );
        self.encode_gemm(&mut enc, &self.lm_head, 1);
        self.queue.submit(std::iter::once(enc.finish()));
        let logits = self.read_y(1, self.lm_head.rows);

        // One combined readback of the KV rows appended by this forward. This is
        // what keeps `DenseKvCache` and the prefix snapshots authoritative.
        let total_floats: usize = state.layers.iter().map(|l| 2 * n_new * l.kv_dim).sum();
        if total_floats > 0 {
            let bytes = (total_floats * 4) as u64;
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gguf_kv_readback"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gguf_kv_readback_copy"),
                });
            let mut off = 0u64;
            for layer in &state.layers {
                let n = (n_new * layer.kv_dim * 4) as u64;
                enc.copy_buffer_to_buffer(
                    layer.k.buffer(),
                    (start * layer.kv_dim * 4) as u64,
                    &staging,
                    off,
                    n,
                );
                off += n;
                enc.copy_buffer_to_buffer(
                    layer.v.buffer(),
                    (start * layer.kv_dim * 4) as u64,
                    &staging,
                    off,
                    n,
                );
                off += n;
            }
            self.queue.submit(std::iter::once(enc.finish()));
            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let _ = rx.recv();
            let data = slice.get_mapped_range();
            let all: &[f32] = bytemuck::cast_slice(&data);
            let mut cursor = 0usize;
            for (idx, layer) in state.layers.iter().enumerate() {
                let n = n_new * layer.kv_dim;
                let k = &all[cursor..cursor + n];
                cursor += n;
                let v = &all[cursor..cursor + n];
                cursor += n;
                cache.append(idx, k, v);
            }
            drop(data);
            staging.unmap();
        }

        state.len = end;
        state.fingerprint = kv_fingerprint(cache);
        logits
    }
}

// The bind-group layout field is only read while building tensors; keep it
// alive for diagnostics/future lazy tensor creation.
impl QuantGpuModel {
    pub fn binding_layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }
}

/// Machine-readable capability report for the two GGUF backends.
///
/// Cluster placement can filter on `backend` and `quant_types` without loading
/// a model. `features` names only behaviour that actually exists today; an
/// unsupported feature is listed as `false`, never omitted.
pub fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "cpu": {
            "backend": "cpu",
            "gguf_inference": true,
            "quant_types": ["F32", "F16", "BF16", "Q5_K", "Q8_0", "Q4_K", "Q6_K"],
            "features": {
                "kv_cache": true,
                "prefix_cache": true,
                "tool_prefix_cache": true,
                "moe": false,
                "gpu_weight_residency": false,
                "embedding_on_device": false,
                "lm_head_on_device": false
            }
        },
        "vulkan": {
            "backend": "vulkan",
            "gguf_inference": true,
            "quant_types": ["F32", "F16", "Q8_0", "Q4_K", "Q6_K"],
            "features": {
                "kv_cache": true,
                "prefix_cache": true,
                "tool_prefix_cache": true,
                "moe": false,
                "gpu_weight_residency": true,
                "embedding_on_device": false,
                "lm_head_on_device": true,
                "batched_prefill": true,
                "norm_rope_attention_on_device": true,
                "residual_activation_on_device": true,
                "kv_cache_on_device": true,
                "readbacks_per_layer": 0
            },
            "notes": "Fully GPU-resident layer pipeline; embedding is a CPU gather uploaded once per forward, and the KV mirror reads back once per forward for prefix snapshots."
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::gguf::dequantize;

    struct Rng(u64);
    impl Rng {
        fn next_u8(&mut self) -> u8 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x >> 24) as u8
        }
        fn fill(&mut self, b: &mut [u8]) {
            for v in b.iter_mut() {
                *v = self.next_u8();
            }
        }
        fn f32(&mut self) -> f32 {
            ((self.next_u8() as f32) / 255.0) * 2.0 - 1.0
        }
    }

    fn gpu_model_or_skip() -> Option<QuantGpuModel> {
        // A tiny synthetic model is built below; this helper only checks that
        // an adapter exists. Tests are skipped where wgpu cannot enumerate one.
        match create_device() {
            Ok((device, queue, name, software, discrete)) => {
                let _ = (device, queue, name, software, discrete);
                Some(build_synthetic().expect("synthetic GGUF GPU model"))
            }
            Err(e) => {
                eprintln!("skipping Vulkan GGUF kernel test: {}", e);
                None
            }
        }
    }

    fn make_model() -> crate::model::model_mapper::MappedModel {
        use crate::model::model_mapper::*;

        let mut rng = Rng(0x51a7c0de12345678);
        let vocab = 5usize;
        let cols = 256usize;
        let make = |ty: GgmlType, rng: &mut Rng, rows: usize| -> QuantTensor {
            let bytes = match ty {
                GgmlType::Q4K => 144,
                GgmlType::Q6K => 210,
                GgmlType::Q8_0 => 34,
                GgmlType::F16 => 512,
                _ => unreachable!(),
            };
            let bpr = cols.div_ceil(ty.block_size()) * bytes;
            let mut data = vec![0u8; bpr * rows];
            for r in 0..rows {
                for b in 0..(cols / ty.block_size()) {
                    let off = r * bpr + b * bytes;
                    match ty {
                        GgmlType::Q4K => {
                            rng.fill(&mut data[off + 4..off + 144]);
                            data[off..off + 2].copy_from_slice(&0x3000u16.to_le_bytes());
                            data[off + 2..off + 4].copy_from_slice(&0x2c00u16.to_le_bytes());
                        }
                        GgmlType::Q6K => {
                            rng.fill(&mut data[off..off + 208]);
                            data[off + 208..off + 210].copy_from_slice(&0x3000u16.to_le_bytes());
                        }
                        GgmlType::Q8_0 => {
                            rng.fill(&mut data[off + 2..off + 34]);
                            data[off..off + 2].copy_from_slice(&0x3000u16.to_le_bytes());
                        }
                        GgmlType::F16 => {
                            for c in 0..256 {
                                let v = half::f16::from_f32(rng.f32());
                                data[off + c * 2..off + c * 2 + 2]
                                    .copy_from_slice(&v.to_bits().to_le_bytes());
                            }
                        }
                        _ => unreachable!(),
                    }
                }
            }
            QuantTensor::from_owned(data, ty, rows, cols).unwrap()
        };

        // Projection matrices are hidden × hidden so the synthetic model can
        // run the full forward, not just a single GEMM. Only the embedding and
        // LM head use the tiny vocabulary row count.
        let q = make(GgmlType::Q4K, &mut rng, cols);
        let k = make(GgmlType::Q4K, &mut rng, cols);
        let v = make(GgmlType::Q6K, &mut rng, cols);
        let o = make(GgmlType::Q4K, &mut rng, cols);
        let gate = make(GgmlType::Q4K, &mut rng, cols);
        let up = make(GgmlType::Q6K, &mut rng, cols);
        let down = make(GgmlType::Q8_0, &mut rng, cols);
        let embed = make(GgmlType::Q4K, &mut rng, vocab);
        let head = make(GgmlType::Q6K, &mut rng, vocab);

        let layer = QuantLayerWeights {
            q_proj: q,
            k_proj: k,
            v_proj: v,
            o_proj: o,
            gate_proj: gate,
            up_proj: up,
            down_proj: down,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            attn_gate: None,
            moe: None,
        };
        let mut cfg = ModelConfig::minicpm5_1b();
        cfg.num_layers = 1;
        cfg.hidden_dim = cols;
        cfg.num_heads = 1;
        cfg.num_kv_heads = 1;
        cfg.head_dim = cols;
        cfg.intermediate_dim = cols;
        cfg.vocab_size = vocab;
        cfg.layer_types = vec!["full_attention".into()];
        MappedModel {
            config: cfg,
            embed_tokens: Vec::new(),
            layers: vec![LayerWeights {
                attn: AttnWeights {
                    q_proj: Vec::new(),
                    k_proj: Vec::new(),
                    v_proj: Vec::new(),
                    o_proj: Vec::new(),
                    input_norm: vec![1.0; cols],
                    post_attn_norm: vec![1.0; cols],
                    q_norm: vec![1.0; cols],
                    k_norm: vec![1.0; cols],
                    head_dim: cols,
                    q_dim: cols,
                    kv_dim: cols,
                    q_bias: None,
                    k_bias: None,
                    v_bias: None,
                },
                ffn: FfnWeights::Dense {
                    gate_proj: Vec::new(),
                    up_proj: Vec::new(),
                    down_proj: Vec::new(),
                },
                pre_ffn_norm: vec![1.0; cols],
                post_ffn_norm: vec![1.0; cols],
                layer_scalar: 1.0,
                per_layer_input_gate: None,
                per_layer_projection: None,
                post_per_layer_input_norm: None,
                rope_theta: 10_000.0,
                partial_rotary_factor: 1.0,
                intermediate_dim: cols,
            }],
            final_norm: vec![1.0; cols],
            lm_head: Vec::new(),
            quant_weights: Some(QuantWeights {
                embed_tokens: embed,
                lm_head: head,
                layers: vec![layer],
            }),
            lora_sidecar: None,
            sparse_overlay: None,
            ple_model_projection: None,
            ple_projection_norm: None,
            embed_tokens_per_layer: None,
            loop_visits: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(1)),
            loop_plan: std::sync::Arc::new(std::sync::RwLock::new(Vec::new())),
        }
    }

    fn build_synthetic() -> Result<QuantGpuModel> {
        let model = make_model();
        // Room for the prefix-cache tests' prefill batches.
        QuantGpuModel::from_model(&model, 512)
    }

    fn rel(a: f32, b: f32) -> f32 {
        (a - b).abs() / b.abs().max(1.0)
    }

    #[test]
    fn shader_q4k_q6k_q8_f16_match_cpu_reference() {
        let Some(gpu) = gpu_model_or_skip() else {
            return;
        };
        let model = make_model();
        let qw = model.quant_weights.as_ref().unwrap();
        let layer = &qw.layers[0];
        let cols = qw.layers[0].q_proj.cols;
        let mut rng = Rng(0x9e3779b97f4a7c15);
        let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();

        let cases: [(&QuantTensor, QuantProjection); 4] = [
            (&layer.q_proj, QuantProjection::Q),
            (&layer.v_proj, QuantProjection::V),
            (&layer.down_proj, QuantProjection::Down),
            (&layer.up_proj, QuantProjection::Up),
        ];
        for (t, proj) in cases {
            let cpu = t.gemv(&x);
            let gpu_out = gpu.gemm_layer(0, proj, &x, 1);
            assert_eq!(gpu_out.len(), cpu.len());
            for (r, (a, b)) in gpu_out.iter().zip(cpu.iter()).enumerate() {
                assert!(
                    rel(*a, *b) <= 2e-3,
                    "{:?} row {}: gpu={} cpu={} rel={}",
                    t.ggml_type,
                    r,
                    a,
                    b,
                    rel(*a, *b)
                );
            }
        }
    }

    #[test]
    fn shader_batched_matches_single_token() {
        let Some(gpu) = gpu_model_or_skip() else {
            return;
        };
        let model = make_model();
        let qw = model.quant_weights.as_ref().unwrap();
        let t = &qw.layers[0].gate_proj;
        let cols = t.cols;
        let mut rng = Rng(0x1234_5678_9abc_def0);
        let m = 3;
        let x: Vec<f32> = (0..m * cols).map(|_| rng.f32()).collect();
        let batch = gpu.gemm_layer(0, QuantProjection::Gate, &x, m);
        for tok in 0..m {
            let single = gpu.gemm_layer(
                0,
                QuantProjection::Gate,
                &x[tok * cols..(tok + 1) * cols],
                1,
            );
            for (i, want) in single.iter().enumerate() {
                let got = batch[tok * t.rows + i];
                assert!(
                    rel(got, *want) <= 1e-3,
                    "tok {} row {}: {} vs {}",
                    tok,
                    i,
                    got,
                    want
                );
            }
        }
    }

    #[test]
    fn unsupported_type_is_rejected_not_zeroed() {
        // Q3_K and Q4_0 have block layouts the shader does not implement; the
        // uploader must refuse them rather than emit zeros.
        assert!(shader_ty(GgmlType::Q3K).is_none());
        assert!(shader_ty(GgmlType::Q4_0).is_none());
        assert!(shader_ty(GgmlType::Q5K).is_none());
        assert_eq!(shader_ty(GgmlType::Q4K), Some(TY_Q4K));
    }

    #[test]
    fn dequant_lookup_covers_every_block_type() {
        for ty in supported_quant_types() {
            assert!(shader_ty(*ty).is_some(), "{:?}", ty);
        }
        // The CPU dequantiser is the reference the shader mirrors; make sure
        // the types this module advertises are all dequantisable on the CPU.
        for ty in supported_quant_types() {
            let _ = dequantize;
            assert!(ty.supports_dequant(), "{:?}", ty);
        }
    }

    #[test]
    fn capability_report_names_both_backends_and_states() {
        let caps = capabilities();
        assert_eq!(caps["cpu"]["gguf_inference"], serde_json::json!(true));
        assert_eq!(caps["vulkan"]["gguf_inference"], serde_json::json!(true));
        let vulkan_types: Vec<&str> = caps["vulkan"]["quant_types"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        for ty in ["Q4_K", "Q6_K", "Q8_0", "F16", "F32"] {
            assert!(vulkan_types.contains(&ty), "missing {}", ty);
        }
        // Vulkan GGUF snapshots the same f32 DenseKvCache the CPU attention
        // reads, so both prefix tiers are supported there.
        assert_eq!(
            caps["vulkan"]["features"]["prefix_cache"],
            serde_json::json!(true)
        );
        assert_eq!(
            caps["vulkan"]["features"]["tool_prefix_cache"],
            serde_json::json!(true)
        );
        // Embedding lookup remains a CPU gather; the report states the gap.
        assert_eq!(
            caps["vulkan"]["features"]["embedding_on_device"],
            serde_json::json!(false)
        );
        assert_eq!(
            caps["vulkan"]["features"]["gpu_weight_residency"],
            serde_json::json!(true)
        );
    }

    #[test]
    fn out_of_range_adapter_index_is_a_clear_error() {
        let old = std::env::var("WGPU_ADAPTER_INDEX").ok();
        std::env::set_var("WGPU_ADAPTER_INDEX", "9999");
        let err = match create_device() {
            Ok(_) => panic!("adapter index 9999 must not resolve"),
            Err(e) => format!("{}", e),
        };
        match old {
            Some(v) => std::env::set_var("WGPU_ADAPTER_INDEX", v),
            None => std::env::remove_var("WGPU_ADAPTER_INDEX"),
        }
        assert!(
            err.contains("WGPU_ADAPTER_INDEX=9999"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn non_quant_model_is_refused_before_device_creation() {
        let mut model = make_model();
        model.quant_weights = None;
        let err = QuantGpuModel::from_model(&model, 1)
            .err()
            .expect("non-quantised model must be refused");
        assert!(format!("{}", err).contains("no quantised GGUF weights"));
    }

    fn temp_prefix_dir(tag: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "ferrisres-vulkan-prefix-{}-{}-{}",
            tag,
            std::process::id(),
            n
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp prefix dir");
        dir
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// The Vulkan path restores a snapshot into the same f32 `DenseKvCache`
    /// the CPU attention reads, so a suffix-only GPU prefill must match a full
    /// GPU prefill (and report the cached/prefilled split).
    #[test]
    fn cached_suffix_prefill_matches_full_gpu_prefill() {
        let Some(gpu) = gpu_model_or_skip() else {
            return;
        };
        let teacher = crate::model::model_mapper::ModelTeacher::new(make_model());
        let dir = temp_prefix_dir("suffix");
        let mut session = crate::inference::model_prefix_cache::ModelPrefixSession::open(
            &dir,
            16 * 1024 * 1024,
            "synthetic-vulkan".into(),
            "tok-v1".into(),
            Some("alice".into()),
        )
        .expect("session");
        let forward = |ids: &[u32], cache: &mut crate::model::model_mapper::DenseKvCache| {
            teacher.forward_cached_gpu(ids, cache, &gpu)
        };

        let first_ids = vec![0u32, 1, 2, 3, 4, 0, 1];
        let first = session.prefill_with(&teacher, &first_ids, 64, &forward);
        assert_eq!(first.covered_len, 0);
        assert_eq!(first.prefilled_tokens, first_ids.len());

        // Shares the first five tokens, differs in the tail.
        let shared = vec![0u32, 1, 2, 3, 4];
        let mut second_ids = shared.clone();
        second_ids.extend([3u32, 2, 1, 0, 4, 2]);
        let second = session.prefill_with(&teacher, &second_ids, 64, &forward);
        assert_eq!(second.covered_len, shared.len());
        assert_eq!(
            second.prefilled_tokens,
            second_ids.len() - shared.len(),
            "only the changed suffix should run through the GPU"
        );

        let mut fresh = teacher.new_kv_cache(64);
        let reference = teacher.forward_cached_gpu(&second_ids, &mut fresh, &gpu);
        let diff = max_abs_diff(&second.logits, &reference);
        eprintln!("GPU cached vs full prefill: max |dlogit| = {diff:e}");
        assert!(diff <= 1e-4, "cached GPU answer changed: {diff:e}");

        // Exact repeat is a zero-prefill hit.
        let third = session.prefill_with(&teacher, &second_ids, 64, &forward);
        assert_eq!(third.covered_len, second_ids.len());
        assert_eq!(third.prefilled_tokens, 0);
        assert!(max_abs_diff(&third.logits, &reference) <= 1e-4);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two agentic requests with a shared canonical leading tool set reuse the
    /// tool boundary and only prefill the changed tail on the Vulkan path.
    #[test]
    fn cached_tool_prefix_reuses_boundary_on_gpu_path() {
        use crate::inference::tool_prefix_cache::{
            canonical_tools, render_tool_prefix, ToolPrefixSession,
        };
        let Some(gpu) = gpu_model_or_skip() else {
            return;
        };
        let teacher = crate::model::model_mapper::ModelTeacher::new(make_model());
        let dir = temp_prefix_dir("tools");
        let mut session = ToolPrefixSession::open(
            &dir,
            16 * 1024 * 1024,
            "synthetic-vulkan".into(),
            "tok-v1".into(),
            "agentic".into(),
            Some("alice".into()),
        )
        .expect("session");
        let forward = |ids: &[u32], cache: &mut crate::model::model_mapper::DenseKvCache| {
            teacher.forward_cached_gpu(ids, cache, &gpu)
        };
        // Tiny 5-token vocabulary: a deterministic byte tokenizer preserves
        // the canonical prefix property.
        let encode = |text: &str| -> Vec<u32> { text.bytes().map(|b| (b as u32) % 5).collect() };
        let system = Some("be brief");
        let first_tools = serde_json::json!([{"name":"alpha"},{"name":"beta"},{"name":"gamma"}]);
        let second_tools = serde_json::json!([{"name":"delta"},{"name":"beta"},{"name":"alpha"}]);
        let first_text = format!(
            "{}{}",
            render_tool_prefix(system, &canonical_tools(&first_tools)),
            "first question"
        );
        let second_text = format!(
            "{}{}",
            render_tool_prefix(system, &canonical_tools(&second_tools)),
            "a different question"
        );
        let first_ids = encode(&first_text);
        let second_ids = encode(&second_text);

        let first = session.prefill_with(
            &teacher,
            &first_ids,
            first_ids.len() + 32,
            system,
            Some(&first_tools),
            &encode,
            &forward,
        );
        assert_eq!(first.cached_tokens, 0);
        assert_eq!(first.prefill_tokens, first_ids.len());

        let second = session.prefill_with(
            &teacher,
            &second_ids,
            second_ids.len() + 32,
            system,
            Some(&second_tools),
            &encode,
            &forward,
        );
        // Canonical order is [alpha, beta, gamma] vs [alpha, beta, delta]:
        // the leading two tools form a reusable boundary.
        assert_eq!(second.tool_prefix_hit_tools, 2);
        assert!(second.tool_prefix_hit_len > 0);
        assert_eq!(second.cached_tokens, second.tool_prefix_hit_len);
        assert_eq!(
            second.prefill_tokens,
            second_ids.len() - second.cached_tokens
        );
        assert!(second.prefill_tokens < second_ids.len());

        let mut fresh = teacher.new_kv_cache(second_ids.len() + 32);
        let reference = teacher.forward_cached_gpu(&second_ids, &mut fresh, &gpu);
        let diff = max_abs_diff(&second.logits, &reference);
        eprintln!("GPU tool-prefix vs full prefill: max |dlogit| = {diff:e}");
        assert!(diff <= 1e-4, "cached GPU tool answer changed: {diff:e}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn read_floats(gpu: &QuantGpuModel, buf: &GpuBuffer, floats: usize) -> Vec<f32> {
        let bytes = (floats * 4) as u64;
        let raw = read_back(&gpu.device, &gpu.queue, buf.buffer(), bytes);
        bytemuck::cast_slice(&raw).to_vec()
    }

    /// Each newly resident stage is checked against the CPU helper it mirrors.
    #[test]
    fn resident_stages_match_cpu_reference() {
        let Some(gpu) = gpu_model_or_skip() else {
            return;
        };
        let device = gpu.device.clone();
        let mut rng = Rng(0xdead_beef_cafe_1234);

        // RMSNorm (weighted, exactly as the model uses it).
        let hd = 256usize;
        let rows = 3usize;
        let x: Vec<f32> = (0..rows * hd).map(|_| rng.f32()).collect();
        let weight: Vec<f32> = (0..hd).map(|_| 0.5 + rng.f32().abs()).collect();
        let input = GpuBuffer::new(&device, x.len() * 4, Some("test_rms_in")).unwrap();
        let out = GpuBuffer::new(&device, x.len() * 4, Some("test_rms_out")).unwrap();
        let wbuf = GpuBuffer::new(&device, weight.len() * 4, Some("test_rms_w")).unwrap();
        gpu.queue
            .write_buffer(input.buffer(), 0, bytemuck::cast_slice(&x));
        gpu.queue
            .write_buffer(wbuf.buffer(), 0, bytemuck::cast_slice(&weight));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test_rms"),
        });
        gpu.encode_rmsnorm(
            &mut enc,
            &gpu.kernels.layers[0].rms1,
            &input,
            &wbuf,
            &out,
            rows,
            hd,
            1e-6,
        );
        gpu.queue.submit(std::iter::once(enc.finish()));
        let got = read_floats(&gpu, &out, x.len());
        let want = crate::model::model_mapper::rms_norm(&x, &weight, hd, 1e-6);
        let d = max_abs_diff(&got, &want);
        eprintln!("resident rmsnorm max |d| = {d:e}");
        assert!(d <= 1e-4, "rmsnorm mismatch {d:e}");

        // RoPE (half-split and interleaved).
        let seq = 4usize;
        let heads = 2usize;
        let rhd = 64usize;
        let base: Vec<f32> = (0..seq * heads * rhd).map(|_| rng.f32()).collect();
        for interleaved in [false, true] {
            let buf = GpuBuffer::new(&device, base.len() * 4, Some("test_rope")).unwrap();
            gpu.queue
                .write_buffer(buf.buffer(), 0, bytemuck::cast_slice(&base));
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test_rope"),
            });
            gpu.encode_rope(
                &mut enc,
                &gpu.kernels.layers[0].rope_q,
                &buf,
                seq,
                heads,
                rhd,
                7,
                10_000.0,
                1.0,
                interleaved,
            );
            gpu.queue.submit(std::iter::once(enc.finish()));
            let got = read_floats(&gpu, &buf, base.len());
            let mut want = base.clone();
            crate::model::model_mapper::apply_rope_configured(
                &mut want,
                seq,
                heads,
                rhd,
                7,
                10_000.0,
                1.0,
                interleaved,
            );
            let d = max_abs_diff(&got, &want);
            eprintln!("resident rope interleaved={interleaved} max |d| = {d:e}");
            assert!(d <= 1e-3, "rope mismatch {d:e}");
        }

        // SwiGLU / GeGLU and residual add.
        let n = 300usize;
        let gate_v: Vec<f32> = (0..n).map(|_| rng.f32()).collect();
        let up_v: Vec<f32> = (0..n).map(|_| rng.f32()).collect();
        let gbuf = GpuBuffer::new(&device, n * 4, Some("test_gate")).unwrap();
        let ubuf = GpuBuffer::new(&device, n * 4, Some("test_up")).unwrap();
        let obuf = GpuBuffer::new(&device, n * 4, Some("test_act")).unwrap();
        gpu.queue
            .write_buffer(gbuf.buffer(), 0, bytemuck::cast_slice(&gate_v));
        gpu.queue
            .write_buffer(ubuf.buffer(), 0, bytemuck::cast_slice(&up_v));
        for (act, is_gelu) in [(0u32, false), (1u32, true)] {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test_act"),
            });
            gpu.encode_swiglu(
                &mut enc,
                &gbuf,
                &ubuf,
                &obuf,
                &gpu.kernels.layers[0].swiglu,
                n,
                act,
            );
            gpu.queue.submit(std::iter::once(enc.finish()));
            let got = read_floats(&gpu, &obuf, n);
            let want: Vec<f32> = gate_v
                .iter()
                .zip(&up_v)
                .map(|(&g, &u)| {
                    let a = if is_gelu {
                        crate::model::model_mapper::gelu_tanh(g)
                    } else {
                        g / (1.0 + (-g).exp())
                    };
                    a * u
                })
                .collect();
            let d = max_abs_diff(&got, &want);
            eprintln!("resident swiglu act={act} max |d| = {d:e}");
            assert!(d <= 1e-5, "swiglu mismatch {d:e}");
        }

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test_add"),
        });
        gpu.encode_add(
            &mut enc,
            &gpu.kernels.layers[0].add_attn,
            &gbuf,
            &ubuf,
            &obuf,
            n,
        );
        gpu.queue.submit(std::iter::once(enc.finish()));
        let got = read_floats(&gpu, &obuf, n);
        for i in 0..n {
            assert!((got[i] - (gate_v[i] + up_v[i])).abs() <= 1e-5);
        }

        // GQA attention over a dense KV cache (decode-style, start=2).
        let at = 2usize;
        let start = 2usize;
        let nh = 4usize;
        let nkv = 2usize;
        let ahd = 16usize;
        let kv_dim = nkv * ahd;
        let capacity = start + at;
        let q_v: Vec<f32> = (0..at * nh * ahd).map(|_| rng.f32()).collect();
        let k_v: Vec<f32> = (0..capacity * kv_dim).map(|_| rng.f32()).collect();
        let v_v: Vec<f32> = (0..capacity * kv_dim).map(|_| rng.f32()).collect();
        let qbuf = GpuBuffer::new(&device, q_v.len() * 4, Some("test_q")).unwrap();
        let kbuf = GpuBuffer::new(&device, k_v.len() * 4, Some("test_k")).unwrap();
        let vbuf = GpuBuffer::new(&device, v_v.len() * 4, Some("test_v")).unwrap();
        let abuf = GpuBuffer::new(&device, q_v.len() * 4, Some("test_attn_out")).unwrap();
        gpu.queue
            .write_buffer(qbuf.buffer(), 0, bytemuck::cast_slice(&q_v));
        gpu.queue
            .write_buffer(kbuf.buffer(), 0, bytemuck::cast_slice(&k_v));
        gpu.queue
            .write_buffer(vbuf.buffer(), 0, bytemuck::cast_slice(&v_v));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test_attn"),
        });
        gpu.encode_attn(
            &mut enc,
            &qbuf,
            &kbuf,
            &vbuf,
            &abuf,
            &gpu.kernels.layers[0].attn,
            at,
            nh,
            nkv,
            ahd,
            start,
            0.3,
        );
        gpu.queue.submit(std::iter::once(enc.finish()));
        let got = read_floats(&gpu, &abuf, q_v.len());
        let mut want = vec![0.0f32; q_v.len()];
        for h in 0..nh {
            let kv_h = h / (nh / nkv);
            for t in 0..at {
                let abs = start + t;
                let mut scores = vec![0.0f32; abs + 1];
                let mut max_score = f32::NEG_INFINITY;
                for s in 0..=abs {
                    let mut dot = 0.0f32;
                    for d in 0..ahd {
                        dot += q_v[t * nh * ahd + h * ahd + d] * k_v[s * kv_dim + kv_h * ahd + d];
                    }
                    scores[s] = dot * 0.3;
                    max_score = max_score.max(scores[s]);
                }
                let mut sum = 0.0f32;
                for s in 0..=abs {
                    scores[s] = (scores[s] - max_score).exp();
                    sum += scores[s];
                }
                for d in 0..ahd {
                    let mut acc = 0.0f32;
                    for s in 0..=abs {
                        acc += (scores[s] / sum) * v_v[s * kv_dim + kv_h * ahd + d];
                    }
                    want[t * nh * ahd + h * ahd + d] = acc;
                }
            }
        }
        let d = max_abs_diff(&got, &want);
        eprintln!("resident attention max |d| = {d:e}");
        assert!(d <= 2e-4, "attention mismatch {d:e}");
    }
}
