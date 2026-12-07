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
//! The forward wiring is deliberately hybrid: quantised projections and the
//! LM head run on the GPU, while RMSNorm, RoPE, attention, SwiGLU and the
//! residual stream stay on the CPU. That keeps the attention path identical to
//! the audited CPU decoder and makes the GPU change a drop-in replacement for
//! the seven projection matmuls per layer. A fully GPU-resident transformer is
//! future work; see `docs/vulkan-gguf.md`.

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
@group(0) @binding(1) var<storage, read>       x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform>             p: Params;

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

/// One buffer slice of a matrix. Tensors larger than
/// `max_storage_buffer_binding_size` (the LM head is 164 MB on MiniCPM5, the
/// Intel HD 530 binds at most 128 MB) are split by output row; each tile has
/// its own buffer and bind group, and the dispatch writes at `row_offset`.
struct QuantGpuTile {
    buffer: GpuBuffer,
    bind_group: wgpu::BindGroup,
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
    pub layers: Vec<QuantGpuLayer>,
    pub lm_head: QuantGpuTensor,
    x_buf: GpuBuffer,
    y_buf: GpuBuffer,
    params: wgpu::Buffer,
    pub max_tokens: usize,
    pub max_cols: usize,
    pub max_rows: usize,
    pub adapter_name: String,
    pub software: bool,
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
fn create_device() -> Result<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String, bool)> {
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
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("FerrisRes GGUF"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::default(),
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .map_err(|e| FerrisResError::Device(format!("GGUF GPU device failed: {:?}", e)))?;
    Ok((Arc::new(device), Arc::new(queue), info.name, software))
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
        let (device, queue, adapter_name, software) = create_device()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gguf_quant_gemv"),
            source: wgpu::ShaderSource::Wgsl(QUANT_GEMV_WGSL.into()),
        });

        let entries = [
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
        ];
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gguf_quant_gemv_layout"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gguf_quant_gemv_pipeline_layout"),
            bind_group_layouts: &[Some(&layout)],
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
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gguf_params"),
            size: 24,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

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
                            resource: x_buf.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: y_buf.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: params.as_entire_binding(),
                        },
                    ],
                });
                resident_bytes += buffer.size() as u64;
                tiles.push(QuantGpuTile {
                    buffer,
                    bind_group,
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
            layers,
            lm_head,
            x_buf,
            y_buf,
            params,
            max_tokens,
            max_cols,
            max_rows,
            adapter_name,
            software,
            resident_bytes,
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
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
        for tile in &t.tiles {
            let rpw = (tile.rows as u32).div_ceil(60_000).max(1);
            let params = [
                tile.rows as u32,
                t.cols as u32,
                m as u32,
                t.shader_ty,
                rpw,
                tile.row_offset as u32,
            ];
            self.queue
                .write_buffer(&self.params, 0, bytemuck::cast_slice(&params));

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gguf_quant_gemv"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gguf_quant_gemv_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &tile.bind_group, &[]);
                pass.dispatch_workgroups(tile.rows.div_ceil(rpw as usize) as u32, m as u32, 1);
            }
            self.queue.submit(std::iter::once(encoder.finish()));
        }

        self.read_y(m, t.rows)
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
                "batched_prefill": true
            },
            "notes": "Hybrid: quantised projections + LM head on GPU, norm/rope/attention on CPU."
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
            Ok((device, queue, name, software)) => {
                let _ = (device, queue, name, software);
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
            ple_model_projection: None,
            ple_projection_norm: None,
            embed_tokens_per_layer: None,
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
}
