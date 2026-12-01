//! Device-side packing: f32 ternary master -> 2-bit words + group scales.
//!
//! This is the refresh-time transform that feeds the packed ternary matmul.
//! It is deliberately separate from [`super::ternary_quantise`], which writes a
//! dequantised f32 forward copy: the packed path does not need that copy, only
//! the words and the scales.
//!
//! Exactness is the contract. The scale pass must reproduce
//! [`crate::training::ternary::TernaryTensor::quantise`] bit for bit: one
//! thread per flat group sums `|w|` in ascending index order and rounds half
//! away from zero, exactly as the host does. The pack pass then reuses that
//! scale, so `code * scale` is the identical f32 the host would dequantise to.
//! `tests/packed_ternary_parity.rs` compares the two.

use std::sync::Arc;
use wgpu::{
    BindGroupLayoutEntry, BindingType, BufferBindingType, BufferDescriptor, BufferUsages, Device,
    Queue, ShaderStages,
};

use crate::compute::GpuBuffer;
use crate::error::Result;

const PACK_WGSL: &str = r#"
struct P {
    rows: u32,
    cols: u32,
    cols_packed: u32,
    group_size: u32,
    groups: u32,
    zero_index: u32,
    scale_grid_x: u32,
    rule: u32,          // 0 = abs-mean, 1 = max-abs
    pack_grid_x: u32,
    num_words: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read>       master: array<f32>;
@group(0) @binding(1) var<storage, read_write> packed: array<u32>;
@group(0) @binding(2) var<storage, read_write> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> zeros: array<atomic<u32>>;
@group(0) @binding(4) var<uniform>             p: P;

var<workgroup> scale_shared: f32;

fn finite(v: f32) -> bool {
    return v == v && abs(v) <= 3.402823e38;
}

@compute @workgroup_size(64)
fn scales_main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let group = wg.y * p.scale_grid_x + wg.x;
    if (group >= p.groups) { return; }
    let numel = p.rows * p.cols;
    let start = group * p.group_size;
    let end = min(start + p.group_size, numel);
    if (end <= start) { return; }
    if (lid.x == 0u) {
        var scale = 1.0;
        if (p.rule == 0u) {
            var sum = 0.0;
            for (var i = start; i < end; i = i + 1u) {
                sum = sum + abs(master[i]);
            }
            scale = sum / f32(end - start);
        } else {
            var peak = 0.0;
            for (var i = start; i < end; i = i + 1u) {
                peak = max(peak, abs(master[i]));
            }
            scale = peak;
        }
        if (!(scale > 0.0) || !finite(scale)) { scale = 1.0; }
        scales[group] = scale;
    }
}

@compute @workgroup_size(64)
fn pack_main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let word_index = (wg.y * p.pack_grid_x + wg.x) * 64u + lid.x;
    if (word_index >= p.num_words) { return; }

    let row = word_index / p.cols_packed;
    let word_in_row = word_index % p.cols_packed;
    var word = 0u;
    var zero_count = 0u;

    for (var b = 0u; b < 16u; b = b + 1u) {
        let col = word_in_row * 16u + b;
        if (col >= p.cols) { break; }
        let flat = row * p.cols + col;
        let scale = scales[flat / p.group_size];
        let v = master[flat];
        var code = 1u; // 0b01 = zero
        if (!finite(v)) {
            zero_count = zero_count + 1u;
        } else {
            let x = v / scale;
            let a = floor(abs(x) + 0.5);
            let r = select(a, -a, x < 0.0);
            let q = clamp(r, -1.0, 1.0);
            if (q == 0.0) {
                zero_count = zero_count + 1u;
            } else if (q < 0.0) {
                code = 0u; // 0b00 = -1
            } else {
                code = 2u; // 0b10 = +1
            }
        }
        word = word | (code << (b * 2u));
    }

    packed[word_index] = word;
    if (zero_count > 0u) {
        atomicAdd(&zeros[p.zero_index], zero_count);
    }
}
"#;

/// WebGPU caps each dispatch dimension at 65,535 workgroups.
const MAX_WORKGROUPS: u32 = 65_535;

fn grid(items: u32) -> (u32, u32) {
    if items == 0 {
        return (0, 0);
    }
    let gx = items.min(MAX_WORKGROUPS);
    let gy = (items + MAX_WORKGROUPS - 1) / MAX_WORKGROUPS;
    (gx, gy)
}

pub struct TernaryPackOp {
    scale_pipeline: wgpu::ComputePipeline,
    pack_pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    device: Arc<Device>,
    queue: Arc<Queue>,
}

impl TernaryPackOp {
    pub fn new(device: &Arc<Device>, queue: &Arc<Queue>) -> Result<Self> {
        let storage = |binding: u32, read_only: bool| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Ternary Pack BGL"),
            entries: &[
                storage(0, true),
                storage(1, false),
                storage(2, false),
                storage(3, false),
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Ternary Pack Shader"),
            source: wgpu::ShaderSource::Wgsl(PACK_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Ternary Pack Pipeline Layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            })
        };
        Ok(Self {
            scale_pipeline: make("Ternary Pack Scales Pipeline", "scales_main"),
            pack_pipeline: make("Ternary Pack Words Pipeline", "pack_main"),
            layout,
            device: Arc::clone(device),
            queue: Arc::clone(queue),
        })
    }

    /// Pack `master` (`rows * cols` f32) into `packed` words and `scales`.
    /// `zeros[zero_index]` is incremented by the number of zero codes.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch(
        &self,
        enc: &mut wgpu::CommandEncoder,
        master: &GpuBuffer,
        packed: &GpuBuffer,
        scales: &GpuBuffer,
        zeros: &GpuBuffer,
        rows: u32,
        cols: u32,
        group_size: u32,
        max_abs: bool,
        zero_index: u32,
    ) -> Result<()> {
        assert!(group_size > 0, "ternary group size must be > 0");
        let numel = rows * cols;
        let groups = numel.div_ceil(group_size);
        let cols_packed = cols.div_ceil(16);
        let num_words = rows * cols_packed;
        let (scale_gx, scale_gy) = grid(groups);
        let (pack_gx, pack_gy) = grid(num_words.div_ceil(64));
        let params: [u32; 12] = [
            rows,
            cols,
            cols_packed,
            group_size,
            groups,
            zero_index,
            scale_gx,
            u32::from(max_abs),
            pack_gx,
            num_words,
            0,
            0,
        ];
        let params_buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("Ternary Pack Params"),
            size: 48,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&params_buffer, 0, bytemuck::cast_slice(&params));
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Ternary Pack Bind Group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: master.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: packed.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scales.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: zeros.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });

        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ternary_pack_scales"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.scale_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(scale_gx, scale_gy, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ternary_pack_words"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pack_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(pack_gx, pack_gy, 1);
        }
        Ok(())
    }
}
