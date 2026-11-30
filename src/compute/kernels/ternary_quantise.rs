//! Device-side ternary quantisation: master f32 -> forward f32.
//!
//! The host refresh reads the f32 master back over PCIe, quantises on the CPU
//! and writes the dequantised forward copy back. At 768 wide x 8 layers that is
//! ~56 MiB in each direction per refresh. This kernel does the same transform
//! in place on the device, so the master never leaves VRAM.
//!
//! Exactness matters: the host path (`TernaryTensor::quantise` +
//! `dequantise`) defines the model's forward weights, and a checkpoint
//! produced with one path must match the other elementwise. One thread per
//! group therefore sums `|w|` sequentially in ascending index order, exactly
//! as `group.iter().map(|v| v.abs()).sum::<f32>()` does, and rounds half away
//! from zero as Rust's `f32::round` does (WGSL `round()` rounds half to even).
//! `tests/ternary_quantise_parity.rs` compares the two elementwise.
//!
//! Zero counts for the per-layer diagnostic are accumulated on the device into
//! one `atomic<u32>` per tensor, so the diagnostic does not force a readback.

use std::sync::Arc;
use wgpu::{
    BindGroupLayoutEntry, BindingType, BufferBindingType, BufferDescriptor, BufferUsages, Device,
    Queue, ShaderStages,
};

use crate::compute::GpuBuffer;
use crate::error::Result;

const QUANTISE_WGSL: &str = r#"
struct P {
    numel: u32,
    group_size: u32,
    groups: u32,
    grid_x: u32,
    rule: u32,      // 0 = abs-mean, 1 = max-abs
    zero_index: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read>       master: array<f32>;
@group(0) @binding(1) var<storage, read_write> forward: array<f32>;
@group(0) @binding(2) var<storage, read_write> zeros: array<atomic<u32>>;
@group(0) @binding(3) var<uniform>             p: P;

var<workgroup> scale_shared: f32;

// WGSL has no isFinite: NaN fails v == v, and f32::MAX is 3.402823e38.
fn finite(v: f32) -> bool {
    return v == v && abs(v) <= 3.402823e38;
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let group = wg.y * p.grid_x + wg.x;
    if (group >= p.groups) { return; }
    let start = group * p.group_size;
    let end = min(start + p.group_size, p.numel);
    if (end <= start) { return; }

    // One thread computes the scale sequentially. A tree reduction would sum
    // in a different order and could change the last bit of the scale, which
    // changes the forward weights. The group is 64 or 128 floats, so this is a
    // short serial section per workgroup, not a bandwidth problem.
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
        scale_shared = scale;
    }
    workgroupBarrier();
    let scale = scale_shared;

    var local_zeros = 0u;
    for (var i = start + lid.x; i < end; i = i + 64u) {
        let v = master[i];
        if (!finite(v)) {
            forward[i] = 0.0;
            local_zeros = local_zeros + 1u;
            continue;
        }
        let x = v / scale;
        // round half away from zero, matching Rust's f32::round.
        let a = floor(abs(x) + 0.5);
        let r = select(a, -a, x < 0.0);
        let q = clamp(r, -1.0, 1.0);
        if (q == 0.0) {
            // The host writes `0i8 as f32 * scale`, i.e. +0.0. Preserve the
            // sign of zero too: the parity test compares bits.
            forward[i] = 0.0;
            local_zeros = local_zeros + 1u;
        } else {
            forward[i] = q * scale;
        }
    }
    if (local_zeros > 0u) {
        atomicAdd(&zeros[p.zero_index], local_zeros);
    }
}
"#;

/// WebGPU caps each dispatch dimension at 65,535 workgroups.
const MAX_WORKGROUPS: u32 = 65_535;

fn grid(groups: u32) -> (u32, u32) {
    if groups == 0 {
        return (0, 0);
    }
    let gx = groups.min(MAX_WORKGROUPS);
    let gy = (groups + MAX_WORKGROUPS - 1) / MAX_WORKGROUPS;
    (gx, gy)
}

pub struct TernaryQuantiseOp {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    device: Arc<Device>,
    queue: Arc<Queue>,
}

impl TernaryQuantiseOp {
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
            label: Some("Ternary Quantise BGL"),
            entries: &[
                storage(0, true),
                storage(1, false),
                storage(2, false),
                BindGroupLayoutEntry {
                    binding: 3,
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
            label: Some("Ternary Quantise Shader"),
            source: wgpu::ShaderSource::Wgsl(QUANTISE_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Ternary Quantise Pipeline Layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Ternary Quantise Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });
        Ok(Self {
            pipeline,
            layout,
            device: Arc::clone(device),
            queue: Arc::clone(queue),
        })
    }

    /// Quantise `master` into `forward`. `zeros[zero_index]` is incremented by
    /// the number of zero quantised values in this tensor; the caller clears
    /// the buffer before a refresh and reads it afterwards.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch(
        &self,
        enc: &mut wgpu::CommandEncoder,
        master: &GpuBuffer,
        forward: &GpuBuffer,
        zeros: &GpuBuffer,
        numel: u32,
        group_size: u32,
        max_abs: bool,
        zero_index: u32,
    ) -> Result<()> {
        assert!(group_size > 0, "ternary group size must be > 0");
        let groups = numel.div_ceil(group_size);
        let (gx, gy) = grid(groups);
        let params: [u32; 8] = [
            numel,
            group_size,
            groups,
            gx,
            u32::from(max_abs),
            zero_index,
            0,
            0,
        ];
        let params_buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("Ternary Quantise Params"),
            size: 32,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&params_buffer, 0, bytemuck::cast_slice(&params));
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Ternary Quantise Bind Group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: master.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: forward.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: zeros.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ternary_quantise"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
        drop(pass);
        Ok(())
    }
}
