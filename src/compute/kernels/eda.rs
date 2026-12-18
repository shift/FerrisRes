//! GPU implementation of the optional three-layer EDA router MLP.
//!
//! The router weights follow the same flat row-major convention as
//! [`crate::model::eda_router::EdaRouter`]:
//! - `w1`: `[router_hidden, hidden_dim + state_dim]`
//! - `w2`: `[router_hidden, router_hidden]`
//! - `w3`: `[route_count, router_hidden]`
//!
//! The carried state is per token (`[batch, state_dim]`), so a batch of one
//! reduces exactly to the CPU `EdaRouter` reference.

use crate::compute::GpuBuffer;
use crate::error::Result;
use std::sync::Arc;
use wgpu::{
    BindGroupLayoutEntry, BindingType, BufferBindingType, BufferDescriptor, BufferUsages, Device,
    ShaderStages,
};

pub const EDA_LAYER1_WGSL: &str = r#"
struct EdaParams {
    batch_size: u32,
    hidden_dim: u32,
    state_dim: u32,
    router_hidden: u32,
    route_count: u32,
    scale_bits: u32,
    _pad0: u32,
    _pad1: u32,
}
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> state: array<f32>;
@group(0) @binding(2) var<storage, read> w1: array<f32>;
@group(0) @binding(3) var<storage, read> b1: array<f32>;
@group(0) @binding(4) var<storage, read_write> h1: array<f32>;
@group(0) @binding(5) var<uniform> p: EdaParams;
@compute @workgroup_size(256)
fn eda_layer1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p.batch_size * p.router_hidden;
    if (idx >= total) { return; }
    let t = idx / p.router_hidden;
    let r = idx % p.router_hidden;
    let in_dim = p.hidden_dim + p.state_dim;
    var acc = b1[r];
    let in_base = t * p.hidden_dim;
    let w_base = r * in_dim;
    for (var c: u32 = 0u; c < p.hidden_dim; c = c + 1u) {
        acc = acc + input[in_base + c] * w1[w_base + c];
    }
    let st_base = t * p.state_dim;
    for (var c: u32 = 0u; c < p.state_dim; c = c + 1u) {
        acc = acc + state[st_base + c] * w1[w_base + p.hidden_dim + c];
    }
    h1[idx] = tanh(acc);
}
"#;

pub const EDA_LAYER2_WGSL: &str = r#"
struct EdaParams2 {
    batch_size: u32,
    state_dim: u32,
    router_hidden: u32,
    route_count: u32,
    scale_bits: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(0) var<storage, read> h1_in: array<f32>;
@group(0) @binding(1) var<storage, read_write> state_out: array<f32>;
@group(0) @binding(2) var<storage, read> w2: array<f32>;
@group(0) @binding(3) var<storage, read> b2: array<f32>;
@group(0) @binding(4) var<storage, read_write> h2: array<f32>;
@group(0) @binding(5) var<uniform> p2: EdaParams2;
@compute @workgroup_size(256)
fn eda_layer2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p2.batch_size * p2.router_hidden;
    if (idx >= total) { return; }
    let t = idx / p2.router_hidden;
    let r = idx % p2.router_hidden;
    var acc = b2[r];
    let h_base = t * p2.router_hidden;
    let w_base = r * p2.router_hidden;
    for (var c: u32 = 0u; c < p2.router_hidden; c = c + 1u) {
        acc = acc + h1_in[h_base + c] * w2[w_base + c];
    }
    let val = tanh(acc);
    h2[idx] = val;
    if (r < p2.state_dim) {
        state_out[t * p2.state_dim + r] = val * bitcast<f32>(p2.scale_bits);
    }
}
"#;

pub const EDA_LAYER3_WGSL: &str = r#"
struct EdaParams3 {
    batch_size: u32,
    state_dim: u32,
    router_hidden: u32,
    route_count: u32,
    scale_bits: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(0) var<storage, read> h2_in: array<f32>;
@group(0) @binding(1) var<storage, read> w3: array<f32>;
@group(0) @binding(2) var<storage, read> b3: array<f32>;
@group(0) @binding(3) var<storage, read_write> logits: array<f32>;
@group(0) @binding(4) var<uniform> p3: EdaParams3;
@compute @workgroup_size(256)
fn eda_layer3(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p3.batch_size * p3.route_count;
    if (idx >= total) { return; }
    let t = idx / p3.route_count;
    let e = idx % p3.route_count;
    var acc = b3[e];
    let h_base = t * p3.router_hidden;
    let w_base = e * p3.router_hidden;
    for (var c: u32 = 0u; c < p3.router_hidden; c = c + 1u) {
        acc = acc + h2_in[h_base + c] * w3[w_base + c];
    }
    logits[idx] = acc;
}
"#;

fn storage_entry(binding: u32, read_only: bool) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl(device: &Device, label: &str, entries: &[BindGroupLayoutEntry]) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

fn pipeline(
    device: &Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    label: &str,
    entry: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module: shader,
        entry_point: Some(entry),
        cache: None,
        compilation_options: wgpu::PipelineCompilationOptions::default(),
    })
}

pub struct EdaRouterOp {
    layer1: wgpu::ComputePipeline,
    layer2: wgpu::ComputePipeline,
    layer3: wgpu::ComputePipeline,
    bgl1: wgpu::BindGroupLayout,
    bgl2: wgpu::BindGroupLayout,
    bgl3: wgpu::BindGroupLayout,
    device: Arc<Device>,
}

impl EdaRouterOp {
    pub fn new(device: &Arc<Device>) -> Result<Self> {
        let shader1 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("EDA Layer1 Shader"),
            source: wgpu::ShaderSource::Wgsl(EDA_LAYER1_WGSL.into()),
        });
        let shader2 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("EDA Layer2 Shader"),
            source: wgpu::ShaderSource::Wgsl(EDA_LAYER2_WGSL.into()),
        });
        let shader3 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("EDA Layer3 Shader"),
            source: wgpu::ShaderSource::Wgsl(EDA_LAYER3_WGSL.into()),
        });
        let bgl1 = bgl(
            device,
            "EDA Layer1 BGL",
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                uniform_entry(5),
            ],
        );
        let bgl2 = bgl(
            device,
            "EDA Layer2 BGL",
            &[
                storage_entry(0, true),
                storage_entry(1, false),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                uniform_entry(5),
            ],
        );
        let bgl3 = bgl(
            device,
            "EDA Layer3 BGL",
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                uniform_entry(4),
            ],
        );
        let pl1 = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("EDA Layer1 PL"),
            bind_group_layouts: &[Some(&bgl1)],
            immediate_size: 0,
        });
        let pl2 = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("EDA Layer2 PL"),
            bind_group_layouts: &[Some(&bgl2)],
            immediate_size: 0,
        });
        let pl3 = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("EDA Layer3 PL"),
            bind_group_layouts: &[Some(&bgl3)],
            immediate_size: 0,
        });
        Ok(Self {
            layer1: pipeline(device, &shader1, &pl1, "EDA Layer1", "eda_layer1"),
            layer2: pipeline(device, &shader2, &pl2, "EDA Layer2", "eda_layer2"),
            layer3: pipeline(device, &shader3, &pl3, "EDA Layer3", "eda_layer3"),
            bgl1,
            bgl2,
            bgl3,
            device: Arc::clone(device),
        })
    }

    fn uniform_u32(&self, data: &[u32; 8]) -> wgpu::Buffer {
        let buf = self.device.create_buffer(&BufferDescriptor {
            label: Some("EDA Router Params"),
            size: 32,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        buf.slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(bytemuck::cast_slice(data));
        buf.unmap();
        buf
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        input: &GpuBuffer,
        state: &GpuBuffer,
        w1: &GpuBuffer,
        b1: &GpuBuffer,
        w2: &GpuBuffer,
        b2: &GpuBuffer,
        w3: &GpuBuffer,
        b3: &GpuBuffer,
        h1: &GpuBuffer,
        h2: &GpuBuffer,
        logits: &GpuBuffer,
        batch_size: u32,
        hidden_dim: u32,
        state_dim: u32,
        router_hidden: u32,
        route_count: u32,
        scale: f32,
    ) -> Result<()> {
        let scale_bits = scale.to_bits();
        let p1: [u32; 8] = [
            batch_size,
            hidden_dim,
            state_dim,
            router_hidden,
            route_count,
            scale_bits,
            0,
            0,
        ];
        let uniform1 = self.uniform_u32(&p1);
        let bg1 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("EDA Layer1 BG"),
            layout: &self.bgl1,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: state.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: w1.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b1.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: h1.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: uniform1.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("EDA Layer1 Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.layer1);
            pass.set_bind_group(0, &bg1, &[]);
            let total = batch_size * router_hidden;
            pass.dispatch_workgroups(total.div_ceil(256).max(1), 1, 1);
        }

        let p2: [u32; 8] = [
            batch_size,
            state_dim,
            router_hidden,
            route_count,
            scale_bits,
            0,
            0,
            0,
        ];
        let uniform2 = self.uniform_u32(&p2);
        let bg2 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("EDA Layer2 BG"),
            layout: &self.bgl2,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: h1.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: state.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: w2.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b2.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: h2.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: uniform2.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("EDA Layer2 Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.layer2);
            pass.set_bind_group(0, &bg2, &[]);
            let total = batch_size * router_hidden;
            pass.dispatch_workgroups(total.div_ceil(256).max(1), 1, 1);
        }

        let uniform3 = self.uniform_u32(&p2);
        let bg3 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("EDA Layer3 BG"),
            layout: &self.bgl3,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: h2.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: w3.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b3.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: logits.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: uniform3.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("EDA Layer3 Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.layer3);
            pass.set_bind_group(0, &bg3, &[]);
            let total = batch_size * route_count;
            pass.dispatch_workgroups(total.div_ceil(256).max(1), 1, 1);
        }
        Ok(())
    }
}
