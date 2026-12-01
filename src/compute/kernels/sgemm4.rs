//! 4x4-register-blocked SGEMM for the training backward pass.
//!
//! The 2x2 kernel issues 8 shared loads for 4 FMAs per reduction step; this
//! one issues 8 loads for 16 FMAs, and loads the global operands as `vec4`.
//! A workgroup is 16x16 threads computing a 64x64 output tile, so a tile is
//! shared by four times as many FMAs. Shared tiles are `[reduction][output]`
//! with stride 65 (64 + 1) so a fixed reduction index does not put all lanes
//! on one bank.
//!
//! Products, same conventions as `sgemm`:
//! * NN  C[M,N] = A[M,K] · B[K,N]       (weights [in,out])
//! * NT  C[M,N] = A[M,K] · B[N,K]^T     (weights [out,in])
//! * TN  C[K,N] = A[M,K]^T · B[M,N]     (weight gradient)
//!
//! `C` is overwritten unless the accumulate flag is set.

use std::sync::Arc;

use wgpu::{
    BindGroupLayoutEntry, BindingType, BufferBindingType, ComputePipeline, Device, Queue,
    ShaderStages,
};

use crate::compute::GpuBuffer;
use crate::error::Result;

const SGEMM4_WGSL: &str = r#"
struct P { m: u32, k: u32, n: u32, flags: u32 }

@group(0) @binding(0) var<storage, read>       a: array<f32>;
@group(0) @binding(1) var<storage, read>       b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform>             p: P;

var<workgroup> a_t: array<f32, 32 * 65>;  // [reduction][output]
var<workgroup> b_t: array<f32, 32 * 65>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let m0 = wg.x * 64u;
    let n0 = wg.y * 64u;
    let tid = lid.x + lid.y * 16u;
    let transposed = (p.flags & 1u) != 0u;

    var acc00 = 0.0; var acc01 = 0.0; var acc02 = 0.0; var acc03 = 0.0;
    var acc10 = 0.0; var acc11 = 0.0; var acc12 = 0.0; var acc13 = 0.0;
    var acc20 = 0.0; var acc21 = 0.0; var acc22 = 0.0; var acc23 = 0.0;
    var acc30 = 0.0; var acc31 = 0.0; var acc32 = 0.0; var acc33 = 0.0;

    let tiles = (p.k + 31u) / 32u;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let k0 = t * 32u;
        for (var r = 0u; r < 2u; r = r + 1u) {
            let e = tid + r * 256u;
            let row = e / 8u;       // 0..63
            let c4 = e % 8u;        // vec4 index in the 32-wide reduction tile

            let am = m0 + row;
            let ak = k0 + c4 * 4u;
            if (am < p.m && ak + 3u < p.k) {
                let v = vec4<f32>(a[am * p.k + ak], a[am * p.k + ak + 1u],
                                  a[am * p.k + ak + 2u], a[am * p.k + ak + 3u]);
                a_t[(c4 * 4u + 0u) * 65u + row] = v.x;
                a_t[(c4 * 4u + 1u) * 65u + row] = v.y;
                a_t[(c4 * 4u + 2u) * 65u + row] = v.z;
                a_t[(c4 * 4u + 3u) * 65u + row] = v.w;
            } else {
                for (var j = 0u; j < 4u; j = j + 1u) {
                    let ok = am < p.m && ak + j < p.k;
                    a_t[(c4 * 4u + j) * 65u + row] = select(0.0, a[am * p.k + ak + j], ok);
                }
            }

            if (transposed) {
                let bn = n0 + row;
                let bk = k0 + c4 * 4u;
                if (bn < p.n && bk + 3u < p.k) {
                    let v = vec4<f32>(b[bn * p.k + bk], b[bn * p.k + bk + 1u],
                                      b[bn * p.k + bk + 2u], b[bn * p.k + bk + 3u]);
                    b_t[(c4 * 4u + 0u) * 65u + row] = v.x;
                    b_t[(c4 * 4u + 1u) * 65u + row] = v.y;
                    b_t[(c4 * 4u + 2u) * 65u + row] = v.z;
                    b_t[(c4 * 4u + 3u) * 65u + row] = v.w;
                } else {
                    for (var j = 0u; j < 4u; j = j + 1u) {
                        let ok = bn < p.n && bk + j < p.k;
                        b_t[(c4 * 4u + j) * 65u + row] = select(0.0, b[bn * p.k + bk + j], ok);
                    }
                }
            } else {
                // Non-transposed B is [K, N]: the tile is 32 reduction rows x
                // 64 output columns, i.e. 16 vec4 per row, not the 8 of the A
                // tile.
                let brow = e / 16u;
                let bc4 = e % 16u;
                let bk = k0 + brow;
                let bn = n0 + bc4 * 4u;
                if (bk < p.k && bn + 3u < p.n) {
                    let v = vec4<f32>(b[bk * p.n + bn], b[bk * p.n + bn + 1u],
                                      b[bk * p.n + bn + 2u], b[bk * p.n + bn + 3u]);
                    b_t[brow * 65u + bc4 * 4u + 0u] = v.x;
                    b_t[brow * 65u + bc4 * 4u + 1u] = v.y;
                    b_t[brow * 65u + bc4 * 4u + 2u] = v.z;
                    b_t[brow * 65u + bc4 * 4u + 3u] = v.w;
                } else {
                    for (var j = 0u; j < 4u; j = j + 1u) {
                        let ok = bk < p.k && bn + j < p.n;
                        b_t[brow * 65u + bc4 * 4u + j] = select(0.0, b[bk * p.n + bn + j], ok);
                    }
                }
            }
        }
        workgroupBarrier();

        // A thread owns rows {x, x+16, x+32, x+48} and columns {y, y+16,
        // y+32, y+48} rather than four adjacent of each. Inside a warp the 16
        // x-lanes then read 16 distinct banks and the two y-values read the
        // same two addresses (a broadcast), instead of the four-way conflict
        // the adjacent mapping caused on every one of the eight loads.
        let r0 = lid.x;
        let c0 = lid.y;
        let r1 = lid.x + 16u;
        let r2 = lid.x + 32u;
        let r3 = lid.x + 48u;
        let c1 = lid.y + 16u;
        let c2 = lid.y + 32u;
        let c3 = lid.y + 48u;
        for (var kk = 0u; kk < 32u; kk = kk + 1u) {
            let a0 = a_t[kk * 65u + r0];
            let a1 = a_t[kk * 65u + r1];
            let a2 = a_t[kk * 65u + r2];
            let a3 = a_t[kk * 65u + r3];
            let b0 = b_t[kk * 65u + c0];
            let b1 = b_t[kk * 65u + c1];
            let b2 = b_t[kk * 65u + c2];
            let b3 = b_t[kk * 65u + c3];
            acc00 = acc00 + a0 * b0; acc01 = acc01 + a0 * b1;
            acc02 = acc02 + a0 * b2; acc03 = acc03 + a0 * b3;
            acc10 = acc10 + a1 * b0; acc11 = acc11 + a1 * b1;
            acc12 = acc12 + a1 * b2; acc13 = acc13 + a1 * b3;
            acc20 = acc20 + a2 * b0; acc21 = acc21 + a2 * b1;
            acc22 = acc22 + a2 * b2; acc23 = acc23 + a2 * b3;
            acc30 = acc30 + a3 * b0; acc31 = acc31 + a3 * b1;
            acc32 = acc32 + a3 * b2; acc33 = acc33 + a3 * b3;
        }
        workgroupBarrier();
    }

    let accumulate = (p.flags & 2u) != 0u;
    let r0 = lid.x;
    let c0 = lid.y;
    let r1 = lid.x + 16u;
    let r2 = lid.x + 32u;
    let r3 = lid.x + 48u;
    let c1 = lid.y + 16u;
    let c2 = lid.y + 32u;
    let c3 = lid.y + 48u;
    store(m0 + r0, n0 + c0, acc00, accumulate);
    store(m0 + r0, n0 + c1, acc01, accumulate);
    store(m0 + r0, n0 + c2, acc02, accumulate);
    store(m0 + r0, n0 + c3, acc03, accumulate);
    store(m0 + r1, n0 + c0, acc10, accumulate);
    store(m0 + r1, n0 + c1, acc11, accumulate);
    store(m0 + r1, n0 + c2, acc12, accumulate);
    store(m0 + r1, n0 + c3, acc13, accumulate);
    store(m0 + r2, n0 + c0, acc20, accumulate);
    store(m0 + r2, n0 + c1, acc21, accumulate);
    store(m0 + r2, n0 + c2, acc22, accumulate);
    store(m0 + r2, n0 + c3, acc23, accumulate);
    store(m0 + r3, n0 + c0, acc30, accumulate);
    store(m0 + r3, n0 + c1, acc31, accumulate);
    store(m0 + r3, n0 + c2, acc32, accumulate);
    store(m0 + r3, n0 + c3, acc33, accumulate);
}

fn store(row: u32, col: u32, value: f32, accumulate: bool) {
    if (row >= p.m || col >= p.n) { return; }
    let i = row * p.n + col;
    if (accumulate) { c[i] = c[i] + value; } else { c[i] = value; }
}
"#;

const SGEMM4_TN_WGSL: &str = r#"
struct P { m: u32, k: u32, n: u32, flags: u32 }

@group(0) @binding(0) var<storage, read>       a: array<f32>;  // [M, K]
@group(0) @binding(1) var<storage, read>       b: array<f32>;  // [M, N]
@group(0) @binding(2) var<storage, read_write> c: array<f32>;  // [K, N]
@group(0) @binding(3) var<uniform>             p: P;

var<workgroup> a_t: array<f32, 32 * 65>;  // [m][k]
var<workgroup> b_t: array<f32, 32 * 65>;  // [m][n]

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let k0 = wg.x * 64u;
    let n0 = wg.y * 64u;
    let tid = lid.x + lid.y * 16u;

    var acc00 = 0.0; var acc01 = 0.0; var acc02 = 0.0; var acc03 = 0.0;
    var acc10 = 0.0; var acc11 = 0.0; var acc12 = 0.0; var acc13 = 0.0;
    var acc20 = 0.0; var acc21 = 0.0; var acc22 = 0.0; var acc23 = 0.0;
    var acc30 = 0.0; var acc31 = 0.0; var acc32 = 0.0; var acc33 = 0.0;

    let tiles = (p.m + 31u) / 32u;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let m0 = t * 32u;
        for (var r = 0u; r < 2u; r = r + 1u) {
            let e = tid + r * 256u;
            let row = e / 16u;   // 0..31 (reduction row)
            let c4 = e % 16u;    // vec4 index in a 64-wide output tile

            let am = m0 + row;
            let ak = k0 + c4 * 4u;
            if (am < p.m && ak + 3u < p.k) {
                let v = vec4<f32>(a[am * p.k + ak], a[am * p.k + ak + 1u],
                                  a[am * p.k + ak + 2u], a[am * p.k + ak + 3u]);
                a_t[row * 65u + c4 * 4u + 0u] = v.x;
                a_t[row * 65u + c4 * 4u + 1u] = v.y;
                a_t[row * 65u + c4 * 4u + 2u] = v.z;
                a_t[row * 65u + c4 * 4u + 3u] = v.w;
            } else {
                for (var j = 0u; j < 4u; j = j + 1u) {
                    let ok = am < p.m && ak + j < p.k;
                    a_t[row * 65u + c4 * 4u + j] = select(0.0, a[am * p.k + ak + j], ok);
                }
            }

            let bn = n0 + c4 * 4u;
            if (am < p.m && bn + 3u < p.n) {
                let v = vec4<f32>(b[am * p.n + bn], b[am * p.n + bn + 1u],
                                  b[am * p.n + bn + 2u], b[am * p.n + bn + 3u]);
                b_t[row * 65u + c4 * 4u + 0u] = v.x;
                b_t[row * 65u + c4 * 4u + 1u] = v.y;
                b_t[row * 65u + c4 * 4u + 2u] = v.z;
                b_t[row * 65u + c4 * 4u + 3u] = v.w;
            } else {
                for (var j = 0u; j < 4u; j = j + 1u) {
                    let ok = am < p.m && bn + j < p.n;
                    b_t[row * 65u + c4 * 4u + j] = select(0.0, b[am * p.n + bn + j], ok);
                }
            }
        }
        workgroupBarrier();

        // Strided 4x4 ownership, as in the NN kernel: a warp reads distinct
        // banks for the four k values and a broadcast for the four n values.
        let kk0 = lid.x;
        let nn0 = lid.y;
        let kk1 = lid.x + 16u;
        let kk2 = lid.x + 32u;
        let kk3 = lid.x + 48u;
        let nn1 = lid.y + 16u;
        let nn2 = lid.y + 32u;
        let nn3 = lid.y + 48u;
        for (var mm = 0u; mm < 32u; mm = mm + 1u) {
            let a0 = a_t[mm * 65u + kk0];
            let a1 = a_t[mm * 65u + kk1];
            let a2 = a_t[mm * 65u + kk2];
            let a3 = a_t[mm * 65u + kk3];
            let b0 = b_t[mm * 65u + nn0];
            let b1 = b_t[mm * 65u + nn1];
            let b2 = b_t[mm * 65u + nn2];
            let b3 = b_t[mm * 65u + nn3];
            acc00 = acc00 + a0 * b0; acc01 = acc01 + a0 * b1;
            acc02 = acc02 + a0 * b2; acc03 = acc03 + a0 * b3;
            acc10 = acc10 + a1 * b0; acc11 = acc11 + a1 * b1;
            acc12 = acc12 + a1 * b2; acc13 = acc13 + a1 * b3;
            acc20 = acc20 + a2 * b0; acc21 = acc21 + a2 * b1;
            acc22 = acc22 + a2 * b2; acc23 = acc23 + a2 * b3;
            acc30 = acc30 + a3 * b0; acc31 = acc31 + a3 * b1;
            acc32 = acc32 + a3 * b2; acc33 = acc33 + a3 * b3;
        }
        workgroupBarrier();
    }

    let accumulate = (p.flags & 2u) != 0u;
    let kk0 = lid.x;
    let nn0 = lid.y;
    let kk1 = lid.x + 16u;
    let kk2 = lid.x + 32u;
    let kk3 = lid.x + 48u;
    let nn1 = lid.y + 16u;
    let nn2 = lid.y + 32u;
    let nn3 = lid.y + 48u;
    store(k0 + kk0, n0 + nn0, acc00, accumulate);
    store(k0 + kk0, n0 + nn1, acc01, accumulate);
    store(k0 + kk0, n0 + nn2, acc02, accumulate);
    store(k0 + kk0, n0 + nn3, acc03, accumulate);
    store(k0 + kk1, n0 + nn0, acc10, accumulate);
    store(k0 + kk1, n0 + nn1, acc11, accumulate);
    store(k0 + kk1, n0 + nn2, acc12, accumulate);
    store(k0 + kk1, n0 + nn3, acc13, accumulate);
    store(k0 + kk2, n0 + nn0, acc20, accumulate);
    store(k0 + kk2, n0 + nn1, acc21, accumulate);
    store(k0 + kk2, n0 + nn2, acc22, accumulate);
    store(k0 + kk2, n0 + nn3, acc23, accumulate);
    store(k0 + kk3, n0 + nn0, acc30, accumulate);
    store(k0 + kk3, n0 + nn1, acc31, accumulate);
    store(k0 + kk3, n0 + nn2, acc32, accumulate);
    store(k0 + kk3, n0 + nn3, acc33, accumulate);
}

fn store(row: u32, col: u32, value: f32, accumulate: bool) {
    if (row >= p.k || col >= p.n) { return; }
    let i = row * p.n + col;
    if (accumulate) { c[i] = c[i] + value; } else { c[i] = value; }
}
"#;

pub struct Sgemm4Op {
    nn_pipeline: ComputePipeline,
    tn_pipeline: ComputePipeline,
    layout: wgpu::BindGroupLayout,
    device: Arc<Device>,
    queue: Arc<Queue>,
    params_pool: crate::compute::params_pool::ParamsPool,
}

impl Sgemm4Op {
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
            label: Some("SGEMM4 BGL"),
            entries: &[
                storage(0, true),
                storage(1, true),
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
        let nn_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("SGEMM4 NN/NT Shader"),
            source: wgpu::ShaderSource::Wgsl(SGEMM4_WGSL.into()),
        });
        let tn_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("SGEMM4 TN Shader"),
            source: wgpu::ShaderSource::Wgsl(SGEMM4_TN_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("SGEMM4 Pipeline Layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make = |label: &str, module: &wgpu::ShaderModule| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module,
                entry_point: Some("main"),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            })
        };
        crate::compute::profile::init(device);
        Ok(Self {
            nn_pipeline: make("SGEMM4 NN Pipeline", &nn_shader),
            tn_pipeline: make("SGEMM4 TN Pipeline", &tn_shader),
            layout,
            device: Arc::clone(device),
            queue: Arc::clone(queue),
            params_pool: crate::compute::params_pool::ParamsPool::new(device, queue, 16, 4096)?,
        })
    }

    pub fn dispatch_nn(
        &self,
        enc: &mut wgpu::CommandEncoder,
        a: &GpuBuffer,
        b: &GpuBuffer,
        c: &GpuBuffer,
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<()> {
        self.dispatch(
            &self.nn_pipeline,
            enc,
            a,
            b,
            c,
            m,
            k,
            n,
            0,
            m,
            n,
            "sgemm4_nn",
        )
    }

    pub fn dispatch_nt(
        &self,
        enc: &mut wgpu::CommandEncoder,
        a: &GpuBuffer,
        b: &GpuBuffer,
        c: &GpuBuffer,
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<()> {
        self.dispatch(
            &self.nn_pipeline,
            enc,
            a,
            b,
            c,
            m,
            k,
            n,
            1 | 2,
            m,
            n,
            "sgemm4_nt_da",
        )
    }

    /// `C[M,N] = A[M,K] · B[N,K]^T`, overwriting `C`. The tied LM head is this
    /// product: `hidden[M,K] · embed[N,K]^T`.
    pub fn dispatch_nt_overwrite(
        &self,
        enc: &mut wgpu::CommandEncoder,
        a: &GpuBuffer,
        b: &GpuBuffer,
        c: &GpuBuffer,
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<()> {
        self.dispatch(
            &self.nn_pipeline,
            enc,
            a,
            b,
            c,
            m,
            k,
            n,
            1,
            m,
            n,
            "sgemm4_nt_head",
        )
    }

    pub fn dispatch_tn(
        &self,
        enc: &mut wgpu::CommandEncoder,
        a: &GpuBuffer,
        b: &GpuBuffer,
        c: &GpuBuffer,
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<()> {
        self.dispatch(
            &self.tn_pipeline,
            enc,
            a,
            b,
            c,
            m,
            k,
            n,
            2,
            k,
            n,
            "sgemm4_tn_dw",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        pipeline: &ComputePipeline,
        enc: &mut wgpu::CommandEncoder,
        a: &GpuBuffer,
        b: &GpuBuffer,
        c: &GpuBuffer,
        m: u32,
        k: u32,
        n: u32,
        flags: u32,
        rows: u32,
        cols: u32,
        label: &'static str,
    ) -> Result<()> {
        let params: [u32; 4] = [m, k, n, flags];
        let params_buffer = self.params_pool.write(bytemuck::cast_slice(&params));
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SGEMM4 Bind Group"),
            layout: &self.layout,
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
                    resource: c.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buffer.buffer().as_entire_binding(),
                },
            ],
        });
        let gx = rows.div_ceil(64);
        let gy = cols.div_ceil(64);
        let token = crate::compute::profile::begin(label, (m, k, n), true);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sgemm4"),
            timestamp_writes: crate::compute::profile::writes(token),
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
        drop(pass);
        Ok(())
    }
}
