//! Register-blocked SGEMM kernels for training.
//!
//! The original training matmuls were the bottleneck: the forward kernel had a
//! bank-conflicted shared layout (~25 GFLOP/s on a T4) and the backward kernels
//! were one scalar thread per output element with a global-memory loop over the
//! reduction. A step at seq 1024 measured 7.7 s forward and 13.8 s backward,
//! 92% of the step. This module keeps the same maths with 32x32 output tiles,
//! 16x16 threads, 2x2 register blocking per thread and conflict-free shared
//! tiles.
//!
//! Three products cover the training pass:
//!
//! * `dispatch_nn`  C[M,N] = A[M,K] · B[K,N]       (forward, weights are [in,out])
//! * `dispatch_nt`  C[M,N] = A[M,K] · B[N,K]^T     (dA; weights are [out,in] there)
//! * `dispatch_tn`  C[K,N] = A[M,K]^T · B[M,N]     (dB; reduce over the rows)
//!
//! All three accumulate in f32 and preserve the reduction order within a
//! 32-element tile. They add into `C` when `accumulate` is set, because a
//! backward gradient buffer can receive more than one contribution; the
//! forward product overwrites.

use std::sync::Arc;

use wgpu::{
    BindGroupLayoutEntry, BindingType, BufferBindingType, ComputePipeline, Device, Queue,
    ShaderStages,
};

use crate::compute::GpuBuffer;
use crate::error::Result;

/// `C[M,N] = A[M,K] · B[K,N]`, or `A[M,K] · B[N,K]^T` when `b_transposed`.
/// `flags` bit 0 selects the transposed B load, bit 1 adds into C.
const SGEMM_WGSL: &str = r#"
struct P { m: u32, k: u32, n: u32, flags: u32 }

@group(0) @binding(0) var<storage, read>       a: array<f32>;
@group(0) @binding(1) var<storage, read>       b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform>             p: P;

var<workgroup> a_t: array<f32, 32 * 33>;  // [k][m], stride 33 avoids bank conflicts
var<workgroup> b_t: array<f32, 32 * 33>;  // [k][n], stride 33

@compute @workgroup_size(16, 16)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let m0 = wg.x * 32u;
    let n0 = wg.y * 32u;
    let tid = lid.x + lid.y * 16u;
    let transposed = (p.flags & 1u) != 0u;

    var acc00 = 0.0;
    var acc01 = 0.0;
    var acc10 = 0.0;
    var acc11 = 0.0;

    let tiles = (p.k + 31u) / 32u;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let k0 = t * 32u;
        for (var r = 0u; r < 4u; r = r + 1u) {
            let idx = tid + r * 256u;
            let row = idx / 32u;
            let col = idx % 32u;

            // A tile: row = output row, col = reduction index.
            let am = m0 + row;
            let ak = k0 + col;
            a_t[col * 33u + row] =
                select(0.0, a[am * p.k + ak], am < p.m && ak < p.k);

            // B tile. Non-transposed B is [K, N]: row = reduction, col = output.
            // Transposed B is [N, K]: row = output, col = reduction. Store both
            // as [reduction][output] so the accumulate loop is identical.
            if (transposed) {
                let bn = n0 + row;
                let bk = k0 + col;
                b_t[col * 33u + row] = select(0.0, b[bn * p.k + bk], bn < p.n && bk < p.k);
            } else {
                let bk = k0 + row;
                let bn = n0 + col;
                b_t[row * 33u + col] = select(0.0, b[bk * p.n + bn], bk < p.k && bn < p.n);
            }
        }
        workgroupBarrier();

        let r0 = lid.x * 2u;
        let r1 = r0 + 1u;
        let c0 = lid.y * 2u;
        let c1 = c0 + 1u;
        for (var kk = 0u; kk < 32u; kk = kk + 1u) {
            let a0 = a_t[kk * 33u + r0];
            let a1 = a_t[kk * 33u + r1];
            let b0 = b_t[kk * 33u + c0];
            let b1 = b_t[kk * 33u + c1];
            acc00 = acc00 + a0 * b0;
            acc01 = acc01 + a0 * b1;
            acc10 = acc10 + a1 * b0;
            acc11 = acc11 + a1 * b1;
        }
        workgroupBarrier();
    }

    let accumulate = (p.flags & 2u) != 0u;
    let rr = lid.x * 2u;
    let cc = lid.y * 2u;
    store(m0 + rr, n0 + cc, acc00, accumulate);
    store(m0 + rr, n0 + cc + 1u, acc01, accumulate);
    store(m0 + rr + 1u, n0 + cc, acc10, accumulate);
    store(m0 + rr + 1u, n0 + cc + 1u, acc11, accumulate);
}

fn store(row: u32, col: u32, value: f32, accumulate: bool) {
    if (row >= p.m || col >= p.n) { return; }
    let i = row * p.n + col;
    if (accumulate) {
        c[i] = c[i] + value;
    } else {
        c[i] = value;
    }
}
"#;

/// `C[K,N] = A[M,K]^T · B[M,N]` — both operands are indexed by the reduction
/// row, which is what a weight gradient needs.
const SGEMM_TN_WGSL: &str = r#"
struct P { m: u32, k: u32, n: u32, flags: u32 }

@group(0) @binding(0) var<storage, read>       a: array<f32>;  // [M, K]
@group(0) @binding(1) var<storage, read>       b: array<f32>;  // [M, N]
@group(0) @binding(2) var<storage, read_write> c: array<f32>;  // [K, N]
@group(0) @binding(3) var<uniform>             p: P;

var<workgroup> a_t: array<f32, 32 * 33>;  // [m][k], stride 33
var<workgroup> b_t: array<f32, 32 * 33>;  // [m][n], stride 33

@compute @workgroup_size(16, 16)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let k0 = wg.x * 32u;
    let n0 = wg.y * 32u;
    let tid = lid.x + lid.y * 16u;

    var acc00 = 0.0;
    var acc01 = 0.0;
    var acc10 = 0.0;
    var acc11 = 0.0;

    let tiles = (p.m + 31u) / 32u;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let m0 = t * 32u;
        for (var r = 0u; r < 4u; r = r + 1u) {
            let idx = tid + r * 256u;
            let row = idx / 32u;
            let col = idx % 32u;

            let am = m0 + row;
            let ak = k0 + col;
            a_t[row * 33u + col] = select(0.0, a[am * p.k + ak], am < p.m && ak < p.k);

            let bn = n0 + col;
            b_t[row * 33u + col] = select(0.0, b[am * p.n + bn], am < p.m && bn < p.n);
        }
        workgroupBarrier();

        let kk0 = lid.x * 2u;
        let kk1 = kk0 + 1u;
        let nn0 = lid.y * 2u;
        let nn1 = nn0 + 1u;
        for (var mm = 0u; mm < 32u; mm = mm + 1u) {
            let a0 = a_t[mm * 33u + kk0];
            let a1 = a_t[mm * 33u + kk1];
            let b0 = b_t[mm * 33u + nn0];
            let b1 = b_t[mm * 33u + nn1];
            acc00 = acc00 + a0 * b0;
            acc01 = acc01 + a0 * b1;
            acc10 = acc10 + a1 * b0;
            acc11 = acc11 + a1 * b1;
        }
        workgroupBarrier();
    }

    let accumulate = (p.flags & 2u) != 0u;
    let kk = lid.x * 2u;
    let nn = lid.y * 2u;
    store(k0 + kk, n0 + nn, acc00, accumulate);
    store(k0 + kk, n0 + nn + 1u, acc01, accumulate);
    store(k0 + kk + 1u, n0 + nn, acc10, accumulate);
    store(k0 + kk + 1u, n0 + nn + 1u, acc11, accumulate);
}

fn store(row: u32, col: u32, value: f32, accumulate: bool) {
    if (row >= p.k || col >= p.n) { return; }
    let i = row * p.n + col;
    if (accumulate) {
        c[i] = c[i] + value;
    } else {
        c[i] = value;
    }
}
"#;

pub struct SgemmOp {
    nn_pipeline: ComputePipeline,
    tn_pipeline: ComputePipeline,
    layout: wgpu::BindGroupLayout,
    device: Arc<Device>,
    queue: Arc<Queue>,
    params_pool: crate::compute::params_pool::ParamsPool,
}

impl SgemmOp {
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
            label: Some("SGEMM BGL"),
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
            label: Some("SGEMM NN/NT Shader"),
            source: wgpu::ShaderSource::Wgsl(SGEMM_WGSL.into()),
        });
        let tn_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("SGEMM TN Shader"),
            source: wgpu::ShaderSource::Wgsl(SGEMM_TN_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("SGEMM Pipeline Layout"),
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
        let params_pool = crate::compute::params_pool::ParamsPool::new(device, queue, 16, 4096)?;
        Ok(Self {
            nn_pipeline: make("SGEMM NN Pipeline", &nn_shader),
            tn_pipeline: make("SGEMM TN Pipeline", &tn_shader),
            layout,
            device: Arc::clone(device),
            queue: Arc::clone(queue),
            params_pool,
        })
    }

    /// `C[M,N] = A[M,K] · B[K,N]` (weights are `[in, out]`), overwriting `C`.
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
            "sgemm_nn_fwd",
        )
    }

    /// `C[M,N] = A[M,K] · B[N,K]^T` (weights are `[out, in]`), adding into `C`.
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
            "sgemm_nt_da",
        )
    }

    /// `C[K,N] = A[M,K]^T · B[M,N]`, adding into `C`.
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
            "sgemm_tn_dw",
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
        gx_rows: u32,
        label: &'static str,
    ) -> Result<()> {
        let params: [u32; 4] = [m, k, n, flags];
        let params_buffer = self.params_pool.write(bytemuck::cast_slice(&params));
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SGEMM Bind Group"),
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
        let gx = gx_rows.div_ceil(32);
        let gy = n.div_ceil(32);
        // For the transposed product the reported shape is still M x K x N of
        // the multiply as written: TN computes C[K,N] from A[M,K] and B[M,N].
        let token = crate::compute::profile::begin(label, (m, k, n), true);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sgemm"),
            timestamp_writes: crate::compute::profile::writes(token),
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
        drop(pass);
        Ok(())
    }
}
