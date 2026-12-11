//! Configurable f32 SGEMM kernels for the training products.
//!
//! The 4×4 kernel in `sgemm4` computes a 64×64 tile with a 32-row reduction
//! block. It reads 8 shared values for 16 FMAs and stages the reduction tile
//! with scalar loads. This module generates the same three products (NN/NT/TN)
//! for a *configurable* output tile and register block, so the tile that the
//! adapter actually prefers can be measured instead of assumed:
//!
//! * output tile `16·rows × 16·cols` from 16×16 threads;
//! * `rows × cols` f32 accumulators per thread;
//! * a `kblock`-row reduction tile in `[reduction][output]` shared memory with
//!   a stride that is both bank-conflict free and 16-byte aligned;
//! * optional double buffering (one barrier per reduction tile instead of two).
//!
//! Every variant is generated from one source template, so the only difference
//! between two measured kernels is the configuration. The reduction order is
//! ascending `k` in every variant, which is why the products agree with the
//! existing kernels numerically rather than bitwise.
//!
//! Workgroup storage is `buffers · kblock · (tile_m + tile_n + 8) · 4` bytes;
//! `TunedConfig::workgroup_bytes` reports it so a caller can refuse a tile that
//! exceeds `max_compute_workgroup_storage_size` (48 KiB on a Tesla T4) before
//! the pipeline is created.

use std::sync::Arc;

use wgpu::{
    BindGroupLayoutEntry, BindingType, BufferBindingType, ComputePipeline, Device, Queue,
    ShaderStages,
};

use crate::compute::GpuBuffer;
use crate::error::Result;

/// One generated kernel configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TunedConfig {
    /// Register rows per thread. The output tile is `rows` × 16 rows.
    pub rows: u32,
    /// Register columns per thread. The output tile is `cols` × 16 columns.
    pub cols: u32,
    /// Reduction rows staged per iteration.
    pub kblock: u32,
    /// Prefetch the next reduction tile while computing the current one.
    pub double_buffer: bool,
}

impl TunedConfig {
    pub const fn new(rows: u32, cols: u32, kblock: u32, double_buffer: bool) -> Self {
        Self {
            rows,
            cols,
            kblock,
            double_buffer,
        }
    }

    pub fn tile_m(&self) -> u32 {
        self.rows * 16
    }

    pub fn tile_n(&self) -> u32 {
        self.cols * 16
    }

    /// `[reduction][output]` stride, `+4` so rows stay 16-byte aligned while
    /// moving off the bank the previous row finished on.
    fn a_stride(&self) -> u32 {
        self.tile_m() + 4
    }

    fn b_stride(&self) -> u32 {
        self.tile_n() + 4
    }

    fn buffers(&self) -> u32 {
        if self.double_buffer {
            2
        } else {
            1
        }
    }

    /// Bytes of `var<workgroup>` storage this configuration needs.
    pub fn workgroup_bytes(&self) -> u64 {
        u64::from(self.buffers())
            * u64::from(self.kblock)
            * (u64::from(self.a_stride()) + u64::from(self.b_stride()))
            * 4
    }

    pub fn label(&self) -> String {
        format!(
            "r{}c{}k{}{}",
            self.rows,
            self.cols,
            self.kblock,
            if self.double_buffer { "db" } else { "" }
        )
    }
}

/// Configuration the training path selects for NN/NT products once the
/// adapter's `max_compute_workgroup_storage_size` admits it. Set from the T4
/// sweep; see `docs/gpu-sgemm-t4.md`.
pub const SELECTED_NN: TunedConfig = TunedConfig::new(8, 8, 32, false);

/// Configuration for the TN (weight-gradient) products.
pub const SELECTED_TN: TunedConfig = TunedConfig::new(8, 8, 32, false);

/// Look a configuration up by its `label()` (`r8c8k32`, ...). Used by the
/// training path's environment override so one binary can A/B two tiles
/// without a rebuild.
pub fn config_from_label(label: &str) -> Option<TunedConfig> {
    CANDIDATES.iter().copied().find(|c| c.label() == label)
}

/// Configurations the training path should build, from
/// `FERRISRES_SGEMM_NN` / `FERRISRES_SGEMM_TN` when set and valid, otherwise
/// the measured defaults. An unknown label is ignored with a warning rather
/// than silently substituting a different tile.
pub fn selected_configs() -> (TunedConfig, TunedConfig) {
    let pick = |name: &str, default: TunedConfig| match std::env::var(name) {
        Ok(value) => match config_from_label(&value) {
            Some(config) => config,
            None => {
                eprintln!("ignoring {name}={value}: no such SGEMM configuration");
                default
            }
        },
        Err(_) => default,
    };
    (
        pick("FERRISRES_SGEMM_NN", SELECTED_NN),
        pick("FERRISRES_SGEMM_TN", SELECTED_TN),
    )
}

/// `(rows, cols, kblock, double_buffer)` variants swept on the target device.
pub const CANDIDATES: &[TunedConfig] = &[
    // The 128×128 tile with 8×8 registers: same shape as the existing TN kernel
    // but shared by NN/NT too, with 16-byte-aligned shared rows.
    TunedConfig::new(8, 8, 32, false),
    // Same tile, 16-row reduction block, double buffered. Same 33 KiB of
    // shared memory (two 16-row buffers instead of one 32-row buffer) and one
    // barrier per reduction tile.
    TunedConfig::new(8, 8, 16, true),
    // Half-width tiles: 25 KiB of shared, so two workgroups can be resident
    // per SM on a T4's 64 KiB.
    TunedConfig::new(8, 4, 32, false),
    TunedConfig::new(8, 4, 16, true),
    TunedConfig::new(4, 8, 32, false),
    // 64×64 with vec4 global loads and 16-byte-aligned shared rows: the
    // existing 4×4 shape, generated by this template so the effect of the
    // shared layout and load path can be separated from the tile size.
    TunedConfig::new(4, 4, 32, false),
    TunedConfig::new(4, 4, 16, true),
];

/// Generate WGSL for `cfg`. `tn` selects the weight-gradient product
/// `C[K,N] = A[M,K]^T · B[M,N]`; otherwise NN/NT share one shader selected by
/// the `flags` bit.
pub fn generate_wgsl(cfg: &TunedConfig, tn: bool) -> String {
    let rows = cfg.rows;
    let cols = cfg.cols;
    let kb = cfg.kblock;
    let tile_m = cfg.tile_m();
    let tile_n = cfg.tile_n();
    let sa = cfg.a_stride();
    let sb = cfg.b_stride();
    let buffers = cfg.buffers();
    let a_buf_stride = kb * sa;
    let b_buf_stride = kb * sb;
    let a_size = buffers * a_buf_stride;
    let b_size = buffers * b_buf_stride;

    // vec4 groups: A always walks the reduction dimension, B walks the output
    // dimension when it is not transposed.
    let a_groups = kb / 4;
    let b_row_groups = tile_n / 4;
    let a_per_thread = (tile_m * a_groups) / 256;
    let b_per_thread = kb * b_row_groups / 256;
    let b_t_per_thread = (tile_n * a_groups) / 256;
    let tn_a_per_thread = kb * (tile_m / 4) / 256;
    let tn_b_per_thread = kb * b_row_groups / 256;

    let mut src = String::new();
    src.push_str(&format!(
        r#"
struct P {{ m: u32, k: u32, n: u32, flags: u32 }}

@group(0) @binding(0) var<storage, read>       a: array<f32>;
@group(0) @binding(1) var<storage, read>       b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform>             p: P;

var<workgroup> a_s: array<f32, {a_size}>;  // [buffer][reduction][output]
var<workgroup> b_s: array<f32, {b_size}>;

const AT: u32 = {tile_m}u;
const BT: u32 = {tile_n}u;
const KB: u32 = {kb}u;
const SA: u32 = {sa}u;
const SB: u32 = {sb}u;
const A_STRIDE: u32 = {a_buf_stride}u;
const B_STRIDE: u32 = {b_buf_stride}u;

fn load_tile(t: u32, buf: u32, tid: u32, out0: u32, n0: u32) {{
    // `t · KB` is the reduction block. `out0` is the output-row block, which is
    // the m block for NN/NT and the K block for TN; `n0` is the output-column
    // block in both. Keeping the two offsets separate is what lets one loader
    // serve all three products.
    let r0 = t * KB;
    let abase = buf * A_STRIDE;
    let bbase = buf * B_STRIDE;
"#
    ));

    if tn {
        // A[m][k]: reduction is the row, vec4 along the output K tile.
        src.push_str(&format!(
            r#"    // A[M,K], rows are the reduction index, vec4 along K.
    for (var r = 0u; r < {a_per_thread}u; r = r + 1u) {{
        let e = tid + r * 256u;
        let row = e / {a_groups}u;
        let c4 = e % {a_groups}u;
        let am = r0 + row;
        let ak = out0 + c4 * 4u;
        let o = abase + row * SA + c4 * 4u;
        if (am < p.m && ak < p.k) {{
            let idx = am * p.k + ak;
            let v = vec4<f32>(a[idx], a[idx + 1u], a[idx + 2u], a[idx + 3u]);
            a_s[o] = v.x; a_s[o + 1u] = v.y; a_s[o + 2u] = v.z; a_s[o + 3u] = v.w;
        }} else {{
            a_s[o] = 0.0; a_s[o + 1u] = 0.0; a_s[o + 2u] = 0.0; a_s[o + 3u] = 0.0;
        }}
    }}
    // B[M,N], rows are the reduction index, vec4 along N.
    for (var r = 0u; r < {b_per_thread}u; r = r + 1u) {{
        let e = tid + r * 256u;
        let row = e / {b_row_groups}u;
        let c4 = e % {b_row_groups}u;
        let am = r0 + row;
        let bn = n0 + c4 * 4u;
        let o = bbase + row * SB + c4 * 4u;
        if (am < p.m && bn < p.n) {{
            let idx = am * p.n + bn;
            let v = vec4<f32>(b[idx], b[idx + 1u], b[idx + 2u], b[idx + 3u]);
            b_s[o] = v.x; b_s[o + 1u] = v.y; b_s[o + 2u] = v.z; b_s[o + 3u] = v.w;
        }} else {{
            b_s[o] = 0.0; b_s[o + 1u] = 0.0; b_s[o + 2u] = 0.0; b_s[o + 3u] = 0.0;
        }}
    }}
"#,
            a_per_thread = tn_a_per_thread,
            a_groups = tile_m / 4,
            b_per_thread = tn_b_per_thread,
            b_row_groups = b_row_groups
        ));
    } else {
        // A[m][k] with k the reduction dimension.
        src.push_str(&format!(
            r#"    // A[M,K], rows are output rows, vec4 along the reduction tile.
    for (var r = 0u; r < {a_per_thread}u; r = r + 1u) {{
        let e = tid + r * 256u;
        let row = e / {a_groups}u;
        let c4 = e % {a_groups}u;
        let am = out0 + row;
        let ak = r0 + c4 * 4u;
        let o = abase + (c4 * 4u) * SA + row;
        if (am < p.m && ak < p.k) {{
            let idx = am * p.k + ak;
            let v = vec4<f32>(a[idx], a[idx + 1u], a[idx + 2u], a[idx + 3u]);
            a_s[o] = v.x; a_s[o + SA] = v.y; a_s[o + 2u * SA] = v.z; a_s[o + 3u * SA] = v.w;
        }} else {{
            a_s[o] = 0.0; a_s[o + SA] = 0.0; a_s[o + 2u * SA] = 0.0; a_s[o + 3u * SA] = 0.0;
        }}
    }}
    // B: stored as [reduction][output] for both layouts.
    if ((p.flags & 1u) != 0u) {{
        // B[N,K]: rows are output columns, vec4 along the reduction tile.
        for (var r = 0u; r < {b_t_per_thread}u; r = r + 1u) {{
            let e = tid + r * 256u;
            let row = e / {a_groups}u;
            let c4 = e % {a_groups}u;
            let bn = n0 + row;
            let bk = r0 + c4 * 4u;
            let o = bbase + (c4 * 4u) * SB + row;
            if (bn < p.n && bk < p.k) {{
                let idx = bn * p.k + bk;
                let v = vec4<f32>(b[idx], b[idx + 1u], b[idx + 2u], b[idx + 3u]);
                b_s[o] = v.x; b_s[o + SB] = v.y; b_s[o + 2u * SB] = v.z; b_s[o + 3u * SB] = v.w;
            }} else {{
                b_s[o] = 0.0; b_s[o + SB] = 0.0; b_s[o + 2u * SB] = 0.0; b_s[o + 3u * SB] = 0.0;
            }}
        }}
    }} else {{
        // B[K,N]: rows are the reduction index, vec4 along N.
        for (var r = 0u; r < {b_per_thread}u; r = r + 1u) {{
            let e = tid + r * 256u;
            let row = e / {b_row_groups}u;
            let c4 = e % {b_row_groups}u;
            let bk = r0 + row;
            let bn = n0 + c4 * 4u;
            let o = bbase + row * SB + c4 * 4u;
            if (bk < p.k && bn < p.n) {{
                let idx = bk * p.n + bn;
                let v = vec4<f32>(b[idx], b[idx + 1u], b[idx + 2u], b[idx + 3u]);
                b_s[o] = v.x; b_s[o + 1u] = v.y; b_s[o + 2u] = v.z; b_s[o + 3u] = v.w;
            }} else {{
                b_s[o] = 0.0; b_s[o + 1u] = 0.0; b_s[o + 2u] = 0.0; b_s[o + 3u] = 0.0;
            }}
        }}
    }}
"#,
            a_per_thread = a_per_thread,
            a_groups = a_groups,
            b_t_per_thread = b_t_per_thread,
            b_per_thread = b_per_thread,
            b_row_groups = b_row_groups
        ));
    }

    src.push_str("}\n\n");

    // Accumulator declarations.
    let mut accs = String::new();
    for i in 0..rows {
        for j in 0..cols {
            accs.push_str(&format!("    var<private> acc{i}{j} = 0.0;\n"));
        }
    }

    // Compute body, generated twice (single and double buffered) or once.
    let mut compute = String::new();
    compute.push_str(&format!(
        r#"fn compute_tile(buf: u32, lid: vec3<u32>) {{
    let abase = buf * A_STRIDE;
    let bbase = buf * B_STRIDE;
    for (var kk = 0u; kk < KB; kk = kk + 1u) {{
"#
    ));
    for i in 0..rows {
        let row = if i == 0 {
            "lid.x".to_string()
        } else {
            format!("lid.x + {}u", i * 16)
        };
        compute.push_str(&format!(
            "        let a{i} = a_s[abase + kk * SA + {row}];\n"
        ));
    }
    for j in 0..cols {
        let col = if j == 0 {
            "lid.y".to_string()
        } else {
            format!("lid.y + {}u", j * 16)
        };
        compute.push_str(&format!(
            "        let b{j} = b_s[bbase + kk * SB + {col}];\n"
        ));
    }
    for i in 0..rows {
        for j in 0..cols {
            compute.push_str(&format!("        acc{i}{j} = acc{i}{j} + a{i} * b{j};\n"));
        }
    }
    compute.push_str("    }\n}\n\n");

    src.push_str(&accs);
    src.push('\n');
    src.push_str(&compute);

    let store_bound_row = if tn { "p.k" } else { "p.m" };
    src.push_str(&format!(
        r#"fn store(row: u32, col: u32, value: f32, accumulate: bool) {{
    if (row >= {store_bound_row} || col >= p.n) {{ return; }}
    let i = row * p.n + col;
    if (accumulate) {{ c[i] = c[i] + value; }} else {{ c[i] = value; }}
}}

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
"#
    ));

    if tn {
        // TN output rows are the reduction K dimension, staged from m blocks.
        src.push_str("    let k0 = wg.x * AT;\n    let n0 = wg.y * BT;\n");
    } else {
        src.push_str("    let m0 = wg.x * AT;\n    let n0 = wg.y * BT;\n");
    }
    src.push_str("    let tid = lid.x + lid.y * 16u;\n");
    if tn {
        src.push_str("    let tiles = (p.m + KB - 1u) / KB;\n");
    } else {
        src.push_str("    let tiles = (p.k + KB - 1u) / KB;\n");
    }

    if cfg.double_buffer {
        src.push_str(&format!(
            r#"    let mbase = {mb};
    load_tile(0u, 0u, tid, mbase, n0);
    workgroupBarrier();
    var buf = 0u;
    for (var t = 0u; t < tiles; t = t + 1u) {{
        if (t + 1u < tiles) {{
            load_tile(t + 1u, 1u - buf, tid, mbase, n0);
        }}
        compute_tile(buf, lid);
        workgroupBarrier();
        buf = 1u - buf;
    }}
"#,
            mb = if tn { "k0" } else { "m0" }
        ));
    } else {
        src.push_str(&format!(
            r#"    let mbase = {mb};
    for (var t = 0u; t < tiles; t = t + 1u) {{
        load_tile(t, 0u, tid, mbase, n0);
        workgroupBarrier();
        compute_tile(0u, lid);
        workgroupBarrier();
    }}
"#,
            mb = if tn { "k0" } else { "m0" }
        ));
    }

    src.push_str("    let accumulate = (p.flags & 2u) != 0u;\n");
    let out_row_base = if tn { "k0" } else { "m0" };
    for i in 0..rows {
        let row = if i == 0 {
            format!("{out_row_base} + lid.x")
        } else {
            format!("{out_row_base} + lid.x + {}u", i * 16)
        };
        for j in 0..cols {
            let col = if j == 0 {
                "n0 + lid.y".to_string()
            } else {
                format!("n0 + lid.y + {}u", j * 16)
            };
            src.push_str(&format!(
                "    store({row}, {col}, acc{i}{j}, accumulate);\n"
            ));
        }
    }
    src.push_str("}\n");

    src
}

/// A generated kernel set (NN/NT and TN) for one configuration.
pub struct SgemmTunedOp {
    nn_pipeline: ComputePipeline,
    tn_pipeline: ComputePipeline,
    layout: wgpu::BindGroupLayout,
    device: Arc<Device>,
    queue: Arc<Queue>,
    params_pool: crate::compute::params_pool::ParamsPool,
    config: TunedConfig,
}

impl SgemmTunedOp {
    pub fn new(device: &Arc<Device>, queue: &Arc<Queue>, config: TunedConfig) -> Result<Self> {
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
            label: Some("SGEMM tuned BGL"),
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
        let tag = config.label();
        let nn_source = generate_wgsl(&config, false);
        let tn_source = generate_wgsl(&config, true);
        let nn_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("SGEMM tuned {tag} NN/NT Shader")),
            source: wgpu::ShaderSource::Wgsl(nn_source.into()),
        });
        let tn_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("SGEMM tuned {tag} TN Shader")),
            source: wgpu::ShaderSource::Wgsl(tn_source.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("SGEMM tuned Pipeline Layout"),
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
            nn_pipeline: make(&format!("SGEMM tuned {tag} NN Pipeline"), &nn_shader),
            tn_pipeline: make(&format!("SGEMM tuned {tag} TN Pipeline"), &tn_shader),
            layout,
            device: Arc::clone(device),
            queue: Arc::clone(queue),
            params_pool: crate::compute::params_pool::ParamsPool::new(device, queue, 16, 4096)?,
            config,
        })
    }

    pub fn config(&self) -> TunedConfig {
        self.config
    }

    /// `C[M,N] = A[M,K] · B[K,N]`, overwriting `C`.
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
            "sgemm_tuned_nn",
        )
    }

    /// `C[M,N] = A[M,K] · B[N,K]^T`, adding into `C`.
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
            "sgemm_tuned_nt",
        )
    }

    /// `C[M,N] = A[M,K] · B[N,K]^T`, overwriting `C`.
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
            "sgemm_tuned_nt",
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
            n,
            "sgemm_tuned_tn",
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
        out_rows: u32,
        out_cols: u32,
        label: &'static str,
    ) -> Result<()> {
        let params: [u32; 4] = [m, k, n, flags];
        let params_buffer = self.params_pool.write(bytemuck::cast_slice(&params));
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SGEMM tuned Bind Group"),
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
        let gx = out_rows.div_ceil(self.config.tile_m());
        let gy = out_cols.div_ceil(self.config.tile_n());
        let token = crate::compute::profile::begin(label, (m, k, n), true);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sgemm_tuned"),
            timestamp_writes: crate::compute::profile::writes(token),
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
        drop(pass);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_shader_declares_both_shared_tiles() {
        for cfg in CANDIDATES {
            let src = generate_wgsl(cfg, false);
            let a = cfg.buffers() * cfg.kblock * cfg.a_stride();
            let b = cfg.buffers() * cfg.kblock * cfg.b_stride();
            assert!(src.contains(&format!("array<f32, {a}>")));
            assert!(src.contains(&format!("array<f32, {b}>")));
            assert_eq!(cfg.workgroup_bytes(), u64::from(a + b) * 4);
        }
    }

    /// Every generated shader must pass the same front end wgpu uses. A
    /// syntax error here is a pipeline-creation panic at run time, so it is a
    /// unit test rather than something the first GPU run discovers.
    #[test]
    fn generated_wgsl_parses() {
        for cfg in CANDIDATES {
            for tn in [false, true] {
                let src = generate_wgsl(cfg, tn);
                if let Err(error) = naga::front::wgsl::parse_str(&src) {
                    panic!("{} tn={tn}: {}", cfg.label(), error.emit_to_string(&src));
                }
            }
        }
    }

    #[test]
    fn candidate_workgroup_storage_fits_a_t4() {
        // 48 KiB is the T4's max_compute_workgroup_storage_size.
        let limit = 48 * 1024u64;
        for cfg in CANDIDATES {
            assert!(
                cfg.workgroup_bytes() <= limit,
                "{} needs {} bytes",
                cfg.label(),
                cfg.workgroup_bytes()
            );
        }
    }

    #[test]
    fn double_buffering_doubles_storage_and_keeps_one_barrier_per_tile() {
        let single = TunedConfig::new(8, 8, 32, false);
        let double = TunedConfig::new(8, 8, 16, true);
        assert_eq!(single.workgroup_bytes(), double.workgroup_bytes());
        assert!(generate_wgsl(&double, false).contains("1u - buf"));
    }
}
