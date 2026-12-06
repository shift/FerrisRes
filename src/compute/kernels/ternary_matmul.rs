//! WGSL GPU kernel for ternary matrix multiplication.
//!
//! Ternary weights are {-1, 0, +1} packed as 2-bit values (4 per byte / 16 per u32).
//! The matmul eliminates all hardware multipliers — only conditional add/subtract.
//!
//! Layout:
//!   ternary: [rows * cols_packed] where cols_packed = ceil(cols / 16) u32s
//!            Each u32 holds 16 × 2-bit ternary values (LSB first)
//!   scale:   per-row absmean scale factor
//!   input:   [seq_len * cols] f32
//!   output:  [seq_len * rows] f32

use crate::compute::GpuBuffer;
use crate::error::Result;
use std::sync::Arc;
use wgpu::{
    BindGroupLayoutEntry, BindingType, BufferBindingType, CommandEncoder, Device, Queue,
    ShaderStages,
};

const TERNARY_MATMUL_WGSL: &str = r#"
    struct Params {
        seq_len: u32,
        in_cols: u32,
        out_rows: u32,
        cols_packed: u32,  // ceil(in_cols / 16)
    }

    @group(0) @binding(0) var<storage, read> ternary: array<u32>;
    @group(0) @binding(1) var<storage, read> scales: array<f32>;
    @group(0) @binding(2) var<storage, read> input: array<f32>;
    @group(0) @binding(3) var<storage, read_write> output: array<f32>;
    @group(0) @binding(4) var<uniform> params: Params;

    @compute @workgroup_size(64)
    fn ternary_matmul_main(
        @builtin(global_invocation_id) gid: vec3<u32>,
    ) {
        let seq_idx = gid.x / params.out_rows;
        let row_idx = gid.x % params.out_rows;

        if (seq_idx >= params.seq_len) || (row_idx >= params.out_rows) {
            return;
        }

        let in_cols = params.in_cols;
        let cols_packed = params.cols_packed;
        let row_base = row_idx * cols_packed;
        let input_base = seq_idx * in_cols;

        var sum: f32 = 0.0;

        for (var p = 0u; p < cols_packed; p = p + 1u) {
            let packed = ternary[row_base + p];
            let col_base = p * 16u;

            // Unpack 16 × 2-bit values and accumulate
            for (var b = 0u; b < 16u; b = b + 1u) {
                let col = col_base + b;
                if (col >= in_cols) {
                    break;
                }

                let code = (packed >> (b * 2u)) & 3u;
                let x = input[input_base + col];

                // code: 0 = -1, 1 = 0, 2 = +1
                if (code == 0u) {
                    sum = sum - x;      // -1
                } else if (code == 2u) {
                    sum = sum + x;      // +1
                }
                // code == 1: 0, skip
            }
        }

        output[seq_idx * params.out_rows + row_idx] = sum * scales[row_idx];
    }
"#;

pub struct TernaryMatMulOp {
    pipeline: wgpu::ComputePipeline,
    /// Group-scale, row-major packed product. Same 4x4 tiling as `Sgemm4Op`;
    /// the B tile is unpacked from 2-bit words and multiplied by the flat
    /// group scale. `flags & 1` selects the transposed B tile (dA).
    packed_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    device: Arc<Device>,
}

/// Group-scaled packed ternary product, tiled like `Sgemm4Op`.
///
/// Weight layout is the training tensor layout `[rows, cols]` (row-major), with
/// 16 two-bit codes per `u32` along `cols`. The scale of element `(r, c)` is
/// `scales[(r * cols + c) / group_size]`, which is exactly the flat grouping of
/// `TernaryTensor::quantise`; for a tensor whose `cols` is a multiple of the
/// group size it is the per-row-group array `scales[r * groups_per_row + g]`.
///
/// * `flags & 1 == 0` (NN):   `C[m, n] = A[m, k] * W[k, n]`
/// * `flags & 1 == 1` (NT):   `C[m, n] = A[m, k] * W[n, k]^T`  (dA)
///
/// Both use the same B-tile loader and differ only in which tile coordinate is
/// the stored row. The scale and the 2-bit multiply are folded into the shared
/// weight tile, so the inner loop is the same FMA sequence as the f32 kernel
/// and the result is bit-identical to it when the same tiling is used.
const TERNARY_PACKED_WGSL: &str = r#"
struct P {
    m: u32,
    k: u32,
    n: u32,
    flags: u32,
    rows: u32,        // stored weight rows
    cols: u32,        // stored weight cols
    cols_packed: u32, // ceil(cols / 16)
    group_size: u32,
}

@group(0) @binding(0) var<storage, read>       packed_w: array<u32>;
@group(0) @binding(1) var<storage, read>       scales: array<f32>;
@group(0) @binding(2) var<storage, read>       input: array<f32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;
@group(0) @binding(4) var<uniform>             p: P;

// 128x128 output tile: 16x16 threads, each owning eight rows and eight
// columns. The reduction tile is 32 rows, staged with a +1 pad.
var<workgroup> a_t: array<f32, 32 * 129>;
var<workgroup> b_t: array<f32, 32 * 129>;

// W[r, c] = code * flat-group-scale, the dequantised weight the dense path
// would have written to its f32 forward buffer.
fn code_value(word: u32, lane: u32, scale: f32) -> f32 {
    let code = (word >> (lane * 2u)) & 3u;
    if (code == 0u) { return -scale; }
    if (code == 2u) { return scale; }
    return 0.0;
}

fn weight_value(r: u32, col: u32) -> f32 {
    let word = packed_w[r * p.cols_packed + (col / 16u)];
    let flat = r * p.cols + col;
    let scale = scales[flat / p.group_size];
    return code_value(word, col % 16u, scale);
}

// Four adjacent columns share one packed word and always one group: `col0` is
// a multiple of 4 and a group is a multiple of 16, so no group boundary can
// fall inside the vec4. One word load and one integer division per four
// elements keeps the unpack cost below the FMA cost.
fn weight_vec4(r: u32, col0: u32) -> vec4<f32> {
    let word = packed_w[r * p.cols_packed + (col0 / 16u)];
    let lane = col0 % 16u;
    let flat = r * p.cols + col0;
    let scale = scales[flat / p.group_size];
    return vec4<f32>(
        code_value(word, lane + 0u, scale),
        code_value(word, lane + 1u, scale),
        code_value(word, lane + 2u, scale),
        code_value(word, lane + 3u, scale),
    );
}

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let m0 = wg.x * 128u;
    let n0 = wg.y * 128u;
    let tid = lid.x + lid.y * 16u;
    let transposed = (p.flags & 1u) != 0u;

    var acc00 = 0.0;
    var acc01 = 0.0;
    var acc02 = 0.0;
    var acc03 = 0.0;
    var acc04 = 0.0;
    var acc05 = 0.0;
    var acc06 = 0.0;
    var acc07 = 0.0;
    var acc10 = 0.0;
    var acc11 = 0.0;
    var acc12 = 0.0;
    var acc13 = 0.0;
    var acc14 = 0.0;
    var acc15 = 0.0;
    var acc16 = 0.0;
    var acc17 = 0.0;
    var acc20 = 0.0;
    var acc21 = 0.0;
    var acc22 = 0.0;
    var acc23 = 0.0;
    var acc24 = 0.0;
    var acc25 = 0.0;
    var acc26 = 0.0;
    var acc27 = 0.0;
    var acc30 = 0.0;
    var acc31 = 0.0;
    var acc32 = 0.0;
    var acc33 = 0.0;
    var acc34 = 0.0;
    var acc35 = 0.0;
    var acc36 = 0.0;
    var acc37 = 0.0;
    var acc40 = 0.0;
    var acc41 = 0.0;
    var acc42 = 0.0;
    var acc43 = 0.0;
    var acc44 = 0.0;
    var acc45 = 0.0;
    var acc46 = 0.0;
    var acc47 = 0.0;
    var acc50 = 0.0;
    var acc51 = 0.0;
    var acc52 = 0.0;
    var acc53 = 0.0;
    var acc54 = 0.0;
    var acc55 = 0.0;
    var acc56 = 0.0;
    var acc57 = 0.0;
    var acc60 = 0.0;
    var acc61 = 0.0;
    var acc62 = 0.0;
    var acc63 = 0.0;
    var acc64 = 0.0;
    var acc65 = 0.0;
    var acc66 = 0.0;
    var acc67 = 0.0;
    var acc70 = 0.0;
    var acc71 = 0.0;
    var acc72 = 0.0;
    var acc73 = 0.0;
    var acc74 = 0.0;
    var acc75 = 0.0;
    var acc76 = 0.0;
    var acc77 = 0.0;

    let tiles = (p.k + 31u) / 32u;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let k0 = t * 32u;
        for (var r = 0u; r < 4u; r = r + 1u) {
            let e = tid + r * 256u;
            let row = e / 8u;       // 0..127 output rows
            let c4 = e % 8u;        // vec4 index in the 32-wide reduction tile

            let am = m0 + row;
            let ak = k0 + c4 * 4u;
            if (am < p.m && ak + 3u < p.k) {
                let v = vec4<f32>(input[am * p.k + ak], input[am * p.k + ak + 1u],
                                  input[am * p.k + ak + 2u], input[am * p.k + ak + 3u]);
                a_t[(c4 * 4u + 0u) * 129u + row] = v.x;
                a_t[(c4 * 4u + 1u) * 129u + row] = v.y;
                a_t[(c4 * 4u + 2u) * 129u + row] = v.z;
                a_t[(c4 * 4u + 3u) * 129u + row] = v.w;
            } else {
                for (var j = 0u; j < 4u; j = j + 1u) {
                    let ok = am < p.m && ak + j < p.k;
                    a_t[(c4 * 4u + j) * 129u + row] =
                        select(0.0, input[am * p.k + ak + j], ok);
                }
            }

            if (transposed) {
                // W is [output, reduction] in the stored tensor; the B tile is
                // [output][reduction].
                let bn = n0 + row;
                let bk = k0 + c4 * 4u;
                if (bn < p.n && bk + 3u < p.k) {
                    let v = weight_vec4(bn, bk);
                    b_t[(c4 * 4u + 0u) * 129u + row] = v.x;
                    b_t[(c4 * 4u + 1u) * 129u + row] = v.y;
                    b_t[(c4 * 4u + 2u) * 129u + row] = v.z;
                    b_t[(c4 * 4u + 3u) * 129u + row] = v.w;
                } else {
                    for (var j = 0u; j < 4u; j = j + 1u) {
                        let ok = bn < p.n && bk + j < p.k;
                        b_t[(c4 * 4u + j) * 129u + row] =
                            select(0.0, weight_value(bn, bk + j), ok);
                    }
                }
            } else {
                // W is [reduction, output] in the stored tensor; the B tile is
                // [reduction][output].
                let brow = e / 32u;
                let bc4 = e % 32u;
                let bk = k0 + brow;
                let bn = n0 + bc4 * 4u;
                if (bk < p.k && bn + 3u < p.n) {
                    let v = weight_vec4(bk, bn);
                    b_t[brow * 129u + bc4 * 4u + 0u] = v.x;
                    b_t[brow * 129u + bc4 * 4u + 1u] = v.y;
                    b_t[brow * 129u + bc4 * 4u + 2u] = v.z;
                    b_t[brow * 129u + bc4 * 4u + 3u] = v.w;
                } else {
                    for (var j = 0u; j < 4u; j = j + 1u) {
                        let ok = bk < p.k && bn + j < p.n;
                        b_t[brow * 129u + bc4 * 4u + j] =
                            select(0.0, weight_value(bk, bn + j), ok);
                    }
                }
            }
        }
        workgroupBarrier();

        for (var kk = 0u; kk < 32u; kk = kk + 1u) {
            let a0 = a_t[kk * 129u + lid.x];
            let a1 = a_t[kk * 129u + lid.x + 16u];
            let a2 = a_t[kk * 129u + lid.x + 32u];
            let a3 = a_t[kk * 129u + lid.x + 48u];
            let a4 = a_t[kk * 129u + lid.x + 64u];
            let a5 = a_t[kk * 129u + lid.x + 80u];
            let a6 = a_t[kk * 129u + lid.x + 96u];
            let a7 = a_t[kk * 129u + lid.x + 112u];
            let b0 = b_t[kk * 129u + lid.y];
            let b1 = b_t[kk * 129u + lid.y + 16u];
            let b2 = b_t[kk * 129u + lid.y + 32u];
            let b3 = b_t[kk * 129u + lid.y + 48u];
            let b4 = b_t[kk * 129u + lid.y + 64u];
            let b5 = b_t[kk * 129u + lid.y + 80u];
            let b6 = b_t[kk * 129u + lid.y + 96u];
            let b7 = b_t[kk * 129u + lid.y + 112u];
            acc00 = acc00 + a0 * b0;
            acc01 = acc01 + a0 * b1;
            acc02 = acc02 + a0 * b2;
            acc03 = acc03 + a0 * b3;
            acc04 = acc04 + a0 * b4;
            acc05 = acc05 + a0 * b5;
            acc06 = acc06 + a0 * b6;
            acc07 = acc07 + a0 * b7;
            acc10 = acc10 + a1 * b0;
            acc11 = acc11 + a1 * b1;
            acc12 = acc12 + a1 * b2;
            acc13 = acc13 + a1 * b3;
            acc14 = acc14 + a1 * b4;
            acc15 = acc15 + a1 * b5;
            acc16 = acc16 + a1 * b6;
            acc17 = acc17 + a1 * b7;
            acc20 = acc20 + a2 * b0;
            acc21 = acc21 + a2 * b1;
            acc22 = acc22 + a2 * b2;
            acc23 = acc23 + a2 * b3;
            acc24 = acc24 + a2 * b4;
            acc25 = acc25 + a2 * b5;
            acc26 = acc26 + a2 * b6;
            acc27 = acc27 + a2 * b7;
            acc30 = acc30 + a3 * b0;
            acc31 = acc31 + a3 * b1;
            acc32 = acc32 + a3 * b2;
            acc33 = acc33 + a3 * b3;
            acc34 = acc34 + a3 * b4;
            acc35 = acc35 + a3 * b5;
            acc36 = acc36 + a3 * b6;
            acc37 = acc37 + a3 * b7;
            acc40 = acc40 + a4 * b0;
            acc41 = acc41 + a4 * b1;
            acc42 = acc42 + a4 * b2;
            acc43 = acc43 + a4 * b3;
            acc44 = acc44 + a4 * b4;
            acc45 = acc45 + a4 * b5;
            acc46 = acc46 + a4 * b6;
            acc47 = acc47 + a4 * b7;
            acc50 = acc50 + a5 * b0;
            acc51 = acc51 + a5 * b1;
            acc52 = acc52 + a5 * b2;
            acc53 = acc53 + a5 * b3;
            acc54 = acc54 + a5 * b4;
            acc55 = acc55 + a5 * b5;
            acc56 = acc56 + a5 * b6;
            acc57 = acc57 + a5 * b7;
            acc60 = acc60 + a6 * b0;
            acc61 = acc61 + a6 * b1;
            acc62 = acc62 + a6 * b2;
            acc63 = acc63 + a6 * b3;
            acc64 = acc64 + a6 * b4;
            acc65 = acc65 + a6 * b5;
            acc66 = acc66 + a6 * b6;
            acc67 = acc67 + a6 * b7;
            acc70 = acc70 + a7 * b0;
            acc71 = acc71 + a7 * b1;
            acc72 = acc72 + a7 * b2;
            acc73 = acc73 + a7 * b3;
            acc74 = acc74 + a7 * b4;
            acc75 = acc75 + a7 * b5;
            acc76 = acc76 + a7 * b6;
            acc77 = acc77 + a7 * b7;
        }
        workgroupBarrier();
    }

    let accumulate = (p.flags & 2u) != 0u;
    store(m0 + lid.x, n0 + lid.y, acc00, accumulate);
    store(m0 + lid.x, n0 + lid.y + 16u, acc01, accumulate);
    store(m0 + lid.x, n0 + lid.y + 32u, acc02, accumulate);
    store(m0 + lid.x, n0 + lid.y + 48u, acc03, accumulate);
    store(m0 + lid.x, n0 + lid.y + 64u, acc04, accumulate);
    store(m0 + lid.x, n0 + lid.y + 80u, acc05, accumulate);
    store(m0 + lid.x, n0 + lid.y + 96u, acc06, accumulate);
    store(m0 + lid.x, n0 + lid.y + 112u, acc07, accumulate);
    store(m0 + lid.x + 16u, n0 + lid.y, acc10, accumulate);
    store(m0 + lid.x + 16u, n0 + lid.y + 16u, acc11, accumulate);
    store(m0 + lid.x + 16u, n0 + lid.y + 32u, acc12, accumulate);
    store(m0 + lid.x + 16u, n0 + lid.y + 48u, acc13, accumulate);
    store(m0 + lid.x + 16u, n0 + lid.y + 64u, acc14, accumulate);
    store(m0 + lid.x + 16u, n0 + lid.y + 80u, acc15, accumulate);
    store(m0 + lid.x + 16u, n0 + lid.y + 96u, acc16, accumulate);
    store(m0 + lid.x + 16u, n0 + lid.y + 112u, acc17, accumulate);
    store(m0 + lid.x + 32u, n0 + lid.y, acc20, accumulate);
    store(m0 + lid.x + 32u, n0 + lid.y + 16u, acc21, accumulate);
    store(m0 + lid.x + 32u, n0 + lid.y + 32u, acc22, accumulate);
    store(m0 + lid.x + 32u, n0 + lid.y + 48u, acc23, accumulate);
    store(m0 + lid.x + 32u, n0 + lid.y + 64u, acc24, accumulate);
    store(m0 + lid.x + 32u, n0 + lid.y + 80u, acc25, accumulate);
    store(m0 + lid.x + 32u, n0 + lid.y + 96u, acc26, accumulate);
    store(m0 + lid.x + 32u, n0 + lid.y + 112u, acc27, accumulate);
    store(m0 + lid.x + 48u, n0 + lid.y, acc30, accumulate);
    store(m0 + lid.x + 48u, n0 + lid.y + 16u, acc31, accumulate);
    store(m0 + lid.x + 48u, n0 + lid.y + 32u, acc32, accumulate);
    store(m0 + lid.x + 48u, n0 + lid.y + 48u, acc33, accumulate);
    store(m0 + lid.x + 48u, n0 + lid.y + 64u, acc34, accumulate);
    store(m0 + lid.x + 48u, n0 + lid.y + 80u, acc35, accumulate);
    store(m0 + lid.x + 48u, n0 + lid.y + 96u, acc36, accumulate);
    store(m0 + lid.x + 48u, n0 + lid.y + 112u, acc37, accumulate);
    store(m0 + lid.x + 64u, n0 + lid.y, acc40, accumulate);
    store(m0 + lid.x + 64u, n0 + lid.y + 16u, acc41, accumulate);
    store(m0 + lid.x + 64u, n0 + lid.y + 32u, acc42, accumulate);
    store(m0 + lid.x + 64u, n0 + lid.y + 48u, acc43, accumulate);
    store(m0 + lid.x + 64u, n0 + lid.y + 64u, acc44, accumulate);
    store(m0 + lid.x + 64u, n0 + lid.y + 80u, acc45, accumulate);
    store(m0 + lid.x + 64u, n0 + lid.y + 96u, acc46, accumulate);
    store(m0 + lid.x + 64u, n0 + lid.y + 112u, acc47, accumulate);
    store(m0 + lid.x + 80u, n0 + lid.y, acc50, accumulate);
    store(m0 + lid.x + 80u, n0 + lid.y + 16u, acc51, accumulate);
    store(m0 + lid.x + 80u, n0 + lid.y + 32u, acc52, accumulate);
    store(m0 + lid.x + 80u, n0 + lid.y + 48u, acc53, accumulate);
    store(m0 + lid.x + 80u, n0 + lid.y + 64u, acc54, accumulate);
    store(m0 + lid.x + 80u, n0 + lid.y + 80u, acc55, accumulate);
    store(m0 + lid.x + 80u, n0 + lid.y + 96u, acc56, accumulate);
    store(m0 + lid.x + 80u, n0 + lid.y + 112u, acc57, accumulate);
    store(m0 + lid.x + 96u, n0 + lid.y, acc60, accumulate);
    store(m0 + lid.x + 96u, n0 + lid.y + 16u, acc61, accumulate);
    store(m0 + lid.x + 96u, n0 + lid.y + 32u, acc62, accumulate);
    store(m0 + lid.x + 96u, n0 + lid.y + 48u, acc63, accumulate);
    store(m0 + lid.x + 96u, n0 + lid.y + 64u, acc64, accumulate);
    store(m0 + lid.x + 96u, n0 + lid.y + 80u, acc65, accumulate);
    store(m0 + lid.x + 96u, n0 + lid.y + 96u, acc66, accumulate);
    store(m0 + lid.x + 96u, n0 + lid.y + 112u, acc67, accumulate);
    store(m0 + lid.x + 112u, n0 + lid.y, acc70, accumulate);
    store(m0 + lid.x + 112u, n0 + lid.y + 16u, acc71, accumulate);
    store(m0 + lid.x + 112u, n0 + lid.y + 32u, acc72, accumulate);
    store(m0 + lid.x + 112u, n0 + lid.y + 48u, acc73, accumulate);
    store(m0 + lid.x + 112u, n0 + lid.y + 64u, acc74, accumulate);
    store(m0 + lid.x + 112u, n0 + lid.y + 80u, acc75, accumulate);
    store(m0 + lid.x + 112u, n0 + lid.y + 96u, acc76, accumulate);
    store(m0 + lid.x + 112u, n0 + lid.y + 112u, acc77, accumulate);
}

fn store(row: u32, col: u32, value: f32, accumulate: bool) {
    if (row >= p.m || col >= p.n) { return; }
    let i = row * p.n + col;
    if (accumulate) { c[i] = c[i] + value; } else { c[i] = value; }
}
"#;

impl TernaryMatMulOp {
    pub fn new(device: &Arc<Device>, _queue: &Arc<Queue>) -> Result<Self> {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Ternary MatMul Shader"),
            source: wgpu::ShaderSource::Wgsl(TERNARY_MATMUL_WGSL.into()),
        });

        let read_storage = |binding: u32| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let rw_storage = |binding: u32| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let uniform_entry = |binding: u32| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Ternary MatMul BGL"),
            entries: &[
                read_storage(0),  // ternary (packed u32)
                read_storage(1),  // scales (f32 per row)
                read_storage(2),  // input (f32)
                rw_storage(3),    // output (f32)
                uniform_entry(4), // params
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Ternary MatMul Pipeline Layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Ternary MatMul Pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("ternary_matmul_main"),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        let packed_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Packed Ternary MatMul Shader"),
            source: wgpu::ShaderSource::Wgsl(TERNARY_PACKED_WGSL.into()),
        });
        let packed_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Packed Ternary MatMul Pipeline Layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let packed_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Packed Ternary MatMul Pipeline"),
            layout: Some(&packed_layout),
            module: &packed_shader,
            entry_point: Some("main"),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        crate::compute::profile::init(device);
        Ok(Self {
            pipeline,
            packed_pipeline,
            bind_group_layout: bgl,
            device: Arc::clone(device),
        })
    }

    /// Dispatch ternary matmul: output = ternary_weights × input × scale
    ///
    /// # Arguments
    /// * `ternary` — Packed 2-bit ternary weights [rows × cols_packed] u32
    /// * `scales` — Per-row absmean scale factors [rows] f32
    /// * `input` — Input activations [seq_len × cols] f32
    /// * `output` — Output buffer [seq_len × rows] f32
    /// * `seq_len` — Sequence length
    /// * `in_cols` — Input column dimension (unpacked)
    /// * `out_rows` — Output row dimension
    pub fn dispatch(
        &self,
        encoder: &mut CommandEncoder,
        ternary: &GpuBuffer,
        scales: &GpuBuffer,
        input: &GpuBuffer,
        output: &GpuBuffer,
        seq_len: u32,
        in_cols: u32,
        out_rows: u32,
    ) -> Result<()> {
        let cols_packed = (in_cols + 15) / 16;
        let params_data: [u32; 4] = [seq_len, in_cols, out_rows, cols_packed];

        let params_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Ternary MatMul Params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        params_buffer
            .slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(bytemuck::cast_slice(&params_data));
        params_buffer.unmap();

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Ternary MatMul Bind Group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ternary.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scales.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: input.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: output.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });

        let total_threads = seq_len * out_rows;
        let wg_count = (total_threads + 63) / 64;

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Ternary MatMul Compute Pass"),
            timestamp_writes: None,
        });

        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(wg_count, 1, 1);

        drop(pass);

        tracing::debug!(
            "TernaryMatMul dispatched: seq={} cols={} rows={} packed={}",
            seq_len,
            in_cols,
            out_rows,
            cols_packed
        );

        Ok(())
    }

    /// Forward grouped product: `output[m, n] = input[m, k] * W[k, n]`, with
    /// `W` stored row-major `[rows, cols]` and `rows == k`, `cols == n`.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_grouped_nn(
        &self,
        encoder: &mut CommandEncoder,
        packed: &GpuBuffer,
        scales: &GpuBuffer,
        input: &GpuBuffer,
        output: &GpuBuffer,
        m: u32,
        k: u32,
        n: u32,
        rows: u32,
        cols: u32,
        group_size: u32,
    ) -> Result<()> {
        self.dispatch_grouped(
            encoder,
            packed,
            scales,
            input,
            output,
            m,
            k,
            n,
            rows,
            cols,
            group_size,
            0,
            "ternary_packed_nn",
        )
    }

    /// Gradient-of-input grouped product: `dA[m, n] = dC[m, k] * W[n, k]^T`,
    /// with `W` stored row-major `[rows, cols]` and `n == rows`, `k == cols`.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_grouped_nt(
        &self,
        encoder: &mut CommandEncoder,
        packed: &GpuBuffer,
        scales: &GpuBuffer,
        input: &GpuBuffer,
        output: &GpuBuffer,
        m: u32,
        k: u32,
        n: u32,
        rows: u32,
        cols: u32,
        group_size: u32,
    ) -> Result<()> {
        self.dispatch_grouped(
            encoder,
            packed,
            scales,
            input,
            output,
            m,
            k,
            n,
            rows,
            cols,
            group_size,
            1 | 2,
            "ternary_packed_nt_da",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_grouped(
        &self,
        encoder: &mut CommandEncoder,
        packed: &GpuBuffer,
        scales: &GpuBuffer,
        input: &GpuBuffer,
        output: &GpuBuffer,
        m: u32,
        k: u32,
        n: u32,
        rows: u32,
        cols: u32,
        group_size: u32,
        flags: u32,
        label: &'static str,
    ) -> Result<()> {
        assert!(group_size > 0, "ternary group size must be > 0");
        assert!(
            group_size % 4 == 0,
            "packed ternary group size must be a multiple of 4, got {group_size}"
        );
        let cols_packed = cols.div_ceil(16);
        let params_data: [u32; 8] = [m, k, n, flags, rows, cols, cols_packed, group_size];
        let params_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Packed Ternary MatMul Params"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        params_buffer
            .slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(bytemuck::cast_slice(&params_data));
        params_buffer.unmap();

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Packed Ternary MatMul Bind Group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: packed.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scales.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: input.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: output.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });

        // The packed kernel computes a 128x128 tile per workgroup.
        let gx = m.div_ceil(128);
        let gy = n.div_ceil(128);
        let token = crate::compute::profile::begin(label, (m, k, n), true);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("packed_ternary_matmul"),
            timestamp_writes: crate::compute::profile::writes(token),
        });
        pass.set_pipeline(&self.packed_pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
        drop(pass);
        Ok(())
    }
}

#[cfg(test)]
#[cfg(test)]
mod tests {

    /// CPU reference: ternary matmul with 2-bit packed values.
    fn ternary_matmul_ref(
        packed: &[u32],
        scales: &[f32],
        input: &[f32],
        seq_len: usize,
        in_cols: usize,
        out_rows: usize,
    ) -> Vec<f32> {
        let cols_packed = (in_cols + 15) / 16;
        let mut output = vec![0.0f32; seq_len * out_rows];

        for s in 0..seq_len {
            for r in 0..out_rows {
                let mut sum = 0.0f32;
                for p in 0..cols_packed {
                    let word = packed[r * cols_packed + p];
                    for b in 0..16 {
                        let col = p * 16 + b;
                        if col >= in_cols {
                            break;
                        }
                        let code = (word >> (b * 2)) & 3;
                        let x = input[s * in_cols + col];
                        match code {
                            0 => sum -= x, // -1
                            2 => sum += x, // +1
                            _ => {}        // 0 (code 1 or 3)
                        }
                    }
                }
                output[s * out_rows + r] = sum * scales[r];
            }
        }
        output
    }

    /// Pack a slice of i8 ternary values {-1, 0, +1} into u32 words.
    fn pack_ternary(values: &[i8], in_cols: usize) -> Vec<u32> {
        let cols_packed = (in_cols + 15) / 16;
        let rows = values.len() / in_cols;
        let mut packed = vec![0u32; rows * cols_packed];

        for r in 0..rows {
            for p in 0..cols_packed {
                let mut word = 0u32;
                for b in 0..16 {
                    let col = p * 16 + b;
                    if col >= in_cols {
                        break;
                    }
                    let val = values[r * in_cols + col];
                    let code = match val {
                        -1 => 0u32,
                        0 => 1u32,
                        1 => 2u32,
                        _ => 3u32, // shouldn't happen
                    };
                    word |= code << (b * 2);
                }
                packed[r * cols_packed + p] = word;
            }
        }
        packed
    }

    #[test]
    fn test_ternary_matmul_identity() {
        // 2×2 identity matrix as ternary
        let values: Vec<i8> = vec![1, 0, 0, 1]; // row 0: [+1,0], row 1: [0,+1]
        let packed = pack_ternary(&values, 2);
        let scales = vec![1.0f32, 1.0f32];
        let input = vec![3.0f32, 5.0f32]; // [1, 2]

        let output = ternary_matmul_ref(&packed, &scales, &input, 1, 2, 2);

        assert!((output[0] - 3.0).abs() < 1e-5, "output[0] = {}", output[0]);
        assert!((output[1] - 5.0).abs() < 1e-5, "output[1] = {}", output[1]);
    }

    #[test]
    fn test_ternary_matmul_negate() {
        // 2×2 negate matrix
        let values: Vec<i8> = vec![-1, 0, 0, -1];
        let packed = pack_ternary(&values, 2);
        let scales = vec![1.0f32, 1.0f32];
        let input = vec![3.0f32, 5.0f32];

        let output = ternary_matmul_ref(&packed, &scales, &input, 1, 2, 2);

        assert!((output[0] - (-3.0)).abs() < 1e-5);
        assert!((output[1] - (-5.0)).abs() < 1e-5);
    }

    #[test]
    fn test_ternary_matmul_scaled() {
        let values: Vec<i8> = vec![1, -1, 1, 1];
        let packed = pack_ternary(&values, 2);
        let scales = vec![2.0f32, 0.5f32];
        let input = vec![1.0f32, 2.0f32];

        let output = ternary_matmul_ref(&packed, &scales, &input, 1, 2, 2);

        // Row 0: (1*1 + (-1)*2) * 2.0 = (1-2) * 2 = -2.0
        assert!((output[0] - (-2.0)).abs() < 1e-5);
        // Row 1: (1*1 + 1*2) * 0.5 = 3 * 0.5 = 1.5
        assert!((output[1] - 1.5).abs() < 1e-5);
    }

    #[test]
    fn test_ternary_matmul_batch() {
        // 2×2 matrix, 3 positions
        let values: Vec<i8> = vec![1, 0, 0, -1];
        let packed = pack_ternary(&values, 2);
        let scales = vec![1.0f32, 1.0f32];
        let input = vec![
            1.0f32, 2.0f32, // pos 0
            3.0f32, 4.0f32, // pos 1
            5.0f32, 6.0f32, // pos 2
        ];

        let output = ternary_matmul_ref(&packed, &scales, &input, 3, 2, 2);

        // pos 0: [1, -2]
        assert!((output[0] - 1.0).abs() < 1e-5);
        assert!((output[1] - (-2.0)).abs() < 1e-5);
        // pos 1: [3, -4]
        assert!((output[2] - 3.0).abs() < 1e-5);
        assert!((output[3] - (-4.0)).abs() < 1e-5);
        // pos 2: [5, -6]
        assert!((output[4] - 5.0).abs() < 1e-5);
        assert!((output[5] - (-6.0)).abs() < 1e-5);
    }

    #[test]
    fn test_pack_ternary_roundtrip() {
        let values: Vec<i8> = vec![1, 0, -1, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1, 0, 1]; // 17 values (1 full word + 1 partial)
        let packed = pack_ternary(&values, 17);
        assert_eq!(packed.len(), 2); // ceil(17/16) = 2

        // Unpack and verify
        for (i, &v) in values.iter().enumerate() {
            let p = i / 16;
            let b = i % 16;
            let code = (packed[p] >> (b * 2)) & 3;
            let expected = match v {
                -1 => 0u32,
                0 => 1u32,
                1 => 2u32,
                _ => 3u32,
            };
            assert_eq!(code, expected, "value {} at index {} packed wrong", v, i);
        }
    }
}
