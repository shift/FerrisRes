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

use crate::compute::kernels::sgemm_tuned::SgemmTunedOp;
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

// A workgroup computes a 128x128 output tile: 16x16 threads, each owning
// eight rows and eight columns (64 accumulators). A 32-row reduction tile
// is staged in shared memory, so one thread does 64 FMAs per 16 shared
// loads instead of 16 per 8. The +1 pad keeps rows off the same bank.
var<workgroup> a_t: array<f32, 32 * 129>;  // [m][k]
var<workgroup> b_t: array<f32, 32 * 129>;  // [m][n]

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let k0 = wg.x * 128u;
    let n0 = wg.y * 128u;
    let tid = lid.x + lid.y * 16u;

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

    let tiles = (p.m + 31u) / 32u;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let m0 = t * 32u;
        for (var r = 0u; r < 4u; r = r + 1u) {
            let e = tid + r * 256u;
            let row = e / 32u;   // reduction row, 0..31
            let c4 = e % 32u;    // vec4 index in the 128-wide output tile

            let am = m0 + row;
            let ak = k0 + c4 * 4u;
            if (am < p.m && ak + 3u < p.k) {
                let v = vec4<f32>(a[am * p.k + ak], a[am * p.k + ak + 1u],
                                  a[am * p.k + ak + 2u], a[am * p.k + ak + 3u]);
                a_t[row * 129u + c4 * 4u + 0u] = v.x;
                a_t[row * 129u + c4 * 4u + 1u] = v.y;
                a_t[row * 129u + c4 * 4u + 2u] = v.z;
                a_t[row * 129u + c4 * 4u + 3u] = v.w;
            } else {
                for (var j = 0u; j < 4u; j = j + 1u) {
                    let ok = am < p.m && ak + j < p.k;
                    a_t[row * 129u + c4 * 4u + j] = select(0.0, a[am * p.k + ak + j], ok);
                }
            }

            let bn = n0 + c4 * 4u;
            if (am < p.m && bn + 3u < p.n) {
                let v = vec4<f32>(b[am * p.n + bn], b[am * p.n + bn + 1u],
                                  b[am * p.n + bn + 2u], b[am * p.n + bn + 3u]);
                b_t[row * 129u + c4 * 4u + 0u] = v.x;
                b_t[row * 129u + c4 * 4u + 1u] = v.y;
                b_t[row * 129u + c4 * 4u + 2u] = v.z;
                b_t[row * 129u + c4 * 4u + 3u] = v.w;
            } else {
                for (var j = 0u; j < 4u; j = j + 1u) {
                    let ok = am < p.m && bn + j < p.n;
                    b_t[row * 129u + c4 * 4u + j] = select(0.0, b[am * p.n + bn + j], ok);
                }
            }
        }
        workgroupBarrier();

        // Strided ownership, as in the 4x4 kernel: a warp reads distinct banks
        // for the eight reduction values and a broadcast for the columns.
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
    store(k0 + lid.x, n0 + lid.y, acc00, accumulate);
    store(k0 + lid.x, n0 + lid.y + 16u, acc01, accumulate);
    store(k0 + lid.x, n0 + lid.y + 32u, acc02, accumulate);
    store(k0 + lid.x, n0 + lid.y + 48u, acc03, accumulate);
    store(k0 + lid.x, n0 + lid.y + 64u, acc04, accumulate);
    store(k0 + lid.x, n0 + lid.y + 80u, acc05, accumulate);
    store(k0 + lid.x, n0 + lid.y + 96u, acc06, accumulate);
    store(k0 + lid.x, n0 + lid.y + 112u, acc07, accumulate);
    store(k0 + lid.x + 16u, n0 + lid.y, acc10, accumulate);
    store(k0 + lid.x + 16u, n0 + lid.y + 16u, acc11, accumulate);
    store(k0 + lid.x + 16u, n0 + lid.y + 32u, acc12, accumulate);
    store(k0 + lid.x + 16u, n0 + lid.y + 48u, acc13, accumulate);
    store(k0 + lid.x + 16u, n0 + lid.y + 64u, acc14, accumulate);
    store(k0 + lid.x + 16u, n0 + lid.y + 80u, acc15, accumulate);
    store(k0 + lid.x + 16u, n0 + lid.y + 96u, acc16, accumulate);
    store(k0 + lid.x + 16u, n0 + lid.y + 112u, acc17, accumulate);
    store(k0 + lid.x + 32u, n0 + lid.y, acc20, accumulate);
    store(k0 + lid.x + 32u, n0 + lid.y + 16u, acc21, accumulate);
    store(k0 + lid.x + 32u, n0 + lid.y + 32u, acc22, accumulate);
    store(k0 + lid.x + 32u, n0 + lid.y + 48u, acc23, accumulate);
    store(k0 + lid.x + 32u, n0 + lid.y + 64u, acc24, accumulate);
    store(k0 + lid.x + 32u, n0 + lid.y + 80u, acc25, accumulate);
    store(k0 + lid.x + 32u, n0 + lid.y + 96u, acc26, accumulate);
    store(k0 + lid.x + 32u, n0 + lid.y + 112u, acc27, accumulate);
    store(k0 + lid.x + 48u, n0 + lid.y, acc30, accumulate);
    store(k0 + lid.x + 48u, n0 + lid.y + 16u, acc31, accumulate);
    store(k0 + lid.x + 48u, n0 + lid.y + 32u, acc32, accumulate);
    store(k0 + lid.x + 48u, n0 + lid.y + 48u, acc33, accumulate);
    store(k0 + lid.x + 48u, n0 + lid.y + 64u, acc34, accumulate);
    store(k0 + lid.x + 48u, n0 + lid.y + 80u, acc35, accumulate);
    store(k0 + lid.x + 48u, n0 + lid.y + 96u, acc36, accumulate);
    store(k0 + lid.x + 48u, n0 + lid.y + 112u, acc37, accumulate);
    store(k0 + lid.x + 64u, n0 + lid.y, acc40, accumulate);
    store(k0 + lid.x + 64u, n0 + lid.y + 16u, acc41, accumulate);
    store(k0 + lid.x + 64u, n0 + lid.y + 32u, acc42, accumulate);
    store(k0 + lid.x + 64u, n0 + lid.y + 48u, acc43, accumulate);
    store(k0 + lid.x + 64u, n0 + lid.y + 64u, acc44, accumulate);
    store(k0 + lid.x + 64u, n0 + lid.y + 80u, acc45, accumulate);
    store(k0 + lid.x + 64u, n0 + lid.y + 96u, acc46, accumulate);
    store(k0 + lid.x + 64u, n0 + lid.y + 112u, acc47, accumulate);
    store(k0 + lid.x + 80u, n0 + lid.y, acc50, accumulate);
    store(k0 + lid.x + 80u, n0 + lid.y + 16u, acc51, accumulate);
    store(k0 + lid.x + 80u, n0 + lid.y + 32u, acc52, accumulate);
    store(k0 + lid.x + 80u, n0 + lid.y + 48u, acc53, accumulate);
    store(k0 + lid.x + 80u, n0 + lid.y + 64u, acc54, accumulate);
    store(k0 + lid.x + 80u, n0 + lid.y + 80u, acc55, accumulate);
    store(k0 + lid.x + 80u, n0 + lid.y + 96u, acc56, accumulate);
    store(k0 + lid.x + 80u, n0 + lid.y + 112u, acc57, accumulate);
    store(k0 + lid.x + 96u, n0 + lid.y, acc60, accumulate);
    store(k0 + lid.x + 96u, n0 + lid.y + 16u, acc61, accumulate);
    store(k0 + lid.x + 96u, n0 + lid.y + 32u, acc62, accumulate);
    store(k0 + lid.x + 96u, n0 + lid.y + 48u, acc63, accumulate);
    store(k0 + lid.x + 96u, n0 + lid.y + 64u, acc64, accumulate);
    store(k0 + lid.x + 96u, n0 + lid.y + 80u, acc65, accumulate);
    store(k0 + lid.x + 96u, n0 + lid.y + 96u, acc66, accumulate);
    store(k0 + lid.x + 96u, n0 + lid.y + 112u, acc67, accumulate);
    store(k0 + lid.x + 112u, n0 + lid.y, acc70, accumulate);
    store(k0 + lid.x + 112u, n0 + lid.y + 16u, acc71, accumulate);
    store(k0 + lid.x + 112u, n0 + lid.y + 32u, acc72, accumulate);
    store(k0 + lid.x + 112u, n0 + lid.y + 48u, acc73, accumulate);
    store(k0 + lid.x + 112u, n0 + lid.y + 64u, acc74, accumulate);
    store(k0 + lid.x + 112u, n0 + lid.y + 80u, acc75, accumulate);
    store(k0 + lid.x + 112u, n0 + lid.y + 96u, acc76, accumulate);
    store(k0 + lid.x + 112u, n0 + lid.y + 112u, acc77, accumulate);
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
    /// Generated 128×128-class kernels, present when the adapter has the
    /// workgroup storage they need. `None` keeps the 64×64 kernel above as the
    /// only path, which is what a small adapter (or the A/B switch
    /// `FERRISRES_SGEMM_TUNED=0`) gets.
    tuned_nn: Option<SgemmTunedOp>,
    tuned_tn: Option<SgemmTunedOp>,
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
        // The tuned kernels are selected by shape and by capability. A shape
        // whose reduction or output width is not a multiple of four can have a
        // vec4 read cross a row boundary, so those keep the 64×64 kernel; so
        // does an adapter whose workgroup storage is smaller than the tile.
        let storage_limit = u64::from(device.limits().max_compute_workgroup_storage_size);
        let enabled = std::env::var("FERRISRES_SGEMM_TUNED").map_or(true, |v| v != "0");
        let (nn_config, tn_config) = crate::compute::kernels::sgemm_tuned::selected_configs();
        let tuned_nn = if enabled && nn_config.workgroup_bytes() <= storage_limit {
            Some(SgemmTunedOp::new(device, queue, nn_config)?)
        } else {
            None
        };
        let tuned_tn = if enabled && tn_config.workgroup_bytes() <= storage_limit {
            Some(SgemmTunedOp::new(device, queue, tn_config)?)
        } else {
            None
        };
        eprintln!(
            "sgemm selection: nn={} tn={} (tuned {})",
            tuned_nn
                .as_ref()
                .map(|op| op.config().label())
                .unwrap_or_else(|| "off".to_string()),
            tuned_tn
                .as_ref()
                .map(|op| op.config().label())
                .unwrap_or_else(|| "off".to_string()),
            if enabled { "enabled" } else { "disabled" },
        );
        Ok(Self {
            nn_pipeline: make("SGEMM4 NN Pipeline", &nn_shader),
            tn_pipeline: make("SGEMM4 TN Pipeline", &tn_shader),
            layout,
            device: Arc::clone(device),
            queue: Arc::clone(queue),
            params_pool: crate::compute::params_pool::ParamsPool::new(device, queue, 16, 4096)?,
            tuned_nn,
            tuned_tn,
        })
    }

    /// True when the generated kernel's `vec4` reads cannot cross a row
    /// boundary. Every training shape satisfies it; a parity fixture need not.
    fn tuned_eligible(k: u32, n: u32) -> bool {
        k % 4 == 0 && n % 4 == 0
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
        if let (Some(tuned), true) = (&self.tuned_nn, Self::tuned_eligible(k, n)) {
            return tuned.dispatch_nn(enc, a, b, c, m, k, n);
        }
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
            64,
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
        if let (Some(tuned), true) = (&self.tuned_nn, Self::tuned_eligible(k, n)) {
            return tuned.dispatch_nt(enc, a, b, c, m, k, n);
        }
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
            64,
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
        if let (Some(tuned), true) = (&self.tuned_nn, Self::tuned_eligible(k, n)) {
            return tuned.dispatch_nt_overwrite(enc, a, b, c, m, k, n);
        }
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
            64,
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
        if let (Some(tuned), true) = (&self.tuned_tn, Self::tuned_eligible(k, n)) {
            return tuned.dispatch_tn(enc, a, b, c, m, k, n);
        }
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
            128,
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
        tile: u32,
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
        let gx = rows.div_ceil(tile);
        let gy = cols.div_ceil(tile);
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
