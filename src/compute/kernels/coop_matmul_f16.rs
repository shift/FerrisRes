//! f16 cooperative-matrix GEMM prototype (`coop_mat16x16<f16>`).
//!
//! This is the tensor-core path, not a tiled f32 disguise. One workgroup of
//! 512 threads is 16 subgroups (warps); the warps form a 4×4 grid and each
//! computes a 16×16 output tile with `coopMultiplyAdd`, so the workgroup owns a
//! 64×64 output tile. A 32-row reduction block is staged in shared memory as
//! `f16` for A and B; the accumulator and the result are `f32`.
//!
//! It is deliberately a *prototype*: the tile is fixed, the shape must be a
//! multiple of 64 in M and N and a multiple of 32 in K, and the caller owns the
//! f32→f16 conversion. `Sgemm4Op`/`SgemmTunedOp` stay the fallback; nothing in
//! the training path depends on this module.
//!
//! WGSL notes that are easy to get wrong:
//! * `enable f16;` and `enable wgpu_cooperative_matrix;` are both required;
//! * the accumulator is loaded from a zeroed shared f32 tile, because a
//!   cooperative matrix cannot be constructed by splatting a scalar;
//! * `coopStoreT(value, &ptr, stride)` is (value, pointer), and the `T` suffix
//!   selects the row-major layout;
//! * all 32 lanes of a subgroup must execute the load/multiply/store together.

/// Workgroup tile and reduction block.
pub const TILE: u32 = 64;
pub const KBLOCK: u32 = 32;
pub const THREADS: u32 = 512;

/// The prototype kernel. A/B are `[M,K]` and `[K,N]` row-major `f16`;
/// C is `[M,N]` row-major `f32`.
pub const COOP_F16_WGSL: &str = r#"
enable f16;
enable wgpu_cooperative_matrix;

struct P { m: u32, k: u32, n: u32, pad: u32 }

@group(0) @binding(0) var<storage, read>       a: array<f16>;
@group(0) @binding(1) var<storage, read>       b: array<f16>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform>             p: P;

var<workgroup> a_s: array<f16, 64 * 32>;   // [m][k]
var<workgroup> b_s: array<f16, 32 * 64>;   // [k][n]
var<workgroup> c_s: array<f32, 64 * 64>;   // [m][n]

@compute @workgroup_size(512)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let warp = tid / 32u;
    let wi = warp / 4u;          // 0..3, output row tile
    let wj = warp % 4u;          // 0..3, output column tile
    let m0 = wg.x * 64u;
    let n0 = wg.y * 64u;

    // Zero the accumulator tile before the cooperative load below.
    for (var r = 0u; r < 8u; r = r + 1u) {
        c_s[tid + r * 512u] = 0.0;
    }
    workgroupBarrier();

    var acc = coopLoadT<coop_mat16x16<f32, C>>(&c_s[(wi * 16u) * 64u + wj * 16u], 64u);

    let tiles = (p.k + 31u) / 32u;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let k0 = t * 32u;
        // A: 64 rows x 32 reduction values, four f16 per thread.
        for (var r = 0u; r < 4u; r = r + 1u) {
            let e = tid + r * 512u;
            let row = e / 32u;
            let col = e % 32u;
            let gm = m0 + row;
            let gk = k0 + col;
            a_s[row * 32u + col] = select(f16(0.0), a[gm * p.k + gk], gm < p.m && gk < p.k);
        }
        // B: 32 reduction rows x 64 output columns, four f16 per thread.
        for (var r = 0u; r < 4u; r = r + 1u) {
            let e = tid + r * 512u;
            let row = e / 64u;
            let col = e % 64u;
            let gk = k0 + row;
            let gn = n0 + col;
            b_s[row * 64u + col] = select(f16(0.0), b[gk * p.n + gn], gk < p.k && gn < p.n);
        }
        workgroupBarrier();

        for (var kt = 0u; kt < 32u; kt = kt + 16u) {
            let af = coopLoadT<coop_mat16x16<f16, A>>(
                &a_s[(wi * 16u) * 32u + kt], 32u);
            let bf = coopLoadT<coop_mat16x16<f16, B>>(
                &b_s[kt * 64u + wj * 16u], 64u);
            acc = coopMultiplyAdd(af, bf, acc);
        }
        workgroupBarrier();
    }

    coopStoreT(acc, &c_s[(wi * 16u) * 64u + wj * 16u], 64u);
    workgroupBarrier();

    for (var r = 0u; r < 8u; r = r + 1u) {
        let e = tid + r * 512u;
        let row = e / 64u;
        let col = e % 64u;
        let gm = m0 + row;
        let gn = n0 + col;
        if (gm < p.m && gn < p.n) {
            c[gm * p.n + gn] = c_s[e];
        }
    }
}
"#;

/// Deterministic CPU reference in f64 so the comparison measures the kernel.
pub fn cpu_reference(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f64;
            for r in 0..k {
                acc += f64::from(a[row * k + r]) * f64::from(b[r * n + col]);
            }
            c[row * n + col] = acc as f32;
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_wgsl_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(COOP_F16_WGSL).unwrap_or_else(|error| {
            panic!("{}", error.emit_to_string(COOP_F16_WGSL));
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|error| panic!("{error:?}"));
    }

    #[test]
    fn cpu_reference_matches_a_hand_product() {
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [5.0f32, 6.0, 7.0, 8.0];
        let c = cpu_reference(&a, &b, 2, 2, 2);
        assert_eq!(c, vec![19.0, 22.0, 43.0, 50.0]);
    }
}
