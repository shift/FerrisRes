//! probe 5
use cubecl::prelude::*;
use half::f16;

#[cube(launch_unchecked)]
fn k2a_maskmax(
    q: &[f16],
    k: &[f16],
    v: &[f16],
    out: &mut [f32],
    seq: usize,
    #[comptime] d: usize,
    scale: f32,
    #[comptime] qtile: usize,
) {
    let warps = qtile / 16usize;
    let threads = warps * 32usize;
    let kv_tile = 16usize;

    let lane = (UNIT_POS_X % 32) as usize;
    let warp = (UNIT_POS_X / 32) as usize;
    let q0 = CUBE_POS_X as usize * qtile;
    let head = CUBE_POS_Y as usize;
    let qbase = (head * seq + q0) * d;

    let mut sq = Shared::<[f16]>::new_aligned_slice(qtile * d, 16usize);
    let mut sk = Shared::<[f16]>::new_aligned_slice(kv_tile * d, 16usize);
    let mut sv = Shared::<[f16]>::new_aligned_slice(kv_tile * d, 16usize);
    let mut ss = Shared::<[f32]>::new_aligned_slice(qtile * kv_tile, 16usize);
    let mut sp = Shared::<[f16]>::new_aligned_slice(qtile * kv_tile, 16usize);
    let mut so = Shared::<[f32]>::new_aligned_slice(qtile * d, 16usize);
    let mut st = Shared::<[f32]>::new_aligned_slice(qtile * d, 16usize);
    let mut smax = Shared::<[f32]>::new_aligned_slice(qtile, 16usize);
    let mut sl = Shared::<[f32]>::new_aligned_slice(qtile, 16usize);
    let mut sfac = Shared::<[f32]>::new_aligned_slice(qtile, 16usize);

    // Stage this cube's Q rows, zero O, reset the online-softmax state.
    let mut i = UNIT_POS_X as usize;
    while i < qtile * d {
        sq[i] = q[qbase + i];
        so[i] = 0.0f32;
        i += threads;
    }
    let mut r = UNIT_POS_X as usize;
    while r < qtile {
        smax[r] = -1.0e30f32;
        sl[r] = 0.0f32;
        sfac[r] = 1.0f32;
        r += threads;
    }
    sync_cube();

    let jend = q0 + qtile; // this cube's rows attend up to row q0+qtile-1
    let mut j0 = 0usize;
    while j0 < jend {
        // ---- stage K/V tile (one KV head, shared by all 16 query heads)
        let mut i = UNIT_POS_X as usize;
        while i < kv_tile * d {
            let jj = i / d;
            let dd = i % d;
            let gj = j0 + jj;
            if gj < seq {
                sk[i] = k[gj * d + dd];
                sv[i] = v[gj * d + dd];
            } else {
                sk[i] = f16::cast_from(0.0f32);
                sv[i] = f16::cast_from(0.0f32);
            }
            i += threads;
        }
        sync_cube();

        // ---- S = Q(16 x 48) . K^T(48 x 16), three k=16 steps
        let mut acc = unsafe {
            cmma::Matrix::<f32>::uninitialized(
                cmma::MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
            )
        };
        cmma::fill(&mut acc, 0.0f32);
        let mut kk = 0usize;
        while kk < d {
            let mut a = unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    cmma::MatrixIdent::A,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::RowMajor,
                )
            };
            let mut b = unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    cmma::MatrixIdent::B,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::ColMajor,
                )
            };
            cmma::load(&mut a, &sq[warp * 16usize * d + kk..], d as u32);
            cmma::load(&mut b, &sk[kk..], d as u32);
            cmma::execute(&a, &b, &acc, &acc);
            kk += 16usize;
        }
        cmma::store(
            &mut ss[warp * 16usize * kv_tile..],
            &acc,
            kv_tile as u32,
            cmma::MatrixLayout::RowMajor,
        );
        sync_cube();

        // ---- causal mask + online softmax, one lane per row
        if lane < 16usize {
            let row = warp * 16usize + lane;
            let q_global = q0 + row;
            let base = warp * 16usize * kv_tile + lane * kv_tile;
            let mut rowmax = -1.0e30f32;
            let mut c = 0usize;
            while c < kv_tile {
                let gj = j0 + c;
                let mut s = ss[base + c] * scale;
                if gj > q_global || gj >= seq {
                    s = -1.0e30f32;
                }
                ss[base + c] = s;
                if s > rowmax {
                    rowmax = s;
                }
                c += 1usize;
            }
            // cubecl 0.11: a value copied out of a shared slice keeps an expand
            // type, so every read is taken directly from the slice.
        }
    }
}

#[cube(launch_unchecked)]
fn k2b_fac(
    q: &[f16],
    k: &[f16],
    v: &[f16],
    out: &mut [f32],
    seq: usize,
    #[comptime] d: usize,
    scale: f32,
    #[comptime] qtile: usize,
) {
    let warps = qtile / 16usize;
    let threads = warps * 32usize;
    let kv_tile = 16usize;

    let lane = (UNIT_POS_X % 32) as usize;
    let warp = (UNIT_POS_X / 32) as usize;
    let q0 = CUBE_POS_X as usize * qtile;
    let head = CUBE_POS_Y as usize;
    let qbase = (head * seq + q0) * d;

    let mut sq = Shared::<[f16]>::new_aligned_slice(qtile * d, 16usize);
    let mut sk = Shared::<[f16]>::new_aligned_slice(kv_tile * d, 16usize);
    let mut sv = Shared::<[f16]>::new_aligned_slice(kv_tile * d, 16usize);
    let mut ss = Shared::<[f32]>::new_aligned_slice(qtile * kv_tile, 16usize);
    let mut sp = Shared::<[f16]>::new_aligned_slice(qtile * kv_tile, 16usize);
    let mut so = Shared::<[f32]>::new_aligned_slice(qtile * d, 16usize);
    let mut st = Shared::<[f32]>::new_aligned_slice(qtile * d, 16usize);
    let mut smax = Shared::<[f32]>::new_aligned_slice(qtile, 16usize);
    let mut sl = Shared::<[f32]>::new_aligned_slice(qtile, 16usize);
    let mut sfac = Shared::<[f32]>::new_aligned_slice(qtile, 16usize);

    // Stage this cube's Q rows, zero O, reset the online-softmax state.
    let mut i = UNIT_POS_X as usize;
    while i < qtile * d {
        sq[i] = q[qbase + i];
        so[i] = 0.0f32;
        i += threads;
    }
    let mut r = UNIT_POS_X as usize;
    while r < qtile {
        smax[r] = -1.0e30f32;
        sl[r] = 0.0f32;
        sfac[r] = 1.0f32;
        r += threads;
    }
    sync_cube();

    let jend = q0 + qtile; // this cube's rows attend up to row q0+qtile-1
    let mut j0 = 0usize;
    while j0 < jend {
        // ---- stage K/V tile (one KV head, shared by all 16 query heads)
        let mut i = UNIT_POS_X as usize;
        while i < kv_tile * d {
            let jj = i / d;
            let dd = i % d;
            let gj = j0 + jj;
            if gj < seq {
                sk[i] = k[gj * d + dd];
                sv[i] = v[gj * d + dd];
            } else {
                sk[i] = f16::cast_from(0.0f32);
                sv[i] = f16::cast_from(0.0f32);
            }
            i += threads;
        }
        sync_cube();

        // ---- S = Q(16 x 48) . K^T(48 x 16), three k=16 steps
        let mut acc = unsafe {
            cmma::Matrix::<f32>::uninitialized(
                cmma::MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
            )
        };
        cmma::fill(&mut acc, 0.0f32);
        let mut kk = 0usize;
        while kk < d {
            let mut a = unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    cmma::MatrixIdent::A,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::RowMajor,
                )
            };
            let mut b = unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    cmma::MatrixIdent::B,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::ColMajor,
                )
            };
            cmma::load(&mut a, &sq[warp * 16usize * d + kk..], d as u32);
            cmma::load(&mut b, &sk[kk..], d as u32);
            cmma::execute(&a, &b, &acc, &acc);
            kk += 16usize;
        }
        cmma::store(
            &mut ss[warp * 16usize * kv_tile..],
            &acc,
            kv_tile as u32,
            cmma::MatrixLayout::RowMajor,
        );
        sync_cube();

        // ---- causal mask + online softmax, one lane per row
        if lane < 16usize {
            let row = warp * 16usize + lane;
            let q_global = q0 + row;
            let base = warp * 16usize * kv_tile + lane * kv_tile;
            let mut rowmax = -1.0e30f32;
            let mut c = 0usize;
            while c < kv_tile {
                let gj = j0 + c;
                let mut s = ss[base + c] * scale;
                if gj > q_global || gj >= seq {
                    s = -1.0e30f32;
                }
                ss[base + c] = s;
                if s > rowmax {
                    rowmax = s;
                }
                c += 1usize;
            }
            // cubecl 0.11: a value copied out of a shared slice keeps an expand
            // type, so every read is taken directly from the slice.
            let m_old = smax[row];
            let mut fac = 1.0f32;
            if rowmax > m_old {
                fac = (m_old - rowmax).exp();
                smax[row] = rowmax;
            }
        }
    }
}

#[cube(launch_unchecked)]
fn k2c_exp(
    q: &[f16],
    k: &[f16],
    v: &[f16],
    out: &mut [f32],
    seq: usize,
    #[comptime] d: usize,
    scale: f32,
    #[comptime] qtile: usize,
) {
    let warps = qtile / 16usize;
    let threads = warps * 32usize;
    let kv_tile = 16usize;

    let lane = (UNIT_POS_X % 32) as usize;
    let warp = (UNIT_POS_X / 32) as usize;
    let q0 = CUBE_POS_X as usize * qtile;
    let head = CUBE_POS_Y as usize;
    let qbase = (head * seq + q0) * d;

    let mut sq = Shared::<[f16]>::new_aligned_slice(qtile * d, 16usize);
    let mut sk = Shared::<[f16]>::new_aligned_slice(kv_tile * d, 16usize);
    let mut sv = Shared::<[f16]>::new_aligned_slice(kv_tile * d, 16usize);
    let mut ss = Shared::<[f32]>::new_aligned_slice(qtile * kv_tile, 16usize);
    let mut sp = Shared::<[f16]>::new_aligned_slice(qtile * kv_tile, 16usize);
    let mut so = Shared::<[f32]>::new_aligned_slice(qtile * d, 16usize);
    let mut st = Shared::<[f32]>::new_aligned_slice(qtile * d, 16usize);
    let mut smax = Shared::<[f32]>::new_aligned_slice(qtile, 16usize);
    let mut sl = Shared::<[f32]>::new_aligned_slice(qtile, 16usize);
    let mut sfac = Shared::<[f32]>::new_aligned_slice(qtile, 16usize);

    // Stage this cube's Q rows, zero O, reset the online-softmax state.
    let mut i = UNIT_POS_X as usize;
    while i < qtile * d {
        sq[i] = q[qbase + i];
        so[i] = 0.0f32;
        i += threads;
    }
    let mut r = UNIT_POS_X as usize;
    while r < qtile {
        smax[r] = -1.0e30f32;
        sl[r] = 0.0f32;
        sfac[r] = 1.0f32;
        r += threads;
    }
    sync_cube();

    let jend = q0 + qtile; // this cube's rows attend up to row q0+qtile-1
    let mut j0 = 0usize;
    while j0 < jend {
        // ---- stage K/V tile (one KV head, shared by all 16 query heads)
        let mut i = UNIT_POS_X as usize;
        while i < kv_tile * d {
            let jj = i / d;
            let dd = i % d;
            let gj = j0 + jj;
            if gj < seq {
                sk[i] = k[gj * d + dd];
                sv[i] = v[gj * d + dd];
            } else {
                sk[i] = f16::cast_from(0.0f32);
                sv[i] = f16::cast_from(0.0f32);
            }
            i += threads;
        }
        sync_cube();

        // ---- S = Q(16 x 48) . K^T(48 x 16), three k=16 steps
        let mut acc = unsafe {
            cmma::Matrix::<f32>::uninitialized(
                cmma::MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
            )
        };
        cmma::fill(&mut acc, 0.0f32);
        let mut kk = 0usize;
        while kk < d {
            let mut a = unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    cmma::MatrixIdent::A,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::RowMajor,
                )
            };
            let mut b = unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    cmma::MatrixIdent::B,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::ColMajor,
                )
            };
            cmma::load(&mut a, &sq[warp * 16usize * d + kk..], d as u32);
            cmma::load(&mut b, &sk[kk..], d as u32);
            cmma::execute(&a, &b, &acc, &acc);
            kk += 16usize;
        }
        cmma::store(
            &mut ss[warp * 16usize * kv_tile..],
            &acc,
            kv_tile as u32,
            cmma::MatrixLayout::RowMajor,
        );
        sync_cube();

        // ---- causal mask + online softmax, one lane per row
        if lane < 16usize {
            let row = warp * 16usize + lane;
            let q_global = q0 + row;
            let base = warp * 16usize * kv_tile + lane * kv_tile;
            let mut rowmax = -1.0e30f32;
            let mut c = 0usize;
            while c < kv_tile {
                let gj = j0 + c;
                let mut s = ss[base + c] * scale;
                if gj > q_global || gj >= seq {
                    s = -1.0e30f32;
                }
                ss[base + c] = s;
                if s > rowmax {
                    rowmax = s;
                }
                c += 1usize;
            }
            // cubecl 0.11: a value copied out of a shared slice keeps an expand
            // type, so every read is taken directly from the slice.
            let m_old = smax[row];
            let mut fac = 1.0f32;
            if rowmax > m_old {
                fac = (m_old - rowmax).exp();
                smax[row] = rowmax;
            }
            let mut sum = 0.0f32;
            let mut c = 0usize;
            while c < kv_tile {
                let p = (ss[base + c] - smax[row]).exp();
                sum += p;
                sp[base + c] = f16::cast_from(p);
                c += 1usize;
            }
        }
    }
}

#[cube(launch_unchecked)]
fn k2d_all(
    q: &[f16],
    k: &[f16],
    v: &[f16],
    out: &mut [f32],
    seq: usize,
    #[comptime] d: usize,
    scale: f32,
    #[comptime] qtile: usize,
) {
    let warps = qtile / 16usize;
    let threads = warps * 32usize;
    let kv_tile = 16usize;

    let lane = (UNIT_POS_X % 32) as usize;
    let warp = (UNIT_POS_X / 32) as usize;
    let q0 = CUBE_POS_X as usize * qtile;
    let head = CUBE_POS_Y as usize;
    let qbase = (head * seq + q0) * d;

    let mut sq = Shared::<[f16]>::new_aligned_slice(qtile * d, 16usize);
    let mut sk = Shared::<[f16]>::new_aligned_slice(kv_tile * d, 16usize);
    let mut sv = Shared::<[f16]>::new_aligned_slice(kv_tile * d, 16usize);
    let mut ss = Shared::<[f32]>::new_aligned_slice(qtile * kv_tile, 16usize);
    let mut sp = Shared::<[f16]>::new_aligned_slice(qtile * kv_tile, 16usize);
    let mut so = Shared::<[f32]>::new_aligned_slice(qtile * d, 16usize);
    let mut st = Shared::<[f32]>::new_aligned_slice(qtile * d, 16usize);
    let mut smax = Shared::<[f32]>::new_aligned_slice(qtile, 16usize);
    let mut sl = Shared::<[f32]>::new_aligned_slice(qtile, 16usize);
    let mut sfac = Shared::<[f32]>::new_aligned_slice(qtile, 16usize);

    // Stage this cube's Q rows, zero O, reset the online-softmax state.
    let mut i = UNIT_POS_X as usize;
    while i < qtile * d {
        sq[i] = q[qbase + i];
        so[i] = 0.0f32;
        i += threads;
    }
    let mut r = UNIT_POS_X as usize;
    while r < qtile {
        smax[r] = -1.0e30f32;
        sl[r] = 0.0f32;
        sfac[r] = 1.0f32;
        r += threads;
    }
    sync_cube();

    let jend = q0 + qtile; // this cube's rows attend up to row q0+qtile-1
    let mut j0 = 0usize;
    while j0 < jend {
        // ---- stage K/V tile (one KV head, shared by all 16 query heads)
        let mut i = UNIT_POS_X as usize;
        while i < kv_tile * d {
            let jj = i / d;
            let dd = i % d;
            let gj = j0 + jj;
            if gj < seq {
                sk[i] = k[gj * d + dd];
                sv[i] = v[gj * d + dd];
            } else {
                sk[i] = f16::cast_from(0.0f32);
                sv[i] = f16::cast_from(0.0f32);
            }
            i += threads;
        }
        sync_cube();

        // ---- S = Q(16 x 48) . K^T(48 x 16), three k=16 steps
        let mut acc = unsafe {
            cmma::Matrix::<f32>::uninitialized(
                cmma::MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
            )
        };
        cmma::fill(&mut acc, 0.0f32);
        let mut kk = 0usize;
        while kk < d {
            let mut a = unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    cmma::MatrixIdent::A,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::RowMajor,
                )
            };
            let mut b = unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    cmma::MatrixIdent::B,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::ColMajor,
                )
            };
            cmma::load(&mut a, &sq[warp * 16usize * d + kk..], d as u32);
            cmma::load(&mut b, &sk[kk..], d as u32);
            cmma::execute(&a, &b, &acc, &acc);
            kk += 16usize;
        }
        cmma::store(
            &mut ss[warp * 16usize * kv_tile..],
            &acc,
            kv_tile as u32,
            cmma::MatrixLayout::RowMajor,
        );
        sync_cube();

        // ---- causal mask + online softmax, one lane per row
        if lane < 16usize {
            let row = warp * 16usize + lane;
            let q_global = q0 + row;
            let base = warp * 16usize * kv_tile + lane * kv_tile;
            let mut rowmax = -1.0e30f32;
            let mut c = 0usize;
            while c < kv_tile {
                let gj = j0 + c;
                let mut s = ss[base + c] * scale;
                if gj > q_global || gj >= seq {
                    s = -1.0e30f32;
                }
                ss[base + c] = s;
                if s > rowmax {
                    rowmax = s;
                }
                c += 1usize;
            }
            // cubecl 0.11: a value copied out of a shared slice keeps an expand
            // type, so every read is taken directly from the slice.
            let m_old = smax[row];
            let mut fac = 1.0f32;
            if rowmax > m_old {
                fac = (m_old - rowmax).exp();
                smax[row] = rowmax;
            }
            let mut sum = 0.0f32;
            let mut c = 0usize;
            while c < kv_tile {
                let p = (ss[base + c] - smax[row]).exp();
                sum += p;
                sp[base + c] = f16::cast_from(p);
                c += 1usize;
            }
            sl[row] = sl[row] * fac + sum;
            sfac[row] = fac;
        }
        sync_cube();

    }
}

fn main() { println!("p5"); }
