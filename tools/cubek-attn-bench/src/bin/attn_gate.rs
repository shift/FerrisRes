//! Gate kernel: hand-written f16 CMMA causal attention, MQA, T4 sm_75.
//!
//! Shape: batch 1, seq 4096, 16 query heads, 1 KV head, head_dim 48.
//! f16 Q/K/V, f32 accumulation and output, online softmax, causal mask.
//!
//! One cube = 16 query rows x `warps` query heads (every warp is one head, so
//! the K/V tile staged once is shared by `warps` heads). Every warp keeps its
//! own online-softmax state; Q fragments are loaded once and reused for every
//! KV tile; the S staging buffer doubles as the P·V output tile.

use std::time::Instant;

use cubecl::device::CudaDevice;
use cubecl::prelude::*;
use cubecl::Device;
use half::f16;

fn line(k: &str, v: impl std::fmt::Display) {
    println!("GATE {} = {}", k, v);
}

fn sync(client: &Client) -> Result<(), String> {
    cubecl::future::block_on(client.sync()).map_err(|e| e.to_string())
}

/// Causal mask applied to one raw score. Own `#[cube]` function so the masking
/// arithmetic never writes back into a shared slice.
#[cube]
fn masked_score(score: f32, j: usize, q_row: usize, scale: f32, seq: usize) -> f32 {
    let mut s = score * scale;
    if j > q_row || j >= seq {
        s = -1.0e30f32;
    }
    s
}

#[cube(launch_unchecked)]
fn attn_causal_f16(
    q: &[f16],
    k: &[f16],
    v: &[f16],
    out: &mut [f32],
    seq: usize,
    #[comptime] d: usize,
    scale: f32,
    #[comptime] warps: usize,
    #[comptime] kv_tile: usize,
) {
    let threads = warps * 32usize;
    let lane = (UNIT_POS_X % 32) as usize;
    let warp = (UNIT_POS_X / 32) as usize;

    let q0 = CUBE_POS_X as usize * 16usize;
    let head = CUBE_POS_Y as usize * warps + warp;
    let qbase = (head * seq + q0) * d;

    let nsubs = kv_tile / 16usize;

    let mut sq = Shared::<[f16]>::new_aligned_slice(warps * 16usize * d, 16usize);
    let mut sk = Shared::<[f16]>::new_aligned_slice(kv_tile * d, 16usize);
    let mut sv = Shared::<[f16]>::new_aligned_slice(kv_tile * d, 16usize);
    let mut ss = Shared::<[f32]>::new_aligned_slice(warps * 16usize * kv_tile, 16usize);
    let mut sp = Shared::<[f16]>::new_aligned_slice(warps * 16usize * kv_tile, 16usize);
    let mut so = Shared::<[f32]>::new_aligned_slice(warps * 16usize * d, 16usize);
    let mut smax = Shared::<[f32]>::new_aligned_slice(warps * 16usize, 16usize);
    let mut smold = Shared::<[f32]>::new_aligned_slice(warps * 16usize, 16usize);
    let mut sl = Shared::<[f32]>::new_aligned_slice(warps * 16usize, 16usize);
    let mut sfac = Shared::<[f32]>::new_aligned_slice(warps * 16usize, 16usize);

    let wq = warp * 16usize * d;
    let ws = warp * 16usize * kv_tile;
    let row = warp * 16usize + lane;

    // Stage Q (16 rows of this warp's head), zero O, reset the softmax state.
    let mut i = lane;
    while i < 16usize * d {
        sq[wq + i] = q[qbase + i];
        i += 32usize;
    }
    let mut i = UNIT_POS_X as usize;
    while i < warps * 16usize * d {
        so[i] = 0.0f32;
        i += threads;
    }
    let mut r = UNIT_POS_X as usize;
    while r < warps * 16usize {
        smax[r] = -1.0e20f32;
        smold[r] = -1.0e20f32;
        sl[r] = 0.0f32;
        sfac[r] = 1.0f32;
        r += threads;
    }

    // Q fragments: loaded once, reused by every KV tile.
    let mut qa0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::RowMajor,
        )
    };
    let mut qa1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::RowMajor,
        )
    };
    let mut qa2 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::RowMajor,
        )
    };
    cmma::load(&mut qa0, &sq[wq..], d as u32);
    cmma::load(&mut qa1, &sq[wq + 16usize..], d as u32);
    cmma::load(&mut qa2, &sq[wq + 32usize..], d as u32);
    sync_cube();

    let jend = q0 + 16usize; // causal: nothing above this warp's own last row
    let mut j0 = 0usize;
    while j0 < jend {
        // ---- stage the K/V tile once for all `warps` heads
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

        // ---- S = Q(16 x 48) . K^T(48 x kv_tile); Q fragments already loaded
        let mut ns = 0usize;
        while ns < nsubs {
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
            let mut b0 = unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    cmma::MatrixIdent::B,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::ColMajor,
                )
            };
            let mut b1 = unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    cmma::MatrixIdent::B,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::ColMajor,
                )
            };
            let mut b2 = unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    cmma::MatrixIdent::B,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::ColMajor,
                )
            };
            cmma::load(&mut b0, &sk[ns * 16usize * d..], d as u32);
            cmma::load(&mut b1, &sk[ns * 16usize * d + 16usize..], d as u32);
            cmma::load(&mut b2, &sk[ns * 16usize * d + 32usize..], d as u32);
            cmma::execute(&qa0, &b0, &acc, &acc);
            cmma::execute(&qa1, &b1, &acc, &acc);
            cmma::execute(&qa2, &b2, &acc, &acc);
            cmma::store(
                &mut ss[ws + ns * 16usize..],
                &acc,
                kv_tile as u32,
                cmma::MatrixLayout::RowMajor,
            );
            ns += 1usize;
        }
        sync_cube();

        // ---- causal mask + online softmax (state lives in shared memory)
        if lane < 16usize {
            let q_global = q0 + lane;
            let base = ws + lane * kv_tile;
            smold[row] = smax[row];
            let mut c = 0usize;
            while c < kv_tile {
                let s = masked_score(ss[base + c], j0 + c, q_global, scale, seq);
                if s > smax[row] {
                    smax[row] = s;
                }
                c += 1usize;
            }
            sfac[row] = 1.0f32;
            if smax[row] > smold[row] {
                sfac[row] = (smold[row] - smax[row]).exp();
            }
            sl[row] = sl[row] * sfac[row];
            let mut c = 0usize;
            while c < kv_tile {
                let p = (masked_score(ss[base + c], j0 + c, q_global, scale, seq) - smax[row]).exp();
                sp[base + c] = f16::cast_from(p);
                sl[row] = sl[row] + p;
                c += 1usize;
            }
        }
        sync_cube();

        // ---- O += P . V, then rescale and accumulate into the shared O tile.
        // `ss` is free from here until the next tile, so it is reused as the
        // P·V output staging buffer (needs kv_tile >= d).
        let mut o0 = unsafe {
            cmma::Matrix::<f32>::uninitialized(
                cmma::MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
            )
        };
        let mut o1 = unsafe {
            cmma::Matrix::<f32>::uninitialized(
                cmma::MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
            )
        };
        let mut o2 = unsafe {
            cmma::Matrix::<f32>::uninitialized(
                cmma::MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
            )
        };
        cmma::fill(&mut o0, 0.0f32);
        cmma::fill(&mut o1, 0.0f32);
        cmma::fill(&mut o2, 0.0f32);
        let mut ns = 0usize;
        while ns < nsubs {
            let mut pa = unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    cmma::MatrixIdent::A,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::RowMajor,
                )
            };
            cmma::load(&mut pa, &sp[ws + ns * 16usize..], kv_tile as u32);
            let mut vb0 = unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    cmma::MatrixIdent::B,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::RowMajor,
                )
            };
            let mut vb1 = unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    cmma::MatrixIdent::B,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::RowMajor,
                )
            };
            let mut vb2 = unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    cmma::MatrixIdent::B,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::RowMajor,
                )
            };
            cmma::load(&mut vb0, &sv[ns * 16usize * d..], d as u32);
            cmma::load(&mut vb1, &sv[ns * 16usize * d + 16usize..], d as u32);
            cmma::load(&mut vb2, &sv[ns * 16usize * d + 32usize..], d as u32);
            cmma::execute(&pa, &vb0, &o0, &o0);
            cmma::execute(&pa, &vb1, &o1, &o1);
            cmma::execute(&pa, &vb2, &o2, &o2);
            ns += 1usize;
        }
        cmma::store(&mut ss[ws..], &o0, d as u32, cmma::MatrixLayout::RowMajor);
        cmma::store(&mut ss[ws + 16usize..], &o1, d as u32, cmma::MatrixLayout::RowMajor);
        cmma::store(&mut ss[ws + 32usize..], &o2, d as u32, cmma::MatrixLayout::RowMajor);
        sync_cube();

        let mut i = lane;
        while i < 16usize * d {
            so[wq + i] = so[wq + i] * sfac[warp * 16usize + i / d] + ss[ws + i];
            i += 32usize;
        }
        sync_cube();
        j0 += kv_tile;
    }

    // ---- normalise by the running sum and write f32 out
    let mut i = lane;
    while i < 16usize * d {
        let gq = q0 + i / d;
        if gq < seq {
            out[(head * seq + gq) * d + (i % d)] = so[wq + i] / sl[warp * 16usize + i / d];
        }
        i += 32usize;
    }
}

// ------------------------------------------------------------------ helpers

fn cpu_attention_causal(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    seq: usize,
    d: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; heads * seq * d];
    for h in 0..heads {
        let qh = h * seq * d;
        for i in 0..seq {
            let mut scores = vec![0.0f32; i + 1];
            let mut mx = f32::NEG_INFINITY;
            for j in 0..=i {
                let mut acc = 0.0f32;
                for p in 0..d {
                    acc += q[qh + i * d + p] * k[j * d + p];
                }
                scores[j] = acc * scale;
                mx = mx.max(scores[j]);
            }
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            for p in 0..d {
                let mut acc = 0.0f32;
                for j in 0..=i {
                    acc += scores[j] / sum * v[j * d + p];
                }
                out[qh + i * d + p] = acc;
            }
        }
    }
    out
}

fn upload_f16(client: &Client, data: &[f16]) -> cubecl::server::Handle {
    client.create_from_slice(f16::as_bytes(data))
}

fn upload_f32(client: &Client, data: &[f32]) -> cubecl::server::Handle {
    client.create_from_slice(f32::as_bytes(data))
}

fn fill(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((x >> 33) & 0xffff) as f32 / 65535.0 - 0.5) * 0.2
        })
        .collect()
}

fn to16(v: &[f32]) -> Vec<f16> {
    v.iter().map(|&x| f16::from_f32(x)).collect()
}

struct Case {
    heads: usize,
    seq: usize,
    d: usize,
    warps: usize,
    kv_tile: usize,
}

fn launch(
    client: &Client,
    q: &cubecl::server::Handle,
    k: &cubecl::server::Handle,
    v: &cubecl::server::Handle,
    out: &cubecl::server::Handle,
    c: &Case,
) {
    unsafe {
        attn_causal_f16::launch_unchecked(
            client,
            CubeCount::Static((c.seq / 16) as u32, (c.heads / c.warps) as u32, 1),
            CubeDim::new_1d((c.warps * 32) as u32),
            BufferArg::from_raw_parts(q.clone(), c.heads * c.seq * c.d),
            BufferArg::from_raw_parts(k.clone(), c.seq * c.d),
            BufferArg::from_raw_parts(v.clone(), c.seq * c.d),
            BufferArg::from_raw_parts(out.clone(), c.heads * c.seq * c.d),
            c.seq,
            c.d,
            1.0f32 / (c.d as f32).sqrt(),
            c.warps,
            c.kv_tile,
        )
    };
}

fn parity(client: &Client, warps: usize, kv_tile: usize) -> Result<(), String> {
    let c = Case {
        heads: 4,
        seq: 64,
        d: 48,
        warps,
        kv_tile,
    };
    let hq32 = fill(c.heads * c.seq * c.d, 17);
    let hk32 = fill(c.seq * c.d, 19);
    let hv32 = fill(c.seq * c.d, 23);
    let hq = to16(&hq32);
    let hk = to16(&hk32);
    let hv = to16(&hv32);
    let q = upload_f16(client, &hq);
    let k = upload_f16(client, &hk);
    let v = upload_f16(client, &hv);
    let out = upload_f32(client, &vec![0.0f32; c.heads * c.seq * c.d]);
    launch(client, &q, &k, &v, &out, &c);
    sync(client)?;
    let got = f32::from_bytes(&client.read_one_unchecked(out)).to_vec();
    let want = cpu_attention_causal(
        &hq32,
        &hk32,
        &hv32,
        c.heads,
        c.seq,
        c.d,
        1.0f32 / (c.d as f32).sqrt(),
    );
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut mx = 0.0f32;
    for (g, w) in got.iter().zip(want.iter()) {
        num += ((g - w) as f64).powi(2);
        den += (*w as f64).powi(2);
        mx = mx.max((g - w).abs());
    }
    let tag = format!("w{}_kv{}", warps, kv_tile);
    line(&format!("parity_{}_rel_l2", tag), format!("{:.3e}", (num / den).sqrt()));
    line(&format!("parity_{}_max_abs", tag), format!("{:.3e}", mx));
    Ok(())
}

fn bench(client: &Client, c: &Case, iters: usize) -> Result<(), String> {
    let hq = to16(&fill(c.heads * c.seq * c.d, 31));
    let hk = to16(&fill(c.seq * c.d, 37));
    let hv = to16(&fill(c.seq * c.d, 41));
    let q = upload_f16(client, &hq);
    let k = upload_f16(client, &hk);
    let v = upload_f16(client, &hv);
    let out = upload_f32(client, &vec![0.0f32; c.heads * c.seq * c.d]);
    let t0 = Instant::now();
    launch(client, &q, &k, &v, &out, c);
    sync(client)?;
    let cold = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    for _ in 0..iters {
        launch(client, &q, &k, &v, &out, c);
    }
    sync(client)?;
    let ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    // causal forward: two matmuls over the lower triangle (j <= i)
    let flops = 2.0 * 2.0 * c.heads as f64 * (c.seq * (c.seq + 1) / 2) as f64 * c.d as f64;
    line(
        &format!("attn_w{}_kv{}_h{}_s{}", c.warps, c.kv_tile, c.heads, c.seq),
        format!(
            "{:.3} ms, {:.3} TFLOP/s, cold {:.1} ms",
            ms,
            flops / (ms * 1e-3) / 1e12,
            cold
        ),
    );
    Ok(())
}

fn main() {
    println!("GATE crate = cubecl-spike attention gate v2 (cubecl 0.11.4)");
    let device = Device::Cuda(CudaDevice { index: 0 });
    let client = device.client();
    let props = client.properties();
    line("device", &props.identity.name);
    line("fingerprint", &props.identity.fingerprint);
    line(
        "sm_count",
        props
            .hardware
            .num_streaming_multiprocessors
            .map(|v| v.to_string())
            .unwrap_or_else(|| "?".into()),
    );

    for (w, kv) in [(4usize, 64usize), (2usize, 64usize)] {
        if let Err(e) = parity(&client, w, kv) {
            line(&format!("parity_w{}_kv{}_error", w, kv), e);
        }
    }

    for (warps, kv_tile) in [(4usize, 64usize), (2usize, 64usize), (1usize, 64usize)] {
        let c = Case {
            heads: 16,
            seq: 4096,
            d: 48,
            warps,
            kv_tile,
        };
        if let Err(e) = bench(&client, &c, 5) {
            line(&format!("bench_w{}_kv{}_error", warps, kv_tile), e);
        }
    }
    line("status", "completed");
}
