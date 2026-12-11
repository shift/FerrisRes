//! Reuse redesign: two 16-row blocks per warp, so one K fragment feeds two MMA
//! operations and one V fragment feeds two, raising mma-per-fragment-load from
//! 0.43 (measured baseline) toward 1.5 without changing the instruction set.
//!
//! Shape: batch 1, seq 4096, 16 query heads, 1 KV head, head_dim 48, causal,
//! f16 in, f32 accumulate + out. One warp = 32 query rows of one head.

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

#[cube]
fn masked_score(score: f32, j: usize, q_row: usize, scale: f32, seq: usize) -> f32 {
    let mut s = score * scale;
    if j > q_row || j >= seq {
        s = -1.0e30f32;
    }
    s
}

#[cube(launch_unchecked)]
fn attn_reuse_f16(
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

    let q0 = CUBE_POS_X as usize * 32usize;
    let head = CUBE_POS_Y as usize * warps + warp;
    let qbase = (head * seq + q0) * d;
    let nsubs = kv_tile / 16usize;

    let mut sq = Shared::<[f16]>::new_aligned_slice(warps * 32usize * d, 16usize);
    let mut sk = Shared::<[f16]>::new_aligned_slice(kv_tile * d, 16usize);
    let mut sv = Shared::<[f16]>::new_aligned_slice(kv_tile * d, 16usize);
    let mut ss = Shared::<[f32]>::new_aligned_slice(warps * 32usize * kv_tile, 16usize);
    let mut sp = Shared::<[f16]>::new_aligned_slice(warps * 32usize * kv_tile, 16usize);
    let mut so = Shared::<[f32]>::new_aligned_slice(warps * 32usize * d, 16usize);
    let mut st = Shared::<[f32]>::new_aligned_slice(warps * 32usize * d, 16usize);
    let mut smax = Shared::<[f32]>::new_aligned_slice(warps * 32usize, 16usize);
    let mut smold = Shared::<[f32]>::new_aligned_slice(warps * 32usize, 16usize);
    let mut sl = Shared::<[f32]>::new_aligned_slice(warps * 32usize, 16usize);
    let mut sfac = Shared::<[f32]>::new_aligned_slice(warps * 32usize, 16usize);

    let wq = warp * 32usize * d;
    let ws = warp * 32usize * kv_tile;
    let row = warp * 32usize + lane;

    // Stage this warp's 32 Q rows, zero O, reset the online-softmax state.
    let mut i = lane;
    while i < 32usize * d {
        sq[wq + i] = q[qbase + i];
        so[wq + i] = 0.0f32;
        i += 32usize;
    }
    let mut r = lane;
    while r < 32usize {
        smax[warp * 32usize + r] = -1.0e20f32;
        smold[warp * 32usize + r] = -1.0e20f32;
        sl[warp * 32usize + r] = 0.0f32;
        sfac[warp * 32usize + r] = 1.0f32;
        r += 32usize;
    }

    // Q fragments: six, loaded once, reused by every KV tile.
    let mut qa00 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::RowMajor,
        )
    };
    let mut qa01 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::RowMajor,
        )
    };
    let mut qa02 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::RowMajor,
        )
    };
    let mut qa10 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::RowMajor,
        )
    };
    let mut qa11 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::RowMajor,
        )
    };
    let mut qa12 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::RowMajor,
        )
    };
    cmma::load(&mut qa00, &sq[wq..], d as u32);
    cmma::load(&mut qa01, &sq[wq + 16usize..], d as u32);
    cmma::load(&mut qa02, &sq[wq + 32usize..], d as u32);
    cmma::load(&mut qa10, &sq[wq + 16usize * d..], d as u32);
    cmma::load(&mut qa11, &sq[wq + 16usize * d + 16usize..], d as u32);
    cmma::load(&mut qa12, &sq[wq + 16usize * d + 32usize..], d as u32);
    sync_cube();

    let jend = q0 + 32usize;
    let mut j0 = 0usize;
    while j0 < jend {
        // ---- one K/V tile serves both row blocks and every warp's head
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

        // ---- S: one K fragment feeds two row blocks
        let mut ns = 0usize;
        while ns < nsubs {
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

            let mut acc0 = unsafe {
                cmma::Matrix::<f32>::uninitialized(
                    cmma::MatrixIdent::Accumulator,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::Undefined,
                )
            };
            cmma::fill(&mut acc0, 0.0f32);
            cmma::execute(&qa00, &b0, &acc0, &acc0);
            cmma::execute(&qa01, &b1, &acc0, &acc0);
            cmma::execute(&qa02, &b2, &acc0, &acc0);
            cmma::store(
                &mut ss[ws + ns * 16usize..],
                &acc0,
                kv_tile as u32,
                cmma::MatrixLayout::RowMajor,
            );

            let mut acc1 = unsafe {
                cmma::Matrix::<f32>::uninitialized(
                    cmma::MatrixIdent::Accumulator,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::Undefined,
                )
            };
            cmma::fill(&mut acc1, 0.0f32);
            cmma::execute(&qa10, &b0, &acc1, &acc1);
            cmma::execute(&qa11, &b1, &acc1, &acc1);
            cmma::execute(&qa12, &b2, &acc1, &acc1);
            cmma::store(
                &mut ss[ws + 16usize * kv_tile + ns * 16usize..],
                &acc1,
                kv_tile as u32,
                cmma::MatrixLayout::RowMajor,
            );
            ns += 1usize;
        }
        sync_cube();

        // ---- causal mask + online softmax, one lane per row (32 rows)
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
        sync_cube();

        // ---- O += P . V: one V fragment feeds two row blocks
        let mut o00 = unsafe {
            cmma::Matrix::<f32>::uninitialized(
                cmma::MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
            )
        };
        let mut o01 = unsafe {
            cmma::Matrix::<f32>::uninitialized(
                cmma::MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
            )
        };
        let mut o02 = unsafe {
            cmma::Matrix::<f32>::uninitialized(
                cmma::MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
            )
        };
        let mut o10 = unsafe {
            cmma::Matrix::<f32>::uninitialized(
                cmma::MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
            )
        };
        let mut o11 = unsafe {
            cmma::Matrix::<f32>::uninitialized(
                cmma::MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
            )
        };
        let mut o12 = unsafe {
            cmma::Matrix::<f32>::uninitialized(
                cmma::MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
            )
        };
        cmma::fill(&mut o00, 0.0f32);
        cmma::fill(&mut o01, 0.0f32);
        cmma::fill(&mut o02, 0.0f32);
        cmma::fill(&mut o10, 0.0f32);
        cmma::fill(&mut o11, 0.0f32);
        cmma::fill(&mut o12, 0.0f32);

        let mut ns = 0usize;
        while ns < nsubs {
            let mut pa0 = unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    cmma::MatrixIdent::A,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::RowMajor,
                )
            };
            let mut pa1 = unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    cmma::MatrixIdent::A,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::RowMajor,
                )
            };
            cmma::load(&mut pa0, &sp[ws + ns * 16usize..], kv_tile as u32);
            cmma::load(
                &mut pa1,
                &sp[ws + 16usize * kv_tile + ns * 16usize..],
                kv_tile as u32,
            );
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
            cmma::execute(&pa0, &vb0, &o00, &o00);
            cmma::execute(&pa0, &vb1, &o01, &o01);
            cmma::execute(&pa0, &vb2, &o02, &o02);
            cmma::execute(&pa1, &vb0, &o10, &o10);
            cmma::execute(&pa1, &vb1, &o11, &o11);
            cmma::execute(&pa1, &vb2, &o12, &o12);
            ns += 1usize;
        }
        let wt = warp * 32usize * d;
        cmma::store(&mut st[wt..], &o00, d as u32, cmma::MatrixLayout::RowMajor);
        cmma::store(&mut st[wt + 16usize..], &o01, d as u32, cmma::MatrixLayout::RowMajor);
        cmma::store(&mut st[wt + 32usize..], &o02, d as u32, cmma::MatrixLayout::RowMajor);
        cmma::store(
            &mut st[wt + 16usize * d..],
            &o10,
            d as u32,
            cmma::MatrixLayout::RowMajor,
        );
        cmma::store(
            &mut st[wt + 16usize * d + 16usize..],
            &o11,
            d as u32,
            cmma::MatrixLayout::RowMajor,
        );
        cmma::store(
            &mut st[wt + 16usize * d + 32usize..],
            &o12,
            d as u32,
            cmma::MatrixLayout::RowMajor,
        );
        sync_cube();

        let mut i = lane;
        while i < 32usize * d {
            so[wq + i] = so[wq + i] * sfac[warp * 32usize + i / d] + st[wt + i];
            i += 32usize;
        }
        sync_cube();
        j0 += kv_tile;
    }

    let mut i = lane;
    while i < 32usize * d {
        let gq = q0 + i / d;
        if gq < seq {
            out[(head * seq + gq) * d + (i % d)] = so[wq + i] / sl[warp * 32usize + i / d];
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
        attn_reuse_f16::launch_unchecked(
            client,
            CubeCount::Static((c.seq / 32) as u32, (c.heads / c.warps) as u32, 1),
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
    let q = upload_f16(client, &to16(&hq32));
    let k = upload_f16(client, &to16(&hk32));
    let v = upload_f16(client, &to16(&hv32));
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
    let q = upload_f16(client, &to16(&fill(c.heads * c.seq * c.d, 31)));
    let k = upload_f16(client, &to16(&fill(c.seq * c.d, 37)));
    let v = upload_f16(client, &to16(&fill(c.seq * c.d, 41)));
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
    let flops = 2.0 * 2.0 * c.heads as f64 * (c.seq * (c.seq + 1) / 2) as f64 * c.d as f64;
    line(
        &format!("attn_reuse_w{}_kv{}_h{}_s{}", c.warps, c.kv_tile, c.heads, c.seq),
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
    println!("GATE crate = cubecl-spike attention reuse kernel (cubecl 0.11.4)");
    let device = Device::Cuda(CudaDevice { index: 0 });
    let client = device.client();
    let props = client.properties();
    line("device", &props.identity.name);
    line("fingerprint", &props.identity.fingerprint);

    for (w, kv) in [(2usize, 16usize), (2usize, 32usize)] {
        if let Err(e) = parity(&client, w, kv) {
            line(&format!("parity_w{}_kv{}_error", w, kv), e);
        }
    }
    for (warps, kv_tile) in [(2usize, 16usize), (2usize, 32usize), (4usize, 16usize)] {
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
