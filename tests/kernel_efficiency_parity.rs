//! Kernel-level parity at the shapes the Small model actually runs.
//!
//! `gpu_train_parity` is the whole-graph CPU oracle; this file isolates the
//! three kernels the efficiency work touched so a regression names the kernel
//! instead of the step:
//!
//! * causal attention forward and backward at seq 1024, 16 heads, head_dim 48
//!   (the real Small attention) against a CPU reference,
//! * the tied LM head (`hidden · embed^T`) and both of its gradients against a
//!   CPU matmul, including the transposed layouts the SGEMM must respect,
//! * the 4x4-blocked SGEMM against the 2x2 kernel it replaced on the shapes
//!   the training products have.
//!
//! Both GPU conformance tests are `#[ignore]` because they need a Vulkan/WGPU
//! adapter, like the other GPU tests here:
//!
//! ```text
//! cargo test --release --test kernel_efficiency_parity -- --ignored --nocapture
//! ```

use std::sync::Arc;

use ferrisres::autodiff::gpu_ops::TrainOps;
use ferrisres::compute::kernels::sgemm::SgemmOp;
use ferrisres::compute::kernels::sgemm4::Sgemm4Op;
use ferrisres::compute::pipeline::WgpuCompute;
use ferrisres::compute::GpuBuffer;

fn setup() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    match pollster::block_on(WgpuCompute::new()) {
        Ok(compute) => Some((
            Arc::new(compute.device().clone()),
            Arc::new(compute.queue().clone()),
        )),
        Err(e) => {
            eprintln!("skipped: no adapter ({e})");
            None
        }
    }
}

fn values(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let unit = (state >> 8) as f32 / (1u32 << 24) as f32;
            unit * 2.0 - 1.0
        })
        .collect()
}

fn buf(device: &wgpu::Device, queue: &wgpu::Queue, data: &[f32]) -> GpuBuffer {
    GpuBuffer::new_device_local(device, queue, bytemuck::cast_slice(data), Some("parity"))
        .expect("buffer")
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, b: &GpuBuffer, len: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; len * 4];
    b.read(device, queue, &mut bytes).expect("read");
    bytemuck::cast_slice(&bytes).to_vec()
}

/// `||got - want|| / ||want||`, the relative measure used by the gradient gate.
fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (g, w) in got.iter().zip(want.iter()) {
        num += ((*g - *w) as f64).powi(2);
        den += (*w as f64).powi(2);
    }
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

/// CPU reference for causal attention, scale 1, pre-expanded K/V.
fn attention_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dout: &[f32],
    seq: usize,
    heads: usize,
    head_dim: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let q_dim = heads * head_dim;
    let mut out = vec![0.0f32; seq * q_dim];
    let mut dq = vec![0.0f32; seq * q_dim];
    let mut dk = vec![0.0f32; seq * q_dim];
    let mut dv = vec![0.0f32; seq * q_dim];
    let scratch = heads * seq * seq;
    let mut probs = vec![0.0f32; scratch];
    let mut ds = vec![0.0f32; scratch];
    let mut dp = vec![0.0f32; seq];
    for h in 0..heads {
        for t in 0..seq {
            let base = (t * heads + h) * head_dim;
            let row = (h * seq + t) * seq;
            let mut mx = f32::NEG_INFINITY;
            for s in 0..=t {
                let kb = (s * heads + h) * head_dim;
                let dot: f32 = (0..head_dim).map(|d| q[base + d] * k[kb + d]).sum();
                probs[row + s] = dot;
                mx = mx.max(dot);
            }
            let mut sum = 0.0f32;
            for s in 0..=t {
                let e = (probs[row + s] - mx).exp();
                probs[row + s] = e;
                sum += e;
            }
            for s in 0..=t {
                probs[row + s] /= sum;
            }
            for d in 0..head_dim {
                out[base + d] = (0..=t)
                    .map(|s| probs[row + s] * v[(s * heads + h) * head_dim + d])
                    .sum();
            }
            for s in 0..=t {
                let kb = (s * heads + h) * head_dim;
                dp[s] = (0..head_dim).map(|d| dout[base + d] * v[kb + d]).sum();
            }
            let weighted: f32 = (0..=t).map(|s| probs[row + s] * dp[s]).sum();
            for s in 0..=t {
                let kb = (s * heads + h) * head_dim;
                ds[row + s] = probs[row + s] * (dp[s] - weighted);
            }
            for d in 0..head_dim {
                dq[base + d] += (0..=t)
                    .map(|s| ds[row + s] * k[(s * heads + h) * head_dim + d])
                    .sum::<f32>();
            }
            for s in 0..=t {
                let kb = (s * heads + h) * head_dim;
                for d in 0..head_dim {
                    dk[kb + d] += ds[row + s] * q[base + d];
                    dv[kb + d] += probs[row + s] * dout[base + d];
                }
            }
        }
    }
    (out, dq, dk, dv, probs, ds)
}

#[test]
#[ignore = "needs a Vulkan/WGPU device"]
fn attention_real_shape_matches_cpu() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let ops = TrainOps::new(Arc::clone(&device), Arc::clone(&queue));
    // The real Small attention: seq 1024, 16 query heads, head_dim 48, one KV
    // head expanded on the host, scale 1.
    let (seq, heads, head_dim) = (1024usize, 16usize, 48usize);
    let dim = seq * heads * head_dim;
    let q = values(dim, 71);
    let k = values(dim, 72);
    let v = values(dim, 73);
    let dout = values(dim, 74);
    let scale = 1.0f32;

    let qb = buf(&device, &queue, &q);
    let kb = buf(&device, &queue, &k);
    let vb = buf(&device, &queue, &v);
    let doutb = buf(&device, &queue, &dout);
    let outb = GpuBuffer::zeros(&device, &queue, dim * 4, Some("out")).unwrap();
    let dqb = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dq")).unwrap();
    let dkb = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dk")).unwrap();
    let dvb = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dv")).unwrap();
    let scratch = heads * seq * seq * 4;
    let probsb = GpuBuffer::zeros(&device, &queue, scratch, Some("p")).unwrap();
    let dsb = GpuBuffer::zeros(&device, &queue, scratch, Some("ds")).unwrap();

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    ops.attention_forward(
        &mut enc,
        &qb,
        &kb,
        &vb,
        &outb,
        seq as u32,
        heads as u32,
        head_dim as u32,
        scale,
    )
    .unwrap();
    ops.attention_backward(
        &mut enc,
        &doutb,
        &qb,
        &kb,
        &vb,
        &dqb,
        &dkb,
        &dvb,
        &probsb,
        &dsb,
        seq as u32,
        heads as u32,
        head_dim as u32,
        scale,
    )
    .unwrap();
    queue.submit([enc.finish()]);
    device.poll(wgpu::PollType::wait_indefinitely()).ok();

    let (out, dq, dk, dv, probs, ds) = attention_ref(&q, &k, &v, &dout, seq, heads, head_dim);
    let fwd = rel_err(&read(&device, &queue, &outb, dim), &out);
    let e_dq = rel_err(&read(&device, &queue, &dqb, dim), &dq);
    let e_dk = rel_err(&read(&device, &queue, &dkb, dim), &dk);
    let e_dv = rel_err(&read(&device, &queue, &dvb, dim), &dv);
    let got_p = read(&device, &queue, &probsb, heads * seq * seq);
    let got_ds = read(&device, &queue, &dsb, heads * seq * seq);
    let e_p = rel_err(&got_p, &probs);
    let e_ds = rel_err(&got_ds, &ds);
    eprintln!(
        "attention seq={seq} heads={heads} head_dim={head_dim}: fwd={fwd:.2e} dq={e_dq:.2e} dk={e_dk:.2e} dv={e_dv:.2e} probs={e_p:.2e} ds={e_ds:.2e}"
    );
    // Relative L2. The GPU sums the softmax denominator in a different order
    // than the CPU (tile reductions), so this is not bit-exact by design.
    for (name, e) in [("fwd", fwd), ("dq", e_dq), ("dk", e_dk), ("dv", e_dv)] {
        assert!(e < 1e-5, "{name} relative L2 {e:.3e} exceeds 1e-5");
    }
}

/// The tied head and its two gradients. `embed` is stored `[vocab, hidden]`;
/// the forward product is therefore NT, `dh` is NN and `dembed` is TN. A
/// transposed index in any of the three shows up as a large relative error
/// here, which is what this test exists to catch.
#[test]
#[ignore = "needs a Vulkan/WGPU device"]
fn tied_head_and_gradients_match_cpu() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let ops = TrainOps::new(Arc::clone(&device), Arc::clone(&queue));
    let (m, k, n) = (64usize, 768usize, 1024usize);
    let hidden = values(m * k, 81);
    let embed = values(n * k, 82);
    let dlogits = values(m * n, 83);

    // CPU: logits = hidden · embed^T; dh = dlogits · embed; dembed = dlogits^T · hidden
    let mut logits = vec![0.0f32; m * n];
    let mut dh = vec![0.0f32; m * k];
    let mut dembed = vec![0.0f32; n * k];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += hidden[r * k + i] * embed[c * k + i];
            }
            logits[r * n + c] = acc;
        }
    }
    for r in 0..m {
        for c in 0..k {
            let mut acc = 0.0f32;
            for j in 0..n {
                acc += dlogits[r * n + j] * embed[j * k + c];
            }
            dh[r * k + c] = acc;
        }
    }
    for r in 0..n {
        for c in 0..k {
            let mut acc = 0.0f32;
            for i in 0..m {
                acc += dlogits[i * n + r] * hidden[i * k + c];
            }
            dembed[r * k + c] = acc;
        }
    }

    let hb = buf(&device, &queue, &hidden);
    let eb = buf(&device, &queue, &embed);
    let db = buf(&device, &queue, &dlogits);
    let logitsb = GpuBuffer::zeros(&device, &queue, m * n * 4, Some("logits")).unwrap();
    let dhb = GpuBuffer::zeros(&device, &queue, m * k * 4, Some("dh")).unwrap();
    let dembedb = GpuBuffer::zeros(&device, &queue, n * k * 4, Some("dembed")).unwrap();

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    ops.tied_head_forward(&mut enc, &hb, &eb, &logitsb, m as u32, k as u32, n as u32)
        .unwrap();
    ops.tied_head_backward(
        &mut enc, &db, &eb, &hb, &dhb, &dembedb, m as u32, k as u32, n as u32,
    )
    .unwrap();
    queue.submit([enc.finish()]);
    device.poll(wgpu::PollType::wait_indefinitely()).ok();

    let e_logits = rel_err(&read(&device, &queue, &logitsb, m * n), &logits);
    let e_dh = rel_err(&read(&device, &queue, &dhb, m * k), &dh);
    let e_dembed = rel_err(&read(&device, &queue, &dembedb, n * k), &dembed);
    eprintln!("tied head {m}x{k}x{n}: logits={e_logits:.2e} dh={e_dh:.2e} dembed={e_dembed:.2e}");
    assert!(e_logits < 1e-5, "logits relative L2 {e_logits:.3e}");
    // dh and dembed sum n (1024) terms; the blocked kernel reduces in a
    // different order, so allow the same 1e-5 relative bound.
    assert!(e_dh < 1e-5, "dh relative L2 {e_dh:.3e}");
    assert!(e_dembed < 1e-5, "dembed relative L2 {e_dembed:.3e}");
}

/// The blocked GEMM against the 2x2 kernel on the training products' shapes.
#[test]
#[ignore = "needs a Vulkan/WGPU device"]
fn blocked_sgemm_matches_2x2_on_training_shapes() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let old = SgemmOp::new(&device, &queue).expect("2x2 sgemm");
    let new = Sgemm4Op::new(&device, &queue).expect("4x4 sgemm");
    // (m, k, n): attention projections at seq 512, the SwiGLU products, and
    // the vocab projection.
    for (m, k, n) in [
        (512u32, 768u32, 768u32),
        (512, 768, 2048),
        (512, 2048, 768),
        (512, 768, 32768),
        (768, 512, 2048),
    ] {
        for product in ["nn", "nt", "tn"] {
            let (rows, cols) = match product {
                "tn" => (k, n),
                _ => (m, n),
            };
            let a = values((m * k) as usize, 91 + m);
            let b = values((k * n) as usize, 92 + n);
            let a_g = buf(&device, &queue, &a);
            let b_g = buf(&device, &queue, &b);
            let old_c =
                GpuBuffer::zeros(&device, &queue, (rows * cols * 4) as usize, Some("c")).unwrap();
            let new_c =
                GpuBuffer::zeros(&device, &queue, (rows * cols * 4) as usize, Some("c")).unwrap();
            let mut enc =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            match product {
                "nn" => {
                    old.dispatch_nn(&mut enc, &a_g, &b_g, &old_c, m, k, n)
                        .unwrap();
                    new.dispatch_nn(&mut enc, &a_g, &b_g, &new_c, m, k, n)
                        .unwrap();
                }
                "nt" => {
                    old.dispatch_nt(&mut enc, &a_g, &b_g, &old_c, m, k, n)
                        .unwrap();
                    new.dispatch_nt(&mut enc, &a_g, &b_g, &new_c, m, k, n)
                        .unwrap();
                }
                _ => {
                    old.dispatch_tn(&mut enc, &a_g, &b_g, &old_c, m, k, n)
                        .unwrap();
                    new.dispatch_tn(&mut enc, &a_g, &b_g, &new_c, m, k, n)
                        .unwrap();
                }
            }
            queue.submit([enc.finish()]);
            device.poll(wgpu::PollType::wait_indefinitely()).ok();
            let len = (rows * cols) as usize;
            let want = read(&device, &queue, &old_c, len);
            let got = read(&device, &queue, &new_c, len);
            let e = rel_err(&got, &want);
            eprintln!("sgemm {product} {m}x{k}x{n}: rel={e:.2e}");
            assert!(e < 1e-5, "{product} {m}x{k}x{n} relative L2 {e:.3e}");
        }
    }
}

/// CPU reference for causal attention forward plus the `[heads, seq]`
/// logsumexp written by the tiled kernel.
fn attention_forward_lse_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut out = vec![0.0f32; seq * heads * head_dim];
    let mut lse = vec![0.0f32; heads * seq];
    for h in 0..heads {
        for t in 0..seq {
            let base = (t * heads + h) * head_dim;
            let mut score = vec![0.0f32; t + 1];
            let mut mx = f32::NEG_INFINITY;
            for s in 0..=t {
                let kb = (s * heads + h) * head_dim;
                let dot: f32 = (0..head_dim).map(|d| q[base + d] * k[kb + d]).sum();
                score[s] = dot * scale;
                mx = mx.max(score[s]);
            }
            let mut sum = 0.0f32;
            for s in score.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            lse[h * seq + t] = mx + sum.ln();
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for s in 0..=t {
                    acc += (score[s] / sum) * v[(s * heads + h) * head_dim + d];
                }
                out[base + d] = acc;
            }
        }
    }
    (out, lse)
}

/// Opt into the tiled kernels for the tests in this binary: they are off by
/// default, and these tests exercise the shape/device gates on top of that.
fn enable_tiled_for_test() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| std::env::set_var("FERRISRES_ATTN_TILED", "1"));
}

#[test]
#[ignore = "needs a Vulkan/WGPU device"]
fn attention_tiled_forward_matches_row_kernel_and_cpu() {
    enable_tiled_for_test();
    let Some((device, queue)) = setup() else {
        return;
    };
    let ops = TrainOps::new(Arc::clone(&device), Arc::clone(&queue));

    // Stage 1 gate: tiled vs current row kernel at the real shape, seq 1024,
    // 16 heads, head_dim 48, relative L2 <= 1e-6.
    {
        let (seq, heads, head_dim) = (1024usize, 16usize, 48usize);
        let dim = seq * heads * head_dim;
        let q = values(dim, 71);
        let k = values(dim, 72);
        let v = values(dim, 73);
        let qb = buf(&device, &queue, &q);
        let kb = buf(&device, &queue, &k);
        let vb = buf(&device, &queue, &v);
        let tiled = GpuBuffer::zeros(&device, &queue, dim * 4, Some("tiled")).unwrap();
        let row = GpuBuffer::zeros(&device, &queue, dim * 4, Some("row")).unwrap();
        let lse = GpuBuffer::zeros(&device, &queue, heads * seq * 4, Some("lse")).unwrap();

        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let ran = ops
            .attention_forward_block_lse(
                &mut enc,
                &qb,
                &kb,
                &vb,
                &tiled,
                &lse,
                seq as u32,
                heads as u32,
                head_dim as u32,
                1.0,
                0,
            )
            .unwrap();
        ops.attention_forward_block_row(
            &mut enc,
            &qb,
            &kb,
            &vb,
            &row,
            seq as u32,
            heads as u32,
            head_dim as u32,
            1.0,
            0,
        )
        .unwrap();
        queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).ok();
        if !ran {
            eprintln!("skipped tiled-vs-row: adapter lacks SUBGROUP or 32 KiB workgroup storage");
            return;
        }
        let got_tiled = read(&device, &queue, &tiled, dim);
        let got_row = read(&device, &queue, &row, dim);
        let e = rel_err(&got_tiled, &got_row);
        eprintln!("tiled vs row seq={seq} heads={heads} d={head_dim}: rel_l2={e:.3e}");
        assert!(e <= 1e-6, "tiled vs row rel L2 {e:.3e} exceeds 1e-6");
    }

    // CPU oracle at the small sequence lengths the unit tests use.
    for seq in [1usize, 2, 17, 64, 128] {
        let (heads, head_dim) = (2usize, 48usize);
        let dim = seq * heads * head_dim;
        let q = values(dim, 101 + seq as u32);
        let k = values(dim, 201 + seq as u32);
        let v = values(dim, 301 + seq as u32);
        let qb = buf(&device, &queue, &q);
        let kb = buf(&device, &queue, &k);
        let vb = buf(&device, &queue, &v);
        let out = GpuBuffer::zeros(&device, &queue, dim * 4, Some("out")).unwrap();
        let lse = GpuBuffer::zeros(&device, &queue, heads * seq * 4, Some("lse")).unwrap();
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let ran = ops
            .attention_forward_block_lse(
                &mut enc,
                &qb,
                &kb,
                &vb,
                &out,
                &lse,
                seq as u32,
                heads as u32,
                head_dim as u32,
                scale,
                0,
            )
            .unwrap();
        queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).ok();
        if !ran {
            eprintln!("skipped tiled CPU oracle: adapter lacks the tiled gate");
            return;
        }
        let (want_out, want_lse) =
            attention_forward_lse_ref(&q, &k, &v, seq, heads, head_dim, scale);
        let got_out = read(&device, &queue, &out, dim);
        let got_lse = read(&device, &queue, &lse, heads * seq);
        let e_out = rel_err(&got_out, &want_out);
        let e_lse = rel_err(&got_lse, &want_lse);
        eprintln!(
            "tiled CPU seq={seq} heads={heads} d={head_dim}: out_rel={e_out:.3e} lse_rel={e_lse:.3e}"
        );
        assert!(e_out <= 1e-5, "seq {seq}: output rel L2 {e_out:.3e}");
        assert!(e_lse <= 1e-5, "seq {seq}: lse rel L2 {e_lse:.3e}");
    }
}

#[test]
#[ignore = "needs a Vulkan/WGPU device"]
fn attention_tiled_forward_boundary_rows_and_block_mask() {
    enable_tiled_for_test();
    let Some((device, queue)) = setup() else {
        return;
    };
    let ops = TrainOps::new(Arc::clone(&device), Arc::clone(&queue));

    // Explicit masked-tile boundary rows, including the last row of seq 4096.
    {
        let (seq, heads, head_dim) = (4096usize, 16usize, 48usize);
        let dim = seq * heads * head_dim;
        let q = values(dim, 411);
        let k = values(dim, 412);
        let v = values(dim, 413);
        let qb = buf(&device, &queue, &q);
        let kb = buf(&device, &queue, &k);
        let vb = buf(&device, &queue, &v);
        let tiled = GpuBuffer::zeros(&device, &queue, dim * 4, Some("tiled")).unwrap();
        let row = GpuBuffer::zeros(&device, &queue, dim * 4, Some("row")).unwrap();
        let lse = GpuBuffer::zeros(&device, &queue, heads * seq * 4, Some("lse")).unwrap();
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let ran = ops
            .attention_forward_block_lse(
                &mut enc,
                &qb,
                &kb,
                &vb,
                &tiled,
                &lse,
                seq as u32,
                heads as u32,
                head_dim as u32,
                1.0,
                0,
            )
            .unwrap();
        ops.attention_forward_block_row(
            &mut enc,
            &qb,
            &kb,
            &vb,
            &row,
            seq as u32,
            heads as u32,
            head_dim as u32,
            1.0,
            0,
        )
        .unwrap();
        queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).ok();
        if !ran {
            eprintln!("skipped tiled boundary rows: adapter lacks the tiled gate");
        } else {
            let got_tiled = read(&device, &queue, &tiled, dim);
            let got_row = read(&device, &queue, &row, dim);
            for t in [15usize, 16, 63, 64, 4095] {
                let mut a = Vec::new();
                let mut b = Vec::new();
                for h in 0..heads {
                    let base = (t * heads + h) * head_dim;
                    a.extend_from_slice(&got_tiled[base..base + head_dim]);
                    b.extend_from_slice(&got_row[base..base + head_dim]);
                }
                let e = rel_err(&a, &b);
                eprintln!("tiled boundary t={t}: rel_l2={e:.3e}");
                assert!(e <= 1e-6, "boundary t={t}: rel L2 {e:.3e}");
            }
        }
    }

    // block_size > 0 (RiRoPE) must stay on the row kernel: the tiled dispatch
    // returns false and must not touch the lse buffer.
    {
        let (seq, heads, head_dim) = (64usize, 2usize, 48usize);
        let dim = seq * heads * head_dim;
        let q = values(dim, 511);
        let k = values(dim, 512);
        let v = values(dim, 513);
        let qb = buf(&device, &queue, &q);
        let kb = buf(&device, &queue, &k);
        let vb = buf(&device, &queue, &v);
        let got = GpuBuffer::zeros(&device, &queue, dim * 4, Some("got")).unwrap();
        let row = GpuBuffer::zeros(&device, &queue, dim * 4, Some("row")).unwrap();
        let sentinel = vec![1234.5f32; heads * seq];
        let lse = buf(&device, &queue, &sentinel);
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let ran = ops
            .attention_forward_block_lse(
                &mut enc,
                &qb,
                &kb,
                &vb,
                &got,
                &lse,
                seq as u32,
                heads as u32,
                head_dim as u32,
                1.0,
                8,
            )
            .unwrap();
        ops.attention_forward_block_row(
            &mut enc,
            &qb,
            &kb,
            &vb,
            &row,
            seq as u32,
            heads as u32,
            head_dim as u32,
            1.0,
            8,
        )
        .unwrap();
        queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).ok();
        assert!(!ran, "block_size=8 must not select the tiled kernel");
        let e = rel_err(
            &read(&device, &queue, &got, dim),
            &read(&device, &queue, &row, dim),
        );
        assert!(e <= 1e-6, "block-local row path mismatch {e:.3e}");
        let got_lse = read(&device, &queue, &lse, heads * seq);
        assert_eq!(got_lse, sentinel, "row fallback must not write lse");
    }
}

/// Forward attention writing `[heads, seq]`, using the tiled path when eligible.
fn gpu_forward_lse(
    ops: &TrainOps,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    qb: &GpuBuffer,
    kb: &GpuBuffer,
    vb: &GpuBuffer,
    seq: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
    block_size: u32,
) -> (GpuBuffer, GpuBuffer, bool) {
    let dim = seq * heads * head_dim;
    let out = GpuBuffer::zeros(device, queue, dim * 4, Some("attn_out")).unwrap();
    let lse = GpuBuffer::zeros(device, queue, heads * seq * 4, Some("attn_lse")).unwrap();
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let ran = ops
        .attention_forward_block_lse(
            &mut enc,
            qb,
            kb,
            vb,
            &out,
            &lse,
            seq as u32,
            heads as u32,
            head_dim as u32,
            scale,
            block_size,
        )
        .unwrap();
    queue.submit([enc.finish()]);
    device.poll(wgpu::PollType::wait_indefinitely()).ok();
    (out, lse, ran)
}

/// Run either the row backward (`attention_backward_block`) or the new tiled
/// entry point, returning dq/dk/dv plus the local head-chunk `probs`/`ds`
/// scratch and whether the tiled path ran.
#[allow(clippy::too_many_arguments)]
fn gpu_backward(
    ops: &TrainOps,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    qb: &GpuBuffer,
    kb: &GpuBuffer,
    vb: &GpuBuffer,
    doutb: &GpuBuffer,
    outb: &GpuBuffer,
    lse: Option<&GpuBuffer>,
    seq: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
    block_size: u32,
    head_chunk: u32,
    use_tiled: bool,
    scratch_sentinel: Option<f32>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, bool) {
    let dim = seq * heads * head_dim;
    let scratch = head_chunk as usize * seq * seq;
    let dq = GpuBuffer::zeros(device, queue, dim * 4, Some("dq")).unwrap();
    let dk = GpuBuffer::zeros(device, queue, dim * 4, Some("dk")).unwrap();
    let dv = GpuBuffer::zeros(device, queue, dim * 4, Some("dv")).unwrap();
    let (probs, ds) = match scratch_sentinel {
        Some(v) => (
            buf(device, queue, &vec![v; scratch]),
            buf(device, queue, &vec![v; scratch]),
        ),
        None => (
            GpuBuffer::zeros(device, queue, scratch * 4, Some("probs")).unwrap(),
            GpuBuffer::zeros(device, queue, scratch * 4, Some("ds")).unwrap(),
        ),
    };
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let ran = if use_tiled {
        ops.attention_backward_block_tiled(
            &mut enc,
            doutb,
            qb,
            kb,
            vb,
            outb,
            lse,
            &dq,
            &dk,
            &dv,
            &probs,
            &ds,
            seq as u32,
            heads as u32,
            head_dim as u32,
            scale,
            block_size,
            head_chunk,
        )
        .unwrap()
    } else {
        ops.attention_backward_block(
            &mut enc,
            doutb,
            qb,
            kb,
            vb,
            &dq,
            &dk,
            &dv,
            &probs,
            &ds,
            seq as u32,
            heads as u32,
            head_dim as u32,
            scale,
            block_size,
            head_chunk,
        )
        .unwrap();
        false
    };
    queue.submit([enc.finish()]);
    device.poll(wgpu::PollType::wait_indefinitely()).ok();
    (
        read(device, queue, &dq, dim),
        read(device, queue, &dk, dim),
        read(device, queue, &dv, dim),
        read(device, queue, &probs, scratch),
        read(device, queue, &ds, scratch),
        ran,
    )
}

/// CPU oracle for scaled attention gradients: returns `(dq, dk, dv, probs,
/// ds)` in the same layouts the kernels write, including the scale factor on
/// dQ/dK that the reference model sets to 1.
#[allow(clippy::too_many_arguments)]
fn attention_grads_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dout: &[f32],
    seq: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let q_dim = heads * head_dim;
    let mut dq = vec![0.0f32; seq * q_dim];
    let mut dk = vec![0.0f32; seq * q_dim];
    let mut dv = vec![0.0f32; seq * q_dim];
    let scratch = heads * seq * seq;
    let mut probs = vec![0.0f32; scratch];
    let mut ds = vec![0.0f32; scratch];
    let mut dp = vec![0.0f32; seq];
    for h in 0..heads {
        for t in 0..seq {
            let base = (t * heads + h) * head_dim;
            let row = (h * seq + t) * seq;
            let mut mx = f32::NEG_INFINITY;
            for s in 0..=t {
                let kb = (s * heads + h) * head_dim;
                let dot: f32 = (0..head_dim).map(|d| q[base + d] * k[kb + d]).sum();
                let score = dot * scale;
                probs[row + s] = score;
                mx = mx.max(score);
            }
            let mut sum = 0.0f32;
            for s in 0..=t {
                let e = (probs[row + s] - mx).exp();
                probs[row + s] = e;
                sum += e;
            }
            for s in 0..=t {
                probs[row + s] /= sum;
            }
            for s in 0..=t {
                let kb = (s * heads + h) * head_dim;
                dp[s] = (0..head_dim).map(|d| dout[base + d] * v[kb + d]).sum();
            }
            let weighted: f32 = (0..=t).map(|s| probs[row + s] * dp[s]).sum();
            for s in 0..=t {
                ds[row + s] = probs[row + s] * (dp[s] - weighted);
            }
            for d in 0..head_dim {
                dq[base + d] += (0..=t)
                    .map(|s| ds[row + s] * scale * k[(s * heads + h) * head_dim + d])
                    .sum::<f32>();
            }
            for s in 0..=t {
                let kb = (s * heads + h) * head_dim;
                for d in 0..head_dim {
                    dk[kb + d] += ds[row + s] * scale * q[base + d];
                    dv[kb + d] += probs[row + s] * dout[base + d];
                }
            }
        }
    }
    (dq, dk, dv, probs, ds)
}

#[test]
#[ignore = "needs a Vulkan/WGPU device"]
fn attention_tiled_backward_matches_row_and_cpu() {
    enable_tiled_for_test();
    let Some((device, queue)) = setup() else {
        return;
    };
    let ops = TrainOps::new(Arc::clone(&device), Arc::clone(&queue));

    // Stage 2/3 gate: tiled backward-A + tiled backward-B (dK/dV) vs the old
    // row path on the real shape, seq 1024, 16 heads, head_dim 48.
    // head_chunk=1 keeps the probs/ds scratch at 4 MiB each.
    {
        let (seq, heads, head_dim) = (1024usize, 16usize, 48usize);
        let dim = seq * heads * head_dim;
        let scale = 1.0f32;
        let q = values(dim, 71);
        let k = values(dim, 72);
        let v = values(dim, 73);
        let dout = values(dim, 74);
        let qb = buf(&device, &queue, &q);
        let kb = buf(&device, &queue, &k);
        let vb = buf(&device, &queue, &v);
        let doutb = buf(&device, &queue, &dout);
        let (outb, lseb, fwd_ran) = gpu_forward_lse(
            &ops, &device, &queue, &qb, &kb, &vb, seq, heads, head_dim, scale, 0,
        );
        if !fwd_ran {
            eprintln!("skipped tiled backward vs row: adapter lacks the tiled gate");
            return;
        }
        let (rdq, rdk, rdv, _, _, _) = gpu_backward(
            &ops,
            &device,
            &queue,
            &qb,
            &kb,
            &vb,
            &doutb,
            &outb,
            Some(&lseb),
            seq,
            heads,
            head_dim,
            scale,
            0,
            1,
            false,
            None,
        );
        let (tdq, tdk, tdv, _, _, ran) = gpu_backward(
            &ops,
            &device,
            &queue,
            &qb,
            &kb,
            &vb,
            &doutb,
            &outb,
            Some(&lseb),
            seq,
            heads,
            head_dim,
            scale,
            0,
            1,
            true,
            None,
        );
        assert!(
            ran,
            "tiled backward must select the tiled kernel at seq 1024 d 48"
        );
        let e_dq = rel_err(&tdq, &rdq);
        let e_dk = rel_err(&tdk, &rdk);
        let e_dv = rel_err(&tdv, &rdv);
        eprintln!(
            "tiled vs row backward seq={seq} heads={heads} d={head_dim}: \
             dq={e_dq:.3e} dk={e_dk:.3e} dv={e_dv:.3e}"
        );
        assert!(e_dq <= 1e-5, "tiled dq vs row {e_dq:.3e} exceeds 1e-5");
        assert!(e_dk <= 1e-5, "tiled dk vs row {e_dk:.3e} exceeds 1e-5");
        assert!(e_dv <= 1e-5, "tiled dv vs row {e_dv:.3e} exceeds 1e-5");
    }

    // CPU oracle at the unit-test sequence lengths, with scales other than 1
    // so the scale factor on dQ/dK is exercised.
    for seq in [1usize, 2, 17, 64, 128] {
        let (heads, head_dim) = (2usize, 48usize);
        let dim = seq * heads * head_dim;
        let scale = if seq == 64 {
            1.0f32
        } else {
            1.0 / (head_dim as f32).sqrt()
        };
        let q = values(dim, 101 + seq as u32);
        let k = values(dim, 201 + seq as u32);
        let v = values(dim, 301 + seq as u32);
        let dout = values(dim, 401 + seq as u32);
        let qb = buf(&device, &queue, &q);
        let kb = buf(&device, &queue, &k);
        let vb = buf(&device, &queue, &v);
        let doutb = buf(&device, &queue, &dout);
        let (outb, lseb, ran_fwd) = gpu_forward_lse(
            &ops, &device, &queue, &qb, &kb, &vb, seq, heads, head_dim, scale, 0,
        );
        if !ran_fwd {
            eprintln!("skipped tiled backward CPU oracle: adapter lacks the tiled gate");
            return;
        }
        let (dq, dk, dv, probs, ds, ran) = gpu_backward(
            &ops,
            &device,
            &queue,
            &qb,
            &kb,
            &vb,
            &doutb,
            &outb,
            Some(&lseb),
            seq,
            heads,
            head_dim,
            scale,
            0,
            heads as u32,
            true,
            None,
        );
        assert!(ran, "seq {seq}: tiled backward did not run");
        let (wdq, wdk, wdv, wprobs, wds) =
            attention_grads_ref(&q, &k, &v, &dout, seq, heads, head_dim, scale);
        let e_dq = rel_err(&dq, &wdq);
        let e_dk = rel_err(&dk, &wdk);
        let e_dv = rel_err(&dv, &wdv);
        let e_p = rel_err(&probs, &wprobs);
        let e_ds = rel_err(&ds, &wds);
        eprintln!(
            "tiled CPU backward seq={seq} heads={heads} d={head_dim} scale={scale:.4}: \
             dq={e_dq:.3e} dk={e_dk:.3e} dv={e_dv:.3e} probs={e_p:.3e} ds={e_ds:.3e}"
        );
        assert!(e_dq <= 1e-5, "seq {seq}: dq rel L2 {e_dq:.3e}");
        assert!(e_dk <= 1e-5, "seq {seq}: dk rel L2 {e_dk:.3e}");
        assert!(e_dv <= 1e-5, "seq {seq}: dv rel L2 {e_dv:.3e}");
        assert!(e_p <= 1e-5, "seq {seq}: probs rel L2 {e_p:.3e}");
        assert!(e_ds <= 1e-5, "seq {seq}: ds rel L2 {e_ds:.3e}");
    }
}

#[test]
#[ignore = "needs a Vulkan/WGPU device"]
fn attention_tiled_backward_boundary_rows_and_fallbacks() {
    enable_tiled_for_test();
    let Some((device, queue)) = setup() else {
        return;
    };
    let ops = TrainOps::new(Arc::clone(&device), Arc::clone(&queue));

    // Tile-boundary query rows with causal masking at seq 1024.
    {
        let (seq, heads, head_dim) = (1024usize, 2usize, 48usize);
        let dim = seq * heads * head_dim;
        let scale = 0.6f32;
        let q = values(dim, 811);
        let k = values(dim, 812);
        let v = values(dim, 813);
        let dout = values(dim, 814);
        let qb = buf(&device, &queue, &q);
        let kb = buf(&device, &queue, &k);
        let vb = buf(&device, &queue, &v);
        let doutb = buf(&device, &queue, &dout);
        let (outb, lseb, ran_fwd) = gpu_forward_lse(
            &ops, &device, &queue, &qb, &kb, &vb, seq, heads, head_dim, scale, 0,
        );
        if !ran_fwd {
            eprintln!("skipped tiled backward boundary rows: adapter lacks the tiled gate");
            return;
        }
        let (rdq, rdk, rdv, _, _, _) = gpu_backward(
            &ops,
            &device,
            &queue,
            &qb,
            &kb,
            &vb,
            &doutb,
            &outb,
            Some(&lseb),
            seq,
            heads,
            head_dim,
            scale,
            0,
            1,
            false,
            None,
        );
        let (tdq, tdk, tdv, _, _, ran) = gpu_backward(
            &ops,
            &device,
            &queue,
            &qb,
            &kb,
            &vb,
            &doutb,
            &outb,
            Some(&lseb),
            seq,
            heads,
            head_dim,
            scale,
            0,
            1,
            true,
            None,
        );
        assert!(ran);
        let full_dq = rel_err(&tdq, &rdq);
        let full_dk = rel_err(&tdk, &rdk);
        let full_dv = rel_err(&tdv, &rdv);
        eprintln!(
            "tiled boundary seq=1024 full: dq={full_dq:.3e} dk={full_dk:.3e} dv={full_dv:.3e}"
        );
        assert!(full_dq <= 1e-5 && full_dk <= 1e-5 && full_dv <= 1e-5);
        for t in [15usize, 16, 63, 64, 1023] {
            let mut a = Vec::new();
            let mut b = Vec::new();
            for h in 0..heads {
                let base = (t * heads + h) * head_dim;
                a.extend_from_slice(&tdq[base..base + head_dim]);
                b.extend_from_slice(&rdq[base..base + head_dim]);
            }
            let e = rel_err(&a, &b);
            eprintln!("tiled boundary t={t}: dq_rel={e:.3e}");
            assert!(e <= 1e-5, "boundary t={t}: dq rel L2 {e:.3e}");
        }
        // Key-tile boundaries for dK/dV: first/last key of the first key block
        // (0..63), the second block (64..127) and the final key.
        for k in [0usize, 15, 16, 63, 64, 1023] {
            let mut a = Vec::new();
            let mut b = Vec::new();
            for h in 0..heads {
                let base = (k * heads + h) * head_dim;
                a.extend_from_slice(&tdk[base..base + head_dim]);
                b.extend_from_slice(&rdk[base..base + head_dim]);
            }
            let e_dk = rel_err(&a, &b);
            let mut a = Vec::new();
            let mut b = Vec::new();
            for h in 0..heads {
                let base = (k * heads + h) * head_dim;
                a.extend_from_slice(&tdv[base..base + head_dim]);
                b.extend_from_slice(&rdv[base..base + head_dim]);
            }
            let e_dv = rel_err(&a, &b);
            eprintln!("tiled boundary key={k}: dk_rel={e_dk:.3e} dv_rel={e_dv:.3e}");
            assert!(e_dk <= 1e-5, "boundary key={k}: dk rel L2 {e_dk:.3e}");
            assert!(e_dv <= 1e-5, "boundary key={k}: dv rel L2 {e_dv:.3e}");
        }
    }

    // The last row of seq 4096 uses the last partial 64-key tile. One head
    // keeps the 64 MiB-per-buffer scratch within the local device's budget.
    {
        let (seq, heads, head_dim) = (4096usize, 1usize, 48usize);
        let dim = seq * heads * head_dim;
        let scale = 1.0f32;
        let q = values(dim, 911);
        let k = values(dim, 912);
        let v = values(dim, 913);
        let dout = values(dim, 914);
        let qb = buf(&device, &queue, &q);
        let kb = buf(&device, &queue, &k);
        let vb = buf(&device, &queue, &v);
        let doutb = buf(&device, &queue, &dout);
        let (outb, lseb, ran_fwd) = gpu_forward_lse(
            &ops, &device, &queue, &qb, &kb, &vb, seq, heads, head_dim, scale, 0,
        );
        if ran_fwd {
            let (rdq, rdk, rdv, _, _, _) = gpu_backward(
                &ops,
                &device,
                &queue,
                &qb,
                &kb,
                &vb,
                &doutb,
                &outb,
                Some(&lseb),
                seq,
                heads,
                head_dim,
                scale,
                0,
                1,
                false,
                None,
            );
            let (tdq, tdk, tdv, _, _, ran) = gpu_backward(
                &ops,
                &device,
                &queue,
                &qb,
                &kb,
                &vb,
                &doutb,
                &outb,
                Some(&lseb),
                seq,
                heads,
                head_dim,
                scale,
                0,
                1,
                true,
                None,
            );
            assert!(ran);
            let e_dq = rel_err(&tdq, &rdq);
            let e_dk = rel_err(&tdk, &rdk);
            let e_dv = rel_err(&tdv, &rdv);
            let mut a = Vec::new();
            let mut b = Vec::new();
            let t = seq - 1;
            for h in 0..heads {
                let base = (t * heads + h) * head_dim;
                a.extend_from_slice(&tdq[base..base + head_dim]);
                b.extend_from_slice(&rdq[base..base + head_dim]);
            }
            let e_row = rel_err(&a, &b);
            let mut a_dk = Vec::new();
            let mut b_dk = Vec::new();
            let mut a_dv = Vec::new();
            let mut b_dv = Vec::new();
            for h in 0..heads {
                let base = (t * heads + h) * head_dim;
                a_dk.extend_from_slice(&tdk[base..base + head_dim]);
                b_dk.extend_from_slice(&rdk[base..base + head_dim]);
                a_dv.extend_from_slice(&tdv[base..base + head_dim]);
                b_dv.extend_from_slice(&rdv[base..base + head_dim]);
            }
            let e_key_dk = rel_err(&a_dk, &b_dk);
            let e_key_dv = rel_err(&a_dv, &b_dv);
            eprintln!(
                "tiled boundary seq=4096: dq={e_dq:.3e} dk={e_dk:.3e} dv={e_dv:.3e} \
                 t=4095 dq={e_row:.3e} key=4095 dk={e_key_dk:.3e} dv={e_key_dv:.3e}"
            );
            assert!(e_dq <= 1e-5 && e_dk <= 1e-5 && e_dv <= 1e-5);
            assert!(e_row <= 1e-5, "seq 4096 t=4095 dq rel L2 {e_row:.3e}");
            assert!(
                e_key_dk <= 1e-5 && e_key_dv <= 1e-5,
                "seq 4096 key 4095 dk/dv rel L2 {e_key_dk:.3e}/{e_key_dv:.3e}"
            );
        }
    }

    // block_size=8 (RiRoPE) stays on the row kernel: the tiled entry point
    // must report false, ignore the (NaN) lse, and match the row result.
    {
        let (seq, heads, head_dim) = (64usize, 2usize, 48usize);
        let dim = seq * heads * head_dim;
        let scale = 0.5f32;
        let q = values(dim, 511);
        let k = values(dim, 512);
        let v = values(dim, 513);
        let dout = values(dim, 514);
        let qb = buf(&device, &queue, &q);
        let kb = buf(&device, &queue, &k);
        let vb = buf(&device, &queue, &v);
        let doutb = buf(&device, &queue, &dout);
        let (outb, _, _) = gpu_forward_lse(
            &ops, &device, &queue, &qb, &kb, &vb, seq, heads, head_dim, scale, 8,
        );
        let sentinel_lse = buf(&device, &queue, &vec![f32::NAN; heads * seq]);
        let (rdq, rdk, rdv, _, _, _) = gpu_backward(
            &ops,
            &device,
            &queue,
            &qb,
            &kb,
            &vb,
            &doutb,
            &outb,
            Some(&sentinel_lse),
            seq,
            heads,
            head_dim,
            scale,
            8,
            heads as u32,
            false,
            None,
        );
        let (tdq, tdk, tdv, _, _, ran) = gpu_backward(
            &ops,
            &device,
            &queue,
            &qb,
            &kb,
            &vb,
            &doutb,
            &outb,
            Some(&sentinel_lse),
            seq,
            heads,
            head_dim,
            scale,
            8,
            heads as u32,
            true,
            None,
        );
        assert!(!ran, "block_size=8 must not select the tiled backward");
        assert!(
            rel_err(&tdq, &rdq) <= 1e-6
                && rel_err(&tdk, &rdk) <= 1e-6
                && rel_err(&tdv, &rdv) <= 1e-6
        );
    }

    // lse missing and head_dim != 48 also fall back to the row kernel.
    for (seq, heads, head_dim, lse_missing, block_size) in [
        (17usize, 2usize, 48usize, true, 0u32),
        (17, 2, 64, false, 0),
    ] {
        let dim = seq * heads * head_dim;
        let scale = 0.5f32;
        let q = values(dim, 611);
        let k = values(dim, 612);
        let v = values(dim, 613);
        let dout = values(dim, 614);
        let qb = buf(&device, &queue, &q);
        let kb = buf(&device, &queue, &k);
        let vb = buf(&device, &queue, &v);
        let doutb = buf(&device, &queue, &dout);
        let (outb, lseb, _) = gpu_forward_lse(
            &ops, &device, &queue, &qb, &kb, &vb, seq, heads, head_dim, scale, block_size,
        );
        let lse = if lse_missing { None } else { Some(&lseb) };
        let (rdq, rdk, rdv, _, _, _) = gpu_backward(
            &ops,
            &device,
            &queue,
            &qb,
            &kb,
            &vb,
            &doutb,
            &outb,
            lse,
            seq,
            heads,
            head_dim,
            scale,
            block_size,
            heads as u32,
            false,
            None,
        );
        let (tdq, tdk, tdv, _, _, ran) = gpu_backward(
            &ops,
            &device,
            &queue,
            &qb,
            &kb,
            &vb,
            &doutb,
            &outb,
            lse,
            seq,
            heads,
            head_dim,
            scale,
            block_size,
            heads as u32,
            true,
            None,
        );
        assert!(
            !ran,
            "seq={seq} d={head_dim} lse_missing={lse_missing}: tiled must not run"
        );
        assert!(
            rel_err(&tdq, &rdq) <= 1e-6
                && rel_err(&tdk, &rdk) <= 1e-6
                && rel_err(&tdv, &rdv) <= 1e-6
        );
    }
}

#[test]
#[ignore = "needs a Vulkan/WGPU device"]
fn attention_tiled_backward_uses_lse_and_overwrites_scratch() {
    enable_tiled_for_test();
    let Some((device, queue)) = setup() else {
        return;
    };
    let ops = TrainOps::new(Arc::clone(&device), Arc::clone(&queue));
    let (seq, heads, head_dim) = (64usize, 2usize, 48usize);
    let dim = seq * heads * head_dim;
    let scale = 0.7f32;
    let q = values(dim, 711);
    let k = values(dim, 712);
    let v = values(dim, 713);
    let dout = values(dim, 714);
    let qb = buf(&device, &queue, &q);
    let kb = buf(&device, &queue, &k);
    let vb = buf(&device, &queue, &v);
    let doutb = buf(&device, &queue, &dout);
    let (outb, lseb, ran_fwd) = gpu_forward_lse(
        &ops, &device, &queue, &qb, &kb, &vb, seq, heads, head_dim, scale, 0,
    );
    if !ran_fwd {
        eprintln!("skipped tiled backward lse test: adapter lacks the tiled gate");
        return;
    }
    let (wdq, wdk, wdv, wprobs, wds) =
        attention_grads_ref(&q, &k, &v, &dout, seq, heads, head_dim, scale);

    // Prefill probs/ds with a sentinel: the kernel must overwrite every causal
    // probability and dS, not leave the previous call's scratch rows behind.
    let sentinel = 1234.5f32;
    let (dq, dk, dv, probs, ds, ran) = gpu_backward(
        &ops,
        &device,
        &queue,
        &qb,
        &kb,
        &vb,
        &doutb,
        &outb,
        Some(&lseb),
        seq,
        heads,
        head_dim,
        scale,
        0,
        heads as u32,
        true,
        Some(sentinel),
    );
    assert!(ran);
    assert!(rel_err(&dq, &wdq) <= 1e-5);
    assert!(rel_err(&dk, &wdk) <= 1e-5);
    assert!(rel_err(&dv, &wdv) <= 1e-5);
    for h in 0..heads {
        for t in 0..seq {
            let row = (h * seq + t) * seq;
            for s in 0..=t {
                assert!(
                    probs[row + s] != sentinel && ds[row + s] != sentinel,
                    "stale scratch at h={h} t={t} s={s}"
                );
            }
        }
    }
    assert!(rel_err(&probs, &wprobs) <= 1e-5, "probs mismatch");
    assert!(rel_err(&ds, &wds) <= 1e-5, "ds mismatch");

    // Shift lse by +3: P scales by exp(-3), so the result must change by a
    // large relative amount. This proves the kernel reads the forward lse.
    let shifted: Vec<f32> = read(&device, &queue, &lseb, heads * seq)
        .into_iter()
        .map(|x| x + 3.0)
        .collect();
    let shifted_lse = buf(&device, &queue, &shifted);
    let (sdq, _, _, spos, _, _) = gpu_backward(
        &ops,
        &device,
        &queue,
        &qb,
        &kb,
        &vb,
        &doutb,
        &outb,
        Some(&shifted_lse),
        seq,
        heads,
        head_dim,
        scale,
        0,
        heads as u32,
        true,
        Some(sentinel),
    );
    let e_dq = rel_err(&sdq, &wdq);
    let e_p = rel_err(&spos, &wprobs);
    eprintln!("tiled backward with shifted lse: dq_rel={e_dq:.3e} probs_rel={e_p:.3e}");
    assert!(
        e_dq > 1e-2,
        "shifted lse barely changed dq ({e_dq:.3e}); lse not used?"
    );
    assert!(
        e_p > 1e-2,
        "shifted lse barely changed probs ({e_p:.3e}); lse not used?"
    );
}

#[test]
#[ignore = "needs a Vulkan/WGPU device"]
fn attention_tiled_backward_b_causal_mask_and_head_chunks() {
    enable_tiled_for_test();
    let Some((device, queue)) = setup() else {
        return;
    };
    let ops = TrainOps::new(Arc::clone(&device), Arc::clone(&queue));

    // Direct tiled dK/dV dispatch with sentinels in every future-key entry of
    // probs/ds. The kernel must mask s > t itself: the tiled dQ kernel does not
    // write every future-key slot, so stale scratch must not affect dK/dV.
    {
        let (seq, heads, head_dim) = (64usize, 2usize, 48usize);
        let dim = seq * heads * head_dim;
        let scale = 0.7f32;
        let q = values(dim, 1001);
        let k = values(dim, 1002);
        let v = values(dim, 1003);
        let dout = values(dim, 1004);
        let (_, wdk, wdv, wprobs, wds) =
            attention_grads_ref(&q, &k, &v, &dout, seq, heads, head_dim, scale);
        let qb = buf(&device, &queue, &q);
        let doutb = buf(&device, &queue, &dout);

        let probs_clean = buf(&device, &queue, &wprobs);
        let ds_clean = buf(&device, &queue, &wds);
        let dk_clean = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dk_clean")).unwrap();
        let dv_clean = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dv_clean")).unwrap();
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let ran = ops
            .attention_backward_b_tiled(
                &mut enc,
                &qb,
                &doutb,
                &probs_clean,
                &ds_clean,
                &dk_clean,
                &dv_clean,
                seq as u32,
                heads as u32,
                head_dim as u32,
                scale,
                0,
                0,
                heads as u32,
            )
            .unwrap();
        queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).ok();
        if !ran {
            eprintln!("skipped tiled backward-B mask test: adapter lacks the tiled gate");
            return;
        }
        let got_clean_dk = read(&device, &queue, &dk_clean, dim);
        let got_clean_dv = read(&device, &queue, &dv_clean, dim);
        let e_dk = rel_err(&got_clean_dk, &wdk);
        let e_dv = rel_err(&got_clean_dv, &wdv);
        eprintln!("tiled backward-B clean scratch: dk={e_dk:.3e} dv={e_dv:.3e}");
        assert!(e_dk <= 1e-5, "tiled dK rel L2 {e_dk:.3e}");
        assert!(e_dv <= 1e-5, "tiled dV rel L2 {e_dv:.3e}");

        let mut bad_probs = wprobs.clone();
        let mut bad_ds = wds.clone();
        for h in 0..heads {
            for t in 0..seq {
                let row = (h * seq + t) * seq;
                for s in (t + 1)..seq {
                    bad_probs[row + s] = 1234.5f32;
                    bad_ds[row + s] = -9876.5f32;
                }
            }
        }
        let probs_bad = buf(&device, &queue, &bad_probs);
        let ds_bad = buf(&device, &queue, &bad_ds);
        let dk_bad = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dk_bad")).unwrap();
        let dv_bad = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dv_bad")).unwrap();
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let ran = ops
            .attention_backward_b_tiled(
                &mut enc,
                &qb,
                &doutb,
                &probs_bad,
                &ds_bad,
                &dk_bad,
                &dv_bad,
                seq as u32,
                heads as u32,
                head_dim as u32,
                scale,
                0,
                0,
                heads as u32,
            )
            .unwrap();
        queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).ok();
        assert!(ran, "tiled dK/dV must run");
        let got_bad_dk = read(&device, &queue, &dk_bad, dim);
        let got_bad_dv = read(&device, &queue, &dv_bad, dim);
        let e_dk = rel_err(&got_bad_dk, &got_clean_dk);
        let e_dv = rel_err(&got_bad_dv, &got_clean_dv);
        eprintln!("tiled backward-B future sentinels: dk_delta={e_dk:.3e} dv_delta={e_dv:.3e}");
        assert!(e_dk <= 1e-6, "future-key scratch changed dK by {e_dk:.3e}");
        assert!(e_dv <= 1e-6, "future-key scratch changed dV by {e_dv:.3e}");
    }

    // head_chunk=1 vs the full head chunk must agree on the tiled path.
    {
        let (seq, heads, head_dim) = (128usize, 4usize, 48usize);
        let dim = seq * heads * head_dim;
        let scale = 0.9f32;
        let q = values(dim, 1101);
        let k = values(dim, 1102);
        let v = values(dim, 1103);
        let dout = values(dim, 1104);
        let qb = buf(&device, &queue, &q);
        let kb = buf(&device, &queue, &k);
        let vb = buf(&device, &queue, &v);
        let doutb = buf(&device, &queue, &dout);
        let (outb, lseb, ran_fwd) = gpu_forward_lse(
            &ops, &device, &queue, &qb, &kb, &vb, seq, heads, head_dim, scale, 0,
        );
        if !ran_fwd {
            eprintln!("skipped tiled backward-B chunk test: adapter lacks the tiled gate");
            return;
        }
        let (dq1, dk1, dv1, _, _, ran1) = gpu_backward(
            &ops,
            &device,
            &queue,
            &qb,
            &kb,
            &vb,
            &doutb,
            &outb,
            Some(&lseb),
            seq,
            heads,
            head_dim,
            scale,
            0,
            1,
            true,
            None,
        );
        let (dq4, dk4, dv4, _, _, ran4) = gpu_backward(
            &ops,
            &device,
            &queue,
            &qb,
            &kb,
            &vb,
            &doutb,
            &outb,
            Some(&lseb),
            seq,
            heads,
            head_dim,
            scale,
            0,
            heads as u32,
            true,
            None,
        );
        assert!(ran1 && ran4, "tiled backward must run for both head chunks");
        let e_dq = rel_err(&dq1, &dq4);
        let e_dk = rel_err(&dk1, &dk4);
        let e_dv = rel_err(&dv1, &dv4);
        eprintln!(
            "tiled backward head_chunk=1 vs {heads}: dq={e_dq:.3e} dk={e_dk:.3e} dv={e_dv:.3e}"
        );
        assert!(e_dq <= 1e-5, "head_chunk dq mismatch {e_dq:.3e}");
        assert!(e_dk <= 1e-5, "head_chunk dk mismatch {e_dk:.3e}");
        assert!(e_dv <= 1e-5, "head_chunk dv mismatch {e_dv:.3e}");
    }
}
