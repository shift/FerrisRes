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

/// Relative L2 error with an absolute floor for tensors whose expected values
/// are all zero (e.g. dQ/dS at seq 1, where softmax has one key and the true
/// gradient is exactly zero).
fn rel_err_floor(got: &[f32], want: &[f32]) -> f32 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (g, w) in got.iter().zip(want.iter()) {
        num += ((*g - *w) as f64).powi(2);
        den += (*w as f64).powi(2);
    }
    (num.sqrt() / den.sqrt().max(1.0)) as f32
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
) -> (
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
) {
    let q_dim = heads * head_dim;
    let mut out = vec![0.0f32; seq * q_dim];
    let mut dq = vec![0.0f32; seq * q_dim];
    let mut dk = vec![0.0f32; seq * q_dim];
    let mut dv = vec![0.0f32; seq * q_dim];
    let scratch = heads * seq * seq;
    let mut probs = vec![0.0f32; scratch];
    let mut ds = vec![0.0f32; scratch];
    let mut lse = vec![0.0f32; heads * seq];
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
            lse[h * seq + t] = mx + sum.ln();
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
    (out, dq, dk, dv, probs, ds, lse)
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

    let (out, dq, dk, dv, probs, ds, _lse) = attention_ref(&q, &k, &v, &dout, seq, heads, head_dim);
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

#[test]
#[ignore = "needs a Vulkan/WGPU device"]
fn attention_tiled_forward_matches_row_kernel_and_cpu() {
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

#[test]
#[ignore = "needs a Vulkan/WGPU device"]
fn attention_tiled_backward_matches_row_kernel_and_cpu() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let ops = TrainOps::new(Arc::clone(&device), Arc::clone(&queue));

    // Stage 2 gate: tiled forward+bwd_a vs the current row forward+bwd at the
    // real shape, seq 1024, 16 heads, head_dim 48, relative L2 <= 1e-5.
    {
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
        let scratch = heads * seq * seq * 4;

        let out_t = GpuBuffer::zeros(&device, &queue, dim * 4, Some("out_t")).unwrap();
        let dq_t = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dq_t")).unwrap();
        let dk_t = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dk_t")).unwrap();
        let dv_t = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dv_t")).unwrap();
        let lse = GpuBuffer::zeros(&device, &queue, heads * seq * 4, Some("lse")).unwrap();
        let probs_t = GpuBuffer::zeros(&device, &queue, scratch, Some("p_t")).unwrap();
        let ds_t = GpuBuffer::zeros(&device, &queue, scratch, Some("ds_t")).unwrap();

        let out_r = GpuBuffer::zeros(&device, &queue, dim * 4, Some("out_r")).unwrap();
        let dq_r = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dq_r")).unwrap();
        let dk_r = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dk_r")).unwrap();
        let dv_r = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dv_r")).unwrap();
        let probs_r = GpuBuffer::zeros(&device, &queue, scratch, Some("p_r")).unwrap();
        let ds_r = GpuBuffer::zeros(&device, &queue, scratch, Some("ds_r")).unwrap();

        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let fwd_ran = ops
            .attention_forward_block_lse(
                &mut enc,
                &qb,
                &kb,
                &vb,
                &out_t,
                &lse,
                seq as u32,
                heads as u32,
                head_dim as u32,
                scale,
                0,
            )
            .unwrap();
        let bwd_ran = if fwd_ran {
            ops.attention_backward_block_lse(
                &mut enc,
                &doutb,
                &qb,
                &kb,
                &vb,
                &dq_t,
                &dk_t,
                &dv_t,
                &probs_t,
                &ds_t,
                Some(&lse),
                Some(&out_t),
                seq as u32,
                heads as u32,
                head_dim as u32,
                scale,
                0,
                heads as u32,
            )
            .unwrap()
        } else {
            false
        };
        ops.attention_forward_block_row(
            &mut enc,
            &qb,
            &kb,
            &vb,
            &out_r,
            seq as u32,
            heads as u32,
            head_dim as u32,
            scale,
            0,
        )
        .unwrap();
        ops.attention_backward_block(
            &mut enc,
            &doutb,
            &qb,
            &kb,
            &vb,
            &dq_r,
            &dk_r,
            &dv_r,
            &probs_r,
            &ds_r,
            seq as u32,
            heads as u32,
            head_dim as u32,
            scale,
            0,
            heads as u32,
        )
        .unwrap();
        queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).ok();
        if !fwd_ran {
            eprintln!("skipped tiled backward: adapter lacks the tiled forward gate");
            return;
        }
        if !bwd_ran {
            eprintln!("skipped tiled backward: adapter lacks the tiled backward-A gate");
            return;
        }

        let e_dq = rel_err(
            &read(&device, &queue, &dq_t, dim),
            &read(&device, &queue, &dq_r, dim),
        );
        let e_dk = rel_err(
            &read(&device, &queue, &dk_t, dim),
            &read(&device, &queue, &dk_r, dim),
        );
        let e_dv = rel_err(
            &read(&device, &queue, &dv_t, dim),
            &read(&device, &queue, &dv_r, dim),
        );
        let e_p = rel_err(
            &read(&device, &queue, &probs_t, heads * seq * seq),
            &read(&device, &queue, &probs_r, heads * seq * seq),
        );
        let e_ds = rel_err(
            &read(&device, &queue, &ds_t, heads * seq * seq),
            &read(&device, &queue, &ds_r, heads * seq * seq),
        );
        eprintln!(
            "tiled vs row backward seq={seq} heads={heads} d={head_dim}: dq={e_dq:.3e} dk={e_dk:.3e} dv={e_dv:.3e} probs={e_p:.3e} ds={e_ds:.3e}"
        );
        for (name, e) in [
            ("dq", e_dq),
            ("dk", e_dk),
            ("dv", e_dv),
            ("probs", e_p),
            ("ds", e_ds),
        ] {
            assert!(e <= 1e-5, "{name} relative L2 {e:.3e} exceeds 1e-5");
        }
    }

    // CPU oracle at the small sequence lengths the unit tests use.
    for seq in [1usize, 2, 17, 64, 128] {
        let (heads, head_dim) = (2usize, 48usize);
        let dim = seq * heads * head_dim;
        let q = values(dim, 101 + seq as u32);
        let k = values(dim, 201 + seq as u32);
        let v = values(dim, 301 + seq as u32);
        let dout = values(dim, 401 + seq as u32);
        let qb = buf(&device, &queue, &q);
        let kb = buf(&device, &queue, &k);
        let vb = buf(&device, &queue, &v);
        let doutb = buf(&device, &queue, &dout);
        let out = GpuBuffer::zeros(&device, &queue, dim * 4, Some("out")).unwrap();
        let dq = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dq")).unwrap();
        let dk = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dk")).unwrap();
        let dv = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dv")).unwrap();
        let lse = GpuBuffer::zeros(&device, &queue, heads * seq * 4, Some("lse")).unwrap();
        let scratch = heads * seq * seq * 4;
        let probs = GpuBuffer::zeros(&device, &queue, scratch, Some("p")).unwrap();
        let ds = GpuBuffer::zeros(&device, &queue, scratch, Some("ds")).unwrap();

        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let scale = 1.0f32;
        let fwd_ran = ops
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
        let bwd_ran = if fwd_ran {
            ops.attention_backward_block_lse(
                &mut enc,
                &doutb,
                &qb,
                &kb,
                &vb,
                &dq,
                &dk,
                &dv,
                &probs,
                &ds,
                Some(&lse),
                Some(&out),
                seq as u32,
                heads as u32,
                head_dim as u32,
                scale,
                0,
                heads as u32,
            )
            .unwrap()
        } else {
            false
        };
        queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).ok();
        if !fwd_ran || !bwd_ran {
            eprintln!("skipped tiled backward CPU oracle: adapter lacks the tiled gates");
            return;
        }
        let (want_out, want_dq, want_dk, want_dv, want_probs, want_ds, want_lse) =
            attention_ref(&q, &k, &v, &dout, seq, heads, head_dim);
        let got_out = read(&device, &queue, &out, dim);
        let got_dq = read(&device, &queue, &dq, dim);
        let got_dk = read(&device, &queue, &dk, dim);
        let got_dv = read(&device, &queue, &dv, dim);
        let got_lse = read(&device, &queue, &lse, heads * seq);
        let got_p = read(&device, &queue, &probs, heads * seq * seq);
        let got_ds = read(&device, &queue, &ds, heads * seq * seq);
        let e_out = rel_err_floor(&got_out, &want_out);
        let e_dq = rel_err_floor(&got_dq, &want_dq);
        let e_dk = rel_err_floor(&got_dk, &want_dk);
        let e_dv = rel_err_floor(&got_dv, &want_dv);
        let e_lse = rel_err_floor(&got_lse, &want_lse);
        let e_p = rel_err_floor(&got_p, &want_probs);
        let e_ds = rel_err_floor(&got_ds, &want_ds);
        eprintln!(
            "tiled backward CPU seq={seq} heads={heads} d={head_dim}: out={e_out:.3e} lse={e_lse:.3e} dq={e_dq:.3e} dk={e_dk:.3e} dv={e_dv:.3e} probs={e_p:.3e} ds={e_ds:.3e}"
        );
        for (name, e) in [
            ("out", e_out),
            ("lse", e_lse),
            ("dq", e_dq),
            ("dk", e_dk),
            ("dv", e_dv),
            ("probs", e_p),
            ("ds", e_ds),
        ] {
            assert!(e <= 1e-5, "seq {seq}: {name} rel L2 {e:.3e}");
        }
    }
}

#[test]
#[ignore = "needs a Vulkan/WGPU device"]
fn attention_tiled_backward_boundary_rows_and_block_fallback() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let ops = TrainOps::new(Arc::clone(&device), Arc::clone(&queue));

    // Explicit masked-tile boundary rows at t/s = 15, 16, 63, 64, 1023.
    {
        let (seq, heads, head_dim) = (1024usize, 4usize, 48usize);
        let dim = seq * heads * head_dim;
        let q = values(dim, 511);
        let k = values(dim, 512);
        let v = values(dim, 513);
        let dout = values(dim, 514);
        let scale = 1.0f32;
        let qb = buf(&device, &queue, &q);
        let kb = buf(&device, &queue, &k);
        let vb = buf(&device, &queue, &v);
        let doutb = buf(&device, &queue, &dout);
        let scratch = heads * seq * seq * 4;

        let out_t = GpuBuffer::zeros(&device, &queue, dim * 4, Some("out_t")).unwrap();
        let dq_t = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dq_t")).unwrap();
        let dk_t = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dk_t")).unwrap();
        let dv_t = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dv_t")).unwrap();
        let lse = GpuBuffer::zeros(&device, &queue, heads * seq * 4, Some("lse")).unwrap();
        let probs_t = GpuBuffer::zeros(&device, &queue, scratch, Some("p_t")).unwrap();
        let ds_t = GpuBuffer::zeros(&device, &queue, scratch, Some("ds_t")).unwrap();
        let out_r = GpuBuffer::zeros(&device, &queue, dim * 4, Some("out_r")).unwrap();
        let dq_r = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dq_r")).unwrap();
        let dk_r = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dk_r")).unwrap();
        let dv_r = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dv_r")).unwrap();
        let probs_r = GpuBuffer::zeros(&device, &queue, scratch, Some("p_r")).unwrap();
        let ds_r = GpuBuffer::zeros(&device, &queue, scratch, Some("ds_r")).unwrap();

        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let fwd_ran = ops
            .attention_forward_block_lse(
                &mut enc,
                &qb,
                &kb,
                &vb,
                &out_t,
                &lse,
                seq as u32,
                heads as u32,
                head_dim as u32,
                scale,
                0,
            )
            .unwrap();
        let bwd_ran = if fwd_ran {
            ops.attention_backward_block_lse(
                &mut enc,
                &doutb,
                &qb,
                &kb,
                &vb,
                &dq_t,
                &dk_t,
                &dv_t,
                &probs_t,
                &ds_t,
                Some(&lse),
                Some(&out_t),
                seq as u32,
                heads as u32,
                head_dim as u32,
                scale,
                0,
                heads as u32,
            )
            .unwrap()
        } else {
            false
        };
        ops.attention_forward_block_row(
            &mut enc,
            &qb,
            &kb,
            &vb,
            &out_r,
            seq as u32,
            heads as u32,
            head_dim as u32,
            scale,
            0,
        )
        .unwrap();
        ops.attention_backward_block(
            &mut enc,
            &doutb,
            &qb,
            &kb,
            &vb,
            &dq_r,
            &dk_r,
            &dv_r,
            &probs_r,
            &ds_r,
            seq as u32,
            heads as u32,
            head_dim as u32,
            scale,
            0,
            heads as u32,
        )
        .unwrap();
        queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).ok();
        if !fwd_ran || !bwd_ran {
            eprintln!("skipped tiled backward boundary rows: adapter lacks the tiled gates");
            return;
        }
        let got_dq_t = read(&device, &queue, &dq_t, dim);
        let got_dq_r = read(&device, &queue, &dq_r, dim);
        let got_dk_t = read(&device, &queue, &dk_t, dim);
        let got_dk_r = read(&device, &queue, &dk_r, dim);
        let got_dv_t = read(&device, &queue, &dv_t, dim);
        let got_dv_r = read(&device, &queue, &dv_r, dim);
        for t in [15usize, 16, 63, 64, 1023] {
            let mut a_dq = Vec::new();
            let mut b_dq = Vec::new();
            let mut a_dk = Vec::new();
            let mut b_dk = Vec::new();
            let mut a_dv = Vec::new();
            let mut b_dv = Vec::new();
            for h in 0..heads {
                let base = (t * heads + h) * head_dim;
                a_dq.extend_from_slice(&got_dq_t[base..base + head_dim]);
                b_dq.extend_from_slice(&got_dq_r[base..base + head_dim]);
                a_dk.extend_from_slice(&got_dk_t[base..base + head_dim]);
                b_dk.extend_from_slice(&got_dk_r[base..base + head_dim]);
                a_dv.extend_from_slice(&got_dv_t[base..base + head_dim]);
                b_dv.extend_from_slice(&got_dv_r[base..base + head_dim]);
            }
            let e_dq = rel_err(&a_dq, &b_dq);
            let e_dk = rel_err(&a_dk, &b_dk);
            let e_dv = rel_err(&a_dv, &b_dv);
            eprintln!("tiled backward boundary t={t}: dq={e_dq:.3e} dk={e_dk:.3e} dv={e_dv:.3e}");
            assert!(e_dq <= 1e-5, "boundary t={t}: dq {e_dq:.3e}");
            assert!(e_dk <= 1e-5, "boundary t={t}: dk {e_dk:.3e}");
            assert!(e_dv <= 1e-5, "boundary t={t}: dv {e_dv:.3e}");
        }
    }

    // block_size > 0 (RiRoPE) must stay on the row backward even if an lse
    // buffer happens to be present.
    {
        let (seq, heads, head_dim) = (64usize, 2usize, 48usize);
        let dim = seq * heads * head_dim;
        let q = values(dim, 611);
        let k = values(dim, 612);
        let v = values(dim, 613);
        let dout = values(dim, 614);
        let qb = buf(&device, &queue, &q);
        let kb = buf(&device, &queue, &k);
        let vb = buf(&device, &queue, &v);
        let doutb = buf(&device, &queue, &dout);
        let scratch = heads * seq * seq * 4;
        let lse = buf(&device, &queue, &vec![1234.5f32; heads * seq]);

        let dq_a = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dq_a")).unwrap();
        let dk_a = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dk_a")).unwrap();
        let dv_a = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dv_a")).unwrap();
        let probs_a = GpuBuffer::zeros(&device, &queue, scratch, Some("p_a")).unwrap();
        let ds_a = GpuBuffer::zeros(&device, &queue, scratch, Some("ds_a")).unwrap();
        let dq_b = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dq_b")).unwrap();
        let dk_b = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dk_b")).unwrap();
        let dv_b = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dv_b")).unwrap();
        let probs_b = GpuBuffer::zeros(&device, &queue, scratch, Some("p_b")).unwrap();
        let ds_b = GpuBuffer::zeros(&device, &queue, scratch, Some("ds_b")).unwrap();

        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let ran = ops
            .attention_backward_block_lse(
                &mut enc,
                &doutb,
                &qb,
                &kb,
                &vb,
                &dq_a,
                &dk_a,
                &dv_a,
                &probs_a,
                &ds_a,
                Some(&lse),
                None,
                seq as u32,
                heads as u32,
                head_dim as u32,
                1.0,
                8,
                heads as u32,
            )
            .unwrap();
        ops.attention_backward_block(
            &mut enc,
            &doutb,
            &qb,
            &kb,
            &vb,
            &dq_b,
            &dk_b,
            &dv_b,
            &probs_b,
            &ds_b,
            seq as u32,
            heads as u32,
            head_dim as u32,
            1.0,
            8,
            heads as u32,
        )
        .unwrap();
        queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).ok();
        assert!(
            !ran,
            "block_size=8 must not select the tiled backward-A kernel"
        );
        for (name, a, b) in [
            ("dq", &dq_a, &dq_b),
            ("dk", &dk_a, &dk_b),
            ("dv", &dv_a, &dv_b),
        ] {
            let e = rel_err(
                &read(&device, &queue, a, dim),
                &read(&device, &queue, b, dim),
            );
            assert!(e <= 1e-6, "block-local backward {name} mismatch {e:.3e}");
        }
    }
}

#[test]
#[ignore = "needs a Vulkan/WGPU device"]
fn attention_tiled_backward_b_chunked_heads_matches_row() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let ops = TrainOps::new(Arc::clone(&device), Arc::clone(&queue));

    // Exercise the chunked scratch layout used in training: `probs`/`ds` are
    // indexed by the local head in the chunk, not by the global head index.
    // heads=5 with chunk=2 produces chunks of 2, 2, 1.
    let (seq, heads, head_dim) = (96usize, 5usize, 48usize);
    let dim = seq * heads * head_dim;
    let q = values(dim, 811);
    let k = values(dim, 812);
    let v = values(dim, 813);
    let dout = values(dim, 814);
    let scale = 1.0f32;
    let qb = buf(&device, &queue, &q);
    let kb = buf(&device, &queue, &k);
    let vb = buf(&device, &queue, &v);
    let doutb = buf(&device, &queue, &dout);
    let scratch = 2 * seq * seq * 4;

    let out_t = GpuBuffer::zeros(&device, &queue, dim * 4, Some("out_t")).unwrap();
    let dq_t = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dq_t")).unwrap();
    let dk_t = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dk_t")).unwrap();
    let dv_t = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dv_t")).unwrap();
    let lse = GpuBuffer::zeros(&device, &queue, heads * seq * 4, Some("lse")).unwrap();
    let probs_t = GpuBuffer::zeros(&device, &queue, scratch, Some("p_t")).unwrap();
    let ds_t = GpuBuffer::zeros(&device, &queue, scratch, Some("ds_t")).unwrap();
    let out_r = GpuBuffer::zeros(&device, &queue, dim * 4, Some("out_r")).unwrap();
    let dq_r = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dq_r")).unwrap();
    let dk_r = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dk_r")).unwrap();
    let dv_r = GpuBuffer::zeros(&device, &queue, dim * 4, Some("dv_r")).unwrap();
    let probs_r = GpuBuffer::zeros(&device, &queue, scratch, Some("p_r")).unwrap();
    let ds_r = GpuBuffer::zeros(&device, &queue, scratch, Some("ds_r")).unwrap();

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let fwd_ran = ops
        .attention_forward_block_lse(
            &mut enc,
            &qb,
            &kb,
            &vb,
            &out_t,
            &lse,
            seq as u32,
            heads as u32,
            head_dim as u32,
            scale,
            0,
        )
        .unwrap();
    let bwd_ran = if fwd_ran {
        ops.attention_backward_block_lse(
            &mut enc,
            &doutb,
            &qb,
            &kb,
            &vb,
            &dq_t,
            &dk_t,
            &dv_t,
            &probs_t,
            &ds_t,
            Some(&lse),
            Some(&out_t),
            seq as u32,
            heads as u32,
            head_dim as u32,
            scale,
            0,
            2,
        )
        .unwrap()
    } else {
        false
    };
    ops.attention_forward_block_row(
        &mut enc,
        &qb,
        &kb,
        &vb,
        &out_r,
        seq as u32,
        heads as u32,
        head_dim as u32,
        scale,
        0,
    )
    .unwrap();
    ops.attention_backward_block(
        &mut enc,
        &doutb,
        &qb,
        &kb,
        &vb,
        &dq_r,
        &dk_r,
        &dv_r,
        &probs_r,
        &ds_r,
        seq as u32,
        heads as u32,
        head_dim as u32,
        scale,
        0,
        2,
    )
    .unwrap();
    queue.submit([enc.finish()]);
    device.poll(wgpu::PollType::wait_indefinitely()).ok();
    if !fwd_ran || !bwd_ran {
        eprintln!("skipped chunked tiled backward: adapter lacks the tiled gates");
        return;
    }
    eprintln!(
        "tiled backward-B eligible: {}",
        ops.tiled_backward_b_eligible(0, head_dim as u32)
    );
    for (name, a, b) in [
        ("dq", &dq_t, &dq_r),
        ("dk", &dk_t, &dk_r),
        ("dv", &dv_t, &dv_r),
    ] {
        let e = rel_err(
            &read(&device, &queue, a, dim),
            &read(&device, &queue, b, dim),
        );
        assert!(e <= 1e-5, "chunked backward {name} mismatch {e:.3e}");
    }
}

#[test]
#[ignore = "needs a Vulkan/WGPU device"]
fn attention_direct_gqa_matches_expanded() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let ops = TrainOps::new(Arc::clone(&device), Arc::clone(&queue));

    // Tiled causal path (block_size=0, head_dim=48), plus a block-local case
    // that forces the row kernels (block_size=8) so both GQA index paths run.
    for block_size in [0u32, 8] {
        let (seq, heads, kv_heads, head_dim) = (96usize, 4usize, 2usize, 48usize);
        let q_dim = seq * heads * head_dim;
        let kv_dim = seq * kv_heads * head_dim;
        let q = values(q_dim, 911);
        let k = values(kv_dim, 912);
        let v = values(kv_dim, 913);
        let dout = values(q_dim, 914);
        let scale = 1.0f32;
        let qb = buf(&device, &queue, &q);
        let kb = buf(&device, &queue, &k);
        let vb = buf(&device, &queue, &v);
        let doutb = buf(&device, &queue, &dout);
        let scratch = heads * seq * seq * 4;

        let out_d = GpuBuffer::zeros(&device, &queue, q_dim * 4, Some("out_d")).unwrap();
        let dq_d = GpuBuffer::zeros(&device, &queue, q_dim * 4, Some("dq_d")).unwrap();
        let dk_exp = GpuBuffer::zeros(&device, &queue, q_dim * 4, Some("dk_exp")).unwrap();
        let dv_exp = GpuBuffer::zeros(&device, &queue, q_dim * 4, Some("dv_exp")).unwrap();
        let dk_d = GpuBuffer::zeros(&device, &queue, kv_dim * 4, Some("dk_d")).unwrap();
        let dv_d = GpuBuffer::zeros(&device, &queue, kv_dim * 4, Some("dv_d")).unwrap();
        let lse_d = GpuBuffer::zeros(&device, &queue, heads * seq * 4, Some("lse_d")).unwrap();
        let probs_d = GpuBuffer::zeros(&device, &queue, scratch, Some("p_d")).unwrap();
        let ds_d = GpuBuffer::zeros(&device, &queue, scratch, Some("ds_d")).unwrap();

        let out_r = GpuBuffer::zeros(&device, &queue, q_dim * 4, Some("out_r")).unwrap();
        let dq_r = GpuBuffer::zeros(&device, &queue, q_dim * 4, Some("dq_r")).unwrap();
        let dk_r = GpuBuffer::zeros(&device, &queue, q_dim * 4, Some("dk_r")).unwrap();
        let dv_r = GpuBuffer::zeros(&device, &queue, q_dim * 4, Some("dv_r")).unwrap();
        let lse_r = GpuBuffer::zeros(&device, &queue, heads * seq * 4, Some("lse_r")).unwrap();
        let probs_r = GpuBuffer::zeros(&device, &queue, scratch, Some("p_r")).unwrap();
        let ds_r = GpuBuffer::zeros(&device, &queue, scratch, Some("ds_r")).unwrap();
        let k_exp = GpuBuffer::zeros(&device, &queue, q_dim * 4, Some("k_exp")).unwrap();
        let v_exp = GpuBuffer::zeros(&device, &queue, q_dim * 4, Some("v_exp")).unwrap();
        let dk_r_kv = GpuBuffer::zeros(&device, &queue, kv_dim * 4, Some("dk_r_kv")).unwrap();
        let dv_r_kv = GpuBuffer::zeros(&device, &queue, kv_dim * 4, Some("dv_r_kv")).unwrap();

        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        // Direct path.
        let fwd_ran = if block_size == 0 {
            ops.attention_forward_block_lse_kv(
                &mut enc,
                &qb,
                &kb,
                &vb,
                &out_d,
                &lse_d,
                seq as u32,
                heads as u32,
                kv_heads as u32,
                head_dim as u32,
                scale,
                block_size,
            )
            .unwrap()
        } else {
            ops.attention_forward_block_kv(
                &mut enc,
                &qb,
                &kb,
                &vb,
                &out_d,
                seq as u32,
                heads as u32,
                kv_heads as u32,
                head_dim as u32,
                scale,
                block_size,
            )
            .unwrap();
            false
        };
        ops.attention_backward_block_lse_kv(
            &mut enc,
            &doutb,
            &qb,
            &kb,
            &vb,
            &dq_d,
            &dk_exp,
            &dv_exp,
            &probs_d,
            &ds_d,
            (block_size == 0 && fwd_ran).then_some(&lse_d),
            (block_size == 0 && fwd_ran).then_some(&out_d),
            seq as u32,
            heads as u32,
            kv_heads as u32,
            head_dim as u32,
            scale,
            block_size,
            heads as u32,
        )
        .unwrap();
        ops.gqa_expand_backward(
            &mut enc,
            &dk_exp,
            &dk_d,
            seq as u32,
            heads as u32,
            kv_heads as u32,
            head_dim as u32,
        )
        .unwrap();
        ops.gqa_expand_backward(
            &mut enc,
            &dv_exp,
            &dv_d,
            seq as u32,
            heads as u32,
            kv_heads as u32,
            head_dim as u32,
        )
        .unwrap();

        // Expanded reference path.
        ops.gqa_expand_forward(
            &mut enc,
            &kb,
            &k_exp,
            seq as u32,
            heads as u32,
            kv_heads as u32,
            head_dim as u32,
        )
        .unwrap();
        ops.gqa_expand_forward(
            &mut enc,
            &vb,
            &v_exp,
            seq as u32,
            heads as u32,
            kv_heads as u32,
            head_dim as u32,
        )
        .unwrap();
        let ref_tiled = if block_size == 0 {
            ops.attention_forward_block_lse(
                &mut enc,
                &qb,
                &k_exp,
                &v_exp,
                &out_r,
                &lse_r,
                seq as u32,
                heads as u32,
                head_dim as u32,
                scale,
                block_size,
            )
            .unwrap()
        } else {
            ops.attention_forward_block_row(
                &mut enc,
                &qb,
                &k_exp,
                &v_exp,
                &out_r,
                seq as u32,
                heads as u32,
                head_dim as u32,
                scale,
                block_size,
            )
            .unwrap();
            false
        };
        ops.attention_backward_block_lse(
            &mut enc,
            &doutb,
            &qb,
            &k_exp,
            &v_exp,
            &dq_r,
            &dk_r,
            &dv_r,
            &probs_r,
            &ds_r,
            (block_size == 0 && ref_tiled).then_some(&lse_r),
            (block_size == 0 && ref_tiled).then_some(&out_r),
            seq as u32,
            heads as u32,
            head_dim as u32,
            scale,
            block_size,
            heads as u32,
        )
        .unwrap();
        ops.gqa_expand_backward(
            &mut enc,
            &dk_r,
            &dk_r_kv,
            seq as u32,
            heads as u32,
            kv_heads as u32,
            head_dim as u32,
        )
        .unwrap();
        ops.gqa_expand_backward(
            &mut enc,
            &dv_r,
            &dv_r_kv,
            seq as u32,
            heads as u32,
            kv_heads as u32,
            head_dim as u32,
        )
        .unwrap();
        queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).ok();

        let got_out = read(&device, &queue, &out_d, q_dim);
        let want_out = read(&device, &queue, &out_r, q_dim);
        let got_dq = read(&device, &queue, &dq_d, q_dim);
        let want_dq = read(&device, &queue, &dq_r, q_dim);
        let got_dk = read(&device, &queue, &dk_d, kv_dim);
        let want_dk = read(&device, &queue, &dk_r_kv, kv_dim);
        let got_dv = read(&device, &queue, &dv_d, kv_dim);
        let want_dv = read(&device, &queue, &dv_r_kv, kv_dim);
        for (name, got, want) in [
            ("out", &got_out, &want_out),
            ("dq", &got_dq, &want_dq),
            ("dk", &got_dk, &want_dk),
            ("dv", &got_dv, &want_dv),
        ] {
            let e = rel_err(got, want);
            eprintln!("direct GQA block_size={block_size} {name}: {e:.3e}");
            assert!(
                e <= 1e-5,
                "direct GQA block_size={block_size} {name} mismatch {e:.3e}"
            );
        }
    }
}
