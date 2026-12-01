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
                dp[s] = (0..head_dim)
                    .map(|d| dout[base + d] * v[kb + d])
                    .sum();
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
    for (name, e) in [
        ("fwd", fwd),
        ("dq", e_dq),
        ("dk", e_dk),
        ("dv", e_dv),
    ] {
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
    ops.tied_head_forward(
        &mut enc,
        &hb,
        &eb,
        &logitsb,
        m as u32,
        k as u32,
        n as u32,
    )
    .unwrap();
    ops.tied_head_backward(
        &mut enc,
        &db,
        &eb,
        &hb,
        &dhb,
        &dembedb,
        m as u32,
        k as u32,
        n as u32,
    )
    .unwrap();
    queue.submit([enc.finish()]);
    device.poll(wgpu::PollType::wait_indefinitely()).ok();

    let e_logits = rel_err(&read(&device, &queue, &logitsb, m * n), &logits);
    let e_dh = rel_err(&read(&device, &queue, &dhb, m * k), &dh);
    let e_dembed = rel_err(&read(&device, &queue, &dembedb, n * k), &dembed);
    eprintln!(
        "tied head {m}x{k}x{n}: logits={e_logits:.2e} dh={e_dh:.2e} dembed={e_dembed:.2e}"
    );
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
            let old_c = GpuBuffer::zeros(&device, &queue, (rows * cols * 4) as usize, Some("c")).unwrap();
            let new_c = GpuBuffer::zeros(&device, &queue, (rows * cols * 4) as usize, Some("c")).unwrap();
            let mut enc =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            match product {
                "nn" => {
                    old.dispatch_nn(&mut enc, &a_g, &b_g, &old_c, m, k, n).unwrap();
                    new.dispatch_nn(&mut enc, &a_g, &b_g, &new_c, m, k, n).unwrap();
                }
                "nt" => {
                    old.dispatch_nt(&mut enc, &a_g, &b_g, &old_c, m, k, n).unwrap();
                    new.dispatch_nt(&mut enc, &a_g, &b_g, &new_c, m, k, n).unwrap();
                }
                _ => {
                    old.dispatch_tn(&mut enc, &a_g, &b_g, &old_c, m, k, n).unwrap();
                    new.dispatch_tn(&mut enc, &a_g, &b_g, &new_c, m, k, n).unwrap();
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
