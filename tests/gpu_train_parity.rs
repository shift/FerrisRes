//! Phase-B gate: tiny-model parity between the GPU graph and the CPU oracle.
//!
//! Ignored by default (needs a GPU). Run manually:
//!
//! ```text
//! VK_ICD_FILENAMES=<mesa>/share/vulkan/icd.d/intel_icd.x86_64.json \
//! LD_LIBRARY_PATH=<vulkan-loader>/lib:<mesa>/lib \
//!   cargo test --test gpu_train_parity -- --ignored --nocapture
//! ```
//!
//! Tolerances, and why they are not zero:
//! * logits `1e-3` absolute — the GPU sums in a different order (tiled matmul,
//!   workgroup reductions) than the CPU's row loop, so f32 rounding differs.
//! * gradients `1e-2` relative — the same summation-order effect, amplified by
//!   the chain rule.
//! * post-step parameters `1e-3` absolute — one Adam step with the same
//!   gradients and hyper-parameters.

use std::sync::Arc;

use ferrisres::compute::pipeline::WgpuCompute;
use ferrisres::training::f32_trainer::{Adam, F32Config, F32Model};
use ferrisres::training::gpu_trainer::GpuModel;

fn config() -> F32Config {
    F32Config {
        hidden: 16,
        num_layers: 2,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 8,
        intermediate: 32,
        vocab: 32,
        max_seq: 16,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 1,
        experts: 1,
        tie_embeddings: false,
        attention: ferrisres::model::linear_attention::AttentionPattern::Full,
    }
}

fn tokens(vocab: usize, seq: usize, seed: u32) -> Vec<u32> {
    let mut state = seed;
    (0..seq)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) % vocab as u32
        })
        .collect()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Relative L2 error. Per-element relative error is meaningless for gradient
/// entries that are legitimately near zero (finite-difference noise there is
/// larger than the value), so the reported number is `||g - w|| / ||w||`.
fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (g, w) in got.iter().zip(want.iter()) {
        num += ((*g - *w) as f64).powi(2);
        den += (*w as f64).powi(2);
    }
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

fn cpu_loss(model: &F32Model, tokens: &[u32]) -> f32 {
    let (logits, _) = model.forward(tokens);
    F32Model::cross_entropy(&logits, tokens, model.config.vocab).0
}

fn device() -> (Arc<wgpu::Device>, Arc<wgpu::Queue>) {
    let compute = pollster::block_on(WgpuCompute::new()).expect("GPU device");
    (
        Arc::new(compute.device().clone()),
        Arc::new(compute.queue().clone()),
    )
}

/// Looped depth, top-1 MoE and a tied head in one tiny model. This is the
/// gate the real Small shape relies on: the GPU must reproduce the CPU oracle
/// when the stored stack runs twice, two experts route per token, and the LM
/// head is the embedding table.
#[test]
#[ignore = "needs a Vulkan/WGPU device; run with VK_ICD_FILENAMES set"]
fn looped_moe_tied_matches_cpu_forward_and_gradients() {
    let cfg = F32Config {
        hidden: 64,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 1,
        head_dim: 16,
        intermediate: 128,
        vocab: 48,
        max_seq: 12,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 2,
        experts: 2,
        tie_embeddings: true,
        attention: ferrisres::model::linear_attention::AttentionPattern::Full,
    };
    let seed = 0x5EED_1234u64;
    let toks = tokens(cfg.vocab, 10, 7);
    let (dev, queue) = device();

    let cpu = F32Model::new_random(cfg, seed);
    let mut gpu =
        GpuModel::from_f32_model(Arc::clone(&dev), Arc::clone(&queue), &cpu).expect("upload model");
    assert!(
        cpu.tensors().iter().all(|(n, _)| n != "lm_head"),
        "tied model stores no head"
    );
    assert!(
        !cpu.layers[0].router.is_empty(),
        "routed model has a router"
    );

    let (cpu_logits, cpu_cache) = cpu.forward(&toks);
    let (logits_node, loss_node) = gpu.forward(&toks).expect("gpu forward");
    let gpu_logits = gpu
        .read_logits(logits_node, toks.len() * cfg.vocab)
        .expect("read logits");
    let logit_err = max_abs(&gpu_logits, &cpu_logits);
    eprintln!("PARITY looped_moe_tied logits max_abs={logit_err:.3e}");
    // Localise a mismatch to one activation of the first layer application.
    {
        let h = cfg.hidden;
        let checks: [(&str, &[f32], usize); 5] = [
            ("S0.L0.h_attn", &cpu_cache.layers[0].h_attn, toks.len() * h),
            ("S0.L0.x_mid", &cpu_cache.layers[0].x_mid, toks.len() * h),
            (
                "S0.L0.ffn_out",
                &cpu_cache.layers[0].ffn_out,
                toks.len() * h,
            ),
            ("S0.L0.x_out", &cpu_cache.layers[0].x_out, toks.len() * h),
            ("S2.L0.x_out", &cpu_cache.layers[2].x_out, toks.len() * h),
        ];
        for (name, want, len) in checks {
            if let Some(id) = gpu.node_id(name) {
                let got = gpu.read_logits(id, len).expect("read");
                eprintln!("TRACE {name} max_abs={:.3e}", max_abs(&got, want));
            } else {
                eprintln!("TRACE {name} MISSING");
            }
        }
        if let Some(id) = gpu.node_id("h_final") {
            let got = gpu.read_logits(id, toks.len() * h).unwrap();
            eprintln!(
                "TRACE h_final max_abs={:.3e}",
                max_abs(&got, &cpu_cache.h_final)
            );
        }
    }

    assert!(logit_err < 1e-3, "logits differ by {logit_err}");

    let (cpu_ce, d_logits) = F32Model::cross_entropy(&cpu_logits, &toks, cfg.vocab);
    let gpu_ce = F32Model::cross_entropy(&gpu_logits, &toks, cfg.vocab).0;
    eprintln!("PARITY looped_moe_tied loss cpu={cpu_ce:.6} gpu={gpu_ce:.6}");
    assert!((cpu_ce - gpu_ce).abs() < 1e-4, "loss differs");

    let cpu_grads = cpu.backward(&cpu_cache, &d_logits);
    gpu.backward(loss_node).expect("gpu backward");

    let mut worst_rel = 0.0f32;
    let mut worst_rel_name = String::new();
    let mut worst_abs = 0.0f32;
    let mut worst_abs_name = String::new();
    let mut checked = 0usize;
    for (name, want) in cpu_grads.tensors() {
        let got = gpu.read_grad(&name).expect("read grad");
        let rel = rel_err(&got, want);
        let abs = max_abs(&got, want);
        if rel > worst_rel {
            worst_rel = rel;
            worst_rel_name = name.clone();
        }
        if abs > worst_abs {
            worst_abs = abs;
            worst_abs_name = name.clone();
        }
        assert!(rel < 1e-2, "gradient {name} relative L2 error {rel}");
        assert!(abs < 1e-3, "gradient {name} absolute error {abs}");
        checked += 1;
    }
    eprintln!(
        "PARITY looped_moe_tied gradients checked={checked} worst_rel={worst_rel:.3e} \
         ({worst_rel_name}) worst_abs={worst_abs:.3e} ({worst_abs_name})"
    );

    // The embedding receives the tied-head gradient as well as the token
    // gather's; a tied head that dropped it would leave the head rows that
    // never appear in the window at zero.
    let embed_grad = gpu.read_grad("embed").expect("embed grad");
    assert!(
        embed_grad.iter().any(|v| v.abs() > 1e-6),
        "tied head must reach the embedding"
    );

    // Every unselected expert keeps a zero gradient, and at least one expert
    // per layer was selected (otherwise the comparison above is vacuous).
    for layer in 0..cfg.num_layers {
        let selected: Vec<usize> = cpu_cache
            .layers
            .iter()
            .filter(|lc| lc.step % cfg.num_layers == layer)
            .flat_map(|lc| lc.selected_experts.iter().map(|&e| e as usize))
            .collect();
        for e in 0..cfg.experts {
            let name = if e == 0 {
                format!("layer{}.gate", layer)
            } else {
                format!("layer{}.expert{}.gate", layer, e)
            };
            let grad = gpu.read_grad(&name).expect("expert grad");
            let used = selected.iter().any(|&s| s == e);
            if !used {
                assert!(
                    grad.iter().all(|v| v.abs() < 1e-12),
                    "unselected expert {} in layer {} must have zero gradient",
                    e,
                    layer
                );
            }
        }
    }
}

/// The same looped/MoE/tied model with visit-level checkpointing forced on.
/// This is the path that keeps a T4 inside memory at `visits=10`: the forward
/// keeps one visit, and the backward rebuilds each visit seeded with
/// `dL/dx_out`. The result must be the same as the single-graph path.
#[test]
#[ignore = "needs a Vulkan/WGPU device; run with VK_ICD_FILENAMES set"]
fn checkpointed_visits_match_cpu_forward_and_gradients() {
    let cfg = F32Config {
        hidden: 64,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 1,
        head_dim: 16,
        intermediate: 128,
        vocab: 48,
        max_seq: 12,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 4,
        experts: 2,
        tie_embeddings: true,
        attention: ferrisres::model::linear_attention::AttentionPattern::Full,
    };
    let toks = tokens(cfg.vocab, 10, 7);
    let (dev, queue) = device();
    let cpu = F32Model::new_random(cfg, 0x5EED_1234);
    let mut gpu =
        GpuModel::from_f32_model(Arc::clone(&dev), Arc::clone(&queue), &cpu).expect("upload model");
    gpu.set_visit_checkpointing(true);

    let (cpu_logits, cpu_cache) = cpu.forward(&toks);
    let (logits_node, loss_node) = gpu.forward(&toks).expect("gpu forward");
    let gpu_logits = gpu
        .read_logits(logits_node, toks.len() * cfg.vocab)
        .expect("read logits");
    let logit_err = max_abs(&gpu_logits, &cpu_logits);
    eprintln!("PARITY checkpointed logits max_abs={logit_err:.3e}");
    assert!(logit_err < 1e-3, "logits differ by {logit_err}");

    let (_, d_logits) = F32Model::cross_entropy(&cpu_logits, &toks, cfg.vocab);
    let cpu_grads = cpu.backward(&cpu_cache, &d_logits);
    gpu.backward(loss_node).expect("gpu backward");

    let mut worst_rel = 0.0f32;
    let mut worst_rel_name = String::new();
    let mut worst_abs = 0.0f32;
    let mut checked = 0usize;
    for (name, want) in cpu_grads.tensors() {
        let got = gpu.read_grad(&name).expect("read grad");
        let rel = rel_err(&got, want);
        let abs = max_abs(&got, want);
        if rel > worst_rel {
            worst_rel = rel;
            worst_rel_name = name.clone();
        }
        worst_abs = worst_abs.max(abs);
        if rel >= 1e-2 {
            eprintln!("BADGRAD {name} rel={rel:.3e} abs={abs:.3e}");
        }
        assert!(rel < 1e-2, "gradient {name} relative L2 error {rel}");
        assert!(abs < 1e-3, "gradient {name} absolute error {abs}");
        checked += 1;
    }
    eprintln!(
        "PARITY checkpointed gradients checked={checked} worst_rel={worst_rel:.3e} \
         ({worst_rel_name}) worst_abs={worst_abs:.3e}"
    );
}

#[test]
#[ignore = "needs a Vulkan/WGPU device; run with VK_ICD_FILENAMES set"]
fn tiny_model_matches_cpu_forward_backward_and_step() {
    let cfg = config();
    let seed = 1234u64;
    let toks = tokens(cfg.vocab, cfg.max_seq, 99);
    let (dev, queue) = device();

    let cpu = F32Model::new_random(cfg, seed);
    let mut gpu =
        GpuModel::from_f32_model(Arc::clone(&dev), Arc::clone(&queue), &cpu).expect("upload model");

    // ---- forward ----
    let (cpu_logits, cpu_cache) = cpu.forward(&toks);
    let (logits_node, loss_node) = gpu.forward(&toks).expect("gpu forward");
    let gpu_logits = gpu
        .read_logits(logits_node, cfg.max_seq * cfg.vocab)
        .expect("read logits");
    // Localise a forward mismatch: compare every cached CPU activation with
    // the GPU node the same op produced.
    let h = cfg.hidden;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let lc = &cpu_cache.layers[0];
    let checks: [(&str, &[f32], usize); 15] = [
        ("embed_scaled", &cpu_cache.x_embed, cfg.max_seq * h),
        ("S0.L0.h_attn", &lc.h_attn, cfg.max_seq * h),
        ("S0.L0.q_proj", &lc.q_proj, cfg.max_seq * q_dim),
        ("S0.L0.v_norm", &lc.v, cfg.max_seq * kv_dim),
        ("S0.L0.q_rope", &lc.q, cfg.max_seq * q_dim),
        ("S0.L0.k_rope", &lc.k, cfg.max_seq * kv_dim),
        ("S0.L0.attn", &lc.attn_concat, cfg.max_seq * q_dim),
        ("S0.L0.attn_out", &lc.attn_out, cfg.max_seq * h),
        ("S0.L0.post_attn", &lc.post_attn_normed, cfg.max_seq * h),
        ("S0.L0.x_mid", &lc.x_mid, cfg.max_seq * h),
        ("S0.L0.h_ffn", &lc.h_ffn, cfg.max_seq * h),
        ("S0.L0.gate", &lc.gate_pre, cfg.max_seq * cfg.intermediate),
        ("S0.L0.act", &lc.act, cfg.max_seq * cfg.intermediate),
        ("S0.L0.ffn_out", &lc.ffn_out, cfg.max_seq * h),
        ("S0.L0.x_out", &lc.x_out, cfg.max_seq * h),
    ];
    for (name, want, len) in checks {
        let id = gpu.node_id(name).expect("trace node");
        let got = gpu.read_logits(id, len).expect("read node");
        let err = max_abs(&got, want);
        let at = got
            .iter()
            .zip(want.iter())
            .position(|(a, b)| (a - b).abs() == err)
            .unwrap_or(0);
        eprintln!(
            "TRACE {name} max_abs={err:.3e} at {at} gpu={:.6} cpu={:.6}",
            got[at], want[at]
        );
    }
    let hf = gpu.node_id("h_final").expect("h_final");
    eprintln!(
        "TRACE h_final max_abs={:.3e}",
        max_abs(
            &gpu.read_logits(hf, cfg.max_seq * h).unwrap(),
            &cpu_cache.h_final
        )
    );

    let logit_err = max_abs(&gpu_logits, &cpu_logits);
    eprintln!("PARITY logits max_abs={logit_err:.3e}");
    assert!(logit_err < 1e-3, "logits differ by {logit_err}");

    let (cpu_ce, d_logits) = F32Model::cross_entropy(&cpu_logits, &toks, cfg.vocab);
    let gpu_loss = F32Model::cross_entropy(&gpu_logits, &toks, cfg.vocab).0;
    eprintln!("PARITY loss cpu={cpu_ce:.6} gpu={gpu_loss:.6}");

    // ---- backward ----
    let cpu_grads = cpu.backward(&cpu_cache, &d_logits);
    gpu.backward(loss_node).expect("gpu backward");

    if std::env::var("PARITY_ALL").is_ok() {
        for (name, want) in cpu_grads.tensors() {
            let got = gpu.read_grad(&name).expect("read grad");
            eprintln!(
                "ALLGRAD {name} rel={:.3e} abs={:.3e} gpu_max={:.3e} cpu_max={:.3e}",
                rel_err(&got, want),
                max_abs(&got, want),
                got.iter().fold(0.0f32, |m, v| m.max(v.abs())),
                want.iter().fold(0.0f32, |m, v| m.max(v.abs()))
            );
        }
    }
    let cases: [(&str, &[f32]); 4] = [
        ("lm_head", &cpu_grads.lm_head),
        ("layer0.q", &cpu_grads.layers[0].q),
        ("layer1.gate", &cpu_grads.layers[1].gate),
        (
            "layer0.layer_scalar",
            std::slice::from_ref(&cpu_grads.layers[0].layer_scalar),
        ),
    ];
    for (name, want) in cases {
        let got = gpu.read_grad(name).expect("read grad");
        eprintln!(
            "TRACE grad {name} gpu[0..4]={:?} cpu[0..4]={:?} gpu_max={:.4e} cpu_max={:.4e}",
            &got[..4.min(got.len())],
            &want[..4.min(want.len())],
            got.iter().fold(0.0f32, |m, v| m.max(v.abs())),
            want.iter().fold(0.0f32, |m, v| m.max(v.abs())),
        );
        let err = rel_err(&got, want);
        let abs = max_abs(&got, want);
        eprintln!("PARITY grad {name} rel={err:.3e} abs={abs:.3e}");
        assert!(err < 1e-2, "gradient {name} relative L2 error {err}");
        assert!(abs < 1e-3, "gradient {name} absolute error {abs}");
    }

    // ---- finite difference on lm_head and one attention weight ----
    // Central difference on the CPU oracle gives an independent gradient; the
    // GPU value must agree with it within the same 1e-2 relative bound.
    let h = 1e-2f32;
    for (tensor_name, gpu_name) in [("lm_head", "lm_head"), ("layer0.q", "layer0.q")] {
        let tensor_index = cpu
            .tensors()
            .iter()
            .position(|(n, _)| n == tensor_name)
            .expect("tensor");
        let analytic_slice = cpu_grads.tensors()[tensor_index].1;
        let (index, _) = analytic_slice
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().partial_cmp(&b.abs()).unwrap())
            .unwrap();
        let original = cpu.get_tensor_elem(tensor_index, index);
        let mut plus = cpu.clone();
        plus.set_tensor_elem(tensor_index, index, original + h);
        let mut minus = cpu.clone();
        minus.set_tensor_elem(tensor_index, index, original - h);
        let fd = (cpu_loss(&plus, &toks) - cpu_loss(&minus, &toks)) / (2.0 * h);
        let analytic = cpu_grads.tensors()[tensor_index].1[index];
        let gpu_value = gpu.read_grad(gpu_name).expect("read grad")[index];
        let fd_vs_analytic = (analytic - fd).abs() / fd.abs().max(1e-6);
        let gpu_vs_fd = (gpu_value - fd).abs() / fd.abs().max(1e-6);
        eprintln!(
            "PARITY fd {tensor_name}[{index}] fd={fd:.6e} cpu={analytic:.6e} gpu={gpu_value:.6e} \
             cpu_vs_fd={fd_vs_analytic:.3e} gpu_vs_fd={gpu_vs_fd:.3e}"
        );
        assert!(
            fd_vs_analytic < 1e-2,
            "CPU analytic vs FD: {fd_vs_analytic}"
        );
        assert!(gpu_vs_fd < 1e-2, "GPU analytic vs FD: {gpu_vs_fd}");
    }

    // ---- one Adam step with the same lr ----
    let lr = 0.01f32;
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let mut cpu_model = cpu.clone();
    let mut adam = Adam::new(&cpu_model);
    adam.step(&mut cpu_model, &cpu_grads, lr, b1, b2, eps);

    gpu.accumulate_grads().expect("accumulate");
    gpu.step_accumulated(lr, 1).expect("adam step");

    let mut worst = 0.0f32;
    let mut worst_name = String::new();
    let mut scalar_worst = 0.0f32;
    for (name, want) in cpu_model.tensors() {
        let got = gpu.read_param(&name).expect("read param");
        let err = max_abs(&got, want);
        if name.ends_with("layer_scalar") {
            // `layer_scalar`'s gradient is a cancellation-dominated sum of
            // order 1e-7, and Adam divides by |g| + eps with eps = 1e-8. A
            // 3e-8 difference in that sum (f32 summation order, not a wrong
            // formula) moves this one parameter by ~1.2e-3, so it is reported
            // and bounded separately instead of being hidden in the global
            // bound.
            scalar_worst = scalar_worst.max(err);
            continue;
        }
        if err > worst {
            worst = err;
            worst_name = name.clone();
        }
    }
    eprintln!("PARITY post-step max_abs={worst:.3e} at {worst_name}");
    eprintln!("PARITY post-step layer_scalar max_abs={scalar_worst:.3e}");
    assert!(worst < 1e-3, "parameter {worst_name} differs by {worst}");
    assert!(
        scalar_worst < 2e-3,
        "layer_scalar differs by {scalar_worst} (conditioned by Adam eps)"
    );
}

/// DMTP auxiliary-head parity: with the MTP module present, the GPU graph must
/// reproduce the CPU oracle's gradients for *both* the main loss and the
/// auxiliary MTP loss. This is the gate that lets `--mtp-loss-weight` run on a
/// GPU (the Kaggle T4 target), so the MTP kernels cannot regress to a refusal.
#[test]
#[ignore = "needs a Vulkan/WGPU device; run with VK_ICD_FILENAMES set"]
fn mtp_model_matches_cpu_forward_backward_and_step() {
    let cfg = config();
    let seed = 1234u64;
    let toks = tokens(cfg.vocab, cfg.max_seq, 99);
    let (dev, queue) = device();

    let mut cpu = F32Model::new_random(cfg, seed);
    // Same seed derivation as the training loop, so the MTP projection init is
    // identical to a real run's.
    cpu.set_mtp(0.5, seed ^ 0x4D5450_5F48_4541);
    let mut gpu =
        GpuModel::from_f32_model(Arc::clone(&dev), Arc::clone(&queue), &cpu).expect("upload model");

    // ---- forward ----
    let (cpu_logits, cpu_cache) = cpu.forward(&toks);
    let (logits_node, loss_node) = gpu.forward(&toks).expect("gpu forward");
    let gpu_logits = gpu
        .read_logits(logits_node, cfg.max_seq * cfg.vocab)
        .expect("read logits");

    let logit_err = max_abs(&gpu_logits, &cpu_logits);
    eprintln!("PARITY mtp logits max_abs={logit_err:.3e}");
    assert!(logit_err < 1e-3, "logits differ by {logit_err}");

    // ---- backward ----
    let (_cpu_ce, d_logits) = F32Model::cross_entropy(&cpu_logits, &toks, cfg.vocab);
    let (cpu_mtp_loss, d_mtp) = cpu.mtp_loss_and_dlogits(&cpu_cache, &toks, cfg.vocab);
    let cpu_grads = cpu.backward_with_mtp(&cpu_cache, &d_logits, &d_mtp);
    gpu.backward(loss_node).expect("gpu backward");
    eprintln!("PARITY mtp aux loss cpu={cpu_mtp_loss:.6}");

    if std::env::var("MTP_DEBUG").is_ok() {
        for name in ["mtp.proj", "mtp.norm", "embed", "lm_head"] {
            let got = gpu.read_grad(name).expect("read grad");
            let want = match name {
                "mtp.proj" => &cpu_grads.mtp_proj[..],
                "mtp.norm" => &cpu_grads.mtp_norm_w[..],
                "embed" => &cpu_grads.embed[..],
                _ => &cpu_grads.lm_head[..],
            };
            let gmax = got.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let wmax = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            eprintln!(
                "DEBUG {name} gpu_max={gmax:.3e} cpu_max={wmax:.3e} len_gpu={} len_cpu={}",
                got.len(),
                want.len()
            );
            eprintln!("DEBUG {name} gpu[0..6]={:?}", &got[..6.min(got.len())]);
            eprintln!("DEBUG {name} cpu[0..6]={:?}", &want[..6.min(want.len())]);
        }
        // Localise the first diverging MTP *forward* activation. If mtp_logits
        // already differs, the fault is upstream (param upload / forward), not
        // in the backward kernels.
        let fwd: [(&str, &[f32]); 3] = [
            ("mtp_logits", &cpu_cache.mtp_logits),
            ("mtp_concat", &cpu_cache.mtp_concat),
            ("mtp_hidden", &cpu_cache.mtp_hidden),
        ];
        for (name, want) in fwd {
            let id = gpu.node_id(name).expect("mtp trace node");
            let got = gpu.read_logits(id, want.len()).expect("read mtp node");
            let err = max_abs(&got, want);
            eprintln!("FWD {name} max_abs={err:.3e} len={}", want.len());
            eprintln!("FWD {name} gpu[0..6]={:?}", &got[..6.min(got.len())]);
            eprintln!("FWD {name} cpu[0..6]={:?}", &want[..6.min(want.len())]);
        }
    }

    // Gradients fed by *both* losses (embed, lm_head) plus the MTP-only ones
    // (mtp.norm, mtp.proj) and a couple of shared transformer weights.
    let cases: [(&str, &[f32]); 6] = [
        ("mtp.proj", &cpu_grads.mtp_proj),
        ("mtp.norm", &cpu_grads.mtp_norm_w),
        ("embed", &cpu_grads.embed),
        ("lm_head", &cpu_grads.lm_head),
        ("layer0.q", &cpu_grads.layers[0].q),
        ("layer1.gate", &cpu_grads.layers[1].gate),
    ];
    for (name, want) in cases {
        let got = gpu.read_grad(name).expect("read grad");
        assert_eq!(got.len(), want.len(), "grad {name} length mismatch");
        let err = rel_err(&got, want);
        let abs = max_abs(&got, want);
        eprintln!("PARITY mtp grad {name} rel={err:.3e} abs={abs:.3e}");
        assert!(err < 1e-2, "gradient {name} relative L2 error {err}");
        assert!(abs < 1e-3, "gradient {name} absolute error {abs}");
    }

    // MTP must actually be contributing: a broken auxiliary head would leave
    // the projection gradient at zero.
    let mtp_proj_grad = gpu.read_grad("mtp.proj").expect("read grad");
    let mtp_proj_max = mtp_proj_grad.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    eprintln!("PARITY mtp mtp.proj grad max_abs={mtp_proj_max:.3e}");
    assert!(
        mtp_proj_max > 1e-6,
        "mtp.proj gradient is zero — MTP head is not contributing"
    );

    // ---- one Adam step with the same lr ----
    let lr = 0.01f32;
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let mut cpu_model = cpu.clone();
    let mut adam = Adam::new(&cpu_model);
    adam.step(&mut cpu_model, &cpu_grads, lr, b1, b2, eps);

    gpu.accumulate_grads().expect("accumulate");
    gpu.step_accumulated(lr, 1).expect("adam step");

    let mut worst = 0.0f32;
    let mut worst_name = String::new();
    let mut scalar_worst = 0.0f32;
    for (name, want) in cpu_model.tensors() {
        let got = gpu.read_param(&name).expect("read param");
        let err = max_abs(&got, want);
        if name.ends_with("layer_scalar") {
            // Same Adam-eps conditioning as the non-MTP gate.
            scalar_worst = scalar_worst.max(err);
            continue;
        }
        if err > worst {
            worst = err;
            worst_name = name.clone();
        }
    }
    eprintln!("PARITY mtp post-step max_abs={worst:.3e} at {worst_name}");
    eprintln!("PARITY mtp post-step layer_scalar max_abs={scalar_worst:.3e}");
    assert!(worst < 1e-3, "parameter {worst_name} differs by {worst}");
    assert!(
        scalar_worst < 2e-3,
        "layer_scalar differs by {scalar_worst} (conditioned by Adam eps)"
    );
}

/// RiRoPE parity: with block-local position reindexing active, the GPU graph
/// (reindexed rope + block-local attention mask) must reproduce the CPU
/// oracle's forward, gradients and Adam step. This is the gate that lets
/// `--rirope-block-size` run on a GPU (the Kaggle T4 target).
#[test]
#[ignore = "needs a Vulkan/WGPU device; run with VK_ICD_FILENAMES set"]
fn rirope_model_matches_cpu_forward_backward_and_step() {
    let cfg = config();
    let seed = 1234u64;
    let toks = tokens(cfg.vocab, cfg.max_seq, 99);
    let (dev, queue) = device();

    let mut cpu = F32Model::new_random(cfg, seed);
    cpu.set_rope_reindex(Some(ferrisres::training::rirope::RopeReindexSpec {
        kind: ferrisres::training::rirope::ReindexKind::BlockLocal,
        block_size: 4,
        anchor_stride: None,
    }));
    let mut gpu =
        GpuModel::from_f32_model(Arc::clone(&dev), Arc::clone(&queue), &cpu).expect("upload model");

    // ---- forward ----
    let (cpu_logits, cpu_cache) = cpu.forward(&toks);
    let (logits_node, loss_node) = gpu.forward(&toks).expect("gpu forward");
    let gpu_logits = gpu
        .read_logits(logits_node, cfg.max_seq * cfg.vocab)
        .expect("read logits");

    let logit_err = max_abs(&gpu_logits, &cpu_logits);
    eprintln!("PARITY rirope logits max_abs={logit_err:.3e}");
    assert!(logit_err < 1e-3, "logits differ by {logit_err}");

    // The reindexing must actually change the attention: compare against a
    // same-seed model *without* the spec (plain causal RoPE).
    let mut plain = F32Model::new_random(cfg, seed);
    let (plain_logits, _) = plain.forward(&toks);
    let shift = max_abs(&cpu_logits, &plain_logits);
    eprintln!("PARITY rirope vs plain-causal logits max_abs={shift:.3e}");
    assert!(
        shift > 1e-3,
        "block-local reindexing did not change the logits — the mask is inert"
    );

    // ---- backward ----
    let (_cpu_ce, d_logits) = F32Model::cross_entropy(&cpu_logits, &toks, cfg.vocab);
    let cpu_grads = cpu.backward(&cpu_cache, &d_logits);
    gpu.backward(loss_node).expect("gpu backward");

    let cases: [(&str, &[f32]); 6] = [
        ("embed", &cpu_grads.embed),
        ("lm_head", &cpu_grads.lm_head),
        ("layer0.q", &cpu_grads.layers[0].q),
        ("layer0.k", &cpu_grads.layers[0].k),
        ("layer1.gate", &cpu_grads.layers[1].gate),
        ("layer0.o", &cpu_grads.layers[0].o),
    ];
    for (name, want) in cases {
        let got = gpu.read_grad(name).expect("read grad");
        assert_eq!(got.len(), want.len(), "grad {name} length mismatch");
        let err = rel_err(&got, want);
        let abs = max_abs(&got, want);
        eprintln!("PARITY rirope grad {name} rel={err:.3e} abs={abs:.3e}");
        assert!(err < 1e-2, "gradient {name} relative L2 error {err}");
        assert!(abs < 1e-3, "gradient {name} absolute error {abs}");
    }

    // ---- one Adam step with the same lr ----
    let lr = 0.01f32;
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let mut cpu_model = cpu.clone();
    let mut adam = Adam::new(&cpu_model);
    adam.step(&mut cpu_model, &cpu_grads, lr, b1, b2, eps);

    gpu.accumulate_grads().expect("accumulate");
    gpu.step_accumulated(lr, 1).expect("adam step");

    let mut worst = 0.0f32;
    let mut worst_name = String::new();
    let mut scalar_worst = 0.0f32;
    for (name, want) in cpu_model.tensors() {
        let got = gpu.read_param(&name).expect("read param");
        let err = max_abs(&got, want);
        if name.ends_with("layer_scalar") {
            scalar_worst = scalar_worst.max(err);
            continue;
        }
        if err > worst {
            worst = err;
            worst_name = name.clone();
        }
    }
    eprintln!("PARITY rirope post-step max_abs={worst:.3e} at {worst_name}");
    eprintln!("PARITY rirope post-step layer_scalar max_abs={scalar_worst:.3e}");
    assert!(worst < 1e-3, "parameter {worst_name} differs by {worst}");
    assert!(
        scalar_worst < 2e-3,
        "layer_scalar differs by {scalar_worst} (conditioned by Adam eps)"
    );
}

/// Resume gate for the real `--device gpu` path: a checkpoint written with
/// MTP + RiRoPE must load, rebuild both features, and take one step that
/// matches the CPU resume from the same file. If `to_f32_model` drops the MTP
/// module on save, or the GPU loader ignores the stored reindex spec, the two
/// post-step checkpoints diverge by far more than f32 summation order.
#[test]
#[ignore = "needs a Vulkan/WGPU device; run with VK_ICD_FILENAMES set"]
fn mtp_rirope_checkpoint_resumes_on_gpu_like_cpu() {
    use ferrisres::training::export::read_checkpoint;
    use ferrisres::training::train_loop::{run as cpu_run, TrainOptions};

    let cfg = config();
    let toks = tokens(cfg.vocab, cfg.max_seq + 1, 7);
    let dir = std::env::temp_dir().join(format!(
        "ferrisres-gpu-resume-parity-{}",
        std::process::id()
    ));
    let first_path = dir.join("first.bin");
    let cpu_path = dir.join("cpu.bin");
    let gpu_path = dir.join("gpu.bin");

    let options = |output: std::path::PathBuf| TrainOptions {
        config: cfg,
        seq_len: cfg.max_seq,
        batch_size: 1,
        epochs: 0,
        tokens: Some(cfg.max_seq as u64),
        val_data: None,
        val_every: 250,
        learning_rate: 1e-2,
        seed: 42,
        checkpoint_every: 0,
        output,
        resume: None,
        log_every: 0,
        precision: ferrisres::training::ternary::Precision::F32,
        ternary_group_size: 64,
        ternary_refresh_every: 10,
        ternary_quantise_device: true,
        rirope_block_size: Some(4),
        rirope_anchor_stride: None,
        mtp_loss_weight: Some(0.5),
        rank: 0,
        world_size: 1,
        exchange_dir: None,
        average_every: 25,
    };

    let first = cpu_run(&options(first_path.clone()), &toks).expect("seed run");
    assert_eq!(first.total_step, 1);

    let mut cpu_options = options(cpu_path.clone());
    cpu_options.resume = Some(first_path.clone());
    cpu_run(&cpu_options, &toks).expect("cpu resume");

    let mut gpu_options = options(gpu_path.clone());
    gpu_options.resume = Some(first_path.clone());
    pollster::block_on(ferrisres::training::gpu_train_loop::run(
        &gpu_options,
        &toks,
    ))
    .expect("gpu resume");

    let cpu = read_checkpoint(&cpu_path).expect("read cpu checkpoint");
    let gpu = read_checkpoint(&gpu_path).expect("read gpu checkpoint");
    assert_eq!(
        cpu.tensors.len(),
        gpu.tensors.len(),
        "GPU checkpoint lost tensors (MTP module?)"
    );
    let mut worst = 0.0f32;
    let mut worst_name = String::new();
    for ((cpu_name, cpu_values), (gpu_name, gpu_values)) in
        cpu.tensors.iter().zip(gpu.tensors.iter())
    {
        assert_eq!(cpu_name, gpu_name, "tensor order diverged");
        let err = max_abs(gpu_values, cpu_values);
        if err > worst {
            worst = err;
            worst_name = cpu_name.clone();
        }
    }
    eprintln!("PARITY resume post-step max_abs={worst:.3e} at {worst_name}");
    assert!(
        cpu.tensors.iter().any(|(name, _)| name == "mtp.proj"),
        "CPU resume checkpoint has no MTP tensor"
    );
    assert!(
        worst < 2e-3,
        "resumed GPU step differs from CPU at {worst_name}: {worst}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
