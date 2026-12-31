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
        loop_range: None,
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
        moe_load_balance_weight: 0.0,
        rank: 0,
        world_size: 1,
        exchange_dir: None,
        average_every: 25,
        exchange_timeout: std::time::Duration::from_secs(60),
        grad_clip: 0.0,
        visit_sample: None,
        latent_bf16: false,
        adam_int8: false,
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

// ---------------------------------------------------------------------------
// 768-wide divergence diagnostic (gap #c in docs/training-gaps.md)
// ---------------------------------------------------------------------------

/// The shape from the field report: 768 hidden, one stored layer, 32 tokens,
/// 20-30 Adam steps at lr=3e-3. The CPU oracle converges at 1e-4 and diverges at
/// 3e-3; the GPU was reported to diverge at 3e-3. This test does not assert a
/// fix — it prints the per-step losses, the first divergence step, and the
/// gradient/parameter/Adam-moment differences, so the cause can be named.
#[test]
#[ignore = "diagnostic; needs a Vulkan/WGPU device"]
fn diagnostic_768_wide_divergence_against_cpu_oracle() {
    let cfg = F32Config {
        hidden: 768,
        num_layers: 1,
        num_heads: 8,
        num_kv_heads: 2,
        head_dim: 96,
        intermediate: 1024,
        vocab: 1024,
        max_seq: 32,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 1,
        experts: 1,
        tie_embeddings: false,
        attention: ferrisres::model::linear_attention::AttentionPattern::Full,
    };
    let seed = 0x7680_5EEDu64;
    let seq = cfg.max_seq;
    let toks = tokens(cfg.vocab, seq, 0x768);
    let (dev, queue) = device();

    let lr = 3e-3f32;
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let steps = 25usize;

    let mut cpu = F32Model::new_random(cfg, seed);
    let mut adam = Adam::new(&cpu);
    let mut gpu =
        GpuModel::from_f32_model(Arc::clone(&dev), Arc::clone(&queue), &cpu).expect("upload model");

    // CPU Adam offsets, in the exact tensor order `Adam::step` walks.
    let mut cpu_offsets: Vec<(String, usize, usize)> = Vec::new();
    let mut off = 0usize;
    for (name, values) in cpu.tensors() {
        cpu_offsets.push((name.clone(), off, values.len()));
        off += values.len();
    }

    let mut first_divergence: Option<(usize, f32, f32)> = None;
    for step in 1..=steps {
        // ---- CPU oracle ----
        let (cpu_logits, cache) = cpu.forward(&toks);
        let (cpu_loss, d_logits) = F32Model::cross_entropy(&cpu_logits, &toks, cfg.vocab);
        let cpu_grads = cpu.backward(&cache, &d_logits);

        // ---- GPU path ----
        let (logits_node, loss_node) = gpu.forward(&toks).expect("gpu forward");
        let gpu_logits = gpu
            .read_logits(logits_node, seq * cfg.vocab)
            .expect("read logits");
        let gpu_loss = F32Model::cross_entropy(&gpu_logits, &toks, cfg.vocab).0;
        gpu.backward(loss_node).expect("gpu backward");

        // ---- gradients, before the step ----
        let mut grad_worst_rel = 0.0f32;
        let mut grad_worst_rel_name = String::new();
        let mut grad_worst_abs = 0.0f32;
        let mut grad_worst_abs_name = String::new();
        for (name, want) in cpu_grads.tensors() {
            let got = gpu.read_grad(&name).expect("read grad");
            let rel = rel_err(&got, want);
            let abs = max_abs(&got, want);
            if rel > grad_worst_rel {
                grad_worst_rel = rel;
                grad_worst_rel_name = name.clone();
            }
            if abs > grad_worst_abs {
                grad_worst_abs = abs;
                grad_worst_abs_name = name.clone();
            }
        }

        let pre_cpu: Vec<(String, Vec<f32>)> = cpu
            .tensors()
            .iter()
            .map(|(n, v)| (n.clone(), v.to_vec()))
            .collect();
        let pre_gpu: Vec<(String, Vec<f32>)> = cpu
            .tensors()
            .iter()
            .map(|(n, _)| (n.clone(), gpu.read_param(n).expect("read param")))
            .collect();

        // ---- one Adam step on each ----
        adam.step(&mut cpu, &cpu_grads, lr, b1, b2, eps);
        gpu.accumulate_grads().expect("accumulate");
        gpu.step_accumulated(lr, 1).expect("adam step");

        // ---- post-step parameters and update magnitudes ----
        let mut param_worst_abs = 0.0f32;
        let mut param_worst_abs_name = String::new();
        let mut update_worst_rel = 0.0f32;
        let mut update_worst_rel_name = String::new();
        let mut largest_cpu_update = 0.0f32;
        let mut largest_gpu_update = 0.0f32;
        for ((name, want), (gname, gpre)) in cpu.tensors().iter().zip(pre_gpu.iter()) {
            assert_eq!(name, gname);
            let got = gpu.read_param(name).expect("read param after step");
            let abs = max_abs(&got, want);
            if abs > param_worst_abs {
                param_worst_abs = abs;
                param_worst_abs_name = name.clone();
            }
            let cpu_before = pre_cpu
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, v)| v)
                .expect("cpu pre-step tensor");
            let cpu_update = max_abs(want, cpu_before);
            let gpu_update = max_abs(&got, gpre);
            let rel = (gpu_update - cpu_update).abs() / cpu_update.max(1e-12);
            if rel > update_worst_rel {
                update_worst_rel = rel;
                update_worst_rel_name = name.clone();
            }
            largest_cpu_update = largest_cpu_update.max(cpu_update);
            largest_gpu_update = largest_gpu_update.max(gpu_update);
        }

        // ---- Adam moments at steps 1-3 ----
        if step <= 3 {
            let mut worst_m = 0.0f32;
            let mut worst_m_name = String::new();
            let mut worst_v = 0.0f32;
            let mut worst_v_name = String::new();
            for (name, offset, len) in &cpu_offsets {
                let (gm, gv) = gpu.adam.read_state(name, *len).expect("read adam state");
                let m = rel_err(&gm, &adam.m[*offset..*offset + len]);
                let v = rel_err(&gv, &adam.v[*offset..*offset + len]);
                if m > worst_m {
                    worst_m = m;
                    worst_m_name = name.clone();
                }
                if v > worst_v {
                    worst_v = v;
                    worst_v_name = name.clone();
                }
            }
            eprintln!(
                "DIAG step={step} adam m worst_rel={worst_m:.3e} ({worst_m_name}) \
                 v worst_rel={worst_v:.3e} ({worst_v_name})"
            );
        }

        eprintln!(
            "DIAG step={step} loss_cpu={cpu_loss:.6} loss_gpu={gpu_loss:.6} \
             dloss={:.3e} grad_rel={grad_worst_rel:.3e} ({grad_worst_rel_name}) \
             grad_abs={grad_worst_abs:.3e} ({grad_worst_abs_name}) \
             param_abs={param_worst_abs:.3e} ({param_worst_abs_name}) \
             update_rel={update_worst_rel:.3e} ({update_worst_rel_name}) \
             max_update_cpu={largest_cpu_update:.3e} max_update_gpu={largest_gpu_update:.3e}",
            (cpu_loss - gpu_loss).abs()
        );

        if first_divergence.is_none() && (cpu_loss - gpu_loss).abs() > 1e-2 {
            first_divergence = Some((step, cpu_loss, gpu_loss));
        }

        gpu.reset_accumulators().expect("reset accumulators");
    }

    match first_divergence {
        Some((step, cpu_loss, gpu_loss)) => eprintln!(
            "DIAG RESULT: first loss divergence at step {step}: cpu={cpu_loss:.6} gpu={gpu_loss:.6}"
        ),
        None => eprintln!("DIAG RESULT: no loss divergence > 1e-2 over {steps} steps at lr={lr}"),
    }
}

/// Time a 768-wide x 256-token GPU forward, matching the shape that lost the
/// iGPU in the field report. lavapipe has no watchdog, so a pass here does not
/// clear the device-loss report; it only records what the software device did.
#[test]
#[ignore = "diagnostic; needs a Vulkan/WGPU device"]
fn diagnostic_768_wide_256_token_forward_timing() {
    let cfg = F32Config {
        hidden: 768,
        num_layers: 1,
        num_heads: 8,
        num_kv_heads: 2,
        head_dim: 96,
        intermediate: 1024,
        vocab: 1024,
        max_seq: 256,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 1,
        experts: 1,
        tie_embeddings: false,
        attention: ferrisres::model::linear_attention::AttentionPattern::Full,
    };
    let toks = tokens(cfg.vocab, cfg.max_seq, 0x768);
    let (dev, queue) = device();
    let cpu = F32Model::new_random(cfg, 0x7680_5EED);
    let mut gpu =
        GpuModel::from_f32_model(Arc::clone(&dev), Arc::clone(&queue), &cpu).expect("upload model");

    let started = std::time::Instant::now();
    match gpu.forward(&toks) {
        Ok((logits_node, _loss)) => {
            let elapsed = started.elapsed();
            let read = gpu.read_logits(logits_node, toks.len() * cfg.vocab);
            eprintln!(
                "DIAG 768x256 forward ok: {:.3}s, logits_read={:?}",
                elapsed.as_secs_f64(),
                read.map(|v| v.len())
            );
        }
        Err(err) => eprintln!("DIAG 768x256 forward FAILED: {err}"),
    }
}

/// Localise the step-1 discrepancy the divergence diagnostic showed: with the
/// same gradients the GPU's post-step parameter differs from the CPU's by up to
/// `2 * lr`, which means some individual element was updated with the opposite
/// sign. This prints the offending tensor, index, pre/post value, gradient and
/// Adam moments on both sides, plus whether the disagreement is a contiguous
/// range (a buffer-layout/offset bug) or scattered (a numerics bug).
#[test]
#[ignore = "diagnostic; needs a Vulkan/WGPU device"]
fn diagnostic_768_step1_tensor_misalignment() {
    let cfg = F32Config {
        hidden: 768,
        num_layers: 1,
        num_heads: 8,
        num_kv_heads: 2,
        head_dim: 96,
        intermediate: 1024,
        vocab: 1024,
        max_seq: 32,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 1,
        experts: 1,
        tie_embeddings: false,
        attention: ferrisres::model::linear_attention::AttentionPattern::Full,
    };
    let seed = 0x7680_5EEDu64;
    let toks = tokens(cfg.vocab, cfg.max_seq, 0x768);
    let (dev, queue) = device();
    let lr = 3e-3f32;
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);

    let mut cpu = F32Model::new_random(cfg, seed);
    let mut adam = Adam::new(&cpu);
    let mut gpu =
        GpuModel::from_f32_model(Arc::clone(&dev), Arc::clone(&queue), &cpu).expect("upload model");

    let mut cpu_offsets: Vec<(String, usize, usize)> = Vec::new();
    let mut off = 0usize;
    for (name, values) in cpu.tensors() {
        cpu_offsets.push((name.clone(), off, values.len()));
        off += values.len();
    }

    let (cpu_logits, cache) = cpu.forward(&toks);
    let (cpu_loss, d_logits) = F32Model::cross_entropy(&cpu_logits, &toks, cfg.vocab);
    let cpu_grads = cpu.backward(&cache, &d_logits);
    let (_logits_node, loss_node) = gpu.forward(&toks).expect("gpu forward");
    gpu.backward(loss_node).expect("gpu backward");
    eprintln!("DIAG cpu_loss={cpu_loss:.6}");

    let pre_params: Vec<(String, Vec<f32>)> = cpu
        .tensors()
        .iter()
        .map(|(n, v)| (n.clone(), v.to_vec()))
        .collect();
    let mut grad_map: std::collections::HashMap<String, Vec<f32>> =
        std::collections::HashMap::new();
    let mut cpu_grad_map: std::collections::HashMap<String, Vec<f32>> =
        std::collections::HashMap::new();
    for (name, want) in cpu_grads.tensors() {
        cpu_grad_map.insert(name.clone(), want.to_vec());
        let got = gpu.read_grad(&name).expect("read grad");
        let mut worst = 0.0f32;
        let mut worst_i = 0usize;
        let mut over = 0usize;
        for i in 0..want.len() {
            let d = (got[i] - want[i]).abs();
            if d > worst {
                worst = d;
                worst_i = i;
            }
            if d > 1e-4 {
                over += 1;
            }
        }
        eprintln!(
            "GRAD {name} n={} max_abs={worst:.3e} idx={worst_i} over1e-4={over} \
             gpu={:.6e} cpu={:.6e}",
            want.len(),
            got[worst_i],
            want[worst_i]
        );
        grad_map.insert(name, got);
    }

    adam.step(&mut cpu, &cpu_grads, lr, b1, b2, eps);
    gpu.accumulate_grads().expect("accumulate");
    gpu.step_accumulated(lr, 1).expect("adam step");

    for (name, want) in cpu.tensors() {
        let got = gpu.read_param(&name).expect("read param");
        let pre = pre_params
            .iter()
            .find(|(n, _)| n == &name)
            .map(|(_, v)| v)
            .expect("pre");
        let mut worst = 0.0f32;
        let mut worst_i = 0usize;
        let mut over = 0usize;
        let mut first_over = usize::MAX;
        let mut last_over = 0usize;
        let mut sign_flip = 0usize;
        for i in 0..want.len() {
            let d = (got[i] - want[i]).abs();
            let cpu_step = want[i] - pre[i];
            let gpu_step = got[i] - pre[i];
            if d > worst {
                worst = d;
                worst_i = i;
            }
            if d > 1e-4 {
                over += 1;
                first_over = first_over.min(i);
                last_over = last_over.max(i);
            }
            if cpu_step.abs() > 1e-5 && gpu_step.signum() != cpu_step.signum() {
                sign_flip += 1;
            }
        }
        if worst < 1e-5 {
            continue;
        }
        let (off, len) = cpu_offsets
            .iter()
            .find(|(n, _, _)| n == &name)
            .map(|(_, o, l)| (*o, *l))
            .expect("offset");
        let (gm, gv) = gpu.adam.read_state(&name, len).expect("read adam state");
        let g = &grad_map[&name];
        eprintln!(
            "PARAM {name} n={} max_abs={worst:.3e} idx={worst_i} over1e-4={over} \
             range=[{first_over}..{last_over}] sign_flips={sign_flip}",
            want.len()
        );
        eprintln!(
            "  at idx {worst_i}: pre={:.6e} cpu_post={:.6e} gpu_post={:.6e} \
             cpu_step={:.6e} gpu_step={:.6e}",
            pre[worst_i],
            want[worst_i],
            got[worst_i],
            want[worst_i] - pre[worst_i],
            got[worst_i] - pre[worst_i]
        );
        eprintln!(
            "  grad: cpu={:.6e} gpu={:.6e}; adam cpu m={:.6e} v={:.6e} | gpu m={:.6e} v={:.6e}",
            cpu_grad_map[&name][worst_i],
            g[worst_i],
            adam.m[off + worst_i],
            adam.v[off + worst_i],
            gm[worst_i],
            gv[worst_i]
        );
    }
}

// ---------------------------------------------------------------------------
// Follow-up 1: batch > 1 gradient accumulation (the `lr * windows` path)
// ---------------------------------------------------------------------------

/// The same 768-wide shape, but with 4 and 8 windows per optimizer step. This is
/// the path where the earlier bug made the effective learning rate
/// `lr * windows`: `step_accumulated` read the last window's raw gradient
/// instead of the accumulated, `1/windows`-scaled one. The CPU oracle averages
/// the same windows' gradients, so a regression shows up as a post-step
/// parameter difference of order `(windows-1) * lr`.
#[test]
#[ignore = "diagnostic; needs a Vulkan/WGPU device"]
fn diagnostic_768_batch_gradient_accumulation() {
    let cfg = F32Config {
        hidden: 768,
        num_layers: 1,
        num_heads: 8,
        num_kv_heads: 2,
        head_dim: 96,
        intermediate: 1024,
        vocab: 1024,
        max_seq: 32,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 1,
        experts: 1,
        tie_embeddings: false,
        attention: ferrisres::model::linear_attention::AttentionPattern::Full,
    };
    use ferrisres::training::sampler::WindowSampler;

    let seq = cfg.max_seq;
    let steps = 25usize;
    let lr = 3e-3f32;
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let windows_per_epoch = 64usize;
    let corpus = tokens(cfg.vocab, windows_per_epoch * seq, 0x768_B47C);

    for &batch in &[4usize, 8usize] {
        let seed = 0x7680_5EEDu64;
        let sampler = WindowSampler::new(seed, windows_per_epoch, batch);
        let mut cpu = F32Model::new_random(cfg, seed);
        let mut adam = Adam::new(&cpu);
        let (dev, queue) = device();
        let mut gpu = GpuModel::from_f32_model(Arc::clone(&dev), Arc::clone(&queue), &cpu)
            .expect("upload model");

        eprintln!(
            "BATCH batch={batch} steps={steps} windows_per_step={batch} \
             grad_scale={:.6} lr={lr}",
            1.0 / batch as f32
        );

        for step in 1..=steps {
            let wins = sampler.windows_for_step(step as u64);
            assert_eq!(wins.len(), batch, "sampler returned the wrong window count");

            let mut acc = ferrisres::training::f32_trainer::Gradients::zeros(&cfg);
            let mut cpu_loss_sum = 0.0f32;
            let mut gpu_loss_sum = 0.0f32;

            for &w in &wins {
                let input = &corpus[w * seq..(w + 1) * seq];

                let (cpu_logits, cache) = cpu.forward(input);
                let (loss, d_logits) = F32Model::cross_entropy(&cpu_logits, input, cfg.vocab);
                cpu_loss_sum += loss;
                let grads = cpu.backward(&cache, &d_logits);
                acc.accumulate(&grads, 1.0 / batch as f32);

                let (_logits_node, loss_node) = gpu.forward(input).expect("gpu forward");
                gpu_loss_sum += gpu.read_scalar(loss_node).expect("read loss");
                gpu.backward(loss_node).expect("gpu backward");
                gpu.accumulate_grads().expect("accumulate");
            }

            // The GPU's parameter-node gradient is the *sum* over windows; the
            // CPU accumulator holds the mean. Multiply the oracle by `batch`
            // before comparing.
            let mut grad_worst_abs = 0.0f32;
            let mut grad_worst_abs_name = String::new();
            let mut grad_worst_rel = 0.0f32;
            let mut grad_worst_rel_name = String::new();
            for (name, want) in acc.tensors() {
                let got = gpu.read_grad(&name).expect("read accumulated grad");
                let expected: Vec<f32> = want.iter().map(|v| v * batch as f32).collect();
                let abs = max_abs(&got, &expected);
                let rel = rel_err(&got, &expected);
                if abs > grad_worst_abs {
                    grad_worst_abs = abs;
                    grad_worst_abs_name = name.clone();
                }
                if rel > grad_worst_rel {
                    grad_worst_rel = rel;
                    grad_worst_rel_name = name.clone();
                }
            }

            let cpu_mean_loss = cpu_loss_sum / batch as f32;
            let gpu_mean_loss = gpu_loss_sum / batch as f32;

            adam.step(&mut cpu, &acc, lr, b1, b2, eps);
            gpu.step_accumulated(lr, batch as u32).expect("adam step");
            gpu.reset_accumulators().expect("reset accumulators");

            let mut param_worst_abs = 0.0f32;
            let mut param_worst_abs_name = String::new();
            for (name, want) in cpu.tensors() {
                let got = gpu.read_param(&name).expect("read param");
                let abs = max_abs(&got, want);
                if abs > param_worst_abs {
                    param_worst_abs = abs;
                    param_worst_abs_name = name.clone();
                }
            }

            eprintln!(
                "BATCH batch={batch} step={step} loss_cpu={cpu_mean_loss:.6} \
                 loss_gpu={gpu_mean_loss:.6} dloss={:.3e} grad_abs={grad_worst_abs:.3e} \
                 ({grad_worst_abs_name}) grad_rel={grad_worst_rel:.3e} \
                 ({grad_worst_rel_name}) param_abs={param_worst_abs:.3e} \
                 ({param_worst_abs_name})",
                (cpu_mean_loss - gpu_mean_loss).abs()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Follow-up 2: bf16 and ternary forward weights against an STE CPU oracle
// ---------------------------------------------------------------------------

/// `GpuModel` under `Precision::Bf16` and `Precision::Ternary` trains the f32
/// master through straight-through-estimator forward weights. A fair CPU oracle
/// is the same construction: clone the master, round/ternarise every forward
/// weight with the same `ternary::forward_weight` the GPU loader uses, run the
/// f32 forward/backward on that clone, and apply Adam to the *master*. The GPU's
/// forward-weight refresh is mirrored by rebuilding the clone each step.
#[test]
#[ignore = "diagnostic; needs a Vulkan/WGPU device"]
fn diagnostic_768_bf16_ternary_ste_against_cpu_oracle() {
    use ferrisres::training::ternary::{forward_weight, Precision, TernaryConfig};

    let cfg = F32Config {
        hidden: 768,
        num_layers: 1,
        num_heads: 8,
        num_kv_heads: 2,
        head_dim: 96,
        intermediate: 1024,
        vocab: 1024,
        max_seq: 32,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 1,
        experts: 1,
        tie_embeddings: false,
        attention: ferrisres::model::linear_attention::AttentionPattern::Full,
    };
    let seed = 0x7680_5EEDu64;
    let toks = tokens(cfg.vocab, cfg.max_seq, 0x768);
    let lr = 3e-3f32;
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let tcfg = TernaryConfig::default();

    for precision in [Precision::Bf16, Precision::Ternary] {
        let mut master = F32Model::new_random(cfg, seed);
        let mut adam = Adam::new(&master);
        let (dev, queue) = device();
        let mut gpu = GpuModel::from_f32_model_with_precision_and_packing(
            Arc::clone(&dev),
            Arc::clone(&queue),
            &master,
            precision,
            tcfg,
            false,
        )
        .expect("upload model");
        eprintln!("PRECISION {precision:?} steps=10 lr={lr}");

        for step in 1..=10 {
            // The STE forward model: the same transform the GPU's forward
            // buffers hold after a refresh.
            let mut fw = master.clone();
            for (name, values) in fw.tensors_mut() {
                // `GpuModel::embedding_forward` gathers from
                // `self.weights["embed"]` (the f32 master), not from the
                // `forward_weights` copy, so for bf16 the GPU's actual path
                // leaves the embedding table unrounded while everything else is
                // rounded. Mirror that here; with ternary the embed is
                // deliberately untransformed either way.
                if precision == Precision::Bf16 && name == "embed" {
                    continue;
                }
                if let Some(transformed) = forward_weight(&name, values, precision, tcfg) {
                    values.copy_from_slice(&transformed);
                }
            }

            let (cpu_logits, cache) = fw.forward(&toks);
            let (cpu_loss, d_logits) = F32Model::cross_entropy(&cpu_logits, &toks, cfg.vocab);
            let grads = fw.backward(&cache, &d_logits);

            let (logits_node, loss_node) = gpu.forward(&toks).expect("gpu forward");
            let gpu_loss = gpu.read_scalar(loss_node).expect("read loss");
            let gpu_logits = gpu
                .read_logits(logits_node, toks.len() * cfg.vocab)
                .expect("read logits");
            gpu.backward(loss_node).expect("gpu backward");

            let mut grad_worst_abs = 0.0f32;
            let mut grad_worst_abs_name = String::new();
            for (name, want) in grads.tensors() {
                let got = gpu.read_grad(&name).expect("read grad");
                let abs = max_abs(&got, want);
                if abs > grad_worst_abs {
                    grad_worst_abs = abs;
                    grad_worst_abs_name = name.clone();
                }
            }

            if step == 1 {
                // Which weight set does the GPU backward use — the transformed
                // forward weights or the f32 master? Compare the same step
                // against both CPU oracles.
                let (master_logits, master_cache) = master.forward(&toks);
                let (_, master_d) = F32Model::cross_entropy(&master_logits, &toks, cfg.vocab);
                let master_grads = master.backward(&master_cache, &master_d);
                let mut vs_master = 0.0f32;
                let mut vs_master_name = String::new();
                for (name, want) in master_grads.tensors() {
                    let got = gpu.read_grad(&name).expect("read grad");
                    let abs = max_abs(&got, want);
                    if abs > vs_master {
                        vs_master = abs;
                        vs_master_name = name.clone();
                    }
                }
                eprintln!(
                    "PRECISION {precision:?} step=1 logits_max_abs={:.3e} \
                     grads_vs_transformed={grad_worst_abs:.3e} ({grad_worst_abs_name}) \
                     grads_vs_untransformed_master={vs_master:.3e} ({vs_master_name})",
                    max_abs(&gpu_logits, &cpu_logits)
                );
            }

            gpu.accumulate_grads().expect("accumulate");
            gpu.step_accumulated(lr, 1).expect("adam step");
            gpu.reset_accumulators().expect("reset accumulators");
            // Mirror `--ternary-refresh-every 1` with the host transform, so the
            // next GPU forward reads the same weights as the CPU oracle's clone.
            gpu.refresh_forward_weights_timed(false)
                .expect("refresh forward weights");

            adam.step(&mut master, &grads, lr, b1, b2, eps);

            let mut param_worst_abs = 0.0f32;
            let mut param_worst_abs_name = String::new();
            for (name, want) in master.tensors() {
                let got = gpu.read_param(&name).expect("read param");
                let abs = max_abs(&got, want);
                if abs > param_worst_abs {
                    param_worst_abs = abs;
                    param_worst_abs_name = name.clone();
                }
            }
            eprintln!(
                "PRECISION {precision:?} step={step} loss_cpu={cpu_loss:.6} \
                 loss_gpu={gpu_loss:.6} dloss={:.3e} grad_abs={grad_worst_abs:.3e} \
                 ({grad_worst_abs_name}) param_abs={param_worst_abs:.3e} \
                 ({param_worst_abs_name})",
                (cpu_loss - gpu_loss).abs()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Follow-up 3: vocab 32768 and Adam's >65,535-workgroup 2D fold
// ---------------------------------------------------------------------------

/// One layer, seq 16, vocab 32768. The embed and lm_head tensors are 25.2M
/// floats each, so Adam needs 98,304 workgroups and must fold them over the 2D
/// grid (`gx = 65,535`, `gy = 2`). This compares the f32 logits, gradients and
/// post-step parameters against the CPU oracle at lr=3e-3, and prints Adam m/v
/// for the two huge tensors at step 1.
#[test]
#[ignore = "diagnostic; needs a Vulkan/WGPU device"]
fn diagnostic_vocab32768_adam_2d_workgroup_fold() {
    let cfg = F32Config {
        hidden: 768,
        num_layers: 1,
        num_heads: 8,
        num_kv_heads: 2,
        head_dim: 96,
        intermediate: 1024,
        vocab: 32768,
        max_seq: 16,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 1,
        experts: 1,
        tie_embeddings: false,
        attention: ferrisres::model::linear_attention::AttentionPattern::Full,
    };
    let seed = 0x32768_5EEDu64;
    let toks = tokens(cfg.vocab, cfg.max_seq, 0x32768);
    let lr = 3e-3f32;
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);

    let huge_numel = cfg.hidden * cfg.vocab;
    let groups = huge_numel.div_ceil(256);
    eprintln!(
        "VOCAB32768 huge_numel={huge_numel} adam_workgroups={groups} gx={} gy={}",
        groups.min(65_535),
        groups.div_ceil(65_535)
    );

    let mut cpu = F32Model::new_random(cfg, seed);
    let mut adam = Adam::new(&cpu);
    let (dev, queue) = device();
    let mut gpu =
        GpuModel::from_f32_model(Arc::clone(&dev), Arc::clone(&queue), &cpu).expect("upload model");

    let mut cpu_offsets: Vec<(String, usize, usize)> = Vec::new();
    let mut off = 0usize;
    for (name, values) in cpu.tensors() {
        cpu_offsets.push((name.clone(), off, values.len()));
        off += values.len();
    }

    for step in 1..=3usize {
        let (cpu_logits, cache) = cpu.forward(&toks);
        let (cpu_loss, d_logits) = F32Model::cross_entropy(&cpu_logits, &toks, cfg.vocab);
        let cpu_grads = cpu.backward(&cache, &d_logits);

        let (logits_node, loss_node) = gpu.forward(&toks).expect("gpu forward");
        let gpu_logits = gpu
            .read_logits(logits_node, toks.len() * cfg.vocab)
            .expect("read logits");
        let gpu_loss = F32Model::cross_entropy(&gpu_logits, &toks, cfg.vocab).0;
        gpu.backward(loss_node).expect("gpu backward");

        let mut grad_worst_abs = 0.0f32;
        let mut grad_worst_abs_name = String::new();
        let mut grad_worst_rel = 0.0f32;
        let mut grad_worst_rel_name = String::new();
        for (name, want) in cpu_grads.tensors() {
            let got = gpu.read_grad(&name).expect("read grad");
            let abs = max_abs(&got, want);
            let rel = rel_err(&got, want);
            if abs > grad_worst_abs {
                grad_worst_abs = abs;
                grad_worst_abs_name = name.clone();
            }
            if rel > grad_worst_rel {
                grad_worst_rel = rel;
                grad_worst_rel_name = name.clone();
            }
        }

        gpu.accumulate_grads().expect("accumulate");
        gpu.step_accumulated(lr, 1).expect("adam step");
        gpu.reset_accumulators().expect("reset accumulators");
        adam.step(&mut cpu, &cpu_grads, lr, b1, b2, eps);

        let mut param_worst_abs = 0.0f32;
        let mut param_worst_abs_name = String::new();
        for (name, want) in cpu.tensors() {
            let got = gpu.read_param(&name).expect("read param");
            let abs = max_abs(&got, want);
            if abs > param_worst_abs {
                param_worst_abs = abs;
                param_worst_abs_name = name.clone();
            }
        }

        eprintln!(
            "VOCAB32768 step={step} loss_cpu={cpu_loss:.6} loss_gpu={gpu_loss:.6} \
             dloss={:.3e} logits_max_abs={:.3e} grad_abs={grad_worst_abs:.3e} \
             ({grad_worst_abs_name}) grad_rel={grad_worst_rel:.3e} \
             ({grad_worst_rel_name}) param_abs={param_worst_abs:.3e} \
             ({param_worst_abs_name})",
            (cpu_loss - gpu_loss).abs(),
            max_abs(&gpu_logits, &cpu_logits)
        );

        if step == 1 {
            for name in ["embed", "lm_head"] {
                let (off, len) = cpu_offsets
                    .iter()
                    .find(|(n, _, _)| n == name)
                    .map(|(_, o, l)| (*o, *l))
                    .expect("offset");
                let (gm, gv) = gpu.adam.read_state(name, len).expect("read adam state");
                eprintln!(
                    "VOCAB32768 step=1 adam {name} n={len} m_rel={:.3e} v_rel={:.3e}",
                    rel_err(&gm, &adam.m[off..off + len]),
                    rel_err(&gv, &adam.v[off..off + len])
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Follow-up 1b: isolate the batch divergence to step-1 Adam sign flips
// ---------------------------------------------------------------------------

/// The batch run's summed gradient matches the CPU at step 1 (so the
/// last-window-gradient fix holds), but the post-step parameters differ by up to
/// `2*lr` on a handful of entries and the gap then grows. This test separates
/// the two possibilities:
///
/// 1. report the step-1 sign flips and their gradient magnitudes;
/// 2. rebuild a fresh GPU model from the CPU's step-1 parameters and rerun
///    step 2's windows. If that gradient matches the CPU's, the step-2 gap in
///    the batch run came from the already-diverged parameters, not from a
///    second accumulation defect.
#[test]
#[ignore = "diagnostic; needs a Vulkan/WGPU device"]
fn diagnostic_768_batch_step1_sign_flip_isolation() {
    use ferrisres::training::sampler::WindowSampler;

    let cfg = F32Config {
        hidden: 768,
        num_layers: 1,
        num_heads: 8,
        num_kv_heads: 2,
        head_dim: 96,
        intermediate: 1024,
        vocab: 1024,
        max_seq: 32,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 1,
        experts: 1,
        tie_embeddings: false,
        attention: ferrisres::model::linear_attention::AttentionPattern::Full,
    };
    let seed = 0x7680_5EEDu64;
    let seq = cfg.max_seq;
    let batch = 4usize;
    let lr = 3e-3f32;
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let windows_per_epoch = 64usize;
    let corpus = tokens(cfg.vocab, windows_per_epoch * seq, 0x768_B47C);
    let sampler = WindowSampler::new(seed, windows_per_epoch, batch);

    let mut cpu = F32Model::new_random(cfg, seed);
    let mut adam = Adam::new(&cpu);
    let (dev, queue) = device();
    let mut gpu =
        GpuModel::from_f32_model(Arc::clone(&dev), Arc::clone(&queue), &cpu).expect("upload model");

    let mut cpu_offsets: std::collections::HashMap<String, (usize, usize)> =
        std::collections::HashMap::new();
    let mut off = 0usize;
    for (name, values) in cpu.tensors() {
        cpu_offsets.insert(name.clone(), (off, values.len()));
        off += values.len();
    }

    // ---- step 1 ----
    let wins = sampler.windows_for_step(1);
    let mut acc = ferrisres::training::f32_trainer::Gradients::zeros(&cfg);
    for &w in &wins {
        let input = &corpus[w * seq..(w + 1) * seq];
        let (logits, cache) = cpu.forward(input);
        let (_, d_logits) = F32Model::cross_entropy(&logits, input, cfg.vocab);
        let g = cpu.backward(&cache, &d_logits);
        acc.accumulate(&g, 1.0 / batch as f32);

        let (_l, loss_node) = gpu.forward(input).expect("gpu forward");
        gpu.backward(loss_node).expect("gpu backward");
        gpu.accumulate_grads().expect("accumulate");
    }

    let pre_params: std::collections::HashMap<String, Vec<f32>> = cpu
        .tensors()
        .iter()
        .map(|(n, v)| (n.clone(), v.to_vec()))
        .collect();
    let mut gpu_grads: std::collections::HashMap<String, Vec<f32>> =
        std::collections::HashMap::new();
    for (name, want_mean) in acc.tensors() {
        let want: Vec<f32> = want_mean.iter().map(|v| v * batch as f32).collect();
        let got = gpu.read_grad(&name).expect("read grad");
        let mut flips = 0usize;
        let mut flips_near_zero = 0usize;
        let mut max_flip_abs = 0.0f32;
        for i in 0..want.len() {
            if want[i].signum() != got[i].signum() && want[i].abs() > 1e-9 && got[i].abs() > 1e-9 {
                flips += 1;
                max_flip_abs = max_flip_abs.max(want[i].abs().max(got[i].abs()));
                if want[i].abs() < 1e-4 {
                    flips_near_zero += 1;
                }
            }
        }
        if flips > 0 {
            eprintln!(
                "BATCHISO grad {name} n={} sign_flips={flips} \
             flips_below_1e-4={flips_near_zero} max_flipped_grad={max_flip_abs:.3e}",
                want.len()
            );
        }
        gpu_grads.insert(name, got);
    }

    adam.step(&mut cpu, &acc, lr, b1, b2, eps);
    gpu.step_accumulated(lr, batch as u32).expect("adam step");
    gpu.reset_accumulators().expect("reset accumulators");

    let mut worst_abs = 0.0f32;
    let mut worst_name = String::new();
    let mut worst_index = 0usize;
    let mut over_1e3 = 0usize;
    let mut over_2e3 = 0usize;
    let mut total = 0usize;
    for (name, want) in cpu.tensors() {
        let got = gpu.read_param(&name).expect("read param");
        for i in 0..want.len() {
            let d = (got[i] - want[i]).abs();
            if d > 1e-3 {
                over_1e3 += 1;
            }
            if d > 2e-3 {
                over_2e3 += 1;
            }
            total += 1;
            if d > worst_abs {
                worst_abs = d;
                worst_name = name.clone();
                worst_index = i;
            }
        }
    }
    let (coff, clen) = cpu_offsets[&worst_name];
    let (gm, gv) = gpu
        .adam
        .read_state(&worst_name, clen)
        .expect("read adam state");
    let pre = &pre_params[&worst_name];
    let cpu_post: Vec<(String, &[f32])> = cpu.tensors();
    let cpu_post = cpu_post
        .iter()
        .find(|(n, _)| n == &worst_name)
        .map(|(_, v)| v)
        .expect("post");
    eprintln!(
        "BATCHISO step1 param_abs={worst_abs:.3e} at {worst_name}[{worst_index}] \
         elements_diff_gt_1e-3={over_1e3} gt_2e-3={over_2e3} of {total}"
    );
    eprintln!(
        "BATCHISO at worst: pre={:.6e} cpu_post={:.6e} gpu_post={:.6e} \
         grad cpu={:.6e} gpu={:.6e} adam cpu m={:.6e} v={:.6e} | gpu m={:.6e} v={:.6e}",
        pre[worst_index],
        cpu_post[worst_index],
        gpu.read_param(&worst_name).expect("post")[worst_index],
        acc.tensors()
            .iter()
            .find(|(n, _)| n == &worst_name)
            .map(|(_, v)| v[worst_index] * batch as f32)
            .unwrap(),
        gpu_grads[&worst_name][worst_index],
        adam.m[coff + worst_index],
        adam.v[coff + worst_index],
        gm[worst_index],
        gv[worst_index]
    );

    // ---- step 2 from the CPU's step-1 parameters ----
    let mut gpu2 =
        GpuModel::from_f32_model(Arc::clone(&dev), Arc::clone(&queue), &cpu).expect("re-upload");
    let wins2 = sampler.windows_for_step(2);
    let mut acc2 = ferrisres::training::f32_trainer::Gradients::zeros(&cfg);
    for &w in &wins2 {
        let input = &corpus[w * seq..(w + 1) * seq];
        let (logits, cache) = cpu.forward(input);
        let (_, d_logits) = F32Model::cross_entropy(&logits, input, cfg.vocab);
        let g = cpu.backward(&cache, &d_logits);
        acc2.accumulate(&g, 1.0 / batch as f32);

        let (_l, loss_node) = gpu2.forward(input).expect("gpu2 forward");
        gpu2.backward(loss_node).expect("gpu2 backward");
        gpu2.accumulate_grads().expect("gpu2 accumulate");
    }
    let mut same_param_grad_abs = 0.0f32;
    let mut same_param_grad_name = String::new();
    for (name, want_mean) in acc2.tensors() {
        let want: Vec<f32> = want_mean.iter().map(|v| v * batch as f32).collect();
        let got = gpu2.read_grad(&name).expect("read grad");
        let abs = max_abs(&got, &want);
        if abs > same_param_grad_abs {
            same_param_grad_abs = abs;
            same_param_grad_name = name.clone();
        }
    }
    eprintln!(
        "BATCHISO step2 from identical params: grad_abs={same_param_grad_abs:.3e} \
         ({same_param_grad_name}) vs 2.55e-2 from the diverged batch run"
    );
}

/// Routing telemetry is recorded during forward visits only (backward visit
/// recomputation must not duplicate it), reports the selected gate probability
/// (never the full-softmax sum of 1.0 per token), and the opt-in load-balance
/// loss changes the router gradient without corrupting the rest of the step.
#[test]
#[ignore = "needs a Vulkan/WGPU device; run with VK_ICD_FILENAMES set"]
fn routing_stats_and_load_balance_auxiliary_loss() {
    let cfg = F32Config {
        hidden: 32,
        num_layers: 2,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 16,
        intermediate: 64,
        vocab: 32,
        max_seq: 12,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 3,
        experts: 2,
        tie_embeddings: true,
        attention: ferrisres::model::linear_attention::AttentionPattern::Full,
    };
    let toks = tokens(cfg.vocab, 10, 11);
    let (dev, queue) = device();
    let cpu = F32Model::new_random(cfg, 0x0BAD_F00D);

    let mut gpu =
        GpuModel::from_f32_model(Arc::clone(&dev), Arc::clone(&queue), &cpu).expect("upload model");
    gpu.set_visit_checkpointing(true);
    let (logits_node, loss_node) = gpu.forward(&toks).expect("gpu forward");
    let gpu_logits = gpu
        .read_logits(logits_node, toks.len() * cfg.vocab)
        .expect("read logits");
    let stats_after_forward = gpu.routing_stats();
    assert_eq!(
        stats_after_forward.len(),
        cfg.visits * cfg.num_layers,
        "one routing site per layer application"
    );
    for stats in &stats_after_forward {
        let gate_mean = stats.gate_prob_sum / stats.tokens.max(1) as f32;
        assert!(
            gate_mean > 0.0 && gate_mean <= 1.0 + 1e-5,
            "selected gate mean {} out of range at {}",
            gate_mean,
            stats.application
        );
        assert!(
            stats.load_balance_loss.is_finite() && stats.load_balance_loss >= 1.0 - 1e-5,
            "load-balance loss {} below 1 at {}",
            stats.load_balance_loss,
            stats.application
        );
    }
    gpu.backward(loss_node).expect("gpu backward");
    assert_eq!(
        gpu.routing_stats().len(),
        stats_after_forward.len(),
        "backward visit recomputation duplicated routing stats"
    );

    let mut balanced =
        GpuModel::from_f32_model(Arc::clone(&dev), Arc::clone(&queue), &cpu).expect("upload model");
    balanced.set_visit_checkpointing(true);
    balanced.moe_load_balance_weight = 0.5;
    let (b_logits, b_loss) = balanced.forward(&toks).expect("gpu forward");
    let b_values = balanced
        .read_logits(b_logits, toks.len() * cfg.vocab)
        .expect("read logits");
    assert_eq!(
        max_abs(&b_values, &gpu_logits),
        0.0,
        "auxiliary loss must not change the forward logits"
    );
    assert_eq!(
        balanced.routing_stats().len(),
        stats_after_forward.len(),
        "weighted forward stats duplicated"
    );
    balanced.backward(b_loss).expect("gpu backward");
    assert!(balanced
        .read_grad("layer0.gate")
        .expect("gate grad")
        .iter()
        .all(|v| v.is_finite()));
    let base_grad = gpu.read_grad("layer0.gate").expect("gate grad");
    let aux_grad = balanced.read_grad("layer0.gate").expect("gate grad");
    assert!(
        max_abs(&base_grad, &aux_grad) > 1e-8,
        "load-balance loss did not reach the router gradient"
    );
}
