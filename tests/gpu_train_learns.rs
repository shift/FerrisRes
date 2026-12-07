//! Phase-C gate: the GPU training loop learns on a fixed sequence.
//!
//! Ignored by default: it needs a GPU and runs 200 steps (minutes on an
//! integrated GPU). Run manually:
//!
//! ```text
//! VK_ICD_FILENAMES=<mesa>/share/vulkan/icd.d/intel_icd.x86_64.json \
//! LD_LIBRARY_PATH=<vulkan-loader>/lib:<mesa>/lib \
//!   cargo test --test gpu_train_learns -- --ignored --nocapture
//! ```

use std::sync::Arc;

use ferrisres::compute::pipeline::WgpuCompute;
use ferrisres::training::f32_trainer::{F32Config, F32Model};
use ferrisres::training::gpu_trainer::GpuModel;

const STEPS: usize = 200;
const LR: f32 = 0.01;

#[test]
#[ignore = "needs a Vulkan/WGPU device and runs 200 steps; run with VK_ICD_FILENAMES set"]
fn loss_falls_below_half_and_parameters_change() {
    let compute = pollster::block_on(WgpuCompute::new()).expect("GPU device");
    let device = Arc::new(compute.device().clone());
    let queue = Arc::new(compute.queue().clone());

    let cfg = F32Config {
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
    };
    let tokens: Vec<u32> = (0..cfg.max_seq)
        .map(|i| (i * 7 + 3) as u32 % cfg.vocab as u32)
        .collect();

    let mut model = GpuModel::new(Arc::clone(&device), Arc::clone(&queue), cfg, 42).expect("model");
    let before = model.read_param("embed").expect("embed");

    let mut initial = f32::NAN;
    let mut final_loss = f32::NAN;
    for step in 0..STEPS {
        let (logits, loss_node) = model.forward(&tokens).expect("forward");
        let logits = model
            .read_logits(logits, cfg.max_seq * cfg.vocab)
            .expect("read logits");
        let loss = F32Model::cross_entropy(&logits, &tokens, cfg.vocab).0;
        if step == 0 {
            initial = loss;
        }
        final_loss = loss;
        if step % 20 == 0 || step + 1 == STEPS {
            eprintln!("LEARN step {step}/{STEPS} loss={loss:.6}");
        }
        model.backward(loss_node).expect("backward");
        model.accumulate_grads().expect("accumulate");
        model.step_accumulated(LR, 1).expect("step");
        model.reset_accumulators().expect("reset");
    }

    let after = model.read_param("embed").expect("embed");
    let changed = before.iter().zip(after.iter()).any(|(a, b)| a != b);

    eprintln!(
        "LEARN initial={initial:.6} final={final_loss:.6} ratio={:.3} params_changed={changed}",
        final_loss / initial
    );
    assert!(initial.is_finite() && final_loss.is_finite());
    assert!(
        final_loss < 0.5 * initial,
        "loss {final_loss} not < 0.5 * {initial}"
    );
    assert!(changed, "no parameter changed");
}

/// The same gate with **four windows per step**, which is what the real trainer
/// does (`windows = batch_size`). The single-window test above cannot catch a
/// step that reads the last window's gradient instead of the accumulated mean:
/// with one window the two are identical.
///
/// With the defect this diverges; the effective learning rate is `LR * 4`.
#[test]
#[ignore = "needs a Vulkan/WGPU device; run with VK_ICD_FILENAMES set"]
fn batched_training_still_learns() {
    const WINDOWS: u32 = 4;
    const BATCH_STEPS: usize = 100;

    let compute = pollster::block_on(WgpuCompute::new()).expect("GPU device");
    let device = Arc::new(compute.device().clone());
    let queue = Arc::new(compute.queue().clone());

    let cfg = F32Config {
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
    };
    // Four distinct windows, so the mean of their gradients differs from the
    // last one.
    let windows: Vec<Vec<u32>> = (0..WINDOWS)
        .map(|w| {
            (0..cfg.max_seq)
                .map(|i| ((i * 7 + 3 + w as usize * 5) % cfg.vocab) as u32)
                .collect()
        })
        .collect();

    let mut model = GpuModel::new(Arc::clone(&device), Arc::clone(&queue), cfg, 42).expect("model");

    let mut initial = f32::NAN;
    let mut final_loss = f32::NAN;
    for step in 0..BATCH_STEPS {
        let mut step_loss = 0.0f32;
        for window in &windows {
            let (logits, loss_node) = model.forward(window).expect("forward");
            let logits = model
                .read_logits(logits, cfg.max_seq * cfg.vocab)
                .expect("read logits");
            step_loss += F32Model::cross_entropy(&logits, window, cfg.vocab).0;
            model.backward(loss_node).expect("backward");
            model.accumulate_grads().expect("accumulate");
        }
        let mean = step_loss / WINDOWS as f32;
        if step == 0 {
            initial = mean;
        }
        final_loss = mean;
        if step % 20 == 0 || step + 1 == BATCH_STEPS {
            eprintln!("BATCH step {step}/{BATCH_STEPS} mean_loss={mean:.6}");
        }
        model.step_accumulated(LR, WINDOWS).expect("step");
        model.reset_accumulators().expect("reset");
    }

    eprintln!("BATCH initial={initial:.6} final={final_loss:.6}");
    assert!(
        final_loss < initial * 0.8,
        "batched training did not learn: initial={initial:.6} final={final_loss:.6} \
         (a step that ignores the accumulated mean behaves like lr * {WINDOWS})"
    );
}

/// End-to-end gate for the real Small shape: looped depth (2), top-1 MoE (2)
/// and a tied head must all train together and the resulting `GpuModel` must
/// round-trip through the `FRTRAIN1` tensor layout (`to_f32_model`) unchanged.
#[test]
#[ignore = "needs a Vulkan/WGPU device; run with VK_ICD_FILENAMES set"]
fn looped_moe_tied_trains_and_round_trips() {
    let compute = pollster::block_on(WgpuCompute::new()).expect("GPU device");
    let device = Arc::new(compute.device().clone());
    let queue = Arc::new(compute.queue().clone());

    let cfg = F32Config {
        hidden: 32,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 1,
        head_dim: 8,
        intermediate: 64,
        vocab: 32,
        max_seq: 8,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 2,
        experts: 2,
        tie_embeddings: true,
        attention: ferrisres::model::linear_attention::AttentionPattern::Full,
    };
    let tokens: Vec<u32> = (0..cfg.max_seq)
        .map(|i| ((i * 5 + 2) % cfg.vocab) as u32)
        .collect();
    let mut model = GpuModel::new(Arc::clone(&device), Arc::clone(&queue), cfg, 9).expect("model");
    let before = model.read_param("embed").expect("embed");

    let mut initial = f32::NAN;
    let mut final_loss = f32::NAN;
    for step in 0..60 {
        let (logits, loss_node) = model.forward(&tokens).expect("forward");
        let logits = model
            .read_logits(logits, cfg.max_seq * cfg.vocab)
            .expect("logits");
        let loss = F32Model::cross_entropy(&logits, &tokens, cfg.vocab).0;
        if step == 0 {
            initial = loss;
        }
        final_loss = loss;
        model.backward(loss_node).expect("backward");
        model.accumulate_grads().expect("accumulate");
        model.step_accumulated(0.01, 1).expect("step");
        model.reset_accumulators().expect("reset");
    }
    let after = model.read_param("embed").expect("embed");
    eprintln!("LEARN looped_moe_tied initial={initial:.6} final={final_loss:.6}");
    assert!(
        final_loss < initial,
        "loss did not fall: {initial} -> {final_loss}"
    );
    assert!(before != after, "tied embedding did not change");

    // Checkpoint path: every tensor the CPU layout expects must be readable and
    // finite, including both experts and the router.
    let cpu = model.to_f32_model().expect("to_f32_model");
    assert_eq!(cpu.param_count(), cfg.param_count());
    for (name, values) in cpu.tensors() {
        assert!(
            values.iter().all(|v| v.is_finite()),
            "non-finite tensor {name}"
        );
    }
    assert!(cpu.tensors().iter().any(|(n, _)| n == "layer0.router"));
    assert!(cpu
        .tensors()
        .iter()
        .any(|(n, _)| n == "layer1.expert1.down"));
    assert!(cpu.tensors().iter().all(|(n, _)| n != "lm_head"));
}

/// End-to-end gate for the MTP module on the GPU path: with `--mtp-loss-weight`
/// enabled, the auxiliary head must train (its parameters move) and the main
/// loss must still fall. The from-scratch GPU model is built by uploading a
/// CPU `F32Model` that had `set_mtp` applied, exactly like `gpu_train_loop`
/// does, so this exercises the same parameter path a real run uses.
#[test]
#[ignore = "needs a Vulkan/WGPU device; run with VK_ICD_FILENAMES set"]
fn mtp_training_learns_on_gpu() {
    let compute = pollster::block_on(WgpuCompute::new()).expect("GPU device");
    let device = Arc::new(compute.device().clone());
    let queue = Arc::new(compute.queue().clone());

    let cfg = F32Config {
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
    };
    let tokens: Vec<u32> = (0..cfg.max_seq)
        .map(|i| (i * 7 + 3) as u32 % cfg.vocab as u32)
        .collect();

    let mut cpu = F32Model::new_random(cfg, 42);
    cpu.set_mtp(0.5, 42 ^ 0x4D5450_5F48_4541);
    let mut model =
        GpuModel::from_f32_model(Arc::clone(&device), Arc::clone(&queue), &cpu).expect("model");
    let proj_before = model.read_param("mtp.proj").expect("mtp.proj");
    let norm_before = model.read_param("mtp.norm").expect("mtp.norm");

    let mut initial = f32::NAN;
    let mut final_loss = f32::NAN;
    for step in 0..STEPS {
        let (logits, loss_node) = model.forward(&tokens).expect("forward");
        let logits = model
            .read_logits(logits, cfg.max_seq * cfg.vocab)
            .expect("read logits");
        let loss = F32Model::cross_entropy(&logits, &tokens, cfg.vocab).0;
        // The auxiliary loss value lives on its own traced node.
        let mtp_id = model.node_id("mtp_loss").expect("mtp_loss trace node");
        let aux = model.read_logits(mtp_id, 1).expect("read mtp loss")[0];
        assert!(aux.is_finite(), "aux loss is not finite at step {step}");
        if step == 0 {
            initial = loss;
        }
        final_loss = loss;
        if step % 20 == 0 || step + 1 == STEPS {
            eprintln!("MTP-LEARN step {step}/{STEPS} loss={loss:.6} aux={aux:.6}");
        }
        model.backward(loss_node).expect("backward");
        model.accumulate_grads().expect("accumulate");
        model.step_accumulated(LR, 1).expect("step");
        model.reset_accumulators().expect("reset");
    }

    let proj_after = model.read_param("mtp.proj").expect("mtp.proj");
    let norm_after = model.read_param("mtp.norm").expect("mtp.norm");
    let proj_changed = proj_before
        .iter()
        .zip(proj_after.iter())
        .any(|(a, b)| a != b);
    let norm_changed = norm_before
        .iter()
        .zip(norm_after.iter())
        .any(|(a, b)| a != b);

    eprintln!(
        "MTP-LEARN initial={initial:.6} final={final_loss:.6} ratio={:.3} \
         proj_changed={proj_changed} norm_changed={norm_changed}",
        final_loss / initial
    );
    assert!(initial.is_finite() && final_loss.is_finite());
    assert!(
        final_loss < 0.5 * initial,
        "loss {final_loss} not < 0.5 * {initial}"
    );
    assert!(
        proj_changed,
        "mtp.proj did not move — the MTP head is not training"
    );
    assert!(
        norm_changed,
        "mtp.norm did not move — the MTP head is not training"
    );
}

/// End-to-end gate for RiRoPE on the GPU path: with block-local position
/// reindexing active, training must still learn (loss falls) and the
/// attention weights must move. The from-scratch GPU model is built by
/// uploading a CPU `F32Model` that had `set_rope_reindex` applied, exactly
/// like `gpu_train_loop` does.
#[test]
#[ignore = "needs a Vulkan/WGPU device; run with VK_ICD_FILENAMES set"]
fn rirope_training_learns_on_gpu() {
    let compute = pollster::block_on(WgpuCompute::new()).expect("GPU device");
    let device = Arc::new(compute.device().clone());
    let queue = Arc::new(compute.queue().clone());

    let cfg = F32Config {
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
    };
    let tokens: Vec<u32> = (0..cfg.max_seq)
        .map(|i| (i * 7 + 3) as u32 % cfg.vocab as u32)
        .collect();

    let mut cpu = F32Model::new_random(cfg, 42);
    cpu.set_rope_reindex(Some(ferrisres::training::rirope::RopeReindexSpec {
        kind: ferrisres::training::rirope::ReindexKind::BlockLocal,
        block_size: 4,
        anchor_stride: None,
    }));
    let mut model =
        GpuModel::from_f32_model(Arc::clone(&device), Arc::clone(&queue), &cpu).expect("model");
    let q_before = model.read_param("layer0.q").expect("layer0.q");

    let mut initial = f32::NAN;
    let mut final_loss = f32::NAN;
    for step in 0..STEPS {
        let (logits, loss_node) = model.forward(&tokens).expect("forward");
        let logits = model
            .read_logits(logits, cfg.max_seq * cfg.vocab)
            .expect("read logits");
        let loss = F32Model::cross_entropy(&logits, &tokens, cfg.vocab).0;
        if step == 0 {
            initial = loss;
        }
        final_loss = loss;
        if step % 20 == 0 || step + 1 == STEPS {
            eprintln!("RIROPE-LEARN step {step}/{STEPS} loss={loss:.6}");
        }
        model.backward(loss_node).expect("backward");
        model.accumulate_grads().expect("accumulate");
        model.step_accumulated(LR, 1).expect("step");
        model.reset_accumulators().expect("reset");
    }

    let q_after = model.read_param("layer0.q").expect("layer0.q");
    let changed = q_before.iter().zip(q_after.iter()).any(|(a, b)| a != b);
    eprintln!(
        "RIROPE-LEARN initial={initial:.6} final={final_loss:.6} ratio={:.3} params_changed={changed}",
        final_loss / initial
    );
    assert!(initial.is_finite() && final_loss.is_finite());
    assert!(
        final_loss < 0.5 * initial,
        "loss {final_loss} not < 0.5 * {initial}"
    );
    assert!(changed, "no parameter changed");
}
