//! The training loop logs the loss node's value, so that node must hold the
//! mean cross-entropy the loop is optimising.
//!
//! `gpu_train_loop::run` reads `GpuModel::read_scalar(loss_node)` instead of
//! copying all logits back and recomputing the loss on the host. Nothing else
//! reads that buffer, so a node that is never written reads as zero and the
//! loss curve becomes a flat line at 0 while training continues.
//!
//! Ignored by default (needs a GPU). Run manually:
//!
//! ```text
//! VK_ICD_FILENAMES=/run/opengl-driver/share/vulkan/icd.d/intel_icd.x86_64.json \
//!   cargo test --test gpu_loss_value -- --ignored --nocapture
//! ```

use std::sync::Arc;

use ferrisres::compute::pipeline::WgpuCompute;
use ferrisres::model::linear_attention::AttentionPattern;
use ferrisres::training::f32_trainer::{F32Config, F32Model};
use ferrisres::training::gpu_trainer::GpuModel;

fn config() -> F32Config {
    F32Config {
        hidden: 32,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 1,
        head_dim: 8,
        intermediate: 64,
        vocab: 64,
        max_seq: 12,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 2,
        experts: 2,
        tie_embeddings: true,
        attention: AttentionPattern::Full,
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

fn device() -> (Arc<wgpu::Device>, Arc<wgpu::Queue>) {
    let compute = pollster::block_on(WgpuCompute::new()).expect("GPU device");
    (
        Arc::new(compute.device().clone()),
        Arc::new(compute.queue().clone()),
    )
}

#[test]
#[ignore = "needs a Vulkan/WGPU device; run with VK_ICD_FILENAMES set"]
fn the_logged_loss_is_the_mean_cross_entropy_of_the_logits() {
    let (device, queue) = device();
    let cfg = config();
    let tokens = tokens(cfg.vocab, cfg.max_seq, 0x0BAD_CAFE);
    let mut model = GpuModel::new(Arc::clone(&device), Arc::clone(&queue), cfg, 42).expect("model");

    let (logits_node, loss_node) = model.forward(&tokens).expect("forward");
    // Read the logits first: this is the number the old loop reported, and the
    // oracle the GPU loss must agree with.
    let logits = model
        .read_logits(logits_node, cfg.max_seq * cfg.vocab)
        .expect("read logits");
    let host_loss = F32Model::cross_entropy(&logits, &tokens, cfg.vocab).0;
    let gpu_loss = model.read_scalar(loss_node).expect("read_scalar");

    eprintln!("gpu_loss={gpu_loss:.6} host_loss={host_loss:.6}");

    assert!(
        gpu_loss > 0.0,
        "the loss node reads {gpu_loss}; nothing writes it, so the loop logs 0"
    );
    assert!(
        (gpu_loss - host_loss).abs() <= 1e-3,
        "the loop logs {gpu_loss:.6}; the host computes {host_loss:.6}"
    );
}
