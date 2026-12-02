//! End-to-end: the device ternary refresh must train the same model as the
//! host refresh.
//!
//! `tests/ternary_quantise_parity.rs` checks the kernel in isolation. This test
//! runs the real graph — forward, backward, Adam, refresh — twice from the same
//! seed, once with the host readback path and once with the WGSL pass, and
//! compares every master parameter bit for bit. A drift here would mean the
//! default path silently trains a different model than the documented one.
//!
//! Skips loudly when no adapter is present.

use std::sync::Arc;

use ferrisres::compute::pipeline::WgpuCompute;
use ferrisres::training::f32_trainer::F32Config;
use ferrisres::training::gpu_trainer::GpuModel;
use ferrisres::training::ternary::{Precision, TernaryConfig};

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

fn config() -> F32Config {
    F32Config {
        hidden: 64,
        num_layers: 2,
        num_heads: 1,
        num_kv_heads: 1,
        head_dim: 64,
        intermediate: 128,
        vocab: 256,
        max_seq: 16,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 1,
        experts: 1,
        tie_embeddings: false,
        attention: ferrisres::model::linear_attention::AttentionPattern::Full,
    }
}

#[test]
fn device_refresh_matches_host_refresh_over_a_few_steps() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let mut host = GpuModel::new_with_precision(
        Arc::clone(&device),
        Arc::clone(&queue),
        config(),
        42,
        Precision::Ternary,
        TernaryConfig::default(),
    )
    .expect("host model");
    let mut gpu = GpuModel::new_with_precision(
        Arc::clone(&device),
        Arc::clone(&queue),
        config(),
        42,
        Precision::Ternary,
        TernaryConfig::default(),
    )
    .expect("device model");

    let tokens: Vec<u32> = (0..16u32).map(|i| (i * 7 + 3) % 256).collect();
    for step in 0..3 {
        for model in [&mut host, &mut gpu] {
            let (_logits, loss) = model.forward(&tokens).expect("forward");
            model.backward(loss).expect("backward");
            model.accumulate_grads().expect("accumulate");
            model.step_accumulated(0.01, 1).expect("adam");
        }
        host.refresh_forward_weights_timed(false)
            .expect("host refresh");
        gpu.refresh_forward_weights_timed(true)
            .expect("device refresh");

        let a = host.to_f32_model().expect("host params");
        let b = gpu.to_f32_model().expect("device params");
        for ((name_a, va), (name_b, vb)) in a.tensors().iter().zip(b.tensors().iter()) {
            assert_eq!(name_a, name_b);
            for (i, (x, y)) in va.iter().zip(vb.iter()).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "step {step} tensor {name_a} index {i}: host {x} device {y}"
                );
            }
        }
    }
}
