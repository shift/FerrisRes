//! Opt-in global-norm gradient clipping on the GPU training step.
//!
//! Two claims:
//! * `grad_clip == 0.0` (the default) takes the historical path: a step with
//!   the explicit flag is bit-identical to one that never set it.
//! * a small bound scales the accumulated gradient by
//!   `min(clip / (norm + 1e-6), 1.0)` and changes the step.
//!
//! Ignored by default (needs a GPU). Run manually:
//!
//! ```text
//! FERRISRES_ALLOW_SOFTWARE=1 cargo test --test gpu_grad_clip -- --ignored --nocapture
//! ```
//!
//! On a machine with a hardware Vulkan adapter, drop `FERRISRES_ALLOW_SOFTWARE`.

use std::sync::Arc;

use ferrisres::compute::pipeline::WgpuCompute;
use ferrisres::model::linear_attention::AttentionPattern;
use ferrisres::training::f32_trainer::F32Config;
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
    let compute = pollster::block_on(WgpuCompute::new())
        .expect("GPU device (set FERRISRES_ALLOW_SOFTWARE=1 for the CPU adapter)");
    (
        Arc::new(compute.device().clone()),
        Arc::new(compute.queue().clone()),
    )
}

fn model(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>) -> GpuModel {
    GpuModel::new(Arc::clone(device), Arc::clone(queue), config(), 42).expect("model")
}

/// One forward/backward window, accumulated exactly as the training loop does.
fn window(model: &mut GpuModel, tokens: &[u32]) {
    let (_, loss) = model.forward(tokens).expect("forward");
    model.backward(loss).expect("backward");
    model.accumulate_grads().expect("accumulate");
}

fn params(model: &GpuModel) -> Vec<(String, Vec<f32>)> {
    model
        .to_f32_model()
        .expect("readback")
        .tensors()
        .into_iter()
        .map(|(name, values)| (name, values.to_vec()))
        .collect()
}

#[test]
#[ignore = "needs a WGPU adapter; run with FERRISRES_ALLOW_SOFTWARE=1"]
fn zero_grad_clip_is_byte_identical_to_the_default_step() {
    let (device, queue) = device();
    let tokens = tokens(config().vocab, 8, 0x0BAD_CAFE);

    let mut default_model = model(&device, &queue);
    let mut explicit_zero = model(&device, &queue);
    // The CLI default is 0.0. Setting it explicitly must not change one bit.
    explicit_zero.grad_clip = 0.0;

    let before = params(&default_model);

    for m in [&mut default_model, &mut explicit_zero] {
        window(m, &tokens);
        m.step_accumulated(1e-3, 1).expect("step");
    }

    let after_default = params(&default_model);
    let after_explicit = params(&explicit_zero);
    for ((name_a, a), (name_b, b)) in after_default.iter().zip(after_explicit.iter()) {
        assert_eq!(name_a, name_b);
        assert_eq!(a, b, "parameter {name_a} differs with --grad-clip 0");
    }
    // The step really ran: at least one parameter moved.
    assert!(
        before
            .iter()
            .zip(after_default.iter())
            .any(|((_, b), (_, a))| b != a),
        "the step did not change any parameter"
    );
}

#[test]
#[ignore = "needs a WGPU adapter; run with FERRISRES_ALLOW_SOFTWARE=1"]
fn a_small_clip_bound_scales_the_gradient() {
    let (device, queue) = device();
    let tokens = tokens(config().vocab, 8, 0x0BAD_CAFE);

    let mut unclipped = model(&device, &queue);
    let mut clipped = model(&device, &queue);
    clipped.grad_clip = 1e-6;

    window(&mut unclipped, &tokens);
    window(&mut clipped, &tokens);

    let norm = clipped.gradient_norm().expect("norm");
    assert!(norm > 1e-3, "tiny-model gradient norm collapsed: {norm}");

    let scale = clipped.clip_scale().expect("scale");
    let expected = (1e-6f32 / (norm + 1e-6)).min(1.0);
    eprintln!("grad norm={norm} clip scale={scale} expected={expected}");
    assert!(
        (scale - expected).abs() < 1e-6,
        "clip scale {scale} does not match {expected}"
    );
    assert!(
        scale < 1.0,
        "a 1e-6 bound must shrink a norm-{norm} gradient"
    );
    assert_eq!(unclipped.clip_scale().expect("scale"), 1.0);

    unclipped.step_accumulated(1e-3, 1).expect("step");
    clipped.step_accumulated(1e-3, 1).expect("step");

    let a = params(&unclipped);
    let b = params(&clipped);
    assert!(
        a.iter().zip(b.iter()).any(|((_, x), (_, y))| x != y),
        "clipping changed the scale but not the resulting parameters"
    );
}
