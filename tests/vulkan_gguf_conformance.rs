//! CPU-vs-Vulkan GGUF conformance, opt-in because it loads the 688 MB
//! MiniCPM5 checkpoint and uploads every weight to the GPU.
//!
//! Run on the reference host with:
//!
//! ```text
//! FERRISRES_GGUF_CONFORMANCE=1 FERRISRES_ALLOW_SOFTWARE=1 \
//!   cargo test --test vulkan_gguf_conformance -- --nocapture
//! ```
//!
//! The assertion is deliberately numerical (max-abs logit difference) plus
//! exact greedy-token equality. A divergence is reported, not rounded away.

use ferrisres::model::model_mapper::{load_gguf_model, ModelConfig, ModelTeacher};
use ferrisres::model::quant_gpu::QuantGpuModel;

/// Prompt `Hello` as tokenised by the OpenBMB MiniCPM5 tokenizer; the leading
/// BOS is what `infer` itself sends for this checkpoint.
const PROMPT: [u32; 2] = [0, 36417];

fn logits_close(a: &[f32], b: &[f32]) -> (f32, f32, bool) {
    assert_eq!(a.len(), b.len(), "logit vector length differs");
    let mut max = 0.0f32;
    let mut sum = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        max = max.max(d);
        sum += d as f64;
    }
    let arg = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap()
    };
    (max, (sum / a.len() as f64) as f32, arg(a) == arg(b))
}

#[test]
fn vulkan_gguf_matches_cpu_logits_and_greedy() {
    if std::env::var("FERRISRES_GGUF_CONFORMANCE").as_deref() != Ok("1") {
        eprintln!("skipping: set FERRISRES_GGUF_CONFORMANCE=1 to load the real checkpoint");
        return;
    }
    let path = std::path::Path::new("/tmp/minicpm5_full.gguf");
    if !path.exists() {
        eprintln!("skipping: {} not present", path.display());
        return;
    }

    let model = load_gguf_model(path, ModelConfig::minicpm5_1b()).expect("load MiniCPM5 GGUF");
    let teacher = ModelTeacher::new(model);
    let model = &teacher;

    // CPU reference, exactly the path `--device cpu` uses.
    let mut cpu_cache = model.new_kv_cache(64);
    let cpu = model.forward_cached(&PROMPT, &mut cpu_cache);
    assert!(cpu.iter().all(|v| v.is_finite()));

    // Vulkan hybrid path, exactly the path `--device gpu` uses.
    let gpu =
        QuantGpuModel::from_model(model.model(), PROMPT.len()).expect("upload GGUF to Vulkan");
    let mut gpu_cache = model.new_kv_cache(64);
    let gpu_logits = model.forward_cached_gpu(&PROMPT, &mut gpu_cache, &gpu);
    assert!(gpu_logits.iter().all(|v| v.is_finite()));

    let (max_abs, mean_abs, same_argmax) = logits_close(&gpu_logits, &cpu);
    eprintln!(
        "adapter={} software={} max_abs_diff={:.6} mean_abs_diff={:.6} greedy_equal={}",
        gpu.adapter_name(),
        gpu.software,
        max_abs,
        mean_abs,
        same_argmax
    );

    assert!(
        same_argmax,
        "greedy token diverged: Vulkan argmax differs from CPU"
    );
    // The shader uses the same block decode as the CPU, but its 64-lane f32
    // reduction order differs from the CPU's AVX2/scalar order, so logits are
    // not bit-identical. 1e-2 is the documented tolerance; a larger drift is a
    // bug, not noise.
    assert!(
        max_abs <= 1e-2,
        "max-abs logit difference {} exceeds the 1e-2 conformance bound",
        max_abs
    );

    // A second decode step exercises the incremental KV path on both devices.
    let next = [cpu
        .iter()
        .enumerate()
        .max_by(|(_, a): &(usize, &f32), (_, b): &(usize, &f32)| a.partial_cmp(b).unwrap())
        .map(|(i, _)| i)
        .unwrap() as u32];
    let cpu2 = model.forward_cached(&next, &mut cpu_cache);
    let gpu2 = model.forward_cached_gpu(&next, &mut gpu_cache, &gpu);
    let (max2, mean2, same2) = logits_close(&gpu2, &cpu2);
    eprintln!(
        "step2 max_abs_diff={:.6} mean_abs_diff={:.6} greedy_equal={}",
        max2, mean2, same2
    );
    assert!(same2, "greedy token diverged on the second decode step");
    assert!(max2 <= 1e-2, "step 2 max-abs diff {} > 1e-2", max2);
}
