//! Parity gate for the packed ternary training path.
//!
//! Two models start from the same seed and the same ternary configuration
//! (group 64). One keeps the existing f32 forward copy and the dense `Sgemm4Op`
//! products; the other replaces that copy with 2-bit words plus flat group
//! scales and runs the packed kernel for the forward and for dA. dW stays on
//! the dense TN kernel in both.
//!
//! The first test compares the *packing itself*: device-packed words and scales
//! must equal the host `PackedTernary` for the same master, before any
//! arithmetic. If that fails, a downstream comparison measures nothing.
//!
//! Ignored by default because it needs a Vulkan/WGPU adapter:
//!
//! ```text
//! cargo test --test packed_ternary_parity -- --ignored --nocapture
//! ```

use std::collections::BTreeMap;
use std::sync::Arc;

use ferrisres::compute::pipeline::WgpuCompute;
use ferrisres::model::linear_attention::AttentionPattern;
use ferrisres::training::f32_trainer::{F32Config, F32Model};
use ferrisres::training::gpu_trainer::GpuModel;
use ferrisres::training::ternary::{PackedTernary, Precision, TernaryConfig, TernaryTensor};

fn config() -> F32Config {
    F32Config {
        hidden: 64,
        num_layers: 2,
        num_heads: 1,
        num_kv_heads: 1,
        head_dim: 48,
        intermediate: 128,
        vocab: 96,
        max_seq: 16,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 1,
        experts: 2,
        tie_embeddings: false,
        attention: AttentionPattern::Full,
    }
}

/// Stored `[rows, cols]` shape of a training linear, mirroring the trainer.
fn shape(name: &str, cfg: &F32Config) -> (usize, usize) {
    match name.rsplit('.').next().unwrap() {
        "q" => (cfg.hidden, cfg.q_dim()),
        "k" | "v" => (cfg.hidden, cfg.kv_dim()),
        "o" => (cfg.q_dim(), cfg.hidden),
        "gate" | "up" => (cfg.hidden, cfg.intermediate),
        "down" => (cfg.intermediate, cfg.hidden),
        other => panic!("unexpected quantised tensor suffix {other}"),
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

fn device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    match pollster::block_on(WgpuCompute::new()) {
        Ok(compute) => Some((
            Arc::new(compute.device().clone()),
            Arc::new(compute.queue().clone()),
        )),
        Err(error) => {
            eprintln!("skipped: no adapter ({error})");
            None
        }
    }
}

fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (g, w) in got.iter().zip(want.iter()) {
        num += ((*g - *w) as f64).powi(2);
        den += (*w as f64).powi(2);
    }
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Which of the four gradient groups a parameter belongs to.
fn grad_group(name: &str) -> &'static str {
    let suffix = name.rsplit('.').next().unwrap();
    match suffix {
        "q" | "k" | "v" | "o" => "attention q/k/v/o",
        "gate" | "up" | "down" => "ffn and expert FFN",
        "embed" | "lm_head" => "embedding and head",
        _ => "norms, routers and scalars",
    }
}

#[test]
#[ignore = "needs a Vulkan/WGPU device"]
fn device_pack_matches_the_host_pack_before_any_arithmetic() {
    let Some((dev, queue)) = device() else {
        return;
    };
    let cfg = config();
    let cpu = F32Model::new_random(cfg, 0xA11CE);
    let tc = TernaryConfig::default();
    let mut packed = GpuModel::from_f32_model_with_precision_and_packing(
        Arc::clone(&dev),
        Arc::clone(&queue),
        &cpu,
        Precision::Ternary,
        tc,
        true,
    )
    .expect("packed model");
    assert!(packed.packed_ternary_enabled());

    // Construction packs on the host; this refresh packs on the device from
    // the same master, so the comparison is device-versus-host.
    packed
        .refresh_forward_weights_timed(true)
        .expect("device pack refresh");

    let mut checked = 0usize;
    for (name, values) in cpu.tensors() {
        if !ferrisres::training::ternary::should_quantise_tensor(&name) {
            continue;
        }
        let (rows, cols) = shape(&name, &cfg);
        let host = PackedTernary::from_ternary(&TernaryTensor::quantise(values, tc), rows, cols);
        let (words, scales) = packed
            .read_packed(&name)
            .expect("read packed")
            .unwrap_or_else(|| panic!("{name} has no packed buffer"));
        assert_eq!(words, host.packed, "{name}: device words differ from host");
        assert_eq!(
            scales, host.scales,
            "{name}: device scales differ from host"
        );
        checked += 1;
    }
    assert!(checked >= 10, "only {checked} tensors were compared");
    eprintln!("PACK PARITY: {checked} tensors match bit for bit");
}

#[test]
#[ignore = "needs a Vulkan/WGPU device"]
fn packed_and_dense_ternary_training_paths_match() {
    let Some((dev, queue)) = device() else {
        return;
    };
    let cfg = config();
    let seed = 0x5EED_1234u64;
    let tc = TernaryConfig::default();
    let cpu = F32Model::new_random(cfg, seed);

    // The "current" path: dequantised f32 forward copies and dense GEMMs.
    let mut dense = GpuModel::from_f32_model_with_precision_and_packing(
        Arc::clone(&dev),
        Arc::clone(&queue),
        &cpu,
        Precision::Ternary,
        tc,
        false,
    )
    .expect("dense ternary model");
    // The packed path: 2-bit words and group scales, packed kernels for
    // forward and dA.
    let mut packed = GpuModel::from_f32_model_with_precision_and_packing(
        Arc::clone(&dev),
        Arc::clone(&queue),
        &cpu,
        Precision::Ternary,
        tc,
        true,
    )
    .expect("packed ternary model");

    dense
        .refresh_forward_weights_timed(true)
        .expect("dense refresh");
    packed
        .refresh_forward_weights_timed(true)
        .expect("packed refresh");

    let toks = tokens(cfg.vocab, 15, 7);

    let (dense_logits_node, dense_loss) = dense.forward(&toks).expect("dense forward");
    let (packed_logits_node, packed_loss) = packed.forward(&toks).expect("packed forward");
    let dense_logits = dense
        .read_logits(dense_logits_node, toks.len() * cfg.vocab)
        .expect("dense logits");
    let packed_logits = packed
        .read_logits(packed_logits_node, toks.len() * cfg.vocab)
        .expect("packed logits");
    let logit_abs = max_abs(&packed_logits, &dense_logits);
    let logit_rel = rel_err(&packed_logits, &dense_logits);
    eprintln!("PACKED PARITY logits abs={logit_abs:.3e} rel={logit_rel:.3e}");
    assert!(logit_rel <= 1e-5, "logits rel={logit_rel:.3e}");
    assert!(logit_abs <= 1e-5, "logits abs={logit_abs:.3e}");

    dense.backward(dense_loss).expect("dense backward");
    packed.backward(packed_loss).expect("packed backward");

    let mut groups: BTreeMap<&'static str, (f32, f32)> = BTreeMap::new();
    let mut worst = (0.0f32, String::new());
    let mut bad: Vec<(String, f32, f32)> = Vec::new();
    for (name, _) in cpu.tensors() {
        let want = dense.read_grad(&name).expect("dense grad");
        let got = packed.read_grad(&name).expect("packed grad");
        let rel = rel_err(&got, &want);
        let abs = max_abs(&got, &want);
        if rel > 1e-5 || abs > 1e-5 {
            bad.push((name.clone(), rel, abs));
        }
        let entry = groups.entry(grad_group(&name)).or_insert((0.0, 0.0));
        entry.0 = entry.0.max(rel);
        entry.1 = entry.1.max(abs);
        if rel > worst.0 {
            worst = (rel, name.clone());
        }
    }
    for (name, rel, abs) in &bad {
        eprintln!("PACKED PARITY GRAD DIFF {name}: rel={rel:.3e} abs={abs:.3e}");
    }
    assert!(bad.is_empty(), "{} gradients differ", bad.len());
    for (group, (rel, abs)) in &groups {
        eprintln!("PACKED PARITY grad group {group}: rel={rel:.3e} abs={abs:.3e}");
    }
    assert_eq!(groups.len(), 4, "expected four gradient groups");
    eprintln!(
        "PACKED PARITY worst gradient rel={:.3e} ({})",
        worst.0, worst.1
    );

    // Packed + scales must be smaller than the f32 forward copy they replace.
    let memory = packed.packed_memory();
    let packed_bytes: u64 = memory.iter().map(|m| m.packed_bytes + m.scale_bytes).sum();
    let replaced: u64 = memory.iter().map(|m| m.replaced_f32_bytes).sum();
    eprintln!(
        "PACKED MEMORY tensors={} packed+scales={} bytes f32_forward_replaced={} bytes ratio={:.3}",
        memory.len(),
        packed_bytes,
        replaced,
        packed_bytes as f64 / replaced as f64
    );
    assert!(
        packed_bytes * 2 < replaced,
        "packed {packed_bytes} should be well under half of {replaced}"
    );
}
