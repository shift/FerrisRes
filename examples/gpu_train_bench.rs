//! One-command GPU training benchmark for the real 111M shape.
//!
//! Runs the same forward/backward/optimizer path as `ferrisres train
//! --device gpu` on synthetic tokens (the kernel cost does not depend on the
//! token values), prints per-phase wall times, and — when
//! `FERRISRES_KERNEL_PROFILE=1` — a per-kernel GPU-time table for one forward
//! and one backward.
//!
//! ```text
//! # relative numbers on whatever adapter is present (lavapipe works):
//! FERRISRES_KERNEL_PROFILE=1 cargo run --release --example gpu_train_bench
//!
//! # the 5 December T4 verification (same shapes, 10 steps):
//! FERRISRES_BENCH_STEPS=10 cargo run --release --example gpu_train_bench
//! ```
//!
//! Overrides: `FERRISRES_BENCH_STEPS`, `FERRISRES_BENCH_SEQ`,
//! `FERRISRES_BENCH_WARMUP`, `FERRISRES_BENCH_JSON` (path for a machine-readable
//! summary).

use std::sync::Arc;
use std::time::Instant;

use ferrisres::compute::pipeline::WgpuCompute;
use ferrisres::compute::profile;
use ferrisres::model::linear_attention::AttentionPattern;
use ferrisres::training::f32_trainer::F32Config;
use ferrisres::training::gpu_trainer::GpuModel;
use ferrisres::training::ternary::{Precision, TernaryConfig};

/// The documented Small shape: 111M parameters, two loop visits, two experts,
/// tied head, one KV head. Changing a field here changes what is measured.
fn real_config() -> F32Config {
    F32Config {
        hidden: 768,
        num_layers: 8,
        num_heads: 16,
        num_kv_heads: 1,
        head_dim: 48,
        intermediate: 2048,
        vocab: 32768,
        max_seq: 1024,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 2,
        experts: 2,
        tie_embeddings: true,
        attention: AttentionPattern::Full,
    }
}

fn tokens(seq: usize, seed: u32) -> Vec<u32> {
    let mut state = seed;
    (0..seq)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state % 32768
        })
        .collect()
}

fn main() {
    let steps: usize = std::env::var("FERRISRES_BENCH_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let warmup: usize = std::env::var("FERRISRES_BENCH_WARMUP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let seq: usize = std::env::var("FERRISRES_BENCH_SEQ")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1024);
    let profiling = profile::requested();
    let mut profiled = false;
    let precision = match std::env::var("FERRISRES_BENCH_PRECISION")
        .unwrap_or_else(|_| "f32".to_string())
        .as_str()
    {
        "ternary" => Precision::Ternary,
        "bf16" => Precision::Bf16,
        "f32" => Precision::F32,
        other => panic!("FERRISRES_BENCH_PRECISION must be f32, bf16 or ternary, got {other}"),
    };
    let refresh_every: usize = std::env::var("FERRISRES_BENCH_REFRESH_EVERY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let use_packed = std::env::var("FERRISRES_BENCH_PACKED")
        .map(|v| v != "0")
        .unwrap_or(true);

    let mut cfg = real_config();
    // `max_seq` is a validation bound, not an allocation: raising it to the
    // requested sequence is what lets the documented shape run at 4096 instead
    // of panicking on the 1024 default.
    cfg.max_seq = cfg.max_seq.max(seq);
    let compute = pollster::block_on(WgpuCompute::new()).expect("GPU device");
    let info = compute.adapter_info();
    let features = compute.device().features();
    println!(
        "adapter: {} ({:?}) features={:?} timestamps={}",
        info.name,
        info.backend,
        features,
        features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES)
    );
    println!(
        "config: hidden={} stored_layers={} visits={} experts={} heads={} kv_heads={} head_dim={} inter={} vocab={} tied={} seq={} params={}",
        cfg.hidden,
        cfg.num_layers,
        cfg.visits,
        cfg.experts,
        cfg.num_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.intermediate,
        cfg.vocab,
        cfg.tie_embeddings,
        seq,
        cfg.param_count()
    );

    let device = Arc::new(compute.device().clone());
    let queue = Arc::new(compute.queue().clone());
    let mut model = GpuModel::new_with_precision_and_packing(
        Arc::clone(&device),
        Arc::clone(&queue),
        cfg,
        // Small deterministic weights: the optimizer must move, but a random
        // init of this size costs seconds on the host and does not change the
        // kernel cost. Seed is fixed for reproducibility.
        7,
        precision,
        TernaryConfig::default(),
        use_packed,
    )
    .expect("gpu model");
    if precision == Precision::Ternary {
        model
            .refresh_forward_weights_timed(true)
            .expect("initial ternary refresh");
        let rows = model.packed_memory();
        let packed: u64 = rows.iter().map(|r| r.packed_bytes + r.scale_bytes).sum();
        let replaced: u64 = rows.iter().map(|r| r.replaced_f32_bytes).sum();
        println!(
            "packed ternary: tensors={} packed_bytes={} scales_and_words={} f32_forward_replaced={} ratio={:.3}",
            rows.len(),
            rows.iter().map(|r| r.packed_bytes).sum::<u64>(),
            packed,
            replaced,
            packed as f64 / replaced.max(1) as f64
        );
    }

    // The CLI trainer checkpoints visits automatically at long sequences; the
    // bench builds the model directly, so it has to ask for the same bound or
    // both visits' activations and the 512 MiB logits buffer cannot coexist.
    if seq >= 2048 && cfg.visits > 1 {
        model.set_visit_checkpointing(true);
    }

    let input = tokens(seq, 12_345);
    let mut phase = Phase::default();

    for step in 0..(warmup + steps) {
        let measured = step >= warmup;
        let mut row = Phase::default();
        let total = Instant::now();

        let attribute = profiling && measured && !profiled;
        if attribute {
            profile::reset_totals();
        }

        let t = Instant::now();
        if precision == Precision::Ternary && (step % refresh_every == 0) {
            model
                .refresh_forward_weights_timed(true)
                .expect("ternary refresh");
        }
        row.refresh_ms = t.elapsed().as_secs_f64() * 1e3;

        let t = Instant::now();
        let (_logits, loss) = model.forward(&input).expect("forward");
        row.forward_ms = t.elapsed().as_secs_f64() * 1e3;
        if attribute {
            println!("{}", profile::report("forward kernels"));
            profile::reset_totals();
        }

        // The trainer reads the loss scalar instead of the logits, so measure
        // that same round-trip here; `ce` stays in the line for the parsers
        // that read this format and is 0 because no host softmax runs.
        let t = Instant::now();
        let loss_value = model.read_scalar(loss).expect("loss");
        row.readback_ms = t.elapsed().as_secs_f64() * 1e3;
        row.cross_entropy_ms = 0.0;

        let t = Instant::now();
        model.backward(loss).expect("backward");
        model.clear_activations();
        row.backward_ms = t.elapsed().as_secs_f64() * 1e3;

        if attribute {
            println!("{}", profile::report("backward kernels"));
            profile::reset_totals();
            profiled = true;
        }

        let t = Instant::now();
        model.accumulate_grads().expect("accumulate");
        row.accumulate_ms = t.elapsed().as_secs_f64() * 1e3;

        let t = Instant::now();
        model.step_accumulated(0.001, 1).expect("optimizer step");
        row.optimizer_ms = t.elapsed().as_secs_f64() * 1e3;

        let t = Instant::now();
        model.reset_accumulators().expect("reset");
        row.reset_ms = t.elapsed().as_secs_f64() * 1e3;

        row.total_ms = total.elapsed().as_secs_f64() * 1e3;
        println!(
            "step {}: total={:.1}ms refresh={:.1} fwd={:.1} readback={:.1} ce={:.1} bwd={:.1} acc={:.1} adam={:.1} reset={:.1} loss={:.4}",
            step,
            row.total_ms,
            row.refresh_ms,
            row.forward_ms,
            row.readback_ms,
            row.cross_entropy_ms,
            row.backward_ms,
            row.accumulate_ms,
            row.optimizer_ms,
            row.reset_ms,
            loss_value
        );
        if measured && step >= warmup {
            phase.add(&row);
        }
    }

    let n = steps.max(1) as f64;
    println!(
        "mean over {} steps: total={:.1}ms refresh={:.1} fwd={:.1} readback={:.1} ce={:.1} bwd={:.1} acc={:.1} adam={:.1} reset={:.1}",
        steps,
        phase.total_ms / n,
        phase.refresh_ms / n,
        phase.forward_ms / n,
        phase.readback_ms / n,
        phase.cross_entropy_ms / n,
        phase.backward_ms / n,
        phase.accumulate_ms / n,
        phase.optimizer_ms / n,
        phase.reset_ms / n
    );
    println!(
        "tokens/s: {:.2}",
        (seq * steps) as f64 / (phase.total_ms / 1e3)
    );

    if let Some(path) = std::env::var_os("FERRISRES_BENCH_JSON") {
        let json = format!(
            "{{\"adapter\": {:?}, \"backend\": {:?}, \"steps\": {}, \"seq\": {}, \"total_ms\": {}, \"forward_ms\": {}, \"backward_ms\": {}, \"readback_ms\": {}, \"cross_entropy_ms\": {}}}",
            info.name,
            format!("{:?}", info.backend),
            steps,
            seq,
            phase.total_ms / n,
            phase.forward_ms / n,
            phase.backward_ms / n,
            phase.readback_ms / n,
            phase.cross_entropy_ms / n
        );
        if let Err(error) = std::fs::write(&path, json) {
            eprintln!("could not write {}: {error}", path.to_string_lossy());
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Phase {
    refresh_ms: f64,
    forward_ms: f64,
    readback_ms: f64,
    cross_entropy_ms: f64,
    backward_ms: f64,
    accumulate_ms: f64,
    optimizer_ms: f64,
    reset_ms: f64,
    total_ms: f64,
}

impl Phase {
    fn add(&mut self, other: &Phase) {
        self.refresh_ms += other.refresh_ms;
        self.forward_ms += other.forward_ms;
        self.readback_ms += other.readback_ms;
        self.cross_entropy_ms += other.cross_entropy_ms;
        self.backward_ms += other.backward_ms;
        self.accumulate_ms += other.accumulate_ms;
        self.optimizer_ms += other.optimizer_ms;
        self.reset_ms += other.reset_ms;
        self.total_ms += other.total_ms;
    }
}
