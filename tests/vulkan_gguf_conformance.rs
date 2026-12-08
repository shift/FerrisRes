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

use ferrisres::inference::model_prefix_cache::ModelPrefixSession;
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

/// Real-model prefix-cache measurement on the Vulkan GGUF path.
///
/// Ignored by default because it loads the 688 MB checkpoint and uploads it.
/// Run on the reference host with:
///
/// ```text
/// cargo test --test vulkan_gguf_conformance -- --ignored --nocapture \
///   vulkan_gguf_prefix_cache_reuses_an_exact_prompt
/// ```
#[test]
#[ignore = "loads the MiniCPM5 checkpoint and uploads weights to Vulkan"]
fn vulkan_gguf_prefix_cache_reuses_an_exact_prompt() {
    let path = std::path::Path::new("/tmp/minicpm5_full.gguf");
    let tok_path = std::path::Path::new("/tmp/tok_openbmb_MiniCPM5-1B.json");
    if !path.exists() || !tok_path.exists() {
        eprintln!("skipping: checkpoint or tokenizer not present");
        return;
    }

    let model = load_gguf_model(path, ModelConfig::minicpm5_1b()).expect("load MiniCPM5 GGUF");
    let teacher = ModelTeacher::new(model);
    let gpu = QuantGpuModel::from_model(teacher.model(), 512).expect("upload to Vulkan");

    let tokenizer =
        ferrisres::model::tokenizer::HfTokenizer::from_tokenizer_json(tok_path).expect("tokenizer");
    // A stable, shared system-prompt-like prefix, repeated to reach the
    // 128-512 token range the task asks for.
    let text = "You are a careful assistant. Answer with one short sentence and cite no sources. "
        .repeat(24);
    let mut ids = tokenizer.encode(&text);
    let trunc = std::env::var("FERRISRES_PREFIX_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256usize);
    ids.truncate(trunc);
    assert!(ids.len() >= 128, "prompt only {} tokens", ids.len());
    eprintln!("prompt_tokens={}", ids.len());

    let forward = |prompt: &[u32], cache: &mut ferrisres::model::model_mapper::DenseKvCache| {
        teacher.forward_cached_gpu(prompt, cache, &gpu)
    };

    // Un-cached: a full GPU prefill, the old behaviour.
    let mut full_cache = teacher.new_kv_cache(ids.len() + 32);
    let t0 = std::time::Instant::now();
    let full = teacher.forward_cached_gpu(&ids, &mut full_cache, &gpu);
    let uncached_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Optional determinism probe: a second independent full prefill.
    if std::env::var("FERRISRES_PREFIX_DETERMINISM").is_ok() {
        let mut probe_cache = teacher.new_kv_cache(ids.len() + 32);
        let probe = teacher.forward_cached_gpu(&ids, &mut probe_cache, &gpu);
        let (max_probe, _mean_probe, same_probe) = logits_close(&probe, &full);
        eprintln!("probe max_abs_vs_full={max_probe:e} greedy_equal={same_probe}");
    }

    // Cached: open a cold session, prefill once, then repeat exactly.
    let dir = std::env::temp_dir().join(format!(
        "ferrisres-vulkan-prefix-real-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut session = ModelPrefixSession::open(
        &dir,
        256 * 1024 * 1024,
        "minicpm5-vulkan-real".into(),
        "tok-openbmb".into(),
        Some("bench".into()),
    )
    .expect("session");

    let t1 = std::time::Instant::now();
    let cold = session.prefill_with(&teacher, &ids, ids.len() + 32, &forward);
    let cold_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(cold.covered_len, 0);
    assert_eq!(cold.prefilled_tokens, ids.len());

    let t2 = std::time::Instant::now();
    let warm = session.prefill_with(&teacher, &ids, ids.len() + 32, &forward);
    let warm_ms = t2.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(warm.covered_len, ids.len(), "exact repeat must hit");
    assert_eq!(warm.prefilled_tokens, 0);

    let (max_cold, _mean_cold, same_cold) = logits_close(&cold.logits, &full);
    let (max_warm, _mean_warm, same_warm) = logits_close(&warm.logits, &full);
    let arg = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap()
    };
    eprintln!(
        "full_argmax={} cold_argmax={} warm_argmax={} max_cold={max_cold:e} max_warm={max_warm:e}",
        arg(&full),
        arg(&cold.logits),
        arg(&warm.logits)
    );
    assert!(
        same_cold && same_warm,
        "greedy token changed with the cache"
    );
    assert!(max_cold <= 1e-2 && max_warm <= 1e-2, "cache changed logits");

    eprintln!(
        "adapter={} software={} uncached={:.2} ms ({:.2} tok/s) cold={:.2} ms ({:.2} tok/s) warm={:.2} ms ({:.2} tok/s) speedup={:.2}x cached_tokens={} prefill_tokens={} max_abs_vs_full={:.3e}/{:.3e}",
        gpu.adapter_name(),
        gpu.software,
        uncached_ms,
        ids.len() as f64 / (uncached_ms / 1000.0).max(1e-9),
        cold_ms,
        ids.len() as f64 / (cold_ms / 1000.0).max(1e-9),
        warm_ms,
        ids.len() as f64 / (warm_ms / 1000.0).max(1e-9),
        uncached_ms / warm_ms.max(1e-9),
        warm.covered_len,
        warm.prefilled_tokens,
        max_cold,
        max_warm,
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn peak_rss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse().ok())
        })
        .unwrap_or(0)
}

/// Honest 128/512-token benchmark of the fully-resident Vulkan path.
///
/// ```text
/// cargo test --release --test vulkan_gguf_conformance -- --ignored --nocapture \
///   vulkan_gguf_resident_benchmark
/// ```
#[test]
#[ignore = "loads MiniCPM5 and uploads weights; run in release for timings"]
fn vulkan_gguf_resident_benchmark() {
    let path = std::path::Path::new("/tmp/minicpm5_full.gguf");
    let tok_path = std::path::Path::new("/tmp/tok_openbmb_MiniCPM5-1B.json");
    if !path.exists() || !tok_path.exists() {
        eprintln!("skipping: checkpoint or tokenizer not present");
        return;
    }

    let t0 = std::time::Instant::now();
    let model = load_gguf_model(path, ModelConfig::minicpm5_1b()).expect("load MiniCPM5 GGUF");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let teacher = ModelTeacher::new(model);

    let t1 = std::time::Instant::now();
    let gpu = QuantGpuModel::from_model(teacher.model(), 512).expect("upload to Vulkan");
    let upload_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let tokenizer =
        ferrisres::model::tokenizer::HfTokenizer::from_tokenizer_json(tok_path).expect("tokenizer");
    let text = "You are a careful assistant. Answer with one short sentence and cite no sources. "
        .repeat(48);
    let all_ids = tokenizer.encode(&text);

    eprintln!(
        "adapter={} software={} load_ms={:.1} upload_ms={:.1} resident_mb={} peak_rss_mb={}",
        gpu.adapter_name(),
        gpu.software,
        load_ms,
        upload_ms,
        gpu.resident_bytes / (1024 * 1024),
        peak_rss_kb() / 1024,
    );

    // First-use shader compilation / pipeline warmup is real but not part of a
    // steady-state tok/s number; run a short prefill first and report it apart.
    {
        let warm_ids: Vec<u32> = all_ids.iter().copied().take(4).collect();
        let mut warm_cache = teacher.new_kv_cache(64);
        let tw = std::time::Instant::now();
        let _ = teacher.forward_cached_gpu(&warm_ids, &mut warm_cache, &gpu);
        eprintln!("warmup_ms={:.1}", tw.elapsed().as_secs_f64() * 1000.0);
    }

    let lengths: Vec<usize> = std::env::var("FERRISRES_BENCH_N")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|v| v.trim().parse::<usize>().ok())
                .collect()
        })
        .filter(|v: &Vec<usize>| !v.is_empty())
        .unwrap_or_else(|| vec![128, 512]);
    for &n in &lengths {
        let ids: Vec<u32> = all_ids.iter().copied().take(n).collect();
        assert_eq!(
            ids.len(),
            n,
            "tokenizer produced only {} tokens",
            all_ids.len()
        );
        let mut cache = teacher.new_kv_cache(n + 32);

        let t = std::time::Instant::now();
        let logits = teacher.forward_cached_gpu(&ids, &mut cache, &gpu);
        let prefill_s = t.elapsed().as_secs_f64();
        assert!(logits.iter().all(|v| v.is_finite()));

        let mut next = [logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap() as u32];
        let decode_steps = 8usize;
        let td = std::time::Instant::now();
        for _ in 0..decode_steps {
            let out = teacher.forward_cached_gpu(&next, &mut cache, &gpu);
            next = [out
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .map(|(i, _)| i)
                .unwrap() as u32];
        }
        let decode_s = td.elapsed().as_secs_f64();
        eprintln!(
            "tokens={} prefill_tok_s={:.3} ttft_ms={:.1} decode_tok_s={:.3} decode_ms_per_tok={:.1} peak_rss_mb={}",
            n,
            n as f64 / prefill_s.max(1e-9),
            prefill_s * 1000.0,
            decode_steps as f64 / decode_s.max(1e-9),
            decode_s * 1000.0 / decode_steps as f64,
            peak_rss_kb() / 1024,
        );
    }
}
