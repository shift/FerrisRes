//! Standardized node probe: backend micro-kernels plus an optional model
//! request probe through the node's existing serve path.
//!
//! Every number that reaches the controller is produced here, with fixed
//! controls (warmup, `temperature=0`, median of N) and a `PROBE_VERSION`.
//! Models that are absent are not guessed: the model fields stay empty and
//! only micro-kernel numbers are reported.

use std::io::{BufRead, BufReader};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::{
    median, Architecture, Backend, BenchControls, BenchmarkVector, Capability, CapabilitySet,
    MicroBench, ModelFormat, ModelManifest, Precision, PROBE_VERSION,
};

/// Request shape used by the model probe. Kept small so a slow node can still
/// produce a score without holding the controller up for minutes.
pub const PROBE_PROMPT: &str = "Answer with one short sentence. What is two plus two?";
pub const PROBE_MAX_TOKENS: usize = 24;

/// Result of the model request probe.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelProbeResult {
    pub prefill_tokens_per_sec: f64,
    pub decode_tokens_per_sec: f64,
    pub ttft_ms: f64,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub samples: u32,
}

/// Pick a capability set for one backend after its micro-kernel probe.
///
/// Formats, architectures, and quants are added per model by
/// [`profile_capabilities`]. The feature list is explicit per backend: this
/// function never unions the other backend's set, so CPU and Vulkan can
/// diverge without changing the type.
pub fn probed_features(backend: Backend, micro_available: bool) -> CapabilitySet {
    if !micro_available {
        return CapabilitySet::new();
    }
    let mut caps = CapabilitySet::new();
    // The engine's feature implementations are backend-neutral today, but the
    // controller records them separately per backend. A backend that fails its
    // micro-kernel probe gets an empty set, never an inherited one.
    caps.extend(Capability::features().iter().copied());
    // The Vulkan adapter is only considered usable when wgpu initialized and
    // the dense matmul kernel ran; that is what `micro_available` encodes.
    let _ = backend;
    caps
}

/// Capabilities a backend advertises for the models it has on disk: the
/// probed feature set plus the structural capabilities of every model it can
/// execute.
pub fn profile_capabilities(
    backend: Backend,
    models: &[ModelManifest],
    micro_available: bool,
) -> CapabilitySet {
    let mut caps = probed_features(backend, micro_available);
    for model in models {
        caps.extend(model.structural_capabilities().iter().copied());
    }
    caps
}

/// CPU micro-kernel probe. A blocked f32 matmul is enough to rank CPU nodes
/// and to prove the CPU backend initialized; it is not a substitute for the
/// model probe.
pub fn probe_cpu_micro(threads: usize) -> MicroBench {
    let size = 128usize;
    let iterations = 12u32;
    let a: Vec<f32> = (0..size * size)
        .map(|i| ((i % 17) as f32) * 0.03125 - 0.25)
        .collect();
    let b: Vec<f32> = (0..size * size)
        .map(|i| ((i % 13) as f32) * 0.0625 - 0.5)
        .collect();
    let mut c = vec![0.0f32; size * size];

    // Warmup.
    matmul_blocked(&a, &b, &mut c, size);
    let start = Instant::now();
    for _ in 0..iterations {
        c.fill(0.0);
        matmul_blocked(&a, &b, &mut c, size);
    }
    let elapsed = start.elapsed().as_secs_f64();
    let flops = 2.0 * (size as f64).powi(3) * iterations as f64;
    let matmul_gflops = if elapsed > 0.0 {
        flops / elapsed / 1e9
    } else {
        0.0
    };

    // Streaming copy bandwidth (read + write), 8 MiB.
    let bytes = 8 * 1024 * 1024;
    let src = vec![1.5f32; bytes / 4];
    let mut dst = vec![0.0f32; bytes / 4];
    let start = Instant::now();
    dst.copy_from_slice(&src);
    let elapsed = start.elapsed().as_secs_f64();
    let memory_gib_s = if elapsed > 0.0 {
        (bytes as f64 * 2.0) / elapsed / (1024.0 * 1024.0 * 1024.0)
    } else {
        0.0
    };

    let adapter = std::env::consts::ARCH.to_string();
    MicroBench {
        backend: Backend::Cpu,
        matmul_gflops,
        memory_gib_s,
        adapter,
        threads: threads.max(1),
        available: matmul_gflops > 0.0,
    }
}

fn matmul_blocked(a: &[f32], b: &[f32], c: &mut [f32], n: usize) {
    // i-k-j order: friendly to the row-major inner loop on ordinary CPUs.
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            let brow = &b[k * n..(k + 1) * n];
            let crow = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                crow[j] += aik * brow[j];
            }
        }
    }
}

/// Vulkan micro-kernel probe using the same wgpu compute path as
/// `ferrisres benchmark`.
pub async fn probe_vulkan_micro(threads: usize) -> MicroBench {
    use crate::compute::{GpuBuffer, MatMulOp, WgpuCompute};

    let compute = match WgpuCompute::new().await {
        Ok(compute) => compute,
        Err(error) => {
            return MicroBench {
                backend: Backend::Vulkan,
                matmul_gflops: 0.0,
                memory_gib_s: 0.0,
                adapter: format!("unavailable: {error}"),
                threads: threads.max(1),
                available: false,
            };
        }
    };
    let capability = compute.detect_capability();
    let device = std::sync::Arc::new(compute.device().clone());
    let queue = std::sync::Arc::new(compute.queue().clone());
    let matmul = MatMulOp::new(&device, &queue);

    let size = 128u32;
    let bytes = size as usize * size as usize * std::mem::size_of::<f32>();
    let a = match GpuBuffer::new(&device, bytes, Some("cluster_bench_a")) {
        Ok(buffer) => buffer,
        Err(error) => {
            return unavailable_vulkan(&capability.adapter_name, &error.to_string());
        }
    };
    let b = match GpuBuffer::new(&device, bytes, Some("cluster_bench_b")) {
        Ok(buffer) => buffer,
        Err(error) => {
            return unavailable_vulkan(&capability.adapter_name, &error.to_string());
        }
    };
    let c = match GpuBuffer::new(&device, bytes, Some("cluster_bench_c")) {
        Ok(buffer) => buffer,
        Err(error) => {
            return unavailable_vulkan(&capability.adapter_name, &error.to_string());
        }
    };

    let iterations = 20u32;
    // Warmup, then timed.
    for _ in 0..2 {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cluster_bench_warmup"),
        });
        if matmul
            .dispatch(&mut encoder, &a, &b, &c, size, size, size)
            .is_err()
        {
            return unavailable_vulkan(&capability.adapter_name, "matmul dispatch failed");
        }
        queue.submit(std::iter::once(encoder.finish()));
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());

    let start = Instant::now();
    for _ in 0..iterations {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cluster_bench_matmul"),
        });
        if matmul
            .dispatch(&mut encoder, &a, &b, &c, size, size, size)
            .is_err()
        {
            return unavailable_vulkan(&capability.adapter_name, "matmul dispatch failed");
        }
        queue.submit(std::iter::once(encoder.finish()));
    }
    if device.poll(wgpu::PollType::wait_indefinitely()).is_err() {
        return unavailable_vulkan(&capability.adapter_name, "device poll failed");
    }
    let elapsed = start.elapsed().as_secs_f64();
    let flops = 2.0 * (size as f64).powi(3) * iterations as f64;
    let matmul_gflops = if elapsed > 0.0 {
        flops / elapsed / 1e9
    } else {
        0.0
    };

    MicroBench {
        backend: Backend::Vulkan,
        matmul_gflops,
        memory_gib_s: 0.0,
        adapter: capability.adapter_name,
        threads: threads.max(1),
        available: matmul_gflops > 0.0,
    }
}

fn unavailable_vulkan(adapter: &str, reason: &str) -> MicroBench {
    MicroBench {
        backend: Backend::Vulkan,
        matmul_gflops: 0.0,
        memory_gib_s: 0.0,
        adapter: format!("{adapter} ({reason})"),
        threads: 0,
        available: false,
    }
}

/// Run the micro probe for a backend.
pub async fn probe_micro(backend: Backend, threads: usize) -> MicroBench {
    match backend {
        Backend::Cpu => probe_cpu_micro(threads),
        Backend::Vulkan => probe_vulkan_micro(threads).await,
    }
}

/// Measure one OpenAI chat request through an existing serve endpoint using
/// SSE so TTFT and decode throughput are real. Returns `None` when the
/// endpoint is unreachable or the response is not a usable stream.
pub fn measure_http_model(
    endpoint: &str,
    token: &str,
    model_name: &str,
    prompt: &str,
    max_tokens: usize,
) -> Option<ModelProbeResult> {
    let url = format!("{}/v1/chat/completions", endpoint.trim_end_matches('/'));
    let body = json!({
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": true,
        "stream_options": {"include_usage": true},
    });
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(Duration::from_secs(120))
        .build();
    let request = agent.post(&url).set("Content-Type", "application/json");
    let request = if token.is_empty() {
        request
    } else {
        request.set("Authorization", &format!("Bearer {token}"))
    };

    let start = Instant::now();
    let response = match request.send_json(body) {
        Ok(response) => response,
        Err(error) => {
            tracing::warn!(event = "model_probe_failed", %error, "model probe request failed");
            return None;
        }
    };
    let reader = BufReader::new(response.into_reader());
    let mut ttft: Option<f64> = None;
    let mut completion_tokens = 0usize;
    let mut prompt_tokens = 0usize;
    let mut saw_data = false;

    for line in reader.lines().map_while(Result::ok) {
        let Some(payload) = line.strip_prefix("data:") else {
            continue;
        };
        let payload = payload.trim();
        if payload.is_empty() || payload == "[DONE]" {
            continue;
        }
        let Ok(value) = serde_json::from_str::<Value>(payload) else {
            continue;
        };
        if let Some(usage) = value.get("usage") {
            prompt_tokens = usage
                .get("prompt_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(prompt_tokens as u64) as usize;
            completion_tokens = usage
                .get("completion_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(completion_tokens as u64) as usize;
        }
        let delta = value
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|choices| choices.first())
            .and_then(|choice| choice.get("delta"));
        let has_content = delta
            .and_then(|delta| delta.get("content"))
            .and_then(Value::as_str)
            .map(|text| !text.is_empty())
            .unwrap_or(false);
        if has_content {
            saw_data = true;
            if ttft.is_none() {
                ttft = Some(start.elapsed().as_secs_f64() * 1000.0);
            }
            if completion_tokens == 0 {
                completion_tokens += 1;
            }
        }
    }
    let total_ms = start.elapsed().as_secs_f64() * 1000.0;
    let ttft_ms = ttft?;
    if !saw_data || completion_tokens == 0 {
        return None;
    }
    if prompt_tokens == 0 {
        prompt_tokens = prompt.split_whitespace().count().max(1);
    }
    let decode_ms = (total_ms - ttft_ms).max(0.001);
    Some(ModelProbeResult {
        prefill_tokens_per_sec: if ttft_ms > 0.0 {
            prompt_tokens as f64 / (ttft_ms / 1000.0)
        } else {
            0.0
        },
        decode_tokens_per_sec: completion_tokens as f64 / (decode_ms / 1000.0),
        ttft_ms,
        prompt_tokens,
        completion_tokens,
        samples: 1,
    })
}

/// Run the model probe with one discarded warmup and `iterations` measured
/// requests, returning medians. Each iteration is a separate request, so an
/// engine that caches the prompt is measured as it will actually behave.
pub fn probe_model(
    endpoint: &str,
    token: &str,
    model_name: &str,
    warmup: u32,
    iterations: u32,
) -> Option<ModelProbeResult> {
    for _ in 0..warmup {
        let _ = measure_http_model(endpoint, token, model_name, PROBE_PROMPT, PROBE_MAX_TOKENS);
    }
    let mut prefill = Vec::new();
    let mut decode = Vec::new();
    let mut ttft = Vec::new();
    let mut prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;
    for _ in 0..iterations.max(1) {
        let Some(result) =
            measure_http_model(endpoint, token, model_name, PROBE_PROMPT, PROBE_MAX_TOKENS)
        else {
            continue;
        };
        prefill.push(result.prefill_tokens_per_sec);
        decode.push(result.decode_tokens_per_sec);
        ttft.push(result.ttft_ms);
        prompt_tokens = result.prompt_tokens;
        completion_tokens = result.completion_tokens;
    }
    if decode.is_empty() {
        return None;
    }
    Some(ModelProbeResult {
        prefill_tokens_per_sec: median(&prefill),
        decode_tokens_per_sec: median(&decode),
        ttft_ms: median(&ttft),
        prompt_tokens,
        completion_tokens,
        samples: decode.len() as u32,
    })
}

/// Peak resident set size of this process in bytes (Linux `/proc`; zero when
/// unavailable). The node reports the child serve process separately via its
/// own probe output when it can.
pub fn peak_rss_bytes() -> u64 {
    peak_rss_of_pid(std::process::id())
}

/// Peak resident set for a process, in bytes. Used to report the serve child's
/// real footprint rather than the small supervisor process's.
pub fn peak_rss_of_pid(pid: u32) -> u64 {
    if let Ok(text) = std::fs::read_to_string(format!("/proc/{pid}/status")) {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|value| value.parse::<u64>().ok())
                    .unwrap_or(0);
                return kb.saturating_mul(1024);
            }
        }
    }
    0
}

/// Bytes of KV cache per token for a known model config. Uses the engine's
/// preset dimensions and the precision declared by the node; unknown configs
/// return zero rather than a fabricated number.
pub fn model_config_for_name(config_name: &str) -> Option<crate::model::model_mapper::ModelConfig> {
    use crate::model::model_mapper::ModelConfig;
    match config_name.to_ascii_lowercase().as_str() {
        "e2b" => Some(ModelConfig::gemma4_e2b()),
        "e4b" => Some(ModelConfig::gemma4_e4b()),
        "12b" => Some(ModelConfig::gemma4_12b()),
        "27b" => Some(ModelConfig::gemma4_27b()),
        "27b-mm" => Some(ModelConfig::gemma4_27b_mm()),
        "26b-a4b" => Some(ModelConfig::gemma4_26b_a4b()),
        "31b" => Some(ModelConfig::gemma4_31b()),
        "llama3-8b" => Some(ModelConfig::llama3_8b()),
        "llama3-70b" => Some(ModelConfig::llama3_70b()),
        "mistral-7b" => Some(ModelConfig::mistral_7b()),
        "mixtral-8x7b" => Some(ModelConfig::mixtral_8x7b()),
        "phi3-mini" => Some(ModelConfig::phi3_mini()),
        "qwen2-7b" => Some(ModelConfig::qwen2_7b()),
        "minicpm5-1b" => Some(ModelConfig::minicpm5_1b()),
        "minicpm5-2b" => Some(ModelConfig::minicpm5_2b()),
        "minicpm5-15b-a2.5b" => Some(ModelConfig::minicpm5_15b_a2_5b()),
        _ => None,
    }
}

/// KV bytes per token for a known preset, or zero when the config is unknown.
pub fn kv_bytes_per_token(config_name: &str, precision: Precision) -> u64 {
    let Some(config) = model_config_for_name(config_name) else {
        return 0;
    };
    let bytes_per_element = match precision {
        Precision::F32 => 4u64,
        Precision::F16 | Precision::Bf16 => 2,
    };
    2 * config.num_layers as u64
        * config.num_kv_heads as u64
        * config.head_dim as u64
        * bytes_per_element
}

/// Build a complete benchmark vector after the caller has run both probes.
#[allow(clippy::too_many_arguments)]
pub fn build_vector(
    backend: Backend,
    model_id: &str,
    model_sha256: &str,
    micro: MicroBench,
    model: Option<ModelProbeResult>,
    controls: BenchControls,
    capabilities: CapabilitySet,
    kv_bytes_per_token: u64,
    peak_rss_bytes: u64,
) -> BenchmarkVector {
    let (prefill, decode, ttft, samples) = match model {
        Some(model) => (
            model.prefill_tokens_per_sec,
            model.decode_tokens_per_sec,
            model.ttft_ms,
            model.samples,
        ),
        None => (0.0, 0.0, 0.0, 0),
    };
    BenchmarkVector {
        probe_version: PROBE_VERSION,
        backend,
        model_id: model_id.to_string(),
        model_sha256: model_sha256.to_string(),
        prefill_tokens_per_sec: prefill,
        decode_tokens_per_sec: decode,
        ttft_ms: ttft,
        peak_rss_bytes,
        kv_bytes_per_token,
        samples,
        controls,
        capabilities,
        micro,
    }
}

/// Convenience constructor used by tests and fake nodes. Model probe numbers
/// are supplied directly; no process or GPU is touched.
pub fn synthetic_vector(
    backend: Backend,
    model: &ModelManifest,
    prefill_tokens_per_sec: f64,
    decode_tokens_per_sec: f64,
) -> BenchmarkVector {
    let controls = BenchControls {
        quant: model.quant,
        ..BenchControls::default()
    };
    BenchmarkVector {
        probe_version: PROBE_VERSION,
        backend,
        model_id: model.id.clone(),
        model_sha256: model.sha256.clone(),
        prefill_tokens_per_sec,
        decode_tokens_per_sec,
        ttft_ms: if prefill_tokens_per_sec > 0.0 {
            1000.0 / prefill_tokens_per_sec
        } else {
            0.0
        },
        peak_rss_bytes: 0,
        kv_bytes_per_token: 2 * 24 * 2 * 128 * 4,
        samples: 3,
        controls,
        capabilities: model.capabilities(),
        micro: MicroBench {
            backend,
            matmul_gflops: 1.0,
            memory_gib_s: 1.0,
            adapter: "synthetic".to_string(),
            threads: 1,
            available: true,
        },
    }
}

/// Derive a conservative manifest from CLI inputs when a caller does not
/// provide explicit capabilities. This is deliberately derived, not guessed:
/// unknown architecture/quant only omit their capability, never add one.
#[allow(clippy::too_many_arguments)]
pub fn manifest_from_cli(
    id: &str,
    path: &std::path::Path,
    format: ModelFormat,
    quant: super::QuantType,
    architecture: Architecture,
    precision: Precision,
    tokenizer: Option<&std::path::Path>,
    required: CapabilitySet,
) -> std::io::Result<ModelManifest> {
    ModelManifest::from_file(
        id,
        path,
        format,
        quant,
        architecture,
        precision,
        tokenizer,
        required,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::{median, ModelManifest};

    #[test]
    fn cpu_microbench_is_deterministic_within_tolerance() {
        // A single 4-iteration probe is a scheduling sample, not a measurement:
        // under the parallel libtest harness one probe can be descheduled and
        // report a fraction of its true rate, which made this test fail on a
        // loaded host. Take the best of three probes on each side; contention
        // only ever lowers a sample, so the maximum is the stable estimate.
        let best = || {
            (0..3)
                .map(|_| probe_cpu_micro(4))
                .map(|p| {
                    assert!(p.available);
                    assert_eq!(p.backend, Backend::Cpu);
                    p.matmul_gflops
                })
                .fold(0.0f64, f64::max)
        };
        let a = best();
        let b = best();
        assert!(a > 0.0 && b > 0.0);
        let relative = (a - b).abs() / a.max(1e-9);
        assert!(relative < 0.5, "microbench drifted too far: {} vs {}", a, b);
    }

    #[test]
    fn probe_features_are_never_union_of_other_backend() {
        let cpu = probed_features(Backend::Cpu, true);
        let bad_vulkan = probed_features(Backend::Vulkan, false);
        assert!(cpu.contains(Capability::KvCache));
        assert!(bad_vulkan.is_empty());
    }

    #[test]
    fn synthetic_vector_records_probe_version_and_controls() {
        let model = ModelManifest {
            id: "m".into(),
            sha256: "sha".into(),
            size_bytes: 1,
            format: ModelFormat::Gguf,
            quant: crate::cluster::QuantType::Q4K,
            architecture: Architecture::Llama,
            tokenizer_sha256: "tok".into(),
            precision: Precision::F32,
            required: CapabilitySet::from_iter([Capability::KvCache]),
        };
        let vector = synthetic_vector(Backend::Cpu, &model, 10.0, 5.0);
        assert_eq!(vector.probe_version, PROBE_VERSION);
        assert_eq!(vector.controls.temperature, 0.0);
        assert_eq!(vector.samples, 3);
        assert!(vector.capabilities.contains(Capability::KvCache));
    }

    #[test]
    fn model_probe_without_a_server_returns_none_instead_of_guessing() {
        let result = measure_http_model(
            "http://127.0.0.1:1",
            "",
            "missing",
            PROBE_PROMPT,
            PROBE_MAX_TOKENS,
        );
        assert!(result.is_none());
    }

    #[test]
    fn kv_bytes_are_derived_from_the_preset() {
        let f32_bytes = kv_bytes_per_token("minicpm5-1b", Precision::F32);
        let f16_bytes = kv_bytes_per_token("minicpm5-1b", Precision::F16);
        assert!(f32_bytes > 0);
        assert_eq!(f16_bytes * 2, f32_bytes);
        assert_eq!(kv_bytes_per_token("missing", Precision::F32), 0);
    }

    #[test]
    fn median_helper_is_shared_with_the_probe() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
    }
}
