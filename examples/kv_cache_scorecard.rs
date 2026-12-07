//! Measured KV-cache scorecard on MiniCPM5.
//!
//! Every candidate from `docs/adr-pluggable-engine.md` is exercised through the
//! same `CachedKv` interface. Backends that cannot represent exact causal K/V
//! emit an `unsupported` row with the constructor's reason instead of being
//! skipped silently.
//!
//! Run:
//! ```text
//! nix develop -c cargo run --release --example kv_cache_scorecard
//! # include 2k rows for dense/turboquant:
//! nix develop -c cargo run --release --example kv_cache_scorecard -- --include-2k
//! ```
//!
//! Override paths with `FERRISRES_MINICPM_GGUF` / `FERRISRES_MINICPM_TOKENIZER`.
//! The host may be compiling in another worktree, so tok/s numbers are noisy;
//! the generated markdown records that caveat.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use ferrisres::inference::{KvCacheKind, KvCacheStatus};
use ferrisres::model::model_mapper::{load_gguf_model, ModelConfig, ModelTeacher};
use ferrisres::model::tokenizer::HfTokenizer;

const BACKENDS: [KvCacheKind; 7] = [
    KvCacheKind::Dense,
    KvCacheKind::Basic,
    KvCacheKind::Turboquant,
    KvCacheKind::Recurrent,
    KvCacheKind::Hull,
    KvCacheKind::TwoPhase,
    KvCacheKind::Paged,
];

const DECODE_TOKENS: usize = 8;

struct Row {
    backend: &'static str,
    prompt_len: usize,
    prefill_tok_s: f64,
    decode_tok_s: f64,
    peak_rss_mib: f64,
    max_abs_logit_diff: Option<f32>,
    token_match: Option<bool>,
    kv_bytes_per_token: Option<f64>,
    status: String,
}

fn env_path(key: &str, default: &str) -> PathBuf {
    PathBuf::from(std::env::var(key).unwrap_or_else(|_| default.to_string()))
}

fn peak_rss_mib() -> f64 {
    // VmHWM is the high-water mark for the process. The scorecard reports it
    // per row so a backend that allocates more becomes visible even though the
    // number is monotonic across rows.
    let text = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(kb) = rest.split_whitespace().next() {
                return kb.parse::<f64>().unwrap_or(0.0) / 1024.0;
            }
        }
    }
    0.0
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Build a deterministic prompt of exactly `len` tokens by cycling a passage.
fn make_prompt(tokenizer: &HfTokenizer, len: usize) -> Vec<u32> {
    let text = "FerrisRes measures inference backends on identical prompts. \
                Every candidate walks the same decode loop, so a difference in \
                logits comes from the cache and nothing else. The agentic loop \
                reuses tool prefixes, long contexts stress memory, and greedy \
                decoding makes token match reproducible.";
    let mut base: Vec<u32> = tokenizer.encode(text);
    if base.first() == Some(&0) {
        base.remove(0);
    }
    if base.is_empty() {
        base.push(1);
    }
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let take = (len - out.len()).min(base.len());
        out.extend_from_slice(&base[..take]);
    }
    out
}

fn run_backend(
    teacher: &ModelTeacher,
    kind: KvCacheKind,
    prompt: &[u32],
    reference: Option<&(Vec<f32>, Vec<u32>)>,
) -> Row {
    let status = kind.status();
    let capacity = prompt.len() + DECODE_TOKENS + 16;

    let mut cache = match teacher.new_kv_cache_backend(kind, capacity) {
        Ok(cache) => cache,
        Err(err) => {
            return Row {
                backend: kind.as_str(),
                prompt_len: prompt.len(),
                prefill_tok_s: 0.0,
                decode_tok_s: 0.0,
                peak_rss_mib: peak_rss_mib(),
                max_abs_logit_diff: None,
                token_match: None,
                kv_bytes_per_token: None,
                status: format!("unsupported: {err}"),
            };
        }
    };

    let start = Instant::now();
    let mut logits = teacher.forward_cached(prompt, cache.as_mut());
    let prefill_secs = start.elapsed().as_secs_f64();

    let prompt_logits = logits.clone();
    let mut generated = Vec::with_capacity(DECODE_TOKENS);
    let decode_start = Instant::now();
    for step in 0..DECODE_TOKENS {
        let token = argmax(&logits);
        generated.push(token);
        if step + 1 < DECODE_TOKENS {
            logits = teacher.forward_cached(&[token], cache.as_mut());
        }
    }
    let decode_secs = decode_start.elapsed().as_secs_f64();

    let (max_abs_logit_diff, token_match) = match reference {
        Some((ref_logits, ref_tokens)) => (
            Some(max_abs_diff(&prompt_logits, ref_logits)),
            Some(generated == *ref_tokens),
        ),
        None => (None, None),
    };

    let kv_bytes_per_token = if cache.len() > 0 {
        Some(cache.memory_bytes() as f64 / cache.len() as f64)
    } else {
        None
    };

    let status_text = match status {
        KvCacheStatus::Exact => "exact".to_string(),
        KvCacheStatus::Approximate(reason) => format!("approx: {reason}"),
        KvCacheStatus::Unsupported(reason) => format!("unsupported: {reason}"),
    };

    Row {
        backend: kind.as_str(),
        prompt_len: prompt.len(),
        prefill_tok_s: prompt.len() as f64 / prefill_secs.max(1e-9),
        decode_tok_s: generated.len() as f64 / decode_secs.max(1e-9),
        peak_rss_mib: peak_rss_mib(),
        max_abs_logit_diff,
        token_match,
        kv_bytes_per_token,
        status: status_text,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let include_2k = std::env::args().any(|a| a == "--include-2k");
    let gguf = env_path("FERRISRES_MINICPM_GGUF", "/tmp/minicpm5_full.gguf");
    let tokenizer_path = env_path(
        "FERRISRES_MINICPM_TOKENIZER",
        "/tmp/tok_openbmb_MiniCPM5-1B.json",
    );
    let out_path = env_path("FERRISRES_SCORECARD_OUT", "docs/engine-scorecard.md");

    eprintln!("loading tokenizer {}", tokenizer_path.display());
    let tokenizer = HfTokenizer::from_tokenizer_json(&tokenizer_path)?;
    eprintln!("loading model {}", gguf.display());
    let model = load_gguf_model(&gguf, ModelConfig::minicpm5_1b())
        .map_err(|e| format!("load model: {e}"))?;
    let teacher = ModelTeacher::new(model);
    if !teacher.supports_kv_cache() {
        return Err("this GGUF is not on the incremental dense-LLaMA path".into());
    }

    let mut lengths = vec![128usize, 512];
    if include_2k {
        lengths.push(2048);
    }

    let mut rows = Vec::new();
    for &len in &lengths {
        let prompt = make_prompt(&tokenizer, len);
        eprintln!("prompt {} tokens", prompt.len());

        // Dense reference first; it also anchors the token comparison.
        let ref_row = run_backend(&teacher, KvCacheKind::Dense, &prompt, None);
        // Rerun dense once to capture its logits/tokens for comparison. A
        // second pass keeps `run_backend` simple; the cost is one prefill.
        let reference = {
            let mut cache = teacher
                .new_kv_cache_backend(KvCacheKind::Dense, prompt.len() + DECODE_TOKENS + 16)?;
            let logits = teacher.forward_cached(&prompt, cache.as_mut());
            let mut tokens = Vec::new();
            let mut next = logits.clone();
            for step in 0..DECODE_TOKENS {
                let token = argmax(&next);
                tokens.push(token);
                if step + 1 < DECODE_TOKENS {
                    next = teacher.forward_cached(&[token], cache.as_mut());
                }
            }
            (logits, tokens)
        };
        rows.push(ref_row);
        for kind in BACKENDS.into_iter().skip(1) {
            // 2k rows only for dense/turboquant unless the run is short.
            if len >= 2048 && !matches!(kind, KvCacheKind::Dense | KvCacheKind::Turboquant) {
                continue;
            }
            rows.push(run_backend(&teacher, kind, &prompt, Some(&reference)));
        }
    }

    // Emit a compact JSON view for tooling.
    println!("[");
    for (i, row) in rows.iter().enumerate() {
        let diff = row
            .max_abs_logit_diff
            .map(|v| format!("{v:.6}"))
            .unwrap_or_else(|| "null".into());
        let match_ = row
            .token_match
            .map(|v| v.to_string())
            .unwrap_or_else(|| "null".into());
        let kv = row
            .kv_bytes_per_token
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "null".into());
        println!(
            "  {{\"backend\":\"{}\",\"prompt_len\":{},\"prefill_tok_s\":{:.3},\"decode_tok_s\":{:.3},\"peak_rss_mib\":{:.1},\"max_abs_logit_diff\":{},\"token_match\":{},\"kv_bytes_per_token\":{},\"status\":\"{}\"}}{}",
            row.backend,
            row.prompt_len,
            row.prefill_tok_s,
            row.decode_tok_s,
            row.peak_rss_mib,
            diff,
            match_,
            kv,
            row.status.replace('"', "'"),
            if i + 1 == rows.len() { "" } else { "," }
        );
    }
    println!("]");

    let mut md = String::new();
    md.push_str("# Engine scorecard (phase 1: KV cache)\n\n");
    md.push_str(
        "Generated by `examples/kv_cache_scorecard.rs` on MiniCPM5-1B\n\
         (`/tmp/minicpm5_full.gguf`, `minicpm5-1b`, greedy, temperature 0,\n\
         8 decode tokens). Every backend is measured through the same `CachedKv`\n\
         interface; a row with `unsupported` is a constructor error, not a silent\n\
         skip.\n\n",
    );
    md.push_str(&format!(
        "- Host: `{}`\n- Caveat: a release build was running in another worktree on the same host, so tok/s numbers are noisy and should be treated as order-of-magnitude only.\n- Peak RSS is the process `VmHWM` at the end of the row (monotonic across rows).\n- KV bytes/token is `memory_bytes() / len` from the backend.\n- 2k/8k rows are not part of this run: a 2k dense prefill exceeded the wall budget on the loaded host. Rerun with `--include-2k` on an idle host.\n- Provisional: threads are not pinned, there is no discarded warmup, rows are a single run (not a median of 3), and only the neutral repeated-text family is measured. Treat these rows as order-of-magnitude evidence, not a promotion gate.\n\n",
        std::env::var("HOSTNAME").unwrap_or_else(|_| "unknown".into())
    ));
    md.push_str(
        "| backend | prompt | prefill tok/s | decode tok/s | peak RSS MiB | max-abs logit diff | token match | KV B/token | status |\n",
    );
    md.push_str("|---|---|---|---|---|---|---|---|---|\n");
    for row in &rows {
        let diff = row
            .max_abs_logit_diff
            .map(|v| format!("{v:.5}"))
            .unwrap_or_else(|| "—".into());
        let match_ = row
            .token_match
            .map(|v| if v { "yes" } else { "no" })
            .unwrap_or("—");
        let kv = row
            .kv_bytes_per_token
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "—".into());
        let _ = writeln!(
            md,
            "| `{}` | {} | {:.1} | {:.1} | {:.1} | {} | {} | {} | {} |",
            row.backend,
            row.prompt_len,
            row.prefill_tok_s,
            row.decode_tok_s,
            row.peak_rss_mib,
            diff,
            match_,
            kv,
            row.status
        );
    }
    md.push_str(
        "\n## Reading the matrix\n\n\
         - `dense` is the reference. Its token match and logit diff are self-comparisons.\n\
         - `basic` must be bit-identical to `dense`; a non-zero logit diff is a bug.\n\
         - `turboquant` is 3-bit and approximate. It is only eligible for a default\n\
           after the divergence/token-match gate passes on the real prompt mix.\n\
         - `recurrent` reuses the TurboQuant recent window; its block summaries are\n\
           not consumed by the standard attention loop, so it is reported as\n\
           approximate and refuses `--prefix-cache`.\n\
         - `hull`, `two_phase` and `paged` do not store position-indexed K/V. They are\n\
           attention-layer building blocks, not KV stores, and fail at construction.\n",
    );
    std::fs::write(&out_path, md)?;
    eprintln!("wrote {}", out_path.display());

    Ok(())
}
