//! L1 tool-prefix KV cache benchmark on MiniCPM5.
//!
//! Two requests use ten tools each, with eight shared leading canonical tools
//! and two different trailing tools. The second request should restore the
//! eight-tool boundary and prefill only the remaining tool blocks plus the
//! conversation tail.
//!
//! Run:
//! ```text
//! nix develop -c cargo run --release --example tool_prefix_cache_bench
//! ```
//!
//! Override paths with `FERRISRES_MINICPM_GGUF` and
//! `FERRISRES_MINICPM_TOKENIZER` (defaults are the CI fixtures).

use std::path::PathBuf;
use std::time::Instant;

use ferrisres::inference::tool_prefix_cache::{
    canonical_tools, render_tool_prefix, ToolPrefixSession,
};
use ferrisres::model::gemma_mapper::{load_gemma4_model_gguf, Gemma4Config, Gemma4Teacher};
use ferrisres::model::tokenizer::HfTokenizer;
use serde_json::{json, Value};

fn tool(name: &str, description: &str) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Search or input text" }
                },
                "required": ["query"]
            }
        }
    })
}

fn tool_set_a() -> Value {
    Value::Array(vec![
        tool("tool_00", "Read a file from the workspace"),
        tool("tool_01", "Write a file to the workspace"),
        tool("tool_02", "List files in a directory"),
        tool("tool_03", "Run a shell command"),
        tool("tool_04", "Search the web"),
        tool("tool_05", "Fetch a URL"),
        tool("tool_06", "Query a SQL database"),
        tool("tool_07", "Send an email"),
        tool("tool_08", "Create a calendar event"),
        tool("tool_09", "Open a pull request"),
    ])
}

fn tool_set_b() -> Value {
    Value::Array(vec![
        tool("tool_07", "Send an email"),
        tool("tool_00", "Read a file from the workspace"),
        tool("tool_02", "List files in a directory"),
        tool("tool_01", "Write a file to the workspace"),
        tool("tool_06", "Query a SQL database"),
        tool("tool_04", "Search the web"),
        tool("tool_03", "Run a shell command"),
        tool("tool_05", "Fetch a URL"),
        tool("tool_10", "Create a Jira ticket"),
        tool("tool_11", "Post a Slack message"),
    ])
}

fn conversation(question: &str) -> String {
    format!("<user>\n{question}\n</user>\n<done>\n")
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gguf = std::env::var("FERRISRES_MINICPM_GGUF")
        .unwrap_or_else(|_| "/tmp/minicpm5_full.gguf".to_string());
    let tokenizer_path = std::env::var("FERRISRES_MINICPM_TOKENIZER")
        .unwrap_or_else(|_| "/tmp/tok_openbmb_MiniCPM5-1B.json".to_string());
    let gguf_path = PathBuf::from(&gguf);
    let tok_path = PathBuf::from(&tokenizer_path);
    assert!(
        gguf_path.exists(),
        "missing MiniCPM5 GGUF at {}; set FERRISRES_MINICPM_GGUF",
        gguf_path.display()
    );
    assert!(
        tok_path.exists(),
        "missing tokenizer at {}; set FERRISRES_MINICPM_TOKENIZER",
        tok_path.display()
    );

    eprintln!("loading tokenizer {}", tok_path.display());
    let tokenizer = HfTokenizer::from_tokenizer_json(&tok_path)?;
    eprintln!("loading model {}", gguf_path.display());
    let model = load_gemma4_model_gguf(&gguf_path, Gemma4Config::minicpm5_1b())
        .map_err(|e| format!("load model: {e}"))?;
    let teacher = Gemma4Teacher::new(model);
    if !teacher.supports_kv_cache() {
        return Err("this GGUF is not on the incremental dense-Llama path".into());
    }

    let system = Some("You are an agentic assistant. Use the available tools when needed.");
    let encode = |text: &str| tokenizer.encode(text);

    let set_a = tool_set_a();
    let set_b = tool_set_b();
    let canonical_a = canonical_tools(&set_a);
    let canonical_b = canonical_tools(&set_b);
    assert_eq!(
        &canonical_a[..8],
        &canonical_b[..8],
        "the benchmark expects eight shared leading canonical tools"
    );

    let question_a = "Summarise the repository layout and open issues.";
    let question_b = "Draft a release note from the latest commits.";
    let text_a = format!(
        "{}{}",
        render_tool_prefix(system, &canonical_a),
        conversation(question_a)
    );
    let text_b = format!(
        "{}{}",
        render_tool_prefix(system, &canonical_b),
        conversation(question_b)
    );
    let ids_a = encode(&text_a);
    let ids_b = encode(&text_b);
    eprintln!(
        "prompt tokens: first={} second={}",
        ids_a.len(),
        ids_b.len()
    );

    // Baseline: one full prefill for each request, no cache.
    let run_full = |ids: &[u32]| -> (f64, Vec<f32>) {
        let mut cache = teacher.new_kv_cache(ids.len() + 32);
        let start = Instant::now();
        let logits = teacher.forward_cached(ids, &mut cache);
        (start.elapsed().as_secs_f64(), logits)
    };
    let (_full_a_secs, _) = run_full(&ids_a);
    let (full_b_secs, full_b_logits) = run_full(&ids_b);

    // L1 tool-prefix cache. The first request warms the boundary snapshots; the
    // second is measured.
    let dir = std::env::temp_dir().join(format!(
        "ferrisres-tool-prefix-bench-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    let mut session = ToolPrefixSession::open(
        &dir,
        512 * 1024 * 1024,
        format!("bench:{}", gguf_path.display()),
        format!("bench:{}", tok_path.display()),
        "agentic".to_string(),
        Some("bench".to_string()),
    )?;

    let warm = session.prefill(
        &teacher,
        &ids_a,
        ids_a.len() + 32,
        system,
        Some(&set_a),
        &encode,
    );
    eprintln!(
        "warm request: cached={} prefilled={} snapshots={}",
        warm.cached_tokens,
        warm.prefill_tokens,
        session.len()
    );

    let start = Instant::now();
    let cached = session.prefill(
        &teacher,
        &ids_b,
        ids_b.len() + 32,
        system,
        Some(&set_b),
        &encode,
    );
    let cached_secs = start.elapsed().as_secs_f64();
    let diff = max_abs_diff(&cached.logits, &full_b_logits);

    let fmt_tok_s = |tokens: usize, secs: f64| tokens as f64 / secs.max(1e-9);
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "model": gguf_path.display().to_string(),
            "tokenizer": tok_path.display().to_string(),
            "tokens": {
                "first_prompt": ids_a.len(),
                "second_prompt": ids_b.len(),
                "shared_system_and_tools": cached.tool_prefix_hit_len,
                "shared_tools": cached.tool_prefix_hit_tools,
            },
            "without_tool_prefix_cache": {
                "prefill_tokens": ids_b.len(),
                "prefill_ms": (full_b_secs * 1000.0) as u64,
                "prefill_tokens_per_sec": fmt_tok_s(ids_b.len(), full_b_secs),
            },
            "with_tool_prefix_cache": {
                "cached_tokens": cached.cached_tokens,
                "prefill_tokens": cached.prefill_tokens,
                "prefill_ms": (cached_secs * 1000.0) as u64,
                "prefill_tokens_per_sec": fmt_tok_s(cached.prefill_tokens, cached_secs),
                "source": format!("{:?}", cached.source),
            },
            "speedup": full_b_secs / cached_secs.max(1e-9),
            "max_abs_logit_diff_vs_full": diff,
            "stats": {
                "requests": session.stats().hits + session.stats().misses,
                "hits": session.stats().hits,
                "misses": session.stats().misses,
                "memory_snapshots": session.stats().entries,
                "memory_bytes": session.stats().bytes,
            },
        }))?
    );
    if diff > 1e-3 {
        return Err(format!("cached logits differ from full prefill: {diff:e}").into());
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
