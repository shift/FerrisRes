//! Wiring tests for the opt-in prefix KV cache.
//!
//! These tests drive [`PrefixSession`] — the type `infer` uses — with a tiny
//! real `CpuBlockAttnResModel` (deterministic synthetic weights, no fixture):
//! every number below comes from a real forward pass. The CLI test runs the
//! real `ferrisres infer` binary on a synthetic native checkpoint.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ferrisres::inference::prefix_cache_wiring::{
    artifact_fingerprint, fingerprint_with_config, PrefixSession,
};
use ferrisres::model::cpu_block_attn_res::{
    BlockConfig, CpuBlockAttnResLayer, CpuBlockAttnResModel, KvSharing,
};
use ferrisres::model::cpu_linear::{CpuLinear, CpuRmsNorm};

const SHARED: usize = 200;
const TOTAL: usize = 300;
const VOCAB: usize = 32;

fn weight(n: usize, seed: f32, mul: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = i as f32 * 0.017 * mul + seed;
            (x.sin() + 0.1 * (x * 1.7).cos()) * 0.1
        })
        .collect()
}

/// A three-layer dense block-attention model.
fn tiny_model_with_vocab(vocab: usize) -> CpuBlockAttnResModel {
    let hd = 16;
    let num_heads = 2;
    let head_dim = hd / num_heads;
    let num_kv_heads = 1;
    let inter = hd * 2;
    let layers = 3;
    let seed = 0.9f32;

    let mk_layer = |idx: usize| CpuBlockAttnResLayer {
        layer_number: idx,
        hidden_dim: hd,
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate_dim: inter,
        attn_norm: CpuRmsNorm::from_weight(vec![1.0f32; hd], 1e-6),
        q_proj: CpuLinear::from_weight(
            weight(hd * num_heads * head_dim, seed + idx as f32 * 0.3, 1.0),
            hd,
            num_heads * head_dim,
        ),
        k_proj: CpuLinear::from_weight(
            weight(hd * num_kv_heads * head_dim, seed + 1.0, 1.1),
            hd,
            num_kv_heads * head_dim,
        ),
        v_proj: CpuLinear::from_weight(
            weight(hd * num_kv_heads * head_dim, seed + 2.0, 1.2),
            hd,
            num_kv_heads * head_dim,
        ),
        out_proj: CpuLinear::from_weight(
            weight(num_heads * head_dim * hd, seed + 3.0, 1.3),
            num_heads * head_dim,
            hd,
        ),
        q_norm: CpuRmsNorm::from_weight(vec![1.0f32; head_dim], 1e-6),
        k_norm: CpuRmsNorm::from_weight(vec![1.0f32; head_dim], 1e-6),
        v_norm: CpuRmsNorm::from_weight(vec![1.0f32; head_dim], 1e-6),
        post_attn_norm: CpuRmsNorm::from_weight(vec![1.0f32; hd], 1e-6),
        pre_ffn_norm: CpuRmsNorm::from_weight(vec![1.0f32; hd], 1e-6),
        ffn_gate: Some(CpuLinear::from_weight(
            weight(hd * inter, seed + 4.0, 1.0),
            hd,
            inter,
        )),
        ffn_up: Some(CpuLinear::from_weight(
            weight(hd * inter, seed + 5.0, 1.0),
            hd,
            inter,
        )),
        ffn_down: Some(CpuLinear::from_weight(
            weight(inter * hd, seed + 6.0, 1.0),
            inter,
            hd,
        )),
        moe: None,
        post_ffn_norm: CpuRmsNorm::from_weight(vec![1.0f32; hd], 1e-6),
        layer_scalar: 1.0,
        ple_input_gate: None,
        ple_projection: None,
        ple_post_norm: None,
        rope_theta: 10000.0,
        partial_rotary_factor: 1.0,
        use_gelu: true,
        kv_shared: false,
    };

    CpuBlockAttnResModel {
        layers: (0..layers).map(mk_layer).collect(),
        embed_tokens: weight(vocab * hd, seed + 7.0, 1.0),
        lm_head: weight(hd * vocab, seed + 8.0, 1.0),
        final_norm: vec![1.0f32; hd],
        hidden_dim: hd,
        vocab_size: vocab,
        num_layers: layers,
        visits: 1,
        kv_sharing: KvSharing::PerVisit,
        local_window: 0,
        final_logit_softcapping: None,
        ple_model_projection: None,
        ple_projection_norm: None,
        embed_tokens_per_layer: None,
        hidden_size_per_layer_input: 0,
        num_kv_shared_layers: 0,
        block_config: BlockConfig {
            num_blocks: 1,
            layers_per_block: layers,
            boundary_layers: vec![layers - 1],
            attn_res_proj: weight(hd * hd, seed + 9.0, 1.0),
            attn_res_norm: vec![1.0f32; hd],
        },
        lora_manager: None,
    }
}

fn tiny_model() -> CpuBlockAttnResModel {
    tiny_model_with_vocab(VOCAB)
}

/// A 300-token prompt whose first 200 tokens are `shared`.
fn prompt() -> (Vec<u32>, Vec<u32>) {
    let shared: Vec<u32> = (0..SHARED)
        .map(|i| ((i as u32).wrapping_mul(2654435761) + 11) % VOCAB as u32)
        .collect();
    let mut full = shared.clone();
    full.extend(
        (0..TOTAL - SHARED)
            .map(|i| ((i as u32).wrapping_mul(40503) + 7) % VOCAB as u32),
    );
    (shared, full)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "logit vector length");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn session(dir: &Path, fingerprint: &str, tokenizer: &str, scope: Option<&str>) -> PrefixSession {
    PrefixSession::open(
        dir,
        64 * 1024 * 1024,
        fingerprint.to_string(),
        tokenizer.to_string(),
        scope.map(str::to_owned),
    )
    .expect("open prefix session")
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = TMP_COUNTER.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "ferrisres-prefix-wiring-{}-{}-{}",
            tag,
            std::process::id(),
            n
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn warm_prefix_prefills_only_the_suffix_impl() {
    let model = tiny_model();
    let (shared, full) = prompt();
    assert_eq!(shared.len(), SHARED);
    assert_eq!(full.len(), TOTAL);

    // The cold call: one full prefill, no cache.
    let reference_all = model.forward_prefill(
        &full,
        &mut ferrisres::inference::prefix_kv_cache::empty_cache_for(&model),
    );
    let reference = &reference_all[(TOTAL - 1) * VOCAB..TOTAL * VOCAB];

    // First turn warms the cache with the shared prefix only.
    let warm_dir = TempDir::new("warm");
    let mut first = session(warm_dir.path(), "tiny-weights-v1", "tok-v1", Some("alice"));
    let first_prefill = first.prefill(&model, &shared);
    assert_eq!(first_prefill.covered_len, 0);
    assert_eq!(first_prefill.prefilled_tokens, SHARED);

    // Second turn, a fresh session (a second `infer` process), same 200-token
    // prefix and 100 new tokens.
    let mut second = session(warm_dir.path(), "tiny-weights-v1", "tok-v1", Some("alice"));
    let warm = second.prefill(&model, &full);
    eprintln!(
        "warm turn: covered {} of {}, prefilled {} tokens, disk_hits {}",
        warm.covered_len,
        TOTAL,
        warm.prefilled_tokens,
        second.stats().disk_hits
    );

    assert_eq!(warm.covered_len, SHARED, "the shared prefix must be reused");
    assert_eq!(
        warm.prefilled_tokens,
        TOTAL - SHARED,
        "only the suffix may be prefilled"
    );
    assert!(
        second.stats().disk_hits >= 1,
        "the prefix must come from the persisted tier of a second process"
    );
    assert_eq!(warm.cache.seq_len(), TOTAL, "the cache must be decode-ready");

    let diff = max_abs_diff(&warm.logits, reference);
    eprintln!("warm vs cold prefill: max |dlogit| = {diff:e}");
    assert!(
        diff <= 1e-5,
        "the cached prefill changed the logits: {diff:e} > 1e-5"
    );

    // With the flag on but an empty cache, the same numbers must come out.
    let cold_dir = TempDir::new("cold");
    let mut cold_session = session(cold_dir.path(), "tiny-weights-v1", "tok-v1", Some("alice"));
    let cold = cold_session.prefill(&model, &full);
    assert_eq!(cold.covered_len, 0);
    assert_eq!(cold.prefilled_tokens, TOTAL);
    let cold_diff = max_abs_diff(&cold.logits, reference);
    eprintln!("cold (cache on, empty) vs cold prefill: max |dlogit| = {cold_diff:e}");
    assert!(
        cold_diff <= 1e-4,
        "an empty cache changed the answer: {cold_diff:e}"
    );
}

#[test]
fn warm_prefix_prefills_only_the_suffix() {
    warm_prefix_prefills_only_the_suffix_impl();
}

#[test]
fn prefix_cache_wiring_warm_prefix_prefills_only_the_suffix() {
    warm_prefix_prefills_only_the_suffix_impl();
}

fn different_principal_is_a_miss_impl() {
    let model = tiny_model();
    let (shared, full) = prompt();

    let dir = TempDir::new("scope");
    let mut alice = session(dir.path(), "tiny-weights-v1", "tok-v1", Some("alice"));
    let warmed = alice.prefill(&model, &shared);
    assert_eq!(warmed.prefilled_tokens, SHARED);

    // Same prompt prefix, different principal: nothing is shared.
    let mut bob = session(dir.path(), "tiny-weights-v1", "tok-v1", Some("bob"));
    let bob_prefill = bob.prefill(&model, &full);
    eprintln!(
        "bob: covered {}, prefilled {}, disk_hits {}",
        bob_prefill.covered_len,
        bob_prefill.prefilled_tokens,
        bob.stats().disk_hits
    );
    assert_eq!(bob_prefill.covered_len, 0, "bob must not see alice's prefix");
    assert_eq!(bob_prefill.prefilled_tokens, TOTAL);
    assert_eq!(bob.stats().disk_hits, 0, "bob must not even read alice's files");

    // A session with no principal is a separate scope too.
    let mut anonymous = session(dir.path(), "tiny-weights-v1", "tok-v1", None);
    assert_eq!(anonymous.prefill(&model, &full).covered_len, 0);

    // Alice still hits: the miss above was the scope, not a broken store.
    let mut alice_again = session(dir.path(), "tiny-weights-v1", "tok-v1", Some("alice"));
    let alice_hit = alice_again.prefill(&model, &full);
    assert_eq!(alice_hit.covered_len, SHARED);

    // A different model fingerprint is a miss for the same principal.
    let mut other_model = session(dir.path(), "tiny-weights-v2", "tok-v1", Some("alice"));
    assert_eq!(other_model.prefill(&model, &full).covered_len, 0);

    // A different tokenizer version is a miss too.
    let mut other_tokenizer = session(dir.path(), "tiny-weights-v1", "tok-v2", Some("alice"));
    assert_eq!(other_tokenizer.prefill(&model, &full).covered_len, 0);
}

#[test]
fn different_principal_is_a_miss() {
    different_principal_is_a_miss_impl();
}

#[test]
fn prefix_cache_wiring_different_principal_is_a_miss() {
    different_principal_is_a_miss_impl();
}

#[test]
fn prefix_cache_wiring_invalidation_scope_budget_and_corruption() {
    // Artefact and runtime-config identity move when an input changes.
    let dir = TempDir::new("identity");
    let weights = dir.path().join("weights.bin");
    let config = dir.path().join("config.json");
    std::fs::write(&weights, b"weights-one").unwrap();
    std::fs::write(&config, b"{\"layers\":3}").unwrap();
    let before = artifact_fingerprint(&[&weights, &config]).unwrap();
    let before_cfg = fingerprint_with_config(&[&weights, &config], "visits=1").unwrap();
    let changed_cfg = fingerprint_with_config(&[&weights, &config], "visits=2").unwrap();
    assert_ne!(before_cfg, changed_cfg, "a runtime config change must invalidate");

    // Same length, different bytes: small files are content-hashed.
    std::fs::write(&config, b"{\"layers\":4}").unwrap();
    let after = artifact_fingerprint(&[&weights, &config]).unwrap();
    assert_ne!(before, after, "a changed config file must change the fingerprint");

    // Zero budget still computes the right answer, evicts, and never hits.
    let model = tiny_model();
    let (shared, full) = prompt();
    let zero_dir = TempDir::new("budget-zero");
    let reference_all = model.forward_prefill(
        &full,
        &mut ferrisres::inference::prefix_kv_cache::empty_cache_for(&model),
    );
    let reference = &reference_all[(TOTAL - 1) * VOCAB..TOTAL * VOCAB];
    let mut zero = PrefixSession::open(zero_dir.path(), 0, "m".into(), "t".into(), Some("p".into()))
        .unwrap();
    zero.prefill(&model, &shared);
    assert_eq!(zero.stats().bytes, 0);
    assert!(zero.stats().evictions >= 1);
    // The disk tier is separate from the memory budget; remove it so this
    // probe tests the zero-budget memory path rather than a disk hit.
    for entry in std::fs::read_dir(zero_dir.path()).unwrap() {
        let path = entry.unwrap().path();
        if path.is_file() {
            std::fs::remove_file(path).unwrap();
        }
    }
    let again = zero.prefill(&model, &full);
    assert_eq!(again.covered_len, 0);
    assert_eq!(again.prefilled_tokens, TOTAL);
    let diff = max_abs_diff(&again.logits, reference);
    assert!(diff <= 1e-5, "zero-budget fallback changed logits: {diff:e}");

    // A non-zero budget keeps the LRU within its byte limit.
    let budget_dir = TempDir::new("budget");
    let short_ids = |seed: u32| -> Vec<u32> {
        (0..8)
            .map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(seed * 97)) % VOCAB as u32)
            .collect()
    };
    let mut probe = session(budget_dir.path(), "m", "t", Some("p"));
    probe.prefill(&model, &short_ids(999));
    let entry_bytes = probe.stats().bytes;
    assert!(entry_bytes > 0);
    let budget = entry_bytes * 2 + entry_bytes / 2;
    let mut lru =
        PrefixSession::open(budget_dir.path(), budget, "m".into(), "t".into(), Some("p".into()))
            .unwrap();
    for seed in 0..4u32 {
        let ids = short_ids(seed);
        lru.prefill(&model, &ids);
        assert!(
            lru.stats().bytes <= budget,
            "cache bytes {} exceeded budget {}",
            lru.stats().bytes,
            budget
        );
    }
    assert!(lru.stats().evictions >= 2, "evictions were not counted");
    assert!(lru.stats().entries <= 2);

    // Corrupt disk entry is a miss, never a wrong answer.
    let corrupt_dir = TempDir::new("corrupt");
    let mut writer = session(corrupt_dir.path(), "m", "t", Some("p"));
    writer.prefill(&model, &shared);
    let files: Vec<PathBuf> = std::fs::read_dir(corrupt_dir.path())
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("frkv"))
        .collect();
    assert_eq!(files.len(), 1, "one persisted prefix expected");
    let mut raw = std::fs::read(&files[0]).unwrap();
    let mid = raw.len() / 2;
    raw[mid] ^= 0xff;
    std::fs::write(&files[0], &raw).unwrap();

    let mut reader = session(corrupt_dir.path(), "m", "t", Some("p"));
    let result = reader.prefill(&model, &full);
    assert_eq!(result.covered_len, 0, "corrupt disk entry must be a miss");
    assert_eq!(result.prefilled_tokens, TOTAL);
    assert_eq!(reader.stats().disk_corrupt, 1);
    let diff = max_abs_diff(&result.logits, reference);
    assert!(diff <= 1e-5, "corrupt fallback changed logits: {diff:e}");
}

#[test]
fn prefix_cache_wiring_prefix_mismatch_is_a_miss_not_a_wrong_answer() {
    let model = tiny_model();
    let (shared, mut mismatched) = prompt();
    // Change one token inside the shared prefix: the two prompts no longer
    // share the 200-token prefix, and no shorter entry was stored.
    mismatched[SHARED - 1] = (mismatched[SHARED - 1] + 1) % VOCAB as u32;

    let dir = TempDir::new("mismatch");
    let mut first = session(dir.path(), "m", "t", Some("alice"));
    first.prefill(&model, &shared);

    let mut second = session(dir.path(), "m", "t", Some("alice"));
    let warm = second.prefill(&model, &mismatched);
    assert_eq!(warm.covered_len, 0, "a changed prefix token must miss");
    assert_eq!(warm.prefilled_tokens, TOTAL);

    let reference_all = model.forward_prefill(
        &mismatched,
        &mut ferrisres::inference::prefix_kv_cache::empty_cache_for(&model),
    );
    let reference = &reference_all[(TOTAL - 1) * VOCAB..TOTAL * VOCAB];
    let diff = max_abs_diff(&warm.logits, reference);
    assert!(
        diff <= 1e-5,
        "a prefix mismatch changed the logits: {diff:e}"
    );
}

fn minor_prompt(shared_chars: usize, total_chars: usize) -> (String, String) {
    let shared: String = (0..shared_chars)
        .map(|i| char::from(b'a' + (i % 26) as u8))
        .collect();
    let mut full = shared.clone();
    full.extend((0..total_chars - shared_chars).map(|i| char::from(b'A' + (i % 26) as u8)));
    (shared, full)
}

fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if chars.peek() == Some(&'[') {
                chars.next();
                for next in chars.by_ref() {
                    if next.is_ascii_alphabetic() {
                        break;
                    }
                }
                continue;
            }
        }
        out.push(c);
    }
    out
}

fn run_infer(
    model_st: &Path,
    prompt: &str,
    cache_dir: Option<&Path>,
    principal: Option<&str>,
) -> std::process::Output {
    let bin = env!("CARGO_BIN_EXE_ferrisres");
    let mut cmd = std::process::Command::new(bin);
    cmd.args(["infer", "--model-path"])
        .arg(model_st)
        .arg("--prompt")
        .arg(prompt)
        .args(["--max-tokens", "2", "--temperature", "0"]);
    if let Some(dir) = cache_dir {
        cmd.arg("--prefix-cache").arg(dir);
    }
    if let Some(principal) = principal {
        cmd.env("FERRISRES_PRINCIPAL", principal);
    } else {
        cmd.env_remove("FERRISRES_PRINCIPAL");
        cmd.env("USER", "default-user");
    }
    cmd.output().expect("run ferrisres infer")
}

#[test]
fn prefix_cache_wiring_tiny_end_to_end_infer_with_warmed_prefix() {
    use ferrisres::model::checkpoint::save_model;

    let dir = TempDir::new("e2e");
    let model = tiny_model_with_vocab(260);
    let prefix = dir.path().join("model");
    save_model(&model, &prefix.to_string_lossy()).expect("save synthetic model");
    let model_st = PathBuf::from(format!("{}.safetensors", prefix.display()));
    let config_json = PathBuf::from(format!("{}.json", prefix.display()));

    let (shared, full) = minor_prompt(SHARED, TOTAL);
    let cache_dir = dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    // Cold baseline with no flag at all.
    let reference = run_infer(&model_st, &full, None, Some("alice"));
    assert!(
        reference.status.success(),
        "cold infer failed: {}",
        String::from_utf8_lossy(&reference.stderr)
    );

    // First run warms the 200-token prefix.
    let first = run_infer(&model_st, &shared, Some(&cache_dir), Some("alice"));
    assert!(
        first.status.success(),
        "warm-up infer failed: {}",
        String::from_utf8_lossy(&first.stderr)
    );
    let first_err = strip_ansi(&String::from_utf8_lossy(&first.stderr));
    assert!(
        first_err.contains("prefix_cache") && first_err.contains("prefilled_tokens=200"),
        "warm-up log missing prefix cache event: {first_err}"
    );

    // Second run with the 300-token prompt reuses the 200-token prefix.
    let second = run_infer(&model_st, &full, Some(&cache_dir), Some("alice"));
    assert!(
        second.status.success(),
        "warmed infer failed: {}",
        String::from_utf8_lossy(&second.stderr)
    );
    let second_err = strip_ansi(&String::from_utf8_lossy(&second.stderr));
    assert!(
        second_err.contains("covered_tokens=200") && second_err.contains("prefilled_tokens=100"),
        "warmed log did not report suffix-only prefill: {second_err}"
    );
    assert_eq!(
        second.stdout, reference.stdout,
        "warmed CLI output differs from a cold infer"
    );

    // A different principal is a miss through the CLI too.
    let bob = run_infer(&model_st, &full, Some(&cache_dir), Some("bob"));
    assert!(bob.status.success());
    let bob_err = strip_ansi(&String::from_utf8_lossy(&bob.stderr));
    assert!(
        bob_err.contains("covered_tokens=0") && bob_err.contains("prefilled_tokens=300"),
        "bob must not share alice's cached prefix: {bob_err}"
    );

    // A config change invalidates the same principal's cache.
    let mut cfg = std::fs::read_to_string(&config_json).unwrap();
    let changed = cfg.replacen('\n', " ", 1);
    if changed == cfg {
        cfg.push(' ');
    } else {
        cfg = changed;
    }
    std::fs::write(&config_json, cfg).unwrap();
    let after_cfg = run_infer(&model_st, &full, Some(&cache_dir), Some("alice"));
    assert!(after_cfg.status.success());
    let cfg_err = strip_ansi(&String::from_utf8_lossy(&after_cfg.stderr));
    assert!(
        cfg_err.contains("covered_tokens=0") && cfg_err.contains("prefilled_tokens=300"),
        "a config change must invalidate the prefix cache: {cfg_err}"
    );
}
