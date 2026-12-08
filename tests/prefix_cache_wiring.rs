//! Wiring test for `infer --prefix-cache`.
//!
//! These tests drive [`PrefixSession`], the type `generate_student` uses, with a
//! tiny real `CpuBlockAttnResModel` (random ternary weights, no fixture): every
//! number below comes from a real forward pass.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ferrisres::inference::prefix_cache_wiring::{artifact_fingerprint, PrefixSession};
use ferrisres::model::cpu_block_attn_res::{
    BlockConfig, CpuBlockAttnResLayer, CpuBlockAttnResModel,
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

/// A three-layer block-attention model with ternary projections.
fn tiny_model() -> CpuBlockAttnResModel {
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
        embed_tokens: weight(VOCAB * hd, seed + 7.0, 1.0),
        lm_head: weight(hd * VOCAB, seed + 8.0, 1.0),
        final_norm: vec![1.0f32; hd],
        hidden_dim: hd,
        vocab_size: VOCAB,
        num_layers: layers,
        visits: 1,
        attention: ferrisres::model::linear_attention::AttentionPattern::Full,
        kv_sharing: ferrisres::model::cpu_block_attn_res::KvSharing::PerVisit,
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
        mtp: None,
    }
}

/// A 300-token prompt whose first 200 tokens are `shared`.
fn prompt() -> (Vec<u32>, Vec<u32>) {
    let shared: Vec<u32> = (0..SHARED)
        .map(|i| ((i as u32).wrapping_mul(2654435761) + 11) % VOCAB as u32)
        .collect();
    let mut full = shared.clone();
    full.extend((0..TOTAL - SHARED).map(|i| ((i as u32).wrapping_mul(40503) + 7) % VOCAB as u32));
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

#[test]
fn prefix_cache_wiring_warm_prefix_prefills_only_the_suffix() {
    let model = tiny_model();
    let (shared, full) = prompt();
    assert_eq!(shared.len(), SHARED);
    assert_eq!(full.len(), TOTAL);

    // The cold call: what `infer` does today, one full prefill, no cache.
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
    assert_eq!(
        warm.cache.seq_len(),
        TOTAL,
        "the cache must be decode-ready"
    );

    let diff = max_abs_diff(&warm.logits, reference);
    eprintln!("warm vs cold prefill: max |dlogit| = {diff:e}");
    assert!(
        diff <= 1e-5,
        "the cached prefill changed the logits: {diff:e} > 1e-5"
    );

    // With the flag on but an empty cache, the same numbers must come out of
    // the uncached code path (which prefill_with_prefix runs as a decode chain).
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
fn prefix_cache_wiring_different_principal_is_a_miss() {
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
    assert_eq!(
        bob_prefill.covered_len, 0,
        "bob must not see alice's prefix"
    );
    assert_eq!(bob_prefill.prefilled_tokens, TOTAL);
    assert_eq!(
        bob.stats().disk_hits,
        0,
        "bob must not even read alice's files"
    );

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

    // The fingerprint `infer` derives moves when an artefact changes.
    let weights = dir.path().join("weights.bin");
    let config = dir.path().join("config.json");
    std::fs::write(&weights, b"weights-one").unwrap();
    std::fs::write(&config, b"{\"layers\":3}").unwrap();
    let before = artifact_fingerprint(&[&weights, &config]).unwrap();
    std::fs::write(&weights, b"weights-two-different").unwrap();
    let after = artifact_fingerprint(&[&weights, &config]).unwrap();
    assert_ne!(
        before, after,
        "a changed weights file must change the fingerprint"
    );
}
