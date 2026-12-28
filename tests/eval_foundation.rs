//! Evaluation/tokenizer foundation tests: tokenizer validation, held-out
//! scoring on a tiny synthetic native checkpoint, deterministic chunking, and
//! named refusal of mismatched configs/tokenizers/data.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ferrisres::eval::{evaluate_heldout, EvalOptions};
use ferrisres::model::checkpoint::{self, BlockMoeResConfig};
use ferrisres::model::cpu_block_attn_res::{
    BlockConfig, CpuBlockAttnResLayer, CpuBlockAttnResModel, KvSharing,
};
use ferrisres::model::cpu_linear::{CpuLinear, CpuRmsNorm};
use ferrisres::model::cpu_moe::{CpuMoELayer, TernaryExpert};
use ferrisres::tokenizer::train::{train, TrainConfig};
use ferrisres::tokenizer::validate::{
    default_sample_texts, validate_tokenizer, TokenizerValidationError,
};
use ferrisres::tokenizer::{sha256_hex, SPECIAL_TOKENS};
use ferrisres::training::dataset::DataFormat;

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "ferris_eval_foundation_{}_{}_{}",
        tag,
        std::process::id(),
        id
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn pseudo(n: usize, seed: f32, amp: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = i as f32 + seed * 13.7;
            (x * 0.71).sin() * amp + (x * 0.37).cos() * amp * 0.5
        })
        .collect()
}

fn norm_vec(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| 1.0 + (i as f32 + seed).sin() * 0.1)
        .collect()
}

fn norm(n: usize, seed: f32) -> CpuRmsNorm {
    CpuRmsNorm::from_weight(norm_vec(n, seed), 1e-6)
}

const HIDDEN: usize = 8;
const INTER: usize = 12;
const EXPERTS: usize = 2;
const TOP_K: usize = 1;
const LAYERS: usize = 2;

fn make_moe(packed: bool) -> CpuMoELayer {
    let mut moe = CpuMoELayer::new(HIDDEN, INTER, EXPERTS, TOP_K);
    moe.gate_weights = pseudo(EXPERTS * HIDDEN, 30.0, 0.5);
    let gate: Vec<Vec<f32>> = (0..EXPERTS)
        .map(|e| pseudo(INTER * HIDDEN, 1.0 + e as f32, 0.4))
        .collect();
    let up: Vec<Vec<f32>> = (0..EXPERTS)
        .map(|e| pseudo(INTER * HIDDEN, 10.0 + e as f32, 0.4))
        .collect();
    let down: Vec<Vec<f32>> = (0..EXPERTS)
        .map(|e| pseudo(HIDDEN * INTER, 20.0 + e as f32, 0.4))
        .collect();
    for e in 0..EXPERTS {
        moe.expert_gate[e] = TernaryExpert::from_fp32(&gate[e], INTER, HIDDEN);
        moe.expert_up[e] = TernaryExpert::from_fp32(&up[e], INTER, HIDDEN);
        moe.expert_down[e] = TernaryExpert::from_fp32(&down[e], HIDDEN, INTER);
    }
    if packed {
        moe.packed_experts = Some(ferrisres::model::moe_packed::PackedMoEExperts::from_fp32(
            &up,
            &down,
            HIDDEN,
            INTER,
            ferrisres::model::ternary::DEFAULT_BLOCK_SIZE,
        ));
    }
    moe
}

fn make_model(vocab: usize) -> CpuBlockAttnResModel {
    let head_dim = 4;
    let q_dim = 2 * head_dim;
    let kv_dim = head_dim;
    let layers = (0..LAYERS)
        .map(|idx| CpuBlockAttnResLayer {
            layer_number: idx,
            hidden_dim: HIDDEN,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim,
            intermediate_dim: INTER,
            attn_norm: norm(HIDDEN, idx as f32),
            q_proj: CpuLinear::from_weight(
                pseudo(q_dim * HIDDEN, 40.0 + idx as f32, 0.4),
                HIDDEN,
                q_dim,
            ),
            k_proj: CpuLinear::from_weight(
                pseudo(kv_dim * HIDDEN, 50.0 + idx as f32, 0.4),
                HIDDEN,
                kv_dim,
            ),
            v_proj: CpuLinear::from_weight(
                pseudo(kv_dim * HIDDEN, 60.0 + idx as f32, 0.4),
                HIDDEN,
                kv_dim,
            ),
            out_proj: CpuLinear::from_weight(
                pseudo(HIDDEN * q_dim, 70.0 + idx as f32, 0.4),
                q_dim,
                HIDDEN,
            ),
            q_norm: norm(head_dim, 80.0 + idx as f32),
            k_norm: norm(head_dim, 90.0 + idx as f32),
            v_norm: norm(head_dim, 100.0 + idx as f32),
            post_attn_norm: norm(HIDDEN, 110.0 + idx as f32),
            pre_ffn_norm: norm(HIDDEN, 120.0 + idx as f32),
            ffn_gate: None,
            ffn_up: None,
            ffn_down: None,
            moe: Some(make_moe(false)),
            post_ffn_norm: norm(HIDDEN, 130.0 + idx as f32),
            layer_scalar: 1.0,
            ple_input_gate: None,
            ple_projection: None,
            ple_post_norm: None,
            rope_theta: 10_000.0,
            partial_rotary_factor: 1.0,
            use_gelu: false,
            kv_shared: false,
        })
        .collect();

    CpuBlockAttnResModel {
        halting: None,
        halting_head: None,
        layers,
        embed_tokens: pseudo(vocab * HIDDEN, 140.0, 0.5),
        lm_head: pseudo(HIDDEN * vocab, 150.0, 0.5),
        final_norm: norm_vec(HIDDEN, 160.0),
        hidden_dim: HIDDEN,
        vocab_size: vocab,
        num_layers: LAYERS,
        visits: 1,
        loop_groups: Vec::new(),
        attention: ferrisres::model::linear_attention::AttentionPattern::Full,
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
            layers_per_block: LAYERS,
            boundary_layers: vec![LAYERS - 1],
            attn_res_proj: pseudo(HIDDEN * HIDDEN, 170.0, 0.2),
            attn_res_norm: norm_vec(HIDDEN, 180.0),
        },
        lora_manager: None,
        mtp: None,
    }
}

struct Fixture {
    dir: PathBuf,
    tokenizer_dir: PathBuf,
    tokenizer_json: PathBuf,
    tokenizer_sha256: String,
    vocab: usize,
    checkpoint: PathBuf,
    config_json: PathBuf,
}

fn train_tokenizer(dir: &Path, vocab: usize) -> (PathBuf, String, usize) {
    let corpus = dir.join("tok-corpus");
    std::fs::create_dir_all(corpus.join("src")).unwrap();
    let text = "fn main() {\n\tlet mut cache = Cache::new();\n\tcache.insert(\"answer\", 42);\n\tprintln!(\"{:?}\", cache.get(\"answer\"));\n}\n\
                pub struct Cache { entries: Vec<(String, i32)> }\n\
                The tokenizer preserves whitespace, indentation and case.\n\
                Die Quelle bleibt unverändert; Umlaute: ä ö ü ß.\n";
    for i in 0..3 {
        std::fs::write(
            corpus.join(format!("src/file{i}.rs")),
            format!("{text}\n// sample {i}\n{text}"),
        )
        .unwrap();
    }
    let out = dir.join("tokenizer");
    let report = train(&TrainConfig::new(&corpus, vocab, &out)).unwrap();
    let tokenizer_json = out.join("tokenizer.json");
    (tokenizer_json, report.tokenizer_sha256, report.vocab_size)
}

fn special_map() -> serde_json::Value {
    let mut map = serde_json::Map::new();
    for (i, token) in SPECIAL_TOKENS.iter().enumerate() {
        map.insert((*token).to_string(), serde_json::json!(i as u32));
    }
    serde_json::Value::Object(map)
}

fn build_fixture(tag: &str) -> Fixture {
    let dir = scratch_dir(tag);
    let (tokenizer_json, tokenizer_sha256, vocab) = train_tokenizer(&dir, 320);
    let model = make_model(vocab);
    let checkpoint = dir.join("model");
    checkpoint::save_model(&model, &checkpoint.to_string_lossy()).unwrap();
    let config_json = PathBuf::from(format!("{}.json", checkpoint.display()));
    let mut config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&config_json).unwrap()).unwrap();
    let obj = config.as_object_mut().unwrap();
    obj.insert("tokenizer".into(), serde_json::json!("frs-tokenizer-test"));
    obj.insert("tokenizer_version".into(), serde_json::json!("0.1.0"));
    obj.insert(
        "tokenizer_sha256".into(),
        serde_json::json!(tokenizer_sha256),
    );
    obj.insert("special_tokens".into(), special_map());
    std::fs::write(&config_json, serde_json::to_string_pretty(&config).unwrap()).unwrap();
    let tokenizer_dir = tokenizer_json.parent().unwrap().to_path_buf();
    Fixture {
        dir,
        tokenizer_dir,
        tokenizer_json,
        tokenizer_sha256,
        vocab,
        checkpoint,
        config_json,
    }
}

const HELDOUT_TEXT: &str = "fn main() {\n\tlet mut cache = Cache::new();\n\tcache.insert(\"answer\", 42);\n\tprintln!(\"{:?}\", cache.get(\"answer\"));\n}\n\
The tokenizer preserves whitespace, indentation and case.\n\
Die Quelle bleibt unverändert; Umlaute: ä ö ü ß.\n\
fn helper(x: i32) -> i32 { x * 2 + 1 }\n";

#[test]
fn synthetic_heldout_eval_is_deterministic_and_counts_tokens() {
    let fx = build_fixture("deterministic");
    let data = fx.dir.join("heldout.txt");
    std::fs::write(&data, HELDOUT_TEXT).unwrap();

    let tokenizer = tokenizers::Tokenizer::from_file(&fx.tokenizer_json).unwrap();
    let expected_tokens = tokenizer
        .encode(format!("{HELDOUT_TEXT}\n"), false)
        .unwrap()
        .get_ids()
        .len();

    let mut opts = EvalOptions::new(&fx.checkpoint, &fx.tokenizer_dir, &data);
    opts.seq_len = 8;
    opts.data_format = DataFormat::Text;
    let first = evaluate_heldout(&opts).unwrap();
    let second = evaluate_heldout(&opts).unwrap();

    assert_eq!(first.tokens_total, expected_tokens);
    assert_eq!(
        first.tokens_scored,
        expected_tokens - 1,
        "with stride seq_len-1 every token after position 0 is scored once"
    );
    assert_eq!(
        first.chunks,
        (expected_tokens - 1).div_ceil(first.stride),
        "chunk count matches deterministic stride"
    );
    assert_eq!(first.stride, 7);
    assert_eq!(
        first.mean_nll, second.mean_nll,
        "loss must be deterministic"
    );
    assert_eq!(first.tokens_scored, second.tokens_scored);
    assert_eq!(first.tokens_total, second.tokens_total);
    assert_eq!(first.chunks, second.chunks);
    assert!(first.mean_nll.is_finite() && first.mean_nll > 0.0);
    assert!(first.perplexity.is_finite() && first.perplexity > 1.0);
    assert!(first.tokenizer_sha256 == fx.tokenizer_sha256);
    assert_eq!(first.tokenizer_vocab_size, fx.vocab);
    assert!(first.tokenizer_sha256.len() == 64);

    // JSONL input with one text document per line gives the same token stream
    // as the same text in a .txt file (each rendered example gets `\n`).
    let jsonl = fx.dir.join("heldout.jsonl");
    let escaped = serde_json::to_string(HELDOUT_TEXT).unwrap();
    std::fs::write(&jsonl, format!("{{\"text\":{escaped}}}\n")).unwrap();
    let mut opts_jsonl = EvalOptions::new(&fx.checkpoint, &fx.tokenizer_json, &jsonl);
    opts_jsonl.seq_len = 8;
    opts_jsonl.data_format = DataFormat::Jsonl;
    let from_jsonl = evaluate_heldout(&opts_jsonl).unwrap();
    assert_eq!(from_jsonl.tokens_total, first.tokens_total);
    assert_eq!(from_jsonl.mean_nll, first.mean_nll);

    // Empty / too-short corpora fail by name.
    let empty = fx.dir.join("empty.txt");
    std::fs::write(&empty, "").unwrap();
    let mut opts_empty = EvalOptions::new(&fx.checkpoint, &fx.tokenizer_json, &empty);
    opts_empty.seq_len = 4;
    let err = evaluate_heldout(&opts_empty).unwrap_err().to_string();
    assert!(err.contains("eval_corpus_empty"), "{err}");

    let short = fx.dir.join("short.txt");
    std::fs::write(&short, "short").unwrap();
    let mut opts_short = EvalOptions::new(&fx.checkpoint, &fx.tokenizer_json, &short);
    opts_short.seq_len = 64;
    let err = evaluate_heldout(&opts_short).unwrap_err().to_string();
    assert!(err.contains("eval_corpus_too_short"), "{err}");

    let _ = std::fs::remove_dir_all(&fx.dir);
}

#[test]
fn tokenizer_validate_round_trips_and_names_mismatches() {
    let fx = build_fixture("validate");
    let report = validate_tokenizer(&fx.tokenizer_json, &fx.checkpoint, None).unwrap();
    assert_eq!(report.vocab_size, fx.vocab);
    assert_eq!(report.model_vocab_size, fx.vocab);
    assert_eq!(report.checkpoint_vocab_size, Some(fx.vocab));
    assert_eq!(report.tokenizer_sha256, fx.tokenizer_sha256);
    assert_eq!(report.roundtrip_samples, default_sample_texts().len());
    assert_eq!(report.special_tokens_checked, SPECIAL_TOKENS.len() * 2);

    // Wrong vocab in config is a named refusal.
    let wrong_vocab = fx.dir.join("wrong-vocab.json");
    let mut spec: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&fx.config_json).unwrap()).unwrap();
    spec["vocab_size"] = serde_json::json!(fx.vocab + 1);
    // No sibling safetensors at this prefix, so the config-vs-tokenizer check fires.
    std::fs::write(&wrong_vocab, serde_json::to_string_pretty(&spec).unwrap()).unwrap();
    let err = validate_tokenizer(&fx.tokenizer_json, &wrong_vocab, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("tokenizer_vocab_mismatch"), "{err}");

    // Wrong tokenizer_sha256 is a named refusal.
    let wrong_sha_config = fx.dir.join("wrong-sha");
    let prefix_json = PathBuf::from(format!("{}.json", wrong_sha_config.display()));
    spec["vocab_size"] = serde_json::json!(fx.vocab);
    spec["tokenizer_sha256"] = serde_json::json!("0".repeat(64));
    std::fs::write(&prefix_json, serde_json::to_string_pretty(&spec).unwrap()).unwrap();
    let err = validate_tokenizer(&fx.tokenizer_json, &wrong_sha_config, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("tokenizer_sha256_mismatch"), "{err}");

    // Wrong special id (config side) is a named refusal.
    let wrong_special_config = fx.dir.join("wrong-special");
    let prefix_json = PathBuf::from(format!("{}.json", wrong_special_config.display()));
    spec["tokenizer_sha256"] = serde_json::json!(fx.tokenizer_sha256);
    spec["special_tokens"]["<pad>"] = serde_json::json!(5u32);
    std::fs::write(&prefix_json, serde_json::to_string_pretty(&spec).unwrap()).unwrap();
    let err = validate_tokenizer(&fx.tokenizer_json, &wrong_special_config, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("tokenizer_special_id_mismatch"), "{err}");

    // A different tokenizer vocabulary is refused against the real checkpoint.
    let (other_tok, _, other_vocab) = train_tokenizer(&fx.dir.join("other"), 289);
    let err = validate_tokenizer(&other_tok, &fx.checkpoint, None)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("tokenizer_vocab_mismatch") || err.contains("tokenizer_special"),
        "unexpected named error: {err} (other vocab {other_vocab}, expected {})",
        fx.vocab
    );
    assert!(matches!(
        validate_tokenizer(&other_tok, &fx.checkpoint, None),
        Err(TokenizerValidationError::VocabMismatch { .. })
            | Err(TokenizerValidationError::SpecialMissing { .. })
            | Err(TokenizerValidationError::SpecialIdMismatch { .. })
    ));

    // Eval refuses a tokenizer/config mismatch by name before loading weights.
    let bad_prefix = fx.dir.join("bad-model");
    let bad_json = PathBuf::from(format!("{}.json", bad_prefix.display()));
    let mut bad: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&fx.config_json).unwrap()).unwrap();
    bad["tokenizer_sha256"] = serde_json::json!("f".repeat(64));
    std::fs::write(&bad_json, serde_json::to_string_pretty(&bad).unwrap()).unwrap();
    // Copy weights so the config's embedding check passes, then tokenizer sha mismatch fires.
    std::fs::copy(
        format!("{}.safetensors", fx.checkpoint.display()),
        format!("{}.safetensors", bad_prefix.display()),
    )
    .unwrap();
    let data = fx.dir.join("heldout.txt");
    std::fs::write(&data, HELDOUT_TEXT).unwrap();
    let mut opts = EvalOptions::new(&bad_prefix, &fx.tokenizer_json, &data);
    opts.seq_len = 8;
    let err = evaluate_heldout(&opts).unwrap_err().to_string();
    assert!(err.contains("tokenizer_sha256_mismatch"), "{err}");

    let _ = std::fs::remove_dir_all(&fx.dir);
}

#[test]
fn eval_reports_active_opt_in_moe_flags() {
    let fx = build_fixture("ablation");
    let data = fx.dir.join("heldout.txt");
    std::fs::write(&data, HELDOUT_TEXT).unwrap();

    // Baseline config has all opt-in flags off.
    let mut opts = EvalOptions::new(&fx.checkpoint, &fx.tokenizer_json, &data);
    opts.seq_len = 8;
    let base = evaluate_heldout(&opts).unwrap();
    assert!(!base.ablation_flags.use_packed_moe_experts);
    assert!(!base.ablation_flags.moe_skip_expert);
    assert!(!base.ablation_flags.use_eda_router);
    assert!(base.active_flags.is_empty());

    // Flip on packed experts, skip route and EDA router in the checkpoint config.
    let mut config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&fx.config_json).unwrap()).unwrap();
    config["use_packed_moe_experts"] = serde_json::json!(true);
    config["moe_skip_expert"] = serde_json::json!(true);
    config["moe_skip_bias"] = serde_json::json!(0.25);
    config["use_eda_router"] = serde_json::json!(true);
    config["eda_router_hidden"] = serde_json::json!(6);
    config["eda_router_state_dim"] = serde_json::json!(2);
    config["router_states_scale"] = serde_json::json!(0.5);
    std::fs::write(
        &fx.config_json,
        serde_json::to_string_pretty(&config).unwrap(),
    )
    .unwrap();

    let ablation = evaluate_heldout(&opts).unwrap();
    let flags = &ablation.ablation_flags;
    assert!(flags.use_packed_moe_experts);
    assert!(flags.moe_skip_expert);
    assert!((flags.moe_skip_bias - 0.25).abs() < 1e-6);
    assert!(flags.use_eda_router);
    assert_eq!(flags.eda_router_hidden, 6);
    assert_eq!(flags.eda_router_state_dim, 2);
    assert!(flags.effective_packed_moe_experts);
    assert!(flags.effective_moe_skip_expert);
    assert!(flags.effective_eda_router);
    for name in [
        "use_packed_moe_experts",
        "moe_skip_expert",
        "use_eda_router",
    ] {
        assert!(
            ablation.active_flags.iter().any(|f| f == name),
            "missing active flag {name}: {:?}",
            ablation.active_flags
        );
    }
    assert!(ablation.mean_nll.is_finite());
    assert_eq!(ablation.tokens_scored, base.tokens_scored);

    // The config still deserializes through the typed checkpoint config.
    let typed: BlockMoeResConfig =
        serde_json::from_str(&std::fs::read_to_string(&fx.config_json).unwrap()).unwrap();
    assert!(typed.use_packed_moe_experts && typed.moe_skip_expert && typed.use_eda_router);
    assert!(typed.tokenizer_sha256.is_some());

    let _ = std::fs::remove_dir_all(&fx.dir);
}

#[test]
fn cli_tokenizer_validate_and_eval_succeed_and_refuse_by_name() {
    use std::process::Command;

    let fx = build_fixture("cli");
    let data = fx.dir.join("heldout.txt");
    std::fs::write(&data, HELDOUT_TEXT).unwrap();
    let bin = env!("CARGO_BIN_EXE_ferrisres");

    let ok = Command::new(bin)
        .args(["tokenizer", "validate", "--tokenizer"])
        .arg(&fx.tokenizer_json)
        .arg("--checkpoint")
        .arg(&fx.checkpoint)
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "validate failed: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let stdout = String::from_utf8_lossy(&ok.stdout);
    assert!(stdout.contains("status              ok"), "{stdout}");
    assert!(stdout.contains(&fx.tokenizer_sha256), "{stdout}");

    // Mismatch via --config.
    let bad_config = fx.dir.join("cli-bad.json");
    let mut spec: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&fx.config_json).unwrap()).unwrap();
    spec["tokenizer_sha256"] = serde_json::json!("0".repeat(64));
    std::fs::write(&bad_config, serde_json::to_string_pretty(&spec).unwrap()).unwrap();
    let bad = Command::new(bin)
        .args(["tokenizer", "validate", "--tokenizer"])
        .arg(&fx.tokenizer_json)
        .arg("--config")
        .arg(&bad_config)
        .output()
        .unwrap();
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(
        stderr.contains("tokenizer_sha256_mismatch"),
        "stderr was {stderr}"
    );

    let eval = Command::new(bin)
        .args(["evaluate", "--checkpoint"])
        .arg(&fx.checkpoint)
        .arg("--tokenizer")
        .arg(&fx.tokenizer_json)
        .arg("--data")
        .arg(&data)
        .args(["--seq-len", "8", "--json"])
        .output()
        .unwrap();
    assert!(
        eval.status.success(),
        "eval failed: {}",
        String::from_utf8_lossy(&eval.stderr)
    );
    let stdout = String::from_utf8_lossy(&eval.stdout);
    let record: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert!(record["tokens_total"].as_u64().unwrap() > 8);
    assert_eq!(
        record["tokens_scored"].as_u64().unwrap(),
        record["tokens_total"].as_u64().unwrap() - 1
    );
    assert!(record["mean_nll"].as_f64().unwrap() > 0.0);
    assert_eq!(record["ablation_flags"]["use_packed_moe_experts"], false);
    assert_eq!(record["active_flags"].as_array().unwrap().len(), 0);

    // Mismatched config is refused by name through the CLI as well.
    let bad_prefix = fx.dir.join("cli-bad-model");
    std::fs::copy(
        format!("{}.safetensors", fx.checkpoint.display()),
        format!("{}.safetensors", bad_prefix.display()),
    )
    .unwrap();
    let bad_prefix_json = PathBuf::from(format!("{}.json", bad_prefix.display()));
    let mut bad_spec: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&fx.config_json).unwrap()).unwrap();
    bad_spec["vocab_size"] = serde_json::json!(fx.vocab + 1);
    std::fs::write(
        &bad_prefix_json,
        serde_json::to_string_pretty(&bad_spec).unwrap(),
    )
    .unwrap();
    let refused = Command::new(bin)
        .args(["evaluate", "--checkpoint"])
        .arg(&bad_prefix)
        .arg("--tokenizer")
        .arg(&fx.tokenizer_json)
        .arg("--data")
        .arg(&data)
        .args(["--seq-len", "8"])
        .output()
        .unwrap();
    assert!(!refused.status.success());
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(
        stderr.contains("tokenizer_checkpoint_vocab_mismatch")
            || stderr.contains("tokenizer_vocab_mismatch"),
        "stderr was {stderr}"
    );

    let _ = std::fs::remove_dir_all(&fx.dir);
}

#[test]
#[ignore = "the frozen 0.1.0 32k artefact predates the current special-token set (e.g. <plan>); regenerating it is a separate task that updates the hash contract"]
fn committed_32k_tokenizer_validates_against_32k_config() {
    let dir = scratch_dir("committed");
    let tokenizer = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("artifacts/frs-tokenizer-32k/0.1.0/tokenizer.json");
    if !tokenizer.is_file() {
        return;
    }
    let sha = sha256_hex(&std::fs::read(&tokenizer).unwrap());
    let mut special = serde_json::Map::new();
    for (i, token) in SPECIAL_TOKENS.iter().enumerate() {
        special.insert((*token).to_string(), serde_json::json!(i as u32));
    }
    let config_path = dir.join("config.json");
    let config = serde_json::json!({
        "vocab_size": 32768,
        "tokenizer": "frs-tokenizer-32k",
        "tokenizer_version": "0.1.0",
        "tokenizer_sha256": sha,
        "special_tokens": special,
    });
    std::fs::write(&config_path, serde_json::to_string_pretty(&config).unwrap()).unwrap();
    let report = validate_tokenizer(&tokenizer, &config_path, None).unwrap();
    assert_eq!(report.vocab_size, 32768);
    assert_eq!(report.tokenizer_name.as_deref(), Some("frs-tokenizer-32k"));
    assert_eq!(report.tokenizer_version.as_deref(), Some("0.1.0"));
    let _ = std::fs::remove_dir_all(&dir);
}
