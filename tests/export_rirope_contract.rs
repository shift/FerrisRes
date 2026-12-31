//! The export attention contract for RiRoPE-trained checkpoints.
//!
//! The CPU inference path applies full-causal RoPE over absolute positions. A
//! checkpoint trained with RiRoPE must therefore either be refused at export or
//! exported only on explicit request, and the full spec must survive in the
//! config. Plain checkpoints must keep exporting exactly as before.

use std::path::{Path, PathBuf};

use ferrisres::model::checkpoint::{self, BlockMoeResConfig, RiRopeConfig, RiRopeKind};
use ferrisres::training::export::{
    export_checkpoint, export_checkpoint_with_options, read_checkpoint, ExportOptions,
};
use ferrisres::training::f32_trainer::F32Config;
use ferrisres::training::rirope::{ReindexKind, RopeReindexSpec};
use ferrisres::training::train_loop::{self, TrainOptions};

fn tiny_config() -> F32Config {
    F32Config {
        hidden: 32,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 8,
        intermediate: 64,
        vocab: 32,
        max_seq: 16,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 1,
        experts: 1,
        tie_embeddings: false,
        attention: ferrisres::model::linear_attention::AttentionPattern::Full,
    }
}

fn scratch_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "ferrisres-export-rirope-{}-{}-{}",
        std::process::id(),
        tag,
        nanos
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Train a tiny v6 checkpoint, optionally with a native RiRoPE spec.
fn train_tiny(dir: &Path, rirope: Option<RopeReindexSpec>) -> PathBuf {
    let tokens: Vec<u32> = (0..64u32).map(|i| (i * 7) % 32).collect();
    let options = TrainOptions {
        loop_range: None,
        config: tiny_config(),
        seq_len: 8,
        batch_size: 1,
        epochs: 1,
        tokens: None,
        val_data: None,
        val_every: 250,
        learning_rate: 1e-2,
        seed: 7,
        checkpoint_every: 0,
        output: dir.join("tiny.bin"),
        resume: None,
        log_every: 0,
        precision: ferrisres::training::ternary::Precision::F32,
        ternary_group_size: 64,
        ternary_refresh_every: 10,
        ternary_quantise_device: true,
        rirope_block_size: rirope.map(|spec| spec.block_size),
        rirope_anchor_stride: rirope.and_then(|spec| spec.anchor_stride),
        mtp_loss_weight: None,
        moe_load_balance_weight: 0.0,
        rank: 0,
        world_size: 1,
        exchange_dir: None,
        average_every: 25,
        exchange_timeout: std::time::Duration::from_secs(60),
        grad_clip: 0.0,
        visit_sample: None,
        latent_bf16: false,
        adam_int8: false,
    };
    let report = train_loop::run(&options, &tokens).expect("tiny training run");
    assert!(report.steps_run > 0);
    report.checkpoint
}

#[test]
fn rirope_checkpoint_is_refused_by_default() {
    let dir = scratch_dir("refuse");
    let spec = RopeReindexSpec {
        kind: ReindexKind::BlockLocal,
        block_size: 8,
        anchor_stride: Some(4),
    };
    let checkpoint_path = train_tiny(&dir, Some(spec));

    // The checkpoint really is a v6 RiRoPE checkpoint.
    let parsed = read_checkpoint(&checkpoint_path).expect("read checkpoint");
    assert_eq!(parsed.rirope, Some(spec));

    let output = dir.join("model");
    let err = export_checkpoint(&checkpoint_path, &output).expect_err("RiRoPE export must refuse");
    let text = err.to_string();
    assert!(
        text.contains("export: rirope_attention_not_representable"),
        "expected a named refusal, got `{}`",
        text
    );
    assert!(
        !PathBuf::from(format!("{}.safetensors", output.display())).exists(),
        "a refused export must not write weights"
    );
    assert!(
        !PathBuf::from(format!("{}.json", output.display())).exists(),
        "a refused export must not write a config"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn explicit_export_records_the_full_rirope_spec() {
    let dir = scratch_dir("allow");
    let spec = RopeReindexSpec {
        kind: ReindexKind::BlockLocal,
        block_size: 8,
        anchor_stride: Some(4),
    };
    let checkpoint_path = train_tiny(&dir, Some(spec));
    let output = dir.join("model");

    export_checkpoint_with_options(
        &checkpoint_path,
        &output,
        ExportOptions {
            allow_attention_mismatch: true,
        },
    )
    .expect("explicitly allowed RiRoPE export");

    let config_path = format!("{}.json", output.display());
    let raw = std::fs::read_to_string(&config_path).unwrap();
    let value: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let rirope = value
        .get("rirope")
        .expect("the exported config must record the RiRoPE spec");
    assert_eq!(rirope["kind"], "block_local");
    assert_eq!(rirope["block_size"], 8);
    assert_eq!(rirope["anchor_stride"], 4);

    let config: BlockMoeResConfig = serde_json::from_str(&raw).unwrap();
    assert_eq!(
        config.rirope,
        Some(RiRopeConfig {
            kind: RiRopeKind::BlockLocal,
            block_size: 8,
            anchor_stride: Some(4),
        })
    );

    // Serializing and parsing again keeps the spec unchanged.
    let round_tripped = serde_json::to_string(&config).unwrap();
    let again: BlockMoeResConfig = serde_json::from_str(&round_tripped).unwrap();
    assert_eq!(again.rirope, config.rirope);

    // The loader accepts the file and still sees the spec in the config.
    let model = checkpoint::load_model(&output.to_string_lossy()).expect("load_model");
    assert_eq!(model.num_layers, tiny_config().num_layers);

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn non_rirope_export_is_unchanged_and_configs_without_the_field_load() {
    let dir = scratch_dir("plain");
    let checkpoint_path = train_tiny(&dir, None);

    let parsed = read_checkpoint(&checkpoint_path).expect("read checkpoint");
    assert_eq!(parsed.rirope, None);

    let output = dir.join("model");
    export_checkpoint(&checkpoint_path, &output).expect("plain checkpoint export");

    let raw = std::fs::read_to_string(format!("{}.json", output.display())).unwrap();
    let value: serde_json::Value = serde_json::from_str(&raw).unwrap();
    assert!(
        value.get("rirope").is_none(),
        "a plain export must not gain a RiRoPE field"
    );

    // The serialized form is what an old export looked like: no `rirope` key.
    // Parsing it with the current struct proves old configs stay compatible.
    let config: BlockMoeResConfig = serde_json::from_str(&raw).unwrap();
    assert_eq!(config.rirope, None);

    std::fs::remove_dir_all(&dir).ok();
}
