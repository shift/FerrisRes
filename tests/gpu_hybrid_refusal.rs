//! The GPU trainer must refuse the hybrid pattern by name.
//!
//! `gpu_trainer` dispatches causal GQA attention on every layer. Before the
//! refusal it uploaded the hybrid gate tensors, never read them, trained full
//! attention, and wrote a v4 checkpoint labelled `Hybrid3To1`: a false
//! artefact. These tests need no GPU because the refusal happens before the
//! device is created.

use std::path::PathBuf;

use ferrisres::model::linear_attention::AttentionPattern;
use ferrisres::training::f32_trainer::F32Config;
use ferrisres::training::gpu_train_loop;
use ferrisres::training::gpu_trainer::GpuModel;
use ferrisres::training::ternary::Precision;
use ferrisres::training::train_loop::TrainOptions;

fn tiny_config(attention: AttentionPattern) -> F32Config {
    F32Config {
        hidden: 16,
        num_layers: 4,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 8,
        intermediate: 32,
        vocab: 32,
        max_seq: 16,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 1,
        experts: 1,
        tie_embeddings: false,
        attention,
    }
}

fn tokens() -> Vec<u32> {
    (0..33u32).map(|i| (i * 7 + 1) % 32).collect()
}

fn options(output: PathBuf, attention: AttentionPattern) -> TrainOptions {
    TrainOptions {
        config: tiny_config(attention),
        seq_len: 16,
        batch_size: 1,
        epochs: 1,
        tokens: None,
        val_data: None,
        val_every: 250,
        learning_rate: 1e-2,
        seed: 42,
        checkpoint_every: 0,
        output,
        resume: None,
        log_every: 0,
        precision: Precision::F32,
        ternary_group_size: 64,
        ternary_refresh_every: 10,
        ternary_quantise_device: true,
        rorope_block_size: None,
        rorope_anchor_stride: None,
        mtp_loss_weight: None,
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ferrisres-gpu-hybrid-refusal-{}-{}",
        std::process::id(),
        tag
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn gpu_training_refuses_the_hybrid_pattern_by_name() {
    let error = GpuModel::ensure_supported_attention(&tiny_config(AttentionPattern::Hybrid3To1))
        .expect_err("the GPU trainer must refuse the hybrid pattern");
    let message = error.to_string();
    assert!(
        message.contains("hybrid_3_to_1_linear_attention"),
        "refusal must name the pattern, got: {message}"
    );
    assert!(
        message.contains("does not implement"),
        "refusal must say the GPU path does not implement it, got: {message}"
    );
}

#[test]
fn gpu_training_still_accepts_full_attention() {
    GpuModel::ensure_supported_attention(&tiny_config(AttentionPattern::Full))
        .expect("full attention must remain the accepted default");
}

#[test]
fn a_refused_hybrid_gpu_run_writes_no_checkpoint() {
    let dir = temp_dir("no-checkpoint");
    let output = dir.join("hybrid.bin");
    let options = options(output.clone(), AttentionPattern::Hybrid3To1);

    let error = pollster::block_on(gpu_train_loop::run(&options, &tokens()))
        .expect_err("a hybrid GPU run must refuse before writing anything");
    assert!(
        error.to_string().contains("hybrid_3_to_1_linear_attention"),
        "the run error must name the pattern, got: {error}"
    );
    assert!(
        !output.exists(),
        "a refused hybrid run must not write a checkpoint at {}",
        output.display()
    );
    let leftovers: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert!(
        leftovers.is_empty(),
        "a refused run left files behind: {leftovers:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The GPU training path does not implement RiRoPE reindexing yet; a run
/// that asks for it must refuse by name before touching a device or writing
/// a checkpoint.
#[test]
fn gpu_training_refuses_rorope_by_name() {
    let dir = temp_dir("rorope-refusal");
    let output = dir.join("rorope.bin");
    let mut options = options(output.clone(), AttentionPattern::Full);
    options.rorope_block_size = Some(8);

    let error = pollster::block_on(gpu_train_loop::run(&options, &tokens()))
        .expect_err("a RiRoPE GPU run must refuse before doing anything");
    assert!(
        error.to_string().contains("--rorope-block-size"),
        "the run error must name the flag, got: {error}"
    );
    assert!(
        !output.exists(),
        "a refused RiRoPE run must not write a checkpoint at {}",
        output.display()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The GPU training path does not implement the MTP module yet; a run that
/// asks for it must refuse by name before touching a device or writing a
/// checkpoint.
#[test]
fn gpu_training_refuses_mtp_by_name() {
    let dir = temp_dir("mtp-refusal");
    let output = dir.join("mtp.bin");
    let mut options = options(output.clone(), AttentionPattern::Full);
    options.mtp_loss_weight = Some(0.5);

    let error = pollster::block_on(gpu_train_loop::run(&options, &tokens()))
        .expect_err("an MTP GPU run must refuse before doing anything");
    assert!(
        error.to_string().contains("--mtp-loss-weight"),
        "the run error must name the flag, got: {error}"
    );
    assert!(
        !output.exists(),
        "a refused MTP run must not write a checkpoint at {}",
        output.display()
    );
    let _ = std::fs::remove_dir_all(&dir);
}
