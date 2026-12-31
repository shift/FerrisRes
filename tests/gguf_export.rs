//! GGUF export round-trip tests for `FRTRAIN1` training checkpoints.
//!
//! Everything is tiny, synthetic, CPU-only and offline. The tests assert the
//! written tensor names/shapes, metadata config fields, real quantised
//! tolerance for `q8_0`/`f16`, exact `f32`, tied-head handling, named refusals
//! for unimplemented shapes/quantisations, and that an old version-2
//! `FRTRAIN1` checkpoint still exports.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ferrisres::model::checkpoint::{self, BlockMoeResConfig};
use ferrisres::model::cpu_block_attn_res::CpuBlockAttnResModel;
use ferrisres::model::gguf::{load_gguf, GgmlType, GgufValue};
use ferrisres::model::safetensors::MmapedSafetensors;
use ferrisres::model::ternary::ABSMEAN_NORM;
use ferrisres::training::export::{export_checkpoint, read_checkpoint};
use ferrisres::training::export_gguf::{
    export_checkpoint_gguf, export_checkpoint_ternary, gguf_config_from_metadata, load_gguf_model,
    read_tokenizer_metadata, GgufQuant, F16_TOLERANCE_FACTOR, Q8_0_TOLERANCE_FACTOR,
};
use ferrisres::training::f32_trainer::F32Config;
use ferrisres::training::train_loop::{self, TrainOptions};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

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
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "ferrisres-gguf-export-{}-{}-{}",
        std::process::id(),
        tag,
        id
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn train_with(
    dir: &Path,
    name: &str,
    cfg: F32Config,
    precision: ferrisres::training::ternary::Precision,
) -> PathBuf {
    train_with_mtp(dir, name, cfg, precision, None)
}

fn train_with_mtp(
    dir: &Path,
    name: &str,
    cfg: F32Config,
    precision: ferrisres::training::ternary::Precision,
    mtp_loss_weight: Option<f32>,
) -> PathBuf {
    let tokens: Vec<u32> = (0..64u32).map(|i| (i * 7) % cfg.vocab as u32).collect();
    let options = TrainOptions {
        loop_range: None,
        loop_schedule: None,
        config: cfg,
        seq_len: 8,
        batch_size: 1,
        epochs: 1,
        tokens: None,
        learning_rate: 1e-2,
        seed: 7,
        checkpoint_every: 0,
        output: dir.join(name),
        resume: None,
        log_every: 0,
        precision,
        ternary_group_size: 64,
        ternary_refresh_every: 10,
        ternary_quantise_device: true,
        val_data: None,
        val_every: 0,
        rirope_block_size: None,
        rirope_anchor_stride: None,
        mtp_loss_weight,
        moe_load_balance_weight: 0.0,
        rank: 0,
        world_size: 1,
        exchange_dir: None,
        average_every: 100,
        exchange_timeout: std::time::Duration::from_secs(300),
        grad_clip: 0.0,
        visit_sample: None,
        latent_bf16: false,
        adam_int8: false,
    };
    let report = train_loop::run(&options, &tokens).expect("tiny training run");
    assert!(report.steps_run > 0);
    report.checkpoint
}

fn train_tiny(dir: &Path) -> PathBuf {
    train_with(
        dir,
        "tiny.bin",
        tiny_config(),
        ferrisres::training::ternary::Precision::F32,
    )
}

fn meta_u64(meta: &HashMap<String, GgufValue>, key: &str) -> u64 {
    match meta.get(key) {
        Some(GgufValue::UInt64(v)) => *v,
        Some(GgufValue::UInt32(v)) => *v as u64,
        other => panic!("metadata `{key}` expected unsigned integer, got {other:?}"),
    }
}

fn meta_f32(meta: &HashMap<String, GgufValue>, key: &str) -> f32 {
    match meta.get(key) {
        Some(GgufValue::Float32(v)) => *v,
        other => panic!("metadata `{key}` expected float32, got {other:?}"),
    }
}

fn meta_bool(meta: &HashMap<String, GgufValue>, key: &str) -> bool {
    match meta.get(key) {
        Some(GgufValue::Bool(v)) => *v,
        other => panic!("metadata `{key}` expected bool, got {other:?}"),
    }
}

fn meta_arr_f32(meta: &HashMap<String, GgufValue>, key: &str) -> Vec<f32> {
    match meta.get(key) {
        Some(GgufValue::Array(items)) => items
            .iter()
            .map(|v| match v {
                GgufValue::Float32(x) => *x,
                other => panic!("array `{key}` expected float32, got {other:?}"),
            })
            .collect(),
        other => panic!("metadata `{key}` expected float32 array, got {other:?}"),
    }
}

fn transpose(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

/// Expected GGUF tensor name and `safetensors` source for every exported
/// dense tensor. `Some(true)` means the GGUF tensor is the transpose of the
/// safetensors tensor (`output.weight` is stored `[vocab, hidden]`).
fn gguf_to_safetensors(name: &str) -> Option<(String, bool)> {
    let pair = |st: &str| Some((st.to_string(), false));
    match name {
        "token_embd.weight" => pair("embed_tokens"),
        "output.weight" => Some(("lm_head".to_string(), true)),
        "output_norm.weight" => pair("final_norm"),
        "ferrisres.attn_res_norm" => pair("block_config.attn_res_norm"),
        "ferrisres.attn_res_proj" => pair("block_config.attn_res_proj"),
        other => {
            let rest = other.strip_prefix("blk.")?;
            let (idx, suffix) = rest.split_once('.')?;
            let mapped = match suffix {
                "attn_norm.weight" => "attn_norm",
                "attn_q.weight" => "q_proj",
                "attn_k.weight" => "k_proj",
                "attn_v.weight" => "v_proj",
                "attn_output.weight" => "out_proj",
                "attn_q_norm.weight" => "q_norm",
                "attn_k_norm.weight" => "k_norm",
                "post_attention_norm.weight" => "post_attn_norm",
                "pre_ffw_norm.weight" => "pre_ffn_norm",
                "post_ffw_norm.weight" => "post_ffn_norm",
                "ffn_gate.weight" => "ffn_gate",
                "ffn_up.weight" => "ffn_up",
                "ffn_down.weight" => "ffn_down",
                _ => return None,
            };
            Some((format!("layers.{}.{}", idx, mapped), false))
        }
    }
}

fn compare_gguf_against_safetensors(
    gguf_path: &Path,
    st_prefix: &Path,
    expected_quant: GgufQuant,
) -> (usize, f32) {
    let gguf = load_gguf(gguf_path).expect("load exported GGUF");
    let mmap = MmapedSafetensors::open(&PathBuf::from(format!(
        "{}.safetensors",
        st_prefix.display()
    )))
    .expect("open exported safetensors");

    let mut compared = 0usize;
    let mut max_abs_error = 0.0f32;
    for (name, info) in &gguf.tensor_infos {
        let (st_name, transpose_head) =
            gguf_to_safetensors(name).unwrap_or_else(|| panic!("unexpected GGUF tensor `{name}`"));
        let st = mmap
            .get_tensor_f32(&st_name)
            .unwrap_or_else(|e| panic!("missing safetensors `{st_name}` for `{name}`: {e:?}"));
        let st_shape = mmap
            .get_shape(&st_name)
            .unwrap_or_else(|| panic!("missing shape for `{st_name}`"));

        // Expected GGUF row-major shape and data.
        let (expected_shape, expected): (Vec<usize>, Vec<f32>) = if transpose_head {
            let hidden = st_shape[0];
            let vocab = st_shape[1];
            (vec![vocab, hidden], transpose(&st, hidden, vocab))
        } else {
            (st_shape, st)
        };
        let expected_dims: Vec<u64> = expected_shape.iter().rev().map(|&d| d as u64).collect();
        assert_eq!(
            info.dimensions, expected_dims,
            "GGUF dimensions for `{name}` (row-major shape {expected_shape:?})"
        );
        assert_eq!(
            info.n_dimensions as usize,
            expected_shape.len(),
            "n_dimensions for `{name}`"
        );

        let loaded = gguf.load_tensor(name).expect("load GGUF tensor");
        assert_eq!(
            loaded.shape,
            expected_dims
                .iter()
                .map(|&d| d as usize)
                .collect::<Vec<_>>()
        );
        assert_eq!(loaded.data.len(), expected.len(), "length for `{name}`");

        let want_kind = match expected_quant {
            GgufQuant::F32 => GgmlType::F32,
            GgufQuant::F16 if expected_shape.len() >= 2 => GgmlType::F16,
            GgufQuant::Q8_0 if expected_shape.len() >= 2 => GgmlType::Q8_0,
            GgufQuant::Ternary if expected_shape.len() >= 2 => GgmlType::Ternary,
            _ => GgmlType::F32, // 1D norms stay F32
        };
        assert_eq!(info.ggml_type, want_kind, "storage type for `{name}`");

        match info.ggml_type {
            GgmlType::F32 => {
                assert_eq!(
                    loaded.data.as_slice(),
                    expected.as_slice(),
                    "f32 tensor `{name}` must be exact"
                );
            }
            GgmlType::F16 => {
                for (i, (&got, &orig)) in loaded.data.iter().zip(&expected).enumerate() {
                    let tol = F16_TOLERANCE_FACTOR * orig.abs().max(1.0);
                    let err = (got - orig).abs();
                    max_abs_error = max_abs_error.max(err);
                    assert!(
                        err <= tol,
                        "f16 `{name}[{i}]`: got {got}, orig {orig}, err {err} > tol {tol}"
                    );
                }
            }
            GgmlType::Q8_0 => {
                for (block_idx, orig_block) in expected.chunks(32).enumerate() {
                    let block_max = orig_block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let tol = Q8_0_TOLERANCE_FACTOR * block_max.max(1.0);
                    let start = block_idx * 32;
                    for (j, &orig) in orig_block.iter().enumerate() {
                        let got = loaded.data[start + j];
                        let err = (got - orig).abs();
                        max_abs_error = max_abs_error.max(err);
                        assert!(
                            err <= tol,
                            "q8_0 `{name}[{start}+{j}]`: got {got}, orig {orig}, err {err} > tol {tol}"
                        );
                    }
                }
            }
            GgmlType::Ternary => {
                // Every dequantised value must be one of {-scale, 0, +scale}
                // for its 128-element group's AbsMean scale, and must equal
                // `clamp(round(w / scale), -1, 1) * scale`. The scale rule
                // matches `CpuLinear::from_weight` (α = mean(|W|)/sqrt(2/π)).
                for (block_idx, orig_block) in expected.chunks(128).enumerate() {
                    let sum_abs: f32 = orig_block.iter().map(|v| v.abs()).sum();
                    let scale = if sum_abs > 0.0 {
                        (sum_abs / orig_block.len() as f32) / ABSMEAN_NORM
                    } else {
                        1.0
                    };
                    let start = block_idx * 128;
                    for (j, &orig) in orig_block.iter().enumerate() {
                        let got = loaded.data[start + j];
                        let expected_q = (orig / scale).round().clamp(-1.0, 1.0) * scale;
                        let err = (got - expected_q).abs();
                        max_abs_error = max_abs_error.max(err);
                        assert!(
                            err <= 1e-6,
                            "ternary `{name}[{start}+{j}]`: got {got}, expected {expected_q} (scale {scale})"
                        );
                    }
                }
            }
            other => panic!("unexpected GGML type {:?} for `{name}`", other),
        }
        compared += 1;
    }
    let expected_count = gguf.tensor_infos.len();
    assert_eq!(compared, expected_count);
    // Every safetensors tensor must have been reached.
    for st_name in mmap.tensor_names() {
        let reached = gguf
            .tensor_infos
            .keys()
            .any(|g| gguf_to_safetensors(g).is_some_and(|(s, _)| s == st_name));
        assert!(reached, "safetensors tensor `{st_name}` was not exported");
    }
    (compared, max_abs_error)
}

fn logits_for(model: &CpuBlockAttnResModel) -> Vec<f32> {
    model.forward(&[1, 2, 3, 4])
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn gguf_export_round_trips() {
    let dir = scratch_dir("roundtrip");
    let checkpoint_path = train_tiny(&dir);
    let checkpoint = read_checkpoint(&checkpoint_path).expect("read checkpoint");

    // Reference safetensors export gives us the exact mapped f32 tensors and
    // config; it is also what infer --model-format safetensors loads.
    let st_prefix = dir.join("st");
    let st_report = export_checkpoint(&checkpoint_path, &st_prefix).expect("safetensors export");
    let st_config: BlockMoeResConfig =
        serde_json::from_str(&std::fs::read_to_string(&st_report.config_path).unwrap()).unwrap();

    let gguf_prefix = dir.join("model");
    let report = export_checkpoint_gguf(&checkpoint_path, &gguf_prefix, GgufQuant::Q8_0, None)
        .expect("GGUF q8_0 export");

    assert_eq!(report.quant, "q8_0");
    assert_eq!(report.architecture, "ferrisres");
    assert_eq!(report.tolerance, Q8_0_TOLERANCE_FACTOR);
    assert_eq!(report.tensor_count, st_report.tensor_count);
    assert_eq!(report.parameter_count, st_report.parameter_count);
    assert_eq!(report.checkpoint_tensor_count, checkpoint.tensors.len());
    assert!(report.q8_0_tensors > 0, "q8_0 must quantise matrices");
    assert!(report.f32_tensors > 0, "1D norms stay f32");
    assert_eq!(report.f16_tensors, 0);
    assert_eq!(
        report.q8_0_tensors + report.f32_tensors,
        report.tensor_count
    );
    assert_eq!(
        report.gguf_path,
        PathBuf::from(format!("{}.gguf", gguf_prefix.display()))
    );
    assert!(report.gguf_path.exists());
    assert_eq!(
        report.bytes_written,
        std::fs::metadata(&report.gguf_path).unwrap().len()
    );
    assert!(report.bytes_written > 0);
    println!(
        "gguf_export_round_trips: {} tensors ({} q8_0 + {} f32), {} bytes, tolerance {}",
        report.tensor_count,
        report.q8_0_tensors,
        report.f32_tensors,
        report.bytes_written,
        report.tolerance
    );

    let gguf = load_gguf(&report.gguf_path).expect("load GGUF header");
    assert_eq!(gguf.version, 3);
    assert_eq!(gguf.architecture(), "ferrisres");
    assert_eq!(gguf.alignment, 32);
    assert_eq!(gguf.tensor_count as usize, report.tensor_count);
    assert_eq!(gguf.infer_num_layers(), checkpoint.config.num_layers);
    assert_eq!(gguf.infer_hidden_dim(), Some(checkpoint.config.hidden));
    assert_eq!(gguf.infer_vocab_size(), Some(checkpoint.config.vocab));

    // Metadata config fields match the checkpoint/config.
    let cfg = &checkpoint.config;
    assert_eq!(
        meta_u64(&gguf.metadata, "ferrisres.embedding_length"),
        cfg.hidden as u64
    );
    assert_eq!(
        meta_u64(&gguf.metadata, "ferrisres.block_count"),
        cfg.num_layers as u64
    );
    assert_eq!(
        meta_u64(&gguf.metadata, "ferrisres.vocab_size"),
        cfg.vocab as u64
    );
    assert_eq!(
        meta_u64(&gguf.metadata, "ferrisres.feed_forward_length"),
        cfg.intermediate as u64
    );
    assert_eq!(
        meta_u64(&gguf.metadata, "ferrisres.context_length"),
        cfg.max_seq as u64
    );
    assert_eq!(
        meta_u64(&gguf.metadata, "ferrisres.attention.head_count"),
        cfg.num_heads as u64
    );
    assert_eq!(
        meta_u64(&gguf.metadata, "ferrisres.attention.head_count_kv"),
        cfg.num_kv_heads as u64
    );
    assert_eq!(
        meta_u64(&gguf.metadata, "ferrisres.attention.key_length"),
        cfg.head_dim as u64
    );
    assert_eq!(
        meta_u64(&gguf.metadata, "ferrisres.rope.dimension_count"),
        cfg.head_dim as u64
    );
    assert_eq!(
        meta_f32(&gguf.metadata, "ferrisres.rope.freq_base"),
        cfg.rope_theta
    );
    assert_eq!(
        meta_f32(&gguf.metadata, "ferrisres.attention.layer_norm_rms_epsilon"),
        cfg.eps
    );
    assert_eq!(meta_u64(&gguf.metadata, "ferrisres.visits"), 1);
    assert_eq!(meta_u64(&gguf.metadata, "ferrisres.experts"), 1);
    assert!(!meta_bool(&gguf.metadata, "ferrisres.tie_embeddings"));
    assert_eq!(meta_u64(&gguf.metadata, "general.file_type"), 7);
    assert_eq!(meta_u64(&gguf.metadata, "general.quantization_version"), 2);
    assert_eq!(
        meta_u64(&gguf.metadata, "ferrisres.checkpoint_step"),
        checkpoint.step
    );

    let scalars = meta_arr_f32(&gguf.metadata, "ferrisres.layer_scalars");
    assert_eq!(scalars.len(), cfg.num_layers);
    for (layer, scalar) in st_config.layer_configs.iter().zip(&scalars) {
        assert_eq!(layer.layer_scalar, *scalar);
    }

    let from_meta = gguf_config_from_metadata(&gguf).expect("config from GGUF metadata");
    assert_eq!(from_meta.hidden_dim, st_config.hidden_dim);
    assert_eq!(from_meta.vocab_size, st_config.vocab_size);
    assert_eq!(from_meta.num_layers, st_config.num_layers);
    assert_eq!(from_meta.num_heads, st_config.num_heads);
    assert_eq!(from_meta.num_kv_heads, st_config.num_kv_heads);
    assert_eq!(from_meta.head_dim, st_config.head_dim);
    assert_eq!(from_meta.tie_embeddings, st_config.tie_embeddings);
    assert_eq!(from_meta.visits, st_config.visits);
    assert_eq!(from_meta.layer_configs.len(), st_config.layer_configs.len());
    for (a, b) in from_meta.layer_configs.iter().zip(&st_config.layer_configs) {
        assert_eq!(a.use_gelu, b.use_gelu);
        assert_eq!(a.rope_theta, b.rope_theta);
        assert_eq!(a.partial_rotary_factor, b.partial_rotary_factor);
        assert_eq!(a.layer_scalar, b.layer_scalar);
        assert_eq!(a.inter_dim, b.inter_dim);
    }

    // Tensor names/shapes/f32 equality for q8_0 within documented tolerance.
    let (compared, max_err) =
        compare_gguf_against_safetensors(&report.gguf_path, &st_prefix, GgufQuant::Q8_0);
    assert_eq!(compared, report.tensor_count);
    assert!(max_err.is_finite());
    // Names are the standard GGUF names the loader knows.
    for expected in [
        "token_embd.weight",
        "output.weight",
        "output_norm.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.attn_norm.weight",
        "blk.0.attn_q_norm.weight",
        "blk.0.attn_k_norm.weight",
        "blk.0.post_attention_norm.weight",
        "blk.0.pre_ffw_norm.weight",
        "blk.0.post_ffw_norm.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
        "blk.1.ffn_down.weight",
        "ferrisres.attn_res_norm",
        "ferrisres.attn_res_proj",
    ] {
        assert!(
            gguf.tensor_infos.contains_key(expected),
            "missing `{expected}`"
        );
    }

    // Load it back with the GGUF loader and compare logits with the native
    // safetensors-loaded model. Both go through the CPU ternary-quantised
    // linear layers, so q8_0 storage perturbation is the only difference.
    let gguf_model = load_gguf_model(&report.gguf_path).expect("load native GGUF model");
    let st_model = checkpoint::load_model(&st_prefix.to_string_lossy()).expect("load safetensors");
    assert_eq!(gguf_model.hidden_dim, st_model.hidden_dim);
    assert_eq!(gguf_model.vocab_size, st_model.vocab_size);
    assert_eq!(gguf_model.layers.len(), st_model.layers.len());
    let gguf_logits = logits_for(&gguf_model);
    let st_logits = logits_for(&st_model);
    assert_eq!(gguf_logits.len(), st_logits.len());
    assert!(gguf_logits.iter().all(|v| v.is_finite()));
    let diff = max_abs_diff(&gguf_logits, &st_logits);
    let scale = st_logits.iter().fold(1.0f32, |m, &v| m.max(v.abs()));
    // The CPU loader reports `CpuLinear::from_weight` by ternary-quantising
    // the stored weights, so a small q8_0 storage error can flip a weight
    // across a ternary threshold. Logits therefore tolerate 0.5 * max(1, scale);
    // the tensor-by-tensor q8_0 check above is the tight, documented bound.
    assert!(
        diff <= 0.5 * scale.max(1.0),
        "q8_0 logits differ by {diff}, scale {scale}"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn gguf_f32_is_lossless_and_f16_round_trips_within_tolerance() {
    let dir = scratch_dir("f32-f16");
    let checkpoint_path = train_tiny(&dir);
    let st_prefix = dir.join("st");
    export_checkpoint(&checkpoint_path, &st_prefix).expect("safetensors export");

    let f32_prefix = dir.join("f32");
    let f32_report = export_checkpoint_gguf(&checkpoint_path, &f32_prefix, GgufQuant::F32, None)
        .expect("GGUF f32 export");
    assert_eq!(f32_report.f32_tensors, f32_report.tensor_count);
    assert_eq!(f32_report.q8_0_tensors, 0);
    let (_, max_err) =
        compare_gguf_against_safetensors(&f32_report.gguf_path, &st_prefix, GgufQuant::F32);
    assert_eq!(max_err, 0.0, "f32 export must be exact");
    let gguf = load_gguf(&f32_report.gguf_path).unwrap();
    assert_eq!(meta_u64(&gguf.metadata, "general.file_type"), 0);
    assert!(!gguf.metadata.contains_key("general.quantization_version"));

    let gguf_model = load_gguf_model(&f32_report.gguf_path).expect("load f32 GGUF model");
    let st_model = checkpoint::load_model(&st_prefix.to_string_lossy()).expect("load safetensors");
    let diff = max_abs_diff(&logits_for(&gguf_model), &logits_for(&st_model));
    assert!(
        diff <= 1e-5,
        "f32 GGUF logits should match safetensors-loaded logits, diff {diff}"
    );

    let f16_prefix = dir.join("f16");
    let f16_report = export_checkpoint_gguf(&checkpoint_path, &f16_prefix, GgufQuant::F16, None)
        .expect("GGUF f16 export");
    assert!(f16_report.f16_tensors > 0);
    assert!(f16_report.f32_tensors > 0);
    assert_eq!(f16_report.tolerance, F16_TOLERANCE_FACTOR);
    compare_gguf_against_safetensors(&f16_report.gguf_path, &st_prefix, GgufQuant::F16);
    let gguf = load_gguf(&f16_report.gguf_path).unwrap();
    assert_eq!(meta_u64(&gguf.metadata, "general.file_type"), 1);
    let model = load_gguf_model(&f16_report.gguf_path).expect("load f16 GGUF model");
    assert!(logits_for(&model).iter().all(|v| v.is_finite()));

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn gguf_tied_head_omits_output_and_loads() {
    let dir = scratch_dir("tied");
    let mut cfg = tiny_config();
    cfg.tie_embeddings = true;
    let checkpoint_path = train_with(
        &dir,
        "tied.bin",
        cfg,
        ferrisres::training::ternary::Precision::F32,
    );
    let st_prefix = dir.join("st");
    export_checkpoint(&checkpoint_path, &st_prefix).expect("safetensors export");

    let gguf_prefix = dir.join("tied");
    let report = export_checkpoint_gguf(&checkpoint_path, &gguf_prefix, GgufQuant::Q8_0, None)
        .expect("tied GGUF export");
    let gguf = load_gguf(&report.gguf_path).unwrap();
    assert!(meta_bool(&gguf.metadata, "ferrisres.tie_embeddings"));
    assert!(
        !gguf.tensor_infos.contains_key("output.weight"),
        "tied export must not duplicate the head"
    );
    compare_gguf_against_safetensors(&report.gguf_path, &st_prefix, GgufQuant::Q8_0);

    let model = load_gguf_model(&report.gguf_path).expect("load tied GGUF");
    assert!(
        model.lm_head.is_empty(),
        "tied model derives head from embeddings"
    );
    let logits = logits_for(&model);
    assert_eq!(logits.len(), 4 * cfg.vocab);
    assert!(logits.iter().all(|v| v.is_finite()));

    let st_model = checkpoint::load_model(&st_prefix.to_string_lossy()).expect("load safetensors");
    assert!(st_model.lm_head.is_empty());
    let diff = max_abs_diff(&logits, &logits_for(&st_model));
    let scale = logits.iter().fold(1.0f32, |m, &v| m.max(v.abs()));
    assert!(
        diff <= 0.5 * scale.max(1.0),
        "tied q8_0 logits differ by {diff}, scale {scale}"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// M1.1 gate: a `--quant ternary` GGUF artefact must be loadable by the
/// inference path and produce logits close to the safetensors reference.
///
/// Both models go through `CpuLinear::from_weight` (ternary), so the only
/// extra loss in the GGUF path is the 2-bit storage step plus the per-group ->
/// per-tensor scale collapse at load time. The fidelity check is therefore a
/// scale-invariant cosine similarity, not an absolute-distance bound.
#[test]
fn ternary_export_round_trips_and_loads() {
    let dir = scratch_dir("ternary_e2e");
    let checkpoint_path = train_tiny(&dir);

    // Reference: safetensors round-trip.
    let st_prefix = dir.join("st");
    export_checkpoint(&checkpoint_path, &st_prefix).expect("safetensors export");
    let f32_model =
        checkpoint::load_model(&st_prefix.to_string_lossy()).expect("load safetensors model");

    // The artefact under test.
    let gguf_prefix = dir.join("ternary");
    let report = export_checkpoint_ternary(&checkpoint_path, &gguf_prefix, None)
        .expect("ternary GGUF export");

    // Report shape: 2-D tensors are ternary, 1-D norms stay f32.
    assert_eq!(report.quant, "ternary");
    assert!(report.ternary_tensors > 0, "expected ternary tensors");
    assert!(report.f32_tensors > 0, "expected f32 tensors for norms");
    assert_eq!(report.tolerance, 0.0);

    // Per-tensor: every value must be exactly {-scale, 0, +scale}.
    compare_gguf_against_safetensors(&report.gguf_path, &st_prefix, GgufQuant::Ternary);

    // Metadata marks the file as ternary.
    let gguf = load_gguf(&report.gguf_path).unwrap();
    assert_eq!(meta_u64(&gguf.metadata, "general.file_type"), 31);
    assert!(meta_bool(&gguf.metadata, "ferrisres.ternary"));
    assert_eq!(
        meta_u64(&gguf.metadata, "ferrisres.ternary_group_size"),
        128
    );

    // THE GATE: the inference path loads the artefact and emits finite logits.
    let model = load_gguf_model(&report.gguf_path).expect("load ternary GGUF model");
    let logits = logits_for(&model);
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "ternary GGUF logits must be finite, got {logits:?}"
    );

    // Fidelity signal: the loaded model's logits must be *correlated* with the
    // safetensors reference. We use cosine similarity rather than absolute
    // distance because `CpuLinear` stores a single per-tensor scale, while the
    // GGUF format stores one scale per 128-element group. At load time the
    // per-group scales are dequantised to f32 and re-quantised into that single
    // per-tensor scale, so each tensor's weights are rescaled by its own
    // non-zero-code fraction (`p / sqrt(2/π)`). That rescale is near-uniform
    // within a tensor but varies across tensors, so it is *not* a single global
    // factor and cosine similarity does not fully cancel it. The measured
    // cosine on this 3-step tiny model is ~0.77; the threshold below is a
    // regression guard, not a fidelity target. Closing the remaining gap
    // requires the loader to consume the ternary codes/scales directly
    // (`CpuLinear::from_ternary`) instead of round-tripping through f32, which
    // is tracked separately. Exact logit parity is an M1.4 (trained-model)
    // concern, not a loadability-gate concern.
    let reference = logits_for(&f32_model);
    let dot: f64 = logits
        .iter()
        .zip(&reference)
        .map(|(a, b)| (*a as f64) * (*b as f64))
        .sum();
    let norm_a: f64 = logits
        .iter()
        .map(|v| (*v as f64) * (*v as f64))
        .sum::<f64>()
        .sqrt();
    let norm_b: f64 = reference
        .iter()
        .map(|v| (*v as f64) * (*v as f64))
        .sum::<f64>()
        .sqrt();
    let cosine = dot / (norm_a * norm_b).max(1e-12);
    let diff = max_abs_diff(&logits, &reference);
    eprintln!("ternary GGUF logits: cosine={cosine:.6} max_abs_diff={diff:.6}");
    assert!(
        cosine >= 0.7,
        "ternary GGUF logits are not correlated with safetensors: cosine {cosine} < 0.7"
    );

    // Ternary must actually be smaller than the f32 artefact.
    let f32_prefix = dir.join("f32");
    let f32_report = export_checkpoint_gguf(&checkpoint_path, &f32_prefix, GgufQuant::F32, None)
        .expect("f32 GGUF export");
    assert!(
        report.bytes_written < f32_report.bytes_written,
        "ternary ({} bytes) should be smaller than f32 ({} bytes)",
        report.bytes_written,
        f32_report.bytes_written
    );
    eprintln!(
        "ternary GGUF size: {} bytes vs f32 {} bytes ({:.1}x smaller)",
        report.bytes_written,
        f32_report.bytes_written,
        f32_report.bytes_written as f64 / report.bytes_written as f64
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn gguf_export_preserves_and_loads_mtp_head() {
    let dir = scratch_dir("mtp");
    let cfg = tiny_config();
    let checkpoint_path = train_with_mtp(
        &dir,
        "mtp.bin",
        cfg.clone(),
        ferrisres::training::ternary::Precision::F32,
        Some(0.5),
    );
    let checkpoint = read_checkpoint(&checkpoint_path).expect("read checkpoint");
    let expected_norm = checkpoint
        .tensors
        .iter()
        .find(|(name, _)| name == "mtp.norm")
        .map(|(_, values)| values.clone())
        .expect("checkpoint has mtp.norm");
    let expected_proj = checkpoint
        .tensors
        .iter()
        .find(|(name, _)| name == "mtp.proj")
        .map(|(_, values)| values.clone())
        .expect("checkpoint has mtp.proj");

    let f32_prefix = dir.join("mtp-f32");
    let report = export_checkpoint_gguf(&checkpoint_path, &f32_prefix, GgufQuant::F32, None)
        .expect("f32 GGUF export with MTP");
    let gguf = load_gguf(&report.gguf_path).unwrap();
    assert!(meta_bool(&gguf.metadata, "ferrisres.mtp_present"));
    assert_eq!(meta_f32(&gguf.metadata, "ferrisres.mtp_loss_weight"), 0.5);
    assert!(gguf.tensor_infos.contains_key("ferrisres.mtp.norm"));
    assert!(gguf.tensor_infos.contains_key("ferrisres.mtp.proj"));
    assert_eq!(
        report.tensor_count,
        gguf.tensor_infos.len(),
        "all exported tensors including MTP are written"
    );
    let model = load_gguf_model(&report.gguf_path).expect("load f32 GGUF with MTP");
    assert!(model.supports_mtp());
    let mtp = model.mtp.as_ref().expect("MTP head loaded");
    assert_eq!(mtp.loss_weight, 0.5);
    assert_eq!(mtp.norm_w, expected_norm);
    assert_eq!(mtp.proj, expected_proj);
    let (logits, hidden) = model
        .mtp_step(&vec![0.1f32; cfg.hidden], 1)
        .expect("MTP step runs");
    assert_eq!(hidden.len(), cfg.hidden);
    assert_eq!(logits.len(), cfg.vocab);
    assert!(logits.iter().all(|v| v.is_finite()));

    let ternary_prefix = dir.join("mtp-ternary");
    let ternary = export_checkpoint_ternary(&checkpoint_path, &ternary_prefix, None)
        .expect("ternary GGUF export with MTP");
    let ternary_model = load_gguf_model(&ternary.gguf_path).expect("load ternary GGUF with MTP");
    assert!(ternary_model.supports_mtp());
    let (logits, hidden) = ternary_model
        .mtp_step(&vec![0.1f32; cfg.hidden], 1)
        .expect("ternary MTP step runs");
    assert_eq!(hidden.len(), cfg.hidden);
    assert_eq!(logits.len(), cfg.vocab);
    assert!(logits.iter().all(|v| v.is_finite()));

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn gguf_refuses_unimplemented_shapes_and_quants_by_name() {
    let dir = scratch_dir("refusals");

    // Quantisation spellings. `ternary` is now supported (see
    // `ternary_export_round_trips_and_loads`); the rest are refused by name.
    for bad in ["q4_k_m", "q4_k", "q5_k", "bf16"] {
        let err = GgufQuant::parse(bad).unwrap_err().to_string();
        assert!(
            err.contains("export: quant_not_supported"),
            "`{bad}` should be refused by name, got `{err}`"
        );
    }

    // Looped checkpoint.
    let mut looped_cfg = tiny_config();
    looped_cfg.visits = 2;
    let looped = train_with(
        &dir,
        "looped.bin",
        looped_cfg,
        ferrisres::training::ternary::Precision::F32,
    );
    // Looped export is now supported: the GGUF records `ferrisres.visits` and
    // the loader runs the visit loop at decode time.
    export_checkpoint_gguf(&looped, &dir.join("looped"), GgufQuant::F32, None)
        .expect("looped checkpoint export should succeed");

    // MoE checkpoint.
    let mut moe_cfg = tiny_config();
    moe_cfg.experts = 2;
    let moe = train_with(
        &dir,
        "moe.bin",
        moe_cfg,
        ferrisres::training::ternary::Precision::F32,
    );
    // MoE export is now supported: router + per-expert tensors are written.
    export_checkpoint_gguf(&moe, &dir.join("moe"), GgufQuant::F32, None)
        .expect("MoE checkpoint export should succeed");

    // Ternary-precision checkpoint.
    let ternary = train_with(
        &dir,
        "ternary.bin",
        tiny_config(),
        ferrisres::training::ternary::Precision::Ternary,
    );
    let err = export_checkpoint_gguf(&ternary, &dir.join("ternary"), GgufQuant::F32, None)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("export: ternary_not_supported"),
        "ternary refusal must be named, got `{err}`"
    );

    // Looped and MoE exports now succeed, so their GGUF files must exist.
    assert!(
        dir.join("looped.gguf").exists(),
        "looped.gguf should be written now that looped export is supported"
    );
    assert!(
        dir.join("moe.gguf").exists(),
        "moe.gguf should be written now that MoE export is supported"
    );
    // The ternary refusal must still leave no file behind.
    assert!(
        !dir.join("ternary.gguf").exists(),
        "ternary.gguf must not be written"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn gguf_tokenizer_metadata_is_recorded_and_mismatch_refused() {
    let dir = scratch_dir("tokenizer");
    let checkpoint_path = train_tiny(&dir);
    let tokenizer_dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/frs-tokenizer-32k/0.1.0");

    let meta = read_tokenizer_metadata(&tokenizer_dir).expect("read committed 32k tokenizer");
    assert_eq!(meta.vocab_size, 32768);
    assert_eq!(
        meta.sha256,
        "98aa17a1e7d02e033647dd171d26a73872a2ae49b341bb39d1ce5387963feaf8"
    );
    assert_eq!(meta.name.as_deref(), Some("frs-tokenizer-32k"));
    assert_eq!(meta.version.as_deref(), Some("0.1.0"));

    // Tiny model has vocab 32, so pairing the 32k tokenizer must fail closed.
    let err = export_checkpoint_gguf(
        &checkpoint_path,
        &dir.join("mismatch"),
        GgufQuant::F32,
        Some(&meta),
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("export: tokenizer_vocab_mismatch"),
        "tokenizer vocab mismatch must be named, got `{err}`"
    );
    assert!(!dir.join("mismatch.gguf").exists());

    // Matching vocabulary: hidden=8, vocab=32768 is still tiny enough to train
    // one step and exercises the metadata write path end to end.
    let mut cfg = tiny_config();
    cfg.hidden = 8;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 4;
    cfg.intermediate = 16;
    cfg.vocab = 32768;
    let ckpt = train_with(
        &dir,
        "tok32k.bin",
        cfg,
        ferrisres::training::ternary::Precision::F32,
    );
    let report = export_checkpoint_gguf(&ckpt, &dir.join("tok32k"), GgufQuant::F32, Some(&meta))
        .expect("export with tokenizer metadata");
    assert_eq!(
        report.tokenizer_sha256.as_deref(),
        Some(meta.sha256.as_str())
    );
    assert_eq!(report.tokenizer_name.as_deref(), Some("frs-tokenizer-32k"));
    assert_eq!(report.tokenizer_version.as_deref(), Some("0.1.0"));
    let gguf = load_gguf(&report.gguf_path).unwrap();
    assert_eq!(
        gguf.metadata_string("tokenizer.ferrisres.sha256"),
        Some(meta.sha256.as_str())
    );
    assert_eq!(
        gguf.metadata_string("tokenizer.ferrisres.name"),
        Some("frs-tokenizer-32k")
    );
    assert_eq!(
        gguf.metadata_string("tokenizer.ferrisres.version"),
        Some("0.1.0")
    );
    assert_eq!(gguf.metadata_string("tokenizer.ggml.model"), Some("gpt2"));

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn old_v2_frtrain1_checkpoint_still_exports_to_gguf() {
    fn w_u32(w: &mut impl Write, v: u32) {
        w.write_all(&v.to_le_bytes()).unwrap();
    }
    fn w_u64(w: &mut impl Write, v: u64) {
        w.write_all(&v.to_le_bytes()).unwrap();
    }
    fn w_f32(w: &mut impl Write, v: f32) {
        w.write_all(&v.to_le_bytes()).unwrap();
    }

    let dir = scratch_dir("old-v2");
    let checkpoint_path = train_tiny(&dir);
    let checkpoint = read_checkpoint(&checkpoint_path).unwrap();
    let cfg = &checkpoint.config;

    // Version 2 layout: no v3 loop/MoE/tied header fields; config has the
    // original 10 fields (8 u64 + rope_theta f32 + eps f32).
    let v2_path = dir.join("old-v2.bin");
    let mut file = std::fs::File::create(&v2_path).unwrap();
    file.write_all(b"FRTRAIN1").unwrap();
    w_u32(&mut file, 2);
    w_u64(&mut file, checkpoint.step);
    w_u32(&mut file, 0); // precision F32
    for v in [
        cfg.hidden,
        cfg.num_layers,
        cfg.num_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.intermediate,
        cfg.vocab,
        cfg.max_seq,
    ] {
        w_u64(&mut file, v as u64);
    }
    w_f32(&mut file, cfg.rope_theta);
    w_f32(&mut file, cfg.eps);
    w_u64(&mut file, checkpoint.block_config.num_blocks as u64);
    w_u64(&mut file, checkpoint.block_config.layers_per_block as u64);
    w_u64(
        &mut file,
        checkpoint.block_config.boundary_layers.len() as u64,
    );
    for &b in &checkpoint.block_config.boundary_layers {
        w_u64(&mut file, b as u64);
    }
    w_u64(&mut file, checkpoint.tensors.len() as u64);
    for (name, values) in &checkpoint.tensors {
        w_u64(&mut file, name.len() as u64);
        file.write_all(name.as_bytes()).unwrap();
        w_u64(&mut file, values.len() as u64);
        for &v in values {
            w_f32(&mut file, v);
        }
    }
    file.flush().unwrap();
    drop(file);

    let parsed = read_checkpoint(&v2_path).expect("old v2 checkpoint still loads");
    assert_eq!(
        parsed.precision,
        ferrisres::training::ternary::Precision::F32
    );
    assert_eq!(parsed.config.visits, 1);
    assert_eq!(parsed.config.experts, 1);
    assert!(!parsed.config.tie_embeddings);

    let report = export_checkpoint_gguf(&v2_path, &dir.join("old-v2"), GgufQuant::F32, None)
        .expect("old v2 checkpoint exports to GGUF");
    let model = load_gguf_model(&report.gguf_path).expect("v2 GGUF loads");
    assert!(logits_for(&model).iter().all(|v| v.is_finite()));

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn cli_export_gguf_writes_file_and_refuses_q4_k_m_by_name() {
    let dir = scratch_dir("cli");
    let checkpoint_path = train_tiny(&dir);
    let bin = env!("CARGO_BIN_EXE_ferrisres");

    let out = std::process::Command::new(bin)
        .args([
            "export",
            "--checkpoint",
            checkpoint_path.to_str().unwrap(),
            "--output",
            dir.join("cli-model").to_str().unwrap(),
            "--format",
            "gguf",
            "--quant",
            "q8_0",
        ])
        .output()
        .expect("run ferrisres export");
    assert!(
        out.status.success(),
        "CLI gguf export failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("JSON report");
    assert_eq!(report["format"], "gguf");
    assert_eq!(report["quant"], "q8_0");
    let tol = report["tolerance"].as_f64().unwrap();
    assert!(
        (tol - Q8_0_TOLERANCE_FACTOR as f64).abs() < 1e-6,
        "tolerance {tol}"
    );
    assert!(dir.join("cli-model.gguf").exists());

    // `infer --model-format gguf` routes a native GGUF to the CPU model path.
    let infer = std::process::Command::new(bin)
        .args([
            "infer",
            "--model-path",
            dir.join("cli-model.gguf").to_str().unwrap(),
            "--model-format",
            "gguf",
            "--prompt",
            "hi",
            "--max-tokens",
            "2",
            "--temperature",
            "0",
        ])
        .output()
        .expect("run ferrisres infer on gguf");
    assert!(
        infer.status.success(),
        "CLI infer on exported GGUF failed: {}",
        String::from_utf8_lossy(&infer.stderr)
    );

    let refused = std::process::Command::new(bin)
        .args([
            "export",
            "--checkpoint",
            checkpoint_path.to_str().unwrap(),
            "--output",
            dir.join("cli-refused").to_str().unwrap(),
            "--format",
            "gguf",
            "--quant",
            "q4_k_m",
        ])
        .output()
        .expect("run ferrisres export");
    assert!(!refused.status.success());
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(
        stderr.contains("export: quant_not_supported"),
        "CLI refusal must be named, got: {stderr}"
    );
    assert!(!dir.join("cli-refused.gguf").exists());

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn awq_ternary_export_uses_calibration_and_loads() {
    use ferrisres::training::export_gguf::{
        calibration_saliency_from_checkpoint, export_checkpoint_ternary_with_awq,
    };
    let dir = scratch_dir("awq_ternary");
    let checkpoint_path = train_tiny(&dir);

    // Packed u16 token shard for calibration.
    let data_path = dir.join("calib.tokens");
    let mut bytes = Vec::new();
    for i in 0..64u32 {
        let id = ((i * 11) % 32) as u16;
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    std::fs::write(&data_path, bytes).unwrap();

    let saliency = calibration_saliency_from_checkpoint(&checkpoint_path, &data_path, 2, Some(16))
        .expect("calibration saliency");
    assert!(
        saliency.contains_key("layer0.q"),
        "expected q_proj saliency, got keys {:?}",
        saliency.keys().collect::<Vec<_>>()
    );
    let q_sal = &saliency["layer0.q"];
    assert_eq!(q_sal.len(), tiny_config().hidden);
    assert!(q_sal.iter().all(|v| v.is_finite() && *v >= 0.0));

    let base_prefix = dir.join("base");
    let base = export_checkpoint_ternary(&checkpoint_path, &base_prefix, None).unwrap();
    let awq_prefix = dir.join("awq");
    let awq = export_checkpoint_ternary_with_awq(
        &checkpoint_path,
        &awq_prefix,
        None,
        Some(&saliency),
        0.5,
    )
    .expect("AWQ ternary export");
    assert!(awq.ternary_tensors > 0);
    let base_bytes = std::fs::read(&base.gguf_path).unwrap();
    let awq_bytes = std::fs::read(&awq.gguf_path).unwrap();
    assert_ne!(
        base_bytes, awq_bytes,
        "AWQ slopes must change the exported scales"
    );

    // alpha=0 must reproduce the plain artefact byte for byte.
    let zero_prefix = dir.join("awq_zero");
    let zero = export_checkpoint_ternary_with_awq(
        &checkpoint_path,
        &zero_prefix,
        None,
        Some(&saliency),
        0.0,
    )
    .unwrap();
    assert_eq!(std::fs::read(&zero.gguf_path).unwrap(), base_bytes);

    let model = load_gguf_model(&awq.gguf_path).expect("load AWQ ternary GGUF");
    let logits = logits_for(&model);
    assert!(logits.iter().all(|v| v.is_finite()));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn moe_export_round_trips_and_loads() {
    let dir = scratch_dir("moe_e2e");
    let mut moe_cfg = tiny_config();
    moe_cfg.experts = 2;
    let checkpoint_path = train_with(
        &dir,
        "moe.bin",
        moe_cfg,
        ferrisres::training::ternary::Precision::F32,
    );

    let report = export_checkpoint_gguf(&checkpoint_path, &dir.join("moe"), GgufQuant::F32, None)
        .expect("MoE checkpoint export should succeed");
    assert!(dir.join("moe.gguf").exists());

    // THE GATE: the inference path loads the MoE artefact and emits finite logits.
    let model = load_gguf_model(&report.gguf_path).expect("load MoE GGUF model");
    let logits = logits_for(&model);
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "MoE GGUF logits must be finite, got {logits:?}"
    );
    assert!(!logits.is_empty());

    std::fs::remove_dir_all(&dir).ok();
}
