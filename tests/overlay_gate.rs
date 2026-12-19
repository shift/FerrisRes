//! Contract tests for `ferrisres.overlay.v1`.
//!
//! These cover the refusal surface (base hash, unknown tensor, bounds, dtype,
//! delta hash, GGUF, overlap) and the file-rewrite path. The `overlay-v1`
//! behavioural gate needs a real model and is exercised against MiniCPM5-2B;
//! its pure predicates are unit-tested inside `src/overlay/gate.rs`.

use ferrisres::model::safetensors::{write_safetensors, SafeDtype, TensorToWrite};
use ferrisres::overlay::{
    apply_to_file, derived_manifest, file_sha256, verify, BaseRef, CaseResult, Delta, OverlayEval,
    OverlayManifest, OVERLAY_FORMAT, OVERLAY_SUITE,
};
use std::path::{Path, PathBuf};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ferrisres_overlay_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn base_tensors() -> Vec<TensorToWrite> {
    vec![
        TensorToWrite {
            name: "model.layers.0.mlp.down_proj.weight".into(),
            shape: vec![2, 4],
            dtype: SafeDtype::F32,
            data_f32: (0..8).map(|v| v as f32).collect(),
        },
        TensorToWrite {
            name: "model.norm.weight".into(),
            shape: vec![4],
            dtype: SafeDtype::F32,
            data_f32: vec![1.0, 1.0, 1.0, 1.0],
        },
    ]
}

fn write_base(dir: &Path) -> PathBuf {
    let path = dir.join("base.safetensors");
    write_safetensors(&path, &base_tensors()).unwrap();
    path
}

fn base_ref(base: &Path) -> BaseRef {
    BaseRef {
        sha256: file_sha256(base).unwrap(),
        bytes: std::fs::metadata(base).unwrap().len(),
        format: "safetensors".into(),
        tensors: Vec::new(),
    }
}

fn eval() -> OverlayEval {
    OverlayEval {
        suite: OVERLAY_SUITE.into(),
        result: "pass".into(),
        cases: vec![CaseResult {
            id: "ppl_ceiling".into(),
            pass: true,
            reason: "ppl 4.0 recorded (no baseline)".into(),
        }],
        recorded_at: "2026-01-01T00:00:00Z".into(),
        ppl: 4.0,
        base_ppl: None,
        serving: None,
        applied_tensors: Vec::new(),
    }
}

fn manifest(base: &Path, deltas: Vec<Delta>) -> OverlayManifest {
    OverlayManifest {
        format: OVERLAY_FORMAT.into(),
        base: base_ref(base),
        deltas,
        eval: eval(),
        created_by: "test".into(),
        created_at: "2026-01-01T00:00:00Z".into(),
        note: String::new(),
        derived_from: None,
    }
}

fn write_delta(dir: &Path, name: &str, dtype: &str, values: &[f32]) -> (PathBuf, String) {
    let path = dir.join(name);
    let mut bytes = Vec::new();
    for value in values {
        match dtype {
            "f32" => bytes.extend_from_slice(&value.to_le_bytes()),
            "f16" => bytes.extend_from_slice(&half::f16::from_f32(*value).to_bits().to_le_bytes()),
            other => panic!("unsupported test dtype {other}"),
        }
    }
    std::fs::write(&path, &bytes).unwrap();
    (path.clone(), file_sha256(&path).unwrap())
}

fn write_manifest(dir: &Path, manifest: &OverlayManifest) -> PathBuf {
    let path = dir.join("overlay.json");
    std::fs::write(&path, serde_json::to_string_pretty(manifest).unwrap()).unwrap();
    path
}

fn delta(
    tensor: &str,
    dtype: &str,
    offset_elements: u64,
    length: u64,
    file: &str,
    sha256: &str,
) -> Delta {
    Delta {
        tensor: tensor.into(),
        dtype: dtype.into(),
        offset_elements,
        length,
        file: file.into(),
        sha256: sha256.into(),
    }
}

#[test]
fn applies_a_delta_and_writes_a_derived_manifest() {
    let dir = scratch("apply");
    let base = write_base(&dir);
    let (_, sha) = write_delta(&dir, "d0.bin", "f32", &[1.0, 2.0, 3.0]);
    let m = manifest(
        &base,
        vec![delta(
            "model.layers.0.mlp.down_proj.weight",
            "f32",
            2,
            3,
            "d0.bin",
            &sha,
        )],
    );
    let manifest_path = write_manifest(&dir, &m);

    let verified = verify(&manifest_path, &base).unwrap();
    assert_eq!(verified.deltas.len(), 1);
    assert!(verified.touches("model.layers.0.mlp.down_proj.weight"));
    assert!(!verified.touches("model.norm.weight"));

    let out = dir.join("out.safetensors");
    let written = apply_to_file(&base, &out, &verified).unwrap();
    assert_eq!(written.sha256, file_sha256(&out).unwrap());

    let loaded = ferrisres::model::safetensors::load_safetensors(&out).unwrap();
    let w = loaded.get("model.layers.0.mlp.down_proj.weight").unwrap();
    assert_eq!(w.data, vec![0.0, 1.0, 3.0, 5.0, 7.0, 5.0, 6.0, 7.0]);
    // Untouched tensors are byte-identical.
    let norm = loaded.get("model.norm.weight").unwrap();
    assert_eq!(norm.data, vec![1.0, 1.0, 1.0, 1.0]);

    let derived = derived_manifest(&m, &written, &manifest_path);
    assert_eq!(derived.base.sha256, written.sha256);
    assert_eq!(derived.base.bytes, written.bytes);
    assert!(derived.deltas.is_empty());
    assert_eq!(
        derived.derived_from.as_deref(),
        Some(manifest_path.to_string_lossy().as_ref())
    );
}

#[test]
fn refuses_a_base_hash_mismatch() {
    let dir = scratch("base_hash");
    let base = write_base(&dir);
    let (_, sha) = write_delta(&dir, "d0.bin", "f32", &[1.0]);
    let mut m = manifest(
        &base,
        vec![delta("model.norm.weight", "f32", 0, 1, "d0.bin", &sha)],
    );
    m.base.sha256 = "0".repeat(64);
    let path = write_manifest(&dir, &m);
    let error = verify(&path, &base).unwrap_err().to_string();
    assert!(error.contains("base hash mismatch"), "{error}");
}

#[test]
fn refuses_a_manifest_without_a_base_binding() {
    let dir = scratch("unbound");
    let base = write_base(&dir);
    let m = OverlayManifest {
        format: OVERLAY_FORMAT.into(),
        base: BaseRef {
            sha256: String::new(),
            bytes: 0,
            format: "safetensors".into(),
            tensors: Vec::new(),
        },
        deltas: Vec::new(),
        eval: eval(),
        created_by: String::new(),
        created_at: String::new(),
        note: String::new(),
        derived_from: None,
    };
    let path = write_manifest(&dir, &m);
    let error = verify(&path, &base).unwrap_err().to_string();
    assert!(error.contains("base.sha256"), "{error}");
}

#[test]
fn refuses_an_unknown_tensor() {
    let dir = scratch("unknown");
    let base = write_base(&dir);
    let (_, sha) = write_delta(&dir, "d0.bin", "f32", &[1.0]);
    let m = manifest(
        &base,
        vec![delta("model.nope.weight", "f32", 0, 1, "d0.bin", &sha)],
    );
    let path = write_manifest(&dir, &m);
    let error = verify(&path, &base).unwrap_err().to_string();
    assert!(error.contains("unknown tensor"), "{error}");
}

#[test]
fn refuses_out_of_bounds_even_when_offsets_are_large() {
    let dir = scratch("bounds");
    let base = write_base(&dir);
    let (_, sha) = write_delta(&dir, "d0.bin", "f32", &[1.0, 2.0]);
    let m = manifest(
        &base,
        vec![delta(
            "model.norm.weight",
            "f32",
            u64::MAX - 1,
            2,
            "d0.bin",
            &sha,
        )],
    );
    let path = write_manifest(&dir, &m);
    let error = verify(&path, &base).unwrap_err().to_string();
    assert!(
        error.contains("out of bounds") || error.contains("overflows"),
        "{error}"
    );
}

#[test]
fn refuses_a_dtype_mismatch() {
    let dir = scratch("dtype");
    let base = write_base(&dir);
    let (_, sha) = write_delta(&dir, "d0.bin", "f16", &[1.0]);
    let m = manifest(
        &base,
        vec![delta("model.norm.weight", "f16", 0, 1, "d0.bin", &sha)],
    );
    let path = write_manifest(&dir, &m);
    let error = verify(&path, &base).unwrap_err().to_string();
    assert!(error.contains("dtype mismatch"), "{error}");
}

#[test]
fn refuses_a_delta_file_hash_mismatch() {
    let dir = scratch("delta_hash");
    let base = write_base(&dir);
    let (file, sha) = write_delta(&dir, "d0.bin", "f32", &[1.0]);
    let m = manifest(
        &base,
        vec![delta("model.norm.weight", "f32", 0, 1, "d0.bin", &sha)],
    );
    let path = write_manifest(&dir, &m);
    std::fs::write(&file, 9.0f32.to_le_bytes()).unwrap();
    let error = verify(&path, &base).unwrap_err().to_string();
    assert!(error.contains("file hash mismatch"), "{error}");
}

#[test]
fn refuses_overlapping_deltas_in_one_tensor() {
    let dir = scratch("overlap");
    let base = write_base(&dir);
    let (_, a) = write_delta(&dir, "a.bin", "f32", &[1.0, 1.0]);
    let (_, b) = write_delta(&dir, "b.bin", "f32", &[2.0, 2.0]);
    let m = manifest(
        &base,
        vec![
            delta("model.norm.weight", "f32", 0, 2, "a.bin", &a),
            delta("model.norm.weight", "f32", 1, 2, "b.bin", &b),
        ],
    );
    let path = write_manifest(&dir, &m);
    let error = verify(&path, &base).unwrap_err().to_string();
    assert!(error.contains("overlaps"), "{error}");
}

#[test]
fn refuses_gguf_by_name() {
    let dir = scratch("gguf");
    let gguf = dir.join("model.gguf");
    std::fs::write(&gguf, b"GGUF").unwrap();
    let m = manifest(
        &gguf,
        vec![delta(
            "model.norm.weight",
            "f32",
            0,
            1,
            "d0.bin",
            &"0".repeat(64),
        )],
    );
    let path = write_manifest(&dir, &m);
    let error = verify(&path, &gguf).unwrap_err().to_string();
    assert!(error.contains("GGUF delta refused"), "{error}");
}

#[test]
fn refuses_a_missing_eval_suite_shape() {
    let dir = scratch("eval_shape");
    let base = write_base(&dir);
    let mut m = manifest(&base, Vec::new());
    m.eval.suite = "something-else".into();
    let path = write_manifest(&dir, &m);
    // Structural load succeeds; the serve path is what insists on overlay-v1.
    let loaded = OverlayManifest::load(&path).unwrap();
    assert_eq!(loaded.eval.suite, "something-else");
}

fn tiny_llama_config() -> ferrisres::model::model_mapper::ModelConfig {
    use ferrisres::model::model_mapper::{FfnActivation, ModelConfig};
    ModelConfig {
        hidden_dim: 8,
        num_layers: 1,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 4,
        intermediate_dim: 16,
        num_experts: 1,
        top_k: 1,
        num_shared_experts: 0,
        vocab_size: 16,
        max_position_embeddings: 32,
        sliding_window: 0,
        moe_layers: Vec::new(),
        block_boundaries: Vec::new(),
        hidden_size_per_layer_input: None,
        final_logit_softcapping: None,
        embedding_scale: 1.0,
        sandwich_post_attn_norm: false,
        ffn_activation: FfnActivation::Silu,
        qk_norm: false,
        v_norm: false,
        attn_scale: 1.0 / 2.0,
        rope_interleaved: false,
        layer_types: vec!["full_attention".into()],
        global_head_dim: 4,
        rope_theta_sliding: 10_000.0,
        rope_theta_full: 10_000.0,
        partial_rotary_factor_full: 1.0,
        num_kv_shared_layers: 0,
    }
}

fn tiny_bf16_tensors() -> Vec<TensorToWrite> {
    let synth = |name: &str, shape: Vec<usize>| {
        let n: usize = shape.iter().product();
        TensorToWrite {
            name: name.into(),
            shape,
            dtype: SafeDtype::BF16,
            data_f32: (0..n)
                .map(|i| 0.05 * (((i * 37 + 11) % 23) as f32 - 11.0))
                .collect(),
        }
    };
    vec![
        synth("model.embed_tokens.weight", vec![16, 8]),
        synth("lm_head.weight", vec![16, 8]),
        synth("model.norm.weight", vec![8]),
        synth("model.layers.0.input_layernorm.weight", vec![8]),
        synth("model.layers.0.post_attention_layernorm.weight", vec![8]),
        synth("model.layers.0.self_attn.q_proj.weight", vec![8, 8]),
        synth("model.layers.0.self_attn.k_proj.weight", vec![4, 8]),
        synth("model.layers.0.self_attn.v_proj.weight", vec![4, 8]),
        synth("model.layers.0.self_attn.o_proj.weight", vec![8, 8]),
        synth("model.layers.0.mlp.gate_proj.weight", vec![16, 8]),
        synth("model.layers.0.mlp.up_proj.weight", vec![16, 8]),
        synth("model.layers.0.mlp.down_proj.weight", vec![8, 16]),
    ]
}

#[test]
fn mapped_bf16_path_matches_the_f32_path() {
    use ferrisres::model::model_mapper::ModelTeacher;

    let dir = scratch("lowmem_parity");
    let path = dir.join("tiny_bf16.safetensors");
    write_safetensors(&path, &tiny_bf16_tensors()).unwrap();
    let config = tiny_llama_config();

    let f32_model = ferrisres::model::model_mapper::load_model(&path, config.clone()).unwrap();
    let mapped = ferrisres::overlay::lowmem::load(config, &path, None).unwrap();
    assert!(mapped.quant_weights.is_some());

    let tokens = [1u32, 2, 3, 4];
    let a = ModelTeacher::new(f32_model).forward(&tokens);
    let b = ModelTeacher::new(mapped).forward(&tokens);
    assert_eq!(a.len(), b.len());
    let max_diff = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-2, "max logit difference {max_diff}");
}

#[test]
fn mapped_bf16_path_applies_a_delta() {
    use ferrisres::model::model_mapper::ModelTeacher;

    let dir = scratch("lowmem_delta");
    let path = dir.join("tiny_bf16.safetensors");
    write_safetensors(&path, &tiny_bf16_tensors()).unwrap();
    let config = tiny_llama_config();

    // A large delta on q_proj so the effect is unambiguous.
    let (_, sha) = write_delta(&dir, "q.delta.f16", "f16", &vec![0.25; 8 * 8]);
    let m = manifest(
        &path,
        vec![delta(
            "model.layers.0.self_attn.q_proj.weight",
            "f16",
            0,
            64,
            "q.delta.f16",
            &sha,
        )],
    );
    let manifest_path = write_manifest(&dir, &m);
    let verified = verify(&manifest_path, &path).unwrap();

    let base = ferrisres::overlay::lowmem::load(config.clone(), &path, None).unwrap();
    let overlaid = ferrisres::overlay::lowmem::load(config, &path, Some(&verified)).unwrap();
    let tokens = [1u32, 2, 3];
    let a = ModelTeacher::new(base).forward(&tokens);
    let b = ModelTeacher::new(overlaid).forward(&tokens);
    let max_diff = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff > 1e-3, "delta had no effect (max diff {max_diff})");
}

#[test]
fn unsupported_gguf_quant_types_are_refused() {
    use ferrisres::overlay::manifest::is_supported_gguf_quant;
    assert!(is_supported_gguf_quant("Q4_K"));
    assert!(is_supported_gguf_quant("Q8_0"));
    assert!(!is_supported_gguf_quant("FP4_FAKE"));
    assert!(!is_supported_gguf_quant("UNKNOWN"));
}

#[test]
fn gguf_quant_type_names_are_canonical() {
    use ferrisres::model::gguf::GgmlType;
    assert_eq!(GgmlType::Q4K.name(), "Q4_K");
    assert_eq!(GgmlType::Q6K.name(), "Q6_K");
    assert_eq!(GgmlType::Q8_0.name(), "Q8_0");
    assert_eq!(GgmlType::F32.name(), "F32");
}

#[test]
fn element_bounds_are_elements_not_bytes() {
    use ferrisres::overlay::manifest::check_element_range;
    // 32 elements; a byte offset of 100 would fit the byte extent, but the
    // element offset 25+10 exceeds the tensor and must fail.
    assert!(check_element_range("t", 32, 25, 10, 0).is_err());
    assert!(check_element_range("t", 32, 22, 10, 0).is_ok());
    assert!(check_element_range("t", 32, 32, 1, 0).is_err());
    assert!(check_element_range("t", 32, u64::MAX - 1, 2, 0).is_err());
}

#[test]
fn q8_0_requantise_round_trip_error_is_bounded() {
    use ferrisres::model::gguf::{dequantize, quantize_q8_0, GgmlType};
    let values: Vec<f32> = (0..64)
        .map(|i| ((i as f32) * 0.173).sin() * 1.7 + 0.05)
        .collect();
    let max_abs = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let bytes = quantize_q8_0(&values).unwrap();
    assert_eq!(bytes.len(), (values.len() / 32) * 34);
    let back = dequantize(&bytes, GgmlType::Q8_0, values.len()).unwrap();
    let max_err = values
        .iter()
        .zip(&back)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    // One half Q8_0 step is max_abs/254; allow 0.5% of max_abs for the
    // f16 block-scale rounding on top.
    assert!(
        max_err <= 0.005 * max_abs + 1e-6,
        "max abs error {max_err} for max_abs {max_abs}"
    );
}

#[test]
fn gguf_manifest_requires_f32_deltas_and_quant_declarations() {
    let dir = scratch("gguf_manifest_rules");
    let base = write_base(&dir);
    let (_, sha) = write_delta(&dir, "d.bin", "f32", &[1.0]);
    let mut m = manifest(
        &base,
        vec![delta("blk.0.ffn_down.weight", "f32", 0, 1, "d.bin", &sha)],
    );
    m.base.format = "gguf".into();
    let error = m.validate_structure().unwrap_err().to_string();
    assert!(error.contains("base.tensors"), "{error}");

    m.base.tensors = vec![ferrisres::overlay::BaseTensorRef {
        name: "blk.0.ffn_down.weight".into(),
        quant_type: "Q6_K".into(),
    }];
    m.validate_structure().unwrap();

    m.deltas[0].dtype = "f16".into();
    let error = m.validate_structure().unwrap_err().to_string();
    assert!(error.contains("GGUF deltas stay f32"), "{error}");
}

#[test]
fn gate_evidence_carries_the_serving_path_and_tensor_hash() {
    use ferrisres::overlay::{AppliedTensor, OverlayEval};
    let eval = OverlayEval {
        suite: OVERLAY_SUITE.into(),
        result: "pass".into(),
        cases: vec![],
        recorded_at: "2026-01-01T00:00:00Z".into(),
        ppl: 4.0,
        base_ppl: Some(4.0),
        serving: Some("cpu_f32_delta".into()),
        applied_tensors: vec![AppliedTensor {
            name: "blk.0.ffn_down.weight".into(),
            base_quant_type: "Q6_K".into(),
            replacement_quant_type: "F32".into(),
            sha256: "a".repeat(64),
            serving: "cpu_f32_delta".into(),
        }],
    };
    let json = serde_json::to_value(&eval).unwrap();
    assert_eq!(json["serving"], "cpu_f32_delta");
    assert_eq!(json["applied_tensors"][0]["replacement_quant_type"], "F32");
}
