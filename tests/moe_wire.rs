//! Model-level and checkpoint-loader tests for the opt-in MoE features:
//! packed 2-bit experts, skip route, and the EDA router.

use ferrisres::error::FerrisResError;
use ferrisres::model::checkpoint::{self, BlockMoeResConfig};
use ferrisres::model::cpu_block_attn_res::{
    BlockConfig, CpuBlockAttnResLayer, CpuBlockAttnResModel, KvSharing,
};
use ferrisres::model::cpu_linear::{CpuLinear, CpuRmsNorm};
use ferrisres::model::cpu_moe::{CpuMoELayer, TernaryExpert};
use ferrisres::model::eda_router::{EdaRouter, EdaRouterConfig};
use ferrisres::model::model_mapper::matmul;
use ferrisres::model::moe_packed::PackedMoEExperts;
use ferrisres::model::safetensors::{
    write_safetensors, MmapedSafetensors, SafeDtype, TensorToWrite,
};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const HIDDEN: usize = 8;
const INTER: usize = 12;
const EXPERTS: usize = 2;
const TOP_K: usize = 1;
const VOCAB: usize = 16;
const LAYERS: usize = 2;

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

struct ExpertWeights {
    gate: Vec<Vec<f32>>,
    up: Vec<Vec<f32>>,
    down: Vec<Vec<f32>>,
}

fn expert_weights() -> ExpertWeights {
    ExpertWeights {
        gate: (0..EXPERTS)
            .map(|e| pseudo(INTER * HIDDEN, 1.0 + e as f32, 0.4))
            .collect(),
        up: (0..EXPERTS)
            .map(|e| pseudo(INTER * HIDDEN, 10.0 + e as f32, 0.4))
            .collect(),
        down: (0..EXPERTS)
            .map(|e| pseudo(HIDDEN * INTER, 20.0 + e as f32, 0.4))
            .collect(),
    }
}

fn make_moe(weights: &ExpertWeights, packed: bool) -> CpuMoELayer {
    let mut moe = CpuMoELayer::new(HIDDEN, INTER, EXPERTS, TOP_K);
    moe.gate_weights = pseudo(EXPERTS * HIDDEN, 30.0, 0.5);
    for e in 0..EXPERTS {
        moe.expert_gate[e] = TernaryExpert::from_fp32(&weights.gate[e], INTER, HIDDEN);
        moe.expert_up[e] = TernaryExpert::from_fp32(&weights.up[e], INTER, HIDDEN);
        moe.expert_down[e] = TernaryExpert::from_fp32(&weights.down[e], HIDDEN, INTER);
    }
    if packed {
        moe.packed_experts = Some(PackedMoEExperts::from_fp32(
            &weights.up,
            &weights.down,
            HIDDEN,
            INTER,
            ferrisres::model::ternary::DEFAULT_BLOCK_SIZE,
        ));
    }
    moe
}

fn make_model(moe_layers: Vec<CpuMoELayer>) -> CpuBlockAttnResModel {
    let head_dim = 4;
    let q_dim = 2 * head_dim;
    let kv_dim = head_dim;
    let layers = moe_layers
        .into_iter()
        .enumerate()
        .map(|(idx, moe)| CpuBlockAttnResLayer {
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
            moe: Some(moe),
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
        embed_tokens: pseudo(VOCAB * HIDDEN, 140.0, 0.5),
        lm_head: pseudo(HIDDEN * VOCAB, 150.0, 0.5),
        final_norm: norm_vec(HIDDEN, 160.0),
        hidden_dim: HIDDEN,
        vocab_size: VOCAB,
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

fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ferris_moe_wire_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn tiny_eda() -> EdaRouter {
    let cfg = EdaRouterConfig {
        enabled: true,
        hidden_dim: HIDDEN,
        router_hidden: 6,
        state_dim: 2,
        num_experts: EXPERTS,
        router_states_scale: 0.5,
    };
    let in_dim = HIDDEN + 2;
    let h = cfg.router_hidden;
    let w1 = pseudo(in_dim * h, 200.0, 0.2);
    let b1 = pseudo(h, 210.0, 0.1);
    let w2 = pseudo(h * h, 220.0, 0.2);
    let b2 = pseudo(h, 230.0, 0.1);
    let w3 = pseudo(h * EXPERTS, 240.0, 0.3);
    let b3 = vec![0.0; EXPERTS];
    EdaRouter::from_parts(cfg, w1, b1, w2, b2, w3, b3)
}

#[test]
fn checkpoint_round_trip_packed_vs_f32_logits() {
    let dir = scratch_dir("roundtrip");
    let weights = expert_weights();
    let model = make_model(vec![make_moe(&weights, false), make_moe(&weights, false)]);
    let prefix = dir.join("model");
    let prefix_str = prefix.to_string_lossy().to_string();
    checkpoint::save_model(&model, &prefix_str).expect("save");

    // Old checkpoints deserialize unchanged (fields absent -> defaults).
    let json_path = format!("{}.json", prefix_str);
    let json = std::fs::read_to_string(&json_path).unwrap();
    let parsed: BlockMoeResConfig = serde_json::from_str(&json).unwrap();
    assert!(!parsed.use_packed_moe_experts);

    let f32_model = checkpoint::load_model(&prefix_str).expect("load f32");
    assert!(f32_model
        .layers
        .iter()
        .all(|l| l.moe.as_ref().unwrap().packed_experts.is_none()));

    // Turn the opt-in flag on and reload.
    let packed_json = json.replace(
        "\"use_packed_moe_experts\": false",
        "\"use_packed_moe_experts\": true",
    );
    assert_ne!(json, packed_json);
    std::fs::write(&json_path, packed_json).unwrap();
    let packed_model = checkpoint::load_model(&prefix_str).expect("load packed");
    for layer in &packed_model.layers {
        let packed = layer
            .moe
            .as_ref()
            .unwrap()
            .packed_experts
            .as_ref()
            .expect("packed experts loaded");
        assert_eq!(packed.hidden_dim, HIDDEN);
        assert_eq!(packed.intermediate_dim, INTER);
        assert_eq!(packed.num_experts, EXPERTS);
        assert_eq!(packed.up.len(), EXPERTS);
        assert_eq!(packed.down.len(), EXPERTS);
    }

    let ids = [1u32, 4, 7, 2];
    let logits_f32 = f32_model.forward(&ids);
    let logits_packed = packed_model.forward(&ids);
    assert_eq!(logits_f32.len(), ids.len() * VOCAB);
    assert!(logits_packed.iter().all(|v| v.is_finite()));
    let scale = logits_f32
        .iter()
        .map(|v| v.abs())
        .fold(0.0f32, f32::max)
        .max(1.0);
    let diff = max_abs_diff(&logits_f32, &logits_packed);
    assert!(
        diff / scale < 0.25,
        "packed vs f32 logits differ by {diff} (scale {scale})"
    );

    // Removing the new config fields still deserializes (old checkpoint JSON).
    let stripped = json
        .replace("  \"use_packed_moe_experts\": false,\n", "")
        .replace("  \"moe_skip_expert\": false,\n", "")
        .replace("  \"moe_skip_bias\": 0.0,\n", "")
        .replace("  \"use_eda_router\": false,\n", "")
        .replace("  \"eda_router_hidden\": 0,\n", "")
        .replace("  \"eda_router_state_dim\": 0,\n", "")
        .replace("  \"router_states_scale\": 1.0,\n", "");
    std::fs::write(&json_path, stripped.clone()).unwrap();
    let restored = checkpoint::load_model(&prefix_str).expect("old json loads");
    assert!(restored
        .layers
        .iter()
        .all(|l| l.moe.as_ref().unwrap().packed_experts.is_none()));
    let _ = std::fs::remove_dir_all(&dir);
}

fn rewrite_without_tensor(
    src_prefix: &str,
    dst_prefix: &str,
    remove: &str,
    extra: Option<(&str, usize)>,
) {
    let src = MmapedSafetensors::open(Path::new(&format!("{}.safetensors", src_prefix))).unwrap();
    let mut tensors = Vec::new();
    for name in src.tensor_names() {
        if name == remove {
            continue;
        }
        let data = src.get_tensor_f32(name).unwrap();
        let shape = src.get_shape(name).unwrap();
        tensors.push(TensorToWrite {
            name: name.to_string(),
            shape,
            dtype: SafeDtype::F32,
            data_f32: data,
        });
    }
    if let Some((extra_name, len)) = extra {
        tensors.push(TensorToWrite {
            name: extra_name.to_string(),
            shape: vec![INTER, HIDDEN],
            dtype: SafeDtype::F32,
            data_f32: vec![0.0; len],
        });
    }
    write_safetensors(Path::new(&format!("{}.safetensors", dst_prefix)), &tensors).unwrap();
    let json = std::fs::read_to_string(format!("{}.json", src_prefix)).unwrap();
    let json = json.replace(
        "\"use_packed_moe_experts\": false",
        "\"use_packed_moe_experts\": true",
    );
    std::fs::write(format!("{}.json", dst_prefix), json).unwrap();
}

#[test]
fn packed_checkpoint_refuses_missing_or_ambiguous_tensors_by_name() {
    let dir = scratch_dir("missing");
    let weights = expert_weights();
    let model = make_model(vec![make_moe(&weights, false), make_moe(&weights, false)]);
    let src = dir.join("src");
    let src_str = src.to_string_lossy().to_string();
    checkpoint::save_model(&model, &src_str).unwrap();

    let missing_name = "layers.0.moe.expert.1.up";
    let missing_prefix = dir.join("missing");
    let missing_str = missing_prefix.to_string_lossy().to_string();
    rewrite_without_tensor(&src_str, &missing_str, missing_name, None);
    let err = match checkpoint::load_model(&missing_str) {
        Ok(_) => panic!("missing packed expert tensor must be refused"),
        Err(e) => e,
    };
    assert!(
        matches!(err, FerrisResError::CheckpointTensor(_)),
        "expected named CheckpointTensor error, got {err:?}"
    );
    let msg = err.to_string();
    assert!(
        msg.contains(missing_name) && msg.contains("missing"),
        "error must name the missing tensor: {msg}"
    );

    let ambiguous_prefix = dir.join("ambiguous");
    let ambiguous_str = ambiguous_prefix.to_string_lossy().to_string();
    let extra_name = "layers.0.moe.expert.2.up";
    rewrite_without_tensor(
        &src_str,
        &ambiguous_str,
        "___none___",
        Some((extra_name, INTER * HIDDEN)),
    );
    let err = match checkpoint::load_model(&ambiguous_str) {
        Ok(_) => panic!("extra packed expert tensor must be refused"),
        Err(e) => e,
    };
    assert!(
        matches!(err, FerrisResError::CheckpointTensor(_)),
        "expected named CheckpointTensor error, got {err:?}"
    );
    let msg = err.to_string();
    assert!(
        msg.contains(extra_name) && msg.contains("ambiguous"),
        "error must name the ambiguous tensor: {msg}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn synthetic_model_packed_f32_skip_and_eda_toggles() {
    let weights = expert_weights();
    let ids = [2u32, 5, 9];

    // Dense baseline.
    let base = make_model(vec![make_moe(&weights, false), make_moe(&weights, false)]);
    let base_logits = base.forward(&ids);
    assert!(base_logits.iter().all(|v| v.is_finite()));

    // Packed experts.
    let packed = make_model(vec![make_moe(&weights, true), make_moe(&weights, true)]);
    let packed_logits = packed.forward(&ids);
    let scale = base_logits
        .iter()
        .map(|v| v.abs())
        .fold(0.0f32, f32::max)
        .max(1.0);
    let diff = max_abs_diff(&base_logits, &packed_logits);
    assert!(
        diff / scale < 0.25,
        "model-level packed logits differ from f32 by {diff} (scale {scale})"
    );

    // Skip route: huge bias makes every token take the skip route -> zero MoE output.
    let mut skip_moes: Vec<CpuMoELayer> = (0..LAYERS).map(|_| make_moe(&weights, true)).collect();
    for moe in &mut skip_moes {
        moe.skip_bias = Some(1e6);
        let out = moe.forward(&pseudo(HIDDEN, 300.0, 0.5), 1);
        assert!(
            out.iter().all(|v| v.abs() < 1e-6),
            "skip route must contribute zero output, got {out:?}"
        );
    }
    let skip_model = make_model(skip_moes);
    let skip_logits = skip_model.forward(&ids);
    assert!(skip_logits.iter().all(|v| v.is_finite()));
    assert!(
        max_abs_diff(&base_logits, &skip_logits) > 1e-4,
        "skip route must change the model output"
    );

    // EDA router on vs off.
    let eda_moes: Vec<CpuMoELayer> = (0..LAYERS)
        .map(|_| {
            let mut moe = make_moe(&weights, true);
            moe.eda_router = Some(Mutex::new(tiny_eda()));
            moe
        })
        .collect();
    let eda_model = make_model(eda_moes);
    let eda_logits = eda_model.forward(&ids);
    assert!(
        eda_logits.iter().all(|v| v.is_finite()),
        "EDA logits must be finite"
    );
    assert!(
        max_abs_diff(&packed_logits, &eda_logits) > 1e-4,
        "EDA router must change routing/output vs dense gate"
    );

    // With EDA disabled the base path is unchanged and deterministic.
    let base2 = make_model(vec![make_moe(&weights, false), make_moe(&weights, false)]);
    assert_eq!(base.forward(&ids), base2.forward(&ids));
    // Suppress unused import warning for matmul (used in helper reference math below).
    let _ = matmul(&[0.0], &[0.0], 1, 1, 1);
}

#[test]
fn eda_router_state_carries_and_shapes_match() {
    let cfg = tiny_eda().config;
    let mut router = tiny_eda();
    let input = pseudo(HIDDEN, 400.0, 0.5);
    let first = router.forward_layer(&input);
    assert_eq!(first.len(), cfg.num_experts);
    let state = router.prev_state().to_vec();
    assert_eq!(state.len(), cfg.state_dim);
    assert!(state.iter().any(|v| v.abs() > 0.0));
    let second = router.forward_layer(&input);
    assert_ne!(first, second, "carried state must affect next layer");
    router.reset_state();
    assert_eq!(router.forward_layer(&input), first);
}
