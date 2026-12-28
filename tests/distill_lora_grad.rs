//! Finite-difference and end-to-end tests for the wired distillation gradient.

use ferrisres::model::cpu_block_attn_res::{
    BlockConfig, CpuBlockAttnResLayer, CpuBlockAttnResModel, KvSharing,
};
use ferrisres::model::cpu_linear::{CpuLinear, CpuRmsNorm};
use ferrisres::model::cpu_moe::{CpuMoELayer, TernaryExpert};
use ferrisres::model::model_mapper;
use ferrisres::training::block_backward::{
    apply_model_gradients, BackwardExtras, DistillGradError, ModelGradients,
};
use ferrisres::training::lora::LoraConfig;
use ferrisres::training::optimizer::WeightOptimizer;
use ferrisres::training::optimizer_scale::ScaleOptimizer;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u32 << 24) as f32
    }
    fn centered(&mut self, scale: f32) -> f32 {
        (self.next_f32() * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.centered(scale)).collect()
    }
}

const H: usize = 16;
const HEADS: usize = 2;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 8;
const INTER: usize = 24;
const VOCAB: usize = 8;
const RANK: usize = 2;
const TOKENS: [u32; 4] = [1, 2, 3, 5];

fn base_layer(rng: &mut Rng) -> CpuBlockAttnResLayer {
    let q_dim = HEADS * HEAD_DIM;
    let kv_dim = KV_HEADS * HEAD_DIM;
    let mut l = CpuBlockAttnResLayer::new(H, HEADS, KV_HEADS, HEAD_DIM, INTER);
    l.use_gelu = true;
    l.layer_scalar = 0.9;
    l.attn_norm = CpuRmsNorm::from_weight(vec![1.0; H], 1e-6);
    l.q_proj = CpuLinear::from_weight(rng.vec(H * q_dim, 0.8), H, q_dim);
    l.k_proj = CpuLinear::from_weight(rng.vec(H * kv_dim, 0.8), H, kv_dim);
    l.v_proj = CpuLinear::from_weight(rng.vec(H * kv_dim, 0.8), H, kv_dim);
    l.out_proj = CpuLinear::from_weight(rng.vec(q_dim * H, 0.8), q_dim, H);
    l.q_norm = CpuRmsNorm::from_weight(vec![1.0; HEAD_DIM], 1e-6);
    l.k_norm = CpuRmsNorm::from_weight(vec![1.0; HEAD_DIM], 1e-6);
    l.post_attn_norm = CpuRmsNorm::from_weight(vec![1.0; H], 1e-6);
    l.pre_ffn_norm = CpuRmsNorm::from_weight(vec![1.0; H], 1e-6);
    l.ffn_gate = Some(CpuLinear::from_weight(rng.vec(H * INTER, 0.8), H, INTER));
    l.ffn_up = Some(CpuLinear::from_weight(rng.vec(H * INTER, 0.8), H, INTER));
    l.ffn_down = Some(CpuLinear::from_weight(rng.vec(INTER * H, 0.8), INTER, H));
    l.post_ffn_norm = CpuRmsNorm::from_weight(vec![1.0; H], 1e-6);
    l
}

fn model_with_layers(
    rng: &mut Rng,
    layers: Vec<CpuBlockAttnResLayer>,
    num_blocks: usize,
    layers_per_block: usize,
    boundaries: Vec<usize>,
) -> CpuBlockAttnResModel {
    let n = layers.len();
    CpuBlockAttnResModel {
        halting: None,
        halting_head: None,
        layers,
        embed_tokens: rng.vec(VOCAB * H, 0.5),
        lm_head: rng.vec(H * VOCAB, 0.5),
        final_norm: vec![1.0; H],
        hidden_dim: H,
        vocab_size: VOCAB,
        num_layers: n,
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
            num_blocks,
            layers_per_block,
            boundary_layers: boundaries,
            attn_res_proj: vec![0.0; H * H],
            attn_res_norm: vec![1.0; H],
        },
        lora_manager: None,
        mtp: None,
    }
}

fn dense_blocked_model() -> CpuBlockAttnResModel {
    let mut rng = Rng::new(0xa11c_e5);
    let mut layers = Vec::new();
    for _ in 0..4 {
        layers.push(base_layer(&mut rng));
    }
    let mut m = model_with_layers(&mut rng, layers, 2, 2, vec![1, 3]);
    m.attach_lora(LoraConfig::targeting(
        RANK,
        vec!["q_proj", "k_proj", "v_proj", "o_proj"],
    ));
    seed_adapters(&mut m, 0xbeef);
    m
}

fn moe_layer(rng: &mut Rng, num_experts: usize, top_k: usize) -> CpuMoELayer {
    let mut moe = CpuMoELayer::new(H, INTER, num_experts, top_k);
    moe.use_gelu = true;
    moe.renormalize_topk = true;
    moe.gate_weights = rng.vec(H * num_experts, 1.0);
    // Make routing unambiguous under tiny parameter perturbations.
    for d in 0..H {
        for e in 0..num_experts {
            moe.gate_weights[d * num_experts + e] += (e as f32) * 0.05;
        }
    }
    for e in 0..num_experts {
        moe.expert_gate[e] = TernaryExpert::from_fp32(&rng.vec(INTER * H, 1.2), INTER, H);
        moe.expert_up[e] = TernaryExpert::from_fp32(&rng.vec(INTER * H, 1.2), INTER, H);
        moe.expert_down[e] = TernaryExpert::from_fp32(&rng.vec(H * INTER, 1.2), H, INTER);
    }
    moe
}

fn moe_model() -> CpuBlockAttnResModel {
    let mut rng = Rng::new(0x30e0_0001);
    let mut layers = Vec::new();
    for _ in 0..2 {
        let mut l = base_layer(&mut rng);
        l.ffn_gate = None;
        l.ffn_up = None;
        l.ffn_down = None;
        l.moe = Some(moe_layer(&mut rng, 4, 2));
        layers.push(l);
    }
    let mut m = model_with_layers(&mut rng, layers, 1, 2, vec![1]);
    m.attach_lora(LoraConfig::targeting(RANK, vec!["q_proj", "moe.expert.*"]));
    seed_adapters(&mut m, 0xcafe);
    m
}

fn ple_kv_model() -> CpuBlockAttnResModel {
    let mut rng = Rng::new(0x91e0_0002);
    let ple_dim = 8;
    let mut layers = Vec::new();
    for l_idx in 0..2 {
        let mut l = base_layer(&mut rng);
        l.ple_input_gate = Some(CpuLinear::from_weight(
            rng.vec(H * ple_dim, 0.8),
            H,
            ple_dim,
        ));
        l.ple_projection = Some(CpuLinear::from_weight(
            rng.vec(ple_dim * H, 0.8),
            ple_dim,
            H,
        ));
        l.ple_post_norm = Some(CpuRmsNorm::from_weight(vec![1.0; H], 1e-6));
        l.kv_shared = l_idx == 1;
        layers.push(l);
    }
    let mut m = model_with_layers(&mut rng, layers, 1, 2, vec![1]);
    m.hidden_size_per_layer_input = ple_dim;
    m.num_kv_shared_layers = 1;
    let ple_total = ple_dim * 2;
    m.ple_model_projection = Some(rng.vec(H * ple_total, 0.5));
    m.ple_projection_norm = Some(vec![1.0; ple_dim]);
    m.embed_tokens_per_layer = Some(rng.vec(VOCAB * ple_total, 0.5));
    m.attach_lora(LoraConfig::targeting(
        RANK,
        vec!["q_proj", "k_proj", "v_proj", "o_proj"],
    ));
    seed_adapters(&mut m, 0x5151);
    m
}

fn seed_adapters(model: &mut CpuBlockAttnResModel, seed: u64) {
    let mut rng = Rng::new(seed);
    for (_, _, layer) in model.lora_manager.as_mut().unwrap().adapters_iter_mut() {
        let a = rng.vec(layer.rank() * layer.in_features(), 0.3);
        let b = rng.vec(layer.out_features() * layer.rank(), 0.3);
        layer.lora_a_mut().copy_from_slice(&a);
        layer.lora_b_mut().copy_from_slice(&b);
    }
}

fn loss_weights() -> Vec<f32> {
    Rng::new(0xfeed).vec(TOKENS.len() * VOCAB, 1.0)
}

fn linear_loss(model: &CpuBlockAttnResModel, r: &[f32]) -> f64 {
    let out = model.forward_train(&TOKENS);
    out.logits
        .iter()
        .zip(r)
        .map(|(l, w)| *l as f64 * *w as f64)
        .sum()
}

fn adapter_ab_grad(
    model: &CpuBlockAttnResModel,
    grads: &ModelGradients,
    layer_idx: usize,
    module: &str,
) -> (Vec<f32>, Vec<f32>) {
    let g = grads
        .lora
        .iter()
        .find(|g| g.layer_idx == layer_idx && g.module == module)
        .unwrap_or_else(|| panic!("missing gradient for layer {layer_idx} {module}"));
    let ll = model
        .lora_manager
        .as_ref()
        .unwrap()
        .get(layer_idx, module)
        .unwrap();
    ll.backward_grads(&g.grad_output, &g.input, TOKENS.len())
}

fn adapter_elem(
    model: &CpuBlockAttnResModel,
    layer_idx: usize,
    module: &str,
    is_a: bool,
    idx: usize,
) -> f32 {
    let ll = model
        .lora_manager
        .as_ref()
        .unwrap()
        .get(layer_idx, module)
        .unwrap();
    if is_a {
        ll.lora_a()[idx]
    } else {
        ll.lora_b()[idx]
    }
}

fn set_adapter_elem(
    model: &mut CpuBlockAttnResModel,
    layer_idx: usize,
    module: &str,
    is_a: bool,
    idx: usize,
    value: f32,
) {
    let ll = model
        .lora_manager
        .as_mut()
        .unwrap()
        .get_mut(layer_idx, module)
        .unwrap();
    if is_a {
        ll.lora_a_mut()[idx] = value;
    } else {
        ll.lora_b_mut()[idx] = value;
    }
}

fn check_adapter_fd(
    model: &mut CpuBlockAttnResModel,
    layer_idx: usize,
    module: &str,
    r: &[f32],
    max_error: f32,
) {
    let fwd = model.forward_train(&TOKENS);
    let grads = model
        .compute_distill_gradients(&TOKENS, &fwd, r, BackwardExtras::default())
        .expect("supported path");
    let (ga, gb) = adapter_ab_grad(model, &grads, layer_idx, module);
    // Pick the largest-magnitude entries so the finite difference is not
    // dominated by float rounding on near-zero gradients.
    let pick = |grad: &[f32]| -> Vec<usize> {
        let mut order: Vec<usize> = (0..grad.len()).collect();
        order.sort_by(|&a, &b| grad[b].abs().partial_cmp(&grad[a].abs()).unwrap());
        order.truncate(3);
        order
    };
    let a_idx = pick(&ga);
    let b_idx = pick(&gb);
    let eps = 1e-3f32;
    let mut worst = 0.0f32;
    let mut worst_detail = String::new();
    for &is_a in &[true, false] {
        let indices = if is_a { &a_idx } else { &b_idx };
        for &i in indices.iter() {
            let orig = adapter_elem(model, layer_idx, module, is_a, i);
            set_adapter_elem(model, layer_idx, module, is_a, i, orig + eps);
            let lp = linear_loss(model, r);
            set_adapter_elem(model, layer_idx, module, is_a, i, orig - eps);
            let lm = linear_loss(model, r);
            set_adapter_elem(model, layer_idx, module, is_a, i, orig);
            let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let analytic = if is_a { ga[i] } else { gb[i] };
            let rel = (fd - analytic).abs() / fd.abs().max(1e-3);
            if rel > worst {
                worst = rel;
                worst_detail = format!("is_a={is_a} idx={i} fd={fd:.6e} analytic={analytic:.6e}");
            }
        }
    }
    eprintln!(
        "finite-difference {module} layer {layer_idx}: max_rel_error={worst:.6e} ({worst_detail})"
    );
    assert!(
        worst <= max_error,
        "layer {layer_idx} {module}: max relative error {worst:.3e} > {max_error:.3e} ({worst_detail})"
    );
}

#[test]
fn distill_lora_grad_matches_the_audit() {
    let mut model = dense_blocked_model();
    let r = loss_weights();
    check_adapter_fd(&mut model, 0, "q_proj", &r, 1e-2);
    check_adapter_fd(&mut model, 1, "o_proj", &r, 1e-2);
}

#[test]
fn moe_expert_lora_gradient_matches_finite_difference() {
    let mut model = moe_model();
    let r = loss_weights();
    let fwd = model.forward_train(&TOKENS);
    let rd = &fwd.routing_data[0];
    let ei = rd.selected_experts[0];
    let module = format!("moe.expert.{}.gate", ei);
    check_adapter_fd(&mut model, 0, &module, &r, 1e-2);
    let module_down = format!("moe.expert.{}.down", ei);
    check_adapter_fd(&mut model, 0, &module_down, &r, 1e-2);

    // Router gradient as well, provided the routing assignment does not flip
    // under the finite-difference perturbation.
    let fwd = model.forward_train(&TOKENS);
    let grads = model
        .compute_distill_gradients(&TOKENS, &fwd, &r, BackwardExtras::default())
        .unwrap();
    let rg = grads
        .routers
        .iter()
        .find(|g| g.layer_idx == 0)
        .expect("router gradient")
        .grad_weights
        .clone();
    let ne = 4usize;
    let idx = 2 * ne + 1; // hidden 2, expert 1
    let orig = model.layers[0].moe.as_ref().unwrap().gate_weights[idx];
    let eps = 1e-4f32;
    let fwd_sel = fwd.routing_data[0].selected_experts.clone();
    model.layers[0].moe.as_mut().unwrap().gate_weights[idx] = orig + eps;
    let lp = linear_loss(&model, &r);
    let sel_p = model.forward_train(&TOKENS).routing_data[0]
        .selected_experts
        .clone();
    model.layers[0].moe.as_mut().unwrap().gate_weights[idx] = orig - eps;
    let lm = linear_loss(&model, &r);
    let sel_m = model.forward_train(&TOKENS).routing_data[0]
        .selected_experts
        .clone();
    model.layers[0].moe.as_mut().unwrap().gate_weights[idx] = orig;
    if sel_p == fwd_sel && sel_m == fwd_sel {
        let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
        let rel = (fd - rg[idx]).abs() / fd.abs().max(1e-3);
        assert!(rel <= 1e-2, "router gradient relative error {rel:.3e}");
    }
}

#[test]
fn ple_and_kv_sharing_gradients_match_forward_and_finite_difference() {
    let mut model = ple_kv_model();
    // forward_train must agree with the inference forward for PLE + shared KV
    // (inference forward does not apply unmerged LoRA, so compare without it).
    {
        let saved = model.lora_manager.take();
        let fwd_logits = model.forward_train(&TOKENS).logits;
        let infer_logits = model.forward(&TOKENS);
        let max_diff = fwd_logits
            .iter()
            .zip(infer_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        model.lora_manager = saved;
        assert!(max_diff < 1e-4, "forward_train vs forward diff {max_diff}");
    }

    let r = loss_weights();
    // Layer 0's V projection feeds both layer 0 and the KV-shared layer 1;
    // layer 1's PLE gate consumes the hidden state, so this also checks the
    // PLE backward into the residual stream.
    check_adapter_fd(&mut model, 0, "v_proj", &r, 1e-2);
}

#[test]
fn unsupported_paths_return_named_errors_not_none() {
    let mut model = ple_kv_model();
    // Add an adapter on ple_gate, which the training forward does not consume.
    model.lora_manager = None;
    model.attach_lora(LoraConfig::targeting(RANK, vec!["ple_gate"]));
    assert!(model
        .lora_manager
        .as_ref()
        .unwrap()
        .get(0, "ple_gate")
        .is_some());
    let r = loss_weights();
    let fwd = model.forward_train(&TOKENS);
    let err = model
        .compute_distill_gradients(&TOKENS, &fwd, &r, BackwardExtras::default())
        .expect_err("ple_gate adapter must be refused");
    assert!(matches!(
        err,
        DistillGradError::UnsupportedLoraModule { layer_idx: 0, .. }
    ));
    assert!(err.to_string().contains("ple_gate"));

    let mut looped = dense_blocked_model();
    looped.visits = 2;
    assert_eq!(
        looped.validate_distill_gradient().unwrap_err(),
        DistillGradError::UnsupportedPath(
            "loop_visits (forward_train applies the stored layer stack once)".into()
        )
    );
    assert!(looped
        .validate_distill_gradient()
        .unwrap_err()
        .to_string()
        .contains("loop_visits"));
    assert!(looped
        .compute_distill_gradients(
            &TOKENS,
            &looped.forward_train(&TOKENS),
            &r,
            BackwardExtras::default()
        )
        .is_err());
}

#[test]
fn tiny_distill_step_reduces_loss_on_fixed_batch() {
    let mut model = moe_model();
    // Work with a couple of adapters to keep the test tiny; attach_lora already
    // created all of them, register them with the SCALE optimizer like main.
    let mut opt = ScaleOptimizer::new(0.05);
    for (layer_idx, module, layer) in model.lora_manager.as_ref().unwrap().adapters_iter() {
        opt.register_matrix(
            &format!("lora_a_{}_{}", layer_idx, module),
            layer.rank(),
            layer.in_features(),
        );
        opt.register_matrix(
            &format!("lora_b_{}_{}", layer_idx, module),
            layer.out_features(),
            layer.rank(),
        );
        opt.mark_output_layer(&format!("lora_b_{}_{}", layer_idx, module));
    }
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if let Some(ref moe) = layer.moe {
            opt.register_matrix(
                &format!("router_{}", layer_idx),
                moe.num_experts,
                moe.hidden_dim,
            );
        }
    }

    let teacher_logits = {
        let mut rng = Rng::new(0x7eac);
        rng.vec(TOKENS.len() * VOCAB, 1.2)
    };
    let loss = |m: &CpuBlockAttnResModel| -> f32 {
        let out = m.forward_train(&TOKENS);
        model_mapper::kl_divergence_loss(&teacher_logits, &out.logits, 1.0, VOCAB, TOKENS.len())
    };

    let before = loss(&model);
    let fwd = model.forward_train(&TOKENS);
    let (_kl, d_logits) = model_mapper::kl_divergence_loss_and_grad(
        &teacher_logits,
        &fwd.logits,
        1.0,
        VOCAB,
        TOKENS.len(),
    );
    let grads = model
        .compute_distill_gradients(&TOKENS, &fwd, &d_logits, BackwardExtras::default())
        .expect("supported config");
    assert!(!grads.lora.is_empty());
    assert!(!grads.routers.is_empty());
    let norm_sq = apply_model_gradients(&mut model, &grads, &mut opt);
    assert!(norm_sq.is_finite() && norm_sq > 0.0);
    let after = loss(&model);
    assert!(
        after < before,
        "expected loss to decrease after one gradient step: {before} -> {after}"
    );
}

#[test]
fn old_checkpoint_configs_still_load() {
    use ferrisres::model::checkpoint::BlockMoeResConfig;
    use ferrisres::model::checkpoint::{load_model, save_model};

    // 1. A config missing the later optional serde fields still deserializes.
    let old_json = serde_json::json!({
        "hidden_dim": 16,
        "vocab_size": 8,
        "num_layers": 1,
        "num_heads": 2,
        "num_kv_heads": 1,
        "head_dim": 8,
        "final_logit_softcapping": null,
        "hidden_size_per_layer_input": 0,
        "num_kv_shared_layers": 0,
        "num_blocks": 1,
        "layers_per_block": 1,
        "boundary_layers": [],
        "layer_configs": [{
            "use_gelu": true,
            "kv_shared": false,
            "is_full_attention": false,
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "layer_scalar": 1.0,
            "has_ple": false,
            "has_moe": false,
            "num_experts": 0,
            "top_k": 0,
            "inter_dim": 24
        }]
    });
    let parsed: BlockMoeResConfig = serde_json::from_value(old_json).expect("old config parses");
    assert_eq!(parsed.visits, 1);
    assert_eq!(parsed.kv_sharing, KvSharing::PerVisit);
    assert_eq!(parsed.local_window, 0);
    assert!(!parsed.tie_embeddings);
    assert!(parsed.layer_configs[0].moe_renormalize_topk);

    // 2. A checkpoint written with the current writer loads after stripping the
    //    newer optional config fields, as an older checkpoint would be.
    let mut rng = Rng::new(0x01d0);
    let layer = base_layer(&mut rng);
    let mut model = model_with_layers(&mut rng, vec![layer], 1, 1, vec![0]);
    // head_dim matches; keep model valid.
    model.layers[0].head_dim = HEAD_DIM;
    let dir = std::env::temp_dir().join(format!("ferrisres_old_ckpt_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let stem = dir.join("model");
    let stem_str = stem.to_string_lossy().to_string();
    save_model(&model, &stem_str).expect("save");
    let json_path = format!("{}.json", stem_str);
    let mut cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
    if let Some(obj) = cfg.as_object_mut() {
        obj.remove("visits");
        obj.remove("kv_sharing");
        obj.remove("local_window");
        obj.remove("tie_embeddings");
        if let Some(layers) = obj.get_mut("layer_configs").and_then(|v| v.as_array_mut()) {
            for l in layers {
                if let Some(lo) = l.as_object_mut() {
                    lo.remove("moe_renormalize_topk");
                }
            }
        }
    }
    std::fs::write(&json_path, cfg.to_string()).unwrap();
    let loaded = load_model(&stem_str).expect("old checkpoint loads");
    assert_eq!(loaded.hidden_dim, H);
    assert_eq!(loaded.num_layers, 1);
    let _ = std::fs::remove_dir_all(&dir);
}
