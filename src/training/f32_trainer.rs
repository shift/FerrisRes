//! f32 dense reference transformer with a hand-written backward pass.
//!
//! This module exists so that training can accumulate real gradients. The
//! production model stores its base weights as ternary `i8` ([`crate::model::
//! cpu_linear::CpuLinear`]) and its `backward` only recomputes activations, so
//! there is no f32 buffer to accumulate into. Here we keep a small,
//! self-contained, gemma-style pre-norm dense transformer in plain `f32`:
//!
//! * every parameter is a `Vec<f32>` (plus the scalar `layer_scalar`),
//! * the forward pass caches what the backward pass needs,
//! * the backward pass is written by hand (no autodiff crate, no `unsafe`),
//! * [`Adam`] updates the same parameter layout in place.
//!
//! Correctness is established by finite-difference gradient checks in the
//! tests at the bottom of this file. This is a *reference* model: it is
//! deliberately single-threaded and unoptimised. It is not wired into the CLI
//! and nothing is exported to ternary yet.
//!
//! # Architecture
//!
//! Gemma-4-style pre-norm decoder, `num_layers` identical layers, plus the
//! Block AttnRes mechanism of the CPU inference model
//! ([`crate::model::cpu_block_attn_res::CpuBlockAttnResModel`]):
//!
//! ```text
//! x = embed[token] * sqrt(hidden)
//! if blocks are configured:
//!     prefix[0][t] = sum_{s <= t} x_embed[s]        (per-position prefix sum)
//! for each layer:
//!     h  = rmsnorm(x, attn_norm)
//!     q  = h @ Wq ; k = h @ Wk ; v = h @ Wv
//!     q  = rmsnorm_per_head(q, q_norm) ; k = rmsnorm_per_head(k, k_norm)
//!     v  = rmsnorm_per_head(v)               (no learned scale)
//!     q  = rope(q) ; k = rope(k)
//!     a  = causal_attention(q, k, v)         (GQA, scale 1.0)
//!     y  = rmsnorm(a @ Wo, post_attn_norm)
//!     x  = x + y
//!     h2 = rmsnorm(x, pre_ffn_norm)
//!     f  = silu(h2 @ Wg) * (h2 @ Wu)
//!     y2 = rmsnorm(f @ Wd, post_ffn_norm)
//!     x  = (x + y2) * layer_scalar           (once per layer)
//!     if blocks are configured:
//!         prefix[b + 1][t] += sum_{s <= t} x[s]  (b = this layer's block)
//!         if layer is a block boundary:
//!             mean[e][t] = prefix[e][t] / ((t + 1) * divisor(e))
//!             x[t] += inter_block_attention(x[t], mean[..][t])
//! x = rmsnorm(x, final_norm)
//! logits = x @ lm_head
//! ```
//!
//! `inter_block_attention` uses `x[t]` as the query, the RMS-normed (with
//! `attn_res_norm`) causal means as keys and values, a softmax over the
//! entries, and returns the weighted sum added to `x[t]`. Entry 0 is the
//! initial embedding (divisor `t + 1`); entry `b + 1` is block `b` (divisor
//! `(t + 1) * layers_per_block`). The same rule is documented on
//! [`crate::model::cpu_block_attn_res`].
//!
//! Weight layout is `[in, out]`, row-major, so `y[o] = sum_i x[i] * W[i*out+o]`.
//!
//! # Conventions taken from the inference model
//!
//! The equivalence test at the bottom of this file forces these to match
//! [`crate::model::cpu_block_attn_res::CpuBlockAttnResModel::forward`]:
//!
//! * `post_attn_norm` / `post_ffn_norm` are applied to each sub-layer output
//!   *before* the residual add (as the inference model does).
//! * Attention scores are not scaled by `1/sqrt(head_dim)`: the per-head Q/K
//!   RMSNorm already fixes the scale, and the inference model uses `scale = 1`.
//! * V is RMS-normalised per head without a learned scale.
//! * `layer_scalar` multiplies the whole layer output once, after the FFN
//!   residual, exactly as the inference model does. The equivalence test uses a
//!   value other than 1.0 so a misplaced scalar cannot pass.

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

use crate::model::cpu_block_attn_res::{
    add_layer_prefix, block_index_of_layer, embedding_prefix, prefix_means,
};
use crate::model::halting::{halt_visit, ponder_loss, HaltingConfig, HaltingHead};
use crate::model::linear_attention::{self, AttentionKind, AttentionPattern, LinearAttentionCache};

/// Shape and numerical settings of the reference model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct F32Config {
    pub hidden: usize,
    /// Number of *stored* transformer layers. A looped model applies these
    /// weights `visits` times; the weights themselves are never copied.
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub max_seq: usize,
    pub rope_theta: f32,
    pub eps: f32,
    /// How many times to apply the stored layer stack. `1` is a plain dense
    /// transformer; greater values are looped (recurrent) depth.
    pub visits: usize,
    /// Experts per FFN block. `1` is dense; greater values route each token to
    /// exactly one expert through a f32 router.
    pub experts: usize,
    /// Share the token embedding as the LM head (one parameter tensor). Small
    /// and Nano are tied by design; the head is not duplicated for them.
    pub tie_embeddings: bool,
    /// Per-layer attention kind. [`AttentionPattern::Full`] is the default and
    /// leaves every existing checkpoint bit-identical; `Hybrid3To1` replaces
    /// three of every four full-attention layers with constant-state linear
    /// attention.
    pub attention: AttentionPattern,
}

impl F32Config {
    /// Total query/output width: `num_heads * head_dim`.
    pub fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    /// Total key/value width: `num_kv_heads * head_dim`.
    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    /// Exact scalar-parameter count of a model built from this config.
    ///
    /// This is the layout [`F32Model::tensors`] exposes, not an estimate:
    /// stored visits cost nothing (the weights are shared), every expert owns
    /// a full SwiGLU FFN, and a routed layer owns one `[hidden, experts]`
    /// router. The embedding and the LM head are counted once when tied.
    pub fn param_count(&self) -> usize {
        let h = self.hidden;
        let q_dim = self.q_dim();
        let kv_dim = self.kv_dim();
        let inter = self.intermediate;
        let experts = self.experts.max(1);
        let per_layer = 4 * h
            + 2 * self.head_dim
            + h * q_dim
            + 2 * h * kv_dim
            + q_dim * h
            + 3 * h * inter * experts
            + if experts > 1 { h * experts } else { 0 }
            + 1;
        let linear_per_layer = h * 2 * self.num_kv_heads;
        let embedding = if self.tie_embeddings {
            h * self.vocab
        } else {
            2 * h * self.vocab
        };
        let attention_extra = (0..self.num_layers)
            .filter(|&l| self.attention.is_linear(l))
            .count()
            * linear_per_layer;
        embedding + self.num_layers * per_layer + attention_extra + 2 * h
    }

    fn validate(&self) {
        assert!(self.hidden > 0, "hidden must be > 0");
        assert!(self.num_layers > 0, "num_layers must be > 0");
        assert!(self.num_heads > 0, "num_heads must be > 0");
        assert!(self.num_kv_heads > 0, "num_kv_heads must be > 0");
        assert!(
            self.head_dim > 0 && self.head_dim % 2 == 0,
            "head_dim must be even"
        );
        assert!(self.intermediate > 0, "intermediate must be > 0");
        assert!(self.visits > 0, "visits must be > 0");
        assert!(self.experts > 0, "experts must be > 0");
        assert!(
            self.num_heads % self.num_kv_heads == 0,
            "num_heads ({}) must be a multiple of num_kv_heads ({})",
            self.num_heads,
            self.num_kv_heads
        );
        assert!(self.vocab > 0, "vocab must be > 0");
        assert!(self.max_seq > 0, "max_seq must be > 0");
        assert!(self.eps > 0.0, "eps must be > 0");
    }
}

// ---------------------------------------------------------------------------
// Block AttnRes configuration
// ---------------------------------------------------------------------------

/// Block partitioning for the Block AttnRes mechanism.
///
/// Mirrors [`crate::model::cpu_block_attn_res::BlockConfig`] minus
/// `attn_res_proj`, which the inference model carries but never uses. The
/// trainable norm lives in [`F32Model::attn_res_norm`].
#[derive(Debug, Clone, PartialEq)]
pub struct F32BlockConfig {
    /// Number of blocks (2 in the reference test config).
    pub num_blocks: usize,
    /// Layers per block. A block summary's divisor is
    /// `(t + 1) * layers_per_block`, because the prefix sum runs over both
    /// positions and the block's layers.
    pub layers_per_block: usize,
    /// Layer indices that end a block. Empty means "plain transformer".
    pub boundary_layers: Vec<usize>,
}

impl F32BlockConfig {
    /// No block boundaries: the model behaves exactly like the plain
    /// pre-norm transformer.
    pub fn plain() -> Self {
        Self {
            num_blocks: 0,
            layers_per_block: 0,
            boundary_layers: Vec::new(),
        }
    }

    /// True when `layer` ends a block.
    pub fn is_boundary(&self, layer: usize) -> bool {
        self.boundary_layers.contains(&layer)
    }

    /// Boundaries must end each block, because the forward divides the
    /// accumulated sum by exactly `layers_per_block`.
    fn validate(&self, num_layers: usize) {
        if self.boundary_layers.is_empty() {
            return;
        }
        assert!(
            self.layers_per_block > 0,
            "layers_per_block must be > 0 when boundary_layers is non-empty"
        );
        assert!(
            self.num_blocks >= self.boundary_layers.len(),
            "num_blocks ({}) must cover every boundary ({})",
            self.num_blocks,
            self.boundary_layers.len()
        );
        for (j, &b) in self.boundary_layers.iter().enumerate() {
            assert!(
                b < num_layers,
                "boundary layer {} outside num_layers {}",
                b,
                num_layers
            );
            assert_eq!(
                b,
                (j + 1) * self.layers_per_block - 1,
                "boundary {} must be the last layer of block {} (index {})",
                b,
                j,
                (j + 1) * self.layers_per_block - 1
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

/// One SwiGLU expert: the three projections a dense FFN has.
#[derive(Debug, Clone)]
pub struct ExpertParams {
    pub gate: Vec<f32>, // [hidden, intermediate]
    pub up: Vec<f32>,   // [hidden, intermediate]
    pub down: Vec<f32>, // [intermediate, hidden]
}

/// All f32 parameters of one transformer layer.
#[derive(Debug, Clone)]
pub struct LayerParams {
    pub attn_norm_w: Vec<f32>,      // [hidden]
    pub q: Vec<f32>,                // [hidden, q_dim]
    pub k: Vec<f32>,                // [hidden, kv_dim]
    pub v: Vec<f32>,                // [hidden, kv_dim]
    pub q_norm_w: Vec<f32>,         // [head_dim]
    pub k_norm_w: Vec<f32>,         // [head_dim]
    pub o: Vec<f32>,                // [q_dim, hidden]
    pub post_attn_norm_w: Vec<f32>, // [hidden]
    pub pre_ffn_norm_w: Vec<f32>,   // [hidden]
    /// Expert 0's SwiGLU. Expert 0 keeps the historical `gate`/`up`/`down`
    /// tensor names so a dense checkpoint stays readable.
    pub gate: Vec<f32>, // [hidden, intermediate]
    pub up: Vec<f32>,               // [hidden, intermediate]
    pub down: Vec<f32>,             // [intermediate, hidden]
    /// Experts 1..`experts`. Empty when the layer is dense.
    pub extra_experts: Vec<ExpertParams>,
    /// Router `[hidden, experts]`, f32 in every precision. Empty when dense.
    pub router: Vec<f32>,
    pub post_ffn_norm_w: Vec<f32>, // [hidden]
    pub layer_scalar: f32,
    /// Attention kind for this layer.
    pub attention_kind: AttentionKind,
    /// Linear-attention gates `[hidden, 2 * num_kv_heads]` (`alpha`, `beta`).
    /// Empty on a full-attention layer.
    pub linear_gate: Vec<f32>,
}

impl LayerParams {
    /// Number of experts in this FFN block.
    pub fn expert_count(&self) -> usize {
        1 + self.extra_experts.len()
    }

    /// Expert `index` (0 is the historical dense FFN).
    pub fn expert(&self, index: usize) -> (&[f32], &[f32], &[f32]) {
        if index == 0 {
            (&self.gate, &self.up, &self.down)
        } else {
            let e = &self.extra_experts[index - 1];
            (&e.gate, &e.up, &e.down)
        }
    }
}

/// The reference model: an embedding table, a stack of layers, a final norm
/// and a language-model head (shared with the embedding when tied).
#[derive(Debug, Clone)]
pub struct F32Model {
    pub config: F32Config,
    pub block_config: F32BlockConfig,
    pub embed: Vec<f32>, // [vocab, hidden]
    pub layers: Vec<LayerParams>,
    pub final_norm_w: Vec<f32>, // [hidden]
    /// `[hidden, vocab]`, or empty when [`F32Config::tie_embeddings`] is set.
    pub lm_head: Vec<f32>,
    /// Inter-block attention norm, trainable even in the plain config (where
    /// it is unused and receives zero gradient).
    pub attn_res_norm: Vec<f32>, // [hidden]
    /// RiRoPE position reindexing (arXiv 2611.37952). `None` keeps the
    /// historical absolute-position RoPE, bit-identical to before.
    pub rope_reindex: Option<crate::training::rirope::RopeReindexSpec>,
    /// Native multi-token-prediction module (DMTP, arXiv 2611.37561).
    /// `None` keeps the historical single-token head, bit-identical to
    /// before. Must be enabled *before* training starts: the MTP module is
    /// trained alongside the target model, and inference-time speculation
    /// over an untrained head degrades acceptance.
    pub mtp: Option<MtpParams>,
    /// Adaptive-depth halting (ACT + ponder penalty). `None` keeps the
    /// historical fixed-depth forward/backward bit-identical to before. Must
    /// be enabled before training starts; see [`F32Model::set_halting`].
    pub halting: Option<HaltingTrainParams>,
    /// Which layers loop and how. Empty keeps the historical whole-stack
    /// `config.visits` loop bit-identical to before. The trainer does not
    /// train grouped scopes yet: [`F32Model::forward`] refuses a non-empty
    /// list by name, so grouped checkpoints are inference-only until the
    /// trainer learns them. See `docs/loop-scope-config.md`.
    pub loop_groups: Vec<crate::model::cpu_block_attn_res::LoopGroup>,
}

/// Trainer-owned adaptive-depth halting: the halting rule and its linear head.
///
/// Kept out of [`F32Config`] because that struct is `Copy` and shared with
/// non-halting callers; the optimizer sees the head through
/// [`F32Model::tensors`] as `halting_head.weight` / `halting_head.bias`.
#[derive(Debug, Clone)]
pub struct HaltingTrainParams {
    pub config: HaltingConfig,
    pub head: HaltingHead,
}

/// Parameters of the native MTP module.
///
/// DeepSeek-V3-style single-module MTP: at position `t` the module takes
/// `concat(h_t, emb(t+1))`, RMSNorms it, projects `[2h] -> [h]`, and the
/// (tied or detached) head turns that into logits predicting token `t+2`.
/// Trained with an auxiliary cross-entropy of weight `loss_weight` added to
/// the main LM loss; at inference the same module proposes the first token
/// of a speculative block ([`F32Model::propose_mtp_token`]).
#[derive(Debug, Clone)]
pub struct MtpParams {
    /// RMSNorm weight over the concatenated `[2h]` input.
    pub norm_w: Vec<f32>,
    /// Projection `[2h, h]`, row-major `[in, out]` (same convention as the
    /// layer matrices).
    pub proj: Vec<f32>,
    /// Weight of the auxiliary MTP loss relative to the main LM loss.
    pub loss_weight: f32,
}

impl F32Model {
    /// Enable or disable RiRoPE-style native position reindexing.
    ///
    /// Must be set before training starts: the reindexing is *native*, so
    /// the model learns the phase geometry it will use at inference.
    /// Inference-only reindexing of an absolutely-trained model costs up to
    /// 21.2 RULER points at 256K context (the paper's finding).
    pub fn set_rope_reindex(&mut self, spec: Option<crate::training::rirope::RopeReindexSpec>) {
        self.rope_reindex = spec;
    }

    /// Enable the native MTP module (DMTP). Call before training starts.
    ///
    /// The module is initialised deterministically: norm weight 1, projection
    /// drawn from `SplitMix64(seed)` at `1/sqrt(fan_in)` scale. Training must
    /// use [`F32Model::backward_with_mtp`] with the auxiliary gradient from
    /// [`F32Model::mtp_loss_and_dlogits`], or the module receives no signal.
    pub fn set_mtp(&mut self, loss_weight: f32, seed: u64) {
        let h = self.config.hidden;
        let mut rng = SplitMix64::new(seed);
        let scale = 1.0 / ((2 * h) as f32).sqrt();
        let mut proj = vec![0.0; 2 * h * h];
        fill_uniform(&mut proj, scale, &mut rng);
        self.mtp = Some(MtpParams {
            norm_w: vec![1.0; 2 * h],
            proj,
            loss_weight,
        });
    }

    /// Enable adaptive-depth halting (ACT + ponder loss) with a deterministic
    /// random halting head.
    ///
    /// The head is `HaltingHead { weight: [hidden], bias: 0 }`, initialised
    /// from the same `SplitMix64` stream other random init uses at
    /// `0.1 / sqrt(hidden)` scale. Training must use
    /// [`F32Model::backward_with_halting`]; [`F32Model::backward`] refuses a
    /// halting-enabled model by name because it cannot scatter the blend
    /// gradient through visits or apply the ponder head gradient.
    ///
    /// Configuration (`HaltingConfig`) is consulted on every forward:
    /// `max_visits` caps the visit loop (`0` means the model's `visits`),
    /// `threshold`/`min_visits` drive [`halt_visit`], and `ponder_weight`
    /// scales the expected-visits penalty added in backward.
    ///
    /// # Oracle supervision (deliberately not implemented)
    ///
    /// RecurTrace (arXiv:2609.03379) also supervises the head with an oracle
    /// label: "visit v+1 still reduces the task loss". This trainer computes
    /// only the ACT end-task gradient plus the ponder penalty; it does not
    /// evaluate counterfactual depths, so it produces no oracle target and
    /// `ponder_loss` / `ponder_loss_and_head_grad` are called with
    /// `target_visits = None`. A head trained through this path can still
    /// collapse toward the `min_visits` floor; the oracle signal remains the
    /// documented missing piece.
    pub fn set_halting(&mut self, config: HaltingConfig, seed: u64) {
        let h = self.config.hidden;
        let mut rng = SplitMix64::new(seed);
        let mut weight = vec![0.0f32; h];
        fill_uniform(&mut weight, init_scale(h) * 0.1, &mut rng);
        self.halting = Some(HaltingTrainParams {
            config,
            head: HaltingHead { weight, bias: 0.0 },
        });
    }
}

impl F32Model {
    /// True when the LM head is the transposed embedding table.
    pub fn head_is_tied(&self) -> bool {
        self.config.tie_embeddings
    }
}

/// Deterministic PRNG (splitmix64). Used only for initialisation and for
/// picking indices in the gradient check, so no dependency is needed.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)` with 24 bits of precision.
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in `[-scale, scale]`.
    fn next_signed(&mut self, scale: f32) -> f32 {
        (self.next_f32() * 2.0 - 1.0) * scale
    }
}

fn fill_uniform(v: &mut [f32], scale: f32, rng: &mut SplitMix64) {
    for x in v.iter_mut() {
        *x = rng.next_signed(scale);
    }
}

/// `1 / sqrt(fan_in)`, the init scale used for every linear weight.
fn init_scale(fan_in: usize) -> f32 {
    1.0 / (fan_in as f32).sqrt()
}

impl F32Model {
    /// Deterministic `1/sqrt(fan_in)` initialisation. Norm weights start at 1,
    /// `layer_scalar` at 1. The same seed always produces the same model.
    ///
    /// This is the plain pre-norm transformer: no block boundaries.
    pub fn new_random(config: F32Config, seed: u64) -> Self {
        Self::new_random_with_blocks(config, F32BlockConfig::plain(), seed)
    }

    /// Same as [`Self::new_random`], with an explicit Block AttnRes layout.
    pub fn new_random_with_blocks(
        config: F32Config,
        block_config: F32BlockConfig,
        seed: u64,
    ) -> Self {
        config.validate();
        block_config.validate(config.num_layers);
        let mut rng = SplitMix64::new(seed);
        let h = config.hidden;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let inter = config.intermediate;

        let mut embed = vec![0.0; config.vocab * h];
        fill_uniform(&mut embed, init_scale(h), &mut rng);

        let mut layers = Vec::with_capacity(config.num_layers);
        for layer_idx in 0..config.num_layers {
            let attention_kind = config.attention.kind(layer_idx);
            let mut q = vec![0.0; h * q_dim];
            fill_uniform(&mut q, init_scale(h), &mut rng);
            let mut k = vec![0.0; h * kv_dim];
            fill_uniform(&mut k, init_scale(h), &mut rng);
            let mut v = vec![0.0; h * kv_dim];
            fill_uniform(&mut v, init_scale(h), &mut rng);
            let mut o = vec![0.0; q_dim * h];
            fill_uniform(&mut o, init_scale(q_dim), &mut rng);
            let mut gate = vec![0.0; h * inter];
            fill_uniform(&mut gate, init_scale(h), &mut rng);
            let mut up = vec![0.0; h * inter];
            fill_uniform(&mut up, init_scale(h), &mut rng);
            let mut down = vec![0.0; inter * h];
            fill_uniform(&mut down, init_scale(inter), &mut rng);

            // Experts 1.. are independent copies of the FFN shape, seeded
            // independently so they do not start symmetric.
            let mut extra_experts = Vec::with_capacity(config.experts.saturating_sub(1));
            for _ in 1..config.experts {
                let mut e_gate = vec![0.0; h * inter];
                fill_uniform(&mut e_gate, init_scale(h), &mut rng);
                let mut e_up = vec![0.0; h * inter];
                fill_uniform(&mut e_up, init_scale(h), &mut rng);
                let mut e_down = vec![0.0; inter * h];
                fill_uniform(&mut e_down, init_scale(inter), &mut rng);
                extra_experts.push(ExpertParams {
                    gate: e_gate,
                    up: e_up,
                    down: e_down,
                });
            }
            // The router is a f32 tensor even when the experts are ternary.
            let router = if config.experts > 1 {
                let mut r = vec![0.0; h * config.experts];
                fill_uniform(&mut r, init_scale(h), &mut rng);
                r
            } else {
                Vec::new()
            };

            // Full-attention layers must keep the historical parameter layout:
            // an empty gate tensor consumes no RNG and adds no parameter.
            let linear_gate = if attention_kind == AttentionKind::Linear {
                let mut g = vec![0.0; h * 2 * config.num_kv_heads];
                fill_uniform(&mut g, init_scale(h), &mut rng);
                g
            } else {
                Vec::new()
            };

            layers.push(LayerParams {
                attn_norm_w: vec![1.0; h],
                q,
                k,
                v,
                q_norm_w: vec![1.0; config.head_dim],
                k_norm_w: vec![1.0; config.head_dim],
                o,
                post_attn_norm_w: vec![1.0; h],
                pre_ffn_norm_w: vec![1.0; h],
                gate,
                up,
                down,
                extra_experts,
                router,
                post_ffn_norm_w: vec![1.0; h],
                layer_scalar: 1.0,
                attention_kind,
                linear_gate,
            });
        }

        let lm_head = if config.tie_embeddings {
            Vec::new()
        } else {
            let mut head = vec![0.0; h * config.vocab];
            fill_uniform(&mut head, init_scale(h), &mut rng);
            head
        };

        Self {
            config,
            block_config,
            embed,
            layers,
            final_norm_w: vec![1.0; h],
            lm_head,
            attn_res_norm: vec![1.0; h],
            rope_reindex: None,
            mtp: None,
            halting: None,
            loop_groups: Vec::new(),
        }
    }

    /// Number of scalar parameters, including `layer_scalar` and every norm.
    pub fn param_count(&self) -> usize {
        self.tensors().iter().map(|(_, t)| t.len()).sum()
    }

    /// Every parameter tensor in a stable order, as `(name, values)`.
    ///
    /// This is the single source of truth for the parameter layout: [`Adam`]
    /// and the gradient check both walk it, and [`Gradients::tensors`] returns
    /// the same order.
    pub fn tensors(&self) -> Vec<(String, &[f32])> {
        let mut out: Vec<(String, &[f32])> = Vec::new();
        out.push(("embed".to_string(), self.embed.as_slice()));
        for (l, lp) in self.layers.iter().enumerate() {
            let n = |suffix: &str| format!("layer{}.{}", l, suffix);
            out.push((n("attn_norm"), lp.attn_norm_w.as_slice()));
            out.push((n("q"), lp.q.as_slice()));
            out.push((n("k"), lp.k.as_slice()));
            out.push((n("v"), lp.v.as_slice()));
            out.push((n("q_norm"), lp.q_norm_w.as_slice()));
            out.push((n("k_norm"), lp.k_norm_w.as_slice()));
            out.push((n("o"), lp.o.as_slice()));
            if !lp.linear_gate.is_empty() {
                out.push((n("linear_gate"), lp.linear_gate.as_slice()));
            }
            out.push((n("post_attn_norm"), lp.post_attn_norm_w.as_slice()));
            out.push((n("pre_ffn_norm"), lp.pre_ffn_norm_w.as_slice()));
            out.push((n("gate"), lp.gate.as_slice()));
            out.push((n("up"), lp.up.as_slice()));
            out.push((n("down"), lp.down.as_slice()));
            for (e, expert) in lp.extra_experts.iter().enumerate() {
                let en = |suffix: &str| format!("layer{}.expert{}.{}", l, e + 1, suffix);
                out.push((en("gate"), expert.gate.as_slice()));
                out.push((en("up"), expert.up.as_slice()));
                out.push((en("down"), expert.down.as_slice()));
            }
            if !lp.router.is_empty() {
                out.push((n("router"), lp.router.as_slice()));
            }
            out.push((n("post_ffn_norm"), lp.post_ffn_norm_w.as_slice()));
            out.push((n("layer_scalar"), std::slice::from_ref(&lp.layer_scalar)));
        }
        out.push(("final_norm".to_string(), self.final_norm_w.as_slice()));
        if !self.lm_head.is_empty() {
            out.push(("lm_head".to_string(), self.lm_head.as_slice()));
        }
        out.push(("attn_res_norm".to_string(), self.attn_res_norm.as_slice()));
        if let Some(mtp) = &self.mtp {
            out.push(("mtp.norm".to_string(), mtp.norm_w.as_slice()));
            out.push(("mtp.proj".to_string(), mtp.proj.as_slice()));
        }
        if let Some(halting) = &self.halting {
            out.push((
                "halting_head.weight".to_string(),
                halting.head.weight.as_slice(),
            ));
            out.push((
                "halting_head.bias".to_string(),
                std::slice::from_ref(&halting.head.bias),
            ));
        }
        out
    }

    /// Mutable view of every parameter tensor, in the same order as
    /// [`Self::tensors`].
    pub fn tensors_mut(&mut self) -> Vec<(String, &mut [f32])> {
        let mut out: Vec<(String, &mut [f32])> = Vec::new();
        out.push(("embed".to_string(), self.embed.as_mut_slice()));
        for (l, lp) in self.layers.iter_mut().enumerate() {
            let n = |suffix: &str| format!("layer{}.{}", l, suffix);
            out.push((n("attn_norm"), lp.attn_norm_w.as_mut_slice()));
            out.push((n("q"), lp.q.as_mut_slice()));
            out.push((n("k"), lp.k.as_mut_slice()));
            out.push((n("v"), lp.v.as_mut_slice()));
            out.push((n("q_norm"), lp.q_norm_w.as_mut_slice()));
            out.push((n("k_norm"), lp.k_norm_w.as_mut_slice()));
            out.push((n("o"), lp.o.as_mut_slice()));
            if !lp.linear_gate.is_empty() {
                out.push((n("linear_gate"), lp.linear_gate.as_mut_slice()));
            }
            out.push((n("post_attn_norm"), lp.post_attn_norm_w.as_mut_slice()));
            out.push((n("pre_ffn_norm"), lp.pre_ffn_norm_w.as_mut_slice()));
            out.push((n("gate"), lp.gate.as_mut_slice()));
            out.push((n("up"), lp.up.as_mut_slice()));
            out.push((n("down"), lp.down.as_mut_slice()));
            for (e, expert) in lp.extra_experts.iter_mut().enumerate() {
                let en = |suffix: &str| format!("layer{}.expert{}.{}", l, e + 1, suffix);
                out.push((en("gate"), expert.gate.as_mut_slice()));
                out.push((en("up"), expert.up.as_mut_slice()));
                out.push((en("down"), expert.down.as_mut_slice()));
            }
            if !lp.router.is_empty() {
                out.push((n("router"), lp.router.as_mut_slice()));
            }
            out.push((n("post_ffn_norm"), lp.post_ffn_norm_w.as_mut_slice()));
            out.push((
                n("layer_scalar"),
                std::slice::from_mut(&mut lp.layer_scalar),
            ));
        }
        out.push(("final_norm".to_string(), self.final_norm_w.as_mut_slice()));
        if !self.lm_head.is_empty() {
            out.push(("lm_head".to_string(), self.lm_head.as_mut_slice()));
        }
        out.push((
            "attn_res_norm".to_string(),
            self.attn_res_norm.as_mut_slice(),
        ));
        if let Some(mtp) = &mut self.mtp {
            out.push(("mtp.norm".to_string(), mtp.norm_w.as_mut_slice()));
            out.push(("mtp.proj".to_string(), mtp.proj.as_mut_slice()));
        }
        if let Some(halting) = &mut self.halting {
            out.push((
                "halting_head.weight".to_string(),
                halting.head.weight.as_mut_slice(),
            ));
            out.push((
                "halting_head.bias".to_string(),
                std::slice::from_mut(&mut halting.head.bias),
            ));
        }
        out
    }

    /// Read one element by `(tensor index, element index)` in the layout of
    /// [`Self::tensors`]. Used by the finite-difference gradient check.
    pub fn get_tensor_elem(&self, tensor: usize, index: usize) -> f32 {
        self.tensors()[tensor].1[index]
    }

    /// Write one element by `(tensor index, element index)`.
    pub fn set_tensor_elem(&mut self, tensor: usize, index: usize, value: f32) {
        let mut tensors = self.tensors_mut();
        tensors[tensor].1[index] = value;
    }

    // -----------------------------------------------------------------------
    // Forward
    // -----------------------------------------------------------------------

    /// Precompute RoPE cos/sin tables for positions `0..seq`.
    /// Returns two `[seq, head_dim/2]` tables.
    fn rope_tables(&self, seq: usize) -> (Vec<f32>, Vec<f32>) {
        let half = self.config.head_dim / 2;
        let mut cos = vec![0.0; seq * half];
        let mut sin = vec![0.0; seq * half];
        for t in 0..seq {
            let pos = t as f64;
            for i in 0..half {
                // Same convention as model::model_mapper::apply_rope.
                let freq = 1.0
                    / (self.config.rope_theta as f64)
                        .powf((2 * i) as f64 / self.config.head_dim as f64);
                let angle = pos * freq;
                cos[t * half + i] = angle.cos() as f32;
                sin[t * half + i] = angle.sin() as f32;
            }
        }
        (cos, sin)
    }

    /// Per-layer visit budget derived from [`Self::loop_groups`], using the
    /// same desugar as the inference model (`loop_group_budgets`).
    pub fn layer_budgets(&self) -> Vec<usize> {
        crate::model::cpu_block_attn_res::loop_group_budgets(
            &self.loop_groups,
            self.config.visits,
            self.config.num_layers,
        )
    }

    /// Full forward pass. Returns `logits [seq, vocab]` and a cache holding
    /// every activation the backward pass needs.
    pub fn forward(&self, tokens: &[u32]) -> (Vec<f32>, ForwardCache) {
        let cfg = &self.config;
        assert!(
            self.halting.is_none() || self.loop_groups.is_empty(),
            "the f32 trainer does not train halting together with loop groups; \n\
             disable halting or the loop scope (docs/loop-scope-config.md)"
        );
        let seq = tokens.len();
        assert!(seq > 0, "need at least one token");
        assert!(
            seq <= cfg.max_seq,
            "seq {} exceeds max_seq {}",
            seq,
            cfg.max_seq
        );
        for &tok in tokens {
            assert!(
                (tok as usize) < cfg.vocab,
                "token {} outside vocab {}",
                tok,
                cfg.vocab
            );
        }

        let h = cfg.hidden;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate;
        let heads = cfg.num_heads;
        let kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let eps = cfg.eps;

        let sqrt_h = (h as f32).sqrt();
        let mut x = vec![0.0; seq * h];
        for t in 0..seq {
            let tok = tokens[t] as usize;
            for i in 0..h {
                x[t * h + i] = self.embed[tok * h + i] * sqrt_h;
            }
        }
        let x_embed = x.clone();

        // Causal Block AttnRes state. `prefix_sums[e]` is `[seq, hidden]`: row
        // t is entry e's raw prefix sum over positions 0..=t. Entry 0 is the
        // initial embedding; entry b+1 is block b's layer outputs. The plain
        // path allocates nothing, so it stays bit-identical to before.
        let has_blocks = !self.block_config.boundary_layers.is_empty();
        let boundaries_cfg = &self.block_config.boundary_layers;
        let lpb = self.block_config.layers_per_block.max(1);
        let num_entries = boundaries_cfg.len() + 1;
        let mut prefix_sums: Vec<Vec<f32>> = if has_blocks {
            vec![vec![0.0f32; seq * h]; num_entries]
        } else {
            Vec::new()
        };
        if has_blocks {
            prefix_sums[0] = embedding_prefix(&x, seq, h);
        }
        let mut boundaries: Vec<BoundaryCache> = Vec::new();

        let (cos, sin) = self.rope_tables(seq);
        // RiRoPE: build the reindexing plan and position-indexed rotation
        // tables once per forward; backward reuses them from the cache.
        let (rope_plan, reindex_cos, reindex_sin) = match &self.rope_reindex {
            Some(spec) => {
                let plan = spec.plan(seq);
                let max_pos = plan
                    .query_positions()
                    .iter()
                    .map(|&p| p + 1)
                    .max()
                    .unwrap_or(seq)
                    .max(plan.max_key_rank() + 1)
                    .max(1);
                let positions: Vec<usize> = (0..max_pos).collect();
                let (rc, rs) = crate::training::rirope::rope_tables_at(
                    cfg.rope_theta as f64,
                    head_dim,
                    &positions,
                );
                (Some(plan), rc, rs)
            }
            None => (None, Vec::new(), Vec::new()),
        };
        let mut layer_caches = Vec::with_capacity(cfg.visits * cfg.num_layers);
        let experts = cfg.experts;

        // Adaptive-depth halting state. With `halting` disabled every
        // allocation below is empty and the loop is the historical fixed-depth
        // loop unchanged.
        let halting_active = self.halting.is_some();
        let visits = match &self.halting {
            Some(halting) => halting.config.effective_max_visits(cfg.visits),
            None => cfg.visits,
        };
        let (halt_threshold, halt_min_visits) = match &self.halting {
            Some(halting) => halting.config.normalized(visits),
            None => (1.0, 1),
        };
        let mut blend = if halting_active {
            vec![0.0f32; seq * h]
        } else {
            Vec::new()
        };
        let mut halt_remaining = if halting_active {
            vec![1.0f32; seq]
        } else {
            Vec::new()
        };
        let mut halt_at: Vec<Option<usize>> = if halting_active {
            vec![None; seq]
        } else {
            Vec::new()
        };
        let mut halt_weights: Vec<Vec<f32>> = if halting_active {
            vec![vec![0.0f32; visits]; seq]
        } else {
            Vec::new()
        };
        // Hidden state each visit's halting probability was read from:
        // `[visits, seq, hidden]`. Bounded by `visits * seq * hidden` f32s
        // (and zero when halting is off); backward needs it for the ponder
        // head gradient.
        let mut halt_hidden = if halting_active {
            vec![0.0f32; visits * seq * h]
        } else {
            Vec::new()
        };

        // Looped depth: the same stored layers are applied `visits` times.
        // Nothing is copied; `lp` is borrowed from `self.layers` on every visit.
        // With loop groups the per-layer budgets differ: the loop is
        // visit-major (all layers of visit 0, then visit 1, ...) and a layer
        // skips the visits beyond its budget. With empty groups every budget
        // is `visits`, so this is exactly `step % num_layers` order as before.
        let budgets = self.layer_budgets();
        let max_visits = budgets.iter().copied().max().unwrap_or(1);
        let mut flat_step = 0usize;
        'visit_round: for visit_round in 0..max_visits {
            for layer_index in 0..cfg.num_layers {
                if visit_round >= budgets[layer_index] {
                    continue;
                }
                let step = flat_step;
                flat_step += 1;
                let lp = &self.layers[layer_index];
                let x_in = x.clone();

                // --- attention block -------------------------------------------------
                let mut h_attn = vec![0.0; seq * h];
                rmsnorm_fwd(&x, &lp.attn_norm_w, eps, seq, h, &mut h_attn);

                let mut q_proj = vec![0.0; seq * q_dim];
                matmul(&h_attn, &lp.q, seq, h, q_dim, &mut q_proj);
                let mut k_proj = vec![0.0; seq * kv_dim];
                matmul(&h_attn, &lp.k, seq, h, kv_dim, &mut k_proj);
                let mut v_raw = vec![0.0; seq * kv_dim];
                matmul(&h_attn, &lp.v, seq, h, kv_dim, &mut v_raw);

                // Per-head V RMSNorm without a learned scale (inference model
                // convention: `per_head_rms_norm_no_scale`).
                let mut v = vec![0.0; seq * kv_dim];
                rmsnorm_no_scale_fwd(&v_raw, eps, seq * kv_heads, head_dim, &mut v);

                let mut q = vec![0.0; seq * q_dim];
                rmsnorm_fwd(&q_proj, &lp.q_norm_w, eps, seq * heads, head_dim, &mut q);
                let mut k = vec![0.0; seq * kv_dim];
                rmsnorm_fwd(&k_proj, &lp.k_norm_w, eps, seq * kv_heads, head_dim, &mut k);

                let mut attn_probs = Vec::new();
                let mut attn_concat = vec![0.0; seq * q_dim];
                let mut linear_cache: Option<LinearAttentionCache> = None;
                match lp.attention_kind {
                    AttentionKind::Full => {
                        if self.rope_reindex.is_some() {
                            // RiRoPE: per-query reindexed positions. The rotation
                            // happens inside the attention kernel, so q/k stay
                            // unrotated here.
                            let plan = rope_plan
                                .as_ref()
                                .expect("rope plan computed before layer loop");
                            attn_probs = vec![0.0; heads * seq * seq];
                            crate::training::rirope::attention_fwd_reindexed(
                                &q,
                                &k,
                                &v,
                                seq,
                                heads,
                                kv_heads,
                                head_dim,
                                plan,
                                &reindex_cos,
                                &reindex_sin,
                                &mut attn_probs,
                                &mut attn_concat,
                            );
                        } else {
                            apply_rope(&mut q, seq, heads, head_dim, &cos, &sin);
                            apply_rope(&mut k, seq, kv_heads, head_dim, &cos, &sin);

                            attn_probs = vec![0.0; heads * seq * seq];
                            attention_fwd(
                                &q,
                                &k,
                                &v,
                                seq,
                                heads,
                                kv_heads,
                                head_dim,
                                &mut attn_probs,
                                &mut attn_concat,
                            );
                        }
                    }
                    AttentionKind::Linear => {
                        // No RoPE: the constant state carries position through the
                        // recurrence, not through a rotation.
                        let gate_dim = 2 * kv_heads;
                        let mut linear_gate_pre = vec![0.0; seq * gate_dim];
                        matmul(
                            &h_attn,
                            &lp.linear_gate,
                            seq,
                            h,
                            gate_dim,
                            &mut linear_gate_pre,
                        );
                        let (out, cache) = linear_attention::forward(
                            &q,
                            &k,
                            &v,
                            &linear_gate_pre,
                            seq,
                            heads,
                            kv_heads,
                            head_dim,
                        );
                        attn_concat.copy_from_slice(&out);
                        linear_cache = Some(cache);
                    }
                }

                let mut attn_out = vec![0.0; seq * h];
                matmul(&attn_concat, &lp.o, seq, q_dim, h, &mut attn_out);
                let mut post_attn_normed = vec![0.0; seq * h];
                rmsnorm_fwd(
                    &attn_out,
                    &lp.post_attn_norm_w,
                    eps,
                    seq,
                    h,
                    &mut post_attn_normed,
                );

                let mut x_mid = vec![0.0; seq * h];
                for i in 0..seq * h {
                    x_mid[i] = x[i] + post_attn_normed[i];
                }

                // --- feed-forward block ----------------------------------------------
                let mut h_ffn = vec![0.0; seq * h];
                rmsnorm_fwd(&x_mid, &lp.pre_ffn_norm_w, eps, seq, h, &mut h_ffn);

                let mut gate_pre = vec![0.0; seq * inter];
                let mut up = vec![0.0; seq * inter];
                let mut act = vec![0.0; seq * inter];
                let mut ffn_out = vec![0.0; seq * h];
                let mut router_logits: Vec<f32> = Vec::new();
                let mut expert_probs: Vec<f32> = Vec::new();
                let mut selected_experts: Vec<u32> = Vec::new();
                let mut gate_scale: Vec<f32> = Vec::new();
                let mut expert_out: Vec<f32> = Vec::new();

                if experts == 1 {
                    // Dense: the historical path, unchanged.
                    matmul(&h_ffn, &lp.gate, seq, h, inter, &mut gate_pre);
                    matmul(&h_ffn, &lp.up, seq, h, inter, &mut up);
                    for i in 0..seq * inter {
                        act[i] = silu(gate_pre[i]) * up[i];
                    }
                    matmul(&act, &lp.down, seq, inter, h, &mut ffn_out);
                } else {
                    // Top-1 MoE. The router is a f32 `[hidden, experts]` tensor in
                    // every precision. Each token evaluates exactly one expert and
                    // its output is scaled by that expert's softmax probability, so
                    // the router receives a gradient.
                    router_logits = vec![0.0; seq * experts];
                    matmul(&h_ffn, &lp.router, seq, h, experts, &mut router_logits);
                    expert_probs = vec![0.0; seq * experts];
                    selected_experts = vec![0; seq];
                    gate_scale = vec![0.0; seq];
                    expert_out = vec![0.0; seq * h];

                    for t in 0..seq {
                        let row = &router_logits[t * experts..(t + 1) * experts];
                        let mut max = f32::NEG_INFINITY;
                        for &z in row {
                            if z > max {
                                max = z;
                            }
                        }
                        let mut sum = 0.0f32;
                        for &z in row {
                            sum += (z - max).exp();
                        }
                        let mut best = 0usize;
                        let mut best_p = -1.0f32;
                        for e in 0..experts {
                            let p = (row[e] - max).exp() / sum;
                            expert_probs[t * experts + e] = p;
                            if p > best_p {
                                best_p = p;
                                best = e;
                            }
                        }
                        selected_experts[t] = best as u32;
                        gate_scale[t] = best_p;

                        let (wg, wu, wd) = lp.expert(best);
                        let xr = &h_ffn[t * h..(t + 1) * h];
                        let gr = &mut gate_pre[t * inter..(t + 1) * inter];
                        let ur = &mut up[t * inter..(t + 1) * inter];
                        let ar = &mut act[t * inter..(t + 1) * inter];
                        matvec(xr, wg, h, inter, gr);
                        matvec(xr, wu, h, inter, ur);
                        for i in 0..inter {
                            ar[i] = silu(gr[i]) * ur[i];
                        }
                        let out = &mut ffn_out[t * h..(t + 1) * h];
                        matvec(ar, wd, inter, h, out);
                        expert_out[t * h..(t + 1) * h].copy_from_slice(out);
                        for o in 0..h {
                            out[o] *= best_p;
                        }
                    }
                }

                let mut post_ffn_normed = vec![0.0; seq * h];
                rmsnorm_fwd(
                    &ffn_out,
                    &lp.post_ffn_norm_w,
                    eps,
                    seq,
                    h,
                    &mut post_ffn_normed,
                );

                // `layer_scalar` multiplies the whole layer output once, matching
                // the inference model (which scales the full hidden state after the
                // FFN residual, not each sub-layer branch).
                let mut x_out = vec![0.0; seq * h];
                for i in 0..seq * h {
                    x_out[i] = (x_mid[i] + post_ffn_normed[i]) * lp.layer_scalar;
                }

                layer_caches.push(LayerCache {
                    x_in,
                    step,
                    visit: visit_round,
                    layer: layer_index,
                    h_attn,
                    q_proj,
                    k_proj,
                    q,
                    k,
                    v_raw,
                    v,
                    attn_probs,
                    attn_concat,
                    attn_out,
                    post_attn_normed,
                    x_mid,
                    h_ffn,
                    gate_pre,
                    up,
                    act,
                    ffn_out,
                    post_ffn_normed,
                    x_out: x_out.clone(),
                    router_logits,
                    expert_probs,
                    selected_experts,
                    gate_scale,
                    expert_out,
                    attention_kind: lp.attention_kind,
                    linear_cache,
                });

                x = x_out;

                // --- causal block summary + inter-block attention -------------------
                if has_blocks {
                    let bi = block_index_of_layer(boundaries_cfg, layer_index);
                    add_layer_prefix(&mut prefix_sums[bi + 1], &x, seq, h);

                    if self.block_config.is_boundary(layer_index) {
                        let means = prefix_means(&prefix_sums, bi + 1, seq, h, lpb);
                        let inter =
                            inter_block_attention_fwd(&x, &means, &self.attn_res_norm, seq, h, eps);
                        boundaries.push(BoundaryCache {
                            layer_idx: layer_index,
                            step_idx: step,
                            rep_index: bi + 1,
                            num_entries: bi + 2,
                            weights: inter.weights,
                            // Snapshot of the summaries this boundary actually
                            // used. Recomputing from `prefix_sums` in backward
                            // would read a later visit's accumulated entries.
                            means,
                        });
                        // Per-position attention output is added to that position.
                        for i in 0..seq * h {
                            x[i] += inter.output[i];
                        }
                    }
                }

                // --- adaptive halting after each complete visit ---------------------
                // Mirrors `CpuBlockAttnResModel::forward_with_halting`: a position
                // weighs this visit's output by its ACT weight and halts once the
                // rule says so; the blend feeds the final norm/LM head.
                if let Some(halting) = &self.halting {
                    if layer_index + 1 == cfg.num_layers {
                        let visit = step / cfg.num_layers;
                        let last_visit = visit + 1 == visits;
                        for t in 0..seq {
                            if halt_at[t].is_some() {
                                continue;
                            }
                            let row_start = t * h;
                            let p = halting.head.probability(&x[row_start..row_start + h]);
                            let (w, left, halted_now) = halt_visit(
                                p,
                                halt_remaining[t],
                                visit,
                                last_visit,
                                halt_min_visits,
                                halt_threshold,
                            );
                            for d in 0..h {
                                blend[row_start + d] += w * x[row_start + d];
                            }
                            halt_weights[t][visit] = w;
                            let h_off = (visit * seq + t) * h;
                            halt_hidden[h_off..h_off + h]
                                .copy_from_slice(&x[row_start..row_start + h]);
                            halt_remaining[t] = left;
                            if halted_now {
                                halt_at[t] = Some(visit);
                            }
                        }
                        if halt_at.iter().all(|at| at.is_some()) {
                            break 'visit_round;
                        }
                    }
                }
            }
        }

        if halting_active {
            x = blend;
        }

        let x_final_in = x.clone();
        let mut h_final = vec![0.0; seq * h];
        rmsnorm_fwd(&x, &self.final_norm_w, eps, seq, h, &mut h_final);

        // --- native MTP module (DMTP) -----------------------------------------
        // Row t consumes (h_t, emb(t+1)) and predicts token t+2, so rows run
        // 0..seq-2; every row has both an input embedding and a target.
        let mut mtp_concat = Vec::new();
        let mut mtp_hidden = Vec::new();
        let mut mtp_logits = Vec::new();
        if let Some(mtp) = &self.mtp {
            let rows = seq.saturating_sub(2);
            if rows > 0 {
                let two_h = 2 * h;
                mtp_concat = vec![0.0; rows * two_h];
                for t in 0..rows {
                    mtp_concat[t * two_h..t * two_h + h]
                        .copy_from_slice(&h_final[t * h..(t + 1) * h]);
                    let tok = tokens[t + 1] as usize;
                    mtp_concat[t * two_h + h..(t + 1) * two_h]
                        .copy_from_slice(&self.embed[tok * h..(tok + 1) * h]);
                }
                let mut normed = vec![0.0; rows * two_h];
                rmsnorm_fwd(&mtp_concat, &mtp.norm_w, eps, rows, two_h, &mut normed);
                mtp_hidden = vec![0.0; rows * h];
                matmul(&normed, &mtp.proj, rows, two_h, h, &mut mtp_hidden);
                mtp_logits = vec![0.0; rows * cfg.vocab];
                if cfg.tie_embeddings {
                    matmul_tied_head(
                        &mtp_hidden,
                        &self.embed,
                        rows,
                        h,
                        cfg.vocab,
                        &mut mtp_logits,
                    );
                } else {
                    matmul(
                        &mtp_hidden,
                        &self.lm_head,
                        rows,
                        h,
                        cfg.vocab,
                        &mut mtp_logits,
                    );
                }
            }
        }

        let mut logits = vec![0.0; seq * cfg.vocab];
        if cfg.tie_embeddings {
            // Tied head: logits = h_final @ embed^T. The embedding is stored
            // `[vocab, hidden]`, the head matmul wants `[hidden, vocab]`.
            matmul_tied_head(&h_final, &self.embed, seq, h, cfg.vocab, &mut logits);
        } else {
            matmul(&h_final, &self.lm_head, seq, h, cfg.vocab, &mut logits);
        }

        let cache = ForwardCache {
            seq,
            x_embed,
            layers: layer_caches,
            block_prefix: prefix_sums,
            boundaries,
            x_final_in,
            h_final,
            cos,
            sin,
            tokens: tokens.to_vec(),
            rope_plan: rope_plan.clone(),
            reindex_cos,
            reindex_sin,
            mtp_concat,
            mtp_hidden,
            mtp_logits,
            halting_weights: halt_weights,
            halting_hidden: halt_hidden,
            halting_halt_visit: halt_at,
        };
        (logits, cache)
    }

    /// Auxiliary MTP loss (DMTP) and its gradient w.r.t. the MTP logits.
    ///
    /// Returns `(loss_weight * mean_CE, d_mtp_logits)` where `d_mtp_logits`
    /// is already scaled by `loss_weight`. Pass it to
    /// [`F32Model::backward_with_mtp`] together with the main loss gradient.
    /// Returns `(0.0, vec![])` when the module is absent or the sequence is
    /// too short for any MTP row.
    pub fn mtp_loss_and_dlogits(
        &self,
        cache: &ForwardCache,
        tokens: &[u32],
        vocab: usize,
    ) -> (f32, Vec<f32>) {
        let mtp = match &self.mtp {
            Some(m) => m,
            None => return (0.0, Vec::new()),
        };
        let rows = cache.mtp_logits.len() / vocab;
        if rows == 0 {
            return (0.0, Vec::new());
        }
        assert!(tokens.len() >= rows + 2, "tokens too short for MTP rows");
        assert_eq!(
            cache.mtp_logits.len(),
            rows * vocab,
            "mtp_logits must be [rows, vocab]"
        );

        let mut d_logits = vec![0.0f32; rows * vocab];
        let mut loss = 0.0f32;
        let n = rows as f32;
        for t in 0..rows {
            let row = &cache.mtp_logits[t * vocab..(t + 1) * vocab];
            let target = tokens[t + 2] as usize;
            assert!(
                target < vocab,
                "target token {} outside vocab {}",
                target,
                vocab
            );
            let mut max = f32::NEG_INFINITY;
            for &z in row {
                if z > max {
                    max = z;
                }
            }
            let mut sum = 0.0f32;
            for &z in row {
                sum += (z - max).exp();
            }
            let lse = max + sum.ln();
            loss += lse - row[target];

            let drow = &mut d_logits[t * vocab..(t + 1) * vocab];
            for j in 0..vocab {
                drow[j] = (row[j] - lse).exp() / n;
            }
            drow[target] -= 1.0 / n;
        }

        let w = mtp.loss_weight;
        for x in d_logits.iter_mut() {
            *x *= w;
        }
        (loss / n * w, d_logits)
    }

    /// Propose the token *after* `next_token`, given the last hidden state.
    ///
    /// Inference-side use (DMTP): feed the proposal to the block drafter as
    /// the first speculative token. `h_last` is `[hidden]` (the final hidden
    /// state at the current position), `next_token` is the token just
    /// produced. Returns `[vocab]` logits.
    pub fn propose_mtp_token(&self, h_last: &[f32], next_token: u32) -> Vec<f32> {
        let mtp = self
            .mtp
            .as_ref()
            .expect("MTP module required for MTP proposal");
        let h = self.config.hidden;
        let vocab = self.config.vocab;
        assert_eq!(h_last.len(), h, "h_last must be [hidden]");
        let tok = next_token as usize;
        assert!(tok < vocab, "token {} outside vocab {}", tok, vocab);
        let mut concat = vec![0.0; 2 * h];
        concat[..h].copy_from_slice(h_last);
        concat[h..].copy_from_slice(&self.embed[tok * h..(tok + 1) * h]);
        let mut normed = vec![0.0; 2 * h];
        rmsnorm_fwd(&concat, &mtp.norm_w, self.config.eps, 1, 2 * h, &mut normed);
        let mut hidden = vec![0.0; h];
        matmul(&normed, &mtp.proj, 1, 2 * h, h, &mut hidden);
        let mut logits = vec![0.0; vocab];
        if self.config.tie_embeddings {
            matmul_tied_head(&hidden, &self.embed, 1, h, vocab, &mut logits);
        } else {
            matmul(&hidden, &self.lm_head, 1, h, vocab, &mut logits);
        }
        logits
    }

    // -----------------------------------------------------------------------
    // Loss
    // -----------------------------------------------------------------------

    /// Cross-entropy over the `seq - 1` next-token positions, with a
    /// numerically stable log-softmax. `logits[t]` predicts `tokens[t + 1]`.
    ///
    /// Returns `(mean_loss, d_logits)` where `d_logits` has the same shape as
    /// `logits`; the last position receives zero gradient.
    pub fn cross_entropy(logits: &[f32], tokens: &[u32], vocab: usize) -> (f32, Vec<f32>) {
        let seq = tokens.len();
        assert!(vocab > 0, "vocab must be > 0");
        assert_eq!(logits.len(), seq * vocab, "logits must be [seq, vocab]");
        let mut d_logits = vec![0.0f32; seq * vocab];
        if seq < 2 {
            return (0.0, d_logits);
        }
        let n = (seq - 1) as f32;
        let mut loss = 0.0f32;

        for t in 0..seq - 1 {
            let row = &logits[t * vocab..(t + 1) * vocab];
            let target = tokens[t + 1] as usize;
            assert!(
                target < vocab,
                "target token {} outside vocab {}",
                target,
                vocab
            );

            let mut max = f32::NEG_INFINITY;
            for &z in row {
                if z > max {
                    max = z;
                }
            }
            let mut sum = 0.0f32;
            for &z in row {
                sum += (z - max).exp();
            }
            let lse = max + sum.ln();
            loss += lse - row[target];

            let drow = &mut d_logits[t * vocab..(t + 1) * vocab];
            for j in 0..vocab {
                drow[j] = (row[j] - lse).exp() / n;
            }
            drow[target] -= 1.0 / n;
        }

        (loss / n, d_logits)
    }

    // -----------------------------------------------------------------------
    // Backward
    // -----------------------------------------------------------------------

    /// Backward pass. Given the cache from [`Self::forward`] and `d_logits`
    /// (the gradient of the loss with respect to the logits), returns the
    /// gradient of every parameter.
    pub fn backward(&self, cache: &ForwardCache, d_logits: &[f32]) -> Gradients {
        assert!(
            self.halting.is_none(),
            "F32Model::backward cannot train a halting-enabled model; use F32Model::backward_with_halting"
        );
        self.backward_inner(cache, d_logits, None, false)
    }

    /// Backward pass with adaptive-depth halting active.
    ///
    /// Scatters the LM-head gradient `dL/dblend` through every visit's output
    /// with that token's ACT weight (from [`ForwardCache::halting_weights`])
    /// and adds the ponder-loss gradient into `halting_head_weight` /
    /// `halting_head_bias` from the cached halting hidden states: the end-task
    /// gradient through the blend weights plus `ponder_weight * d(ponder)/dp`
    /// from [`ponder_loss`]. `target_visits` is `None` (plain expected-visits
    /// penalty); oracle supervision is not implemented.
    pub fn backward_with_halting(&self, cache: &ForwardCache, d_logits: &[f32]) -> Gradients {
        assert!(
            self.halting.is_some(),
            "F32Model::backward_with_halting requires halting to be enabled"
        );
        self.backward_inner(cache, d_logits, None, true)
    }

    /// Backward pass with the DMTP auxiliary head active.
    ///
    /// `d_mtp` is the gradient of the auxiliary MTP loss w.r.t. the MTP
    /// logits, as returned by [`F32Model::mtp_loss_and_dlogits`] (already
    /// scaled by `loss_weight`). The MTP gradient flows into the hidden
    /// states, the head, and the embedding lookup.
    pub fn backward_with_mtp(
        &self,
        cache: &ForwardCache,
        d_logits: &[f32],
        d_mtp: &[f32],
    ) -> Gradients {
        assert!(
            self.mtp.is_some(),
            "backward_with_mtp requires an MTP module"
        );
        assert!(
            self.halting.is_none(),
            "backward_with_mtp does not combine with adaptive halting; halting and MTP are trained separately"
        );
        self.backward_inner(cache, d_logits, Some(d_mtp), false)
    }

    fn backward_inner(
        &self,
        cache: &ForwardCache,
        d_logits: &[f32],
        d_mtp: Option<&[f32]>,
        with_halting: bool,
    ) -> Gradients {
        let cfg = &self.config;
        let seq = cache.seq;
        let h = cfg.hidden;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate;
        let heads = cfg.num_heads;
        let kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let eps = cfg.eps;
        let vocab = cfg.vocab;
        let experts = cfg.experts;
        let steps = cache.layers.len();
        let budgets = self.layer_budgets();
        let total_budget: usize = budgets.iter().sum();
        if with_halting {
            assert_eq!(
                steps % cfg.num_layers,
                0,
                "halting cache must contain a whole number of visits"
            );
            assert!(
                steps / cfg.num_layers <= cfg.visits.max(1),
                "halting cache has {} visits, more than config visits {}",
                steps / cfg.num_layers,
                cfg.visits
            );
        } else {
            // With empty loop groups the budget sum is exactly
            // `num_layers * visits`, the historical rectangular cache.
            assert_eq!(steps, total_budget);
        }
        // Flat start index of each visit round: entries are pushed
        // visit-major, so a visit's entries are contiguous. With empty loop
        // groups this is `visit * num_layers`, as before.
        let mut visit_starts = vec![0usize; steps];
        {
            let mut last_visit = usize::MAX;
            for (i, lc) in cache.layers.iter().enumerate() {
                if lc.visit != last_visit {
                    visit_starts[lc.visit] = i;
                    last_visit = lc.visit;
                }
            }
        }
        assert_eq!(d_logits.len(), seq * vocab);

        let mut grads = Gradients::zeros(cfg);

        // --- lm_head + final norm --------------------------------------------
        let mut dh_final = vec![0.0; seq * h];
        // Embedding gradient contributed by a tied LM head; added to the
        // token scatter below.
        let mut d_embed_head = if cfg.tie_embeddings {
            vec![0.0; cfg.vocab * h]
        } else {
            Vec::new()
        };
        if cfg.tie_embeddings {
            tied_head_bwd_w(&cache.h_final, d_logits, &mut d_embed_head, seq, h, vocab);
            tied_head_bwd_x(d_logits, &self.embed, &mut dh_final, seq, h, vocab);
        } else {
            matmul_bwd_w(&cache.h_final, d_logits, &mut grads.lm_head, seq, h, vocab);
            matmul_bwd_x(d_logits, &self.lm_head, &mut dh_final, seq, h, vocab);
        }

        // --- DMTP auxiliary head ----------------------------------------------
        // The MTP logits consume (h_t, emb(t+1)); their gradient flows into
        // dh_final (before the final-norm backward consumes it), the head, and
        // the embedding lookup of token t+1.
        if let (Some(d_mtp), Some(mtp)) = (d_mtp, &self.mtp) {
            let rows = cache.mtp_hidden.len() / h;
            assert_eq!(d_mtp.len(), rows * vocab, "d_mtp shape mismatch");
            let two_h = 2 * h;
            grads.mtp_norm_w = vec![0.0; two_h];
            grads.mtp_proj = vec![0.0; two_h * h];
            let mut d_m_h = vec![0.0; rows * h];
            if cfg.tie_embeddings {
                tied_head_bwd_w(&cache.mtp_hidden, d_mtp, &mut d_embed_head, rows, h, vocab);
                tied_head_bwd_x(d_mtp, &self.embed, &mut d_m_h, rows, h, vocab);
            } else {
                matmul_bwd_w(&cache.mtp_hidden, d_mtp, &mut grads.lm_head, rows, h, vocab);
                matmul_bwd_x(d_mtp, &self.lm_head, &mut d_m_h, rows, h, vocab);
            }
            // Chain: logits ← head(h), h = normed @ proj, normed = rmsnorm(concat).
            // Pull the hidden gradient back through proj first, then through
            // the norm.
            let mut d_normed = vec![0.0; rows * two_h];
            matmul_bwd_x(&d_m_h, &mtp.proj, &mut d_normed, rows, two_h, h);
            let mut d_concat = vec![0.0; rows * two_h];
            rmsnorm_bwd(
                &cache.mtp_concat,
                &mtp.norm_w,
                &d_normed,
                &mut grads.mtp_norm_w,
                &mut d_concat,
                rows,
                two_h,
                eps,
            );
            // `matmul_bwd_w` wants the matmul's *input* activation; recompute
            // the normed concat from the cached input (cheap, avoids caching
            // another [rows, 2h] tensor).
            let mut normed = vec![0.0; rows * two_h];
            rmsnorm_fwd(
                &cache.mtp_concat,
                &mtp.norm_w,
                eps,
                rows,
                two_h,
                &mut normed,
            );
            matmul_bwd_w(&normed, &d_m_h, &mut grads.mtp_proj, rows, two_h, h);
            // `d_concat` is already the gradient w.r.t. the concat input
            // `[h_t, emb(t+1)]`. The concat embedding is *not* sqrt_h-scaled
            // (the MTP module uses the raw lookup), so its gradient carries
            // no scale.
            for t in 0..rows {
                for i in 0..h {
                    dh_final[t * h + i] += d_concat[t * two_h + i];
                    let tok = cache.tokens[t + 1] as usize;
                    grads.embed[tok * h + i] += d_concat[t * two_h + h + i];
                }
            }
        }

        let mut dx = vec![0.0; seq * h];
        rmsnorm_bwd(
            &cache.x_final_in,
            &self.final_norm_w,
            &dh_final,
            &mut grads.final_norm_w,
            &mut dx,
            seq,
            h,
            eps,
        );

        // --- adaptive halting --------------------------------------------------
        // `dx` is `dL/dblend`. Scatter it through every visit's output with
        // the token's ACT weight during the layer loop below, and compute the
        // halting-head gradient (end-task path through the blend weights plus
        // the ponder expected-visits penalty).
        let actual_visits = steps / cfg.num_layers;
        let mut d_blend = if with_halting { dx.clone() } else { Vec::new() };
        let mut d_hidden_from_head = if with_halting {
            vec![0.0f32; actual_visits * seq * h]
        } else {
            Vec::new()
        };
        if with_halting {
            let halting = match &self.halting {
                Some(hp) => hp,
                None => {
                    // Guarded by `backward_with_halting`; keeps the library
                    // path free of `unwrap`/`expect`.
                    return grads;
                }
            };
            let ponder_weight = halting.config.ponder_weight;
            grads.halting_head_weight = vec![0.0; halting.head.weight.len()];
            grads.halting_head_bias = vec![0.0; 1];
            let planned_visits = cache
                .halting_weights
                .first()
                .map(|row| row.len())
                .unwrap_or(0);
            assert!(
                planned_visits >= actual_visits && actual_visits > 0,
                "halting cache has {actual_visits} visits but weight rows have {planned_visits}"
            );
            assert_eq!(cache.halting_weights.len(), seq);
            for t in 0..seq {
                assert_eq!(
                    cache.halting_weights[t].len(),
                    planned_visits,
                    "halting weight row length mismatch at token {t}"
                );
                let halted_v = match cache.halting_halt_visit.get(t).copied().flatten() {
                    Some(v) => v.min(actual_visits - 1),
                    None => actual_visits - 1,
                };
                let n = halted_v + 1;
                let mut r_before = vec![0.0f32; n];
                let mut p_visit = vec![0.0f32; n];
                let mut g_visit = vec![0.0f32; n];
                let mut r = 1.0f32;
                for v in 0..n {
                    r_before[v] = r;
                    let w = cache.halting_weights[t][v];
                    if v < halted_v && r > 0.0 {
                        p_visit[v] = (w / r).clamp(0.0, 1.0);
                    }
                    let h_off = (v * seq + t) * h;
                    let mut g = 0.0f32;
                    for i in 0..h {
                        g += d_blend[t * h + i] * cache.halting_hidden[h_off + i];
                    }
                    g_visit[v] = g;
                    r = (r - w).max(0.0);
                }
                let (_, d_ponder) = ponder_loss(&cache.halting_weights[t][..n], None);
                let mut d_p = vec![0.0f32; n];
                let mut dr_next = 0.0f32;
                for v in (0..n).rev() {
                    if v == halted_v {
                        // The halting visit takes the remainder, so its
                        // weight has zero derivative w.r.t. p_v.
                        d_p[v] = ponder_weight * d_ponder[v];
                        dr_next = g_visit[v];
                    } else {
                        let r_b = r_before[v];
                        d_p[v] = r_b * (g_visit[v] - dr_next) + ponder_weight * d_ponder[v];
                        dr_next = g_visit[v] * p_visit[v] + dr_next * (1.0 - p_visit[v]);
                    }
                }
                for v in 0..n {
                    let dp = d_p[v];
                    if dp == 0.0 {
                        continue;
                    }
                    let h_off = (v * seq + t) * h;
                    let hidden_v = &cache.halting_hidden[h_off..h_off + h];
                    let (dw, d_logit) = halting.head.backward(hidden_v, dp);
                    for (acc, g) in grads.halting_head_weight.iter_mut().zip(dw) {
                        *acc += g;
                    }
                    grads.halting_head_bias[0] += d_logit;
                    // The halting probability is read from x_v: carry the
                    // dL/dp * dp/dx_v term back into the visit output.
                    let out_off = (v * seq + t) * h;
                    for i in 0..h {
                        d_hidden_from_head[out_off + i] += d_logit * halting.head.weight[i];
                    }
                }
            }
        }

        // --- causal block summaries and inter-block attention ------------------
        //
        // Entry e's mean at position t is the prefix mean over 0..=t, so its
        // gradient flows into every position s <= t of every layer in the
        // block. `d_block_means[e]` is `[seq, hidden]` and accumulates the
        // per-position gradient of entry e's mean; `d_layer_extra[l]` receives
        // the suffix-summed result and is added to `dx` at layer `l`.
        let num_entries = cache.block_prefix.len();
        let mut d_block_means: Vec<Vec<f32>> = vec![vec![0.0f32; seq * h]; num_entries];
        let mut d_layer_extra: Vec<Vec<f32>> = vec![vec![0.0f32; seq * h]; steps];
        let lpb = self.block_config.layers_per_block.max(1);

        // --- layer applications, last to first ---------------------------------
        //
        // Every visit writes into the *same* `grads.layers[l]`, so a parameter
        // used ten times accumulates ten contributions instead of the last one
        // overwriting the previous. The layer and visit of each application
        // come from the cache entry, not from `step` arithmetic: with empty
        // loop groups they are `step % num_layers` and `step / num_layers`,
        // but grouped scopes run a subset of layers per visit.
        for step in (0..steps).rev() {
            let lc = &cache.layers[step];
            let l = lc.layer;
            let visit = lc.visit;
            // Adaptive halting: at each visit's last layer, the visit output
            // contributes to the blend with that token's ACT weight, and the
            // halting probability read from it contributes through the head.
            if with_halting && l + 1 == cfg.num_layers {
                for t in 0..seq {
                    let w = cache.halting_weights[t][visit];
                    let blend_base = t * h;
                    let head_base = (visit * seq + t) * h;
                    for i in 0..h {
                        dx[blend_base + i] +=
                            w * d_blend[blend_base + i] + d_hidden_from_head[head_base + i];
                    }
                }
            }
            // The boundary attention is processed *before* this block's layers,
            // because it consumes the gradient of the boundary layer's output.
            if let Some(bj) = cache.boundaries.iter().position(|b| b.step_idx == step) {
                let bc = &cache.boundaries[bj];
                let n = bc.num_entries;

                // Use the summaries this boundary saw in the forward pass.
                // `prefix_sums` is a running accumulator: a later visit or a
                // later block boundary has since added more to it, so
                // recomputing here would read a different vector.
                let means = &bc.means;
                let mut normed_reps = Vec::with_capacity(n);
                for rep in means {
                    let mut normed = vec![0.0f32; seq * h];
                    rmsnorm_fwd(rep, &self.attn_res_norm, eps, seq, h, &mut normed);
                    normed_reps.push(normed);
                }

                let mut d_query = vec![0.0f32; seq * h];
                inter_block_attention_bwd(
                    &cache.layers[step].x_out, // query per position
                    means,
                    &normed_reps,
                    &bc.weights,
                    &dx,
                    &self.attn_res_norm,
                    &mut grads.attn_res_norm,
                    &mut d_query,
                    &mut d_block_means[..n],
                    seq,
                    h,
                    eps,
                );
                // The query at each position is the boundary layer's output.
                for i in 0..seq * h {
                    dx[i] += d_query[i];
                }

                // The summary created here has now received every contribution:
                // boundaries that also use it were processed earlier in reverse.
                let mut d_block = vec![0.0f32; seq * h];
                propagate_mean_grad(
                    &d_block_means[bc.rep_index],
                    seq,
                    h,
                    lpb as f32,
                    &mut d_block,
                );
                let bi = bc.rep_index - 1;
                let first = bi * lpb;
                // A block summary accumulates over every application of the
                // block's layers. In a looped model `d_block_means` already
                // contains the gradient from every later visit's snapshot, so
                // this visit's applications receive the running total exactly
                // once; earlier visits receive it when their own boundary is
                // processed in reverse. The visit's entries are contiguous and
                // layer-ordered, so the block's applications are the entries
                // from the visit's first up to this boundary whose layer is in
                // the block. With empty loop groups that is exactly the flat
                // range `(visit * num_layers + first)..=step`.
                let visit_base = visit_starts[visit];
                for s2 in visit_base..=step {
                    if cache.layers[s2].layer < first {
                        continue;
                    }
                    for i in 0..seq * h {
                        d_layer_extra[s2][i] += d_block[i];
                    }
                }
            }

            // Gradient of this layer application's output through its block
            // summary.
            for i in 0..seq * h {
                dx[i] += d_layer_extra[step][i];
            }

            let lp = &self.layers[l];
            let lg = &mut grads.layers[l];

            // x_out = (x_mid + post_ffn_normed) * layer_scalar
            let mut d_pre_scalar = vec![0.0; seq * h];
            for i in 0..seq * h {
                d_pre_scalar[i] = dx[i] * lp.layer_scalar;
            }
            for i in 0..seq * h {
                lg.layer_scalar += dx[i] * (lc.x_mid[i] + lc.post_ffn_normed[i]);
            }

            let d_post_ffn = d_pre_scalar.clone();

            let mut d_ffn_out = vec![0.0; seq * h];
            rmsnorm_bwd(
                &lc.ffn_out,
                &lp.post_ffn_norm_w,
                &d_post_ffn,
                &mut lg.post_ffn_norm_w,
                &mut d_ffn_out,
                seq,
                h,
                eps,
            );

            // ffn_out = act @ Wd
            let mut d_h_ffn = vec![0.0; seq * h];
            if experts == 1 {
                let mut d_act = vec![0.0; seq * inter];
                matmul_bwd_w(&lc.act, &d_ffn_out, &mut lg.down, seq, inter, h);
                matmul_bwd_x(&d_ffn_out, &lp.down, &mut d_act, seq, inter, h);

                // act = silu(gate_pre) * up
                let mut d_gate_pre = vec![0.0; seq * inter];
                let mut d_up = vec![0.0; seq * inter];
                for i in 0..seq * inter {
                    let g = lc.gate_pre[i];
                    d_gate_pre[i] = d_act[i] * lc.up[i] * silu_grad(g);
                    d_up[i] = d_act[i] * silu(g);
                }

                let mut d_h_ffn_up = vec![0.0; seq * h];
                matmul_bwd_w(&lc.h_ffn, &d_gate_pre, &mut lg.gate, seq, h, inter);
                matmul_bwd_x(&d_gate_pre, &lp.gate, &mut d_h_ffn, seq, h, inter);
                matmul_bwd_w(&lc.h_ffn, &d_up, &mut lg.up, seq, h, inter);
                matmul_bwd_x(&d_up, &lp.up, &mut d_h_ffn_up, seq, h, inter);
                for i in 0..seq * h {
                    d_h_ffn[i] += d_h_ffn_up[i];
                }
            } else {
                // Top-1 routing. Only the selected expert is evaluated, so only
                // it receives expert-weight gradients; every unselected expert
                // stays in the parameter set with a zero gradient. The router
                // is trained through `p_selected`, whose gradient is
                // `p_s * (onehot(s) - p)`.
                let mut d_gate_scale = vec![0.0f32; seq];
                for t in 0..seq {
                    for o in 0..h {
                        d_gate_scale[t] += d_ffn_out[t * h + o] * lc.expert_out[t * h + o];
                    }
                }

                for e in 0..experts {
                    let rows: Vec<usize> = (0..seq)
                        .filter(|&t| lc.selected_experts[t] as usize == e)
                        .collect();
                    if rows.is_empty() {
                        continue;
                    }
                    let n = rows.len();
                    let mut h_g = vec![0.0; n * h];
                    let mut act_g = vec![0.0; n * inter];
                    let mut gate_g = vec![0.0; n * inter];
                    let mut up_g = vec![0.0; n * inter];
                    let mut dffn_g = vec![0.0; n * h];
                    for (r, &t) in rows.iter().enumerate() {
                        h_g[r * h..(r + 1) * h].copy_from_slice(&lc.h_ffn[t * h..(t + 1) * h]);
                        act_g[r * inter..(r + 1) * inter]
                            .copy_from_slice(&lc.act[t * inter..(t + 1) * inter]);
                        gate_g[r * inter..(r + 1) * inter]
                            .copy_from_slice(&lc.gate_pre[t * inter..(t + 1) * inter]);
                        up_g[r * inter..(r + 1) * inter]
                            .copy_from_slice(&lc.up[t * inter..(t + 1) * inter]);
                        dffn_g[r * h..(r + 1) * h].copy_from_slice(&d_ffn_out[t * h..(t + 1) * h]);
                    }
                    // The expert's output is scaled by `p_s`, so its own
                    // gradient carries the same scale.
                    let mut scaled = vec![0.0; n * h];
                    for (r, &t) in rows.iter().enumerate() {
                        let s = lc.gate_scale[t];
                        for o in 0..h {
                            scaled[r * h + o] = dffn_g[r * h + o] * s;
                        }
                    }
                    let (wg, wu, wd) = lp.expert(e);
                    let (dg, du, dd) = lg.expert_mut(e);
                    let mut d_act_g = vec![0.0; n * inter];
                    matmul_bwd_w(&act_g, &scaled, dd, n, inter, h);
                    matmul_bwd_x(&scaled, wd, &mut d_act_g, n, inter, h);

                    let mut d_gate_g = vec![0.0; n * inter];
                    let mut d_up_g = vec![0.0; n * inter];
                    for i in 0..n * inter {
                        let g = gate_g[i];
                        d_gate_g[i] = d_act_g[i] * up_g[i] * silu_grad(g);
                        d_up_g[i] = d_act_g[i] * silu(g);
                    }
                    let mut dh_g = vec![0.0; n * h];
                    let mut dh_g_up = vec![0.0; n * h];
                    matmul_bwd_w(&h_g, &d_gate_g, dg, n, h, inter);
                    matmul_bwd_x(&d_gate_g, wg, &mut dh_g, n, h, inter);
                    matmul_bwd_w(&h_g, &d_up_g, du, n, h, inter);
                    matmul_bwd_x(&d_up_g, wu, &mut dh_g_up, n, h, inter);
                    for (r, &t) in rows.iter().enumerate() {
                        for i in 0..h {
                            d_h_ffn[t * h + i] += dh_g[r * h + i] + dh_g_up[r * h + i];
                        }
                    }
                }

                // Router gradient. `d logit_j = p_s (1[j=s] - p_j) dL/dp_s`.
                let mut d_router_logits = vec![0.0f32; seq * experts];
                for t in 0..seq {
                    let s = lc.selected_experts[t] as usize;
                    let ps = lc.gate_scale[t];
                    let ds = d_gate_scale[t];
                    for j in 0..experts {
                        let p = lc.expert_probs[t * experts + j];
                        let delta = if j == s { 1.0 } else { 0.0 };
                        d_router_logits[t * experts + j] = ds * ps * (delta - p);
                    }
                    // The router input is `h_ffn`, so the logit gradient also
                    // flows back through the router matrix.
                    for i in 0..h {
                        let mut acc = 0.0f32;
                        for j in 0..experts {
                            acc += lp.router[i * experts + j] * d_router_logits[t * experts + j];
                        }
                        d_h_ffn[t * h + i] += acc;
                    }
                }
                matmul_bwd_w(&lc.h_ffn, &d_router_logits, &mut lg.router, seq, h, experts);
            }

            let mut d_x_mid = vec![0.0; seq * h];
            rmsnorm_bwd(
                &lc.x_mid,
                &lp.pre_ffn_norm_w,
                &d_h_ffn,
                &mut lg.pre_ffn_norm_w,
                &mut d_x_mid,
                seq,
                h,
                eps,
            );
            // Residual: x_out = (x_mid + ffn branch) * layer_scalar.
            for i in 0..seq * h {
                d_x_mid[i] += d_pre_scalar[i];
            }

            // x_mid = x_in + post_attn_normed (no scalar here; the scalar is
            // applied once at the end of the layer).
            let d_post_attn = d_x_mid.clone();

            let mut d_attn_out = vec![0.0; seq * h];
            rmsnorm_bwd(
                &lc.attn_out,
                &lp.post_attn_norm_w,
                &d_post_attn,
                &mut lg.post_attn_norm_w,
                &mut d_attn_out,
                seq,
                h,
                eps,
            );

            // attn_out = attn_concat @ Wo
            let mut d_attn_concat = vec![0.0; seq * q_dim];
            matmul_bwd_w(&lc.attn_concat, &d_attn_out, &mut lg.o, seq, q_dim, h);
            matmul_bwd_x(&d_attn_out, &lp.o, &mut d_attn_concat, seq, q_dim, h);

            // attention
            let mut dq = vec![0.0; seq * q_dim];
            let mut dk = vec![0.0; seq * kv_dim];
            let mut dv = vec![0.0; seq * kv_dim];
            let mut d_h_attn_gate: Option<Vec<f32>> = None;
            match lc.attention_kind {
                AttentionKind::Full => {
                    if let Some(plan) = &cache.rope_plan {
                        // RiRoPE backward: the rotations are transposed
                        // inside the kernel, so no separate undo step.
                        crate::training::rirope::attention_bwd_reindexed(
                            &d_attn_concat,
                            &lc.attn_probs,
                            &lc.q,
                            &lc.k,
                            &lc.v,
                            seq,
                            heads,
                            kv_heads,
                            head_dim,
                            plan,
                            &cache.reindex_cos,
                            &cache.reindex_sin,
                            &mut dq,
                            &mut dk,
                            &mut dv,
                        );
                    } else {
                        attention_bwd(
                            &d_attn_concat,
                            &lc.attn_probs,
                            &lc.q,
                            &lc.k,
                            &lc.v,
                            seq,
                            heads,
                            kv_heads,
                            head_dim,
                            &mut dq,
                            &mut dk,
                            &mut dv,
                        );

                        // undo RoPE
                        apply_rope_backward(&mut dq, seq, heads, head_dim, &cache.cos, &cache.sin);
                        apply_rope_backward(
                            &mut dk, seq, kv_heads, head_dim, &cache.cos, &cache.sin,
                        );
                    }
                }
                AttentionKind::Linear => {
                    let linear_cache = lc
                        .linear_cache
                        .as_ref()
                        .expect("linear layer cache must be present in backward");
                    let g = linear_attention::backward(
                        linear_cache,
                        &lc.q,
                        &lc.k,
                        &lc.v,
                        &d_attn_concat,
                    );
                    dq.copy_from_slice(&g.dq);
                    dk.copy_from_slice(&g.dk);
                    dv.copy_from_slice(&g.dv);

                    // gate = h_attn @ linear_gate
                    let gate_dim = 2 * kv_heads;
                    let mut d_h_gate = vec![0.0; seq * h];
                    matmul_bwd_w(
                        &lc.h_attn,
                        &g.dgate_pre,
                        &mut lg.linear_gate,
                        seq,
                        h,
                        gate_dim,
                    );
                    matmul_bwd_x(
                        &g.dgate_pre,
                        &lp.linear_gate,
                        &mut d_h_gate,
                        seq,
                        h,
                        gate_dim,
                    );
                    d_h_attn_gate = Some(d_h_gate);
                }
            }

            // undo per-head q/k norm
            let mut dq_proj = vec![0.0; seq * q_dim];
            rmsnorm_bwd(
                &lc.q_proj,
                &lp.q_norm_w,
                &dq,
                &mut lg.q_norm_w,
                &mut dq_proj,
                seq * heads,
                head_dim,
                eps,
            );
            let mut dk_proj = vec![0.0; seq * kv_dim];
            rmsnorm_bwd(
                &lc.k_proj,
                &lp.k_norm_w,
                &dk,
                &mut lg.k_norm_w,
                &mut dk_proj,
                seq * kv_heads,
                head_dim,
                eps,
            );

            // undo per-head V norm (no learned scale)
            let mut dv_raw = vec![0.0f32; seq * kv_dim];
            rmsnorm_no_scale_bwd(&lc.v_raw, &dv, &mut dv_raw, seq * kv_heads, head_dim, eps);

            // projections back to the normed input
            let mut d_h_attn = vec![0.0; seq * h];
            let mut d_h_attn_k = vec![0.0; seq * h];
            let mut d_h_attn_v = vec![0.0; seq * h];
            matmul_bwd_w(&lc.h_attn, &dq_proj, &mut lg.q, seq, h, q_dim);
            matmul_bwd_x(&dq_proj, &lp.q, &mut d_h_attn, seq, h, q_dim);
            matmul_bwd_w(&lc.h_attn, &dk_proj, &mut lg.k, seq, h, kv_dim);
            matmul_bwd_x(&dk_proj, &lp.k, &mut d_h_attn_k, seq, h, kv_dim);
            matmul_bwd_w(&lc.h_attn, &dv_raw, &mut lg.v, seq, h, kv_dim);
            matmul_bwd_x(&dv_raw, &lp.v, &mut d_h_attn_v, seq, h, kv_dim);
            for i in 0..seq * h {
                d_h_attn[i] += d_h_attn_k[i] + d_h_attn_v[i];
            }
            if let Some(d_gate) = d_h_attn_gate {
                for i in 0..seq * h {
                    d_h_attn[i] += d_gate[i];
                }
            }

            let mut d_x_in = vec![0.0; seq * h];
            rmsnorm_bwd(
                &lc.x_in,
                &lp.attn_norm_w,
                &d_h_attn,
                &mut lg.attn_norm_w,
                &mut d_x_in,
                seq,
                h,
                eps,
            );
            // Residual: x_mid = x_in + attn branch.
            for i in 0..seq * h {
                dx[i] = d_x_mid[i] + d_x_in[i];
            }
        }

        // --- embedding scatter-add -------------------------------------------
        // Entry 0's causal mean at position t is the prefix mean of the initial
        // embedding over 0..=t. Its gradient is suffix-summed back onto the
        // embedding of every position before scattering through `sqrt(h)`.
        if !cache.block_prefix.is_empty() {
            let mut d_embed_prefix = vec![0.0f32; seq * h];
            propagate_mean_grad(&d_block_means[0], seq, h, 1.0, &mut d_embed_prefix);
            for i in 0..seq * h {
                dx[i] += d_embed_prefix[i];
            }
        }

        let sqrt_h = (h as f32).sqrt();
        for t in 0..seq {
            let tok = cache.tokens[t] as usize;
            for i in 0..h {
                grads.embed[tok * h + i] += dx[t * h + i] * sqrt_h;
            }
        }
        if cfg.tie_embeddings {
            // The tied head is the transposed embedding, so its gradient is
            // accumulated into the same tensor after the lookup scatter.
            for (g, d) in grads.embed.iter_mut().zip(d_embed_head.iter()) {
                *g += *d;
            }
        }

        grads
    }
}

// ---------------------------------------------------------------------------
// Forward cache
// ---------------------------------------------------------------------------

/// Everything the backward pass needs from one layer.
#[derive(Debug, Clone)]
pub struct LayerCache {
    pub x_in: Vec<f32>, // [seq, hidden] layer input
    /// Flat index of this application in execution order. With empty loop
    /// groups this is `visit * num_layers + layer`; with grouped scopes the
    /// flat order is visit-major over the layers that actually run, so use
    /// [`Self::visit`] / [`Self::layer`] instead of deriving them from this.
    pub step: usize,
    /// Which visit round this application belongs to.
    pub visit: usize,
    /// Which stored layer this application ran.
    pub layer: usize,
    pub h_attn: Vec<f32>,           // [seq, hidden] rmsnorm(x, attn_norm)
    pub q_proj: Vec<f32>,           // [seq, q_dim] before per-head norm
    pub k_proj: Vec<f32>,           // [seq, kv_dim] before per-head norm
    pub q: Vec<f32>,                // [seq, q_dim] after norm + rope
    pub k: Vec<f32>,                // [seq, kv_dim] after norm + rope
    pub v_raw: Vec<f32>,            // [seq, kv_dim] before per-head V norm
    pub v: Vec<f32>,                // [seq, kv_dim] after per-head V norm
    pub attn_probs: Vec<f32>,       // [heads, seq, seq], causal, rows sum to 1
    pub attn_concat: Vec<f32>,      // [seq, q_dim] attention output
    pub attn_out: Vec<f32>,         // [seq, hidden] attn_concat @ Wo
    pub post_attn_normed: Vec<f32>, // [seq, hidden] rmsnorm(attn_out)
    pub x_mid: Vec<f32>,            // [seq, hidden] after attention residual
    pub h_ffn: Vec<f32>,            // [seq, hidden] rmsnorm(x_mid, pre_ffn_norm)
    pub gate_pre: Vec<f32>,         // [seq, intermediate] h_ffn @ Wg
    pub up: Vec<f32>,               // [seq, intermediate] h_ffn @ Wu
    pub act: Vec<f32>,              // [seq, intermediate] silu(gate) * up
    pub ffn_out: Vec<f32>,          // [seq, hidden] act @ Wd
    pub post_ffn_normed: Vec<f32>,  // [seq, hidden] rmsnorm(ffn_out)
    pub x_out: Vec<f32>,            // [seq, hidden] layer output
    // Top-1 MoE only; empty on a dense layer.
    pub router_logits: Vec<f32>,    // [seq, experts]
    pub expert_probs: Vec<f32>,     // [seq, experts], softmax of the logits
    pub selected_experts: Vec<u32>, // [seq]
    pub gate_scale: Vec<f32>,       // [seq] probability of the selected expert
    /// [seq, hidden] selected expert's output *before* gate scaling.
    pub expert_out: Vec<f32>,
    /// Which attention mechanism this application used.
    pub attention_kind: AttentionKind,
    /// Linear-attention state history and gates; `None` for full attention.
    pub linear_cache: Option<LinearAttentionCache>,
}

/// One inter-block attention site, cached for the backward pass.
#[derive(Debug, Clone)]
pub struct BoundaryCache {
    /// Stored layer index that ended this block.
    pub layer_idx: usize,
    /// Flat application index (`visit * num_layers + layer`) that ended it.
    pub step_idx: usize,
    /// Index of this block's summary in [`ForwardCache::block_prefix`]
    /// (`bi + 1`, where `bi` is the zero-based block index).
    pub rep_index: usize,
    /// Number of summaries used as keys (`rep_index + 1`).
    pub num_entries: usize,
    /// Softmax weights over the summaries, per position: `[seq, num_entries]`.
    pub weights: Vec<f32>,
    /// Causal means exactly as computed at this boundary: `[num_entries][seq, hidden]`.
    pub means: Vec<Vec<f32>>,
}

/// Full forward cache.
#[derive(Debug, Clone)]
pub struct ForwardCache {
    pub seq: usize,
    pub x_embed: Vec<f32>, // [seq, hidden] embed[token] * sqrt(hidden)
    pub layers: Vec<LayerCache>,
    /// Raw causal prefix sums, `[num_entries][seq, hidden]`. Entry 0 is the
    /// initial embedding; entry `b + 1` is block `b`'s layer outputs.
    pub block_prefix: Vec<Vec<f32>>,
    /// One entry per block boundary, in forward order.
    pub boundaries: Vec<BoundaryCache>,
    pub x_final_in: Vec<f32>, // [seq, hidden] input to final norm
    pub h_final: Vec<f32>,    // [seq, hidden] after final norm
    pub cos: Vec<f32>,        // [seq, head_dim/2]
    pub sin: Vec<f32>,        // [seq, head_dim/2]
    /// Token ids of the batch, kept so backward can scatter into `embed`.
    pub tokens: Vec<u32>,
    /// RiRoPE reindexing plan, when [`F32Model::set_rope_reindex`] is active.
    /// Backward reuses it so forward and backward see the same plan.
    pub rope_plan: Option<crate::training::rirope::ReindexPlan>,
    /// Position-value-indexed rotation tables for the reindexed path:
    /// `reindex_cos[pos * half + i]`. Empty when reindexing is off.
    pub reindex_cos: Vec<f32>,
    pub reindex_sin: Vec<f32>,
    /// MTP module activations (DMTP). Empty when the module is absent:
    /// `mtp_concat` `[rows, 2h]`, `mtp_hidden` `[rows, h]`, `mtp_logits`
    /// `[rows, vocab]`, where `rows = seq - 2`.
    pub mtp_concat: Vec<f32>,
    pub mtp_hidden: Vec<f32>,
    pub mtp_logits: Vec<f32>,
    /// Adaptive-halting ACT weights per token and visit: `weights[t][v]`.
    /// Empty when [`F32Model::halting`] is `None`.
    pub halting_weights: Vec<Vec<f32>>,
    /// Hidden state each visit's halting probability was read from:
    /// `[visits, seq, hidden]`. Empty when halting is off. Bounded by
    /// `visits * seq * hidden` f32s.
    pub halting_hidden: Vec<f32>,
    /// First visit index at which each token halted (`Some(v)`), or `None` if
    /// it never ran a halting step. Empty when halting is off.
    pub halting_halt_visit: Vec<Option<usize>>,
}

// ---------------------------------------------------------------------------
// Gradients
// ---------------------------------------------------------------------------

/// Gradients for one SwiGLU expert, mirroring [`ExpertParams`].
#[derive(Debug, Clone)]
pub struct ExpertGradients {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

/// Gradients for one layer, mirroring [`LayerParams`].
#[derive(Debug, Clone)]
pub struct LayerGradients {
    pub attn_norm_w: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub q_norm_w: Vec<f32>,
    pub k_norm_w: Vec<f32>,
    pub o: Vec<f32>,
    pub post_attn_norm_w: Vec<f32>,
    pub pre_ffn_norm_w: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub extra_experts: Vec<ExpertGradients>,
    pub router: Vec<f32>,
    pub post_ffn_norm_w: Vec<f32>,
    pub layer_scalar: f32,
    /// Linear-attention gate gradients. Empty on a full-attention layer.
    pub linear_gate: Vec<f32>,
}

impl LayerGradients {
    /// Gradient of expert `index` (0 is the historical dense FFN).
    pub fn expert_mut(&mut self, index: usize) -> (&mut [f32], &mut [f32], &mut [f32]) {
        if index == 0 {
            (&mut self.gate, &mut self.up, &mut self.down)
        } else {
            let e = &mut self.extra_experts[index - 1];
            (&mut e.gate, &mut e.up, &mut e.down)
        }
    }

    /// Add `scale * other` into `self`, in place. Used by the looped-gradient
    /// oracle to sum the per-visit copies of a stored layer.
    pub fn accumulate(&mut self, other: &LayerGradients, scale: f32) {
        fn add(dst: &mut [f32], src: &[f32], scale: f32) {
            assert_eq!(dst.len(), src.len(), "gradient length mismatch");
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                *d += scale * *s;
            }
        }
        add(&mut self.attn_norm_w, &other.attn_norm_w, scale);
        add(&mut self.q, &other.q, scale);
        add(&mut self.k, &other.k, scale);
        add(&mut self.v, &other.v, scale);
        add(&mut self.q_norm_w, &other.q_norm_w, scale);
        add(&mut self.k_norm_w, &other.k_norm_w, scale);
        add(&mut self.o, &other.o, scale);
        add(&mut self.post_attn_norm_w, &other.post_attn_norm_w, scale);
        add(&mut self.pre_ffn_norm_w, &other.pre_ffn_norm_w, scale);
        add(&mut self.gate, &other.gate, scale);
        add(&mut self.up, &other.up, scale);
        add(&mut self.down, &other.down, scale);
        for (de, se) in self
            .extra_experts
            .iter_mut()
            .zip(other.extra_experts.iter())
        {
            add(&mut de.gate, &se.gate, scale);
            add(&mut de.up, &se.up, scale);
            add(&mut de.down, &se.down, scale);
        }
        add(&mut self.router, &other.router, scale);
        add(&mut self.post_ffn_norm_w, &other.post_ffn_norm_w, scale);
        add(&mut self.linear_gate, &other.linear_gate, scale);
        self.layer_scalar += scale * other.layer_scalar;
    }

    /// Ordered view of this layer's gradient slices, for equality checks.
    pub fn values(&self) -> Vec<(&'static str, &[f32])> {
        let mut out = vec![
            ("attn_norm", self.attn_norm_w.as_slice()),
            ("q", self.q.as_slice()),
            ("k", self.k.as_slice()),
            ("v", self.v.as_slice()),
            ("q_norm", self.q_norm_w.as_slice()),
            ("k_norm", self.k_norm_w.as_slice()),
            ("o", self.o.as_slice()),
            ("post_attn_norm", self.post_attn_norm_w.as_slice()),
            ("pre_ffn_norm", self.pre_ffn_norm_w.as_slice()),
            ("gate", self.gate.as_slice()),
            ("up", self.up.as_slice()),
            ("down", self.down.as_slice()),
        ];
        for (e, g) in self.extra_experts.iter().enumerate() {
            let _ = e;
            out.push(("expert.gate", g.gate.as_slice()));
            out.push(("expert.up", g.up.as_slice()));
            out.push(("expert.down", g.down.as_slice()));
        }
        out.push(("router", self.router.as_slice()));
        if !self.linear_gate.is_empty() {
            out.push(("linear_gate", self.linear_gate.as_slice()));
        }
        out.push(("post_ffn_norm", self.post_ffn_norm_w.as_slice()));
        out.push(("layer_scalar", std::slice::from_ref(&self.layer_scalar)));
        out
    }
}

/// Gradients for every parameter of the model.
#[derive(Debug, Clone)]
pub struct Gradients {
    pub embed: Vec<f32>,
    pub layers: Vec<LayerGradients>,
    pub final_norm_w: Vec<f32>,
    pub lm_head: Vec<f32>,
    pub attn_res_norm: Vec<f32>,
    /// DMTP auxiliary head gradients. Empty when the module is absent;
    /// otherwise `mtp_norm_w` is `[2h]` and `mtp_proj` is `[2h, h]`.
    pub mtp_norm_w: Vec<f32>,
    pub mtp_proj: Vec<f32>,
    /// Adaptive-halting head gradients. Empty when the model has no halting
    /// module: `halting_head_weight` is `[hidden]` and `halting_head_bias` is
    /// the scalar bias (a one-element tensor).
    pub halting_head_weight: Vec<f32>,
    pub halting_head_bias: Vec<f32>,
}

impl Gradients {
    /// Zeroed gradients sized to the model's parameter layout.
    pub fn zeros(cfg: &F32Config) -> Self {
        let h = cfg.hidden;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate;
        let experts = cfg.experts.max(1);
        let layer = || LayerGradients {
            attn_norm_w: vec![0.0; h],
            q: vec![0.0; h * q_dim],
            k: vec![0.0; h * kv_dim],
            v: vec![0.0; h * kv_dim],
            q_norm_w: vec![0.0; cfg.head_dim],
            k_norm_w: vec![0.0; cfg.head_dim],
            o: vec![0.0; q_dim * h],
            post_attn_norm_w: vec![0.0; h],
            pre_ffn_norm_w: vec![0.0; h],
            gate: vec![0.0; h * inter],
            up: vec![0.0; h * inter],
            down: vec![0.0; inter * h],
            extra_experts: (1..experts)
                .map(|_| ExpertGradients {
                    gate: vec![0.0; h * inter],
                    up: vec![0.0; h * inter],
                    down: vec![0.0; inter * h],
                })
                .collect(),
            router: if experts > 1 {
                vec![0.0; h * experts]
            } else {
                Vec::new()
            },
            post_ffn_norm_w: vec![0.0; h],
            layer_scalar: 0.0,
            linear_gate: Vec::new(),
        };
        Self {
            embed: vec![0.0; cfg.vocab * h],
            layers: (0..cfg.num_layers)
                .map(|l| {
                    let mut g = layer();
                    if cfg.attention.is_linear(l) {
                        g.linear_gate = vec![0.0; h * 2 * cfg.num_kv_heads];
                    }
                    g
                })
                .collect(),
            final_norm_w: vec![0.0; h],
            lm_head: if cfg.tie_embeddings {
                Vec::new()
            } else {
                vec![0.0; h * cfg.vocab]
            },
            attn_res_norm: vec![0.0; h],
            mtp_norm_w: Vec::new(),
            mtp_proj: Vec::new(),
            halting_head_weight: Vec::new(),
            halting_head_bias: Vec::new(),
        }
    }

    /// Add `scale * other` into `self`, in place.
    ///
    /// The CLI trains on one window at a time (the reference forward has no
    /// batch axis), so a batch is expressed as an average of per-window
    /// gradients. The scale is applied here so the caller can divide once per
    /// window instead of copying the gradient struct.
    /// Allocate the MTP gradient buffers. The training loop calls this after
    /// `Gradients::zeros` when the model carries an MTP module, so the
    /// accumulator can receive MTP gradients (an empty buffer would silently
    /// drop them in `accumulate`).
    pub fn init_mtp(&mut self, hidden: usize) {
        if self.mtp_norm_w.is_empty() {
            self.mtp_norm_w = vec![0.0; 2 * hidden];
            self.mtp_proj = vec![0.0; 2 * hidden * hidden];
        }
    }

    /// Allocate the halting-head gradient buffers (see [`Self::init_mtp`]).
    pub fn init_halting(&mut self, hidden: usize) {
        if self.halting_head_weight.is_empty() {
            self.halting_head_weight = vec![0.0; hidden];
            self.halting_head_bias = vec![0.0; 1];
        }
    }

    pub fn accumulate(&mut self, other: &Gradients, scale: f32) {
        fn add(dst: &mut [f32], src: &[f32], scale: f32) {
            assert_eq!(dst.len(), src.len(), "gradient length mismatch");
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                *d += scale * *s;
            }
        }

        add(&mut self.embed, &other.embed, scale);
        assert_eq!(
            self.layers.len(),
            other.layers.len(),
            "gradient layer count mismatch"
        );
        for (dst, src) in self.layers.iter_mut().zip(other.layers.iter()) {
            add(&mut dst.attn_norm_w, &src.attn_norm_w, scale);
            add(&mut dst.q, &src.q, scale);
            add(&mut dst.k, &src.k, scale);
            add(&mut dst.v, &src.v, scale);
            add(&mut dst.q_norm_w, &src.q_norm_w, scale);
            add(&mut dst.k_norm_w, &src.k_norm_w, scale);
            add(&mut dst.o, &src.o, scale);
            add(&mut dst.post_attn_norm_w, &src.post_attn_norm_w, scale);
            add(&mut dst.pre_ffn_norm_w, &src.pre_ffn_norm_w, scale);
            add(&mut dst.gate, &src.gate, scale);
            add(&mut dst.up, &src.up, scale);
            add(&mut dst.down, &src.down, scale);
            assert_eq!(
                dst.extra_experts.len(),
                src.extra_experts.len(),
                "gradient expert count mismatch"
            );
            for (de, se) in dst.extra_experts.iter_mut().zip(src.extra_experts.iter()) {
                add(&mut de.gate, &se.gate, scale);
                add(&mut de.up, &se.up, scale);
                add(&mut de.down, &se.down, scale);
            }
            add(&mut dst.router, &src.router, scale);
            add(&mut dst.linear_gate, &src.linear_gate, scale);
            add(&mut dst.post_ffn_norm_w, &src.post_ffn_norm_w, scale);
            dst.layer_scalar += scale * src.layer_scalar;
        }
        add(&mut self.final_norm_w, &other.final_norm_w, scale);
        add(&mut self.lm_head, &other.lm_head, scale);
        add(&mut self.attn_res_norm, &other.attn_res_norm, scale);
        if !self.mtp_norm_w.is_empty() {
            assert!(
                !other.mtp_norm_w.is_empty(),
                "MTP gradient presence mismatch between accumulates"
            );
            add(&mut self.mtp_norm_w, &other.mtp_norm_w, scale);
            add(&mut self.mtp_proj, &other.mtp_proj, scale);
        }
        // Halting gradients are allocated lazily (the accumulator may have
        // started from `zeros(cfg)`, which knows no halting module).
        if !other.halting_head_weight.is_empty() {
            if self.halting_head_weight.is_empty() {
                self.halting_head_weight = vec![0.0; other.halting_head_weight.len()];
                self.halting_head_bias = vec![0.0; other.halting_head_bias.len()];
            }
            add(
                &mut self.halting_head_weight,
                &other.halting_head_weight,
                scale,
            );
            add(&mut self.halting_head_bias, &other.halting_head_bias, scale);
        }
    }

    /// Same order as [`F32Model::tensors`].
    pub fn tensors(&self) -> Vec<(String, &[f32])> {
        let mut out: Vec<(String, &[f32])> = Vec::new();
        out.push(("embed".to_string(), self.embed.as_slice()));
        for (l, lg) in self.layers.iter().enumerate() {
            let n = |suffix: &str| format!("layer{}.{}", l, suffix);
            out.push((n("attn_norm"), lg.attn_norm_w.as_slice()));
            out.push((n("q"), lg.q.as_slice()));
            out.push((n("k"), lg.k.as_slice()));
            out.push((n("v"), lg.v.as_slice()));
            out.push((n("q_norm"), lg.q_norm_w.as_slice()));
            out.push((n("k_norm"), lg.k_norm_w.as_slice()));
            out.push((n("o"), lg.o.as_slice()));
            if !lg.linear_gate.is_empty() {
                out.push((n("linear_gate"), lg.linear_gate.as_slice()));
            }
            out.push((n("post_attn_norm"), lg.post_attn_norm_w.as_slice()));
            out.push((n("pre_ffn_norm"), lg.pre_ffn_norm_w.as_slice()));
            out.push((n("gate"), lg.gate.as_slice()));
            out.push((n("up"), lg.up.as_slice()));
            out.push((n("down"), lg.down.as_slice()));
            for (e, expert) in lg.extra_experts.iter().enumerate() {
                let en = |suffix: &str| format!("layer{}.expert{}.{}", l, e + 1, suffix);
                out.push((en("gate"), expert.gate.as_slice()));
                out.push((en("up"), expert.up.as_slice()));
                out.push((en("down"), expert.down.as_slice()));
            }
            if !lg.router.is_empty() {
                out.push((n("router"), lg.router.as_slice()));
            }
            out.push((n("post_ffn_norm"), lg.post_ffn_norm_w.as_slice()));
            out.push((n("layer_scalar"), std::slice::from_ref(&lg.layer_scalar)));
        }
        out.push(("final_norm".to_string(), self.final_norm_w.as_slice()));
        if !self.lm_head.is_empty() {
            out.push(("lm_head".to_string(), self.lm_head.as_slice()));
        }
        out.push(("attn_res_norm".to_string(), self.attn_res_norm.as_slice()));
        if !self.mtp_norm_w.is_empty() {
            out.push(("mtp.norm".to_string(), self.mtp_norm_w.as_slice()));
            out.push(("mtp.proj".to_string(), self.mtp_proj.as_slice()));
        }
        if !self.halting_head_weight.is_empty() {
            out.push((
                "halting_head.weight".to_string(),
                self.halting_head_weight.as_slice(),
            ));
            out.push((
                "halting_head.bias".to_string(),
                self.halting_head_bias.as_slice(),
            ));
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Adam
// ---------------------------------------------------------------------------

/// Adam over the flattened parameter layout.
#[derive(Debug, Clone)]
pub struct Adam {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub t: u32,
}

impl Adam {
    pub fn new(model: &F32Model) -> Self {
        let n = model.param_count();
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }

    /// One in-place update of every parameter.
    pub fn step(
        &mut self,
        model: &mut F32Model,
        grads: &Gradients,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
    ) {
        self.t += 1;
        let bc1 = 1.0 - beta1.powi(self.t as i32);
        let bc2 = 1.0 - beta2.powi(self.t as i32);
        let mut off = 0usize;

        let params = model.tensors_mut();
        let grad_tensors = grads.tensors();
        assert_eq!(
            params.len(),
            grad_tensors.len(),
            "parameter/gradient tensor count mismatch"
        );

        for ((name, p), (gname, g)) in params.into_iter().zip(grad_tensors.into_iter()) {
            assert_eq!(name, gname, "parameter/gradient order mismatch");
            assert_eq!(
                p.len(),
                g.len(),
                "parameter/gradient length mismatch for {}",
                name
            );
            for i in 0..p.len() {
                let gi = g[i];
                let mi = &mut self.m[off + i];
                let vi = &mut self.v[off + i];
                *mi = beta1 * *mi + (1.0 - beta1) * gi;
                *vi = beta2 * *vi + (1.0 - beta2) * gi * gi;
                let m_hat = *mi / bc1;
                let v_hat = *vi / bc2;
                p[i] -= lr * m_hat / (v_hat.sqrt() + eps);
            }
            off += p.len();
        }
        assert_eq!(off, self.m.len(), "Adam state size mismatch");
    }
}

// ---------------------------------------------------------------------------
// Numeric primitives
// ---------------------------------------------------------------------------

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu_grad(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

struct CalibrationState {
    /// Weight data pointer → checkpoint tensor name.
    weights: std::collections::HashMap<usize, String>,
    /// Tensor name → sum of |input channel| over every calibrated row.
    sums: std::collections::HashMap<String, Vec<f64>>,
    /// Tensor name → number of rows accumulated.
    rows: std::collections::HashMap<String, usize>,
}

thread_local! {
    static CALIBRATION: std::cell::RefCell<Option<CalibrationState>> =
        std::cell::RefCell::new(None);
}

/// Record input activations for AWQ-lite calibration when a recorder is armed.
/// Called from every forward `matmul`; a no-op outside calibration.
fn calibration_note_input(w: &[f32], x: &[f32], rows: usize, in_dim: usize) {
    CALIBRATION.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(state) = guard.as_mut() else {
            return;
        };
        let Some(name) = state.weights.get(&(w.as_ptr() as usize)).cloned() else {
            return;
        };
        let sums = state
            .sums
            .entry(name.clone())
            .or_insert_with(|| vec![0.0f64; in_dim]);
        if sums.len() != in_dim {
            return;
        }
        for t in 0..rows {
            let row = &x[t * in_dim..(t + 1) * in_dim];
            for i in 0..in_dim {
                sums[i] += row[i].abs() as f64;
            }
        }
        *state.rows.entry(name).or_insert(0) += rows;
    });
}

/// Mean absolute input activation per input channel for every linear weight
/// that ran during a forward pass over `windows` (M3.2 AWQ-lite calibration).
///
/// Keys are the checkpoint tensor names from [`F32Model::tensors`] and each
/// vector has one entry per input channel (`in_dim`). Tensors never reached
/// by the calibration windows (for example inactive MoE experts) are omitted
/// and fall back to uniform saliency at export.
pub fn calibrate_activation_saliency(
    model: &F32Model,
    windows: &[Vec<u32>],
) -> std::collections::HashMap<String, Vec<f32>> {
    let mut weights = std::collections::HashMap::new();
    for (name, data) in model.tensors() {
        if !data.is_empty() {
            weights.insert(data.as_ptr() as usize, name);
        }
    }
    CALIBRATION.with(|cell| {
        *cell.borrow_mut() = Some(CalibrationState {
            weights,
            sums: std::collections::HashMap::new(),
            rows: std::collections::HashMap::new(),
        });
    });
    for window in windows {
        if !window.is_empty() {
            let _ = model.forward(window);
        }
    }
    let state = CALIBRATION.with(|cell| cell.borrow_mut().take());
    let Some(state) = state else {
        return std::collections::HashMap::new();
    };
    let rows_map = state.rows;
    state
        .sums
        .into_iter()
        .map(|(name, sums)| {
            let rows = rows_map.get(&name).copied().unwrap_or(1).max(1);
            let mean = sums.into_iter().map(|s| (s / rows as f64) as f32).collect();
            (name, mean)
        })
        .collect()
}

/// `y[t, o] = sum_i x[t, i] * w[i*out_dim + o]`.
fn matmul(x: &[f32], w: &[f32], rows: usize, in_dim: usize, out_dim: usize, y: &mut [f32]) {
    debug_assert_eq!(x.len(), rows * in_dim);
    debug_assert_eq!(w.len(), in_dim * out_dim);
    debug_assert_eq!(y.len(), rows * out_dim);
    calibration_note_input(w, x, rows, in_dim);
    for t in 0..rows {
        let xr = &x[t * in_dim..(t + 1) * in_dim];
        let yr = &mut y[t * out_dim..(t + 1) * out_dim];
        for o in 0..out_dim {
            yr[o] = 0.0;
        }
        for i in 0..in_dim {
            let xi = xr[i];
            if xi == 0.0 {
                continue;
            }
            let wr = &w[i * out_dim..(i + 1) * out_dim];
            for o in 0..out_dim {
                yr[o] += xi * wr[o];
            }
        }
    }
}

/// `y[o] = sum_i x[i] * w[i*out_dim + o]` for one vector.
fn matvec(x: &[f32], w: &[f32], in_dim: usize, out_dim: usize, y: &mut [f32]) {
    debug_assert_eq!(x.len(), in_dim);
    debug_assert_eq!(w.len(), in_dim * out_dim);
    debug_assert_eq!(y.len(), out_dim);
    for o in 0..out_dim {
        y[o] = 0.0;
    }
    for i in 0..in_dim {
        let xi = x[i];
        if xi == 0.0 {
            continue;
        }
        let wr = &w[i * out_dim..(i + 1) * out_dim];
        for o in 0..out_dim {
            y[o] += xi * wr[o];
        }
    }
}

/// `y[t, o] = sum_i x[t, i] * embed[o*hidden + i]` for a tied head.
fn matmul_tied_head(x: &[f32], embed: &[f32], rows: usize, h: usize, vocab: usize, y: &mut [f32]) {
    debug_assert_eq!(x.len(), rows * h);
    debug_assert_eq!(embed.len(), vocab * h);
    debug_assert_eq!(y.len(), rows * vocab);
    for t in 0..rows {
        let xr = &x[t * h..(t + 1) * h];
        let yr = &mut y[t * vocab..(t + 1) * vocab];
        for o in 0..vocab {
            let er = &embed[o * h..(o + 1) * h];
            let mut acc = 0.0f32;
            for i in 0..h {
                acc += xr[i] * er[i];
            }
            yr[o] = acc;
        }
    }
}

/// Gradient of a tied head: `dembed[o, i] += sum_t x[t, i] * dy[t, o]`.
fn tied_head_bwd_w(x: &[f32], dy: &[f32], dembed: &mut [f32], rows: usize, h: usize, vocab: usize) {
    for t in 0..rows {
        let xr = &x[t * h..(t + 1) * h];
        let dyr = &dy[t * vocab..(t + 1) * vocab];
        for o in 0..vocab {
            let er = &mut dembed[o * h..(o + 1) * h];
            for i in 0..h {
                er[i] += xr[i] * dyr[o];
            }
        }
    }
}

/// `dx[t, i] = sum_o dy[t, o] * embed[o, i]` for a tied head.
fn tied_head_bwd_x(dy: &[f32], embed: &[f32], dx: &mut [f32], rows: usize, h: usize, vocab: usize) {
    for t in 0..rows {
        let dyr = &dy[t * vocab..(t + 1) * vocab];
        let dxr = &mut dx[t * h..(t + 1) * h];
        for i in 0..h {
            dxr[i] = 0.0;
        }
        for o in 0..vocab {
            let er = &embed[o * h..(o + 1) * h];
            let g = dyr[o];
            for i in 0..h {
                dxr[i] += g * er[i];
            }
        }
    }
}

/// `dw[i, o] += sum_t x[t, i] * dy[t, o]`.
fn matmul_bwd_w(x: &[f32], dy: &[f32], dw: &mut [f32], rows: usize, in_dim: usize, out_dim: usize) {
    debug_assert_eq!(x.len(), rows * in_dim);
    debug_assert_eq!(dy.len(), rows * out_dim);
    debug_assert_eq!(dw.len(), in_dim * out_dim);
    for t in 0..rows {
        let xr = &x[t * in_dim..(t + 1) * in_dim];
        let dyr = &dy[t * out_dim..(t + 1) * out_dim];
        for i in 0..in_dim {
            let xi = xr[i];
            if xi == 0.0 {
                continue;
            }
            let dwr = &mut dw[i * out_dim..(i + 1) * out_dim];
            for o in 0..out_dim {
                dwr[o] += xi * dyr[o];
            }
        }
    }
}

/// `dx[t, i] = sum_o dy[t, o] * w[i*out_dim + o]` (overwrites `dx`).
fn matmul_bwd_x(dy: &[f32], w: &[f32], dx: &mut [f32], rows: usize, in_dim: usize, out_dim: usize) {
    debug_assert_eq!(dy.len(), rows * out_dim);
    debug_assert_eq!(w.len(), in_dim * out_dim);
    debug_assert_eq!(dx.len(), rows * in_dim);
    for t in 0..rows {
        let dyr = &dy[t * out_dim..(t + 1) * out_dim];
        let dxr = &mut dx[t * in_dim..(t + 1) * in_dim];
        for i in 0..in_dim {
            let wr = &w[i * out_dim..(i + 1) * out_dim];
            let mut acc = 0.0;
            for o in 0..out_dim {
                acc += dyr[o] * wr[o];
            }
            dxr[i] = acc;
        }
    }
}

/// RMSNorm forward over `rows` contiguous vectors of width `dim`.
fn rmsnorm_fwd(x: &[f32], w: &[f32], eps: f32, rows: usize, dim: usize, out: &mut [f32]) {
    debug_assert_eq!(x.len(), rows * dim);
    debug_assert_eq!(out.len(), rows * dim);
    debug_assert_eq!(w.len(), dim);
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let or = &mut out[r * dim..(r + 1) * dim];
        let mut ss = 0.0f32;
        for &v in xr {
            ss += v * v;
        }
        let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
        for i in 0..dim {
            or[i] = xr[i] * inv * w[i];
        }
    }
}

/// RMSNorm backward: fills `dw` (accumulated) and `dx` (overwritten).
///
/// `x` is the norm input, `dy` the gradient of the norm output.
pub(crate) fn rmsnorm_bwd(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    dw: &mut [f32],
    dx: &mut [f32],
    rows: usize,
    dim: usize,
    eps: f32,
) {
    debug_assert_eq!(x.len(), rows * dim);
    debug_assert_eq!(dy.len(), rows * dim);
    debug_assert_eq!(dx.len(), rows * dim);
    debug_assert_eq!(dw.len(), dim);
    let inv_dim = 1.0 / dim as f32;
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let dyr = &dy[r * dim..(r + 1) * dim];
        let dxr = &mut dx[r * dim..(r + 1) * dim];

        let mut ss = 0.0f32;
        for &v in xr {
            ss += v * v;
        }
        let inv = 1.0 / (ss * inv_dim + eps).sqrt();

        // d(xn) = dy * w, where xn = x * inv.
        let mut dxn_dot_x = 0.0f32;
        for i in 0..dim {
            let dxn = dyr[i] * w[i];
            dw[i] += dyr[i] * xr[i] * inv;
            dxn_dot_x += dxn * xr[i];
        }
        // dx_i = inv * dxn_i - inv^3 * x_i / dim * sum_j(dxn_j * x_j)
        let c = inv * inv * inv * dxn_dot_x * inv_dim;
        for i in 0..dim {
            let dxn = dyr[i] * w[i];
            dxr[i] = inv * dxn - c * xr[i];
        }
    }
}

/// Per-head RMSNorm forward without a learned scale (V normalisation).
fn rmsnorm_no_scale_fwd(x: &[f32], eps: f32, rows: usize, dim: usize, out: &mut [f32]) {
    debug_assert_eq!(x.len(), rows * dim);
    debug_assert_eq!(out.len(), rows * dim);
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let or = &mut out[r * dim..(r + 1) * dim];
        let mut ss = 0.0f32;
        for &v in xr {
            ss += v * v;
        }
        let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
        for i in 0..dim {
            or[i] = xr[i] * inv;
        }
    }
}

/// Backward of [`rmsnorm_no_scale_fwd`]. `dx` is overwritten.
pub(crate) fn rmsnorm_no_scale_bwd(
    x: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    rows: usize,
    dim: usize,
    eps: f32,
) {
    debug_assert_eq!(x.len(), rows * dim);
    debug_assert_eq!(dy.len(), rows * dim);
    debug_assert_eq!(dx.len(), rows * dim);
    let inv_dim = 1.0 / dim as f32;
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let dyr = &dy[r * dim..(r + 1) * dim];
        let dxr = &mut dx[r * dim..(r + 1) * dim];

        let mut ss = 0.0f32;
        for &v in xr {
            ss += v * v;
        }
        let inv = 1.0 / (ss * inv_dim + eps).sqrt();

        let mut dy_dot_x = 0.0f32;
        for i in 0..dim {
            dy_dot_x += dyr[i] * xr[i];
        }
        let c = inv * inv * inv * dy_dot_x * inv_dim;
        for i in 0..dim {
            dxr[i] = inv * dyr[i] - c * xr[i];
        }
    }
}

/// Forward result of one inter-block attention site.
pub(crate) struct InterBlockForward {
    /// Softmax weights per position: `[seq, n]`.
    pub(crate) weights: Vec<f32>,
    /// Per-position attention output: `[seq, hidden]`.
    pub(crate) output: Vec<f32>,
}

/// Inter-block attention, matching
/// [`crate::model::cpu_block_attn_res::CpuBlockAttnResModel::inter_block_attention`]:
///
/// ```text
/// query_t = hidden[t]
/// key_e_t = rmsnorm(block_means[e][t], attn_res_norm)
/// w_t     = softmax_e((query_t . key_e_t) / sqrt(hidden))
/// out_t   = sum_e w_t[e] * key_e_t
/// ```
///
/// `block_means[e]` is `[seq, hidden]` and already contains the causal prefix
/// mean for each position, so the keys are causal by construction.
pub(crate) fn inter_block_attention_fwd(
    hidden: &[f32],
    block_means: &[Vec<f32>],
    attn_res_norm: &[f32],
    seq: usize,
    hd: usize,
    eps: f32,
) -> InterBlockForward {
    let n = block_means.len();
    assert!(n > 0, "inter-block attention needs at least one summary");

    let mut normed_reps = Vec::with_capacity(n);
    for rep in block_means {
        let mut normed = vec![0.0f32; seq * hd];
        rmsnorm_fwd(rep, attn_res_norm, eps, seq, hd, &mut normed);
        normed_reps.push(normed);
    }

    let scale = 1.0 / (hd as f32).sqrt();
    let mut weights = vec![0.0f32; seq * n];
    let mut output = vec![0.0f32; seq * hd];

    for t in 0..seq {
        let query = &hidden[t * hd..(t + 1) * hd];

        // scores[e] = (query . key_e) / sqrt(hidden)
        let mut scores = vec![0.0f32; n];
        let mut max_score = f32::NEG_INFINITY;
        for e in 0..n {
            let key = &normed_reps[e][t * hd..(t + 1) * hd];
            scores[e] = dot(query, key) * scale;
            if scores[e] > max_score {
                max_score = scores[e];
            }
        }
        let mut sum_exp = 0.0f32;
        for s in scores.iter_mut() {
            *s = (*s - max_score).exp();
            sum_exp += *s;
        }
        let inv = 1.0 / sum_exp;
        for e in 0..n {
            weights[t * n + e] = scores[e] * inv;
        }

        let out = &mut output[t * hd..(t + 1) * hd];
        for e in 0..n {
            let w = weights[t * n + e];
            let key = &normed_reps[e][t * hd..(t + 1) * hd];
            for d in 0..hd {
                out[d] += w * key[d];
            }
        }
    }

    InterBlockForward { weights, output }
}

/// Backward of [`inter_block_attention_fwd`], per position.
///
/// `d_block_means` is accumulated (not overwritten): a summary is a key for this
/// boundary and for every later boundary, and the reverse loop has already
/// added the later contributions.
#[allow(clippy::too_many_arguments)]
pub(crate) fn inter_block_attention_bwd(
    hidden: &[f32],           // queries, [seq, hidden]
    block_means: &[Vec<f32>], // [n][seq, hidden], inputs to the RMSNorm
    normed_reps: &[Vec<f32>], // [n][seq, hidden]
    weights: &[f32],          // [seq, n]
    d_out: &[f32],            // [seq, hidden]
    attn_res_norm: &[f32],
    d_attn_res_norm: &mut [f32],
    d_query: &mut [f32],            // [seq, hidden]
    d_block_means: &mut [Vec<f32>], // [n][seq, hidden]
    seq: usize,
    hd: usize,
    eps: f32,
) {
    let n = weights.len() / seq;
    let scale = 1.0 / (hd as f32).sqrt();

    for t in 0..seq {
        let query = &hidden[t * hd..(t + 1) * hd];
        let d_out_t = &d_out[t * hd..(t + 1) * hd];

        // dw_e = d_out_t . key_e ; weighted = sum_e w_e * dw_e
        let mut dw = vec![0.0f32; n];
        let mut weighted = 0.0f32;
        for e in 0..n {
            let key = &normed_reps[e][t * hd..(t + 1) * hd];
            dw[e] = dot(d_out_t, key);
            weighted += weights[t * n + e] * dw[e];
        }

        for e in 0..n {
            let w = weights[t * n + e];
            let ds = w * (dw[e] - weighted);
            let key = &normed_reps[e][t * hd..(t + 1) * hd];

            // d_query += ds * scale * key
            for d in 0..hd {
                d_query[t * hd + d] += ds * scale * key[d];
            }

            // d_key = w * d_out + ds * scale * query
            let mut d_key = vec![0.0f32; hd];
            for d in 0..hd {
                d_key[d] = w * d_out_t[d] + ds * scale * query[d];
            }

            // key = rmsnorm(mean); accumulate into the mean's gradient.
            let mut d_mean = vec![0.0f32; hd];
            rmsnorm_bwd(
                &block_means[e][t * hd..(t + 1) * hd],
                attn_res_norm,
                &d_key,
                d_attn_res_norm,
                &mut d_mean,
                1,
                hd,
                eps,
            );
            for d in 0..hd {
                d_block_means[e][t * hd + d] += d_mean[d];
            }
        }
    }
}

/// Convert a gradient w.r.t. a causal prefix mean into gradients w.r.t. the
/// underlying per-position values.
///
/// `mean[t] = (sum_{s <= t} X[s]) / ((t + 1) * divisor)`, therefore
/// `dX[s] = sum_{t >= s} d_mean[t] / ((t + 1) * divisor)`.
/// `out` is accumulated (not overwritten) and has shape `[seq, hidden]`.
pub(crate) fn propagate_mean_grad(
    d_mean: &[f32],
    seq: usize,
    hd: usize,
    divisor: f32,
    out: &mut [f32],
) {
    let mut suffix = vec![0.0f32; hd];
    for s in (0..seq).rev() {
        let denom = (s + 1) as f32 * divisor;
        for d in 0..hd {
            suffix[d] += d_mean[s * hd + d] / denom;
            out[s * hd + d] += suffix[d];
        }
    }
}

/// RoPE forward, half-split layout: pair `(d, d + half)` rotates by
/// `pos * theta^(-2d/head_dim)`.
fn apply_rope(x: &mut [f32], seq: usize, heads: usize, head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = head_dim / 2;
    for t in 0..seq {
        for hh in 0..heads {
            let base = (t * heads + hh) * head_dim;
            for d in 0..half {
                let c = cos[t * half + d];
                let s = sin[t * half + d];
                let a = x[base + d];
                let b = x[base + d + half];
                x[base + d] = a * c - b * s;
                x[base + d + half] = b * c + a * s;
            }
        }
    }
}

/// RoPE backward: applies the transposed rotation to a gradient buffer.
fn apply_rope_backward(
    dx: &mut [f32],
    seq: usize,
    heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let half = head_dim / 2;
    for t in 0..seq {
        for hh in 0..heads {
            let base = (t * heads + hh) * head_dim;
            for d in 0..half {
                let c = cos[t * half + d];
                let s = sin[t * half + d];
                let da = dx[base + d];
                let db = dx[base + d + half];
                dx[base + d] = da * c + db * s;
                dx[base + d + half] = -da * s + db * c;
            }
        }
    }
}

/// Causal multi-head attention with grouped KV heads.
///
/// `probs` is written as `[heads, seq, seq]` with zeros above the diagonal;
/// `out` is `[seq, q_dim]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_fwd_pub(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    probs: &mut [f32],
    out: &mut [f32],
) {
    attention_fwd(q, k, v, seq, heads, kv_heads, head_dim, probs, out)
}

fn attention_fwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    probs: &mut [f32],
    out: &mut [f32],
) {
    let group = heads / kv_heads;
    // The inference model uses scale 1.0: the per-head Q/K RMSNorm already
    // normalises the dot products.
    let scale = 1.0f32;
    for hh in 0..heads {
        let kvh = hh / group;
        for t in 0..seq {
            let q_base = (t * heads + hh) * head_dim;
            let p_row = (hh * seq + t) * seq;
            let mut max = f32::NEG_INFINITY;
            for s in 0..=t {
                let k_base = (s * kv_heads + kvh) * head_dim;
                let mut acc = 0.0f32;
                for d in 0..head_dim {
                    acc += q[q_base + d] * k[k_base + d];
                }
                let score = acc * scale;
                probs[p_row + s] = score;
                if score > max {
                    max = score;
                }
            }
            let mut sum = 0.0f32;
            for s in 0..=t {
                let e = (probs[p_row + s] - max).exp();
                probs[p_row + s] = e;
                sum += e;
            }
            let inv_sum = 1.0 / sum;
            for s in 0..=t {
                probs[p_row + s] *= inv_sum;
            }
            let out_base = (t * heads + hh) * head_dim;
            for s in 0..=t {
                let p = probs[p_row + s];
                let v_base = (s * kv_heads + kvh) * head_dim;
                for d in 0..head_dim {
                    out[out_base + d] += p * v[v_base + d];
                }
            }
        }
    }
}

/// Causal attention backward. `d_out` is `[seq, q_dim]`; `dq`, `dk`, `dv` are
/// overwritten (zeroed inside).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_bwd(
    d_out: &[f32],
    probs: &[f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
) {
    for x in dq.iter_mut() {
        *x = 0.0;
    }
    for x in dk.iter_mut() {
        *x = 0.0;
    }
    for x in dv.iter_mut() {
        *x = 0.0;
    }
    let group = heads / kv_heads;
    let scale = 1.0f32;
    let mut dp = vec![0.0f32; seq];

    for hh in 0..heads {
        let kvh = hh / group;
        for t in 0..seq {
            let d_out_base = (t * heads + hh) * head_dim;
            let p_row = (hh * seq + t) * seq;

            // dp[t, s] = d_out[t] . v[s] ; dv[s] += p[t, s] * d_out[t]
            for s in 0..=t {
                let v_base = (s * kv_heads + kvh) * head_dim;
                let mut acc = 0.0f32;
                for d in 0..head_dim {
                    acc += d_out[d_out_base + d] * v[v_base + d];
                }
                dp[s] = acc;
                let p = probs[p_row + s];
                let dv_base = v_base;
                for d in 0..head_dim {
                    dv[dv_base + d] += p * d_out[d_out_base + d];
                }
            }

            // softmax backward
            let mut weighted = 0.0f32;
            for s in 0..=t {
                weighted += probs[p_row + s] * dp[s];
            }
            for s in 0..=t {
                let p = probs[p_row + s];
                let ds = p * (dp[s] - weighted);
                let q_base = (t * heads + hh) * head_dim;
                let k_base = (s * kv_heads + kvh) * head_dim;
                for d in 0..head_dim {
                    dq[q_base + d] += ds * scale * k[k_base + d];
                    dk[k_base + d] += ds * scale * q[q_base + d];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config(num_layers: usize, num_kv_heads: usize) -> F32Config {
        F32Config {
            hidden: 8,
            num_layers,
            num_heads: 2,
            num_kv_heads,
            head_dim: 4,
            intermediate: 16,
            vocab: 16,
            max_seq: 4,
            rope_theta: 10_000.0,
            eps: 1e-6,
            visits: 1,
            experts: 1,
            tie_embeddings: false,
            attention: crate::model::linear_attention::AttentionPattern::Full,
        }
    }

    /// 4 layers, 2 blocks of 2 layers, boundaries at layers 1 and 3.
    fn two_block_config() -> F32Config {
        tiny_config(4, 1)
    }

    fn two_blocks() -> F32BlockConfig {
        F32BlockConfig {
            num_blocks: 2,
            layers_per_block: 2,
            boundary_layers: vec![1, 3],
        }
    }

    /// Loss evaluated with f64 accumulation over the f32 forward pass. Used
    /// only by the numeric side of the gradient check.
    fn loss_f64(model: &F32Model, tokens: &[u32]) -> f64 {
        let vocab = model.config.vocab;
        let (logits, _) = model.forward(tokens);
        let n = tokens.len() - 1;
        let mut loss = 0.0f64;
        for t in 0..n {
            let row = &logits[t * vocab..(t + 1) * vocab];
            let mut max = f64::NEG_INFINITY;
            for &z in row {
                if (z as f64) > max {
                    max = z as f64;
                }
            }
            let mut sum = 0.0f64;
            for &z in row {
                sum += ((z as f64) - max).exp();
            }
            let lse = max + sum.ln();
            loss += lse - row[tokens[t + 1] as usize] as f64;
        }
        loss / n as f64
    }

    /// Pick up to `k` distinct indices from `0..len` (all of them if the tensor
    /// is small), deterministically from `seed`.
    fn pick_indices(len: usize, k: usize, seed: u64) -> Vec<usize> {
        if len <= k {
            return (0..len).collect();
        }
        let mut rng = SplitMix64::new(seed);
        let mut pool: Vec<usize> = (0..len).collect();
        // Partial Fisher-Yates.
        for i in 0..k {
            let j = i + (rng.next_u64() as usize) % (len - i);
            pool.swap(i, j);
        }
        pool.truncate(k);
        pool
    }

    /// Central-difference check of every parameter tensor. Panics with the
    /// offending tensor and index if any entry exceeds the tolerance.
    fn run_gradient_check(cfg: F32Config, block_config: F32BlockConfig, seed: u64) {
        run_gradient_check_with_eps(cfg, block_config, seed, 1e-2);
    }

    /// Same check with an explicit finite-difference step. The linear-attention
    /// recurrence is smooth but more curved than softmax attention at this
    /// scale, so the hybrid check uses a smaller step.
    fn run_gradient_check_with_eps(
        cfg: F32Config,
        block_config: F32BlockConfig,
        seed: u64,
        eps: f32,
    ) {
        run_gradient_check_with_reindex(cfg, block_config, seed, eps, None);
    }

    fn run_gradient_check_with_reindex(
        cfg: F32Config,
        block_config: F32BlockConfig,
        seed: u64,
        eps: f32,
        reindex: Option<crate::training::rirope::RopeReindexSpec>,
    ) {
        let mut model = F32Model::new_random_with_blocks(cfg, block_config.clone(), seed);
        model.set_rope_reindex(reindex);
        gradient_check_body(&mut model, cfg, block_config, seed, eps);
    }

    /// Same finite-difference check on a model the caller configured (e.g. one
    /// carrying loop groups).
    fn run_gradient_check_with_model(
        mut model: F32Model,
        cfg: F32Config,
        block_config: F32BlockConfig,
        seed: u64,
        eps: f32,
    ) {
        gradient_check_body(&mut model, cfg, block_config, seed, eps);
    }

    fn gradient_check_body(
        model: &mut F32Model,
        cfg: F32Config,
        block_config: F32BlockConfig,
        seed: u64,
        eps: f32,
    ) {
        // Non-unit scalars make the once-per-layer placement observable to the
        // finite-difference check.
        for (i, lp) in model.layers.iter_mut().enumerate() {
            lp.layer_scalar = 0.75 + 0.05 * i as f32;
        }
        let tokens: Vec<u32> = (0..cfg.max_seq)
            .map(|t| ((t * 3 + 1) % cfg.vocab) as u32)
            .collect();

        let (logits, cache) = model.forward(&tokens);
        let (loss, d_logits) = F32Model::cross_entropy(&logits, &tokens, cfg.vocab);
        assert!(loss.is_finite(), "forward loss is not finite: {}", loss);
        let grads = model.backward(&cache, &d_logits);

        // Clone the parameter/gradient values: the loop below mutates the model,
        // so it must not hold borrows into it.
        let param_tensors: Vec<(String, Vec<f32>)> = model
            .tensors()
            .iter()
            .map(|(n, t)| (n.clone(), t.to_vec()))
            .collect();
        let grad_tensors: Vec<(String, Vec<f32>)> = grads
            .tensors()
            .iter()
            .map(|(n, t)| (n.clone(), t.to_vec()))
            .collect();
        assert_eq!(param_tensors.len(), grad_tensors.len());

        let abs_tol = 1e-2f64;
        let rel_tol = 1e-2f64;
        let mut worst_tensor = String::new();
        let mut worst_err = 0.0f64;

        println!(
            "gradient check: layers={} heads={} kv_heads={} seq={} blocks={:?}",
            cfg.num_layers,
            cfg.num_heads,
            cfg.num_kv_heads,
            tokens.len(),
            block_config.boundary_layers
        );
        println!(
            "{:<26} {:>5} {:>12} {:>12}",
            "tensor", "n", "max_abs_err", "max_rel_err"
        );

        for (ti, ((name, params), (_, g))) in
            param_tensors.iter().zip(grad_tensors.iter()).enumerate()
        {
            assert_eq!(params.len(), g.len(), "shape mismatch for {}", name);
            let indices = pick_indices(params.len(), 8, seed ^ ((ti as u64) << 32));
            let mut max_abs = 0.0f64;
            let mut max_rel = 0.0f64;

            for &i in &indices {
                let orig = params[i];
                let analytic = g[i] as f64;

                model.set_tensor_elem(ti, i, orig + eps);
                let plus = loss_f64(&model, &tokens);
                model.set_tensor_elem(ti, i, orig - eps);
                let minus = loss_f64(&model, &tokens);
                model.set_tensor_elem(ti, i, orig);

                let numeric = (plus - minus) / (2.0 * eps as f64);
                let abs_err = (analytic - numeric).abs();
                let rel_err = if numeric.abs() > 1e-12 {
                    abs_err / numeric.abs()
                } else {
                    abs_err
                };
                max_abs = max_abs.max(abs_err);
                max_rel = max_rel.max(rel_err);

                let limit = abs_tol + rel_tol * numeric.abs();
                assert!(
                    abs_err <= limit,
                    "gradient mismatch in tensor '{}' at index {}: analytic={} numeric={} |diff|={} limit={}",
                    name,
                    i,
                    analytic,
                    numeric,
                    abs_err,
                    limit
                );
            }

            if max_abs > worst_err {
                worst_err = max_abs;
                worst_tensor = name.clone();
            }
            println!(
                "{:<26} {:>5} {:>12.3e} {:>12.3e}",
                name,
                params.len(),
                max_abs,
                max_rel
            );
        }

        println!(
            "gradient check OK (worst tensor: {} max_abs={:.3e})",
            worst_tensor, worst_err
        );
    }

    // -----------------------------------------------------------------------
    // Equivalence with the CPU inference model
    // -----------------------------------------------------------------------

    use crate::model::cpu_block_attn_res::{
        BlockConfig, CpuBlockAttnResLayer, CpuBlockAttnResModel,
    };
    use crate::model::cpu_linear::{CpuLinear, CpuRmsNorm};

    /// Norm weights around 1.0, so the model is not degenerate.
    fn rand_norm(rng: &mut SplitMix64, n: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; n];
        fill_uniform(&mut v, 0.1, rng);
        for x in v.iter_mut() {
            *x += 1.0;
        }
        v
    }

    /// `CpuLinear` stores `[out, in]` row-major and quantises to ternary.
    fn cpu_linear(rng: &mut SplitMix64, in_f: usize, out_f: usize) -> CpuLinear {
        let mut w = vec![0.0f32; out_f * in_f];
        fill_uniform(&mut w, init_scale(in_f), rng);
        CpuLinear::from_weight(w, in_f, out_f)
    }

    /// CPU weight `[out, in]` -> f32-trainer weight `[in, out]`.
    fn cpu_to_f32(w: &[f32], in_f: usize, out_f: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; in_f * out_f];
        for o in 0..out_f {
            for i in 0..in_f {
                out[i * out_f + o] = w[o * in_f + i];
            }
        }
        out
    }

    /// Dense `CpuBlockAttnResModel` with no PLE, no MoE, no KV sharing, no
    /// softcapping, SwiGLU, and `layer_scalar = 1`.
    fn cpu_dense_block_model(
        cfg: &F32Config,
        block: &F32BlockConfig,
        seed: u64,
    ) -> CpuBlockAttnResModel {
        let mut rng = SplitMix64::new(seed);
        let h = cfg.hidden;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let hd = cfg.head_dim;
        let inter = cfg.intermediate;

        let layers = (0..cfg.num_layers)
            .map(|idx| CpuBlockAttnResLayer {
                layer_number: idx,
                hidden_dim: h,
                num_heads: cfg.num_heads,
                num_kv_heads: cfg.num_kv_heads,
                head_dim: hd,
                intermediate_dim: inter,
                attn_norm: CpuRmsNorm::from_weight(rand_norm(&mut rng, h), cfg.eps),
                q_proj: cpu_linear(&mut rng, h, q_dim),
                k_proj: cpu_linear(&mut rng, h, kv_dim),
                v_proj: cpu_linear(&mut rng, h, kv_dim),
                out_proj: cpu_linear(&mut rng, q_dim, h),
                q_norm: CpuRmsNorm::from_weight(rand_norm(&mut rng, hd), cfg.eps),
                k_norm: CpuRmsNorm::from_weight(rand_norm(&mut rng, hd), cfg.eps),
                // The inference forward ignores `v_norm` and uses
                // `per_head_rms_norm_no_scale`, which has no parameters.
                v_norm: CpuRmsNorm::from_weight(vec![1.0; hd], cfg.eps),
                post_attn_norm: CpuRmsNorm::from_weight(rand_norm(&mut rng, h), cfg.eps),
                pre_ffn_norm: CpuRmsNorm::from_weight(rand_norm(&mut rng, h), cfg.eps),
                ffn_gate: Some(cpu_linear(&mut rng, h, inter)),
                ffn_up: Some(cpu_linear(&mut rng, h, inter)),
                ffn_down: Some(cpu_linear(&mut rng, inter, h)),
                moe: None,
                post_ffn_norm: CpuRmsNorm::from_weight(rand_norm(&mut rng, h), cfg.eps),
                // A value other than 1.0 so the equivalence test exercises the
                // once-per-layer scalar placement.
                layer_scalar: 0.7 + 0.05 * idx as f32,
                ple_input_gate: None,
                ple_projection: None,
                ple_post_norm: None,
                rope_theta: cfg.rope_theta as f64,
                partial_rotary_factor: 1.0,
                use_gelu: false,
                kv_shared: false,
            })
            .collect();

        let mut embed = vec![0.0f32; cfg.vocab * h];
        fill_uniform(&mut embed, init_scale(h), &mut rng);
        let mut lm_head = vec![0.0f32; h * cfg.vocab];
        fill_uniform(&mut lm_head, init_scale(h), &mut rng);

        CpuBlockAttnResModel {
            halting: None,
            halting_head: None,
            layers,
            embed_tokens: embed,
            lm_head,
            final_norm: rand_norm(&mut rng, h),
            hidden_dim: h,
            vocab_size: cfg.vocab,
            num_layers: cfg.num_layers,
            visits: 1,
            loop_groups: Vec::new(),
            attention: crate::model::linear_attention::AttentionPattern::Full,
            kv_sharing: crate::model::cpu_block_attn_res::KvSharing::PerVisit,
            local_window: 0,
            final_logit_softcapping: None,
            ple_model_projection: None,
            ple_projection_norm: None,
            embed_tokens_per_layer: None,
            hidden_size_per_layer_input: 0,
            num_kv_shared_layers: 0,
            block_config: BlockConfig {
                num_blocks: block.num_blocks,
                layers_per_block: block.layers_per_block,
                boundary_layers: block.boundary_layers.clone(),
                // Present in the inference struct, unused by its forward.
                attn_res_proj: vec![0.0; h * h],
                attn_res_norm: rand_norm(&mut rng, h),
            },
            lora_manager: None,
            mtp: None,
        }
    }

    /// The same dense model, but every layer's FFN is a top-1 MoE with two
    /// ternary experts. The prefill path batches experts and the decode path
    /// runs one token at a time, so an equivalence test over this model also
    /// covers the MoE branches.
    fn cpu_dense_block_model_moe(
        cfg: &F32Config,
        block: &F32BlockConfig,
        seed: u64,
    ) -> CpuBlockAttnResModel {
        use crate::model::cpu_moe::{CpuMoELayer, TernaryExpert};

        let mut model = cpu_dense_block_model(cfg, block, seed);
        let h = cfg.hidden;
        let inter = cfg.intermediate;
        let mut rng = SplitMix64::new(seed ^ 0x9E37_79B9_7F4A_7C15);

        for layer in model.layers.iter_mut() {
            let mut moe = CpuMoELayer::new(h, inter, 2, 1);
            // Trainer top-1 semantics: scale by the raw softmax probability
            // instead of renormalising a single expert to 1.
            moe.renormalize_topk = false;
            fill_uniform(&mut moe.gate_weights, 0.5, &mut rng);
            for e in 0..2 {
                let mut g = vec![0.0f32; inter * h];
                let mut u = vec![0.0f32; inter * h];
                let mut d = vec![0.0f32; h * inter];
                fill_uniform(&mut g, 0.6, &mut rng);
                fill_uniform(&mut u, 0.6, &mut rng);
                fill_uniform(&mut d, 0.6, &mut rng);
                moe.expert_gate[e] = TernaryExpert::from_fp32(&g, inter, h);
                moe.expert_up[e] = TernaryExpert::from_fp32(&u, inter, h);
                moe.expert_down[e] = TernaryExpert::from_fp32(&d, h, inter);
            }
            layer.moe = Some(moe);
            layer.ffn_gate = None;
            layer.ffn_up = None;
            layer.ffn_down = None;
        }
        model
    }

    /// Copy the (ternary-quantised, dequantised) CPU weights into an
    /// `F32Model`, transposing every `[out, in]` projection to `[in, out]`.
    fn f32_from_cpu_model(
        cfg: F32Config,
        block: F32BlockConfig,
        cpu: &CpuBlockAttnResModel,
    ) -> F32Model {
        let mut model = F32Model::new_random_with_blocks(cfg, block, 0);
        let h = cfg.hidden;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate;

        model.embed.copy_from_slice(&cpu.embed_tokens);
        model.lm_head.copy_from_slice(&cpu.lm_head);
        model.final_norm_w.copy_from_slice(&cpu.final_norm);
        model
            .attn_res_norm
            .copy_from_slice(&cpu.block_config.attn_res_norm);

        assert_eq!(model.layers.len(), cpu.layers.len());
        for (ml, cl) in model.layers.iter_mut().zip(cpu.layers.iter()) {
            ml.attn_norm_w.copy_from_slice(cl.attn_norm.weight());
            ml.q.copy_from_slice(&cpu_to_f32(&cl.q_proj.weight(), h, q_dim));
            ml.k.copy_from_slice(&cpu_to_f32(&cl.k_proj.weight(), h, kv_dim));
            ml.v.copy_from_slice(&cpu_to_f32(&cl.v_proj.weight(), h, kv_dim));
            ml.q_norm_w.copy_from_slice(cl.q_norm.weight());
            ml.k_norm_w.copy_from_slice(cl.k_norm.weight());
            ml.o.copy_from_slice(&cpu_to_f32(&cl.out_proj.weight(), q_dim, h));
            ml.post_attn_norm_w
                .copy_from_slice(cl.post_attn_norm.weight());
            ml.pre_ffn_norm_w.copy_from_slice(cl.pre_ffn_norm.weight());
            ml.gate.copy_from_slice(&cpu_to_f32(
                &cl.ffn_gate.as_ref().unwrap().weight(),
                h,
                inter,
            ));
            ml.up
                .copy_from_slice(&cpu_to_f32(&cl.ffn_up.as_ref().unwrap().weight(), h, inter));
            ml.down.copy_from_slice(&cpu_to_f32(
                &cl.ffn_down.as_ref().unwrap().weight(),
                inter,
                h,
            ));
            ml.post_ffn_norm_w
                .copy_from_slice(cl.post_ffn_norm.weight());
            ml.layer_scalar = cl.layer_scalar;
        }

        model
    }

    /// Equivalence gate: the f32 forward must reproduce the CPU inference
    /// forward on the same weights, including both block boundaries.
    #[test]
    fn f32_forward_matches_cpu_block_attn_res() {
        let cfg = two_block_config();
        let block = two_blocks();
        let cpu = cpu_dense_block_model(&cfg, &block, 0xC0FF_EE01);
        let model = f32_from_cpu_model(cfg, block, &cpu);

        let tokens: Vec<u32> = vec![1, 4, 2, 7];
        let cpu_logits = cpu.forward(&tokens);
        let (f32_logits, cache) = model.forward(&tokens);
        assert_eq!(cpu_logits.len(), f32_logits.len());
        assert_eq!(
            cache.block_prefix.len(),
            3,
            "initial embedding + one per boundary"
        );
        assert_eq!(cache.boundaries.len(), 2);

        let mut max_abs = 0.0f32;
        let mut max_at = (0usize, 0usize);
        for t in 0..tokens.len() {
            for j in 0..cfg.vocab {
                let i = t * cfg.vocab + j;
                let d = (cpu_logits[i] - f32_logits[i]).abs();
                if d > max_abs {
                    max_abs = d;
                    max_at = (t, j);
                }
            }
        }

        println!(
            "equivalence: max |cpu - f32| logit diff = {:.3e} at (t={}, j={})",
            max_abs, max_at.0, max_at.1
        );
        println!("cpu logits[0..4] = {:?}", &cpu_logits[..4]);
        println!("f32 logits[0..4] = {:?}", &f32_logits[..4]);
        assert!(
            max_abs <= 1e-4,
            "f32 forward differs from the CPU inference forward by {} at (t={}, j={})",
            max_abs,
            max_at.0,
            max_at.1
        );
    }

    /// Reference RMSNorm with the same formula as `model_mapper::rms_norm`,
    /// written independently so the score test does not reuse the code under
    /// test.
    fn ref_rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let mean_sq: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        x.iter().zip(w.iter()).map(|(&v, &g)| v * inv * g).collect()
    }

    /// The gate: with blocks configured, perturbing the token at position `t`
    /// must leave every logit at positions `< t` unchanged. The old
    /// whole-sequence block mean made token 0 depend on every future token.
    #[test]
    fn cpu_block_attn_res_forward_is_causal() {
        let cfg = two_block_config();
        let block = two_blocks();
        let cpu = cpu_dense_block_model(&cfg, &block, 0xC0FF_EE02);

        let tokens: Vec<u32> = vec![1, 4, 2, 7];
        let changed = 2;
        let mut perturbed = tokens.clone();
        perturbed[changed] = 9;

        let base = cpu.forward(&tokens);
        let pert = cpu.forward(&perturbed);

        let mut max_future = 0.0f32;
        for t in 0..changed {
            for j in 0..cfg.vocab {
                let a = base[t * cfg.vocab + j];
                let b = pert[t * cfg.vocab + j];
                max_future = max_future.max((a - b).abs());
                assert!(
                    (a - b).abs() <= 1e-6,
                    "logit at position {} changed when token {} changed: {} vs {}",
                    t,
                    changed,
                    a,
                    b
                );
            }
        }
        println!(
            "causality: max |delta| at positions < {} = {:.3e}",
            changed, max_future
        );
    }

    /// With two block entries, the output must be the softmax-weighted sum of
    /// `q · key_e`, where `key_e = rms_norm(entry_e, attn_res_norm)`. This is
    /// the reference that the old `[num_entries, hidden]`-read-as-
    /// `[hidden, num_entries]` layout could not pass.
    #[test]
    fn inter_block_scores_match_reference() {
        let cfg = two_block_config();
        let block = two_blocks();
        let cpu = cpu_dense_block_model(&cfg, &block, 0xC0FF_EE03);

        let hd = cfg.hidden;
        let eps = cfg.eps;
        let mut rng = SplitMix64::new(0xABCD_1234);
        let mut hidden = vec![0.0f32; hd];
        fill_uniform(&mut hidden, 1.0, &mut rng);
        let mut e0 = vec![0.0f32; hd];
        fill_uniform(&mut e0, 1.0, &mut rng);
        let mut e1 = vec![0.0f32; hd];
        fill_uniform(&mut e1, 1.0, &mut rng);

        let block_reps = vec![e0.clone(), e1.clone()];
        let got = cpu.inter_block_attention(&hidden, &block_reps, 1);

        let norm = &cpu.block_config.attn_res_norm;
        let k0 = ref_rms_norm(&e0, norm, eps);
        let k1 = ref_rms_norm(&e1, norm, eps);
        let scale = 1.0 / (hd as f32).sqrt();
        let s0 = dot(&hidden, &k0) * scale;
        let s1 = dot(&hidden, &k1) * scale;
        let max_s = s0.max(s1);
        let w0 = (s0 - max_s).exp();
        let w1 = (s1 - max_s).exp();
        let inv = 1.0 / (w0 + w1);
        let (w0, w1) = (w0 * inv, w1 * inv);

        let expected: Vec<f32> = (0..hd).map(|d| w0 * k0[d] + w1 * k1[d]).collect();

        let mut max_diff = 0.0f32;
        for d in 0..hd {
            max_diff = max_diff.max((got[d] - expected[d]).abs());
        }
        println!(
            "score reference: w0={:.6} w1={:.6} max |got - reference| = {:.3e}",
            w0, w1, max_diff
        );
        assert!(
            max_diff <= 1e-6,
            "inter-block output differs from the q·key reference by {}",
            max_diff
        );
    }

    /// The same gate for a looped model: the cache needs one slot per
    /// `(visit, layer)` pair, and a visit must not attend to the previous
    /// visit's K/V.
    #[test]
    fn cpu_prefill_decode_matches_forward_looped() {
        use crate::inference::student_kv_cache::ModelKVCache;

        let mut cfg = two_block_config();
        cfg.visits = 2;
        let block = F32BlockConfig::plain();
        let mut cpu = cpu_dense_block_model(&cfg, &block, 0xC0FF_EE05);
        cpu.visits = cfg.visits;
        let tokens: Vec<u32> = vec![1, 4, 2, 7, 0, 3];

        let full = cpu.forward(&tokens);

        let kv_dims = vec![cfg.kv_dim(); cfg.num_layers];
        let mut cache = ModelKVCache::new(
            cfg.num_layers,
            cfg.hidden,
            &kv_dims,
            block.layers_per_block,
            0,
        );

        let mut step_logits: Vec<Vec<f32>> = Vec::new();
        step_logits.push(cpu.forward_prefill(&tokens[..1], &mut cache));
        for &tok in &tokens[1..] {
            step_logits.push(cpu.forward_decode(tok, &mut cache));
        }
        assert_eq!(cache.layers.len(), cfg.num_layers * cfg.visits);

        let mut max_diff = 0.0f32;
        for t in 0..tokens.len() {
            for j in 0..cfg.vocab {
                max_diff = max_diff.max((full[t * cfg.vocab + j] - step_logits[t][j]).abs());
            }
        }
        assert!(
            max_diff <= 1e-4,
            "looped prefill/decode differs by {max_diff}"
        );
    }

    /// Prefill the first token, then decode the rest one token at a time; the
    /// logits must match the full `forward` at every position.
    ///
    /// Loop depth is the point: a cached decode that keeps one summed block
    /// prefix agrees with `forward` only at `visits = 1`. The test therefore
    /// runs 1, 2 and 3 visits, dense and MoE, with the same tolerance.
    #[test]
    fn cpu_prefill_decode_matches_forward() {
        use crate::inference::student_kv_cache::ModelKVCache;

        let block = two_blocks();
        let tokens: Vec<u32> = vec![1, 4, 2, 7, 0, 3];
        let mut cases: Vec<(usize, bool, f32)> = Vec::new();

        for moe in [false, true] {
            for visits in 1..=3 {
                let mut cfg = two_block_config();
                cfg.visits = visits;
                cfg.experts = if moe { 2 } else { 1 };
                let seed = 0xC0FF_EE04 + visits as u64 + if moe { 0x100 } else { 0 };
                let mut cpu = if moe {
                    cpu_dense_block_model_moe(&cfg, &block, seed)
                } else {
                    cpu_dense_block_model(&cfg, &block, seed)
                };
                cpu.visits = visits;

                let full = cpu.forward(&tokens);

                let kv_dims = vec![cfg.kv_dim(); cfg.num_layers];
                let mut cache = ModelKVCache::new(
                    cfg.num_layers,
                    cfg.hidden,
                    &kv_dims,
                    block.layers_per_block,
                    0,
                );

                let mut step_logits: Vec<Vec<f32>> = Vec::new();
                step_logits.push(cpu.forward_prefill(&tokens[..1], &mut cache));
                for &tok in &tokens[1..] {
                    step_logits.push(cpu.forward_decode(tok, &mut cache));
                }

                let mut max_diff = 0.0f32;
                let mut max_at = (0usize, 0usize);
                for t in 0..tokens.len() {
                    for j in 0..cfg.vocab {
                        let a = full[t * cfg.vocab + j];
                        let b = step_logits[t][j];
                        let d = (a - b).abs();
                        if d > max_diff {
                            max_diff = d;
                            max_at = (t, j);
                        }
                    }
                }
                println!(
                    "prefill+decode visits={} moe={}: max |forward - cached| = {:.3e} at (t={}, j={})",
                    visits, moe, max_diff, max_at.0, max_at.1
                );
                cases.push((visits, moe, max_diff));
            }
        }

        let worst = cases.iter().fold((1usize, false, 0.0f32), |acc, &case| {
            if case.2 > acc.2 {
                case
            } else {
                acc
            }
        });
        assert!(
            worst.2 <= 1e-4,
            "prefill/decode differs from forward by {} (visits={}, moe={}); all cases: {:?}",
            worst.2,
            worst.0,
            worst.1,
            cases
        );
    }

    #[test]
    fn gradient_check_gqa_one_layer() {
        run_gradient_check(tiny_config(1, 1), F32BlockConfig::plain(), 0x5EED_0001);
    }

    /// RiRoPE block-local reindexing: finite differences must match the
    /// analytic gradients of every parameter tensor.
    #[test]
    fn gradient_check_rirope_block_local() {
        run_gradient_check_with_reindex(
            tiny_config(2, 2),
            F32BlockConfig::plain(),
            0x5EED_00D1,
            1e-2,
            Some(crate::training::rirope::RopeReindexSpec {
                kind: crate::training::rirope::ReindexKind::BlockLocal,
                block_size: 8,
                anchor_stride: None,
            }),
        );
    }

    /// RiRoPE sliding-window reindexing: same guarantee, different plan.
    #[test]
    fn gradient_check_rirope_sliding_window() {
        run_gradient_check_with_reindex(
            tiny_config(2, 2),
            F32BlockConfig::plain(),
            0x5EED_00D2,
            1e-2,
            Some(crate::training::rirope::RopeReindexSpec {
                kind: crate::training::rirope::ReindexKind::SlidingWindow,
                block_size: 6,
                anchor_stride: None,
            }),
        );
    }

    /// The reindexed path must actually train: loss decreases over a few
    /// steps on a fixed token sequence.
    #[test]
    fn rirope_training_reduces_loss() {
        let mut cfg = tiny_config(2, 2);
        let mut model =
            F32Model::new_random_with_blocks(cfg.clone(), F32BlockConfig::plain(), 0x5EED_00D3);
        model.set_rope_reindex(Some(crate::training::rirope::RopeReindexSpec {
            kind: crate::training::rirope::ReindexKind::BlockLocal,
            block_size: 8,
            anchor_stride: None,
        }));
        let tokens: Vec<u32> = (0..cfg.max_seq)
            .map(|t| ((t * 3 + 1) % cfg.vocab) as u32)
            .collect();

        let mut adam = Adam::new(&model);
        let mut first = f32::NAN;
        let mut last = f32::NAN;
        for step in 0..20 {
            let (logits, cache) = model.forward(&tokens);
            let (loss, d_logits) = F32Model::cross_entropy(&logits, &tokens, cfg.vocab);
            if step == 0 {
                first = loss;
            }
            last = loss;
            let grads = model.backward(&cache, &d_logits);
            adam.step(&mut model, &grads, 1e-2, 0.9, 0.999, 1e-8);
        }
        assert!(
            first.is_finite() && last.is_finite(),
            "loss not finite: {first} -> {last}"
        );
        assert!(last < first, "loss did not decrease: {first} -> {last}");
    }

    #[test]
    fn gradient_check_two_layers_full_kv() {
        run_gradient_check(tiny_config(2, 2), F32BlockConfig::plain(), 0x5EED_0002);
    }

    /// Looped depth (2 visits) plus top-1 MoE (2 experts): finite differences
    /// must match the analytic gradients of the shared weights, the selected
    /// expert and the router.
    #[test]
    fn gradient_check_moe_looped() {
        let mut cfg = tiny_config(2, 2);
        cfg.visits = 2;
        cfg.experts = 2;
        run_gradient_check(cfg, F32BlockConfig::plain(), 0x5EED_000C);
    }

    /// The same stored layer applied V times must accumulate gradients, not
    /// overwrite them. The oracle is an unrolled model with V identical copies
    /// of each stored layer: its per-copy gradients summed per stored layer
    /// equal the looped model's gradient.
    #[test]
    fn loop_visits_accumulate_gradients() {
        let visits = 3usize;
        let stored = 2usize;
        let mut looped_cfg = tiny_config(stored, 2);
        looped_cfg.visits = visits;
        let mut unrolled_cfg = looped_cfg;
        unrolled_cfg.num_layers = stored * visits;
        unrolled_cfg.visits = 1;

        let looped = F32Model::new_random(looped_cfg, 0xACC0);
        let mut unrolled = F32Model::new_random(unrolled_cfg, 0xACC0);
        // Unroll: copy every stored layer `visits` times, and share the
        // embedding/head/norm tensors.
        unrolled.embed = looped.embed.clone();
        unrolled.final_norm_w = looped.final_norm_w.clone();
        unrolled.lm_head = looped.lm_head.clone();
        unrolled.attn_res_norm = looped.attn_res_norm.clone();
        for step in 0..stored * visits {
            unrolled.layers[step] = looped.layers[step % stored].clone();
        }

        let tokens: Vec<u32> = vec![1, 5, 2, 9];
        let (looped_logits, looped_cache) = looped.forward(&tokens);
        let (unrolled_logits, unrolled_cache) = unrolled.forward(&tokens);
        for (a, b) in looped_logits.iter().zip(unrolled_logits.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "looped and unrolled forward differ: {} vs {}",
                a,
                b
            );
        }

        let (_, d_logits) = F32Model::cross_entropy(&looped_logits, &tokens, looped_cfg.vocab);
        let looped_grads = looped.backward(&looped_cache, &d_logits);
        let unrolled_grads = unrolled.backward(&unrolled_cache, &d_logits);

        // Sum the unrolled per-copy layer gradients into stored layers.
        for l in 0..stored {
            let mut summed = unrolled_grads.layers[l].clone();
            for visit in 1..visits {
                summed.accumulate(&unrolled_grads.layers[visit * stored + l], 1.0);
            }
            let got = looped_grads.layers[l].values();
            let want = summed.values();
            assert_eq!(got.len(), want.len());
            for ((name, g), (_, w)) in got.iter().zip(want.iter()) {
                assert_eq!(g.len(), w.len(), "{} length mismatch", name);
                let mut max_abs = 0.0f32;
                let mut scale = 0.0f32;
                for (a, b) in g.iter().zip(w.iter()) {
                    max_abs = max_abs.max((a - b).abs());
                    scale = scale.max(a.abs());
                }
                assert!(
                    max_abs <= 1e-4 + 1e-3 * scale,
                    "layer {} tensor {}: looped gradient differs from the sum over {visits} copies (max_abs={}, scale={})",
                    l,
                    name,
                    max_abs,
                    scale
                );
            }
        }
        // Guard against a trivially-zero comparison.
        let total: f32 = looped_grads
            .layers
            .iter()
            .flat_map(|l| l.values())
            .flat_map(|(_, g)| g.iter().copied())
            .map(f32::abs)
            .sum();
        assert!(
            total > 0.0,
            "gradients are all zero; the test proves nothing"
        );
    }

    /// Grouped scopes train: the finite-difference gradient check passes on a
    /// model whose middle layers loop, exactly as it does for whole-stack
    /// looping. This is the trainer-side acceptance for
    /// `docs/loop-scope-config.md`.
    #[test]
    fn gradient_check_with_loop_groups() {
        let cfg = tiny_config(3, 1);
        let groups = vec![crate::model::cpu_block_attn_res::LoopGroup {
            start: 1,
            end: 3,
            visits: 2,
            step_embedding: false,
            exit: false,
        }];
        crate::model::cpu_block_attn_res::validate_loop_groups(&groups, cfg.num_layers, cfg.visits)
            .expect("groups valid");
        let mut model = F32Model::new_random_with_blocks(cfg, F32BlockConfig::plain(), 0x6B0F5);
        model.loop_groups = groups;
        assert_eq!(model.layer_budgets(), vec![1, 2, 2]);
        // eps=1e-3, not the default 1e-2: a grouped scope changes the loss
        // curvature, and at 1e-2 the finite-difference truncation error alone
        // exceeds the tolerance even though the analytic gradient is exact
        // (verified: the numeric gradient converges to it as eps shrinks, and
        // a uniform group is bit-identical to the rectangular path below).
        run_gradient_check_with_model(model, cfg, F32BlockConfig::plain(), 0x6B0F5, 1e-3);
    }

    /// A uniform loop group is the same computation as whole-stack `visits`,
    /// so its gradients must be bit-identical to the rectangular path. This is
    /// the strongest check that grouped backward adds nothing new: it compares
    /// against the well-tested rectangular gradients element by element.
    #[test]
    fn uniform_loop_group_matches_rectangular_gradients() {
        let mut rect_cfg = tiny_config(3, 1);
        rect_cfg.visits = 2;
        let mut rect = F32Model::new_random_with_blocks(rect_cfg, F32BlockConfig::plain(), 0x6B0F5);
        let mut grouped =
            F32Model::new_random_with_blocks(tiny_config(3, 1), F32BlockConfig::plain(), 0x6B0F5);
        grouped.loop_groups = vec![crate::model::cpu_block_attn_res::LoopGroup {
            start: 0,
            end: 3,
            visits: 2,
            step_embedding: false,
            exit: false,
        }];
        // Same non-unit scalars on both, so the comparison is not trivially 0.
        for m in [&mut rect, &mut grouped] {
            for (i, lp) in m.layers.iter_mut().enumerate() {
                lp.layer_scalar = 0.75 + 0.05 * i as f32;
            }
        }
        let tokens: Vec<u32> = (0..rect_cfg.max_seq)
            .map(|t| ((t * 3 + 1) % rect_cfg.vocab) as u32)
            .collect();

        let (rl, rc) = rect.forward(&tokens);
        let (_, rd) = F32Model::cross_entropy(&rl, &tokens, rect_cfg.vocab);
        let rg = rect.backward(&rc, &rd);
        let (gl, gc) = grouped.forward(&tokens);
        let (_, gd) = F32Model::cross_entropy(&gl, &tokens, rect_cfg.vocab);
        let gg = grouped.backward(&gc, &gd);

        let mut max_diff = 0.0f32;
        for (a, b) in rg.embed.iter().zip(gg.embed.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        for (la, lb) in rg.layers.iter().zip(gg.layers.iter()) {
            for ((_na, ta), (_nb, tb)) in la.values().iter().zip(lb.values().iter()) {
                for (a, b) in ta.iter().zip(tb.iter()) {
                    max_diff = max_diff.max((a - b).abs());
                }
            }
        }
        assert_eq!(
            max_diff, 0.0,
            "uniform loop group differs from rectangular visits by {max_diff}"
        );
        // Guard against a trivially-zero comparison.
        let total: f32 = rg.embed.iter().copied().map(f32::abs).sum::<f32>()
            + rg.layers
                .iter()
                .flat_map(|l| l.values())
                .flat_map(|(_, g)| g.iter().copied())
                .map(f32::abs)
                .sum::<f32>();
        assert!(
            total > 0.0,
            "gradients are all zero; the test proves nothing"
        );
    }

    /// The trainer's grouped-scope forward computes the same function as the
    /// inference model's: identical logits on the same weights.
    #[test]
    fn f32_forward_matches_cpu_with_loop_groups() {
        let cfg = tiny_config(3, 1);
        let block = F32BlockConfig::plain();
        let cpu = cpu_dense_block_model(&cfg, &block, 0xC0FF_EE03);
        let groups = vec![crate::model::cpu_block_attn_res::LoopGroup {
            start: 1,
            end: 3,
            visits: 2,
            step_embedding: false,
            exit: false,
        }];
        let mut cpu = cpu;
        cpu.loop_groups = groups.clone();
        let mut model = f32_from_cpu_model(cfg, block, &cpu);
        model.loop_groups = groups;
        assert_eq!(model.layer_budgets(), vec![1, 2, 2]);

        let tokens: Vec<u32> = vec![1, 4, 2, 7];
        let cpu_logits = cpu.forward(&tokens);
        let (f32_logits, _) = model.forward(&tokens);
        assert_eq!(cpu_logits.len(), f32_logits.len());
        let mut max_abs = 0.0f32;
        for (a, b) in cpu_logits.iter().zip(f32_logits.iter()) {
            max_abs = max_abs.max((a - b).abs());
        }
        assert!(
            max_abs <= 1e-4,
            "f32 grouped forward differs from the CPU inference forward by {max_abs}"
        );
    }

    /// Halting plus grouped scopes is refused by name in the trainer: the
    /// halting backward reads a rectangular visit/layer cache, and the two
    /// features have not been trained together.
    #[test]
    #[should_panic(expected = "does not train halting together with loop groups")]
    fn halting_with_loop_groups_is_refused() {
        let cfg = tiny_config(2, 1);
        let mut model = F32Model::new_random_with_blocks(cfg, F32BlockConfig::plain(), 0x4841_4C54);
        model.loop_groups = vec![crate::model::cpu_block_attn_res::LoopGroup {
            start: 0,
            end: 2,
            visits: 2,
            step_embedding: false,
            exit: false,
        }];
        model.set_halting(
            HaltingConfig {
                max_visits: 0,
                threshold: 0.9,
                ponder_weight: 0.25,
                min_visits: 1,
            },
            0xAA11,
        );
        let _ = model.forward(&[1, 2, 3]);
    }

    /// A grouped model actually learns: a few Adam steps on the middle-looping
    /// model reduce the training loss. The loss must move, or the scope is not
    /// trainable.
    #[test]
    fn trainer_learns_with_loop_groups() {
        let cfg = tiny_config(3, 1);
        let mut model = F32Model::new_random_with_blocks(cfg, F32BlockConfig::plain(), 0x1005);
        model.loop_groups = vec![crate::model::cpu_block_attn_res::LoopGroup {
            start: 1,
            end: 3,
            visits: 2,
            step_embedding: false,
            exit: false,
        }];
        let mut adam = Adam::new(&model);
        let tokens: Vec<u32> = (0..cfg.max_seq)
            .map(|t| ((t * 3 + 1) % cfg.vocab) as u32)
            .collect();

        let (logits, cache) = model.forward(&tokens);
        let (loss0, d_logits) = F32Model::cross_entropy(&logits, &tokens, cfg.vocab);
        let grads = model.backward(&cache, &d_logits);
        adam.step(&mut model, &grads, 1e-2, 0.9, 0.999, 1e-8);

        let mut loss = loss0;
        for _ in 0..30 {
            let (logits, cache) = model.forward(&tokens);
            let (l, d_logits) = F32Model::cross_entropy(&logits, &tokens, cfg.vocab);
            loss = l;
            let grads = model.backward(&cache, &d_logits);
            adam.step(&mut model, &grads, 1e-2, 0.9, 0.999, 1e-8);
        }
        assert!(
            loss < loss0 - 0.05,
            "grouped-scope training did not reduce loss: {} -> {}",
            loss0,
            loss
        );
    }

    /// LeapStep predictability probe (arXiv 2612.45988): in a trained looped
    /// model, how well does the first residual update predict later updates?
    /// The paper reports 23–83% of variance explained on Huginn-3.5B. This is
    /// the CPU-scale measurement: a per-dimension affine fit of the second
    /// update on the first, R² reported. It is a *measurement*, not a gate —
    /// it prints the number and only fails if the fit is degenerate.
    #[test]
    fn leapstep_probe_first_update_predicts_later_updates() {
        let mut cfg = tiny_config(4, 1);
        cfg.hidden = 32;
        cfg.max_seq = 32;
        cfg.vocab = 32;
        cfg.intermediate = 64;
        cfg.head_dim = 8;
        cfg.visits = 3;
        let mut model =
            F32Model::new_random_with_blocks(cfg.clone(), F32BlockConfig::plain(), 0x1EA);
        let mut adam = Adam::new(&model);
        // Train on a deterministic pattern so the loop has structure to learn.
        let tokens: Vec<u32> = (0..cfg.max_seq)
            .map(|t| ((t * 3 + 1) % cfg.vocab) as u32)
            .collect();
        let mut loss = f32::NAN;
        for _ in 0..300 {
            let (logits, cache) = model.forward(&tokens);
            let (l, d_logits) = F32Model::cross_entropy(&logits, &tokens, cfg.vocab);
            loss = l;
            let grads = model.backward(&cache, &d_logits);
            adam.step(&mut model, &grads, 1e-2, 0.9, 0.999, 1e-8);
        }
        assert!(
            loss.is_finite() && loss < 10.0,
            "probe model failed to train: {loss}"
        );

        // Per-visit residual states: x_out of the last layer at each visit.
        // With empty loop groups the cache is visit-major: step =
        // visit * num_layers + layer.
        let (_, cache) = model.forward(&tokens);
        let last = cfg.num_layers - 1;
        let h = |v: usize| &cache.layers[v * cfg.num_layers + last].x_out;
        let (h0, h1, h2) = (h(0), h(1), h(2));
        let seq = cfg.max_seq;
        let hid = cfg.hidden;

        // Per-dimension affine fit: d2[:, i] ≈ a_i * d1[:, i] + b_i, where
        // d1 = h1 - h0 and d2 = h2 - h1. Pool explained/total variation over
        // the dimensions that carry signal in both updates.
        let mut tot = 0.0f32;
        let mut expl = 0.0f32;
        let mut dims = 0;
        for i in 0..hid {
            let xs: Vec<f32> = (0..seq)
                .map(|t| h1[t * hid + i] - h0[t * hid + i])
                .collect();
            let ys: Vec<f32> = (0..seq)
                .map(|t| h2[t * hid + i] - h1[t * hid + i])
                .collect();
            let n = seq as f32;
            let mx = xs.iter().sum::<f32>() / n;
            let my = ys.iter().sum::<f32>() / n;
            let mut sxx = 0.0f32;
            let mut sxy = 0.0f32;
            let mut syy = 0.0f32;
            for t in 0..seq {
                let dx = xs[t] - mx;
                let dy = ys[t] - my;
                sxx += dx * dx;
                sxy += dx * dy;
                syy += dy * dy;
            }
            if sxx <= 0.0 || syy <= 0.0 {
                continue; // dimension with no signal in one of the updates
            }
            let a = sxy / sxx;
            let b = my - a * mx;
            let mut ss_res = 0.0f32;
            for t in 0..seq {
                let pred = a * xs[t] + b;
                ss_res += (ys[t] - pred) * (ys[t] - pred);
            }
            tot += syy;
            expl += syy - ss_res;
            dims += 1;
        }
        let r2 = expl / tot.max(1e-12);
        println!(
            "leapstep_probe: per-dim affine R² of the second update predicted from the first = {r2:.4} over {dims} dims"
        );
        assert!(dims > 0, "probe found no dimensions with signal");
        assert!(r2.is_finite(), "probe R² is not finite: {r2}");
    }

    /// Logit-lens probe for the J-space line of work (Orhan et al., the
    /// "reportable content" subspace): read out what each layer and each
    /// visit can already name, via the tied head (`x_out @ embed^T`), and
    /// report top-1 agreement with the final prediction. It is a
    /// *measurement*, not a gate — it prints the profile and only fails if
    /// the readout is degenerate. Complements the LeapStep probe: LeapStep
    /// asks whether visits compute something structured; this asks whether
    /// the reportable content shifts across visits and layers.
    #[test]
    fn logit_lens_probe_reportable_content_profile() {
        let mut cfg = tiny_config(4, 1);
        cfg.hidden = 32;
        cfg.max_seq = 32;
        cfg.vocab = 32;
        cfg.intermediate = 64;
        cfg.head_dim = 8;
        cfg.visits = 3;
        // The lens readout is `x_out @ embed^T`, so the head must BE the
        // embedding; with the default untied head the readout would use an
        // unrelated matrix and agree at chance by construction.
        cfg.tie_embeddings = true;
        let mut model =
            F32Model::new_random_with_blocks(cfg.clone(), F32BlockConfig::plain(), 0x1EA);
        let mut adam = Adam::new(&model);
        // Same deterministic pattern as the LeapStep probe so the two
        // numbers describe the same trained state.
        let tokens: Vec<u32> = (0..cfg.max_seq)
            .map(|t| ((t * 3 + 1) % cfg.vocab) as u32)
            .collect();
        let mut loss = f32::NAN;
        for _ in 0..300 {
            let (logits, cache) = model.forward(&tokens);
            let (l, d_logits) = F32Model::cross_entropy(&logits, &tokens, cfg.vocab);
            loss = l;
            let grads = model.backward(&cache, &d_logits);
            adam.step(&mut model, &grads, 1e-2, 0.9, 0.999, 1e-8);
        }
        assert!(
            loss.is_finite() && loss < 10.0,
            "probe model failed to train: {loss}"
        );

        let (final_logits, cache) = model.forward(&tokens);
        let seq = cfg.max_seq;
        let h = cfg.hidden;
        let vocab = cfg.vocab;
        let last = cfg.num_layers - 1;

        let argmax_row = |row: &[f32]| -> usize {
            (0..row.len())
                .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                .unwrap()
        };
        let final_top: Vec<usize> = (0..seq)
            .map(|t| argmax_row(&final_logits[t * vocab..(t + 1) * vocab]))
            .collect();

        // Lens readout for one cache step: x_out @ embed^T, top-1 agreement
        // with the final prediction over all positions.
        let lens_agreement = |step: usize| -> f32 {
            let mut lens = vec![0.0f32; seq * vocab];
            matmul_tied_head(
                &cache.layers[step].x_out,
                &model.embed,
                seq,
                h,
                vocab,
                &mut lens,
            );
            let mut agree = 0usize;
            for t in 0..seq {
                if argmax_row(&lens[t * vocab..(t + 1) * vocab]) == final_top[t] {
                    agree += 1;
                }
            }
            agree as f32 / seq as f32
        };

        // Empty loop groups: the cache is visit-major, step =
        // visit * num_layers + layer.
        let final_visit = cfg.visits - 1;
        let mut profile = Vec::new();
        for l in 0..cfg.num_layers {
            let step = final_visit * cfg.num_layers + l;
            profile.push(format!("L{l}={:.3}", lens_agreement(step)));
        }
        let mut visits = Vec::new();
        for v in 0..cfg.visits {
            visits.push(format!(
                "v{v}={:.3}",
                lens_agreement(v * cfg.num_layers + last)
            ));
        }

        println!(
            "logit_lens_probe: final loss = {loss:.4}; per-layer top-1 agreement with the final prediction (final visit): [{}]; per-visit agreement at the last layer: [{}]",
            profile.join(" "),
            visits.join(" ")
        );
        assert!(
            profile.iter().all(|s| !s.contains("nan")),
            "lens readout degenerate: {profile:?}"
        );
        assert!(
            visits.iter().all(|s| !s.contains("nan")),
            "lens readout degenerate: {visits:?}"
        );
    }

    /// Visits must reuse the stored tensors, not allocate a copy per visit.
    /// Checked three ways: the parameter count does not grow, the tensor list
    /// still has exactly one `layer0.*`, and perturbing the one stored tensor
    /// changes the output of both visits.
    #[test]
    fn loop_visits_share_the_stored_weights() {
        let mut one = tiny_config(2, 2);
        one.visits = 1;
        let mut three = one;
        three.visits = 3;
        let m1 = F32Model::new_random(one, 0x51A2E);
        let mut m3 = F32Model::new_random(three, 0x51A2E);

        assert_eq!(
            m1.param_count(),
            m3.param_count(),
            "three visits must not add parameters"
        );
        let names: Vec<String> = m3.tensors().into_iter().map(|(n, _)| n).collect();
        assert_eq!(
            names.iter().filter(|n| n.as_str() == "layer0.gate").count(),
            1,
            "layer0.gate must be stored once, not once per visit"
        );
        assert_eq!(m3.layers.len(), 2, "only the stored layers exist");

        let tokens: Vec<u32> = vec![1, 2, 3, 0];
        let (_, before) = m3.forward(&tokens);
        // A perturbation large enough that both visits' outputs move.
        m3.layers[0].gate[0] += 0.5;
        let (_, after) = m3.forward(&tokens);
        for step in [0usize, 2usize] {
            // step 0 is visit 0 layer 0; step 2 is visit 1 layer 0.
            let diff: f32 = before.layers[step]
                .x_out
                .iter()
                .zip(after.layers[step].x_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(
                diff > 0.0,
                "step {} did not use the perturbed stored tensor",
                step
            );
        }
    }

    /// Top-1 routing: after one optimizer step only the selected expert's
    /// parameters changed, the unselected expert's gradients are exactly zero,
    /// and the f32 router is trained.
    #[test]
    fn top1_routing_updates_only_the_selected_expert_and_the_router() {
        let mut cfg = tiny_config(1, 2);
        cfg.experts = 2;
        let mut model = F32Model::new_random(cfg, 0x70F1);
        // One token, arbitrary output gradient: the single token selects one
        // expert, so the other is provably unselected.
        let tokens: Vec<u32> = vec![3];
        let (logits, cache) = model.forward(&tokens);
        assert_eq!(cache.layers[0].selected_experts.len(), 1);
        let selected = cache.layers[0].selected_experts[0] as usize;
        let d_logits: Vec<f32> = (0..logits.len()).map(|i| 0.01 * (i as f32 + 1.0)).collect();
        let grads = model.backward(&cache, &d_logits);

        assert!(
            grads.layers[0].router.iter().any(|g| *g != 0.0),
            "router gradient is zero; the router would never train"
        );
        for e in 0..cfg.experts {
            let expert_grads: &[f32] = if e == 0 {
                &grads.layers[0].gate
            } else {
                &grads.layers[0].extra_experts[e - 1].gate
            };
            let nonzero = expert_grads.iter().any(|g| *g != 0.0);
            if e == selected {
                assert!(nonzero, "selected expert {} has no gradient", e);
            } else {
                assert!(!nonzero, "unselected expert {} received a gradient", e);
                if e == 0 {
                    assert!(grads.layers[0].up.iter().all(|g| *g == 0.0));
                    assert!(grads.layers[0].down.iter().all(|g| *g == 0.0));
                } else {
                    let eg = &grads.layers[0].extra_experts[e - 1];
                    assert!(eg.up.iter().all(|g| *g == 0.0));
                    assert!(eg.down.iter().all(|g| *g == 0.0));
                }
            }
        }

        let before: Vec<Vec<f32>> = (0..cfg.experts)
            .map(|e| {
                let (g, u, d) = model.layers[0].expert(e);
                [g, u, d].concat()
            })
            .collect();
        let router_before = model.layers[0].router.clone();
        let mut adam = Adam::new(&model);
        adam.step(&mut model, &grads, 1e-2, 0.9, 0.999, 1e-8);

        for e in 0..cfg.experts {
            let (g, u, d) = model.layers[0].expert(e);
            let now = [g, u, d].concat();
            let changed = now.iter().zip(before[e].iter()).any(|(a, b)| a != b);
            if e == selected {
                assert!(changed, "selected expert {} did not change", e);
            } else {
                assert!(!changed, "unselected expert {} changed", e);
            }
        }
        assert!(
            model.layers[0]
                .router
                .iter()
                .zip(router_before.iter())
                .any(|(a, b)| a != b),
            "router did not change after the optimizer step"
        );
        // Unselected experts remain part of the parameter set.
        assert_eq!(model.layers[0].expert_count(), 2);
        assert_eq!(model.layers[0].router.len(), cfg.hidden * 2);
    }

    /// Exact parameter count of the documented Small shape. The number is
    /// asserted, not estimated: 8 stored layers, 10 visits (shared weights),
    /// 2 top-1 experts, 32k vocab, MQA 16/1 heads of width 48, FFN 2048, tied
    /// embedding/head.
    #[test]
    fn documented_small_parameter_count_is_111m() {
        let cfg = F32Config {
            hidden: 768,
            num_layers: 8,
            num_heads: 16,
            num_kv_heads: 1,
            head_dim: 48,
            intermediate: 2048,
            vocab: 32_768,
            max_seq: 8192,
            rope_theta: 10_000.0,
            eps: 1e-6,
            visits: 10,
            experts: 2,
            tie_embeddings: true,
            attention: crate::model::linear_attention::AttentionPattern::Full,
        };
        let count = cfg.param_count();
        println!("documented Small parameter count = {}", count);
        assert_eq!(count, 110_729_480);
        let relative = (count as f64 - 111_000_000.0).abs() / 111_000_000.0;
        assert!(
            relative <= 0.05,
            "documented Small is {:.2}% from 111M ({} parameters)",
            relative * 100.0,
            count
        );

        // The formula and the allocated layout must agree, including experts,
        // visits and tying; use a small shape so the test stays fast.
        let mut tiny = tiny_config(2, 2);
        tiny.visits = 3;
        tiny.experts = 2;
        tiny.tie_embeddings = true;
        let model = F32Model::new_random(tiny, 3);
        assert_eq!(model.param_count(), tiny.param_count());
        assert!(
            !model.tensors().iter().any(|(n, _)| n == "lm_head"),
            "a tied model must not store a separate lm_head"
        );
    }

    /// Two blocks of two layers each: boundaries at layers 1 and 3. Exercises
    /// the block-summary gradient into every layer of both blocks and the
    /// `attn_res_norm` gradient through the RMSNorm of the summaries.
    /// The linear-attention branch of the full model, including the gate
    /// projection and the shared q/k/v norms, must match finite differences.
    #[test]
    fn gradient_check_hybrid_3_to_1() {
        let mut cfg = tiny_config(4, 1);
        cfg.attention = AttentionPattern::Hybrid3To1;
        run_gradient_check_with_eps(cfg, F32BlockConfig::plain(), 0x5EED_0008, 1e-4);
    }

    #[test]
    fn gradient_check_two_blocks() {
        run_gradient_check(two_block_config(), two_blocks(), 0x5EED_0003);
    }

    /// The block-summary gradient must also accumulate when the stored stack is
    /// visited more than once: a boundary's prefix mean includes earlier
    /// visits, so those applications receive part of its gradient.
    #[test]
    fn gradient_check_two_blocks_looped() {
        let mut cfg = two_block_config();
        cfg.visits = 2;
        run_gradient_check(cfg, two_blocks(), 0x5EED_0004);
    }

    #[test]
    fn loss_decreases_on_synthetic_batch() {
        let cfg = F32Config {
            hidden: 16,
            num_layers: 2,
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
            attention: crate::model::linear_attention::AttentionPattern::Full,
        };
        let mut model = F32Model::new_random(cfg, 42);
        // Period-4 pattern: the next token is a deterministic function of the
        // current one, so the model can drive the loss close to zero.
        let tokens: Vec<u32> = (0..16).map(|t| ((t % 4) + 1) as u32).collect();

        let mut adam = Adam::new(&model);
        let mut losses = Vec::with_capacity(300);
        for _ in 0..300 {
            let (logits, cache) = model.forward(&tokens);
            let (loss, d_logits) = F32Model::cross_entropy(&logits, &tokens, cfg.vocab);
            assert!(loss.is_finite(), "loss became non-finite");
            losses.push(loss);
            let grads = model.backward(&cache, &d_logits);
            adam.step(&mut model, &grads, 1e-2, 0.9, 0.999, 1e-8);
        }

        let first: f32 = losses[..10].iter().sum::<f32>() / 10.0;
        let last: f32 = losses[290..].iter().sum::<f32>() / 10.0;
        println!(
            "loss first-10 mean = {:.6}, last-10 mean = {:.6}",
            first, last
        );
        assert!(last.is_finite());
        assert!(
            last < 0.5 * first,
            "loss did not halve: first={} last={}",
            first,
            last
        );
    }

    /// Same synthetic task as [`loss_decreases_on_synthetic_batch`], with two
    /// blocks of two layers (boundaries at layers 1 and 3).
    #[test]
    fn loss_decreases_with_two_blocks() {
        let cfg = F32Config {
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
            attention: crate::model::linear_attention::AttentionPattern::Full,
        };
        let block = F32BlockConfig {
            num_blocks: 2,
            layers_per_block: 2,
            boundary_layers: vec![1, 3],
        };
        let mut model = F32Model::new_random_with_blocks(cfg, block, 42);
        let tokens: Vec<u32> = (0..16).map(|t| ((t % 4) + 1) as u32).collect();

        let mut adam = Adam::new(&model);
        let mut losses = Vec::with_capacity(300);
        for _ in 0..300 {
            let (logits, cache) = model.forward(&tokens);
            let (loss, d_logits) = F32Model::cross_entropy(&logits, &tokens, cfg.vocab);
            assert!(loss.is_finite(), "loss became non-finite");
            losses.push(loss);
            let grads = model.backward(&cache, &d_logits);
            adam.step(&mut model, &grads, 1e-2, 0.9, 0.999, 1e-8);
        }

        let first: f32 = losses[..10].iter().sum::<f32>() / 10.0;
        let last: f32 = losses[290..].iter().sum::<f32>() / 10.0;
        println!(
            "blocked loss first-10 mean = {:.6}, last-10 mean = {:.6}",
            first, last
        );
        assert!(last.is_finite());
        assert!(
            last < 0.5 * first,
            "blocked loss did not halve: first={} last={}",
            first,
            last
        );
    }

    #[test]
    fn deterministic_init_and_loss() {
        for (cfg, block) in [
            (tiny_config(1, 1), F32BlockConfig::plain()),
            (two_block_config(), two_blocks()),
        ] {
            let a = F32Model::new_random_with_blocks(cfg, block.clone(), 1234);
            let b = F32Model::new_random_with_blocks(cfg, block, 1234);

            let ta = a.tensors();
            let tb = b.tensors();
            assert_eq!(ta.len(), tb.len());
            for ((na, pa), (nb, pb)) in ta.iter().zip(tb.iter()) {
                assert_eq!(na, nb);
                assert_eq!(pa, pb, "parameters differ for tensor {}", na);
            }

            let tokens: Vec<u32> = vec![1, 4, 2, 7];
            let (la, _) = a.forward(&tokens);
            let (lb, _) = b.forward(&tokens);
            assert_eq!(la, lb, "logits differ for identical seeds");
            let (loss_a, _) = F32Model::cross_entropy(&la, &tokens, cfg.vocab);
            let (loss_b, _) = F32Model::cross_entropy(&lb, &tokens, cfg.vocab);
            assert_eq!(loss_a, loss_b);
        }
    }

    #[test]
    fn causal_mask_blocks_future_tokens() {
        let cfg = tiny_config(2, 1);
        let model = F32Model::new_random(cfg, 99);
        let tokens: Vec<u32> = vec![1, 2, 3, 4];
        let changed_pos = 2;

        let mut perturbed = tokens.clone();
        perturbed[changed_pos] = 9;

        let (base, _) = model.forward(&tokens);
        let (pert, _) = model.forward(&perturbed);

        for t in 0..changed_pos {
            for j in 0..cfg.vocab {
                let a = base[t * cfg.vocab + j];
                let b = pert[t * cfg.vocab + j];
                assert!(
                    (a - b).abs() <= 1e-6,
                    "logit at position {} changed when token {} changed: {} vs {}",
                    t,
                    changed_pos,
                    a,
                    b
                );
            }
        }
    }

    /// The causal mask inside every attention layer still holds with blocks,
    /// and — after the inter-block fix — so do the final logits: perturbing the
    /// token at position `t` leaves every logit at positions `< t` unchanged.
    #[test]
    fn causal_mask_within_blocks() {
        let cfg = two_block_config();
        let model = F32Model::new_random_with_blocks(cfg, two_blocks(), 99);
        let tokens: Vec<u32> = vec![1, 2, 3, 4];
        let changed_pos = 2;

        let mut perturbed = tokens.clone();
        perturbed[changed_pos] = 9;

        let (base_logits, base) = model.forward(&tokens);
        let (pert_logits, pert) = model.forward(&perturbed);

        for lc in &base.layers {
            for hh in 0..cfg.num_heads {
                for t in 0..tokens.len() {
                    for s in (t + 1)..tokens.len() {
                        assert_eq!(
                            lc.attn_probs[(hh * tokens.len() + t) * tokens.len() + s],
                            0.0,
                            "attention probability above the diagonal"
                        );
                    }
                }
            }
        }

        for l in 0..2 {
            for t in 0..changed_pos {
                for d in 0..cfg.hidden {
                    let a = base.layers[l].x_out[t * cfg.hidden + d];
                    let b = pert.layers[l].x_out[t * cfg.hidden + d];
                    assert!(
                        (a - b).abs() <= 1e-6,
                        "layer {} output at position {} changed when token {} changed",
                        l,
                        t,
                        changed_pos
                    );
                }
            }
        }

        // Final logits must also be causal: this is the gate the old
        // whole-sequence block mean failed.
        for t in 0..changed_pos {
            for j in 0..cfg.vocab {
                let a = base_logits[t * cfg.vocab + j];
                let b = pert_logits[t * cfg.vocab + j];
                assert!(
                    (a - b).abs() <= 1e-6,
                    "logit at position {} changed when token {} changed: {} vs {}",
                    t,
                    changed_pos,
                    a,
                    b
                );
            }
        }
    }

    #[test]
    fn shapes_and_param_count_consistent() {
        for (cfg, block) in [
            (tiny_config(2, 2), F32BlockConfig::plain()),
            (two_block_config(), two_blocks()),
        ] {
            let model = F32Model::new_random_with_blocks(cfg, block, 7);
            let tokens: Vec<u32> = vec![0, 1, 2, 3];
            let (logits, cache) = model.forward(&tokens);
            assert_eq!(logits.len(), tokens.len() * cfg.vocab);
            assert_eq!(cache.seq, tokens.len());

            let (_, d_logits) = F32Model::cross_entropy(&logits, &tokens, cfg.vocab);
            let grads = model.backward(&cache, &d_logits);

            let params = model.tensors();
            let grad_tensors = grads.tensors();
            assert_eq!(params.len(), grad_tensors.len());

            let mut sum = 0usize;
            for ((name, p), (gname, g)) in params.iter().zip(grad_tensors.iter()) {
                assert_eq!(name, gname);
                assert_eq!(p.len(), g.len(), "gradient length mismatch for {}", name);
                sum += p.len();
            }
            assert_eq!(model.param_count(), sum);

            // Adam state must be sized to the same layout.
            let adam = Adam::new(&model);
            assert_eq!(adam.m.len(), model.param_count());
            assert_eq!(adam.v.len(), model.param_count());
        }
    }

    #[test]
    fn cross_entropy_uses_the_unshifted_window() {
        let vocab = 4usize;
        let tokens = vec![0u32, 1, 2, 3];
        let mut logits = vec![0.0f32; tokens.len() * vocab];
        for t in 0..tokens.len() - 1 {
            logits[t * vocab + tokens[t + 1] as usize] = 10.0;
        }
        let (loss, _) = F32Model::cross_entropy(&logits, &tokens, vocab);
        assert!(
            loss < 0.01,
            "unshifted window must be nearly free, got {loss}"
        );
        let shifted_logits = &logits[..(tokens.len() - 1) * vocab];
        let (wrong, _) = F32Model::cross_entropy(shifted_logits, &tokens[1..], vocab);
        assert!(
            wrong > 1.0,
            "a pre-shifted window double-shifts, got {wrong}"
        );
    }

    /// SHA-256 of the raw f32 little-endian bytes.
    fn logits_sha256(logits: &[f32]) -> String {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        for value in logits {
            hasher.update(value.to_le_bytes());
        }
        hasher
            .finalize()
            .iter()
            .map(|b| format!("{:02x}", b))
            .collect()
    }

    /// Criterion: the default config is the original full-attention model.
    /// The digest was captured from `origin/main` (128225f) with this exact
    /// shape, seed and token list before the hybrid branch existed.
    #[test]
    fn full_attention_default_is_unchanged() {
        assert_eq!(AttentionPattern::default(), AttentionPattern::Full);
        let cfg = F32Config {
            hidden: 8,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            intermediate: 16,
            vocab: 16,
            max_seq: 4,
            rope_theta: 10_000.0,
            eps: 1e-6,
            visits: 1,
            experts: 1,
            tie_embeddings: false,
            attention: AttentionPattern::Full,
        };
        let model = F32Model::new_random(cfg, 0x1234_5678);
        assert_eq!(model.param_count(), 1506);
        assert!(
            model
                .layers
                .iter()
                .all(|l| l.attention_kind == AttentionKind::Full && l.linear_gate.is_empty()),
            "the default path must not add linear-attention state or parameters"
        );
        let tokens = [1u32, 4, 2, 7];
        let (logits, _) = model.forward(&tokens);
        assert_eq!(
            logits_sha256(&logits),
            "bda360477b032d5838bcf630d56076c9b365ab7a87e509e4e0644c0f0ecd45ae",
            "default full-attention logits changed from origin/main"
        );
    }

    /// Criterion: a 3:1 config builds and completes one forward+backward step
    /// with finite values and consistent shapes. This is plumbing, not a
    /// quality result.
    #[test]
    fn a_3_to_1_hybrid_config_builds_and_runs_a_step() {
        let cfg = F32Config {
            hidden: 8,
            num_layers: 4,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            intermediate: 16,
            vocab: 16,
            max_seq: 8,
            rope_theta: 10_000.0,
            eps: 1e-6,
            visits: 1,
            experts: 1,
            tie_embeddings: false,
            attention: AttentionPattern::Hybrid3To1,
        };
        let model = F32Model::new_random(cfg, 0x5EED_0007);
        assert_eq!(model.param_count(), cfg.param_count());
        assert_eq!(
            model
                .layers
                .iter()
                .filter(|l| l.attention_kind == AttentionKind::Linear)
                .count(),
            3
        );
        for layer in &model.layers {
            match layer.attention_kind {
                AttentionKind::Linear => {
                    assert_eq!(layer.linear_gate.len(), cfg.hidden * 2 * cfg.num_kv_heads)
                }
                AttentionKind::Full => assert!(layer.linear_gate.is_empty()),
            }
        }

        let tokens: Vec<u32> = vec![1, 4, 2, 7, 3, 5, 6, 0];
        let (logits, cache) = model.forward(&tokens);
        assert_eq!(logits.len(), tokens.len() * cfg.vocab);
        assert!(logits.iter().all(|v| v.is_finite()), "logits contain NaN");

        let (loss, d_logits) = F32Model::cross_entropy(&logits, &tokens, cfg.vocab);
        assert!(loss.is_finite(), "hybrid loss is not finite: {loss}");
        let grads = model.backward(&cache, &d_logits);
        let params = model.tensors();
        let grad_tensors = grads.tensors();
        assert_eq!(params.len(), grad_tensors.len());
        for ((name, p), (gname, g)) in params.iter().zip(grad_tensors.iter()) {
            assert_eq!(name, gname);
            assert_eq!(p.len(), g.len(), "shape mismatch for {name}");
            assert!(
                g.iter().all(|v| v.is_finite()),
                "gradient for {name} contains NaN"
            );
        }
        let linear_gate_grads: Vec<&Vec<f32>> = grads
            .layers
            .iter()
            .zip(model.layers.iter())
            .filter(|(_, p)| p.attention_kind == AttentionKind::Linear)
            .map(|(g, _)| &g.linear_gate)
            .collect();
        assert_eq!(linear_gate_grads.len(), 3);
        assert!(
            linear_gate_grads
                .iter()
                .all(|g| g.iter().any(|v| *v != 0.0)),
            "linear-attention gates received no gradient"
        );

        // The running state per layer is independent of sequence length.
        let state_bytes =
            crate::model::linear_attention::state_bytes_per_layer(cfg.num_kv_heads, cfg.head_dim);
        assert_eq!(state_bytes, 4 * 4 * std::mem::size_of::<f32>());
        let (_, short_cache) = model.forward(&tokens[..1]);
        let linear = short_cache
            .layers
            .iter()
            .find_map(|c| c.linear_cache.as_ref())
            .expect("a linear layer must leave a cache");
        assert_eq!(linear.running_state_bytes(), state_bytes);
    }

    // -----------------------------------------------------------------------
    // DMTP: native multi-token prediction (arXiv 2611.37561)
    // -----------------------------------------------------------------------

    /// Total training objective with the MTP module active: main CE plus the
    /// weighted auxiliary CE. Used by the finite-difference check below.
    fn total_loss_with_mtp(model: &F32Model, tokens: &[u32]) -> f64 {
        let vocab = model.config.vocab;
        let (logits, cache) = model.forward(tokens);
        let (main, _) = F32Model::cross_entropy(&logits, tokens, vocab);
        let (aux, _) = model.mtp_loss_and_dlogits(&cache, tokens, vocab);
        (main as f64) + (aux as f64)
    }

    /// The MTP module's parameters must receive correct gradients: finite
    /// differences of the total loss match the analytic gradients of
    /// `mtp.norm` and `mtp.proj`.
    #[test]
    fn gradient_check_mtp() {
        let cfg = tiny_config(2, 1);
        let mut model =
            F32Model::new_random_with_blocks(cfg.clone(), F32BlockConfig::plain(), 0x5EED_00E1);
        model.set_mtp(0.5, 0xD471);
        let tokens: Vec<u32> = (0..cfg.max_seq)
            .map(|t| ((t * 3 + 1) % cfg.vocab) as u32)
            .collect();

        let (logits, cache) = model.forward(&tokens);
        let (main, d_main) = F32Model::cross_entropy(&logits, &tokens, cfg.vocab);
        let (_aux, d_mtp) = model.mtp_loss_and_dlogits(&cache, &tokens, cfg.vocab);
        assert!(main.is_finite(), "main loss not finite");
        let grads = model.backward_with_mtp(&cache, &d_main, &d_mtp);

        let eps = 1e-3f64;
        // Check a spread of indices across both MTP tensors.
        for (tensor_idx, name) in [
            (model.tensors().len() - 2, "mtp.norm"),
            (model.tensors().len() - 1, "mtp.proj"),
        ] {
            let params = model.tensors()[tensor_idx].1.to_vec();
            let g = match name {
                "mtp.norm" => grads.mtp_norm_w.clone(),
                _ => grads.mtp_proj.clone(),
            };
            assert_eq!(params.len(), g.len(), "{name} shape mismatch");
            let indices = pick_indices(params.len(), 6, 0x5EED ^ (tensor_idx as u64));
            for &i in &indices {
                let orig = params[i];
                model.set_tensor_elem(tensor_idx, i, ((orig as f64) + eps) as f32);
                let plus = total_loss_with_mtp(&model, &tokens);
                model.set_tensor_elem(tensor_idx, i, ((orig as f64) - eps) as f32);
                let minus = total_loss_with_mtp(&model, &tokens);
                model.set_tensor_elem(tensor_idx, i, orig);
                let numeric = (plus - minus) / (2.0 * eps);
                let analytic = g[i] as f64;
                let limit = 1e-2 + 1e-2 * numeric.abs();
                assert!(
                    (analytic - numeric).abs() <= limit,
                    "{name}[{i}]: analytic {analytic} vs numeric {numeric}"
                );
            }
        }
    }

    /// `propose_mtp_token` must reproduce the MTP logits row that forward
    /// computed for the same (hidden state, next token) pair.
    #[test]
    fn mtp_proposal_matches_forward() {
        let cfg = tiny_config(2, 1);
        let mut model =
            F32Model::new_random_with_blocks(cfg.clone(), F32BlockConfig::plain(), 0x5EED_00E2);
        model.set_mtp(1.0, 0xD471);
        let tokens: Vec<u32> = (0..cfg.max_seq)
            .map(|t| ((t * 5 + 2) % cfg.vocab) as u32)
            .collect();
        let vocab = cfg.vocab;

        let (logits, cache) = model.forward(&tokens);
        let rows = cache.mtp_logits.len() / vocab;
        assert!(rows > 0, "test sequence must produce MTP rows");
        // Row t of the cached MTP logits comes from (h_final[t], emb(t+1));
        // the proposal API must agree with it.
        let t = rows / 2;
        let proposal = model.propose_mtp_token(
            &cache.h_final[t * cfg.hidden..(t + 1) * cfg.hidden],
            tokens[t + 1],
        );
        let cached = &cache.mtp_logits[t * vocab..(t + 1) * vocab];
        assert_eq!(proposal.len(), vocab);
        for (p, c) in proposal.iter().zip(cached.iter()) {
            assert!((p - c).abs() < 1e-5, "proposal {p} != forward {c}");
        }
        // And the logits themselves must be finite.
        assert!(logits.iter().all(|z| z.is_finite()));
    }

    /// The MTP path must train: loss decreases over steps on a fixed
    /// sequence, and the module's parameters move.
    #[test]
    fn mtp_training_reduces_loss() {
        let cfg = tiny_config(2, 2);
        let mut model =
            F32Model::new_random_with_blocks(cfg.clone(), F32BlockConfig::plain(), 0x5EED_00E3);
        model.set_mtp(0.5, 0xD471);
        let tokens: Vec<u32> = (0..cfg.max_seq).map(|t| ((t % 4) + 1) as u32).collect();

        let mut adam = Adam::new(&model);
        let proj_before = model.mtp.as_ref().unwrap().proj.clone();
        let mut first = f32::NAN;
        let mut last = f32::NAN;
        for step in 0..30 {
            let (logits, cache) = model.forward(&tokens);
            let (main, d_main) = F32Model::cross_entropy(&logits, &tokens, cfg.vocab);
            let (_aux, d_mtp) = model.mtp_loss_and_dlogits(&cache, &tokens, cfg.vocab);
            if step == 0 {
                first = main + _aux;
            }
            last = main + _aux;
            let grads = model.backward_with_mtp(&cache, &d_main, &d_mtp);
            adam.step(&mut model, &grads, 1e-2, 0.9, 0.999, 1e-8);
        }
        assert!(
            first.is_finite() && last.is_finite(),
            "loss not finite: {first} -> {last}"
        );
        assert!(last < first, "loss did not decrease: {first} -> {last}");
        let proj_after = model.mtp.as_ref().unwrap().proj.clone();
        assert!(
            proj_before != proj_after,
            "MTP projection did not move during training"
        );
    }

    // -----------------------------------------------------------------------
    // Adaptive-depth halting (ACT + ponder loss)
    // -----------------------------------------------------------------------

    fn digest_f32(h: &mut u64, x: f32) {
        *h ^= x.to_bits() as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }

    /// With `halting` absent the forward/backward path must remain exactly the
    /// historic fixed-depth path: the logits and every gradient tensor hash to
    /// the same 64-bit digest. The digest was recorded on `main`.
    #[test]
    fn halting_absent_forward_and_backward_are_bit_identical() {
        let mut cfg = tiny_config(2, 1);
        cfg.visits = 2;
        let model =
            F32Model::new_random_with_blocks(cfg.clone(), F32BlockConfig::plain(), 0x5EED_00A1);
        let tokens: Vec<u32> = (0..cfg.max_seq)
            .map(|t| ((t * 3 + 1) % cfg.vocab) as u32)
            .collect();
        let (logits, cache) = model.forward(&tokens);
        let (_, d_logits) = F32Model::cross_entropy(&logits, &tokens, cfg.vocab);
        let grads = model.backward(&cache, &d_logits);

        assert!(cache.halting_weights.is_empty());
        assert!(cache.halting_hidden.is_empty());
        assert!(cache.halting_halt_visit.is_empty());
        assert!(grads.halting_head_weight.is_empty());
        assert!(grads.halting_head_bias.is_empty());

        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for &z in &logits {
            digest_f32(&mut h, z);
        }
        for (_, g) in grads.tensors() {
            for &z in g {
                digest_f32(&mut h, z);
            }
        }
        // Recorded from the pre-halting trainer on the same seed/tokens.
        assert_eq!(
            h, 0x9AC3_65C9_333D_D3FA,
            "fixed-depth logits/gradients changed; digest {:#018x}",
            h
        );
    }

    fn total_loss_with_halting(model: &F32Model, tokens: &[u32]) -> f64 {
        let vocab = model.config.vocab;
        let (logits, cache) = model.forward(tokens);
        let (main, _) = F32Model::cross_entropy(&logits, tokens, vocab);
        let ponder_weight = model
            .halting
            .as_ref()
            .map(|h| h.config.ponder_weight as f64)
            .unwrap_or(0.0);
        let mut ponder = 0.0f64;
        if model.halting.is_some() {
            for t in 0..cache.seq {
                let row = &cache.halting_weights[t];
                let halted_v =
                    cache.halting_halt_visit[t].unwrap_or_else(|| row.len().saturating_sub(1));
                let (loss, _) = ponder_loss(&row[..=halted_v], None);
                ponder += loss as f64;
            }
        }
        main as f64 + ponder_weight * ponder
    }

    /// Finite-difference check of `halting_head.weight` and
    /// `halting_head.bias` through the full halting forward/backward, with
    /// the end-task blend path and the ponder penalty both active.
    #[test]
    fn gradient_check_halting_head() {
        let mut cfg = tiny_config(1, 1);
        cfg.visits = 3;
        let mut model =
            F32Model::new_random_with_blocks(cfg.clone(), F32BlockConfig::plain(), 0x5EED_00A2);
        let config = HaltingConfig {
            max_visits: 0,
            threshold: 0.9,
            ponder_weight: 0.25,
            min_visits: 2,
        };
        model.set_halting(config, 0xAA11);
        let tokens: Vec<u32> = (0..cfg.max_seq)
            .map(|t| ((t * 3 + 1) % cfg.vocab) as u32)
            .collect();

        let (logits, cache) = model.forward(&tokens);
        let (main, d_logits) = F32Model::cross_entropy(&logits, &tokens, cfg.vocab);
        assert!(main.is_finite());
        let grads = model.backward_with_halting(&cache, &d_logits);
        assert_eq!(grads.halting_head_weight.len(), cfg.hidden);
        assert_eq!(grads.halting_head_bias.len(), 1);

        let names: Vec<String> = model.tensors().into_iter().map(|(n, _)| n).collect();
        let weight_idx = names
            .iter()
            .position(|n| n == "halting_head.weight")
            .expect("halting_head.weight tensor");
        let bias_idx = names
            .iter()
            .position(|n| n == "halting_head.bias")
            .expect("halting_head.bias tensor");

        let eps = 1e-3f64;
        for i in 0..cfg.hidden {
            let orig = model.get_tensor_elem(weight_idx, i);
            model.set_tensor_elem(weight_idx, i, (orig as f64 + eps) as f32);
            let plus = total_loss_with_halting(&model, &tokens);
            model.set_tensor_elem(weight_idx, i, (orig as f64 - eps) as f32);
            let minus = total_loss_with_halting(&model, &tokens);
            model.set_tensor_elem(weight_idx, i, orig);
            let numeric = (plus - minus) / (2.0 * eps);
            let analytic = grads.halting_head_weight[i] as f64;
            println!("halting_head.weight[{i}]: analytic={analytic:.6} numeric={numeric:.6}");
            let limit = 1e-3 + 1e-3 * numeric.abs();
            assert!(
                (analytic - numeric).abs() <= limit,
                "halting_head.weight[{i}]: analytic {analytic} vs numeric {numeric}"
            );
        }

        let orig_bias = model.get_tensor_elem(bias_idx, 0);
        model.set_tensor_elem(bias_idx, 0, (orig_bias as f64 + eps) as f32);
        let plus = total_loss_with_halting(&model, &tokens);
        model.set_tensor_elem(bias_idx, 0, (orig_bias as f64 - eps) as f32);
        let minus = total_loss_with_halting(&model, &tokens);
        model.set_tensor_elem(bias_idx, 0, orig_bias);
        let numeric = (plus - minus) / (2.0 * eps);
        let analytic = grads.halting_head_bias[0] as f64;
        println!("halting_head.bias: analytic={analytic:.6} numeric={numeric:.6}");
        let limit = 1e-3 + 1e-3 * numeric.abs();
        assert!(
            (analytic - numeric).abs() <= limit,
            "halting_head.bias: analytic {analytic} vs numeric {numeric}"
        );
    }

    /// One optimizer step on a ponder-weighted halting model must move the
    /// halting head parameters through `tensors()` / `Gradients::tensors()`.
    #[test]
    fn halting_head_receives_optimizer_step() {
        let mut cfg = tiny_config(2, 1);
        cfg.visits = 2;
        let mut model =
            F32Model::new_random_with_blocks(cfg.clone(), F32BlockConfig::plain(), 0x5EED_00A3);
        let config = HaltingConfig {
            max_visits: 0,
            threshold: 0.5,
            ponder_weight: 0.5,
            min_visits: 2,
        };
        model.set_halting(config, 0xAA12);
        let tokens: Vec<u32> = (0..cfg.max_seq)
            .map(|t| ((t * 5 + 2) % cfg.vocab) as u32)
            .collect();
        let mut adam = Adam::new(&model);
        let before_weight = model.halting.as_ref().expect("halting").head.weight.clone();
        let before_bias = model.halting.as_ref().expect("halting").head.bias;

        let (logits, cache) = model.forward(&tokens);
        let (_, d_logits) = F32Model::cross_entropy(&logits, &tokens, cfg.vocab);
        let grads = model.backward_with_halting(&cache, &d_logits);
        assert!(
            grads.halting_head_weight.iter().any(|&g| g != 0.0),
            "halting head weight gradient must be non-zero"
        );
        assert_ne!(
            grads.halting_head_bias[0], 0.0,
            "halting head bias gradient must be non-zero"
        );

        adam.step(&mut model, &grads, 1e-2, 0.9, 0.999, 1e-8);
        let after = model.halting.as_ref().expect("halting");
        assert_ne!(before_weight, after.head.weight, "head weight did not move");
        assert_ne!(before_bias, after.head.bias, "head bias did not move");
    }

    /// A token that halts on the first visit with a larger planned visit budget
    /// stops the whole loop once every position has halted; backward still
    /// handles the shorter cache against the full-width weight rows.
    #[test]
    fn halting_early_stop_backward_handles_shorter_cache() {
        let mut cfg = tiny_config(2, 1);
        cfg.visits = 3;
        let mut model =
            F32Model::new_random_with_blocks(cfg.clone(), F32BlockConfig::plain(), 0x5EED_00A4);
        let config = HaltingConfig {
            max_visits: 0,
            threshold: 0.0,
            ponder_weight: 0.1,
            min_visits: 1,
        };
        model.set_halting(config, 0xAA13);
        let tokens: Vec<u32> = (0..cfg.max_seq)
            .map(|t| ((t * 3 + 1) % cfg.vocab) as u32)
            .collect();
        let (logits, cache) = model.forward(&tokens);
        assert_eq!(
            cache.layers.len(),
            cfg.num_layers,
            "every position halts at visit 0"
        );
        assert_eq!(cache.halting_weights[0].len(), 3);
        assert!(cache.halting_halt_visit.iter().all(|v| *v == Some(0)));
        let (_, d_logits) = F32Model::cross_entropy(&logits, &tokens, cfg.vocab);
        let grads = model.backward_with_halting(&cache, &d_logits);
        assert!(grads
            .tensors()
            .iter()
            .all(|(_, g)| g.iter().all(|v| v.is_finite())));
        assert_eq!(grads.halting_head_weight.len(), cfg.hidden);
    }
}
