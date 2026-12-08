//! Qwen4-Exp model assembly: GGUF loading, caches and forward pass.
//!
//! The trunk is `embedding → PLE (layer 1) → 40 × HC block → final HC head →
//! tied logits`, using the `qwen4_*` primitives. Trunk matrices are memory-mapped
//! [`QuantTensor`]s; the 20.5B-value PLE table is a `PreadRowSource` and is never
//! materialised.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use memmap2::{Mmap, MmapOptions};

use crate::error::{FerrisResError, Result};
use crate::model::gguf::{load_gguf, GgufFile};
use crate::model::hyper_connection::{self, HyperConnection};
use crate::model::quant_gemv::QuantTensor;
use crate::model::qwen4_attention;
use crate::model::qwen4_attention::{AttentionKvCache, FullAttentionConfig, FullAttentionWeights};
use crate::model::qwen4_exp::{Qwen4ExpConfig, Qwen4ExpTensor};
use crate::model::qwen4_hc_block::init_streams;
use crate::model::qwen4_matrix::{Qwen4ExpertMatrix, Qwen4Matrix};
use crate::model::qwen4_moe::{self, MoeConfig, MoeWeights};
use crate::model::qwen4_ple::{PleLookup, PleTable, PreadRowSource};
use crate::model::qwen4_ple_layer;
use crate::model::qwen4_ple_layer::{PleConvState, PleLayerConfig, PleLayerWeights};
use crate::model::qwen4_qsa::{prepare_query, QsaCache, QsaConfig};
use crate::model::qwen4_rope::MRopePosition;
use crate::model::qwen4_ssm;
use crate::model::qwen4_ssm::{SsmConfig, SsmState, SsmWeights};

struct Loader {
    gguf: GgufFile,
    map: Arc<Mmap>,
}

impl Loader {
    fn new(path: &Path) -> Result<Self> {
        let gguf = load_gguf(path)?;
        let file = File::open(path)?;
        let map = unsafe { MmapOptions::new().map(&file)? };
        Ok(Self {
            gguf,
            map: Arc::new(map),
        })
    }

    fn info(&self, name: &str) -> Result<&crate::model::gguf::GgufTensorInfo> {
        self.gguf
            .tensor_infos
            .get(name)
            .ok_or_else(|| FerrisResError::Shape(format!("missing GGUF tensor '{}'", name)))
    }

    fn quant(&self, name: &str, rows: usize, cols: usize) -> Result<QuantTensor> {
        let info = self.info(name)?;
        if info.dimensions.len() < 2
            || info.dimensions[0] as usize != cols
            || info.dimensions[1] as usize != rows
        {
            return Err(FerrisResError::Shape(format!(
                "tensor '{}' has dims {:?}, expected [{}, {}]",
                name, info.dimensions, cols, rows
            )));
        }
        let offset = usize::try_from(self.gguf.data_offset + info.offset)
            .map_err(|_| FerrisResError::Shape("tensor offset does not fit usize".into()))?;
        QuantTensor::from_mmap(self.map.clone(), offset, info.ggml_type, rows, cols)
            .map_err(FerrisResError::Shape)
    }

    fn quant_exps_tensor(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        n_expert: usize,
    ) -> Result<QuantTensor> {
        let info = self.info(name)?;
        if info.dimensions.len() < 3
            || info.dimensions[0] as usize != cols
            || info.dimensions[1] as usize != rows
            || info.dimensions[2] as usize != n_expert
        {
            return Err(FerrisResError::Shape(format!(
                "tensor '{}' has dims {:?}, expected [{}, {}, {}]",
                name, info.dimensions, cols, rows, n_expert
            )));
        }
        let offset = usize::try_from(self.gguf.data_offset + info.offset)
            .map_err(|_| FerrisResError::Shape("tensor offset does not fit usize".into()))?;
        QuantTensor::from_mmap(
            self.map.clone(),
            offset,
            info.ggml_type,
            rows * n_expert,
            cols,
        )
        .map_err(FerrisResError::Shape)
    }

    fn f32(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.gguf.load_tensor(name)?.data)
    }

    fn f32_len(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let v = self.f32(name)?;
        if v.len() != len {
            return Err(FerrisResError::Shape(format!(
                "tensor '{}' has {} values, expected {}",
                name,
                v.len(),
                len
            )));
        }
        Ok(v)
    }
}

struct HcWeights {
    norm: Vec<f32>,
    down_inject: QuantTensor,
    up: QuantTensor,
}

struct SsmWeightsOwned {
    wqkv: QuantTensor,
    wba: QuantTensor,
    dt: Vec<f32>,
    a: Vec<f32>,
    conv: Vec<f32>,
    norm: Vec<f32>,
    out: QuantTensor,
}

struct AttnWeightsOwned {
    wq: QuantTensor,
    wk: QuantTensor,
    wv: QuantTensor,
    wo: QuantTensor,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    indexer_q: QuantTensor,
    indexer_k: QuantTensor,
    indexer_q_norm: Vec<f32>,
    indexer_k_norm: Vec<f32>,
}

struct MoeWeightsOwned {
    router: QuantTensor,
    gate_exps: QuantTensor,
    up_exps: QuantTensor,
    down_exps: QuantTensor,
    gate_inp_shexp: Vec<f32>,
    gate_shexp: QuantTensor,
    up_shexp: QuantTensor,
    down_shexp: QuantTensor,
}

struct PleWeightsOwned {
    key: QuantTensor,
    value: QuantTensor,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv1d: Vec<f32>,
}

struct LayerWeights {
    hc_attn: HcWeights,
    hc_ffn: HcWeights,
    ssm: Option<SsmWeightsOwned>,
    attn: Option<AttnWeightsOwned>,
    moe: MoeWeightsOwned,
    ple: Option<PleWeightsOwned>,
}

struct LayerCache {
    kv: Option<AttentionKvCache>,
    qsa: Option<QsaCache>,
    ssm: Option<SsmState>,
    ple_conv: Option<PleConvState>,
}

/// Loaded Qwen4-Exp model with persistent inference caches.
pub struct Qwen4ExpModel {
    pub cfg: Qwen4ExpConfig,
    hc: HyperConnection,
    attn_cfg: FullAttentionConfig,
    ssm_cfg: SsmConfig,
    moe_cfg: MoeConfig,
    qsa_cfg: QsaConfig,
    ple_layer_cfg: Option<PleLayerConfig>,
    token_embd: QuantTensor,
    output: QuantTensor,
    output_hc_norm: Vec<f32>,
    output_hc_down: QuantTensor,
    output_hc_up: QuantTensor,
    layers: Vec<LayerWeights>,
    caches: Vec<LayerCache>,
    ple: Option<PleLookup<PreadRowSource>>,
    moe_scratch: qwen4_moe::MoeScratch,
    token_history: Vec<u32>,
    n_past: usize,
}

/// Install the persistent worker pool used by the fused GEMV kernels. Safe to
/// call once; a pool that was already initialised keeps its size.
pub fn init_threads(threads: usize) {
    let threads = threads.max(1);
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("ferris-qwen4-{i}"))
        .build_global();
}

/// Phase timings for one `forward_tokens` call, printed only when
/// `FERRISRES_QWEN4_PROFILE` is set.
const PROF_EMBED: usize = 0;
const PROF_PLE_LOOKUP: usize = 1;
const PROF_PLE_LAYER: usize = 2;
const PROF_HC_MIX: usize = 3;
const PROF_ATTN: usize = 4;
const PROF_SSM: usize = 5;
const PROF_MOE: usize = 6;
const PROF_HC_COMBINE: usize = 7;
const PROF_HEAD: usize = 8;
const PROF_N: usize = 9;

impl Qwen4ExpModel {
    pub fn load(path: &Path) -> Result<Self> {
        let loader = Loader::new(path)?;
        let cfg = Qwen4ExpConfig::from_gguf(&loader.gguf)?.ok_or_else(|| {
            FerrisResError::Unsupported(format!(
                "'{}' is not a qwen4exp GGUF (arch '{}')",
                path.display(),
                loader.gguf.architecture()
            ))
        })?;
        let n_embd = cfg.n_embd;
        let hc_dim = cfg.hc_dim();
        let n_layer = cfg.n_layer_all;
        let n_trunk = cfg.n_layer;
        let attn_cfg = FullAttentionConfig::from_model(&cfg)?;
        let ssm_cfg = SsmConfig {
            n_embd,
            d_inner: cfg.ssm_d_inner,
            n_group: cfg.ssm_n_group,
            n_v_heads: cfg.ssm_dt_rank,
            d_state: cfg.ssm_d_state,
            d_conv: cfg.ssm_d_conv,
            eps: cfg.norm_rms_eps,
        };
        ssm_cfg.validate()?;
        let moe_cfg = MoeConfig {
            n_embd,
            n_expert: cfg.n_expert,
            n_expert_used: cfg.n_expert_used,
            n_ff_exp: cfg.n_ff_exp,
            n_ff_shexp: cfg.n_ff_shexp,
            expert_weights_scale: 1.0,
            weights_norm_eps: 0.0,
        };
        moe_cfg.validate()?;
        let qsa_cfg = QsaConfig::from_model(&cfg)?;
        let ple_layer_cfg = PleLayerConfig::from_model(&cfg)?;
        let hc = HyperConnection::new(n_embd, cfg.hc_mult, cfg.hc_low_rank)?;

        let token_name = Qwen4ExpTensor::TokenEmbd.name(None)?;
        let token_embd = loader.quant(&token_name, cfg_vocab(&loader, &token_name)?, n_embd)?;
        let output = match loader.info("output.weight") {
            Ok(info) => {
                if info.dimensions.len() >= 2 {
                    loader.quant("output.weight", info.dimensions[1] as usize, n_embd)?
                } else {
                    token_embd.clone()
                }
            }
            Err(_) => token_embd.clone(),
        };

        let output_hc_norm = loader.f32_len(&Qwen4ExpTensor::OutputHcNorm.name(None)?, hc_dim)?;
        let output_hc_down = loader.quant(
            &Qwen4ExpTensor::OutputHcDown.name(None)?,
            cfg.hc_low_rank,
            hc_dim,
        )?;
        let output_hc_up = loader.quant(
            &Qwen4ExpTensor::OutputHcUp.name(None)?,
            hc_dim,
            cfg.hc_low_rank,
        )?;

        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let hc_dim = cfg.hc_dim();
            let hc_attn = load_hc(&loader, il, HcKind::Attn, hc_dim, cfg.hc_low_rank)?;
            let hc_ffn = load_hc(&loader, il, HcKind::Ffn, hc_dim, cfg.hc_low_rank)?;
            let ssm = if cfg.is_recurrent(il) {
                Some(load_ssm(&loader, il, &cfg)?)
            } else {
                None
            };
            let attn = if cfg.is_full_attention(il) {
                Some(load_attn(&loader, il, &cfg)?)
            } else {
                None
            };
            let moe = load_moe(&loader, il, &cfg)?;
            let ple = if cfg.has_ple(il) {
                Some(load_ple(&loader, il, &cfg)?)
            } else {
                None
            };
            layers.push(LayerWeights {
                hc_attn,
                hc_ffn,
                ssm,
                attn,
                moe,
                ple,
            });
        }

        let ple = if let Some(ple_cfg) = &cfg.ple {
            let table = PleTable::pread_gguf(&loader.gguf, "per_layer_token_embd.weight")?;
            Some(PleLookup::new(ple_cfg.clone(), table)?)
        } else {
            None
        };

        if n_trunk == 0 {
            return Err(FerrisResError::Shape("qwen4exp has no trunk layers".into()));
        }

        let mut caches = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            caches.push(LayerCache {
                kv: if cfg.is_full_attention(il) {
                    Some(AttentionKvCache::new(&attn_cfg))
                } else {
                    None
                },
                qsa: if cfg.is_full_attention(il) && cfg.indexer_kpool > 0 {
                    Some(QsaCache::new(qsa_cfg.clone())?)
                } else {
                    None
                },
                ssm: if cfg.is_recurrent(il) {
                    Some(SsmState::new(&ssm_cfg))
                } else {
                    None
                },
                ple_conv: if cfg.has_ple(il) {
                    ple_layer_cfg.as_ref().map(PleConvState::new)
                } else {
                    None
                },
            });
        }

        let moe_scratch = qwen4_moe::MoeScratch::new(&moe_cfg);
        Ok(Self {
            cfg,
            hc,
            attn_cfg,
            ssm_cfg,
            moe_cfg,
            qsa_cfg,
            ple_layer_cfg,
            token_embd,
            output,
            output_hc_norm,
            output_hc_down,
            output_hc_up,
            layers,
            caches,
            ple,
            moe_scratch,
            token_history: Vec::new(),
            n_past: 0,
        })
    }

    pub fn n_past(&self) -> usize {
        self.n_past
    }

    pub fn reset(&mut self) {
        self.token_history.clear();
        self.n_past = 0;
        for (il, cache) in self.caches.iter_mut().enumerate() {
            if let Some(kv) = cache.kv.as_mut() {
                *kv = AttentionKvCache::new(&self.attn_cfg);
            }
            if let Some(qsa) = cache.qsa.as_mut() {
                *qsa = QsaCache::new(self.qsa_cfg.clone()).expect("valid QSA config");
            }
            if let Some(ssm) = cache.ssm.as_mut() {
                ssm.reset();
            }
            if let Some(ple) = cache.ple_conv.as_mut() {
                ple.reset();
            }
            let _ = il;
        }
    }

    /// Prefill a prompt (or continue it) and return the last token's logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.forward_tokens(tokens)
    }

    /// Decode one token and return its logits.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.forward_tokens(&[token])
    }

    fn forward_tokens(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(FerrisResError::Shape("empty qwen4exp input".into()));
        }
        let t = tokens.len();
        let n_embd = self.cfg.n_embd;
        let prof_on = std::env::var_os("FERRISRES_QWEN4_PROFILE").is_some();
        let mut prof = [0.0f64; PROF_N];
        let total_start = Instant::now();
        let mut phase = Instant::now();

        // Token embedding.
        let mut embedding = vec![0.0f32; t * n_embd];
        for (j, &tok) in tokens.iter().enumerate() {
            let row = tok as usize;
            if row >= self.token_embd.rows {
                return Err(FerrisResError::Shape(format!(
                    "token id {} is outside the vocabulary ({} rows)",
                    tok, self.token_embd.rows
                )));
            }
            self.token_embd
                .row_f32_into(row, &mut embedding[j * n_embd..(j + 1) * n_embd]);
        }
        if prof_on {
            prof[PROF_EMBED] += phase.elapsed().as_secs_f64();
            phase = Instant::now();
        }

        let positions: Vec<MRopePosition> = (0..t)
            .map(|j| MRopePosition::text((self.n_past + j) as i64))
            .collect();

        // PLE n-gram embeddings (hash runs host-side, rows are read lazily).
        let ple_emb = if let (Some(ple), Some(ple_cfg)) = (&self.ple, &self.cfg.ple) {
            let n_prev = ple_cfg.n_prev();
            let mut full = Vec::with_capacity(self.token_history.len() + t);
            full.extend_from_slice(&self.token_history);
            full.extend_from_slice(tokens);
            let mut prev = vec![-1i32; t * n_prev];
            for j in 0..t {
                let g = self.n_past + j;
                for s in 1..=n_prev {
                    let idx = g as isize - s as isize;
                    prev[j * n_prev + (n_prev - s)] = if idx < 0 {
                        -1
                    } else {
                        full[idx as usize] as i32
                    };
                }
            }
            let toks: Vec<i32> = tokens.iter().map(|&x| x as i32).collect();
            Some(ple.embed(&toks, &prev)?)
        } else {
            None
        };
        if prof_on {
            prof[PROF_PLE_LOOKUP] += phase.elapsed().as_secs_f64();
            phase = Instant::now();
        }

        let mut res = init_streams(&embedding, n_embd, self.cfg.hc_mult, t)?;

        for il in 0..self.cfg.n_layer {
            let layer = &self.layers[il];
            let cache = &mut self.caches[il];
            phase = Instant::now();

            if let (Some(ple_w), Some(ple_cfg), Some(ple_emb), Some(state)) = (
                layer.ple.as_ref(),
                self.ple_layer_cfg.as_ref(),
                ple_emb.as_ref(),
                cache.ple_conv.as_mut(),
            ) {
                let weights = PleLayerWeights {
                    key: Qwen4Matrix::Quant(&ple_w.key),
                    value: Qwen4Matrix::Quant(&ple_w.value),
                    norm_key: &ple_w.norm_key,
                    norm_query: &ple_w.norm_query,
                    norm_conv: &ple_w.norm_conv,
                    conv1d: &ple_w.conv1d,
                };
                res = qwen4_ple_layer::forward(ple_cfg, &weights, ple_emb, &res, state)?;
            }
            if prof_on {
                prof[PROF_PLE_LAYER] += phase.elapsed().as_secs_f64();
                phase = Instant::now();
            }

            let attn_mix = hyper_connection::mix_mat(
                self.hc,
                &res,
                &layer.hc_attn.norm,
                &Qwen4Matrix::Quant(&layer.hc_attn.down_inject),
                &Qwen4Matrix::Quant(&layer.hc_attn.up),
                t,
                self.cfg.norm_rms_eps,
            )?;
            if prof_on {
                prof[PROF_HC_MIX] += phase.elapsed().as_secs_f64();
                phase = Instant::now();
            }

            let is_ssm = layer.ssm.is_some();
            let token_out = if let Some(ssm_w) = &layer.ssm {
                let weights = SsmWeights {
                    wqkv_gate: Qwen4Matrix::Quant(&ssm_w.wqkv),
                    w_beta_alpha: Qwen4Matrix::Quant(&ssm_w.wba),
                    dt: &ssm_w.dt,
                    a: &ssm_w.a,
                    conv1d: &ssm_w.conv,
                    norm: &ssm_w.norm,
                    w_out: Qwen4Matrix::Quant(&ssm_w.out),
                };
                qwen4_ssm::forward(
                    &self.ssm_cfg,
                    &weights,
                    &attn_mix.mixed,
                    cache.ssm.as_mut().expect("SSM cache"),
                )?
            } else {
                let attn_w = layer.attn.as_ref().expect("full-attention weights");
                let mut masks = Vec::with_capacity(t);
                if let (Some(qsa), Some(_)) = (cache.qsa.as_mut(), layer.attn.as_ref()) {
                    let mut queries = Vec::with_capacity(t);
                    // Batch the indexer K/Q projections across the prompt; each
                    // row is then appended and prepared in token order.
                    let k_raw_all =
                        Qwen4Matrix::Quant(&attn_w.indexer_k).matmul(&attn_mix.mixed, t);
                    let q_all = Qwen4Matrix::Quant(&attn_w.indexer_q).matmul(&attn_mix.mixed, t);
                    let q_dim = self.qsa_cfg.n_heads * self.qsa_cfg.head_dim;
                    for j in 0..t {
                        let k_raw =
                            &k_raw_all[j * self.qsa_cfg.head_dim..(j + 1) * self.qsa_cfg.head_dim];
                        let token = qsa.append(0, positions[j], k_raw, &attn_w.indexer_k_norm)?;
                        let mut q = q_all[j * q_dim..(j + 1) * q_dim].to_vec();
                        prepare_query(
                            &mut q,
                            self.qsa_cfg.n_heads,
                            self.qsa_cfg.head_dim,
                            &attn_w.indexer_q_norm,
                            self.qsa_cfg.eps,
                            positions[j],
                            &self.qsa_cfg.rope,
                        )?;
                        queries.push((token, q));
                    }
                    let n_cells = qsa.n_cells();
                    for (token, q) in &queries {
                        masks.push(qsa.select(*token, q)?.mask(n_cells));
                    }
                } else {
                    // Dense fallback: causal mask over the KV cache.
                    let start = cache.kv.as_ref().map_or(0, |kv| kv.len());
                    for j in 0..t {
                        let mut m = vec![f32::NEG_INFINITY; start + t];
                        m[..=start + j].fill(0.0);
                        masks.push(m);
                    }
                }

                let weights = FullAttentionWeights {
                    wq: Qwen4Matrix::Quant(&attn_w.wq),
                    wk: Qwen4Matrix::Quant(&attn_w.wk),
                    wv: Qwen4Matrix::Quant(&attn_w.wv),
                    wo: Qwen4Matrix::Quant(&attn_w.wo),
                    q_norm: &attn_w.q_norm,
                    k_norm: &attn_w.k_norm,
                };
                qwen4_attention::forward(
                    &self.attn_cfg,
                    &weights,
                    &attn_mix.mixed,
                    cache.kv.as_mut().expect("attention KV cache"),
                    &masks,
                    &positions,
                )?
            };
            if prof_on {
                let bucket = if is_ssm { PROF_SSM } else { PROF_ATTN };
                prof[bucket] += phase.elapsed().as_secs_f64();
                phase = Instant::now();
            }

            let after_attn = hyper_connection::combine(
                &res,
                &token_out,
                &attn_mix.inject,
                n_embd,
                self.cfg.hc_mult,
                t,
            )?;
            if prof_on {
                prof[PROF_HC_COMBINE] += phase.elapsed().as_secs_f64();
                phase = Instant::now();
            }

            let ffn_mix = hyper_connection::mix_mat(
                self.hc,
                &after_attn,
                &layer.hc_ffn.norm,
                &Qwen4Matrix::Quant(&layer.hc_ffn.down_inject),
                &Qwen4Matrix::Quant(&layer.hc_ffn.up),
                t,
                self.cfg.norm_rms_eps,
            )?;
            if prof_on {
                prof[PROF_HC_MIX] += phase.elapsed().as_secs_f64();
                phase = Instant::now();
            }

            let moe_w = &layer.moe;
            let moe_weights = MoeWeights {
                router: Qwen4Matrix::Quant(&moe_w.router),
                gate_exps: Qwen4ExpertMatrix::Quant {
                    tensor: &moe_w.gate_exps,
                    rows: self.cfg.n_ff_exp,
                    cols: n_embd,
                    n_expert: self.cfg.n_expert,
                },
                up_exps: Qwen4ExpertMatrix::Quant {
                    tensor: &moe_w.up_exps,
                    rows: self.cfg.n_ff_exp,
                    cols: n_embd,
                    n_expert: self.cfg.n_expert,
                },
                down_exps: Qwen4ExpertMatrix::Quant {
                    tensor: &moe_w.down_exps,
                    rows: n_embd,
                    cols: self.cfg.n_ff_exp,
                    n_expert: self.cfg.n_expert,
                },
                gate_inp_shexp: Qwen4Matrix::f32(&moe_w.gate_inp_shexp, 1, n_embd),
                gate_shexp: Qwen4Matrix::Quant(&moe_w.gate_shexp),
                up_shexp: Qwen4Matrix::Quant(&moe_w.up_shexp),
                down_shexp: Qwen4Matrix::Quant(&moe_w.down_shexp),
            };
            let ffn_out = qwen4_moe::forward_with_scratch(
                &self.moe_cfg,
                &moe_weights,
                &ffn_mix.mixed,
                &mut self.moe_scratch,
            )?;
            if prof_on {
                prof[PROF_MOE] += phase.elapsed().as_secs_f64();
                phase = Instant::now();
            }

            res = hyper_connection::combine(
                &after_attn,
                &ffn_out,
                &ffn_mix.inject,
                n_embd,
                self.cfg.hc_mult,
                t,
            )?;
            if prof_on {
                prof[PROF_HC_COMBINE] += phase.elapsed().as_secs_f64();
                phase = Instant::now();
            }
        }

        // Final HC head mixer is the output norm.
        let normed = hyper_connection::mix_final_mat(
            self.hc,
            &res,
            &self.output_hc_norm,
            &Qwen4Matrix::Quant(&self.output_hc_down),
            &Qwen4Matrix::Quant(&self.output_hc_up),
            t,
            self.cfg.norm_rms_eps,
        )?;

        if prof_on {
            prof[PROF_HC_MIX] += phase.elapsed().as_secs_f64();
            phase = Instant::now();
        }

        let last = &normed[(t - 1) * n_embd..t * n_embd];
        let mut logits = vec![0.0f32; self.output.rows];
        self.output.gemv_into(last, &mut logits);
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(FerrisResError::Shape(
                "qwen4exp produced non-finite logits".into(),
            ));
        }
        if prof_on {
            prof[PROF_HEAD] += phase.elapsed().as_secs_f64();
            let names = [
                "embedding",
                "ple_lookup",
                "ple_layer",
                "hc_mix",
                "attn",
                "ssm",
                "moe",
                "hc_combine",
                "head",
            ];
            let total = total_start.elapsed().as_secs_f64();
            let mut line = format!("qwen4 profile: tokens={} total={:.3}s", t, total);
            for (i, name) in names.iter().enumerate() {
                line.push_str(&format!(
                    " {}={:.3}s({:.0}%)",
                    name,
                    prof[i],
                    if total > 0.0 {
                        100.0 * prof[i] / total
                    } else {
                        0.0
                    }
                ));
            }
            eprintln!("{}", line);
        }

        self.token_history.extend_from_slice(tokens);
        self.n_past += t;
        Ok(logits)
    }

    /// MTP is loaded in the tensor map but not wired into generation yet.
    pub fn supports_mtp(&self) -> bool {
        self.cfg.n_nextn > 0
    }
}

fn cfg_vocab(loader: &Loader, token_name: &str) -> Result<usize> {
    let info = loader.info(token_name)?;
    if info.dimensions.len() < 2 {
        return Err(FerrisResError::Shape(format!(
            "token embedding '{}' is not 2-D",
            token_name
        )));
    }
    Ok(info.dimensions[1] as usize)
}

fn prefix_name(t: Qwen4ExpTensor, il: usize) -> Result<String> {
    t.name(Some(il))
}

fn load_hc(
    loader: &Loader,
    il: usize,
    kind: HcKind,
    hc_dim: usize,
    low_rank: usize,
) -> Result<HcWeights> {
    let (norm, down, up) = match kind {
        HcKind::Attn => (
            Qwen4ExpTensor::HcAttnNorm,
            Qwen4ExpTensor::HcAttnDownInject,
            Qwen4ExpTensor::HcAttnUp,
        ),
        HcKind::Ffn => (
            Qwen4ExpTensor::HcFfnNorm,
            Qwen4ExpTensor::HcFfnDownInject,
            Qwen4ExpTensor::HcFfnUp,
        ),
    };
    Ok(HcWeights {
        norm: loader.f32_len(&prefix_name(norm, il)?, hc_dim)?,
        down_inject: loader.quant(&prefix_name(down, il)?, low_rank + 4, hc_dim)?,
        up: loader.quant(&prefix_name(up, il)?, hc_dim, low_rank)?,
    })
}

enum HcKind {
    Attn,
    Ffn,
}

fn load_ssm(loader: &Loader, il: usize, cfg: &Qwen4ExpConfig) -> Result<SsmWeightsOwned> {
    let n_embd = cfg.n_embd;
    let conv_dim = cfg.ssm_conv_dim();
    Ok(SsmWeightsOwned {
        wqkv: loader.quant(
            &prefix_name(Qwen4ExpTensor::AttnQkvGate, il)?,
            conv_dim + cfg.ssm_value_dim(),
            n_embd,
        )?,
        wba: loader.quant(
            &prefix_name(Qwen4ExpTensor::SsmBetaAlpha, il)?,
            2 * cfg.ssm_dt_rank,
            n_embd,
        )?,
        dt: loader.f32_len(&prefix_name(Qwen4ExpTensor::SsmDt, il)?, cfg.ssm_dt_rank)?,
        a: loader.f32_len(&prefix_name(Qwen4ExpTensor::SsmA, il)?, cfg.ssm_dt_rank)?,
        conv: loader.f32_len(
            &prefix_name(Qwen4ExpTensor::SsmConv1d, il)?,
            conv_dim * cfg.ssm_d_conv,
        )?,
        norm: loader.f32_len(&prefix_name(Qwen4ExpTensor::SsmNorm, il)?, cfg.ssm_d_state)?,
        out: loader.quant(
            &prefix_name(Qwen4ExpTensor::SsmOut, il)?,
            n_embd,
            cfg.ssm_value_dim(),
        )?,
    })
}

fn load_attn(loader: &Loader, il: usize, cfg: &Qwen4ExpConfig) -> Result<AttnWeightsOwned> {
    Ok(AttnWeightsOwned {
        wq: loader.quant(
            &prefix_name(Qwen4ExpTensor::AttnQ, il)?,
            cfg.wq_rows(),
            cfg.n_embd,
        )?,
        wk: loader.quant(
            &prefix_name(Qwen4ExpTensor::AttnK, il)?,
            cfg.n_embd_k_gqa(),
            cfg.n_embd,
        )?,
        wv: loader.quant(
            &prefix_name(Qwen4ExpTensor::AttnV, il)?,
            cfg.n_embd_v_gqa(),
            cfg.n_embd,
        )?,
        wo: loader.quant(
            &prefix_name(Qwen4ExpTensor::AttnOutput, il)?,
            cfg.n_embd,
            cfg.n_head * cfg.n_embd_head_k,
        )?,
        q_norm: loader.f32_len(
            &prefix_name(Qwen4ExpTensor::AttnQNorm, il)?,
            cfg.n_embd_head_k,
        )?,
        k_norm: loader.f32_len(
            &prefix_name(Qwen4ExpTensor::AttnKNorm, il)?,
            cfg.n_embd_head_k,
        )?,
        indexer_q: loader.quant(
            &prefix_name(Qwen4ExpTensor::IndexerQProj, il)?,
            cfg.indexer_n_head * cfg.indexer_head_size,
            cfg.n_embd,
        )?,
        indexer_k: loader.quant(
            &prefix_name(Qwen4ExpTensor::IndexerKProj, il)?,
            cfg.indexer_head_size,
            cfg.n_embd,
        )?,
        indexer_q_norm: loader.f32_len(
            &prefix_name(Qwen4ExpTensor::IndexerQNorm, il)?,
            cfg.indexer_head_size,
        )?,
        indexer_k_norm: loader.f32_len(
            &prefix_name(Qwen4ExpTensor::IndexerKNorm, il)?,
            cfg.indexer_head_size,
        )?,
    })
}

fn load_moe(loader: &Loader, il: usize, cfg: &Qwen4ExpConfig) -> Result<MoeWeightsOwned> {
    Ok(MoeWeightsOwned {
        router: loader.quant(
            &prefix_name(Qwen4ExpTensor::FfnGateInp, il)?,
            cfg.n_expert,
            cfg.n_embd,
        )?,
        gate_exps: loader.quant_exps_tensor(
            &prefix_name(Qwen4ExpTensor::FfnGateExps, il)?,
            cfg.n_ff_exp,
            cfg.n_embd,
            cfg.n_expert,
        )?,
        up_exps: loader.quant_exps_tensor(
            &prefix_name(Qwen4ExpTensor::FfnUpExps, il)?,
            cfg.n_ff_exp,
            cfg.n_embd,
            cfg.n_expert,
        )?,
        down_exps: loader.quant_exps_tensor(
            &prefix_name(Qwen4ExpTensor::FfnDownExps, il)?,
            cfg.n_embd,
            cfg.n_ff_exp,
            cfg.n_expert,
        )?,
        gate_inp_shexp: loader.f32_len(
            &prefix_name(Qwen4ExpTensor::FfnGateInpShexp, il)?,
            cfg.n_embd,
        )?,
        gate_shexp: loader.quant(
            &prefix_name(Qwen4ExpTensor::FfnGateShexp, il)?,
            cfg.n_ff_shexp,
            cfg.n_embd,
        )?,
        up_shexp: loader.quant(
            &prefix_name(Qwen4ExpTensor::FfnUpShexp, il)?,
            cfg.n_ff_shexp,
            cfg.n_embd,
        )?,
        down_shexp: loader.quant(
            &prefix_name(Qwen4ExpTensor::FfnDownShexp, il)?,
            cfg.n_embd,
            cfg.n_ff_shexp,
        )?,
    })
}

fn load_ple(loader: &Loader, il: usize, cfg: &Qwen4ExpConfig) -> Result<PleWeightsOwned> {
    let ple = cfg.ple.as_ref().ok_or_else(|| {
        FerrisResError::Shape("PLE weights requested but config has no PLE module".into())
    })?;
    let hc_dim = cfg.hc_dim();
    Ok(PleWeightsOwned {
        key: loader.quant(
            &prefix_name(Qwen4ExpTensor::PleKey, il)?,
            hc_dim,
            cfg.n_embd,
        )?,
        value: loader.quant(
            &prefix_name(Qwen4ExpTensor::PleValue, il)?,
            cfg.n_embd,
            cfg.n_embd,
        )?,
        norm_key: loader.f32_len(&prefix_name(Qwen4ExpTensor::PleNormKey, il)?, hc_dim)?,
        norm_query: loader.f32_len(&prefix_name(Qwen4ExpTensor::PleNormQuery, il)?, hc_dim)?,
        norm_conv: loader.f32_len(&prefix_name(Qwen4ExpTensor::PleNormConv, il)?, hc_dim)?,
        conv1d: loader.f32_len(
            &prefix_name(Qwen4ExpTensor::PleConv1d, il)?,
            hc_dim * ple.conv_kernel,
        )?,
    })
}
