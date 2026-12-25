use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use crate::error::{FerrisResError, Result};
use crate::model::gguf::load_gguf;
use crate::model::nemochonk::{validate_tensor_names, NemoChonkConfig};
use crate::model::nested::{
    blend_nested_into_stream, fit_nested_projection, init_nested_projection, project_nested_hidden,
    NestedAdapter, NestedModel,
};
use crate::model::quant_gemv::QuantTensor;
use memmap2::MmapOptions;

/// Loaded NemoChonk model: configuration plus tensor map.
pub struct NemoChonkModel {
    pub cfg: NemoChonkConfig,
    tensors: HashMap<String, QuantTensor>,
    /// Optional nested (swappable) model, blended into HC stream 0 via alpha.
    nested_model: Option<Box<dyn NestedModel>>,
    /// Mixing weight for the nested model: 0.0 = host-only, 1.0 = nested-only.
    nested_alpha: f32,
    /// Host-owned projection `[n_embd x nested_dim]` when the nested model's
    /// hidden dimension differs from `n_embd`. Learnable over time.
    nested_proj: Option<Vec<f32>>,
    /// Host tokenizer loaded from the GGUF metadata, used to decode host token
    /// prefixes to text before handing them to a nested model with a different
    /// tokenizer.
    tokenizer: Option<crate::model::gguf_tokenizer::GgufTokenizer>,
}

/// Result of host-owned nested calibration.
#[derive(Debug, Clone)]
pub struct NestedCalibrationReport {
    pub alpha: f32,
    pub host_only_nll: f32,
    /// `(alpha, mean next-token NLL)` for each evaluated candidate.
    pub candidate_nlls: Vec<(f32, f32)>,
    pub projection_len: usize,
    pub host_embd: usize,
    pub nested_dim: usize,
    pub tokens: usize,
}

/// Result of measuring how much next-token NLL degrades when the nested
/// model is removed (subsumption drop) versus when it is active at the
/// calibrated alpha.
#[derive(Debug, Clone)]
pub struct NestedSubsumptionReport {
    /// NLL per token with alpha = 0 (host-only).
    pub host_only_nll: f32,
    /// NLL per token with alpha = best calibrated alpha (nested active).
    pub calibrated_nll: f32,
    /// `calibrated_nll - host_only_nll`: negative means the nested model
    /// improves prediction; zero means host-only subsumes the nested model.
    pub subsumption_drop: f32,
    pub alpha: f32,
    pub tokens: usize,
}

/// Per-layer recurrent/KV state for incremental NemoChonk decode.
enum LayerCache {
    /// GDP (gated DeltaNet) layer: causal conv history plus per-head delta state.
    Recurrent {
        conv_hist: Vec<f32>,
        state: Vec<f32>,
    },
    /// Full MQA layer: append-only cached K/V (`[pos][kv_head][head_dim]`)
    /// plus the indexer's per-token normalized key (`[pos][indexer_head_size]`).
    FullAttn {
        k: Vec<f32>,
        v: Vec<f32>,
        idx_k: Vec<f32>,
    },
}

/// Incremental cache for [`NemoChonkModel::forward_cached`].
///
/// HC streams themselves are per-token (pointwise read/write), so only the
/// cross-token recurrent and attention states live here. Keep one cache per
/// generation sequence and reset it when starting a new sequence.
pub struct NemoChonkCache {
    layers: Vec<LayerCache>,
    tokens_seen: Vec<u32>,
}

impl NemoChonkCache {
    pub fn new(cfg: &NemoChonkConfig) -> Result<Self> {
        let mut layers = Vec::with_capacity(cfg.n_layer_all);
        for il in 0..cfg.n_layer_all {
            if cfg.is_recurrent(il) {
                let h = cfg.ssm_n_group;
                let d = cfg.ssm_d_state;
                let conv_k = cfg.ssm_d_conv;
                let channels = cfg.ssm_conv_dim();
                if h == 0 || d == 0 || conv_k == 0 || channels == 0 {
                    return Err(FerrisResError::Shape(format!(
                        "blk.{} invalid GDP shape for cache: h={} d={} conv={} channels={}",
                        il, h, d, conv_k, channels
                    )));
                }
                layers.push(LayerCache::Recurrent {
                    conv_hist: vec![0.0f32; conv_k.saturating_sub(1) * channels],
                    state: vec![0.0f32; h * d * d],
                });
            } else {
                let n_head = cfg.n_head_at(il);
                let n_head_kv = cfg.n_head_kv(il);
                if n_head == 0 || n_head_kv == 0 || cfg.n_embd_head_k == 0 || cfg.n_embd_head_v == 0
                {
                    return Err(FerrisResError::Shape(format!(
                        "blk.{} invalid MQA shape for cache",
                        il
                    )));
                }
                layers.push(LayerCache::FullAttn {
                    k: Vec::new(),
                    v: Vec::new(),
                    idx_k: Vec::new(),
                });
            }
        }
        Ok(Self {
            layers,
            tokens_seen: Vec::new(),
        })
    }

    /// Number of tokens currently represented by the cache.
    pub fn len(&self) -> usize {
        self.tokens_seen.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens_seen.is_empty()
    }

    /// Forget all cached tokens and zero every recurrent/KV state.
    pub fn reset(&mut self) {
        self.tokens_seen.clear();
        for layer in &mut self.layers {
            match layer {
                LayerCache::Recurrent { conv_hist, state } => {
                    conv_hist.fill(0.0);
                    state.fill(0.0);
                }
                LayerCache::FullAttn { k, v, idx_k } => {
                    k.clear();
                    v.clear();
                    idx_k.clear();
                }
            }
        }
    }
}

impl NemoChonkModel {
    /// Load a NemoChonk model from a GGUF file path.
    pub fn load(path: &Path) -> Result<Self> {
        let gguf = load_gguf(path)?;
        let cfg = match NemoChonkConfig::from_gguf(&gguf) {
            Ok(Some(cfg)) => cfg,
            Ok(None) => {
                return Err(FerrisResError::Unsupported(
                    "Not a nemochonk GGUF file".into(),
                ))
            }
            Err(e) => return Err(e),
        };
        let tokenizer = crate::model::gguf_tokenizer::GgufTokenizer::from_gguf(&gguf).ok();
        let names: Vec<&str> = gguf.tensor_infos.keys().map(|s| s.as_str()).collect();
        validate_tensor_names(&cfg, &names)?;

        // Memory-map the GGUF once; each tensor becomes a QuantTensor view over
        // the mmap, so quantised data is dequantised row-by-row on demand instead
        // of being materialised as f32 up front.
        let file = File::open(path)?;
        let map = Arc::new(unsafe { MmapOptions::new().map(&file)? });
        let mut tensors = HashMap::new();
        for (name, info) in &gguf.tensor_infos {
            if info.dimensions.len() < 2 {
                return Err(FerrisResError::Shape(format!(
                    "tensor '{}' must be at least 2-D",
                    name
                )));
            }
            // GGML stores ne[0] innermost = columns; all outer dims collapse
            // into rows (QuantTensor is `[rows = out, cols = in]`). This handles
            // 4-D stacked expert tensors (e.g. `[768, 4096, 512, 1]`) too.
            let cols = info.dimensions[0] as usize;
            let rows = info.dimensions[1..]
                .iter()
                .map(|&d| d as usize)
                .product::<usize>();
            if rows == 0 || cols == 0 {
                return Err(FerrisResError::Shape(format!(
                    "tensor '{}' has a zero dimension",
                    name
                )));
            }
            let n_elements = info.dimensions.iter().try_fold(1usize, |acc, &d| {
                usize::try_from(d).ok().and_then(|d| acc.checked_mul(d))
            });
            if n_elements != Some(rows * cols) {
                return Err(FerrisResError::Shape(format!(
                    "tensor '{}' has {:?} total elements, expected {}",
                    name,
                    n_elements,
                    rows * cols
                )));
            }
            let offset = usize::try_from(gguf.data_offset + info.offset)
                .map_err(|_| FerrisResError::Shape("tensor offset does not fit usize".into()))?;
            let tensor = QuantTensor::from_mmap(map.clone(), offset, info.ggml_type, rows, cols)
                .map_err(|e| FerrisResError::Shape(format!("tensor '{}': {}", name, e)))?;
            tensors.insert(name.clone(), tensor);
        }
        Ok(Self {
            cfg,
            tensors,
            nested_model: None,
            nested_alpha: 0.5,
            nested_proj: None,
            tokenizer,
        })
    }

    /// Attach a nested model, blended into HC stream 0 with the given `alpha`.
    ///
    /// When the nested model's hidden dimension differs from the host `n_embd`,
    /// a host-owned projection is created (learnable via `nested_projection_mut`).
    pub fn with_nested(mut self, model: Box<dyn NestedModel>, alpha: f32) -> Result<Self> {
        self.install_nested(model, alpha);
        Ok(self)
    }

    fn install_nested(&mut self, model: Box<dyn NestedModel>, alpha: f32) {
        let host_embd = self.cfg.n_embd;
        let nested_dim = model.dim();
        if nested_dim == 0 {
            self.nested_proj = None;
        } else if nested_dim == host_embd {
            self.nested_proj = None;
        } else {
            self.nested_proj = Some(init_nested_projection(host_embd, nested_dim));
        }
        self.nested_model = Some(model);
        self.nested_alpha = alpha.clamp(0.0, 1.0);
    }

    /// Swap the nested model at runtime (e.g. choose a model for the hardware).
    /// Host weights are untouched; alpha and projection are set for the new model.
    pub fn swap_nested(&mut self, model: Box<dyn NestedModel>, alpha: f32) {
        self.install_nested(model, alpha);
    }

    /// Remove the nested model; the host then runs standalone.
    pub fn clear_nested(&mut self) {
        self.nested_model = None;
        self.nested_proj = None;
    }

    /// Whether a nested model is attached.
    pub fn has_nested(&self) -> bool {
        self.nested_model.is_some()
    }

    /// Current alpha mixing weight for the nested model.
    pub fn nested_alpha(&self) -> f32 {
        self.nested_alpha
    }

    /// Set alpha (clamped to [0, 1]) for the nested model. Host-learnable.
    pub fn set_nested_alpha(&mut self, alpha: f32) {
        self.nested_alpha = alpha.clamp(0.0, 1.0);
    }

    /// Read the host-owned projection `[n_embd x nested_dim]`, if present.
    pub fn nested_projection(&self) -> Option<&[f32]> {
        self.nested_proj.as_deref()
    }

    /// Mutable access to the host-owned projection for learning/adaptation.
    pub fn nested_projection_mut(&mut self) -> Option<&mut [f32]> {
        self.nested_proj.as_mut().map(|v| v.as_mut_slice())
    }

    /// Access the attached nested model (for its tokenizer, dims, etc.).
    pub fn nested_model(&self) -> Option<&dyn NestedModel> {
        self.nested_model.as_deref()
    }

    /// Apply a learned host-owned adapter (projection + alpha). The adapter
    /// dimensions must match the currently attached nested model and host.
    pub fn apply_nested_adapter(&mut self, adapter: &NestedAdapter) -> Result<()> {
        if adapter.host_embd != self.cfg.n_embd {
            return Err(FerrisResError::Shape(format!(
                "nested adapter host dim {} does not match host n_embd {}",
                adapter.host_embd, self.cfg.n_embd
            )));
        }
        let nested_dim = self
            .nested_model
            .as_ref()
            .map(|m| m.dim())
            .ok_or_else(|| FerrisResError::Shape("no nested model attached".into()))?;
        if adapter.nested_dim != nested_dim {
            return Err(FerrisResError::Shape(format!(
                "nested adapter dim {} does not match nested model dim {}",
                adapter.nested_dim, nested_dim
            )));
        }
        self.nested_proj = if nested_dim == self.cfg.n_embd {
            None
        } else {
            Some(adapter.projection.clone())
        };
        self.nested_alpha = adapter.alpha.clamp(0.0, 1.0);
        Ok(())
    }

    /// Snapshot the current host-owned adapter (projection + alpha).
    pub fn nested_adapter(&self) -> Result<NestedAdapter> {
        let nested_dim = self
            .nested_model
            .as_ref()
            .map(|m| m.dim())
            .ok_or_else(|| FerrisResError::Shape("no nested model attached".into()))?;
        let projection = match &self.nested_proj {
            Some(p) => p.clone(),
            None => vec![0.0f32; self.cfg.n_embd * nested_dim],
        };
        NestedAdapter::new(self.cfg.n_embd, nested_dim, self.nested_alpha, projection)
    }

    /// Raw nested hidden state for a host token prefix. The host token prefix
    /// is decoded back to text and re-encoded by the nested model's own
    /// tokenizer (host and nested vocabularies are usually different).
    fn nested_raw_hidden_for(&self, host_tokens: &[u32]) -> Result<Option<Vec<f32>>> {
        let Some(ref nested) = self.nested_model else {
            return Ok(None);
        };
        let hidden = match &self.tokenizer {
            Some(tok) => {
                let text = tok.decode(host_tokens);
                nested.forward_text(&text, host_tokens)?
            }
            None => nested.forward(host_tokens)?,
        };
        Ok(Some(hidden))
    }

    /// Compute the nested model's hidden state projected into host space.
    fn nested_hidden_for(&self, tokens: &[u32]) -> Result<Option<Vec<f32>>> {
        let Some(hidden) = self.nested_raw_hidden_for(tokens)? else {
            return Ok(None);
        };
        let projected =
            project_nested_hidden(&hidden, self.nested_proj.as_deref(), self.cfg.n_embd)?;
        Ok(Some(projected))
    }

    /// Get a loaded tensor by its GGUF name.
    pub fn tensor(&self, name: &str) -> Result<&QuantTensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| FerrisResError::Shape(format!("Tensor '{}' not loaded", name)))
    }

    /// Look up a per-layer tensor by block index and tensor name.
    pub fn tensor_layer(&self, name: &str, layer: usize) -> Result<&QuantTensor> {
        let full_name = format!("blk.{}.{}", layer, name);
        self.tensor(&full_name)
    }

    /// Get the embedding matrix (token_embd.weight).
    pub fn token_embedding(&self) -> Result<&QuantTensor> {
        Ok(self.tensor("token_embd.weight")?)
    }

    fn layer_vec(&self, layer: usize, name: &str) -> Result<Vec<f32>> {
        let t = self.tensor_layer(name, layer)?;
        Ok(t.dequantize())
    }

    /// Allocate a fresh incremental cache for this model's shape.
    pub fn new_cache(&self) -> Result<NemoChonkCache> {
        NemoChonkCache::new(&self.cfg)
    }

    /// Forward pass: embed tokens and process through all model blocks.
    pub fn forward_tokens(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut cache = self.new_cache()?;
        self.forward_cached(tokens, &mut cache)
    }

    /// Incremental forward over `tokens` appended to `cache`.
    ///
    /// HC stream read/write are pointwise across positions, so each new token
    /// is processed independently through all blocks while the recurrent GDP
    /// state and full-attention K/V cache carry cross-token context. Returns
    /// the last token's final host hidden state `[n_embd]`.
    pub fn forward_cached(&self, tokens: &[u32], cache: &mut NemoChonkCache) -> Result<Vec<f32>> {
        Ok(self.forward_cached_inner(tokens, cache, false)?.0)
    }

    /// Core cached forward. When `collect_hidden` is true it also returns, for
    /// each token, the final readout hidden state and the layer-averaged HC
    /// stream-0 vector (used to align the nested projection with the stream
    /// that nested blending actually perturbs).
    fn forward_cached_inner(
        &self,
        tokens: &[u32],
        cache: &mut NemoChonkCache,
        collect_hidden: bool,
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let n_embd = self.cfg.n_embd;
        let n_layer_all = self.cfg.n_layer_all;
        let hc = self.cfg.hc_mult;
        if tokens.is_empty() {
            return Err(FerrisResError::Shape(
                "forward_cached requires at least one token".into(),
            ));
        }
        if n_embd == 0 {
            return Err(FerrisResError::Shape("model has embedding_length 0".into()));
        }
        if cache.layers.len() != n_layer_all {
            return Err(FerrisResError::Shape(format!(
                "cache has {} layer slots, model expects {}",
                cache.layers.len(),
                n_layer_all
            )));
        }

        let emb = self.token_embedding()?;
        let head_read_w = self.tensor("hc_head_read.weight")?.dequantize();
        let head_norm_g = self.tensor("output_norm.weight")?.dequantize();
        let profile = std::env::var_os("FERRISRES_PROFILE").is_some();
        let mut t_nested = 0.0f64;
        let mut t_ssm = 0.0f64;
        let mut t_mqa = 0.0f64;
        let mut t_moe = 0.0f64;
        let mut t_dense = 0.0f64;
        let mut t_head = 0.0f64;
        let mut last_hidden = vec![0.0f32; n_embd];
        let mut all_hidden = if collect_hidden {
            Vec::with_capacity(tokens.len())
        } else {
            Vec::new()
        };
        let mut all_stream0 = if collect_hidden {
            Vec::with_capacity(tokens.len())
        } else {
            Vec::new()
        };

        for &tok in tokens {
            if tok as usize >= emb.rows {
                return Err(FerrisResError::Shape(format!(
                    "token id {} is outside the vocabulary",
                    tok
                )));
            }
            let mut x = vec![0.0f32; n_embd];
            emb.row_f32_into(tok as usize, &mut x);
            let mut stream0_sum = if collect_hidden {
                vec![0.0f32; n_embd]
            } else {
                Vec::new()
            };

            // Single-token HC streams: streams[s * n_embd + c] = x[c].
            let mut streams = vec![0.0f32; hc * n_embd];
            for s in 0..hc {
                streams[s * n_embd..(s + 1) * n_embd].copy_from_slice(&x);
            }

            cache.tokens_seen.push(tok);

            // Optional nested model: its hidden state for this token's prefix
            // is projected into host space and blended into stream 0 per block.
            let tn = std::time::Instant::now();
            let nested_hidden = if self.nested_model.is_some() && self.nested_alpha != 0.0 {
                self.nested_hidden_for(&cache.tokens_seen)?
            } else {
                None
            };
            t_nested += tn.elapsed().as_secs_f64();

            for il in 0..n_layer_all {
                let read_w = self.layer_vec(il, "hc_attn_read.weight")?;
                let attn_norm_g = self.layer_vec(il, "attn_norm.weight")?;
                if read_w.len() != hc || attn_norm_g.len() != n_embd {
                    return Err(FerrisResError::Shape(format!(
                        "blk.{} attn read/norm has wrong length (read: {}, norm: {})",
                        il,
                        read_w.len(),
                        attn_norm_g.len()
                    )));
                }
                let normed = hc_read(
                    &streams,
                    &read_w,
                    hc,
                    1,
                    &attn_norm_g,
                    self.cfg.norm_rms_eps,
                )?;

                let tb = std::time::Instant::now();
                let block_out = if self.cfg.is_recurrent(il) {
                    let (conv_hist, state) = match &mut cache.layers[il] {
                        LayerCache::Recurrent { conv_hist, state } => (conv_hist, state),
                        _ => {
                            return Err(FerrisResError::Shape(format!(
                                "blk.{} cache layer kind mismatch (expected recurrent)",
                                il
                            )))
                        }
                    };
                    let out = ssm_forward_step(self, &normed, il, &self.cfg, conv_hist, state)?;
                    t_ssm += tb.elapsed().as_secs_f64();
                    out
                } else {
                    let (k_cache, v_cache, idx_k_cache) = match &mut cache.layers[il] {
                        LayerCache::FullAttn { k, v, idx_k } => (k, v, idx_k),
                        _ => {
                            return Err(FerrisResError::Shape(format!(
                                "blk.{} cache layer kind mismatch (expected attention)",
                                il
                            )))
                        }
                    };
                    let out = mqa_forward_step(
                        self,
                        &normed,
                        il,
                        &self.cfg,
                        k_cache,
                        v_cache,
                        idx_k_cache,
                    )?;
                    t_mqa += tb.elapsed().as_secs_f64();
                    out
                };

                if collect_hidden {
                    for (acc, v) in stream0_sum.iter_mut().zip(streams[..n_embd].iter()) {
                        *acc += *v;
                    }
                }

                // Blend the projected nested hidden state into HC stream 0.
                if let Some(ref nh) = nested_hidden {
                    blend_nested_into_stream(&mut streams[..n_embd], nh, self.nested_alpha);
                }

                // HC write: streams = hc_attn_mix @ streams + outer(hc_attn_write, block_out).
                let mix_w = self.layer_vec(il, "hc_attn_mix.weight")?;
                let write_w = self.layer_vec(il, "hc_attn_write.weight")?;
                if mix_w.len() != hc * hc || write_w.len() != hc {
                    return Err(FerrisResError::Shape(format!(
                        "blk.{} hc_attn_mix/write has wrong length",
                        il
                    )));
                }
                streams = hc_write(&streams, &mix_w, &write_w, &block_out, hc, 1, n_embd)?;

                if self.cfg.has_ffn(il) {
                    let ffn_read_w = self.layer_vec(il, "hc_ffn_read.weight")?;
                    let ffn_norm_g = self.layer_vec(il, "ffn_norm.weight")?;
                    if ffn_read_w.len() != hc || ffn_norm_g.len() != n_embd {
                        return Err(FerrisResError::Shape(format!(
                            "blk.{} ffn read/norm has wrong length",
                            il
                        )));
                    }
                    let ffn_normed = hc_read(
                        &streams,
                        &ffn_read_w,
                        hc,
                        1,
                        &ffn_norm_g,
                        self.cfg.norm_rms_eps,
                    )?;
                    let ffn_out = match (self.cfg.is_moe(il), self.cfg.n_ff(il)) {
                        (true, _) => {
                            let moe_read_w = self.layer_vec(il, "hc_moe_read.weight")?;
                            let pre_exp_norm_g = self.layer_vec(il, "ffn_pre_exp_norm.weight")?;
                            if moe_read_w.len() != hc || pre_exp_norm_g.len() != n_embd {
                                return Err(FerrisResError::Shape(format!(
                                    "blk.{} hc_moe_read/ffn_pre_exp_norm has wrong length",
                                    il
                                )));
                            }
                            let routed = hc_read(
                                &streams,
                                &moe_read_w,
                                hc,
                                1,
                                &pre_exp_norm_g,
                                self.cfg.norm_rms_eps,
                            )?;
                            let tm = std::time::Instant::now();
                            let mo = moe_forward(self, &ffn_normed, &routed, il, &self.cfg)?;
                            t_moe += tm.elapsed().as_secs_f64();
                            mo
                        }
                        (false, n) if n > 0 => {
                            let td = std::time::Instant::now();
                            let fo = ffn_forward(self, &ffn_normed, il, &self.cfg)?;
                            t_dense += td.elapsed().as_secs_f64();
                            fo
                        }
                        _ => ffn_normed,
                    };
                    let ffn_mix_w = self.layer_vec(il, "hc_ffn_mix.weight")?;
                    let ffn_write_w = self.layer_vec(il, "hc_ffn_write.weight")?;
                    if ffn_mix_w.len() != hc * hc || ffn_write_w.len() != hc {
                        return Err(FerrisResError::Shape(format!(
                            "blk.{} hc_ffn_mix/write has wrong length",
                            il
                        )));
                    }
                    streams =
                        hc_write(&streams, &ffn_mix_w, &ffn_write_w, &ffn_out, hc, 1, n_embd)?;
                }
            }

            let th = std::time::Instant::now();
            let head = hc_read(
                &streams,
                &head_read_w,
                hc,
                1,
                &head_norm_g,
                self.cfg.norm_rms_eps,
            )?;
            last_hidden.copy_from_slice(&head[..n_embd]);
            if collect_hidden {
                all_hidden.push(last_hidden.clone());
                let inv = 1.0 / self.cfg.n_layer_all.max(1) as f32;
                for v in &mut stream0_sum {
                    *v *= inv;
                }
                all_stream0.push(stream0_sum);
            }
            t_head += th.elapsed().as_secs_f64();
        }

        if profile {
            eprintln!(
                "nemochonk profile: tokens={} nested={:.3}s ssm={:.3}s mqa={:.3}s moe={:.3}s dense={:.3}s head={:.3}s",
                tokens.len(),
                t_nested,
                t_ssm,
                t_mqa,
                t_moe,
                t_dense,
                t_head
            );
        }
        Ok((last_hidden, all_hidden, all_stream0))
    }

    /// Learn the host-owned nested projection and mixing weight on calibration
    /// tokens.
    ///
    /// The nested model stays frozen. First a host-only forward pass collects
    /// the host final hidden state at each token, and the nested model's raw
    /// hidden states are collected for the corresponding text prefixes. A
    /// ridge-regression projection maps nested hidden space to host hidden
    /// space. Then each candidate alpha is scored by the host next-token NLL
    /// on the calibration sequence, and the lowest-NLL alpha is kept.
    pub fn calibrate_nested(
        &mut self,
        tokens: &[u32],
        candidate_alphas: &[f32],
    ) -> Result<NestedCalibrationReport> {
        if self.nested_model.is_none() {
            return Err(FerrisResError::Shape(
                "calibrate_nested requires an attached nested model".into(),
            ));
        }
        if tokens.len() < 2 {
            return Err(FerrisResError::Shape(
                "calibrate_nested requires at least two tokens".into(),
            ));
        }
        let nested_dim = self.nested_model.as_ref().unwrap().dim();
        let host_embd = self.cfg.n_embd;

        // 1. Host-only hidden states (alpha=0 skips the nested model).
        let saved_alpha = self.nested_alpha;
        self.nested_alpha = 0.0;
        let mut host_cache = self.new_cache()?;
        let (_last, _host_hiddens, host_stream0) =
            self.forward_cached_inner(tokens, &mut host_cache, true)?;

        // 2. Raw nested hidden states for the growing prefixes, using the same
        // text-prefix path as generation.
        let mut nested_states = Vec::with_capacity(tokens.len());
        for t in 0..tokens.len() {
            let raw = self
                .nested_raw_hidden_for(&tokens[..=t])?
                .ok_or_else(|| FerrisResError::Shape("no nested model attached".into()))?;
            if raw.len() != nested_dim {
                return Err(FerrisResError::Shape(format!(
                    "nested hidden state has {} values, expected {}",
                    raw.len(),
                    nested_dim
                )));
            }
            nested_states.push(raw);
        }

        // 3. Fit the host-owned projection.
        let projection =
            fit_nested_projection(&nested_states, &host_stream0, host_embd, nested_dim, 1e-2)?;
        if nested_dim != host_embd {
            self.nested_proj = Some(projection.clone());
        } else {
            self.nested_proj = None;
        }

        // 4. Score alpha candidates by calibration NLL.
        let mut scored: Vec<(f32, f32)> = Vec::new();
        let eval_alphas = {
            let mut v = vec![0.0f32];
            for &a in candidate_alphas {
                if a.is_finite() && !v.iter().any(|&x| (x - a).abs() < 1e-7) {
                    v.push(a.clamp(0.0, 1.0));
                }
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            v
        };
        for alpha in eval_alphas {
            let mean_nll = self.mean_nll_at_alpha(tokens, alpha)?;
            scored.push((alpha, mean_nll));
        }

        let (best_alpha, best_nll) = scored
            .iter()
            .filter(|(a, _)| *a > 0.0)
            .min_by(|a, b| {
                a.1.partial_cmp(&b.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
            })
            .copied()
            .unwrap_or((saved_alpha.clamp(0.0, 1.0), f32::NAN));
        let host_only_nll = scored
            .iter()
            .find(|(a, _)| *a == 0.0)
            .map(|(_, n)| *n)
            .unwrap_or(f32::NAN);
        // If the learned projection made every nested candidate worse than
        // host-only, keep alpha at zero rather than degrading generation.
        let chosen_alpha = if best_nll.is_finite() && best_nll <= host_only_nll {
            best_alpha
        } else {
            0.0
        };
        self.nested_alpha = chosen_alpha;
        Ok(NestedCalibrationReport {
            alpha: chosen_alpha,
            host_only_nll,
            candidate_nlls: scored,
            projection_len: projection.len(),
            host_embd,
            nested_dim,
            tokens: tokens.len(),
        })
    }

    /// Mean next-token NLL of `tokens` at a fixed nested `alpha`.
    fn mean_nll_at_alpha(&mut self, tokens: &[u32], alpha: f32) -> Result<f32> {
        self.nested_alpha = alpha;
        let mut cache = self.new_cache()?;
        let (_last, hiddens, _stream0) = self.forward_cached_inner(tokens, &mut cache, true)?;
        let mut nll = 0.0f64;
        for t in 0..hiddens.len().saturating_sub(1) {
            let logits = self.logits_from_hidden(&hiddens[t])?;
            let target = tokens[t + 1] as usize;
            if target >= logits.len() {
                return Err(FerrisResError::Shape(format!(
                    "subsumption target token {} out of vocabulary {}",
                    target,
                    logits.len()
                )));
            }
            let mut max = f32::NEG_INFINITY;
            for &l in &logits {
                if l > max {
                    max = l;
                }
            }
            let mut sum_exp = 0.0f64;
            for &l in &logits {
                sum_exp += ((l - max) as f64).exp();
            }
            let log_prob = logits[target] as f64 - max as f64 - sum_exp.ln();
            nll -= log_prob;
        }
        Ok((nll / hiddens.len().saturating_sub(1).max(1) as f64) as f32)
    }

    /// Measure the subsumption drop: compare per-token NLL with the nested
    /// model removed (alpha=0) versus active at the calibrated `alpha`.
    ///
    /// A `subsumption_drop <= 0` means the nested model contributes no
    /// improvement over host-only on `tokens`, i.e. the host subsumes it.
    /// The model's nested alpha is restored to its pre-call value.
    pub fn subsumption_test(
        &mut self,
        tokens: &[u32],
        alpha: f32,
    ) -> Result<NestedSubsumptionReport> {
        if self.nested_model.is_none() {
            return Err(FerrisResError::Shape(
                "subsumption_test requires an attached nested model".into(),
            ));
        }
        if tokens.len() < 2 {
            return Err(FerrisResError::Shape(
                "subsumption_test requires at least two tokens".into(),
            ));
        }
        let saved_alpha = self.nested_alpha;
        let host_only_nll = self.mean_nll_at_alpha(tokens, 0.0)?;
        let calibrated_nll = self.mean_nll_at_alpha(tokens, alpha.clamp(0.0, 1.0))?;
        self.nested_alpha = saved_alpha;
        Ok(NestedSubsumptionReport {
            host_only_nll,
            calibrated_nll,
            subsumption_drop: calibrated_nll - host_only_nll,
            alpha: alpha.clamp(0.0, 1.0),
            tokens: tokens.len(),
        })
    }

    /// Get logits for the last token by projecting the final hidden state
    /// through the output matrix. Returns logits over the vocabulary size.
    pub fn forward_logits(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let hidden = self.forward_tokens(tokens)?;
        self.logits_from_hidden(&hidden)
    }

    /// Incremental logits: append `tokens` to `cache` and project the last
    /// token's hidden state through the output matrix.
    pub fn forward_logits_cached(
        &self,
        tokens: &[u32],
        cache: &mut NemoChonkCache,
    ) -> Result<Vec<f32>> {
        let hidden = self.forward_cached(tokens, cache)?;
        self.logits_from_hidden(&hidden)
    }

    fn logits_from_hidden(&self, hidden: &[f32]) -> Result<Vec<f32>> {
        // Output projection: output.weight is [vocab, n_embd] (row-major)
        let output_w = self.tensor("output.weight")?;
        let n_embd = self.cfg.n_embd;
        if output_w.cols != n_embd {
            return Err(FerrisResError::Shape(format!(
                "output.weight has {} columns, expected n_embd {}",
                output_w.cols, n_embd
            )));
        }
        if hidden.len() != n_embd {
            return Err(FerrisResError::Shape(format!(
                "hidden state has {} values, expected n_embd {}",
                hidden.len(),
                n_embd
            )));
        }
        let mut logits = vec![0.0f32; output_w.rows];
        output_w.gemv_into(hidden, &mut logits);
        Ok(logits)
    }
}

// Apply GDP (gated DeltaNet) for one block where head_count_kv == 0.
//
// Reference semantics from llama.cpp `build_gdp` (nemochonk.cpp:352-403):
//   qkv = concat(wq @ x, wk @ x, wv @ x)
//   mixed = silu(conv1d(qkv, ssm_conv1d.weight))
//   q = gdn_l2_norm(mixed[0:h*d])              -> [h, d]
//   k = gdn_l2_norm(mixed[h*d : h*d*(1+r)])    -> [h, r, d]  (layout [s][head][d])
//   value = mixed[h*d*(1+r) : ...]             -> [h, r, v]  (layout [s][head][v], padded to d with zeros)
//   beta = sigmoid(w_beta @ x)                 -> [h, r]     (layout [s][head])
//   g = softplus(w_alpha @ x + dt_b) * ssm_a   -> [h]
//   for each head: state S is [d, d], stored transposed M[j][i] = S[i][j].
//     for step s in 0..r: decay = exp(g) on s==0 else 1;
//       S *= decay; delta = (v_s - S^T k_s) * beta_s; S += k_s delta^T;
//     after the final step: out_head[j] = (S^T q)_j / sqrt(d)
//   out = out[:v] * silu(attn_gate @ x), RMSNorm over v per head, * ssm_norm
//   block_out = attn_output @ out -> [n_embd]
fn ssm_forward_step(
    model: &NemoChonkModel,
    x_t: &[f32],
    il: usize,
    cfg: &NemoChonkConfig,
    conv_hist: &mut [f32],
    state: &mut [f32],
) -> Result<Vec<f32>> {
    let n_embd = cfg.n_embd;
    let h = cfg.ssm_n_group;
    let d = cfg.ssm_d_state;
    let v = cfg.ssm_value_head_dim();
    let r = cfg.ssm_householder_count;
    let conv_k = cfg.ssm_d_conv;
    let channels = cfg.ssm_conv_dim();
    let scale = 1.0f32 / (d as f32).sqrt();

    if h == 0 || d == 0 || v == 0 || r == 0 || conv_k == 0 || channels == 0 {
        return Err(FerrisResError::Shape(format!(
            "blk.{} invalid GDP shape: h={} d={} v={} r={} conv={}",
            il, h, d, v, r, conv_k
        )));
    }
    if x_t.len() != n_embd {
        return Err(FerrisResError::Shape(format!(
            "blk.{} GDP input has {} values, expected {}",
            il,
            x_t.len(),
            n_embd
        )));
    }

    let wq = model.tensor_layer("attn_q.weight", il)?;
    let wk = model.tensor_layer("attn_k.weight", il)?;
    let wv = model.tensor_layer("attn_v.weight", il)?;
    let wg = model.tensor_layer("attn_gate.weight", il)?;
    let wo = model.tensor_layer("attn_output.weight", il)?;
    let w_beta = model.tensor_layer("ssm_beta.weight", il)?;
    let w_alpha = model.tensor_layer("ssm_alpha.weight", il)?;
    let ssm_conv1d = model.layer_vec(il, "ssm_conv1d.weight")?;
    let ssm_dt_b = model.layer_vec(il, "ssm_dt.bias")?;
    let ssm_a = model.layer_vec(il, "ssm_a.weight")?;
    let ssm_norm_w = model.layer_vec(il, "ssm_norm.weight")?;

    let check = |name: &str, t: &QuantTensor, rows: usize, cols: usize| -> Result<()> {
        if t.rows != rows || t.cols != cols {
            return Err(FerrisResError::Shape(format!(
                "blk.{} {} has shape {}x{}, expected {}x{}",
                il, name, t.rows, t.cols, rows, cols
            )));
        }
        Ok(())
    };
    check("attn_q.weight", wq, h * d, n_embd)?;
    check("attn_k.weight", wk, h * d * r, n_embd)?;
    check("attn_v.weight", wv, h * v * r, n_embd)?;
    check("attn_gate.weight", wg, h * v, n_embd)?;
    check("attn_output.weight", wo, n_embd, h * v)?;
    check("ssm_alpha.weight", w_alpha, h, n_embd)?;
    check("ssm_beta.weight", w_beta, h * r, n_embd)?;
    if ssm_conv1d.len() != conv_k * channels {
        return Err(FerrisResError::Shape(format!(
            "blk.{} ssm_conv1d.weight has {} values, expected {}",
            il,
            ssm_conv1d.len(),
            conv_k * channels
        )));
    }
    if ssm_dt_b.len() != h || ssm_a.len() != h || ssm_norm_w.len() != h * v {
        return Err(FerrisResError::Shape(format!(
            "blk.{} GDP bias/norm lengths wrong: dt={} a={} norm={}",
            il,
            ssm_dt_b.len(),
            ssm_a.len(),
            ssm_norm_w.len()
        )));
    }
    let hist_rows = conv_k - 1;
    if conv_hist.len() != hist_rows * channels || state.len() != h * d * d {
        return Err(FerrisResError::Shape(format!(
            "blk.{} GDP cache has wrong size: conv_hist={} (expected {}), state={} (expected {})",
            il,
            conv_hist.len(),
            hist_rows * channels,
            state.len(),
            h * d * d
        )));
    }

    let q_len = h * d;
    let k_base = q_len;
    let k_len = h * r * d;
    let v_base = k_base + k_len;
    let v_len = h * r * v;
    debug_assert_eq!(v_base + v_len, channels);

    let mut qkv = vec![0.0f32; channels];
    let mut mixed = vec![0.0f32; channels];
    let mut q = vec![0.0f32; q_len];
    let mut k = vec![0.0f32; k_len];
    let mut value = vec![0.0f32; v_len];
    let mut beta_out = vec![0.0f32; h * r];
    let mut alpha_out = vec![0.0f32; h];
    let mut g = vec![0.0f32; h];
    let mut gate = vec![0.0f32; h * v];
    let mut out_head = vec![0.0f32; h * v];
    let mut out_normed = vec![0.0f32; h * v];

    // qkv = concat(wq @ x, wk @ x, wv @ x)
    wq.gemv_into(x_t, &mut qkv[..q_len]);
    wk.gemv_into(x_t, &mut qkv[k_base..k_base + k_len]);
    wv.gemv_into(x_t, &mut qkv[v_base..v_base + v_len]);

    // Depthwise causal conv on the pre-conv qkv stream, then SiLU. Kernel
    // weights are chronological (oldest -> newest).
    for c in 0..channels {
        let wrow = &ssm_conv1d[c * conv_k..(c + 1) * conv_k];
        let mut acc = 0.0f32;
        for kk in 0..hist_rows {
            acc += wrow[kk] * conv_hist[kk * channels + c];
        }
        acc += wrow[hist_rows] * qkv[c];
        mixed[c] = acc / (1.0f32 + (-acc).exp());
    }
    if hist_rows > 0 {
        conv_hist.copy_within(channels..hist_rows * channels, 0);
        let dst = (hist_rows - 1) * channels;
        conv_hist[dst..dst + channels].copy_from_slice(&qkv);
    }

    // Split and L2-normalise q and k.
    q.copy_from_slice(&mixed[..q_len]);
    for hh in 0..h {
        let head = &mut q[hh * d..(hh + 1) * d];
        let mut sum = 0.0f32;
        for &val in head.iter() {
            sum += val * val;
        }
        let inv = 1.0f32 / (sum + 1e-6).sqrt();
        for val in head.iter_mut() {
            *val *= inv;
        }
    }
    for step in 0..r {
        for hh in 0..h {
            let src = k_base + step * h * d + hh * d;
            let dst = (step * h + hh) * d;
            let head = &mut k[dst..dst + d];
            head.copy_from_slice(&mixed[src..src + d]);
            let mut sum = 0.0f32;
            for &val in head.iter() {
                sum += val * val;
            }
            let inv = 1.0f32 / (sum + 1e-6).sqrt();
            for val in head.iter_mut() {
                *val *= inv;
            }
        }
    }
    for step in 0..r {
        for hh in 0..h {
            let src = v_base + step * h * v + hh * v;
            let dst = (step * h + hh) * v;
            value[dst..dst + v].copy_from_slice(&mixed[src..src + v]);
        }
    }

    // beta = sigmoid(w_beta @ x) -> [step][head].
    w_beta.gemv_into(x_t, &mut beta_out);
    for b in beta_out.iter_mut() {
        *b = 1.0f32 / (1.0f32 + (-*b).exp());
    }

    // g = softplus(w_alpha @ x + dt_b) * ssm_a, clamped when decay_min < 0.
    w_alpha.gemv_into(x_t, &mut alpha_out);
    for hh in 0..h {
        let x = alpha_out[hh] + ssm_dt_b[hh];
        let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
        let mut val = sp * ssm_a[hh];
        if cfg.ssm_decay_min < 0.0 {
            val = val.clamp(cfg.ssm_decay_min, 0.0);
        }
        g[hh] = val;
    }

    // Per-head recurrent delta-net update (r Householder steps per token).
    out_head.fill(0.0);
    for hh in 0..h {
        let st = &mut state[hh * d * d..(hh + 1) * d * d];
        let qh = &q[hh * d..(hh + 1) * d];
        for step in 0..r {
            let ks = &k[(step * h + hh) * d..(step * h + hh + 1) * d];
            let vs = &value[(step * h + hh) * v..(step * h + hh + 1) * v];
            let beta = beta_out[step * h + hh];
            let decay = if step == 0 { g[hh].exp() } else { 1.0f32 };
            for j in 0..d {
                let row = &mut st[j * d..(j + 1) * d];
                if decay != 1.0f32 {
                    for val in row.iter_mut() {
                        *val *= decay;
                    }
                }
                let mut pred = 0.0f32;
                for i in 0..d {
                    pred += row[i] * ks[i];
                }
                let vj = if j < v { vs[j] } else { 0.0f32 };
                let delta = (vj - pred) * beta;
                for i in 0..d {
                    row[i] += ks[i] * delta;
                }
                if step == r - 1 && j < v {
                    let mut o = 0.0f32;
                    for i in 0..d {
                        o += row[i] * qh[i];
                    }
                    out_head[hh * v + j] = o * scale;
                }
            }
        }
    }

    // Gate by silu(attn_gate @ x), RMSNorm over v per head, apply ssm_norm.
    wg.gemv_into(x_t, &mut gate);
    for c in 0..h * v {
        let gval = gate[c];
        out_head[c] *= gval / (1.0f32 + (-gval).exp());
    }
    for hh in 0..h {
        let head = &mut out_head[hh * v..(hh + 1) * v];
        let mut sumsq = 0.0f32;
        for &val in head.iter() {
            sumsq += val * val;
        }
        let inv = 1.0f32 / (sumsq / v as f32 + cfg.norm_rms_eps).sqrt();
        for j in 0..v {
            out_normed[hh * v + j] = head[j] * inv * ssm_norm_w[hh * v + j];
        }
    }

    let mut block_out = vec![0.0f32; n_embd];
    wo.gemv_into(&out_normed, &mut block_out);
    Ok(block_out)
}

// Apply full MQA attention for a non-recurrent block.
//
// Reference semantics from llama.cpp `build_mqa` + `build_indexer_mask`
// (nemochonk.cpp):
//   Q = attn_q @ x  -> [n_head, d_head]
//   K = attn_k @ x  -> [n_head_kv, d_head], V = attn_v @ x
//   indexer K = LayerNorm(indexer_attn_k @ x) stored per token
//   if seq_len (cache + new token) <= indexer.top_k: dense causal attention
//   else: score each cached key with the lightning indexer
//         score[j] = sum_h ReLU(q_h · k_idx[j]) * w_h
//         q = LayerNorm(x, q_norm) @ attn_q_b, w = (proj @ x) / sqrt(dim*heads)
//         keep the top_k keys (the causal mask is implicit: the cache only
//         contains keys up to the current token)
//   out = attn_output @ concat_heads(softmax(QK^T/sqrt(d_head)) V)
//
// No RoPE and no attention gate on full layers.
fn mqa_forward_step(
    model: &NemoChonkModel,
    x_t: &[f32],
    il: usize,
    cfg: &NemoChonkConfig,
    k_cache: &mut Vec<f32>,
    v_cache: &mut Vec<f32>,
    idx_k_cache: &mut Vec<f32>,
) -> Result<Vec<f32>> {
    let n_embd = cfg.n_embd;
    let n_head = cfg.n_head_at(il);
    let n_head_kv = cfg.n_head_kv(il);
    let dk = cfg.n_embd_head_k;
    let dv = cfg.n_embd_head_v;
    let idx_dim = cfg.indexer_head_size;
    let idx_heads = cfg.indexer_n_head;
    if n_head == 0 || n_head_kv == 0 || dk == 0 || dv == 0 || n_head % n_head_kv != 0 {
        return Err(FerrisResError::Shape(format!(
            "blk.{} invalid MQA dims: heads={} kv={} dk={} dv={}",
            il, n_head, n_head_kv, dk, dv
        )));
    }
    if idx_dim == 0 || idx_heads == 0 || cfg.indexer_top_k == 0 {
        return Err(FerrisResError::Shape(format!(
            "blk.{} invalid indexer dims: dim={} heads={} top_k={}",
            il, idx_dim, idx_heads, cfg.indexer_top_k
        )));
    }
    if x_t.len() != n_embd {
        return Err(FerrisResError::Shape(format!(
            "blk.{} MQA input has {} values, expected {}",
            il,
            x_t.len(),
            n_embd
        )));
    }

    let wq = model.tensor_layer("attn_q.weight", il)?;
    let wk = model.tensor_layer("attn_k.weight", il)?;
    let wv = model.tensor_layer("attn_v.weight", il)?;
    let wo = model.tensor_layer("attn_output.weight", il)?;
    let check = |name: &str, t: &QuantTensor, rows: usize, cols: usize| -> Result<()> {
        if t.rows != rows || t.cols != cols {
            return Err(FerrisResError::Shape(format!(
                "blk.{} {} has shape {}x{}, expected {}x{}",
                il, name, t.rows, t.cols, rows, cols
            )));
        }
        Ok(())
    };
    check("attn_q.weight", wq, n_head * dk, n_embd)?;
    check("attn_k.weight", wk, n_head_kv * dk, n_embd)?;
    check("attn_v.weight", wv, n_head_kv * dv, n_embd)?;
    check("attn_output.weight", wo, n_embd, n_head * dv)?;

    let w_idx_k = model.tensor_layer("indexer.attn_k.weight", il)?;
    check("indexer.attn_k.weight", w_idx_k, idx_dim, n_embd)?;

    let k_dim = n_head_kv * dk;
    let v_dim = n_head_kv * dv;
    if k_cache.len() % k_dim != 0 || v_cache.len() % v_dim != 0 {
        return Err(FerrisResError::Shape(format!(
            "blk.{} MQA cache has partial position (k={}, v={})",
            il,
            k_cache.len(),
            v_cache.len()
        )));
    }
    let cached_len = k_cache.len() / k_dim;
    if v_cache.len() / v_dim != cached_len {
        return Err(FerrisResError::Shape(format!(
            "blk.{} MQA K/V cache lengths disagree: {} vs {}",
            il,
            cached_len,
            v_cache.len() / v_dim
        )));
    }
    if idx_k_cache.len() != cached_len * idx_dim {
        return Err(FerrisResError::Shape(format!(
            "blk.{} indexer cache length {} does not match {} cached positions of width {}",
            il,
            idx_k_cache.len(),
            cached_len,
            idx_dim
        )));
    }

    // Indexer key for the new token: LayerNorm(indexer_attn_k @ x) with
    // standard LayerNorm (mean/variance) using attention.layer_norm_epsilon.
    let idx_k_norm_w = model.layer_vec(il, "indexer.k_norm.weight")?;
    let idx_k_norm_b = model.layer_vec(il, "indexer.k_norm.bias")?;
    if idx_k_norm_w.len() != idx_dim || idx_k_norm_b.len() != idx_dim {
        return Err(FerrisResError::Shape(format!(
            "blk.{} indexer k_norm length mismatch: w={}, b={}, expected {}",
            il,
            idx_k_norm_w.len(),
            idx_k_norm_b.len(),
            idx_dim
        )));
    }
    let mut idx_k_raw = vec![0.0f32; idx_dim];
    w_idx_k.gemv_into(x_t, &mut idx_k_raw);
    let idx_k_new = layer_norm_vec(&idx_k_raw, &idx_k_norm_w, &idx_k_norm_b, cfg.norm_eps)?;
    idx_k_cache.extend_from_slice(&idx_k_new);

    let mut q = vec![0.0f32; n_head * dk];
    let mut k_new = vec![0.0f32; k_dim];
    let mut v_new = vec![0.0f32; v_dim];
    wq.gemv_into(x_t, &mut q);
    wk.gemv_into(x_t, &mut k_new);
    wv.gemv_into(x_t, &mut v_new);
    k_cache.extend_from_slice(&k_new);
    v_cache.extend_from_slice(&v_new);
    let seq_len = cached_len + 1;

    // Attention key positions to keep. Dense while the cached context fits in
    // indexer.top_k; otherwise keep the indexer's top_k keys in cache order.
    let indices: Vec<usize> = if seq_len <= cfg.indexer_top_k {
        (0..seq_len).collect()
    } else {
        select_indexer_top_k(model, x_t, il, cfg, idx_k_cache, seq_len)?
    };

    let scale = 1.0f32 / (dk as f32).sqrt();
    let group = n_head / n_head_kv;
    let mut attn_concat = vec![0.0f32; n_head * dv];
    let mut scores = vec![0.0f32; indices.len()];
    for hh in 0..n_head {
        let kvh = hh / group;
        let qh = &q[hh * dk..(hh + 1) * dk];
        let mut max_s = f32::NEG_INFINITY;
        for (ii, &s) in indices.iter().enumerate() {
            let ks = &k_cache[(s * n_head_kv + kvh) * dk..(s * n_head_kv + kvh + 1) * dk];
            let mut dot = 0.0f32;
            for i in 0..dk {
                dot += qh[i] * ks[i];
            }
            let sc = dot * scale;
            scores[ii] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }
        let mut sum_exp = 0.0f32;
        for sc in scores.iter_mut() {
            *sc = (*sc - max_s).exp();
            sum_exp += *sc;
        }
        let inv_sum = 1.0f32 / sum_exp;
        let out = &mut attn_concat[hh * dv..(hh + 1) * dv];
        out.fill(0.0);
        for (ii, &s) in indices.iter().enumerate() {
            let w = scores[ii] * inv_sum;
            let vs = &v_cache[(s * n_head_kv + kvh) * dv..(s * n_head_kv + kvh + 1) * dv];
            for j in 0..dv {
                out[j] += w * vs[j];
            }
        }
    }

    let mut out = vec![0.0f32; n_embd];
    wo.gemv_into(&attn_concat, &mut out);
    Ok(out)
}

/// Standard LayerNorm over one vector (population variance, matching ggml_norm).
fn layer_norm_vec(x: &[f32], gamma: &[f32], beta: &[f32], eps: f32) -> Result<Vec<f32>> {
    let n = x.len();
    if n == 0 || gamma.len() != n || beta.len() != n {
        return Err(FerrisResError::Shape(format!(
            "layer_norm size mismatch: x={}, gamma={}, beta={}",
            n,
            gamma.len(),
            beta.len()
        )));
    }
    let mean = x.iter().sum::<f32>() / n as f32;
    let variance = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
    let inv = 1.0f32 / (variance + eps).sqrt();
    Ok((0..n)
        .map(|i| (x[i] - mean) * inv * gamma[i] + beta[i])
        .collect())
}

/// Lightning-indexer top-k key selection for one query token.
///
/// Returns the selected cache positions in ascending order so the attention
/// softmax accumulates keys in causal order (matching the dense mask layout).
/// Computes `score[j] = sum_h ReLU(q_h · idx_k[j]) * w_h` where
/// `q = LayerNorm(x, q_norm) @ attn_q_b` and
/// `w = (indexer_proj @ x) / sqrt(indexer_head_size * indexer_n_head)`.
fn select_indexer_top_k(
    model: &NemoChonkModel,
    x_t: &[f32],
    il: usize,
    cfg: &NemoChonkConfig,
    idx_k_cache: &[f32],
    seq_len: usize,
) -> Result<Vec<usize>> {
    let n_embd = cfg.n_embd;
    let idx_dim = cfg.indexer_head_size;
    let idx_heads = cfg.indexer_n_head;
    let top_k = cfg.indexer_top_k.min(seq_len);
    if idx_k_cache.len() != seq_len * idx_dim {
        return Err(FerrisResError::Shape(format!(
            "blk.{} indexer cache length {} does not match {} positions of width {}",
            il,
            idx_k_cache.len(),
            seq_len,
            idx_dim
        )));
    }

    let q_norm_w = model.layer_vec(il, "indexer.q_norm.weight")?;
    let q_norm_b = model.layer_vec(il, "indexer.q_norm.bias")?;
    if q_norm_w.len() != n_embd || q_norm_b.len() != n_embd {
        return Err(FerrisResError::Shape(format!(
            "blk.{} indexer q_norm length mismatch: w={}, b={}, expected {}",
            il,
            q_norm_w.len(),
            q_norm_b.len(),
            n_embd
        )));
    }
    let x_norm = layer_norm_vec(x_t, &q_norm_w, &q_norm_b, cfg.norm_eps)?;

    let w_q_b = model.tensor_layer("indexer.attn_q_b.weight", il)?;
    if w_q_b.rows != idx_dim * idx_heads || w_q_b.cols != n_embd {
        return Err(FerrisResError::Shape(format!(
            "blk.{} indexer.attn_q_b.weight has shape {}x{}, expected {}x{}",
            il,
            w_q_b.rows,
            w_q_b.cols,
            idx_dim * idx_heads,
            n_embd
        )));
    }
    let mut q = vec![0.0f32; idx_dim * idx_heads];
    w_q_b.gemv_into(&x_norm, &mut q);

    let w_proj = model.tensor_layer("indexer.proj.weight", il)?;
    if w_proj.rows != idx_heads || w_proj.cols != n_embd {
        return Err(FerrisResError::Shape(format!(
            "blk.{} indexer.proj.weight has shape {}x{}, expected {}x{}",
            il, w_proj.rows, w_proj.cols, idx_heads, n_embd
        )));
    }
    let mut weights = vec![0.0f32; idx_heads];
    w_proj.gemv_into(x_t, &mut weights);
    let w_scale = 1.0f32 / ((idx_dim * idx_heads) as f32).sqrt();
    for w in weights.iter_mut() {
        *w *= w_scale;
    }

    let mut scores = vec![0.0f32; seq_len];
    for j in 0..seq_len {
        let key = &idx_k_cache[j * idx_dim..(j + 1) * idx_dim];
        let mut score = 0.0f32;
        for h in 0..idx_heads {
            let qh = &q[h * idx_dim..(h + 1) * idx_dim];
            let mut dot = 0.0f32;
            for i in 0..idx_dim {
                dot += qh[i] * key[i];
            }
            if dot > 0.0 {
                score += dot * weights[h];
            }
        }
        scores[j] = score;
    }

    let mut order: Vec<usize> = (0..seq_len).collect();
    if top_k < seq_len {
        order.select_nth_unstable_by(top_k, |&a, &b| {
            scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b))
        });
        order.truncate(top_k);
    }
    order.sort_unstable();
    Ok(order)
}

/// Soft-clamped squared ReLU used by NemoChonk FFNs:
/// `relu(16 * tanh(x / 16))^2` (llama.cpp `LLM_FFN_RELU_SQR`, `relu_clamp = 16`).
#[inline]
fn sqrelu(x: f32) -> f32 {
    let t = 16.0 * (x / 16.0).tanh();
    let r = if t > 0.0 { t } else { 0.0 };
    r * r
}

/// In-place RMSNorm with the given weight vector.
fn rms_norm_inplace(v: &mut [f32], gamma: &[f32], eps: f32) {
    let n = v.len();
    let mut sumsq = 0.0f32;
    for x in v.iter() {
        sumsq += *x * *x;
    }
    let inv = 1.0 / (sumsq / n as f32 + eps).sqrt();
    for (x, g) in v.iter_mut().zip(gamma.iter()) {
        *x = *x * inv * *g;
    }
}

/// Apply the latent MoE for one layer.
///
/// Reference semantics from llama.cpp `build_moe` (nemochonk.cpp:294-317):
/// ```text
/// logits   = ffn_gate_inp @ routed                      // [n_expert]
/// latent   = ffn_latent_down @ routed                   // [moe_latent_size]
/// probs    = sigmoid(logits), selection bias exp_probs_b (score space)
/// top_k    = expert_used_count by selection score
/// weights  = probs of selected experts, normalised, scaled by expert_weights_scale
/// routed_latent = sum_e weight[e] * ffn_down_exps[e] @ sqrelu(ffn_up_exps[e] @ latent)
/// routed_latent = RMSNorm(routed_latent, ffn_routed_norm)
/// shared   = ffn_down_shexp @ sqrelu(ffn_up_shexp @ x)
/// out      = shared + ffn_latent_up @ routed_latent
/// ```
///
/// Expert stacks are consumed through zero-copy `QuantTensor::gemv_rows_into`
/// views, so the 1.6B-element stacks are never materialised as f32.
fn moe_forward(
    model: &NemoChonkModel,
    x: &[f32],
    routed: &[f32],
    il: usize,
    cfg: &NemoChonkConfig,
) -> Result<Vec<f32>> {
    if cfg.n_ff_exp(il) == 0 {
        return Ok(x.to_vec());
    }

    let n_embd = cfg.n_embd;
    let n_tokens = x.len() / n_embd;
    let n_ff_exp = cfg.n_ff_exp(il);
    let n_expert = cfg.n_expert;
    let n_used = cfg.n_expert_used(il);
    let moe_latent_size = cfg.moe_latent_size;
    if routed.len() != x.len() {
        return Err(FerrisResError::Shape(format!(
            "blk.{} MoE routed input has {} values, expected {}",
            il,
            routed.len(),
            x.len()
        )));
    }
    if n_tokens == 0 || n_used == 0 || n_used > n_expert || moe_latent_size == 0 {
        return Err(FerrisResError::Shape(format!(
            "blk.{} invalid MoE dimensions: tokens={} used={} experts={} latent={}",
            il, n_tokens, n_used, n_expert, moe_latent_size
        )));
    }

    let ffn_gate_inp = model.tensor_layer("ffn_gate_inp.weight", il)?;
    let ffn_latent_down = model.tensor_layer("ffn_latent_down.weight", il)?;
    let ffn_latent_up = model.tensor_layer("ffn_latent_up.weight", il)?;
    let ffn_up_exps = model.tensor_layer("ffn_up_exps.weight", il)?;
    let ffn_down_exps = model.tensor_layer("ffn_down_exps.weight", il)?;
    let ffn_up_shexp = model.tensor_layer("ffn_up_shexp.weight", il)?;
    let ffn_down_shexp = model.tensor_layer("ffn_down_shexp.weight", il)?;

    let check = |name: &str, t: &QuantTensor, rows: usize, cols: usize| -> Result<()> {
        if t.cols != cols || t.rows < rows {
            return Err(FerrisResError::Shape(format!(
                "blk.{} {} has shape {}x{}, expected at least {}x{}",
                il, name, t.rows, t.cols, rows, cols
            )));
        }
        Ok(())
    };
    check("ffn_gate_inp.weight", ffn_gate_inp, n_expert, n_embd)?;
    check(
        "ffn_latent_down.weight",
        ffn_latent_down,
        moe_latent_size,
        n_embd,
    )?;
    check(
        "ffn_latent_up.weight",
        ffn_latent_up,
        n_embd,
        moe_latent_size,
    )?;
    check(
        "ffn_up_exps.weight",
        ffn_up_exps,
        n_expert.saturating_mul(n_ff_exp),
        moe_latent_size,
    )?;
    check(
        "ffn_down_exps.weight",
        ffn_down_exps,
        n_expert.saturating_mul(moe_latent_size),
        n_ff_exp,
    )?;
    check("ffn_up_shexp.weight", ffn_up_shexp, n_ff_exp, n_embd)?;
    check("ffn_down_shexp.weight", ffn_down_shexp, n_embd, n_ff_exp)?;

    let exp_probs_b = model.layer_vec(il, "exp_probs_b.bias")?;
    if exp_probs_b.len() != n_expert {
        return Err(FerrisResError::Shape(format!(
            "blk.{} exp_probs_b.bias has {} values, expected {}",
            il,
            exp_probs_b.len(),
            n_expert
        )));
    }
    let routed_norm_w = model.layer_vec(il, "ffn_routed_norm.weight")?;
    if routed_norm_w.len() != moe_latent_size {
        return Err(FerrisResError::Shape(format!(
            "blk.{} ffn_routed_norm.weight has {} values, expected {}",
            il,
            routed_norm_w.len(),
            moe_latent_size
        )));
    }

    let mut out = vec![0.0f32; n_tokens * n_embd];
    let mut logits = vec![0.0f32; n_expert];
    let mut latent = vec![0.0f32; moe_latent_size];
    let mut routed_latent = vec![0.0f32; moe_latent_size];
    let mut up = vec![0.0f32; n_ff_exp];
    let mut down = vec![0.0f32; moe_latent_size];
    let mut latent_out = vec![0.0f32; n_embd];
    let mut shared_up = vec![0.0f32; n_ff_exp];
    let mut shared_down = vec![0.0f32; n_embd];

    for t in 0..n_tokens {
        let x_t = &x[t * n_embd..(t + 1) * n_embd];
        let routed_t = &routed[t * n_embd..(t + 1) * n_embd];

        // Router logits over the routed (pre-expansion) shortcut.
        ffn_gate_inp.gemv_into(routed_t, &mut logits);

        let selected = if cfg.router_bias_on_logits {
            // Bias is in logit space: add before sigmoid, then select by the
            // resulting probabilities.
            for (l, b) in logits.iter_mut().zip(exp_probs_b.iter()) {
                *l += *b;
            }
            crate::model::model_mapper::topk_sigmoid(
                &logits,
                None,
                n_used,
                cfg.expert_weights_norm,
                cfg.expert_weights_scale,
            )
        } else {
            // Bias is in score (probability) space and affects selection only;
            // weights are the unbiased sigmoid probabilities.
            crate::model::model_mapper::topk_sigmoid(
                &logits,
                Some(&exp_probs_b),
                n_used,
                cfg.expert_weights_norm,
                cfg.expert_weights_scale,
            )
        };

        // Latent expansion of the routed shortcut.
        ffn_latent_down.gemv_into(routed_t, &mut latent);

        // Weighted sum over the selected experts only.
        routed_latent.fill(0.0);
        for &(expert, weight) in &selected {
            let up_start = expert * n_ff_exp;
            ffn_up_exps.gemv_rows_into(&latent, &mut up, up_start, n_ff_exp);
            for v in up.iter_mut() {
                *v = sqrelu(*v);
            }
            let down_start = expert * moe_latent_size;
            ffn_down_exps.gemv_rows_into(&up, &mut down, down_start, moe_latent_size);
            for (acc, &v) in routed_latent.iter_mut().zip(down.iter()) {
                *acc += weight * v;
            }
        }

        // Routed latent RMSNorm, then up-projection back to host width.
        rms_norm_inplace(&mut routed_latent, &routed_norm_w, cfg.norm_rms_eps);
        ffn_latent_up.gemv_into(&routed_latent, &mut latent_out);

        // Always-on shared expert on the post-attention FFN input.
        ffn_up_shexp.gemv_into(x_t, &mut shared_up);
        for v in shared_up.iter_mut() {
            *v = sqrelu(*v);
        }
        ffn_down_shexp.gemv_into(&shared_up, &mut shared_down);

        let out_t = &mut out[t * n_embd..(t + 1) * n_embd];
        for j in 0..n_embd {
            out_t[j] = shared_down[j] + latent_out[j];
        }
    }

    Ok(out)
}

// Apply dense squared-ReLU FFN for one layer.
//
// Reference semantics from llama.cpp `build_ffn` (nemochonk.cpp:244-250)
// with LLM_FFN_RELU_SQR: sqrelu(x) = clamp(relu(x)^2, 0, relu_clamp).
//
fn ffn_forward(
    model: &NemoChonkModel,
    normed: &[f32],
    il: usize,
    cfg: &NemoChonkConfig,
) -> Result<Vec<f32>> {
    if cfg.n_ff(il) == 0 {
        return Err(FerrisResError::Shape(format!(
            "ffn_forward called for layer {} with no dense feed-forward",
            il
        )));
    }

    let n_embd = cfg.n_embd;
    let n_tokens = normed.len() / n_embd;
    let n_ff = cfg.n_ff(il);

    // Load FFN weight tensors.
    let ffn_up = model.tensor_layer("ffn_up.weight", il)?;
    let ffn_down = model.tensor_layer("ffn_down.weight", il)?;

    // ffn_up: [n_ff, n_embd] (rows=n_ff, cols=n_embd)
    // ffn_down: [n_embd, n_ff] (rows=n_embd, cols=n_ff)
    if ffn_up.cols != n_embd || ffn_up.rows != n_ff {
        return Err(FerrisResError::Shape(format!(
            "blk.{} ffn_up has wrong shape: {}x{}, expected {}x{}",
            il, ffn_up.rows, ffn_up.cols, n_ff, n_embd
        )));
    }
    if ffn_down.rows != n_embd || ffn_down.cols != n_ff {
        return Err(FerrisResError::Shape(format!(
            "blk.{} ffn_down has wrong shape: {}x{}, expected {}x{}",
            il, ffn_down.rows, ffn_down.cols, n_embd, n_ff
        )));
    }

    let mut out = vec![0.0f32; normed.len()];

    for t in 0..n_tokens {
        let x_start = t * n_embd;
        let x = &normed[x_start..x_start + n_embd];

        // 1) up = ffn_up @ x -> [n_ff]
        let mut up = vec![0.0f32; n_ff];
        ffn_up.gemv_into(x, &mut up);

        // 2) sqrelu: relu(16 * tanh(up / 16))^2 (soft clamp; relu_clamp=16)
        let mut sqrelu_x = vec![0.0f32; n_ff];
        for j in 0..n_ff {
            sqrelu_x[j] = sqrelu(up[j]);
        }

        // 3) down = ffn_down @ sqrelu_x -> [n_embd]
        let mut down = vec![0.0f32; n_embd];
        ffn_down.gemv_into(&sqrelu_x, &mut down);

        // 4) FFN update only: the residual lives in the HC streams.
        out[x_start..x_start + n_embd].copy_from_slice(&down);
    }

    Ok(out)
}

/// hc_read: sum_s read[s] * streams[s,t,c], then RMSNorm per token.
/// streams: [(t*hc+s)*n_embd+c]; output: [t*n_embd+c].
fn hc_read(
    streams: &[f32],
    read_w: &[f32],
    hc: usize,
    n_tokens: usize,
    gamma: &[f32],
    eps: f32,
) -> Result<Vec<f32>> {
    let n_embd = gamma.len();
    if streams.len() != n_embd * hc * n_tokens {
        return Err(FerrisResError::Shape(format!(
            "streams has {} values, expected {}",
            streams.len(),
            n_embd * hc * n_tokens
        )));
    }
    if read_w.len() != hc {
        return Err(FerrisResError::Shape(format!(
            "read_w has {} values, expected {}",
            read_w.len(),
            hc
        )));
    }
    if gamma.len() != n_embd {
        return Err(FerrisResError::Shape(format!(
            "gamma has {} values, expected {}",
            gamma.len(),
            n_embd
        )));
    }
    let mut sum = vec![0.0f32; n_tokens * n_embd];
    for t in 0..n_tokens {
        for c in 0..n_embd {
            let mut acc = 0.0;
            for s in 0..hc {
                let idx = (t * hc + s) * n_embd + c;
                acc += read_w[s] * streams[idx];
            }
            sum[t * n_embd + c] = acc;
        }
    }
    // RMSNorm per token.
    let mut out = vec![0.0f32; sum.len()];
    for t in 0..n_tokens {
        let start = t * n_embd;
        let mut sumsq = 0.0;
        for c in 0..n_embd {
            sumsq += sum[start + c] * sum[start + c];
        }
        let inv = 1.0 / (sumsq / n_embd as f32 + eps).sqrt();
        for c in 0..n_embd {
            out[start + c] = sum[start + c] * inv * gamma[c];
        }
    }
    Ok(out)
}

/// hc_write: out[s,t,c] = Σ_tp mix[s,tp] * streams[tp,t,c] + write[s] * block_out[t,c].
fn hc_write(
    streams: &[f32],
    mix: &[f32],
    write: &[f32],
    block_out: &[f32],
    hc: usize,
    n_tokens: usize,
    n_embd: usize,
) -> Result<Vec<f32>> {
    if streams.len() != n_embd * hc * n_tokens {
        return Err(FerrisResError::Shape(format!(
            "streams has {} values, expected {}",
            streams.len(),
            n_embd * hc * n_tokens
        )));
    }
    if mix.len() != hc * hc {
        return Err(FerrisResError::Shape(format!(
            "mix has {} values, expected {}",
            mix.len(),
            hc * hc
        )));
    }
    if write.len() != hc {
        return Err(FerrisResError::Shape(format!(
            "write has {} values, expected {}",
            write.len(),
            hc
        )));
    }
    if block_out.len() != n_embd * n_tokens {
        return Err(FerrisResError::Shape(format!(
            "block_out has {} values, expected {}",
            block_out.len(),
            n_embd * n_tokens
        )));
    }
    let mut out = vec![0.0f32; streams.len()];
    for t in 0..n_tokens {
        for s in 0..hc {
            for c in 0..n_embd {
                let mut acc = 0.0;
                for tp in 0..hc {
                    let src = (t * hc + tp) * n_embd + c;
                    acc += mix[s * hc + tp] * streams[src];
                }
                let bidx = t * n_embd + c;
                acc += write[s] * block_out[bidx];
                out[(t * hc + s) * n_embd + c] = acc;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::nested::{NestedModel, Tokenizer};
    use crate::model::tokenizer::SimpleTokenizer;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    enum TestMetaValue {
        U32(u32),
        F32(f32),
        Bool(bool),
        Str(&'static str),
        ArrU32(Vec<u32>),
    }

    struct TestTensor {
        name: String,
        /// GGML order: `[cols, rows, ...]` (innermost dimension first).
        dims: Vec<u64>,
        data: Vec<f32>,
    }

    fn push_string(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn write_meta_value(out: &mut Vec<u8>, v: &TestMetaValue) {
        match v {
            TestMetaValue::U32(x) => {
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&x.to_le_bytes());
            }
            TestMetaValue::F32(x) => {
                out.extend_from_slice(&6u32.to_le_bytes());
                out.extend_from_slice(&x.to_le_bytes());
            }
            TestMetaValue::Bool(x) => {
                out.extend_from_slice(&7u32.to_le_bytes());
                out.push(u8::from(*x));
            }
            TestMetaValue::Str(s) => {
                out.extend_from_slice(&8u32.to_le_bytes());
                push_string(out, s);
            }
            TestMetaValue::ArrU32(vals) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
                for x in vals {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
    }

    fn write_synthetic_gguf(
        path: &Path,
        metadata: &[(&str, TestMetaValue)],
        tensors: &[TestTensor],
    ) {
        let align32 = |n: usize| (n + 31) & !31;
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
        for (key, value) in metadata {
            push_string(&mut out, key);
            write_meta_value(&mut out, value);
        }

        let mut offsets = Vec::with_capacity(tensors.len());
        let mut offset = 0usize;
        for t in tensors {
            let elements: usize = t.dims.iter().map(|&d| d as usize).product();
            assert_eq!(elements, t.data.len(), "tensor {} data len", t.name);
            offsets.push(offset);
            offset = align32(offset + t.data.len() * 4);
            push_string(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes()); // GgmlType::F32
            out.extend_from_slice(&(offsets.last().copied().unwrap() as u64).to_le_bytes());
        }
        let data_start = align32(out.len());
        out.resize(data_start, 0);
        for (t, &offset) in tensors.iter().zip(&offsets) {
            // Written in tensor order, so the current buffer end is the start
            // of this tensor's aligned slot; check that against the declared
            // offset before appending the payload.
            assert_eq!(out.len() - data_start, offset, "tensor {} offset", t.name);
            for &x in &t.data {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out.resize(data_start + align32(out.len() - data_start), 0);
        }
        std::fs::write(path, &out).expect("write synthetic GGUF");
    }

    fn xorshift(seed: &mut u32) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        ((*seed as f64) / (u32::MAX as f64) as f64 * 2.0 - 1.0) as f32
    }

    fn rand_vec(len: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut s = seed.max(1);
        (0..len).map(|_| xorshift(&mut s) * scale).collect()
    }

    fn nonzero_rand_vec(len: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut s = seed.max(1);
        (0..len)
            .map(|_| {
                let v = xorshift(&mut s) * scale;
                if v.abs() < scale * 0.1 {
                    if v < 0.0 {
                        v - scale * 0.1
                    } else {
                        v + scale * 0.1
                    }
                } else {
                    v
                }
            })
            .collect()
    }

    fn hc_mix() -> Vec<f32> {
        let mut m = vec![0.03f32; 9];
        m[0] += 0.9;
        m[4] += 0.9;
        m[8] += 0.9;
        m
    }

    fn synthetic_nemochonk_spec(
        indexer_top_k: u32,
    ) -> (Vec<(&'static str, TestMetaValue)>, Vec<TestTensor>) {
        let meta = vec![
            ("general.architecture", TestMetaValue::Str("nemochonk")),
            ("nemochonk.block_count", TestMetaValue::U32(2)),
            ("nemochonk.context_length", TestMetaValue::U32(64)),
            ("nemochonk.embedding_length", TestMetaValue::U32(8)),
            ("nemochonk.vocab_size", TestMetaValue::U32(16)),
            (
                "nemochonk.feed_forward_length",
                TestMetaValue::ArrU32(vec![16, 0]),
            ),
            (
                "nemochonk.expert_feed_forward_length",
                TestMetaValue::ArrU32(vec![0, 8]),
            ),
            ("nemochonk.expert_used_count", TestMetaValue::U32(2)),
            ("nemochonk.expert_count", TestMetaValue::U32(2)),
            ("nemochonk.expert_shared_count", TestMetaValue::U32(1)),
            ("nemochonk.expert_weights_scale", TestMetaValue::F32(1.0)),
            ("nemochonk.expert_weights_norm", TestMetaValue::Bool(true)),
            ("nemochonk.expert_gating_func", TestMetaValue::U32(2)),
            ("nemochonk.moe_latent_size", TestMetaValue::U32(4)),
            ("nemochonk.router_bias_space", TestMetaValue::Str("score")),
            ("nemochonk.attention.head_count", TestMetaValue::U32(1)),
            (
                "nemochonk.attention.head_count_kv",
                TestMetaValue::ArrU32(vec![0, 1]),
            ),
            ("nemochonk.attention.key_length", TestMetaValue::U32(4)),
            ("nemochonk.attention.value_length", TestMetaValue::U32(4)),
            (
                "nemochonk.attention.indexer.head_count",
                TestMetaValue::U32(1),
            ),
            (
                "nemochonk.attention.indexer.key_length",
                TestMetaValue::U32(4),
            ),
            (
                "nemochonk.attention.indexer.top_k",
                TestMetaValue::U32(indexer_top_k),
            ),
            (
                "nemochonk.attention.layer_norm_rms_epsilon",
                TestMetaValue::F32(1e-5),
            ),
            (
                "nemochonk.attention.layer_norm_epsilon",
                TestMetaValue::F32(1e-5),
            ),
            ("nemochonk.rope.freq_base", TestMetaValue::F32(10_000.0)),
            ("nemochonk.ssm.conv_kernel", TestMetaValue::U32(4)),
            ("nemochonk.ssm.inner_size", TestMetaValue::U32(64)),
            ("nemochonk.ssm.state_size", TestMetaValue::U32(128)),
            ("nemochonk.ssm.time_step_rank", TestMetaValue::U32(1)),
            ("nemochonk.ssm.group_count", TestMetaValue::U32(1)),
            ("nemochonk.ssm.decay_min", TestMetaValue::F32(0.0)),
            ("nemochonk.hyper_connection.count", TestMetaValue::U32(3)),
        ];

        let mut tensors = Vec::new();
        let mut add = |name: &str, dims: Vec<u64>, data: Vec<f32>| {
            tensors.push(TestTensor {
                name: name.to_string(),
                dims,
                data,
            });
        };

        // Globals: matrices are `[n_embd=8, rows]` in GGML order.
        add(
            "token_embd.weight",
            vec![8, 16],
            nonzero_rand_vec(8 * 16, 11, 0.4),
        );
        add(
            "output.weight",
            vec![8, 16],
            nonzero_rand_vec(8 * 16, 12, 0.4),
        );
        add("output_norm.weight", vec![8, 1], vec![1.0; 8]);
        add("hc_head_read.weight", vec![3, 1], vec![1.0 / 3.0; 3]);

        // Block 0: GDP (head_count_kv=0) + dense squared-ReLU FFN (16 wide).
        add("blk.0.attn_norm.weight", vec![8, 1], vec![1.0; 8]);
        add("blk.0.hc_attn_read.weight", vec![3, 1], vec![1.0 / 3.0; 3]);
        add("blk.0.hc_attn_write.weight", vec![3, 1], vec![0.1; 3]);
        add("blk.0.hc_attn_mix.weight", vec![3, 3], hc_mix());
        add(
            "blk.0.attn_q.weight",
            vec![8, 128],
            nonzero_rand_vec(8 * 128, 21, 0.2),
        );
        add(
            "blk.0.attn_k.weight",
            vec![8, 384],
            nonzero_rand_vec(8 * 384, 22, 0.2),
        );
        add(
            "blk.0.attn_v.weight",
            vec![8, 192],
            nonzero_rand_vec(8 * 192, 23, 0.2),
        );
        add(
            "blk.0.attn_gate.weight",
            vec![8, 64],
            nonzero_rand_vec(8 * 64, 24, 0.2),
        );
        add(
            "blk.0.attn_output.weight",
            vec![64, 8],
            nonzero_rand_vec(64 * 8, 25, 0.2),
        );
        add(
            "blk.0.ssm_conv1d.weight",
            vec![4, 704],
            nonzero_rand_vec(4 * 704, 26, 0.2),
        );
        add(
            "blk.0.ssm_alpha.weight",
            vec![8, 1],
            nonzero_rand_vec(8, 27, 0.2),
        );
        add(
            "blk.0.ssm_beta.weight",
            vec![8, 3],
            nonzero_rand_vec(8 * 3, 28, 0.2),
        );
        add("blk.0.ssm_a.weight", vec![1, 1], vec![0.5]);
        add("blk.0.ssm_dt.bias", vec![1, 1], vec![0.0]);
        add("blk.0.ssm_norm.weight", vec![64, 1], vec![1.0; 64]);
        add("blk.0.ffn_norm.weight", vec![8, 1], vec![1.0; 8]);
        add("blk.0.hc_ffn_read.weight", vec![3, 1], vec![1.0 / 3.0; 3]);
        add("blk.0.hc_ffn_write.weight", vec![3, 1], vec![0.1; 3]);
        add("blk.0.hc_ffn_mix.weight", vec![3, 3], hc_mix());
        add(
            "blk.0.ffn_up.weight",
            vec![8, 16],
            nonzero_rand_vec(8 * 16, 29, 0.2),
        );
        add(
            "blk.0.ffn_down.weight",
            vec![16, 8],
            nonzero_rand_vec(16 * 8, 30, 0.2),
        );

        // Block 1: dense MQA (head_count_kv=1) + latent MoE (latent=4, 2 experts).
        add("blk.1.attn_norm.weight", vec![8, 1], vec![1.0; 8]);
        add("blk.1.hc_attn_read.weight", vec![3, 1], vec![1.0 / 3.0; 3]);
        add("blk.1.hc_attn_write.weight", vec![3, 1], vec![0.1; 3]);
        add("blk.1.hc_attn_mix.weight", vec![3, 3], hc_mix());
        add(
            "blk.1.attn_q.weight",
            vec![8, 4],
            nonzero_rand_vec(8 * 4, 41, 0.2),
        );
        add(
            "blk.1.attn_k.weight",
            vec![8, 4],
            nonzero_rand_vec(8 * 4, 42, 0.2),
        );
        add(
            "blk.1.attn_v.weight",
            vec![8, 4],
            nonzero_rand_vec(8 * 4, 43, 0.2),
        );
        add(
            "blk.1.attn_output.weight",
            vec![4, 8],
            nonzero_rand_vec(4 * 8, 44, 0.2),
        );
        // Indexer tensors are validated by name; shapes mirror llama.cpp's
        // load_arch_tensors.
        add("blk.1.indexer.q_norm.weight", vec![8, 1], vec![1.0; 8]);
        add("blk.1.indexer.q_norm.bias", vec![8, 1], vec![0.0; 8]);
        add("blk.1.indexer.k_norm.weight", vec![4, 1], vec![1.0; 4]);
        add("blk.1.indexer.k_norm.bias", vec![4, 1], vec![0.0; 4]);
        add(
            "blk.1.indexer.attn_q_b.weight",
            vec![8, 4],
            rand_vec(8 * 4, 45, 0.1),
        );
        add(
            "blk.1.indexer.attn_k.weight",
            vec![8, 4],
            rand_vec(8 * 4, 46, 0.1),
        );
        add(
            "blk.1.indexer.proj.weight",
            vec![8, 1],
            rand_vec(8, 47, 0.1),
        );
        add("blk.1.ffn_norm.weight", vec![8, 1], vec![1.0; 8]);
        add("blk.1.hc_ffn_read.weight", vec![3, 1], vec![1.0 / 3.0; 3]);
        add("blk.1.hc_ffn_write.weight", vec![3, 1], vec![0.1; 3]);
        add("blk.1.hc_ffn_mix.weight", vec![3, 3], hc_mix());
        add("blk.1.hc_moe_read.weight", vec![3, 1], vec![1.0 / 3.0; 3]);
        add("blk.1.ffn_pre_exp_norm.weight", vec![8, 1], vec![1.0; 8]);
        add(
            "blk.1.ffn_gate_inp.weight",
            vec![8, 2],
            nonzero_rand_vec(8 * 2, 51, 0.2),
        );
        add("blk.1.exp_probs_b.bias", vec![2, 1], vec![0.05, -0.05]);
        add(
            "blk.1.ffn_latent_down.weight",
            vec![8, 4],
            nonzero_rand_vec(8 * 4, 52, 0.2),
        );
        add(
            "blk.1.ffn_latent_up.weight",
            vec![4, 8],
            nonzero_rand_vec(4 * 8, 53, 0.2),
        );
        add("blk.1.ffn_routed_norm.weight", vec![4, 1], vec![1.0; 4]);
        add(
            "blk.1.ffn_up_exps.weight",
            vec![4, 16],
            nonzero_rand_vec(4 * 16, 54, 0.2),
        );
        add(
            "blk.1.ffn_down_exps.weight",
            vec![8, 8],
            nonzero_rand_vec(8 * 8, 55, 0.2),
        );
        add(
            "blk.1.ffn_up_shexp.weight",
            vec![8, 8],
            nonzero_rand_vec(8 * 8, 56, 0.2),
        );
        add(
            "blk.1.ffn_down_shexp.weight",
            vec![8, 8],
            nonzero_rand_vec(8 * 8, 57, 0.2),
        );

        (meta, tensors)
    }

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn load_tiny_model() -> (NemoChonkModel, PathBuf) {
        load_tiny_model_with_top_k(2048)
    }

    fn load_tiny_model_with_top_k(indexer_top_k: u32) -> (NemoChonkModel, PathBuf) {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "ferrisres_nemochonk_tiny_{}_{}.gguf",
            std::process::id(),
            id
        ));
        let (meta, tensors) = synthetic_nemochonk_spec(indexer_top_k);
        write_synthetic_gguf(&path, &meta, &tensors);
        let model = NemoChonkModel::load(&path).expect("load synthetic NemoChonk");
        (model, path)
    }

    struct PatternNestedModel {
        dim: usize,
        tag: f32,
        calls: Arc<Mutex<Vec<Vec<u32>>>>,
        tokenizer: SimpleTokenizer,
    }

    impl PatternNestedModel {
        fn new(dim: usize, tag: f32) -> (Self, Arc<Mutex<Vec<Vec<u32>>>>) {
            let calls = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    dim,
                    tag,
                    calls: calls.clone(),
                    tokenizer: SimpleTokenizer::new(),
                },
                calls,
            )
        }
    }

    impl NestedModel for PatternNestedModel {
        fn forward(&self, tokens: &[u32]) -> Result<Vec<f32>> {
            self.calls.lock().unwrap().push(tokens.to_vec());
            let last = tokens.last().copied().unwrap_or(0) as f32;
            Ok((0..self.dim)
                .map(|j| self.tag * (j as f32 + 1.0) * 0.1 + last * 0.01)
                .collect())
        }

        fn dim(&self) -> usize {
            self.dim
        }

        fn vocab_size(&self) -> usize {
            16
        }

        fn tokenizer(&self) -> Result<&dyn Tokenizer> {
            Ok(&self.tokenizer)
        }
    }

    fn assert_finite(v: &[f32]) {
        assert!(
            v.iter().all(|x| x.is_finite()),
            "non-finite values in {:?}",
            v
        );
    }

    #[test]
    fn tiny_synthetic_host_forward_and_cache_incremental_equivalence() {
        let (model, path) = load_tiny_model();
        let tokens = [1u32, 5, 9, 3, 7];

        let full = model.forward_logits(&tokens).unwrap();
        assert_eq!(full.len(), 16);
        assert_finite(&full);
        assert!(full.iter().any(|&x| x.abs() > 1e-6), "all logits near zero");

        // Fresh calls are deterministic.
        assert_eq!(model.forward_logits(&tokens).unwrap(), full);

        // Token-by-token incremental decode matches a single prefill of the
        // same token stream bit-for-bit and exercises GDP conv/state + MQA K/V.
        let mut cache = model.new_cache().unwrap();
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);
        let mut incremental = None;
        for chunk in [&tokens[..1], &tokens[1..3], &tokens[3..]] {
            incremental = Some(model.forward_logits_cached(chunk, &mut cache).unwrap());
        }
        assert_eq!(cache.len(), tokens.len());
        assert_eq!(incremental.unwrap(), full);

        // Reset zeroes recurrent/KV state and restores fresh-prefill behavior.
        cache.reset();
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);
        let after_reset = model.forward_logits_cached(&tokens, &mut cache).unwrap();
        assert_eq!(after_reset, full);

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn tiny_synthetic_nested_alpha_projection_and_swap() {
        let (mut model, path) = load_tiny_model();
        let tokens = [2u32, 4, 6, 8];
        let host_logits = model.forward_logits(&tokens).unwrap();
        assert_finite(&host_logits);
        assert_eq!(model.cfg.n_embd, 8);

        let (nested, calls) = PatternNestedModel::new(4, 1.0);
        model = model.with_nested(Box::new(nested), 0.0).unwrap();
        assert!(model.has_nested());
        assert_eq!(model.nested_alpha(), 0.0);
        assert_eq!(model.nested_projection().map(|p| p.len()), Some(8 * 4));

        // alpha=0.0 is host-only: identical logits and nested never runs.
        assert_eq!(model.forward_logits(&tokens).unwrap(), host_logits);
        assert!(calls.lock().unwrap().is_empty());

        // alpha=0.5 invokes the nested model for each growing prefix and
        // changes the host output only through stream-0 blending.
        model.set_nested_alpha(0.5);
        assert_eq!(model.nested_alpha(), 0.5);
        let half_logits = model.forward_logits(&tokens).unwrap();
        assert_finite(&half_logits);
        assert_ne!(half_logits, host_logits);
        {
            let seen = calls.lock().unwrap();
            assert_eq!(seen.len(), tokens.len());
            for (i, prefix) in seen.iter().enumerate() {
                assert_eq!(prefix.as_slice(), &tokens[..=i]);
            }
        }

        // alpha=1.0 is another endpoint and clamps out-of-range values.
        model.set_nested_alpha(2.0);
        assert_eq!(model.nested_alpha(), 1.0);
        let nested_logits = model.forward_logits(&tokens).unwrap();
        assert_finite(&nested_logits);
        assert_ne!(nested_logits, half_logits);
        model.set_nested_alpha(-1.0);
        assert_eq!(model.nested_alpha(), 0.0);
        assert_eq!(model.forward_logits(&tokens).unwrap(), host_logits);
        model.set_nested_alpha(1.0);

        // Host-owned projection is mutable and affects the blended result.
        let proj_len = 8 * 4;
        {
            let proj = model.nested_projection_mut().expect("projection present");
            assert_eq!(proj.len(), proj_len);
            proj.fill(0.0);
        }
        let zero_proj_logits = model.forward_logits(&tokens).unwrap();
        assert_finite(&zero_proj_logits);
        assert_ne!(zero_proj_logits, nested_logits);

        // Runtime swap replaces the nested model and re-sizes the projection
        // while preserving host weights (host-only output unchanged after clear).
        let (swapped, swapped_calls) = PatternNestedModel::new(6, 2.0);
        model.swap_nested(Box::new(swapped), 0.5);
        assert_eq!(model.nested_alpha(), 0.5);
        assert_eq!(model.nested_projection().map(|p| p.len()), Some(8 * 6));
        let swapped_logits = model.forward_logits(&tokens).unwrap();
        assert_finite(&swapped_logits);
        assert_ne!(swapped_logits, host_logits);
        assert_eq!(swapped_calls.lock().unwrap().len(), tokens.len());

        model.clear_nested();
        assert!(!model.has_nested());
        assert!(model.nested_projection().is_none());
        assert_eq!(model.forward_logits(&tokens).unwrap(), host_logits);

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn tiny_synthetic_nested_calibration_learns_adapter() {
        let (mut model, path) = load_tiny_model();
        let (nested, _calls) = PatternNestedModel::new(4, 1.0);
        model = model.with_nested(Box::new(nested), 0.5).unwrap();
        let tokens = [1u32, 5, 9, 3, 7];
        let report = model
            .calibrate_nested(&tokens, &[0.1, 0.25, 0.5])
            .expect("calibration succeeds");
        assert_eq!(report.tokens, tokens.len());
        assert_eq!(report.host_embd, 8);
        assert_eq!(report.nested_dim, 4);
        assert_eq!(report.projection_len, 8 * 4);
        assert!(report.host_only_nll.is_finite());
        assert!((report.alpha - model.nested_alpha()).abs() < 1e-7);
        assert!(report.candidate_nlls.iter().any(|(a, _)| *a == 0.0));
        for candidate in [0.1f32, 0.25, 0.5] {
            assert!(report.candidate_nlls.iter().any(|(a, _)| *a == candidate));
        }
        // The learned adapter round-trips into a fresh copy of the host model.
        let adapter = model.nested_adapter().unwrap();
        let (mut model2, path2) = load_tiny_model();
        let (nested2, _calls2) = PatternNestedModel::new(4, 1.0);
        model2 = model2.with_nested(Box::new(nested2), 0.0).unwrap();
        model2.apply_nested_adapter(&adapter).unwrap();
        assert_eq!(model2.nested_alpha(), model.nested_alpha());
        assert_eq!(model2.nested_projection(), model.nested_projection());
        let _ = std::fs::remove_file(path2);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn tiny_synthetic_subsumption_test_measures_drop_and_restores_alpha() {
        let (mut model, path) = load_tiny_model();
        let (nested, _calls) = PatternNestedModel::new(4, 1.0);
        model = model.with_nested(Box::new(nested), 0.5).unwrap();
        let tokens = [1u32, 5, 9, 3, 7];

        let saved = model.nested_alpha();
        let rep = model
            .subsumption_test(&tokens, 0.25)
            .expect("subsumption test succeeds");
        assert_eq!(rep.tokens, tokens.len());
        assert_eq!(rep.alpha, 0.25);
        assert!(rep.host_only_nll.is_finite());
        assert!(rep.calibrated_nll.is_finite());
        assert!((rep.subsumption_drop - (rep.calibrated_nll - rep.host_only_nll)).abs() < 1e-6);
        // Alpha is restored after the test.
        assert_eq!(model.nested_alpha(), saved);

        // alpha=0 (host-only) and the host_only leg of the report agree.
        let host_only = model.subsumption_test(&tokens, 0.0).expect("alpha 0 works");
        assert!((host_only.calibrated_nll - host_only.host_only_nll).abs() < 1e-6);
        assert!((host_only.subsumption_drop).abs() < 1e-6);

        // Fewer than two tokens is rejected.
        assert!(model.subsumption_test(&[1u32], 0.5).is_err());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn tiny_synthetic_reversible_removal_round_trip() {
        let (mut model, path) = load_tiny_model();
        let (nested, _calls) = PatternNestedModel::new(4, 1.0);
        model = model.with_nested(Box::new(nested), 0.5).unwrap();
        let tokens = [1u32, 5, 9, 3, 7];
        model
            .calibrate_nested(&tokens, &[0.05, 0.1])
            .expect("calibration succeeds");

        // Snapshot the calibrated adapter (reversible removal step 1).
        let adapter = model.nested_adapter().unwrap();
        let calibrated_logits = model.forward_logits(&tokens).unwrap();

        // Remove the nested model: alpha=0 makes the host run host-only.
        let pre_removal_alpha = model.nested_alpha();
        model.set_nested_alpha(0.0);
        let removed_logits = model.forward_logits(&tokens).unwrap();
        assert_ne!(removed_logits, calibrated_logits);

        // Restore the adapter: logits match the pre-removal calibrated state.
        model.apply_nested_adapter(&adapter).unwrap();
        assert_eq!(model.nested_alpha(), pre_removal_alpha);
        let restored_logits = model.forward_logits(&tokens).unwrap();
        assert_eq!(restored_logits, calibrated_logits);

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn tiny_synthetic_indexer_dense_and_sparse_paths() {
        let dense = load_tiny_model();
        let (dense_model, dense_path) = dense;
        let sparse = load_tiny_model_with_top_k(2);
        let (sparse_model, sparse_path) = sparse;
        let tokens = [1u32, 5, 9, 3, 7];

        // Prefixes within indexer.top_k use the dense causal attention path
        // and must match a model configured with a huge top_k exactly.
        for prefix_len in 1..=2 {
            let p = &tokens[..prefix_len];
            let d = dense_model.forward_logits(p).unwrap();
            let s = sparse_model.forward_logits(p).unwrap();
            assert_finite(&s);
            assert_eq!(s, d, "dense/sparse mismatch for prefix len {}", prefix_len);
        }

        // Once the prefix exceeds top_k, the indexer restricts attention to
        // the selected keys, changing the output vs dense attention.
        let dense_long = dense_model.forward_logits(&tokens).unwrap();
        let sparse_long = sparse_model.forward_logits(&tokens).unwrap();
        assert_finite(&sparse_long);
        assert_ne!(sparse_long, dense_long);

        // Sparse attention is deterministic and works through the incremental
        // cache path (each chunk's query selects from the cache as it grows).
        assert_eq!(sparse_model.forward_logits(&tokens).unwrap(), sparse_long);
        let mut cache = sparse_model.new_cache().unwrap();
        let mut incremental = None;
        for chunk in [&tokens[..1], &tokens[1..3], &tokens[3..4], &tokens[4..]] {
            incremental = Some(
                sparse_model
                    .forward_logits_cached(chunk, &mut cache)
                    .unwrap(),
            );
        }
        assert_eq!(cache.len(), tokens.len());
        assert_eq!(incremental.unwrap(), sparse_long);

        cache.reset();
        assert_eq!(
            sparse_model
                .forward_logits_cached(&tokens, &mut cache)
                .unwrap(),
            sparse_long
        );

        let _ = std::fs::remove_file(dense_path);
        let _ = std::fs::remove_file(sparse_path);
    }
}
