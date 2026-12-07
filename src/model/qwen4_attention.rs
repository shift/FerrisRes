//! Qwen4-Exp full-attention layer (the non-recurrent blocks).
//!
//! This is `build_layer_attn` + `build_attn_qsa` from
//! `src/models/qwen4exp.cpp`, minus the QSA indexer itself (that lives in
//! [`crate::model::qwen4_qsa`] and supplies the per-token dense mask):
//!
//! * `attn_q` produces interleaved `[q_head0 | gate_head0 | q_head1 | ...]`
//!   (16 heads × 256, 8192 rows);
//! * per-head RMSNorm `attn_q_norm` and the first 64 dimensions rotated with
//!   the partial M-RoPE from [`crate::model::qwen4_rope`];
//! * `attn_k` / `attn_v` produce 2 KV heads × 256, `attn_k_norm` on K;
//! * GQA softmax attention over the cached cells allowed by the QSA mask
//!   (query head `h` reads KV head `h / (n_head / n_head_kv)`);
//! * `attn_out * sigmoid(gate)` then `attn_output` (4096 → 2048).
//!
//! Prefill and one-step decode use the same path: append the projected K/V to
//! [`AttentionKvCache`], then attend with each token's mask.

use crate::error::{FerrisResError, Result};
use crate::model::qwen4_exp::Qwen4ExpConfig;
use crate::model::qwen4_matrix::Qwen4Matrix;
use crate::model::qwen4_qsa::rms_norm_in_place;
use crate::model::qwen4_rope::{apply as apply_rope, MRopeConfig, MRopePosition};

/// Full-attention shape and RoPE parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct FullAttentionConfig {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    /// Key/value head width (`attention.key_length` / `value_length`).
    pub head_dim: usize,
    pub eps: f32,
    /// Attention logit scale; `1/sqrt(head_dim)` for qwen4exp.
    pub scale: f32,
    pub rope: MRopeConfig,
}

impl FullAttentionConfig {
    pub fn qwen4exp() -> Self {
        let head_dim = 256;
        Self {
            n_embd: 2048,
            n_head: 16,
            n_head_kv: 2,
            head_dim,
            eps: 1e-6,
            scale: 1.0 / (head_dim as f32).sqrt(),
            rope: MRopeConfig::qwen4exp(),
        }
    }

    pub fn from_model(cfg: &Qwen4ExpConfig) -> Result<Self> {
        let attn = Self {
            n_embd: cfg.n_embd,
            n_head: cfg.n_head,
            n_head_kv: cfg.n_head_kv,
            head_dim: cfg.n_embd_head_k,
            eps: cfg.norm_rms_eps,
            scale: 1.0 / (cfg.n_embd_head_k as f32).sqrt(),
            rope: MRopeConfig {
                n_dims: cfg.rope_dimension_count,
                sections: cfg.rope_sections,
                freq_base: cfg.rope_freq_base,
            },
        };
        attn.validate()?;
        Ok(attn)
    }

    pub fn validate(&self) -> Result<()> {
        if self.n_embd == 0 || self.n_head == 0 || self.n_head_kv == 0 || self.head_dim == 0 {
            return Err(FerrisResError::Shape(
                "full-attention widths and head counts must be greater than zero".into(),
            ));
        }
        if self.n_head % self.n_head_kv != 0 {
            return Err(FerrisResError::Shape(format!(
                "query heads {} is not a multiple of KV heads {}",
                self.n_head, self.n_head_kv
            )));
        }
        if self.n_embd_head_v() != self.head_dim {
            return Err(FerrisResError::Shape(
                "this layer assumes key and value head widths are equal".into(),
            ));
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            return Err(FerrisResError::Shape(format!(
                "attention norm epsilon must be positive and finite, got {}",
                self.eps
            )));
        }
        if !(self.scale.is_finite() && self.scale > 0.0) {
            return Err(FerrisResError::Shape(format!(
                "attention scale must be positive and finite, got {}",
                self.scale
            )));
        }
        self.rope.validate(self.head_dim)?;
        Ok(())
    }

    pub fn n_embd_head_v(&self) -> usize {
        // qwen4exp enforces n_embd_head_v == n_embd_head_k.
        self.head_dim
    }

    pub fn q_width(&self) -> usize {
        self.n_head * self.head_dim
    }

    pub fn q_gate_width(&self) -> usize {
        2 * self.q_width()
    }

    pub fn kv_width(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    pub fn kv_group(&self) -> usize {
        self.n_head / self.n_head_kv
    }
}

/// Borrowed GGUF-layout weights for one full-attention layer.
#[derive(Debug, Clone, Copy)]
pub struct FullAttentionWeights<'a> {
    /// `attn_q.weight`, `[2 * n_head * head_dim, n_embd]`, interleaved per head.
    pub wq: Qwen4Matrix<'a>,
    /// `attn_k.weight`, `[n_head_kv * head_dim, n_embd]`.
    pub wk: Qwen4Matrix<'a>,
    /// `attn_v.weight`, `[n_head_kv * head_dim, n_embd]`.
    pub wv: Qwen4Matrix<'a>,
    /// `attn_output.weight`, `[n_embd, n_head * head_dim]`.
    pub wo: Qwen4Matrix<'a>,
    /// `attn_q_norm.weight`, `[head_dim]`.
    pub q_norm: &'a [f32],
    /// `attn_k_norm.weight`, `[head_dim]`.
    pub k_norm: &'a [f32],
}

impl<'a> FullAttentionWeights<'a> {
    pub fn validate(&self, cfg: &FullAttentionConfig) -> Result<()> {
        let mats = [
            ("attn_q", &self.wq, cfg.q_gate_width(), cfg.n_embd),
            ("attn_k", &self.wk, cfg.kv_width(), cfg.n_embd),
            ("attn_v", &self.wv, cfg.kv_width(), cfg.n_embd),
            ("attn_output", &self.wo, cfg.n_embd, cfg.q_width()),
        ];
        for (name, m, rows, cols) in mats {
            if !m.validate(rows, cols) {
                return Err(FerrisResError::Shape(format!(
                    "{} has shape {}x{}, expected {}x{}",
                    name,
                    m.rows(),
                    m.cols(),
                    rows,
                    cols
                )));
            }
        }
        if self.q_norm.len() != cfg.head_dim {
            return Err(FerrisResError::Shape(format!(
                "attn_q_norm has {} values, expected {}",
                self.q_norm.len(),
                cfg.head_dim
            )));
        }
        if self.k_norm.len() != cfg.head_dim {
            return Err(FerrisResError::Shape(format!(
                "attn_k_norm has {} values, expected {}",
                self.k_norm.len(),
                cfg.head_dim
            )));
        }
        Ok(())
    }
}

/// Append-only KV cache for one full-attention layer/sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionKvCache {
    n_head_kv: usize,
    head_dim: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl AttentionKvCache {
    pub fn new(cfg: &FullAttentionConfig) -> Self {
        Self {
            n_head_kv: cfg.n_head_kv,
            head_dim: cfg.head_dim,
            keys: Vec::new(),
            values: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        if self.head_dim == 0 {
            0
        } else {
            self.keys.len() / (self.n_head_kv * self.head_dim)
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn append(&mut self, key: &[f32], value: &[f32]) -> Result<usize> {
        let want = self.n_head_kv * self.head_dim;
        if key.len() != want || value.len() != want {
            return Err(FerrisResError::Shape(format!(
                "KV row has {}/{} values, expected {}",
                key.len(),
                value.len(),
                want
            )));
        }
        let cell = self.len();
        self.keys.extend_from_slice(key);
        self.values.extend_from_slice(value);
        Ok(cell)
    }

    pub fn key(&self, cell: usize, kv_head: usize) -> Option<&[f32]> {
        if kv_head >= self.n_head_kv {
            return None;
        }
        let base = (cell * self.n_head_kv + kv_head) * self.head_dim;
        self.keys.get(base..base + self.head_dim)
    }

    pub fn value(&self, cell: usize, kv_head: usize) -> Option<&[f32]> {
        if kv_head >= self.n_head_kv {
            return None;
        }
        let base = (cell * self.n_head_kv + kv_head) * self.head_dim;
        self.values.get(base..base + self.head_dim)
    }
}

/// Run full attention over `x` (`[n_tokens, n_embd]`, token-major).
///
/// `masks[t]` is the dense QSA mask for token `t` over all cells in `cache`
/// **after** this call's KV rows are appended (`0.0` keep, `-inf` drop), as
/// produced by [`crate::model::qwen4_qsa::QsaSelection::mask`]. `positions`
/// supplies each token's M-RoPE axes.
pub fn forward(
    cfg: &FullAttentionConfig,
    w: &FullAttentionWeights<'_>,
    x: &[f32],
    cache: &mut AttentionKvCache,
    masks: &[Vec<f32>],
    positions: &[MRopePosition],
) -> Result<Vec<f32>> {
    cfg.validate()?;
    w.validate(cfg)?;
    if x.len() % cfg.n_embd != 0 {
        return Err(FerrisResError::Shape(format!(
            "attention input has {} values, not a multiple of n_embd {}",
            x.len(),
            cfg.n_embd
        )));
    }
    let n_tokens = x.len() / cfg.n_embd;
    if positions.len() != n_tokens {
        return Err(FerrisResError::Shape(format!(
            "attention needs {} positions, got {}",
            n_tokens,
            positions.len()
        )));
    }
    if masks.len() != n_tokens {
        return Err(FerrisResError::Shape(format!(
            "attention needs {} masks, got {}",
            n_tokens,
            masks.len()
        )));
    }

    let start_cell = cache.len();
    let total_cells = start_cell + n_tokens;

    let mut qg = vec![0.0f32; cfg.q_gate_width()];
    let mut k = vec![0.0f32; cfg.kv_width()];
    let mut v = vec![0.0f32; cfg.kv_width()];

    // Project Q+gate, K, V; normalise heads and append K/V.
    let mut q = vec![0.0f32; n_tokens * cfg.q_width()];
    let mut gate = vec![0.0f32; n_tokens * cfg.q_width()];
    let mut k_all = vec![0.0f32; n_tokens * cfg.kv_width()];
    let mut v_all = vec![0.0f32; n_tokens * cfg.kv_width()];

    for t in 0..n_tokens {
        let xt = &x[t * cfg.n_embd..(t + 1) * cfg.n_embd];
        w.wq.gemv_into(xt, &mut qg);
        w.wk.gemv_into(xt, &mut k);
        w.wv.gemv_into(xt, &mut v);

        for h in 0..cfg.n_head {
            let q_dst = t * cfg.q_width() + h * cfg.head_dim;
            let g_dst = t * cfg.q_width() + h * cfg.head_dim;
            let src = h * 2 * cfg.head_dim;
            q[q_dst..q_dst + cfg.head_dim].copy_from_slice(&qg[src..src + cfg.head_dim]);
            gate[g_dst..g_dst + cfg.head_dim]
                .copy_from_slice(&qg[src + cfg.head_dim..src + 2 * cfg.head_dim]);
        }
        k_all[t * cfg.kv_width()..(t + 1) * cfg.kv_width()].copy_from_slice(&k);
        v_all[t * cfg.kv_width()..(t + 1) * cfg.kv_width()].copy_from_slice(&v);
    }

    for t in 0..n_tokens {
        for h in 0..cfg.n_head {
            let base = t * cfg.q_width() + h * cfg.head_dim;
            rms_norm_in_place(&mut q[base..base + cfg.head_dim], w.q_norm, cfg.eps);
        }
        for h in 0..cfg.n_head_kv {
            let base = t * cfg.kv_width() + h * cfg.head_dim;
            rms_norm_in_place(&mut k_all[base..base + cfg.head_dim], w.k_norm, cfg.eps);
        }
    }
    apply_rope(
        &mut q,
        n_tokens,
        cfg.n_head,
        cfg.head_dim,
        positions,
        &cfg.rope,
    )?;
    apply_rope(
        &mut k_all,
        n_tokens,
        cfg.n_head_kv,
        cfg.head_dim,
        positions,
        &cfg.rope,
    )?;

    for t in 0..n_tokens {
        cache.append(
            &k_all[t * cfg.kv_width()..(t + 1) * cfg.kv_width()],
            &v_all[t * cfg.kv_width()..(t + 1) * cfg.kv_width()],
        )?;
    }

    let group = cfg.kv_group();
    let mut ctx = vec![0.0f32; n_tokens * cfg.q_width()];
    let mut scores = vec![0.0f32; total_cells];

    for t in 0..n_tokens {
        let mask = &masks[t];
        if mask.len() != total_cells {
            return Err(FerrisResError::Shape(format!(
                "attention mask for token {} has {} entries, expected {}",
                t,
                mask.len(),
                total_cells
            )));
        }
        let current_cell = start_cell + t;

        for h in 0..cfg.n_head {
            let kvh = h / group;
            let qh = &q
                [t * cfg.q_width() + h * cfg.head_dim..t * cfg.q_width() + (h + 1) * cfg.head_dim];

            let mut max_score = f32::NEG_INFINITY;
            for cell in 0..=current_cell {
                let m = mask[cell];
                if !m.is_finite() {
                    continue;
                }
                let kh = cache.key(cell, kvh).expect("cell in cache");
                let mut dot = 0.0f32;
                for d in 0..cfg.head_dim {
                    dot += qh[d] * kh[d];
                }
                let s = dot * cfg.scale + m;
                scores[cell] = s;
                if s > max_score {
                    max_score = s;
                }
            }

            if !max_score.is_finite() {
                continue;
            }

            let mut denom = 0.0f32;
            for cell in 0..=current_cell {
                let m = mask[cell];
                if !m.is_finite() {
                    continue;
                }
                let e = (scores[cell] - max_score).exp();
                scores[cell] = e;
                denom += e;
            }
            if denom == 0.0 {
                continue;
            }
            let inv = 1.0 / denom;

            let dst = t * cfg.q_width() + h * cfg.head_dim;
            for cell in 0..=current_cell {
                let m = mask[cell];
                if !m.is_finite() {
                    continue;
                }
                let wt = scores[cell] * inv;
                let vh = cache.value(cell, kvh).expect("cell in cache");
                for d in 0..cfg.head_dim {
                    ctx[dst + d] += wt * vh[d];
                }
            }
        }

        // Sigmoid output gate from the interleaved Q projection.
        for i in 0..cfg.q_width() {
            let g = gate[t * cfg.q_width() + i];
            ctx[t * cfg.q_width() + i] *= 1.0 / (1.0 + (-g).exp());
        }
    }

    let mut out = vec![0.0f32; n_tokens * cfg.n_embd];
    for t in 0..n_tokens {
        w.wo.gemv_into(
            &ctx[t * cfg.q_width()..(t + 1) * cfg.q_width()],
            &mut out[t * cfg.n_embd..(t + 1) * cfg.n_embd],
        );
    }

    if cache.len() != total_cells {
        return Err(FerrisResError::Shape(
            "attention KV cache length changed unexpectedly".into(),
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::qwen4_qsa::{prepare_query, QsaCache, QsaConfig};

    fn cfg() -> FullAttentionConfig {
        FullAttentionConfig {
            n_embd: 3,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 4,
            eps: 1e-6,
            scale: 0.5,
            rope: MRopeConfig {
                n_dims: 4,
                sections: [1, 1, 0, 0],
                freq_base: 10_000.0,
            },
        }
    }

    fn qsa_cfg() -> QsaConfig {
        QsaConfig {
            n_heads: 2,
            head_dim: 4,
            kpool: 2,
            top_k: 2,
            eps: 1e-6,
            rope: MRopeConfig {
                n_dims: 4,
                sections: [1, 1, 0, 0],
                freq_base: 10_000.0,
            },
        }
    }

    fn qsa_raw_key(t: usize) -> [f32; 4] {
        let mut k = [0.0f32; 4];
        for (d, v) in k.iter_mut().enumerate() {
            *v = (((t * 7 + d * 3) % 9) as i32 - 4) as f32 * 0.15;
        }
        k
    }

    fn qsa_raw_query(t: usize) -> Vec<f32> {
        let mut q = vec![0.0f32; 8];
        for h in 0..2 {
            for d in 0..4 {
                q[h * 4 + d] = (((t * 5 + h * 8 + d * 2) % 11) as i32 - 5) as f32 * 0.11;
            }
        }
        q
    }

    const QSA_K_NORM: [f32; 4] = [1.05, 0.95, 1.15, 0.85];
    const QSA_Q_NORM: [f32; 4] = [0.8, 1.1, 0.9, 1.2];

    struct W {
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    }

    fn weights() -> W {
        let (n_embd, nh, nkv, hd) = (3usize, 4usize, 2usize, 4usize);
        let mut wq = Vec::new();
        for h in 0..nh {
            for d in 0..hd {
                wq.push((((h * 7 + d * 3) % 9) as i32 - 4) as f32 * 0.07);
                wq.push((((h * 5 + d * 2) % 7) as i32 - 3) as f32 * 0.09);
                wq.push((((h * 3 + d * 5) % 8) as i32 - 4) as f32 * 0.06);
            }
            for d in 0..hd {
                wq.push((((h * 2 + d * 7) % 8) as i32 - 4) as f32 * 0.05);
                wq.push((((h * 9 + d * 3) % 7) as i32 - 3) as f32 * 0.08);
                wq.push((((h * 4 + d * 2) % 9) as i32 - 4) as f32 * 0.07);
            }
        }
        let mut wk = Vec::new();
        let mut wv = Vec::new();
        for h in 0..nkv {
            for d in 0..hd {
                wk.push((((h * 5 + d * 3) % 8) as i32 - 4) as f32 * 0.08);
                wk.push((((h * 3 + d * 7) % 7) as i32 - 3) as f32 * 0.07);
                wk.push((((h * 7 + d * 2) % 9) as i32 - 4) as f32 * 0.06);
                wv.push((((h * 3 + d * 5) % 7) as i32 - 3) as f32 * 0.09);
                wv.push((((h * 9 + d * 2) % 8) as i32 - 4) as f32 * 0.07);
                wv.push((((h * 2 + d * 6) % 7) as i32 - 3) as f32 * 0.05);
            }
        }
        let mut wo = Vec::new();
        for o in 0..n_embd {
            for i in 0..nh * hd {
                wo.push((((o * 3 + i * 5) % 8) as i32 - 4) as f32 * 0.06);
            }
        }
        W {
            wq,
            wk,
            wv,
            wo,
            q_norm: vec![0.9, 1.1, 0.8, 1.2],
            k_norm: vec![1.0, 0.85, 1.15, 0.95],
        }
    }

    fn weights_struct(w: &W) -> FullAttentionWeights<'_> {
        FullAttentionWeights {
            wq: Qwen4Matrix::f32(&w.wq, 32, 3),
            wk: Qwen4Matrix::f32(&w.wk, 8, 3),
            wv: Qwen4Matrix::f32(&w.wv, 8, 3),
            wo: Qwen4Matrix::f32(&w.wo, 3, 16),
            q_norm: &w.q_norm,
            k_norm: &w.k_norm,
        }
    }

    const X: [[f32; 3]; 4] = [
        [0.5, -0.25, 0.75],
        [-0.3, 0.6, 0.1],
        [0.2, 0.15, -0.4],
        [-0.1, -0.5, 0.35],
    ];

    // Python mirror of the reference path, f32 at every operation.
    const Y: [[f32; 3]; 4] = [
        [0.01283310, -0.02675406, -0.00462479],
        [0.03491563, -0.00920976, -0.02538026],
        [0.02215378, -0.02064221, 0.00631336],
        [-0.01085351, 0.00628771, 0.00994869],
    ];
    const MASKS: [&[f32]; 4] = [
        &[0.0, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY],
        &[0.0, 0.0, f32::NEG_INFINITY, f32::NEG_INFINITY],
        &[0.0, 0.0, 0.0, f32::NEG_INFINITY],
        &[f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0, 0.0],
    ];

    fn assert_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 3e-6,
                "index {}: got {:.8}, want {:.8}",
                i,
                g,
                w
            );
        }
    }

    fn qsa_masks(cache: &mut QsaCache) -> (Vec<Vec<f32>>, Vec<crate::model::qwen4_qsa::QsaToken>) {
        let mut tokens = Vec::new();
        for t in 0..4 {
            tokens.push(
                cache
                    .append(
                        0,
                        MRopePosition::text(t as i64),
                        &qsa_raw_key(t),
                        &QSA_K_NORM,
                    )
                    .unwrap(),
            );
        }
        let mut masks = Vec::new();
        for (t, token) in tokens.iter().enumerate() {
            let mut q = qsa_raw_query(t);
            prepare_query(
                &mut q,
                2,
                4,
                &QSA_Q_NORM,
                1e-6,
                MRopePosition::text(t as i64),
                &qsa_cfg().rope,
            )
            .unwrap();
            masks.push(cache.select(*token, &q).unwrap().mask(cache.n_cells()));
        }
        (masks, tokens)
    }

    #[test]
    fn prefill_matches_reference_with_qsa_mask_and_gate() {
        let c = cfg();
        let w = weights();
        let ws = weights_struct(&w);
        let mut qsa = QsaCache::new(qsa_cfg()).unwrap();
        let (masks, _) = qsa_masks(&mut qsa);
        for (t, mask) in masks.iter().enumerate() {
            assert_eq!(&mask[..], MASKS[t], "mask token {}", t);
        }

        let mut cache = AttentionKvCache::new(&c);
        let x: Vec<f32> = X.iter().flatten().copied().collect();
        let positions: Vec<MRopePosition> = (0..4).map(|t| MRopePosition::text(t as i64)).collect();
        let out = forward(&c, &ws, &x, &mut cache, &masks, &positions).unwrap();
        assert_eq!(cache.len(), 4);
        for t in 0..4 {
            assert_close(&out[t * 3..(t + 1) * 3], &Y[t]);
        }
    }

    #[test]
    fn one_step_decode_matches_prefill() {
        let c = cfg();
        let w = weights();
        let ws = weights_struct(&w);
        let mut qsa = QsaCache::new(qsa_cfg()).unwrap();
        let (masks, _) = qsa_masks(&mut qsa);

        // Prefill.
        let mut prefill_cache = AttentionKvCache::new(&c);
        let x: Vec<f32> = X.iter().flatten().copied().collect();
        let positions: Vec<MRopePosition> = (0..4).map(|t| MRopePosition::text(t as i64)).collect();
        let prefill = forward(&c, &ws, &x, &mut prefill_cache, &masks, &positions).unwrap();

        // One token at a time.
        let mut step_cache = AttentionKvCache::new(&c);
        let mut stepped = Vec::new();
        for t in 0..4 {
            let out = forward(
                &c,
                &ws,
                &X[t],
                &mut step_cache,
                &[masks[t][..=t].to_vec()],
                &[MRopePosition::text(t as i64)],
            )
            .unwrap();
            stepped.extend_from_slice(&out);
        }
        assert_eq!(prefill_cache, step_cache);
        assert_close(&stepped, &prefill);
    }

    #[test]
    fn gqa_head_mapping_and_cache_rows_are_stable() {
        let c = cfg();
        let w = weights();
        let ws = weights_struct(&w);
        let mut cache = AttentionKvCache::new(&c);
        let mut qsa = QsaCache::new(qsa_cfg()).unwrap();
        let (masks, _) = qsa_masks(&mut qsa);
        let x: Vec<f32> = X.iter().flatten().copied().collect();
        let positions: Vec<MRopePosition> = (0..4).map(|t| MRopePosition::text(t as i64)).collect();
        forward(&c, &ws, &x, &mut cache, &masks, &positions).unwrap();
        assert_eq!(cache.key(0, 0).unwrap().len(), 4);
        assert_eq!(cache.key(0, 1).unwrap().len(), 4);
        assert!(cache.key(0, 2).is_none());
        assert_eq!(c.kv_group(), 2);
        assert_eq!(c.q_width(), 16);
    }

    #[test]
    fn rejects_bad_shapes() {
        let c = cfg();
        let w = weights();
        let ws = weights_struct(&w);
        let mut cache = AttentionKvCache::new(&c);
        let pos = [MRopePosition::text(0)];
        assert!(forward(&c, &ws, &[1.0, 2.0], &mut cache, &[vec![0.0]], &pos).is_err());
        let mut bad = c.clone();
        bad.n_head = 3;
        assert!(bad.validate().is_err());
        let mut bad_w = ws;
        bad_w.q_norm = &w.q_norm[..2];
        assert!(bad_w.validate(&c).is_err());
    }

    #[test]
    fn qwen4exp_shape_is_consistent() {
        let c = FullAttentionConfig::qwen4exp();
        c.validate().unwrap();
        assert_eq!(c.n_head, 16);
        assert_eq!(c.n_head_kv, 2);
        assert_eq!(c.head_dim, 256);
        assert_eq!(c.q_width(), 4096);
        assert_eq!(c.q_gate_width(), 8192);
        assert_eq!(c.kv_width(), 512);
        assert_eq!(c.kv_group(), 8);
        assert_eq!(c.rope.n_dims, 64);
    }
}
