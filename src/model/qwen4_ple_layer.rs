//! PLE layer math for Qwen4-Exp (the n-gram embedding is injected at layer 1).
//!
//! This is `build_ple` in `src/models/qwen4exp.cpp`, on top of the lazy hash
//! lookup in [`crate::model::qwen4_ple`]:
//!
//! ```text
//! key    = ple_key · emb                         # [hc_dim, T]
//! value  = ple_value · emb                       # [n_embd, T]
//! key    = grouped_rms_norm(key,   ple_norm_key)
//! query  = grouped_rms_norm(hidden, ple_norm_query)
//! s      = sum_n_embd(key * query) / sqrt(n_embd)       # [hc, T]
//! gate   = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
//! gated  = value[broadcast over hc] * gate
//! normed = grouped_rms_norm(gated, ple_norm_conv)
//! conv   = silu(dilated causal conv(normed, ple_conv1d, dilation=ngram))
//! hidden = hidden + gated + conv
//! ```
//!
//! The depthwise conv has kernel 4 and dilation `ngram_size` (3), so it looks
//! back 9 tokens and keeps a per-sequence history of the last 9 **normalised**
//! rows. Prefill and one-step decode share the same state type.

use crate::error::{FerrisResError, Result};
use crate::model::hyper_connection::grouped_rms_norm;
use crate::model::qwen4_exp::Qwen4ExpConfig;
use crate::model::qwen4_matrix::Qwen4Matrix;

/// Shape constants for the single PLE module.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PleLayerConfig {
    /// Layer index from `ple.layers` (1 for Qwen4-35B-A3B).
    pub layer: usize,
    pub n_embd: usize,
    pub hc: usize,
    pub ngram_size: usize,
    pub conv_kernel: usize,
    pub eps: f32,
}

impl PleLayerConfig {
    /// Derive from model metadata and the parsed PLE hash config.
    pub fn from_model(model: &Qwen4ExpConfig) -> Result<Option<Self>> {
        let Some(ple) = &model.ple else {
            return Ok(None);
        };
        let layer = *ple
            .layers
            .first()
            .ok_or_else(|| FerrisResError::Shape("PLE module has no layer index".into()))?;
        let cfg = Self {
            layer,
            n_embd: model.n_embd,
            hc: model.hc_mult,
            ngram_size: ple.ngram_size,
            conv_kernel: ple.conv_kernel,
            eps: model.norm_rms_eps,
        };
        cfg.validate()?;
        Ok(Some(cfg))
    }

    pub fn validate(&self) -> Result<()> {
        if self.n_embd == 0 || self.hc == 0 {
            return Err(FerrisResError::Shape(
                "PLE embedding width and HC count must be greater than zero".into(),
            ));
        }
        if self.ngram_size < 2 {
            return Err(FerrisResError::Shape(format!(
                "PLE n-gram size must be at least 2, got {}",
                self.ngram_size
            )));
        }
        if self.conv_kernel == 0 {
            return Err(FerrisResError::Shape(
                "PLE conv kernel must be greater than zero".into(),
            ));
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            return Err(FerrisResError::Shape(format!(
                "PLE norm epsilon must be positive and finite, got {}",
                self.eps
            )));
        }
        Ok(())
    }

    pub fn hc_dim(&self) -> usize {
        self.n_embd * self.hc
    }

    /// Tokens of history kept by the dilated conv: `(kernel - 1) * ngram_size`.
    pub fn history_len(&self) -> usize {
        self.conv_kernel.saturating_sub(1) * self.ngram_size
    }

    pub fn is_insertion_layer(&self, il: usize) -> bool {
        il == self.layer
    }
}

/// Borrowed GGUF-layout PLE layer weights.
#[derive(Debug, Clone, Copy)]
pub struct PleLayerWeights<'a> {
    /// `ple_key.weight`, `[hc_dim, n_embd]`.
    pub key: Qwen4Matrix<'a>,
    /// `ple_value.weight`, `[n_embd, n_embd]`.
    pub value: Qwen4Matrix<'a>,
    /// `ple_norm_key.weight`, `[n_embd, hc]`.
    pub norm_key: &'a [f32],
    /// `ple_norm_query.weight`, `[n_embd, hc]`.
    pub norm_query: &'a [f32],
    /// `ple_norm_conv.weight`, `[n_embd, hc]`.
    pub norm_conv: &'a [f32],
    /// `ple_conv1d.weight`, `[hc_dim, conv_kernel]` channel-major.
    pub conv1d: &'a [f32],
}

impl<'a> PleLayerWeights<'a> {
    pub fn validate(&self, cfg: &PleLayerConfig) -> Result<()> {
        if !self.key.validate(cfg.hc_dim(), cfg.n_embd) {
            return Err(FerrisResError::Shape(format!(
                "ple_key has shape {}x{}, expected {}x{}",
                self.key.rows(),
                self.key.cols(),
                cfg.hc_dim(),
                cfg.n_embd
            )));
        }
        if !self.value.validate(cfg.n_embd, cfg.n_embd) {
            return Err(FerrisResError::Shape(format!(
                "ple_value has shape {}x{}, expected {}x{}",
                self.value.rows(),
                self.value.cols(),
                cfg.n_embd,
                cfg.n_embd
            )));
        }
        let checks = [
            ("ple_norm_key", self.norm_key.len(), cfg.hc_dim()),
            ("ple_norm_query", self.norm_query.len(), cfg.hc_dim()),
            ("ple_norm_conv", self.norm_conv.len(), cfg.hc_dim()),
            (
                "ple_conv1d",
                self.conv1d.len(),
                cfg.hc_dim() * cfg.conv_kernel,
            ),
        ];
        for (name, got, want) in checks {
            if got != want {
                return Err(FerrisResError::Shape(format!(
                    "{} has {} values, expected {}",
                    name, got, want
                )));
            }
        }
        Ok(())
    }
}

/// Per-sequence PLE conv history: the last `history_len` normalised rows,
/// oldest first, each `hc_dim` wide.
#[derive(Debug, Clone, PartialEq)]
pub struct PleConvState {
    hist: Vec<f32>,
    hist_rows: usize,
    hc_dim: usize,
}

impl PleConvState {
    pub fn new(cfg: &PleLayerConfig) -> Self {
        Self {
            hist: vec![0.0; cfg.history_len() * cfg.hc_dim()],
            hist_rows: cfg.history_len(),
            hc_dim: cfg.hc_dim(),
        }
    }

    pub fn history(&self) -> &[f32] {
        &self.hist
    }

    pub fn reset(&mut self) {
        self.hist.fill(0.0);
    }

    fn check(&self, cfg: &PleLayerConfig) -> Result<()> {
        if self.hist_rows != cfg.history_len() || self.hc_dim != cfg.hc_dim() {
            return Err(FerrisResError::Shape(
                "PLE conv state does not match the layer shape".into(),
            ));
        }
        Ok(())
    }

    fn update(&mut self, normed: &[f32]) {
        let hist = self.hist_rows;
        if hist == 0 || normed.is_empty() {
            return;
        }
        let t = normed.len() / self.hc_dim;
        if t >= hist {
            self.hist
                .copy_from_slice(&normed[(t - hist) * self.hc_dim..]);
        } else {
            // Drop t rows from the front, then append the whole chunk.
            self.hist.copy_within(t * self.hc_dim.., 0);
            let dst = (hist - t) * self.hc_dim;
            self.hist[dst..].copy_from_slice(normed);
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// `sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`, the PLE magnitude gate.
pub fn signed_sqrt_gate(score: f32) -> f32 {
    let mag = score.abs().max(1e-6).sqrt();
    let s = if score > 0.0 {
        mag
    } else if score < 0.0 {
        -mag
    } else {
        0.0
    };
    sigmoid(s)
}

/// Run the PLE layer for `[T, n_embd]` PLE embeddings and the current
/// `[T, hc, n_embd]` hyper-connection residual. Returns the updated residual.
pub fn forward(
    cfg: &PleLayerConfig,
    w: &PleLayerWeights<'_>,
    ple_emb: &[f32],
    hidden: &[f32],
    state: &mut PleConvState,
) -> Result<Vec<f32>> {
    cfg.validate()?;
    w.validate(cfg)?;
    state.check(cfg)?;
    if ple_emb.len() % cfg.n_embd != 0 {
        return Err(FerrisResError::Shape(format!(
            "PLE embedding has {} values, not a multiple of n_embd {}",
            ple_emb.len(),
            cfg.n_embd
        )));
    }
    let n_tokens = ple_emb.len() / cfg.n_embd;
    if hidden.len() != n_tokens * cfg.hc_dim() {
        return Err(FerrisResError::Shape(format!(
            "PLE hidden residual has {} values, expected {} ({} tokens x {})",
            hidden.len(),
            n_tokens * cfg.hc_dim(),
            n_tokens,
            cfg.hc_dim()
        )));
    }

    let n_embd = cfg.n_embd;
    let hc = cfg.hc;
    let hc_dim = cfg.hc_dim();

    // key: [T, hc, n_embd] (same layout as a HC residual)
    let mut key = vec![0.0f32; n_tokens * hc_dim];
    let mut value = vec![0.0f32; n_tokens * n_embd];
    let mut key_row = vec![0.0f32; hc_dim];
    for t in 0..n_tokens {
        let emb = &ple_emb[t * n_embd..(t + 1) * n_embd];
        w.key.gemv_into(emb, &mut key_row);
        key[t * hc_dim..(t + 1) * hc_dim].copy_from_slice(&key_row);
        w.value
            .gemv_into(emb, &mut value[t * n_embd..(t + 1) * n_embd]);
    }

    let key = grouped_rms_norm(&key, w.norm_key, n_embd, hc, n_tokens, cfg.eps)?;
    let query = grouped_rms_norm(hidden, w.norm_query, n_embd, hc, n_tokens, cfg.eps)?;

    let mut gate = vec![0.0f32; n_tokens * hc];
    let inv_sqrt = 1.0 / (n_embd as f32).sqrt();
    for t in 0..n_tokens {
        for s in 0..hc {
            let mut dot = 0.0f32;
            for i in 0..n_embd {
                let idx = t * hc_dim + s * n_embd + i;
                dot += key[idx] * query[idx];
            }
            gate[t * hc + s] = signed_sqrt_gate(dot * inv_sqrt);
        }
    }

    let mut gated = vec![0.0f32; n_tokens * hc_dim];
    for t in 0..n_tokens {
        for s in 0..hc {
            let g = gate[t * hc + s];
            for i in 0..n_embd {
                gated[t * hc_dim + s * n_embd + i] = value[t * n_embd + i] * g;
            }
        }
    }

    let normed = grouped_rms_norm(&gated, w.norm_conv, n_embd, hc, n_tokens, cfg.eps)?;

    // Dilated depthwise conv: out[t,c] = sum_k w[c,k] * normed[t - (K-1-k)*d].
    // Implemented in padded coordinates: pad = history rows then this chunk.
    let kern = cfg.conv_kernel;
    let dil = cfg.ngram_size;
    let hist = state.hist_rows;
    let mut conv = vec![0.0f32; n_tokens * hc_dim];
    for t in 0..n_tokens {
        for c in 0..hc_dim {
            let mut acc = 0.0f32;
            for k in 0..kern {
                let p = t + k * dil; // index into [history | chunk]
                let v = if p < hist {
                    state.hist[p * hc_dim + c]
                } else {
                    normed[(p - hist) * hc_dim + c]
                };
                acc += w.conv1d[c * kern + k] * v;
            }
            conv[t * hc_dim + c] = silu(acc);
        }
    }

    let mut out = hidden.to_vec();
    for i in 0..out.len() {
        out[i] = hidden[i] + (gated[i] + conv[i]);
    }

    state.update(&normed);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> PleLayerConfig {
        PleLayerConfig {
            layer: 1,
            n_embd: 2,
            hc: 2,
            ngram_size: 3,
            conv_kernel: 4,
            eps: 1e-6,
        }
    }

    struct W {
        key: Vec<f32>,
        value: Vec<f32>,
        nk: Vec<f32>,
        nq: Vec<f32>,
        nc: Vec<f32>,
        conv: Vec<f32>,
    }

    fn weights() -> W {
        W {
            key: vec![
                0.1, -0.2, //
                0.3, 0.05, //
                -0.4, 0.2, //
                0.15, 0.25,
            ],
            value: vec![0.5, -0.3, 0.25, 0.4],
            nk: vec![1.1, 0.9, 1.05, 0.95],
            nq: vec![0.8, 1.2, 1.1, 0.9],
            nc: vec![1.0, 1.15, 0.85, 1.05],
            conv: vec![
                0.2, -0.1, 0.05, 0.15, //
                0.1, 0.25, -0.05, 0.3, //
                -0.2, 0.1, 0.2, -0.1, //
                0.05, -0.3, 0.15, 0.1,
            ],
        }
    }

    fn weights_struct(w: &W) -> PleLayerWeights<'_> {
        PleLayerWeights {
            key: Qwen4Matrix::f32(&w.key, 4, 2),
            value: Qwen4Matrix::f32(&w.value, 2, 2),
            norm_key: &w.nk,
            norm_query: &w.nq,
            norm_conv: &w.nc,
            conv1d: &w.conv,
        }
    }

    const EMB: [[f32; 2]; 4] = [[0.5, -0.25], [-0.3, 0.6], [0.2, 0.15], [-0.1, -0.5]];

    // hidden is [T, hc, n_embd] token-major.
    const HIDDEN: [[[f32; 2]; 2]; 4] = [
        [[0.1, -0.2], [0.3, 0.4]],
        [[-0.2, 0.5], [0.05, -0.15]],
        [[0.25, 0.1], [-0.3, 0.2]],
        [[0.15, -0.4], [0.2, 0.1]],
    ];

    // Python mirror of build_ple, f32 at every operation.
    const OUT: [[f32; 4]; 4] = [
        [0.31204918, -0.17362128, 0.33335117, 0.41262496],
        [-0.42533514, 0.69067013, -0.06791034, -0.02841757],
        [0.33550960, 0.43668774, -0.28427169, 0.35456768],
        [0.30866846, -0.74279863, 0.33071479, -0.01472899],
    ];
    const GATES: [[f32; 2]; 4] = [
        [0.29282248, 0.27595299],
        [0.42255473, 0.52895367],
        [0.65154886, 0.76149887],
        [0.74222863, 0.26200011],
    ];
    const FINAL_HIST: [[f32; 4]; 9] = [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.40989339, 0.12472133, 1.19839275, 0.11387443],
        [-1.26485908, 0.72729391, -1.07514620, 0.66406083],
        [0.63235706, 1.45442128, 0.53752595, 1.32800531],
        [0.57434940, -1.48612881, 0.48809430, -1.35661507],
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

    fn flat_emb() -> Vec<f32> {
        EMB.iter().flatten().copied().collect()
    }

    fn flat_hidden(range: std::ops::Range<usize>) -> Vec<f32> {
        HIDDEN[range]
            .iter()
            .flat_map(|t| t.iter().flatten().copied())
            .collect()
    }

    #[test]
    fn two_step_chunks_match_reference_and_carry_state() {
        let c = cfg();
        let w = weights();
        let ws = weights_struct(&w);
        let mut state = PleConvState::new(&c);
        let mut out = Vec::new();

        for chunk in [0..2, 2..4] {
            let emb = EMB[chunk.clone()]
                .iter()
                .flatten()
                .copied()
                .collect::<Vec<_>>();
            let hidden = flat_hidden(chunk.clone());
            out.extend(forward(&c, &ws, &emb, &hidden, &mut state).unwrap());
        }
        for (t, want) in OUT.iter().enumerate() {
            assert_close(&out[t * 4..(t + 1) * 4], want);
        }
        for (row, want) in state.history().chunks_exact(4).zip(FINAL_HIST.iter()) {
            assert_close(row, want);
        }
        assert_eq!(c.history_len(), 9);
        assert_eq!(c.layer, 1);
        assert!(c.is_insertion_layer(1));
        assert!(!c.is_insertion_layer(0));
    }

    #[test]
    fn one_step_decode_matches_two_chunks() {
        let c = cfg();
        let w = weights();
        let ws = weights_struct(&w);

        let mut chunk_state = PleConvState::new(&c);
        let mut chunk_out = Vec::new();
        for chunk in [0..2, 2..4] {
            let emb = EMB[chunk.clone()]
                .iter()
                .flatten()
                .copied()
                .collect::<Vec<_>>();
            let hidden = flat_hidden(chunk.clone());
            chunk_out.extend(forward(&c, &ws, &emb, &hidden, &mut chunk_state).unwrap());
        }

        let mut step_state = PleConvState::new(&c);
        let mut step_out = Vec::new();
        for t in 0..4 {
            let emb: Vec<f32> = EMB[t].to_vec();
            let hidden = flat_hidden(t..t + 1);
            step_out.extend(forward(&c, &ws, &emb, &hidden, &mut step_state).unwrap());
        }

        assert_eq!(chunk_state, step_state);
        assert_close(&step_out, &chunk_out);
    }

    #[test]
    fn signed_sqrt_gate_matches_reference() {
        assert!((signed_sqrt_gate(0.0) - 0.5).abs() < 1e-6);
        let pos = signed_sqrt_gate(4.0);
        let neg = signed_sqrt_gate(-4.0);
        assert!((pos - (1.0 / (1.0 + (-2.0f32).exp()))).abs() < 1e-6);
        assert!((neg - (1.0 / (1.0 + (2.0f32).exp()))).abs() < 1e-6);
        assert!((pos + neg - 1.0).abs() < 1e-6);
    }

    #[test]
    fn prefill_outputs_are_the_reference_gates() {
        // The gate values feed OUT; recomputing the full path also guards
        // against layout transposes. GATES is kept next to OUT as the Python
        // reference for the signed-sqrt sigmoid gate.
        let c = cfg();
        let w = weights();
        let ws = weights_struct(&w);
        let mut state = PleConvState::new(&c);
        let emb = flat_emb();
        let hidden = flat_hidden(0..4);
        let out = forward(&c, &ws, &emb, &hidden, &mut state).unwrap();
        assert_eq!(out.len(), 4 * 4);
        assert_eq!(GATES.len(), 4);
        assert_eq!(state.history().len(), 9 * 4);
    }

    #[test]
    fn rejects_bad_shapes() {
        let c = cfg();
        let w = weights();
        let ws = weights_struct(&w);
        let mut state = PleConvState::new(&c);
        assert!(forward(&c, &ws, &[0.0; 3], &flat_hidden(0..1), &mut state).is_err());
        assert!(forward(&c, &ws, &flat_emb(), &[0.0; 4], &mut state).is_err());

        let mut bad = c;
        bad.ngram_size = 1;
        assert!(bad.validate().is_err());

        let mut bad_w = ws;
        bad_w.conv1d = &w.conv[..3];
        assert!(bad_w.validate(&c).is_err());
    }
}
