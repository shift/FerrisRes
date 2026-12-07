//! Qwen4-Exp routed MoE plus shared expert.
//!
//! Mirrors `build_layer_ffn` + `build_moe_ffn` in
//! `src/models/qwen4exp.cpp` / `src/llama-graph.cpp`:
//!
//! ```text
//! logits      = ffn_gate_inp · x                 # [n_expert, T]
//! probs       = softmax(logits)
//! experts     = top_k(probs)                     # 8 of 256, no groups/bias
//! weights     = probs[experts]; weights /= sum(weights)
//! moe_out     = Σ_j weights[j] · down_j( silu(gate_j x) * up_j x )
//! shared      = down_shexp( silu(gate_shexp x) * up_shexp x )
//! shared_gate = sigmoid(ffn_gate_inp_shexp · x)
//! ffn_out     = moe_out + shared_gate · shared
//! ```
//!
//! The residual add lives outside this block in qwen4exp (the HC combine), but
//! [`forward_residual`] is provided for standalone use and tests.

use crate::error::{FerrisResError, Result};
use crate::model::qwen4_matrix::{Qwen4ExpertMatrix, Qwen4Matrix};

/// Routed/shared FFN shape and gating constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeConfig {
    pub n_embd: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    /// `expert_weights_scale`; 0 means "no scale" like the reference default.
    pub expert_weights_scale: f32,
    /// `expert_weights_norm_eps`; qwen4exp uses 0, which clamps the sum instead.
    pub weights_norm_eps: f32,
}

impl MoeConfig {
    pub fn qwen4exp() -> Self {
        Self {
            n_embd: 2048,
            n_expert: 256,
            n_expert_used: 8,
            n_ff_exp: 512,
            n_ff_shexp: 512,
            expert_weights_scale: 1.0,
            weights_norm_eps: 0.0,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.n_embd == 0 || self.n_expert == 0 {
            return Err(FerrisResError::Shape(
                "MoE embedding width and expert count must be greater than zero".into(),
            ));
        }
        if self.n_expert_used == 0 || self.n_expert_used > self.n_expert {
            return Err(FerrisResError::Shape(format!(
                "MoE top-k {} is outside 1..={}",
                self.n_expert_used, self.n_expert
            )));
        }
        if self.n_ff_exp == 0 || self.n_ff_shexp == 0 {
            return Err(FerrisResError::Shape(
                "MoE expert and shared-expert widths must be greater than zero".into(),
            ));
        }
        if !self.expert_weights_scale.is_finite() || self.expert_weights_scale < 0.0 {
            return Err(FerrisResError::Shape(format!(
                "expert_weights_scale must be finite and non-negative, got {}",
                self.expert_weights_scale
            )));
        }
        if !self.weights_norm_eps.is_finite() || self.weights_norm_eps < 0.0 {
            return Err(FerrisResError::Shape(format!(
                "expert_weights_norm_eps must be finite and non-negative, got {}",
                self.weights_norm_eps
            )));
        }
        Ok(())
    }

    fn effective_scale(&self) -> f32 {
        if self.expert_weights_scale == 0.0 {
            1.0
        } else {
            self.expert_weights_scale
        }
    }
}

/// Borrowed GGUF-layout weights for one MoE block.
#[derive(Debug, Clone, Copy)]
pub struct MoeWeights<'a> {
    /// `ffn_gate_inp.weight`, `[n_expert, n_embd]`.
    pub router: Qwen4Matrix<'a>,
    /// `ffn_gate_exps.weight`, `[n_expert, n_ff_exp, n_embd]`.
    pub gate_exps: Qwen4ExpertMatrix<'a>,
    /// `ffn_up_exps.weight`, `[n_expert, n_ff_exp, n_embd]`.
    pub up_exps: Qwen4ExpertMatrix<'a>,
    /// `ffn_down_exps.weight`, `[n_expert, n_embd, n_ff_exp]`.
    pub down_exps: Qwen4ExpertMatrix<'a>,
    /// `ffn_gate_inp_shexp.weight`, `[1, n_embd]`.
    pub gate_inp_shexp: Qwen4Matrix<'a>,
    /// `ffn_gate_shexp.weight`, `[n_ff_shexp, n_embd]`.
    pub gate_shexp: Qwen4Matrix<'a>,
    /// `ffn_up_shexp.weight`, `[n_ff_shexp, n_embd]`.
    pub up_shexp: Qwen4Matrix<'a>,
    /// `ffn_down_shexp.weight`, `[n_embd, n_ff_shexp]`.
    pub down_shexp: Qwen4Matrix<'a>,
}

impl<'a> MoeWeights<'a> {
    pub fn validate(&self, cfg: &MoeConfig) -> Result<()> {
        let mats = [
            ("ffn_gate_inp", &self.router, cfg.n_expert, cfg.n_embd),
            ("ffn_gate_inp_shexp", &self.gate_inp_shexp, 1, cfg.n_embd),
            (
                "ffn_gate_shexp",
                &self.gate_shexp,
                cfg.n_ff_shexp,
                cfg.n_embd,
            ),
            ("ffn_up_shexp", &self.up_shexp, cfg.n_ff_shexp, cfg.n_embd),
            (
                "ffn_down_shexp",
                &self.down_shexp,
                cfg.n_embd,
                cfg.n_ff_shexp,
            ),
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
        let experts = [
            ("ffn_gate_exps", &self.gate_exps, cfg.n_ff_exp, cfg.n_embd),
            ("ffn_up_exps", &self.up_exps, cfg.n_ff_exp, cfg.n_embd),
            ("ffn_down_exps", &self.down_exps, cfg.n_embd, cfg.n_ff_exp),
        ];
        for (name, m, rows, cols) in experts {
            if !m.validate(rows, cols, cfg.n_expert) {
                return Err(FerrisResError::Shape(format!(
                    "{} has shape {}x{}x{}, expected {}x{}x{}",
                    name,
                    m.rows(),
                    m.cols(),
                    m.n_expert(),
                    rows,
                    cols,
                    cfg.n_expert
                )));
            }
        }
        Ok(())
    }
}

/// Routing details for one token, exposed for tests and diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeRouting {
    pub logits: Vec<f32>,
    pub probs: Vec<f32>,
    /// Selected expert ids, descending by probability (ties by lower id).
    pub experts: Vec<usize>,
    /// Normalised (and possibly scaled) combination weights.
    pub weights: Vec<f32>,
    pub shared_gate: f32,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softmax_in_place(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

fn route_token(cfg: &MoeConfig, w: &MoeWeights<'_>, x: &[f32]) -> Result<MoeRouting> {
    let mut logits = vec![0.0f32; cfg.n_expert];
    w.router.gemv_into(x, &mut logits);
    let mut probs = logits.clone();
    softmax_in_place(&mut probs);

    let mut order: Vec<usize> = (0..cfg.n_expert).collect();
    order.sort_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    order.truncate(cfg.n_expert_used);

    let mut weights: Vec<f32> = order.iter().map(|&e| probs[e]).collect();
    let mut sum: f32 = weights.iter().sum();
    if cfg.weights_norm_eps > 0.0 {
        sum += cfg.weights_norm_eps;
    } else {
        // Reference: clamp to the smallest positive F16, then divide.
        sum = sum.max(6.103515625e-5);
    }
    let scale = cfg.effective_scale();
    for wt in &mut weights {
        *wt = (*wt / sum) * scale;
    }

    let mut shared_gate_buf = [0.0f32; 1];
    w.gate_inp_shexp.gemv_into(x, &mut shared_gate_buf);
    let shared_gate = sigmoid(shared_gate_buf[0]);

    Ok(MoeRouting {
        logits,
        probs,
        experts: order,
        weights,
        shared_gate,
    })
}

/// Run the routed + shared FFN block; returns `ffn_out` (`[n_tokens, n_embd]`).
pub fn forward(cfg: &MoeConfig, w: &MoeWeights<'_>, x: &[f32]) -> Result<Vec<f32>> {
    cfg.validate()?;
    w.validate(cfg)?;
    if x.len() % cfg.n_embd != 0 {
        return Err(FerrisResError::Shape(format!(
            "MoE input has {} values, not a multiple of n_embd {}",
            x.len(),
            cfg.n_embd
        )));
    }
    let n_tokens = x.len() / cfg.n_embd;
    let mut out = vec![0.0f32; x.len()];

    let mut gate = vec![0.0f32; cfg.n_ff_exp];
    let mut up = vec![0.0f32; cfg.n_ff_exp];
    let mut act = vec![0.0f32; cfg.n_ff_exp];
    let mut down = vec![0.0f32; cfg.n_embd];

    let mut s_gate = vec![0.0f32; cfg.n_ff_shexp];
    let mut s_up = vec![0.0f32; cfg.n_ff_shexp];
    let mut s_act = vec![0.0f32; cfg.n_ff_shexp];
    let mut s_down = vec![0.0f32; cfg.n_embd];

    for t in 0..n_tokens {
        let xt = &x[t * cfg.n_embd..(t + 1) * cfg.n_embd];
        let route = route_token(cfg, w, xt)?;
        let yt = &mut out[t * cfg.n_embd..(t + 1) * cfg.n_embd];
        yt.fill(0.0);

        for (j, &e) in route.experts.iter().enumerate() {
            w.gate_exps.gemv_expert_into(e, xt, &mut gate);
            w.up_exps.gemv_expert_into(e, xt, &mut up);
            for i in 0..cfg.n_ff_exp {
                act[i] = silu(gate[i]) * up[i];
            }
            w.down_exps.gemv_expert_into(e, &act, &mut down);
            let wt = route.weights[j];
            for i in 0..cfg.n_embd {
                yt[i] += wt * down[i];
            }
        }

        // Shared expert: its own SwiGLU output, gated by a per-token scalar.
        w.gate_shexp.gemv_into(xt, &mut s_gate);
        w.up_shexp.gemv_into(xt, &mut s_up);
        for i in 0..cfg.n_ff_shexp {
            s_act[i] = silu(s_gate[i]) * s_up[i];
        }
        w.down_shexp.gemv_into(&s_act, &mut s_down);
        for i in 0..cfg.n_embd {
            yt[i] += route.shared_gate * s_down[i];
        }
    }

    Ok(out)
}

/// Like [`forward`], but adds the block output to the input (plain residual).
pub fn forward_residual(cfg: &MoeConfig, w: &MoeWeights<'_>, x: &[f32]) -> Result<Vec<f32>> {
    let mut out = forward(cfg, w, x)?;
    for (o, &v) in out.iter_mut().zip(x) {
        *o += v;
    }
    Ok(out)
}

/// Routing diagnostics for one token (`x` is a single token).
pub fn route(cfg: &MoeConfig, w: &MoeWeights<'_>, x: &[f32]) -> Result<MoeRouting> {
    cfg.validate()?;
    w.validate(cfg)?;
    if x.len() != cfg.n_embd {
        return Err(FerrisResError::Shape(format!(
            "MoE route expects one token ({} values), got {}",
            cfg.n_embd,
            x.len()
        )));
    }
    route_token(cfg, w, x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> MoeConfig {
        MoeConfig {
            n_embd: 3,
            n_expert: 3,
            n_expert_used: 2,
            n_ff_exp: 2,
            n_ff_shexp: 2,
            expert_weights_scale: 1.0,
            weights_norm_eps: 0.0,
        }
    }

    struct W {
        router: Vec<f32>,
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
        gate_inp_shexp: Vec<f32>,
        gate_shexp: Vec<f32>,
        up_shexp: Vec<f32>,
        down_shexp: Vec<f32>,
    }

    fn weights() -> W {
        W {
            router: vec![0.5, -0.1, 0.2, -0.3, 0.7, 0.1, 0.2, 0.1, -0.4],
            gate: vec![
                0.1, -0.2, 0.3, 0.2, 0.4, -0.1, // expert 0
                -0.3, 0.1, 0.2, 0.5, -0.2, 0.1, // expert 1
                0.2, 0.2, -0.2, -0.1, 0.3, 0.4, // expert 2
            ],
            up: vec![
                0.05, 0.3, -0.1, -0.2, 0.1, 0.25, // expert 0
                0.3, -0.1, 0.2, 0.15, 0.4, -0.05, // expert 1
                -0.25, 0.2, 0.1, 0.1, -0.3, 0.35, // expert 2
            ],
            down: vec![
                0.2, -0.1, 0.3, 0.4, -0.2, 0.5, // expert 0
                0.1, 0.3, -0.4, 0.2, 0.5, -0.1, // expert 1
                -0.2, 0.4, 0.6, 0.1, 0.2, -0.3, // expert 2
            ],
            gate_inp_shexp: vec![0.2, -0.4, 0.6],
            gate_shexp: vec![0.2, 0.1, -0.3, 0.4, -0.2, 0.1],
            up_shexp: vec![-0.1, 0.3, 0.2, 0.5, 0.1, -0.4],
            down_shexp: vec![0.3, -0.2, 0.1, 0.4, -0.5, 0.2],
        }
    }

    fn weights_struct(w: &W) -> MoeWeights<'_> {
        MoeWeights {
            router: Qwen4Matrix::f32(&w.router, 3, 3),
            gate_exps: Qwen4ExpertMatrix::f32(&w.gate, 2, 3, 3),
            up_exps: Qwen4ExpertMatrix::f32(&w.up, 2, 3, 3),
            down_exps: Qwen4ExpertMatrix::f32(&w.down, 3, 2, 3),
            gate_inp_shexp: Qwen4Matrix::f32(&w.gate_inp_shexp, 1, 3),
            gate_shexp: Qwen4Matrix::f32(&w.gate_shexp, 2, 3),
            up_shexp: Qwen4Matrix::f32(&w.up_shexp, 2, 3),
            down_shexp: Qwen4Matrix::f32(&w.down_shexp, 3, 2),
        }
    }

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

    // Python mirror of build_moe_ffn + shared expert, f32 at every operation.
    const Y_A: [f32; 3] = [0.00329863, -0.00683227, -0.00239910];
    const Y_B: [f32; 3] = [-0.01036464, 0.00251392, 0.00245460];
    const RES_A: [f32; 3] = [0.50329864, -0.25683227, 0.74760091];
    const RES_B: [f32; 3] = [-0.31036463, 0.60251391, 0.10245460];
    const LOGITS_A: [f32; 3] = [0.42500001, -0.25000000, -0.22500001];
    const PROBS_A: [f32; 3] = [0.49231932, 0.25066754, 0.25701320];
    const LOGITS_B: [f32; 3] = [-0.19000000, 0.51999998, -0.04000000];
    const PROBS_B: [f32; 3] = [0.23833212, 0.48476544, 0.27690241];

    #[test]
    fn routing_matches_reference() {
        let c = cfg();
        let w = weights();
        let ws = weights_struct(&w);

        let a = route(&c, &ws, &[0.5, -0.25, 0.75]).unwrap();
        assert_close(&a.logits, &LOGITS_A);
        assert_close(&a.probs, &PROBS_A);
        assert_eq!(a.experts, vec![0, 2]);
        assert_close(&a.weights, &[0.65701044, 0.34298950]);
        assert!((a.shared_gate - 0.65701044).abs() < 3e-6);
        assert!((a.weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);

        let b = route(&c, &ws, &[-0.3, 0.6, 0.1]).unwrap();
        assert_close(&b.logits, &LOGITS_B);
        assert_close(&b.probs, &PROBS_B);
        assert_eq!(b.experts, vec![1, 2]);
        assert_close(&b.weights, &[0.63645256, 0.36354744]);
        assert!((b.shared_gate - 0.44028634).abs() < 3e-6);
    }

    #[test]
    fn moe_and_shared_output_match_reference() {
        let c = cfg();
        let w = weights();
        let ws = weights_struct(&w);

        let a = forward(&c, &ws, &[0.5, -0.25, 0.75]).unwrap();
        assert_close(&a, &Y_A);
        let b = forward(&c, &ws, &[-0.3, 0.6, 0.1]).unwrap();
        assert_close(&b, &Y_B);

        let ra = forward_residual(&c, &ws, &[0.5, -0.25, 0.75]).unwrap();
        assert_close(&ra, &RES_A);
        let rb = forward_residual(&c, &ws, &[-0.3, 0.6, 0.1]).unwrap();
        assert_close(&rb, &RES_B);
    }

    #[test]
    fn batch_equals_per_token() {
        let c = cfg();
        let w = weights();
        let ws = weights_struct(&w);
        let x = [0.5, -0.25, 0.75, -0.3, 0.6, 0.1];
        let batch = forward(&c, &ws, &x).unwrap();
        let mut stepped = forward(&c, &ws, &x[..3]).unwrap();
        stepped.extend(forward(&c, &ws, &x[3..]).unwrap());
        assert_close(&batch, &stepped);
    }

    #[test]
    fn router_scale_and_eps_are_applied() {
        let c = cfg();
        let w = weights();
        let ws = weights_struct(&w);
        let mut scaled = c;
        scaled.expert_weights_scale = 2.0;
        let r = route(&scaled, &ws, &[0.5, -0.25, 0.75]).unwrap();
        assert!((r.weights.iter().sum::<f32>() - 2.0).abs() < 1e-5);

        let mut eps = c;
        eps.weights_norm_eps = 1e-3;
        let r2 = route(&eps, &ws, &[0.5, -0.25, 0.75]).unwrap();
        assert!(r2.weights.iter().sum::<f32>() < 1.0);
    }

    #[test]
    fn rejects_bad_shapes() {
        let c = cfg();
        let w = weights();
        let ws = weights_struct(&w);
        assert!(forward(&c, &ws, &[1.0, 2.0]).is_err());
        assert!(route(&c, &ws, &[1.0, 2.0, 3.0, 4.0]).is_err());

        let mut bad = c;
        bad.n_expert_used = 4;
        assert!(bad.validate().is_err());

        let mut bad_w = ws;
        bad_w.router = Qwen4Matrix::f32(&w.router[..2], 1, 2);
        assert!(bad_w.validate(&c).is_err());
    }

    #[test]
    fn qwen4exp_shape_is_consistent() {
        let c = MoeConfig::qwen4exp();
        c.validate().unwrap();
        assert_eq!(c.n_expert, 256);
        assert_eq!(c.n_expert_used, 8);
        assert_eq!(c.n_ff_exp, 512);
        assert_eq!(c.n_ff_shexp, 512);
    }
}
