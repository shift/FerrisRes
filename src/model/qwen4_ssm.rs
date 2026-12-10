//! Qwen4-Exp recurrent layer (Mamba-2 / gated DeltaNet path).
//!
//! This is the arithmetic of `build_layer_attn_linear` in
//! `src/models/qwen4exp.cpp` plus `ggml_compute_forward_gated_delta_net` in
//! `ggml/src/ggml-cpu/ops.cpp`:
//!
//! ```text
//! [q | k | v | z]  = attn_qkv_gate · x
//! beta, alpha      = ssm_beta_alpha · x        (beta = sigmoid, alpha raw)
//! g                = softplus(alpha + ssm_dt) * ssm_a
//! conv             = silu(causal_conv1d([q|k|v], history))
//! q, k             = l2_normalise(conv_q, conv_k)
//! S                = exp(g) * S                 (per value head, per scalar)
//! delta            = (v - Sᵀk) * beta
//! S                = S + k deltaᵀ
//! o                = Sᵀq / sqrt(d_state)
//! y                = ssm_out · (rms_norm(o, ssm_norm) * sigmoid(z))
//! ```
//!
//! The value heads outnumber the key groups (`dt_rank=32` vs `group_count=16`);
//! value head `h` reads key/query head `h % n_group`, exactly `iv1 % neq1` in
//! the ggml op. The state is stored transposed (`M[j][i] = S[i][j]`) to match
//! the reference layout and make each delta row contiguous.

use crate::error::{FerrisResError, Result};
use crate::model::qwen4_matrix::Qwen4Matrix;

/// Shape and numeric constants of one recurrent layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SsmConfig {
    pub n_embd: usize,
    pub d_inner: usize,
    pub n_group: usize,
    pub n_v_heads: usize,
    pub d_state: usize,
    pub d_conv: usize,
    pub eps: f32,
}

impl SsmConfig {
    /// The shapes in the Qwen4-35B-A3B header.
    pub fn qwen4exp() -> Self {
        Self {
            n_embd: 2048,
            d_inner: 4096,
            n_group: 16,
            n_v_heads: 32,
            d_state: 128,
            d_conv: 4,
            eps: 1e-6,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.n_embd == 0 || self.d_inner == 0 || self.d_state == 0 {
            return Err(FerrisResError::Shape(
                "SSM embedding/inner/state sizes must be greater than zero".into(),
            ));
        }
        if self.n_group == 0 || self.n_v_heads == 0 {
            return Err(FerrisResError::Shape(
                "SSM head counts must be greater than zero".into(),
            ));
        }
        if self.d_state * self.n_v_heads != self.d_inner {
            return Err(FerrisResError::Shape(format!(
                "SSM d_state {} * value heads {} != d_inner {}",
                self.d_state, self.n_v_heads, self.d_inner
            )));
        }
        if self.n_v_heads % self.n_group != 0 {
            return Err(FerrisResError::Shape(format!(
                "SSM value heads {} is not a multiple of key groups {}",
                self.n_v_heads, self.n_group
            )));
        }
        if self.d_conv == 0 {
            return Err(FerrisResError::Shape(
                "SSM conv kernel must be greater than zero".into(),
            ));
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            return Err(FerrisResError::Shape(format!(
                "SSM norm epsilon must be positive and finite, got {}",
                self.eps
            )));
        }
        Ok(())
    }

    pub fn key_dim(&self) -> usize {
        self.d_state * self.n_group
    }

    pub fn value_dim(&self) -> usize {
        self.d_inner
    }

    /// Channels entering the depthwise convolution: `[q | k | v]`.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    pub fn qkv_rows(&self) -> usize {
        self.conv_dim() + self.d_inner
    }

    pub fn beta_alpha_rows(&self) -> usize {
        2 * self.n_v_heads
    }

    pub fn state_len(&self) -> usize {
        self.n_v_heads * self.d_state * self.d_state
    }

    pub fn conv_history_len(&self) -> usize {
        self.d_conv.saturating_sub(1) * self.conv_dim()
    }
}

impl Default for SsmConfig {
    fn default() -> Self {
        Self::qwen4exp()
    }
}

/// Borrowed layer weights in ggml/GGUF layout (`ne[0]` fastest).
#[derive(Debug, Clone, Copy)]
pub struct SsmWeights<'a> {
    /// `attn_qkv_gate.weight`, `[conv_dim + d_inner, n_embd]`.
    pub wqkv_gate: Qwen4Matrix<'a>,
    /// `ssm_beta_alpha.weight`, `[2 * n_v_heads, n_embd]`; beta rows first.
    pub w_beta_alpha: Qwen4Matrix<'a>,
    /// `ssm_dt.bias`, `[n_v_heads]`.
    pub dt: &'a [f32],
    /// `ssm_a`, `[n_v_heads]` (normally `-A_log.exp()`).
    pub a: &'a [f32],
    /// `ssm_conv1d.weight`, `[conv_dim, d_conv]` flattened channel-major.
    pub conv1d: &'a [f32],
    /// `ssm_norm.weight`, `[d_state]`.
    pub norm: &'a [f32],
    /// `ssm_out.weight`, `[n_embd, d_inner]`.
    pub w_out: Qwen4Matrix<'a>,
}

impl<'a> SsmWeights<'a> {
    pub fn validate(&self, cfg: &SsmConfig) -> Result<()> {
        let mut checks: Vec<(&str, bool, usize, usize)> = vec![
            (
                "attn_qkv_gate",
                self.wqkv_gate.validate(cfg.qkv_rows(), cfg.n_embd),
                self.wqkv_gate.rows(),
                self.wqkv_gate.cols(),
            ),
            (
                "ssm_beta_alpha",
                self.w_beta_alpha
                    .validate(cfg.beta_alpha_rows(), cfg.n_embd),
                self.w_beta_alpha.rows(),
                self.w_beta_alpha.cols(),
            ),
            ("ssm_dt.bias", true, self.dt.len(), cfg.n_v_heads),
            ("ssm_a", true, self.a.len(), cfg.n_v_heads),
            (
                "ssm_conv1d",
                true,
                self.conv1d.len(),
                cfg.conv_dim() * cfg.d_conv,
            ),
            ("ssm_norm", true, self.norm.len(), cfg.d_state),
            (
                "ssm_out",
                self.w_out.validate(cfg.n_embd, cfg.d_inner),
                self.w_out.rows(),
                self.w_out.cols(),
            ),
        ];
        checks.retain(|(_, ok, _, _)| !*ok);
        for (name, _, got, want) in checks {
            return Err(FerrisResError::Shape(format!(
                "{} has shape {}/{}, expected {}",
                name, got, want, want
            )));
        }
        // Non-matrix vectors still need exact lengths.
        let vec_checks = [
            ("ssm_dt.bias", self.dt.len(), cfg.n_v_heads),
            ("ssm_a", self.a.len(), cfg.n_v_heads),
            ("ssm_conv1d", self.conv1d.len(), cfg.conv_dim() * cfg.d_conv),
            ("ssm_norm", self.norm.len(), cfg.d_state),
        ];
        for (name, got, want) in vec_checks {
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

/// Per-sequence recurrent state: convolution history and DeltaNet matrices.
#[derive(Debug, Clone, PartialEq)]
pub struct SsmState {
    /// Last `d_conv - 1` pre-convolution rows, oldest first,
    /// `[(d_conv - 1), conv_dim]`.
    pub conv: Vec<f32>,
    /// Transposed state `[n_v_heads, d_state, d_state]`, `M[j*d + i] = S[i][j]`.
    pub ssm: Vec<f32>,
}

impl SsmState {
    pub fn new(cfg: &SsmConfig) -> Self {
        Self {
            conv: vec![0.0; cfg.conv_history_len()],
            ssm: vec![0.0; cfg.state_len()],
        }
    }

    pub fn reset(&mut self) {
        self.conv.fill(0.0);
        self.ssm.fill(0.0);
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

#[inline]
fn softplus(x: f32) -> f32 {
    // log1p(exp(x)) without overflow for large x.
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn l2_normalise_in_place(x: &mut [f32], eps: f32) {
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v * v;
    }
    let inv = 1.0 / (sum + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

fn rms_norm_in_place(x: &mut [f32], weight: &[f32], eps: f32) {
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v * v;
    }
    let inv = 1.0 / (sum / x.len() as f32 + eps).sqrt();
    for (v, &w) in x.iter_mut().zip(weight) {
        *v = *v * inv * w;
    }
}

/// One value head of the DeltaNet recurrence, with the four state passes
/// fused into two and each reduction split into four independent accumulators.
///
/// `ssm` is the head's `[d_state, d_state]` state (`M[j*d + i] = S[i][j]`),
/// `kh`/`qh` the key/query vectors and `vh` this step's value row. Writes the
/// `d_state` gated outputs to `out`.
///
/// Splitting the reduction changes only the floating-point association order:
/// four partial sums are combined at the end instead of one long serial chain.
/// The serial dependency was the bottleneck (one add per element per pass), so
/// the four chains overlap and the loop runs ~2–3× faster. A test compares it
/// against the plain serial loop at the real `d_state = 128`.
fn delta_net_head(
    ssm: &mut [f32],
    kh: &[f32],
    qh: &[f32],
    vh: &[f32],
    beta: f32,
    decay: f32,
    scale: f32,
    out: &mut [f32],
) {
    let d = kh.len();
    debug_assert_eq!(ssm.len(), d * d);
    let mut j = 0;
    while j < d {
        let row = &mut ssm[j * d..(j + 1) * d];

        // Decay the row and accumulate the prediction in four chains. The
        // store of `e` keeps the row in its decayed form for the update pass.
        let mut pred = [0.0f32; 4];
        let mut i = 0;
        while i + 4 <= d {
            let e0 = row[i] * decay;
            let e1 = row[i + 1] * decay;
            let e2 = row[i + 2] * decay;
            let e3 = row[i + 3] * decay;
            row[i] = e0;
            row[i + 1] = e1;
            row[i + 2] = e2;
            row[i + 3] = e3;
            pred[0] += e0 * kh[i];
            pred[1] += e1 * kh[i + 1];
            pred[2] += e2 * kh[i + 2];
            pred[3] += e3 * kh[i + 3];
            i += 4;
        }
        while i < d {
            let e = row[i] * decay;
            row[i] = e;
            pred[0] += e * kh[i];
            i += 1;
        }
        let pred = (pred[0] + pred[1]) + (pred[2] + pred[3]);
        let delta = (vh[j] - pred) * beta;

        // Update the row and accumulate the read-out in four chains.
        let mut o = [0.0f32; 4];
        let mut i = 0;
        while i + 4 <= d {
            let e0 = row[i] + kh[i] * delta;
            let e1 = row[i + 1] + kh[i + 1] * delta;
            let e2 = row[i + 2] + kh[i + 2] * delta;
            let e3 = row[i + 3] + kh[i + 3] * delta;
            row[i] = e0;
            row[i + 1] = e1;
            row[i + 2] = e2;
            row[i + 3] = e3;
            o[0] += e0 * qh[i];
            o[1] += e1 * qh[i + 1];
            o[2] += e2 * qh[i + 2];
            o[3] += e3 * qh[i + 3];
            i += 4;
        }
        while i < d {
            let e = row[i] + kh[i] * delta;
            row[i] = e;
            o[0] += e * qh[i];
            i += 1;
        }
        out[j] = ((o[0] + o[1]) + (o[2] + o[3])) * scale;
        j += 1;
    }
}

/// Run the recurrent layer over `x` (`[n_tokens, n_embd]`, token-major),
/// updating `state` in place. Returns `[n_tokens, n_embd]`.
///
/// The same function serves prefill (`n_tokens > 1`) and one-step decode
/// (`n_tokens == 1`); the state after a chunk equals the state after running
/// its tokens one at a time.
pub fn forward(
    cfg: &SsmConfig,
    w: &SsmWeights<'_>,
    x: &[f32],
    state: &mut SsmState,
) -> Result<Vec<f32>> {
    cfg.validate()?;
    w.validate(cfg)?;

    let n_embd = cfg.n_embd;
    if x.len() % n_embd != 0 {
        return Err(FerrisResError::Shape(format!(
            "SSM input has {} values, not a multiple of n_embd {}",
            x.len(),
            n_embd
        )));
    }
    let n_tokens = x.len() / n_embd;
    if state.conv.len() != cfg.conv_history_len() || state.ssm.len() != cfg.state_len() {
        return Err(FerrisResError::Shape(
            "SSM state does not match the layer shape".into(),
        ));
    }

    let d_state = cfg.d_state;
    let n_group = cfg.n_group;
    let n_v = cfg.n_v_heads;
    let key_dim = cfg.key_dim();
    let conv_dim = cfg.conv_dim();
    let d_conv = cfg.d_conv;
    let hist_rows = d_conv - 1;
    let scale = 1.0 / (d_state as f32).sqrt();

    let qkv_rows = cfg.qkv_rows();
    let ba_rows = cfg.beta_alpha_rows();
    // Project the whole chunk: one dequantised weight row serves every token.
    // Decode (n_tokens == 1) stays on the existing GEMV inside matmul.
    let qkvz_all = w.wqkv_gate.matmul(x, n_tokens);
    let mut beta_alpha_all = w.w_beta_alpha.matmul(x, n_tokens);
    let mut normed_all = vec![0.0f32; n_tokens * cfg.d_inner];
    let mut gate = vec![0.0f32; n_v];
    let mut conv = vec![0.0f32; conv_dim];
    let mut q = vec![0.0f32; key_dim];
    let mut k = vec![0.0f32; key_dim];
    let mut v = vec![0.0f32; cfg.value_dim()];
    let mut z = vec![0.0f32; cfg.d_inner];

    for t in 0..n_tokens {
        let qkvz = &qkvz_all[t * qkv_rows..(t + 1) * qkv_rows];
        let beta_alpha = &mut beta_alpha_all[t * ba_rows..(t + 1) * ba_rows];
        let normed = &mut normed_all[t * cfg.d_inner..(t + 1) * cfg.d_inner];

        for h in 0..n_v {
            let beta = sigmoid(beta_alpha[h]);
            let alpha = beta_alpha[n_v + h];
            gate[h] = softplus(alpha + w.dt[h]) * w.a[h];
            // beta is consumed below; keep it in the lower half.
            beta_alpha[h] = beta;
        }

        // Depthwise causal conv over [history | qkv]. The history holds the
        // previous d_conv-1 pre-conv rows, oldest first.
        for c in 0..conv_dim {
            let mut acc = 0.0f32;
            for kk in 0..hist_rows {
                acc += w.conv1d[c * d_conv + kk] * state.conv[kk * conv_dim + c];
            }
            acc += w.conv1d[c * d_conv + hist_rows] * qkvz[c];
            conv[c] = silu(acc);
        }

        // Split head-major: q [n_group, d_state], k [n_group, d_state],
        // v [n_v_heads, d_state]; z keeps the value-head layout.
        q.copy_from_slice(&conv[..key_dim]);
        k.copy_from_slice(&conv[key_dim..2 * key_dim]);
        v.copy_from_slice(&conv[2 * key_dim..]);
        z.copy_from_slice(&qkvz[conv_dim..]);

        for h in 0..n_group {
            l2_normalise_in_place(&mut q[h * d_state..(h + 1) * d_state], cfg.eps);
            l2_normalise_in_place(&mut k[h * d_state..(h + 1) * d_state], cfg.eps);
        }

        for hv in 0..n_v {
            let hk = hv % n_group;
            let beta = beta_alpha[hv];
            let decay = gate[hv].exp();
            let qh = &q[hk * d_state..(hk + 1) * d_state];
            let kh = &k[hk * d_state..(hk + 1) * d_state];
            let vh = &v[hv * d_state..(hv + 1) * d_state];
            let sbase = hv * d_state * d_state;
            delta_net_head(
                &mut state.ssm[sbase..sbase + d_state * d_state],
                kh,
                qh,
                vh,
                beta,
                decay,
                scale,
                &mut normed[hv * d_state..(hv + 1) * d_state],
            );
        }

        // Gated RMS norm per value head, then the output projection.
        for hv in 0..n_v {
            let range = hv * d_state..(hv + 1) * d_state;
            rms_norm_in_place(&mut normed[range.clone()], w.norm, cfg.eps);
            for j in range {
                normed[j] *= sigmoid(z[j]);
            }
        }

        // Commit the current pre-conv row to the history.
        if hist_rows > 0 {
            state.conv.copy_within(conv_dim..hist_rows * conv_dim, 0);
            let dst = (hist_rows - 1) * conv_dim;
            state.conv[dst..dst + conv_dim].copy_from_slice(&qkvz[..conv_dim]);
        }
    }

    // Output projection over the whole chunk (GEMV when n_tokens == 1).
    let out = w.w_out.matmul(&normed_all, n_tokens);

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift so timing and correctness tests do not depend on
    /// `rand` version details.
    struct Rng(u64);
    impl Rng {
        fn f32(&mut self) -> f32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            ((x >> 40) as f32) / ((1u64 << 24) as f32) - 0.5
        }
    }

    fn cfg() -> SsmConfig {
        SsmConfig {
            n_embd: 2,
            d_inner: 2,
            n_group: 1,
            n_v_heads: 1,
            d_state: 2,
            d_conv: 3,
            eps: 1e-6,
        }
    }

    fn weights() -> (
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
    ) {
        let wqkv = vec![
            0.1, -0.2, 0.3, 0.05, -0.4, 0.2, 0.15, 0.25, 0.05, -0.35, 0.45, 0.1, -0.1, 0.3, 0.2,
            -0.15,
        ];
        let wba = vec![0.7, -0.1, -0.2, 0.6];
        let dt = vec![0.1];
        let a = vec![-0.5];
        let conv = vec![
            0.2, -0.1, 0.05, 0.15, 0.25, -0.05, -0.3, 0.1, 0.2, 0.05, -0.2, 0.3, 0.25, 0.05, -0.1,
            -0.15, 0.35, 0.1,
        ];
        let norm = vec![1.1, 0.9];
        let wout = vec![0.4, -0.3, 0.25, 0.5];
        (wqkv, wba, dt, a, conv, norm, wout)
    }

    fn weights_struct<'a>(
        v: &'a (
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
        ),
    ) -> SsmWeights<'a> {
        SsmWeights {
            wqkv_gate: Qwen4Matrix::f32(&v.0, 8, 2),
            w_beta_alpha: Qwen4Matrix::f32(&v.1, 2, 2),
            dt: &v.2,
            a: &v.3,
            conv1d: &v.4,
            norm: &v.5,
            w_out: Qwen4Matrix::f32(&v.6, 2, 2),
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

    // Reference values from a Python mirror of the C++ forward/ggml op, with
    // f32 rounding at every step.
    const Y_A: [f32; 2] = [0.29972064, 0.03488013];
    const Y_B: [f32; 2] = [-0.01705043, 0.33965889];
    const M_A: [f32; 4] = [0.00935018, 0.00622384, -0.00319613, -0.00212747];
    const M_B: [f32; 4] = [0.00657973, 0.01209813, -0.00075380, 0.00824348];
    const HIST_A: [[f32; 6]; 2] = [
        [0.0; 6],
        [0.25, 0.10000001, -0.40000001, -0.175, 0.375, 0.12499999],
    ];
    const HIST_B: [[f32; 6]; 2] = [
        [0.25, 0.10000001, -0.40000001, -0.175, 0.375, 0.12499999],
        [
            -0.17500001,
            -0.0375,
            0.25,
            0.15000001,
            -0.27499998,
            -0.03749999,
        ],
    ];

    #[test]
    fn one_step_matches_reference_and_carries_state() {
        let c = cfg();
        let v = weights();
        let w = weights_struct(&v);
        let mut state = SsmState::new(&c);

        let y = forward(&c, &w, &[0.5, -1.0], &mut state).unwrap();
        assert_close(&y, &Y_A);
        assert_eq!(state.ssm.len(), 4);
        assert_close(&state.ssm, &M_A);
        for (row, want) in state.conv.chunks_exact(6).zip(HIST_A.iter()) {
            assert_close(row, want);
        }

        let y = forward(&c, &w, &[-0.25, 0.75], &mut state).unwrap();
        assert_close(&y, &Y_B);
        assert_close(&state.ssm, &M_B);
        for (row, want) in state.conv.chunks_exact(6).zip(HIST_B.iter()) {
            assert_close(row, want);
        }
    }

    #[test]
    fn prefill_equals_sequential_steps() {
        let c = cfg();
        let v = weights();
        let w = weights_struct(&v);

        let mut prefill_state = SsmState::new(&c);
        let y = forward(&c, &w, &[0.5, -1.0, -0.25, 0.75], &mut prefill_state).unwrap();
        assert_close(&y[..2], &Y_A);
        assert_close(&y[2..], &Y_B);
        assert_close(&prefill_state.ssm, &M_B);
        for (row, want) in prefill_state.conv.chunks_exact(6).zip(HIST_B.iter()) {
            assert_close(row, want);
        }

        let mut step_state = SsmState::new(&c);
        let mut stepped = Vec::new();
        stepped.extend(forward(&c, &w, &[0.5, -1.0], &mut step_state).unwrap());
        stepped.extend(forward(&c, &w, &[-0.25, 0.75], &mut step_state).unwrap());
        assert_eq!(prefill_state, step_state);
        assert_close(&stepped, &y);
    }

    #[test]
    fn reset_clears_state() {
        let c = cfg();
        let v = weights();
        let w = weights_struct(&v);
        let mut state = SsmState::new(&c);
        forward(&c, &w, &[0.5, -1.0], &mut state).unwrap();
        assert!(state.ssm.iter().any(|&x| x != 0.0));
        state.reset();
        assert!(state.ssm.iter().all(|&x| x == 0.0));
        assert!(state.conv.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn rejects_bad_shapes() {
        let c = cfg();
        let v = weights();
        let w = weights_struct(&v);
        let mut state = SsmState::new(&c);
        assert!(forward(&c, &w, &[1.0, 2.0, 3.0], &mut state).is_err());

        let mut bad = c;
        bad.d_inner = 4;
        assert!(bad.validate().is_err());

        let mut bad_w = w;
        bad_w.norm = &v.5[..1];
        assert!(bad_w.validate(&c).is_err());
    }

    #[test]
    fn qwen4exp_shape_is_consistent() {
        let c = SsmConfig::qwen4exp();
        c.validate().unwrap();
        assert_eq!(c.key_dim(), 2048);
        assert_eq!(c.value_dim(), 4096);
        assert_eq!(c.conv_dim(), 8192);
        assert_eq!(c.qkv_rows(), 12288);
        assert_eq!(c.state_len(), 32 * 128 * 128);
        assert_eq!(c.conv_history_len(), 3 * 8192);
    }

    /// Straight transcription of the previous inner loop, used only to check
    /// the split-accumulator kernel.
    fn serial_delta_net_reference(
        ssm: &mut [f32],
        kh: &[f32],
        qh: &[f32],
        vh: &[f32],
        beta: f32,
        decay: f32,
        scale: f32,
        out: &mut [f32],
    ) {
        let d = kh.len();
        for j in 0..d {
            let row = &mut ssm[j * d..(j + 1) * d];
            for e in row.iter_mut() {
                *e *= decay;
            }
            let mut pred = 0.0f32;
            for i in 0..d {
                pred += row[i] * kh[i];
            }
            let delta = (vh[j] - pred) * beta;
            for i in 0..d {
                row[i] += kh[i] * delta;
            }
            let mut o = 0.0f32;
            for i in 0..d {
                o += row[i] * qh[i];
            }
            out[j] = o * scale;
        }
    }

    #[test]
    fn delta_net_head_matches_serial_reference() {
        let mut rng = Rng(0x2545f4914f6cdd1d);
        for d in [2usize, 6, 128] {
            let state: Vec<f32> = (0..d * d).map(|_| rng.f32()).collect();
            let kh: Vec<f32> = (0..d).map(|_| rng.f32()).collect();
            let qh: Vec<f32> = (0..d).map(|_| rng.f32()).collect();
            let vh: Vec<f32> = (0..d).map(|_| rng.f32()).collect();
            let (beta, decay, scale) = (0.4f32, 0.93f32, 1.0 / (d as f32).sqrt());

            let mut fast = state.clone();
            let mut want_state = state.clone();
            let mut fast_out = vec![0.0f32; d];
            let mut want_out = vec![0.0f32; d];
            delta_net_head(&mut fast, &kh, &qh, &vh, beta, decay, scale, &mut fast_out);
            serial_delta_net_reference(
                &mut want_state,
                &kh,
                &qh,
                &vh,
                beta,
                decay,
                scale,
                &mut want_out,
            );

            for (i, (a, b)) in fast_out.iter().zip(&want_out).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-5 * b.abs().max(1.0),
                    "d={} out[{}]: fast {} serial {}",
                    d,
                    i,
                    a,
                    b
                );
            }
            for (i, (a, b)) in fast.iter().zip(&want_state).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-5 * b.abs().max(1.0),
                    "d={} state[{}]: fast {} serial {}",
                    d,
                    i,
                    a,
                    b
                );
            }
        }
    }

    /// Synthetic timing for the sequential DeltaNet state update.
    ///
    /// The Qwen4-35B shapes are kept (`d_state` 128, 32 value heads) but
    /// `n_embd` is 32, so the chunk projections are negligible and the loop
    /// below dominates. Ignored by default because it is a measurement:
    /// `cargo test --release --lib ssm_recurrence_profile -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn ssm_recurrence_profile() {
        let c = SsmConfig {
            n_embd: 32,
            d_inner: 4096,
            n_group: 16,
            n_v_heads: 32,
            d_state: 128,
            d_conv: 4,
            eps: 1e-6,
        };
        c.validate().unwrap();

        let mut rng = Rng(0x9e3779b97f4a7c15);
        let mut fill = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.f32()).collect() };
        let wqkv = fill(c.qkv_rows() * c.n_embd);
        let wba = fill(c.beta_alpha_rows() * c.n_embd);
        let dt = fill(c.n_v_heads);
        let a: Vec<f32> = fill(c.n_v_heads).iter().map(|v| -v.abs() - 0.1).collect();
        let conv1d = fill(c.conv_dim() * c.d_conv);
        let norm = fill(c.d_state);
        let wout = fill(c.n_embd * c.d_inner);
        let w = SsmWeights {
            wqkv_gate: Qwen4Matrix::f32(&wqkv, c.qkv_rows(), c.n_embd),
            w_beta_alpha: Qwen4Matrix::f32(&wba, c.beta_alpha_rows(), c.n_embd),
            dt: &dt,
            a: &a,
            conv1d: &conv1d,
            norm: &norm,
            w_out: Qwen4Matrix::f32(&wout, c.n_embd, c.d_inner),
        };
        let x = fill(c.n_embd);
        let mut state = SsmState::new(&c);

        // Inputs for the serial reference: same shapes the recurrence sees
        // after the projections, one head at a time.
        let ds = c.d_state;
        let q = fill(c.n_group * ds);
        let k = fill(c.n_group * ds);
        let v = fill(c.n_v_heads * ds);
        let beta: Vec<f32> = (0..c.n_v_heads).map(|_| rng.f32()).collect();
        let decay: Vec<f32> = (0..c.n_v_heads).map(|_| rng.f32()).collect();
        let scale = 1.0 / (ds as f32).sqrt();

        // Warm up (first call also touches the matrix views).
        let _ = forward(&c, &w, &x, &mut state).unwrap();
        let iters = 40;
        let t0 = std::time::Instant::now();
        let mut sink = 0.0f32;
        for _ in 0..iters {
            let y = forward(&c, &w, &x, &mut state).unwrap();
            sink += y[0];
        }
        let dtok = t0.elapsed().as_secs_f64() / iters as f64;

        // Same state update through the pre-change serial loop.
        let mut serial_state = state.clone();
        let mut scratch = vec![0.0f32; ds];
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            for hv in 0..c.n_v_heads {
                let hk = hv % c.n_group;
                let sbase = hv * ds * ds;
                serial_delta_net_reference(
                    &mut serial_state.ssm[sbase..sbase + ds * ds],
                    &k[hk * ds..(hk + 1) * ds],
                    &q[hk * ds..(hk + 1) * ds],
                    &v[hv * ds..(hv + 1) * ds],
                    beta[hv],
                    decay[hv],
                    scale,
                    &mut scratch,
                );
            }
            sink += scratch[0];
        }
        let dserial = t1.elapsed().as_secs_f64() / iters as f64;

        // Same inputs through the new head kernel, so the comparison is the
        // state update alone rather than the whole forward pass.
        let mut kernel_state = state.clone();
        let t2 = std::time::Instant::now();
        for _ in 0..iters {
            for hv in 0..c.n_v_heads {
                let hk = hv % c.n_group;
                let sbase = hv * ds * ds;
                delta_net_head(
                    &mut kernel_state.ssm[sbase..sbase + ds * ds],
                    &k[hk * ds..(hk + 1) * ds],
                    &q[hk * ds..(hk + 1) * ds],
                    &v[hv * ds..(hv + 1) * ds],
                    beta[hv],
                    decay[hv],
                    scale,
                    &mut scratch,
                );
            }
            sink += scratch[0];
        }
        let dkernel = t2.elapsed().as_secs_f64() / iters as f64;

        let state_updates = (c.n_v_heads * c.d_state * c.d_state) as f64;
        eprintln!(
            "ssm recurrence: forward {:.3} ms/token, kernel {:.3} ms/token, serial {:.3} ms/token, kernel/serial {:.2}x, {:.2} Mstate-updates/s (sink {:.3})",
            dtok * 1e3,
            dkernel * 1e3,
            dserial * 1e3,
            dserial / dkernel,
            state_updates / dtok / 1e6,
            sink % 7.0
        );
    }
}
