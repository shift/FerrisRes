//! Hyper-connection mixing for Qwen4-Exp / DeepSeek-V4 style residual streams.
//!
//! Instead of a single residual stream plus a layer norm, the model keeps `hc`
//! parallel streams `[n_embd, hc, T]` (here `hc = 4`, `n_embd = 2048`). Each
//! sublayer first *mixes* the streams down to `[n_embd, T]` with a grouped
//! RMSNorm and a low-rank sigmoid gate, and afterwards *combines* the sublayer
//! output back into every stream with its own scatter weight.
//!
//! This is the scalar reference for `build_hc_mix` / `build_hc_combine` in
//! `src/models/qwen4exp.cpp`. The optional fused `DSV4_HC_PRE/POST` backend ops
//! are optimisations of exactly this arithmetic.
//!
//! Layout follows ggml: `ne[0]` is fastest, so a stream vector is contiguous
//! (`c`), then the stream axis (`s`), then tokens (`t`):
//! `x[(t * hc + s) * n_embd + c]`.

use crate::error::{FerrisResError, Result};
use crate::model::qwen4_matrix::Qwen4Matrix;

/// Dimensions shared by every hyper-connection module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HyperConnection {
    pub n_embd: usize,
    pub hc: usize,
    pub low_rank: usize,
}

impl HyperConnection {
    pub fn new(n_embd: usize, hc: usize, low_rank: usize) -> Result<Self> {
        if n_embd == 0 || hc <= 1 || low_rank == 0 {
            return Err(FerrisResError::Shape(format!(
                "invalid hyper-connection shape: n_embd={}, hc={}, low_rank={}",
                n_embd, hc, low_rank
            )));
        }
        Ok(Self {
            n_embd,
            hc,
            low_rank,
        })
    }

    pub fn hc_dim(&self) -> usize {
        self.n_embd * self.hc
    }

    /// Rows in the merged down+inject projection.
    pub fn down_inject_rows(&self) -> usize {
        self.low_rank + self.hc
    }
}

fn check_len(name: &str, got: usize, want: usize) -> Result<()> {
    if got != want {
        return Err(FerrisResError::Shape(format!(
            "{} has {} values, expected {}",
            name, got, want
        )));
    }
    Ok(())
}

/// Grouped RMSNorm: one RMS per `(stream, token)` over `n_embd`, then scale by
/// the per-stream gamma `[n_embd, hc]` (the converter folds `1 + w`).
pub fn grouped_rms_norm(
    x: &[f32],
    gamma: &[f32],
    n_embd: usize,
    hc: usize,
    n_tokens: usize,
    eps: f32,
) -> Result<Vec<f32>> {
    check_len("grouped_rms_norm input", x.len(), n_embd * hc * n_tokens)?;
    check_len("grouped_rms_norm gamma", gamma.len(), n_embd * hc)?;
    let mut out = vec![0.0f32; x.len()];

    for t in 0..n_tokens {
        for s in 0..hc {
            let base = (t * hc + s) * n_embd;
            let row = &x[base..base + n_embd];
            let mut sum = 0.0f32;
            for &v in row {
                sum += v * v;
            }
            let inv = 1.0 / (sum / n_embd as f32 + eps).sqrt();
            for c in 0..n_embd {
                out[base + c] = row[c] * inv * gamma[s * n_embd + c];
            }
        }
    }
    Ok(out)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Result of a hyper-connection mixer: the mixed `[T, n_embd]` stream and the
/// `[T, hc]` scatter weights (before the `2*sigmoid` in [`combine`]).
#[derive(Debug, Clone, PartialEq)]
pub struct HcMix {
    pub mixed: Vec<f32>,
    pub inject: Vec<f32>,
}

/// `build_hc_mix` with the merged `[hc_dim, low_rank + hc]` down/inject weight.
///
/// * `x` — residual `[T, hc, n_embd]`, layout `(t*hc+s)*n_embd+c`
/// * `norm_gamma` — `[n_embd, hc]`
/// * `down_inject` — `[hc_dim, low_rank + hc]`, rows 0..low_rank are `down`,
///   the last `hc` rows are `inject`
/// * `up` — `[low_rank, hc_dim]`
pub fn mix(
    hc: HyperConnection,
    x: &[f32],
    norm_gamma: &[f32],
    down_inject: &[f32],
    up: &[f32],
    n_tokens: usize,
    eps: f32,
) -> Result<HcMix> {
    check_len(
        "hc mix down_inject",
        down_inject.len(),
        hc.down_inject_rows() * hc.hc_dim(),
    )?;
    check_len("hc mix up", up.len(), hc.hc_dim() * hc.low_rank)?;
    let down = Qwen4Matrix::f32(down_inject, hc.down_inject_rows(), hc.hc_dim());
    let up = Qwen4Matrix::f32(up, hc.hc_dim(), hc.low_rank);
    mix_mat(hc, x, norm_gamma, &down, &up, n_tokens, eps)
}

/// Matrix-backed variant of [`mix`] used by the quantised model.
pub fn mix_mat(
    hc: HyperConnection,
    x: &[f32],
    norm_gamma: &[f32],
    down_inject: &Qwen4Matrix<'_>,
    up: &Qwen4Matrix<'_>,
    n_tokens: usize,
    eps: f32,
) -> Result<HcMix> {
    let n_embd = hc.n_embd;
    let streams = hc.hc;
    let hc_dim = hc.hc_dim();
    let low_rank = hc.low_rank;
    let down_rows = hc.down_inject_rows();

    check_len("hc mix input", x.len(), hc_dim * n_tokens)?;
    check_len("hc mix gamma", norm_gamma.len(), hc_dim)?;
    if !down_inject.validate(down_rows, hc_dim) {
        return Err(FerrisResError::Shape(format!(
            "hc down_inject has shape {}x{}, expected {}x{}",
            down_inject.rows(),
            down_inject.cols(),
            down_rows,
            hc_dim
        )));
    }
    if !up.validate(hc_dim, low_rank) {
        return Err(FerrisResError::Shape(format!(
            "hc up has shape {}x{}, expected {}x{}",
            up.rows(),
            up.cols(),
            hc_dim,
            low_rank
        )));
    }

    let xn = grouped_rms_norm(x, norm_gamma, n_embd, streams, n_tokens, eps)?;

    let mut lo = vec![0.0f32; low_rank * n_tokens];
    let mut inject = vec![0.0f32; streams * n_tokens];
    let scale = 1.0 / streams as f32;
    let mut lo_inject = vec![0.0f32; down_rows];
    for t in 0..n_tokens {
        down_inject.gemv_into(&xn[t * hc_dim..(t + 1) * hc_dim], &mut lo_inject);
        for o in 0..down_rows {
            let v = lo_inject[o] * scale;
            if o < low_rank {
                lo[t * low_rank + o] = v;
            } else {
                inject[t * streams + (o - low_rank)] = v;
            }
        }
    }
    for v in &mut lo {
        *v = silu(*v);
    }

    let mut gate = vec![0.0f32; hc_dim * n_tokens];
    for t in 0..n_tokens {
        up.gemv_into(
            &lo[t * low_rank..(t + 1) * low_rank],
            &mut gate[t * hc_dim..(t + 1) * hc_dim],
        );
    }

    let mut mixed = vec![0.0f32; n_embd * n_tokens];
    for t in 0..n_tokens {
        for c in 0..n_embd {
            let mut acc = 0.0f32;
            for s in 0..streams {
                let i = (t * streams + s) * n_embd + c;
                acc += xn[i] * sigmoid(gate[t * hc_dim + s * n_embd + c]);
            }
            mixed[t * n_embd + c] = acc / streams as f32;
        }
    }

    Ok(HcMix { mixed, inject })
}

/// `build_hc_mix` with a separate `[low_rank, hc_dim]` down projection and no
/// inject rows. Used by the final output mixer, whose `output_hc_*` tensors
/// have no inject half.
pub fn mix_final(
    hc: HyperConnection,
    x: &[f32],
    norm_gamma: &[f32],
    down: &[f32],
    up: &[f32],
    n_tokens: usize,
    eps: f32,
) -> Result<Vec<f32>> {
    check_len("hc final down", down.len(), hc.low_rank * hc.hc_dim())?;
    check_len("hc final up", up.len(), hc.hc_dim() * hc.low_rank)?;
    let down = Qwen4Matrix::f32(down, hc.low_rank, hc.hc_dim());
    let up = Qwen4Matrix::f32(up, hc.hc_dim(), hc.low_rank);
    mix_final_mat(hc, x, norm_gamma, &down, &up, n_tokens, eps)
}

/// Matrix-backed variant of [`mix_final`] used by the quantised model.
pub fn mix_final_mat(
    hc: HyperConnection,
    x: &[f32],
    norm_gamma: &[f32],
    down: &Qwen4Matrix<'_>,
    up: &Qwen4Matrix<'_>,
    n_tokens: usize,
    eps: f32,
) -> Result<Vec<f32>> {
    let n_embd = hc.n_embd;
    let streams = hc.hc;
    let hc_dim = hc.hc_dim();
    let low_rank = hc.low_rank;

    check_len("hc final input", x.len(), hc_dim * n_tokens)?;
    check_len("hc final gamma", norm_gamma.len(), hc_dim)?;
    if !down.validate(low_rank, hc_dim) {
        return Err(FerrisResError::Shape(format!(
            "hc head down has shape {}x{}, expected {}x{}",
            down.rows(),
            down.cols(),
            low_rank,
            hc_dim
        )));
    }
    if !up.validate(hc_dim, low_rank) {
        return Err(FerrisResError::Shape(format!(
            "hc head up has shape {}x{}, expected {}x{}",
            up.rows(),
            up.cols(),
            hc_dim,
            low_rank
        )));
    }

    let xn = grouped_rms_norm(x, norm_gamma, n_embd, streams, n_tokens, eps)?;

    let mut lo = vec![0.0f32; low_rank * n_tokens];
    let scale = 1.0 / streams as f32;
    let mut lo_row = vec![0.0f32; low_rank];
    for t in 0..n_tokens {
        down.gemv_into(&xn[t * hc_dim..(t + 1) * hc_dim], &mut lo_row);
        for o in 0..low_rank {
            lo[t * low_rank + o] = silu(lo_row[o] * scale);
        }
    }

    let mut gate = vec![0.0f32; hc_dim * n_tokens];
    for t in 0..n_tokens {
        up.gemv_into(
            &lo[t * low_rank..(t + 1) * low_rank],
            &mut gate[t * hc_dim..(t + 1) * hc_dim],
        );
    }

    let mut mixed = vec![0.0f32; n_embd * n_tokens];
    for t in 0..n_tokens {
        for c in 0..n_embd {
            let mut acc = 0.0f32;
            for s in 0..streams {
                let i = (t * streams + s) * n_embd + c;
                acc += xn[i] * sigmoid(gate[t * hc_dim + s * n_embd + c]);
            }
            mixed[t * n_embd + c] = acc / streams as f32;
        }
    }
    Ok(mixed)
}

/// `build_hc_combine`: every stream adds the same block output, weighted by
/// `2*sigmoid(inject)` so a zero injection is a plain residual add.
pub fn combine(
    residual: &[f32],
    block_out: &[f32],
    inject: &[f32],
    n_embd: usize,
    hc: usize,
    n_tokens: usize,
) -> Result<Vec<f32>> {
    check_len(
        "hc combine residual",
        residual.len(),
        n_embd * hc * n_tokens,
    )?;
    check_len("hc combine block", block_out.len(), n_embd * n_tokens)?;
    check_len("hc combine inject", inject.len(), hc * n_tokens)?;

    let mut out = residual.to_vec();
    for s in 0..hc {
        for t in 0..n_tokens {
            let w = 2.0 * sigmoid(inject[t * hc + s]);
            let base = (t * hc + s) * n_embd;
            for c in 0..n_embd {
                out[base + c] += block_out[t * n_embd + c] * w;
            }
        }
    }
    Ok(out)
}

/// `hc_stream_mean`: collapse the streams for layer-input capture.
pub fn stream_mean(x: &[f32], n_embd: usize, hc: usize, n_tokens: usize) -> Result<Vec<f32>> {
    check_len("hc stream_mean input", x.len(), n_embd * hc * n_tokens)?;
    let mut out = vec![0.0f32; n_embd * n_tokens];
    for t in 0..n_tokens {
        for s in 0..hc {
            let base = (t * hc + s) * n_embd;
            for c in 0..n_embd {
                out[t * n_embd + c] += x[base + c] / hc as f32;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hc() -> HyperConnection {
        HyperConnection::new(2, 2, 1).unwrap()
    }

    #[test]
    fn grouped_norm_reduces_per_stream() {
        let h = HyperConnection::new(2, 2, 1).unwrap();
        // token 0: stream 0 = [3,4] (rms 3.5355), stream 1 = [0,2] (rms 1.4142)
        let x = [3.0, 4.0, 0.0, 2.0];
        let gamma = [1.0, 1.0, 1.0, 1.0];
        let out = grouped_rms_norm(&x, &gamma, h.n_embd, h.hc, 1, 1e-6).unwrap();
        let e0 = (12.5f32 + 1e-6).sqrt();
        let e1 = (2.0f32 + 1e-6).sqrt();
        assert!((out[0] - 3.0 / e0).abs() < 1e-5);
        assert!((out[1] - 4.0 / e0).abs() < 1e-5);
        assert!((out[2] - 0.0).abs() < 1e-6);
        assert!((out[3] - 2.0 / e1).abs() < 1e-5);
    }

    #[test]
    fn mix_identity_down_and_zero_inject() {
        let h = hc();
        let n_embd = h.n_embd; // 2
                               // residual: token 0, stream 0 = [1,0], stream 1 = [0,1]
        let x = [1.0, 0.0, 0.0, 1.0];
        let gamma = [1.0, 1.0, 1.0, 1.0];
        // down_inject [hc_dim=4, low_rank+hc=3]: one low-rank row, two inject rows
        let down_inject = vec![
            1.0, 0.0, 0.0, 0.0, // lo0 = x[0]
            0.0, 0.0, 0.0, 0.0, // inject 0
            0.0, 0.0, 0.0, 0.0, // inject 1
        ];
        // up [low_rank=1, hc_dim=4] -> gate channels all 0 (sigmoid 0.5)
        let up = vec![0.0; 4];
        let mix = mix(h, &x, &gamma, &down_inject, &up, 1, 1e-6).unwrap();
        assert_eq!(mix.inject, vec![0.0, 0.0]);
        // xn is the normalised residual; the gate is 0.5, mixed is the mean of
        // xn over both streams * 0.5.
        let xn = grouped_rms_norm(&x, &gamma, n_embd, 2, 1, 1e-6).unwrap();
        for c in 0..n_embd {
            let want = 0.5 * (xn[c] + xn[n_embd + c]) / 2.0;
            assert!((mix.mixed[c] - want).abs() < 1e-5);
        }
    }

    #[test]
    fn combine_zero_inject_is_residual_add() {
        let residual = [1.0, 2.0, 3.0, 4.0]; // [n_embd=2, hc=2, T=1]
        let block = [10.0, 20.0];
        let inject = [0.0, 0.0];
        let out = combine(&residual, &block, &inject, 2, 2, 1).unwrap();
        assert_eq!(out, vec![11.0, 22.0, 13.0, 24.0]);
    }

    #[test]
    fn combine_scatter_weight_centres_on_one() {
        let residual = [0.0, 0.0, 0.0, 0.0];
        let block = [1.0, 1.0];
        // large positive inject -> w ~= 2; large negative -> w ~= 0
        let inject = [100.0, -100.0];
        let out = combine(&residual, &block, &inject, 2, 2, 1).unwrap();
        assert!((out[0] - 2.0).abs() < 1e-6);
        assert!((out[1] - 2.0).abs() < 1e-6);
        assert!(out[2].abs() < 1e-6);
        assert!(out[3].abs() < 1e-6);
    }

    #[test]
    fn stream_mean_collapses_axis() {
        let x = [1.0, 2.0, 3.0, 4.0]; // s0=[1,2], s1=[3,4]
        let out = stream_mean(&x, 2, 2, 1).unwrap();
        assert_eq!(out, vec![2.0, 3.0]);
    }

    #[test]
    fn rejects_bad_shapes() {
        let h = hc();
        assert!(grouped_rms_norm(&[1.0], &[1.0, 1.0, 1.0, 1.0], 2, 2, 1, 1e-6).is_err());
        assert!(mix(h, &[1.0; 4], &[1.0; 4], &[0.0; 8], &[0.0; 3], 1, 1e-6).is_err());
        assert!(combine(&[1.0; 4], &[1.0], &[0.0; 2], 2, 2, 1).is_err());
    }
}
