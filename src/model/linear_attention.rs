//! Gated-DeltaNet-class linear attention with a constant-size state.
//!
//! This is the layer type behind decision A1 in
//! `docs/architecture-adoption.md`: a 3:1 hybrid that keeps full attention in
//! one layer of every four and replaces the other three with a recurrent
//! linear-attention layer. The defining property is that the per-sequence
//! state is `num_kv_heads × head_dim × head_dim` floats — it does **not** grow
//! with the number of tokens.
//!
//! # Recurrence
//!
//! For one KV head with key/value width `d`, state `S` is a `d × d` matrix
//! (initialised to zero). For token `t`:
//!
//! ```text
//! alpha = sigmoid(gate[t, 0])                  // forget / decay
//! beta  = sigmoid(gate[t, 1])                  // write strength
//! pred  = Sᵀ k_t                               // what the state already holds
//! res   = v_t - pred                           // delta-rule correction
//! S     = alpha * S + beta * k_t resᵀ          // rank-one update
//! o_t   = Sᵀ q_t                               // causal output (includes t)
//! ```
//!
//! Every query head in a group reads the same state for its KV head (GQA).
//! The forward pass is a per-token loop; the cache keeps every state so the
//! backward pass can be the exact adjoint of that loop. This cache is training
//! activation memory, not inference state: inference keeps one `d × d` state
//! per KV head and nothing per token.
//!
//! The implementation is f32 CPU only. A GPU kernel and chunked (sub-quadratic
//! activation) training are not implemented.

use serde::{Deserialize, Serialize};

/// Which attention mechanism a layer uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttentionKind {
    /// Causal softmax attention with a KV cache that grows with sequence
    /// length. This is the original behaviour.
    Full,
    /// Gated linear attention with a constant-size state.
    Linear,
}

impl Default for AttentionKind {
    fn default() -> Self {
        Self::Full
    }
}

/// Model-wide arrangement of full and linear attention layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttentionPattern {
    /// Every layer is full attention. This is the default so an existing
    /// checkpoint keeps its exact architecture and logits.
    Full,
    /// Three linear-attention layers followed by one full-attention layer,
    /// repeating: layers 0,1,2 linear, 3 full, 4,5,6 linear, 7 full, ...
    Hybrid3To1,
}

impl Default for AttentionPattern {
    fn default() -> Self {
        Self::Full
    }
}

impl AttentionPattern {
    /// Kind of one stored layer index (zero based).
    pub fn kind(self, layer: usize) -> AttentionKind {
        match self {
            Self::Full => AttentionKind::Full,
            Self::Hybrid3To1 => {
                if (layer + 1) % 4 == 0 {
                    AttentionKind::Full
                } else {
                    AttentionKind::Linear
                }
            }
        }
    }

    pub fn is_linear(self, layer: usize) -> bool {
        self.kind(layer) == AttentionKind::Linear
    }

    /// Number of linear-attention layers in a model with `num_layers` stored
    /// layers.
    pub fn linear_layer_count(self, num_layers: usize) -> usize {
        (0..num_layers).filter(|&l| self.is_linear(l)).count()
    }

    /// Human-readable name used in refusal messages.
    pub fn name(self) -> &'static str {
        match self {
            Self::Full => "full_attention",
            Self::Hybrid3To1 => "hybrid_3_to_1_linear_attention",
        }
    }

    /// Stable on-disk code.
    pub fn code(self) -> u32 {
        match self {
            Self::Full => 0,
            Self::Hybrid3To1 => 1,
        }
    }

    /// Parse a stable on-disk code. Unknown codes are a hard error: silently
    /// falling back to full attention would reinterpret the weights.
    pub fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Full),
            1 => Some(Self::Hybrid3To1),
            _ => None,
        }
    }
}

/// Number of f32 values in one KV head's state.
pub fn state_len_kv_head(head_dim: usize) -> usize {
    head_dim * head_dim
}

/// Bytes of the constant state for one layer.
pub fn state_bytes_per_layer(num_kv_heads: usize, head_dim: usize) -> usize {
    num_kv_heads * state_len_kv_head(head_dim) * std::mem::size_of::<f32>()
}

/// Everything the backward pass needs from one linear-attention forward.
#[derive(Debug, Clone)]
pub struct LinearAttentionCache {
    pub seq: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Gate pre-activations: `[seq, 2 * num_kv_heads]` (`alpha`, then `beta`).
    pub gate_pre: Vec<f32>,
    /// State before every token, then the final state:
    /// `[(seq + 1) * num_kv_heads * head_dim * head_dim]`.
    pub states: Vec<f32>,
}

impl LinearAttentionCache {
    /// Final state, laid out `[num_kv_heads, head_dim, head_dim]`.
    pub fn final_state(&self) -> &[f32] {
        let per_step = self.num_kv_heads * self.head_dim * self.head_dim;
        &self.states[self.seq * per_step..]
    }

    /// State bytes a running layer of this shape holds. It does not depend on
    /// `seq`; the per-token copies in `states` are training activations.
    pub fn running_state_bytes(&self) -> usize {
        state_bytes_per_layer(self.num_kv_heads, self.head_dim)
    }
}

/// Gradients of the layer inputs. The projection and norm gradients are
/// computed by the caller.
#[derive(Debug, Clone)]
pub struct LinearAttentionGrads {
    pub dq: Vec<f32>,        // [seq, num_heads * head_dim]
    pub dk: Vec<f32>,        // [seq, num_kv_heads * head_dim]
    pub dv: Vec<f32>,        // [seq, num_kv_heads * head_dim]
    pub dgate_pre: Vec<f32>, // [seq, 2 * num_kv_heads]
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Forward recurrence over a whole sequence.
///
/// `q`, `k`, `v` are already projected and normalised (this function does not
/// apply RoPE: linear attention has no position-dependent rotation). `gate_pre`
/// is the raw projection output of width `2 * num_kv_heads`.
pub fn forward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate_pre: &[f32],
    seq: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> (Vec<f32>, LinearAttentionCache) {
    assert!(num_kv_heads > 0, "num_kv_heads must be > 0");
    assert!(
        num_heads % num_kv_heads == 0,
        "num_heads ({num_heads}) must be a multiple of num_kv_heads ({num_kv_heads})"
    );
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    assert_eq!(q.len(), seq * q_dim, "q must be [seq, num_heads*head_dim]");
    assert_eq!(
        k.len(),
        seq * kv_dim,
        "k must be [seq, num_kv_heads*head_dim]"
    );
    assert_eq!(
        v.len(),
        seq * kv_dim,
        "v must be [seq, num_kv_heads*head_dim]"
    );
    assert_eq!(
        gate_pre.len(),
        seq * 2 * num_kv_heads,
        "gate_pre must be [seq, 2*num_kv_heads]"
    );

    let heads_per_kv = num_heads / num_kv_heads;
    let state_len = head_dim * head_dim;
    let per_step = num_kv_heads * state_len;
    let mut states = vec![0.0f32; (seq + 1) * per_step];
    let mut out = vec![0.0f32; seq * q_dim];

    for kvh in 0..num_kv_heads {
        let mut state = vec![0.0f32; state_len];
        let base = kvh * state_len;
        states[base..base + state_len].copy_from_slice(&state);

        for t in 0..seq {
            let gate = &gate_pre[t * 2 * num_kv_heads..(t + 1) * 2 * num_kv_heads];
            let alpha = sigmoid(gate[2 * kvh]);
            let beta = sigmoid(gate[2 * kvh + 1]);

            let kt = &k[t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
            let vt = &v[t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];

            // Unit-normalise the key for the delta update. Without this the
            // transition is `alpha I - beta k k^T`, whose eigenvalue along k
            // is `alpha - beta ||k||^2`; with RMS-normalised keys `||k||^2`
            // is about `head_dim`, so a decay near 1 and a write near 1 make
            // the state grow instead of contract.
            let knorm2: f32 = kt.iter().map(|x| x * x).sum();
            let kinv = 1.0 / (knorm2 + 1e-12).sqrt();
            let khat: Vec<f32> = kt.iter().map(|x| x * kinv).collect();

            // pred[j] = sum_i state[i,j] * khat[i]
            let mut res = vec![0.0f32; head_dim];
            for j in 0..head_dim {
                let mut pred = 0.0f32;
                for i in 0..head_dim {
                    pred += state[i * head_dim + j] * khat[i];
                }
                res[j] = vt[j] - pred;
            }
            // state = alpha * state + beta * khat res^T
            for i in 0..head_dim {
                let ki = khat[i];
                for j in 0..head_dim {
                    state[i * head_dim + j] = alpha * state[i * head_dim + j] + beta * ki * res[j];
                }
            }

            // Save the state *after* token t: output and every later token use
            // it, so the backward adjoint starts from it.
            let dst = (t + 1) * per_step + base;
            states[dst..dst + state_len].copy_from_slice(&state);

            for qh in 0..heads_per_kv {
                let h = kvh * heads_per_kv + qh;
                let qt = &q[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                for j in 0..head_dim {
                    let mut acc = 0.0f32;
                    for i in 0..head_dim {
                        acc += state[i * head_dim + j] * qt[i];
                    }
                    out[t * q_dim + h * head_dim + j] = acc;
                }
            }
        }
    }

    (
        out,
        LinearAttentionCache {
            seq,
            num_heads,
            num_kv_heads,
            head_dim,
            gate_pre: gate_pre.to_vec(),
            states,
        },
    )
}

/// Exact adjoint of [`forward`]. `d_out` is `[seq, num_heads*head_dim]`.
pub fn backward(
    cache: &LinearAttentionCache,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    d_out: &[f32],
) -> LinearAttentionGrads {
    let seq = cache.seq;
    let num_heads = cache.num_heads;
    let num_kv_heads = cache.num_kv_heads;
    let head_dim = cache.head_dim;
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let heads_per_kv = num_heads / num_kv_heads;
    let state_len = head_dim * head_dim;
    let per_step = num_kv_heads * state_len;

    assert_eq!(q.len(), seq * q_dim);
    assert_eq!(k.len(), seq * kv_dim);
    assert_eq!(v.len(), seq * kv_dim);
    assert_eq!(d_out.len(), seq * q_dim);
    assert_eq!(cache.states.len(), (seq + 1) * per_step);

    let mut dq = vec![0.0f32; seq * q_dim];
    let mut dk = vec![0.0f32; seq * kv_dim];
    let mut dv = vec![0.0f32; seq * kv_dim];
    let mut dgate_pre = vec![0.0f32; seq * 2 * num_kv_heads];

    for kvh in 0..num_kv_heads {
        let base = kvh * state_len;
        // Gradient of the state *after* the current token.
        let mut dstate = vec![0.0f32; state_len];

        for t in (0..seq).rev() {
            let gate = &cache.gate_pre[t * 2 * num_kv_heads..(t + 1) * 2 * num_kv_heads];
            let alpha = sigmoid(gate[2 * kvh]);
            let beta = sigmoid(gate[2 * kvh + 1]);

            let kt = &k[t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
            let vt = &v[t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
            let knorm2: f32 = kt.iter().map(|x| x * x).sum();
            let kinv = 1.0 / (knorm2 + 1e-12).sqrt();
            let khat: Vec<f32> = kt.iter().map(|x| x * kinv).collect();
            let state_prev = &cache.states[t * per_step + base..t * per_step + base + state_len];
            let state_next =
                &cache.states[(t + 1) * per_step + base..(t + 1) * per_step + base + state_len];

            // Output contribution: o = state_next^T q, so
            //   dstate += q d_out^T, and dq_i = sum_j state_next[i,j] d_out_j.
            for qh in 0..heads_per_kv {
                let h = kvh * heads_per_kv + qh;
                let qt = &q[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                let dout = &d_out[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                let dq_head = &mut dq[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                for i in 0..head_dim {
                    let mut acc = 0.0f32;
                    for j in 0..head_dim {
                        acc += state_next[i * head_dim + j] * dout[j];
                        dstate[i * head_dim + j] += qt[i] * dout[j];
                    }
                    dq_head[i] = acc;
                }
            }

            // Recompute the residual of the forward step. This is cheap and
            // avoids a second per-token cache.
            let mut res = vec![0.0f32; head_dim];
            for j in 0..head_dim {
                let mut pred = 0.0f32;
                for i in 0..head_dim {
                    pred += state_prev[i * head_dim + j] * khat[i];
                }
                res[j] = vt[j] - pred;
            }

            // S_next = alpha S_prev + beta k res^T.
            let mut da = 0.0f32;
            let mut db = 0.0f32;
            for i in 0..head_dim {
                for j in 0..head_dim {
                    let ds = dstate[i * head_dim + j];
                    da += ds * state_prev[i * head_dim + j];
                    db += ds * khat[i] * res[j];
                }
            }

            // dres[j] = beta * sum_i dstate[i,j] k[i]
            let mut dres = vec![0.0f32; head_dim];
            for j in 0..head_dim {
                let mut acc = 0.0f32;
                for i in 0..head_dim {
                    acc += dstate[i * head_dim + j] * khat[i];
                }
                dres[j] = beta * acc;
            }

            // dk from the outer product and from pred = S_prev^T k.
            let dk_head = &mut dk[t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
            let dv_head = &mut dv[t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
            // Gradient with respect to khat, then project through the
            // L2 normalisation back to k.
            let mut dk_hat = vec![0.0f32; head_dim];
            for i in 0..head_dim {
                let mut outer = 0.0f32;
                for j in 0..head_dim {
                    outer += dstate[i * head_dim + j] * res[j];
                }
                let mut pred_part = 0.0f32;
                for j in 0..head_dim {
                    pred_part += dres[j] * state_prev[i * head_dim + j];
                }
                dk_hat[i] = beta * outer - pred_part;
            }
            let radial: f32 = khat.iter().zip(dk_hat.iter()).map(|(a, b)| a * b).sum();
            for i in 0..head_dim {
                dk_head[i] = (dk_hat[i] - khat[i] * radial) * kinv;
            }
            for j in 0..head_dim {
                dv_head[j] = dres[j];
            }

            // Gradient through sigmoid.
            let gate_grad = &mut dgate_pre[t * 2 * num_kv_heads..(t + 1) * 2 * num_kv_heads];
            gate_grad[2 * kvh] = da * alpha * (1.0 - alpha);
            gate_grad[2 * kvh + 1] = db * beta * (1.0 - beta);

            // dS_prev = alpha dS - k dres^T.
            for i in 0..head_dim {
                for j in 0..head_dim {
                    dstate[i * head_dim + j] = alpha * dstate[i * head_dim + j] - khat[i] * dres[j];
                }
            }
        }
    }

    LinearAttentionGrads {
        dq,
        dk,
        dv,
        dgate_pre,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(seed: u64, n: usize, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 40) as f32) / ((1u64 << 23) as f32) - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn linear_attention_state_is_constant_in_sequence_length() {
        let (nh, nkv, hd) = (2usize, 1usize, 4usize);
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let short = 128usize;
        let long = 4096usize;

        let q: Vec<f32> = det(1, short * q_dim, 0.3);
        let k: Vec<f32> = det(2, short * kv_dim, 0.3);
        let v: Vec<f32> = det(3, short * kv_dim, 0.3);
        let mut gate = det(4, short * 2 * nkv, 0.3);
        // Use an exactly unit forget gate so padding tokens cannot change the
        // state bit-for-bit when their key and value are zero.
        for t in 0..short {
            gate[t * 2] = 100.0;
            gate[t * 2 + 1] = 0.0;
        }

        let (_, cache_short) = forward(&q, &k, &v, &gate, short, nh, nkv, hd);

        // Pad with neutral tokens: k = v = 0, alpha = 1, so S is unchanged.
        let mut q_long = q.clone();
        q_long.resize(long * q_dim, 0.0);
        let mut k_long = k.clone();
        k_long.resize(long * kv_dim, 0.0);
        let mut v_long = v.clone();
        v_long.resize(long * kv_dim, 0.0);
        let mut gate_long = gate.clone();
        gate_long.resize(long * 2 * nkv, 0.0);
        for t in short..long {
            gate_long[t * 2] = 100.0;
            gate_long[t * 2 + 1] = 0.0;
        }
        let (_, cache_long) = forward(&q_long, &k_long, &v_long, &gate_long, long, nh, nkv, hd);

        assert_eq!(
            cache_short.running_state_bytes(),
            cache_long.running_state_bytes(),
            "the running state size must not depend on sequence length"
        );
        assert_eq!(
            cache_short.final_state().len(),
            cache_long.final_state().len()
        );
        let short_bytes: Vec<u8> = cache_short
            .final_state()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let long_bytes: Vec<u8> = cache_long
            .final_state()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            short_bytes, long_bytes,
            "4096 neutral tokens changed the state that 128 tokens produced"
        );
    }

    #[test]
    fn linear_attention_matches_the_reference_recurrence() {
        let (nh, nkv, hd, seq) = (4usize, 2usize, 3usize, 7usize);
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let q = det(11, seq * q_dim, 0.5);
        let k = det(12, seq * kv_dim, 0.5);
        let v = det(13, seq * kv_dim, 0.5);
        let gate = det(14, seq * 2 * nkv, 0.7);

        let (out, _) = forward(&q, &k, &v, &gate, seq, nh, nkv, hd);

        // Independent, naive per-token oracle in f64.
        let heads_per_kv = nh / nkv;
        let mut states = vec![vec![0.0f64; hd * hd]; nkv];
        let mut expected = vec![0.0f64; seq * q_dim];
        for t in 0..seq {
            for kvh in 0..nkv {
                let alpha = 1.0 / (1.0 + (-(gate[t * 2 * nkv + 2 * kvh] as f64)).exp());
                let beta = 1.0 / (1.0 + (-(gate[t * 2 * nkv + 2 * kvh + 1] as f64)).exp());
                let state = &mut states[kvh];
                let mut knorm2 = 0.0f64;
                for i in 0..hd {
                    let ki = k[t * kv_dim + kvh * hd + i] as f64;
                    knorm2 += ki * ki;
                }
                let kinv = 1.0 / (knorm2 + 1e-12).sqrt();
                let mut res = vec![0.0f64; hd];
                for j in 0..hd {
                    let mut pred = 0.0f64;
                    for i in 0..hd {
                        pred += state[i * hd + j] * k[t * kv_dim + kvh * hd + i] as f64 * kinv;
                    }
                    res[j] = v[t * kv_dim + kvh * hd + j] as f64 - pred;
                }
                for i in 0..hd {
                    for j in 0..hd {
                        state[i * hd + j] = alpha * state[i * hd + j]
                            + beta * k[t * kv_dim + kvh * hd + i] as f64 * kinv * res[j];
                    }
                }
                for qh in 0..heads_per_kv {
                    let h = kvh * heads_per_kv + qh;
                    for j in 0..hd {
                        let mut acc = 0.0f64;
                        for i in 0..hd {
                            acc += state[i * hd + j] * q[t * q_dim + h * hd + i] as f64;
                        }
                        expected[t * q_dim + h * hd + j] = acc;
                    }
                }
            }
        }

        let mut worst = 0.0f32;
        for (a, b) in out.iter().zip(expected.iter()) {
            worst = worst.max((*a - *b as f32).abs());
        }
        assert!(
            worst <= 1e-6,
            "forward differs from the reference recurrence by {worst}"
        );
    }

    #[test]
    fn linear_attention_is_causal() {
        let (nh, nkv, hd, seq) = (2usize, 1usize, 4usize, 6usize);
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let q = det(21, seq * q_dim, 0.5);
        let k = det(22, seq * kv_dim, 0.5);
        let v = det(23, seq * kv_dim, 0.5);
        let gate = det(24, seq * 2 * nkv, 0.7);
        let (base, _) = forward(&q, &k, &v, &gate, seq, nh, nkv, hd);

        let changed_token = 4usize;
        let mut q2 = q.clone();
        let mut k2 = k.clone();
        let mut v2 = v.clone();
        let mut gate2 = gate.clone();
        for d in 0..q_dim {
            q2[changed_token * q_dim + d] += 1.5;
        }
        for d in 0..kv_dim {
            k2[changed_token * kv_dim + d] -= 2.0;
            v2[changed_token * kv_dim + d] += 0.75;
        }
        for d in 0..2 * nkv {
            gate2[changed_token * 2 * nkv + d] += 1.0;
        }
        let (changed, _) = forward(&q2, &k2, &v2, &gate2, seq, nh, nkv, hd);

        for t in 0..changed_token {
            for d in 0..q_dim {
                let i = t * q_dim + d;
                assert_eq!(
                    base[i], changed[i],
                    "changing token {changed_token} changed output at {t}"
                );
            }
        }
        let mut differs = false;
        for d in 0..q_dim {
            if base[changed_token * q_dim + d] != changed[changed_token * q_dim + d] {
                differs = true;
            }
        }
        assert!(differs, "the changed token's own output should change");
    }

    /// Independent f64 oracle used by the finite-difference check so the
    /// numeric side is not limited by f32 forward rounding.
    #[allow(clippy::too_many_arguments)]
    fn reference_forward_f64(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        gate: &[f32],
        seq: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Vec<f64> {
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let heads_per_kv = num_heads / num_kv_heads;
        let mut states = vec![vec![0.0f64; head_dim * head_dim]; num_kv_heads];
        let mut out = vec![0.0f64; seq * q_dim];
        for t in 0..seq {
            for kvh in 0..num_kv_heads {
                let alpha = 1.0 / (1.0 + (-(gate[t * 2 * num_kv_heads + 2 * kvh] as f64)).exp());
                let beta = 1.0 / (1.0 + (-(gate[t * 2 * num_kv_heads + 2 * kvh + 1] as f64)).exp());
                let state = &mut states[kvh];
                let mut knorm2 = 0.0f64;
                for i in 0..head_dim {
                    let ki = k[t * kv_dim + kvh * head_dim + i] as f64;
                    knorm2 += ki * ki;
                }
                let kinv = 1.0 / (knorm2 + 1e-12).sqrt();
                let mut res = vec![0.0f64; head_dim];
                for j in 0..head_dim {
                    let mut pred = 0.0f64;
                    for i in 0..head_dim {
                        pred += state[i * head_dim + j]
                            * k[t * kv_dim + kvh * head_dim + i] as f64
                            * kinv;
                    }
                    res[j] = v[t * kv_dim + kvh * head_dim + j] as f64 - pred;
                }
                for i in 0..head_dim {
                    for j in 0..head_dim {
                        state[i * head_dim + j] = alpha * state[i * head_dim + j]
                            + beta * k[t * kv_dim + kvh * head_dim + i] as f64 * kinv * res[j];
                    }
                }
                for qh in 0..heads_per_kv {
                    let h = kvh * heads_per_kv + qh;
                    for j in 0..head_dim {
                        let mut acc = 0.0f64;
                        for i in 0..head_dim {
                            acc += state[i * head_dim + j] * q[t * q_dim + h * head_dim + i] as f64;
                        }
                        out[t * q_dim + h * head_dim + j] = acc;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn linear_attention_gradient_matches_finite_differences() {
        let (nh, nkv, hd, seq) = (2usize, 1usize, 2usize, 3usize);
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let q = det(31, seq * q_dim, 0.4);
        let k = det(32, seq * kv_dim, 0.4);
        let v = det(33, seq * kv_dim, 0.4);
        let gate = det(34, seq * 2 * nkv, 0.4);
        let d_out = det(35, seq * q_dim, 0.7);

        let (_, cache) = forward(&q, &k, &v, &gate, seq, nh, nkv, hd);
        let grads = backward(&cache, &q, &k, &v, &d_out);

        let eps = 1e-4f32;
        #[allow(clippy::too_many_arguments)]
        fn perturbed_loss(
            which: usize,
            index: usize,
            delta: f32,
            q: &[f32],
            k: &[f32],
            v: &[f32],
            gate: &[f32],
            d_out: &[f32],
            seq: usize,
            nh: usize,
            nkv: usize,
            hd: usize,
        ) -> f64 {
            let mut qq = q.to_vec();
            let mut kk = k.to_vec();
            let mut vv = v.to_vec();
            let mut gg = gate.to_vec();
            match which {
                0 => qq[index] += delta,
                1 => kk[index] += delta,
                2 => vv[index] += delta,
                _ => gg[index] += delta,
            }
            let out = reference_forward_f64(&qq, &kk, &vv, &gg, seq, nh, nkv, hd);
            out.iter()
                .zip(d_out.iter())
                .map(|(a, b)| a * *b as f64)
                .sum()
        }

        #[allow(clippy::too_many_arguments)]
        fn check_param(
            which: usize,
            len: usize,
            analytic: &[f32],
            name: &str,
            q: &[f32],
            k: &[f32],
            v: &[f32],
            gate: &[f32],
            d_out: &[f32],
            seq: usize,
            nh: usize,
            nkv: usize,
            hd: usize,
            eps: f32,
        ) {
            for idx in 0..len {
                let plus = perturbed_loss(which, idx, eps, q, k, v, gate, d_out, seq, nh, nkv, hd);
                let minus =
                    perturbed_loss(which, idx, -eps, q, k, v, gate, d_out, seq, nh, nkv, hd);
                let numeric = (plus - minus) / (2.0 * eps as f64);
                let analytic = analytic[idx] as f64;
                let abs = (analytic - numeric).abs();
                let rel = if numeric.abs() > 1e-12 {
                    abs / numeric.abs()
                } else {
                    abs
                };
                assert!(
                    rel <= 1e-3,
                    "{name}[{idx}]: analytic={analytic} numeric={numeric} rel={rel}"
                );
            }
        }

        check_param(
            0,
            q.len(),
            &grads.dq,
            "dq",
            &q,
            &k,
            &v,
            &gate,
            &d_out,
            seq,
            nh,
            nkv,
            hd,
            eps,
        );
        check_param(
            1,
            k.len(),
            &grads.dk,
            "dk",
            &q,
            &k,
            &v,
            &gate,
            &d_out,
            seq,
            nh,
            nkv,
            hd,
            eps,
        );
        check_param(
            2,
            v.len(),
            &grads.dv,
            "dv",
            &q,
            &k,
            &v,
            &gate,
            &d_out,
            seq,
            nh,
            nkv,
            hd,
            eps,
        );
        check_param(
            3,
            gate.len(),
            &grads.dgate_pre,
            "dgate_pre",
            &q,
            &k,
            &v,
            &gate,
            &d_out,
            seq,
            nh,
            nkv,
            hd,
            eps,
        );
    }

    #[test]
    fn hybrid_pattern_is_three_linear_then_one_full() {
        let pattern = AttentionPattern::Hybrid3To1;
        let kinds: Vec<bool> = (0..8).map(|l| pattern.is_linear(l)).collect();
        assert_eq!(
            kinds,
            vec![true, true, true, false, true, true, true, false]
        );
        assert_eq!(pattern.linear_layer_count(8), 6);
        assert_eq!(AttentionPattern::default(), AttentionPattern::Full);
        assert_eq!(AttentionPattern::default().linear_layer_count(8), 0);
    }
}
