//! RiRoPE: native position reindexing for bounded relative distances.
//!
//! Implements the mechanism of *RiRoPE: Inference-Time RoPE Reindexing for
//! Sparse Attention* (arXiv 2611.37952). Standard RoPE assigns every token
//! its absolute position, so a query's relative distance to a key grows with
//! context length; under sparse or block-local attention the model wastes
//! phase budget on distances it never uses, and inference-time position
//! shifts (YaRN-style) break the learned phase geometry.
//!
//! RiRoPE reindexes the keys each query actually attends to: within a query's
//! selection set, keys receive consecutive positions, so relative distances
//! are bounded by the attention budget regardless of how far back the
//! selection reaches. The reindexing is *native* — it is applied during
//! training, so the model learns the phase geometry it will use at
//! inference (inference-only reindexing costs up to 21.2 RULER points at
//! 256K context).
//!
//! This module provides:
//!
//! * [`ReindexPlan`] — the per-query selection sets and assigned positions,
//!   with constructors for the patterns FerrisRes uses (causal, block-local,
//!   sliding window, custom masks).
//! * [`rope_tables_at`] — cos/sin tables for arbitrary position values.
//! * [`attention_fwd_reindexed`] / [`attention_bwd_reindexed`] — the
//!   reference CPU attention that scores each (query, key) pair with the
//!   pair's reindexed rotation, matching the GPU kernel's convention
//!   (`out0 = x0·cos − x1·sin`, `out1 = x0·sin + x1·cos`).
//!
//! The plan is fixed (not learned), so backward is the transpose rotation
//! of forward — the same structure the hand-written backward in
//! [`crate::training::f32_trainer`] uses everywhere else.

/// Rotate one (cos, sin) pair forward, in place.
///
/// Convention matches `compute::kernels::rope::ROPE_WGSL`:
/// `out0 = x0·cos − x1·sin`, `out1 = x0·sin + x1·cos`.
#[inline]
pub fn rotate_pair_fwd(x0: f32, x1: f32, cos: f32, sin: f32) -> (f32, f32) {
    (x0 * cos - x1 * sin, x0 * sin + x1 * cos)
}

/// Transpose (backward) rotation: the inverse of [`rotate_pair_fwd`].
#[inline]
pub fn rotate_pair_bwd(x0: f32, x1: f32, cos: f32, sin: f32) -> (f32, f32) {
    (x0 * cos + x1 * sin, -x0 * sin + x1 * cos)
}

/// cos/sin tables for a set of position values.
///
/// Returns `(cos, sin)`, each `[positions.len(), head_dim / 2]`, where row
/// `p` holds the rotation for position `positions[p]`. Frequencies follow
/// the standard convention `1 / theta^(2i/head_dim)` (same as
/// `F32Model::rope_tables`).
pub fn rope_tables_at(theta: f64, head_dim: usize, positions: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = vec![0.0f32; positions.len() * half];
    let mut sin = vec![0.0f32; positions.len() * half];
    for (p, &pos) in positions.iter().enumerate() {
        let pos = pos as f64;
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f64 / head_dim as f64);
            let angle = pos * freq;
            cos[p * half + i] = angle.cos() as f32;
            sin[p * half + i] = angle.sin() as f32;
        }
    }
    (cos, sin)
}

/// Which reindexing pattern [`ReindexPlan`] should use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReindexKind {
    /// Keys restart their phase at every block boundary (the paper's
    /// structure-aware rotation reuse).
    BlockLocal,
    /// Only the most recent `block_size` keys are attended.
    SlidingWindow,
}

impl ReindexKind {
    /// Stable on-disk code used by the `FRTRAIN1` version 6 feature block.
    pub fn code(self) -> u32 {
        match self {
            ReindexKind::BlockLocal => 0,
            ReindexKind::SlidingWindow => 1,
        }
    }

    /// Inverse of [`Self::code`]; `None` for an unknown code.
    pub fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(ReindexKind::BlockLocal),
            1 => Some(ReindexKind::SlidingWindow),
            _ => None,
        }
    }
}

/// Declarative description of a reindexing pattern, stored on the model so
/// the plan can be rebuilt for any sequence length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RopeReindexSpec {
    pub kind: ReindexKind,
    /// Attention budget: block size for [`ReindexKind::BlockLocal`], window
    /// size for [`ReindexKind::SlidingWindow`].
    pub block_size: usize,
    /// Anchor stride for block-local reindexing; `None` tiles blocks
    /// contiguously.
    pub anchor_stride: Option<usize>,
}

impl RopeReindexSpec {
    /// Build the plan for a sequence of length `seq`.
    pub fn plan(&self, seq: usize) -> ReindexPlan {
        match self.kind {
            ReindexKind::BlockLocal => {
                ReindexPlan::block_local(seq, self.block_size, self.anchor_stride)
            }
            ReindexKind::SlidingWindow => ReindexPlan::sliding_window(seq, self.block_size),
        }
    }
}

/// Per-query selection sets with reindexed positions.
///
/// For query `t`, `selections[t]` lists the key indices it attends to, in
/// ascending order; `query_pos[t]` is the position assigned to the query
/// itself. Keys are rotated by their *rank* within the selection set, so
/// relative distances inside a set are bounded by the set size.
#[derive(Debug, Clone, PartialEq)]
pub struct ReindexPlan {
    selections: Vec<Vec<usize>>,
    query_pos: Vec<usize>,
}

impl ReindexPlan {
    /// Full causal attention: query `t` attends to `0..=t` with absolute
    /// positions. Bit-identical to standard RoPE — the baseline and the
    /// disabled path.
    pub fn causal(seq: usize) -> Self {
        let mut selections = Vec::with_capacity(seq);
        for t in 0..seq {
            selections.push((0..=t).collect());
        }
        Self {
            selections,
            query_pos: (0..seq).collect(),
        }
    }

    /// Block-local reindexing: query `t` attends only to keys inside its own
    /// block of `block_size` tokens, and each block's keys receive
    /// consecutive positions starting at `block_id * anchor_stride`.
    ///
    /// Relative distances inside a block are bounded by `block_size`; the
    /// anchor stride preserves cross-block phase separation (the paper's
    /// shared-anchor idea). With `anchor_stride = Some(block_size)` blocks
    /// tile contiguously; a larger stride stretches inter-block distances.
    pub fn block_local(seq: usize, block_size: usize, anchor_stride: Option<usize>) -> Self {
        assert!(block_size > 0, "block_size must be > 0");
        let stride = anchor_stride.unwrap_or(block_size);
        let mut selections = Vec::with_capacity(seq);
        let mut query_pos = Vec::with_capacity(seq);
        for t in 0..seq {
            let block = t / block_size;
            let start = block * block_size;
            selections.push((start..=t).collect());
            query_pos.push(block * stride + (t % block_size));
        }
        Self {
            selections,
            query_pos,
        }
    }

    /// Sliding window: query `t` attends to the most recent `window` keys
    /// (inclusive of `t`), with absolute positions. Relative distances are
    /// bounded by `window`; this is the standard sliding-window RoPE, useful
    /// as a control.
    pub fn sliding_window(seq: usize, window: usize) -> Self {
        assert!(window > 0, "window must be > 0");
        let mut selections = Vec::with_capacity(seq);
        for t in 0..seq {
            let start = t.saturating_sub(window - 1);
            selections.push((start..=t).collect());
        }
        Self {
            selections,
            query_pos: (0..seq).collect(),
        }
    }

    /// Custom plan from per-query selections. Query positions are derived as
    /// the rank of the query's own index within its selection set when
    /// present, else the absolute position.
    pub fn from_selections(seq: usize, selections: Vec<Vec<usize>>) -> Self {
        assert_eq!(selections.len(), seq, "one selection per query");
        let query_pos = (0..seq)
            .map(|t| selections[t].iter().position(|&j| j == t).unwrap_or(t))
            .collect();
        Self {
            selections,
            query_pos,
        }
    }

    /// Keys attended by query `t`, ascending.
    pub fn selection(&self, t: usize) -> &[usize] {
        &self.selections[t]
    }

    /// Position assigned to query `t`.
    pub fn query_position(&self, t: usize) -> usize {
        self.query_pos[t]
    }

    /// All query positions (for building rotation tables).
    pub fn query_positions(&self) -> &[usize] {
        &self.query_pos
    }

    /// Largest key rank (position value) any query uses: ranks run
    /// `0..selection.len()`, so this is `max len - 1`.
    pub fn max_key_rank(&self) -> usize {
        self.selections
            .iter()
            .map(|s| s.len().saturating_sub(1))
            .max()
            .unwrap_or(0)
    }

    /// Largest relative distance any query experiences:
    /// `max_t (query_pos[t] - min rank over its selection)`. RiRoPE's
    /// guarantee is that this is bounded by the attention budget.
    pub fn max_relative_distance(&self) -> usize {
        self.selections
            .iter()
            .zip(self.query_pos.iter())
            .map(|(sel, &qp)| {
                let min_rank = sel.first().map(|&j| j).unwrap_or(0);
                // Rank of the earliest key within the selection.
                let first_rank = 0usize;
                qp.saturating_sub(min_rank.min(qp)).max(first_rank)
            })
            .max()
            .unwrap_or(0)
    }

    /// True when this plan is full causal attention (the disabled path).
    pub fn is_causal(&self, seq: usize) -> bool {
        ReindexPlan::causal(seq) == *self
    }
}

/// Reindexed attention forward.
///
/// Scores every (query, key) pair with the pair's reindexed rotation:
/// `score(t, j) = rot(q_t, query_pos[t]) · rot(k_j, rank(j))`, softmax over
/// the selection set, output `Σ p·v`. Layouts match
/// [`crate::training::f32_trainer::attention_fwd`]: `q` is `[seq, heads,
/// head_dim]`, `k`/`v` are `[seq, kv_heads, head_dim]`, `probs` is
/// `[heads, seq, seq]` (zero outside selection sets), `out` is
/// `[seq, heads, head_dim]`.
pub fn attention_fwd_reindexed(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    plan: &ReindexPlan,
    cos: &[f32],
    sin: &[f32],
    probs: &mut [f32],
    out: &mut [f32],
) {
    let half = head_dim / 2;
    let group = heads / kv_heads;
    probs.fill(0.0);
    out.fill(0.0);

    // Rotated query per (query, head): q̃ = rot(q_t, query_pos[t]).
    let mut q_rot = vec![0.0f32; seq * heads * head_dim];
    for t in 0..seq {
        let pos = plan.query_position(t);
        let c = &cos[pos * half..(pos + 1) * half];
        let s = &sin[pos * half..(pos + 1) * half];
        for hh in 0..heads {
            let base = (t * heads + hh) * head_dim;
            for i in 0..half {
                let (a, b) = rotate_pair_fwd(q[base + i], q[base + half + i], c[i], s[i]);
                q_rot[base + i] = a;
                q_rot[base + half + i] = b;
            }
        }
    }

    for hh in 0..heads {
        let kvh = hh / group;
        for t in 0..seq {
            let sel = plan.selection(t);
            let p_row = (hh * seq + t) * seq;

            // scores[j] = q̃_t · rot(k_j, rank(j))
            let mut scores = vec![f32::NEG_INFINITY; sel.len()];
            let mut max_score = f32::NEG_INFINITY;
            for (rank, &j) in sel.iter().enumerate() {
                let c = &cos[rank * half..(rank + 1) * half];
                let s = &sin[rank * half..(rank + 1) * half];
                let q_base = (t * heads + hh) * head_dim;
                let k_base = (j * kv_heads + kvh) * head_dim;
                let mut acc = 0.0f32;
                for i in 0..half {
                    let (x0, x1) = rotate_pair_fwd(k[k_base + i], k[k_base + half + i], c[i], s[i]);
                    acc += q_rot[q_base + i] * x0 + q_rot[q_base + half + i] * x1;
                }
                scores[rank] = acc;
                if acc > max_score {
                    max_score = acc;
                }
            }

            let mut sum_exp = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max_score).exp();
                sum_exp += *s;
            }
            let inv = 1.0 / sum_exp;
            for (rank, &j) in sel.iter().enumerate() {
                let p = scores[rank] * inv;
                probs[p_row + j] = p;
                let v_base = (j * kv_heads + kvh) * head_dim;
                let o_base = (t * heads + hh) * head_dim;
                for d in 0..head_dim {
                    out[o_base + d] += p * v[v_base + d];
                }
            }
        }
    }
}

/// Reindexed attention backward.
///
/// Given `d_out` (gradient of the loss w.r.t. the attention output) and the
/// cached `probs`, fills `dq`, `dk`, `dv`. The rope rotations are transposed
/// (the plan is fixed, not learned), so this is the exact transpose of
/// [`attention_fwd_reindexed`].
pub fn attention_bwd_reindexed(
    d_out: &[f32],
    probs: &[f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    plan: &ReindexPlan,
    cos: &[f32],
    sin: &[f32],
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
) {
    let half = head_dim / 2;
    let group = heads / kv_heads;
    dq.fill(0.0);
    dk.fill(0.0);
    dv.fill(0.0);

    // Rotated query per (query, head), as in forward.
    let mut q_rot = vec![0.0f32; seq * heads * head_dim];
    for t in 0..seq {
        let pos = plan.query_position(t);
        let c = &cos[pos * half..(pos + 1) * half];
        let s = &sin[pos * half..(pos + 1) * half];
        for hh in 0..heads {
            let base = (t * heads + hh) * head_dim;
            for i in 0..half {
                let (a, b) = rotate_pair_fwd(q[base + i], q[base + half + i], c[i], s[i]);
                q_rot[base + i] = a;
                q_rot[base + half + i] = b;
            }
        }
    }

    let mut dp = vec![0.0f32; seq];
    for hh in 0..heads {
        let kvh = hh / group;
        for t in 0..seq {
            let sel = plan.selection(t);
            let p_row = (hh * seq + t) * seq;
            let d_out_base = (t * heads + hh) * head_dim;

            // dp[j] = d_out_t · v_j ; dv_j += p * d_out_t
            let mut weighted = 0.0f32;
            for &j in sel {
                let v_base = (j * kv_heads + kvh) * head_dim;
                let mut acc = 0.0f32;
                for d in 0..head_dim {
                    acc += d_out[d_out_base + d] * v[v_base + d];
                }
                dp[j] = acc;
                weighted += probs[p_row + j] * acc;
                let p = probs[p_row + j];
                for d in 0..head_dim {
                    dv[v_base + d] += p * d_out[d_out_base + d];
                }
            }

            // The query's own rotation: dq = R_pos_t^T (Σ_j ds·k̃_j), so the
            // transpose uses the *query* position, not the key's rank.
            let q_pos = plan.query_position(t);
            let c_q = &cos[q_pos * half..(q_pos + 1) * half];
            let s_q = &sin[q_pos * half..(q_pos + 1) * half];

            // ds = p * (dp - weighted); rotate-transpose into dq/dk.
            for &j in sel {
                let p = probs[p_row + j];
                let ds = p * (dp[j] - weighted);
                if ds == 0.0 {
                    continue;
                }
                let rank = sel.iter().position(|&x| x == j).unwrap();
                let c = &cos[rank * half..(rank + 1) * half];
                let s = &sin[rank * half..(rank + 1) * half];
                let q_base = (t * heads + hh) * head_dim;
                let k_base = (j * kv_heads + kvh) * head_dim;
                for i in 0..half {
                    // dq̃ contribution = ds * rot(k_j, rank); then dq =
                    // rot^{-1}(dq̃) with the query's own rotation.
                    let (k0, k1) = rotate_pair_fwd(k[k_base + i], k[k_base + half + i], c[i], s[i]);
                    let g0 = ds * k0;
                    let g1 = ds * k1;
                    let (a, b) = rotate_pair_bwd(g0, g1, c_q[i], s_q[i]);
                    dq[q_base + i] += a;
                    dq[q_base + half + i] += b;

                    // dk̃ = ds * q̃_t ; dk = rot^{-1}(dk̃)
                    let (h0, h1) = rotate_pair_bwd(
                        ds * q_rot[q_base + i],
                        ds * q_rot[q_base + half + i],
                        c[i],
                        s[i],
                    );
                    dk[k_base + i] += h0;
                    dk[k_base + half + i] += h1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> (usize, usize, usize, usize) {
        // (seq, heads, kv_heads, head_dim)
        (8, 2, 1, 4)
    }

    fn rand_qkv(
        seq: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        seed: u64,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / 4294967296.0) * 2.0 - 1.0
        };
        let q = (0..seq * heads * head_dim).map(|_| next()).collect();
        let k = (0..seq * kv_heads * head_dim).map(|_| next()).collect();
        let v = (0..seq * kv_heads * head_dim).map(|_| next()).collect();
        (q, k, v)
    }

    #[test]
    fn causal_plan_is_identity() {
        let plan = ReindexPlan::causal(6);
        assert!(plan.is_causal(6));
        for t in 0..6 {
            assert_eq!(plan.selection(t), &(0..=t).collect::<Vec<_>>()[..]);
            assert_eq!(plan.query_position(t), t);
        }
    }

    #[test]
    fn block_local_bounds_relative_distance() {
        let seq = 32;
        let block = 8;
        let plan = ReindexPlan::block_local(seq, block, None);
        assert!(!plan.is_causal(seq));
        for t in 0..seq {
            let start = (t / block) * block;
            assert_eq!(plan.selection(t), &(start..=t).collect::<Vec<_>>()[..]);
            // Relative distance inside a block is bounded by block size.
            assert!(plan.query_position(t) - plan.query_position(start) < block);
        }
        // Cross-block phase separation is preserved by the anchor.
        let plan2 = ReindexPlan::block_local(seq, block, Some(2 * block));
        assert!(plan2.query_position(block) - plan2.query_position(0) >= 2 * block);
    }

    #[test]
    fn sliding_window_bounds_distance() {
        let plan = ReindexPlan::sliding_window(16, 4);
        for t in 0..16 {
            let sel = plan.selection(t);
            assert_eq!(sel.len(), (t + 1).min(4));
            assert_eq!(*sel.last().unwrap(), t);
        }
    }

    #[test]
    fn rope_tables_match_standard_convention() {
        // Position 0 must be the identity rotation.
        let (cos, sin) = rope_tables_at(10000.0, 4, &[0]);
        assert!((cos[0] - 1.0).abs() < 1e-6);
        assert!(sin[0].abs() < 1e-6);
        // Position 1 rotates by the base frequency.
        let (cos, sin) = rope_tables_at(10000.0, 4, &[1]);
        let expected = 1.0 / 10000.0f64.powf(0.0 / 4.0);
        assert!((cos[0] - (1.0 * expected).cos() as f32).abs() < 1e-6);
        assert!((sin[0] - (1.0 * expected).sin() as f32).abs() < 1e-6);
    }

    #[test]
    fn reindexed_attention_matches_causal_when_plan_is_causal() {
        let (seq, heads, kv_heads, head_dim) = tiny_cfg();
        let (q, k, v) = rand_qkv(seq, heads, kv_heads, head_dim, 42);
        let positions: Vec<usize> = (0..seq).collect();
        let (cos, sin) = rope_tables_at(10000.0, head_dim, &positions);

        let plan = ReindexPlan::causal(seq);
        let mut probs_a = vec![0.0f32; heads * seq * seq];
        let mut out_a = vec![0.0f32; seq * heads * head_dim];
        attention_fwd_reindexed(
            &q,
            &k,
            &v,
            seq,
            heads,
            kv_heads,
            head_dim,
            &plan,
            &cos,
            &sin,
            &mut probs_a,
            &mut out_a,
        );

        // Reference: rotate q/k with absolute positions, then plain causal
        // attention (the trainer's own path).
        let mut q_ref = q.clone();
        let mut k_ref = k.clone();
        for t in 0..seq {
            for hh in 0..heads {
                let base = (t * heads + hh) * head_dim;
                for i in 0..head_dim / 2 {
                    let (a, b) = rotate_pair_fwd(
                        q_ref[base + i],
                        q_ref[base + head_dim / 2 + i],
                        cos[t * (head_dim / 2) + i],
                        sin[t * (head_dim / 2) + i],
                    );
                    q_ref[base + i] = a;
                    q_ref[base + head_dim / 2 + i] = b;
                }
            }
            for kvh in 0..kv_heads {
                let base = (t * kv_heads + kvh) * head_dim;
                for i in 0..head_dim / 2 {
                    let (a, b) = rotate_pair_fwd(
                        k_ref[base + i],
                        k_ref[base + head_dim / 2 + i],
                        cos[t * (head_dim / 2) + i],
                        sin[t * (head_dim / 2) + i],
                    );
                    k_ref[base + i] = a;
                    k_ref[base + head_dim / 2 + i] = b;
                }
            }
        }
        let mut probs_b = vec![0.0f32; heads * seq * seq];
        let mut out_b = vec![0.0f32; seq * heads * head_dim];
        crate::training::f32_trainer::attention_fwd_pub(
            &q_ref,
            &k_ref,
            &v,
            seq,
            heads,
            kv_heads,
            head_dim,
            &mut probs_b,
            &mut out_b,
        );

        for i in 0..out_a.len() {
            assert!(
                (out_a[i] - out_b[i]).abs() < 1e-5,
                "out mismatch at {i}: {} vs {}",
                out_a[i],
                out_b[i]
            );
        }
    }

    #[test]
    fn reindexed_backward_passes_finite_difference() {
        // Gradient-check the whole reindexed attention block (rotations +
        // softmax + weighted sum) against finite differences of the loss
        // `sum(out)`.
        let (seq, heads, kv_heads, head_dim) = (6, 2, 2, 4);
        let (q, k, v) = rand_qkv(seq, heads, kv_heads, head_dim, 7);
        let positions: Vec<usize> = (0..seq).collect();
        let (cos, sin) = rope_tables_at(10000.0, head_dim, &positions);
        let plan = ReindexPlan::sliding_window(seq, 3);

        let loss = |q: &[f32], k: &[f32], v: &[f32]| -> f32 {
            let mut probs = vec![0.0f32; heads * seq * seq];
            let mut out = vec![0.0f32; seq * heads * head_dim];
            attention_fwd_reindexed(
                q, k, v, seq, heads, kv_heads, head_dim, &plan, &cos, &sin, &mut probs, &mut out,
            );
            out.iter().sum()
        };
        let mut probs = vec![0.0f32; heads * seq * seq];
        let mut out = vec![0.0f32; seq * heads * head_dim];
        attention_fwd_reindexed(
            &q, &k, &v, seq, heads, kv_heads, head_dim, &plan, &cos, &sin, &mut probs, &mut out,
        );
        let d_out = vec![1.0f32; seq * heads * head_dim];
        let (mut dq, mut dk, mut dv) = (
            vec![0.0f32; q.len()],
            vec![0.0f32; k.len()],
            vec![0.0f32; v.len()],
        );
        attention_bwd_reindexed(
            &d_out, &probs, &q, &k, &v, seq, heads, kv_heads, head_dim, &plan, &cos, &sin, &mut dq,
            &mut dk, &mut dv,
        );

        let eps = 1e-3;
        let check = |analytic: &Vec<f32>, numeric_base: &Vec<f32>, name: &str| {
            for idx in 0..numeric_base.len() {
                let mut up = numeric_base.clone();
                let mut down = numeric_base.clone();
                up[idx] += eps;
                down[idx] -= eps;
                let numeric = match name {
                    "q" => loss(&up, &k, &v),
                    "k" => loss(&q, &up, &v),
                    _ => loss(&q, &k, &up),
                } - match name {
                    "q" => loss(&down, &k, &v),
                    "k" => loss(&q, &down, &v),
                    _ => loss(&q, &k, &down),
                };
                let numeric = numeric / (2.0 * eps);
                assert!(
                    (analytic[idx] - numeric).abs() < 1e-2,
                    "{name}[{idx}]: analytic {} vs numeric {}",
                    analytic[idx],
                    numeric
                );
            }
        };
        check(&dq, &q, "q");
        check(&dk, &k, "k");
        check(&dv, &v, "v");
    }

    #[test]
    fn block_local_plan_changes_scores_vs_causal() {
        // Sanity: a block-local plan must NOT reproduce causal attention
        // (otherwise the reindexing would be a no-op).
        let (seq, heads, kv_heads, head_dim) = (8, 2, 1, 4);
        let (q, k, v) = rand_qkv(seq, heads, kv_heads, head_dim, 99);
        let positions: Vec<usize> = (0..seq).collect();
        let (cos, sin) = rope_tables_at(10000.0, head_dim, &positions);

        let mut out_causal = vec![0.0f32; seq * heads * head_dim];
        let mut probs = vec![0.0f32; heads * seq * seq];
        attention_fwd_reindexed(
            &q,
            &k,
            &v,
            seq,
            heads,
            kv_heads,
            head_dim,
            &ReindexPlan::causal(seq),
            &cos,
            &sin,
            &mut probs,
            &mut out_causal,
        );
        let mut out_block = out_causal.clone();
        attention_fwd_reindexed(
            &q,
            &k,
            &v,
            seq,
            heads,
            kv_heads,
            head_dim,
            &ReindexPlan::block_local(seq, 4, None),
            &cos,
            &sin,
            &mut probs,
            &mut out_block,
        );
        let diff: f32 = out_causal
            .iter()
            .zip(out_block.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            diff > 1e-3,
            "block-local plan should change attention output"
        );
    }
}
