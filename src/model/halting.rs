//! Adaptive-depth halting for the looped CPU model.
//!
//! A looped transformer applies the same stored layer stack several times
//! ("visits"). Not every token needs every visit, so each token can decide for
//! itself when it has had enough: a small linear head emits a halting
//! probability `p_v` after visit `v`, the ACT rule turns the probabilities into
//! per-visit weights that sum to 1, and the token's hidden state becomes the
//! weighted blend of the visit outputs. The expected number of visits is the
//! ponder cost that trains the head (Graves, 2016; cf. LoopExit,
//! arXiv:2612.17080).
//!
//! # ACT weights
//!
//! With halting probabilities `p_0 .. p_{n-1}` and `q_k = 1 - p_k`, the weight
//! of visit `k < n-1` is `w_k = p_k * prod_{j<k} q_j`, and the last allowed
//! visit takes the remainder `w_{n-1} = 1 - sum_{k<n-1} w_k`. The weights are
//! therefore a probability distribution over visits for every input, and
//! `sum_k w_k = 1` exactly by construction.
//!
//! # Ponder loss
//!
//! The expected number of visits is `E = sum_k (k + 1) w_k`. The ponder loss is
//! `E` when no target is given, or `0.5 * (E - target)^2` when one is: the
//! first is the plain compute penalty, the second pulls the expected depth
//! toward a supervised target.
//!
//! Because the last weight is a remainder, `E` can be written without it:
//!
//! ```text
//! E = n - sum_{k=0}^{n-2} (n - 1 - k) w_k .
//! ```
//!
//! Differentiating with respect to a probability `p_m`, `m < n-1` (only
//! `w_k` for `k >= m` depends on it, and `dw_k/dp_m = -w_k / q_m` for `k > m`):
//!
//! ```text
//! dE/dp_m = -(n - 1 - m) S_m + (1 / q_m) sum_{k>m}^{n-2} (n - 1 - k) w_k
//!         = S_m * (D_m - (n - 1 - m)),
//! ```
//!
//! where `S_m = prod_{j<m} q_j` and `D_m = sum_{k>m} (n - 1 - k) p_k
//! prod_{m<j<k} q_j`. `D_m` has the backward recursion
//! `D_m = (n - 2 - m) p_{m+1} + q_{m+1} D_{m+1}` with `D_{n-2} = 0`, so the
//! whole gradient is one forward pass for `S_m` and one backward pass for
//! `D_m`. The expression is evaluated as written (never `C_m / q_m`), so it
//! stays finite when a probability reaches 1. The gradient with respect to the
//! remainder visit is zero: its weight does not depend on its probability.
//!
//! # Cached inference
//!
//! Cached prefill and decode run one visit across the whole sequence at a
//! time, so they carry a [`CachedHaltingState`] per position: unassigned
//! halting mass, a halted flag, the ACT weights and the expected visits. A
//! visit is skipped only when every position (prefill) or the new position
//! (decode) has halted, and only when later visits reuse the first visit's KV
//! slots (`KvSharing::FirstVisitShared`) with no local window: a skipped visit
//! then writes nothing a later decode step reads, and a halted position's KV
//! already exists in the first visit's slot.

use serde::{Deserialize, Serialize};

/// Configuration for adaptive-depth halting on a looped model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HaltingConfig {
    /// Hard cap on the number of visits when halting is enabled. `0` means no
    /// extra cap: the model's own `visits` is the limit.
    #[serde(default)]
    pub max_visits: usize,
    /// Halt once the cumulative halting mass reaches this value.
    #[serde(default = "default_threshold")]
    pub threshold: f32,
    /// Scale of the ponder (expected-visits) penalty.
    #[serde(default = "default_ponder_weight")]
    pub ponder_weight: f32,
    /// Never halt before this many visits have run.
    ///
    /// Two, not one, by default. On a looped language model a halting head
    /// trained only with a ponder penalty and the end-task loss collapses to a
    /// single visit (ACT and PonderNet both do in RecurTrace, arXiv:2609.03379,
    /// which has to fall back on oracle supervision). `min_visits = 1` is that
    /// failure mode; `2` is the blunt floor that stops a head from learning it
    /// before any supervision exists. Models with `visits == 1` are unaffected
    /// because [`Self::normalized`] clamps this into `1..=max_visits`.
    ///
    /// Serde uses this as the default too, so a checkpoint written before the
    /// field existed loads as `2` as well.
    #[serde(default = "default_min_visits")]
    pub min_visits: usize,
}

fn default_threshold() -> f32 {
    0.9
}

fn default_ponder_weight() -> f32 {
    0.01
}

/// Default floor on visits before a position may halt. Two: see
/// [`HaltingConfig::min_visits`] for why one is the collapse setting.
fn default_min_visits() -> usize {
    2
}

impl Default for HaltingConfig {
    fn default() -> Self {
        Self {
            max_visits: 0,
            threshold: default_threshold(),
            ponder_weight: default_ponder_weight(),
            min_visits: default_min_visits(),
        }
    }
}

impl HaltingConfig {
    /// Number of visits to consider for a model that can run `visits` of them.
    pub fn effective_max_visits(&self, visits: usize) -> usize {
        let visits = visits.max(1);
        if self.max_visits == 0 {
            visits
        } else {
            visits.min(self.max_visits)
        }
    }

    /// Clamp the threshold into `(0, 1]` and `min_visits` into `1..=max`.
    pub fn normalized(&self, max_visits: usize) -> (f32, usize) {
        let threshold = if self.threshold.is_finite() {
            self.threshold.clamp(f32::MIN_POSITIVE, 1.0)
        } else {
            default_threshold()
        };
        let min_visits = self.min_visits.clamp(1, max_visits.max(1));
        (threshold, min_visits)
    }
}

/// The halting statistics collected while a forward pass ran.
///
/// `weights[t]` is the halting weight of each visit for token `t`; each row
/// sums to 1 (visits that never ran have weight 0). `expected_visits[t]` is
/// `sum_v (v + 1) * weights[t][v]`, the ponder cost of that token.
#[derive(Clone, Debug, Default)]
pub struct HaltingOutput {
    pub weights: Vec<Vec<f32>>,
    pub expected_visits: Vec<f32>,
}

/// A one-layer halting head: `p = sigmoid(weight · hidden + bias)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HaltingHead {
    /// Projection over the hidden state.
    pub weight: Vec<f32>,
    pub bias: f32,
}

impl HaltingHead {
    /// Deterministic pseudo-random head, so tests and seeded runs reproduce.
    pub fn new_random(hidden: usize, seed: u64) -> Self {
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32) / ((1u64 << 23) as f32) - 1.0
        };
        Self {
            weight: (0..hidden).map(|_| next() * 0.1).collect(),
            bias: 0.0,
        }
    }

    /// Halting probability `sigmoid(w · h + b)`.
    ///
    /// A hidden state shorter than the weight vector contributes only its
    /// first `len` entries; a longer one ignores the tail. The forward path
    /// always passes exactly `hidden_dim` values.
    pub fn probability(&self, hidden_state: &[f32]) -> f32 {
        let n = self.weight.len().min(hidden_state.len());
        let mut logit = self.bias;
        for i in 0..n {
            logit += self.weight[i] * hidden_state[i];
        }
        sigmoid(logit)
    }

    /// Backpropagate a scalar `dL/dp` through the sigmoid.
    ///
    /// Returns `(dL/dweight, dL/dbias)`. Gradients from several tokens or
    /// visits accumulate by summing the returned values; the caller applies
    /// the optimizer step.
    pub fn backward(&self, hidden_state: &[f32], dp: f32) -> (Vec<f32>, f32) {
        let p = self.probability(hidden_state);
        // dp/dlogit = p * (1 - p).
        let d_logit = dp * p * (1.0 - p);
        let mut d_weight = vec![0.0f32; self.weight.len()];
        for (i, grad) in d_weight.iter_mut().enumerate() {
            *grad = d_logit * hidden_state.get(i).copied().unwrap_or(0.0);
        }
        (d_weight, d_logit)
    }
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// ACT halting weights for one token.
///
/// Visit `k < n-1` gets `p_k * prod_{j<k} (1 - p_j)`; the last visit takes the
/// remainder so the weights always sum to 1. Probabilities are clamped to
/// `[0, 1]`. An empty input gives an empty result.
pub fn cumulative_halt(probs: &[f32]) -> Vec<f32> {
    let n = probs.len();
    let mut weights = Vec::with_capacity(n);
    let mut remaining = 1.0f32;
    for (k, &p) in probs.iter().enumerate() {
        if k + 1 == n {
            // The last allowed visit takes whatever mass is left.
            weights.push(remaining);
        } else {
            let w = p.clamp(0.0, 1.0) * remaining;
            weights.push(w);
            remaining -= w;
        }
    }
    weights
}

/// One ACT step for a token that may halt at this visit.
///
/// `remaining` is the halting mass still unassigned before this visit. When
/// `halt_now` is set the visit takes all of it; otherwise it takes
/// `p * remaining` and `remaining * (1 - p)` is carried forward.
/// Returns `(weight, remaining_after)`.
pub fn halt_step(p: f32, remaining: f32, halt_now: bool) -> (f32, f32) {
    if halt_now {
        (remaining, 0.0)
    } else {
        let p = p.clamp(0.0, 1.0);
        (p * remaining, remaining * (1.0 - p))
    }
}

/// Expected number of visits under a set of ACT weights.
pub fn expected_visits(weights: &[f32]) -> f32 {
    weights
        .iter()
        .enumerate()
        .map(|(k, &w)| (k + 1) as f32 * w)
        .sum()
}

/// One ACT step for a position that may halt at this visit.
///
/// `remaining` is the unassigned halting mass before the visit, `visit` is the
/// zero-based visit index and `last_visit` says this is the final allowed one.
/// A position halts once `min_visits` have run and the mass completed by this
/// visit (`1 - remaining * (1 - p)`) reaches `threshold`; the last visit always
/// halts so the weights sum to one. Returns `(weight, remaining_after,
/// halted)`, exactly the state the cached paths persist per position.
pub fn halt_visit(
    p: f32,
    remaining: f32,
    visit: usize,
    last_visit: bool,
    min_visits: usize,
    threshold: f32,
) -> (f32, f32, bool) {
    let p = p.clamp(0.0, 1.0);
    let cumulative = 1.0 - remaining * (1.0 - p);
    let halt_now = last_visit || (visit + 1 >= min_visits && cumulative >= threshold);
    let (w, left) = halt_step(p, remaining, halt_now);
    (w, left, halt_now)
}

/// Refuse a cached adaptive-depth configuration whose skipped visits would
/// leave KV state that later decode steps read.
///
/// Skipping a visit is KV-consistent only when every visit reads the first
/// visit's KV slots (`first_visit_shared`) and no visit keeps a private ring
/// (`local_window == 0`): a skipped visit then writes nothing that a later
/// step could read. Both cached paths call this before running.
pub fn validate_cached_halting(
    first_visit_shared: bool,
    local_window: usize,
    path: &str,
) -> crate::error::Result<()> {
    if !first_visit_shared {
        return Err(crate::error::FerrisResError::Unsupported(format!(
            "{path}: adaptive halting in the cached path requires kv_sharing=first_visit_shared \
             (with per_visit sharing a skipped visit would leave KV slots that later decode \
             steps read)"
        )));
    }
    if local_window != 0 {
        return Err(crate::error::FerrisResError::Unsupported(format!(
            "{path}: adaptive halting in the cached path requires local_window=0 (a skipped \
             visit's ring slots are read by later decode steps); got local_window={local_window}"
        )));
    }
    Ok(())
}

/// Per-position ACT state carried across cached prefill and decode steps.
///
/// The cached paths run one visit across the whole sequence at a time, so a
/// token's halting decision has to be remembered between visits and between
/// decode steps. `weights[t]` is padded to the visit budget; a position that
/// has halted keeps its row and takes no further visits. Its KV already exists
/// in the first visit's shared slot, so later tokens attending to it are
/// unaffected.
#[derive(Clone, Debug, Default)]
pub struct CachedHaltingState {
    /// Unassigned halting mass per position.
    pub remaining: Vec<f32>,
    /// Whether each position has taken its final visit.
    pub halted: Vec<bool>,
    /// ACT weight per position and visit (`weights[t][v]`).
    pub weights: Vec<Vec<f32>>,
    /// Expected number of visits per position.
    pub expected_visits: Vec<f32>,
}

impl CachedHaltingState {
    /// State for `seq` fresh positions with a visit budget of `max_visits`.
    pub fn new(seq: usize, max_visits: usize) -> Self {
        Self {
            remaining: vec![1.0; seq],
            halted: vec![false; seq],
            weights: vec![vec![0.0; max_visits]; seq],
            expected_visits: vec![0.0; seq],
        }
    }

    /// Append one fresh position and return its index.
    pub fn push_position(&mut self, max_visits: usize) -> usize {
        self.remaining.push(1.0);
        self.halted.push(false);
        self.weights.push(vec![0.0; max_visits]);
        self.expected_visits.push(0.0);
        self.remaining.len() - 1
    }

    /// Drop positions past `len` (speculative rollback).
    pub fn truncate(&mut self, len: usize) {
        self.remaining.truncate(len);
        self.halted.truncate(len);
        self.weights.truncate(len);
        self.expected_visits.truncate(len);
    }

    /// True when there is at least one position and every one has halted.
    pub fn all_halted(&self) -> bool {
        !self.halted.is_empty() && self.halted.iter().all(|&done| done)
    }

    /// Record one visit for position `t`, returning `(weight, halted)`.
    ///
    /// A position that already halted is left untouched and returns
    /// `(0.0, true)`.
    pub fn record_visit(
        &mut self,
        t: usize,
        p: f32,
        visit: usize,
        last_visit: bool,
        min_visits: usize,
        threshold: f32,
    ) -> (f32, bool) {
        if self.halted[t] {
            return (0.0, true);
        }
        let (w, left, halt_now) =
            halt_visit(p, self.remaining[t], visit, last_visit, min_visits, threshold);
        self.weights[t][visit] = w;
        self.expected_visits[t] += (visit + 1) as f32 * w;
        self.remaining[t] = left;
        self.halted[t] = halt_now;
        (w, halt_now)
    }

    /// Statistics in the shape [`HaltingOutput`] reports.
    pub fn output(&self) -> HaltingOutput {
        HaltingOutput {
            weights: self.weights.clone(),
            expected_visits: self.expected_visits.clone(),
        }
    }
}

/// Ponder loss and its gradient with respect to each visit probability.
///
/// `weights` must be ACT weights as produced by [`cumulative_halt`] (they are
/// assumed to sum to 1). With `target_visits = None` the loss is the expected
/// number of visits; with `Some(t)` it is `0.5 * (E - t)^2`. The gradient is
/// derived in the module docs; the entry for the remainder visit is zero.
pub fn ponder_loss(weights: &[f32], target_visits: Option<f32>) -> (f32, Vec<f32>) {
    let n = weights.len();
    let expected = expected_visits(weights);
    if n == 0 {
        return (0.0, Vec::new());
    }

    // Recover the visit probabilities from the weights: S_0 = 1 and
    // S_{k+1} = S_k - w_k, so p_k = w_k / S_k. The remainder visit's
    // probability never influences E and its gradient stays zero.
    let mut probs = vec![0.0f32; n];
    let mut s = 1.0f32;
    for k in 0..n {
        if k + 1 < n && s > 1e-12 {
            probs[k] = (weights[k] / s).clamp(0.0, 1.0);
        }
        s = (s - weights[k]).max(0.0);
    }

    // S_m forward, then D_m backward. dE/dp_m = S_m * (D_m - (n-1-m)).
    let mut s_prefix = vec![0.0f32; n];
    let mut s = 1.0f32;
    for m in 0..n {
        s_prefix[m] = s;
        s = (s - weights[m]).max(0.0);
    }
    let mut d_e = vec![0.0f32; n];
    let mut d = 0.0f32; // D_m
    for m in (0..n.saturating_sub(1)).rev() {
        // D_m = (n - 2 - m) p_{m+1} + q_{m+1} D_{m+1}, D_{n-2} = 0.
        let p_next = probs[m + 1];
        let q_next = 1.0 - p_next;
        d = (n as f32 - 2.0 - m as f32) * p_next + q_next * d;
        if s_prefix[m] > 1e-12 {
            d_e[m] = s_prefix[m] * (d - (n as f32 - 1.0 - m as f32));
        }
    }

    match target_visits {
        None => (expected, d_e),
        Some(target) => {
            let diff = expected - target;
            let loss = 0.5 * diff * diff;
            (loss, d_e.into_iter().map(|g| diff * g).collect())
        }
    }
}

/// Ponder loss over a batch of ACT weight rows, and the gradient it gives the
/// halting head.
///
/// `hidden` is `[seq, hidden_dim]` (the hidden state each token's halting
/// probability was read from), `weights[t]` is token `t`'s ACT weight row.
/// The returned loss is `ponder_weight * sum_t ponder_loss(weights[t],
/// target_visits).0`. The head gradient sums [`HaltingHead::backward`] over
/// every token and visit with `dL/dp = ponder_weight * d ponder_loss / d p_v`;
/// the remainder visit contributes nothing because its gradient is zero by
/// construction. The caller applies the optimizer step to the returned
/// `(loss, d_weight, d_bias)`.
///
/// # Trainer wiring
///
/// This is the gradient half of the ponder loss, tested against finite
/// differences but not yet consumed by the f32 trainer: [`crate::training::f32_trainer::F32Model`]
/// has no halting head parameter, its forward keeps no per-visit hidden states
/// or ACT weights, and [`crate::training::f32_trainer::Gradients`] has no
/// head fields for the optimizer. Wiring it in needs (a) halting fields on
/// `F32Config`/`F32Model`/`Gradients`, (b) a forward that records the ACT
/// weights per visit (the blend makes each visit's hidden state a separate
/// input to the final loss), and (c) a backward that scatters `dL/dblend`
/// through every visit's cached activations before this head gradient is
/// applied. Until then the function is the tested unit the wiring will call.
pub fn ponder_loss_and_head_grad(
    head: &HaltingHead,
    hidden: &[f32],
    seq: usize,
    hidden_dim: usize,
    weights: &[Vec<f32>],
    ponder_weight: f32,
    target_visits: Option<f32>,
) -> (f32, Vec<f32>, f32) {
    let mut d_weight = vec![0.0f32; head.weight.len()];
    let mut d_bias = 0.0f32;
    let mut loss = 0.0f32;
    for t in 0..seq.min(weights.len()) {
        let Some(h) = hidden.get(t * hidden_dim..(t + 1) * hidden_dim) else {
            break;
        };
        let (token_loss, d_probs) = ponder_loss(&weights[t], target_visits);
        loss += ponder_weight * token_loss;
        for &dp in &d_probs {
            if dp == 0.0 {
                continue;
            }
            let (dw, db) = head.backward(h, ponder_weight * dp);
            for (acc, g) in d_weight.iter_mut().zip(dw) {
                *acc += g;
            }
            d_bias += db;
        }
    }
    (loss, d_weight, d_bias)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn halting_weights_sum_to_one() {
        for probs in [
            vec![],
            vec![0.0],
            vec![1.0],
            vec![0.0, 0.0, 0.0],
            vec![0.2, 0.5, 0.3],
            vec![0.9, 0.9, 0.9, 0.9],
            vec![1.0, 1.0, 1.0],
        ] {
            let weights = cumulative_halt(&probs);
            assert_eq!(weights.len(), probs.len());
            assert!(weights.iter().all(|&w| w >= 0.0 && w <= 1.0));
            if probs.is_empty() {
                // Nothing to distribute: the empty input has no visits.
                assert!(weights.is_empty());
                continue;
            }
            let sum: f32 = weights.iter().sum();
            assert!(
                close(sum, 1.0, 1e-6),
                "weights {weights:?} for probs {probs:?} sum to {sum}"
            );
        }
    }

    #[test]
    fn halting_weights_are_monotone_in_p() {
        // Raising any single probability raises the cumulative halted mass at
        // that visit and can only shrink what remains afterwards.
        let base = [0.3f32, 0.4, 0.2];
        for k in 0..base.len() {
            let mut higher = base;
            higher[k] = (base[k] + 0.25).min(1.0);
            let w0 = cumulative_halt(&base);
            let w1 = cumulative_halt(&higher);
            let cum0: f32 = w0[..=k].iter().sum();
            let cum1: f32 = w1[..=k].iter().sum();
            assert!(
                cum1 >= cum0 - 1e-6,
                "cumulative halt at visit {k} fell from {cum0} to {cum1}"
            );
            let rest0: f32 = w0[k + 1..].iter().sum();
            let rest1: f32 = w1[k + 1..].iter().sum();
            assert!(rest1 <= rest0 + 1e-6);
        }
    }

    #[test]
    fn expected_visits_stays_within_bounds() {
        for probs in [
            vec![0.0, 0.0, 0.0, 0.0],
            vec![1.0, 1.0, 1.0, 1.0],
            vec![0.2, 0.5, 0.3],
            vec![0.9, 0.1, 0.99],
        ] {
            let n = probs.len();
            let e = expected_visits(&cumulative_halt(&probs));
            assert!(
                e >= 1.0 - 1e-6 && e <= n as f32 + 1e-6,
                "expected visits {e} outside [1, {n}] for {probs:?}"
            );
        }
    }

    /// Central-difference check of the analytic ponder gradient against
    /// `loss(cumulative_halt(p))` on small inputs.
    #[test]
    fn ponder_gradient_matches_numeric() {
        let cases: [([f32; 3], Option<f32>); 4] = [
            ([0.2, 0.5, 0.3], None),
            ([0.2, 0.5, 0.3], Some(1.0)),
            ([0.7, 0.1, 0.4], Some(2.5)),
            ([0.0, 0.0, 0.0], None),
        ];
        let h = 1e-3f32;
        for (probs, target) in cases {
            let weights = cumulative_halt(&probs);
            let (_, analytic) = ponder_loss(&weights, target);
            assert_eq!(analytic.len(), probs.len());
            assert!(analytic.iter().all(|g| g.is_finite()));
            for k in 0..probs.len() {
                let mut plus = probs;
                let mut minus = probs;
                plus[k] = (plus[k] + h).min(1.0);
                minus[k] = (minus[k] - h).max(0.0);
                let lp = ponder_loss(&cumulative_halt(&plus), target).0;
                let lm = ponder_loss(&cumulative_halt(&minus), target).0;
                let numeric = (lp - lm) / (plus[k] - minus[k]);
                assert!(
                    close(analytic[k], numeric, 1e-2),
                    "d/dp_{k} analytic {} vs numeric {} for {probs:?} target {target:?}",
                    analytic[k],
                    numeric
                );
            }
        }
    }

    #[test]
    fn halting_head_backward_matches_numeric() {
        let head = HaltingHead {
            weight: vec![0.3, -0.7, 0.2],
            bias: 0.1,
        };
        let hidden = [0.5f32, -1.0, 2.0];
        let dp = 1.5f32;
        let (d_weight, d_bias) = head.backward(&hidden, dp);
        let h = 1e-4;

        let value = |w: &[f32], b: f32| {
            let head = HaltingHead {
                weight: w.to_vec(),
                bias: b,
            };
            // A simple scalar readout of p, so dL/dp = dp is well defined.
            dp * head.probability(&hidden)
        };
        for i in 0..head.weight.len() {
            let mut plus = head.weight.clone();
            let mut minus = head.weight.clone();
            plus[i] += h;
            minus[i] -= h;
            let numeric = (value(&plus, head.bias) - value(&minus, head.bias)) / (2.0 * h);
            assert!(
                close(d_weight[i], numeric, 1e-3),
                "d_weight[{i}] {} vs numeric {numeric}",
                d_weight[i]
            );
        }
        let numeric_bias =
            (value(&head.weight, head.bias + h) - value(&head.weight, head.bias - h)) / (2.0 * h);
        assert!(close(d_bias, numeric_bias, 1e-3));
    }

    /// A gradient step on the head toward a lower visit target must lower the
    /// ponder loss.
    #[test]
    fn ponder_loss_decreases_after_head_update() {
        let hidden = [0.8f32, -0.3, 0.5];
        let mut head = HaltingHead {
            weight: vec![0.1, -0.1, 0.05],
            bias: 0.0,
        };
        let target = Some(1.0f32);
        let loss_with = |head: &HaltingHead| {
            let p = head.probability(&hidden);
            let weights = cumulative_halt(&[p, p]);
            ponder_loss(&weights, target).0
        };
        let before = loss_with(&head);
        for _ in 0..50 {
            let p = head.probability(&hidden);
            let weights = cumulative_halt(&[p, p]);
            let (_, d_probs) = ponder_loss(&weights, target);
            let (d_weight, d_bias) = head.backward(&hidden, d_probs[0]);
            for (w, g) in head.weight.iter_mut().zip(&d_weight) {
                *w -= 0.5 * g;
            }
            head.bias -= 0.5 * d_bias;
        }
        let after = loss_with(&head);
        assert!(
            after < before,
            "ponder loss did not fall: {before} -> {after}"
        );
    }

    #[test]
    fn serde_defaults_keep_old_configs_valid() {
        let config: HaltingConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(config.max_visits, 0);
        assert!(close(config.threshold, 0.9, 1e-6));
        assert!(close(config.ponder_weight, 0.01, 1e-9));
        assert_eq!(config.min_visits, 2);
    }

    /// The ponder-loss gradient for the head matches finite differences, for
    /// both the expected-visits and the target-squared loss.
    #[test]
    fn ponder_head_gradient_matches_numeric() {
        let hidden_dim = 3;
        let seq = 2;
        let hidden = [0.5f32, -1.0, 2.0, -0.3, 0.8, 0.1];
        let head = HaltingHead {
            weight: vec![0.3, -0.7, 0.2],
            bias: 0.1,
        };
        let ponder_weight = 0.02f32;

        for target in [None, Some(1.0f32), Some(2.5)] {
            let weights: Vec<Vec<f32>> = (0..seq)
                .map(|t| {
                    let p = head.probability(&hidden[t * hidden_dim..(t + 1) * hidden_dim]);
                    cumulative_halt(&[p, p, p])
                })
                .collect();
            let (_, d_weight, d_bias) = ponder_loss_and_head_grad(
                &head,
                &hidden,
                seq,
                hidden_dim,
                &weights,
                ponder_weight,
                target,
            );

            let loss_with = |head: &HaltingHead| {
                (0..seq)
                    .map(|t| {
                        let p = head.probability(&hidden[t * hidden_dim..(t + 1) * hidden_dim]);
                        ponder_loss(&cumulative_halt(&[p; 3]), target).0
                    })
                    .sum::<f32>()
                    * ponder_weight
            };

            let h = 1e-4;
            for i in 0..head.weight.len() {
                let mut plus = head.weight.clone();
                let mut minus = head.weight.clone();
                plus[i] += h;
                minus[i] -= h;
                let numeric = (loss_with(&HaltingHead {
                    weight: plus,
                    bias: head.bias,
                }) - loss_with(&HaltingHead {
                    weight: minus,
                    bias: head.bias,
                })) / (2.0 * h);
                assert!(
                    close(d_weight[i], numeric, 1e-3),
                    "d_weight[{i}] {} vs numeric {numeric} (target {target:?})",
                    d_weight[i]
                );
            }
            let numeric_bias = (loss_with(&HaltingHead {
                weight: head.weight.clone(),
                bias: head.bias + h,
            }) - loss_with(&HaltingHead {
                weight: head.weight.clone(),
                bias: head.bias - h,
            })) / (2.0 * h);
            assert!(
                close(d_bias, numeric_bias, 1e-3),
                "d_bias {} vs numeric {numeric_bias} (target {target:?})",
                d_bias
            );
        }
    }

    /// A cached state's rows are the ACT weights of the same probabilities,
    /// and a halted position ignores later visits.
    #[test]
    fn cached_state_matches_cumulative_halt_and_stops_after_halt() {
        let probs = [0.4f32, 0.6, 0.5];
        let expected = cumulative_halt(&probs);
        let mut state = CachedHaltingState::new(1, probs.len());
        for (visit, &p) in probs.iter().enumerate() {
            let last = visit + 1 == probs.len();
            state.record_visit(0, p, visit, last, 1, 0.9);
        }
        for (got, want) in state.weights[0].iter().zip(&expected) {
            assert!(close(*got, *want, 1e-6));
        }
        assert!(state.halted[0]);
        let (w, halted) = state.record_visit(0, 0.9, probs.len(), true, 1, 0.9);
        assert_eq!(w, 0.0);
        assert!(halted, "a halted position takes no further visits");
    }

    /// `halt_visit` halts at the threshold, honours `min_visits`, and always
    /// halts on the last visit.
    #[test]
    fn halt_visit_rules() {
        // Below the threshold: keep going, carry the remainder.
        let (w, left, halted) = halt_visit(0.5, 1.0, 0, false, 1, 0.9);
        assert!(close(w, 0.5, 1e-6) && close(left, 0.5, 1e-6) && !halted);
        // Crossing the threshold: halt and take everything left.
        let (w, left, halted) = halt_visit(0.5, 0.1, 1, false, 1, 0.9);
        assert!(close(w, 0.1, 1e-6) && left == 0.0 && halted);
        // min_visits forbids halting even above the threshold.
        let (_, left, halted) = halt_visit(0.99, 1.0, 0, false, 2, 0.5);
        assert!(!halted && left > 0.0);
        // The last visit always halts.
        let (w, left, halted) = halt_visit(0.0, 0.5, 2, true, 1, 0.9);
        assert!(close(w, 0.5, 1e-6) && left == 0.0 && halted);
    }
}
