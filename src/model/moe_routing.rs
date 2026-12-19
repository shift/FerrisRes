//! MoE routing helpers: optional skip route and CPU reference for top-k.
//!
//! The skip route is an extra class appended after the real experts. Its logit
//! is `skip_bias` (a constant or an uploaded learned bias). When it is selected
//! the route contributes zero output. With `skip_expert == false` this module
//! reproduces the existing top-k/softmax semantics exactly.
//!
//! [`route_with_registry`] extends the same router with an overlaid expert
//! registry: each expert may carry a key embedding, and its logit gains
//! `beta * cosine(hidden, key)`. The key is a continuous query, so an expert
//! trained elsewhere can be addressed by content instead of by a fixed row
//! index. With `beta == 0` or an empty registry it delegates to [`route`], so
//! the historical routing is bit-identical.

/// Routing configuration. `num_experts` counts real experts only.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeRoutingConfig {
    pub num_experts: usize,
    pub top_k: usize,
    pub skip_expert: bool,
    pub skip_bias: f32,
}

impl MoeRoutingConfig {
    pub fn new(num_experts: usize, top_k: usize) -> Self {
        Self {
            num_experts,
            top_k,
            skip_expert: false,
            skip_bias: 0.0,
        }
    }

    pub fn with_skip(mut self, skip_bias: f32) -> Self {
        self.skip_expert = true;
        self.skip_bias = skip_bias;
        self
    }

    /// Number of route classes the router must emit.
    pub fn route_count(&self) -> usize {
        self.num_experts + usize::from(self.skip_expert)
    }

    /// Index of the skip route, if enabled.
    pub fn skip_index(&self) -> Option<usize> {
        self.skip_expert.then_some(self.num_experts)
    }
}

/// Result of top-k routing. `selected` may contain the skip index; `weights`
/// are the softmax weights over exactly the selected logits (the existing GPU
/// semantics).
#[derive(Debug, Clone, PartialEq)]
pub struct RoutingDecision {
    pub selected: Vec<usize>,
    pub weights: Vec<f32>,
}

impl RoutingDecision {
    pub fn uses_skip(&self, cfg: &MoeRoutingConfig) -> bool {
        cfg.skip_index()
            .is_some_and(|skip| self.selected.iter().any(|&e| e == skip))
    }

    /// Gather weighted expert outputs. Skip routes contribute zero.
    pub fn combine(&self, cfg: &MoeRoutingConfig, expert_outputs: &[Vec<f32>]) -> Vec<f32> {
        let dim = expert_outputs.first().map_or(0, Vec::len);
        let mut out = vec![0.0f32; dim];
        for (&expert, &weight) in self.selected.iter().zip(&self.weights) {
            if Some(expert) == cfg.skip_index() {
                continue;
            }
            if let Some(y) = expert_outputs.get(expert) {
                for (o, v) in out.iter_mut().zip(y) {
                    *o += weight * v;
                }
            }
        }
        out
    }
}

/// Top-k selection over `logits`, with optional skip bias appended.
///
/// `logits` must contain `cfg.num_experts` values. The skip logit is added by
/// this function, matching a router bias applied on the extra output.
pub fn route(cfg: &MoeRoutingConfig, logits: &[f32]) -> RoutingDecision {
    assert_eq!(
        logits.len(),
        cfg.num_experts,
        "router logits shape mismatch"
    );
    let mut all = logits.to_vec();
    if cfg.skip_expert {
        all.push(cfg.skip_bias);
    }

    let mut indexed: Vec<(usize, f32)> = all.into_iter().enumerate().collect();
    // Stable, deterministic: ties resolve to the lower route index.
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let k = cfg.top_k.min(indexed.len());
    indexed.truncate(k);

    let max_logit = indexed[0].1;
    let sum_exp: f32 = indexed.iter().map(|(_, l)| (l - max_logit).exp()).sum();
    let selected = indexed.iter().map(|(i, _)| *i).collect();
    let weights = indexed
        .iter()
        .map(|(_, l)| (l - max_logit).exp() / sum_exp)
        .collect();
    RoutingDecision { selected, weights }
}

/// One expert's lookup key: an embedding in the router's hidden space.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertKey {
    /// Expert index this key belongs to.
    pub expert: usize,
    /// Key embedding, same width as the router input.
    pub key: Vec<f32>,
}

/// Set of expert lookup keys, one per expert at most.
///
/// Entries are kept sorted by expert id. Insertion replaces the key of an
/// existing expert, so iteration order is stable and every lookup is
/// deterministic.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExpertRegistry {
    keys: Vec<ExpertKey>,
}

impl ExpertRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a key, replacing any key already registered for the same expert.
    pub fn insert(&mut self, key: ExpertKey) {
        match self.keys.binary_search_by_key(&key.expert, |k| k.expert) {
            Ok(index) => self.keys[index] = key,
            Err(index) => self.keys.insert(index, key),
        }
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// The key registered for `expert`, if any.
    pub fn key_for(&self, expert: usize) -> Option<&[f32]> {
        self.keys
            .binary_search_by_key(&expert, |k| k.expert)
            .ok()
            .map(|index| self.keys[index].key.as_slice())
    }

    /// The `top_n` experts whose keys are most cosine-similar to `hidden`.
    ///
    /// Ordered by descending similarity; equal scores resolve to the lower
    /// expert id. A key whose width differs from `hidden`, or that is all
    /// zeros, scores `0.0` rather than panicking.
    pub fn nearest(&self, hidden: &[f32], top_n: usize) -> Vec<(usize, f32)> {
        let mut scored: Vec<(usize, f32)> = self
            .keys
            .iter()
            .map(|k| (k.expert, cosine_similarity(hidden, &k.key)))
            .collect();
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        scored.truncate(top_n.min(scored.len()));
        scored
    }
}

/// Cosine similarity, total over arbitrary inputs.
///
/// Returns `0.0` for a width mismatch, a zero-norm vector, or a non-finite
/// result, so a stale or degenerate key never poisons routing.
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return 0.0;
    }
    let score = dot / denom;
    if score.is_finite() {
        score.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Plan for growing a MoE layer by `added` experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpansionPlan {
    /// Experts before the expansion.
    pub old_experts: usize,
    /// Experts after the expansion (`old_experts + added`).
    pub new_experts: usize,
    /// Rows appended to the gate projection, one per new expert.
    pub gate_rows_added: usize,
}

/// Describe what appending `added` experts to a layer with `old` experts changes.
pub fn plan_expansion(old: usize, added: usize) -> ExpansionPlan {
    ExpansionPlan {
        old_experts: old,
        new_experts: old + added,
        gate_rows_added: added,
    }
}

/// [`route`] with an expert registry folded into the router logits.
///
/// The logit of expert `e` becomes `logits[e] + beta * cosine(hidden, key_e)`
/// when the registry holds a key for `e`, and stays `logits[e]` otherwise. The
/// skip route, top-k selection and softmax weights are then exactly [`route`]'s.
///
/// `beta == 0.0` or an empty registry short-circuits to [`route`], so the
/// result is bit-identical to the historical router.
pub fn route_with_registry(
    cfg: &MoeRoutingConfig,
    logits: &[f32],
    hidden: &[f32],
    registry: &ExpertRegistry,
    beta: f32,
) -> RoutingDecision {
    assert_eq!(
        logits.len(),
        cfg.num_experts,
        "router logits shape mismatch"
    );
    if beta == 0.0 || registry.is_empty() {
        return route(cfg, logits);
    }
    let mut augmented = logits.to_vec();
    for (expert, logit) in augmented.iter_mut().enumerate() {
        if let Some(key) = registry.key_for(expert) {
            *logit += beta * cosine_similarity(hidden, key);
        }
    }
    route(cfg, &augmented)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_matches_plain_top_k() {
        let cfg = MoeRoutingConfig::new(4, 2);
        let logits = [0.1, 0.9, 0.3, 0.5];
        let d = route(&cfg, &logits);
        assert_eq!(d.selected, vec![1, 3]);
        let sum = 0.9f32.exp() + 0.5f32.exp();
        assert!((d.weights[0] - 0.9f32.exp() / sum).abs() < 1e-6);
        assert!((d.weights[1] - 0.5f32.exp() / sum).abs() < 1e-6);
        assert!(!d.uses_skip(&cfg));
        assert_eq!(cfg.route_count(), 4);
    }

    #[test]
    fn skip_selected_yields_zero_output() {
        let cfg = MoeRoutingConfig::new(4, 1).with_skip(10.0);
        let d = route(&cfg, &[0.1, 0.2, 0.3, 0.4]);
        assert_eq!(d.selected, vec![4]); // skip index
        assert!(d.uses_skip(&cfg));
        let experts = vec![
            vec![1.0f32, 1.0],
            vec![2.0, 2.0],
            vec![3.0, 3.0],
            vec![4.0, 4.0],
        ];
        // Output is the zero vector: the residual/no-MoE path.
        assert_eq!(d.combine(&cfg, &experts), vec![0.0, 0.0]);
    }

    #[test]
    fn non_skip_route_unchanged_by_enabling_skip() {
        let experts = vec![vec![1.0f32, -1.0], vec![2.0, -2.0], vec![3.0, -3.0]];
        let plain = route(&MoeRoutingConfig::new(3, 1), &[0.2, 0.8, 0.1]);
        let with_skip = route(
            &MoeRoutingConfig::new(3, 1).with_skip(-5.0),
            &[0.2, 0.8, 0.1],
        );
        assert_eq!(plain.selected, with_skip.selected);
        assert_eq!(
            plain.combine(&MoeRoutingConfig::new(3, 1), &experts),
            with_skip.combine(&MoeRoutingConfig::new(3, 1).with_skip(-5.0), &experts)
        );
    }

    #[test]
    fn bias_shifts_selection_deterministically() {
        let cfg = MoeRoutingConfig::new(2, 1);
        let logits = [1.0, 0.8];
        assert_eq!(route(&cfg, &logits).selected, vec![0]);

        let skip_high = MoeRoutingConfig::new(2, 1).with_skip(2.0);
        let d = route(&skip_high, &logits);
        assert_eq!(d.selected, vec![2]);
        // Repeated calls are deterministic.
        for _ in 0..5 {
            assert_eq!(route(&skip_high, &logits), d);
        }

        // Bias too low: selection is identical to the disabled router.
        let skip_low = MoeRoutingConfig::new(2, 1).with_skip(-2.0);
        assert_eq!(route(&skip_low, &logits).selected, vec![0]);
    }

    #[test]
    fn skip_can_appear_in_top_two_alongside_a_real_expert() {
        let cfg = MoeRoutingConfig::new(3, 2).with_skip(0.7);
        let d = route(&cfg, &[0.9, 0.1, 0.2]);
        assert_eq!(d.selected, vec![0, 3]);
        let experts = vec![vec![2.0f32, 4.0], vec![9.0; 2], vec![9.0; 2]];
        let out = d.combine(&cfg, &experts);
        let w0 = d.weights[0];
        assert!((out[0] - w0 * 2.0).abs() < 1e-6);
        assert!((out[1] - w0 * 4.0).abs() < 1e-6);
    }

    #[test]
    fn empty_registry_and_zero_beta_match_route() {
        let cfg = MoeRoutingConfig::new(4, 2);
        let logits = [0.1, 0.9, 0.3, 0.5];
        let hidden = [0.2, -0.5, 1.0, 0.0];

        let empty = ExpertRegistry::new();
        assert_eq!(
            route_with_registry(&cfg, &logits, &hidden, &empty, 1.5),
            route(&cfg, &logits)
        );

        let mut registry = ExpertRegistry::new();
        registry.insert(ExpertKey {
            expert: 0,
            key: vec![1.0, 0.0, 0.0, 0.0],
        });
        registry.insert(ExpertKey {
            expert: 3,
            key: vec![0.0, 1.0, 0.0, 0.0],
        });
        assert_eq!(
            route_with_registry(&cfg, &logits, &hidden, &registry, 0.0),
            route(&cfg, &logits)
        );

        // Skip route is never keyed: equivalence also holds with it enabled.
        let skip_cfg = MoeRoutingConfig::new(4, 2).with_skip(0.2);
        assert_eq!(
            route_with_registry(&skip_cfg, &logits, &hidden, &registry, 0.0),
            route(&skip_cfg, &logits)
        );
    }

    #[test]
    fn nearest_key_wins_when_beta_is_large() {
        let cfg = MoeRoutingConfig::new(3, 1);
        let logits = [0.5, 0.4, 0.3];
        let hidden = [1.0, 0.0];

        assert_eq!(route(&cfg, &logits).selected, vec![0]);

        let mut registry = ExpertRegistry::new();
        registry.insert(ExpertKey {
            expert: 2,
            key: vec![1.0, 0.0],
        });
        // Small beta cannot overturn the logit gap; a large one does.
        assert_eq!(
            route_with_registry(&cfg, &logits, &hidden, &registry, 0.1).selected,
            vec![0]
        );
        let d = route_with_registry(&cfg, &logits, &hidden, &registry, 10.0);
        assert_eq!(d.selected, vec![2]);
        assert!((d.weights[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn nearest_orders_by_cosine_and_truncates() {
        let mut registry = ExpertRegistry::new();
        registry.insert(ExpertKey {
            expert: 0,
            key: vec![1.0, 0.0],
        });
        registry.insert(ExpertKey {
            expert: 1,
            key: vec![0.6, 0.8],
        });
        registry.insert(ExpertKey {
            expert: 2,
            key: vec![-1.0, 0.0],
        });

        let got = registry.nearest(&[1.0, 0.0], 2);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].0, 0);
        assert!((got[0].1 - 1.0).abs() < 1e-6);
        assert_eq!(got[1].0, 1);
        assert!((got[1].1 - 0.6).abs() < 1e-6);

        // top_n larger than the registry returns everything, worst last.
        let all = registry.nearest(&[1.0, 0.0], 10);
        assert_eq!(
            all.iter().map(|(e, _)| *e).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert!((all[2].1 + 1.0).abs() < 1e-6);

        // top_n == 0 returns nothing.
        assert!(registry.nearest(&[1.0, 0.0], 0).is_empty());
    }

    #[test]
    fn nearest_ties_break_by_expert_id() {
        // Same direction, different magnitude: cosine is exactly equal.
        let mut registry = ExpertRegistry::new();
        registry.insert(ExpertKey {
            expert: 5,
            key: vec![1.0, 0.0],
        });
        registry.insert(ExpertKey {
            expert: 2,
            key: vec![2.0, 0.0],
        });
        let got = registry.nearest(&[1.0, 0.0], 2);
        assert_eq!(got[0].0, 2);
        assert_eq!(got[1].0, 5);

        // Repeated calls are deterministic.
        for _ in 0..5 {
            assert_eq!(registry.nearest(&[1.0, 0.0], 2), got);
        }
    }

    #[test]
    fn registry_insert_replaces_and_handles_edge_keys() {
        let mut registry = ExpertRegistry::new();
        registry.insert(ExpertKey {
            expert: 7,
            key: vec![1.0, 0.0],
        });
        registry.insert(ExpertKey {
            expert: 7,
            key: vec![0.0, 1.0],
        });
        assert_eq!(registry.len(), 1);
        assert_eq!(registry.key_for(7), Some([0.0, 1.0].as_slice()));
        assert_eq!(registry.key_for(8), None);

        // Zero-norm and width-mismatched keys score 0.0 instead of panicking.
        registry.insert(ExpertKey {
            expert: 1,
            key: vec![0.0, 0.0],
        });
        registry.insert(ExpertKey {
            expert: 2,
            key: vec![1.0],
        });
        let got = registry.nearest(&[1.0, 0.0], 3);
        assert!(got.iter().all(|(_, score)| score.is_finite()));
        // All three keys are degenerate (zero norm or wrong width) and tie at
        // 0.0, so the expert id decides the order.
        assert_eq!(
            got.iter().map(|(e, _)| *e).collect::<Vec<_>>(),
            vec![1, 2, 7]
        );
        assert!(got.iter().all(|(_, score)| *score == 0.0));
    }

    #[test]
    fn expansion_plan_arithmetic() {
        let plan = plan_expansion(8, 4);
        assert_eq!(plan.old_experts, 8);
        assert_eq!(plan.new_experts, 12);
        assert_eq!(plan.gate_rows_added, 4);

        let none = plan_expansion(8, 0);
        assert_eq!(none.new_experts, 8);
        assert_eq!(none.gate_rows_added, 0);

        let from_zero = plan_expansion(0, 3);
        assert_eq!(from_zero.old_experts, 0);
        assert_eq!(from_zero.new_experts, 3);
        assert_eq!(from_zero.gate_rows_added, 3);
    }
}
