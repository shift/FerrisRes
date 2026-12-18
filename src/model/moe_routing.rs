//! MoE routing helpers: optional skip route and CPU reference for top-k.
//!
//! The skip route is an extra class appended after the real experts. Its logit
//! is `skip_bias` (a constant or an uploaded learned bias). When it is selected
//! the route contributes zero output. With `skip_expert == false` this module
//! reproduces the existing top-k/softmax semantics exactly.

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
}
