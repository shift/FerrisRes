//! Optional EDA-style router: a three-layer MLP whose input includes the
//! previous layer's router state.
//!
//! This is deliberately a standalone, config-gated component. It does not claim
//! byte-for-byte compatibility with any published model; the shapes are chosen
//! so an external router checkpoint could later be mapped onto
//! `w1/w2/w3` and the per-layer state scale.
//!
//! Shapes (row-major, all f32):
//! - `w1`: `[hidden_dim + state_dim, router_hidden]`
//! - `w2`: `[router_hidden, router_hidden]`
//! - `w3`: `[router_hidden, num_experts]`
//! - state carried between layers: `[state_dim]`, scaled by
//!   `router_states_scale` (the previous layer's second hidden activation)

/// Configuration for the optional EDA router.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdaRouterConfig {
    pub enabled: bool,
    pub hidden_dim: usize,
    pub router_hidden: usize,
    pub state_dim: usize,
    pub num_experts: usize,
    pub router_states_scale: f32,
}

impl EdaRouterConfig {
    pub fn new(
        hidden_dim: usize,
        router_hidden: usize,
        state_dim: usize,
        num_experts: usize,
    ) -> Self {
        Self {
            enabled: false,
            hidden_dim,
            router_hidden,
            state_dim,
            num_experts,
            router_states_scale: 1.0,
        }
    }
}

/// A three-layer router MLP with carried state.
#[derive(Debug, Clone)]
pub struct EdaRouter {
    pub config: EdaRouterConfig,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub w3: Vec<f32>,
    pub b3: Vec<f32>,
    /// Router state produced by the previous layer.
    prev_state: Vec<f32>,
}

impl EdaRouter {
    /// Zero-initialised router (outputs `b3`, state stays zero).
    pub fn new(config: EdaRouterConfig) -> Self {
        assert!(config.state_dim <= config.router_hidden);
        let input_dim = config.hidden_dim + config.state_dim;
        Self {
            config,
            w1: vec![0.0; input_dim * config.router_hidden],
            b1: vec![0.0; config.router_hidden],
            w2: vec![0.0; config.router_hidden * config.router_hidden],
            b2: vec![0.0; config.router_hidden],
            w3: vec![0.0; config.router_hidden * config.num_experts],
            b3: vec![0.0; config.num_experts],
            prev_state: vec![0.0; config.state_dim],
        }
    }

    /// Build with explicit weights, e.g. after mapping an external checkpoint.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        config: EdaRouterConfig,
        w1: Vec<f32>,
        b1: Vec<f32>,
        w2: Vec<f32>,
        b2: Vec<f32>,
        w3: Vec<f32>,
        b3: Vec<f32>,
    ) -> Self {
        let input_dim = config.hidden_dim + config.state_dim;
        let h = config.router_hidden;
        assert_eq!(w1.len(), input_dim * h, "w1 shape");
        assert_eq!(b1.len(), h, "b1 shape");
        assert_eq!(w2.len(), h * h, "w2 shape");
        assert_eq!(b2.len(), h, "b2 shape");
        assert_eq!(w3.len(), h * config.num_experts, "w3 shape");
        assert_eq!(b3.len(), config.num_experts, "b3 shape");
        Self {
            config,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            prev_state: vec![0.0; config.state_dim],
        }
    }

    pub fn reset_state(&mut self) {
        self.prev_state.fill(0.0);
    }

    pub fn prev_state(&self) -> &[f32] {
        &self.prev_state
    }

    /// Run one layer, consuming the previous state and storing the new one.
    ///
    /// - `input`: `[hidden_dim]`
    /// - returns router logits `[num_experts]`
    pub fn forward_layer(&mut self, input: &[f32]) -> Vec<f32> {
        assert_eq!(input.len(), self.config.hidden_dim, "router input shape");
        let h = self.config.router_hidden;
        let input_dim = self.config.hidden_dim + self.config.state_dim;

        let mut x = Vec::with_capacity(input_dim);
        x.extend_from_slice(input);
        x.extend_from_slice(&self.prev_state);

        // Layer 1: [hidden + state] -> router_hidden
        let mut h1 = vec![0.0f32; h];
        for r in 0..h {
            let mut acc = self.b1[r];
            for c in 0..input_dim {
                acc += x[c] * self.w1[r * input_dim + c];
            }
            h1[r] = acc.tanh();
        }

        // Layer 2: router_hidden -> router_hidden
        let mut h2 = vec![0.0f32; h];
        for r in 0..h {
            let mut acc = self.b2[r];
            for c in 0..h {
                acc += h1[c] * self.w2[r * h + c];
            }
            h2[r] = acc.tanh();
        }

        // Layer 3: router_hidden -> num_experts
        let mut logits = vec![0.0f32; self.config.num_experts];
        for e in 0..self.config.num_experts {
            let mut acc = self.b3[e];
            for c in 0..h {
                acc += h2[c] * self.w3[e * h + c];
            }
            logits[e] = acc;
        }

        // Carry a scaled slice of this layer's second hidden activation.
        let scale = self.config.router_states_scale;
        for (i, state) in self.prev_state.iter_mut().enumerate() {
            *state = h2[i] * scale;
        }
        logits
    }

    /// Logits without consuming/updating state.
    pub fn logits(&mut self, input: &[f32]) -> Vec<f32> {
        let saved = self.prev_state.clone();
        let out = self.forward_layer(input);
        self.prev_state = saved;
        out
    }
}

/// Router entry point used by a MoE layer.
///
/// When the EDA router is disabled (or no router is supplied) this is exactly
/// the existing dense gate projection: `out[e] = dot(gate_weights[e], input)`.
pub fn router_logits(
    eda: Option<&mut EdaRouter>,
    gate_weights: &[f32],
    input: &[f32],
    num_experts: usize,
) -> Vec<f32> {
    match eda {
        Some(router) if router.config.enabled => router.forward_layer(input),
        _ => {
            assert_eq!(gate_weights.len(), num_experts * input.len());
            (0..num_experts)
                .map(|e| {
                    gate_weights[e * input.len()..(e + 1) * input.len()]
                        .iter()
                        .zip(input)
                        .map(|(w, x)| w * x)
                        .sum()
                })
                .collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nonlinear_router() -> EdaRouter {
        let cfg = EdaRouterConfig {
            enabled: true,
            hidden_dim: 3,
            router_hidden: 4,
            state_dim: 2,
            num_experts: 5,
            router_states_scale: 0.5,
        };
        let input_dim = cfg.hidden_dim + cfg.state_dim;
        let h = cfg.router_hidden;
        let w1 = (0..input_dim * h).map(|i| (i as f32 * 0.3).sin()).collect();
        let b1 = vec![0.1; h];
        let w2 = (0..h * h).map(|i| (i as f32 * 0.7).cos() * 0.4).collect();
        let b2 = vec![-0.05; h];
        let w3 = (0..h * cfg.num_experts)
            .map(|i| (i as f32 * 0.11).sin())
            .collect();
        let b3 = vec![0.0; cfg.num_experts];
        EdaRouter::from_parts(cfg, w1, b1, w2, b2, w3, b3)
    }

    #[test]
    fn shapes_match_configuration() {
        let mut r = nonlinear_router();
        let cfg = r.config;
        let input_dim = cfg.hidden_dim + cfg.state_dim;
        assert_eq!(r.w1.len(), input_dim * cfg.router_hidden);
        assert_eq!(r.w2.len(), cfg.router_hidden * cfg.router_hidden);
        assert_eq!(r.w3.len(), cfg.router_hidden * cfg.num_experts);
        assert_eq!(r.prev_state.len(), cfg.state_dim);
        let input = vec![1.0, 0.0, -1.0];
        assert_eq!(r.logits(&input).len(), cfg.num_experts);
    }

    #[test]
    fn state_carries_across_layers() {
        let mut r = nonlinear_router();
        let input = vec![0.5, -0.25, 0.75];
        let first = r.forward_layer(&input);
        let state_after_first = r.prev_state().to_vec();
        assert_eq!(state_after_first.len(), 2);
        assert!(state_after_first.iter().any(|v| v.abs() > 0.0));

        let second = r.forward_layer(&input);
        assert_eq!(second.len(), 5);
        assert_ne!(
            first, second,
            "carried state must change the next layer's logits"
        );
    }

    #[test]
    fn reset_clears_carried_state() {
        let mut r = nonlinear_router();
        let input = vec![0.5, -0.25, 0.75];
        let first = r.forward_layer(&input);
        r.reset_state();
        let again = r.forward_layer(&input);
        assert_eq!(first, again);
    }

    #[test]
    fn disabled_path_matches_dense_gate() {
        let cfg = EdaRouterConfig::new(3, 4, 2, 5); // enabled=false
        let mut r = EdaRouter::new(cfg);
        let gate: Vec<f32> = (0..5 * 3).map(|i| (i as f32 * 0.2).cos()).collect();
        let input = vec![0.3, -0.2, 0.9];

        let dense: Vec<f32> = (0..5)
            .map(|e| (0..3).map(|i| gate[e * 3 + i] * input[i]).sum::<f32>())
            .collect();
        let got = router_logits(Some(&mut r), &gate, &input, 5);
        assert_eq!(got, dense);
        assert_eq!(r.prev_state(), &[0.0, 0.0]);
    }

    #[test]
    fn enabled_path_uses_mlp_and_advances_state() {
        let mut r = nonlinear_router();
        let gate = vec![0.0; 5 * 3];
        let input = vec![0.2, 0.4, -0.6];
        let a = router_logits(Some(&mut r), &gate, &input, 5);
        assert!(a.iter().any(|v| v.abs() > 0.0));
        assert!(r.prev_state().iter().any(|v| v.abs() > 0.0));
        let b = router_logits(Some(&mut r), &gate, &input, 5);
        assert_ne!(a, b);
    }
}
