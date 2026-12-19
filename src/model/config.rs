use serde::{Deserialize, Serialize};

/// Configuration for entropy-based adaptive patching
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdaptivePatchingConfig {
    /// Use entropy-based adaptive patch sizes (vs fixed block_size)
    pub enabled: bool,
    /// Minimum patch size in tokens
    pub min_patch_size: usize,
    /// Maximum patch size in tokens
    pub max_patch_size: usize,
    /// Entropy threshold - start new patch when entropy > threshold
    pub entropy_threshold: f32,
    /// Entropy history smoothing factor
    pub smoothing_factor: f32,
}

impl Default for AdaptivePatchingConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_patch_size: 2,
            max_patch_size: 16,
            entropy_threshold: 2.0,
            smoothing_factor: 0.9,
        }
    }
}

/// Entropy-based patch boundary predictor
pub struct EntropyPredictor {
    config: AdaptivePatchingConfig,
    running_entropy: f32,
    patch_boundaries: Vec<usize>,
}

impl EntropyPredictor {
    pub fn new(config: AdaptivePatchingConfig) -> Self {
        Self {
            config,
            running_entropy: 0.0,
            patch_boundaries: vec![0],
        }
    }

    /// Compute Shannon entropy of a probability distribution
    pub fn compute_entropy(&self, probabilities: &[f32]) -> f32 {
        probabilities
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|&p| -p * p.log2())
            .sum()
    }

    /// Predict next patch boundary based on entropy
    pub fn predict_boundary(&mut self, token_probs: &[f32], current_pos: usize) -> usize {
        let entropy = self.compute_entropy(token_probs);

        // Update running average
        self.running_entropy = self.config.smoothing_factor * self.running_entropy
            + (1.0 - self.config.smoothing_factor) * entropy;

        // Start new patch if entropy crosses threshold
        if self.running_entropy > self.config.entropy_threshold
            && current_pos - *self.patch_boundaries.last().unwrap() >= self.config.min_patch_size
        {
            self.patch_boundaries.push(current_pos);
        }

        // Cap at max patch size
        let patch_size = current_pos - self.patch_boundaries.last().unwrap();
        if patch_size >= self.config.max_patch_size {
            self.patch_boundaries.push(current_pos);
        }

        self.patch_boundaries.last().copied().unwrap_or(0)
    }

    /// Reset predictor state
    pub fn reset(&mut self) {
        self.running_entropy = 0.0;
        self.patch_boundaries.clear();
        self.patch_boundaries.push(0);
    }

    /// Get computed patch boundaries
    pub fn boundaries(&self) -> &[usize] {
        &self.patch_boundaries
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockAttnResConfig {
    /// Vocabulary size of the tokenizer/head the model was built for.
    /// Defaults to the 259-id built-in byte tokenizer for old configs.
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub num_blocks: usize,
    pub block_size: usize,
    pub num_layers: usize,
    pub include_embedding: bool,
    pub attention_heads: usize,
    pub intermediate_dim: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub use_moe: bool,
    /// Enable value residual learning: fuse `V @ W_resid` into the attention
    /// tail instead of a separate pass.
    pub value_residual: bool,
    /// Opt-in: store MoE experts as packed 2-bit ternary. Default false (f32).
    #[serde(default)]
    pub use_packed_moe_experts: bool,
    /// Opt-in: append a zero-output skip route so top-1 can choose "no expert".
    #[serde(default)]
    pub moe_skip_expert: bool,
    /// Constant bias on the skip route logit (before any learned bias).
    #[serde(default)]
    pub moe_skip_bias: f32,
    /// Opt-in: use the three-layer EDA router MLP. Default false.
    #[serde(default)]
    pub use_eda_router: bool,
    /// EDA router hidden width. Ignored when `use_eda_router` is false.
    #[serde(default)]
    pub eda_router_hidden: usize,
    /// EDA router carried-state width. Ignored when `use_eda_router` is false.
    #[serde(default)]
    pub eda_router_state_dim: usize,
    /// Scale applied to the carried router state between layers.
    #[serde(default = "default_router_states_scale")]
    pub router_states_scale: f32,
    /// Optional causal depthwise/grouped conv mixer on the Q/K projections
    /// (the useful part of a compressed convolutional attention). Default
    /// `None` keeps the model exactly as before. See `docs/cca-mixer.md`.
    #[serde(default)]
    pub qk_conv_mixer: Option<Conv1dMixerConfig>,
    /// If `Some(d)`, attention uses Multi-Head Latent Attention (MLA): Q/K/V
    /// are projected into a `d`-dimensional latent space, the KV cache stores
    /// latent vectors, and inter-block summaries are attended in latent space.
    /// `None` keeps the standard block attention exactly as before.
    #[serde(default)]
    pub latent_dim: Option<usize>,
}

fn default_router_states_scale() -> f32 {
    1.0
}

fn default_vocab_size() -> usize {
    259
}

/// Configuration for the optional pre-attention Q/K causal conv mixer.
///
/// The conv is applied after the Q/K projection and before the per-head norm
/// (prefill/decode) or RoPE (legacy decode). Weights are *not* part of the
/// checkpoint format yet; a layer starts with identity weights, so enabling the
/// flag without loading trained weights is a no-op.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Conv1dMixerConfig {
    /// Number of channel groups. `groups == channels` is depthwise.
    pub groups: usize,
    /// Kernel size. Only 2 is exercised by the tests; `>= 1` is accepted.
    pub kernel_size: usize,
    /// Apply the mixer to Q.
    pub apply_q: bool,
    /// Apply the mixer to K.
    pub apply_k: bool,
}

impl Default for Conv1dMixerConfig {
    fn default() -> Self {
        Self {
            groups: 1,
            kernel_size: 2,
            apply_q: true,
            apply_k: true,
        }
    }
}

impl BlockAttnResConfig {
    pub fn new(hidden_dim: usize) -> Self {
        let num_blocks = 8;
        let block_size = 8;
        Self {
            vocab_size: default_vocab_size(),
            hidden_dim,
            num_blocks,
            block_size,
            num_layers: num_blocks * block_size,
            include_embedding: true,
            attention_heads: 8,
            intermediate_dim: 4 * hidden_dim,
            num_experts: 8,
            top_k: 2,
            use_moe: false,
            value_residual: false,
            use_packed_moe_experts: false,
            moe_skip_expert: false,
            moe_skip_bias: 0.0,
            use_eda_router: false,
            eda_router_hidden: 0,
            eda_router_state_dim: 0,
            router_states_scale: 1.0,
            qk_conv_mixer: None,
            latent_dim: None,
        }
    }

    pub fn total_layers(&self) -> usize {
        self.num_blocks * self.block_size
    }

    /// Adjust MoE routing parameters based on device capabilities.
    /// On edge devices (RPi), use fewer experts and top-1 routing.
    /// On capable hardware, use full top-2.
    pub fn with_elastic_experts(mut self, profile: crate::device::profile::DeviceProfile) -> Self {
        use crate::inference::elastic_expert::ElasticMoEConfig;
        let elastic = ElasticMoEConfig::from_profile(profile);
        self.top_k = elastic.top_k;
        self
    }

    /// Configure adaptive block boundaries based on entropy.
    /// When enabled, block boundaries are determined dynamically during
    /// inference rather than at fixed intervals.
    pub fn with_adaptive_blocks(self) -> Self {
        // The AdaptiveBlockIterator is used at inference time,
        // not at config time. This flag enables the feature.
        // Actual boundary detection happens in CpuBlockAttnResModel::forward().
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latent_dim_defaults_to_none() {
        assert_eq!(BlockAttnResConfig::new(64).latent_dim, None);
    }

    #[test]
    fn latent_dim_round_trips() {
        let mut config = BlockAttnResConfig::new(64);
        config.latent_dim = Some(64);
        assert_eq!(config.latent_dim, Some(64));
    }

    #[test]
    fn latent_dim_serde_round_trip_and_legacy_default() {
        let mut config = BlockAttnResConfig::new(64);
        config.latent_dim = Some(32);
        let json = serde_json::to_string(&config).unwrap();
        let back: BlockAttnResConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.latent_dim, Some(32));

        // Old configs without the field deserialize to None.
        let mut value: serde_json::Value = serde_json::from_str(&json).unwrap();
        value.as_object_mut().unwrap().remove("latent_dim");
        let legacy: BlockAttnResConfig = serde_json::from_value(value).unwrap();
        assert_eq!(legacy.latent_dim, None);
    }
}
