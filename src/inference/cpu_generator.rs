//! CPU-side token generation for CpuBlockAttnResModel.
//!
//! Provides prefill (batch), incremental decode, and streaming generation
//! using a CPU KV cache with optional TurboQuant + recurrent block summaries.

use crate::error::{FerrisResError, Result};
use crate::inference::logit_processors::{argmax_token, LogitProcessor, LogitProcessorConfig};
use crate::inference::speculative::{
    validate_greedy_compat, verify_greedy_drafts, SpeculativeConfig, SpeculativeDecoder,
    SpeculativeStats,
};
use crate::model::cpu_block_attn_res::{
    add_layer_prefix, block_index_of_layer, embedding_prefix, prefix_means, running_means,
    CpuBlockAttnResModel,
};
use crate::model::gemma_mapper::{
    apply_rope, apply_rope_gqa, gelu_tanh, per_head_rms_norm, per_head_rms_norm_no_scale, rms_norm,
};
use std::collections::HashMap;

/// Per-layer CPU KV cache: stores K and V as contiguous f32 buffers.
///
/// Layout: [max_seq_len, kv_dim] where kv_dim = num_kv_heads * head_dim.
/// Supports append, random access, and reset.
pub struct CpuLayerKVCache {
    key_cache: Vec<f32>,   // [max_seq_len, kv_dim]
    value_cache: Vec<f32>, // [max_seq_len, kv_dim]
    current_len: usize,
    max_seq_len: usize,
    kv_dim: usize, // num_kv_heads * head_dim
}

impl CpuLayerKVCache {
    pub fn new(max_seq_len: usize, num_kv_heads: usize, head_dim: usize) -> Self {
        let kv_dim = num_kv_heads * head_dim;
        Self {
            key_cache: vec![0.0f32; max_seq_len * kv_dim],
            value_cache: vec![0.0f32; max_seq_len * kv_dim],
            current_len: 0,
            max_seq_len,
            kv_dim,
        }
    }

    /// Append K/V for `seq_len` tokens. K and V are [seq_len, kv_dim].
    pub fn append(&mut self, k: &[f32], v: &[f32], seq_len: usize) {
        let pos = self.current_len;
        assert!(pos + seq_len <= self.max_seq_len, "KV cache overflow");
        for t in 0..seq_len {
            let dst_offset = (pos + t) * self.kv_dim;
            let src_offset = t * self.kv_dim;
            self.key_cache[dst_offset..dst_offset + self.kv_dim]
                .copy_from_slice(&k[src_offset..src_offset + self.kv_dim]);
            self.value_cache[dst_offset..dst_offset + self.kv_dim]
                .copy_from_slice(&v[src_offset..src_offset + self.kv_dim]);
        }
        self.current_len += seq_len;
    }

    /// Get cached K: [current_len, kv_dim]
    pub fn keys(&self) -> &[f32] {
        &self.key_cache[..self.current_len * self.kv_dim]
    }

    /// Get cached V: [current_len, kv_dim]
    pub fn values(&self) -> &[f32] {
        &self.value_cache[..self.current_len * self.kv_dim]
    }

    /// Get number of cached positions.
    pub fn len(&self) -> usize {
        self.current_len
    }

    pub fn is_empty(&self) -> bool {
        self.current_len == 0
    }

    pub fn reset(&mut self) {
        self.current_len = 0;
    }

    /// Truncate the cache to `len` positions (rollback of rejected draft
    /// suffixes). Existing data beyond `len` is ignored and overwritten by
    /// later appends.
    pub fn truncate(&mut self, len: usize) {
        if len < self.current_len {
            self.current_len = len;
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Rebuild a cache slot from an exported snapshot buffer.
    fn from_parts(
        max_seq_len: usize,
        kv_dim: usize,
        len: usize,
        k: &[f32],
        v: &[f32],
    ) -> Option<Self> {
        if len > max_seq_len || kv_dim == 0 {
            return None;
        }
        let n = len.checked_mul(kv_dim)?;
        if k.len() < n || v.len() < n {
            return None;
        }
        let mut key_cache = vec![0.0f32; max_seq_len * kv_dim];
        let mut value_cache = vec![0.0f32; max_seq_len * kv_dim];
        key_cache[..n].copy_from_slice(&k[..n]);
        value_cache[..n].copy_from_slice(&v[..n]);
        Some(Self {
            key_cache,
            value_cache,
            current_len: len,
            max_seq_len,
            kv_dim,
        })
    }
}

/// CPU model KV cache: one CpuLayerKVCache per layer.
///
/// A looped model needs one slot per `(visit, layer)` pair: a visit's
/// attention must not see the previous visit's K/V, exactly as in
/// `CpuBlockAttnResModel::forward_prefill` (`cache_idx = visit * layers.len()
/// + layer_idx`). `ensure_layers` grows the cache to that count.
pub struct CpuModelKVCache {
    layers: Vec<CpuLayerKVCache>,
    max_seq_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl CpuModelKVCache {
    pub fn new(
        num_layers: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            layers: (0..num_layers)
                .map(|_| CpuLayerKVCache::new(max_seq_len, num_kv_heads, head_dim))
                .collect(),
            max_seq_len,
            num_kv_heads,
            head_dim,
        }
    }

    /// Grow the cache to at least `total_layers` slots, keeping the per-layer
    /// geometry. Existing slots are untouched.
    pub fn ensure_layers(&mut self, total_layers: usize) {
        while self.layers.len() < total_layers {
            self.layers.push(CpuLayerKVCache::new(
                self.max_seq_len,
                self.num_kv_heads,
                self.head_dim,
            ));
        }
    }

    pub fn layer(&mut self, idx: usize) -> &mut CpuLayerKVCache {
        &mut self.layers[idx]
    }

    pub fn layer_ref(&self, idx: usize) -> &CpuLayerKVCache {
        &self.layers[idx]
    }

    pub fn reset_all(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
    }

    /// Truncate every layer's cache to `len` positions.
    pub fn truncate_all(&mut self, len: usize) {
        for layer in &mut self.layers {
            layer.truncate(len);
        }
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }
}

/// Configuration for CPU token generation.
#[derive(Clone, Debug)]
pub struct CpuGenerateConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub max_tokens: usize,
    pub eos_token: Option<u32>,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub repetition_window: usize,
    /// Maximum KV cache length. Defaults to 4096 if not set.
    pub max_kv_len: usize,
    /// How many times the stored layer stack is applied per token (looped
    /// depth). Training applies `for step in 0..visits * num_layers { layer =
    /// step % num_layers }`, so decode must do the same or it generates from a
    /// distribution the model was never trained on. `0` is rejected.
    pub visits: usize,
    /// Optional greedy speculative decoding configuration. `None` (default)
    /// leaves the normal decode loop untouched.
    pub speculative: Option<SpeculativeConfig>,
}

impl Default for CpuGenerateConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            max_tokens: 128,
            eos_token: None,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repetition_window: 0,
            max_kv_len: 4096,
            visits: 1,
            speculative: None,
        }
    }
}

impl CpuGenerateConfig {
    pub fn to_logit_config(&self) -> LogitProcessorConfig {
        LogitProcessorConfig {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            repetition_penalty: self.repetition_penalty,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            repetition_window: self.repetition_window,
        }
    }
}

/// CPU token generator for CpuBlockAttnResModel.
///
/// Provides prefill → decode loop with:
/// - Per-layer KV caching
/// - KV sharing (layers 15-34 share K/V from layers computed earlier)
/// - Inter-block attention at block boundaries
/// - Optional recurrent block summaries for unlimited context
pub struct CpuTokenGenerator {
    model: CpuBlockAttnResModel,
    kv_cache: CpuModelKVCache,
    /// Causal running sums for inter-block attention, one snapshot per visit.
    ///
    /// `block_reps[v][e]` is entry `e`'s prefix sum over every processed
    /// position after training's visits `0..=v` have run: entry 0 is the
    /// embedding sum, entry `i + 1` is block `i`'s layer-output sum. Batch
    /// training/forward is visit-major, so a boundary in visit `v` sees only
    /// visits `0..=v` for the prefix. A single summed snapshot would let an
    /// earlier visit's boundary read a later visit's block output and decode
    /// from a distribution the model was never trained on.
    block_reps: Vec<Vec<Vec<f32>>>,
    /// Number of positions processed (the causal prefix length).
    partial_count: usize,
    /// How many times the stored layer stack is applied per token (looped
    /// depth). Defaults to the loaded checkpoint's visits.
    visits: usize,
    /// Shared KV: maps source layer index → (K, V) computed during prefill/decode.
    /// A looped model keys this per visit so a later visit cannot read an
    /// earlier visit's K/V.
    shared_kv: HashMap<usize, (Vec<f32>, Vec<f32>)>,
    /// Stats from the most recent speculative generation, if enabled.
    last_speculative_stats: Option<SpeculativeStats>,
}

impl CpuTokenGenerator {
    pub fn new(model: CpuBlockAttnResModel, max_kv_len: usize) -> Self {
        let num_layers = model.num_layers;
        let visits = model.visits.max(1);
        let (num_kv_heads, head_dim) = if let Some(layer) = model.layers.first() {
            (layer.num_kv_heads, layer.head_dim)
        } else {
            (1, model.hidden_dim)
        };

        // One slot per (visit, layer): a looped visit has its own attention
        // history, as in `CpuBlockAttnResModel::forward_prefill`.
        let kv_cache =
            CpuModelKVCache::new(num_layers * visits, max_kv_len, num_kv_heads, head_dim);

        Self {
            model,
            kv_cache,
            block_reps: Vec::new(),
            partial_count: 0,
            visits,
            shared_kv: HashMap::new(),
            last_speculative_stats: None,
        }
    }

    /// Access the underlying model.
    pub fn model(&self) -> &CpuBlockAttnResModel {
        &self.model
    }

    /// Access the KV cache.
    pub fn kv_cache(&self) -> &CpuModelKVCache {
        &self.kv_cache
    }

    /// Looped depth this generator was built with (the checkpoint's visits).
    pub fn visits(&self) -> usize {
        self.visits
    }

    /// Stats from the most recent speculative generation (None when the last
    /// call had speculative decoding disabled).
    pub fn last_speculative_stats(&self) -> Option<&SpeculativeStats> {
        self.last_speculative_stats.as_ref()
    }

    /// Reset the decode state and size the KV cache for `visits`.
    fn reset_state(&mut self, visits: usize) {
        let total = self.model.num_layers * visits.max(1);
        self.kv_cache.ensure_layers(total);
        self.kv_cache.reset_all();
        self.block_reps.clear();
        self.shared_kv.clear();
        self.partial_count = 0;
        self.visits = visits.max(1);
    }

    /// Generate tokens from a prompt.
    pub fn generate(
        &mut self,
        prompt_tokens: &[u32],
        config: &CpuGenerateConfig,
    ) -> Result<Vec<u32>> {
        if config.speculative.is_some() {
            return self.generate_speculative(prompt_tokens, config);
        }
        self.last_speculative_stats = None;
        if prompt_tokens.is_empty() {
            return Ok(Vec::new());
        }
        let visits = validate_visits(config.visits)?;
        if visits != self.model.visits.max(1) {
            tracing::warn!(
                event = "cpu_generator_visits_mismatch",
                checkpoint_visits = self.model.visits,
                config_visits = visits,
                "decode visits differ from the checkpoint's trained visits"
            );
        }

        // Reset state
        self.reset_state(visits);

        let mut logit_processor = LogitProcessor::new(config.to_logit_config());
        logit_processor.record_prompt(prompt_tokens);

        // --- Prefill ---
        let mut next_token = self.prefill(prompt_tokens, &mut logit_processor)?;
        logit_processor.record_token(next_token);

        let mut output_tokens = vec![next_token];

        if config.eos_token == Some(next_token) || output_tokens.len() >= config.max_tokens {
            return Ok(output_tokens);
        }

        // --- Decode loop ---
        for _step in 0..config.max_tokens.saturating_sub(1) {
            let token = self.decode_token(next_token, &mut logit_processor)?;
            logit_processor.record_token(token);
            output_tokens.push(token);

            if config.eos_token == Some(token) {
                break;
            }
            next_token = token;
        }

        Ok(output_tokens)
    }

    /// Capture the small CPU decode state needed to discard a rejected draft
    /// suffix while retaining an accepted prefix.
    fn capture_rollback_state(&self) -> CpuRollbackState {
        CpuRollbackState {
            block_reps: self.block_reps.clone(),
            partial_count: self.partial_count,
            shared_kv_lens: self
                .shared_kv
                .iter()
                .map(|(&k, (ks, vs))| (k, (ks.len(), vs.len())))
                .collect(),
        }
    }

    fn restore_rollback_state(&mut self, state: &CpuRollbackState) {
        self.block_reps = state.block_reps.clone();
        self.partial_count = state.partial_count;
        let mut remove = Vec::new();
        for (&k, (ks, vs)) in self.shared_kv.iter_mut() {
            if let Some(&(kl, vl)) = state.shared_kv_lens.get(&k) {
                ks.truncate(kl);
                vs.truncate(vl);
            } else {
                remove.push(k);
            }
        }
        for k in remove {
            self.shared_kv.remove(&k);
        }
    }

    /// Verify a greedy draft block against the target, then roll the KV cache
    /// and causal block/shared-KV state back to the accepted prefix. Rejected
    /// draft tokens never remain visible to subsequent decode steps.
    ///
    /// The draft tokens are fed through the existing single-token decode
    /// (`decode_impl`) in one call; there is no incremental batched-attention
    /// kernel on the CPU path yet, so this is the minimal correct verification
    /// loop, not a measured wall-clock speedup.
    fn verify_draft_greedy(
        &mut self,
        draft: &[u32],
        base_logits: &[f32],
        visits: usize,
    ) -> Result<(crate::inference::speculative::GreedyVerifyResult, usize)> {
        let initial_len = self.kv_cache.layer_ref(0).len();
        let mut states = Vec::with_capacity(draft.len() + 1);
        states.push(self.capture_rollback_state());
        let mut logits_after = Vec::with_capacity(draft.len());
        for &token in draft {
            let logits = self.decode_impl(token, visits)?;
            logits_after.push(logits);
            states.push(self.capture_rollback_state());
        }
        let result = verify_greedy_drafts(base_logits, draft, &logits_after);
        let accepted = result.accepted_drafts;
        self.restore_rollback_state(&states[accepted]);
        self.kv_cache.truncate_all(initial_len + accepted);
        Ok((result, accepted))
    }

    /// Greedy speculative generation path (default-off; reached only when
    /// `config.speculative` is `Some`). Refuses sampling/penalty logit
    /// processors by name instead of silently diverging.
    fn generate_speculative(
        &mut self,
        prompt_tokens: &[u32],
        config: &CpuGenerateConfig,
    ) -> Result<Vec<u32>> {
        if prompt_tokens.is_empty() {
            self.last_speculative_stats = Some(SpeculativeStats::default());
            return Ok(Vec::new());
        }
        let visits = validate_visits(config.visits)?;
        validate_greedy_compat(&config.to_logit_config())?;
        let spec_config = config
            .speculative
            .as_ref()
            .expect("generate_speculative called without config");
        let mut decoder = SpeculativeDecoder::new(spec_config.clone())?;

        self.reset_state(visits);
        decoder.reset_for_prompt(prompt_tokens);
        let all_logits = self.prefill_impl(prompt_tokens, visits)?;
        let vs = self.model.vocab_size;
        let mut base_logits = all_logits[(prompt_tokens.len() - 1) * vs..].to_vec();
        let mut output_tokens = Vec::new();

        while output_tokens.len() < config.max_tokens {
            let draft = decoder.propose_draft();
            if draft.is_empty() {
                let token = argmax_token(&base_logits) as u32;
                let stopped = push_generated_token(&mut output_tokens, token, config);
                if stopped {
                    break;
                }
                base_logits = self.decode_impl(token, visits)?;
                decoder.record_output_tokens(&[token]);
                continue;
            }

            let (result, _accepted) = self.verify_draft_greedy(&draft, &base_logits, visits)?;
            decoder.record_verify(&result);

            let mut stopped = false;
            for &token in &result.tokens {
                if push_generated_token(&mut output_tokens, token, config) {
                    stopped = true;
                    break;
                }
            }
            if stopped {
                break;
            }
            // `result.tokens` ends with the target's newly chosen token
            // (correction or bonus). Feed it to restore the invariant that the
            // KV cache contains the full committed context.
            let last_token = *result.tokens.last().expect("draft produced a token");
            base_logits = self.decode_impl(last_token, visits)?;
            decoder.record_output_tokens(&result.tokens);
        }

        let stats = decoder.stats();
        decoder.publish_stats();
        self.last_speculative_stats = Some(stats);
        Ok(output_tokens)
    }

    /// Prefill the prompt and return the next-token logits for its last
    /// position, without sampling.
    ///
    /// Resets the generator state, exactly as `generate` does. This is the
    /// entry point a parity test compares against the model's own forward.
    pub fn prefill_logits(
        &mut self,
        prompt_tokens: &[u32],
        config: &CpuGenerateConfig,
    ) -> Result<Vec<f32>> {
        if prompt_tokens.is_empty() {
            return Err(FerrisResError::Shape(
                "prefill_logits needs a non-empty prompt".to_string(),
            ));
        }
        let visits = validate_visits(config.visits)?;
        self.reset_state(visits);
        let logits = self.prefill_impl(prompt_tokens, visits)?;
        let vs = self.model.vocab_size;
        Ok(logits[logits.len() - vs..].to_vec())
    }

    /// Decode one token against the state left by `prefill_logits`, returning
    /// its logits without sampling.
    pub fn decode_logits(&mut self, token_id: u32, config: &CpuGenerateConfig) -> Result<Vec<f32>> {
        let visits = validate_visits(config.visits)?;
        self.decode_impl(token_id, visits)
    }

    /// Check that a restored prefix snapshot matches this generator's model
    /// and loop depth before any token is decoded from it.
    fn can_restore_prefix(
        &self,
        cache: &crate::inference::student_kv_cache::ModelKVCache,
        visits: usize,
        prompt_tokens: &[u32],
        covered_len: usize,
    ) -> bool {
        let expected_layers = self.model.num_layers * visits;
        if cache.hidden_dim != self.model.hidden_dim
            || cache.num_layers != self.model.num_layers
            || cache.ple_dim != self.model.hidden_size_per_layer_input
            || cache.layers_per_block != self.model.block_config.layers_per_block.max(1)
            || cache.layers.len() != expected_layers
            || cache.block_token_count != covered_len
            || cache.cached_token_ids.len() != covered_len
            || cache.cached_token_ids.as_slice() != &prompt_tokens[..covered_len]
            || cache.layers.iter().any(|l| l.len != covered_len)
        {
            return false;
        }
        if !self.model.block_config.boundary_layers.is_empty()
            && cache.block_reps.len() != visits
        {
            return false;
        }
        cache.layers.iter().enumerate().all(|(slot, layer)| {
            let Some(model_layer) = self.model.layers.get(slot % self.model.layers.len()) else {
                return false;
            };
            let kv_dim = model_layer.num_kv_heads * model_layer.head_dim;
            layer.hidden_dim == self.model.hidden_dim
                && layer.kv_dim == kv_dim
                && layer.k.len() >= layer.len * kv_dim
                && layer.v.len() >= layer.len * kv_dim
        })
    }

    /// Restore the generator's loop state from a prefix snapshot.
    fn restore_prefix_cache(
        &mut self,
        cache: &crate::inference::student_kv_cache::ModelKVCache,
        visits: usize,
    ) -> Result<()> {
        let max_seq = self.kv_cache.max_seq_len;
        let mut layers = Vec::with_capacity(cache.layers.len());
        for layer in &cache.layers {
            let restored =
                CpuLayerKVCache::from_parts(max_seq, layer.kv_dim, layer.len, &layer.k, &layer.v)
                    .ok_or_else(|| {
                        FerrisResError::Shape(format!(
                            "prefix_cache_snapshot_invalid: layer {} covers {} tokens with kv_dim {} (max {})",
                            layers.len(),
                            layer.len,
                            layer.kv_dim,
                            max_seq
                        ))
                    })?;
            layers.push(restored);
        }
        self.kv_cache.layers = layers;
        self.kv_cache.ensure_layers(self.model.num_layers * visits);
        self.block_reps = cache.block_reps.clone();
        self.partial_count = cache.block_token_count;
        self.visits = visits.max(1);

        // Rebuild the shared-KV source map from the restored source slots.
        self.shared_kv.clear();
        let first_shared = self
            .model
            .num_layers
            .saturating_sub(self.model.num_kv_shared_layers);
        if first_shared > 0 {
            for visit in 0..visits {
                for layer_idx in 0..self.model.num_layers {
                    let is_shared = layer_idx >= first_shared
                        && self.model.layers[layer_idx].kv_shared;
                    if is_shared {
                        continue;
                    }
                    let idx = visit * self.model.num_layers + layer_idx;
                    let layer = &self.kv_cache.layers[idx];
                    self.shared_kv
                        .insert(idx, (layer.keys().to_vec(), layer.values().to_vec()));
                }
            }
        }
        Ok(())
    }

    /// Export the current prefill state in the prefix-cache snapshot type.
    fn export_prefix_cache(
        &self,
        prompt_tokens: &[u32],
    ) -> crate::inference::student_kv_cache::ModelKVCache {
        use crate::inference::student_kv_cache::{LayerKVCache, ModelKVCache};
        let layers = self
            .kv_cache
            .layers
            .iter()
            .map(|layer| LayerKVCache {
                k: layer.keys().to_vec(),
                v: layer.values().to_vec(),
                len: layer.len(),
                hidden_dim: self.model.hidden_dim,
                kv_dim: layer.kv_dim(),
            })
            .collect();
        let ple_prefix = self.ple_prefix_for(prompt_tokens);
        ModelKVCache {
            layers,
            block_reps: self.block_reps.clone(),
            block_token_count: self.partial_count,
            shared_kv_sources: HashMap::new(),
            ple_prefix,
            cached_token_ids: prompt_tokens.to_vec(),
            hidden_dim: self.model.hidden_dim,
            num_layers: self.model.num_layers,
            ple_dim: self.model.hidden_size_per_layer_input,
            layers_per_block: self.model.block_config.layers_per_block.max(1),
        }
    }

    fn ple_prefix_for(&self, token_ids: &[u32]) -> Option<Vec<f32>> {
        let ple_dim = self.model.hidden_size_per_layer_input;
        if ple_dim == 0 || token_ids.is_empty() {
            return None;
        }
        let hidden = self.embed_tokens(token_ids);
        self.model
            .precompute_ple(&hidden, token_ids, token_ids.len(), self.model.hidden_dim, ple_dim)
    }

    /// Generate with an opt-in prefix KV session.
    ///
    /// On a hit the longest cached prefix is restored and only the suffix is
    /// decoded; on a miss (or an incompatible snapshot) the full prompt goes
    /// through the batch prefill. In both cases the full prompt is inserted as
    /// the next cached prefix. Returns `(generated_tokens, covered_len,
    /// prefilled_tokens)`.
    pub fn generate_with_prefix_session(
        &mut self,
        prompt_tokens: &[u32],
        config: &CpuGenerateConfig,
        session: &mut crate::inference::prefix_cache_wiring::PrefixSession,
    ) -> Result<(Vec<u32>, usize, usize)> {
        if prompt_tokens.is_empty() {
            return Ok((Vec::new(), 0, 0));
        }
        let visits = validate_visits(config.visits)?;
        if visits != self.model.visits.max(1) {
            tracing::warn!(
                event = "cpu_generator_visits_mismatch",
                checkpoint_visits = self.model.visits,
                config_visits = visits,
                "decode visits differ from the checkpoint's trained visits"
            );
        }

        self.reset_state(visits);
        let mut logit_processor = LogitProcessor::new(config.to_logit_config());
        logit_processor.record_prompt(prompt_tokens);

        let hit = session.lookup(prompt_tokens).filter(|hit| {
            self.can_restore_prefix(&hit.cache, visits, prompt_tokens, hit.covered_len)
        });
        let (mut sample_logits, covered_len, prefilled_tokens) = if let Some(hit) = hit {
            self.restore_prefix_cache(&hit.cache, visits)?;
            let suffix = &prompt_tokens[hit.covered_len..];
            let mut logits = Vec::new();
            for &token in suffix {
                logits = self.decode_impl(token, visits)?;
            }
            (logits, hit.covered_len, suffix.len())
        } else {
            let all = self.prefill_impl(prompt_tokens, visits)?;
            let vs = self.model.vocab_size;
            let last = all[all.len() - vs..].to_vec();
            (last, 0, prompt_tokens.len())
        };

        let exported = self.export_prefix_cache(prompt_tokens);
        // A cache insert failure (wrong shape, zero budget) must not fail the
        // request; it simply means the next call is a fresh prefill.
        if let Err(err) = session.insert(prompt_tokens, &exported) {
            tracing::warn!(event = "prefix_cache_insert_rejected", error = %err);
        }

        let mut next_token = logit_processor.process_and_sample(&mut sample_logits) as u32;
        logit_processor.record_token(next_token);

        let mut output_tokens = vec![next_token];
        if config.eos_token == Some(next_token) || output_tokens.len() >= config.max_tokens {
            return Ok((output_tokens, covered_len, prefilled_tokens));
        }

        for _step in 0..config.max_tokens.saturating_sub(1) {
            let token = self.decode_token(next_token, &mut logit_processor)?;
            logit_processor.record_token(token);
            output_tokens.push(token);
            if config.eos_token == Some(token) {
                break;
            }
            next_token = token;
        }
        Ok((output_tokens, covered_len, prefilled_tokens))
    }

    /// Prefill: process all prompt tokens in batch, fill KV cache.
    /// Returns the first sampled token.
    fn prefill(&mut self, token_ids: &[u32], logit_processor: &mut LogitProcessor) -> Result<u32> {
        let logits = self.prefill_impl(token_ids, self.visits)?;
        let vs = self.model.vocab_size;
        let seq = token_ids.len();
        let mut last = logits[(seq - 1) * vs..seq * vs].to_vec();
        Ok(logit_processor.process_and_sample(&mut last) as u32)
    }

    /// Batch forward over the prompt, filling the KV cache. Returns logits for
    /// every position (`[seq, vocab]`).
    ///
    /// Layer order matches training (`src/training/f32_trainer.rs`, the
    /// `for step in 0..cfg.visits * cfg.num_layers` loop) and the reference
    /// inference forward (`CpuBlockAttnResModel::forward`): the stored stack
    /// runs `visits` times in order, block prefix sums accumulate across
    /// visits, and each visit owns its KV slots.
    fn prefill_impl(&mut self, token_ids: &[u32], visits: usize) -> Result<Vec<f32>> {
        let seq = token_ids.len();
        let hd = self.model.hidden_dim;
        self.kv_cache.ensure_layers(self.model.num_layers * visits);

        // 1. Embedding with Gemma scaling
        let mut hidden = self.embed_tokens(token_ids);

        // 2. Causal block state: per-position prefix sums for the prompt.
        let boundaries = &self.model.block_config.boundary_layers;
        let has_blocks = !boundaries.is_empty();
        let lpb = self.model.block_config.layers_per_block.max(1);
        let num_entries = boundaries.len() + 1;
        let mut prefix_sums: Vec<Vec<f32>> = if has_blocks {
            vec![vec![0.0f32; seq * hd]; num_entries]
        } else {
            Vec::new()
        };
        if has_blocks {
            prefix_sums[0] = embedding_prefix(&hidden, seq, hd);
        }
        self.partial_count = seq;

        // 3. Pre-compute PLE inputs
        let ple_dim = self.model.hidden_size_per_layer_input;
        let ple_precomputed = self
            .model
            .precompute_ple(&hidden, token_ids, seq, hd, ple_dim);

        // 4. Per-layer forward with KV caching, repeated `visits` times.
        let first_shared_layer = self
            .model
            .num_layers
            .saturating_sub(self.model.num_kv_shared_layers);
        let num_layers = self.model.num_layers;

        for visit in 0..visits {
            for layer_idx in 0..num_layers {
                let cache_idx = visit * num_layers + layer_idx;
                // Get PLE slice for this layer (the same per-layer PLE input on
                // every visit, as in the reference forward).
                let ple_slice = ple_precomputed.as_ref().map(|pre| {
                    let mut slice = vec![0.0f32; seq * ple_dim];
                    for t in 0..seq {
                        let src = t * self.model.num_layers * ple_dim + layer_idx * ple_dim;
                        let dst = t * ple_dim;
                        for d in 0..ple_dim {
                            slice[dst + d] = pre[src + d];
                        }
                    }
                    slice
                });

                // Determine KV sharing. The source is resolved inside the same
                // visit, so a visit never reads an earlier visit's K/V.
                let layer_kv_shared = self.model.layers[layer_idx].kv_shared;
                let is_shared =
                    layer_idx >= first_shared_layer && first_shared_layer > 0 && layer_kv_shared;
                let shared = if is_shared {
                    let source = CpuBlockAttnResModel::kv_shared_source_layer(
                        layer_idx,
                        first_shared_layer,
                        &self.model.layers,
                    );
                    self.shared_kv
                        .get(&(visit * num_layers + source))
                        .map(|(sk, sv)| (sk.as_slice(), sv.as_slice()))
                } else {
                    None
                };

                let (k, v) = self.model.layers[layer_idx].forward_full(
                    &mut hidden,
                    ple_slice.as_ref().map(|s| s.as_slice()),
                    shared,
                );

                // Cache K/V. A shared layer appends its source's K/V so its
                // own attention reads the same history.
                if let Some((sk, sv)) = shared {
                    self.kv_cache.layer(cache_idx).append(sk, sv, seq);
                } else if !k.is_empty() {
                    self.kv_cache.layer(cache_idx).append(&k, &v, seq);
                    if first_shared_layer > 0 {
                        self.shared_kv.insert(cache_idx, (k, v));
                    }
                }

                // Causal block tracking (same rule as CpuBlockAttnResModel):
                // the prefix sums are shared by every visit, so a later visit's
                // boundary sees the earlier visits' block outputs.
                if has_blocks {
                    let bi = block_index_of_layer(boundaries, layer_idx);
                    add_layer_prefix(&mut prefix_sums[bi + 1], &hidden, seq, hd);
                    if self.model.is_block_boundary(layer_idx) {
                        let means = prefix_means(&prefix_sums, bi + 1, seq, hd, lpb);
                        let inter_out = self.model.inter_block_attention(&hidden, &means, seq);
                        for i in 0..seq * hd {
                            hidden[i] += inter_out[i];
                        }
                    }
                }
            }

            // Snapshot the prompt prefix sums as visit `v` leaves them, so
            // decode can reproduce the same visit-major view per visit.
            if has_blocks {
                self.block_reps.push(
                    prefix_sums
                        .iter()
                        .map(|entry| entry[(seq - 1) * hd..].to_vec())
                        .collect(),
                );
            }
        }

        // 5. Final norm + LM head
        Ok(self.compute_logits(&hidden, seq))
    }

    /// Decode a single token using cached K/V.
    fn decode_token(&mut self, token_id: u32, logit_processor: &mut LogitProcessor) -> Result<u32> {
        let mut logits = self.decode_impl(token_id, self.visits)?;
        Ok(logit_processor.process_and_sample(&mut logits) as u32)
    }

    /// Single-token forward against the cached prefix. Returns `[vocab]`
    /// logits.
    fn decode_impl(&mut self, token_id: u32, visits: usize) -> Result<Vec<f32>> {
        let hd = self.model.hidden_dim;
        let num_layers = self.model.num_layers;
        self.kv_cache.ensure_layers(num_layers * visits);
        let pos = self.kv_cache.layer_ref(0).len();

        // 1. Embed single token
        let mut hidden = self.embed_tokens(&[token_id]);

        // Causal block state. `block_reps[v]` is the prompt prefix sum after
        // visits `0..=v`. For this token, `token_contrib[e]` accumulates the
        // token's own block contributions visit by visit, and `cur[e]` (inside
        // the visit loop) is the running sum a boundary in that visit must
        // see: `block_reps[v][e] + token_contrib[e]`.
        let boundaries = self.model.block_config.boundary_layers.clone();
        let has_blocks = !boundaries.is_empty();
        let lpb = self.model.block_config.layers_per_block.max(1);

        let mut token_contrib: Vec<Vec<f32>> = Vec::new();
        if has_blocks {
            if self.block_reps.is_empty() {
                self.block_reps = vec![vec![vec![0.0f32; hd]; boundaries.len() + 1]];
            }
            if self.block_reps[0].len() < boundaries.len() + 1 {
                self.block_reps[0] = vec![vec![0.0f32; hd]; boundaries.len() + 1];
            }
            self.partial_count += 1;
            token_contrib = vec![vec![0.0f32; hd]; boundaries.len() + 1];
            // Entry 0 is the embedding sum; it is added once, not per visit.
            for d in 0..hd {
                token_contrib[0][d] += hidden[d];
            }
        }

        // 2. PLE for single token
        let ple_dim = self.model.hidden_size_per_layer_input;
        let ple_precomputed = self
            .model
            .precompute_ple(&hidden, &[token_id], 1, hd, ple_dim);

        // 3. Per-layer decode, `visits` times over the stored stack.
        let first_shared_layer = self
            .model
            .num_layers
            .saturating_sub(self.model.num_kv_shared_layers);

        // Collect per-layer info needed for decode (avoids borrowing model.layers while mutating self)
        let layer_info: Vec<(bool, bool)> = (0..num_layers)
            .map(|idx| {
                let kv_shared = idx >= first_shared_layer
                    && first_shared_layer > 0
                    && self.model.layers[idx].kv_shared;
                let is_boundary = self.model.is_block_boundary(idx);
                (kv_shared, is_boundary)
            })
            .collect();

        let mut new_snapshots: Vec<Vec<Vec<f32>>> = Vec::new();

        for visit in 0..visits {
            let mut cur: Vec<Vec<f32>> = Vec::new();
            if has_blocks {
                let snapshot = self
                    .block_reps
                    .get(visit)
                    .or_else(|| self.block_reps.last())
                    .expect("block state was initialised above");
                cur = snapshot
                    .iter()
                    .zip(token_contrib.iter())
                    .map(|(sum, contribution)| {
                        sum.iter()
                            .zip(contribution.iter())
                            .map(|(s, c)| s + c)
                            .collect()
                    })
                    .collect();
            }

            for layer_idx in 0..num_layers {
                let (kv_shared, is_boundary) = layer_info[layer_idx];

                let ple_slice = ple_precomputed.as_ref().map(|pre| {
                    let mut slice = vec![0.0f32; ple_dim];
                    let src = layer_idx * ple_dim;
                    slice.copy_from_slice(&pre[src..src + ple_dim]);
                    slice
                });

                hidden = self.decode_layer_forward(
                    visit,
                    layer_idx,
                    &hidden,
                    ple_slice.as_deref(),
                    pos,
                    kv_shared,
                );

                // Causal block tracking and inter-block attention, visit by
                // visit, exactly as the visit-major training forward does.
                if has_blocks {
                    let bi = block_index_of_layer(&boundaries, layer_idx);
                    let entry = bi + 1;
                    for d in 0..hd {
                        token_contrib[entry][d] += hidden[d];
                        cur[entry][d] += hidden[d];
                    }
                    if is_boundary {
                        let means = running_means(&cur, entry, self.partial_count, lpb);
                        let inter_out = self.model.inter_block_attention_single(&hidden, &means);
                        for d in 0..hd {
                            hidden[d] += inter_out[d];
                        }
                    }
                }
            }

            if has_blocks {
                new_snapshots.push(cur);
            }
        }

        if has_blocks {
            // Advance the prompt state by this token for every visit.
            self.block_reps = new_snapshots;
        }

        // 4. Final norm + LM head
        Ok(self.compute_logits(&hidden, 1))
    }

    /// Single-layer decode forward: compute attention with cached K/V.
    ///
    /// This is the core decode hot path. For seq=1:
    /// - Compute Q, new K, new V for the single token
    /// - Append new K, V to cache
    /// - Compute attention against full cached K, V
    /// - Apply FFN, PLE, layer scalar
    fn decode_layer_forward(
        &mut self,
        visit: usize,
        layer_idx: usize,
        hidden: &[f32], // [1, hd]
        ple_input: Option<&[f32]>,
        pos: usize,
        kv_shared: bool,
    ) -> Vec<f32> {
        let num_layers = self.model.num_layers;
        let cache_idx = visit * num_layers + layer_idx;
        let hd = self.model.layers[layer_idx].hidden_dim;
        let nh = self.model.layers[layer_idx].num_heads;
        let nkv = self.model.layers[layer_idx].num_kv_heads;
        let head_d = self.model.layers[layer_idx].head_dim;
        let q_dim = nh * head_d;
        let kv_dim = nkv * head_d;
        let rope_theta = self.model.layers[layer_idx].rope_theta;
        let partial_rotary_factor = self.model.layers[layer_idx].partial_rotary_factor;
        let layer_scalar = self.model.layers[layer_idx].layer_scalar;

        // === Attention ===
        let residual = hidden.to_vec();

        // Pre-attention norm
        let normed = self.model.layers[layer_idx].attn_norm.forward(hidden);

        // Q projection + per-head norm + RoPE
        let mut q = self.model.layers[layer_idx].q_proj.forward(&normed, 1);
        q = per_head_rms_norm(
            &q,
            self.model.layers[layer_idx].q_norm.weight(),
            1,
            nh,
            head_d,
        );
        apply_rope(
            &mut q,
            1,
            nh,
            head_d,
            pos,
            rope_theta,
            partial_rotary_factor,
        );

        // K/V: compute new K/V for this token
        let (new_k, new_v) = if kv_shared {
            // Shared layer: get K/V from the same visit's shared source.
            let first_shared = self
                .model
                .num_layers
                .saturating_sub(self.model.num_kv_shared_layers);
            let source = CpuBlockAttnResModel::kv_shared_source_layer(
                layer_idx,
                first_shared,
                &self.model.layers,
            );
            if let Some((sk, sv)) = self.shared_kv.get(&(visit * num_layers + source)) {
                let k_slice = sk[pos * kv_dim..(pos + 1) * kv_dim].to_vec();
                let v_slice = sv[pos * kv_dim..(pos + 1) * kv_dim].to_vec();
                (k_slice, v_slice)
            } else {
                (vec![0.0f32; kv_dim], vec![0.0f32; kv_dim])
            }
        } else {
            let mut k = self.model.layers[layer_idx].k_proj.forward(&normed, 1);
            let v_raw = self.model.layers[layer_idx].v_proj.forward(&normed, 1);
            k = per_head_rms_norm(
                &k,
                self.model.layers[layer_idx].k_norm.weight(),
                1,
                nkv,
                head_d,
            );
            let v = per_head_rms_norm_no_scale(&v_raw, 1, nkv, head_d);
            apply_rope_gqa(
                &mut k,
                1,
                nkv,
                head_d,
                pos,
                rope_theta,
                partial_rotary_factor,
            );
            (k, v)
        };

        // Append new K/V to cache
        self.kv_cache.layer(cache_idx).append(&new_k, &new_v, 1);

        // Store non-shared K/V for future KV sharing within this visit
        if !kv_shared {
            let first_shared = self
                .model
                .num_layers
                .saturating_sub(self.model.num_kv_shared_layers);
            if first_shared > 0 {
                if let Some((existing_k, existing_v)) = self.shared_kv.get_mut(&cache_idx) {
                    existing_k.extend_from_slice(&new_k);
                    existing_v.extend_from_slice(&new_v);
                } else {
                    self.shared_kv
                        .insert(cache_idx, (new_k.clone(), new_v.clone()));
                }
            }
        }

        // Get all cached K/V for attention
        let cache = self.kv_cache.layer_ref(cache_idx);
        let all_k = cache.keys().to_vec();
        let all_v = cache.values().to_vec();
        let total_len = cache.len();
        let _total_len = total_len;

        // Attention: q [1, q_dim], k [total_len, kv_dim], v [total_len, kv_dim]
        let attn_out = self.model.layers[layer_idx].cpu_attention(
            &q, &all_k, &all_v, 1, total_len, nh, nkv, head_d, q_dim, kv_dim,
        );

        // Post-attention norm
        let attn_out = self.model.layers[layer_idx]
            .post_attn_norm
            .forward(&attn_out);

        // Residual
        let mut hidden: Vec<f32> = residual
            .iter()
            .zip(attn_out.iter())
            .map(|(&r, &a)| r + a)
            .collect();

        // === FFN ===
        let residual2 = hidden.clone();
        let normed2 = self.model.layers[layer_idx].pre_ffn_norm.forward(&hidden);

        let ffn_out = if let Some(ref moe) = self.model.layers[layer_idx].moe {
            moe.forward(&normed2, 1)
        } else {
            self.model.layers[layer_idx].cpu_ffn(&normed2, 1)
        };
        let ffn_out = self.model.layers[layer_idx].post_ffn_norm.forward(&ffn_out);

        for i in 0..hd {
            hidden[i] = residual2[i] + ffn_out[i];
        }

        // PLE injection
        if let Some(ple_slice) = ple_input {
            if let (Some(ref gate), Some(ref proj), Some(ref norm)) = (
                &self.model.layers[layer_idx].ple_input_gate,
                &self.model.layers[layer_idx].ple_projection,
                &self.model.layers[layer_idx].ple_post_norm,
            ) {
                let gate_out = gate.forward(&hidden, 1);
                let gate_gelu: Vec<f32> = gate_out.iter().map(|&x| gelu_tanh(x)).collect();
                let mut gated = vec![0.0f32; ple_slice.len()];
                for i in 0..ple_slice.len() {
                    gated[i] = gate_gelu[i] * ple_slice[i];
                }
                let proj_out = proj.forward(&gated, 1);
                let ple_final = norm.forward(&proj_out);
                for i in 0..hd {
                    hidden[i] += ple_final[i];
                }
            }
        }

        // Layer scalar
        if layer_scalar != 1.0 {
            for h in hidden.iter_mut() {
                *h *= layer_scalar;
            }
        }

        hidden
    }

    /// Embed tokens with Gemma scaling.
    fn embed_tokens(&self, token_ids: &[u32]) -> Vec<f32> {
        let seq = token_ids.len();
        let hd = self.model.hidden_dim;
        let mut hidden = vec![0.0f32; seq * hd];

        for (t, &tid) in token_ids.iter().enumerate() {
            let id = tid as usize;
            if id * hd + hd <= self.model.embed_tokens.len() {
                for d in 0..hd {
                    hidden[t * hd + d] = self.model.embed_tokens[id * hd + d];
                }
            }
        }
        let scale = (hd as f32).sqrt();
        for h in hidden.iter_mut() {
            *h *= scale;
        }
        hidden
    }

    /// Compute logits from hidden states: final norm + LM head + softcapping.
    ///
    /// Delegates to `CpuBlockAttnResModel::head_logits`, so a checkpoint with a
    /// tied head (`lm_head` empty) decodes with `h @ embed^T` exactly as the
    /// model's own forward does.
    fn compute_logits(&self, hidden: &[f32], seq: usize) -> Vec<f32> {
        let hd = self.model.hidden_dim;

        let normed = rms_norm(hidden, &self.model.final_norm, hd, 1e-6);
        let mut logits = self.model.head_logits(&normed, seq);

        if let Some(cap) = self.model.final_logit_softcapping {
            for l in logits.iter_mut() {
                *l = (*l / cap).tanh() * cap;
            }
        }
        logits
    }
}

/// Small CPU state snapshotted per draft token for rollback.
struct CpuRollbackState {
    block_reps: Vec<Vec<Vec<f32>>>,
    partial_count: usize,
    shared_kv_lens: HashMap<usize, (usize, usize)>,
}

/// Push one generated token and report whether generation must stop (EOS or
/// token budget reached). Matches the non-speculative loop, which includes the
/// EOS token in the returned sequence and stops after it.
fn push_generated_token(
    output: &mut Vec<u32>,
    token: u32,
    config: &CpuGenerateConfig,
) -> bool {
    output.push(token);
    config.eos_token == Some(token) || output.len() >= config.max_tokens
}

/// Reject a zero visit count instead of silently applying the stack once.
fn validate_visits(visits: usize) -> Result<usize> {
    if visits == 0 {
        return Err(FerrisResError::Shape(
            "CpuGenerateConfig.visits must be > 0".to_string(),
        ));
    }
    Ok(visits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpu_layer_kv_cache_append_and_read() {
        let mut cache = CpuLayerKVCache::new(16, 2, 4);
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());

        // Append 3 tokens: K and V each [3, 8]
        let k: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let v: Vec<f32> = (24..48).map(|i| i as f32).collect();
        cache.append(&k, &v, 3);

        assert_eq!(cache.len(), 3);
        assert_eq!(cache.keys().len(), 3 * 8);
        assert_eq!(cache.values().len(), 3 * 8);

        // Check first position
        assert!((cache.keys()[0] - 0.0).abs() < 1e-6);
        assert!((cache.keys()[7] - 7.0).abs() < 1e-6);
        assert!((cache.values()[0] - 24.0).abs() < 1e-6);

        // Append 2 more
        let k2 = vec![1.0f32; 16];
        let v2 = vec![2.0f32; 16];
        cache.append(&k2, &v2, 2);
        assert_eq!(cache.len(), 5);

        // Position 3 should be k2's first element
        assert!((cache.keys()[3 * 8] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_cpu_layer_kv_cache_reset() {
        let mut cache = CpuLayerKVCache::new(16, 1, 4);
        cache.append(&[1.0; 4], &[2.0; 4], 1);
        assert_eq!(cache.len(), 1);
        cache.reset();
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    #[test]
    fn test_cpu_model_kv_cache() {
        let mut cache = CpuModelKVCache::new(4, 16, 2, 8);
        assert_eq!(cache.num_layers(), 4);

        cache.layer(0).append(&[1.0; 16], &[2.0; 16], 1);
        cache.layer(1).append(&[3.0; 16], &[4.0; 16], 1);
        assert_eq!(cache.layer_ref(0).len(), 1);
        assert_eq!(cache.layer_ref(1).len(), 1);

        cache.reset_all();
        assert_eq!(cache.layer_ref(0).len(), 0);
        assert_eq!(cache.layer_ref(1).len(), 0);
    }

    #[test]
    fn test_cpu_generate_config_default() {
        let config = CpuGenerateConfig::default();
        assert!((config.temperature - 1.0).abs() < 0.01);
        assert_eq!(config.max_tokens, 128);
        assert_eq!(config.max_kv_len, 4096);
    }

    #[test]
    fn test_cpu_generate_config_to_logit_config() {
        let config = CpuGenerateConfig {
            temperature: 0.7,
            top_k: 50,
            top_p: 0.9,
            repetition_penalty: 1.2,
            frequency_penalty: 0.5,
            presence_penalty: 0.3,
            repetition_window: 64,
            ..Default::default()
        };
        let lc = config.to_logit_config();
        assert!((lc.temperature - 0.7).abs() < 0.01);
        assert_eq!(lc.top_k, 50);
    }

    #[test]
    #[should_panic(expected = "KV cache overflow")]
    fn test_cpu_kv_cache_overflow() {
        let mut cache = CpuLayerKVCache::new(4, 1, 4);
        cache.append(&[0.0; 20], &[0.0; 20], 5); // 5 > max 4
    }

    #[test]
    fn test_cpu_layer_kv_cache_sequential_append() {
        let mut cache = CpuLayerKVCache::new(10, 1, 2);
        // Append 3, then 2, then 1
        cache.append(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[0.1; 6], 3);
        cache.append(&[7.0, 8.0, 9.0, 10.0], &[0.2; 4], 2);
        cache.append(&[11.0, 12.0], &[0.3; 2], 1);
        assert_eq!(cache.len(), 6);

        // Verify positions
        let keys = cache.keys();
        assert!((keys[0] - 1.0).abs() < 1e-6);
        assert!((keys[1] - 2.0).abs() < 1e-6);
        assert!((keys[2] - 3.0).abs() < 1e-6);
        assert!((keys[3] - 4.0).abs() < 1e-6);
        assert!((keys[4] - 5.0).abs() < 1e-6);
        assert!((keys[5] - 6.0).abs() < 1e-6);
        assert!((keys[6] - 7.0).abs() < 1e-6);
        assert!((keys[7] - 8.0).abs() < 1e-6);
        assert!((keys[8] - 9.0).abs() < 1e-6);
        assert!((keys[9] - 10.0).abs() < 1e-6);
        assert!((keys[10] - 11.0).abs() < 1e-6);
        assert!((keys[11] - 12.0).abs() < 1e-6);
    }

    // -----------------------------------------------------------------
    // Looped-decode fixtures and parity tests
    // -----------------------------------------------------------------

    /// Deterministic PRNG so a fixed seed reproduces the same tiny model.
    struct SplitMix64(u64);

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn unit(&mut self) -> f32 {
            (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
        }
        /// Uniform weights in `[-scale, scale)`.
        fn weights(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| (self.unit() * 2.0 - 1.0) * scale).collect()
        }
        /// RMSNorm weights near 1.
        fn norm(&mut self, n: usize) -> Vec<f32> {
            (0..n)
                .map(|_| 1.0 + (self.unit() * 2.0 - 1.0) * 0.2)
                .collect()
        }
    }

    /// Tiny trained-shape model: 2 stored layers, one block boundary, optional
    /// top-1 MoE FFN, `visits` applications of the stored stack, and a stored
    /// (non-tied) LM head.
    fn tiny_model(seed: u64, visits: usize, moe: bool) -> CpuBlockAttnResModel {
        use crate::model::cpu_block_attn_res::{BlockConfig, CpuBlockAttnResLayer, KvSharing};
        use crate::model::cpu_linear::{CpuLinear, CpuRmsNorm};
        use crate::model::cpu_moe::{CpuMoELayer, TernaryExpert};

        let mut rng = SplitMix64::new(seed);
        let hd = 8usize;
        let vs = 24usize;
        let num_layers = 2usize;
        let nh = 2usize;
        let nkv = 1usize;
        let head_dim = 4usize;
        let q_dim = nh * head_dim;
        let kv_dim = nkv * head_dim;
        let inter = 12usize;
        let wscale = 0.6f32;

        let layers: Vec<CpuBlockAttnResLayer> = (0..num_layers)
            .map(|idx| {
                let moe_layer = if moe {
                    let mut m = CpuMoELayer::new(hd, inter, 2, 1);
                    // Trainer top-1 semantics: scale by the raw softmax
                    // probability, do not renormalise a single expert to 1.
                    m.renormalize_topk = false;
                    m.gate_weights = rng.weights(2 * hd, 0.5);
                    for e in 0..2 {
                        let g = rng.weights(inter * hd, wscale);
                        let u = rng.weights(inter * hd, wscale);
                        let d = rng.weights(hd * inter, wscale);
                        m.expert_gate[e] = TernaryExpert::from_fp32(&g, inter, hd);
                        m.expert_up[e] = TernaryExpert::from_fp32(&u, inter, hd);
                        m.expert_down[e] = TernaryExpert::from_fp32(&d, hd, inter);
                    }
                    Some(m)
                } else {
                    None
                };
                let (ffn_gate, ffn_up, ffn_down) = if moe {
                    (None, None, None)
                } else {
                    (
                        Some(CpuLinear::from_weight(
                            rng.weights(inter * hd, wscale),
                            hd,
                            inter,
                        )),
                        Some(CpuLinear::from_weight(
                            rng.weights(inter * hd, wscale),
                            hd,
                            inter,
                        )),
                        Some(CpuLinear::from_weight(
                            rng.weights(hd * inter, wscale),
                            inter,
                            hd,
                        )),
                    )
                };
                CpuBlockAttnResLayer {
                    layer_number: idx,
                    hidden_dim: hd,
                    num_heads: nh,
                    num_kv_heads: nkv,
                    head_dim,
                    intermediate_dim: inter,
                    attn_norm: CpuRmsNorm::from_weight(rng.norm(hd), 1e-6),
                    q_proj: CpuLinear::from_weight(rng.weights(q_dim * hd, wscale), hd, q_dim),
                    k_proj: CpuLinear::from_weight(rng.weights(kv_dim * hd, wscale), hd, kv_dim),
                    v_proj: CpuLinear::from_weight(rng.weights(kv_dim * hd, wscale), hd, kv_dim),
                    out_proj: CpuLinear::from_weight(rng.weights(hd * q_dim, wscale), q_dim, hd),
                    q_norm: CpuRmsNorm::from_weight(rng.norm(head_dim), 1e-6),
                    k_norm: CpuRmsNorm::from_weight(rng.norm(head_dim), 1e-6),
                    v_norm: CpuRmsNorm::from_weight(vec![1.0f32; head_dim], 1e-6),
                    post_attn_norm: CpuRmsNorm::from_weight(rng.norm(hd), 1e-6),
                    pre_ffn_norm: CpuRmsNorm::from_weight(rng.norm(hd), 1e-6),
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                    moe: moe_layer,
                    post_ffn_norm: CpuRmsNorm::from_weight(rng.norm(hd), 1e-6),
                    layer_scalar: 0.8 + 0.1 * idx as f32,
                    ple_input_gate: None,
                    ple_projection: None,
                    ple_post_norm: None,
                    rope_theta: 10_000.0,
                    partial_rotary_factor: 1.0,
                    use_gelu: false,
                    kv_shared: false,
                }
            })
            .collect();

        let mut attn_res_proj = rng.weights(hd * hd, 0.2);
        // The inference forward does not read `attn_res_proj` today; keep it
        // non-zero so a future change is caught by the parity test.
        attn_res_proj[0] = 0.1;

        CpuBlockAttnResModel {
            layers,
            embed_tokens: rng.weights(vs * hd, 0.5),
            lm_head: rng.weights(hd * vs, 0.5),
            final_norm: rng.norm(hd),
            hidden_dim: hd,
            vocab_size: vs,
            num_layers,
            visits,
            kv_sharing: KvSharing::PerVisit,
            local_window: 0,
            final_logit_softcapping: None,
            ple_model_projection: None,
            ple_projection_norm: None,
            embed_tokens_per_layer: None,
            hidden_size_per_layer_input: 0,
            num_kv_shared_layers: 0,
            block_config: BlockConfig {
                num_blocks: 1,
                layers_per_block: 2,
                boundary_layers: vec![1],
                attn_res_proj,
                attn_res_norm: rng.norm(hd),
            },
            lora_manager: None,
        }
    }

    fn decode_config(visits: usize, max_tokens: usize) -> CpuGenerateConfig {
        CpuGenerateConfig {
            temperature: 0.0,
            max_tokens,
            visits,
            ..Default::default()
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "logit vector length differs");
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// The test this task exists for: decode must agree with the trainer's
    /// forward pass on the trained shape (looped depth + top-1 MoE + block
    /// inter-attention). The reference is `CpuBlockAttnResModel::forward`,
    /// which `src/training/f32_trainer.rs` asserts its own forward equals; a
    /// generator that applies the loop differently produces logits no test
    /// would otherwise catch.
    #[test]
    fn cpu_generator_decode_matches_model_forward_looped_moe() {
        let visits = 3;
        let model = tiny_model(0xC0FF_EE05, visits, true);
        let vs = model.vocab_size;
        let num_layers = model.num_layers;

        let prefix: Vec<u32> = vec![1, 5, 2, 7, 0];
        let decoded: [u32; 3] = [3, 11, 8];
        let mut full_input = prefix.clone();
        full_input.extend_from_slice(&decoded);

        // Reference forward over prefix + the decoded tokens.
        let reference = model.forward(&full_input);

        let mut gen = CpuTokenGenerator::new(model, 64);
        let cfg = decode_config(visits, 8);

        // Prefill: batch over the same prefix.
        let got_prefix = gen.prefill_logits(&prefix, &cfg).expect("prefill");
        let ref_prefix = &reference[(prefix.len() - 1) * vs..prefix.len() * vs];
        let prefill_diff = max_abs_diff(&got_prefix, ref_prefix);
        assert!(
            prefill_diff <= 1e-5,
            "prefill logits differ from forward by {prefill_diff}"
        );

        // Decode: one token at a time against the cached prefix. The block
        // state must be visit-major for every step, not just the first.
        for (i, &token) in decoded.iter().enumerate() {
            let got = gen.decode_logits(token, &cfg).expect("decode");
            let pos = prefix.len() + i;
            let expected = &reference[pos * vs..(pos + 1) * vs];
            let diff = max_abs_diff(&got, expected);
            assert!(
                diff <= 1e-3,
                "decode logits at position {pos} differ from forward by {diff}"
            );
        }

        // One KV slot per (visit, layer).
        assert_eq!(gen.kv_cache().num_layers(), num_layers * visits);
    }

    /// `CpuTokenGenerator` is the reference visit-major implementation. The
    /// model's cached decode must agree with it over the same prefix and the
    /// same visits, so the two cannot drift apart again.
    #[test]
    fn cpu_generator_and_model_decode_agree() {
        use crate::inference::student_kv_cache::ModelKVCache;

        let prefix: Vec<u32> = vec![1, 5, 2, 7, 0];
        let decoded: [u32; 3] = [3, 11, 8];

        for moe in [false, true] {
            for visits in 1..=3 {
                let seed = 0xC0FF_EE09 + visits as u64 + if moe { 0x100 } else { 0 };
                let reference_model = tiny_model(seed, visits, moe);
                let gen_model = tiny_model(seed, visits, moe);
                let vs = reference_model.vocab_size;
                let kv_dim =
                    reference_model.layers[0].num_kv_heads * reference_model.layers[0].head_dim;
                let kv_dims = vec![kv_dim; reference_model.num_layers];
                let mut cache = ModelKVCache::new(
                    reference_model.num_layers,
                    reference_model.hidden_dim,
                    &kv_dims,
                    reference_model.block_config.layers_per_block,
                    0,
                );

                // Reference cached decode: model prefill + model forward_decode.
                let model_prefill_all = reference_model.forward_prefill(&prefix, &mut cache);
                let model_prefill = &model_prefill_all[(prefix.len() - 1) * vs..prefix.len() * vs];
                let mut model_decodes: Vec<Vec<f32>> = Vec::new();
                for &token in &decoded {
                    model_decodes.push(reference_model.forward_decode(token, &mut cache));
                }

                // Generator uses the same checkpoint and its own cache.
                let mut gen = CpuTokenGenerator::new(gen_model, 64);
                let cfg = decode_config(visits, 8);
                let generator_prefill = gen.prefill_logits(&prefix, &cfg).expect("prefill");

                let prefill_diff = max_abs_diff(&generator_prefill, model_prefill);
                assert!(
                    prefill_diff <= 1e-4,
                    "generator/model prefill differ by {prefill_diff} (visits={visits}, moe={moe})"
                );

                for (i, &token) in decoded.iter().enumerate() {
                    let generator = gen.decode_logits(token, &cfg).expect("decode");
                    let diff = max_abs_diff(&generator, &model_decodes[i]);
                    assert!(
                        diff <= 1e-4,
                        "generator/model decode differ by {diff} at step {i} (visits={visits}, moe={moe})"
                    );
                }
            }
        }
    }

    /// A model trained at 4 visits must change when decoded at 1, and the
    /// 4-visit decode must match the model's own 4-visit forward. Proves the
    /// knob is wired rather than ignored.
    #[test]
    fn cpu_generator_visits_change_output() {
        let visits = 4;
        let model = tiny_model(0xC0FF_EE06, visits, true);
        let vs = model.vocab_size;
        let prefix: Vec<u32> = vec![2, 9, 4, 1];

        let reference = model.forward(&prefix);
        let ref_last = &reference[(prefix.len() - 1) * vs..];

        let mut gen = CpuTokenGenerator::new(model, 64);

        let one = gen
            .prefill_logits(&prefix, &decode_config(1, 4))
            .expect("visits 1");
        let four = gen
            .prefill_logits(&prefix, &decode_config(4, 4))
            .expect("visits 4");

        let four_diff = max_abs_diff(&four, ref_last);
        assert!(
            four_diff <= 1e-5,
            "visits=4 decode must match the model's 4-visit forward, diff {four_diff}"
        );

        let knob_diff = max_abs_diff(&one, &four);
        assert!(
            knob_diff > 1e-3,
            "visits=1 and visits=4 must differ on a model trained at 4, diff {knob_diff}"
        );
    }

    /// A checkpoint's visits must survive save → load → decode, so a saved
    /// model decodes as it was trained without re-passing `--visits`.
    #[test]
    fn cpu_generator_checkpoint_visits_roundtrip() {
        use crate::model::checkpoint::{load_model, save_model};

        let visits = 4;
        let model = tiny_model(0xC0FF_EE07, visits, false);
        let vs = model.vocab_size;
        let prefix: Vec<u32> = vec![3, 1, 4, 1, 5];

        let dir = std::env::temp_dir().join(format!(
            "frs-cpugen-visits-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix_path = dir.join("model").to_string_lossy().to_string();

        save_model(&model, &prefix_path).expect("save");
        let loaded = load_model(&prefix_path).expect("load");
        assert_eq!(
            loaded.visits, visits,
            "visits must round-trip in the checkpoint"
        );

        let reference = loaded.forward(&prefix);
        let ref_last = &reference[(prefix.len() - 1) * vs..];

        // Default the generation config to the checkpoint's visits, as
        // `infer` does when `--visits` is absent.
        let cfg = CpuGenerateConfig {
            visits: loaded.visits,
            ..Default::default()
        };

        let mut gen = CpuTokenGenerator::new(loaded, 64);
        let got = gen.prefill_logits(&prefix, &cfg).expect("decode");
        let diff = max_abs_diff(&got, ref_last);
        assert!(
            diff <= 1e-5,
            "decoding a loaded checkpoint must match its forward, diff {diff}"
        );

        let _ = std::fs::remove_file(format!("{}.safetensors", prefix_path));
        let _ = std::fs::remove_file(format!("{}.json", prefix_path));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `visits = 0` is a configuration error, not "apply once".
    #[test]
    fn cpu_generator_rejects_zero_visits() {
        let model = tiny_model(0xC0FF_EE08, 1, false);
        let mut gen = CpuTokenGenerator::new(model, 16);
        let err = gen
            .prefill_logits(&[0, 1], &decode_config(0, 1))
            .expect_err("visits = 0 must fail");
        assert!(format!("{err}").contains("visits must be > 0"), "got {err}");
    }

    // -----------------------------------------------------------------
    // Speculative decoding (ngram-mod) tests
    // -----------------------------------------------------------------

    use crate::inference::speculative::NgramModConfig;

    fn spec_cfg(n_match: usize, n_min: usize, n_max: usize) -> SpeculativeConfig {
        let ngram_mod = NgramModConfig {
            table_bits: 10,
            n_match,
            n_min,
            n_max,
            shared_pool: false,
        };
        SpeculativeConfig {
            draft_length: n_max,
            ngram_mod,
            ..Default::default()
        }
    }

    /// Copy-last-token toy model: all projections are zero, embeddings and the
    /// LM head are one-hot identities. Greedy decoding emits the last token
    /// forever, which lets tests force hit/miss/partial-accept scenarios with
    /// deterministic prompts.
    fn copy_model(vocab: usize) -> CpuBlockAttnResModel {
        use crate::model::cpu_block_attn_res::{BlockConfig, CpuBlockAttnResLayer, KvSharing};
        use crate::model::cpu_linear::{CpuLinear, CpuRmsNorm};

        let hd = vocab;
        let nh = 2usize;
        let nkv = 1usize;
        let head_dim = hd / nh;
        let q_dim = nh * head_dim;
        let kv_dim = nkv * head_dim;
        let inter = 4usize;
        let ones = |n: usize| vec![1.0f32; n];
        let layer = CpuBlockAttnResLayer {
            layer_number: 0,
            hidden_dim: hd,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim,
            intermediate_dim: inter,
            attn_norm: CpuRmsNorm::from_weight(ones(hd), 1e-6),
            q_proj: CpuLinear::new(hd, q_dim, false),
            k_proj: CpuLinear::new(hd, kv_dim, false),
            v_proj: CpuLinear::new(hd, kv_dim, false),
            out_proj: CpuLinear::new(q_dim, hd, false),
            q_norm: CpuRmsNorm::from_weight(ones(head_dim), 1e-6),
            k_norm: CpuRmsNorm::from_weight(ones(head_dim), 1e-6),
            v_norm: CpuRmsNorm::from_weight(ones(head_dim), 1e-6),
            post_attn_norm: CpuRmsNorm::from_weight(ones(hd), 1e-6),
            pre_ffn_norm: CpuRmsNorm::from_weight(ones(hd), 1e-6),
            ffn_gate: Some(CpuLinear::new(hd, inter, false)),
            ffn_up: Some(CpuLinear::new(hd, inter, false)),
            ffn_down: Some(CpuLinear::new(inter, hd, false)),
            moe: None,
            post_ffn_norm: CpuRmsNorm::from_weight(ones(hd), 1e-6),
            layer_scalar: 1.0,
            ple_input_gate: None,
            ple_projection: None,
            ple_post_norm: None,
            rope_theta: 10_000.0,
            partial_rotary_factor: 1.0,
            use_gelu: false,
            kv_shared: false,
        };
        let mut embed = vec![0.0f32; vocab * hd];
        for t in 0..vocab {
            embed[t * hd + t] = 1.0;
        }
        let mut lm_head = vec![0.0f32; hd * vocab];
        for v in 0..vocab {
            lm_head[v * vocab + v] = 1.0;
        }
        CpuBlockAttnResModel {
            layers: vec![layer],
            embed_tokens: embed,
            lm_head,
            final_norm: ones(hd),
            hidden_dim: hd,
            vocab_size: vocab,
            num_layers: 1,
            visits: 1,
            kv_sharing: KvSharing::PerVisit,
            local_window: 0,
            final_logit_softcapping: None,
            ple_model_projection: None,
            ple_projection_norm: None,
            embed_tokens_per_layer: None,
            hidden_size_per_layer_input: 0,
            num_kv_shared_layers: 0,
            block_config: BlockConfig {
                num_blocks: 0,
                layers_per_block: 1,
                boundary_layers: vec![],
                attn_res_proj: vec![0.0; hd * hd],
                attn_res_norm: ones(hd),
            },
            lora_manager: None,
        }
    }

    #[test]
    fn test_cpu_speculative_default_off() {
        let cfg = CpuGenerateConfig::default();
        assert!(cfg.speculative.is_none());
        // With speculative off, the normal path runs and records no stats.
        let model = copy_model(8);
        let mut gen = CpuTokenGenerator::new(model, 64);
        let out = gen
            .generate(&[3, 3, 3, 3], &decode_config(1, 5))
            .expect("generate");
        assert_eq!(out, vec![3; 5]);
        assert!(gen.last_speculative_stats().is_none());
    }

    #[test]
    fn test_cpu_speculative_greedy_matches_non_speculative_tiny_model() {
        let visits = 2;
        let prompt = [1u32, 5, 2, 7, 0];
        let max_tokens = 16;
        let base_cfg = decode_config(visits, max_tokens);
        let mut base_gen = CpuTokenGenerator::new(tiny_model(0xC0FF_EE11, visits, true), 128);
        let baseline = base_gen.generate(&prompt, &base_cfg).expect("baseline");

        for n_max in [1usize, 2, 3, 5] {
            let cfg = CpuGenerateConfig {
                speculative: Some(spec_cfg(3, 1, n_max)),
                ..decode_config(visits, max_tokens)
            };
            let mut gen = CpuTokenGenerator::new(tiny_model(0xC0FF_EE11, visits, true), 128);
            let got = gen.generate(&prompt, &cfg).expect("speculative");
            assert_eq!(
                got, baseline,
                "speculative greedy output differs from baseline for n_max={n_max}"
            );
            let stats = gen.last_speculative_stats().expect("stats recorded");
            assert!(stats.calls > 0);
        }
    }

    #[test]
    fn test_cpu_speculative_forced_all_hit() {
        let prompt = [3u32, 3, 3, 3];
        let max_tokens = 10;
        let mut base_gen = CpuTokenGenerator::new(copy_model(8), 64);
        let baseline = base_gen
            .generate(&prompt, &decode_config(1, max_tokens))
            .unwrap();
        assert_eq!(baseline, vec![3; max_tokens]);

        let cfg = CpuGenerateConfig {
            speculative: Some(spec_cfg(2, 1, 3)),
            ..decode_config(1, max_tokens)
        };
        let mut gen = CpuTokenGenerator::new(copy_model(8), 64);
        let got = gen.generate(&prompt, &cfg).unwrap();
        assert_eq!(got, baseline);
        let stats = gen.last_speculative_stats().unwrap();
        assert!(stats.drafts_generated > 0);
        assert!(stats.drafts_accepted > 0);
        assert!(stats.draft_tokens_accepted > 0);
        assert!((stats.acceptance_rate() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_cpu_speculative_forced_all_miss() {
        // n_match=1: prompt [3,4,3] stores 3->4, 4->3; target copy-last
        // predicts 3, so the first draft token 4 is a forced rejection.
        let prompt = [3u32, 4, 3];
        // One emitted token: the first (and only) round is a forced miss. A
        // second round would see the committed correction update the drafter.
        let max_tokens = 1;
        let mut base_gen = CpuTokenGenerator::new(copy_model(8), 64);
        let baseline = base_gen
            .generate(&prompt, &decode_config(1, max_tokens))
            .unwrap();
        assert_eq!(baseline, vec![3; max_tokens]);

        let cfg = CpuGenerateConfig {
            speculative: Some(spec_cfg(1, 1, 2)),
            ..decode_config(1, max_tokens)
        };
        let mut gen = CpuTokenGenerator::new(copy_model(8), 64);
        let got = gen.generate(&prompt, &cfg).unwrap();
        assert_eq!(got, baseline);
        let stats = gen.last_speculative_stats().unwrap();
        assert!(stats.draft_tokens_proposed > 0);
        assert_eq!(stats.draft_tokens_accepted, 0);
        assert_eq!(stats.acceptance_rate(), 0.0);
    }

    #[test]
    fn test_cpu_speculative_forced_partial_accept() {
        // n_match=2 prompt [1,2,2,3,1,2]: table maps (1,2)->2 and (2,2)->3.
        // Chain drafts [2,3,...]; target copy-last predicts 2, so the first
        // draft is accepted and the second is rejected.
        let prompt = [1u32, 2, 2, 3, 1, 2];
        let max_tokens = 8;
        let mut base_gen = CpuTokenGenerator::new(copy_model(8), 64);
        let baseline = base_gen
            .generate(&prompt, &decode_config(1, max_tokens))
            .unwrap();
        assert_eq!(baseline, vec![2; max_tokens]);

        let cfg = CpuGenerateConfig {
            speculative: Some(spec_cfg(2, 1, 3)),
            ..decode_config(1, max_tokens)
        };
        let mut gen = CpuTokenGenerator::new(copy_model(8), 64);
        let got = gen.generate(&prompt, &cfg).unwrap();
        assert_eq!(got, baseline);
        let stats = gen.last_speculative_stats().unwrap();
        assert!(stats.draft_tokens_accepted > 0);
        assert!(stats.draft_tokens_accepted < stats.draft_tokens_proposed);
        assert!(stats.acceptance_rate() < 1.0);
    }

    #[test]
    fn test_cpu_speculative_rollback_matches_fresh_prefix_decode() {
        let visits = 2;
        let prompt = [1u32, 5, 2, 7, 0];
        let cfg = decode_config(visits, 8);

        // Probe the target's greedy transitions to construct a partial-hit draft.
        let mut probe = CpuTokenGenerator::new(tiny_model(0xC0FF_EE12, visits, true), 128);
        let base = probe.prefill_logits(&prompt, &cfg).unwrap();
        let t0 = argmax_token(&base) as u32;
        let after0 = probe.decode_logits(t0, &cfg).unwrap();
        let t1 = argmax_token(&after0) as u32;
        let wrong = ((t1 as usize + 1) % 24) as u32;
        let draft = vec![t0, wrong];

        let mut gen = CpuTokenGenerator::new(tiny_model(0xC0FF_EE12, visits, true), 128);
        let base = gen.prefill_logits(&prompt, &cfg).unwrap();
        let (result, accepted) = gen.verify_draft_greedy(&draft, &base, visits).unwrap();
        assert_eq!(accepted, 1, "expected exactly one accepted draft");
        assert!(!result.fully_accepted);
        assert_eq!(result.tokens, vec![t0, t1]);
        assert_eq!(gen.kv_cache.layer_ref(0).len(), prompt.len() + 1);

        // Fresh decode of prompt + accepted prefix must match KV state/logits.
        let mut accepted_prefix = prompt.to_vec();
        accepted_prefix.push(t0);
        let mut fresh = CpuTokenGenerator::new(tiny_model(0xC0FF_EE12, visits, true), 128);
        let fresh_base = fresh.prefill_logits(&accepted_prefix, &cfg).unwrap();
        assert_eq!(fresh.kv_cache.layer_ref(0).len(), prompt.len() + 1);
        for layer in 0..gen.kv_cache.num_layers() {
            let a = gen.kv_cache.layer_ref(layer);
            let b = fresh.kv_cache.layer_ref(layer);
            assert_eq!(a.len(), b.len());
            let dk = max_abs_diff(a.keys(), b.keys());
            let dv = max_abs_diff(a.values(), b.values());
            assert!(dk <= 1e-5, "KV keys differ after rollback: {dk}");
            assert!(dv <= 1e-5, "KV values differ after rollback: {dv}");
        }
        // Causal block state must also match the fresh accepted prefix.
        assert_eq!(gen.block_reps.len(), fresh.block_reps.len());
        for (v, (ga, fb)) in gen.block_reps.iter().zip(fresh.block_reps.iter()).enumerate() {
            for (e, (a, b)) in ga.iter().zip(fb.iter()).enumerate() {
                let d = max_abs_diff(a, b);
                assert!(
                    d <= 1e-4,
                    "block_reps visit {v} entry {e} differs after rollback: {d}"
                );
            }
        }
        let next_a = gen.decode_logits(9, &cfg).unwrap();
        let next_b = fresh.decode_logits(9, &cfg).unwrap();
        let d = max_abs_diff(&next_a, &next_b);
        assert!(d <= 1e-4, "post-rollback decode differs: {d}");
        let _ = fresh_base;
    }

    #[test]
    fn test_cpu_speculative_refuses_sampling_and_logit_processors() {
        let mut cfg = CpuGenerateConfig {
            temperature: 0.7,
            speculative: Some(spec_cfg(2, 1, 3)),
            ..decode_config(1, 4)
        };
        let mut gen = CpuTokenGenerator::new(copy_model(8), 64);
        let err = gen
            .generate(&[3, 3, 3, 3], &cfg)
            .unwrap_err()
            .to_string();
        assert!(err.contains("spec_sampling_unsupported"), "{err}");

        cfg.temperature = 0.0;
        cfg.repetition_penalty = 1.2;
        let err = gen
            .generate(&[3, 3, 3, 3], &cfg)
            .unwrap_err()
            .to_string();
        assert!(err.contains("spec_logit_processor_unsupported"), "{err}");
    }

    #[test]
    fn test_cpu_speculative_tiny_model_measurement_report() {
        let visits = 1;
        let prompt = [1u32, 2, 3, 4, 1, 2, 3, 4];
        let max_tokens = 24;
        let base_cfg = decode_config(visits, max_tokens);

        let mut base_gen = CpuTokenGenerator::new(copy_model(8), 128);
        let t0 = std::time::Instant::now();
        let baseline = base_gen.generate(&prompt, &base_cfg).unwrap();
        let base_secs = t0.elapsed().as_secs_f64().max(1e-9);

        let spec = spec_cfg(3, 1, 4);
        let spec_cfg_used = CpuGenerateConfig {
            speculative: Some(spec),
            ..decode_config(visits, max_tokens)
        };
        let mut spec_gen = CpuTokenGenerator::new(copy_model(8), 128);
        let t1 = std::time::Instant::now();
        let got = spec_gen.generate(&prompt, &spec_cfg_used).unwrap();
        let spec_secs = t1.elapsed().as_secs_f64().max(1e-9);
        assert_eq!(got, baseline);
        let stats = spec_gen.last_speculative_stats().unwrap();
        println!(
            "synthetic speculative benchmark: non-spec={:.1} tok/s spec={:.1} tok/s proposed={} accepted={} rate={:.3} (speedup unmeasured on real models)",
            baseline.len() as f64 / base_secs,
            got.len() as f64 / spec_secs,
            stats.draft_tokens_proposed,
            stats.draft_tokens_accepted,
            stats.acceptance_rate()
        );
        assert!(base_secs.is_finite() && spec_secs.is_finite());
    }

}
