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
    CpuBlockAttnResModel, KvSharing,
};
use crate::model::halting::CachedHaltingState;
use crate::model::model_mapper::{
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

    /// Truncate the cache to `len` positions, dropping rejected speculative
    /// tokens. Panics when `len` exceeds the current length (never valid).
    pub fn truncate(&mut self, len: usize) {
        assert!(len <= self.current_len, "KV truncate past current length");
        self.current_len = len;
    }

    pub fn reset(&mut self) {
        self.current_len = 0;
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

    /// Truncate every layer to `len` positions. Speculative decoding uses it
    /// to roll back rejected draft tokens while keeping the accepted prefix.
    pub fn truncate_all(&mut self, len: usize) {
        for layer in &mut self.layers {
            layer.truncate(len);
        }
    }

    /// Length of layer 0 (all layers share the decode position in this cache).
    pub fn len(&self) -> usize {
        self.layers.first().map(|layer| layer.len()).unwrap_or(0)
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Drop or grow the cache to exactly `total_layers` slots.
    ///
    /// `reset_state` calls this so a request that halts on the shared-KV path
    /// does not keep the `layers × visits` slots a previous per-visit request
    /// allocated (every layer is reset anyway).
    pub fn resize_layers(&mut self, total_layers: usize) {
        self.layers.truncate(total_layers);
        self.ensure_layers(total_layers);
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
    /// Human-facing stop strings. The library default is `None` so an
    /// embedder's output is never truncated silently; the CLI sets
    /// `Some(vec!["<done>"])` unless the user overrides it.
    ///
    /// Generation matches on [`stop_token_sequences`](Self::stop_token_sequences),
    /// which the caller resolves from its tokenizer (special-token map first,
    /// then byte/BPE encoding). `stop_sequences` is kept here for logging and
    /// for callers that want to resolve them lazily.
    pub stop_sequences: Option<Vec<String>>,
    /// Token-id forms of [`stop_sequences`](Self::stop_sequences).
    ///
    /// Each inner vector is matched against the tail of the generated tokens,
    /// so single-token stops (`<done>`, `</tool_call>`, `<eos>`) cost one
    /// comparison per emitted token and multi-token stops need no decoding.
    pub stop_token_sequences: Option<Vec<Vec<u32>>>,
    /// Sampling RNG seed. `Some` makes generation reproducible.
    pub seed: Option<u64>,
    /// Maximum KV cache length. Defaults to 4096 if not set.
    pub max_kv_len: usize,
    /// How many times the stored layer stack is applied per token (looped
    /// depth). Training applies `for step in 0..visits * num_layers { layer =
    /// step % num_layers }`, so decode must do the same or it generates from a
    /// distribution the model was never trained on. `0` is rejected.
    pub visits: usize,
    /// Native MTP speculative draft length K. `0` disables speculation and is
    /// byte-identical to the historical decode loop. When non-zero the model
    /// must carry a trained MTP head; otherwise `generate` refuses.
    pub mtp_draft_tokens: usize,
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
            stop_sequences: None,
            stop_token_sequences: None,
            seed: None,
            max_kv_len: 4096,
            visits: 1,
            mtp_draft_tokens: 0,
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
            seed: self.seed,
        }
    }
}

/// True when `generated` ends with the token sequence `stop`.
///
/// A single-token stop therefore matches on the last emitted token with no
/// string decoding, and a multi-token stop matches on the token tail.
pub fn stop_tail_matches(generated: &[u32], stop: &[u32]) -> bool {
    !stop.is_empty() && generated.len() >= stop.len() && generated.ends_with(stop)
}

/// True when any resolved stop sequence matches the tail of `generated`.
pub fn hit_stop_sequence(generated: &[u32], stops: &[Vec<u32>]) -> bool {
    matched_stop_len(generated, stops).is_some()
}

/// Length of the longest resolved stop sequence matching the tail of
/// `generated`, or `None` when no stop matches.
///
/// The longest match is returned so callers that strip a matched stop remove
/// the whole stop when one sequence is a suffix of another (for example `[42]`
/// and `[7, 42]`).
pub fn matched_stop_len(generated: &[u32], stops: &[Vec<u32>]) -> Option<usize> {
    stops
        .iter()
        .filter(|stop| stop_tail_matches(generated, stop))
        .map(|stop| stop.len())
        .max()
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
    /// Metrics from the most recent MTP speculative `generate` call.
    mtp_stats: Option<MtpStats>,
    /// Stats from the most recent speculative generation, if enabled.
    last_speculative_stats: Option<SpeculativeStats>,
    /// Per-position adaptive-depth state when the model carries a halting
    /// head; `None` keeps the fixed-depth path unchanged.
    halting: Option<CachedHaltingState>,
}

/// Metrics for one MTP speculative decode run.
#[derive(Clone, Debug, Default)]
pub struct MtpStats {
    /// Draft tokens requested per speculative round.
    pub draft_tokens: usize,
    /// Speculative rounds executed.
    pub rounds: u64,
    /// Draft tokens proposed across all rounds.
    pub proposed: u64,
    /// Draft tokens accepted by the main model.
    pub accepted: u64,
    /// Tokens committed (including main-model correction/bonus tokens).
    pub committed: u64,
    /// Wall-clock seconds spent in the decode loop (excluding tokenization).
    pub decode_secs: f64,
}

impl MtpStats {
    /// Accepted / proposed drafts; `0.0` when nothing was proposed.
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    /// Emitted tokens per main-model forward (a standard step emits one).
    pub fn tokens_per_step(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.committed as f64 / self.rounds as f64
        }
    }

    /// Decode throughput in tokens/second.
    pub fn tokens_per_sec(&self) -> f64 {
        if self.decode_secs <= 0.0 {
            0.0
        } else {
            self.committed as f64 / self.decode_secs
        }
    }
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
            mtp_stats: None,
            last_speculative_stats: None,
            halting: None,
        }
    }

    /// Access the underlying model.
    pub fn model(&self) -> &CpuBlockAttnResModel {
        &self.model
    }

    /// Metrics from the most recent MTP speculative decode, if any.
    pub fn mtp_stats(&self) -> Option<&MtpStats> {
        self.mtp_stats.as_ref()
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
    ///
    /// Adaptive halting runs only on the shared-KV path, where one slot per
    /// layer is enough: every visit reads the first visit's slots. Without
    /// halting (or with per-visit sharing) the cache keeps `layers × visits`.
    fn reset_state(&mut self, visits: usize) {
        self.visits = visits.max(1);
        let shared_halting =
            self.halting_active() && self.model.kv_sharing == KvSharing::FirstVisitShared;
        let total = if shared_halting {
            self.model.num_layers * (1 + self.model.local_window)
        } else {
            self.model.num_layers * self.visits
        };
        self.kv_cache.resize_layers(total);
        self.kv_cache.reset_all();
        self.block_reps.clear();
        self.shared_kv.clear();
        self.partial_count = 0;
        self.halting = None;
    }

    /// Whether both a halting configuration and a head are present.
    fn halting_active(&self) -> bool {
        self.model.halting.is_some() && self.model.halting_head.is_some()
    }

    /// Visit budget and ACT thresholds when adaptive halting is active.
    ///
    /// `None` means the fixed-depth loop runs unchanged. A halting request on
    /// a KV-inconsistent loop mode is refused by name: with per-visit sharing
    /// (or a local window) a skipped visit leaves slots that later decode
    /// steps read, so the cached answer would silently differ.
    fn halting_plan(&self, visits: usize) -> Result<Option<(usize, f32, usize)>> {
        let Some(config) = &self.model.halting else {
            return Ok(None);
        };
        if self.model.halting_head.is_none() {
            return Ok(None);
        }
        crate::model::halting::validate_cached_halting(
            self.model.kv_sharing == KvSharing::FirstVisitShared,
            self.model.local_window,
            "CpuTokenGenerator",
        )?;
        let max_visits = config.effective_max_visits(visits);
        let (threshold, min_visits) = config.normalized(max_visits);
        Ok(Some((max_visits, threshold, min_visits)))
    }

    /// Access the per-position halting state of the last request, if any.
    pub fn halting_state(&self) -> Option<&CachedHaltingState> {
        self.halting.as_ref()
    }

    /// Generate tokens from a prompt.
    pub fn generate(
        &mut self,
        prompt_tokens: &[u32],
        config: &CpuGenerateConfig,
    ) -> Result<Vec<u32>> {
        if let Some(err) = self.model.attention_refusal("CpuTokenGenerator::generate") {
            return Err(err);
        }
        if self.halting_active() && (config.mtp_draft_tokens > 0 || config.speculative.is_some()) {
            return Err(FerrisResError::Unsupported(
                "adaptive halting is not supported with --mtp or speculative decoding: draft \
                 verification would have to roll back the per-position halting state"
                    .to_string(),
            ));
        }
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
        self.mtp_stats = None;

        if config.mtp_draft_tokens > 0 {
            if !self.model.supports_mtp() {
                return Err(FerrisResError::Unsupported(format!(
                    "--mtp requested but this checkpoint has no MTP head; export it from an \
                     FRTRAIN1 v6 checkpoint trained with --mtp-loss-weight"
                )));
            }
            // Exact speculative *sampling* (rejection + residual) is only
            // defined here for plain temperature sampling. Penalty/top-k/top-p
            // filtering changes the target distribution, so fall back to the
            // standard loop rather than verifying against a different rule.
            if config.temperature > 0.0 && !speculative_sampling_is_plain(config) {
                tracing::warn!(
                    event = "mtp_sampling_fallback",
                    "--mtp with penalties/top-k/top-p falls back to standard sampling; \
                     speculative verification currently supports greedy and plain temperature"
                );
            } else {
                return self.generate_mtp(prompt_tokens, config, visits);
            }
        }

        let mut logit_processor = LogitProcessor::new(config.to_logit_config());
        logit_processor.record_prompt(prompt_tokens);

        // --- Prefill ---
        let mut next_token = self.prefill(prompt_tokens, &mut logit_processor)?;
        logit_processor.record_token(next_token);

        let mut output_tokens = vec![next_token];

        let stop_sequences: &[Vec<u32>] = config.stop_token_sequences.as_deref().unwrap_or(&[]);
        // A matched stop is stripped from the returned tokens, matching the GPU
        // `TokenGenerator`. Otherwise the CLI default `<done>` stop would be
        // decoded into the user-visible text.
        if let Some(stop_len) = matched_stop_len(&output_tokens, stop_sequences) {
            output_tokens.truncate(output_tokens.len() - stop_len);
            return Ok(output_tokens);
        }
        if config.eos_token == Some(next_token) || output_tokens.len() >= config.max_tokens {
            return Ok(output_tokens);
        }

        // --- Decode loop ---
        for _step in 0..config.max_tokens.saturating_sub(1) {
            let token = self.decode_token(next_token, &mut logit_processor)?;
            logit_processor.record_token(token);
            output_tokens.push(token);

            if let Some(stop_len) = matched_stop_len(&output_tokens, stop_sequences) {
                output_tokens.truncate(output_tokens.len() - stop_len);
                break;
            }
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
            halting: self.halting.clone(),
        }
    }

    fn restore_rollback_state(&mut self, state: &CpuRollbackState) {
        self.block_reps = state.block_reps.clone();
        self.partial_count = state.partial_count;
        self.halting = state.halting.clone();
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
        if let Some(err) = self
            .model
            .attention_refusal("CpuTokenGenerator::prefill_logits")
        {
            return Err(err);
        }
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
        if let Some(err) = self
            .model
            .attention_refusal("CpuTokenGenerator::decode_logits")
        {
            return Err(err);
        }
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
        if !self.model.block_config.boundary_layers.is_empty() && cache.block_reps.len() != visits {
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
        if cache.blend_visits.is_some() {
            return Err(FerrisResError::Unsupported(
                "CpuGenerator::restore_prefix_cache: the cached prefill ran the uniform-blend \
                 readout, which the generator does not implement (it decodes with the \
                 last-visit readout)"
                    .to_string(),
            ));
        }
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
        let slots = if self.halting_active() && self.model.kv_sharing == KvSharing::FirstVisitShared
        {
            self.model.num_layers * (1 + self.model.local_window)
        } else {
            self.model.num_layers * visits
        };
        self.kv_cache.resize_layers(slots);
        self.block_reps = cache.block_reps.clone();
        self.partial_count = cache.block_token_count;
        self.visits = visits.max(1);
        self.halting = cache.halting.clone();

        // Rebuild the shared-KV source map from the restored source slots.
        self.shared_kv.clear();
        let first_shared = self
            .model
            .num_layers
            .saturating_sub(self.model.num_kv_shared_layers);
        if first_shared > 0 {
            for visit in 0..visits {
                for layer_idx in 0..self.model.num_layers {
                    let is_shared =
                        layer_idx >= first_shared && self.model.layers[layer_idx].kv_shared;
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
            halting: self.halting.clone(),
            // The generator has no uniform-blend arm; its prefill always uses
            // the last-visit readout.
            blend_visits: None,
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
        self.model.precompute_ple(
            &hidden,
            token_ids,
            token_ids.len(),
            self.model.hidden_dim,
            ple_dim,
        )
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
        if self.halting_active() {
            return Err(FerrisResError::Unsupported(
                "adaptive halting is not supported with the prefix KV cache: the stored prefix \
                 snapshot does not carry the per-position halting state"
                    .to_string(),
            ));
        }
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
        Ok(self.prefill_impl_with_hidden(token_ids, visits)?.0)
    }

    /// Same as [`Self::prefill_impl`], also returning the post-final-norm
    /// hidden states `[seq, hidden]` (the MTP head consumes the last row).
    fn prefill_impl_with_hidden(
        &mut self,
        token_ids: &[u32],
        visits: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let seq = token_ids.len();
        let hd = self.model.hidden_dim;
        let halting_plan = self.halting_plan(visits)?;
        let shared_mode = halting_plan.is_some();
        let max_visits = halting_plan.map_or(visits, |(max, _, _)| max);
        self.kv_cache.ensure_layers(if shared_mode {
            self.model.num_layers * (1 + self.model.local_window)
        } else {
            self.model.num_layers * visits
        });
        let mut halting =
            halting_plan.map(|(max_visits, _, _)| CachedHaltingState::new(seq, max_visits));
        let mut blend = if shared_mode {
            vec![0.0f32; seq * hd]
        } else {
            Vec::new()
        };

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

        for visit in 0..max_visits {
            for layer_idx in 0..num_layers {
                let cache_idx = if shared_mode {
                    layer_idx
                } else {
                    visit * num_layers + layer_idx
                };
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
                // own attention reads the same history. In shared mode only the
                // first visit writes: later visits read those slots, so
                // skipping one cannot lose KV that decode reads.
                if shared_mode {
                    if visit == 0 {
                        if let Some((sk, sv)) = shared {
                            self.kv_cache.layer(cache_idx).append(sk, sv, seq);
                        } else if !k.is_empty() {
                            self.kv_cache.layer(cache_idx).append(&k, &v, seq);
                        }
                    }
                    if !k.is_empty() && first_shared_layer > 0 {
                        self.shared_kv
                            .insert(visit * num_layers + layer_idx, (k, v));
                    }
                } else if let Some((sk, sv)) = shared {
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

            // Adaptive-depth ACT step: every position weighs this visit's
            // output and halts once its cumulative mass crosses the threshold.
            if let (Some((_, threshold, min_visits)), Some(state)) =
                (halting_plan, halting.as_mut())
            {
                let last_visit = visit + 1 == max_visits;
                let head = self
                    .model
                    .halting_head
                    .as_ref()
                    .expect("halting_plan requires a head");
                for t in 0..seq {
                    if state.halted[t] {
                        continue;
                    }
                    let p = head.probability(&hidden[t * hd..(t + 1) * hd]);
                    let (w, _) = state.record_visit(t, p, visit, last_visit, min_visits, threshold);
                    for d in 0..hd {
                        blend[t * hd + d] += w * hidden[t * hd + d];
                    }
                }
                if state.all_halted() {
                    break;
                }
            }
        }

        // A visit that never ran leaves no block snapshot; decode extends the
        // last one, so pad instead of truncating the visit-major view.
        if shared_mode && has_blocks {
            if let Some(last) = self.block_reps.last().cloned() {
                while self.block_reps.len() < max_visits {
                    self.block_reps.push(last.clone());
                }
            }
        }

        if let Some(state) = halting.take() {
            hidden = blend;
            self.halting = Some(state);
        }

        // 5. Final norm + LM head
        let normed = rms_norm(&hidden, &self.model.final_norm, hd, 1e-6);
        Ok((self.logits_from_normed(&normed, seq), normed))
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
        let halting_plan = self.halting_plan(visits)?;
        let shared_mode = halting_plan.is_some();
        let max_visits = halting_plan.map_or(visits, |(max, _, _)| max);
        self.kv_cache.ensure_layers(if shared_mode {
            self.model.num_layers * (1 + self.model.local_window)
        } else {
            num_layers * visits
        });
        let pos = self.kv_cache.layer_ref(0).len();

        // 1. Embed single token
        let mut hidden = self.embed_tokens(&[token_id]);

        // Per-position ACT state: this decode step appends one fresh position;
        // positions that halted earlier keep their row and are not revisited.
        let halting_pos = match halting_plan {
            Some(_) => {
                let state = self.halting.as_mut().ok_or_else(|| {
                    FerrisResError::Unsupported(format!(
                        "CpuTokenGenerator::decode: adaptive halting needs the per-position \
                         state from the prefill, but the cache at position {pos} has none"
                    ))
                })?;
                if state.remaining.len() != pos {
                    return Err(FerrisResError::Shape(format!(
                        "CpuTokenGenerator::decode: halting state covers {} positions but the \
                         KV cache covers {pos}",
                        state.remaining.len()
                    )));
                }
                Some(state.push_position(max_visits))
            }
            None => None,
        };
        let mut blend = if shared_mode {
            vec![0.0f32; hd]
        } else {
            Vec::new()
        };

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

        for visit in 0..max_visits {
            if halting_pos
                .is_some_and(|t| self.halting.as_ref().is_some_and(|state| state.halted[t]))
            {
                break;
            }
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

            // ACT step for the new position.
            if let (Some((_, threshold, min_visits)), Some(t), Some(state)) =
                (halting_plan, halting_pos, self.halting.as_mut())
            {
                if !state.halted[t] {
                    let last_visit = visit + 1 == max_visits;
                    let head = self
                        .model
                        .halting_head
                        .as_ref()
                        .expect("halting_plan requires a head");
                    let p = head.probability(&hidden);
                    let (w, _) = state.record_visit(t, p, visit, last_visit, min_visits, threshold);
                    for d in 0..hd {
                        blend[d] += w * hidden[d];
                    }
                }
            }
        }

        if has_blocks {
            // A skipped visit leaves no snapshot; decode extends the last one,
            // so pad rather than truncate the visit-major view.
            if let Some(last) = new_snapshots.last().cloned() {
                while new_snapshots.len() < max_visits {
                    new_snapshots.push(last.clone());
                }
            }
            // Advance the prompt state by this token for every visit.
            self.block_reps = new_snapshots;
        }

        if shared_mode {
            hidden = blend;
        }

        // 4. Final norm + LM head
        Ok(self.compute_logits(&hidden, 1))
    }

    /// MTP-drafted speculative decode.
    ///
    /// Requires a plain full-attention checkpoint with no block boundaries and
    /// no shared-KV layers: those carry auxiliary recurrent state whose exact
    /// rollback is not implemented, so refusing is safer than silently
    /// decoding a different function.
    fn generate_mtp(
        &mut self,
        prompt_tokens: &[u32],
        config: &CpuGenerateConfig,
        visits: usize,
    ) -> Result<Vec<u32>> {
        let started = std::time::Instant::now();
        if !self.model.block_config.boundary_layers.is_empty() {
            return Err(FerrisResError::Unsupported(
                "--mtp requires a checkpoint without block boundaries; exact rollback of \
                 inter-block summaries is not implemented"
                    .to_string(),
            ));
        }
        if self.model.num_kv_shared_layers > 0 {
            return Err(FerrisResError::Unsupported(
                "--mtp does not support shared-KV checkpoints; their per-layer rings cannot be \
                 rolled back exactly"
                    .to_string(),
            ));
        }
        let mtp_head = match &self.model.mtp {
            Some(head) => head,
            None => {
                return Err(FerrisResError::Unsupported(
                    "--mtp requested but this checkpoint has no MTP head".to_string(),
                ))
            }
        };
        if mtp_head.norm_w.len() != 2 * self.model.hidden_dim
            || mtp_head.proj.len() != 2 * self.model.hidden_dim * self.model.hidden_dim
        {
            return Err(FerrisResError::Shape(
                "MTP head tensor shapes do not match the model's hidden size".to_string(),
            ));
        }

        let vs = self.model.vocab_size;
        let hd = self.model.hidden_dim;
        let greedy = config.temperature == 0.0;
        let mut rng = match config.seed {
            Some(seed) => {
                use rand::SeedableRng;
                rand::rngs::StdRng::seed_from_u64(seed)
            }
            None => {
                use rand::SeedableRng;
                rand::rngs::StdRng::from_entropy()
            }
        };

        let mut logit_processor = LogitProcessor::new(config.to_logit_config());
        logit_processor.record_prompt(prompt_tokens);

        // --- Prefill ---
        let (logits, hidden_states) = self.prefill_impl_with_hidden(prompt_tokens, visits)?;
        let prompt_len = prompt_tokens.len();
        let mut last_logits = logits[(prompt_len - 1) * vs..prompt_len * vs].to_vec();
        let mut next_token = if greedy {
            logit_processor.process_and_sample(&mut last_logits) as u32
        } else {
            sample_probabilities(
                &softmax_temperature(&last_logits, config.temperature),
                &mut rng,
            )
        };
        if greedy {
            logit_processor.record_token(next_token);
        }
        let mut h_last = hidden_states[(prompt_len - 1) * hd..prompt_len * hd].to_vec();

        let mut output_tokens = vec![next_token];
        let stop_sequences: &[Vec<u32>] = config.stop_token_sequences.as_deref().unwrap_or(&[]);
        let mut stats = MtpStats {
            draft_tokens: config.mtp_draft_tokens,
            ..Default::default()
        };
        let mut finished = false;

        if let Some(stop_len) = matched_stop_len(&output_tokens, stop_sequences) {
            output_tokens.truncate(output_tokens.len() - stop_len);
            finished = true;
        }
        if config.eos_token == Some(next_token) || output_tokens.len() >= config.max_tokens {
            finished = true;
        }

        while !finished {
            // --- Draft K tokens with the MTP head ---
            let mut drafts: Vec<u32> = Vec::with_capacity(config.mtp_draft_tokens);
            let mut draft_logits: Vec<Vec<f32>> = Vec::with_capacity(config.mtp_draft_tokens);
            let mut h = h_last.clone();
            let mut cur = next_token;
            for _ in 0..config.mtp_draft_tokens {
                let Some((logits, mtp_hidden)) = self.model.mtp_step(&h, cur) else {
                    break;
                };
                let token = if greedy {
                    crate::inference::sampling::sample_argmax(&logits) as u32
                } else {
                    sample_probabilities(
                        &softmax_temperature(&logits, config.temperature),
                        &mut rng,
                    )
                };
                drafts.push(token);
                draft_logits.push(logits);
                h = mtp_hidden;
                cur = token;
            }
            if drafts.is_empty() {
                return Err(FerrisResError::Unsupported(
                    "MTP head produced no draft token; refusing to loop".to_string(),
                ));
            }

            // --- One batched main-model forward over the draft prefix ---
            let base_len = self.kv_cache.len();
            let mut batch_tokens = Vec::with_capacity(drafts.len() + 1);
            batch_tokens.push(next_token);
            batch_tokens.extend(drafts.iter().copied());
            let (batch_logits, batch_hidden) =
                self.forward_batch_with_cache(&batch_tokens, visits)?;

            // --- Verify, accepting the longest matching prefix ---
            let mut accepted = 0usize;
            let mut replacement: Option<u32> = None;
            for (j, &draft) in drafts.iter().enumerate() {
                let main_logits = &batch_logits[j * vs..(j + 1) * vs];
                if greedy {
                    let mut processed = main_logits.to_vec();
                    let predicted = logit_processor.process_and_sample(&mut processed) as u32;
                    if predicted == draft {
                        accepted += 1;
                        logit_processor.record_token(draft);
                    } else {
                        logit_processor.record_token(predicted);
                        replacement = Some(predicted);
                        break;
                    }
                } else {
                    let p = softmax_temperature(main_logits, config.temperature);
                    let q = softmax_temperature(&draft_logits[j], config.temperature);
                    let p_draft = p[draft as usize];
                    let q_draft = q[draft as usize];
                    let accept_prob = if q_draft > 0.0 {
                        (p_draft / q_draft).min(1.0)
                    } else {
                        0.0
                    };
                    let u: f32 = rand::Rng::gen_range(&mut rng, 0.0..1.0);
                    if u <= accept_prob {
                        accepted += 1;
                    } else {
                        replacement = Some(sample_residual(&p, &q, &mut rng));
                        break;
                    }
                }
            }

            // If every draft matched, the main model's next distribution
            // contributes one bonus token, exactly as in standard speculative
            // decoding.
            if replacement.is_none() {
                let bonus_logits = &batch_logits[drafts.len() * vs..(drafts.len() + 1) * vs];
                if greedy {
                    let mut processed = bonus_logits.to_vec();
                    let bonus = logit_processor.process_and_sample(&mut processed) as u32;
                    logit_processor.record_token(bonus);
                    replacement = Some(bonus);
                } else {
                    let p = softmax_temperature(bonus_logits, config.temperature);
                    replacement = Some(sample_probabilities(&p, &mut rng));
                }
            }

            // Keep `next_token` plus the accepted drafts in the KV cache and
            // drop every rejected draft. The replacement/bonus token was never
            // forwarded, so it stays pending for the next round.
            self.kv_cache.truncate_all(base_len + 1 + accepted);
            h_last = batch_hidden[accepted * hd..(accepted + 1) * hd].to_vec();

            // --- Commit accepted drafts and the main-model token ---
            let mut committed = 0usize;
            for &draft in drafts.iter().take(accepted) {
                if output_tokens.len() >= config.max_tokens {
                    finished = true;
                    break;
                }
                output_tokens.push(draft);
                committed += 1;
                if config.eos_token == Some(draft) {
                    finished = true;
                    break;
                }
                if matched_stop_len(&output_tokens, stop_sequences).is_some() {
                    finished = true;
                    break;
                }
            }
            if !finished {
                let token = replacement.expect("verification always yields a token");
                if output_tokens.len() < config.max_tokens {
                    output_tokens.push(token);
                    committed += 1;
                    if config.eos_token == Some(token)
                        || matched_stop_len(&output_tokens, stop_sequences).is_some()
                    {
                        finished = true;
                    }
                } else {
                    finished = true;
                }
                next_token = token;
            }

            stats.rounds += 1;
            stats.proposed += drafts.len() as u64;
            stats.accepted += accepted as u64;
            stats.committed += committed as u64;
            tracing::debug!(
                event = "mtp_round",
                round = stats.rounds,
                draft_tokens = drafts.len(),
                accepted,
                committed,
                "MTP speculative round"
            );
        }

        if let Some(stop_len) = matched_stop_len(&output_tokens, stop_sequences) {
            output_tokens.truncate(output_tokens.len() - stop_len);
        }
        stats.decode_secs = started.elapsed().as_secs_f64();
        tracing::info!(
            event = "mtp_decode_complete",
            draft_tokens = stats.draft_tokens,
            rounds = stats.rounds,
            proposed = stats.proposed,
            accepted = stats.accepted,
            acceptance_rate = stats.acceptance_rate(),
            tokens_per_step = stats.tokens_per_step(),
            decode_tokens_per_sec = stats.tokens_per_sec(),
            generated_tokens = output_tokens.len(),
            "MTP speculative decode complete"
        );
        self.mtp_stats = Some(stats);
        Ok(output_tokens)
    }

    /// Batched forward over `token_ids` against the existing KV cache.
    ///
    /// Used only by the MTP path, which refuses checkpoints with block
    /// boundaries or shared K/V, so this is the plain-transformer incremental
    /// batch: one attention pass per layer over the whole draft prefix, with
    /// the same absolute RoPE offsets as sequential decode. Returns logits
    /// `[seq, vocab]` and post-final-norm hidden states `[seq, hidden]`.
    fn forward_batch_with_cache(
        &mut self,
        token_ids: &[u32],
        visits: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let seq = token_ids.len();
        let hd = self.model.hidden_dim;
        let num_layers = self.model.num_layers;
        self.kv_cache.ensure_layers(num_layers * visits);
        let pos = self.kv_cache.len();
        if pos + seq > self.kv_cache.layer_ref(0).max_seq_len() {
            return Err(FerrisResError::Shape(
                "KV cache overflow during MTP draft verification".to_string(),
            ));
        }

        let mut hidden = self.embed_tokens(token_ids);
        let ple_dim = self.model.hidden_size_per_layer_input;
        let ple_precomputed = self
            .model
            .precompute_ple(&hidden, token_ids, seq, hd, ple_dim);

        for visit in 0..visits {
            for layer_idx in 0..num_layers {
                let cache_idx = visit * num_layers + layer_idx;
                let ple_slice = ple_precomputed.as_ref().map(|pre| {
                    let mut slice = vec![0.0f32; seq * ple_dim];
                    for t in 0..seq {
                        let src = t * self.model.num_layers * ple_dim + layer_idx * ple_dim;
                        let dst = t * ple_dim;
                        slice[dst..dst + ple_dim].copy_from_slice(&pre[src..src + ple_dim]);
                    }
                    slice
                });

                let layer = &self.model.layers[layer_idx];
                let nh = layer.num_heads;
                let nkv = layer.num_kv_heads;
                let head_d = layer.head_dim;
                let q_dim = nh * head_d;
                let kv_dim = nkv * head_d;

                let residual = hidden.clone();
                let normed = layer.attn_norm.forward(&hidden);
                let mut q = layer.q_proj.forward(&normed, seq);
                q = per_head_rms_norm(&q, layer.q_norm.weight(), seq, nh, head_d);
                apply_rope(
                    &mut q,
                    seq,
                    nh,
                    head_d,
                    pos,
                    layer.rope_theta,
                    layer.partial_rotary_factor,
                );

                let mut k = layer.k_proj.forward(&normed, seq);
                let v_raw = layer.v_proj.forward(&normed, seq);
                k = per_head_rms_norm(&k, layer.k_norm.weight(), seq, nkv, head_d);
                let v = per_head_rms_norm_no_scale(&v_raw, seq, nkv, head_d);
                apply_rope_gqa(
                    &mut k,
                    seq,
                    nkv,
                    head_d,
                    pos,
                    layer.rope_theta,
                    layer.partial_rotary_factor,
                );

                self.kv_cache.layer(cache_idx).append(&k, &v, seq);
                let (all_k, all_v, total_len) = {
                    let cache = self.kv_cache.layer_ref(cache_idx);
                    (cache.keys().to_vec(), cache.values().to_vec(), cache.len())
                };
                let attn_out = layer.cpu_attention(
                    &q, &all_k, &all_v, seq, total_len, nh, nkv, head_d, q_dim, kv_dim,
                );
                let attn_out = layer.post_attn_norm.forward(&attn_out);
                for i in 0..seq * hd {
                    hidden[i] = residual[i] + attn_out[i];
                }
                layer.forward_ffn(&mut hidden, ple_slice.as_deref());
            }
        }

        self.partial_count = pos + seq;
        let normed = rms_norm(&hidden, &self.model.final_norm, hd, 1e-6);
        Ok((self.logits_from_normed(&normed, seq), normed))
    }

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
        // Shared-KV halting is the only mode where a visit may be skipped;
        // `decode_impl` validated it before any layer ran.
        let shared_mode =
            self.halting_active() && self.model.kv_sharing == KvSharing::FirstVisitShared;
        let cache_idx = if shared_mode {
            layer_idx
        } else {
            visit * num_layers + layer_idx
        };
        // In shared mode only the first visit writes KV; later visits read the
        // same slots, so a skipped visit loses nothing decode could read.
        let write_kv = !shared_mode || visit == 0;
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

        // K/V: compute new K/V for this token. A later visit in shared mode
        // writes nothing, so its K/V (and the shared-KV scratch it would read)
        // is not needed at all.
        let (new_k, new_v) = if !write_kv {
            (Vec::new(), Vec::new())
        } else if kv_shared {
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
        if write_kv {
            self.kv_cache.layer(cache_idx).append(&new_k, &new_v, 1);
        }

        // Store non-shared K/V for future KV sharing within this visit. The
        // key is visit-scoped even in shared mode: the scratch map is not the
        // KV cache, and a later visit needs its own source K/V.
        if write_kv && !kv_shared {
            let first_shared = self
                .model
                .num_layers
                .saturating_sub(self.model.num_kv_shared_layers);
            if first_shared > 0 {
                let key = visit * num_layers + layer_idx;
                if let Some((existing_k, existing_v)) = self.shared_kv.get_mut(&key) {
                    existing_k.extend_from_slice(&new_k);
                    existing_v.extend_from_slice(&new_v);
                } else {
                    self.shared_kv.insert(key, (new_k.clone(), new_v.clone()));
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
        self.logits_from_normed(&normed, seq)
    }

    /// LM head over already-final-normed hidden states `[seq, hidden]`.
    fn logits_from_normed(&self, normed: &[f32], seq: usize) -> Vec<f32> {
        let mut logits = self.model.head_logits(normed, seq);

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
    halting: Option<CachedHaltingState>,
}

/// Push one generated token and report whether generation must stop (EOS or
/// token budget reached). Matches the non-speculative loop, which includes the
/// EOS token in the returned sequence and stops after it.
fn push_generated_token(output: &mut Vec<u32>, token: u32, config: &CpuGenerateConfig) -> bool {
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

/// True when the only sampling knob is temperature (plus seed), i.e. the
/// standard speculative-sampling rejection rule applies unchanged.
fn speculative_sampling_is_plain(config: &CpuGenerateConfig) -> bool {
    config.top_k == 0
        && config.top_p >= 1.0
        && config.repetition_penalty == 1.0
        && config.frequency_penalty == 0.0
        && config.presence_penalty == 0.0
}

/// Softmax of `logits` with temperature `t > 0`.
fn softmax_temperature(logits: &[f32], temperature: f32) -> Vec<f32> {
    let inv_t = 1.0 / temperature.max(1e-6);
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut out: Vec<f32> = logits.iter().map(|&v| ((v - max) * inv_t).exp()).collect();
    let sum: f32 = out.iter().sum();
    if sum > 0.0 {
        for p in out.iter_mut() {
            *p /= sum;
        }
    }
    out
}

fn sample_probabilities(probs: &[f32], rng: &mut impl rand::Rng) -> u32 {
    let mut r: f32 = rng.gen_range(0.0..1.0);
    for (i, &p) in probs.iter().enumerate() {
        r -= p;
        if r <= 0.0 {
            return i as u32;
        }
    }
    probs.len().saturating_sub(1) as u32
}

/// Sample from `normalise(max(0, p - q))` — the standard speculative-decoding
/// correction distribution, which makes the accepted token distribution equal
/// to the target `p`.
fn sample_residual(p: &[f32], q: &[f32], rng: &mut impl rand::Rng) -> u32 {
    let mut residual: Vec<f32> = p
        .iter()
        .zip(q.iter())
        .map(|(&pi, &qi)| (pi - qi).max(0.0))
        .collect();
    let sum: f32 = residual.iter().sum();
    if sum <= 0.0 {
        // Numerical degeneracy: fall back to the target distribution.
        return sample_probabilities(p, rng);
    }
    for r in residual.iter_mut() {
        *r /= sum;
    }
    sample_probabilities(&residual, rng)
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
        assert!(config.stop_sequences.is_none());
        assert!(config.stop_token_sequences.is_none());
    }

    #[test]
    fn generate_strips_resolved_single_token_stop() {
        let prompt = vec![1u32, 2, 3];
        let base = CpuGenerateConfig {
            temperature: 0.0,
            max_tokens: 8,
            visits: 1,
            ..Default::default()
        };

        // Discover the deterministic greedy first token, then ask a fresh
        // generator to stop on it.
        let mut probe = CpuTokenGenerator::new(tiny_model(0xA11CE, 1, false), 32);
        let tokens = probe.generate(&prompt, &base).expect("generate");
        assert!(
            tokens.len() >= 2,
            "expected at least two tokens: {tokens:?}"
        );
        let stop_id = tokens[0];

        let mut gen = CpuTokenGenerator::new(tiny_model(0xA11CE, 1, false), 32);
        let cfg = CpuGenerateConfig {
            stop_token_sequences: Some(vec![vec![stop_id]]),
            ..base
        };
        let stopped = gen.generate(&prompt, &cfg).expect("generate");
        assert!(
            stopped.is_empty(),
            "the matched stop token must be stripped: {stopped:?}"
        );
    }

    /// Reference truncation for tests: walk the greedy stream and stop at the
    /// first tail that matches any stop, removing the longest matching stop.
    fn expected_after_stops(tokens: &[u32], stops: &[Vec<u32>]) -> Vec<u32> {
        for end in 1..=tokens.len() {
            if let Some(len) = stops
                .iter()
                .filter(|stop| stop_tail_matches(&tokens[..end], stop))
                .map(|stop| stop.len())
                .max()
            {
                return tokens[..end - len].to_vec();
            }
        }
        tokens.to_vec()
    }

    #[test]
    fn generate_strips_multi_token_stop() {
        let prompt = vec![1u32, 2, 3];
        let base = CpuGenerateConfig {
            temperature: 0.0,
            max_tokens: 8,
            visits: 1,
            ..Default::default()
        };

        // Probe the greedy stream, then stop on one of its later token pairs.
        let mut probe = CpuTokenGenerator::new(tiny_model(0xA11CE, 1, false), 32);
        let tokens = probe.generate(&prompt, &base).expect("generate");
        assert!(
            tokens.len() >= 3,
            "expected at least three tokens: {tokens:?}"
        );
        let stop = vec![tokens[1], tokens[2]];
        let expected = expected_after_stops(&tokens, std::slice::from_ref(&stop));

        let mut gen = CpuTokenGenerator::new(tiny_model(0xA11CE, 1, false), 32);
        let cfg = CpuGenerateConfig {
            stop_token_sequences: Some(vec![stop.clone()]),
            ..base
        };
        let stopped = gen.generate(&prompt, &cfg).expect("generate");
        assert_eq!(stopped, expected, "multi-token stop must be stripped");
        assert!(
            !stopped.windows(stop.len()).any(|window| window == stop),
            "returned output still contains the stop: {stopped:?}"
        );
    }

    #[test]
    fn generate_strips_longest_overlapping_stop() {
        let prompt = vec![1u32, 2, 3];
        let base = CpuGenerateConfig {
            temperature: 0.0,
            max_tokens: 8,
            visits: 1,
            ..Default::default()
        };

        let mut probe = CpuTokenGenerator::new(tiny_model(0xA11CE, 1, false), 32);
        let tokens = probe.generate(&prompt, &base).expect("generate");
        assert!(
            tokens.len() >= 3,
            "expected at least three tokens: {tokens:?}"
        );
        // Both `[c]` and `[b, c]` match the tail; the longer one must win so
        // `b` is stripped too.
        let stops = vec![vec![tokens[2]], vec![tokens[1], tokens[2]]];
        let expected = expected_after_stops(&tokens, &stops);

        let mut gen = CpuTokenGenerator::new(tiny_model(0xA11CE, 1, false), 32);
        let cfg = CpuGenerateConfig {
            stop_token_sequences: Some(stops.clone()),
            ..base
        };
        let stopped = gen.generate(&prompt, &cfg).expect("generate");
        assert_eq!(
            stopped, expected,
            "the longest overlapping stop must be stripped"
        );
        for stop in &stops {
            assert!(
                !stopped.windows(stop.len()).any(|window| window == stop),
                "returned output still contains stop {stop:?}: {stopped:?}"
            );
        }
    }

    #[test]
    fn generate_without_stops_is_unchanged() {
        let prompt = vec![1u32, 2, 3];
        let base = CpuGenerateConfig {
            temperature: 0.0,
            max_tokens: 8,
            visits: 1,
            ..Default::default()
        };

        let mut probe = CpuTokenGenerator::new(tiny_model(0xA11CE, 1, false), 32);
        let tokens = probe.generate(&prompt, &base).expect("generate");
        assert!(!tokens.is_empty());

        // No resolved stops: the full greedy continuation is returned, even
        // when its tail happens to look like a stop.
        let mut gen = CpuTokenGenerator::new(tiny_model(0xA11CE, 1, false), 32);
        let cfg = CpuGenerateConfig {
            stop_token_sequences: Some(Vec::new()),
            ..base
        };
        let full = gen.generate(&prompt, &cfg).expect("generate");
        assert_eq!(full, tokens, "no-stop path must not truncate anything");
    }

    #[test]
    fn stop_sequence_matches_single_and_multi_token_tails() {
        let done = vec![42u32];
        let tool_call_end = vec![7u32, 8u32];

        // Single-token stop: only the last token is compared.
        assert!(stop_tail_matches(&[1, 2, 42], &done));
        assert!(!stop_tail_matches(&[1, 42, 2], &done));
        assert!(!stop_tail_matches(&[], &done));

        // Multi-token stop: the whole suffix must match.
        assert!(stop_tail_matches(&[1, 2, 7, 8], &tool_call_end));
        assert!(!stop_tail_matches(&[7, 1, 8], &tool_call_end));
        assert!(!stop_tail_matches(&[7], &tool_call_end));

        // Mixing both forms: a hit on either terminates.
        let stops = vec![done, tool_call_end];
        assert!(hit_stop_sequence(&[9, 42], &stops));
        assert!(hit_stop_sequence(&[9, 7, 8], &stops));
        assert!(!hit_stop_sequence(&[9, 7], &stops));
        assert!(!hit_stop_sequence(&[9], &[]));
    }

    #[test]
    fn matched_stop_len_reports_longest_overlapping_tail() {
        // No resolved stops: nothing matches, even on an empty tail.
        assert_eq!(matched_stop_len(&[1, 2, 3], &[]), None);
        assert_eq!(matched_stop_len(&[], &[vec![1]]), None);

        // Single-token stop.
        assert_eq!(matched_stop_len(&[1, 2, 3], &[vec![3]]), Some(1));
        assert_eq!(matched_stop_len(&[1, 2, 3], &[vec![4]]), None);

        // A partial suffix does not count.
        assert_eq!(matched_stop_len(&[1, 2, 3], &[vec![2, 4]]), None);

        // Both [3] and [2, 3] match; the longer stop wins so a caller strips
        // the complete sequence.
        assert_eq!(
            matched_stop_len(&[1, 2, 3], &[vec![3], vec![2, 3]]),
            Some(2)
        );

        // A non-overlapping stop elsewhere in the tail does not match.
        assert_eq!(matched_stop_len(&[1, 2, 3], &[vec![1, 2]]), None);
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
            halting: None,
            halting_head: None,
            layers,
            embed_tokens: rng.weights(vs * hd, 0.5),
            lm_head: rng.weights(hd * vs, 0.5),
            final_norm: rng.norm(hd),
            hidden_dim: hd,
            vocab_size: vs,
            num_layers,
            visits,
            loop_groups: Vec::new(),
            attention: crate::model::linear_attention::AttentionPattern::Full,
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
            mtp: None,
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

    /// A hybrid model has no KV cache for its linear layers. Decode must
    /// refuse by name instead of running full attention over an empty cache.
    #[test]
    fn hybrid_attention_decode_is_refused_by_name() {
        let mut model = tiny_model(0xC0FF_EE09, 1, false);
        model.attention = crate::model::linear_attention::AttentionPattern::Hybrid3To1;
        let mut gen = CpuTokenGenerator::new(model, 16);
        let err = gen
            .prefill_logits(&[0, 1], &decode_config(1, 1))
            .expect_err("hybrid decode must be refused");
        match err {
            FerrisResError::Unsupported(msg) => {
                assert!(
                    msg.contains("hybrid_3_to_1_linear_attention"),
                    "error must name the pattern: {msg}"
                );
                assert!(
                    msg.contains("cached decode supports only full attention"),
                    "error must name the unsupported path: {msg}"
                );
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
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

    /// Give a tiny model a deterministic synthetic MTP head. The projection
    /// copies the first `h` inputs (the hidden half of the concatenation), so
    /// drafts are correlated with the main model even though it was never
    /// trained; that exercises both acceptance and rejection.
    fn with_synthetic_mtp(mut model: CpuBlockAttnResModel) -> CpuBlockAttnResModel {
        // The MTP path refuses block boundaries (exact inter-block summary
        // rollback is not implemented); the f32 trainer export is plain too.
        model.block_config.boundary_layers.clear();
        model.block_config.num_blocks = 0;
        model.block_config.layers_per_block = 1;
        let h = model.hidden_dim;
        let mut proj = vec![0.0f32; 2 * h * h];
        for d in 0..h {
            // [2h, h] row-major [in, out]; rows h..2h are the embedding half.
            proj[(h + d) * h + d] = 1.0;
        }
        model.mtp = Some(crate::model::cpu_block_attn_res::MtpHead {
            norm_w: vec![1.0; 2 * h],
            proj,
            loss_weight: 0.5,
        });
        model
    }

    fn plain_tiny_model(seed: u64) -> CpuBlockAttnResModel {
        let mut model = tiny_model(seed, 1, false);
        model.block_config.boundary_layers.clear();
        model.block_config.num_blocks = 0;
        model.block_config.layers_per_block = 1;
        model
    }

    #[test]
    fn mtp_greedy_matches_standard_decode() {
        let prompt = vec![1u32, 2, 3, 4];
        let base = CpuGenerateConfig {
            temperature: 0.0,
            max_tokens: 12,
            visits: 1,
            ..Default::default()
        };

        let mut standard = CpuTokenGenerator::new(plain_tiny_model(0x5EED_1234), 64);
        let expected = standard.generate(&prompt, &base).expect("standard decode");

        let mtp_model = with_synthetic_mtp(plain_tiny_model(0x5EED_1234));
        let mut speculative = CpuTokenGenerator::new(mtp_model, 64);
        let cfg = CpuGenerateConfig {
            mtp_draft_tokens: 4,
            ..base
        };
        let actual = speculative
            .generate(&prompt, &cfg)
            .expect("MTP speculative decode");

        assert_eq!(
            actual, expected,
            "temperature-0 MTP decode must equal standard greedy decode"
        );
        let stats = speculative.mtp_stats().expect("MTP stats recorded");
        assert_eq!(stats.draft_tokens, 4);
        assert!(stats.rounds > 0);
        assert!(stats.proposed >= stats.accepted);
        assert!(stats.tokens_per_step() >= 1.0);
    }

    #[test]
    fn mtp_missing_head_is_refused() {
        let mut gen = CpuTokenGenerator::new(tiny_model(0xBAD_4EAD, 1, false), 32);
        let cfg = CpuGenerateConfig {
            temperature: 0.0,
            max_tokens: 4,
            visits: 1,
            mtp_draft_tokens: 2,
            ..Default::default()
        };
        let err = gen
            .generate(&[1, 2, 3], &cfg)
            .expect_err("a checkpoint without MTP must be refused");
        let text = format!("{err}");
        assert!(text.contains("no MTP head"), "unexpected error: {text}");
    }

    #[test]
    fn kv_rollback_truncates_to_accepted_length() {
        let mut cache = CpuModelKVCache::new(2, 16, 1, 4);
        for i in 0..6usize {
            let k = vec![i as f32; 4];
            let v = vec![(i + 10) as f32; 4];
            cache.layer(0).append(&k, &v, 1);
            cache.layer(1).append(&k, &v, 1);
        }
        assert_eq!(cache.len(), 6);
        // Simulate verifying a 4-token draft block and keeping 2 of it.
        cache.truncate_all(3);
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.layer_ref(0).keys().len(), 3 * 4);
        assert_eq!(cache.layer_ref(1).len(), 3);
        assert!((cache.layer_ref(0).keys()[2 * 4] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn mtp_decode_terminates_and_respects_max_tokens() {
        let mut gen = CpuTokenGenerator::new(with_synthetic_mtp(plain_tiny_model(0x10C0_DE01)), 64);
        let cfg = CpuGenerateConfig {
            temperature: 0.0,
            max_tokens: 5,
            visits: 1,
            mtp_draft_tokens: 8,
            ..Default::default()
        };
        let tokens = gen.generate(&[1, 2], &cfg).expect("decode must finish");
        assert!(tokens.len() <= 5, "max_tokens overrun: {tokens:?}");
        let stats = gen.mtp_stats().unwrap();
        assert!(stats.rounds <= 5, "rounds must be bounded: {stats:?}");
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
            halting: None,
            halting_head: None,
            layers: vec![layer],
            embed_tokens: embed,
            lm_head,
            final_norm: ones(hd),
            hidden_dim: hd,
            vocab_size: vocab,
            num_layers: 1,
            visits: 1,
            loop_groups: Vec::new(),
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
            attention: crate::model::linear_attention::AttentionPattern::Full,
            mtp: None,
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
        for (v, (ga, fb)) in gen
            .block_reps
            .iter()
            .zip(fresh.block_reps.iter())
            .enumerate()
        {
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
        let err = gen.generate(&[3, 3, 3, 3], &cfg).unwrap_err().to_string();
        assert!(err.contains("spec_sampling_unsupported"), "{err}");

        cfg.temperature = 0.0;
        cfg.repetition_penalty = 1.2;
        let err = gen.generate(&[3, 3, 3, 3], &cfg).unwrap_err().to_string();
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

    // -----------------------------------------------------------------
    // Adaptive-depth halting on the cached generator path
    // -----------------------------------------------------------------

    use crate::model::halting::{HaltingConfig, HaltingHead};

    fn halting_config() -> HaltingConfig {
        HaltingConfig {
            max_visits: 0,
            threshold: 0.9,
            ponder_weight: 0.01,
            min_visits: 1,
        }
    }

    /// A shared-KV model with a constant-bias halting head, so a test can pin
    /// the halting probability to ~0 (never halt) or ~1 (halt immediately).
    fn halting_model(seed: u64, visits: usize, bias: f32) -> CpuBlockAttnResModel {
        let mut model = tiny_model(seed, visits, false);
        model.kv_sharing = KvSharing::FirstVisitShared;
        model.halting = Some(halting_config());
        model.halting_head = Some(HaltingHead {
            weight: vec![0.0; model.hidden_dim],
            bias,
        });
        model
    }

    /// p ~ 0 keeps every visit, so the halting generator must agree with the
    /// model's own shared-KV cached path (same architecture, same depth).
    #[test]
    fn generator_halting_zero_probability_matches_model_cached() {
        use crate::inference::student_kv_cache::ModelKVCache;

        let seed = 0xC0FF_EE31;
        let visits = 3;
        let prefix: Vec<u32> = vec![1, 5, 2, 7, 0];
        let decoded: [u32; 3] = [3, 11, 8];

        // Model cached shared-KV reference.
        let model = halting_model(seed, visits, -30.0);
        let kv_dim = model.layers[0].num_kv_heads * model.layers[0].head_dim;
        let kv_dims = vec![kv_dim; model.num_layers];
        let mut cache = ModelKVCache::new(
            model.num_layers,
            model.hidden_dim,
            &kv_dims,
            model.block_config.layers_per_block.max(1),
            0,
        );
        let all = model
            .forward_prefill_halting(&prefix, &mut cache)
            .expect("shared KV supports cached halting");
        let vs = model.vocab_size;
        let model_prefill = all[(prefix.len() - 1) * vs..].to_vec();
        let mut model_decodes = Vec::new();
        for &token in &decoded {
            model_decodes.push(
                model
                    .forward_decode_halting(token, &mut cache)
                    .expect("decode stays on the shared-KV path"),
            );
        }

        // Generator with the same checkpoint.
        let mut gen = CpuTokenGenerator::new(halting_model(seed, visits, -30.0), 64);
        let cfg = decode_config(visits, 8);
        let got_prefill = gen.prefill_logits(&prefix, &cfg).expect("prefill");
        let d = max_abs_diff(&got_prefill, &model_prefill);
        assert!(d <= 1e-4, "generator/model halting prefill differ by {d}");
        assert_eq!(gen.kv_cache().num_layers(), gen.model().num_layers);
        for (i, &token) in decoded.iter().enumerate() {
            let got = gen.decode_logits(token, &cfg).expect("decode");
            let d = max_abs_diff(&got, &model_decodes[i]);
            assert!(
                d <= 1e-4,
                "generator/model halting decode differ by {d} at {i}"
            );
        }
    }

    /// p ~ 1 halts after the first visit, so the generator must equal a
    /// one-visit generator (and must not allocate visit-major KV slots).
    #[test]
    fn generator_halting_early_exit_matches_single_visit() {
        let seed = 0xC0FF_EE32;
        let prefix: Vec<u32> = vec![1, 5, 2, 7, 0];
        let decoded: [u32; 3] = [3, 11, 8];

        let mut halted = CpuTokenGenerator::new(halting_model(seed, 3, 30.0), 64);
        let mut one = CpuTokenGenerator::new(tiny_model(seed, 1, false), 64);
        let cfg = decode_config(3, 8);
        let one_cfg = decode_config(1, 8);

        let got_prefill = halted.prefill_logits(&prefix, &cfg).expect("prefill");
        let expected_prefill = one.prefill_logits(&prefix, &one_cfg).expect("prefill");
        let d = max_abs_diff(&got_prefill, &expected_prefill);
        assert!(
            d <= 1e-5,
            "early-exit prefill differs from one visit by {d}"
        );
        assert_eq!(
            halted.kv_cache().num_layers(),
            halted.model().num_layers,
            "shared halting keeps one slot per layer"
        );

        for &token in &decoded {
            let got = halted.decode_logits(token, &cfg).expect("decode");
            let expected = one.decode_logits(token, &one_cfg).expect("decode");
            let d = max_abs_diff(&got, &expected);
            assert!(d <= 1e-5, "early-exit decode differs from one visit by {d}");
        }
    }

    /// Per-visit sharing is refused by name before any KV is written.
    #[test]
    fn generator_halting_refuses_per_visit_by_name() {
        let mut model = tiny_model(0xC0FF_EE33, 3, false);
        model.halting = Some(halting_config());
        model.halting_head = Some(HaltingHead {
            weight: vec![0.0; model.hidden_dim],
            bias: 0.0,
        });
        let mut gen = CpuTokenGenerator::new(model, 64);
        let err = gen
            .prefill_logits(&[1, 5, 2, 7], &decode_config(3, 4))
            .expect_err("per-visit sharing is refused");
        let msg = err.to_string();
        assert!(msg.contains("first_visit_shared"), "{msg}");
        assert!(msg.contains("per_visit"), "{msg}");
    }

    /// The per-position state persists across prefill and decode and every
    /// row is a distribution.
    #[test]
    fn generator_halting_state_persists_across_decode() {
        let prompt: Vec<u32> = vec![1, 5, 2, 7, 0];
        let mut gen = CpuTokenGenerator::new(halting_model(0xC0FF_EE34, 4, 0.0), 64);
        let cfg = decode_config(4, 8);
        gen.prefill_logits(&prompt, &cfg).expect("prefill");
        let state = gen.halting_state().expect("prefill stores state");
        assert_eq!(state.weights.len(), prompt.len());
        for row in &state.weights {
            let sum: f32 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "weights sum to {sum}");
        }

        gen.decode_logits(3, &cfg).expect("decode");
        let state = gen.halting_state().expect("state persists");
        assert_eq!(state.weights.len(), prompt.len() + 1);
        let sum: f32 = state.weights.last().unwrap().iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "new position weights sum to {sum}"
        );
    }
}
