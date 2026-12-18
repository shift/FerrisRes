//! Speculative decoding — draft-then-verify for faster inference.
//!
//! Uses a small draft model (or n-gram predictor) to propose K candidate tokens,
//! then verifies them in a single batched forward pass through the main model.
//! Accepted tokens are committed; on rejection, the first mismatched token is
//! replaced with the main model's prediction and decoding continues normally.
//!
//! Target: 2-3× speedup for predictable text (code, structured data, etc.)
//!
//! Reference: Leviathan et al., "Fast Inference from Transformers via
//! Speculative Decoding" (2023)

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use crate::error::{FerrisResError, Result};
use crate::inference::logit_processors::{
    argmax_token, LogitProcessor, LogitProcessorConfig,
};

// ---------------------------------------------------------------------------
// Draft model trait
// ---------------------------------------------------------------------------

/// A draft model that proposes candidate tokens for speculative decoding.
pub trait DraftModel: Send + Sync {
    /// Propose K candidate tokens given the current context.
    /// Returns a vector of token IDs and their draft probabilities.
    fn propose(&mut self, last_token: u32, k: usize) -> Vec<DraftToken>;

    /// Reset the draft model state (e.g., at start of generation).
    fn reset(&mut self);

    /// Record an accepted token (to update n-gram state etc).
    fn record_token(&mut self, token: u32);

    /// Record a sequence of committed tokens (prompt or accepted output).
    fn record_tokens(&mut self, tokens: &[u32]) {
        for &token in tokens {
            self.record_token(token);
        }
    }

    /// Short stable name for logs/stats.
    fn name(&self) -> &'static str {
        "custom"
    }
}

/// A single draft token proposal.
#[derive(Debug, Clone)]
pub struct DraftToken {
    pub token_id: u32,
    pub draft_prob: f32,
}

// ---------------------------------------------------------------------------
// N-gram draft model
// ---------------------------------------------------------------------------

/// A simple n-gram based draft model that predicts tokens from recent history.
///
/// This doesn't require a separate neural network — it uses statistical
/// patterns in the token sequence to predict likely continuations.
/// Much cheaper than a neural draft model while still providing speedups
/// for repetitive/structured text.
pub struct NGramDraftModel {
    /// N-gram context length (e.g., 3 → use last 2 tokens to predict next).
    n: usize,
    /// History of recent tokens.
    history: Vec<u32>,
    /// N-gram frequency table: (n-1 tokens) → {token → count}.
    ngram_table: HashMap<Vec<u32>, HashMap<u32, usize>>,
    /// Maximum table entries (for memory control).
    max_entries: usize,
}

impl NGramDraftModel {
    pub fn new(n: usize) -> Self {
        Self {
            n: n.max(2),
            history: Vec::with_capacity(256),
            ngram_table: HashMap::new(),
            max_entries: 100_000,
        }
    }

    /// Create a 3-gram model with default settings.
    pub fn trigram() -> Self {
        Self::new(3)
    }

    /// Create a 4-gram model.
    pub fn fourgram() -> Self {
        Self::new(4)
    }

    /// Train the n-gram model from a corpus.
    pub fn train(&mut self, tokens: &[u32]) {
        if tokens.len() < self.n {
            return;
        }
        for i in 0..=(tokens.len() - self.n) {
            let context = tokens[i..i + self.n - 1].to_vec();
            let next = tokens[i + self.n - 1];
            let entry = self.ngram_table.entry(context).or_default();
            *entry.entry(next).or_insert(0) += 1;

            if self.ngram_table.len() > self.max_entries {
                // Evict least-used entries (simple LRU approximation)
                if let Some(key) = self.ngram_table.keys().next().cloned() {
                    self.ngram_table.remove(&key);
                }
            }
        }
    }

    /// Get top-k predictions given context.
    fn top_k(&self, context: &[u32], k: usize) -> Vec<DraftToken> {
        if let Some(nexts) = self.ngram_table.get(context) {
            let mut pairs: Vec<(u32, usize)> = nexts.iter().map(|(&t, &c)| (t, c)).collect();
            pairs.sort_by(|a, b| b.1.cmp(&a.1));
            let total: usize = pairs.iter().map(|(_, c)| *c).sum();
            pairs
                .into_iter()
                .take(k)
                .map(|(token_id, count)| DraftToken {
                    token_id,
                    draft_prob: count as f32 / total.max(1) as f32,
                })
                .collect()
        } else {
            Vec::new()
        }
    }

    /// Number of n-gram entries in the table.
    pub fn table_size(&self) -> usize {
        self.ngram_table.len()
    }
}

impl DraftModel for NGramDraftModel {
    fn propose(&mut self, _last_token: u32, k: usize) -> Vec<DraftToken> {
        if self.history.len() >= self.n - 1 {
            let start = self.history.len() - (self.n - 1);
            let context = &self.history[start..];
            let proposals = self.top_k(context, k);
            if !proposals.is_empty() {
                return proposals;
            }
        }
        // Fallback: try shorter context
        if self.history.len() >= 1 {
            let context = &self.history[self.history.len() - 1..];
            let proposals = self.top_k(context, k);
            if !proposals.is_empty() {
                return proposals;
            }
        }
        Vec::new()
    }

    fn reset(&mut self) {
        self.history.clear();
    }

    fn record_token(&mut self, token: u32) {
        self.history.push(token);
        if self.history.len() > 512 {
            self.history.drain(0..256);
        }
    }
}

// ---------------------------------------------------------------------------
// Betelgeuse-style ngram-mod draft model
// ---------------------------------------------------------------------------

/// Sentinel for an empty fixed hash-pool slot. Token id `u32::MAX` is reserved.
const EMPTY_TOKEN: u32 = u32::MAX;

/// Configuration for the fixed-pool n-gram draft model ("ngram-mod" idea from
/// Betelgeuse, MIT; see `docs/speculative-decoding.md`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramModConfig {
    /// log2 of the fixed pool size. Default 22 -> 4,194,304 u32 entries = 16 MiB.
    pub table_bits: u32,
    /// Number of recent tokens rolled into the LCG hash context.
    pub n_match: usize,
    /// Minimum number of draft tokens to return (shorter chains are discarded).
    pub n_min: usize,
    /// Maximum number of draft tokens to propose in one round.
    pub n_max: usize,
    /// When true the caller is expected to share one pool across requests via
    /// [`NgramModDraftModel::with_pool`]. The model never allocates anything
    /// larger than one fixed table either way.
    pub shared_pool: bool,
}

impl Default for NgramModConfig {
    fn default() -> Self {
        Self {
            table_bits: 22,
            n_match: 4,
            n_min: 1,
            n_max: 8,
            shared_pool: false,
        }
    }
}

impl NgramModConfig {
    /// Validate bounds with named errors (`spec_invalid_params: ...`).
    pub fn validate(&self) -> Result<()> {
        if self.table_bits == 0 || self.table_bits > 26 {
            return Err(FerrisResError::Unsupported(format!(
                "spec_invalid_params: ngram-mod table_bits must be in 1..=26 (got {})",
                self.table_bits
            )));
        }
        if self.n_match == 0 || self.n_match > 64 {
            return Err(FerrisResError::Unsupported(format!(
                "spec_invalid_params: ngram-mod n_match must be in 1..=64 (got {})",
                self.n_match
            )));
        }
        if self.n_min == 0 || self.n_min > 128 {
            return Err(FerrisResError::Unsupported(format!(
                "spec_invalid_params: ngram-mod n_min must be in 1..=128 (got {})",
                self.n_min
            )));
        }
        if self.n_max < self.n_min || self.n_max > 128 {
            return Err(FerrisResError::Unsupported(format!(
                "spec_invalid_params: ngram-mod n_max must be in n_min..=128 (n_min={}, n_max={})",
                self.n_min, self.n_max
            )));
        }
        Ok(())
    }
}

/// Fixed-size hash pool: `2^table_bits` 32-bit token ids. No per-entry heap
/// allocation and no growth as tokens are recorded.
#[derive(Debug)]
pub struct NgramModPool {
    entries: Vec<u32>,
}

impl NgramModPool {
    pub fn new(table_bits: u32) -> Result<Self> {
        if table_bits == 0 || table_bits > 26 {
            return Err(FerrisResError::Unsupported(format!(
                "spec_invalid_params: ngram-mod table_bits must be in 1..=26 (got {table_bits})"
            )));
        }
        Ok(Self {
            entries: vec![EMPTY_TOKEN; 1usize << table_bits],
        })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn memory_bytes(&self) -> usize {
        self.entries.len() * std::mem::size_of::<u32>()
    }

    pub fn clear(&mut self) {
        self.entries.fill(EMPTY_TOKEN);
    }

    fn get(&self, idx: usize) -> u32 {
        self.entries[idx]
    }

    fn set(&mut self, idx: usize, token: u32) {
        self.entries[idx] = token;
    }
}

/// Constant-memory n-gram draft model using a rolling LCG hash pool.
///
/// Design ported from Betelgeuse's `ngram-mod` (MIT): store the token that
/// followed each hashed n-token context; draft by walking the chain, stopping
/// at a miss or `n_max`. Unlike [`NGramDraftModel`] (a growing HashMap) the
/// table is a fixed `Vec<u32>` whose size is chosen at construction.
pub struct NgramModDraftModel {
    config: NgramModConfig,
    pool: Arc<Mutex<NgramModPool>>,
    /// Bounded recent history; only the last `n_match` tokens matter.
    history: VecDeque<u32>,
}

impl NgramModDraftModel {
    pub fn new(config: NgramModConfig) -> Result<Self> {
        config.validate()?;
        let pool = Arc::new(Mutex::new(NgramModPool::new(config.table_bits)?));
        Ok(Self {
            config,
            pool,
            history: VecDeque::with_capacity(64),
        })
    }

    /// Build a drafter backed by an existing shared pool (cross-request mode).
    pub fn with_pool(config: NgramModConfig, pool: Arc<Mutex<NgramModPool>>) -> Result<Self> {
        config.validate()?;
        let expected = 1usize << config.table_bits;
        let actual = pool.lock().map(|p| p.len()).unwrap_or(0);
        if actual != expected {
            return Err(FerrisResError::Unsupported(format!(
                "spec_invalid_params: shared ngram-mod pool has {actual} entries, config table_bits={} expects {expected}",
                config.table_bits
            )));
        }
        Ok(Self {
            config,
            pool,
            history: VecDeque::with_capacity(64),
        })
    }

    pub fn config(&self) -> &NgramModConfig {
        &self.config
    }

    pub fn pool_handle(&self) -> Arc<Mutex<NgramModPool>> {
        Arc::clone(&self.pool)
    }

    pub fn table_size(&self) -> usize {
        self.pool.lock().map(|p| p.len()).unwrap_or(0)
    }

    pub fn memory_bytes(&self) -> usize {
        self.pool.lock().map(|p| p.memory_bytes()).unwrap_or(0)
    }

    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    /// Clear the per-request rolling history. The pool is preserved so a
    /// per-request model can be reset cheaply; use [`Self::clear_pool`] to
    /// truly empty it.
    pub fn clear_history(&mut self) {
        self.history.clear();
    }

    pub fn clear_pool(&mut self) {
        if let Ok(mut pool) = self.pool.lock() {
            pool.clear();
        }
    }

    /// Rolling LCG hash over the last `n_match` context tokens. Each token is
    /// mixed into the low bits (via a second LCG step and an xor-shift), so
    /// short contexts do not collide by construction at a small table_bits.
    fn hash_context(&self, context: &[u32]) -> usize {
        let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
        for &token in context {
            h = h
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            h ^= (token as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h = h
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            h ^= h >> 32;
        }
        let mask = (1usize << self.config.table_bits) - 1;
        (h as usize) & mask
    }

    fn context(&self) -> Vec<u32> {
        self.history.iter().copied().collect()
    }

    /// Propose token ids directly (without draft probabilities).
    pub fn propose_ids(&mut self, k: usize) -> Vec<u32> {
        self.propose(0, k).into_iter().map(|d| d.token_id).collect()
    }
}

impl DraftModel for NgramModDraftModel {
    fn propose(&mut self, _last_token: u32, k: usize) -> Vec<DraftToken> {
        let max_len = k.min(self.config.n_max);
        if max_len == 0 || self.history.len() < self.config.n_match {
            return Vec::new();
        }
        let mut context = self.context();
        // Keep exactly the rolling n_match window.
        if context.len() > self.config.n_match {
            let start = context.len() - self.config.n_match;
            context.drain(0..start);
        }
        let mut out = Vec::with_capacity(max_len);
        let pool = match self.pool.lock() {
            Ok(p) => p,
            Err(_) => return Vec::new(),
        };
        while out.len() < max_len {
            let idx = self.hash_context(&context);
            let next = pool.get(idx);
            if next == EMPTY_TOKEN {
                break;
            }
            out.push(DraftToken {
                token_id: next,
                draft_prob: 1.0,
            });
            // Autoregressive chain extension for the next lookup.
            if context.len() == self.config.n_match {
                context.remove(0);
            }
            context.push(next);
        }
        drop(pool);
        if out.len() < self.config.n_min {
            out.clear();
        }
        out
    }

    fn reset(&mut self) {
        self.history.clear();
    }

    fn record_token(&mut self, token: u32) {
        if token == EMPTY_TOKEN {
            return;
        }
        if self.history.len() == self.config.n_match {
            let context = self.context();
            let idx = self.hash_context(&context);
            if let Ok(mut pool) = self.pool.lock() {
                pool.set(idx, token);
            }
        }
        self.history.push_back(token);
        while self.history.len() > self.config.n_match {
            self.history.pop_front();
        }
    }

    fn record_tokens(&mut self, tokens: &[u32]) {
        for &token in tokens {
            self.record_token(token);
        }
    }

    fn name(&self) -> &'static str {
        "ngram-mod"
    }
}

// ---------------------------------------------------------------------------
// Greedy speculative verification / stats / decoder state
// ---------------------------------------------------------------------------

/// Greedy verification outcome for one draft block.
#[derive(Debug, Clone)]
pub struct GreedyVerifyResult {
    /// Emitted tokens: accepted draft prefix plus the target's correction
    /// (or the bonus token when every draft was accepted).
    pub tokens: Vec<u32>,
    /// Number of draft tokens accepted (0..=draft.len()).
    pub accepted_drafts: usize,
    /// True when the whole draft block matched.
    pub fully_accepted: bool,
    /// Number of draft tokens that must be discarded from the KV cache.
    pub rejected_drafts: usize,
}

/// Greedy verification using the same tie-breaking argmax as the normal
/// LogitProcessor greedy path.
///
/// `logits_after[i]` is the target logits after feeding `draft[i]` to the
/// target (so its argmax predicts the token after `draft[i]`). `base_logits`
/// predicts the token after the already-committed prefix.
pub fn verify_greedy_drafts(
    base_logits: &[f32],
    draft: &[u32],
    logits_after: &[Vec<f32>],
) -> GreedyVerifyResult {
    let k = draft.len();
    if k == 0 {
        return GreedyVerifyResult {
            tokens: vec![argmax_token(base_logits) as u32],
            accepted_drafts: 0,
            fully_accepted: false,
            rejected_drafts: 0,
        };
    }
    let mut accepted = 0usize;
    for i in 0..k {
        let logits = if i == 0 {
            base_logits
        } else if i - 1 < logits_after.len() {
            logits_after[i - 1].as_slice()
        } else {
            break;
        };
        let predicted = argmax_token(logits) as u32;
        if predicted == draft[i] {
            accepted += 1;
        } else {
            let mut tokens = draft[..accepted].to_vec();
            tokens.push(predicted);
            return GreedyVerifyResult {
                tokens,
                accepted_drafts: accepted,
                fully_accepted: false,
                rejected_drafts: k - accepted,
            };
        }
    }
    let mut tokens = draft[..accepted].to_vec();
    // All accepted: emit one bonus token from the target's last position.
    let bonus = if k - 1 < logits_after.len() {
        argmax_token(&logits_after[k - 1]) as u32
    } else {
        argmax_token(base_logits) as u32
    };
    tokens.push(bonus);
    GreedyVerifyResult {
        tokens,
        accepted_drafts: accepted,
        fully_accepted: accepted == k,
        rejected_drafts: k.saturating_sub(accepted),
    }
}

/// Aggregate speculative decoding counters.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpeculativeStats {
    /// Draft proposal calls (including calls that returned no draft).
    pub calls: u64,
    /// Proposals that returned at least one draft token.
    pub drafts_generated: u64,
    /// Proposals whose entire draft block was accepted.
    pub drafts_accepted: u64,
    /// Total draft tokens proposed.
    pub draft_tokens_proposed: u64,
    /// Total draft tokens accepted by the target.
    pub draft_tokens_accepted: u64,
    /// Bonus tokens emitted when a whole draft block was accepted.
    pub bonus_tokens: u64,
}

impl SpeculativeStats {
    /// Fraction of drafted tokens accepted (0 when nothing was proposed).
    pub fn acceptance_rate(&self) -> f32 {
        if self.draft_tokens_proposed == 0 {
            0.0
        } else {
            self.draft_tokens_accepted as f32 / self.draft_tokens_proposed as f32
        }
    }

    /// Fraction of non-empty draft blocks fully accepted.
    pub fn draft_acceptance_rate(&self) -> f32 {
        if self.drafts_generated == 0 {
            0.0
        } else {
            self.drafts_accepted as f32 / self.drafts_generated as f32
        }
    }
}

/// Validate that logit-processor settings are compatible with greedy
/// speculative verification. Sampling, penalties, top-k and top-p are refused
/// by name rather than silently verifying with a different distribution.
pub fn validate_greedy_compat(config: &LogitProcessorConfig) -> Result<()> {
    if config.temperature != 0.0 {
        return Err(FerrisResError::Unsupported(format!(
            "spec_sampling_unsupported: speculative decoding is greedy-only; temperature must be 0.0 (got {})",
            config.temperature
        )));
    }
    if config.top_k != 0 || config.top_p < 1.0 {
        return Err(FerrisResError::Unsupported(format!(
            "spec_logit_processor_unsupported: speculative decoding cannot safely apply top_k={} / top_p={} during verification; disable them",
            config.top_k, config.top_p
        )));
    }
    if config.repetition_penalty != 1.0
        || config.frequency_penalty != 0.0
        || config.presence_penalty != 0.0
    {
        return Err(FerrisResError::Unsupported(format!(
            "spec_logit_processor_unsupported: speculative decoding cannot safely apply penalty processors during verification (repetition_penalty={}, frequency_penalty={}, presence_penalty={})",
            config.repetition_penalty, config.frequency_penalty, config.presence_penalty
        )));
    }
    Ok(())
}

/// Stateful draft/statistics driver shared by the CPU and GPU generators.
pub struct SpeculativeDecoder {
    config: SpeculativeConfig,
    drafter: NgramModDraftModel,
    stats: SpeculativeStats,
}

impl SpeculativeDecoder {
    pub fn new(config: SpeculativeConfig) -> Result<Self> {
        config.validate()?;
        let drafter = if let Some(ref pool) = config.pool {
            NgramModDraftModel::with_pool(config.ngram_mod.clone(), Arc::clone(pool))?
        } else {
            NgramModDraftModel::new(config.ngram_mod.clone())?
        };
        Ok(Self {
            config,
            drafter,
            stats: SpeculativeStats::default(),
        })
    }

    pub fn reset_for_prompt(&mut self, prompt: &[u32]) {
        self.drafter.reset();
        self.drafter.record_tokens(prompt);
    }

    /// Propose a variable-length draft block (`n_min..=n_max`).
    pub fn propose_draft(&mut self) -> Vec<u32> {
        self.stats.calls += 1;
        let draft = self.drafter.propose_ids(self.config.ngram_mod.n_max);
        if !draft.is_empty() {
            self.stats.drafts_generated += 1;
            self.stats.draft_tokens_proposed += draft.len() as u64;
        }
        draft
    }

    /// Record a verification outcome and update acceptance counters.
    pub fn record_verify(&mut self, result: &GreedyVerifyResult) {
        self.stats.draft_tokens_accepted += result.accepted_drafts as u64;
        if result.fully_accepted {
            self.stats.drafts_accepted += 1;
            self.stats.bonus_tokens += 1;
        }
    }

    /// Record committed output tokens (accepted drafts and correction) so the
    /// next proposal conditions on the full committed context.
    pub fn record_output_tokens(&mut self, tokens: &[u32]) {
        self.drafter.record_tokens(tokens);
    }

    pub fn stats(&self) -> SpeculativeStats {
        self.stats.clone()
    }

    /// Publish stats to the optional shared sink and log them.
    pub fn publish_stats(&self) {
        if let Some(ref sink) = self.config.stats {
            if let Ok(mut slot) = sink.lock() {
                *slot = self.stats.clone();
            }
        }
        let rate = self.stats.acceptance_rate();
        tracing::info!(
            event = "speculative_stats",
            calls = self.stats.calls,
            drafts_generated = self.stats.drafts_generated,
            drafts_accepted = self.stats.drafts_accepted,
            draft_tokens_proposed = self.stats.draft_tokens_proposed,
            draft_tokens_accepted = self.stats.draft_tokens_accepted,
            bonus_tokens = self.stats.bonus_tokens,
            acceptance_rate = rate,
            draft_acceptance_rate = self.stats.draft_acceptance_rate(),
            "speculative decoding stats"
        );
    }
}

// ---------------------------------------------------------------------------
// Speculative decoding engine
// ---------------------------------------------------------------------------

/// Configuration for speculative decoding.
#[derive(Debug, Clone)]
pub struct SpeculativeConfig {
    /// Number of draft tokens to propose per step (legacy/engine knob).
    pub draft_length: usize,
    /// Temperature for verification sampling (generation path requires 0.0).
    pub temperature: f32,
    /// Maximum number of speculation rounds before falling back.
    pub max_rounds: usize,
    /// Sampling RNG seed. `Some` makes verification sampling reproducible.
    pub seed: Option<u64>,
    /// Fixed-pool ngram-mod drafter parameters.
    pub ngram_mod: NgramModConfig,
    /// Optional sink that receives the final stats snapshot.
    pub stats: Option<Arc<Mutex<SpeculativeStats>>>,
    /// Optional externally shared ngram-mod hash pool (cross-request mode).
    pub pool: Option<Arc<Mutex<NgramModPool>>>,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            draft_length: 5,
            seed: None,
            temperature: 1.0,
            max_rounds: 100,
            ngram_mod: NgramModConfig::default(),
            stats: None,
            pool: None,
        }
    }
}

impl SpeculativeConfig {
    pub fn new(draft_length: usize) -> Self {
        Self {
            draft_length,
            ..Default::default()
        }
    }

    /// Validate the ngram-mod parameters (named errors).
    pub fn validate(&self) -> Result<()> {
        self.ngram_mod.validate()
    }
}

/// Result of a single speculative decoding step.
#[derive(Debug)]
pub struct SpeculativeResult {
    /// Accepted token IDs (all verified by main model).
    pub accepted_tokens: Vec<u32>,
    /// Whether the speculation was fully accepted (all K tokens matched).
    pub fully_accepted: bool,
    /// Number of draft tokens proposed.
    pub draft_count: usize,
    /// Acceptance rate (accepted / proposed).
    pub acceptance_rate: f32,
}

/// The speculative decoding engine.
///
/// Orchestrates draft-then-verify: the draft model proposes tokens,
/// the main model verifies them in a single batched pass, and accepted
/// tokens are committed to the output.
pub struct SpeculativeEngine {
    config: SpeculativeConfig,
    draft_model: Box<dyn DraftModel>,
    /// Logit processor for the main model's verification.
    #[allow(dead_code)]
    logit_processor: LogitProcessor,
}

impl SpeculativeEngine {
    pub fn new(config: SpeculativeConfig, draft_model: Box<dyn DraftModel>) -> Self {
        let logit_config = LogitProcessorConfig {
            temperature: config.temperature,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repetition_window: 0,
            seed: config.seed,
        };
        Self {
            config,
            draft_model,
            logit_processor: LogitProcessor::new(logit_config),
        }
    }

    /// Create an engine with an n-gram draft model.
    pub fn with_ngram(config: SpeculativeConfig, n: usize) -> Self {
        Self::new(config, Box::new(NGramDraftModel::new(n)))
    }

    /// Train the n-gram draft model from a corpus.
    /// Only works if the draft model is an NGramDraftModel.
    pub fn train_draft(&mut self, tokens: &[u32]) {
        // We can't downcast Box<dyn DraftModel> easily, so we just
        // call record_token for each token to build up context
        for &token in tokens {
            self.draft_model.record_token(token);
        }
    }

    /// Reset state for a new generation.
    pub fn reset(&mut self) {
        self.draft_model.reset();
    }

    /// Propose K draft tokens.
    pub fn propose(&mut self, last_token: u32) -> Vec<DraftToken> {
        let k = self.config.draft_length;
        let proposals = self.draft_model.propose(last_token, k);
        // If draft model couldn't produce enough, pad with the last token
        self.draft_model.record_token(last_token);
        proposals
    }

    /// Verify draft tokens against main model logits.
    ///
    /// Given the draft proposals and the main model's logits for each position,
    /// accept the longest matching prefix using rejection sampling.
    ///
    /// Returns accepted tokens and whether to continue speculation.
    pub fn verify(
        &mut self,
        draft_tokens: &[DraftToken],
        main_logits: &[Vec<f32>],
        vocab_size: usize,
    ) -> SpeculativeResult {
        let draft_count = draft_tokens.len();
        if draft_count == 0 || main_logits.is_empty() {
            return SpeculativeResult {
                accepted_tokens: Vec::new(),
                fully_accepted: false,
                draft_count: 0,
                acceptance_rate: 0.0,
            };
        }

        let mut accepted = Vec::new();
        let mut all_accepted = true;

        for (i, draft) in draft_tokens.iter().enumerate() {
            if i >= main_logits.len() {
                break;
            }
            let logits = &main_logits[i];

            // Get main model's probability for the draft token
            let main_prob = softmax_prob(logits, draft.token_id as usize, vocab_size);

            // Rejection sampling: accept with probability min(1, p_main / p_draft)
            let acceptance_prob = if draft.draft_prob > 0.0 {
                (main_prob / draft.draft_prob).min(1.0)
            } else {
                1.0
            };

            // Deterministic verification for simplicity: accept if main model
            // also ranks this token in top-1 or with sufficient probability
            let main_top1 = argmax(logits);
            if main_top1 == draft.token_id as usize {
                // Perfect match — accept
                accepted.push(draft.token_id);
                self.draft_model.record_token(draft.token_id);
            } else if acceptance_prob > 0.5 {
                // Probabilistic acceptance
                accepted.push(draft.token_id);
                self.draft_model.record_token(draft.token_id);
            } else {
                // Rejection — use main model's top-1 instead
                accepted.push(main_top1 as u32);
                self.draft_model.record_token(main_top1 as u32);
                all_accepted = false;
                break;
            }
        }

        // If all draft tokens were accepted, add one more from main model's
        // logits at the last position
        if all_accepted && !main_logits.is_empty() {
            let last_logits = &main_logits[main_logits.len() - 1];
            let bonus_token = argmax(last_logits) as u32;
            accepted.push(bonus_token);
            self.draft_model.record_token(bonus_token);
        }

        let acceptance_rate = if draft_count > 0 {
            let accepted_count = accepted.len().min(draft_count);
            accepted_count as f32 / draft_count as f32
        } else {
            0.0
        };

        SpeculativeResult {
            accepted_tokens: accepted,
            fully_accepted: all_accepted,
            draft_count,
            acceptance_rate,
        }
    }

    /// Get the configuration.
    pub fn config(&self) -> &SpeculativeConfig {
        &self.config
    }
}

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn softmax_prob(logits: &[f32], token_idx: usize, _vocab_size: usize) -> f32 {
    if token_idx >= logits.len() {
        return 0.0;
    }
    let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exp_sum: f32 = logits.iter().map(|&v| (v - max_val).exp()).sum();
    if exp_sum == 0.0 {
        return 0.0;
    }
    (logits[token_idx] - max_val).exp() / exp_sum
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ngram_draft_model_basic() {
        let mut model = NGramDraftModel::new(3);
        model.train(&[1, 2, 3, 1, 2, 4, 1, 2, 3]);

        // After [1, 2], should predict 3 or 4
        model.history = vec![1, 2];
        let proposals = model.propose(2, 5);
        assert!(!proposals.is_empty());
        // 3 appears twice after [1,2], 4 appears once
        assert_eq!(proposals[0].token_id, 3);
    }

    #[test]
    fn test_ngram_draft_model_empty() {
        let model = NGramDraftModel::new(3);
        assert_eq!(model.table_size(), 0);
    }

    #[test]
    fn test_ngram_train_and_query() {
        let mut model = NGramDraftModel::trigram();
        model.train(&[10, 20, 30, 10, 20, 30, 10, 20, 40]);
        model.history = vec![10, 20];

        let proposals = model.propose(20, 3);
        assert!(proposals.len() >= 1);
        // 30 appears 2× after [10,20], 40 appears 1× → 30 is top
        assert_eq!(proposals[0].token_id, 30);
    }

    #[test]
    fn test_ngram_fourgram() {
        let mut model = NGramDraftModel::fourgram();
        model.train(&[1, 2, 3, 4, 1, 2, 3, 5]);
        model.history = vec![1, 2, 3];

        let proposals = model.propose(3, 3);
        assert!(!proposals.is_empty());
    }

    #[test]
    fn test_ngram_record_and_evict() {
        let mut model = NGramDraftModel::new(2);
        model.history = vec![1];
        model.record_token(2);
        model.record_token(3);
        assert_eq!(&model.history, &[1, 2, 3]);
    }

    #[test]
    fn test_speculative_config_default() {
        let config = SpeculativeConfig::default();
        assert_eq!(config.draft_length, 5);
        assert_eq!(config.max_rounds, 100);
    }

    #[test]
    fn test_speculative_verify_all_accepted() {
        let mut engine = SpeculativeEngine::with_ngram(SpeculativeConfig::new(3), 3);

        let draft = vec![
            DraftToken {
                token_id: 10,
                draft_prob: 0.8,
            },
            DraftToken {
                token_id: 20,
                draft_prob: 0.7,
            },
            DraftToken {
                token_id: 30,
                draft_prob: 0.6,
            },
        ];

        // Main logits that agree with draft tokens (make them argmax)
        let mut logits1 = vec![0.0f32; 100];
        logits1[10] = 10.0;
        let mut logits2 = vec![0.0f32; 100];
        logits2[20] = 10.0;
        let mut logits3 = vec![0.0f32; 100];
        logits3[30] = 10.0;

        let main_logits = vec![logits1, logits2, logits3];
        let result = engine.verify(&draft, &main_logits, 100);

        // All 3 draft tokens accepted + 1 bonus = 4
        assert!(result.accepted_tokens.len() >= 3);
        assert!(result.fully_accepted);
        assert_eq!(result.draft_count, 3);
    }

    #[test]
    fn test_speculative_verify_rejection() {
        let mut engine = SpeculativeEngine::with_ngram(SpeculativeConfig::new(3), 3);

        let draft = vec![
            DraftToken {
                token_id: 10,
                draft_prob: 0.9,
            },
            DraftToken {
                token_id: 20,
                draft_prob: 0.8,
            },
        ];

        // First logits agree, second disagrees
        let mut logits1 = vec![0.0f32; 100];
        logits1[10] = 10.0;
        let mut logits2 = vec![0.0f32; 100];
        logits2[99] = 10.0; // Main model wants token 99, not 20

        let main_logits = vec![logits1, logits2];
        let result = engine.verify(&draft, &main_logits, 100);

        assert!(!result.fully_accepted);
        assert_eq!(result.accepted_tokens[0], 10); // first accepted
        assert_eq!(result.accepted_tokens[1], 99); // second rejected → main's choice
    }

    #[test]
    fn test_speculative_verify_empty() {
        let mut engine = SpeculativeEngine::with_ngram(SpeculativeConfig::new(3), 3);
        let result = engine.verify(&[], &[], 100);
        assert!(result.accepted_tokens.is_empty());
        assert_eq!(result.acceptance_rate, 0.0);
    }

    #[test]
    fn test_softmax_prob() {
        let logits = vec![1.0, 2.0, 3.0];
        let p0 = softmax_prob(&logits, 0, 3);
        let p1 = softmax_prob(&logits, 1, 3);
        let p2 = softmax_prob(&logits, 2, 3);
        assert!(p2 > p1);
        assert!(p1 > p0);
        let total = p0 + p1 + p2;
        assert!((total - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_argmax() {
        assert_eq!(argmax(&[1.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[5.0, 1.0, 2.0]), 0);
    }

    // ---- ngram-mod drafter tests ----

    fn mod_cfg(bits: u32, n_match: usize, n_min: usize, n_max: usize) -> NgramModConfig {
        NgramModConfig {
            table_bits: bits,
            n_match,
            n_min,
            n_max,
            shared_pool: false,
        }
    }

    #[test]
    fn test_ngram_mod_invalid_params_are_named_errors() {
        let bad = [
            mod_cfg(0, 3, 1, 4),
            mod_cfg(27, 3, 1, 4),
            mod_cfg(8, 0, 1, 4),
            mod_cfg(8, 3, 0, 4),
            mod_cfg(8, 3, 5, 4),
            mod_cfg(8, 3, 1, 129),
        ];
        for cfg in bad {
            let err = NgramModDraftModel::new(cfg).err().expect("must refuse");
            let msg = err.to_string();
            assert!(
                msg.contains("spec_invalid_params"),
                "expected named invalid-params error, got {msg}"
            );
        }
    }

    #[test]
    fn test_ngram_mod_fixed_memory_bound() {
        let mut model = NgramModDraftModel::new(mod_cfg(8, 3, 1, 4)).unwrap();
        assert_eq!(model.table_size(), 256);
        assert_eq!(model.memory_bytes(), 256 * 4);
        // Recording far more tokens than table entries must not grow the pool.
        let tokens: Vec<u32> = (0..10_000).map(|i| i % 17).collect();
        model.record_tokens(&tokens);
        assert_eq!(model.table_size(), 256);
        assert_eq!(model.memory_bytes(), 256 * 4);
        assert!(model.history_len() <= 3);
    }

    #[test]
    fn test_ngram_mod_deterministic() {
        let cfg = mod_cfg(10, 3, 1, 5);
        let tokens = vec![1, 2, 3, 1, 2, 3, 1, 2, 3];
        let mut a = NgramModDraftModel::new(cfg.clone()).unwrap();
        let mut b = NgramModDraftModel::new(cfg).unwrap();
        a.record_tokens(&tokens);
        b.record_tokens(&tokens);
        let pa = a.propose_ids(5);
        let pb = b.propose_ids(5);
        assert!(!pa.is_empty());
        assert_eq!(pa, pb);
    }

    #[test]
    fn test_ngram_mod_updates_from_prompt_and_committed_tokens() {
        let mut model = NgramModDraftModel::new(mod_cfg(10, 3, 1, 4)).unwrap();
        model.record_tokens(&[4, 5, 6, 7, 4, 5, 6]);
        // Last context (4,5,6) maps to the stored next token 7.
        assert_eq!(model.propose_ids(4), vec![7, 4, 5, 6]);
        // Committing the first accepted draft token advances the context to
        // (5,6,7); the next proposal conditions on the committed token.
        model.record_token(7);
        assert_eq!(model.propose_ids(1), vec![4]);
    }

    #[test]
    fn test_ngram_mod_variable_length_and_n_min_n_max() {
        let seq = [1u32, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3];
        let mut model = NgramModDraftModel::new(mod_cfg(10, 3, 1, 4)).unwrap();
        model.record_tokens(&seq);
        let cfg = model.config().clone();
        assert_eq!(cfg.n_min, 1);
        assert_eq!(cfg.n_max, 4);
        // Chain is periodic; clipped at n_max.
        let d = model.propose_ids(10);
        assert_eq!(d, vec![1, 2, 3, 1]);
        // k caps the length too.
        assert_eq!(model.propose_ids(2), vec![1, 2]);
        // A chain that ends on a pool miss is shorter than n_max; a min
        // length above the available chain discards the short draft.
        let pool = Arc::new(Mutex::new(NgramModPool::new(10).unwrap()));
        let seed_cfg = mod_cfg(10, 3, 1, 4);
        let mut seed = NgramModDraftModel::with_pool(seed_cfg.clone(), Arc::clone(&pool)).unwrap();
        seed.record_tokens(&[7, 8, 9, 10]);
        let mut short = NgramModDraftModel::with_pool(seed_cfg, Arc::clone(&pool)).unwrap();
        short.record_tokens(&[7, 8, 9]);
        assert_eq!(short.propose_ids(6), vec![10]);
        let mut strict =
            NgramModDraftModel::with_pool(mod_cfg(10, 3, 5, 6), pool).unwrap();
        strict.record_tokens(&[7, 8, 9]);
        assert!(strict.propose_ids(6).is_empty());
    }

    #[test]
    fn test_ngram_mod_truncates_context_at_start_of_history() {
        let mut model = NgramModDraftModel::new(mod_cfg(10, 3, 1, 4)).unwrap();
        // Fewer than n_match tokens: no full context, so no draft.
        model.record_tokens(&[1, 2]);
        assert!(model.propose_ids(4).is_empty());
        // Exactly n_match tokens still has no recorded successor.
        model.record_token(3);
        assert!(model.propose_ids(4).is_empty());
        // Recording the successor then returning the window to [1,2,3]
        // makes the stored transition findable.
        model.record_tokens(&[4, 1, 2, 3]);
        assert_eq!(model.propose_ids(1), vec![4]);
        model.reset();
        assert_eq!(model.history_len(), 0);
        assert!(model.propose_ids(4).is_empty());
    }

    #[test]
    fn test_ngram_mod_shared_pool_across_requests() {
        let pool = Arc::new(Mutex::new(NgramModPool::new(10).unwrap()));
        let mut cfg = mod_cfg(10, 3, 1, 3);
        cfg.shared_pool = true;
        let mut a = NgramModDraftModel::with_pool(cfg.clone(), Arc::clone(&pool)).unwrap();
        a.record_tokens(&[1, 2, 3, 4]);
        let mut b = NgramModDraftModel::with_pool(cfg, pool).unwrap();
        // b only establishes the context [1,2,3]; the pool entry came from a.
        b.record_tokens(&[1, 2, 3]);
        assert_eq!(b.propose_ids(3), vec![4]);
        // Mismatched pool size is refused by name.
        let wrong = Arc::new(Mutex::new(NgramModPool::new(8).unwrap()));
        let err = NgramModDraftModel::with_pool(
            mod_cfg(10, 3, 1, 3),
            wrong,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(err.contains("spec_invalid_params"), "{err}");
    }

    #[test]
    fn test_speculative_greedy_compat_refuses_sampling_and_processors() {
        assert!(validate_greedy_compat(&LogitProcessorConfig::greedy()).is_ok());
        let mut cfg = LogitProcessorConfig::greedy();
        cfg.temperature = 0.7;
        let err = validate_greedy_compat(&cfg).unwrap_err().to_string();
        assert!(err.contains("spec_sampling_unsupported"), "{err}");
        let mut cfg = LogitProcessorConfig::greedy();
        cfg.top_k = 5;
        let err = validate_greedy_compat(&cfg).unwrap_err().to_string();
        assert!(err.contains("spec_logit_processor_unsupported"), "{err}");
        let mut cfg = LogitProcessorConfig::greedy();
        cfg.repetition_penalty = 1.2;
        let err = validate_greedy_compat(&cfg).unwrap_err().to_string();
        assert!(err.contains("spec_logit_processor_unsupported"), "{err}");
    }

    fn one_hot_argmax(vocab: usize, idx: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; vocab];
        v[idx] = 10.0;
        v
    }

    #[test]
    fn test_greedy_verify_forced_hit_miss_and_partial() {
        // All accepted + bonus.
        let base = one_hot_argmax(16, 5);
        let after = vec![one_hot_argmax(16, 7), one_hot_argmax(16, 11)];
        let r = verify_greedy_drafts(&base, &[5, 7], &after);
        assert!(r.fully_accepted);
        assert_eq!(r.accepted_drafts, 2);
        assert_eq!(r.rejected_drafts, 0);
        assert_eq!(r.tokens, vec![5, 7, 11]);

        // Two tokens accepted, third rejected.
        let after = vec![one_hot_argmax(16, 7), one_hot_argmax(16, 9)];
        let r = verify_greedy_drafts(&base, &[5, 7, 8], &after);
        assert!(!r.fully_accepted);
        assert_eq!(r.accepted_drafts, 2);
        assert_eq!(r.rejected_drafts, 1);
        assert_eq!(r.tokens, vec![5, 7, 9]);

        // First token accepted, second rejected.
        let after = vec![one_hot_argmax(16, 9)];
        let r = verify_greedy_drafts(&base, &[5, 8, 9], &after);
        assert!(!r.fully_accepted);
        assert_eq!(r.accepted_drafts, 1);
        assert_eq!(r.rejected_drafts, 2);
        assert_eq!(r.tokens, vec![5, 9]);

        // First token rejected: target correction only.
        let r = verify_greedy_drafts(&base, &[4, 5], &[one_hot_argmax(16, 4)]);
        assert_eq!(r.accepted_drafts, 0);
        assert_eq!(r.rejected_drafts, 2);
        assert_eq!(r.tokens, vec![5]);
    }

    #[test]
    fn test_speculative_decoder_stats_and_sink() {
        let sink = Arc::new(Mutex::new(SpeculativeStats::default()));
        let cfg = SpeculativeConfig {
            ngram_mod: mod_cfg(8, 2, 1, 3),
            stats: Some(Arc::clone(&sink)),
            ..Default::default()
        };
        let mut decoder = SpeculativeDecoder::new(cfg).unwrap();
        decoder.reset_for_prompt(&[1, 2, 3, 3, 3]);
        let draft = decoder.propose_draft();
        assert_eq!(draft.len(), 3);
        let base = one_hot_argmax(16, draft[0] as usize);
        let after: Vec<Vec<f32>> = draft
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                if i + 1 < draft.len() {
                    one_hot_argmax(16, draft[i + 1] as usize)
                } else {
                    let _ = t;
                    one_hot_argmax(16, 9)
                }
            })
            .collect();
        let r = verify_greedy_drafts(&base, &draft, &after);
        assert!(r.fully_accepted);
        decoder.record_verify(&r);
        decoder.publish_stats();
        let stats = decoder.stats();
        assert_eq!(stats.calls, 1);
        assert_eq!(stats.drafts_generated, 1);
        assert_eq!(stats.drafts_accepted, 1);
        assert_eq!(stats.draft_tokens_proposed, 3);
        assert_eq!(stats.draft_tokens_accepted, 3);
        assert_eq!(stats.bonus_tokens, 1);
        assert!((stats.acceptance_rate() - 1.0).abs() < 1e-6);
        assert_eq!(*sink.lock().unwrap(), stats);
    }
}
