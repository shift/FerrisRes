//! Co-LMLM: continuous-query retrieval interleaved with next-token prediction.
//!
//! Implements the mechanism of *Co-LMLM: Continuous-Query Limited Memory
//! Language Models* (Feldman et al., arXiv 2607.07707) at toy scale. The
//! paper interleaves continuous vector retrieval queries with next-token
//! prediction and pre-trains the model to *copy* knowledge returned from a
//! knowledge base instead of memorising it in its weights; the language
//! model, the knowledge base and the retrieval mechanism are trained
//! jointly.
//!
//! This module is a CPU-only, single-file demonstration of that loop:
//!
//! * [`KnowledgeBase`] stores `(key, tokens)` entries and answers a
//!   continuous query with the `top_k` nearest keys (cosine similarity,
//!   deterministic tie-breaking by insertion index).
//! * [`ContinuousQueryHead`] projects a hidden state into query space and
//!   back-propagates a query gradient into its `[query_dim × hidden_dim]`
//!   weight matrix.
//! * The retrieved token sequences are embedded with a small learnable
//!   embedding table, mixed into a copy state and decoded by [`CopyHead`]
//!   into next-token logits over the vocabulary.
//! * [`copy_loss`] is a numerically stable softmax cross-entropy with its
//!   gradient.
//! * [`CoLmlmModel`] ties these together: [`CoLmlmModel::forward`] runs
//!   query → retrieval → copy, and [`CoLmlmModel::train_step`] performs one
//!   SGD update of the query head, the embeddings and the copy head.
//!
//! Everything is plain `f32` loops with a deterministic xorshift RNG
//! ([`XorShift64`]); there is no GPU path and no dependency on the rest of the
//! training stack.
//!
//! ## What this approximates
//!
//! The paper trains retrieval jointly with the language-modelling objective
//! over a large corpus and induces the knowledge base from data. Here the
//! knowledge base is supplied by the caller, and because `top_k` selection is
//! non-differentiable the query head receives gradient from two sources: a
//! softmax relaxation of the retrieval weights (so the copy loss reaches the
//! query) and a cosine-alignment surrogate towards the key of the entry that
//! starts with the target and contains the context tokens. Joint KB induction
//! and full-scale pre-training are out of scope.

use crate::error::{FerrisResError, Result};

/// Deterministic xorshift64 RNG.
///
/// Used for weight initialisation so every run of the toy experiment is
/// bit-reproducible. A zero seed is remapped to a fixed non-zero constant,
/// since xorshift cannot leave the all-zero state.
#[derive(Debug, Clone)]
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    /// Create an RNG from a seed. `0` is remapped to a fixed constant.
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    /// Next raw 64-bit value (xorshift64).
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Next value uniform in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        // 24 random bits is exactly the mantissa width of f32.
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Next value uniform in `[lo, hi)`.
    pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

/// Configuration for the toy Co-LMLM model.
#[derive(Debug, Clone, PartialEq)]
pub struct CoLmlmConfig {
    /// Width of the hidden state that the query head projects from.
    pub hidden_dim: usize,
    /// Width of a continuous query (must match the knowledge-base key width).
    pub query_dim: usize,
    /// Vocabulary size for context, knowledge-base and target tokens.
    pub vocab_size: usize,
    /// Number of knowledge-base entries retrieved per query.
    pub top_k: usize,
    /// Weight of the copy cross-entropy in the total loss; the remaining
    /// `1 - copy_weight` weights the query-alignment surrogate.
    pub copy_weight: f32,
    /// Temperature of the softmax over retrieval similarities.
    pub retrieval_temperature: f32,
    /// SGD learning rate.
    pub learning_rate: f32,
}

impl Default for CoLmlmConfig {
    fn default() -> Self {
        Self {
            hidden_dim: 16,
            query_dim: 8,
            vocab_size: 32,
            top_k: 2,
            copy_weight: 0.5,
            retrieval_temperature: 0.1,
            learning_rate: 0.05,
        }
    }
}

impl CoLmlmConfig {
    /// Check that dimensions, weights and the learning rate are usable.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_dim == 0 || self.query_dim == 0 || self.vocab_size == 0 {
            return Err(FerrisResError::Shape(
                "co_lmlm: hidden_dim, query_dim and vocab_size must be non-zero".into(),
            ));
        }
        if !self.retrieval_temperature.is_finite() || self.retrieval_temperature <= 0.0 {
            return Err(FerrisResError::Shape(
                "co_lmlm: retrieval_temperature must be finite and > 0".into(),
            ));
        }
        if !self.copy_weight.is_finite() || !(0.0..=1.0).contains(&self.copy_weight) {
            return Err(FerrisResError::Shape(
                "co_lmlm: copy_weight must be finite and in [0, 1]".into(),
            ));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(FerrisResError::Shape(
                "co_lmlm: learning_rate must be finite and > 0".into(),
            ));
        }
        Ok(())
    }
}

/// One knowledge-base entry: a continuous key and the token sequence it
/// returns.
#[derive(Debug, Clone, PartialEq)]
pub struct KbEntry {
    pub key: Vec<f32>,
    pub tokens: Vec<u32>,
}

/// A knowledge-base hit, ranked by cosine similarity.
#[derive(Debug, Clone, PartialEq)]
pub struct RetrievedEntry {
    /// Insertion index of the entry in the knowledge base.
    pub index: usize,
    /// Cosine similarity between the query and the entry key.
    pub similarity: f32,
    /// The retrieved token sequence.
    pub tokens: Vec<u32>,
}

/// Associative memory addressed by continuous queries.
///
/// Entries are `(key, tokens)` pairs; [`KnowledgeBase::search`] returns the
/// `top_k` entries whose keys have the largest cosine similarity to the
/// query. Ties are broken by insertion index (lowest first), so results are
/// fully deterministic.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KnowledgeBase {
    entries: Vec<KbEntry>,
}

impl KnowledgeBase {
    /// An empty knowledge base.
    pub fn new() -> Self {
        Self::default()
    }

    /// Store a key and the token sequence it returns.
    ///
    /// Keys must be non-empty, finite and share one dimension across the
    /// whole knowledge base; token sequences must be non-empty.
    pub fn insert(&mut self, key: Vec<f32>, tokens: Vec<u32>) -> Result<()> {
        if key.is_empty() {
            return Err(FerrisResError::Shape(
                "co_lmlm: knowledge-base key must be non-empty".into(),
            ));
        }
        if tokens.is_empty() {
            return Err(FerrisResError::Shape(
                "co_lmlm: knowledge-base token sequence must be non-empty".into(),
            ));
        }
        if !key.iter().all(|v| v.is_finite()) {
            return Err(FerrisResError::Shape(
                "co_lmlm: knowledge-base key contains a non-finite value".into(),
            ));
        }
        if let Some(first) = self.entries.first() {
            if first.key.len() != key.len() {
                return Err(FerrisResError::Shape(format!(
                    "co_lmlm: knowledge-base key dim mismatch: expected {}, got {}",
                    first.key.len(),
                    key.len()
                )));
            }
        }
        self.entries.push(KbEntry { key, tokens });
        Ok(())
    }

    /// Number of stored entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the knowledge base is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// All stored entries, in insertion order.
    pub fn entries(&self) -> &[KbEntry] {
        &self.entries
    }

    /// Retrieve the `top_k` entries nearest to `query` by cosine similarity.
    ///
    /// Entries whose key dimension differs from the query are skipped.
    /// Ties on similarity are ordered by insertion index.
    pub fn search(&self, query: &[f32], top_k: usize) -> Vec<RetrievedEntry> {
        let mut scored: Vec<RetrievedEntry> = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(index, entry)| {
                let similarity = cosine_similarity(query, &entry.key)?;
                Some(RetrievedEntry {
                    index,
                    similarity,
                    tokens: entry.tokens.clone(),
                })
            })
            .collect();
        scored.sort_by(|a, b| {
            b.similarity
                .total_cmp(&a.similarity)
                .then_with(|| a.index.cmp(&b.index))
        });
        scored.truncate(top_k);
        scored
    }
}

/// Cosine similarity between two vectors.
///
/// Returns `None` when the lengths differ. Zero-length or zero-norm vectors
/// yield `0.0`.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.len() != b.len() {
        return None;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom > 0.0 {
        Some((dot / denom).clamp(-1.0, 1.0))
    } else {
        Some(0.0)
    }
}

fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Projection from hidden space to continuous query space, with its
/// accumulated weight gradient.
#[derive(Debug, Clone)]
pub struct ContinuousQueryHead {
    hidden_dim: usize,
    query_dim: usize,
    /// Row-major `[query_dim × hidden_dim]`.
    weight: Vec<f32>,
    grad: Vec<f32>,
}

impl ContinuousQueryHead {
    /// Create a head with weights drawn from the deterministic default seed.
    pub fn new(hidden_dim: usize, query_dim: usize) -> Self {
        Self::with_rng(hidden_dim, query_dim, &mut XorShift64::new(0xC01A_1B00))
    }

    fn with_rng(hidden_dim: usize, query_dim: usize, rng: &mut XorShift64) -> Self {
        let scale = 1.0 / (hidden_dim.max(1) as f32).sqrt();
        let weight = (0..query_dim * hidden_dim)
            .map(|_| rng.uniform(-scale, scale))
            .collect();
        Self {
            hidden_dim,
            query_dim,
            weight,
            grad: vec![0.0; query_dim * hidden_dim],
        }
    }

    /// Hidden-state width this head projects from.
    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    /// Query width this head projects to.
    pub fn query_dim(&self) -> usize {
        self.query_dim
    }

    /// Current `[query_dim × hidden_dim]` weights (row-major).
    pub fn weight(&self) -> &[f32] {
        &self.weight
    }

    /// Accumulated weight gradient (row-major), before the next SGD step.
    pub fn grad(&self) -> &[f32] {
        &self.grad
    }

    /// Project a hidden state into query space: `q = W · h`.
    ///
    /// Entries of `hidden` beyond `hidden_dim` are ignored; missing entries
    /// are treated as zero.
    pub fn project(&self, hidden: &[f32]) -> Vec<f32> {
        let n = hidden.len().min(self.hidden_dim);
        let mut out = vec![0.0f32; self.query_dim];
        for (q, slot) in out.iter_mut().enumerate() {
            let row = &self.weight[q * self.hidden_dim..(q + 1) * self.hidden_dim];
            *slot = row[..n].iter().zip(&hidden[..n]).map(|(w, h)| w * h).sum();
        }
        out
    }

    /// Back-propagate a query gradient: accumulate `d_query · hiddenᵀ` into
    /// the weight gradient and return `Wᵀ · d_query` (the hidden gradient).
    pub fn backward(&mut self, hidden: &[f32], d_query: &[f32]) -> Vec<f32> {
        let n = hidden.len().min(self.hidden_dim);
        let mut d_hidden = vec![0.0f32; self.hidden_dim];
        for q in 0..self.query_dim.min(d_query.len()) {
            let g = d_query[q];
            if g == 0.0 {
                continue;
            }
            let row = q * self.hidden_dim;
            for j in 0..n {
                self.grad[row + j] += g * hidden[j];
                d_hidden[j] += g * self.weight[row + j];
            }
        }
        d_hidden
    }

    /// Clear the accumulated gradient.
    pub fn zero_grad(&mut self) {
        self.grad.iter_mut().for_each(|g| *g = 0.0);
    }

    /// Apply one SGD step and clear the gradient.
    pub fn sgd_step(&mut self, learning_rate: f32) {
        for (w, g) in self.weight.iter_mut().zip(&self.grad) {
            *w -= learning_rate * g;
        }
        self.zero_grad();
    }
}

/// Linear next-token decoder over the vocabulary, with its accumulated
/// gradients.
#[derive(Debug, Clone)]
pub struct CopyHead {
    vocab_size: usize,
    hidden_dim: usize,
    /// Row-major `[vocab × hidden]`.
    weight: Vec<f32>,
    bias: Vec<f32>,
    grad_weight: Vec<f32>,
    grad_bias: Vec<f32>,
}

impl CopyHead {
    /// Create a head with weights drawn from the deterministic default seed.
    pub fn new(vocab_size: usize, hidden_dim: usize) -> Self {
        Self::with_rng(vocab_size, hidden_dim, &mut XorShift64::new(0xC0DE_1234))
    }

    fn with_rng(vocab_size: usize, hidden_dim: usize, rng: &mut XorShift64) -> Self {
        let scale = 1.0 / (hidden_dim.max(1) as f32).sqrt();
        Self {
            vocab_size,
            hidden_dim,
            weight: (0..vocab_size * hidden_dim)
                .map(|_| rng.uniform(-scale, scale))
                .collect(),
            bias: vec![0.0; vocab_size],
            grad_weight: vec![0.0; vocab_size * hidden_dim],
            grad_bias: vec![0.0; vocab_size],
        }
    }

    /// Number of output logits.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Produce next-token logits from a copy state: `logits = W · s + b`.
    pub fn forward(&self, state: &[f32]) -> Vec<f32> {
        let n = state.len().min(self.hidden_dim);
        let mut logits = self.bias.clone();
        for (v, logit) in logits.iter_mut().enumerate() {
            let row = &self.weight[v * self.hidden_dim..(v + 1) * self.hidden_dim];
            *logit += row[..n]
                .iter()
                .zip(&state[..n])
                .map(|(w, s)| w * s)
                .sum::<f32>();
        }
        logits
    }

    /// Back-propagate a logit gradient: accumulate `d_logits · sᵀ` and
    /// `d_logits` into the parameter gradients and return `Wᵀ · d_logits`.
    pub fn backward(&mut self, state: &[f32], d_logits: &[f32]) -> Vec<f32> {
        let n = state.len().min(self.hidden_dim);
        let mut d_state = vec![0.0f32; self.hidden_dim];
        for v in 0..self.vocab_size.min(d_logits.len()) {
            let g = d_logits[v];
            if g == 0.0 {
                continue;
            }
            self.grad_bias[v] += g;
            let row = v * self.hidden_dim;
            for j in 0..n {
                self.grad_weight[row + j] += g * state[j];
                d_state[j] += g * self.weight[row + j];
            }
        }
        d_state
    }

    /// Clear the accumulated gradients.
    pub fn zero_grad(&mut self) {
        self.grad_weight.iter_mut().for_each(|g| *g = 0.0);
        self.grad_bias.iter_mut().for_each(|g| *g = 0.0);
    }

    /// Apply one SGD step and clear the gradients.
    pub fn sgd_step(&mut self, learning_rate: f32) {
        for (w, g) in self.weight.iter_mut().zip(&self.grad_weight) {
            *w -= learning_rate * g;
        }
        for (b, g) in self.bias.iter_mut().zip(&self.grad_bias) {
            *b -= learning_rate * g;
        }
        self.zero_grad();
    }
}

/// Softmax cross-entropy over next-token logits.
///
/// Returns `(loss, d_loss/d_logits)`. The softmax is computed after
/// subtracting the maximum logit, so large logits do not overflow. If
/// `logits` is empty or `target` is out of range the loss is `+∞` and the
/// gradient is zero.
pub fn copy_loss(logits: &[f32], target: usize) -> (f32, Vec<f32>) {
    if logits.is_empty() || target >= logits.len() {
        return (f32::INFINITY, vec![0.0; logits.len()]);
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs = vec![0.0f32; logits.len()];
    let mut sum = 0.0f32;
    for (p, &l) in probs.iter_mut().zip(logits) {
        *p = (l - max).exp();
        sum += *p;
    }
    let log_sum_exp = max + sum.ln();
    let loss = log_sum_exp - logits[target];
    for p in &mut probs {
        *p /= sum;
    }
    probs[target] -= 1.0;
    (loss, probs)
}

/// Small learnable token embedding table used by the copy mechanism.
#[derive(Debug, Clone)]
struct TokenEmbedding {
    dim: usize,
    table: Vec<f32>,
    grad: Vec<f32>,
}

impl TokenEmbedding {
    fn with_rng(vocab_size: usize, dim: usize, rng: &mut XorShift64) -> Self {
        Self {
            dim,
            table: (0..vocab_size * dim)
                .map(|_| rng.uniform(-0.5, 0.5))
                .collect(),
            grad: vec![0.0; vocab_size * dim],
        }
    }

    fn embed(&self, token: u32) -> &[f32] {
        let t = token as usize;
        &self.table[t * self.dim..(t + 1) * self.dim]
    }

    fn sequence_mean(&self, tokens: &[u32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.dim];
        if tokens.is_empty() {
            return out;
        }
        for &token in tokens {
            for (o, e) in out.iter_mut().zip(self.embed(token)) {
                *o += e;
            }
        }
        let inv = 1.0 / tokens.len() as f32;
        out.iter_mut().for_each(|o| *o *= inv);
        out
    }

    fn accumulate_scaled(&mut self, token: u32, d: &[f32], scale: f32) {
        let t = token as usize;
        for (g, &x) in self.grad[t * self.dim..(t + 1) * self.dim]
            .iter_mut()
            .zip(d)
        {
            *g += scale * x;
        }
    }

    fn sgd_step(&mut self, learning_rate: f32) {
        for (w, g) in self.table.iter_mut().zip(&self.grad) {
            *w -= learning_rate * g;
        }
        self.grad.iter_mut().for_each(|g| *g = 0.0);
    }
}

/// Result of [`CoLmlmModel::forward`].
#[derive(Debug, Clone, PartialEq)]
pub struct CoLmlmOutput {
    /// The continuous query produced from the context.
    pub query: Vec<f32>,
    /// Knowledge-base entries retrieved for the query, best first.
    pub retrieved: Vec<RetrievedEntry>,
    /// Next-token logits produced by the copy head.
    pub logits: Vec<f32>,
}

const DEFAULT_SEED: u64 = 0x00C0_1A1B_5EED_1234;

/// Toy Co-LMLM model: continuous-query head + learned token embeddings +
/// copy head.
#[derive(Debug, Clone)]
pub struct CoLmlmModel {
    config: CoLmlmConfig,
    query_head: ContinuousQueryHead,
    embedding: TokenEmbedding,
    copy_head: CopyHead,
}

impl CoLmlmModel {
    /// Build a model with the default deterministic seed.
    pub fn new(config: CoLmlmConfig) -> Result<Self> {
        Self::with_seed(config, DEFAULT_SEED)
    }

    /// Build a model whose weights are initialised from `seed`.
    pub fn with_seed(config: CoLmlmConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let mut rng = XorShift64::new(seed);
        Ok(Self {
            query_head: ContinuousQueryHead::with_rng(
                config.hidden_dim,
                config.query_dim,
                &mut rng,
            ),
            embedding: TokenEmbedding::with_rng(config.vocab_size, config.hidden_dim, &mut rng),
            copy_head: CopyHead::with_rng(config.vocab_size, config.hidden_dim, &mut rng),
            config,
        })
    }

    /// The configuration this model was built with.
    pub fn config(&self) -> &CoLmlmConfig {
        &self.config
    }

    /// The continuous-query head.
    pub fn query_head(&self) -> &ContinuousQueryHead {
        &self.query_head
    }

    /// The copy head.
    pub fn copy_head(&self) -> &CopyHead {
        &self.copy_head
    }

    fn check_tokens(&self, tokens: &[u32]) -> Result<()> {
        for &t in tokens {
            if t as usize >= self.config.vocab_size {
                return Err(FerrisResError::Shape(format!(
                    "co_lmlm: token {} outside vocabulary of {}",
                    t, self.config.vocab_size
                )));
            }
        }
        Ok(())
    }

    fn retrieval_weights(&self, retrieved: &[RetrievedEntry]) -> Vec<f32> {
        retrieval_weights(retrieved, self.config.retrieval_temperature)
    }

    fn copy_state(&self, retrieved: &[RetrievedEntry], weights: &[f32]) -> Vec<f32> {
        let mut state = vec![0.0f32; self.config.hidden_dim];
        for (entry, &w) in retrieved.iter().zip(weights) {
            let e = self.embedding.sequence_mean(&entry.tokens);
            for (s, x) in state.iter_mut().zip(&e) {
                *s += w * x;
            }
        }
        state
    }

    /// Query → retrieval → copy. Does not modify the model.
    ///
    /// Fails if a context or retrieved token is outside the vocabulary.
    pub fn forward(&self, context_tokens: &[u32], kb: &KnowledgeBase) -> Result<CoLmlmOutput> {
        self.check_tokens(context_tokens)?;
        let hidden = self.embedding.sequence_mean(context_tokens);
        let query = self.query_head.project(&hidden);
        let retrieved = kb.search(&query, self.config.top_k);
        for entry in &retrieved {
            self.check_tokens(&entry.tokens)?;
        }
        let weights = self.retrieval_weights(&retrieved);
        let state = self.copy_state(&retrieved, &weights);
        let logits = self.copy_head.forward(&state);
        Ok(CoLmlmOutput {
            query,
            retrieved,
            logits,
        })
    }

    /// Total loss for one query without touching the weights.
    ///
    /// This is the same objective [`Self::train_step`] optimises:
    /// `copy_weight · CE + (1 - copy_weight) · alignment` when a target
    /// entry exists in the knowledge base, and plain CE otherwise.
    pub fn loss(&self, context: &[u32], target: u32, kb: &KnowledgeBase) -> Result<f32> {
        self.check_tokens(context)?;
        if target as usize >= self.config.vocab_size {
            return Err(FerrisResError::Shape(format!(
                "co_lmlm: target {} outside vocabulary of {}",
                target, self.config.vocab_size
            )));
        }
        let out = self.forward(context, kb)?;
        let (ce, _) = copy_loss(&out.logits, target as usize);
        let copy_weight = self.config.copy_weight;
        Ok(match self.alignment(&out.query, context, target, kb) {
            Some((align, _)) => copy_weight * ce + (1.0 - copy_weight) * align,
            None => ce,
        })
    }

    /// Nearest key among the knowledge-base entries that start with
    /// `target` and contain every context token, with its cosine similarity
    /// to `query`.
    ///
    /// In this toy the context tokens are the entities of the fact, so the
    /// containment rule identifies the intended entry uniquely. If no entry
    /// contains the whole context, any entry starting with `target` is a
    /// candidate; the nearest one wins.
    fn reference_key<'a>(
        &self,
        query: &[f32],
        context: &[u32],
        target: u32,
        kb: &'a KnowledgeBase,
    ) -> Option<(&'a [f32], f32)> {
        let mut best: Option<(&[f32], f32)> = None;
        let mut best_full = false;
        for entry in kb.entries() {
            if entry.tokens.first() != Some(&target) {
                continue;
            }
            let contains_context = context.iter().all(|t| entry.tokens.contains(t));
            let Some(sim) = cosine_similarity(query, &entry.key) else {
                continue;
            };
            let better = match best {
                None => true,
                Some((_, s)) => {
                    (contains_context && !best_full) || (contains_context == best_full && sim > s)
                }
            };
            if better {
                best = Some((&entry.key, sim));
                best_full = contains_context;
            }
        }
        best
    }

    /// Cosine-alignment surrogate and its query gradient.
    ///
    /// `top_k` selection is non-differentiable, so the toy trains the query
    /// head to point at the key of the reference entry directly:
    /// `align = 1 - cos(q, k)`.
    fn alignment(
        &self,
        query: &[f32],
        context: &[u32],
        target: u32,
        kb: &KnowledgeBase,
    ) -> Option<(f32, Vec<f32>)> {
        let (key, cos) = self.reference_key(query, context, target, kb)?;
        let qn = l2_norm(query);
        let kn = l2_norm(key);
        let mut d_query = vec![0.0f32; query.len()];
        if qn > 1e-6 && kn > 1e-6 {
            for (j, d) in d_query.iter_mut().enumerate().take(key.len()) {
                *d = -(key[j] / (qn * kn) - cos * query[j] / (qn * qn));
            }
        }
        Some((1.0 - cos, d_query))
    }

    /// One SGD step on `(context, target)` against `kb`.
    ///
    /// Runs the forward pass, the copy loss, the soft retrieval-weight
    /// backward and the alignment surrogate, then updates the query head,
    /// the embedding table and the copy head. Returns the total loss that was
    /// optimised.
    pub fn train_step(&mut self, context: &[u32], target: u32, kb: &KnowledgeBase) -> Result<f32> {
        self.check_tokens(context)?;
        if target as usize >= self.config.vocab_size {
            return Err(FerrisResError::Shape(format!(
                "co_lmlm: target {} outside vocabulary of {}",
                target, self.config.vocab_size
            )));
        }

        let out = self.forward(context, kb)?;
        let hidden = self.embedding.sequence_mean(context);
        let weights = self.retrieval_weights(&out.retrieved);
        let entry_states: Vec<Vec<f32>> = out
            .retrieved
            .iter()
            .map(|entry| self.embedding.sequence_mean(&entry.tokens))
            .collect();
        let state = self.copy_state(&out.retrieved, &weights);

        // Copy loss and copy-head gradients.
        let (ce, d_logits) = copy_loss(&out.logits, target as usize);
        let d_state = self.copy_head.backward(&state, &d_logits);

        // Gradients w.r.t. the mixture weights and the retrieved embeddings.
        let mut d_weights = vec![0.0f32; weights.len()];
        for (i, (entry, entry_state)) in out.retrieved.iter().zip(&entry_states).enumerate() {
            d_weights[i] = dot(&d_state, entry_state);
            let scale = weights[i] / entry.tokens.len() as f32;
            for &token in &entry.tokens {
                self.embedding.accumulate_scaled(token, &d_state, scale);
            }
        }

        // Back through the softmax over similarities into the query.
        let mut d_query = vec![0.0f32; self.config.query_dim];
        if weights.len() > 1 {
            let mean_dw: f32 = weights.iter().zip(&d_weights).map(|(w, d)| w * d).sum();
            let temperature = self.config.retrieval_temperature.max(1e-6);
            let qn = l2_norm(&out.query);
            if qn > 1e-6 {
                for (i, entry) in out.retrieved.iter().enumerate() {
                    let d_sim = weights[i] * (d_weights[i] - mean_dw) / temperature;
                    if d_sim == 0.0 {
                        continue;
                    }
                    let key = &kb.entries()[entry.index].key;
                    let kn = l2_norm(key);
                    if kn <= 1e-6 {
                        continue;
                    }
                    for (j, d) in d_query
                        .iter_mut()
                        .enumerate()
                        .take(self.config.query_dim.min(key.len()))
                    {
                        *d += d_sim
                            * (key[j] / (qn * kn) - entry.similarity * out.query[j] / (qn * qn));
                    }
                }
            }
        }

        // Alignment surrogate.
        let alignment = self.alignment(&out.query, context, target, kb);
        let copy_weight = self.config.copy_weight;
        let (copy_scale, align_scale) = if alignment.is_some() {
            (copy_weight, 1.0 - copy_weight)
        } else {
            (1.0, 0.0)
        };
        let mut total = copy_scale * ce;
        if let Some((align_loss, d_align)) = alignment {
            total += align_scale * align_loss;
            for (d, a) in d_query.iter_mut().zip(&d_align) {
                *d = copy_scale * *d + align_scale * a;
            }
        } else {
            d_query.iter_mut().for_each(|d| *d *= copy_scale);
        }

        // Query head and context embeddings.
        let d_hidden = self.query_head.backward(&hidden, &d_query);
        let inv = 1.0 / context.len().max(1) as f32;
        for &token in context {
            self.embedding.accumulate_scaled(token, &d_hidden, inv);
        }

        let lr = self.config.learning_rate;
        self.query_head.sgd_step(lr);
        self.copy_head.sgd_step(lr);
        self.embedding.sgd_step(lr);
        Ok(total)
    }
}

/// Softmax of retrieval similarities at `temperature`.
fn retrieval_weights(retrieved: &[RetrievedEntry], temperature: f32) -> Vec<f32> {
    if retrieved.is_empty() {
        return Vec::new();
    }
    let max = retrieved
        .iter()
        .map(|r| r.similarity)
        .fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        let uniform = 1.0 / retrieved.len() as f32;
        return vec![uniform; retrieved.len()];
    }
    let temperature = temperature.max(1e-6);
    let mut weights: Vec<f32> = retrieved
        .iter()
        .map(|r| ((r.similarity - max) / temperature).exp())
        .collect();
    let sum: f32 = weights.iter().sum();
    if sum > 0.0 {
        weights.iter_mut().for_each(|w| *w /= sum);
    } else {
        let uniform = 1.0 / weights.len() as f32;
        weights.iter_mut().for_each(|w| *w = uniform);
    }
    weights
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_kb() -> KnowledgeBase {
        let mut kb = KnowledgeBase::new();
        kb.insert(vec![1.0, 0.0], vec![10]).expect("insert");
        kb.insert(vec![0.0, 1.0], vec![11]).expect("insert");
        kb.insert(vec![1.0, 1.0], vec![12]).expect("insert");
        kb
    }

    #[test]
    fn kb_search_ranks_nearest_first_and_honours_top_k() {
        let kb = sample_kb();
        assert_eq!(kb.len(), 3);

        let hits = kb.search(&[1.0, 0.1], 2);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].tokens, vec![10]);
        assert!(hits[0].similarity >= hits[1].similarity);

        let all = kb.search(&[1.0, 0.1], 10);
        assert_eq!(all.len(), 3);
        assert_eq!(
            all.iter().map(|h| h.tokens[0]).collect::<Vec<_>>(),
            vec![10, 12, 11]
        );

        assert!(kb.search(&[1.0, 0.1], 0).is_empty());
    }

    #[test]
    fn kb_search_breaks_ties_deterministically() {
        let mut kb = KnowledgeBase::new();
        kb.insert(vec![1.0, 0.0], vec![7]).expect("insert");
        kb.insert(vec![1.0, 0.0], vec![8]).expect("insert");
        kb.insert(vec![1.0, 0.0], vec![9]).expect("insert");

        let first = kb.search(&[1.0, 0.0], 2);
        assert_eq!(
            first.iter().map(|h| h.index).collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert_eq!(first[0].tokens, vec![7]);
        // Repeated calls return exactly the same answer.
        assert_eq!(first, kb.search(&[1.0, 0.0], 2));
    }

    #[test]
    fn kb_insert_rejects_bad_keys() {
        let mut kb = KnowledgeBase::new();
        assert!(kb.insert(vec![], vec![1]).is_err());
        assert!(kb.insert(vec![1.0], vec![]).is_err());
        assert!(kb.insert(vec![f32::NAN], vec![1]).is_err());
        kb.insert(vec![1.0, 0.0], vec![1]).expect("insert");
        assert!(kb.insert(vec![1.0], vec![2]).is_err());
    }

    #[test]
    fn copy_loss_matches_hand_computed_softmax_ce() {
        let logits = [1.0f32, 2.0, 3.0];
        let target = 2usize;
        let (loss, grad) = copy_loss(&logits, target);

        let exps: Vec<f32> = logits.iter().map(|l| (l - 3.0).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let expected_loss = -(exps[target] / sum).ln();
        assert!(
            (loss - expected_loss).abs() < 1e-5,
            "loss {loss} vs {expected_loss}"
        );

        for (i, g) in grad.iter().enumerate() {
            let p = exps[i] / sum;
            let expected = p - if i == target { 1.0 } else { 0.0 };
            assert!((g - expected).abs() < 1e-5, "grad[{i}] = {g} vs {expected}");
        }
        let grad_sum: f32 = grad.iter().sum();
        assert!(grad_sum.abs() < 1e-6, "gradient sums to {grad_sum}");

        // Stable for logits that would overflow a naive exp.
        let (big_loss, big_grad) = copy_loss(&[1000.0, 1001.0, 1002.0], 2);
        assert!(big_loss.is_finite());
        assert!(big_grad.iter().all(|g| g.is_finite()));

        // Out-of-range targets have no gradient.
        let (inf, zeros) = copy_loss(&logits, 7);
        assert!(inf.is_infinite());
        assert!(zeros.iter().all(|&z| z == 0.0));
    }

    #[test]
    fn toy_training_loop_reduces_loss_over_50_steps() {
        let config = CoLmlmConfig {
            hidden_dim: 8,
            query_dim: 4,
            vocab_size: 8,
            top_k: 2,
            copy_weight: 0.5,
            retrieval_temperature: 0.1,
            learning_rate: 0.05,
        };
        let mut model = CoLmlmModel::with_seed(config, 7).expect("model");
        let mut kb = KnowledgeBase::new();
        kb.insert(vec![1.0, 0.0, 0.0, 0.0], vec![1, 3])
            .expect("insert");
        kb.insert(vec![0.0, 1.0, 0.0, 0.0], vec![2, 3])
            .expect("insert");
        let queries = [(vec![1u32], 1u32), (vec![2u32], 2u32)];

        let avg = |model: &CoLmlmModel| -> f32 {
            queries
                .iter()
                .map(|(ctx, t)| model.loss(ctx, *t, &kb).expect("loss"))
                .sum::<f32>()
                / queries.len() as f32
        };

        let before = avg(&model);
        for _ in 0..50 {
            for (ctx, target) in &queries {
                model.train_step(ctx, *target, &kb).expect("train");
            }
        }
        let after = avg(&model);
        assert!(
            after < before,
            "loss did not decrease over 50 steps: {before} -> {after}"
        );
    }
}
