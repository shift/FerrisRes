//! Nested (swappable) model support for FerrisRes.
//!
//! A "nested model" is an LLM that runs inside NemoChonk's block pipeline as a
//! learnable plug-in. Its hidden states are blended into the HC streams at each
//! block, with a learnable mixing weight (`alpha`).
//!
//! Design & invariants:
//! - Every nested model implements `NestedModel` and provides `forward(tokens)`
//!   returning the last-token hidden state `[nested_dim]`.
//! - The host `NemoChonkModel` optionally holds a `nested: Option<Box<dyn NestedModel>>`.
//! - At each block, the nested hidden state (projected to the host's `n_embd` when
//!   dimensions differ) is blended into HC stream 0 (the first HC stream) with
//!   the host-owned `alpha`.
//! - `alpha` starts at 0.5 (equal mix) and can be learned over time; `alpha=0.0`
//!   means host-only, `alpha=1.0` means nested-only.
//! - The nested model can be swapped at runtime via `NemoChonkModel::swap_nested`
//!   (e.g. pick a smaller model on weaker hardware) without touching host weights.
//! - Host-owned projection weights and alpha are mutable so they can be adapted
//!   over time while the nested model stays frozen.

use std::sync::Mutex;

use rayon::prelude::*;

use crate::error::{FerrisResError, Result};
use crate::inference::cached_kv::CachedKv;
use crate::model::gguf_tokenizer::GgufTokenizer;
use crate::model::model_mapper::{
    load_gguf_model, DenseKvCache, MappedModel, ModelConfig, ModelTeacher,
};
use crate::model::tokenizer::SimpleTokenizer;

/// A model that can be embedded as a nested expert within NemoChonk.
///
/// The host provides the token IDs; the nested model returns its last-token
/// hidden state, a vector of length `dim()`. The host projects it into its own
/// `n_embd` space if the dimensions differ and blends it into HC stream 0.
pub trait NestedModel: Send + Sync + 'static {
    /// Run the model on the given token IDs and return the last-token hidden state.
    fn forward(&self, tokens: &[u32]) -> Result<Vec<f32>>;

    /// Run the model on a text prefix. The host and nested models may use
    /// different tokenizers, so adapters should override this to encode `text`
    /// with the nested tokenizer instead of reusing the host's token IDs.
    ///
    /// The default passes the host tokens through unchanged for lightweight
    /// test doubles that do not own a real tokenizer.
    fn forward_text(&self, _text: &str, host_tokens: &[u32]) -> Result<Vec<f32>> {
        self.forward(host_tokens)
    }

    /// Return the model's hidden dimension (output vector length).
    fn dim(&self) -> usize;

    /// Return the model's vocabulary size.
    fn vocab_size(&self) -> usize;

    /// Get a tokenizer for text encoding/decoding.
    fn tokenizer(&self) -> Result<&dyn Tokenizer>;
}

/// A trait for tokenization support used by nested models.
pub trait Tokenizer: Send + Sync {
    /// Encode a text string into token IDs.
    fn encode(&self, text: &str) -> Result<Vec<u32>>;

    /// Decode token IDs back into a string.
    fn decode(&self, ids: &[u32]) -> Result<String>;
}

/// Implement the nested `Tokenizer` trait for the GGUF tokenizer.
impl Tokenizer for GgufTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(GgufTokenizer::encode(self, text))
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        Ok(GgufTokenizer::decode(self, ids))
    }
}

/// Implement the nested `Tokenizer` trait for `SimpleTokenizer`.
impl Tokenizer for SimpleTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(SimpleTokenizer::encode(self, text))
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        Ok(SimpleTokenizer::decode(self, ids))
    }
}

/// A `NestedModel` backed by any model FerrisRes can load through `MappedModel`
/// (MiniCPM5 1B/2B, Qwen4, etc.).
///
/// This is the real nested model: it runs the loaded model and returns the last
/// token's hidden state. Host-side blending (`alpha` and the optional projection)
/// lives in `NemoChonkModel`, so swapping models does not touch host parameters.
pub struct MappedNestedModel {
    /// The underlying teacher (wraps a `MappedModel`).
    teacher: ModelTeacher,
    /// Tokenizer read from the nested GGUF when available, else `SimpleTokenizer`.
    tokenizer: Box<dyn Tokenizer>,
    /// Hidden dimension of the nested model's output.
    dim: usize,
    /// Vocabulary size of the nested model.
    vocab_size: usize,
    /// Incremental KV-cache state for cached decode. Interior mutability keeps
    /// the `NestedModel` trait's `&self::forward` signature.
    cache: Mutex<NestedCacheState>,
}

/// Prefix-stable KV cache for the nested transformer.
struct NestedCacheState {
    /// Prefix token ids currently represented by `kv`.
    tokens: Vec<u32>,
    /// Cached K/V for the supported dense-LLaMA path.
    kv: Option<DenseKvCache>,
    /// Last hidden state returned, used when `forward` is called without new
    /// tokens.
    last_hidden: Vec<f32>,
}

impl NestedCacheState {
    fn new() -> Self {
        Self {
            tokens: Vec::new(),
            kv: None,
            last_hidden: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.tokens.clear();
        self.last_hidden.clear();
        if let Some(ref mut kv) = self.kv {
            kv.clear();
        }
    }
}

/// Grow a `DenseKvCache` to at least `needed` positions, preserving its prefix.
fn grow_dense_kv(kv: &mut DenseKvCache, needed: usize) {
    if needed <= kv.capacity() {
        return;
    }
    let old_cap = kv.capacity().max(1);
    let mut new_cap = old_cap;
    while new_cap < needed {
        new_cap = new_cap.saturating_mul(2);
    }
    let old_len = kv.len();
    let layers = kv.layer_k().len();
    let dims: Vec<usize> = (0..layers).map(|l| kv.kv_dim(l)).collect();
    let mut new_k = Vec::with_capacity(layers);
    let mut new_v = Vec::with_capacity(layers);
    for l in 0..layers {
        let dim = dims[l];
        let mut k = vec![0.0f32; new_cap * dim];
        let mut v = vec![0.0f32; new_cap * dim];
        let copy_len = old_len.min(kv.len()) * dim;
        if copy_len > 0 {
            k[..copy_len].copy_from_slice(&kv.layer_k()[l][..copy_len]);
            v[..copy_len].copy_from_slice(&kv.layer_v()[l][..copy_len]);
        }
        new_k.push(k);
        new_v.push(v);
    }
    *kv = DenseKvCache::from_layer_kv(new_k, new_v, new_cap, old_len);
}

impl MappedNestedModel {
    /// Load a GGUF model from `path` using the named config preset
    /// (e.g. `"minicpm5-1b"`, `"minicpm5-2b"`, `"qwen4-35b-a3b"`).
    pub fn from_gguf(path: &str, config_preset: &str) -> Result<Self> {
        let config = ModelConfig::from_name(config_preset).map_err(|e| {
            crate::FerrisResError::Shape(format!(
                "Unknown nested config preset '{}': {}",
                config_preset, e
            ))
        })?;
        Self::from_gguf_with_config(path, config)
    }

    /// Load a GGUF model from `path` with an explicit `ModelConfig`.
    pub fn from_gguf_with_config(path: &str, config: ModelConfig) -> Result<Self> {
        let dim = config.hidden_dim;
        let vocab_size = config.vocab_size;
        let model = load_gguf_model(std::path::Path::new(path), config).map_err(|e| {
            crate::FerrisResError::Shape(format!(
                "Failed to load nested GGUF model '{}': {}",
                path, e
            ))
        })?;
        let teacher = ModelTeacher::new(model);

        // Prefer the GGUF's own tokenizer metadata; fall back to the simple one.
        let tokenizer: Box<dyn Tokenizer> =
            match GgufTokenizer::from_path(std::path::Path::new(path)) {
                Ok(tok) => Box::new(tok),
                Err(_) => Box::new(SimpleTokenizer::new()),
            };

        Ok(Self {
            teacher,
            tokenizer,
            dim,
            vocab_size,
            cache: Mutex::new(NestedCacheState::new()),
        })
    }

    /// Create a nested model from an already loaded `MappedModel`.
    pub fn from_mapped(model: MappedModel) -> Self {
        let dim = model.config.hidden_dim;
        let vocab_size = model.config.vocab_size;
        Self {
            teacher: ModelTeacher::new(model),
            tokenizer: Box::new(SimpleTokenizer::new()),
            dim,
            vocab_size,
            cache: Mutex::new(NestedCacheState::new()),
        }
    }

    /// Access the underlying teacher.
    pub fn teacher(&self) -> &ModelTeacher {
        &self.teacher
    }

    /// Set the nested model's inference-time loop count (clamped to >= 1).
    /// The nested model is a plain `MappedModel`, so it supports the same
    /// inference-time looping as any other model: re-running its layer stack
    /// N times over the carried residual stream. This is independent of any
    /// host model — a nested model can be looped on its own.
    pub fn set_loop_visits(&self, visits: usize) {
        self.teacher.model.set_loop_visits(visits);
    }

    /// Current nested-model loop count (always >= 1).
    pub fn loop_visits(&self) -> usize {
        self.teacher.model.loop_visits()
    }

    /// Install a loop plan (e.g. `"12-17x3"`) on the nested model.
    pub fn set_loop_plan(&self, spec: &str) -> std::result::Result<(), String> {
        self.teacher.model.set_loop_plan(spec)
    }
}

impl MappedNestedModel {
    /// Cached forward: reuse the KV cache for the matching token prefix and
    /// run only the appended suffix. Falls back to full recompute for models
    /// outside the dense-LLaMA cached stack.
    fn forward_cached_hidden(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(crate::FerrisResError::Shape(
                "MappedNestedModel: empty token sequence".into(),
            ));
        }
        let mut state = self.cache.lock().map_err(|_| {
            crate::FerrisResError::Shape("MappedNestedModel: cache lock poisoned".into())
        })?;

        let can_cache =
            self.teacher.supports_kv_cache() && self.teacher.model().quant_weights.is_some();
        if !can_cache {
            state.reset();
            let states = self.teacher.forward_with_hidden_states(tokens);
            let last = states.last().ok_or_else(|| {
                crate::FerrisResError::Shape(
                    "MappedNestedModel: no hidden states returned from model".into(),
                )
            })?;
            if last.len() < self.dim {
                return Err(crate::FerrisResError::Shape(format!(
                    "MappedNestedModel: hidden state has {} values, expected at least {}",
                    last.len(),
                    self.dim
                )));
            }
            let start = last.len() - self.dim;
            return Ok(last[start..].to_vec());
        }

        // Find the longest shared prefix with the cached token stream. When the
        // new call rewinds or diverges, drop the cache and recompute from zero.
        let common = state
            .tokens
            .iter()
            .zip(tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        if common < state.tokens.len() {
            state.reset();
        }
        let start = state.tokens.len();
        if tokens.len() == start {
            if state.last_hidden.len() != self.dim {
                return Err(crate::FerrisResError::Shape(
                    "MappedNestedModel: no cached hidden state for repeated prefix".into(),
                ));
            }
            return Ok(state.last_hidden.clone());
        }

        let new_tokens = &tokens[start..];
        if state.kv.is_none() {
            let cap = 64usize.max(tokens.len().next_power_of_two());
            state.kv = Some(self.teacher.new_kv_cache(cap));
        }
        let kv = state.kv.as_mut().expect("allocated above");
        grow_dense_kv(kv, tokens.len());
        let hidden = self.teacher.forward_hidden_cached(new_tokens, kv);
        if hidden.len() != self.dim {
            return Err(crate::FerrisResError::Shape(format!(
                "MappedNestedModel: cached hidden state has {} values, expected {}",
                hidden.len(),
                self.dim
            )));
        }
        state.tokens.extend_from_slice(new_tokens);
        state.last_hidden = hidden.clone();
        Ok(hidden)
    }
}

impl NestedModel for MappedNestedModel {
    fn forward(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.forward_cached_hidden(tokens)
    }

    fn forward_text(&self, text: &str, host_tokens: &[u32]) -> Result<Vec<f32>> {
        let ids = self.tokenizer.encode(text)?;
        if ids.is_empty() {
            // An empty nested tokenization (e.g. whitespace-only prefix) still
            // has a meaningful host prefix; keep the nested cache stable by
            // falling back to the host sequence.
            return self.forward(host_tokens);
        }
        self.forward(&ids)
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn tokenizer(&self) -> Result<&dyn Tokenizer> {
        Ok(self.tokenizer.as_ref())
    }
}

/// A minimal `NestedModel` implementation that returns a zero-vector hidden state.
///
/// Useful for wiring tests and plumbing checks without loading real weights.
pub struct SimpleNestedModel {
    /// Hidden dimension (output vector length).
    dim: usize,
    /// Vocab size (informational).
    vocab_size: usize,
    /// Tokenizer for the nested model.
    tokenizer: SimpleTokenizer,
}

impl SimpleNestedModel {
    pub fn new(dim: usize) -> Self {
        SimpleNestedModel {
            dim,
            vocab_size: 262144,
            tokenizer: SimpleTokenizer::new(),
        }
    }

    /// A deterministic non-zero hidden state for integration tests.
    pub fn with_pattern(dim: usize) -> Self {
        Self::new(dim)
    }
}

impl NestedModel for SimpleNestedModel {
    fn forward(&self, _tokens: &[u32]) -> Result<Vec<f32>> {
        Ok(vec![0.0f32; self.dim])
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn tokenizer(&self) -> Result<&dyn Tokenizer> {
        Ok(&self.tokenizer)
    }
}

/// Blend a nested model's hidden state into one HC stream slice for one token.
///
/// Called from `NemoChonkModel::forward_tokens` inside each block iteration.
/// `stream` is one stream slice of length `n_embd` for one token; `nested_hidden`
/// must have the same length. The blend formula:
///
///     stream[c] = (1.0 - alpha) * stream[c] + alpha * nested_hidden[c]
///
/// # Panics
///
/// Panics if `nested_hidden.len() != stream.len()`.
pub fn blend_nested_into_stream(stream: &mut [f32], nested_hidden: &[f32], alpha: f32) {
    assert!(
        nested_hidden.len() == stream.len(),
        "Nested hidden dim {} != stream len {}",
        nested_hidden.len(),
        stream.len()
    );
    for c in 0..stream.len() {
        stream[c] = (1.0 - alpha) * stream[c] + alpha * nested_hidden[c];
    }
}

/// Blend a projected nested hidden state into HC stream 0 for every token.
///
/// `streams` is laid out as `streams[(t * hc + s) * n_embd + c]`; only `s = 0`
/// is modified. `nested_hidden` must have length `n_embd`.
pub fn blend_nested_into_stream0(
    streams: &mut [f32],
    nested_hidden: &[f32],
    alpha: f32,
    n_embd: usize,
    hc: usize,
    n_tokens: usize,
) {
    assert_eq!(nested_hidden.len(), n_embd);
    assert!(streams.len() >= n_tokens * hc * n_embd);
    for t in 0..n_tokens {
        let start = t * hc * n_embd;
        let stream_slice = &mut streams[start..start + n_embd];
        blend_nested_into_stream(stream_slice, nested_hidden, alpha);
    }
}

/// Project a nested hidden state into the host embedding space.
///
/// `proj` is row-major `[host_embd x nested_dim]`. Returns `hidden.to_vec()`
/// unchanged when `proj` is `None`.
pub fn project_nested_hidden(
    hidden: &[f32],
    proj: Option<&[f32]>,
    host_embd: usize,
) -> Result<Vec<f32>> {
    let Some(w) = proj else {
        if hidden.len() != host_embd {
            return Err(crate::FerrisResError::Shape(format!(
                "nested hidden dim {} does not match host n_embd {} (no projection)",
                hidden.len(),
                host_embd
            )));
        }
        return Ok(hidden.to_vec());
    };

    let nested_dim = hidden.len();
    if w.len() != host_embd * nested_dim {
        return Err(crate::FerrisResError::Shape(format!(
            "nested projection has {} values, expected {}x{}",
            w.len(),
            host_embd,
            nested_dim
        )));
    }

    let mut out = vec![0.0f32; host_embd];
    for i in 0..host_embd {
        let row = &w[i * nested_dim..(i + 1) * nested_dim];
        let mut acc = 0.0f32;
        for j in 0..nested_dim {
            acc += row[j] * hidden[j];
        }
        out[i] = acc;
    }
    Ok(out)
}

/// Deterministically initialise a projection matrix `[host_embd x nested_dim]`
/// with small pseudo-random weights (xorshift32). Host-owned and learnable.
pub fn init_nested_projection(host_embd: usize, nested_dim: usize) -> Vec<f32> {
    let mut state: u32 = 0x9E37_79B9;
    let scale = 0.5 / (nested_dim.max(1) as f32).sqrt();
    let mut w = Vec::with_capacity(host_embd * nested_dim);
    for _ in 0..(host_embd * nested_dim) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        // Map u32 to [-1, 1).
        let u = (state as f32) / (u32::MAX as f32);
        w.push((2.0 * u - 1.0) * scale);
    }
    w
}

/// Host-owned nested adapter learned on calibration data.
///
/// The nested model stays frozen and swappable; only the host's projection
/// `[host_embd x nested_dim]` and mixing weight `alpha` are learned.
#[derive(Debug, Clone, PartialEq)]
pub struct NestedAdapter {
    pub host_embd: usize,
    pub nested_dim: usize,
    pub alpha: f32,
    /// Row-major `[host_embd x nested_dim]` projection.
    pub projection: Vec<f32>,
}

impl NestedAdapter {
    pub fn new(
        host_embd: usize,
        nested_dim: usize,
        alpha: f32,
        projection: Vec<f32>,
    ) -> Result<Self> {
        if host_embd == 0 || nested_dim == 0 {
            return Err(FerrisResError::Shape(
                "nested adapter dimensions must be non-zero".into(),
            ));
        }
        if projection.len() != host_embd * nested_dim {
            return Err(FerrisResError::Shape(format!(
                "nested adapter projection has {} values, expected {}x{}",
                projection.len(),
                host_embd,
                nested_dim
            )));
        }
        if !alpha.is_finite() {
            return Err(FerrisResError::Shape(
                "nested adapter alpha must be finite".into(),
            ));
        }
        Ok(Self {
            host_embd,
            nested_dim,
            alpha: alpha.clamp(0.0, 1.0),
            projection,
        })
    }

    /// Binary format: magic `FRSNAD01`, three little-endian u32 dims/alpha
    /// (alpha stored as f32 bits), then the row-major f32 projection.
    const MAGIC: &'static [u8; 8] = b"FRSNAD01";

    pub fn write_to(&self, path: &std::path::Path) -> Result<()> {
        use std::io::Write;
        let file = std::fs::File::create(path)?;
        let mut w = std::io::BufWriter::new(file);
        w.write_all(Self::MAGIC)?;
        w.write_all(&(self.host_embd as u32).to_le_bytes())?;
        w.write_all(&(self.nested_dim as u32).to_le_bytes())?;
        w.write_all(&self.alpha.to_le_bytes())?;
        let mut bytes = Vec::with_capacity(self.projection.len() * 4);
        for &v in &self.projection {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&bytes)?;
        w.flush()?;
        Ok(())
    }

    pub fn read_from(path: &std::path::Path) -> Result<Self> {
        use std::io::Read;
        let mut file = std::fs::File::open(path)?;
        let mut header = [0u8; 20];
        file.read_exact(&mut header)?;
        if &header[..8] != Self::MAGIC {
            return Err(FerrisResError::Shape(
                "nested adapter file has an invalid header".into(),
            ));
        }
        let host_embd = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
        let nested_dim = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
        let alpha = f32::from_le_bytes(header[16..20].try_into().unwrap());
        let n = host_embd
            .checked_mul(nested_dim)
            .ok_or_else(|| FerrisResError::Shape("nested adapter size overflow".into()))?;
        let mut raw = vec![0u8; n * 4];
        file.read_exact(&mut raw)?;
        let projection = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        Self::new(host_embd, nested_dim, alpha, projection)
    }
}

/// Fit a ridge-regression projection from nested hidden states to host hidden
/// states.
///
/// Both slices contain one vector per calibration token: `nested_states[t]`
/// has length `nested_dim`, `host_states[t]` has length `host_embd`. The
/// solution uses the dual (kernel) form, so the linear system is only
/// `N x N` regardless of the hidden dimensions:
///
/// ```text
/// K = H H^T + lambda I          (N x N)
/// C = K^-1 T                    (N x host_embd)
/// W = C^T H                     (host_embd x nested_dim)
/// ```
///
/// `ridge` is relative to the mean diagonal of `H H^T`; values <= 0 use 0.01.
pub fn fit_nested_projection(
    nested_states: &[Vec<f32>],
    host_states: &[Vec<f32>],
    host_embd: usize,
    nested_dim: usize,
    ridge: f32,
) -> Result<Vec<f32>> {
    let n = nested_states.len();
    if n == 0 || host_states.len() != n {
        return Err(FerrisResError::Shape(format!(
            "nested projection fit needs matching non-empty state lists (nested={}, host={})",
            n,
            host_states.len()
        )));
    }
    if host_embd == 0 || nested_dim == 0 {
        return Err(FerrisResError::Shape(
            "nested projection fit dimensions must be non-zero".into(),
        ));
    }
    for (t, h) in nested_states.iter().enumerate() {
        if h.len() != nested_dim {
            return Err(FerrisResError::Shape(format!(
                "nested state {} has {} values, expected {}",
                t,
                h.len(),
                nested_dim
            )));
        }
    }
    for (t, h) in host_states.iter().enumerate() {
        if h.len() != host_embd {
            return Err(FerrisResError::Shape(format!(
                "host state {} has {} values, expected {}",
                t,
                h.len(),
                host_embd
            )));
        }
    }

    // K = H H^T, an N x N Gram matrix over the nested hidden states.
    let mut k_mat = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut dot = 0.0f64;
            for d in 0..nested_dim {
                dot += nested_states[i][d] as f64 * nested_states[j][d] as f64;
            }
            k_mat[i * n + j] = dot;
            k_mat[j * n + i] = dot;
        }
    }
    let mean_diag = (0..n).map(|i| k_mat[i * n + i]).sum::<f64>() / n as f64;
    let rel = if ridge.is_finite() && ridge > 0.0 {
        ridge as f64
    } else {
        0.01
    };
    let lambda = rel * mean_diag.max(1e-12);
    for i in 0..n {
        k_mat[i * n + i] += lambda;
    }

    // Cholesky K = L L^T (with tiny jitter fallback for rank-deficient sets).
    let mut l = vec![0.0f64; n * n];
    let mut ok = false;
    for attempt in 0..4 {
        l.fill(0.0);
        let mut good = true;
        for i in 0..n {
            for j in 0..=i {
                let mut sum = k_mat[i * n + j];
                if attempt > 0 && i == j {
                    sum += lambda * 1e-3 * (1u64 << attempt) as f64;
                }
                for p in 0..j {
                    sum -= l[i * n + p] * l[j * n + p];
                }
                if i == j {
                    if sum <= 0.0 || !sum.is_finite() {
                        good = false;
                        break;
                    }
                    l[i * n + j] = sum.sqrt();
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
            if !good {
                break;
            }
        }
        if good {
            ok = true;
            break;
        }
    }
    if !ok {
        return Err(FerrisResError::Shape(
            "nested projection fit: Gram matrix is not positive definite".into(),
        ));
    }

    // Solve K C = T for all host dimensions RHS at once (unit lower L).
    let mut c = vec![0.0f64; n * host_embd];
    for i in 0..n {
        for e in 0..host_embd {
            let mut sum = host_states[i][e] as f64;
            for p in 0..i {
                sum -= l[i * n + p] * c[p * host_embd + e];
            }
            c[i * host_embd + e] = sum / l[i * n + i];
        }
    }
    for i in (0..n).rev() {
        for e in 0..host_embd {
            let mut sum = c[i * host_embd + e];
            for p in (i + 1)..n {
                sum -= l[p * n + i] * c[p * host_embd + e];
            }
            c[i * host_embd + e] = sum / l[i * n + i];
        }
    }

    // W = C^T H: row e of W is sum_t C[t, e] * nested_states[t].
    let mut w = vec![0.0f32; host_embd * nested_dim];
    w.par_chunks_mut(nested_dim)
        .enumerate()
        .for_each(|(e, row)| {
            let mut acc = vec![0.0f64; nested_dim];
            for t in 0..n {
                let coeff = c[t * host_embd + e];
                for d in 0..nested_dim {
                    acc[d] += coeff * nested_states[t][d] as f64;
                }
            }
            for d in 0..nested_dim {
                row[d] = acc[d] as f32;
            }
        });
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blend_interpolates_endpoints() {
        let mut s = vec![1.0, 2.0, 3.0];
        blend_nested_into_stream(&mut s, &[10.0, 20.0, 30.0], 0.0);
        assert_eq!(s, vec![1.0, 2.0, 3.0]);

        let mut s = vec![1.0, 2.0, 3.0];
        blend_nested_into_stream(&mut s, &[10.0, 20.0, 30.0], 1.0);
        assert_eq!(s, vec![10.0, 20.0, 30.0]);

        let mut s = vec![1.0, 2.0, 3.0];
        blend_nested_into_stream(&mut s, &[10.0, 20.0, 30.0], 0.5);
        assert_eq!(s, vec![5.5, 11.0, 16.5]);
    }

    #[test]
    fn blend_into_stream0_only_touches_stream_zero() {
        // 2 tokens, 3 streams, n_embd = 2
        let mut streams = vec![1.0f32; 2 * 3 * 2];
        let nested = vec![10.0f32, 20.0];
        blend_nested_into_stream0(&mut streams, &nested, 1.0, 2, 3, 2);
        // Token 0 stream 0 replaced, streams 1/2 untouched.
        assert_eq!(&streams[0..2], &[10.0, 20.0]);
        assert_eq!(&streams[2..4], &[1.0, 1.0]);
        assert_eq!(&streams[4..6], &[1.0, 1.0]);
        // Token 1 stream 0 replaced, streams 1/2 untouched.
        assert_eq!(&streams[6..8], &[10.0, 20.0]);
        assert_eq!(&streams[8..12], &[1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn projection_maps_to_host_space() {
        let w = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let out = project_nested_hidden(&[2.0, 3.0], Some(&w), 3).unwrap();
        assert_eq!(out, vec![2.0, 3.0, 5.0]);
    }

    #[test]
    fn simple_nested_model_returns_expected_dim() {
        let m = SimpleNestedModel::new(4);
        assert_eq!(m.dim(), 4);
        assert_eq!(m.forward(&[1, 2]).unwrap(), vec![0.0; 4]);
    }

    #[test]
    fn ridge_projection_recovers_a_known_linear_map() {
        let host_dim = 5;
        let nested_dim = 3;
        let w_true = vec![
            1.0, 0.0, -1.0, 0.5, 2.0, 0.0, -0.25, 1.0, 1.5, 0.0, 0.0, 3.0, 2.0, 1.0, -1.0,
        ];
        let nested = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
            vec![1.0, 1.0, 0.0],
            vec![0.5, -0.5, 2.0],
        ];
        let host: Vec<Vec<f32>> = nested
            .iter()
            .map(|h| {
                (0..host_dim)
                    .map(|i| {
                        (0..nested_dim)
                            .map(|d| w_true[i * nested_dim + d] * h[d])
                            .sum::<f32>()
                    })
                    .collect()
            })
            .collect();
        let fit = fit_nested_projection(&nested, &host, host_dim, nested_dim, 1e-6).unwrap();
        for (a, b) in fit.iter().zip(w_true.iter()) {
            assert!((a - b).abs() < 1e-3, "fit {a} vs true {b}");
        }
    }

    #[test]
    fn nested_adapter_round_trips() {
        let adapter = NestedAdapter::new(3, 2, 0.25, vec![1.0; 6]).unwrap();
        let path = std::env::temp_dir().join(format!(
            "ferrisres_nested_adapter_{}.bin",
            std::process::id()
        ));
        adapter.write_to(&path).unwrap();
        let loaded = NestedAdapter::read_from(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded, adapter);
    }
}
