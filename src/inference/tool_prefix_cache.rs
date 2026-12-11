//! L1 tool-prefix KV cache for the dense-LLaMA GGUF inference path.
//!
//! Agentic requests carry a tool definition list that changes from turn to
//! turn. A causal KV cache cannot reuse a tool block in isolation: its K/V
//! depends on the preceding context and on its absolute position. It *can*
//! reuse a **canonical leading prefix** of the tool list, because that prefix
//! is byte-for-byte the same context as in another request.
//!
//! This module canonicalises the tool list (deterministic sort, byte-stable
//! JSON), renders the same `<tool>{...}</tool>` bytes the `Agentic` training
//! template uses, and keys a KV snapshot by the SHA-256 of the rendered
//! canonical prefix. A request with tools `[a, b, c]` can therefore reuse the
//! snapshot for `[a, b]` when the next request asks for `[a, b, d]`.
//!
//! # L1 semantics
//!
//! A snapshot covers `system + tools[0..i]` from position 0. It is only valid
//! when the request's token ids actually start with that boundary. Overlap that
//! begins in the middle of a list is not reusable; that needs segmented
//! attention (L2) or the native tool-id token path (L3). See
//! `docs/tool-prefix-cache.md`.
//!
//! # Identity
//!
//! The snapshot key is a SHA-256 over the model artefact fingerprint, the
//! tokenizer identity, the template name, the principal scope, the system
//! prompt and the ordered canonical tool digests. A different model, tokenizer,
//! template, principal, system prompt or tool order is a different key. A
//! different input order that canonicalises to the same list is the *same* key.
//!
//! # Storage
//!
//! In-memory snapshots are LRU-bounded by [`ToolPrefixConfig::byte_budget`].
//! Each snapshot is also written to disk with `write temp -> rename`, so a
//! reader never sees a partial file. A corrupt, truncated, old-format or
//! mismatched file is a clean miss. [`ToolPrefixSession::gc_disk`] bounds the
//! number of on-disk tool snapshots and removes stale temporary files.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::inference::model_prefix_cache::{DenseForward, ModelPrefixSession};
use crate::model::model_mapper::{DenseKvCache, ModelTeacher};

/// On-disk file magic. Changes only with an incompatible format.
const DISK_MAGIC: &[u8; 8] = b"FRTPKC01";
/// Layout version for the payload.
const FORMAT_VERSION: u32 = 1;
/// Domain separation for a tool digest.
const TOOL_DOMAIN: &[u8] = b"ferrisres/tool/v1";
/// Domain separation for a tool-prefix snapshot key.
const PREFIX_DOMAIN: &[u8] = b"ferrisres/tool-prefix/v1";
/// File extension for one tool snapshot.
const DISK_EXT: &str = "ftpk";
/// Default upper bound on on-disk tool snapshots.
pub const DEFAULT_MAX_DISK_ENTRIES: usize = 512;
/// Default age after which a stale temporary file or snapshot may be GC'd.
pub const DEFAULT_DISK_TTL_SECS: u64 = 30 * 24 * 60 * 60;

/// Canonicalise a tool definition list.
///
/// Accepts an array (the usual shape) or a single object. Each object is
/// rebuilt with its keys in byte order, then the list is sorted by
/// `function.name` (falling back to `name`), with `id`/`version` and finally
/// the canonical JSON bytes as deterministic tie-breakers. No locale-aware
/// comparison is used.
pub fn canonical_tools(tools: &Value) -> Vec<Value> {
    let items: Vec<&Value> = match tools {
        Value::Array(items) => items.iter().collect(),
        Value::Null => Vec::new(),
        other => vec![other],
    };
    let mut out: Vec<Value> = items.iter().map(|t| canonical_value(t)).collect();
    out.sort_by(|a, b| tool_sort_key(a).cmp(&tool_sort_key(b)));
    out
}

/// SHA-256 of one canonical tool definition.
pub fn tool_sha256(tool: &Value) -> [u8; 32] {
    let canonical = canonical_json(&canonical_value(tool));
    let mut hasher = Sha256::new();
    hasher.update(TOOL_DOMAIN);
    hasher.update((canonical.len() as u64).to_le_bytes());
    hasher.update(canonical.as_bytes());
    hasher.finalize().into()
}

/// SHA-256 of a canonical tool prefix.
///
/// The prefix is `system + tools[0..tools.len()]`. `model`, `tokenizer` and
/// `template` are identity strings from the caller. This variant has no
/// principal; the session adds it with [`prefix_sha256_with_scope`].
pub fn prefix_sha256(
    system: Option<&str>,
    tools: &[Value],
    model: &str,
    tokenizer: &str,
    template: &str,
) -> [u8; 32] {
    prefix_sha256_with_scope(system, tools, model, tokenizer, template, None)
}

/// SHA-256 of a canonical tool prefix, including the principal scope.
pub fn prefix_sha256_with_scope(
    system: Option<&str>,
    tools: &[Value],
    model: &str,
    tokenizer: &str,
    template: &str,
    scope: Option<&str>,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(PREFIX_DOMAIN);
    hash_str(&mut hasher, model);
    hash_str(&mut hasher, tokenizer);
    hash_str(&mut hasher, template);
    match scope {
        None => hasher.update([0u8]),
        Some(scope) => {
            hasher.update([1u8]);
            hash_str(&mut hasher, scope);
        }
    }
    match system {
        None => hasher.update([0u8]),
        Some(system) => {
            hasher.update([1u8]);
            hash_str(&mut hasher, system);
        }
    }
    hasher.update((tools.len() as u64).to_le_bytes());
    for tool in tools {
        hasher.update(tool_sha256(tool));
    }
    hasher.finalize().into()
}

/// Render the canonical bytes for `system + tools[0..tools.len()]` using the
/// same `<tool>{json}</tool>` shape as the `Agentic` training template.
///
/// Every tool line ends with `\n`, so the text for `tools[0..i]` is always a
/// prefix of the text for `tools[0..i + 1]`. With a system block the text
/// starts with the template's v2 `<system>...</system>` span, with the closing
/// tag on its own line. `system` is the span body: callers that carry an agent
/// identity pass `nick!roles@project> persona`, which keeps the hash and the
/// rendered prompt in agreement.
pub fn render_tool_prefix(system: Option<&str>, tools: &[Value]) -> String {
    let mut out = String::new();
    if let Some(system) = system {
        out.push_str("<system>\n");
        out.push_str(system);
        out.push_str("\n</system>\n");
    }
    for tool in tools {
        out.push_str("<tool>");
        out.push_str(&canonical_json(tool));
        out.push_str("</tool>\n");
    }
    out
}

/// Hex encoding of a digest.
pub fn hex(digest: &[u8; 32]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &byte in digest {
        out.push(DIGITS[(byte >> 4) as usize] as char);
        out.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    out
}

/// One prompt's prefill result, ready for the decode loop.
pub struct ToolPromptPrefill {
    /// Next-token logits for the last prompt position.
    pub logits: Vec<f32>,
    /// KV cache covering the whole prompt. `len` is `token_ids.len()`.
    pub cache: DenseKvCache,
    /// Prompt tokens supplied by a cached prefix or snapshot.
    pub cached_tokens: usize,
    /// Prompt tokens that actually ran through the model.
    pub prefill_tokens: usize,
    /// Tool-prefix tokens reused (`0` when no tool boundary matched).
    pub tool_prefix_hit_len: usize,
    /// Number of leading canonical tools covered by the reused boundary.
    pub tool_prefix_hit_tools: usize,
    /// Key of the deepest canonical boundary present in the cache, if any.
    pub boundary_key: Option<[u8; 32]>,
    /// Where the reuse came from.
    pub source: ToolPrefixSource,
}

impl ToolPromptPrefill {
    /// Alias kept for callers that think in the older prefix-cache terms.
    pub fn covered_len(&self) -> usize {
        self.cached_tokens
    }

    /// Alias kept for callers that think in the older prefix-cache terms.
    pub fn prefilled_tokens(&self) -> usize {
        self.prefill_tokens
    }
}

/// Which tier supplied the reused prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolPrefixSource {
    /// No prefix was reused.
    None,
    /// The generic per-token prefix cache supplied a longer prefix.
    TokenPrefix,
    /// A tool-prefix snapshot supplied the boundary.
    ToolSnapshot,
    /// The architecture does not support an incremental KV cache.
    Unsupported,
}

/// Counters after every lookup so far.
#[derive(Debug, Clone, Default)]
pub struct ToolPrefixStats {
    /// Snapshots currently held in memory.
    pub entries: usize,
    /// Memory held by in-memory snapshots.
    pub bytes: usize,
    /// LRU evictions from the memory tier.
    pub evictions: u64,
    /// Requests that reused a snapshot.
    pub hits: u64,
    /// Requests with no reusable snapshot.
    pub misses: u64,
    /// Snapshots loaded from disk.
    pub disk_hits: u64,
    /// Disk files that failed validation.
    pub disk_corrupt: u64,
    /// Snapshot writes that failed (generation still succeeded).
    pub persist_errors: u64,
    /// Files removed by disk GC.
    pub gc_removed: u64,
    /// Sum of `cached_tokens` over all requests.
    pub total_cached_tokens: u64,
    /// Sum of `prefill_tokens` over all requests.
    pub total_prefill_tokens: u64,
    /// Sum of `tool_prefix_hit_len` over all requests.
    pub total_tool_prefix_hit_len: u64,
}

/// Configuration for a [`ToolPrefixSession`].
#[derive(Debug, Clone)]
pub struct ToolPrefixConfig {
    /// Memory-tier budget in bytes.
    pub byte_budget: usize,
    /// Model artefact fingerprint.
    pub model_fingerprint: String,
    /// Tokenizer identity (for example the SHA-256 of `tokenizer.json`).
    pub tokenizer_version: String,
    /// Template identity (`agentic` by default for tool requests).
    pub template: String,
    /// Principal scope, or `None` for a shared/unscoped process.
    pub scope: Option<String>,
    /// Persistent directory.
    pub disk_dir: Option<PathBuf>,
    /// Maximum number of on-disk tool snapshots.
    pub max_disk_entries: usize,
    /// Age after which stale temporary files and snapshots may be removed.
    pub disk_ttl_secs: u64,
}

/// One per-layer KV snapshot at a canonical tool-prefix boundary.
#[derive(Clone)]
struct Snapshot {
    prefix_ids: Vec<u32>,
    boundary_index: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    covered_len: usize,
    bytes: usize,
    last_used: u64,
    key: [u8; 32],
}

impl Snapshot {
    fn restore(&self, teacher: &ModelTeacher, capacity: usize, len: usize) -> Option<DenseKvCache> {
        let model = teacher.model();
        if self.k.len() != model.layers.len()
            || self.v.len() != self.k.len()
            || len > self.covered_len
            || len > capacity
        {
            return None;
        }
        let mut k = Vec::with_capacity(self.k.len());
        let mut v = Vec::with_capacity(self.v.len());
        for ((src_k, src_v), layer) in self.k.iter().zip(self.v.iter()).zip(model.layers.iter()) {
            let kv_dim = layer.attn.kv_dim;
            let used = len * kv_dim;
            if src_k.len() < used || src_v.len() < used {
                return None;
            }
            let mut kb = vec![0.0f32; capacity * kv_dim];
            let mut vb = vec![0.0f32; capacity * kv_dim];
            kb[..used].copy_from_slice(&src_k[..used]);
            vb[..used].copy_from_slice(&src_v[..used]);
            k.push(kb);
            v.push(vb);
        }
        Some(DenseKvCache::from_layer_kv(k, v, capacity, len))
    }

    fn memory_bytes(&self) -> usize {
        let mut bytes = std::mem::size_of::<Self>() + self.prefix_ids.len() * 4;
        for (k, v) in self.k.iter().zip(self.v.iter()) {
            bytes += k.len() * 4 + v.len() * 4;
        }
        bytes
    }
}

struct Boundary {
    index: usize,
    key: [u8; 32],
    ids: Vec<u32>,
}

/// A bounded, persistent L1 tool-prefix snapshot store.
pub struct ToolPrefixSession {
    config: ToolPrefixConfig,
    /// Generic per-token prefix cache. Used when a request has no tools and
    /// for exact prompt reuse when its prefix is longer than the tool block.
    inner: ModelPrefixSession,
    snapshots: HashMap<[u8; 32], Snapshot>,
    clock: u64,
    write_counter: u64,
    stats: ToolPrefixStats,
}

impl ToolPrefixSession {
    /// Open a session. `disk_dir` is the persistent tier; `byte_budget` bounds
    /// only the in-memory tier. A different scope never sees another scope's
    /// snapshots.
    pub fn open(
        disk_dir: &Path,
        byte_budget: usize,
        model_fingerprint: String,
        tokenizer_version: String,
        template: String,
        scope: Option<String>,
    ) -> io::Result<Self> {
        // Fold the template into the inner cache's tokenizer identity as well,
        // so the generic tier is not reused across renderers either.
        let inner_tokenizer = format!("{}\0template={}", tokenizer_version, template);
        let inner = ModelPrefixSession::open(
            disk_dir,
            byte_budget,
            model_fingerprint.clone(),
            inner_tokenizer,
            scope.clone(),
        )?;
        Ok(Self {
            config: ToolPrefixConfig {
                byte_budget,
                model_fingerprint,
                tokenizer_version,
                template,
                scope,
                disk_dir: Some(disk_dir.to_path_buf()),
                max_disk_entries: DEFAULT_MAX_DISK_ENTRIES,
                disk_ttl_secs: DEFAULT_DISK_TTL_SECS,
            },
            inner,
            snapshots: HashMap::new(),
            clock: 0,
            write_counter: 0,
            stats: ToolPrefixStats::default(),
        })
    }

    /// The principal this session is scoped to.
    pub fn scope(&self) -> Option<&str> {
        self.config.scope.as_deref()
    }

    /// The configuration this session was built with.
    pub fn config(&self) -> &ToolPrefixConfig {
        &self.config
    }

    /// The generic per-token cache owned by this session.
    pub fn inner(&self) -> &ModelPrefixSession {
        &self.inner
    }

    /// Mutable access to the generic per-token cache.
    pub fn inner_mut(&mut self) -> &mut ModelPrefixSession {
        &mut self.inner
    }

    /// Counters after every lookup so far.
    pub fn stats(&self) -> &ToolPrefixStats {
        &self.stats
    }

    /// Number of snapshots held in memory.
    pub fn len(&self) -> usize {
        self.snapshots.len()
    }

    /// Whether the memory tier holds any snapshot.
    pub fn is_empty(&self) -> bool {
        self.snapshots.is_empty()
    }

    /// Set the disk GC bounds (useful for tests and for callers with their own
    /// policy).
    pub fn set_disk_bounds(&mut self, max_entries: usize, ttl: Duration) {
        self.config.max_disk_entries = max_entries;
        self.config.disk_ttl_secs = ttl.as_secs();
    }

    /// The key for a canonical tool prefix under this session's identity.
    pub fn key_for(&self, system: Option<&str>, tools: &[Value]) -> [u8; 32] {
        prefix_sha256_with_scope(
            system,
            tools,
            &self.config.model_fingerprint,
            &self.config.tokenizer_version,
            &self.config.template,
            self.config.scope.as_deref(),
        )
    }

    /// Prefill `token_ids`, reusing the deepest matching canonical tool-prefix
    /// snapshot when there is one.
    ///
    /// `tools` is the raw request value; it is canonicalised here, so input
    /// order does not matter. `encode` must be the same text tokenizer used to
    /// produce `token_ids`; a boundary whose encoding is not an exact token
    /// prefix is skipped rather than guessed.
    ///
    /// `capacity` is the maximum sequence length the caller will decode (prompt
    /// plus generated tokens plus headroom).
    pub fn prefill(
        &mut self,
        teacher: &ModelTeacher,
        token_ids: &[u32],
        capacity: usize,
        system: Option<&str>,
        tools: Option<&Value>,
        encode: &dyn Fn(&str) -> Vec<u32>,
    ) -> ToolPromptPrefill {
        let forward = |ids: &[u32], cache: &mut DenseKvCache| teacher.forward_cached(ids, cache);
        self.prefill_with(
            teacher, token_ids, capacity, system, tools, encode, &forward,
        )
    }

    /// Like [`Self::prefill`], but runs every model step through `forward`.
    /// The Vulkan GGUF path passes [`ModelTeacher::forward_cached_gpu`] so the
    /// same canonical tool boundaries and `DenseKvCache` snapshots are used.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_with(
        &mut self,
        teacher: &ModelTeacher,
        token_ids: &[u32],
        capacity: usize,
        system: Option<&str>,
        tools: Option<&Value>,
        encode: &dyn Fn(&str) -> Vec<u32>,
        forward: DenseForward<'_>,
    ) -> ToolPromptPrefill {
        if token_ids.is_empty() {
            return ToolPromptPrefill {
                logits: Vec::new(),
                cache: teacher.new_kv_cache(1),
                cached_tokens: 0,
                prefill_tokens: 0,
                tool_prefix_hit_len: 0,
                tool_prefix_hit_tools: 0,
                boundary_key: None,
                source: ToolPrefixSource::None,
            };
        }
        if !teacher.supports_kv_cache() {
            let mut cache = teacher.new_kv_cache(capacity.max(token_ids.len()).max(1));
            let logits = forward(token_ids, &mut cache);
            let metrics = ToolPrefixMetrics {
                cached_tokens: 0,
                prefill_tokens: token_ids.len(),
                tool_prefix_hit_len: 0,
                tool_prefix_hit_tools: 0,
                boundary_key: None,
                source: ToolPrefixSource::Unsupported,
            };
            self.record(&metrics);
            return ToolPromptPrefill {
                logits,
                cache,
                cached_tokens: 0,
                prefill_tokens: token_ids.len(),
                tool_prefix_hit_len: 0,
                tool_prefix_hit_tools: 0,
                boundary_key: None,
                source: ToolPrefixSource::Unsupported,
            };
        }

        let canonical = tools.map(canonical_tools).unwrap_or_default();
        if canonical.is_empty() {
            let out = self
                .inner
                .prefill_with(teacher, token_ids, capacity, forward);
            let metrics = ToolPrefixMetrics {
                cached_tokens: out.covered_len,
                prefill_tokens: out.prefilled_tokens,
                tool_prefix_hit_len: 0,
                tool_prefix_hit_tools: 0,
                boundary_key: None,
                source: ToolPrefixSource::TokenPrefix,
            };
            self.record(&metrics);
            return ToolPromptPrefill {
                logits: out.logits,
                cache: out.cache,
                cached_tokens: out.covered_len,
                prefill_tokens: out.prefilled_tokens,
                tool_prefix_hit_len: 0,
                tool_prefix_hit_tools: 0,
                boundary_key: None,
                source: ToolPrefixSource::TokenPrefix,
            };
        }

        let capacity = capacity.max(token_ids.len()).max(1);
        let boundaries = self.boundaries(system, &canonical, token_ids, encode);
        let deepest_len = boundaries.last().map_or(0, |b| b.ids.len());

        // A generic prefix that already covers the whole tool block is at least
        // as good as any tool snapshot, and can be longer (shared conversation
        // tail). Let the inner cache handle it.
        let inner_len = self.inner.matching_prefix_len(token_ids);
        if inner_len > deepest_len || inner_len == token_ids.len() {
            let out = self
                .inner
                .prefill_with(teacher, token_ids, capacity, forward);
            let hit_len = deepest_len.min(out.covered_len);
            let metrics = ToolPrefixMetrics {
                cached_tokens: out.covered_len,
                prefill_tokens: out.prefilled_tokens,
                tool_prefix_hit_len: hit_len,
                tool_prefix_hit_tools: if hit_len == deepest_len {
                    canonical.len()
                } else {
                    0
                },
                boundary_key: boundaries.last().map(|b| b.key),
                source: ToolPrefixSource::TokenPrefix,
            };
            self.record(&metrics);
            return ToolPromptPrefill {
                logits: out.logits,
                cache: out.cache,
                cached_tokens: out.covered_len,
                prefill_tokens: out.prefilled_tokens,
                tool_prefix_hit_len: hit_len,
                tool_prefix_hit_tools: if hit_len == deepest_len {
                    canonical.len()
                } else {
                    0
                },
                boundary_key: boundaries.last().map(|b| b.key),
                source: ToolPrefixSource::TokenPrefix,
            };
        }

        // Find the deepest boundary whose snapshot exists. Boundaries are in
        // ascending order; search from the end.
        let mut hit: Option<(Snapshot, usize)> = None;
        for boundary in boundaries.iter().rev() {
            if boundary.ids.len() > token_ids.len() {
                continue;
            }
            if let Some(snapshot) = self.find_snapshot(&boundary.key, &boundary.ids) {
                hit = Some((snapshot, boundary.ids.len()));
                break;
            }
        }

        let mut cache;
        let mut covered;
        let mut cached_start = 0usize;
        let mut hit_len = 0usize;
        let mut hit_tools = 0usize;
        let mut boundary_key = None;
        let mut source = ToolPrefixSource::None;

        if let Some((snapshot, snapshot_len)) = hit {
            // If the snapshot covers the whole prompt we still need next-token
            // logits, so restore one token less and run the last token.
            let restore_len = if snapshot_len >= token_ids.len() {
                token_ids.len().saturating_sub(1)
            } else {
                snapshot_len
            };
            match snapshot.restore(teacher, capacity, restore_len) {
                Some(restored) => {
                    cache = restored;
                    covered = restore_len;
                    cached_start = restore_len;
                    hit_len = snapshot_len;
                    hit_tools = snapshot.boundary_index;
                    boundary_key = Some(snapshot.key);
                    source = ToolPrefixSource::ToolSnapshot;
                    self.stats.hits += 1;
                    self.touch(&snapshot.key);
                }
                None => {
                    cache = teacher.new_kv_cache(capacity);
                    covered = 0;
                    self.stats.misses += 1;
                }
            }
        } else {
            cache = teacher.new_kv_cache(capacity);
            covered = 0;
            self.stats.misses += 1;
        }

        let mut logits = Vec::new();

        // Run the remaining boundaries as separate chunks so each newly reached
        // boundary can be captured from the live cache.
        for boundary in boundaries.iter() {
            if boundary.ids.len() <= covered || boundary.ids.len() > token_ids.len() {
                continue;
            }
            logits = forward(&token_ids[covered..boundary.ids.len()], &mut cache);
            covered = boundary.ids.len();
            self.insert_snapshot(teacher, boundary.key, boundary.index, &boundary.ids, &cache);
        }

        if covered < token_ids.len() {
            logits = forward(&token_ids[covered..], &mut cache);
            covered = token_ids.len();
        }

        debug_assert_eq!(cache.len, token_ids.len());
        let metrics = ToolPrefixMetrics {
            cached_tokens: cached_start,
            prefill_tokens: token_ids.len() - cached_start,
            tool_prefix_hit_len: hit_len,
            tool_prefix_hit_tools: hit_tools,
            boundary_key,
            source,
        };
        self.record(&metrics);
        ToolPromptPrefill {
            logits,
            cache,
            cached_tokens: cached_start,
            prefill_tokens: token_ids.len() - cached_start,
            tool_prefix_hit_len: hit_len,
            tool_prefix_hit_tools: hit_tools,
            boundary_key,
            source,
        }
    }

    /// Store a cache that already covers exactly `token_ids` in the generic
    /// per-token tier. Used after decoding.
    pub fn persist(
        &mut self,
        teacher: &ModelTeacher,
        token_ids: &[u32],
        cache: &DenseKvCache,
    ) -> Result<(), crate::inference::prefix_kv_cache::PrefixKvError> {
        self.inner.persist(teacher, token_ids, cache)
    }

    fn record(&mut self, metrics: &ToolPrefixMetrics) {
        self.stats.total_cached_tokens += metrics.cached_tokens as u64;
        self.stats.total_prefill_tokens += metrics.prefill_tokens as u64;
        self.stats.total_tool_prefix_hit_len += metrics.tool_prefix_hit_len as u64;
    }

    fn boundaries(
        &self,
        system: Option<&str>,
        tools: &[Value],
        token_ids: &[u32],
        encode: &dyn Fn(&str) -> Vec<u32>,
    ) -> Vec<Boundary> {
        let mut out = Vec::with_capacity(tools.len());
        for index in 0..=tools.len() {
            let text = render_tool_prefix(system, &tools[..index]);
            if text.is_empty() {
                continue;
            }
            let ids = encode(&text);
            // A boundary is usable only when the request actually starts with
            // exactly these tokens. BPE/SentencePiece merges across a split
            // would otherwise make position bookkeeping wrong.
            if ids.len() < 2 || !token_ids.starts_with(&ids) {
                continue;
            }
            out.push(Boundary {
                index,
                key: self.key_for(system, &tools[..index]),
                ids,
            });
        }
        out
    }

    fn find_snapshot(&mut self, key: &[u8; 32], expected_ids: &[u32]) -> Option<Snapshot> {
        if let Some(snapshot) = self.snapshots.get(key) {
            if snapshot.prefix_ids == expected_ids {
                return Some(snapshot.clone());
            }
        }
        let dir = self.config.disk_dir.clone()?;
        let path = dir.join(Self::file_name(key));
        let raw = match fs::read(&path) {
            Ok(raw) => raw,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return None,
            Err(_) => return None,
        };
        match self.decode_disk(&raw, key) {
            Some(snapshot) if snapshot.prefix_ids == expected_ids => {
                self.stats.disk_hits += 1;
                self.admit_disk(key, snapshot.clone());
                Some(snapshot)
            }
            _ => {
                self.stats.disk_corrupt += 1;
                let _ = fs::remove_file(&path);
                None
            }
        }
    }

    fn insert_snapshot(
        &mut self,
        teacher: &ModelTeacher,
        key: [u8; 32],
        boundary_index: usize,
        prefix_ids: &[u32],
        cache: &DenseKvCache,
    ) {
        if prefix_ids.len() < 2 || cache.len != prefix_ids.len() {
            return;
        }
        let model = teacher.model();
        if cache.layer_k().len() != model.layers.len() {
            return;
        }
        let mut k = Vec::with_capacity(model.layers.len());
        let mut v = Vec::with_capacity(model.layers.len());
        for (idx, layer) in model.layers.iter().enumerate() {
            let kv_dim = layer.attn.kv_dim;
            let used = prefix_ids.len() * kv_dim;
            let src_k = &cache.layer_k()[idx];
            let src_v = &cache.layer_v()[idx];
            if src_k.len() < used || src_v.len() < used {
                return;
            }
            k.push(src_k[..used].to_vec());
            v.push(src_v[..used].to_vec());
        }
        let mut snapshot = Snapshot {
            prefix_ids: prefix_ids.to_vec(),
            boundary_index,
            k,
            v,
            covered_len: prefix_ids.len(),
            bytes: 0,
            last_used: 0,
            key,
        };
        snapshot.bytes = snapshot.memory_bytes();

        if let Some(dir) = self.config.disk_dir.clone() {
            if self.write_disk(&dir, &snapshot).is_err() {
                self.stats.persist_errors += 1;
            }
        }
        self.clock += 1;
        snapshot.last_used = self.clock;
        self.admit(key, snapshot);

        // Periodically bound the disk tier; do not do a full directory scan on
        // every boundary write.
        self.write_counter += 1;
        if self.write_counter % 32 == 0 {
            let max = self.config.max_disk_entries;
            let ttl = self.config.disk_ttl_secs;
            let _ = self.gc_disk_with(max, ttl);
        }
    }

    fn admit_disk(&mut self, key: &[u8; 32], mut snapshot: Snapshot) {
        self.clock += 1;
        snapshot.last_used = self.clock;
        self.admit(*key, snapshot);
    }

    fn touch(&mut self, key: &[u8; 32]) {
        self.clock += 1;
        let clock = self.clock;
        if let Some(snapshot) = self.snapshots.get_mut(key) {
            snapshot.last_used = clock;
        }
    }

    fn admit(&mut self, key: [u8; 32], snapshot: Snapshot) {
        if let Some(old) = self.snapshots.insert(key, snapshot) {
            self.stats.bytes = self.stats.bytes.saturating_sub(old.bytes);
        }
        let added = self.snapshots.get(&key).map_or(0, |s| s.bytes);
        self.stats.bytes += added;
        self.stats.entries = self.snapshots.len();
        self.evict_to_budget();
    }

    fn evict_to_budget(&mut self) {
        while self.stats.bytes > self.config.byte_budget && !self.snapshots.is_empty() {
            let victim = self
                .snapshots
                .iter()
                .min_by_key(|(_, snapshot)| snapshot.last_used)
                .map(|(key, _)| *key);
            let Some(victim) = victim else { break };
            if let Some(snapshot) = self.snapshots.remove(&victim) {
                self.stats.bytes = self.stats.bytes.saturating_sub(snapshot.bytes);
                self.stats.evictions += 1;
            }
        }
        self.stats.entries = self.snapshots.len();
    }

    fn file_name(key: &[u8; 32]) -> String {
        format!("{}.{}", hex(key), DISK_EXT)
    }

    fn encode_snapshot(snapshot: &Snapshot) -> Vec<u8> {
        let mut writer = Writer::default();
        writer.u32(FORMAT_VERSION);
        writer.u64(snapshot.boundary_index as u64);
        writer.u64(snapshot.prefix_ids.len() as u64);
        for &id in &snapshot.prefix_ids {
            writer.u32(id);
        }
        writer.u64(snapshot.k.len() as u64);
        for (k, v) in snapshot.k.iter().zip(snapshot.v.iter()) {
            writer.u64(k.len() as u64);
            writer.f32s(k);
            writer.u64(v.len() as u64);
            writer.f32s(v);
        }
        writer.buf
    }

    fn decode_disk(&self, raw: &[u8], key: &[u8; 32]) -> Option<Snapshot> {
        if raw.len() < 8 + 32 + 8 + 32 || &raw[..8] != DISK_MAGIC {
            return None;
        }
        let stored_key: [u8; 32] = raw[8..40].try_into().ok()?;
        if &stored_key != key {
            return None;
        }
        let payload_len = u64::from_le_bytes(raw[40..48].try_into().ok()?) as usize;
        let payload_end = 48usize.checked_add(payload_len)?;
        let checksum_end = payload_end.checked_add(32)?;
        if checksum_end != raw.len() {
            return None;
        }
        let payload = &raw[48..payload_end];
        let checksum: [u8; 32] = raw[payload_end..checksum_end].try_into().ok()?;
        if Sha256::digest(payload).as_slice() != checksum {
            return None;
        }

        let mut reader = Reader {
            buf: payload,
            pos: 0,
        };
        if reader.u32()? != FORMAT_VERSION {
            return None;
        }
        let boundary_index = reader.u64()? as usize;
        let id_count = reader.u64()? as usize;
        if id_count > (1 << 24) {
            return None;
        }
        let mut prefix_ids = Vec::with_capacity(id_count);
        for _ in 0..id_count {
            prefix_ids.push(reader.u32()?);
        }
        let layer_count = reader.u64()? as usize;
        if layer_count > 4096 {
            return None;
        }
        let mut k = Vec::with_capacity(layer_count);
        let mut v = Vec::with_capacity(layer_count);
        for _ in 0..layer_count {
            let k_len = reader.u64()? as usize;
            k.push(reader.f32s(k_len)?);
            let v_len = reader.u64()? as usize;
            v.push(reader.f32s(v_len)?);
        }
        if reader.pos != payload.len() {
            return None;
        }
        let mut snapshot = Snapshot {
            prefix_ids,
            boundary_index,
            k,
            v,
            covered_len: id_count,
            bytes: 0,
            last_used: 0,
            key: *key,
        };
        snapshot.bytes = snapshot.memory_bytes();
        Some(snapshot)
    }

    fn write_disk(&mut self, dir: &Path, snapshot: &Snapshot) -> io::Result<()> {
        let name = Self::file_name(&snapshot.key);
        let final_path = dir.join(&name);
        let tmp_path = dir.join(format!(
            ".{}.tmp-{}-{}",
            name,
            std::process::id(),
            self.write_counter
        ));

        let payload = Self::encode_snapshot(snapshot);
        let checksum: [u8; 32] = Sha256::digest(&payload).into();
        let mut file = Vec::with_capacity(8 + 32 + 8 + payload.len() + 32);
        file.extend_from_slice(DISK_MAGIC);
        file.extend_from_slice(&snapshot.key);
        file.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        file.extend_from_slice(&payload);
        file.extend_from_slice(&checksum);

        fs::write(&tmp_path, &file)?;
        if let Err(err) = fs::rename(&tmp_path, &final_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
        Ok(())
    }

    /// Bound the on-disk snapshot tier.
    ///
    /// Removes stale temporary files older than `ttl_secs`, then the oldest
    /// snapshots until at most `max_entries` remain. Memory entries are not
    /// touched; this only reclaims disk. Returns the number of files removed.
    pub fn gc_disk(&mut self) -> io::Result<usize> {
        self.gc_disk_with(self.config.max_disk_entries, self.config.disk_ttl_secs)
    }

    fn gc_disk_with(&mut self, max_entries: usize, ttl_secs: u64) -> io::Result<usize> {
        let Some(dir) = self.config.disk_dir.clone() else {
            return Ok(0);
        };
        let now = SystemTime::now();
        let ttl = Duration::from_secs(ttl_secs);
        let mut snapshots: Vec<(SystemTime, PathBuf)> = Vec::new();
        let mut removed = 0usize;

        let read = match fs::read_dir(&dir) {
            Ok(read) => read,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(0),
            Err(err) => return Err(err),
        };
        for item in read.flatten() {
            let path = item.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let modified = item
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(UNIX_EPOCH);
            if name.starts_with('.') && name.contains(".tmp-") {
                let age = now.duration_since(modified).unwrap_or_default();
                if age >= ttl && fs::remove_file(&path).is_ok() {
                    removed += 1;
                }
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some(DISK_EXT) {
                continue;
            }
            let age = now.duration_since(modified).unwrap_or_default();
            if age >= ttl {
                if fs::remove_file(&path).is_ok() {
                    removed += 1;
                }
                continue;
            }
            snapshots.push((modified, path));
        }

        if snapshots.len() > max_entries {
            snapshots.sort_by(|a, b| a.0.cmp(&b.0));
            let excess = snapshots.len() - max_entries;
            for (_, path) in snapshots.into_iter().take(excess) {
                if fs::remove_file(&path).is_ok() {
                    removed += 1;
                }
            }
        }

        self.stats.gc_removed += removed as u64;
        Ok(removed)
    }
}

/// Metrics for one request. Also returned by [`ToolPromptPrefill`].
#[derive(Debug, Clone, Default)]
pub struct ToolPrefixMetrics {
    /// Tokens supplied by a cache instead of prefill.
    pub cached_tokens: usize,
    /// Tokens that ran through the model.
    pub prefill_tokens: usize,
    /// Tool-prefix tokens reused.
    pub tool_prefix_hit_len: usize,
    /// Canonical tool definitions covered by the reused boundary.
    pub tool_prefix_hit_tools: usize,
    /// Boundary key that produced the hit, when there was one.
    pub boundary_key: Option<[u8; 32]>,
    /// Which tier supplied the reuse.
    pub source: ToolPrefixSource,
}

impl Default for ToolPrefixSource {
    fn default() -> Self {
        Self::None
    }
}

/// Rebuild a JSON value with object keys in byte order.
fn canonical_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
            let mut out = Map::new();
            for (key, value) in entries {
                out.insert(key.clone(), canonical_value(value));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical_value).collect()),
        other => other.clone(),
    }
}

fn canonical_json(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| value.to_string())
}

fn tool_sort_key(tool: &Value) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let function = tool.get("function");
    let name = function
        .and_then(|f| f.get("name"))
        .or_else(|| tool.get("name"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .as_bytes()
        .to_vec();
    let version = tool
        .get("id")
        .or_else(|| tool.get("version"))
        .or_else(|| function.and_then(|f| f.get("version")))
        .or_else(|| function.and_then(|f| f.get("id")))
        .map(canonical_json)
        .unwrap_or_default()
        .into_bytes();
    (name, version, canonical_json(tool).into_bytes())
}

fn hash_str(hasher: &mut Sha256, value: &str) {
    hasher.update((value.len() as u64).to_le_bytes());
    hasher.update(value.as_bytes());
}

#[derive(Default)]
struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn u32(&mut self, value: u32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }
    fn u64(&mut self, value: u64) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }
    fn f32s(&mut self, values: &[f32]) {
        for &value in values {
            self.buf.extend_from_slice(&value.to_le_bytes());
        }
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        if end > self.buf.len() {
            return None;
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Some(slice)
    }
    fn u32(&mut self) -> Option<u32> {
        self.take(4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
    }
    fn u64(&mut self) -> Option<u64> {
        self.take(8)
            .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")))
    }
    fn f32s(&mut self, len: usize) -> Option<Vec<f32>> {
        let raw = self.take(len.checked_mul(4)?)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes(
                chunk.try_into().expect("chunks_exact(4)"),
            ));
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::model_mapper::test_support::tiny_llama_teacher;
    use crate::training::{ChatTemplate, Message, TrainingExample};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let n = TMP_COUNTER.fetch_add(1, Ordering::SeqCst);
            let path = std::env::temp_dir().join(format!(
                "ferrisres-tool-prefix-{}-{}-{}",
                tag,
                std::process::id(),
                n
            ));
            fs::create_dir_all(&path).expect("temp dir");
            Self(path)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn session(
        dir: &Path,
        budget: usize,
        scope: &str,
        model: &str,
        template: &str,
    ) -> ToolPrefixSession {
        ToolPrefixSession::open(
            dir,
            budget,
            model.to_string(),
            "tok-v1".to_string(),
            template.to_string(),
            Some(scope.to_string()),
        )
        .expect("session")
    }

    /// Byte tokenizer for the tiny model's 128-token vocabulary.
    fn encode(text: &str) -> Vec<u32> {
        text.bytes().map(|b| (b as u32) % 128).collect()
    }

    fn tools(names: &[&str]) -> Value {
        Value::Array(
            names
                .iter()
                .map(|name| serde_json::json!({ "name": name }))
                .collect(),
        )
    }

    fn conversation(tail: &str) -> String {
        format!("<user>\n{tail}\n</user>\n<done>\n")
    }

    fn render_request(system: Option<&str>, tools: &Value, tail: &str) -> (String, Vec<u32>) {
        let canonical = canonical_tools(tools);
        let text = format!(
            "{}{}",
            render_tool_prefix(system, &canonical),
            conversation(tail)
        );
        let ids = encode(&text);
        (text, ids)
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn canonical_order_is_input_order_independent() {
        let a = tools(&["beta", "alpha", "gamma"]);
        let b = tools(&["gamma", "alpha", "beta"]);
        let ca = canonical_tools(&a);
        let cb = canonical_tools(&b);
        assert_eq!(ca, cb);
        assert_eq!(
            render_tool_prefix(Some("sys"), &ca),
            render_tool_prefix(Some("sys"), &cb)
        );
        assert_eq!(
            prefix_sha256(Some("sys"), &ca, "m", "t", "agentic"),
            prefix_sha256(Some("sys"), &cb, "m", "t", "agentic")
        );
        assert_eq!(tool_sha256(&ca[0]), tool_sha256(&cb[0]));

        // A different order that sorts the same is the same key, but a
        // different system prompt/model/tokenizer/template is not.
        assert_ne!(
            prefix_sha256(Some("sys"), &ca, "m2", "t", "agentic"),
            prefix_sha256(Some("sys"), &ca, "m", "t", "agentic")
        );
        assert_ne!(
            prefix_sha256(Some("other"), &ca, "m", "t", "agentic"),
            prefix_sha256(Some("sys"), &ca, "m", "t", "agentic")
        );
    }

    #[test]
    fn canonical_bytes_match_the_agentic_template() {
        let raw = tools(&["zeta", "alpha"]);
        let canonical = canonical_tools(&raw);
        let rendered = TrainingExample::Chat {
            messages: vec![
                Message::new("system", "system text"),
                Message::new("user", "hello"),
            ],
            tools: Some(Value::Array(canonical.clone())),
            reasoning: None,
            agent: None,
            principal: None,
            source: None,
            licence: None,
            redacted: None,
        }
        .render(ChatTemplate::Agentic);
        let prefix = render_tool_prefix(Some("system text"), &canonical);
        assert!(
            rendered.starts_with(&prefix),
            "template bytes must start with the canonical tool prefix:\n{rendered}\n---\n{prefix}"
        );
        // A different input order canonicalises to the same list, so the
        // rendered bytes are identical when the caller passes the canonical
        // list (which `infer` and agentic-loop both do).
        let shuffled = tools(&["alpha", "zeta"]);
        let shuffled = TrainingExample::Chat {
            messages: vec![
                Message::new("system", "system text"),
                Message::new("user", "hello"),
            ],
            tools: Some(Value::Array(canonical_tools(&shuffled))),
            reasoning: None,
            agent: None,
            principal: None,
            source: None,
            licence: None,
            redacted: None,
        }
        .render(ChatTemplate::Agentic);
        assert_eq!(rendered, shuffled);
    }

    #[test]
    fn canonical_prefix_carries_the_agent_speaker_line_and_matches_the_prompt() {
        use crate::training::{speaker_line, Identity};

        let agent = Identity::parse("ferrisres!service@ferrisres").unwrap();
        let system = speaker_line(&agent, "system text");
        let canonical = canonical_tools(&tools(&["alpha"]));
        let rendered = TrainingExample::Chat {
            messages: vec![
                Message::new("system", "system text"),
                Message::new("user", "hello"),
            ],
            tools: Some(Value::Array(canonical.clone())),
            reasoning: None,
            agent: Some(agent),
            principal: None,
            source: None,
            licence: None,
            redacted: None,
        }
        .render(ChatTemplate::Agentic);
        let prefix = render_tool_prefix(Some(&system), &canonical);
        assert!(
            prefix.starts_with("<system>\nferrisres!service@ferrisres> system text\n</system>\n"),
            "{prefix}"
        );
        assert!(
            rendered.starts_with(&prefix),
            "the hashed prefix must be the prompt bytes:\n{rendered}\n---\n{prefix}"
        );
    }

    #[test]
    fn shared_canonical_prefix_prefills_only_the_suffix_and_matches_full_prefill() {
        let teacher = tiny_llama_teacher();
        assert!(teacher.supports_kv_cache());
        let dir = TempDir::new("shared");
        let mut sess = session(dir.path(), 64 * 1024 * 1024, "alice", "tiny", "agentic");

        let system = Some("you are a tool-using assistant");
        let first_tools = tools(&["t00", "t01", "t02", "t03", "t04", "t05", "t06", "t07"]);
        let second_tools = tools(&[
            "t09", "t01", "t00", "t02", "t08", "t03", "t04", "t05", "t06", "t07",
        ]);

        let (_, first_ids) = render_request(system, &first_tools, "first question");
        let first = sess.prefill(
            &teacher,
            &first_ids,
            first_ids.len() + 32,
            system,
            Some(&first_tools),
            &encode,
        );
        assert_eq!(first.cached_tokens, 0);
        assert_eq!(first.prefill_tokens, first_ids.len());
        assert_eq!(first.tool_prefix_hit_len, 0);
        assert!(
            sess.len() > 0,
            "boundary snapshots should have been captured"
        );

        let (_, second_ids) = render_request(system, &second_tools, "a different question");
        let second = sess.prefill(
            &teacher,
            &second_ids,
            second_ids.len() + 32,
            system,
            Some(&second_tools),
            &encode,
        );
        // Eight leading canonical tools are shared.
        assert_eq!(second.tool_prefix_hit_tools, 8);
        assert!(second.tool_prefix_hit_len > 0);
        assert_eq!(second.cached_tokens, second.tool_prefix_hit_len);
        assert!(second.prefill_tokens < second_ids.len());
        assert_eq!(
            second.prefill_tokens,
            second_ids.len() - second.cached_tokens
        );

        // The cached answer must match a fresh full prefill exactly (up to
        // floating-point reassociation from splitting the prefill).
        let mut fresh = teacher.new_kv_cache(second_ids.len() + 32);
        let reference = teacher.forward_cached(&second_ids, &mut fresh);
        let diff = max_abs_diff(&second.logits, &reference);
        eprintln!("cached vs full prefill: max |dlogit| = {diff:e}");
        assert!(diff <= 1e-4, "cached answer changed: max diff {diff:e}");
    }

    #[test]
    fn conversation_tail_after_the_tool_prefix_reuses_the_tool_kv() {
        let teacher = tiny_llama_teacher();
        let dir = TempDir::new("tail");
        let mut sess = session(dir.path(), 64 * 1024 * 1024, "alice", "tiny", "agentic");
        let system = Some("be concise");
        let tool_set = tools(&["read", "write", "search", "fetch"]);

        let (_, first_ids) = render_request(system, &tool_set, "first turn");
        sess.prefill(
            &teacher,
            &first_ids,
            first_ids.len() + 32,
            system,
            Some(&tool_set),
            &encode,
        );

        let (_, second_ids) = render_request(system, &tool_set, "a completely different turn");
        let second = sess.prefill(
            &teacher,
            &second_ids,
            second_ids.len() + 32,
            system,
            Some(&tool_set),
            &encode,
        );
        assert_eq!(second.tool_prefix_hit_tools, 4);
        assert!(second.cached_tokens >= second.tool_prefix_hit_len);
        assert!(second.prefill_tokens < second_ids.len());

        let mut fresh = teacher.new_kv_cache(second_ids.len() + 32);
        let reference = teacher.forward_cached(&second_ids, &mut fresh);
        assert!(max_abs_diff(&second.logits, &reference) <= 1e-4);
    }

    #[test]
    fn overlap_only_in_the_middle_is_not_reused() {
        let teacher = tiny_llama_teacher();
        let dir = TempDir::new("middle");
        let mut sess = session(dir.path(), 64 * 1024 * 1024, "alice", "tiny", "agentic");

        // Canonical order: [alpha, beta, gamma] vs [beta, delta, gamma].
        // They share `beta` and `gamma`, but not as a leading prefix.
        let first = tools(&["alpha", "beta", "gamma"]);
        let second = tools(&["beta", "delta", "gamma"]);
        let (_, first_ids) = render_request(None, &first, "one");
        sess.prefill(&teacher, &first_ids, 128, None, Some(&first), &encode);

        let (_, second_ids) = render_request(None, &second, "two");
        let out = sess.prefill(&teacher, &second_ids, 128, None, Some(&second), &encode);
        assert_eq!(
            out.tool_prefix_hit_tools, 0,
            "middle overlap must not reuse any tool boundary"
        );
        assert_eq!(out.tool_prefix_hit_len, 0);
        // No system prompt means there is no boundary before the first tool.
        assert_eq!(out.cached_tokens, 0);

        let mut fresh = teacher.new_kv_cache(128);
        let reference = teacher.forward_cached(&second_ids, &mut fresh);
        assert!(max_abs_diff(&out.logits, &reference) <= 1e-4);
    }

    #[test]
    fn different_principal_or_model_or_template_is_a_miss() {
        let teacher = tiny_llama_teacher();
        let dir = TempDir::new("identity");
        let tool_set = tools(&["alpha", "beta"]);
        let system = Some("sys");
        let (_, ids) = render_request(system, &tool_set, "hello");

        let mut base = session(dir.path(), 64 * 1024 * 1024, "alice", "tiny", "agentic");
        base.prefill(&teacher, &ids, 128, system, Some(&tool_set), &encode);

        let mut probe = ids.clone();
        probe.extend(encode(" more"));

        for (scope, model, template) in [
            ("bob", "tiny", "agentic"),
            ("alice", "other-model", "agentic"),
            ("alice", "tiny", "other-template"),
        ] {
            let mut other = session(dir.path(), 64 * 1024 * 1024, scope, model, template);
            let out = other.prefill(&teacher, &probe, 128, system, Some(&tool_set), &encode);
            assert_eq!(out.cached_tokens, 0, "identity {scope}/{model}/{template}");
            assert_eq!(out.tool_prefix_hit_len, 0);
        }

        // Same identity hits.
        let out = base.prefill(&teacher, &probe, 128, system, Some(&tool_set), &encode);
        assert!(out.tool_prefix_hit_len > 0);
    }

    #[test]
    fn corrupt_and_missing_disk_files_are_clean_misses() {
        let teacher = tiny_llama_teacher();
        let dir = TempDir::new("corrupt");
        let tool_set = tools(&["alpha", "beta", "gamma"]);
        let system = Some("sys");
        let (_, ids) = render_request(system, &tool_set, "hi");

        let mut writer = session(dir.path(), 16 * 1024 * 1024, "alice", "tiny", "agentic");
        writer.prefill(&teacher, &ids, 128, system, Some(&tool_set), &encode);
        let key = writer.key_for(system, &canonical_tools(&tool_set));
        let file = dir.path().join(ToolPrefixSession::file_name(&key));
        assert!(file.exists());

        // A new process with no memory tier must load the snapshot from disk.
        let mut cold = session(dir.path(), 16 * 1024 * 1024, "alice", "tiny", "agentic");
        let out = cold.prefill(&teacher, &ids, 128, system, Some(&tool_set), &encode);
        assert_eq!(out.tool_prefix_hit_tools, 3);

        // Flip a payload byte: checksum mismatch, a miss, never a wrong answer.
        let valid = fs::read(&file).unwrap();
        let mut corrupt = valid.clone();
        let middle = corrupt.len() / 2;
        corrupt[middle] ^= 0xff;
        fs::write(&file, &corrupt).unwrap();
        let mut cold = session(dir.path(), 16 * 1024 * 1024, "alice", "tiny", "agentic");
        let out = cold.prefill(&teacher, &ids, 128, system, Some(&tool_set), &encode);
        // The deepest file is gone but shallower boundary files may remain, so
        // assert specifically that the corrupted boundary was not used.
        assert!(out.tool_prefix_hit_tools < 3);
        assert!(cold.stats().disk_corrupt >= 1);

        // A garbage file is also a miss.
        fs::write(&file, b"FRTPKC00 not a snapshot").unwrap();
        let mut cold = session(dir.path(), 16 * 1024 * 1024, "alice", "tiny", "agentic");
        let out = cold.prefill(&teacher, &ids, 128, system, Some(&tool_set), &encode);
        assert!(out.tool_prefix_hit_tools < 3);
    }

    #[test]
    fn budget_evicts_lru_snapshots() {
        let teacher = tiny_llama_teacher();
        let dir = TempDir::new("budget");
        let tool_set = tools(&["a", "b", "c", "d"]);
        let (_, ids) = render_request(Some("sys"), &tool_set, "x");

        // Zero budget: snapshots are written to disk but never retained.
        let mut zero = session(dir.path(), 0, "alice", "tiny", "agentic");
        let out = zero.prefill(&teacher, &ids, 128, Some("sys"), Some(&tool_set), &encode);
        assert_eq!(out.cached_tokens, 0);
        assert_eq!(zero.stats().entries, 0);
        assert!(zero.stats().evictions > 0);
        assert!(zero.stats().bytes <= zero.config().byte_budget);

        // Measure the largest snapshot in the request by comparing the
        // cumulative size of three and four canonical tools (separate scopes
        // so neither request hits the other's snapshots).
        let three = tools(&["a", "b", "c"]);
        let (_, three_ids) = render_request(Some("sys"), &three, "x");
        let mut warm3 = session(dir.path(), 64 * 1024 * 1024, "size3", "tiny", "agentic");
        warm3.prefill(
            &teacher,
            &three_ids,
            128,
            Some("sys"),
            Some(&three),
            &encode,
        );
        let bytes3 = warm3.stats().bytes;
        drop(warm3);

        let mut warm4 = session(dir.path(), 64 * 1024 * 1024, "size4", "tiny", "agentic");
        warm4.prefill(&teacher, &ids, 128, Some("sys"), Some(&tool_set), &encode);
        let bytes4 = warm4.stats().bytes;
        drop(warm4);
        let largest = bytes4.saturating_sub(bytes3).max(1);

        let mut tight = session(
            dir.path(),
            largest + largest / 8,
            "tight",
            "tiny",
            "agentic",
        );
        tight.prefill(&teacher, &ids, 128, Some("sys"), Some(&tool_set), &encode);
        assert!(
            tight.stats().entries >= 1,
            "the largest snapshot must fit the budget"
        );
        assert!(tight.stats().evictions > 0);
        assert!(tight.stats().bytes <= tight.config().byte_budget);
    }

    #[test]
    fn disk_gc_is_bounded_and_removes_stale_temps() {
        let teacher = tiny_llama_teacher();
        let dir = TempDir::new("gc");
        let mut sess = session(dir.path(), 16 * 1024 * 1024, "alice", "tiny", "agentic");
        sess.set_disk_bounds(2, Duration::from_secs(60 * 60));

        for i in 0..6 {
            let names = [format!("t{i}a"), format!("t{i}b"), format!("t{i}c")];
            let refs: Vec<&str> = names.iter().map(String::as_str).collect();
            let tool_set = tools(&refs);
            let (_, ids) = render_request(Some("sys"), &tool_set, "q");
            sess.prefill(&teacher, &ids, 128, Some("sys"), Some(&tool_set), &encode);
        }

        let stale = dir.path().join(".stale.ftpk.tmp-0-0");
        fs::write(&stale, b"partial").unwrap();

        let removed = sess.gc_disk().unwrap();
        assert!(removed > 0, "GC should have removed files");
        let count = fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some(DISK_EXT))
            .count();
        assert!(count <= 2, "expected at most 2 snapshots, got {count}");
        assert!(sess.stats().gc_removed > 0);

        // A zero TTL treats every temporary file as stale. The bounded pass
        // above leaves the fresh temp in place; this pass must remove it.
        assert!(stale.exists());
        let _ = sess.gc_disk_with(2, 0).unwrap();
        assert!(!stale.exists());
    }

    #[test]
    fn atomic_write_leaves_a_tmp_file_invisible_to_readers() {
        let teacher = tiny_llama_teacher();
        let dir = TempDir::new("atomic");
        let tmp = dir.path().join(".abc.ftpk.tmp-123-1");
        fs::write(&tmp, b"partial").unwrap();
        assert!(tmp.exists());

        let tool_set = tools(&["alpha"]);
        let (_, ids) = render_request(None, &tool_set, "q");
        let mut sess = session(dir.path(), 16 * 1024 * 1024, "alice", "tiny", "agentic");
        let out = sess.prefill(&teacher, &ids, 128, None, Some(&tool_set), &encode);
        assert_eq!(out.cached_tokens, 0);
        assert!(tmp.exists());

        let mut cold = session(dir.path(), 16 * 1024 * 1024, "alice", "tiny", "agentic");
        let out = cold.prefill(&teacher, &ids, 128, None, Some(&tool_set), &encode);
        assert_eq!(out.tool_prefix_hit_tools, 1);
    }
}
