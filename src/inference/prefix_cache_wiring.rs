//! Opt-in prefix KV cache wiring for the `infer` command.
//!
//! `infer --prefix-cache <dir>` builds a [`PrefixSession`]. The session owns a
//! [`PrefixKvCache`] keyed by the model artefact fingerprint, the tokenizer
//! version and the principal scope, so two turns that share a token prefix
//! prefill only the suffix and two principals never share an entry.
//!
//! The prefill itself is [`prefill_with_prefix`]; this module only supplies the
//! identity, reports what happened, and keeps the extended [`ModelKVCache`] so
//! the decode loop can continue from it.
//!
//! # Identity
//!
//! [`artifact_fingerprint`] hashes the path, byte length and modification time
//! of every artefact that makes up a model. Small files (config JSON, LoRA
//! adapters, test weights up to [`SMALL_ARTIFACT_LIMIT`]) are also hashed by
//! content, so a same-length rewrite still invalidates the cache. A
//! multi-gigabyte weights file is not read to be keyed, so a rewrite that keeps
//! the same length and timestamp would go unnoticed. That is the trade for not
//! hashing gigabytes on every start.
//!
//! [`fingerprint_with_config`] additionally mixes a runtime configuration
//! string (decoding mode, visits, expert conversion, LoRA path, ...) into the
//! model fingerprint so a flag change invalidates cached prefixes.

use std::io;
use std::io::Read;
use std::path::Path;
use std::time::UNIX_EPOCH;

use crate::inference::prefix_kv_cache::{
    empty_cache_for, prefill_with_prefix, PrefixKvCache, PrefixKvConfig, PrefixKvError,
    PrefixKvStats,
};
use crate::inference::student_kv_cache::ModelKVCache;
use crate::model::cpu_block_attn_res::CpuBlockAttnResModel;

/// Files up to this many bytes are hashed by content in addition to metadata.
pub const SMALL_ARTIFACT_LIMIT: u64 = 1024 * 1024;

/// One prompt's prefill result, ready for the decode loop.
pub struct PromptPrefill {
    /// Next-token logits for the last prompt position.
    pub logits: Vec<f32>,
    /// KV cache covering the whole prompt. `seq_len()` is `token_ids.len()`.
    pub cache: ModelKVCache,
    /// Prompt tokens that were already in the cache.
    pub covered_len: usize,
    /// Prompt tokens that actually went through the model.
    pub prefilled_tokens: usize,
}

/// A [`PrefixKvCache`] plus the scope every lookup and insert uses.
pub struct PrefixSession {
    store: PrefixKvCache,
    scope: Option<String>,
}

impl PrefixSession {
    /// Open a session. `disk_dir` is the persistent tier; `byte_budget` bounds
    /// only the in-memory tier. `scope` is the principal: a different scope
    /// never sees another scope's entries.
    pub fn open(
        disk_dir: &Path,
        byte_budget: usize,
        model_fingerprint: String,
        tokenizer_version: String,
        scope: Option<String>,
    ) -> io::Result<Self> {
        let store = PrefixKvCache::new(PrefixKvConfig {
            byte_budget,
            model_fingerprint,
            tokenizer_version,
            disk_dir: Some(disk_dir.to_path_buf()),
        })?;
        Ok(Self { store, scope })
    }

    /// The principal this session is scoped to.
    pub fn scope(&self) -> Option<&str> {
        self.scope.as_deref()
    }

    /// Counters after every lookup so far.
    pub fn stats(&self) -> &PrefixKvStats {
        self.store.stats()
    }

    /// Look up the longest cached prefix strictly shorter than `token_ids`.
    pub fn lookup(&mut self, token_ids: &[u32]) -> Option<crate::inference::prefix_kv_cache::CacheHit> {
        self.store.lookup(token_ids, self.scope.as_deref())
    }

    /// Insert a cache that covers exactly `token_ids`.
    pub fn insert(
        &mut self,
        token_ids: &[u32],
        cache: &ModelKVCache,
    ) -> Result<(), PrefixKvError> {
        self.store.insert(token_ids, cache, self.scope.as_deref())
    }

    /// Prefill `token_ids`, reusing the longest cached prefix when there is one.
    ///
    /// The whole prompt is stored as the next prefix. `covered_len` is the
    /// number of tokens the cache supplied; `prefilled_tokens` is what the model
    /// ran.
    pub fn prefill(&mut self, model: &CpuBlockAttnResModel, token_ids: &[u32]) -> PromptPrefill {
        if token_ids.is_empty() {
            return PromptPrefill {
                logits: Vec::new(),
                cache: empty_cache_for(model),
                covered_len: 0,
                prefilled_tokens: 0,
            };
        }

        let out = prefill_with_prefix(model, token_ids, &mut self.store, self.scope.as_deref());

        // `prefill_with_prefix` stores the full prompt but returns only the
        // logits, so recover the extended cache with an exact-length lookup.
        // `lookup` skips an exact match by design; `longest_prefix` returns it.
        let cache = match self.store.longest_prefix(token_ids, self.scope.as_deref()) {
            Some(hit) => hit.cache,
            None => {
                // The insert was rejected or evicted at once (a zero byte
                // budget). Recompute so the caller still gets a cache to decode
                // from; the logits above stay the ones the cached path produced.
                let mut cache = empty_cache_for(model);
                model.forward_prefill(token_ids, &mut cache);
                cache
            }
        };

        PromptPrefill {
            logits: out.logits,
            cache,
            covered_len: out.covered_len,
            prefilled_tokens: out.prefilled_tokens,
        }
    }
}

/// Identity of a model artefact: one hash over every path's location, name,
/// length, modification time and, for small files, content.
///
/// Two models that differ in any of those do not share cache entries, and two
/// directories never collide. Large weights are keyed by metadata only; see the
/// module note.
pub fn artifact_fingerprint(paths: &[&Path]) -> io::Result<String> {
    let mut buf = Vec::new();
    for path in paths {
        let meta = std::fs::metadata(path)?;
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        buf.extend_from_slice(path.to_string_lossy().as_bytes());
        buf.push(0);
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&meta.len().to_le_bytes());
        buf.extend_from_slice(&mtime.to_le_bytes());
        if meta.len() <= SMALL_ARTIFACT_LIMIT {
            let mut file = std::fs::File::open(path)?;
            let mut bytes = Vec::with_capacity(meta.len() as usize);
            file.read_to_end(&mut bytes)?;
            let digest: [u8; 32] = {
                use sha2::{Digest, Sha256};
                Sha256::digest(&bytes).into()
            };
            buf.extend_from_slice(&digest);
        }
    }
    Ok(crate::tokenizer::sha256_hex(&buf))
}

/// Model fingerprint plus a runtime configuration identity.
///
/// Use this in the CLI so a flag that changes the forward computation (loop
/// visits, KV sharing mode, LoRA merge, student conversion, ...) invalidates
/// old cache entries even when the weight files did not change.
pub fn fingerprint_with_config(paths: &[&Path], runtime_config: &str) -> io::Result<String> {
    let artifacts = artifact_fingerprint(paths)?;
    let mut buf = Vec::with_capacity(artifacts.len() + runtime_config.len() + 1);
    buf.extend_from_slice(artifacts.as_bytes());
    buf.push(0);
    buf.extend_from_slice(runtime_config.as_bytes());
    Ok(crate::tokenizer::sha256_hex(&buf))
}

/// The principal scope for an `infer` process: `FERRISRES_PRINCIPAL` when set,
/// otherwise the OS user, otherwise no scope.
pub fn principal_from_env() -> Option<String> {
    ["FERRISRES_PRINCIPAL", "USER", "LOGNAME"]
        .iter()
        .find_map(|key| std::env::var(key).ok().filter(|v| !v.is_empty()))
}
