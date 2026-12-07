//! Prefix KV cache for the dense-LLaMA (MiniCPM5) GGUF inference path.
//!
//! The native/student prefix cache in [`crate::inference::prefix_kv_cache`]
//! stores a [`ModelKVCache`]. The GGUF teacher path keeps its K/V in a
//! [`DenseKvCache`], and its decode loop needs next-token logits even for an
//! exact prompt match, so this module has its own snapshot format. It uses the
//! same identity, longest-token-prefix rule, LRU budget, atomic disk writes and
//! checksum validation as the native cache.
//!
//! # Scope
//!
//! Only [`ModelTeacher::supports_kv_cache`] models use this. That is the
//! simple LLaMA stack: no sandwich norms, no Q/K/V norm, no PLE, no shared KV
//! and only dense FFNs. Gemma sandwich/PLE/shared-KV/MoE models keep their full
//! recompute path and the caller keeps the old unsupported warning.
//!
//! # Matching
//!
//! Every entry remembers its exact token ids. A lookup compares the query token
//! ids against every entry (in memory and on disk) and picks the longest common
//! prefix, not the longest query prefix that happens to have an entry. That is
//! what lets turn 2 reuse turn 1's system prompt when the user's question
//! differs. The restored K/V is truncated to the common prefix, so only the
//! suffix runs through the model.
//!
//! An exact match also remembers the logits for the position after the prefix,
//! so running the same prompt twice is a zero-prefill hit. An exact entry
//! without logits (for example one written after decoding) restores all but the
//! last token and recomputes that one token.
//!
//! # Identity
//!
//! The key is a SHA-256 over the exact token ids, the model artefact
//! fingerprint (path, name, byte length and modification time), the tokenizer
//! version plus the chat template/stop set, and the principal scope. A
//! different model, tokenizer, template, stop set or principal is a miss even
//! when the text is identical.
//!
//! # Disk format and eviction
//!
//! One file per entry: magic, key digest, payload length, payload and a SHA-256
//! checksum over the payload. The write is `write temp -> rename`, so a reader
//! never observes a partial file. The payload holds a format version, the token
//! ids, the scope, optional logits, and each layer's K/V. Positions are
//! implicit: this stack always processes a contiguous prefix from position 0,
//! so position `i` is the token index and `covered_len` is the next position.
//!
//! The in-memory tier is LRU-bounded by [`PrefixKvConfig::byte_budget`]; disk
//! files form a second tier and are not removed by memory eviction. A corrupt,
//! truncated, old-format or mismatched file is a miss, never a wrong answer.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::inference::prefix_kv_cache::{PrefixKvConfig, PrefixKvError, PrefixKvStats};
use crate::model::model_mapper::{DenseKvCache, ModelTeacher};

/// On-disk file magic. Changes only with an incompatible format.
const DISK_MAGIC: &[u8; 8] = b"FRGKVKC1";
/// Layout version for the payload.
const FORMAT_VERSION: u32 = 1;
/// Domain separation for the key hash. Shares the native cache's domain and
/// field order, so the same identity inputs mean the same thing.
const KEY_DOMAIN: &[u8] = b"ferrisres/prefix-kv/v1";

/// Forward function for a dense KV-cached stack. The CPU path passes
/// [`ModelTeacher::forward_cached`]; the Vulkan GGUF path passes
/// [`ModelTeacher::forward_cached_gpu`]. Both append to the same
/// [`DenseKvCache`], so the snapshot format and the restored cache are shared.
pub type DenseForward<'a> = &'a dyn Fn(&[u32], &mut DenseKvCache) -> Vec<f32>;

/// One prompt's prefill result, ready for the decode loop.
pub struct PromptPrefill {
    /// Next-token logits for the last prompt position.
    pub logits: Vec<f32>,
    /// KV cache covering the whole prompt. `len` is `token_ids.len()`.
    pub cache: DenseKvCache,
    /// Prompt tokens that were already in the cache.
    pub covered_len: usize,
    /// Prompt tokens that actually went through the model.
    pub prefilled_tokens: usize,
}

struct Entry {
    prefix_ids: Vec<u32>,
    scope: Option<String>,
    /// Next-token logits for the exact prefix, when it was captured.
    logits: Option<Vec<f32>>,
    /// Per-layer K/V, each `covered_len × kv_dim`.
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    covered_len: usize,
    bytes: usize,
    last_used: u64,
    digest: [u8; 32],
}

impl Entry {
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
        bytes += self.scope.as_ref().map_or(0, |s| s.len());
        bytes += self.logits.as_ref().map_or(0, |l| l.len() * 4);
        for (k, v) in self.k.iter().zip(self.v.iter()) {
            bytes += k.len() * 4 + v.len() * 4;
        }
        bytes
    }
}

struct Hit {
    entry: Entry,
    covered_len: usize,
}

/// A bounded, optionally persistent prefix KV store for the GGUF teacher.
pub struct ModelPrefixSession {
    config: PrefixKvConfig,
    scope: Option<String>,
    entries: HashMap<[u8; 32], Entry>,
    clock: u64,
    stats: PrefixKvStats,
    disk_counter: u64,
}

impl ModelPrefixSession {
    /// Open a session. `byte_budget` bounds the in-memory tier; `disk_dir` is
    /// the persistent tier. A different scope never sees another scope's
    /// entries.
    pub fn open(
        disk_dir: &Path,
        byte_budget: usize,
        model_fingerprint: String,
        tokenizer_version: String,
        scope: Option<String>,
    ) -> std::io::Result<Self> {
        fs::create_dir_all(disk_dir)?;
        Ok(Self {
            config: PrefixKvConfig {
                byte_budget,
                model_fingerprint,
                tokenizer_version,
                disk_dir: Some(disk_dir.to_path_buf()),
            },
            scope,
            entries: HashMap::new(),
            clock: 0,
            stats: PrefixKvStats::default(),
            disk_counter: 0,
        })
    }

    /// The principal this session is scoped to.
    pub fn scope(&self) -> Option<&str> {
        self.scope.as_deref()
    }

    /// Counters after every lookup so far.
    pub fn stats(&self) -> &PrefixKvStats {
        &self.stats
    }

    /// The configuration this session was built with.
    pub fn config(&self) -> &PrefixKvConfig {
        &self.config
    }

    /// Number of entries currently held in memory.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Longest common token prefix between `token_ids` and any in-memory or
    /// on-disk entry.
    ///
    /// This is a read-only probe for callers that want to know whether the
    /// generic tier can cover more than a tool boundary. It updates LRU
    /// recency and hit/miss counters exactly like a lookup.
    pub fn matching_prefix_len(&mut self, token_ids: &[u32]) -> usize {
        self.lookup(token_ids)
            .map_or(0, |hit| hit.covered_len.min(token_ids.len()))
    }

    /// Prefill `token_ids`, reusing the longest cached prefix when there is one.
    ///
    /// `capacity` is the maximum sequence length the caller will decode (prompt
    /// plus generated tokens plus headroom).
    pub fn prefill(
        &mut self,
        teacher: &ModelTeacher,
        token_ids: &[u32],
        capacity: usize,
    ) -> PromptPrefill {
        let forward = |ids: &[u32], cache: &mut DenseKvCache| teacher.forward_cached(ids, cache);
        self.prefill_with(teacher, token_ids, capacity, &forward)
    }

    /// Like [`Self::prefill`], but runs the suffix through `forward` instead of
    /// the CPU `forward_cached`. The Vulkan GGUF path passes a closure that
    /// calls [`ModelTeacher::forward_cached_gpu`]; K/V still land in the same
    /// [`DenseKvCache`], so snapshots are interchangeable with the CPU path.
    pub fn prefill_with(
        &mut self,
        teacher: &ModelTeacher,
        token_ids: &[u32],
        capacity: usize,
        forward: DenseForward<'_>,
    ) -> PromptPrefill {
        if token_ids.is_empty() {
            return PromptPrefill {
                logits: Vec::new(),
                cache: teacher.new_kv_cache(1),
                covered_len: 0,
                prefilled_tokens: 0,
            };
        }
        if !teacher.supports_kv_cache() {
            let mut cache = teacher.new_kv_cache(capacity.max(token_ids.len()).max(1));
            let logits = forward(token_ids, &mut cache);
            return PromptPrefill {
                logits,
                cache,
                covered_len: 0,
                prefilled_tokens: token_ids.len(),
            };
        }

        let capacity = capacity.max(token_ids.len()).max(1);
        let hit = self.lookup(token_ids);
        let mut covered_len = 0usize;
        let mut cached_logits: Option<Vec<f32>> = None;
        let mut cache = teacher.new_kv_cache(capacity);

        if let Some(hit) = hit {
            let exact = hit.entry.prefix_ids.as_slice() == token_ids;
            if exact && hit.entry.logits.is_some() {
                if let Some(restored) = hit.entry.restore(teacher, capacity, token_ids.len()) {
                    cache = restored;
                    covered_len = token_ids.len();
                    cached_logits = hit.entry.logits.clone();
                }
            } else {
                // An exact entry without logits cannot answer "next token", so
                // leave the last token for the model. Otherwise restore the
                // whole common prefix and run only the suffix.
                let restore_len = if hit.covered_len == token_ids.len() {
                    hit.covered_len - 1
                } else {
                    hit.covered_len
                };
                if let Some(restored) = hit.entry.restore(teacher, capacity, restore_len) {
                    cache = restored;
                    covered_len = restore_len;
                }
            }
        }

        let logits = match cached_logits {
            Some(logits) => logits,
            None => forward(&token_ids[covered_len..], &mut cache),
        };

        // Store the full prompt (with next-token logits) as the next prefix. A
        // persist failure is counted in the stats and must not fail generation.
        let _ = self.insert(teacher, token_ids, &cache, Some(&logits));

        PromptPrefill {
            logits,
            cache,
            covered_len,
            prefilled_tokens: token_ids.len() - covered_len,
        }
    }

    /// Store a cache that already covers exactly `token_ids`.
    ///
    /// Used after decoding so the prompt plus the generated suffix can be
    /// reused if a later turn repeats it.
    pub fn persist(
        &mut self,
        teacher: &ModelTeacher,
        token_ids: &[u32],
        cache: &DenseKvCache,
    ) -> Result<(), PrefixKvError> {
        self.insert(teacher, token_ids, cache, None)
    }

    fn insert(
        &mut self,
        teacher: &ModelTeacher,
        token_ids: &[u32],
        cache: &DenseKvCache,
        logits: Option<&[f32]>,
    ) -> Result<(), PrefixKvError> {
        if token_ids.is_empty() {
            return Ok(());
        }
        if cache.len != token_ids.len() {
            return Err(PrefixKvError::PrefixMismatch {
                ids: token_ids.len(),
                cached: cache.len,
            });
        }
        let model = teacher.model();
        if cache.layer_k().len() != model.layers.len() {
            return Err(PrefixKvError::PrefixMismatch {
                ids: model.layers.len(),
                cached: cache.layer_k().len(),
            });
        }

        let mut k = Vec::with_capacity(model.layers.len());
        let mut v = Vec::with_capacity(model.layers.len());
        for (idx, layer) in model.layers.iter().enumerate() {
            let kv_dim = layer.attn.kv_dim;
            let used = token_ids.len() * kv_dim;
            let src_k = &cache.layer_k()[idx];
            let src_v = &cache.layer_v()[idx];
            if src_k.len() < used || src_v.len() < used {
                return Err(PrefixKvError::PrefixMismatch {
                    ids: used,
                    cached: src_k.len().min(src_v.len()),
                });
            }
            k.push(src_k[..used].to_vec());
            v.push(src_v[..used].to_vec());
        }

        let digest = self.digest_for(token_ids, self.scope.as_deref());
        let mut entry = Entry {
            prefix_ids: token_ids.to_vec(),
            scope: self.scope.clone(),
            logits: logits.map(|l| l.to_vec()),
            k,
            v,
            covered_len: token_ids.len(),
            bytes: 0,
            last_used: 0,
            digest,
        };
        entry.bytes = entry.memory_bytes();

        if let Some(dir) = self.config.disk_dir.clone() {
            if self.write_disk(&dir, &entry).is_err() {
                self.stats.persist_errors += 1;
            }
        }

        self.clock += 1;
        entry.last_used = self.clock;
        self.admit(digest, entry);
        Ok(())
    }

    /// Longest common prefix between the query and any in-memory or on-disk
    /// entry. The winner is restored by the caller.
    fn lookup(&mut self, ids: &[u32]) -> Option<Hit> {
        if ids.len() < 2 {
            self.stats.misses += 1;
            return None;
        }

        let mut best: Option<(usize, Entry)> = None;

        // In-memory tier.
        let mut best_digest = None;
        for (&digest, entry) in self.entries.iter() {
            let common = common_prefix_len(&entry.prefix_ids, ids);
            if common == 0 {
                continue;
            }
            if common == ids.len() && entry.logits.is_none() && common == entry.prefix_ids.len() {
                // Exact entry without logits: still usable by restoring one
                // token less, but prefer a longer/other candidate only if it
                // actually covers more.
            }
            let exact_with_logits = common == ids.len()
                && entry.prefix_ids.len() == ids.len()
                && entry.logits.is_some();
            let better = match &best {
                None => true,
                Some((best_len, best_entry)) => {
                    common > *best_len
                        || (common == *best_len && exact_with_logits && best_entry.logits.is_none())
                }
            };
            if better {
                best = Some((common, clone_entry(entry)));
                best_digest = Some(digest);
            }
        }
        if let Some(digest) = best_digest {
            if let Some(entry) = self.entries.get_mut(&digest) {
                self.clock += 1;
                entry.last_used = self.clock;
            }
            self.stats.hits += 1;
        }

        // Persistent tier.
        if let Some(dir) = self.config.disk_dir.clone() {
            if let Ok(read) = fs::read_dir(&dir) {
                for item in read.flatten() {
                    let path = item.path();
                    if path.extension().and_then(|e| e.to_str()) != Some("frkv") {
                        continue;
                    }
                    let raw = match fs::read(&path) {
                        Ok(raw) => raw,
                        Err(_) => continue,
                    };
                    let Some((stored_ids, has_logits)) = peek_header(&raw, self.scope.as_deref())
                    else {
                        continue;
                    };
                    let common = common_prefix_len(&stored_ids, ids);
                    if common == 0 {
                        continue;
                    }
                    let exact_with_logits =
                        common == ids.len() && stored_ids.len() == ids.len() && has_logits;
                    let better = match &best {
                        None => true,
                        Some((best_len, best_entry)) => {
                            common > *best_len
                                || (common == *best_len
                                    && exact_with_logits
                                    && best_entry.logits.is_none())
                        }
                    };
                    if !better {
                        continue;
                    }
                    let Some(mut entry) = self.decode_disk(&raw) else {
                        self.stats.disk_corrupt += 1;
                        continue;
                    };
                    if !has_logits {
                        entry.logits = None;
                    }
                    self.stats.disk_hits += 1;
                    best = Some((common, entry));
                }
            }
        }

        let (covered_len, entry) = best?;
        let hit_entry = clone_entry(&entry);
        self.admit_disk(entry);
        Some(Hit {
            entry: hit_entry,
            covered_len,
        })
    }

    fn admit_disk(&mut self, entry: Entry) {
        // A disk hit is admitted to memory under its own digest. It counts as
        // an insert but not a new entry in the on-disk tier.
        self.clock += 1;
        let mut entry = entry;
        entry.last_used = self.clock;
        self.admit(entry.digest, entry);
    }

    fn digest_for(&self, ids: &[u32], scope: Option<&str>) -> [u8; 32] {
        let mut hasher = self.base_hasher(scope);
        for &id in ids {
            hasher.update(id.to_le_bytes());
        }
        hasher.update((ids.len() as u64).to_le_bytes());
        hasher.finalize().into()
    }

    fn base_hasher(&self, scope: Option<&str>) -> Sha256 {
        let mut hasher = Sha256::new();
        hasher.update(KEY_DOMAIN);
        hash_str(&mut hasher, &self.config.model_fingerprint);
        hash_str(&mut hasher, &self.config.tokenizer_version);
        match scope {
            None => hasher.update([0u8]),
            Some(s) => {
                hasher.update([1u8]);
                hash_str(&mut hasher, s);
            }
        }
        hasher
    }

    fn admit(&mut self, digest: [u8; 32], entry: Entry) {
        if let Some(old) = self.entries.insert(digest, entry) {
            self.stats.bytes = self.stats.bytes.saturating_sub(old.bytes);
        }
        let added = self.entries.get(&digest).map_or(0, |e| e.bytes);
        self.stats.bytes += added;
        self.stats.entries = self.entries.len();
        self.evict_to_budget();
    }

    fn evict_to_budget(&mut self) {
        while self.stats.bytes > self.config.byte_budget && !self.entries.is_empty() {
            let victim = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(d, _)| *d);
            let Some(victim) = victim else { break };
            if let Some(entry) = self.entries.remove(&victim) {
                self.stats.bytes = self.stats.bytes.saturating_sub(entry.bytes);
                self.stats.evictions += 1;
            }
        }
        self.stats.entries = self.entries.len();
    }

    fn file_name(digest: &[u8; 32]) -> String {
        format!("{}.frkv", hex(digest))
    }

    fn encode(entry: &Entry) -> Vec<u8> {
        let mut w = Writer::default();
        w.u32(FORMAT_VERSION);
        w.u64(entry.prefix_ids.len() as u64);
        for &id in &entry.prefix_ids {
            w.u32(id);
        }
        match &entry.scope {
            Some(s) => {
                w.u8(1);
                w.bytes(s.as_bytes());
            }
            None => w.u8(0),
        }
        match &entry.logits {
            Some(logits) => {
                w.u8(1);
                w.u64(logits.len() as u64);
                w.f32s(logits);
            }
            None => w.u8(0),
        }
        w.u64(entry.k.len() as u64);
        for (k, v) in entry.k.iter().zip(entry.v.iter()) {
            w.u64(k.len() as u64);
            w.f32s(k);
            w.u64(v.len() as u64);
            w.f32s(v);
        }
        w.buf
    }

    fn decode_disk(&self, raw: &[u8]) -> Option<Entry> {
        if raw.len() < 8 + 32 + 8 + 32 || &raw[..8] != DISK_MAGIC {
            return None;
        }
        let stored_digest: [u8; 32] = raw[8..40].try_into().ok()?;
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

        let mut r = Reader {
            buf: payload,
            pos: 0,
        };
        if r.u32()? != FORMAT_VERSION {
            return None;
        }
        let id_count = r.u64()? as usize;
        if id_count > (1 << 24) {
            return None;
        }
        let mut prefix_ids = Vec::with_capacity(id_count);
        for _ in 0..id_count {
            prefix_ids.push(r.u32()?);
        }
        let scope = match r.u8()? {
            0 => None,
            1 => Some(String::from_utf8(r.bytes()?.to_vec()).ok()?),
            _ => return None,
        };
        let logits = match r.u8()? {
            0 => None,
            1 => {
                let len = r.u64()? as usize;
                Some(r.f32s(len)?)
            }
            _ => return None,
        };
        let layer_count = r.u64()? as usize;
        if layer_count > 4096 {
            return None;
        }
        let mut k = Vec::with_capacity(layer_count);
        let mut v = Vec::with_capacity(layer_count);
        for _ in 0..layer_count {
            let k_len = r.u64()? as usize;
            k.push(r.f32s(k_len)?);
            let v_len = r.u64()? as usize;
            v.push(r.f32s(v_len)?);
        }
        if r.pos != payload.len() {
            return None;
        }
        if self.digest_for(&prefix_ids, scope.as_deref()) != stored_digest {
            return None;
        }
        let mut entry = Entry {
            prefix_ids,
            scope,
            logits,
            k,
            v,
            covered_len: id_count,
            bytes: 0,
            last_used: 0,
            digest: stored_digest,
        };
        entry.bytes = entry.memory_bytes();
        Some(entry)
    }

    fn write_disk(&mut self, dir: &Path, entry: &Entry) -> std::io::Result<()> {
        let name = Self::file_name(&entry.digest);
        let final_path = dir.join(&name);
        self.disk_counter += 1;
        let tmp_path = dir.join(format!(
            ".{}.tmp-{}-{}",
            name,
            std::process::id(),
            self.disk_counter
        ));

        let payload = Self::encode(entry);
        let checksum: [u8; 32] = Sha256::digest(&payload).into();
        let mut file = Vec::with_capacity(8 + 32 + 8 + payload.len() + 32);
        file.extend_from_slice(DISK_MAGIC);
        file.extend_from_slice(&entry.digest);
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
}

/// Parse just enough of an on-disk file to compare token ids and scope.
fn peek_header(raw: &[u8], want_scope: Option<&str>) -> Option<(Vec<u32>, bool)> {
    if raw.len() < 48 + 4 + 8 {
        return None;
    }
    let payload_len = u64::from_le_bytes(raw[40..48].try_into().ok()?) as usize;
    let payload_end = 48usize.checked_add(payload_len)?;
    if payload_end + 32 != raw.len() {
        return None;
    }
    let payload = &raw[48..payload_end];
    let mut r = Reader {
        buf: payload,
        pos: 0,
    };
    if r.u32()? != FORMAT_VERSION {
        return None;
    }
    let count = r.u64()? as usize;
    if count > (1 << 24) {
        return None;
    }
    let mut ids = Vec::with_capacity(count);
    for _ in 0..count {
        ids.push(r.u32()?);
    }
    let scope = match r.u8()? {
        0 => None,
        1 => Some(std::str::from_utf8(r.bytes()?).ok()?),
        _ => return None,
    };
    if scope != want_scope {
        return None;
    }
    let has_logits = match r.u8()? {
        0 => false,
        1 => true,
        _ => return None,
    };
    Some((ids, has_logits))
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

fn clone_entry(entry: &Entry) -> Entry {
    Entry {
        prefix_ids: entry.prefix_ids.clone(),
        scope: entry.scope.clone(),
        logits: entry.logits.clone(),
        k: entry.k.clone(),
        v: entry.v.clone(),
        covered_len: entry.covered_len,
        bytes: entry.bytes,
        last_used: entry.last_used,
        digest: entry.digest,
    }
}

fn hash_str(hasher: &mut Sha256, s: &str) {
    hasher.update((s.len() as u64).to_le_bytes());
    hasher.update(s.as_bytes());
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(DIGITS[(b >> 4) as usize] as char);
        out.push(DIGITS[(b & 0x0f) as usize] as char);
    }
    out
}

#[derive(Default)]
struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn bytes(&mut self, v: &[u8]) {
        self.u64(v.len() as u64);
        self.buf.extend_from_slice(v);
    }
    fn f32s(&mut self, v: &[f32]) {
        for &x in v {
            self.buf.extend_from_slice(&x.to_le_bytes());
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
    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }
    fn u32(&mut self) -> Option<u32> {
        self.take(4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
    }
    fn u64(&mut self) -> Option<u64> {
        self.take(8)
            .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")))
    }
    fn bytes(&mut self) -> Option<&'a [u8]> {
        let len = self.u64()? as usize;
        self.take(len)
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
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let n = TMP_COUNTER.fetch_add(1, Ordering::SeqCst);
            let path = std::env::temp_dir().join(format!(
                "ferrisres-gemma-prefix-{}-{}-{}",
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

    fn session(dir: &Path, budget: usize, prefix: &str) -> ModelPrefixSession {
        ModelPrefixSession::open(
            dir,
            budget,
            format!("tiny-llama-{prefix}"),
            "tok-v1".into(),
            Some("alice".into()),
        )
        .expect("session")
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// A long shared system prompt followed by a short per-turn suffix.
    fn prompt(n: usize, seed: u32) -> Vec<u32> {
        (0..n)
            .map(|i| {
                let x = (i as u32)
                    .wrapping_mul(2654435761)
                    .wrapping_add(seed)
                    .wrapping_add(i as u32 / 7);
                x % 128
            })
            .collect()
    }

    #[test]
    fn second_turn_prefills_only_the_suffix_and_matches() {
        let teacher = tiny_llama_teacher();
        assert!(teacher.supports_kv_cache(), "fixture must be incremental");
        let dir = TempDir::new("second-turn");
        let mut sess = session(dir.path(), 64 * 1024 * 1024, "second");

        let shared = prompt(24, 11);
        let mut first_prompt = shared.clone();
        first_prompt.extend(prompt(4, 21));

        let first = sess.prefill(&teacher, &first_prompt, 128);
        assert_eq!(first.covered_len, 0);
        assert_eq!(first.prefilled_tokens, first_prompt.len());

        // Next turn repeats the long prefix but changes the tail.
        let mut second_prompt = shared.clone();
        second_prompt.extend(prompt(4, 99));
        let second = sess.prefill(&teacher, &second_prompt, 128);
        assert_eq!(second.covered_len, shared.len());
        assert_eq!(second.prefilled_tokens, second_prompt.len() - shared.len());
        assert!(sess.stats().hits >= 1);

        // The cached path must produce the same next-token logits as a fresh
        // full prefill of the same prompt.
        let mut fresh = teacher.new_kv_cache(128);
        let reference = teacher.forward_cached(&second_prompt, &mut fresh);
        let diff = max_abs_diff(&second.logits, &reference);
        eprintln!("cached vs full prefill: max |dlogit| = {diff:e}");
        assert!(diff <= 1e-4, "cached answer changed: max diff {diff:e}");

        // The exact same prompt twice is a zero-prefill hit: its logits were
        // captured when it was inserted.
        let third = sess.prefill(&teacher, &second_prompt, 128);
        assert_eq!(third.covered_len, second_prompt.len());
        assert_eq!(third.prefilled_tokens, 0);
        let diff = max_abs_diff(&third.logits, &reference);
        assert!(diff <= 1e-4, "exact hit changed logits: {diff:e}");

        // A longer entry that shares the whole prompt must not shadow the
        // exact entry's stored logits. This is the common case after a run
        // persists prompt+reply.
        let mut longer_ids = second_prompt.clone();
        longer_ids.push(9);
        let mut longer_cache = teacher.new_kv_cache(128);
        teacher.forward_cached(&second_prompt, &mut longer_cache);
        teacher.forward_cached(&[9], &mut longer_cache);
        sess.persist(&teacher, &longer_ids, &longer_cache).unwrap();

        let mut cold = session(dir.path(), 64 * 1024 * 1024, "second");
        let exact = cold.prefill(&teacher, &second_prompt, 128);
        assert_eq!(exact.covered_len, second_prompt.len());
        assert_eq!(exact.prefilled_tokens, 0);
        assert!(max_abs_diff(&exact.logits, &reference) <= 1e-4);
    }

    #[test]
    fn prefill_with_custom_forward_matches_prefill_and_splits_tokens() {
        let teacher = tiny_llama_teacher();
        let dir = TempDir::new("custom-forward");
        let mut sess = session(dir.path(), 16 * 1024 * 1024, "custom");
        let forward = |ids: &[u32], cache: &mut DenseKvCache| teacher.forward_cached(ids, cache);

        let first_ids = prompt(12, 71);
        let first = sess.prefill_with(&teacher, &first_ids, 64, &forward);
        assert_eq!(first.covered_len, 0);
        assert_eq!(first.prefilled_tokens, first_ids.len());

        let mut second_ids = first_ids[..8].to_vec();
        second_ids.extend(prompt(5, 72));
        let second = sess.prefill_with(&teacher, &second_ids, 64, &forward);
        assert_eq!(second.covered_len, 8);
        assert_eq!(second.prefilled_tokens, second_ids.len() - 8);

        let mut fresh = teacher.new_kv_cache(64);
        let reference = teacher.forward_cached(&second_ids, &mut fresh);
        assert!(max_abs_diff(&second.logits, &reference) <= 1e-4);
    }

    #[test]
    fn different_model_tokenizer_or_principal_is_a_miss() {
        let teacher = tiny_llama_teacher();
        let dir = TempDir::new("identity");
        let ids = prompt(12, 3);

        let mut base = session(dir.path(), 16 * 1024 * 1024, "base");
        base.prefill(&teacher, &ids, 64);
        let mut probe = ids.clone();
        probe.push(5);

        let mut other_model = ModelPrefixSession::open(
            dir.path(),
            16 * 1024 * 1024,
            "tiny-llama-other".into(),
            "tok-v1".into(),
            Some("alice".into()),
        )
        .unwrap();
        let out = other_model.prefill(&teacher, &probe, 64);
        assert_eq!(out.covered_len, 0);

        let mut other_tok = ModelPrefixSession::open(
            dir.path(),
            16 * 1024 * 1024,
            "tiny-llama-base".into(),
            "tok-v2".into(),
            Some("alice".into()),
        )
        .unwrap();
        let out = other_tok.prefill(&teacher, &probe, 64);
        assert_eq!(out.covered_len, 0);

        let mut other_principal = ModelPrefixSession::open(
            dir.path(),
            16 * 1024 * 1024,
            "tiny-llama-base".into(),
            "tok-v1".into(),
            Some("bob".into()),
        )
        .unwrap();
        let out = other_principal.prefill(&teacher, &probe, 64);
        assert_eq!(out.covered_len, 0);

        // Same identity does hit.
        let out = base.prefill(&teacher, &probe, 64);
        assert_eq!(out.covered_len, ids.len());
    }

    #[test]
    fn budget_evicts_lru_entries() {
        let teacher = tiny_llama_teacher();
        let dir = TempDir::new("budget");
        let mut sess = session(dir.path(), 0, "budget");

        let a = prompt(8, 31);
        let b = prompt(8, 32);

        // Even a zero budget never holds an entry, and the prefill still works.
        let out = sess.prefill(&teacher, &a, 32);
        assert_eq!(out.covered_len, 0);
        assert_eq!(sess.stats().entries, 0);
        assert!(sess.stats().evictions >= 1);

        // A budget that fits exactly one entry evicts the older one.
        let mut warm = session(dir.path(), 64 * 1024 * 1024, "sizing");
        warm.prefill(&teacher, &a, 32);
        let entry_bytes = warm.stats().bytes;
        assert!(entry_bytes > 0);
        drop(warm);

        let mut sess = session(dir.path(), entry_bytes + entry_bytes / 2, "budget2");
        sess.prefill(&teacher, &a, 32);
        sess.prefill(&teacher, &b, 32);
        assert_eq!(sess.stats().entries, 1);
        assert!(sess.stats().evictions >= 1);
        assert!(sess.stats().bytes <= sess.config().byte_budget);
    }

    fn write_one_entry(
        dir: &Path,
        teacher: &ModelTeacher,
        ids: &[u32],
    ) -> (ModelPrefixSession, PathBuf) {
        let mut sess = session(dir, 16 * 1024 * 1024, "corrupt");
        sess.prefill(teacher, ids, 64);
        let digest = sess.digest_for(ids, Some("alice"));
        let file = dir.join(format!("{}.frkv", hex(&digest)));
        assert!(file.exists());
        (sess, file)
    }

    #[test]
    fn corrupt_or_old_disk_file_is_a_clean_miss() {
        let teacher = tiny_llama_teacher();
        let ids = prompt(10, 41);
        let mut probe = ids.clone();
        probe.push(2);

        // A valid file loads cold. Probe with an extension so the exact entry
        // has a suffix to run.
        let dir = TempDir::new("corrupt-good");
        let (_writer, file) = write_one_entry(dir.path(), &teacher, &ids);
        let mut cold = session(dir.path(), 16 * 1024 * 1024, "corrupt");
        assert_eq!(cold.prefill(&teacher, &probe, 64).covered_len, ids.len());
        let valid = fs::read(&file).unwrap();

        // Flip a payload byte: checksum mismatch, a miss, never a wrong answer.
        let dir = TempDir::new("corrupt-flip");
        let (_writer, file) = write_one_entry(dir.path(), &teacher, &ids);
        let mut raw = valid.clone();
        let mid = raw.len() / 2;
        raw[mid] ^= 0xff;
        fs::write(&file, &raw).unwrap();
        let mut cold = session(dir.path(), 16 * 1024 * 1024, "corrupt");
        assert_eq!(cold.prefill(&teacher, &probe, 64).covered_len, 0);
        assert_eq!(cold.stats().disk_corrupt, 1);

        // An old/garbage file is also a miss.
        let dir = TempDir::new("corrupt-old");
        let (_writer, file) = write_one_entry(dir.path(), &teacher, &ids);
        fs::write(&file, b"FRKVKVC0 not a snapshot").unwrap();
        let mut cold = session(dir.path(), 16 * 1024 * 1024, "corrupt");
        assert_eq!(cold.prefill(&teacher, &probe, 64).covered_len, 0);
    }

    #[test]
    fn atomic_write_leaves_only_a_tmp_file_on_simulated_crash() {
        let dir = TempDir::new("atomic");
        // Simulate a crashed writer: the temporary file exists, the final name
        // does not. A reader must ignore the temp file and report a miss.
        let tmp = dir.path().join(".abc.frkv.tmp-123-1");
        fs::write(&tmp, b"partial").unwrap();
        assert!(tmp.exists());

        let teacher = tiny_llama_teacher();
        let ids = prompt(6, 51);
        let mut sess = session(dir.path(), 16 * 1024 * 1024, "atomic");
        let out = sess.prefill(&teacher, &ids, 32);
        assert_eq!(out.covered_len, 0);
        assert!(tmp.exists());
        let mut cold = session(dir.path(), 16 * 1024 * 1024, "atomic");
        let mut probe = ids.clone();
        probe.push(9);
        assert_eq!(cold.prefill(&teacher, &probe, 32).covered_len, ids.len());
    }

    #[test]
    fn restored_kv_is_byte_exact_against_a_fresh_prefill() {
        let teacher = tiny_llama_teacher();
        let dir = TempDir::new("bytes");
        let ids = prompt(14, 61);

        let mut sess = session(dir.path(), 16 * 1024 * 1024, "bytes");
        let first = sess.prefill(&teacher, &ids, 64);

        // Cold restore from disk: compare the restored K/V rows before running
        // the extension.
        let mut cold = session(dir.path(), 16 * 1024 * 1024, "bytes");
        let mut probe = ids.clone();
        probe.push(7);
        let hit = cold.lookup(&probe).expect("disk hit");
        assert_eq!(hit.covered_len, ids.len());
        let restored = hit.entry.restore(&teacher, 64, ids.len()).unwrap();
        assert_eq!(restored.len, first.cache.len);
        for (idx, (a, b)) in restored
            .layer_k()
            .iter()
            .zip(first.cache.layer_k())
            .enumerate()
        {
            let dim = teacher.model().layers[idx].attn.kv_dim;
            let used = restored.len * dim;
            assert_eq!(&a[..used], &b[..used], "layer {idx} K differs");
            assert_eq!(
                &restored.layer_v()[idx][..used],
                &first.cache.layer_v()[idx][..used],
                "layer {idx} V differs"
            );
        }

        // And the logits after restoring + extending match a fresh full run.
        let warm = sess.prefill(&teacher, &probe, 64);
        let mut fresh = teacher.new_kv_cache(64);
        let reference = teacher.forward_cached(&probe, &mut fresh);
        let diff = max_abs_diff(&warm.logits, &reference);
        assert!(diff <= 1e-4, "restore changed logits: {diff:e}");
    }
}
