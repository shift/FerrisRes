//! One stable KV-cache abstraction for every inference backend.
//!
//! [`CachedKv`] is the interface the decode loop consumes. `dense` and `basic`
//! store f32 contiguously and can answer [`CachedKv::keys`] /
//! [`CachedKv::values`] with a zero-copy slice. Compressed backends
//! (`turboquant`, `recurrent`) dequantise through [`CachedKv::get_range`].
//!
//! This module also owns the `--kv-cache` / `--engine` selection types so the
//! CLI and the scorecard agree on one classification. Every candidate from the
//! ADR is represented here, including the ones that cannot back exact causal
//! decode: those return [`KvCacheError`] at construction instead of pretending
//! to work.
//!
//! See `docs/adr-pluggable-engine.md` and `docs/engine-scorecard.md`.

use crate::inference::compressed_kv::{BasicKVCache, KVCacheBackend};
use crate::inference::recurrent_kv::RecurrentKVCache;
use crate::inference::turboquant_kv::TurboQuantKVCache;
use clap::ValueEnum;

/// Default TurboQuant group size, matching the existing cache implementation.
pub const TURBOQUANT_GROUP_SIZE: usize = 128;

/// Position-indexed key/value store used by the incremental decode loop.
///
/// `append` writes one or more new positions for `layer` **at the end of that
/// layer's buffer**. Layers may be appended in any order within a token step;
/// `len` only has to be correct once every layer for the step has been
/// appended. Callers that need the total after a partial step should use the
/// explicit `end` position they are computing.
pub trait CachedKv {
    /// Append `k`/`v` (`n * kv_dim(layer)` values each) at the end of the layer.
    fn append(&mut self, layer: usize, k: &[f32], v: &[f32]);

    /// Zero-copy K slice when the backend stores f32 contiguously.
    fn keys(&self, layer: usize) -> Option<&[f32]>;

    /// Zero-copy V slice when the backend stores f32 contiguously.
    fn values(&self, layer: usize) -> Option<&[f32]>;

    /// Dequantising fallback: `[start, end)` × `kv_dim(layer)`.
    fn get_range(&self, layer: usize, start: usize, end: usize) -> (Vec<f32>, Vec<f32>);

    /// Allocation-free fallback used by the hot loop. The default writes
    /// through [`CachedKv::get_range`]; compressed backends override this to
    /// dequantise directly into the caller's buffers.
    fn copy_range_into(
        &self,
        layer: usize,
        start: usize,
        end: usize,
        k: &mut [f32],
        v: &mut [f32],
    ) {
        let (kk, vv) = self.get_range(layer, start, end);
        k.copy_from_slice(&kk);
        v.copy_from_slice(&vv);
    }

    /// Current sequence length (number of positions stored).
    fn len(&self) -> usize;

    /// Maximum number of positions the cache can hold.
    fn capacity(&self) -> usize;

    /// KV dimension per position for a layer.
    fn kv_dim(&self, layer: usize) -> usize;

    /// Drop every stored position.
    fn reset(&mut self);

    /// Truncate every layer to `len` positions.
    ///
    /// Speculative decoding appends a draft block, then rolls back to the
    /// accepted prefix. Backends that cannot rewind exactly (recurrent
    /// summaries, non-position caches) refuse instead of returning a
    /// different sequence.
    fn truncate(&mut self, _len: usize) -> Result<(), KvCacheError> {
        Err(KvCacheError(
            "this KV backend cannot truncate to an accepted speculative prefix".into(),
        ))
    }

    /// Total bytes held by the cache (approximate for compressed backends).
    fn memory_bytes(&self) -> usize;
}

/// How a backend relates to the dense reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheStatus {
    /// Bit-identical to `dense`.
    Exact,
    /// Runs the same decode loop but changes the numerics.
    Approximate(&'static str),
    /// Cannot represent exact causal KV at all (construction fails).
    Unsupported(&'static str),
}

/// A KV-cache candidate exposed on the CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum KvCacheKind {
    /// Dense f32, zero-copy (reference).
    Dense,
    /// Uncompressed f32 with a separate storage layout.
    Basic,
    /// 3-bit TurboQuant per group (lossy).
    Turboquant,
    /// Recent-window TurboQuant plus block summaries (lossy; summaries are not
    /// consumed by the standard attention loop).
    Recurrent,
    /// 2-D convex-hull index. Not a K/V store.
    #[value(name = "hull")]
    Hull,
    /// GPU-only two-phase cache. Not reachable from the CPU decode loop.
    #[value(name = "two_phase")]
    TwoPhase,
    /// Paged-attention block allocator metadata. Not a K/V store.
    Paged,
}

impl KvCacheKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Basic => "basic",
            Self::Turboquant => "turboquant",
            Self::Recurrent => "recurrent",
            Self::Hull => "hull",
            Self::TwoPhase => "two_phase",
            Self::Paged => "paged",
        }
    }

    /// Whether f32 prefix snapshots can be re-inserted through this backend.
    ///
    /// `recurrent` has no exact position semantics once eviction runs and the
    /// others do not store per-position K/V, so they refuse `--prefix-cache`.
    pub fn supports_prefix_cache(self) -> bool {
        matches!(self, Self::Dense | Self::Basic | Self::Turboquant)
    }

    pub fn status(self) -> KvCacheStatus {
        match self {
            Self::Dense => KvCacheStatus::Exact,
            Self::Basic => KvCacheStatus::Exact,
            Self::Turboquant => KvCacheStatus::Approximate(
                "3-bit per-group quantisation; bounded logit divergence, gated by the scorecard",
            ),
            Self::Recurrent => KvCacheStatus::Approximate(
                "recent-window 3-bit KV; older positions are summarised and not visible to \
                 standard causal attention",
            ),
            Self::Hull => KvCacheStatus::Unsupported(
                "HullKVCache stores projected 2-D hull points, not per-position K/V vectors",
            ),
            Self::TwoPhase => KvCacheStatus::Unsupported(
                "two_phase::KVCache owns GPU-only wgpu buffers; there is no CPU K/V view",
            ),
            Self::Paged => KvCacheStatus::Unsupported(
                "BlockAllocator manages block metadata only; it stores no K/V values",
            ),
        }
    }

    /// Whether `--engine auto` is allowed to pick this backend.
    pub fn auto_selectable(self) -> bool {
        matches!(self.status(), KvCacheStatus::Exact)
    }
}

/// Runtime preset. Phase 1 only spans the `--kv-cache` axis; the remaining
/// axes are documented in the ADR and land in later phases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum EnginePreset {
    /// Exact default; never selects a lossy backend.
    Auto,
    /// Agentic loops: exact KV until the scorecard says otherwise.
    Agentic,
    /// Throughput preset: exact KV until the scorecard says otherwise.
    Speed,
    /// Memory pressure: the one lossy drop-in (TurboQuant 3-bit).
    Memory,
}

impl EnginePreset {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Agentic => "agentic",
            Self::Speed => "speed",
            Self::Memory => "memory",
        }
    }
}

/// Resolved KV selection: the explicit `--kv-cache` wins over the preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineConfig {
    pub kv_cache: KvCacheKind,
    pub kv_cache_from_flag: bool,
}

impl EngineConfig {
    /// Resolve the preset and optional explicit flag.
    ///
    /// `auto` resolves to `dense`; lossy backends are only reachable when the
    /// user asks for them explicitly (`--kv-cache turboquant`) or picks the
    /// `memory` preset.
    pub fn resolve(preset: EnginePreset, explicit: Option<KvCacheKind>) -> Self {
        if let Some(kind) = explicit {
            return Self {
                kv_cache: kind,
                kv_cache_from_flag: true,
            };
        }
        let kv_cache = match preset {
            EnginePreset::Auto | EnginePreset::Agentic | EnginePreset::Speed => KvCacheKind::Dense,
            EnginePreset::Memory => KvCacheKind::Turboquant,
        };
        Self {
            kv_cache,
            kv_cache_from_flag: false,
        }
    }
}

/// The student model's own cache is not a `--kv-cache` value: it carries
/// per-layer K/V plus block/visit state for `CpuBlockAttnResModel`, not a
/// teacher position-indexed f32 store.
pub const STUDENT_PATH_ONLY: &str =
    "student_kv_cache::ModelKVCache is the student decode path's cache; it carries \
     block/visit state and is not a teacher position-indexed KV store";

/// Classification of every ADR candidate, including the student-only path that
/// is deliberately absent from the `--kv-cache` CLI values.
pub fn candidate_matrix() -> [(&'static str, KvCacheStatus); 8] {
    [
        (KvCacheKind::Dense.as_str(), KvCacheKind::Dense.status()),
        (KvCacheKind::Basic.as_str(), KvCacheKind::Basic.status()),
        (
            KvCacheKind::Turboquant.as_str(),
            KvCacheKind::Turboquant.status(),
        ),
        (
            KvCacheKind::Recurrent.as_str(),
            KvCacheKind::Recurrent.status(),
        ),
        (KvCacheKind::Hull.as_str(), KvCacheKind::Hull.status()),
        (
            KvCacheKind::TwoPhase.as_str(),
            KvCacheKind::TwoPhase.status(),
        ),
        (KvCacheKind::Paged.as_str(), KvCacheKind::Paged.status()),
        ("student", KvCacheStatus::Unsupported(STUDENT_PATH_ONLY)),
    ]
}

/// Refuse `--prefix-cache` for a backend that cannot re-insert f32 snapshots.
///
/// `recurrent` loses exact position semantics once eviction runs; `hull`,
/// `two_phase` and `paged` do not store position-indexed K/V at all.
pub fn ensure_prefix_supported(kind: KvCacheKind) -> Result<(), KvCacheError> {
    if kind.supports_prefix_cache() {
        return Ok(());
    }
    Err(KvCacheError(format!(
        "--prefix-cache is not supported with --kv-cache {}: prefix snapshots are \
         position-indexed f32 K/V and this backend cannot re-insert them exactly",
        kind.as_str()
    )))
}

/// Error returned when a candidate cannot back exact decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvCacheError(pub String);

impl std::fmt::Display for KvCacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for KvCacheError {}

fn unsupported(kind: KvCacheKind, reason: &str) -> KvCacheError {
    KvCacheError(format!(
        "unsupported for exact decode: {} ({})",
        reason,
        kind.as_str()
    ))
}

/// Build a backend for a model whose layers all share `kv_dim`.
///
/// `dense` is constructed by the caller because it needs per-layer dimensions;
/// every other candidate is uniform here. Unsupported candidates fail loudly.
pub fn build_uniform(
    kind: KvCacheKind,
    num_layers: usize,
    kv_dim: usize,
    capacity: usize,
) -> Result<Box<dyn CachedKv>, KvCacheError> {
    match kind {
        KvCacheKind::Basic => Ok(Box::new(BasicKVCache::new(num_layers, kv_dim))),
        KvCacheKind::Turboquant => Ok(Box::new(TurboQuantKVCache::new(
            num_layers,
            kv_dim,
            capacity,
            TURBOQUANT_GROUP_SIZE,
        ))),
        KvCacheKind::Recurrent => Ok(Box::new(RecurrentKVCache::new(
            num_layers,
            kv_dim,
            kv_dim,
            capacity,
            1,
            Vec::new(),
        ))),
        KvCacheKind::Hull => Err(unsupported(
            kind,
            "HullKVCache keeps projected 2-D hull points, not per-position K/V",
        )),
        KvCacheKind::TwoPhase => Err(unsupported(
            kind,
            "two_phase::KVCache owns wgpu GPU buffers and has no CPU K/V view",
        )),
        KvCacheKind::Paged => Err(unsupported(
            kind,
            "paged_attention::BlockAllocator is an attention-layer building block that stores \
             block metadata, not K/V values",
        )),
        KvCacheKind::Dense => Err(KvCacheError(
            "dense is constructed by ModelTeacher::new_kv_cache_backend".into(),
        )),
    }
}

// ---------------------------------------------------------------------------
// Exact f32 adapter: BasicKVCache
// ---------------------------------------------------------------------------

impl CachedKv for BasicKVCache {
    fn append(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        let kv_dim = KVCacheBackend::kv_dim(self);
        assert_eq!(k.len(), v.len(), "K/V append length mismatch");
        assert_eq!(k.len() % kv_dim.max(1), 0, "append is not a whole position");
        for (kc, vc) in k.chunks(kv_dim).zip(v.chunks(kv_dim)) {
            KVCacheBackend::append(self, layer, kc, vc);
        }
    }

    fn keys(&self, layer: usize) -> Option<&[f32]> {
        Some(self.layer_keys(layer))
    }

    fn values(&self, layer: usize) -> Option<&[f32]> {
        Some(self.layer_values(layer))
    }

    fn get_range(&self, layer: usize, start: usize, end: usize) -> (Vec<f32>, Vec<f32>) {
        KVCacheBackend::get_range(self, layer, start, end)
    }

    fn len(&self) -> usize {
        KVCacheBackend::len(self)
    }

    fn capacity(&self) -> usize {
        // BasicKVCache grows on demand; there is no fixed capacity.
        usize::MAX
    }

    fn kv_dim(&self, _layer: usize) -> usize {
        KVCacheBackend::kv_dim(self)
    }

    fn reset(&mut self) {
        KVCacheBackend::reset(self)
    }

    fn truncate(&mut self, len: usize) -> Result<(), KvCacheError> {
        BasicKVCache::truncate(self, len);
        Ok(())
    }

    fn memory_bytes(&self) -> usize {
        KVCacheBackend::memory_bytes(self)
    }
}

// ---------------------------------------------------------------------------
// Lossy adapter: TurboQuantKVCache
// ---------------------------------------------------------------------------

impl CachedKv for TurboQuantKVCache {
    fn append(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        let kv_dim = self.kv_dim;
        assert_eq!(k.len(), v.len(), "K/V append length mismatch");
        assert_eq!(k.len() % kv_dim.max(1), 0, "append is not a whole position");
        for (kc, vc) in k.chunks(kv_dim).zip(v.chunks(kv_dim)) {
            TurboQuantKVCache::append(self, layer, kc, vc);
        }
    }

    fn keys(&self, _layer: usize) -> Option<&[f32]> {
        None
    }

    fn values(&self, _layer: usize) -> Option<&[f32]> {
        None
    }

    fn get_range(&self, layer: usize, start: usize, end: usize) -> (Vec<f32>, Vec<f32>) {
        TurboQuantKVCache::get_range(self, layer, start, end)
    }

    fn copy_range_into(
        &self,
        layer: usize,
        start: usize,
        end: usize,
        k: &mut [f32],
        v: &mut [f32],
    ) {
        let kv_dim = self.kv_dim;
        let range_len = end.saturating_sub(start);
        assert!(k.len() >= range_len * kv_dim);
        assert!(v.len() >= range_len * kv_dim);
        let group_size = self.group_size;
        for (i, pos) in (start..end).enumerate() {
            if pos >= self.k_cache[layer].len() {
                continue;
            }
            let k_codes =
                crate::inference::turboquant_kv::unpack_3bit(&self.k_cache[layer][pos], kv_dim);
            let v_codes =
                crate::inference::turboquant_kv::unpack_3bit(&self.v_cache[layer][pos], kv_dim);
            dequantize_into(
                &k_codes,
                &self.k_scales[layer][pos],
                group_size,
                &mut k[i * kv_dim..(i + 1) * kv_dim],
            );
            dequantize_into(
                &v_codes,
                &self.v_scales[layer][pos],
                group_size,
                &mut v[i * kv_dim..(i + 1) * kv_dim],
            );
        }
    }

    fn len(&self) -> usize {
        self.current_len
    }

    fn capacity(&self) -> usize {
        self.max_seq_len
    }

    fn kv_dim(&self, _layer: usize) -> usize {
        self.kv_dim
    }

    fn reset(&mut self) {
        TurboQuantKVCache::reset(self)
    }

    fn truncate(&mut self, len: usize) -> Result<(), KvCacheError> {
        TurboQuantKVCache::truncate_to(self, len);
        Ok(())
    }

    fn memory_bytes(&self) -> usize {
        TurboQuantKVCache::memory_bytes(self)
    }
}

// ---------------------------------------------------------------------------
// Lossy adapter: RecurrentKVCache
// ---------------------------------------------------------------------------

impl CachedKv for RecurrentKVCache {
    fn append(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        let kv_dim = self.recent_kv.kv_dim;
        assert_eq!(k.len(), v.len(), "K/V append length mismatch");
        assert_eq!(k.len() % kv_dim.max(1), 0, "append is not a whole position");
        for (kc, vc) in k.chunks(kv_dim).zip(v.chunks(kv_dim)) {
            RecurrentKVCache::append(self, layer, kc, vc);
        }
    }

    fn keys(&self, _layer: usize) -> Option<&[f32]> {
        None
    }

    fn values(&self, _layer: usize) -> Option<&[f32]> {
        None
    }

    fn get_range(&self, layer: usize, start: usize, end: usize) -> (Vec<f32>, Vec<f32>) {
        self.get_recent(layer, start, end)
    }

    fn copy_range_into(
        &self,
        layer: usize,
        start: usize,
        end: usize,
        k: &mut [f32],
        v: &mut [f32],
    ) {
        self.recent_kv.copy_range_into(layer, start, end, k, v)
    }

    fn len(&self) -> usize {
        self.recent_len()
    }

    fn capacity(&self) -> usize {
        self.window_size
    }

    fn kv_dim(&self, _layer: usize) -> usize {
        self.recent_kv.kv_dim
    }

    fn reset(&mut self) {
        RecurrentKVCache::reset(self)
    }

    fn memory_bytes(&self) -> usize {
        RecurrentKVCache::memory_bytes(self)
    }
}

/// Dequantise one layer-position's codes into `dst` without allocating.
fn dequantize_into(codes: &[u8], scales: &[[f32; 2]], group_size: usize, dst: &mut [f32]) {
    let num_groups = scales.len();
    for g in 0..num_groups {
        let start = g * group_size;
        let end = (start + group_size).min(dst.len());
        let [min_val, max_val] = scales[g];
        let step = if max_val == min_val {
            0.0
        } else {
            (max_val - min_val) / 7.0
        };
        for (i, &code) in codes[start..end].iter().enumerate() {
            dst[start + i] = min_val + code as f32 * step;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn backend(kind: KvCacheKind) -> Box<dyn CachedKv> {
        build_uniform(kind, 2, 4, 16).expect("construct")
    }

    fn roundtrip(kind: KvCacheKind) {
        let mut cache = backend(kind);
        assert_eq!(cache.len(), 0);
        let k0 = [1.0, 2.0, 3.0, 4.0];
        let v0 = [5.0, 6.0, 7.0, 8.0];
        let k1 = [10.0, 11.0, 12.0, 13.0];
        let v1 = [14.0, 15.0, 16.0, 17.0];
        cache.append(0, &k0, &v0);
        cache.append(1, &k0, &v0);
        cache.append(0, &k1, &v1);
        cache.append(1, &k1, &v1);
        assert_eq!(cache.len(), 2);
        let (k, v) = cache.get_range(0, 0, 2);
        assert_eq!(k.len(), 8);
        assert_eq!(v.len(), 8);
        let (k, v) = cache.get_range(1, 1, 2);
        assert_eq!(k.len(), 4);
        assert_eq!(v.len(), 4);
        let (all_k, all_v) = cache.get_range(0, 0, 2);
        let mut kc = vec![0.0f32; 8];
        let mut vc = vec![0.0f32; 8];
        cache.copy_range_into(0, 0, 2, &mut kc, &mut vc);
        assert_eq!(kc, all_k);
        assert_eq!(vc, all_v);
        if let Some(slice) = cache.keys(0) {
            assert!(slice.len() >= 8);
        }
        cache.reset();
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn basic_roundtrip() {
        roundtrip(KvCacheKind::Basic);
    }

    #[test]
    fn turboquant_roundtrip() {
        roundtrip(KvCacheKind::Turboquant);
    }

    #[test]
    fn recurrent_roundtrip() {
        roundtrip(KvCacheKind::Recurrent);
    }

    #[test]
    fn unsupported_candidates_fail_loudly() {
        for kind in [KvCacheKind::Hull, KvCacheKind::TwoPhase, KvCacheKind::Paged] {
            let err = match build_uniform(kind, 2, 4, 16) {
                Ok(_) => panic!("{kind:?} unexpectedly built"),
                Err(err) => err,
            };
            assert!(
                err.to_string().contains("unsupported for exact decode"),
                "{kind:?}: {err}"
            );
        }
    }

    #[test]
    fn speculative_rollback_truncates_exact_backends() {
        for kind in [KvCacheKind::Basic, KvCacheKind::Turboquant] {
            let mut cache = backend(kind);
            for i in 0..4usize {
                let k = [i as f32, 1.0, 2.0, 3.0];
                let v = [i as f32, 4.0, 5.0, 6.0];
                cache.append(0, &k, &v);
                cache.append(1, &k, &v);
            }
            assert_eq!(cache.len(), 4, "{kind:?}");
            cache.truncate(2).expect("exact backend must roll back");
            assert_eq!(cache.len(), 2, "{kind:?}");
            let (k, _) = cache.get_range(0, 0, 2);
            assert_eq!(k.len(), 8, "{kind:?}");
            // The accepted prefix must survive; only the tail is dropped.
            if kind == KvCacheKind::Basic {
                assert!((k[4] - 1.0).abs() < 1e-5, "{kind:?}: {k:?}");
            }
        }
    }

    #[test]
    fn auto_never_selects_lossy() {
        for preset in [
            EnginePreset::Auto,
            EnginePreset::Agentic,
            EnginePreset::Speed,
        ] {
            let cfg = EngineConfig::resolve(preset, None);
            assert!(cfg.kv_cache.auto_selectable());
            assert_eq!(cfg.kv_cache, KvCacheKind::Dense);
        }
        let cfg = EngineConfig::resolve(EnginePreset::Auto, None);
        assert!(matches!(cfg.kv_cache.status(), KvCacheStatus::Exact));
    }

    #[test]
    fn explicit_flag_wins_over_preset() {
        let cfg = EngineConfig::resolve(EnginePreset::Memory, Some(KvCacheKind::Dense));
        assert_eq!(cfg.kv_cache, KvCacheKind::Dense);
        assert!(cfg.kv_cache_from_flag);
        let cfg = EngineConfig::resolve(EnginePreset::Auto, Some(KvCacheKind::Turboquant));
        assert_eq!(cfg.kv_cache, KvCacheKind::Turboquant);
        assert!(cfg.kv_cache_from_flag);
    }

    #[test]
    fn every_candidate_is_classified_including_student() {
        let matrix = candidate_matrix();
        assert_eq!(matrix.len(), 8);
        for (name, status) in matrix {
            match name {
                "student" => assert!(matches!(status, KvCacheStatus::Unsupported(_))),
                _ => assert_ne!(name, ""),
            }
        }
    }

    #[test]
    fn prefix_compatibility() {
        assert!(KvCacheKind::Dense.supports_prefix_cache());
        assert!(KvCacheKind::Basic.supports_prefix_cache());
        assert!(KvCacheKind::Turboquant.supports_prefix_cache());
        for kind in [
            KvCacheKind::Recurrent,
            KvCacheKind::Hull,
            KvCacheKind::TwoPhase,
            KvCacheKind::Paged,
        ] {
            assert!(!kind.supports_prefix_cache(), "{kind:?}");
            let err = ensure_prefix_supported(kind).expect_err("must refuse");
            assert!(err.to_string().contains("--prefix-cache"));
        }
        for kind in [
            KvCacheKind::Dense,
            KvCacheKind::Basic,
            KvCacheKind::Turboquant,
        ] {
            assert!(ensure_prefix_supported(kind).is_ok(), "{kind:?}");
        }
    }
}
