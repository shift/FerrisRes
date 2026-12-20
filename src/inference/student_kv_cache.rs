//! KV cache for CpuBlockAttnResModel inference.
//!
//! Enables O(1) per-token generation instead of O(n) by caching K/V projections
//! from previous positions. On the test machine (Skylake, 32GB):
//!   - Without cache: 217s for seq=42 tokens
//!   - With cache:    ~42s for seq=42 tokens (only new token computed)
//!
//! Handles:
//!   - Per-layer K/V caching
//!   - KV-shared layers (later layers reuse earlier layers' K/V)
//!   - PLE per-layer inputs
//!   - Inter-block attention block representations
//!   - RoPE position tracking

/// KV cache for a single transformer layer.
#[derive(Debug, Clone)]
pub struct LayerKVCache {
    /// Cached K projections: [max_seq × kv_dim].
    /// Grows as new tokens are appended.
    pub k: Vec<f32>,
    /// Cached V projections: [max_seq × kv_dim].
    pub v: Vec<f32>,
    /// Number of cached positions.
    pub len: usize,
    /// Hidden dim for this layer.
    pub hidden_dim: usize,
    /// KV dim for this layer (num_kv_heads × head_dim).
    pub kv_dim: usize,
}

impl LayerKVCache {
    pub fn new(hidden_dim: usize, kv_dim: usize) -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            len: 0,
            hidden_dim,
            kv_dim,
        }
    }

    /// Pre-allocate for a known sequence length.
    pub fn with_capacity(seq_len: usize, kv_dim: usize, hidden_dim: usize) -> Self {
        Self {
            k: vec![0.0f32; seq_len * kv_dim],
            v: vec![0.0f32; seq_len * kv_dim],
            len: 0,
            hidden_dim,
            kv_dim,
        }
    }

    /// Append K/V for one token position.
    pub fn append(&mut self, k: &[f32], v: &[f32]) {
        let kv_dim = self.kv_dim;
        if self.k.len() < (self.len + 1) * kv_dim {
            self.k.extend_from_slice(k);
            self.v.extend_from_slice(v);
        } else {
            let offset = self.len * kv_dim;
            self.k[offset..offset + kv_dim].copy_from_slice(k);
            self.v[offset..offset + kv_dim].copy_from_slice(v);
        }
        self.len += 1;
    }

    /// Append K/V for multiple token positions (prefill).
    pub fn append_batch(&mut self, k: &[f32], v: &[f32], seq: usize) {
        let kv_dim = self.kv_dim;
        let total = seq * kv_dim;
        if self.k.len() < (self.len + seq) * kv_dim {
            self.k.resize((self.len + seq) * kv_dim, 0.0);
            self.v.resize((self.len + seq) * kv_dim, 0.0);
        }
        let offset = self.len * kv_dim;
        self.k[offset..offset + total].copy_from_slice(k);
        self.v[offset..offset + total].copy_from_slice(v);
        self.len += seq;
    }

    /// Get cached K/V up to current position.
    pub fn get(&self) -> (&[f32], &[f32]) {
        let end = self.len * self.kv_dim;
        (&self.k[..end], &self.v[..end])
    }

    /// Overwrite ring slot `slot` and mark `valid` slots as readable.
    ///
    /// Used by the shared-KV local window: the buffer has at most `valid` rows,
    /// and a wrapped write replaces the oldest. Keys carry RoPE at their
    /// absolute position, so the row order inside the ring is irrelevant.
    pub fn write_ring_slot(&mut self, slot: usize, k: &[f32], v: &[f32], valid: usize) {
        let kv_dim = self.kv_dim;
        let need = (slot + 1).max(valid) * kv_dim;
        if self.k.len() < need {
            self.k.resize(need, 0.0);
            self.v.resize(need, 0.0);
        }
        let offset = slot * kv_dim;
        self.k[offset..offset + kv_dim].copy_from_slice(&k[..kv_dim]);
        self.v[offset..offset + kv_dim].copy_from_slice(&v[..kv_dim]);
        self.len = valid;
    }

    /// Number of cached positions.
    pub fn seq_len(&self) -> usize {
        self.len
    }

    /// Clear the cache.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Memory usage in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.k.capacity() * 4 + self.v.capacity() * 4
    }
}

/// Full model KV cache across all layers.
pub struct ModelKVCache {
    /// Per-layer caches.
    pub layers: Vec<LayerKVCache>,
    /// Causal running sums for inter-block attention, one snapshot per visit.
    ///
    /// `block_reps[v][0]` is the sum of the initial embeddings over every
    /// processed position after visits `0..=v` have run.
    /// `block_reps[v][i + 1]` is the sum over every processed position of all
    /// layer outputs in block `i` after visits `0..=v` have run. The causal
    /// mean for entry `e` at the current position is
    /// `block_reps[v][e] / (block_token_count * divisor)`, where `divisor` is 1
    /// for the embedding entry and `layers_per_block` for a block entry.
    ///
    /// Training and the reference forward are visit-major: a boundary in visit
    /// `v` sees only visits `0..=v` in its prefix. A single summed snapshot
    /// would let an earlier visit's boundary read a later visit's block output.
    /// See the module docs of [`crate::model::cpu_block_attn_res`] for the
    /// exact rule.
    pub block_reps: Vec<Vec<Vec<f32>>>,
    /// Number of positions processed so far (the prefix length used by the
    /// causal means above).
    pub block_token_count: usize,
    /// Shared KV mapping: layer_idx → source_layer_idx.
    /// For KV-shared layers, we point to the source layer's cache.
    pub shared_kv_sources: std::collections::HashMap<usize, usize>,
    /// PLE precomputed values for the full prefix.
    pub ple_prefix: Option<Vec<f32>>,
    /// Token IDs that have been processed (for PLE computation).
    pub cached_token_ids: Vec<u32>,
    /// Per-position adaptive-depth state when the cached loop ran with
    /// halting enabled. `None` keeps the fixed-depth path unchanged.
    pub halting: Option<crate::model::halting::CachedHaltingState>,
    /// Visit count a uniform-blend prefill ran, when the request asked for the
    /// blended fixed-depth readout (`forward_prefill_uniform_blend`). Decode
    /// must run the same number of visits or the cached KV layout and the
    /// readout disagree, so it reads this rather than trusting its caller. A
    /// plain or halting prefill sets it to `None`.
    pub blend_visits: Option<usize>,
    /// Hidden dim.
    pub hidden_dim: usize,
    /// Number of layers.
    pub num_layers: usize,
    /// PLE dim.
    pub ple_dim: usize,
    /// Block config.
    pub layers_per_block: usize,
}

impl ModelKVCache {
    pub fn new(
        num_layers: usize,
        hidden_dim: usize,
        kv_dims: &[usize],
        layers_per_block: usize,
        ple_dim: usize,
    ) -> Self {
        let layers = kv_dims
            .iter()
            .map(|&kv_dim| LayerKVCache::new(hidden_dim, kv_dim))
            .collect();

        Self {
            layers,
            block_reps: Vec::new(),
            block_token_count: 0,
            shared_kv_sources: std::collections::HashMap::new(),
            ple_prefix: None,
            cached_token_ids: Vec::new(),
            halting: None,
            blend_visits: None,
            hidden_dim,
            num_layers,
            ple_dim,
            layers_per_block,
        }
    }

    /// Memory usage across all layers.
    pub fn total_memory_bytes(&self) -> usize {
        let kv_mem: usize = self.layers.iter().map(|l| l.memory_bytes()).sum();
        let block_mem: usize = self
            .block_reps
            .iter()
            .map(|visit| visit.iter().map(|b| b.len() * 4).sum::<usize>())
            .sum();
        let ple_mem = self.ple_prefix.as_ref().map_or(0, |p| p.len() * 4);
        let halting_mem = self.halting.as_ref().map_or(0, |state| {
            state.remaining.len() * 4
                + state.halted.len()
                + state.expected_visits.len() * 4
                + state.weights.iter().map(|row| row.len() * 4).sum::<usize>()
        });
        kv_mem + block_mem + ple_mem + halting_mem
    }

    /// Total cached sequence length (from layer 0).
    pub fn seq_len(&self) -> usize {
        self.layers.first().map_or(0, |l| l.seq_len())
    }

    /// Clear all caches.
    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
        self.block_reps.clear();
        self.block_token_count = 0;
        self.ple_prefix = None;
        self.cached_token_ids.clear();
        self.halting = None;
        self.blend_visits = None;
    }
}
