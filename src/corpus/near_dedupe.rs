//! MinHash + LSH near-duplicate detection.
//!
//! A document is reduced to the set of its word shingles (byte shingles when
//! it is too short for word shingles), hashed into a MinHash signature with
//! one minimum per permutation, and indexed by LSH bands. A document whose
//! signature lands in an occupied bucket of any band is a near-duplicate of an
//! earlier document. Everything is seeded from the plan seed, so two builds
//! make the same decision for the same document order.

use std::collections::HashSet;

/// Near-dedupe settings, resolved from the plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MinHashConfig {
    pub shingle_size: usize,
    pub bands: usize,
    pub rows: usize,
    pub seed: u64,
}

/// A deterministic MinHash signature over word (or byte) shingles.
#[derive(Debug, Clone)]
pub struct MinHash {
    seeds: Vec<u64>,
    shingle_size: usize,
}

impl MinHash {
    pub fn new(config: MinHashConfig) -> Self {
        let permutations = config.bands.saturating_mul(config.rows).max(1);
        let mut state = config.seed;
        let mut seeds = Vec::with_capacity(permutations);
        for _ in 0..permutations {
            state = state.wrapping_add(GOLDEN);
            seeds.push(mix64(state));
        }
        Self {
            seeds,
            shingle_size: config.shingle_size.max(1),
        }
    }

    /// One minimum per permutation. An empty document has no shingles and
    /// keeps the `u64::MAX` sentinel for every slot; the builder drops empty
    /// documents before this stage.
    pub fn signature(&self, text: &str) -> Vec<u64> {
        let shingles = self.shingle_hashes(text);
        let mut signature = vec![u64::MAX; self.seeds.len()];
        for shingle in shingles {
            for (slot, seed) in signature.iter_mut().zip(&self.seeds) {
                let candidate = mix64(shingle ^ *seed);
                if candidate < *slot {
                    *slot = candidate;
                }
            }
        }
        signature
    }

    fn shingle_hashes(&self, text: &str) -> Vec<u64> {
        let words: Vec<u64> = text
            .split_whitespace()
            .map(|word| fnv1a(word.as_bytes()))
            .collect();
        if words.len() >= self.shingle_size {
            return words
                .windows(self.shingle_size)
                .map(|window| {
                    let mut hash = FNV_OFFSET;
                    for word in window {
                        hash = (hash ^ *word).wrapping_mul(FNV_PRIME);
                    }
                    hash
                })
                .collect();
        }
        // Too few words: fall back to byte shingles so a short document still
        // gets a signature.
        let bytes = text.as_bytes();
        if bytes.is_empty() {
            return Vec::new();
        }
        if bytes.len() < self.shingle_size {
            return vec![fnv1a(bytes)];
        }
        bytes.windows(self.shingle_size).map(fnv1a).collect()
    }
}

/// LSH band index over MinHash signatures: `bands` buckets of `rows` values.
#[derive(Debug, Clone)]
pub struct LshIndex {
    bands: usize,
    rows: usize,
    buckets: HashSet<(usize, u64)>,
}

impl LshIndex {
    pub fn new(bands: usize, rows: usize) -> Self {
        Self {
            bands,
            rows,
            buckets: HashSet::new(),
        }
    }

    /// Insert a signature unless one of its bands already matches. Returns
    /// true when the document is new (and was inserted).
    pub fn insert(&mut self, signature: &[u64]) -> bool {
        let keys = self.band_keys(signature);
        if keys.iter().any(|key| self.buckets.contains(key)) {
            return false;
        }
        self.buckets.extend(keys);
        true
    }

    fn band_keys(&self, signature: &[u64]) -> Vec<(usize, u64)> {
        (0..self.bands)
            .filter_map(|band| {
                let rows = signature.get(band * self.rows..(band + 1) * self.rows)?;
                Some((band, hash_values(rows)))
            })
            .collect()
    }
}

/// MinHash + LSH: decides whether a document is a near-duplicate of an earlier
/// one and keeps only the first occurrence.
#[derive(Debug, Clone)]
pub struct NearDedupe {
    minhash: MinHash,
    index: LshIndex,
}

impl NearDedupe {
    pub fn new(config: MinHashConfig) -> Self {
        Self {
            minhash: MinHash::new(config),
            index: LshIndex::new(config.bands, config.rows),
        }
    }

    /// True when `text` is new and was added to the index; false when it is a
    /// near-duplicate of a document inserted earlier.
    pub fn insert(&mut self, text: &str) -> bool {
        let signature = self.minhash.signature(text);
        self.index.insert(&signature)
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET;
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn hash_values(values: &[u64]) -> u64 {
    let mut hash = FNV_OFFSET;
    for value in values {
        for byte in value.to_le_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    }
    hash
}

/// splitmix64 finalizer: cheap avalanche, no table, no dependency.
fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(seed: u64) -> MinHashConfig {
        MinHashConfig {
            shingle_size: 5,
            bands: 16,
            rows: 4,
            seed,
        }
    }

    fn long_text(tag: &str) -> String {
        (0..200)
            .map(|index| format!("{tag}{index}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn identical_documents_are_deduped() {
        let mut dedupe = NearDedupe::new(config(42));
        let text = long_text("word");
        assert!(dedupe.insert(&text), "first occurrence is kept");
        assert!(!dedupe.insert(&text), "second occurrence is dropped");
    }

    #[test]
    fn one_word_changed_is_still_a_near_duplicate() {
        let mut dedupe = NearDedupe::new(config(42));
        let original = long_text("word");
        let changed = original.replace("word7 ", "different ");
        assert_ne!(original, changed);
        assert!(dedupe.insert(&original));
        assert!(!dedupe.insert(&changed));
    }

    #[test]
    fn clearly_distinct_documents_are_kept() {
        let mut dedupe = NearDedupe::new(config(42));
        assert!(dedupe.insert(&long_text("alpha")));
        assert!(dedupe.insert(&long_text("beta")));
    }

    #[test]
    fn short_documents_fall_back_to_byte_shingles() {
        let mut dedupe = NearDedupe::new(config(42));
        assert!(dedupe.insert("tiny doc"));
        assert!(!dedupe.insert("tiny doc"), "identical short docs match");
    }

    #[test]
    fn same_seed_is_deterministic() {
        let text = long_text("word");
        let first = MinHash::new(config(7)).signature(&text);
        let second = MinHash::new(config(7)).signature(&text);
        assert_eq!(first, second);
        assert_eq!(first.len(), 64, "16 bands x 4 rows");
    }
}
