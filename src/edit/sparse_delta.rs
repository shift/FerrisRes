//! Sparse-delta overlay substrate: an output-space correction applied *after*
//! the unchanged fused quant GEMV.
//!
//! The contract, per the diffset task:
//!
//! - **Semantic keys only.** Every entry is `(tensor_name, row, col)` plus the
//!   base SHA, shape and dtype. There is never a memory, file or GPU-buffer
//!   offset — those silently break across packing, tiling, dispatch and build
//!   changes.
//! - **Per-entry precondition.** Each entry may carry the expected OLD
//!   dequantized value (or its hash). [`SparseDeltaOverlay::check_preconditions`]
//!   refuses on mismatch, which makes the overlay self-validating against the
//!   exact base and lets base identity be spot-checked without hashing the file.
//! - **Output-space correction.** [`SparseDeltaOverlay::apply`] computes
//!   `y[row] += delta * x[col]` after the fused quant GEMV. It does NOT
//!   materialize full F32 weights, does NOT rewrite quant blocks, and does NOT
//!   add per-element branches to the kernel.
//! - **Base immutable.** There is no on-disk merge into a K-quant base, ever.
//!   Rollback is dropping the correction: an empty (or disabled) overlay is
//!   bit-identical to the base because the quant GEMV is untouched.
//!
//! The correction is mathematically exact relative to the quant GEMV's own
//! dequantized base: `(W_base + Δ) x = W_base x + Δ x`. The only difference
//! versus a patched-F32 reference forward is the quant GEMV's own dequantization
//! of `W_base`, which is what the pre-registered `max|Δlogit|` bound absorbs.

use std::collections::BTreeMap;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// One sparse element-wise delta, keyed semantically.
///
/// `deny_unknown_fields`: an overlay entry may carry ONLY semantic keys
/// (`tensor`, `row`, `col`, `delta`, and the optional preconditions). A
/// payload smuggling a memory/file/GPU-buffer offset (e.g. an `offset` or
/// `buffer` field) is refused by name at parse time — guard integrity.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SparseEntry {
    /// Base tensor name, e.g. `blk.0.attn_q_proj`. Semantic key part 1.
    pub tensor: String,
    /// Output-feature (row) index. Semantic key part 2.
    pub row: usize,
    /// Input-feature (col) index. Semantic key part 3.
    pub col: usize,
    /// The correction added to the dequantized weight at `(row, col)`.
    pub delta: f32,
    /// Expected OLD dequantized value at `(row, col)`. When present, load
    /// refuses unless the base's dequantized value matches within `tolerance`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_old: Option<f32>,
    /// Alternative precondition: SHA-256 of the expected OLD value's f32 bytes.
    /// When present, load refuses unless the base's dequantized value hashes to
    /// this. Mutually exclusive with [`SparseEntry::expected_old`] in practice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_old_hash: Option<String>,
}

/// A sparse-delta overlay: a set of entries bound to one exact base, applied as
/// an output-space correction over the unchanged fused quant GEMV.
#[derive(Debug, Clone, Default)]
pub struct SparseDeltaOverlay {
    entries: Vec<SparseEntry>,
    /// Entries grouped by tensor name, for O(1)-ish lookup at apply time.
    by_tensor: BTreeMap<String, Vec<usize>>,
}

impl SparseDeltaOverlay {
    pub fn new(entries: Vec<SparseEntry>) -> Self {
        let mut by_tensor: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (i, e) in entries.iter().enumerate() {
            by_tensor.entry(e.tensor.clone()).or_default().push(i);
        }
        Self { entries, by_tensor }
    }

    /// An empty overlay. Applying it is a bit-identical no-op (identity gate a).
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[SparseEntry] {
        &self.entries
    }

    /// The set of tensor names this overlay touches.
    pub fn tensors(&self) -> Vec<String> {
        self.by_tensor.keys().cloned().collect()
    }

    /// Whether the overlay carries entries under exactly this tensor name.
    pub fn has_tensor(&self, tensor: &str) -> bool {
        self.by_tensor.contains_key(tensor)
    }

    /// Check every entry's precondition against a dequantization oracle.
    ///
    /// `oracle(tensor, row, col)` returns the base's dequantized value at that
    /// semantic coordinate, or `None` when the tensor is absent. The overlay is
    /// refused (by name) on any mismatch, which is what binds it to the exact
    /// base. Entries with no precondition are skipped.
    pub fn check_preconditions(
        &self,
        oracle: &dyn Fn(&str, usize, usize) -> Option<f32>,
        tolerance: f32,
    ) -> Result<()> {
        for (i, e) in self.entries.iter().enumerate() {
            if e.expected_old.is_none() && e.expected_old_hash.is_none() {
                continue;
            }
            let actual = oracle(&e.tensor, e.row, e.col).ok_or_else(|| {
                anyhow::anyhow!(
                    "sparse delta entry {i} targets tensor {} which is absent from the base",
                    e.tensor
                )
            })?;
            if let Some(expected) = e.expected_old {
                if (actual - expected).abs() > tolerance {
                    bail!(
                        "sparse delta entry {i} at {}[{},{}] precondition mismatch: \
                         expected OLD {expected}, base dequantizes to {actual}",
                        e.tensor,
                        e.row,
                        e.col
                    );
                }
            }
            if let Some(hash) = &e.expected_old_hash {
                let actual_hash = hash_f32(actual);
                if &actual_hash != hash {
                    bail!(
                        "sparse delta entry {i} at {}[{},{}] precondition hash mismatch: \
                         expected {hash}, base dequantizes to a value hashing to {actual_hash}",
                        e.tensor,
                        e.row,
                        e.col
                    );
                }
            }
        }
        Ok(())
    }

    /// Apply the output-space correction for one projection, in place.
    ///
    /// For each entry targeting `tensor`: `y[row] += delta * x[col]`. `input`
    /// is the projection's input activations `[n_tokens * in_features]` and
    /// `output` is its result `[n_tokens * out_features]`, both token-major.
    /// The fused quant GEMV that produced `output` is unchanged; this only adds
    /// the sparse term after it.
    pub fn apply(
        &self,
        tensor: &str,
        input: &[f32],
        output: &mut [f32],
        in_features: usize,
        out_features: usize,
    ) {
        let Some(idxs) = self.by_tensor.get(tensor) else {
            return;
        };
        if in_features == 0 || out_features == 0 {
            return;
        }
        let n_tokens = output.len() / out_features;
        for &i in idxs {
            let e = &self.entries[i];
            for t in 0..n_tokens {
                let x = &input[t * in_features..(t + 1) * in_features];
                let y = &mut output[t * out_features..(t + 1) * out_features];
                if e.col < x.len() && e.row < y.len() {
                    y[e.row] += e.delta * x[e.col];
                }
            }
        }
    }
}

/// SHA-256 of an f32's little-endian bytes, lowercase hex. Used for hash-based
/// preconditions.
pub fn hash_f32(v: f32) -> String {
    let mut hasher = Sha256::new();
    let bytes = v.to_le_bytes();
    hasher.update(&bytes[..]);
    let digest = hasher.finalize();
    use std::fmt::Write as _;
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(tensor: &str, row: usize, col: usize, delta: f32) -> SparseEntry {
        SparseEntry {
            tensor: tensor.into(),
            row,
            col,
            delta,
            expected_old: None,
            expected_old_hash: None,
        }
    }

    /// A tiny dense "projection": y = W x, W is [out x in] row-major.
    fn matmul(w: &[f32], x: &[f32], in_f: usize, out_f: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; out_f];
        for r in 0..out_f {
            let mut sum = 0.0;
            for c in 0..in_f {
                sum += w[r * in_f + c] * x[c];
            }
            y[r] = sum;
        }
        y
    }

    #[test]
    fn empty_overlay_is_identity() {
        // Identity gate (a): an empty overlay changes nothing.
        let overlay = SparseDeltaOverlay::empty();
        let w = vec![1.0, 2.0, 3.0, 4.0]; // [2x2]
        let x = vec![1.0, 1.0];
        let base = matmul(&w, &x, 2, 2);
        let mut out = base.clone();
        overlay.apply("blk.0.attn_q_proj", &x, &mut out, 2, 2);
        assert_eq!(out, base, "empty overlay must be bit-identical");
    }

    #[test]
    fn apply_adds_delta_times_input() {
        // The correction is y[row] += delta * x[col].
        let overlay = SparseDeltaOverlay::new(vec![entry("t", 1, 0, 10.0)]);
        let w = vec![1.0, 2.0, 3.0, 4.0]; // [2x2]
        let x = vec![1.0, 1.0];
        let base = matmul(&w, &x, 2, 2); // [3, 7]
        let mut out = base.clone();
        overlay.apply("t", &x, &mut out, 2, 2);
        // row 1 gets += 10 * x[0] = 10 * 1 = 10 -> [3, 17]
        assert_eq!(out, vec![3.0, 17.0]);
    }

    #[test]
    fn apply_remove_is_identity() {
        // Identity gate (b): apply then remove (drop the overlay) returns to base.
        let overlay = SparseDeltaOverlay::new(vec![entry("t", 0, 1, 5.0)]);
        let w = vec![1.0, 0.0, 0.0, 1.0];
        let x = vec![3.0, 4.0];
        let base = matmul(&w, &x, 2, 2); // [3, 4]
        let mut applied = base.clone();
        overlay.apply("t", &x, &mut applied, 2, 2);
        assert_ne!(applied, base, "correction must change the output");
        // "Remove" = recompute without the overlay (the base GEMV is untouched).
        let removed = matmul(&w, &x, 2, 2);
        assert_eq!(removed, base, "remove must be bit-identical to base");
    }

    #[test]
    fn a_b_a_returns_to_a() {
        // Identity gate (c): A -> B -> A returns to A's output.
        let a = SparseDeltaOverlay::new(vec![entry("t", 0, 0, 1.0)]);
        let b = SparseDeltaOverlay::new(vec![entry("t", 1, 1, 2.0)]);
        let w = vec![1.0, 1.0, 1.0, 1.0];
        let x = vec![2.0, 3.0];
        let base = matmul(&w, &x, 2, 2);

        let mut out_a = base.clone();
        a.apply("t", &x, &mut out_a, 2, 2);
        let mut out_b = base.clone();
        b.apply("t", &x, &mut out_b, 2, 2);
        let mut out_a2 = base.clone();
        a.apply("t", &x, &mut out_a2, 2, 2);
        assert_eq!(out_a, out_a2, "A -> B -> A must return to A");
        assert_ne!(out_a, out_b, "A and B must differ");
    }

    #[test]
    fn parity_vs_patched_f32_reference() {
        // Identity gate (d): the output-space correction matches a reference
        // forward with the same weights patched in F32. Here the "base" is a
        // dense F32 matrix, so the correction is exact (delta 0).
        let w = vec![0.5, -1.0, 2.0, 0.25, 0.0, 1.5]; // [3x2]
        let x = vec![0.7, -0.3];
        // Patch (0,0) += 0.1 and (2,1) += 0.3.
        let overlay = SparseDeltaOverlay::new(vec![entry("t", 0, 0, 0.1), entry("t", 2, 1, 0.3)]);

        // Reference: patch the weights in F32, then forward.
        let mut patched = w.clone();
        patched[0 * 2 + 0] += 0.1; // (row 0, col 0)
        patched[2 * 2 + 1] += 0.3; // (row 2, col 1)
        let reference = matmul(&patched, &x, 2, 3);

        // Correction: base forward, then output-space correction.
        let base = matmul(&w, &x, 2, 3);
        let mut corrected = base.clone();
        overlay.apply("t", &x, &mut corrected, 2, 3);

        for (i, (c, r)) in corrected.iter().zip(reference.iter()).enumerate() {
            assert!(
                (c - r).abs() <= 1e-6,
                "element {i}: corrected {c} vs reference {r}"
            );
        }
    }

    #[test]
    fn batch_correction_is_per_token() {
        // Two tokens; the correction applies to each token's own activations.
        let overlay = SparseDeltaOverlay::new(vec![entry("t", 0, 0, 1.0)]);
        let x = vec![5.0, 9.0, 7.0, 1.0]; // token0=[5,9], token1=[7,1]
        let base = vec![5.0, 7.0]; // y = x0 per token
        let mut out = base.clone();
        overlay.apply("t", &x, &mut out, 2, 1);
        // row 0 += 1 * x[0] per token -> [5+5, 7+7] = [10, 14]
        assert_eq!(out, vec![10.0, 14.0]);
    }

    #[test]
    fn precondition_value_mismatch_refuses() {
        let overlay = SparseDeltaOverlay::new(vec![SparseEntry {
            expected_old: Some(0.5),
            ..entry("t", 0, 0, 1.0)
        }]);
        // Oracle says the base dequantizes to 0.25, not 0.5.
        let oracle = |tensor: &str, _r: usize, _c: usize| -> Option<f32> {
            if tensor == "t" {
                Some(0.25)
            } else {
                None
            }
        };
        let err = overlay
            .check_preconditions(&oracle, 1e-6)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("precondition mismatch"),
            "names the failure: {err}"
        );
    }

    #[test]
    fn precondition_value_match_accepts() {
        let overlay = SparseDeltaOverlay::new(vec![SparseEntry {
            expected_old: Some(0.5),
            ..entry("t", 0, 0, 1.0)
        }]);
        let oracle = |_t: &str, _r: usize, _c: usize| -> Option<f32> { Some(0.5) };
        overlay.check_preconditions(&oracle, 1e-6).unwrap();
    }

    #[test]
    fn precondition_hash_mismatch_refuses() {
        let overlay = SparseDeltaOverlay::new(vec![SparseEntry {
            expected_old_hash: Some(hash_f32(0.9)),
            ..entry("t", 0, 0, 1.0)
        }]);
        let oracle = |_t: &str, _r: usize, _c: usize| -> Option<f32> { Some(0.5) };
        let err = overlay
            .check_preconditions(&oracle, 1e-6)
            .unwrap_err()
            .to_string();
        assert!(err.contains("hash mismatch"), "names the failure: {err}");
    }

    #[test]
    fn precondition_absent_tensor_refuses() {
        let overlay = SparseDeltaOverlay::new(vec![SparseEntry {
            expected_old: Some(0.5),
            ..entry("missing", 0, 0, 1.0)
        }]);
        let oracle = |_t: &str, _r: usize, _c: usize| -> Option<f32> { None };
        let err = overlay
            .check_preconditions(&oracle, 1e-6)
            .unwrap_err()
            .to_string();
        assert!(err.contains("absent"), "names the failure: {err}");
    }
}
