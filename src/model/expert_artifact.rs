//! `ferrisres.expert.v1`: a portable, disconnected MoE expert.
//!
//! An expert can be trained away from its base model, shipped as a standalone
//! artefact, and later overlaid onto a compatible base. This module is the
//! pure-CPU format prototype: the structs, their structural validation, the
//! JSON encoding and a content fingerprint. Reading or writing the tensor
//! payloads, training the expert and merging it into a model are described in
//! `docs/design/expert-packaging.md` and are deliberately not implemented here.
//!
//! An artefact carries everything the merge needs to be more than a blind
//! copy:
//!
//! - the expert's FFN tensor refs (`gate`, `up`, `down`), each bound by
//!   SHA-256 and shape;
//! - the expert's own router row (`gate_row`) and a representative routing
//!   `key`, so the expert can be appended without a cold router;
//! - provenance that binds the artefact to one base model family
//!   (`base_model_sha256`) and one training source
//!   (`source_checkpoint_sha256`, `corpus_id`, `trainer`, `created`).
//!
//! The base binding is a *family* check, not an exact-file check: a base
//! model hash identifies the lineage the expert was trained against, while
//! the final merge is validated by the overlay manifest and its eval gate
//! against the exact file it is applied to.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{FerrisResError, Result};

/// The only expert artefact format this build understands.
pub const EXPERT_FORMAT: &str = "ferrisres.expert.v1";

/// Length of a lowercase hex SHA-256 digest.
const SHA256_HEX_LEN: usize = 64;

fn is_sha256_hex(value: &str) -> bool {
    value.len() == SHA256_HEX_LEN
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(SHA256_HEX_LEN);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Where an expert came from. The two hashes are the artefact's identity
/// anchors: `base_model_sha256` says which base family it may be merged into,
/// `source_checkpoint_sha256` says which training run produced the weights.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExpertProvenance {
    /// SHA-256 of the training checkpoint the expert tensors were taken from.
    pub source_checkpoint_sha256: String,
    /// SHA-256 of the base model the expert was trained against.
    pub base_model_sha256: String,
    /// Identifier of the corpus used for disconnected training.
    pub corpus_id: String,
    /// Trainer that produced the expert (`"lora"`, `"f32_trainer"`, ...).
    pub trainer: String,
    /// RFC 3339 creation timestamp.
    pub created: String,
}

/// One tensor payload referenced by hash. The bytes live beside the artefact
/// (one file per entry), never inside the JSON.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExpertTensorRef {
    /// Checkpoint-style tensor name, e.g.
    /// `layers.0.moe.expert.7.gate`.
    pub name: String,
    /// Logical shape in checkpoint order.
    pub shape: Vec<usize>,
    /// Lowercase hex SHA-256 of the stored tensor payload.
    pub sha256: String,
    /// Storage dtype: `"f32"`, `"f16"` or `"bf16"`.
    pub dtype: String,
}

/// The `ferrisres.expert.v1` artefact.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExpertArtifact {
    /// Always [`EXPERT_FORMAT`].
    pub format: String,
    /// Human-readable expert name, unique within a base's expert set.
    pub name: String,
    /// Index this expert had in the model it was trained against.
    pub expert_index: usize,
    /// The expert's router row: its logits contribution for every token,
    /// one weight per hidden dimension. Trained together with the expert so
    /// the expert is reachable.
    pub gate_row: Vec<f32>,
    /// Representative router input direction for this expert (the centroid
    /// of hidden states that selected it). Used to detect key drift and to
    /// sanity-check the gate row at merge time.
    pub key: Vec<f32>,
    /// FFN tensor payloads (`gate`, `up`, `down`), bound by hash and shape.
    pub tensors: Vec<ExpertTensorRef>,
    /// Base/training binding.
    pub provenance: ExpertProvenance,
}

impl ExpertArtifact {
    /// Build an artefact with the canonical format string.
    pub fn new(
        name: impl Into<String>,
        expert_index: usize,
        gate_row: Vec<f32>,
        key: Vec<f32>,
        tensors: Vec<ExpertTensorRef>,
        provenance: ExpertProvenance,
    ) -> Self {
        Self {
            format: EXPERT_FORMAT.to_string(),
            name: name.into(),
            expert_index,
            gate_row,
            key,
            tensors,
            provenance,
        }
    }

    /// Structural validation. Payload hashes are checked by the packer, which
    /// has the bytes; this only checks what the manifest itself can decide.
    pub fn validate(&self) -> Result<()> {
        if self.format != EXPERT_FORMAT {
            return Err(FerrisResError::Unsupported(format!(
                "unsupported expert format {:?}; expected {:?}",
                self.format, EXPERT_FORMAT
            )));
        }
        if self.name.trim().is_empty() {
            return Err(FerrisResError::Shape(
                "expert artifact name must not be empty".into(),
            ));
        }
        if self.gate_row.is_empty() {
            return Err(FerrisResError::Shape(
                "expert gate_row must not be empty".into(),
            ));
        }
        if self.key.is_empty() {
            return Err(FerrisResError::Shape("expert key must not be empty".into()));
        }
        if self.gate_row.len() != self.key.len() {
            return Err(FerrisResError::Shape(format!(
                "expert gate_row has {} values but key has {}; both live in hidden space",
                self.gate_row.len(),
                self.key.len()
            )));
        }
        if self
            .gate_row
            .iter()
            .chain(&self.key)
            .any(|v| !v.is_finite())
        {
            return Err(FerrisResError::Shape(
                "expert gate_row and key must be finite".into(),
            ));
        }
        if self.tensors.is_empty() {
            return Err(FerrisResError::Shape(
                "expert artifact must reference at least one tensor".into(),
            ));
        }

        let mut seen = BTreeSet::new();
        for tensor in &self.tensors {
            if tensor.name.trim().is_empty() {
                return Err(FerrisResError::Shape(
                    "expert tensor refs need a non-empty name".into(),
                ));
            }
            if !seen.insert(tensor.name.as_str()) {
                return Err(FerrisResError::Shape(format!(
                    "duplicate expert tensor {:?}",
                    tensor.name
                )));
            }
            if tensor.shape.is_empty() || tensor.shape.contains(&0) {
                return Err(FerrisResError::Shape(format!(
                    "expert tensor {:?} has an empty or zero-sized shape {:?}",
                    tensor.name, tensor.shape
                )));
            }
            if tensor
                .shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .is_none()
            {
                return Err(FerrisResError::Shape(format!(
                    "expert tensor {:?} shape {:?} overflows usize",
                    tensor.name, tensor.shape
                )));
            }
            if !is_sha256_hex(&tensor.sha256) {
                return Err(FerrisResError::Shape(format!(
                    "expert tensor {:?} sha256 must be 64 lowercase hex characters",
                    tensor.name
                )));
            }
            if tensor.dtype.trim().is_empty() {
                return Err(FerrisResError::Shape(format!(
                    "expert tensor {:?} needs a dtype",
                    tensor.name
                )));
            }
        }
        self.validate_tensor_shapes()?;

        if !is_sha256_hex(&self.provenance.base_model_sha256) {
            return Err(FerrisResError::Shape(
                "provenance base_model_sha256 must be 64 lowercase hex characters".into(),
            ));
        }
        if !is_sha256_hex(&self.provenance.source_checkpoint_sha256) {
            return Err(FerrisResError::Shape(
                "provenance source_checkpoint_sha256 must be 64 lowercase hex characters".into(),
            ));
        }
        Ok(())
    }

    /// The expert's three projections must agree: `gate` and `up` share
    /// `[inter, hidden]`, and `down` is `[hidden, inter]`. Tensors are grouped
    /// by their name prefix (everything before the final `.gate`/`.up`/`.down`)
    /// so a multi-layer artefact is checked per layer.
    fn validate_tensor_shapes(&self) -> Result<()> {
        let mut groups: BTreeMap<&str, BTreeMap<&str, &ExpertTensorRef>> = BTreeMap::new();
        for tensor in &self.tensors {
            let Some((prefix, kind)) = tensor.name.rsplit_once('.') else {
                continue;
            };
            if matches!(kind, "gate" | "up" | "down") {
                groups
                    .entry(prefix)
                    .or_default()
                    .insert(kind, tensor);
            }
        }
        for (prefix, group) in groups {
            let gate = group.get("gate");
            let up = group.get("up");
            if let (Some(gate), Some(up)) = (gate, up) {
                if gate.shape != up.shape {
                    return Err(FerrisResError::Shape(format!(
                        "{prefix}: gate shape {:?} != up shape {:?}",
                        gate.shape, up.shape
                    )));
                }
            }
            if let (Some(proj), Some(down)) = (gate.or(up), group.get("down")) {
                if proj.shape.len() != 2
                    || down.shape.len() != 2
                    || down.shape[0] != proj.shape[1]
                    || down.shape[1] != proj.shape[0]
                {
                    return Err(FerrisResError::Shape(format!(
                        "{prefix}: down shape {:?} must be the transpose of projection shape {:?}",
                        down.shape, proj.shape
                    )));
                }
            }
        }
        Ok(())
    }

    /// Whether this expert was trained against the given base model hash.
    /// Comparison is case-insensitive so a caller may pass an uppercase
    /// digest, but [`Self::validate`] still requires the stored one to be
    /// lowercase.
    pub fn matches_base(&self, base_sha256: &str) -> bool {
        self.provenance
            .base_model_sha256
            .eq_ignore_ascii_case(base_sha256)
    }

    /// Deterministic content fingerprint: SHA-256 over length-prefixed fields
    /// in a fixed order, with floats encoded by bit pattern and tensors sorted
    /// by name, so JSON round-trips and tensor order cannot change it.
    ///
    /// Provenance is deliberately excluded: it records where the expert came
    /// from (including a timestamp), not what the expert is. The base binding
    /// is checked separately by [`Self::matches_base`].
    pub fn fingerprint(&self) -> String {
        fn field(hasher: &mut Sha256, bytes: &[u8]) {
            hasher.update((bytes.len() as u64).to_le_bytes());
            hasher.update(bytes);
        }
        fn floats(hasher: &mut Sha256, values: &[f32]) {
            hasher.update((values.len() as u64).to_le_bytes());
            for value in values {
                hasher.update(value.to_bits().to_le_bytes());
            }
        }

        let mut hasher = Sha256::new();
        field(&mut hasher, self.format.as_bytes());
        field(&mut hasher, self.name.as_bytes());
        hasher.update((self.expert_index as u64).to_le_bytes());
        floats(&mut hasher, &self.gate_row);
        floats(&mut hasher, &self.key);

        let mut tensors: Vec<&ExpertTensorRef> = self.tensors.iter().collect();
        tensors.sort_by(|a, b| (&a.name, &a.sha256).cmp(&(&b.name, &b.sha256)));
        hasher.update((tensors.len() as u64).to_le_bytes());
        for tensor in tensors {
            field(&mut hasher, tensor.name.as_bytes());
            hasher.update((tensor.shape.len() as u64).to_le_bytes());
            for &dim in &tensor.shape {
                hasher.update((dim as u64).to_le_bytes());
            }
            field(&mut hasher, tensor.sha256.as_bytes());
            field(&mut hasher, tensor.dtype.as_bytes());
        }

        sha256_hex(&hasher.finalize())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: &str = "1111111111111111111111111111111111111111111111111111111111111111";
    const SOURCE: &str = "2222222222222222222222222222222222222222222222222222222222222222";

    fn tensor(name: &str, shape: Vec<usize>) -> ExpertTensorRef {
        ExpertTensorRef {
            name: name.into(),
            shape,
            sha256: "a".repeat(64),
            dtype: "f32".into(),
        }
    }

    fn artifact() -> ExpertArtifact {
        ExpertArtifact::new(
            "code-reasoning",
            3,
            vec![0.25, -0.5, 0.75, 0.0],
            vec![1.0, 0.0, -1.0, 0.5],
            vec![
                tensor("layers.0.moe.expert.3.gate", vec![6, 4]),
                tensor("layers.0.moe.expert.3.up", vec![6, 4]),
                tensor("layers.0.moe.expert.3.down", vec![4, 6]),
            ],
            ExpertProvenance {
                source_checkpoint_sha256: SOURCE.into(),
                base_model_sha256: BASE.into(),
                corpus_id: "corpus-code-v3".into(),
                trainer: "lora".into(),
                created: "2026-12-19T00:00:00Z".into(),
            },
        )
    }

    #[test]
    fn json_round_trip() {
        let original = artifact();
        let json = serde_json::to_string(&original).unwrap();
        let decoded: ExpertArtifact = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, original);
        decoded.validate().unwrap();
    }

    #[test]
    fn validation_rejects_bad_format() {
        let mut a = artifact();
        a.format = "ferrisres.expert.v0".into();
        let err = a.validate().unwrap_err();
        assert!(matches!(err, FerrisResError::Unsupported(_)), "{err}");
    }

    #[test]
    fn validation_rejects_bad_sha() {
        let mut a = artifact();
        a.tensors[0].sha256 = "not-a-hash".into();
        assert!(a.validate().is_err());

        let mut a = artifact();
        a.provenance.base_model_sha256 = "ABC".into();
        assert!(a.validate().is_err());

        let mut a = artifact();
        a.provenance.source_checkpoint_sha256 = "z".repeat(64);
        assert!(a.validate().is_err());
    }

    #[test]
    fn validation_rejects_empty_key() {
        let mut a = artifact();
        a.key.clear();
        let err = a.validate().unwrap_err();
        assert!(err.to_string().contains("key"), "{err}");
    }

    #[test]
    fn validation_rejects_inconsistent_shapes() {
        let mut a = artifact();
        a.tensors[1].shape = vec![6, 5];
        assert!(a.validate().is_err());

        let mut a = artifact();
        a.tensors[2].shape = vec![4, 4];
        assert!(a.validate().is_err());
    }

    #[test]
    fn validation_rejects_duplicate_tensor_names() {
        let mut a = artifact();
        a.tensors.push(a.tensors[0].clone());
        assert!(a.validate().is_err());
    }

    #[test]
    fn base_matching() {
        let a = artifact();
        assert!(a.matches_base(BASE));
        assert!(a.matches_base(&BASE.to_uppercase()));
        assert!(!a.matches_base(SOURCE));
        assert!(!a.matches_base(""));
    }

    #[test]
    fn fingerprint_is_stable_and_content_addressed() {
        let a = artifact();
        let fp = a.fingerprint();
        assert_eq!(fp, a.fingerprint());
        assert_eq!(fp.len(), 64);

        // JSON round-trip preserves it.
        let decoded: ExpertArtifact =
            serde_json::from_str(&serde_json::to_string(&a).unwrap()).unwrap();
        assert_eq!(decoded.fingerprint(), fp);

        // Tensor order is not content.
        let mut reordered = a.clone();
        reordered.tensors.reverse();
        assert_eq!(reordered.fingerprint(), fp);

        // Provenance is not content.
        let mut reprovenanced = a.clone();
        reprovenanced.provenance.created = "2027-01-01T00:00:00Z".into();
        reprovenanced.provenance.corpus_id = "another-corpus".into();
        assert_eq!(reprovenanced.fingerprint(), fp);

        // Weights, routing and shapes are.
        let mut changed = a.clone();
        changed.gate_row[0] = 0.5;
        assert_ne!(changed.fingerprint(), fp);

        let mut changed = a.clone();
        changed.key[0] = 2.0;
        assert_ne!(changed.fingerprint(), fp);

        let mut changed = a.clone();
        changed.tensors[0].shape = vec![6, 8];
        assert_ne!(changed.fingerprint(), fp);
    }
}
