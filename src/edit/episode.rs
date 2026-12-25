//! Edit-episode schema: the content-addressed record the ledger stores.
//!
//! An [`EditEpisode`] is the unit of the diffset. It is *content-addressed*:
//! its `episode_id` is the SHA-256 of the canonical JSON of its content
//! fields (everything except the id itself). Two episodes with identical
//! content therefore have identical ids, and an episode whose bytes are
//! altered no longer hashes to its id — which is what makes the ledger
//! tamper-evident.
//!
//! The schema follows the task's EDIT EPISODE SCHEMA. Fields that are
//! genuinely optional in the schema are `Option`/`Vec` with serde defaults so
//! older records keep parsing; the identity fields (`base_sha`, `candidate`,
//! `status`) are required and validated by [`EditEpisode::validate`].

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// What kind of candidate an episode carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateKind {
    /// Sparse element-wise weight delta, applied as output-space correction.
    SparseDelta,
    /// Low-rank adapter (second record type; not the focus of this task).
    LowRank,
    /// A code/config patch, oracle = CI.
    CodePatch,
    /// A plan only, no artefact.
    EditPlan,
}

/// Episode lifecycle status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpisodeStatus {
    Accepted,
    Rejected,
    Quarantined,
    /// Synthetic test data. Excluded from all verified counts, always.
    Fixture,
}

impl EpisodeStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Rejected => "rejected",
            Self::Quarantined => "quarantined",
            Self::Fixture => "fixture",
        }
    }
}

/// The candidate artefact an episode proposes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Candidate {
    pub kind: CandidateKind,
    /// Semantic targets, e.g. `["blk.0.attn_q_proj"]`. Never offsets.
    #[serde(default)]
    pub targets: Vec<String>,
    /// nnz for sparse_delta, rank for low_rank.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nnz_or_rank: Option<u64>,
    /// SHA-256 of the delta payload (weight candidates only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_sha: Option<String>,
}

/// Causal controls recorded alongside an episode. A diffset without controls
/// is not a causal dataset, so these are first-class.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Controls {
    /// A random-coordinate control was run to test targeting is not placebo.
    #[serde(default)]
    pub random_coordinate_control: bool,
    /// Ablation variants (e.g. random-layer) recorded for this episode.
    #[serde(default)]
    pub ablation_variants: Vec<String>,
    /// The candidate touched the measurement apparatus and was auto-refused.
    #[serde(default)]
    pub apparatus_diff_refused: bool,
}

/// Oracle outcome fields.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Oracle {
    /// Frozen repro went red -> green.
    #[serde(default)]
    pub red_to_green: bool,
    /// Control-suite regression, anchored to BASE (fraction, e.g. 0.02).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_regression: Option<f64>,
    /// Post-apply probe was bit-exact vs the recorded outputs.
    #[serde(default)]
    pub probe_bit_exact: bool,
}

/// Canary / recurrence tracking.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Canary {
    /// Sessions observed in the recurrence window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sessions: Option<u64>,
    /// Recurrence window description (e.g. "7d").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recurrence_window: Option<String>,
    /// The episode was rolled back after acceptance.
    #[serde(default)]
    pub rolled_back: bool,
}

/// Cost accounting.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Cost {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub egress_calls: Option<u64>,
}

/// The edit-episode record. Content-addressed: [`EditEpisode::content_hash`]
/// is the `episode_id`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EditEpisode {
    /// SHA-256 of the base artefact (model file for overlays; canonical state
    /// for patches). Required, 64 lowercase hex.
    pub base_sha: String,
    /// SHA-256 of the tokenizer used. Optional.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha: Option<String>,
    /// Lineage: SHA-256 of the parent overlay, if this episode descends from
    /// one. Optional.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_overlay_sha: Option<String>,
    /// The failure this episode repairs (error class + tool/stack + repo +
    /// commit). Optional for synthetic/fixture episodes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_signature: Option<String>,
    /// SHA-256 of the frozen repro. Optional.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repro_sha: Option<String>,
    /// Hashes of the session logs that motivated / evidenced the episode.
    #[serde(default)]
    pub session_log_hashes: Vec<String>,
    /// Hashes of supporting evidence (eval outputs, traces).
    #[serde(default)]
    pub evidence_hashes: Vec<String>,
    pub candidate: Candidate,
    #[serde(default)]
    pub controls: Controls,
    #[serde(default)]
    pub oracle: Oracle,
    #[serde(default)]
    pub canary: Canary,
    pub status: EpisodeStatus,
    #[serde(default)]
    pub cost: Cost,
}

/// An episode as stored: the content address plus the content fields.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredEpisode {
    pub episode_id: String,
    #[serde(flatten)]
    pub episode: EditEpisode,
}

/// SHA-256 of `bytes`, lowercase hex. Used to content-address delta payloads.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex(&hasher.finalize())
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

impl EditEpisode {
    /// Canonical JSON of the content fields. Field order is the declaration
    /// order, which is fixed, so this is deterministic for a given value.
    pub fn canonical_json(&self) -> Result<String> {
        serde_json::to_string(self).context("serialize edit episode content")
    }

    /// The content address: SHA-256 of [`EditEpisode::canonical_json`].
    pub fn content_hash(&self) -> Result<String> {
        let json = self.canonical_json()?;
        let mut hasher = Sha256::new();
        hasher.update(json.as_bytes());
        Ok(hex(&hasher.finalize()))
    }

    /// Structural validation. Refuses malformed records by name. This is the
    /// ledger-level "refuse on mismatch": a record that does not satisfy the
    /// schema is never written.
    pub fn validate(&self) -> Result<()> {
        if !is_hex64(&self.base_sha) {
            bail!(
                "edit episode base_sha must be 64 lowercase hex characters, got {:?}",
                self.base_sha
            );
        }
        if let Some(t) = &self.tokenizer_sha {
            if !is_hex64(t) {
                bail!("edit episode tokenizer_sha must be 64 lowercase hex characters");
            }
        }
        if let Some(p) = &self.parent_overlay_sha {
            if !is_hex64(p) {
                bail!("edit episode parent_overlay_sha must be 64 lowercase hex characters");
            }
        }
        if let Some(r) = &self.repro_sha {
            if !is_hex64(r) {
                bail!("edit episode repro_sha must be 64 lowercase hex characters");
            }
        }
        for (i, h) in self.session_log_hashes.iter().enumerate() {
            if !is_hex64(h) {
                bail!("edit episode session_log_hashes[{i}] must be 64 lowercase hex");
            }
        }
        for (i, h) in self.evidence_hashes.iter().enumerate() {
            if !is_hex64(h) {
                bail!("edit episode evidence_hashes[{i}] must be 64 lowercase hex");
            }
        }
        // Weight candidates must carry the delta payload address and at least
        // one semantic target.
        match self.candidate.kind {
            CandidateKind::SparseDelta | CandidateKind::LowRank => {
                let d = self.candidate.delta_sha.as_deref();
                match d {
                    Some(d) if is_hex64(d) => {}
                    _ => bail!(
                        "edit episode candidate {:?} requires a 64-hex delta_sha",
                        self.candidate.kind
                    ),
                }
                if self.candidate.targets.is_empty() {
                    bail!(
                        "edit episode candidate {:?} requires at least one semantic target",
                        self.candidate.kind
                    );
                }
            }
            CandidateKind::CodePatch | CandidateKind::EditPlan => {}
        }
        // Note: control/oracle completeness for *accepted* episodes is
        // enforced by the oracle harness (phase P2), not by ledger structure.
        // A record with no controls is structurally valid but will not be
        // counted as a verified fix until it carries controls.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> EditEpisode {
        EditEpisode {
            base_sha: "a".repeat(64),
            tokenizer_sha: Some("b".repeat(64)),
            parent_overlay_sha: None,
            failure_signature: Some("sig".into()),
            repro_sha: None,
            session_log_hashes: vec![],
            evidence_hashes: vec![],
            candidate: Candidate {
                kind: CandidateKind::SparseDelta,
                targets: vec!["blk.0.attn_q_proj".into()],
                nnz_or_rank: Some(128),
                delta_sha: Some("c".repeat(64)),
            },
            controls: Controls::default(),
            oracle: Oracle::default(),
            canary: Canary::default(),
            status: EpisodeStatus::Accepted,
            cost: Cost::default(),
        }
    }

    #[test]
    fn content_hash_is_stable_and_hex64() {
        let e = sample();
        let h1 = e.content_hash().unwrap();
        let h2 = e.content_hash().unwrap();
        assert_eq!(h1, h2, "content hash must be deterministic");
        assert!(is_hex64(&h1), "content hash must be 64 lowercase hex");
        // A clone hashes identically.
        assert_eq!(e.content_hash().unwrap(), e.clone().content_hash().unwrap());
    }

    #[test]
    fn content_hash_changes_with_content() {
        let mut e = sample();
        let h1 = e.content_hash().unwrap();
        e.base_sha = "d".repeat(64);
        let h2 = e.content_hash().unwrap();
        assert_ne!(h1, h2, "different content must hash differently");
    }

    #[test]
    fn serialization_round_trip() {
        let e = sample();
        let stored = StoredEpisode {
            episode_id: e.content_hash().unwrap(),
            episode: e.clone(),
        };
        let json = serde_json::to_string(&stored).unwrap();
        let back: StoredEpisode = serde_json::from_str(&json).unwrap();
        assert_eq!(back.episode_id, stored.episode_id);
        assert_eq!(back.episode.base_sha, e.base_sha);
        assert_eq!(back.episode.candidate.kind, CandidateKind::SparseDelta);
        assert_eq!(back.episode.status, EpisodeStatus::Accepted);
        // The round-tripped content still hashes to the same id.
        assert_eq!(back.episode.content_hash().unwrap(), back.episode_id);
    }

    #[test]
    fn validate_refuses_bad_base_sha() {
        let mut e = sample();
        e.base_sha = "not-a-sha".into();
        let err = e.validate().unwrap_err().to_string();
        assert!(err.contains("base_sha"), "error names the field: {err}");
    }

    #[test]
    fn validate_refuses_weight_candidate_without_delta() {
        let mut e = sample();
        e.candidate.delta_sha = None;
        let err = e.validate().unwrap_err().to_string();
        assert!(err.contains("delta_sha"), "error names the field: {err}");
    }

    #[test]
    fn validate_refuses_weight_candidate_without_targets() {
        let mut e = sample();
        e.candidate.targets.clear();
        let err = e.validate().unwrap_err().to_string();
        assert!(err.contains("target"), "error names the field: {err}");
    }

    #[test]
    fn validate_accepts_code_patch_without_delta() {
        let mut e = sample();
        e.candidate.kind = CandidateKind::CodePatch;
        e.candidate.delta_sha = None;
        e.candidate.targets.clear();
        e.validate().unwrap();
    }
}
