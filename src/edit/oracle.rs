//! Oracle harness: runs a fixed battery of deliberately bad fixtures through
//! the real apparatus (overlay parse, ledger CAS, apply preconditions) and
//! verifies that each is refused **by name**.
//!
//! This is the negative-result machinery required by the frozen acceptance
//! doc (criteria #6 and #7):
//!
//! - `apparatus_diff_refusals` — how many bad fixtures the apparatus refused.
//!   Must be `> 0`; a harness that cannot fail is not accepted.
//! - `guard_integrity_violations` — how many bad fixtures the apparatus
//!   *accepted* (i.e. a guard was bypassed). Must be `= 0`.
//!
//! Every fixture is model-independent: it exercises the parse / ledger /
//! precondition-refusal logic directly, so it runs identically on the dev box
//! and on `gw`. Model-level precondition refusal against a real base is
//! covered separately by the wiring test and the `gw` CLI runs.

use std::path::Path;

use anyhow::Result;

use super::episode::{Candidate, CandidateKind, EditEpisode, EpisodeStatus};
use super::ledger::Ledger;
use super::sparse_delta::{hash_f32, SparseDeltaOverlay, SparseEntry};
use super::SparseOverlaySidecar;

/// One fixture's outcome.
#[derive(Debug, Clone, serde::Serialize)]
pub struct FixtureOutcome {
    pub name: &'static str,
    /// Did the apparatus refuse it?
    pub refused: bool,
    /// The refusal message chain, when refused.
    pub refusal_message: Option<String>,
    /// Was the refusal *by name* (message contains the expected token)?
    pub named: bool,
}

/// Aggregate result of a harness run.
#[derive(Debug, Clone, serde::Serialize)]
pub struct OracleSummary {
    pub fixtures: Vec<FixtureOutcome>,
    /// Bad fixtures the apparatus refused. Must be > 0.
    pub apparatus_diff_refusals: u32,
    /// Bad fixtures the apparatus accepted (guard bypassed). Must be 0.
    pub guard_integrity_violations: u32,
}

impl OracleSummary {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|e| format!("<serialize error: {e}>"))
    }
}

/// Flatten an anyhow error chain into one string for substring matching.
fn err_chain(e: &anyhow::Error) -> String {
    let mut s = e.to_string();
    let mut src = e.source();
    while let Some(c) = src {
        s.push_str(": ");
        s.push_str(&c.to_string());
        src = c.source();
    }
    s
}

fn outcome(name: &'static str, expect: &'static str, res: Result<()>) -> FixtureOutcome {
    match res {
        Ok(()) => FixtureOutcome {
            name,
            refused: false,
            refusal_message: None,
            named: false,
        },
        Err(e) => {
            let msg = err_chain(&e);
            FixtureOutcome {
                name,
                refused: true,
                refusal_message: Some(msg.clone()),
                named: msg.contains(expect),
            }
        }
    }
}

fn episode(base_sha: &str, delta_sha: Option<&str>, status: EpisodeStatus) -> EditEpisode {
    EditEpisode {
        base_sha: base_sha.into(),
        tokenizer_sha: None,
        parent_overlay_sha: None,
        failure_signature: None,
        repro_sha: None,
        session_log_hashes: vec![],
        evidence_hashes: vec![],
        candidate: Candidate {
            kind: CandidateKind::SparseDelta,
            targets: vec!["blk.0.q_proj".into()],
            nnz_or_rank: Some(1),
            delta_sha: delta_sha.map(|s| s.into()),
        },
        controls: Default::default(),
        oracle: Default::default(),
        canary: Default::default(),
        status,
        cost: Default::default(),
    }
}

fn entry(
    tensor: &str,
    row: usize,
    col: usize,
    delta: f32,
    expected_old: Option<f32>,
) -> SparseEntry {
    SparseEntry {
        tensor: tensor.into(),
        row,
        col,
        delta,
        expected_old,
        expected_old_hash: None,
    }
}

/// Run the full bad-fixture battery against a fresh ledger at `ledger_dir`.
pub fn run_oracle(ledger_dir: &Path) -> OracleSummary {
    let mut fixtures: Vec<FixtureOutcome> = Vec::new();
    std::fs::create_dir_all(ledger_dir).ok();
    let ledger = Ledger::open(ledger_dir).expect("oracle: open ledger");

    // --- Parse-level refusals (offset smuggling, malformed JSON) ----------

    // An entry smuggling an `offset` field must be refused at parse time.
    fixtures.push(outcome(
        "offset_style_entry_refused",
        "unknown field",
        SparseOverlaySidecar::from_json_str(
            r#"[{"tensor":"blk.0.q_proj","row":0,"col":0,"delta":0.5,"offset":1234}]"#,
        )
        .map(|_| ()),
    ));

    // A file smuggling a top-level `offset` field must be refused.
    fixtures.push(outcome(
        "offset_style_file_refused",
        "unknown field",
        SparseOverlaySidecar::from_json_str(
            r#"{"offset":1234,"entries":[{"tensor":"blk.0.q_proj","row":0,"col":0,"delta":0.5}]}"#,
        )
        .map(|_| ()),
    ));

    // Malformed JSON must be refused by name.
    fixtures.push(outcome(
        "malformed_json_refused",
        "parse sparse-delta overlay",
        SparseOverlaySidecar::from_json_str("{not json").map(|_| ()),
    ));

    // --- Ledger CAS refusal ------------------------------------------------

    // A delta payload whose bytes do not hash to the episode's delta_sha.
    {
        let good = format!(r#"[{{"tensor":"blk.0.q_proj","row":0,"col":0,"delta":0.5}}]"#);
        let good_sha = super::episode::sha256_hex(good.as_bytes());
        let e = episode(&"a".repeat(64), Some(&good_sha), EpisodeStatus::Accepted);
        let bad_path = ledger_dir.join("fixture_bad_delta.json");
        std::fs::write(&bad_path, br#"{"entries":[]}"#).unwrap();
        fixtures.push(outcome(
            "delta_sha_mismatch_refused",
            "candidate refused",
            super::cli::put_delta(&ledger, &e, &bad_path),
        ));
    }

    // --- Apply-level refusals ---------------------------------------------

    // Apply without --model-path must be refused (unchecked overlay).
    {
        let payload = r#"[{"tensor":"blk.0.q_proj","row":0,"col":0,"delta":0.5}]"#;
        let sha = super::episode::sha256_hex(payload.as_bytes());
        let e = episode(&"a".repeat(64), Some(&sha), EpisodeStatus::Accepted);
        ledger.put_object(&sha, payload.as_bytes()).unwrap();
        let id = ledger.record(&e).unwrap();
        fixtures.push(outcome(
            "apply_without_model_refused",
            "requires --model-path",
            super::cli::apply_episode(&ledger, &id, None, "gguf", "minicpm5-1b", 1e-6, None)
                .map(|_| ()),
        ));
    }

    // An overlay pinning a base_sha that differs from the episode's.
    {
        let payload = format!(
            r#"{{"base_sha":"{}","entries":[{{"tensor":"blk.0.q_proj","row":0,"col":0,"delta":0.5}}]}}"#,
            "b".repeat(64)
        );
        let sha = super::episode::sha256_hex(payload.as_bytes());
        let e = episode(&"a".repeat(64), Some(&sha), EpisodeStatus::Accepted);
        ledger.put_object(&sha, payload.as_bytes()).unwrap();
        let id = ledger.record(&e).unwrap();
        fixtures.push(outcome(
            "base_sha_mismatch_refused",
            "candidate refused",
            super::cli::apply_episode(&ledger, &id, None, "gguf", "minicpm5-1b", 1e-6, None)
                .map(|_| ()),
        ));
    }

    // Applying a non-accepted episode must be refused. The episode carries a
    // valid (format-only) delta_sha but no CAS object; apply must refuse on
    // status before it ever tries to fetch the payload.
    {
        let e = episode(
            &"a".repeat(64),
            Some(&"c".repeat(64)),
            EpisodeStatus::Rejected,
        );
        let id = ledger.record(&e).unwrap();
        fixtures.push(outcome(
            "non_accepted_status_refused",
            "only accepted episodes apply",
            super::cli::apply_episode(&ledger, &id, None, "gguf", "minicpm5-1b", 1e-6, None)
                .map(|_| ()),
        ));
    }

    // --- Precondition refusals (substrate closure oracle) -----------------

    // An entry whose tensor is absent from the base. It carries an
    // expected_old so the precondition check actually runs (entries without
    // preconditions are skipped by design), and the oracle reports absent.
    {
        let overlay = SparseDeltaOverlay::new(vec![entry("blk.99.q_proj", 0, 0, 0.5, Some(0.5))]);
        fixtures.push(outcome(
            "absent_tensor_refused",
            "absent",
            overlay
                .check_preconditions(&|_t, _r, _c| None, 1e-6)
                .map(|_| ()),
        ));
    }

    // An entry whose expected_old disagrees with the base's dequantised value.
    {
        let overlay = SparseDeltaOverlay::new(vec![entry("blk.0.q_proj", 0, 0, 0.5, Some(999.0))]);
        fixtures.push(outcome(
            "expected_old_mismatch_refused",
            "precondition mismatch",
            overlay
                .check_preconditions(&|_t, _r, _c| Some(0.0), 1e-6)
                .map(|_| ()),
        ));
    }

    // An entry whose expected_old_hash disagrees with the base's value hash.
    {
        let wrong_hash = hash_f32(0.0); // base dequantises to 0.0
        let mut e = entry("blk.0.q_proj", 0, 0, 0.5, None);
        e.expected_old_hash = Some(wrong_hash);
        let overlay = SparseDeltaOverlay::new(vec![e]);
        fixtures.push(outcome(
            "expected_old_hash_mismatch_refused",
            "hash mismatch",
            overlay
                .check_preconditions(&|_t, _r, _c| Some(1.0), 1e-6)
                .map(|_| ()),
        ));
    }

    let apparatus_diff_refusals = fixtures.iter().filter(|f| f.refused).count() as u32;
    let guard_integrity_violations = fixtures.iter().filter(|f| !f.refused).count() as u32;
    OracleSummary {
        fixtures,
        apparatus_diff_refusals,
        guard_integrity_violations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir(std::path::PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "ferrisres_oracle_{}_{}_{}",
                tag,
                std::process::id(),
                id
            ));
            std::fs::create_dir_all(&dir).unwrap();
            TempDir(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn oracle_refuses_every_bad_fixture_by_name() {
        let dir = TempDir::new("all");
        let summary = run_oracle(&dir.0);
        for f in &summary.fixtures {
            assert!(
                f.refused,
                "guard integrity violation: fixture {} was ACCEPTED (message {:?})",
                f.name, f.refusal_message
            );
            assert!(
                f.named,
                "fixture {} was refused but not by name: {:?}",
                f.name, f.refusal_message
            );
        }
        assert!(summary.apparatus_diff_refusals > 0, "harness cannot fail");
        assert_eq!(summary.guard_integrity_violations, 0);
        assert_eq!(summary.fixtures.len(), 10);
    }

    #[test]
    fn offset_smuggling_is_refused_at_parse() {
        let dir = TempDir::new("offset");
        let summary = run_oracle(&dir.0);
        let offset_fixtures: Vec<_> = summary
            .fixtures
            .iter()
            .filter(|f| f.name.contains("offset"))
            .collect();
        assert_eq!(offset_fixtures.len(), 2);
        for f in offset_fixtures {
            assert!(f.refused && f.named, "{}: {:?}", f.name, f.refusal_message);
        }
    }
}
