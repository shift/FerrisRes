//! The edit-episode ledger: a content-addressed, append-only store.
//!
//! Layout under `root`:
//! - `objects/<episode_id>.json` — one immutable, content-addressed object per
//!   episode. Written with `create_new`; a conflicting overwrite is refused,
//!   which is what makes the store append-only.
//! - `index.jsonl` — one episode id per line, in insertion order. Only ever
//!   appended to.
//!
//! There is no update or delete path. Status changes (accepted -> rejected)
//! are new records, not mutations of old ones.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

use super::episode::{EditEpisode, StoredEpisode};

pub struct Ledger {
    root: PathBuf,
}

fn object_path(root: &Path, id: &str) -> PathBuf {
    root.join("objects").join(format!("{id}.json"))
}

impl Ledger {
    /// Open (creating if needed) the ledger at `root`.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        std::fs::create_dir_all(root.join("objects"))
            .with_context(|| format!("create ledger objects dir under {}", root.display()))?;
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn index_path(&self) -> PathBuf {
        self.root.join("index.jsonl")
    }

    /// Immutable, content-addressed write. Refuses an overwrite whose bytes
    /// differ from what is already stored under `id` (append-only enforcement).
    /// Re-writing identical bytes is a no-op success (idempotent).
    pub fn put_object(&self, id: &str, bytes: &[u8]) -> Result<()> {
        let path = object_path(&self.root, id);
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut f) => {
                f.write_all(bytes)
                    .with_context(|| format!("write ledger object {id}"))?;
                f.sync_all().ok();
                Ok(())
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let existing = std::fs::read(&path)
                    .with_context(|| format!("read existing ledger object {id}"))?;
                if existing == bytes {
                    Ok(())
                } else {
                    bail!(
                        "ledger object {id} already exists with different content; \
                         the ledger is append-only and refuses the overwrite"
                    );
                }
            }
            Err(e) => Err(e).with_context(|| format!("create ledger object {id}"))?,
        }
    }

    pub fn get_object(&self, id: &str) -> Result<Vec<u8>> {
        let path = object_path(&self.root, id);
        std::fs::read(&path).with_context(|| format!("read ledger object {id}"))
    }

    /// Record an episode. Returns its content address. Idempotent: recording
    /// the same episode twice does not duplicate the index entry.
    pub fn record(&self, episode: &EditEpisode) -> Result<String> {
        episode.validate()?;
        let id = episode.content_hash()?;
        let stored = StoredEpisode {
            episode_id: id.clone(),
            episode: episode.clone(),
        };
        let bytes = serde_json::to_vec_pretty(&stored).context("serialize stored episode")?;
        self.put_object(&id, &bytes)?;
        self.append_index(&id)?;
        Ok(id)
    }

    /// Append `id` to the index unless it is already present.
    fn append_index(&self, id: &str) -> Result<()> {
        if self.list_ids()?.iter().any(|existing| existing == id) {
            return Ok(());
        }
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.index_path())
            .context("open ledger index for append")?;
        writeln!(f, "{id}").context("append episode id to ledger index")?;
        f.sync_all().ok();
        Ok(())
    }

    /// All episode ids in insertion order.
    pub fn list_ids(&self) -> Result<Vec<String>> {
        let path = self.index_path();
        if !path.exists() {
            return Ok(Vec::new());
        }
        let file =
            File::open(&path).with_context(|| format!("open ledger index {}", path.display()))?;
        let reader = BufReader::new(file);
        let mut ids = Vec::new();
        for line in reader.lines() {
            let line = line.context("read ledger index line")?;
            let line = line.trim();
            if !line.is_empty() {
                ids.push(line.to_string());
            }
        }
        Ok(ids)
    }

    /// Load a stored episode by id.
    pub fn show(&self, id: &str) -> Result<StoredEpisode> {
        let bytes = self.get_object(id)?;
        let stored: StoredEpisode =
            serde_json::from_slice(&bytes).with_context(|| format!("parse ledger object {id}"))?;
        Ok(stored)
    }

    /// Verify integrity: the stored bytes must hash (over their content
    /// fields) to `id`. Returns Ok(true) when intact.
    pub fn verify(&self, id: &str) -> Result<bool> {
        let stored = self.show(id)?;
        let recomputed = stored.episode.content_hash()?;
        Ok(recomputed == stored.episode_id && stored.episode_id == id)
    }

    /// Episodes filtered by status.
    pub fn list_by_status(
        &self,
        status: super::episode::EpisodeStatus,
    ) -> Result<Vec<StoredEpisode>> {
        let mut out = Vec::new();
        for id in self.list_ids()? {
            let stored = self.show(&id)?;
            if stored.episode.status == status {
                out.push(stored);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::episode::{
        Candidate, CandidateKind, Controls, Cost, EditEpisode, EpisodeStatus, Oracle,
    };
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "ferrisres_edit_{}_{}_{}",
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

    fn sample() -> EditEpisode {
        EditEpisode {
            base_sha: "a".repeat(64),
            tokenizer_sha: None,
            parent_overlay_sha: None,
            failure_signature: None,
            repro_sha: None,
            session_log_hashes: vec![],
            evidence_hashes: vec![],
            candidate: Candidate {
                kind: CandidateKind::SparseDelta,
                targets: vec!["blk.0.attn_q_proj".into()],
                nnz_or_rank: Some(64),
                delta_sha: Some("c".repeat(64)),
            },
            controls: Controls::default(),
            oracle: Oracle::default(),
            canary: super::super::episode::Canary::default(),
            status: EpisodeStatus::Accepted,
            cost: Cost::default(),
        }
    }

    #[test]
    fn record_show_round_trip() {
        let tmp = TempDir::new("roundtrip");
        let ledger = Ledger::open(tmp.0.join("ledger")).unwrap();
        let e = sample();
        let id = ledger.record(&e).unwrap();
        assert_eq!(id, e.content_hash().unwrap());
        let stored = ledger.show(&id).unwrap();
        assert_eq!(stored.episode_id, id);
        assert_eq!(stored.episode.base_sha, e.base_sha);
        assert_eq!(stored.episode.candidate.nnz_or_rank, Some(64));
    }

    #[test]
    fn record_is_idempotent() {
        let tmp = TempDir::new("idempotent");
        let ledger = Ledger::open(tmp.0.join("ledger")).unwrap();
        let e = sample();
        let id1 = ledger.record(&e).unwrap();
        let id2 = ledger.record(&e).unwrap();
        assert_eq!(id1, id2);
        assert_eq!(
            ledger.list_ids().unwrap().len(),
            1,
            "no duplicate index entry"
        );
    }

    #[test]
    fn append_only_refuses_conflicting_overwrite() {
        let tmp = TempDir::new("appendonly");
        let ledger = Ledger::open(tmp.0.join("ledger")).unwrap();
        let id = "e".repeat(64);
        ledger.put_object(&id, b"first").unwrap();
        // A conflicting write under the same id is refused.
        let err = ledger.put_object(&id, b"second").unwrap_err().to_string();
        assert!(err.contains("append-only"), "error explains refusal: {err}");
        // Identical bytes are accepted (idempotent).
        ledger.put_object(&id, b"first").unwrap();
        assert_eq!(ledger.get_object(&id).unwrap(), b"first");
    }

    #[test]
    fn index_only_grows() {
        let tmp = TempDir::new("grow");
        let ledger = Ledger::open(tmp.0.join("ledger")).unwrap();
        let mut e = sample();
        assert_eq!(ledger.list_ids().unwrap().len(), 0);
        e.base_sha = "a".repeat(64);
        ledger.record(&e).unwrap();
        assert_eq!(ledger.list_ids().unwrap().len(), 1);
        e.base_sha = "f".repeat(64);
        ledger.record(&e).unwrap();
        assert_eq!(ledger.list_ids().unwrap().len(), 2);
    }

    #[test]
    fn verify_detects_tampering() {
        let tmp = TempDir::new("verify");
        let ledger = Ledger::open(tmp.0.join("ledger")).unwrap();
        let e = sample();
        let id = ledger.record(&e).unwrap();
        assert!(ledger.verify(&id).unwrap());
        // Tamper with the stored object on disk.
        let path = tmp
            .0
            .join("ledger")
            .join("objects")
            .join(format!("{id}.json"));
        let mut bytes = std::fs::read(&path).unwrap();
        // Flip a byte inside the base_sha value.
        let pos = bytes.iter().position(|b| *b == b'a').unwrap();
        bytes[pos] = b'b';
        std::fs::write(&path, bytes).unwrap();
        assert!(
            !ledger.verify(&id).unwrap(),
            "tampered object must fail verify"
        );
    }

    #[test]
    fn fixture_episodes_are_excludable_from_verified_counts() {
        let tmp = TempDir::new("fixture");
        let ledger = Ledger::open(tmp.0.join("ledger")).unwrap();
        let mut accepted = sample();
        accepted.status = EpisodeStatus::Accepted;
        let mut fixture = sample();
        fixture.base_sha = "d".repeat(64);
        fixture.status = EpisodeStatus::Fixture;
        ledger.record(&accepted).unwrap();
        ledger.record(&fixture).unwrap();
        // Verified counts filter on accepted; fixtures never appear there.
        let verified = ledger.list_by_status(EpisodeStatus::Accepted).unwrap();
        assert_eq!(verified.len(), 1);
        assert_ne!(verified[0].episode_id, fixture.content_hash().unwrap());
        // Fixtures are still recorded and retrievable, just not counted.
        let fixtures = ledger.list_by_status(EpisodeStatus::Fixture).unwrap();
        assert_eq!(fixtures.len(), 1);
        assert_eq!(ledger.list_ids().unwrap().len(), 2);
    }

    #[test]
    fn record_refuses_invalid_episode() {
        let tmp = TempDir::new("invalid");
        let ledger = Ledger::open(tmp.0.join("ledger")).unwrap();
        let mut e = sample();
        e.base_sha = "bad".into();
        let err = ledger.record(&e).unwrap_err().to_string();
        assert!(err.contains("base_sha"), "refusal names the field: {err}");
        assert!(ledger.list_ids().unwrap().is_empty(), "nothing recorded");
    }
}
