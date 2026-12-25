//! Case-based retrieval over the edit-episode ledger.
//!
//! Given a failure signature (a short text describing a model failure), rank
//! ledger episodes by semantic similarity to their recorded failure
//! signatures, so a previously verified edit can be *reused* for a new,
//! similar failure. Local only — no external egress.
//!
//! This is the retrieval **baseline** required by the DoD. It is
//! infrastructure, not a capability row: without a real held-out failure
//! cluster with a deterministic repro (Row B), retrieval can be exercised and
//! its precision measured only against fixture episodes, which are excluded
//! from verified counts.
//!
//! Two properties are demonstrated by the tests:
//!
//! - **Semantic ranking beats chance.** `retrieve` ranks episodes by Jaccard
//!   similarity of their signature/target tokens; `random_control` is a
//!   seeded, semantics-free ablation that must sit at chance.
//! - **Time split forbids future leakage.** `time_split` returns the earliest
//!   `corpus_n` episodes (index order = recording order) as the retrieval
//!   corpus; a query whose only match is a *later* episode must retrieve
//!   nothing from the corpus.

use serde::Serialize;

use super::episode::{EditEpisode, EpisodeStatus, StoredEpisode};
use super::ledger::Ledger;

/// Split a string into lowercase alphanumeric tokens.
fn tokens(s: &str) -> Vec<String> {
    s.to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_string())
        .collect()
}

/// Jaccard similarity between a query signature and an episode's signature +
/// candidate targets. Returns `0.0` when either side has no tokens.
pub fn similarity(query: &str, episode: &EditEpisode) -> f32 {
    let q: std::collections::HashSet<String> = tokens(query).into_iter().collect();
    if q.is_empty() {
        return 0.0;
    }
    let mut e: std::collections::HashSet<String> =
        tokens(episode.failure_signature.as_deref().unwrap_or(""))
            .into_iter()
            .collect();
    for t in &episode.candidate.targets {
        e.extend(tokens(t));
    }
    if e.is_empty() {
        return 0.0;
    }
    let inter = q.intersection(&e).count();
    let union = q.union(&e).count();
    if union == 0 {
        0.0
    } else {
        inter as f32 / union as f32
    }
}

/// A ranked retrieval hit.
#[derive(Debug, Clone, Serialize)]
pub struct Hit {
    pub episode_id: String,
    /// Similarity score. `0.0` for the semantics-free random control.
    pub score: f32,
    pub status: String,
    pub signature: Option<String>,
}

fn hit_of(stored: &StoredEpisode, score: f32) -> Hit {
    Hit {
        episode_id: stored.episode_id.clone(),
        score,
        status: stored.episode.status.as_str().to_string(),
        signature: stored.episode.failure_signature.clone(),
    }
}

/// Retrieve the top-`k` episodes for a query signature, ranked by Jaccard
/// similarity. Only episodes with the given status are considered.
pub fn retrieve(ledger: &Ledger, query: &str, status: EpisodeStatus, k: usize) -> Vec<Hit> {
    let mut hits: Vec<Hit> = ledger
        .list_by_status(status)
        .unwrap_or_default()
        .iter()
        .map(|s| hit_of(s, similarity(query, &s.episode)))
        .filter(|h| h.score > 0.0)
        .collect();
    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    hits.truncate(k);
    hits
}

/// Stable 64-bit mix (splitmix64) so the random control is deterministic
/// across runs and platforms.
fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Semantics-free control ablation: select `k` episodes in a seeded
/// pseudo-random order, ignoring signatures entirely. Scores are `0.0`. This
/// is the "random-coordinate / random-layer" control — it must sit at chance,
/// demonstrating that semantic structure (not mere retrieval) is what makes
/// case-based reuse work.
pub fn random_control(ledger: &Ledger, k: usize, seed: u64) -> Vec<Hit> {
    let episodes = ledger
        .list_by_status(EpisodeStatus::Accepted)
        .unwrap_or_default();
    let mut keyed: Vec<(u64, StoredEpisode)> = episodes
        .into_iter()
        .enumerate()
        .map(|(i, e)| (splitmix64(seed ^ (i as u64)), e))
        .collect();
    keyed.sort_by_key(|(h, _)| *h);
    keyed
        .into_iter()
        .take(k)
        .map(|(_, e)| hit_of(&e, 0.0))
        .collect()
}

/// Time split: the earliest `corpus_n` episodes (index order = recording
/// order) form the retrieval corpus; the rest are held out. Retrieval over the
/// corpus can never see a later-recorded episode, so a query whose only match
/// is in the held-out tail must retrieve nothing.
pub fn time_split(
    ledger: &Ledger,
    corpus_n: usize,
) -> anyhow::Result<(Vec<StoredEpisode>, Vec<StoredEpisode>)> {
    let ids = ledger.list_ids()?;
    let mut all = Vec::with_capacity(ids.len());
    for id in &ids {
        all.push(ledger.show(id)?);
    }
    let corpus_n = corpus_n.min(all.len());
    Ok((all[..corpus_n].to_vec(), all[corpus_n..].to_vec()))
}

/// Retrieve over an explicit corpus (used by the time-split evaluation so the
/// corpus is exactly the pre-cutoff episodes).
pub fn retrieve_in(corpus: &[StoredEpisode], query: &str, k: usize) -> Vec<Hit> {
    let mut hits: Vec<Hit> = corpus
        .iter()
        .map(|s| hit_of(s, similarity(query, &s.episode)))
        .filter(|h| h.score > 0.0)
        .collect();
    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    hits.truncate(k);
    hits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::episode::{Candidate, CandidateKind};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir(std::path::PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "ferrisres_retrieval_{}_{}_{}",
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

    fn episode(signature: Option<&str>, targets: &[&str]) -> EditEpisode {
        EditEpisode {
            base_sha: "a".repeat(64),
            tokenizer_sha: None,
            parent_overlay_sha: None,
            failure_signature: signature.map(|s| s.to_string()),
            repro_sha: None,
            session_log_hashes: vec![],
            evidence_hashes: vec![],
            candidate: Candidate {
                kind: CandidateKind::SparseDelta,
                targets: targets.iter().map(|t| t.to_string()).collect(),
                nnz_or_rank: Some(1),
                delta_sha: Some("c".repeat(64)),
            },
            controls: Default::default(),
            oracle: Default::default(),
            canary: Default::default(),
            status: EpisodeStatus::Accepted,
            cost: Default::default(),
        }
    }

    fn populated_ledger(tag: &str, sigs: &[Option<&str>]) -> (TempDir, Ledger) {
        let dir = TempDir::new(tag);
        let ledger = Ledger::open(&dir.0).unwrap();
        for sig in sigs {
            ledger.record(&episode(*sig, &["blk.0.q_proj"])).unwrap();
        }
        (dir, ledger)
    }

    #[test]
    fn similarity_is_jaccard_over_tokens() {
        let e = episode(Some("tokenizer mismatch in BPE"), &["blk.0.q_proj"]);
        // Query tokens: {tokenizer, mismatch} -> 2.
        // Episode tokens: {tokenizer, mismatch, in, bpe} (signature) plus
        // {blk, 0, q, proj} (target) -> 8.
        // Intersection = 2, union = 8 -> Jaccard = 2/8 = 0.25.
        let s = similarity("tokenizer mismatch", &e);
        assert!((s - 2.0 / 8.0).abs() < 1e-6, "got {s}");
        // No overlap.
        assert_eq!(similarity("quantization overflow", &e), 0.0);
        // Empty query.
        assert_eq!(similarity("", &e), 0.0);
    }

    #[test]
    fn retrieve_ranks_the_semantically_closest_episode_first() {
        let (_dir, ledger) = populated_ledger(
            "rank",
            &[
                Some("quantization overflow in K-quant blocks"),
                Some("tokenizer mismatch in the BPE pre-tokenizer"),
                Some("attention mask bug for causal decoding"),
            ],
        );
        let hits = retrieve(
            &ledger,
            "tokenizer mismatch with BPE",
            EpisodeStatus::Accepted,
            3,
        );
        assert!(!hits.is_empty());
        assert!(
            hits[0].signature.as_deref().unwrap().contains("tokenizer"),
            "top hit should be the tokenizer episode, got {:?}",
            hits[0].signature
        );
        // Scores are monotonically non-increasing.
        for w in hits.windows(2) {
            assert!(w[0].score >= w[1].score);
        }
    }

    #[test]
    fn random_control_is_deterministic_and_semantics_free() {
        let (_dir, ledger) = populated_ledger(
            "control",
            &[
                Some("tokenizer mismatch"),
                Some("quantization overflow"),
                Some("attention mask bug"),
            ],
        );
        let a = random_control(&ledger, 3, 42);
        let b = random_control(&ledger, 3, 42);
        assert_eq!(
            a.iter().map(|h| &h.episode_id).collect::<Vec<_>>(),
            b.iter().map(|h| &h.episode_id).collect::<Vec<_>>(),
            "same seed must give the same order"
        );
        assert!(a.iter().all(|h| h.score == 0.0), "control scores are 0.0");
        // A different seed reorders (with high probability over 3 episodes).
        let c = random_control(&ledger, 3, 7);
        assert_ne!(
            a.iter().map(|h| &h.episode_id).collect::<Vec<_>>(),
            c.iter().map(|h| &h.episode_id).collect::<Vec<_>>(),
            "different seed should give a different order"
        );
    }

    #[test]
    fn random_control_sits_at_chance_while_semantic_retrieval_is_exact() {
        // One correct episode among N; over many seeds the control picks the
        // correct one ~1/N of the time, while semantic retrieval is exact.
        let (_dir, ledger) = populated_ledger(
            "chance",
            &[
                Some("tokenizer mismatch"),
                Some("quantization overflow"),
                Some("attention mask bug"),
                Some("sampler temperature handling"),
            ],
        );
        let correct_id = ledger
            .list_by_status(EpisodeStatus::Accepted)
            .unwrap()
            .into_iter()
            .find(|s| {
                s.episode
                    .failure_signature
                    .as_deref()
                    .unwrap()
                    .contains("tokenizer")
            })
            .map(|s| s.episode_id)
            .unwrap();
        let mut control_hits = 0;
        for seed in 0..200u64 {
            let hits = random_control(&ledger, 1, seed);
            if hits
                .first()
                .map(|h| h.episode_id == correct_id)
                .unwrap_or(false)
            {
                control_hits += 1;
            }
        }
        // Chance is ~1/4 = 50 of 200; allow a wide band but require it is not
        // exact (semantic retrieval is) and not zero (it is random).
        assert!(
            (30..80).contains(&control_hits),
            "control should sit near chance (1/4), got {control_hits}/200"
        );
        let semantic = retrieve(&ledger, "tokenizer mismatch", EpisodeStatus::Accepted, 1);
        assert_eq!(
            semantic.first().map(|h| h.episode_id.as_str()),
            Some(correct_id.as_str())
        );
    }

    #[test]
    fn time_split_corpus_is_the_earliest_prefix() {
        let (_dir, ledger) = populated_ledger(
            "split",
            &[
                Some("early tokenizer mismatch"),
                Some("early quantization overflow"),
                Some("late attention mask bug"),
                Some("late sampler temperature"),
            ],
        );
        let (corpus, held_out) = time_split(&ledger, 2).unwrap();
        assert_eq!(corpus.len(), 2);
        assert_eq!(held_out.len(), 2);
        // Corpus signatures are the first two recorded.
        let corpus_sigs: Vec<String> = corpus
            .iter()
            .map(|s| s.episode.failure_signature.clone().unwrap_or_default())
            .collect();
        assert!(corpus_sigs[0].starts_with("early"));
        assert!(corpus_sigs[1].starts_with("early"));
        assert!(held_out[0]
            .episode
            .failure_signature
            .as_deref()
            .unwrap()
            .starts_with("late"));
    }

    #[test]
    fn time_split_forbids_future_leakage() {
        let (_dir, ledger) = populated_ledger(
            "leak",
            &[
                Some("early tokenizer mismatch"),
                Some("early quantization overflow"),
                Some("late attention mask bug"),
            ],
        );
        let (corpus, _held_out) = time_split(&ledger, 2).unwrap();
        // A query whose only overlap is with the LATE episode must retrieve
        // nothing from the corpus (no future leakage).
        let hits = retrieve_in(&corpus, "late attention mask bug", 3);
        assert!(
            hits.is_empty(),
            "corpus retrieval leaked a future episode: {:?}",
            hits.iter().map(|h| &h.signature).collect::<Vec<_>>()
        );
        // A query matching an EARLY episode retrieves it from the corpus.
        let hits = retrieve_in(&corpus, "early tokenizer mismatch", 3);
        assert!(!hits.is_empty());
        assert!(hits[0].signature.as_deref().unwrap().contains("tokenizer"));
    }
}
