//! Episodic Memory — event-based experience storage for self-extending models.
//!
//! Unlike ConceptMap (semantic memory — stores facts/skills), EpisodicMemory stores
//! *experiences*: what happened, what was attempted, what the outcome was, and what
//! can be learned from it.
//!
//! Key principles (from episodic_memory.md research):
//!   1. Event-based, not token-based — stores salient events, not every token
//!   2. Sparse — importance filter rejects mundane experiences
//!   3. Content-based retrieval — find similar past situations via embedding
//!   4. Editable/compressible — similar episodes merge into generalized ones
//!   5. Tool-connected — episodes record tool usage traces
//!   6. Supports meta-learning — tracking improvement over time
//!   7. Multi-modal — can store text, code, structured data
//!   8. Persistent — save/load across sessions
//!   9. Safe/bounded — capacity limits, quality gates
//!  10. Curriculum-generating — high-uncertainty episodes become practice targets

use std::collections::VecDeque;
use std::path::Path;

/// How a tool was used within an episode.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ToolTrace {
    /// Name of the tool invoked.
    pub tool_name: String,
    /// Arguments passed to the tool.
    pub args: String,
    /// Output from the tool.
    pub output: String,
    /// Whether the tool call succeeded.
    pub success: bool,
    /// Step number within the plan (0-indexed).
    pub step: usize,
}

/// Outcome of an episode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum EpisodeOutcome {
    /// Goal achieved, quality above threshold.
    Success,
    /// Partially achieved, quality above minimum but below ideal.
    PartialSuccess,
    /// Failed to achieve goal.
    Failure,
}

impl EpisodeOutcome {
    /// Numerical score for importance computation.
    pub fn weight(&self) -> f32 {
        match self {
            EpisodeOutcome::Success => 0.5,
            EpisodeOutcome::PartialSuccess => 0.8, // More informative than pure success
            EpisodeOutcome::Failure => 1.0,        // Failures are most informative
        }
    }
}

/// A single episodic memory — one salient event.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Episode {
    /// Unique identifier (monotonically increasing).
    pub id: u64,
    /// Embedding of the context/prompt (for content-based retrieval).
    pub context_embedding: Vec<f32>,
    /// The original prompt or situation that triggered this episode.
    pub prompt: String,
    /// Tools used during this episode, in order.
    pub tools_used: Vec<ToolTrace>,
    /// Description of the plan that was executed (if any).
    pub plan_description: Option<String>,
    /// The final output/response.
    pub output: String,
    /// Outcome classification.
    pub outcome: EpisodeOutcome,
    /// MirrorTest quality score (0.0–1.0).
    pub quality_score: f32,
    /// Average logit entropy during generation (higher = more uncertain).
    pub logit_entropy: f32,
    /// Model's confidence in its output (0.0–1.0).
    pub confidence: f32,
    /// Computed importance score (0.0–1.0).
    pub importance: f32,
    /// Timestamp (seconds since epoch).
    pub timestamp: u64,
    /// Tags for categorical retrieval.
    pub tags: Vec<String>,
    /// If this episode was produced by compressing others, these are the source IDs.
    pub compressed_from: Vec<u64>,
    /// Whether this episode has been "consolidated" (replayed for learning).
    pub consolidated: bool,
}

impl Episode {
    /// Compute the importance score from intrinsic properties.
    ///
    /// importance = surprise × uncertainty × outcome_magnitude
    ///
    /// - surprise: 1 - confidence (low confidence = high surprise)
    /// - uncertainty: entropy normalized to [0, 1]
    /// - outcome_magnitude: failure=1.0, partial=0.8, success=0.5
    pub fn compute_importance(&mut self) {
        let surprise = 1.0 - self.confidence;
        let uncertainty = (self.logit_entropy / 5.0).min(1.0); // Normalize entropy
        let magnitude = self.outcome.weight();

        self.importance = (surprise * uncertainty * magnitude).clamp(0.0, 1.0);
    }
}

/// Why a write was not admitted to retrieval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RejectionReason {
    /// The episode's importance was below the configured threshold.
    BelowImportanceThreshold,
}

impl RejectionReason {
    /// Stable name for logs and inspection output.
    pub fn as_str(self) -> &'static str {
        match self {
            RejectionReason::BelowImportanceThreshold => "below_importance_threshold",
        }
    }
}

impl std::fmt::Display for RejectionReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A write that `store` refused to admit to retrieval.
///
/// The episode is retained so the decision can be inspected later. It is not
/// part of `retrieve`, `len` or `stats`; this is an audit record, not memory
/// that the model can recall.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RejectedWrite {
    /// The episode whose write was rejected. It never received an id.
    pub episode: Episode,
    /// Why the write was rejected.
    pub reason: RejectionReason,
    /// The importance that failed the threshold.
    pub importance: f32,
    /// The threshold it failed.
    pub threshold: f32,
}

/// Upper bound on retained rejected writes. The oldest is evicted first.
pub const MAX_DEFERRED: usize = 256;

/// Result of retrieving episodes from memory.
#[derive(Debug, Clone)]
pub struct RetrievedEpisode {
    /// The retrieved episode.
    pub episode: Episode,
    /// Similarity score to the query.
    pub similarity: f32,
}

/// Configuration for episodic memory.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EpisodicMemoryConfig {
    /// Embedding dimension for context vectors.
    pub embedding_dim: usize,
    /// Maximum number of recent episodes to keep in the fast buffer.
    pub recent_capacity: usize,
    /// Maximum total episodes (recent + persistent).
    pub max_episodes: usize,
    /// Importance threshold below which episodes are not stored.
    pub importance_threshold: f32,
    /// Cosine similarity threshold for compression (merge if > this).
    pub compression_similarity: f32,
    /// Recency bias: weight multiplier for more recent episodes during retrieval.
    pub recency_bias: f32,
    /// Maximum number of episodes returned by retrieval.
    pub max_retrieved: usize,
}

impl Default for EpisodicMemoryConfig {
    fn default() -> Self {
        Self {
            embedding_dim: 64,
            recent_capacity: 100,
            max_episodes: 10000,
            importance_threshold: 0.1,
            compression_similarity: 0.85,
            recency_bias: 0.1,
            max_retrieved: 10,
        }
    }
}

/// Episodic Memory — event-based experience storage.
///
/// Two-tier architecture:
/// - Recent buffer: VecDeque of the last N episodes (fast, in-memory)
/// - Persistent store: all episodes, including compressed/generalized ones
pub struct EpisodicMemory {
    config: EpisodicMemoryConfig,
    /// Fast-access buffer of recent episodes.
    recent: VecDeque<Episode>,
    /// Full persistent store (includes compressed episodes).
    persistent: Vec<Episode>,
    /// Monotonically increasing ID counter.
    next_id: u64,
    /// Total number of episodes stored (for stats).
    total_stored: u64,
    /// Number of episodes that were compressed away.
    total_compressed: u64,
    /// Writes that were rejected, oldest first, bounded by `MAX_DEFERRED`.
    /// Inspection only: `retrieve` never sees these.
    deferred: VecDeque<RejectedWrite>,
    /// Cumulative number of rejected writes, including evicted ones.
    total_rejected: u64,
}

impl EpisodicMemory {
    /// Create a new episodic memory with the given configuration.
    pub fn new(config: EpisodicMemoryConfig) -> Self {
        Self {
            config,
            recent: VecDeque::with_capacity(100),
            persistent: Vec::with_capacity(1000),
            next_id: 1,
            total_stored: 0,
            total_compressed: 0,
            deferred: VecDeque::new(),
            total_rejected: 0,
        }
    }

    /// Store a new episode.
    ///
    /// Returns the episode ID, or None if the episode was below the importance
    /// threshold. A rejected write is not discarded: the episode, the reason
    /// and the importance that failed are kept in the bounded deferred buffer
    /// (see [`deferred`](Self::deferred)) and counted in
    /// [`total_rejected`](Self::total_rejected).
    pub fn store(&mut self, mut episode: Episode) -> Option<u64> {
        // Compute importance if not already set
        if episode.importance == 0.0 {
            episode.compute_importance();
        }

        // Filter by importance
        if episode.importance < self.config.importance_threshold {
            let reason = RejectionReason::BelowImportanceThreshold;
            let importance = episode.importance;
            let threshold = self.config.importance_threshold;

            // Retain the rejected write so the refusal is inspectable. The
            // buffer is bounded: the oldest record is evicted first.
            if self.deferred.len() >= MAX_DEFERRED {
                self.deferred.pop_front();
            }
            self.deferred.push_back(RejectedWrite {
                episode,
                reason,
                importance,
                threshold,
            });
            self.total_rejected += 1;

            tracing::warn!(
                event = "episode_rejected",
                reason = reason.as_str(),
                importance,
                threshold,
                deferred_len = self.deferred.len(),
                total_rejected = self.total_rejected,
                "Episode below importance threshold; rejected write retained for inspection"
            );
            return None;
        }

        // Assign ID and timestamp
        episode.id = self.next_id;
        self.next_id += 1;
        self.total_stored += 1;

        if episode.timestamp == 0 {
            episode.timestamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
        }

        let id = episode.id;

        // Add to recent buffer
        if self.recent.len() >= self.config.recent_capacity {
            // Evict oldest from recent (stays in persistent)
            if let Some(evicted) = self.recent.pop_front() {
                self.persistent.push(evicted);
            }
        }
        self.recent.push_back(episode);

        tracing::debug!(
            event = "episode_stored",
            id,
            importance = self.recent.back().map(|e| e.importance).unwrap_or(0.0),
            outcome = ?self.recent.back().map(|e| e.outcome).unwrap_or(EpisodeOutcome::Success),
            "Stored episode"
        );

        Some(id)
    }

    /// Retrieve episodes similar to a query embedding.
    ///
    /// Uses cosine similarity with a recency bias to favor recent experiences.
    pub fn retrieve(&self, query_embedding: &[f32], top_k: usize) -> Vec<RetrievedEpisode> {
        let top_k = top_k.min(self.config.max_retrieved).max(1);
        let query_norm = norm(query_embedding);
        if query_norm < 1e-8 {
            return Vec::new();
        }

        let mut scored: Vec<RetrievedEpisode> = Vec::new();

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let score_episode = |ep: &Episode| -> f32 {
            let sim = cosine_similarity(query_embedding, &ep.context_embedding);
            // Recency bias: exponential decay
            let age_secs = now.saturating_sub(ep.timestamp) as f32;
            let age_hours = age_secs / 3600.0;
            let recency_factor = (-self.config.recency_bias * age_hours).exp();
            // Combine: similarity weighted by recency and importance
            sim * (0.7 + 0.3 * recency_factor) * (0.5 + 0.5 * ep.importance)
        };

        // Score recent episodes
        for ep in &self.recent {
            scored.push(RetrievedEpisode {
                similarity: score_episode(ep),
                episode: ep.clone(),
            });
        }

        // Score persistent episodes
        for ep in &self.persistent {
            scored.push(RetrievedEpisode {
                similarity: score_episode(ep),
                episode: ep.clone(),
            });
        }

        // Sort by similarity descending
        scored.sort_by(|a, b| {
            b.similarity
                .partial_cmp(&a.similarity)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(top_k);

        scored
    }

    /// Retrieve all episodes where a specific tool was used.
    pub fn retrieve_by_tool(&self, tool_name: &str, top_k: usize) -> Vec<RetrievedEpisode> {
        let top_k = top_k.min(self.config.max_retrieved).max(1);
        let mut results = Vec::new();

        let check =
            |ep: &Episode| -> bool { ep.tools_used.iter().any(|t| t.tool_name == tool_name) };

        for ep in self.recent.iter().chain(self.persistent.iter()) {
            if check(ep) {
                results.push(RetrievedEpisode {
                    similarity: 1.0, // Exact match
                    episode: ep.clone(),
                });
            }
        }

        // Sort by recency (newest first)
        results.sort_by(|a, b| b.episode.timestamp.cmp(&a.episode.timestamp));
        results.truncate(top_k);
        results
    }

    /// Retrieve failure episodes for contexts similar to the query.
    ///
    /// Useful for avoiding past mistakes.
    pub fn retrieve_failures(
        &self,
        query_embedding: &[f32],
        top_k: usize,
    ) -> Vec<RetrievedEpisode> {
        let top_k = top_k.min(self.config.max_retrieved).max(1);
        let mut scored = Vec::new();

        let check = |ep: &Episode| {
            matches!(
                ep.outcome,
                EpisodeOutcome::Failure | EpisodeOutcome::PartialSuccess
            )
        };

        for ep in self.recent.iter().chain(self.persistent.iter()) {
            if check(ep) {
                let sim = cosine_similarity(query_embedding, &ep.context_embedding);
                scored.push(RetrievedEpisode {
                    similarity: sim,
                    episode: ep.clone(),
                });
            }
        }

        scored.sort_by(|a, b| {
            b.similarity
                .partial_cmp(&a.similarity)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(top_k);
        scored
    }

    /// Retrieve episodes that are good candidates for practice (high uncertainty, recent).
    pub fn retrieve_practice_candidates(&self, top_k: usize) -> Vec<RetrievedEpisode> {
        let top_k = top_k.min(self.config.max_retrieved).max(1);
        let mut candidates = Vec::new();

        for ep in self.recent.iter().chain(self.persistent.iter()) {
            // High uncertainty and not yet consolidated
            if !ep.consolidated && ep.logit_entropy > 2.0 {
                candidates.push(RetrievedEpisode {
                    similarity: ep.importance, // Use importance as score
                    episode: ep.clone(),
                });
            }
        }

        candidates.sort_by(|a, b| {
            b.similarity
                .partial_cmp(&a.similarity)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        candidates.truncate(top_k);
        candidates
    }

    /// Compress similar episodes into generalized ones.
    ///
    /// Finds clusters of episodes with cosine similarity > threshold and merges
    /// them into a single generalized episode.
    ///
    /// Returns the number of episodes compressed.
    pub fn compress(&mut self) -> usize {
        let threshold = self.config.compression_similarity;
        let mut to_remove = std::collections::HashSet::new();
        let mut new_episodes = Vec::new();

        // Collect all episodes for clustering
        let all_episodes: Vec<&Episode> =
            self.recent.iter().chain(self.persistent.iter()).collect();

        // Simple greedy clustering: for each episode, find all similar ones
        for i in 0..all_episodes.len() {
            if to_remove.contains(&all_episodes[i].id) {
                continue;
            }

            let mut cluster = vec![all_episodes[i].id];
            for j in (i + 1)..all_episodes.len() {
                if to_remove.contains(&all_episodes[j].id) {
                    continue;
                }

                let sim = cosine_similarity(
                    &all_episodes[i].context_embedding,
                    &all_episodes[j].context_embedding,
                );

                if sim > threshold {
                    cluster.push(all_episodes[j].id);
                }
            }

            // Merge cluster if it has 3+ members
            if cluster.len() >= 3 {
                let members: Vec<&Episode> = all_episodes
                    .iter()
                    .filter(|e| cluster.contains(&e.id))
                    .copied()
                    .collect();

                // Create generalized episode
                let centroid = compute_centroid(
                    members
                        .iter()
                        .map(|e| e.context_embedding.as_slice())
                        .collect(),
                );

                let avg_quality: f32 =
                    members.iter().map(|e| e.quality_score).sum::<f32>() / members.len() as f32;
                let avg_entropy: f32 =
                    members.iter().map(|e| e.logit_entropy).sum::<f32>() / members.len() as f32;
                let avg_confidence: f32 =
                    members.iter().map(|e| e.confidence).sum::<f32>() / members.len() as f32;
                let max_importance: f32 =
                    members.iter().map(|e| e.importance).fold(0.0f32, f32::max);

                let prompts: Vec<&str> = members.iter().map(|e| e.prompt.as_str()).collect();
                let generalized_prompt = format!(
                    "[Generalized from {} episodes] {}",
                    members.len(),
                    prompts.first().unwrap_or(&""),
                );

                let mut generalized = Episode {
                    id: 0, // Will be assigned by store
                    context_embedding: centroid,
                    prompt: generalized_prompt,
                    tools_used: members.iter().flat_map(|e| e.tools_used.clone()).collect(),
                    plan_description: Some(format!(
                        "Generalized from {} similar experiences",
                        members.len(),
                    )),
                    output: String::new(),
                    outcome: if avg_quality > 0.7 {
                        EpisodeOutcome::Success
                    } else if avg_quality > 0.4 {
                        EpisodeOutcome::PartialSuccess
                    } else {
                        EpisodeOutcome::Failure
                    },
                    quality_score: avg_quality,
                    logit_entropy: avg_entropy,
                    confidence: avg_confidence,
                    importance: max_importance,
                    timestamp: members.iter().map(|e| e.timestamp).max().unwrap_or(0),
                    tags: members.iter().flat_map(|e| e.tags.clone()).collect(),
                    compressed_from: cluster.clone(),
                    consolidated: false,
                };
                generalized.compute_importance();

                new_episodes.push(generalized);
                for &id in &cluster {
                    to_remove.insert(id);
                }
            }
        }

        let compressed_count = to_remove.len();

        // Remove compressed episodes from both stores
        self.recent.retain(|e| !to_remove.contains(&e.id));
        self.persistent.retain(|e| !to_remove.contains(&e.id));

        // Add generalized episodes
        for ep in new_episodes {
            self.store(ep);
        }

        self.total_compressed += compressed_count as u64;

        if compressed_count > 0 {
            tracing::info!(
                event = "episodes_compressed",
                compressed = compressed_count,
                total_stored = self.total_stored,
                total_compressed = self.total_compressed,
                "Compressed {} episodes into generalizations",
                compressed_count,
            );
        }

        compressed_count
    }

    /// Get statistics about the episodic memory.
    pub fn stats(&self) -> EpisodicMemoryStats {
        let success_count = self
            .recent
            .iter()
            .chain(self.persistent.iter())
            .filter(|e| e.outcome == EpisodeOutcome::Success)
            .count();
        let failure_count = self
            .recent
            .iter()
            .chain(self.persistent.iter())
            .filter(|e| e.outcome == EpisodeOutcome::Failure)
            .count();
        let avg_quality = self
            .recent
            .iter()
            .chain(self.persistent.iter())
            .map(|e| e.quality_score)
            .sum::<f32>()
            / (self.len() as f32).max(1.0);

        EpisodicMemoryStats {
            total_episodes: self.len(),
            recent_count: self.recent.len(),
            persistent_count: self.persistent.len(),
            total_stored: self.total_stored,
            total_compressed: self.total_compressed,
            success_count,
            failure_count,
            avg_quality,
        }
    }

    /// Number of episodes currently in memory.
    pub fn len(&self) -> usize {
        self.recent.len() + self.persistent.len()
    }

    /// Whether memory is empty.
    pub fn is_empty(&self) -> bool {
        self.recent.is_empty() && self.persistent.is_empty()
    }

    /// Rejected writes, oldest first, bounded by [`MAX_DEFERRED`].
    ///
    /// This is an inspection view. These episodes are not returned by
    /// `retrieve`, do not count toward `len`, and are never compressed.
    pub fn deferred(&self) -> &VecDeque<RejectedWrite> {
        &self.deferred
    }

    /// Number of rejected writes currently retained in the deferred buffer.
    pub fn deferred_len(&self) -> usize {
        self.deferred.len()
    }

    /// Cumulative number of writes rejected, including records evicted from
    /// the bounded deferred buffer.
    pub fn total_rejected(&self) -> u64 {
        self.total_rejected
    }

    /// Check if we're near capacity and should compress.
    pub fn should_compress(&self) -> bool {
        self.len() > (self.config.max_episodes as f64 * 0.8) as usize
    }

    /// Mark an episode as consolidated (replayed for learning).
    pub fn mark_consolidated(&mut self, episode_id: u64) {
        for ep in self.recent.iter_mut().chain(self.persistent.iter_mut()) {
            if ep.id == episode_id {
                ep.consolidated = true;
                break;
            }
        }
    }

    /// Save episodic memory to a JSON file, atomically.
    ///
    /// The episodes are written to a sibling temporary file in the same
    /// directory, flushed to disk, then renamed over `path`. A reader therefore
    /// sees either the previous file or the complete new one, never a partial
    /// write.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let stored = Stored {
            recent: self.recent.iter().cloned().collect(),
            persistent: self.persistent.clone(),
            next_id: self.next_id,
            total_stored: self.total_stored,
            total_compressed: self.total_compressed,
            deferred: self.deferred.iter().cloned().collect(),
            total_rejected: self.total_rejected,
        };

        let json = serde_json::to_vec(&stored)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        let tmp_path = sibling_temp_path(path);
        let write = (|| -> std::io::Result<()> {
            use std::io::Write;
            let mut file = std::fs::File::create(&tmp_path)?;
            file.write_all(&json)?;
            file.sync_all()?;
            Ok(())
        })();
        if let Err(err) = write {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err);
        }
        if let Err(err) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err);
        }

        Ok(())
    }

    /// Load episodic memory from a JSON file.
    ///
    /// A missing file is not an error: it yields an empty memory with the given
    /// configuration, so a first run and a run after eviction behave alike.
    /// `next_id` is kept ahead of every stored id so that a later `store` cannot
    /// reuse an id from the loaded file.
    pub fn load(path: &Path, config: EpisodicMemoryConfig) -> std::io::Result<Self> {
        let reader = match std::fs::File::open(path) {
            Ok(file) => std::io::BufReader::new(file),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Self::new(config)),
            Err(err) => return Err(err),
        };
        let stored: Stored = serde_json::from_reader(reader)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

        let highest_id = stored
            .recent
            .iter()
            .chain(stored.persistent.iter())
            .map(|e| e.id)
            .max()
            .unwrap_or(0);

        Ok(Self {
            config,
            recent: stored.recent.into_iter().collect(),
            persistent: stored.persistent,
            next_id: stored.next_id.max(highest_id.saturating_add(1)).max(1),
            total_stored: stored.total_stored,
            total_compressed: stored.total_compressed,
            deferred: stored.deferred.into_iter().collect(),
            total_rejected: stored.total_rejected,
        })
    }

    /// Get an episode by ID.
    pub fn get(&self, id: u64) -> Option<&Episode> {
        self.recent
            .iter()
            .chain(self.persistent.iter())
            .find(|e| e.id == id)
    }

    /// Get a mutable reference to an episode by ID.
    pub fn get_mut(&mut self, id: u64) -> Option<&mut Episode> {
        self.recent
            .iter_mut()
            .chain(self.persistent.iter_mut())
            .find(|e| e.id == id)
    }

    /// Iterate over all episodes.
    pub fn iter(&self) -> impl Iterator<Item = &Episode> {
        self.recent.iter().chain(self.persistent.iter())
    }

    /// Get the configuration.
    pub fn config(&self) -> &EpisodicMemoryConfig {
        &self.config
    }
}

/// On-disk form of an `EpisodicMemory`. The configuration is supplied by the
/// caller of `load`, so it is not stored here. Fields added after the first
/// on-disk format default, so an older file still loads.
#[derive(serde::Serialize, serde::Deserialize)]
struct Stored {
    recent: Vec<Episode>,
    persistent: Vec<Episode>,
    next_id: u64,
    total_stored: u64,
    total_compressed: u64,
    #[serde(default)]
    deferred: Vec<RejectedWrite>,
    #[serde(default)]
    total_rejected: u64,
}

/// Temporary path beside `path`, in the same directory so `rename` is atomic.
fn sibling_temp_path(path: &Path) -> std::path::PathBuf {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "episodic.json".to_string());
    let tmp = format!("{}.{}.tmp", name, std::process::id());
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp),
        _ => std::path::PathBuf::from(tmp),
    }
}

/// Statistics about episodic memory.
#[derive(Debug, Clone)]
pub struct EpisodicMemoryStats {
    pub total_episodes: usize,
    pub recent_count: usize,
    pub persistent_count: usize,
    pub total_stored: u64,
    pub total_compressed: u64,
    pub success_count: usize,
    pub failure_count: usize,
    pub avg_quality: f32,
}

impl std::fmt::Display for EpisodicMemoryStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "EpisodicMemory: {} episodes ({} recent, {} persistent), {} stored total, {} compressed, success={}/{} (avg quality {:.2})",
            self.total_episodes,
            self.recent_count,
            self.persistent_count,
            self.total_stored,
            self.total_compressed,
            self.success_count,
            self.success_count + self.failure_count,
            self.avg_quality,
        )
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let a_norm = norm(a);
    let b_norm = norm(b);
    if a_norm < 1e-8 || b_norm < 1e-8 {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    dot / (a_norm * b_norm)
}

fn compute_centroid(embeddings: Vec<&[f32]>) -> Vec<f32> {
    if embeddings.is_empty() {
        return Vec::new();
    }
    let dim = embeddings[0].len();
    let mut centroid = vec![0.0f32; dim];
    for emb in &embeddings {
        for (i, &v) in emb.iter().enumerate() {
            centroid[i] += v;
        }
    }
    let n = embeddings.len() as f32;
    for v in centroid.iter_mut() {
        *v /= n;
    }
    // Normalize
    let n = norm(&centroid);
    if n > 1e-8 {
        for v in centroid.iter_mut() {
            *v /= n;
        }
    }
    centroid
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_embedding(dim: usize, seed: f32) -> Vec<f32> {
        let mut emb = vec![0.0f32; dim];
        for (i, v) in emb.iter_mut().enumerate() {
            *v = ((seed + i as f32) * 0.1).sin();
        }
        let n = norm(&emb);
        if n > 1e-8 {
            for v in emb.iter_mut() {
                *v /= n;
            }
        }
        emb
    }

    fn make_episode(
        id: u64,
        prompt: &str,
        embedding_seed: f32,
        outcome: EpisodeOutcome,
    ) -> Episode {
        Episode {
            id,
            context_embedding: make_embedding(64, embedding_seed),
            prompt: prompt.to_string(),
            tools_used: vec![],
            plan_description: None,
            output: format!("output for {}", prompt),
            outcome,
            quality_score: match outcome {
                EpisodeOutcome::Success => 0.9,
                EpisodeOutcome::PartialSuccess => 0.6,
                EpisodeOutcome::Failure => 0.2,
            },
            logit_entropy: 2.5,
            confidence: match outcome {
                EpisodeOutcome::Success => 0.9,
                EpisodeOutcome::PartialSuccess => 0.6,
                EpisodeOutcome::Failure => 0.3,
            },
            importance: 0.5,
            timestamp: 1000 + id,
            tags: vec!["test".into()],
            compressed_from: vec![],
            consolidated: false,
        }
    }

    #[test]
    fn test_store_and_retrieve() {
        let mut mem = EpisodicMemory::new(EpisodicMemoryConfig {
            embedding_dim: 64,
            importance_threshold: 0.0,
            ..Default::default()
        });

        let ep = make_episode(0, "sort algorithm", 1.0, EpisodeOutcome::Success);
        let query = ep.context_embedding.clone();
        mem.store(ep).unwrap();

        let results = mem.retrieve(&query, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].episode.prompt, "sort algorithm");
    }

    #[test]
    fn test_importance_filter() {
        let mut mem = EpisodicMemory::new(EpisodicMemoryConfig {
            importance_threshold: 0.5,
            ..Default::default()
        });

        // Low importance → rejected
        let mut low = make_episode(0, "low", 1.0, EpisodeOutcome::Success);
        low.importance = 0.1;
        low.confidence = 0.99;
        low.logit_entropy = 0.1;
        assert!(mem.store(low).is_none());

        // High importance → accepted
        let mut high = make_episode(0, "high", 2.0, EpisodeOutcome::Failure);
        high.importance = 0.8;
        assert!(mem.store(high).is_some());
    }

    #[test]
    fn store_never_discards_silently() {
        let mut mem = EpisodicMemory::new(EpisodicMemoryConfig {
            importance_threshold: 0.5,
            ..Default::default()
        });

        let mut low = make_episode(0, "forgotten fact", 1.0, EpisodeOutcome::Success);
        low.importance = 0.1;
        let query = low.context_embedding.clone();

        assert_eq!(mem.store(low), None, "below threshold is not admitted");
        assert_eq!(mem.deferred_len(), 1, "the rejection is retained");
        assert_eq!(mem.total_rejected(), 1, "the rejection is counted");

        let record = mem.deferred().back().expect("a rejection record exists");
        assert_eq!(record.episode.prompt, "forgotten fact");
        assert_eq!(record.reason, RejectionReason::BelowImportanceThreshold);
        assert!(
            (record.importance - 0.1).abs() < 1e-6,
            "the record carries the importance that failed, got {}",
            record.importance
        );
        assert!(
            record.importance < record.threshold,
            "the record names the threshold it failed"
        );

        assert!(
            mem.retrieve(&query, 5).is_empty(),
            "a rejected write must not reach retrieval"
        );
        assert_eq!(mem.len(), 0, "a rejected write does not count as stored");
        assert!(!mem.deferred().is_empty());
    }

    #[test]
    fn deferred_writes_survive_save_and_load() {
        let path = unique_temp_path("deferred");
        let config = EpisodicMemoryConfig {
            importance_threshold: 0.5,
            ..Default::default()
        };

        let mut mem = EpisodicMemory::new(config.clone());
        let mut low = make_episode(0, "rejected across restart", 1.0, EpisodeOutcome::Success);
        low.importance = 0.05;
        assert!(mem.store(low).is_none());
        mem.save(&path).unwrap();

        let loaded = EpisodicMemory::load(&path, config).unwrap();
        assert_eq!(
            loaded.deferred_len(),
            1,
            "the rejection survives the restart"
        );
        assert_eq!(loaded.total_rejected(), 1);

        let record = loaded.deferred().back().expect("a rejection record exists");
        assert_eq!(record.episode.prompt, "rejected across restart");
        assert_eq!(record.reason, RejectionReason::BelowImportanceThreshold);
        assert!((record.importance - 0.05).abs() < 1e-6);
        assert_eq!(loaded.len(), 0, "the rejection is not a stored episode");

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn deferred_buffer_is_bounded() {
        let mut mem = EpisodicMemory::new(EpisodicMemoryConfig {
            importance_threshold: 0.5,
            ..Default::default()
        });

        for i in 0..(MAX_DEFERRED + 5) {
            let mut low = make_episode(
                0,
                &format!("rejected {}", i),
                i as f32,
                EpisodeOutcome::Success,
            );
            low.importance = 0.01;
            assert!(mem.store(low).is_none());
        }

        assert_eq!(mem.deferred_len(), MAX_DEFERRED, "the buffer is capped");
        assert_eq!(mem.total_rejected(), (MAX_DEFERRED + 5) as u64);
        assert_eq!(
            mem.deferred().front().unwrap().episode.prompt,
            "rejected 5",
            "oldest records are evicted first"
        );
        assert_eq!(
            mem.deferred().back().unwrap().episode.prompt,
            format!("rejected {}", MAX_DEFERRED + 4)
        );
    }

    #[test]
    fn test_importance_computation() {
        let mut ep = make_episode(0, "test", 1.0, EpisodeOutcome::Failure);
        ep.confidence = 0.2; // Low confidence = high surprise
        ep.logit_entropy = 4.0; // High entropy
        ep.compute_importance();

        // surprise = 0.8, uncertainty = 0.8, outcome_weight = 1.0
        let expected = 0.8 * 0.8 * 1.0;
        assert!(
            (ep.importance - expected).abs() < 0.01,
            "Expected {}, got {}",
            expected,
            ep.importance
        );
    }

    #[test]
    fn test_retrieve_by_tool() {
        let mut mem = EpisodicMemory::new(EpisodicMemoryConfig {
            importance_threshold: 0.0,
            ..Default::default()
        });

        let mut ep1 = make_episode(0, "calc", 1.0, EpisodeOutcome::Success);
        ep1.tools_used.push(ToolTrace {
            tool_name: "calm_execute".into(),
            args: "add 3 5".into(),
            output: "8".into(),
            success: true,
            step: 0,
        });
        mem.store(ep1).unwrap();

        let ep2 = make_episode(0, "other", 2.0, EpisodeOutcome::Success);
        mem.store(ep2).unwrap();

        let results = mem.retrieve_by_tool("calm_execute", 5);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].episode.prompt, "calc");
    }

    #[test]
    fn test_retrieve_failures() {
        let mut mem = EpisodicMemory::new(EpisodicMemoryConfig {
            importance_threshold: 0.0,
            ..Default::default()
        });

        let success = make_episode(0, "good", 1.0, EpisodeOutcome::Success);
        let failure = make_episode(0, "bad", 1.0, EpisodeOutcome::Failure);
        let query = failure.context_embedding.clone();

        mem.store(success).unwrap();
        mem.store(failure).unwrap();

        let results = mem.retrieve_failures(&query, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].episode.prompt, "bad");
    }

    #[test]
    fn test_compression() {
        let mut mem = EpisodicMemory::new(EpisodicMemoryConfig {
            importance_threshold: 0.0,
            compression_similarity: 0.8,
            recent_capacity: 100,
            ..Default::default()
        });

        // Store 5 very similar episodes
        for i in 0..5 {
            let mut ep = make_episode(0, &format!("similar {}", i), 1.0, EpisodeOutcome::Success);
            // Tiny perturbation so they cluster but are different
            ep.context_embedding[0] += (i as f32) * 0.001;
            mem.store(ep).unwrap();
        }

        // Store 1 different episode
        let different = make_episode(0, "different", 10.0, EpisodeOutcome::Success);
        mem.store(different).unwrap();

        assert_eq!(mem.len(), 6);

        let compressed = mem.compress();
        assert!(
            compressed >= 3,
            "Should compress at least 3 similar episodes, got {}",
            compressed
        );
        // The generalized episode replaces the cluster
        assert!(
            mem.len() < 6,
            "Should have fewer episodes after compression"
        );
    }

    #[test]
    fn test_recent_buffer_overflow() {
        let mut mem = EpisodicMemory::new(EpisodicMemoryConfig {
            recent_capacity: 3,
            importance_threshold: 0.0,
            ..Default::default()
        });

        for i in 0..5 {
            let ep = make_episode(0, &format!("ep {}", i), i as f32, EpisodeOutcome::Success);
            mem.store(ep).unwrap();
        }

        // Recent should be capped at 3, overflow goes to persistent
        assert_eq!(mem.recent.len(), 3);
        assert_eq!(mem.persistent.len(), 2);
        assert_eq!(mem.len(), 5);
    }

    #[test]
    fn test_save_load_roundtrip() {
        let dir = std::env::temp_dir().join("ferrisres_episodic_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("episodes.json");

        {
            let mut mem = EpisodicMemory::new(EpisodicMemoryConfig {
                importance_threshold: 0.0,
                ..Default::default()
            });

            for i in 0..3 {
                let ep = make_episode(0, &format!("ep {}", i), i as f32, EpisodeOutcome::Success);
                mem.store(ep).unwrap();
            }
            mem.save(&path).unwrap();
        }

        {
            let mem = EpisodicMemory::load(&path, EpisodicMemoryConfig::default()).unwrap();
            assert_eq!(mem.len(), 3);
            assert_eq!(mem.total_stored, 3);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn unique_temp_path(label: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "ferrisres_episodic_{}_{}_{}.json",
            label,
            std::process::id(),
            n
        ))
    }

    fn assert_episode_eq(expected: &Episode, actual: &Episode) {
        assert_eq!(actual.id, expected.id, "id");
        assert_eq!(
            actual.context_embedding, expected.context_embedding,
            "context_embedding"
        );
        assert_eq!(actual.prompt, expected.prompt, "prompt");
        assert_eq!(
            actual.tools_used.len(),
            expected.tools_used.len(),
            "tools_used len"
        );
        for (a, e) in actual.tools_used.iter().zip(expected.tools_used.iter()) {
            assert_eq!(a.tool_name, e.tool_name, "tool_name");
            assert_eq!(a.args, e.args, "tool args");
            assert_eq!(a.output, e.output, "tool output");
            assert_eq!(a.success, e.success, "tool success");
            assert_eq!(a.step, e.step, "tool step");
        }
        assert_eq!(
            actual.plan_description, expected.plan_description,
            "plan_description"
        );
        assert_eq!(actual.output, expected.output, "output");
        assert_eq!(actual.outcome, expected.outcome, "outcome");
        assert_eq!(
            actual.quality_score, expected.quality_score,
            "quality_score"
        );
        assert_eq!(
            actual.logit_entropy, expected.logit_entropy,
            "logit_entropy"
        );
        assert_eq!(actual.confidence, expected.confidence, "confidence");
        assert_eq!(actual.importance, expected.importance, "importance");
        assert_eq!(actual.timestamp, expected.timestamp, "timestamp");
        assert_eq!(actual.tags, expected.tags, "tags");
        assert_eq!(
            actual.compressed_from, expected.compressed_from,
            "compressed_from"
        );
        assert_eq!(actual.consolidated, expected.consolidated, "consolidated");
    }

    #[test]
    fn save_then_load_round_trips_every_episode() {
        let path = unique_temp_path("roundtrip");
        let config = EpisodicMemoryConfig {
            importance_threshold: 0.0,
            ..Default::default()
        };

        let mut mem = EpisodicMemory::new(config.clone());

        let first = make_episode(0, "first", 1.0, EpisodeOutcome::Success);
        let first_id = mem.store(first).unwrap();

        let mut second = make_episode(0, "second", 2.0, EpisodeOutcome::Failure);
        second.tools_used.push(ToolTrace {
            tool_name: "calm_execute".into(),
            args: "add 3 5".into(),
            output: "8".into(),
            success: true,
            step: 0,
        });
        second.plan_description = Some("add two numbers".into());
        let second_id = mem.store(second).unwrap();

        let third = make_episode(0, "third", 3.0, EpisodeOutcome::PartialSuccess);
        let third_id = mem.store(third).unwrap();

        let order_before: Vec<u64> = mem.recent.iter().map(|e| e.id).collect();
        assert_eq!(order_before, vec![first_id, second_id, third_id]);

        mem.save(&path).unwrap();
        let loaded = EpisodicMemory::load(&path, config.clone()).unwrap();

        assert_eq!(loaded.len(), 3, "every stored episode is present");
        assert_eq!(loaded.persistent.len(), 0);
        let order_after: Vec<u64> = loaded.recent.iter().map(|e| e.id).collect();
        assert_eq!(
            order_after, order_before,
            "recent buffer keeps oldest-first order"
        );

        for id in [first_id, second_id, third_id] {
            let expected = mem.get(id).unwrap();
            let actual = loaded.get(id).expect("episode retrievable by id");
            assert_episode_eq(expected, actual);
        }

        assert_eq!(loaded.get(second_id).unwrap().tools_used[0].output, "8");
        assert_eq!(
            loaded.get(second_id).unwrap().plan_description.as_deref(),
            Some("add two numbers")
        );

        let mut loaded = loaded;
        let next = loaded
            .store(make_episode(0, "fourth", 4.0, EpisodeOutcome::Success))
            .expect("store accepts an episode above the threshold");
        assert!(next >= 4, "next id {} must not reuse a loaded id", next);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn load_missing_file_is_an_empty_memory() {
        let path = unique_temp_path("missing");
        let _ = std::fs::remove_file(&path);

        let mut mem = EpisodicMemory::load(
            &path,
            EpisodicMemoryConfig {
                importance_threshold: 0.0,
                ..Default::default()
            },
        )
        .expect("missing file is not an error");

        assert!(mem.is_empty());
        assert_eq!(mem.len(), 0);
        assert!(mem.get(1).is_none());

        assert_eq!(
            mem.store(make_episode(0, "first", 1.0, EpisodeOutcome::Success)),
            Some(1)
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_stats() {
        let mut mem = EpisodicMemory::new(EpisodicMemoryConfig {
            importance_threshold: 0.0,
            ..Default::default()
        });

        mem.store(make_episode(0, "s1", 1.0, EpisodeOutcome::Success))
            .unwrap();
        mem.store(make_episode(0, "s2", 2.0, EpisodeOutcome::Success))
            .unwrap();
        mem.store(make_episode(0, "f1", 3.0, EpisodeOutcome::Failure))
            .unwrap();

        let stats = mem.stats();
        assert_eq!(stats.total_episodes, 3);
        assert_eq!(stats.success_count, 2);
        assert_eq!(stats.failure_count, 1);
    }

    #[test]
    fn test_episode_outcome_weights() {
        assert_eq!(EpisodeOutcome::Success.weight(), 0.5);
        assert_eq!(EpisodeOutcome::PartialSuccess.weight(), 0.8);
        assert_eq!(EpisodeOutcome::Failure.weight(), 1.0);
    }

    #[test]
    fn test_get_by_id() {
        let mut mem = EpisodicMemory::new(EpisodicMemoryConfig {
            importance_threshold: 0.0,
            ..Default::default()
        });

        let ep = make_episode(0, "find me", 1.0, EpisodeOutcome::Success);
        mem.store(ep.clone()).unwrap();
        let id = mem.recent.back().unwrap().id;

        assert!(mem.get(id).is_some());
        assert!(mem.get(999).is_none());
    }

    #[test]
    fn test_mark_consolidated() {
        let mut mem = EpisodicMemory::new(EpisodicMemoryConfig {
            importance_threshold: 0.0,
            ..Default::default()
        });

        mem.store(make_episode(0, "ep", 1.0, EpisodeOutcome::Success))
            .unwrap();
        let id = mem.recent.back().unwrap().id;

        assert!(!mem.get(id).unwrap().consolidated);
        mem.mark_consolidated(id);
        assert!(mem.get(id).unwrap().consolidated);
    }

    #[test]
    fn test_practice_candidates() {
        let mut mem = EpisodicMemory::new(EpisodicMemoryConfig {
            importance_threshold: 0.0,
            ..Default::default()
        });

        // High entropy, not consolidated → candidate
        let mut high_unc = make_episode(0, "uncertain", 1.0, EpisodeOutcome::PartialSuccess);
        high_unc.logit_entropy = 3.5;
        mem.store(high_unc).unwrap();

        // Low entropy → not a candidate
        let mut low_unc = make_episode(0, "certain", 2.0, EpisodeOutcome::Success);
        low_unc.logit_entropy = 0.5;
        mem.store(low_unc).unwrap();

        let candidates = mem.retrieve_practice_candidates(5);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].episode.prompt, "uncertain");
    }

    #[test]
    fn test_should_compress() {
        let mut mem = EpisodicMemory::new(EpisodicMemoryConfig {
            max_episodes: 10,
            importance_threshold: 0.0,
            ..Default::default()
        });

        for i in 0..9 {
            mem.store(make_episode(
                0,
                &format!("ep {}", i),
                i as f32,
                EpisodeOutcome::Success,
            ))
            .unwrap();
        }

        assert!(mem.should_compress()); // 9 > 80% of 10
    }
}
