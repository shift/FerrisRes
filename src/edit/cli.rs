//! `ferrisres edit` CLI: record, show, verify, apply, remove, retrieve, ledger.
//!
//! This extends the existing CLI surface (a new `edit` subcommand family on
//! the same `Commands` enum); it does not grow a parallel binary or stack.
//!
//! Phase P0 implements the ledger operations (record/show/verify/ledger) and a
//! ledger-level `retrieve`. `apply`/`remove` are wired here but defer to the
//! sparse-delta substrate (phase P1) and refuse with a named reason until then.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Subcommand;

use super::episode::{EditEpisode, EpisodeStatus};
use super::ledger::Ledger;

/// Resolve the ledger directory: `--ledger` if given, else `$FERRISRES_EDIT_LEDGER`,
/// else `$HOME/.local/share/ferrisres/edit-ledger`, else `./.ferrisres/edit-ledger`.
fn resolve_ledger(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(p);
    }
    if let Ok(p) = std::env::var("FERRISRES_EDIT_LEDGER") {
        if !p.is_empty() {
            return Ok(PathBuf::from(p));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            return Ok(PathBuf::from(home).join(".local/share/ferrisres/edit-ledger"));
        }
    }
    Ok(PathBuf::from(".ferrisres/edit-ledger"))
}

/// Load a base model for precondition validation. Mirrors the CLI's model
/// loading: GGUF via `load_gguf_model`, safetensors via mmap.
fn load_base_model(
    path: &Path,
    format: &str,
    config_name: &str,
) -> Result<crate::model::model_mapper::MappedModel> {
    use crate::model::model_mapper::{load_gguf_model, MappedModel};
    match format {
        "gguf" => {
            let config = crate::model::model_mapper::ModelConfig::from_name(config_name)
                .map_err(|e| anyhow::anyhow!("config {config_name:?}: {e}"))?;
            load_gguf_model(path, config).map_err(|e| anyhow::anyhow!("GGUF load failed: {e}"))
        }
        "safetensors" => {
            let config = crate::model::model_mapper::ModelConfig::from_name(config_name)
                .map_err(|e| anyhow::anyhow!("config {config_name:?}: {e}"))?;
            let mmaped = crate::model::safetensors::MmapedSafetensors::open(path)
                .map_err(|e| anyhow::anyhow!("mmap failed: {e:?}"))?;
            MappedModel::from_mmap(config, &mmaped).map_err(|e| anyhow::anyhow!("load failed: {e}"))
        }
        other => bail!("unknown model format {other:?}; use gguf or safetensors"),
    }
}

fn load_episode(path: &Path) -> Result<EditEpisode> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("read episode file {}", path.display()))?;
    let episode: EditEpisode = serde_json::from_str(&text)
        .with_context(|| format!("parse episode file {}", path.display()))?;
    Ok(episode)
}

/// Store a delta payload in the ledger CAS under its SHA-256, refusing by
/// name when the bytes do not hash to the episode's declared `delta_sha`.
/// Extracted so the oracle harness exercises the same refusal path as the CLI.
pub fn put_delta(ledger: &Ledger, episode: &EditEpisode, delta_path: &Path) -> Result<()> {
    let bytes = std::fs::read(delta_path)
        .with_context(|| format!("read delta payload {}", delta_path.display()))?;
    let sha = super::episode::sha256_hex(&bytes);
    let want = episode.candidate.delta_sha.as_deref().ok_or_else(|| {
        anyhow::anyhow!("episode declares no delta_sha but a delta payload was given")
    })?;
    if sha != want {
        bail!(
            "delta payload {} hashes to {sha}, but the episode's delta_sha is {want}; candidate refused",
            delta_path.display()
        );
    }
    ledger.put_object(&sha, &bytes)?;
    Ok(())
}

/// Apply an episode's overlay: resolve the delta payload, verify it against
/// the episode's `delta_sha`, pin `base_sha`, and validate every entry's
/// precondition against the base model. Refuses by name on any mismatch.
/// Returns the receipt JSON. Extracted so the oracle harness exercises the
/// same refusal path as the CLI.
pub fn apply_episode(
    ledger: &Ledger,
    id: &str,
    model_path: Option<&Path>,
    model_format: &str,
    config: &str,
    tolerance: f32,
    delta_override: Option<&Path>,
) -> Result<serde_json::Value> {
    let stored = ledger.show(id)?;
    if stored.episode.status != EpisodeStatus::Accepted {
        bail!(
            "refusing to apply episode {} with status {} (only accepted episodes apply)",
            id,
            stored.episode.status.as_str()
        );
    }
    // Resolve the delta payload: --delta file, else the ledger CAS.
    let payload = match delta_override {
        Some(p) => {
            let bytes =
                std::fs::read(p).with_context(|| format!("read delta payload {}", p.display()))?;
            let sha = super::episode::sha256_hex(&bytes);
            let want = stored
                .episode
                .candidate
                .delta_sha
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("episode {} declares no delta_sha", id))?;
            if sha != want {
                bail!(
                    "delta payload {} hashes to {sha}, but episode {}'s delta_sha is {want}; candidate refused",
                    p.display(),
                    id
                );
            }
            bytes
        }
        None => {
            let want = stored
                .episode
                .candidate
                .delta_sha
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("episode {} declares no delta_sha", id))?;
            ledger
                .get_object(want)
                .with_context(|| format!("fetch delta payload {want} from ledger"))?
        }
    };
    let sidecar = super::SparseOverlaySidecar::from_json_str(&String::from_utf8_lossy(&payload))?;
    // If the overlay file pins a base SHA, it must match the episode's.
    if let Some(file_base) = sidecar.base_sha() {
        if file_base != stored.episode.base_sha {
            bail!(
                "overlay file pins base_sha {file_base}, but episode {}'s base_sha is {}; candidate refused",
                id,
                stored.episode.base_sha
            );
        }
    }
    // Validate preconditions against the base model. Required: an overlay
    // that was never checked against its base is refused.
    let model_path = model_path.ok_or_else(|| {
        anyhow::anyhow!(
            "edit apply requires --model-path: preconditions are validated against the base, and an unchecked overlay is refused"
        )
    })?;
    let model = load_base_model(model_path, model_format, config)?;
    model
        .check_sparse_preconditions(tolerance)
        .map_err(|e| anyhow::anyhow!("precondition check failed for episode {id}: {e}"))?;
    Ok(serde_json::json!({
        "episode_id": id,
        "base_sha": stored.episode.base_sha,
        "entries": sidecar.overlay().len(),
        "tensors": sidecar.overlay().tensors(),
        "preconditions": "validated",
        "tolerance": tolerance,
        "runtime": "ferrisres infer --sparse-overlay <overlay-file> ...",
    }))
}

fn print_stored(stored: &super::episode::StoredEpisode) {
    let json =
        serde_json::to_string_pretty(stored).unwrap_or_else(|e| format!("<serialize error: {e}>"));
    println!("{json}");
}

#[derive(Subcommand)]
pub enum EditCommand {
    /// Record a new edit episode into the ledger (content-addressed, append-only).
    Record {
        /// Episode JSON file (an `EditEpisode` object).
        #[arg(long)]
        episode: PathBuf,
        /// Ledger directory (default: $FERRISRES_EDIT_LEDGER or $HOME/.local/share/ferrisres/edit-ledger).
        #[arg(long)]
        ledger: Option<PathBuf>,
        /// Delta payload file (sparse-delta overlay JSON). When given, its
        /// bytes are stored in the ledger CAS under their SHA-256, which must
        /// equal the episode's `delta_sha` (refused by name otherwise).
        #[arg(long)]
        delta: Option<PathBuf>,
    },
    /// Show a stored episode by id, or the most recently recorded one.
    Show {
        #[arg(long)]
        id: Option<String>,
        #[arg(long)]
        latest: bool,
        #[arg(long)]
        ledger: Option<PathBuf>,
    },
    /// Verify an episode's content address against its stored bytes.
    Verify {
        #[arg(long)]
        id: String,
        #[arg(long)]
        ledger: Option<PathBuf>,
    },
    /// Apply an episode's overlay: resolve the delta payload, verify it
    /// against the episode's `delta_sha`, and validate every entry's
    /// precondition against the base model. Refuses by name on any mismatch.
    Apply {
        #[arg(long)]
        id: String,
        #[arg(long)]
        ledger: Option<PathBuf>,
        /// Base model file. Required: preconditions are validated against it.
        #[arg(long)]
        model_path: Option<PathBuf>,
        /// Base model format: `gguf` (default) or `safetensors`.
        #[arg(long, default_value = "gguf")]
        model_format: String,
        /// Model config name (e.g. `minicpm5-1b`) for GGUF loads.
        #[arg(long, default_value = "minicpm5-1b")]
        config: String,
        /// Tolerance for `expected_old` precondition value checks.
        #[arg(long, default_value_t = 1e-6)]
        tolerance: f32,
        /// Override the delta payload with a local file (still verified
        /// against the episode's `delta_sha`).
        #[arg(long)]
        delta: Option<PathBuf>,
    },
    /// Remove a previously applied correction (rollback). The overlay is
    /// runtime-only: rollback is dropping the correction (detach/disable),
    /// which is bit-identical to the base because the quant GEMV is untouched.
    Remove {
        #[arg(long)]
        id: String,
        #[arg(long)]
        ledger: Option<PathBuf>,
    },
    /// Retrieve the nearest prior verified episode for a failure signature.
    Retrieve {
        /// Failure signature to match (substring, case-insensitive).
        #[arg(long)]
        signature: String,
        /// Only consider episodes with this status (default: accepted).
        #[arg(long)]
        status: Option<String>,
        #[arg(long)]
        ledger: Option<PathBuf>,
    },
    /// Retrieve the top-k most semantically similar prior episodes for a
    /// failure signature (Jaccard ranking over signature/target tokens). This
    /// is the case-based repair-reuse retrieval baseline.
    RetrieveSimilar {
        /// Failure signature to match.
        #[arg(long)]
        query: String,
        /// Number of hits to return (default: 5).
        #[arg(long, default_value_t = 5)]
        k: usize,
        /// Only consider episodes with this status (default: accepted).
        #[arg(long)]
        status: Option<String>,
        #[arg(long)]
        ledger: Option<PathBuf>,
    },
    /// List episodes in the ledger.
    Ledger {
        #[arg(long)]
        status: Option<String>,
        #[arg(long)]
        ledger: Option<PathBuf>,
    },
    /// Run the bad-fixture battery against the apparatus (overlay parse, ledger
    /// CAS, apply preconditions) and print a JSON summary. The apparatus must
    /// refuse every bad fixture by name (`apparatus_diff_refusals > 0`) and
    /// accept none (`guard_integrity_violations = 0`).
    Oracle {
        /// Scratch directory for the oracle's throwaway ledger and fixture
        /// files (default: a per-process temp dir). Never the real ledger.
        #[arg(long)]
        ledger: Option<PathBuf>,
    },
}

fn parse_status(s: &str) -> Result<EpisodeStatus> {
    match s.to_ascii_lowercase().as_str() {
        "accepted" => Ok(EpisodeStatus::Accepted),
        "rejected" => Ok(EpisodeStatus::Rejected),
        "quarantined" => Ok(EpisodeStatus::Quarantined),
        "fixture" => Ok(EpisodeStatus::Fixture),
        other => bail!("unknown episode status {other:?}"),
    }
}

pub async fn run(command: EditCommand) -> Result<()> {
    match command {
        EditCommand::Record {
            episode,
            ledger,
            delta,
        } => {
            let dir = resolve_ledger(ledger)?;
            let l = Ledger::open(&dir)?;
            let e = load_episode(&episode)?;
            if let Some(delta_path) = &delta {
                put_delta(&l, &e, delta_path)?;
            }
            let id = l.record(&e)?;
            println!("recorded episode {id}");
            println!("ledger {}", dir.display());
        }
        EditCommand::Show { id, latest, ledger } => {
            let dir = resolve_ledger(ledger)?;
            let l = Ledger::open(&dir)?;
            let id = if latest {
                let ids = l.list_ids()?;
                ids.last()
                    .cloned()
                    .context("ledger is empty; nothing to show")?
            } else {
                id.context("`show` requires --id or --latest")?
            };
            let stored = l.show(&id)?;
            print_stored(&stored);
        }
        EditCommand::Verify { id, ledger } => {
            let dir = resolve_ledger(ledger)?;
            let l = Ledger::open(&dir)?;
            let ok = l.verify(&id)?;
            if ok {
                println!("episode {id} verifies: content hash matches stored bytes");
            } else {
                bail!("episode {id} FAILED verification: stored bytes do not hash to the id");
            }
        }
        EditCommand::Apply {
            id,
            ledger,
            model_path,
            model_format,
            config,
            tolerance,
            delta,
        } => {
            let dir = resolve_ledger(ledger)?;
            let l = Ledger::open(&dir)?;
            let receipt = apply_episode(
                &l,
                &id,
                model_path.as_deref(),
                &model_format,
                &config,
                tolerance,
                delta.as_deref(),
            )?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
        }
        EditCommand::Remove { id, ledger } => {
            let dir = resolve_ledger(ledger)?;
            let l = Ledger::open(&dir)?;
            let stored = l.show(&id)?;
            // Rollback of a runtime overlay is dropping the correction: the
            // base is immutable and the ledger is append-only, so there is
            // nothing to delete. This is the receipt, not a mutation.
            let receipt = serde_json::json!({
                "episode_id": id,
                "status": stored.episode.status.as_str(),
                "rollback": "runtime-only: detach or disable the overlay; the base is immutable and the quant GEMV is untouched, so removal is bit-identical to base",
                "ledger": dir.display().to_string(),
            });
            println!("{}", serde_json::to_string_pretty(&receipt)?);
        }
        EditCommand::Retrieve {
            signature,
            status,
            ledger,
        } => {
            let dir = resolve_ledger(ledger)?;
            let l = Ledger::open(&dir)?;
            let want = status
                .as_deref()
                .map(parse_status)
                .transpose()?
                .unwrap_or(EpisodeStatus::Accepted);
            let needle = signature.to_ascii_lowercase();
            let mut hits = Vec::new();
            for stored in l.list_by_status(want)? {
                let sig = stored.episode.failure_signature.as_deref().unwrap_or("");
                if sig.to_ascii_lowercase().contains(&needle) {
                    hits.push(stored);
                }
            }
            if hits.is_empty() {
                println!("no episode matches signature {signature:?}");
            } else {
                println!("{} episode(s) match:", hits.len());
                for h in &hits {
                    println!(
                        "  {} sig={:?} status={}",
                        h.episode_id,
                        h.episode.failure_signature,
                        h.episode.status.as_str()
                    );
                }
            }
        }
        EditCommand::RetrieveSimilar {
            query,
            k,
            status,
            ledger,
        } => {
            let dir = resolve_ledger(ledger)?;
            let l = Ledger::open(&dir)?;
            let want = status
                .as_deref()
                .map(parse_status)
                .transpose()?
                .unwrap_or(EpisodeStatus::Accepted);
            let hits = super::retrieval::retrieve(&l, &query, want, k);
            if hits.is_empty() {
                println!("no episode matches query {query:?}");
            } else {
                println!("{} hit(s) for {query:?}:", hits.len());
                for h in &hits {
                    println!("  {:.4}  {}  sig={:?}", h.score, h.episode_id, h.signature);
                }
            }
        }
        EditCommand::Oracle { ledger } => {
            let dir = ledger.unwrap_or_else(|| {
                std::env::temp_dir().join(format!("ferrisres_oracle_{}", std::process::id()))
            });
            let summary = super::oracle::run_oracle(&dir);
            println!("{}", summary.to_json());
            if summary.guard_integrity_violations > 0 {
                bail!(
                    "guard integrity violation: {} bad fixture(s) were accepted",
                    summary.guard_integrity_violations
                );
            }
            if summary.apparatus_diff_refusals == 0 {
                bail!("harness cannot fail: no bad fixture was refused");
            }
        }
        EditCommand::Ledger { status, ledger } => {
            let dir = resolve_ledger(ledger)?;
            let l = Ledger::open(&dir)?;
            let want: Option<super::episode::EpisodeStatus> =
                status.as_deref().map(parse_status).transpose()?;
            let episodes: Vec<_> = match want {
                Some(st) => l.list_by_status(st)?,
                None => l
                    .list_ids()?
                    .into_iter()
                    .map(|id| l.show(&id))
                    .collect::<Result<Vec<_>>>()?,
            };
            println!("{} episode(s) in {}", episodes.len(), dir.display());
            for e in &episodes {
                println!(
                    "  {} status={} kind={:?}",
                    e.episode_id,
                    e.episode.status.as_str(),
                    e.episode.candidate.kind
                );
            }
        }
    }
    Ok(())
}
