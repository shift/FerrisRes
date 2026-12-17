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
            return Ok(PathBuf::from(home)
                .join(".local/share/ferrisres/edit-ledger"));
        }
    }
    Ok(PathBuf::from(".ferrisres/edit-ledger"))
}

fn load_episode(path: &Path) -> Result<EditEpisode> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("read episode file {}", path.display()))?;
    let episode: EditEpisode = serde_json::from_str(&text)
        .with_context(|| format!("parse episode file {}", path.display()))?;
    Ok(episode)
}

fn print_stored(stored: &super::episode::StoredEpisode) {
    let json = serde_json::to_string_pretty(stored).unwrap_or_else(|e| format!("<serialize error: {e}>"));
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
    /// Apply an episode's overlay. (Phase P1: requires the sparse-delta substrate.)
    Apply {
        #[arg(long)]
        id: String,
        #[arg(long)]
        ledger: Option<PathBuf>,
    },
    /// Remove a previously applied correction (rollback). (Phase P1.)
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
    /// List episodes in the ledger.
    Ledger {
        #[arg(long)]
        status: Option<String>,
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
        EditCommand::Record { episode, ledger } => {
            let dir = resolve_ledger(ledger)?;
            let l = Ledger::open(&dir)?;
            let e = load_episode(&episode)?;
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
        EditCommand::Apply { id, ledger } => {
            let dir = resolve_ledger(ledger)?;
            let l = Ledger::open(&dir)?;
            let stored = l.show(&id)?;
            if stored.episode.status != EpisodeStatus::Accepted {
                bail!(
                    "refusing to apply episode {} with status {} (only accepted episodes apply)",
                    id,
                    stored.episode.status.as_str()
                );
            }
            bail!(
                "edit apply: the sparse-delta output-space substrate lands in phase P1; \
                 episode {} is recorded and verified but not yet appliable",
                id
            );
        }
        EditCommand::Remove { id, ledger } => {
            let dir = resolve_ledger(ledger)?;
            let l = Ledger::open(&dir)?;
            let _ = l.show(&id)?;
            bail!(
                "edit remove: rollback lands in phase P1 with the substrate; \
                 episode {} is recorded",
                id
            );
        }
        EditCommand::Retrieve { signature, status, ledger } => {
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