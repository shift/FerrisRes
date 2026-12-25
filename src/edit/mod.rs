//! Edit-episode ledger ("diffset"): content-addressed, append-only records of
//! verified edit episodes, plus the `ferrisres edit` CLI.
//!
//! The ledger is the causal dataset for case-based repair reuse: every
//! accepted, rejected, quarantined and fixture episode is recorded with its
//! controls, oracle outcome and cost. Fixtures (`status: fixture`) are always
//! excluded from verified counts.

pub mod cli;
pub mod episode;
pub mod ledger;
pub mod oracle;
pub mod overlay_sidecar;
pub mod retrieval;
pub mod sparse_delta;

pub use cli::EditCommand;
pub use episode::{
    Candidate, CandidateKind, Controls, Cost, EditEpisode, EpisodeStatus, Oracle, StoredEpisode,
};
pub use ledger::Ledger;
pub use oracle::{run_oracle, FixtureOutcome, OracleSummary};
pub use overlay_sidecar::SparseOverlaySidecar;
pub use retrieval::{random_control, retrieve, retrieve_in, time_split, Hit};
pub use sparse_delta::{hash_f32, SparseDeltaOverlay, SparseEntry};

pub async fn run(command: EditCommand) -> anyhow::Result<()> {
    cli::run(command).await
}
