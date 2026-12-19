//! JSONL audit trail for supervisor events.
//!
//! Every lifecycle decision is appended as one JSON object per line, so the
//! file can be tailed, replayed, or diffed across upgrades. Records carry an
//! RFC 3339 UTC timestamp, the event, the pid it concerns, and the SHA-256 of
//! the binary when it could be read.

use serde::{Deserialize, Serialize};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Events the supervisor records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditEvent {
    /// A worker was spawned.
    Started,
    /// A worker exited (status in `detail`).
    Exited,
    /// A restart was scheduled (delay in `detail`).
    Restarted,
    /// An upgrade pipeline started.
    UpgradeBegin,
    /// The verification command failed; nothing was swapped.
    VerifyFailed,
    /// The new binary was renamed into place.
    Swapped,
    /// The restarted worker failed its health check.
    HealthFailed,
    /// The previous binary was restored.
    RolledBack,
}

impl AuditEvent {
    /// Stable wire name, matching the serde representation.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Started => "started",
            Self::Exited => "exited",
            Self::Restarted => "restarted",
            Self::UpgradeBegin => "upgrade_begin",
            Self::VerifyFailed => "verify_failed",
            Self::Swapped => "swapped",
            Self::HealthFailed => "health_failed",
            Self::RolledBack => "rolled_back",
        }
    }
}

/// One JSONL audit line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditRecord {
    /// RFC 3339 UTC timestamp with millisecond precision.
    pub ts: String,
    pub event: AuditEvent,
    /// Process the event concerns: the worker for worker events, the
    /// supervisor for upgrade events.
    pub pid: u32,
    /// SHA-256 of the binary the event concerns, when it could be read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Human-readable context: exit status, attempt number, command, error.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

impl AuditRecord {
    /// Record stamped with the current time.
    pub fn now(
        event: AuditEvent,
        pid: u32,
        sha256: Option<String>,
        detail: Option<String>,
    ) -> Self {
        Self {
            ts: now_rfc3339(),
            event,
            pid,
            sha256,
            detail,
        }
    }

    /// Record with an explicit timestamp (tests, replay).
    pub fn at(
        ts: impl Into<String>,
        event: AuditEvent,
        pid: u32,
        sha256: Option<String>,
        detail: Option<String>,
    ) -> Self {
        Self {
            ts: ts.into(),
            event,
            pid,
            sha256,
            detail,
        }
    }

    /// Serialise to one JSON line including the trailing newline.
    pub fn to_jsonl(&self) -> Result<String, serde_json::Error> {
        let mut line = serde_json::to_string(self)?;
        line.push('\n');
        Ok(line)
    }
}

/// RFC 3339 UTC timestamp with millisecond precision.
pub fn now_rfc3339() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

/// Milliseconds since the Unix epoch, or 0 before it.
pub fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Append-only audit sink. With no path, records go to `tracing` instead so the
/// supervisor still reports them on stderr.
#[derive(Debug, Clone, Default)]
pub struct AuditLog {
    path: Option<PathBuf>,
}

impl AuditLog {
    pub fn new(path: Option<PathBuf>) -> Self {
        Self { path }
    }

    /// Log to `tracing` only.
    pub fn disabled() -> Self {
        Self { path: None }
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Append one record. Errors are returned rather than panicking; callers
    /// log them and carry on supervising.
    pub fn record(&self, record: &AuditRecord) -> io::Result<()> {
        match &self.path {
            Some(path) => {
                let line = record
                    .to_jsonl()
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)?;
                file.write_all(line.as_bytes())?;
                file.flush()
            }
            None => {
                tracing::info!(
                    event = record.event.as_str(),
                    pid = record.pid,
                    sha256 = record.sha256.as_deref().unwrap_or("-"),
                    detail = record.detail.as_deref().unwrap_or("-"),
                    "supervisor event"
                );
                Ok(())
            }
        }
    }

    /// Build a current-time record and append it.
    pub fn event(
        &self,
        event: AuditEvent,
        pid: u32,
        sha256: Option<String>,
        detail: Option<String>,
    ) -> io::Result<()> {
        self.record(&AuditRecord::now(event, pid, sha256, detail))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_path(tag: &str) -> PathBuf {
        let nanos = now_millis();
        std::env::temp_dir().join(format!(
            "ferrisres-audit-{tag}-{}-{nanos}.jsonl",
            std::process::id()
        ))
    }

    #[test]
    fn event_names_are_stable() {
        let cases = [
            (AuditEvent::Started, "started"),
            (AuditEvent::Exited, "exited"),
            (AuditEvent::Restarted, "restarted"),
            (AuditEvent::UpgradeBegin, "upgrade_begin"),
            (AuditEvent::VerifyFailed, "verify_failed"),
            (AuditEvent::Swapped, "swapped"),
            (AuditEvent::HealthFailed, "health_failed"),
            (AuditEvent::RolledBack, "rolled_back"),
        ];
        for (event, name) in cases {
            assert_eq!(event.as_str(), name);
            let json = serde_json::to_string(&event).expect("serialise event");
            assert_eq!(json, format!("\"{name}\""));
        }
    }

    #[test]
    fn record_round_trips_through_json() {
        let record = AuditRecord::at(
            "2026-12-19T10:00:00.000Z",
            AuditEvent::Restarted,
            4321,
            Some("ab".repeat(32)),
            Some("attempt 3, delay 400ms".to_string()),
        );
        let line = record.to_jsonl().expect("serialise");
        assert!(line.ends_with('\n'));
        let parsed: AuditRecord = serde_json::from_str(line.trim_end()).expect("parse");
        assert_eq!(parsed, record);
        assert_eq!(parsed.event, AuditEvent::Restarted);
        assert_eq!(parsed.pid, 4321);
    }

    #[test]
    fn optional_fields_are_omitted() {
        let record = AuditRecord::at("t", AuditEvent::Started, 1, None, None);
        let value: serde_json::Value =
            serde_json::from_str(record.to_jsonl().expect("serialise").trim_end())
                .expect("parse");
        assert!(value.get("sha256").is_none());
        assert!(value.get("detail").is_none());
        assert_eq!(value["event"], "started");
    }

    #[test]
    fn appends_one_line_per_event() {
        let path = unique_path("append");
        let log = AuditLog::new(Some(path.clone()));
        log.event(AuditEvent::Started, 1, None, Some("first".into()))
            .expect("write first");
        log.event(AuditEvent::Exited, 1, None, Some("second".into()))
            .expect("write second");
        let text = std::fs::read_to_string(&path).expect("read log");
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        let first: AuditRecord = serde_json::from_str(lines[0]).expect("parse first");
        let second: AuditRecord = serde_json::from_str(lines[1]).expect("parse second");
        assert_eq!(first.event, AuditEvent::Started);
        assert_eq!(second.event, AuditEvent::Exited);
        let _ = std::fs::remove_file(&path);
    }
}
