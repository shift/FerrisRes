//! Gated upgrade primitives: verification policy, binary hashing, and the
//! backup/swap/rollback dance around the live executable.
//!
//! The pipeline is:
//!
//! ```text
//! upgrade-cmd -> verify-cmd -> drain -> swap -> restart -> health
//!                                                       | ok      -> commit
//!                                                       | unhealthy -> rollback
//! ```
//!
//! The decisions ([`after_verify`], [`after_health`]) are pure functions so the
//! policy is tested without building anything or running a server.

use sha2::{Digest, Sha256};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus};

/// What to do once the verification command has run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AfterVerify {
    /// Verification passed: drain, swap, restart.
    Drain,
    /// Verification failed: keep the running worker and the old binary.
    Abort,
}

/// Decide from the verification exit status.
pub fn after_verify(verify_ok: bool) -> AfterVerify {
    if verify_ok {
        AfterVerify::Drain
    } else {
        AfterVerify::Abort
    }
}

/// What to do once the restarted worker has been health-checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AfterHealth {
    /// New binary is healthy: keep it and drop the backup.
    Commit,
    /// New binary is unhealthy: restore the previous one.
    Rollback,
}

/// Decide from the post-restart health result.
pub fn after_health(healthy: bool) -> AfterHealth {
    if healthy {
        AfterHealth::Commit
    } else {
        AfterHealth::Rollback
    }
}

/// Default verification: use the repository gate when the script exists.
///
/// The script is invoked exactly as documented in `docs/supervisor.md`; when
/// it is absent the supervisor logs a warning and skips verification rather
/// than silently pretending the build was verified.
pub fn default_verify_command(root: &Path) -> Option<String> {
    let script = root.join("scripts").join("verify-ferrisres.sh");
    if script.is_file() {
        Some("scripts/verify-ferrisres.sh --sha HEAD".to_string())
    } else {
        None
    }
}

/// Run a command through `/bin/sh -c` and wait for it.
pub fn run_shell(command: &str) -> io::Result<ExitStatus> {
    Command::new("sh").arg("-c").arg(command).status()
}

/// SHA-256 of a file, hex encoded. Streams so a large binary is not loaded
/// into memory.
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// SHA-256 of a file when it exists and is readable.
pub fn sha256_file_opt(path: &Path) -> Option<String> {
    sha256_file(path).ok()
}

/// Backup + atomic replacement of the live executable.
///
/// `swap` keeps the previous binary at the backup path, stages the candidate
/// next to the live path (same filesystem), and `rename(2)`s it over the live
/// path. `rename` is atomic, so a crash mid-upgrade leaves either the old or
/// the new binary, never a truncated one. `rollback` renames the backup back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinarySwap {
    live: PathBuf,
    backup: PathBuf,
}

impl BinarySwap {
    pub fn new(live: impl Into<PathBuf>, backup: impl Into<PathBuf>) -> Self {
        Self {
            live: live.into(),
            backup: backup.into(),
        }
    }

    pub fn live(&self) -> &Path {
        &self.live
    }

    pub fn backup(&self) -> &Path {
        &self.backup
    }

    fn staged(&self) -> PathBuf {
        let mut name = self.live.as_os_str().to_os_string();
        name.push(".upgrade-staged");
        PathBuf::from(name)
    }

    /// Replace the live binary with `candidate`, keeping the old one.
    ///
    /// Returns `Ok(false)` when candidate and live are the same file (the
    /// build output is the running binary), so there is nothing to swap.
    pub fn swap(&self, candidate: &Path) -> io::Result<bool> {
        if !candidate.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("candidate binary {} does not exist", candidate.display()),
            ));
        }
        if same_file(&self.live, candidate) {
            return Ok(false);
        }
        if self.backup.exists() {
            fs::remove_file(&self.backup)?;
        }
        // Hard link is free and keeps the exact old bytes; copy is the
        // fallback for filesystems without links.
        if fs::hard_link(&self.live, &self.backup).is_err() {
            fs::copy(&self.live, &self.backup)?;
        }
        let staged = self.staged();
        fs::copy(candidate, &staged)?;
        let permissions = fs::metadata(&self.live)?.permissions();
        fs::set_permissions(&staged, permissions)?;
        if let Err(error) = fs::rename(&staged, &self.live) {
            let _ = fs::remove_file(&staged);
            return Err(error);
        }
        Ok(true)
    }

    /// Restore the backup over the live path. Atomic: the running supervisor
    /// keeps its old inode, the next worker start sees the old binary.
    pub fn rollback(&self) -> io::Result<()> {
        if !self.backup.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no backup binary at {}", self.backup.display()),
            ));
        }
        fs::rename(&self.backup, &self.live)
    }

    /// Keep the new binary and drop the backup.
    pub fn commit(&self) -> io::Result<()> {
        match fs::remove_file(&self.backup) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
        }
    }
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "ferrisres-supervisor-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn write(path: &Path, bytes: &[u8]) {
        let mut file = fs::File::create(path).expect("create");
        file.write_all(bytes).expect("write");
    }

    #[test]
    fn verify_failure_aborts_and_success_drains() {
        assert_eq!(after_verify(false), AfterVerify::Abort);
        assert_eq!(after_verify(true), AfterVerify::Drain);
    }

    #[test]
    fn unhealthy_new_binary_rolls_back() {
        assert_eq!(after_health(false), AfterHealth::Rollback);
        assert_eq!(after_health(true), AfterHealth::Commit);
    }

    #[test]
    fn default_verify_uses_the_repo_gate_only_when_present() {
        let dir = temp_dir("verify");
        assert_eq!(default_verify_command(&dir), None);
        fs::create_dir_all(dir.join("scripts")).expect("mkdir scripts");
        write(
            &dir.join("scripts/verify-ferrisres.sh"),
            b"#!/bin/sh\nexit 0\n",
        );
        assert_eq!(
            default_verify_command(&dir),
            Some("scripts/verify-ferrisres.sh --sha HEAD".to_string())
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sha256_matches_known_vector() {
        let dir = temp_dir("sha");
        let path = dir.join("bin");
        write(&path, b"abc");
        // SHA-256("abc")
        assert_eq!(
            sha256_file(&path).expect("hash"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(sha256_file_opt(&dir.join("missing")), None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn swap_keeps_backup_and_rollback_restores_it() {
        let dir = temp_dir("swap");
        let live = dir.join("ferrisres");
        let candidate = dir.join("ferrisres.new");
        let backup = dir.join("ferrisres.prev");
        write(&live, b"old binary");
        write(&candidate, b"new binary");

        let swap = BinarySwap::new(&live, &backup);
        assert!(swap.swap(&candidate).expect("swap"));
        assert_eq!(fs::read(&live).expect("live"), b"new binary");
        assert_eq!(fs::read(&backup).expect("backup"), b"old binary");

        swap.rollback().expect("rollback");
        assert_eq!(fs::read(&live).expect("live"), b"old binary");
        assert!(!backup.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn swap_is_a_noop_when_candidate_is_live() {
        let dir = temp_dir("same");
        let live = dir.join("ferrisres");
        write(&live, b"binary");
        let swap = BinarySwap::new(&live, dir.join("ferrisres.prev"));
        assert!(!swap.swap(&live).expect("swap"));
        assert!(!dir.join("ferrisres.prev").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn swap_refuses_a_missing_candidate() {
        let dir = temp_dir("missing");
        let live = dir.join("ferrisres");
        write(&live, b"binary");
        let swap = BinarySwap::new(&live, dir.join("ferrisres.prev"));
        let error = swap.swap(&dir.join("nope")).expect_err("must refuse");
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn commit_drops_the_backup_and_is_idempotent() {
        let dir = temp_dir("commit");
        let live = dir.join("ferrisres");
        let candidate = dir.join("ferrisres.new");
        let backup = dir.join("ferrisres.prev");
        write(&live, b"old");
        write(&candidate, b"new");
        let swap = BinarySwap::new(&live, &backup);
        swap.swap(&candidate).expect("swap");
        swap.commit().expect("commit");
        assert!(!backup.exists());
        swap.commit().expect("commit again is fine");
        assert_eq!(fs::read(&live).expect("live"), b"new");
        let _ = fs::remove_dir_all(&dir);
    }
}
