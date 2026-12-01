//! Held-out validation for the f32 and GPU training loops.
//!
//! Training loss alone cannot tell a model that learned the corpus from one
//! that memorised it. The 2.048M-token run reached training perplexity 2.47 and
//! held-out perplexity 57,495; nobody saw the second number because nothing
//! computed it. This module owns the bounded, fixed validation set, the
//! train/validation shard separation check, and the CSV the two loops share.

use std::collections::hash_map::DefaultHasher;
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::io::{BufReader, Read};
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::error::{FerrisResError, Result};

/// A packed validation token stream plus the fixed number of windows to score.
///
/// `windows()` always returns the first `max_windows` windows in token order.
/// It is deliberately not random per call: a validation curve is only
/// comparable across steps if every point scores the same examples.
#[derive(Debug, Clone)]
pub struct ValidationData {
    tokens: Vec<u32>,
    max_windows: usize,
}

impl ValidationData {
    pub fn new(tokens: Vec<u32>, max_windows: usize) -> Self {
        Self {
            tokens,
            max_windows,
        }
    }

    pub fn token_count(&self) -> usize {
        self.tokens.len()
    }

    pub fn max_windows(&self) -> usize {
        self.max_windows
    }

    /// Number of windows this validation set can score for `seq_len`.
    pub fn window_count(&self, seq_len: usize) -> usize {
        if seq_len == 0 || self.tokens.len() < seq_len + 1 {
            return 0;
        }
        ((self.tokens.len() - 1) / seq_len).min(self.max_windows)
    }

    /// The fixed validation windows. The same call always yields the same
    /// slices, in the same order.
    pub fn windows(&self, seq_len: usize) -> impl Iterator<Item = &[u32]> {
        self.tokens
            .chunks_exact(seq_len.max(1))
            .take(self.window_count(seq_len))
    }

    pub fn validate(&self, seq_len: usize, vocab: usize) -> Result<()> {
        if seq_len == 0 {
            return Err(FerrisResError::Shape(
                "--val-data needs a positive --seq-len".to_string(),
            ));
        }
        if self.window_count(seq_len) == 0 {
            return Err(FerrisResError::Shape(format!(
                "--val-data has {} tokens, but one {} token window needs {}; \
                 pass a longer validation shard or a smaller --seq-len",
                self.tokens.len(),
                seq_len,
                seq_len + 1
            )));
        }
        if let Some(&bad) = self.tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(FerrisResError::Shape(format!(
                "--val-data token {} is outside vocab {}; the validation shard and \
                 training shard must use the same vocabulary",
                bad, vocab
            )));
        }
        Ok(())
    }
}

/// Read a packed little-endian `u16` token shard, the same format
/// `--data-format tokens` reads.
pub fn read_packed_tokens(path: &Path, vocab: usize) -> Result<Vec<u32>> {
    let bytes = std::fs::read(path).map_err(|error| {
        FerrisResError::Shape(format!("read token shard {}: {}", path.display(), error))
    })?;
    if bytes.len() % 2 != 0 {
        return Err(FerrisResError::Shape(format!(
            "token shard {} has an odd byte length {}; expected u16 LE ids",
            path.display(),
            bytes.len()
        )));
    }
    let ids: Vec<u32> = bytes
        .chunks_exact(2)
        .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]) as u32)
        .collect();
    if let Some(&bad) = ids.iter().find(|&&id| id as usize >= vocab) {
        return Err(FerrisResError::Shape(format!(
            "token shard {} holds id {} >= --vocab {}",
            path.display(),
            bad,
            vocab
        )));
    }
    Ok(ids)
}

/// Refuse a validation shard that is the training shard.
///
/// The path check catches the obvious mistake. The SHA-256 check catches a
/// second copy of the same bytes, which would make every `val_loss` a training
/// loss wearing a different name. Reading both files once at startup is cheap
/// compared with the run it protects.
pub fn ensure_distinct_shards(train: &Path, val: &Path) -> Result<()> {
    let train_canonical = std::fs::canonicalize(train).unwrap_or_else(|_| train.to_path_buf());
    let val_canonical = std::fs::canonicalize(val).unwrap_or_else(|_| val.to_path_buf());
    if train_canonical == val_canonical {
        return Err(FerrisResError::Shape(format!(
            "--val-data must be a different shard from --data: both are {}; \
             validation on the training bytes is not held-out",
            train_canonical.display()
        )));
    }

    // Different lengths cannot be the same bytes. The 411 MB training shard
    // against the 4.8 MB validation shard therefore skips hashing entirely;
    // equal-length files pay for the check because that is the case where a
    // copy of the training shard would otherwise sneak through.
    let train_len = std::fs::metadata(train)
        .map_err(|error| FerrisResError::Shape(format!("stat {}: {}", train.display(), error)))?
        .len();
    let val_len = std::fs::metadata(val)
        .map_err(|error| FerrisResError::Shape(format!("stat {}: {}", val.display(), error)))?
        .len();
    if train_len != val_len {
        return Ok(());
    }

    let train_hash = sha256_file(train)?;
    let val_hash = sha256_file(val)?;
    if train_hash == val_hash {
        return Err(FerrisResError::Shape(format!(
            "--val-data is byte-identical to --data (sha256 {}): {} and {} are the \
             same corpus, so val_loss would be a training loss",
            train_hash,
            train.display(),
            val.display()
        )));
    }
    Ok(())
}

/// Streaming SHA-256 of a file, as lowercase hex.
pub fn sha256_file(path: &Path) -> Result<String> {
    let file = File::open(path).map_err(|error| {
        FerrisResError::Shape(format!("open {} for sha256: {}", path.display(), error))
    })?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = reader.read(&mut buffer).map_err(|error| {
            FerrisResError::Shape(format!("read {} for sha256: {}", path.display(), error))
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// One row of the training/validation loss CSV.
#[derive(Debug, Clone, Copy)]
pub struct LossRow {
    pub step: u64,
    pub train_loss: f32,
    pub val_loss: Option<f32>,
}

/// Write `<output>.loss_curve.csv` with one column each for training and
/// validation loss. An empty `val_loss` cell means no validation ran at that
/// step; it does not mean zero.
pub fn write_loss_csv(checkpoint_output: &Path, rows: &[LossRow]) -> Result<()> {
    let path = std::path::PathBuf::from(format!("{}.loss_curve.csv", checkpoint_output.display()));
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut text = String::from("step,train_loss,val_loss\n");
    for row in rows {
        match row.val_loss {
            Some(value) => text.push_str(&format!(
                "{},{:.6},{:.6}\n",
                row.step, row.train_loss, value
            )),
            None => text.push_str(&format!("{},{:.6},\n", row.step, row.train_loss)),
        }
    }
    std::fs::write(&path, text)?;
    tracing::info!(
        event = "training_loss_curve_saved",
        path = %path.display(),
        rows = rows.len(),
        "Training/validation loss curve saved"
    );
    Ok(())
}

/// A stable, cheap fingerprint used by tests and callers that only need to
/// tell two in-memory token streams apart.
pub fn tokens_fingerprint(tokens: &[u32]) -> u64 {
    let mut hasher = DefaultHasher::new();
    tokens.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ferrisres-validation-{}-{}",
            std::process::id(),
            name
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_shard(path: &Path, ids: &[u16]) {
        let mut bytes = Vec::with_capacity(ids.len() * 2);
        for id in ids {
            bytes.extend_from_slice(&id.to_le_bytes());
        }
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn validation_windows_are_the_same_set_every_call() {
        let tokens: Vec<u32> = (0..100).collect();
        let data = ValidationData::new(tokens, 3);
        let first: Vec<Vec<u32>> = data.windows(10).map(|w| w.to_vec()).collect();
        let second: Vec<Vec<u32>> = data.windows(10).map(|w| w.to_vec()).collect();
        assert_eq!(first, second);
        assert_eq!(first.len(), 3);
        assert_eq!(first[0], (0..10).collect::<Vec<_>>());
        assert_eq!(first[1], (10..20).collect::<Vec<_>>());
    }

    #[test]
    fn the_same_shard_path_for_train_and_val_is_refused_by_name() {
        let dir = scratch("same-path");
        let shard = dir.join("train.bin");
        write_shard(&shard, &[1, 2, 3, 4]);
        let error = ensure_distinct_shards(&shard, &shard).expect_err("same path must be refused");
        let text = error.to_string();
        assert!(
            text.contains("--val-data"),
            "error did not name the flag: {text}"
        );
        assert!(
            text.contains("different shard"),
            "error did not name the cause: {text}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn byte_identical_shards_are_refused_even_under_different_paths() {
        let dir = scratch("same-bytes");
        let train = dir.join("train.bin");
        let val = dir.join("val.bin");
        write_shard(&train, &[1, 2, 3, 4]);
        write_shard(&val, &[1, 2, 3, 4]);
        let error = ensure_distinct_shards(&train, &val).expect_err("same bytes must be refused");
        assert!(error.to_string().contains("byte-identical"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn different_shards_are_accepted() {
        let dir = scratch("different");
        let train = dir.join("train.bin");
        let val = dir.join("val.bin");
        write_shard(&train, &[1, 2, 3, 4]);
        write_shard(&val, &[5, 6, 7, 8]);
        ensure_distinct_shards(&train, &val).expect("different bytes must be accepted");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
