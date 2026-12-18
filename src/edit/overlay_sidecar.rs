//! Runtime attachment for the sparse-delta overlay: a sidecar that mirrors
//! [`crate::model::model_mapper::LoraSidecar`]'s contract.
//!
//! - The base weights stay frozen and quantised. The overlay only adds
//!   `delta * x[col]` after the fused quant GEMV (see
//!   [`crate::edit::sparse_delta::SparseDeltaOverlay`]).
//! - Enabling and disabling flips an atomic flag, so an A/B trial never
//!   mutates, de-quantises, or re-quantises a base weight.
//! - Rollback is dropping the correction: detaching (or disabling) the
//!   sidecar is bit-identical to the base because the quant GEMV is untouched.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{Context, Result};
use serde::Deserialize;

use super::sparse_delta::{SparseDeltaOverlay, SparseEntry};

/// The wrapped on-disk shape: metadata plus entries. `deny_unknown_fields`:
/// an overlay file may carry ONLY `base_sha` and `entries`. A payload
/// smuggling offset/buffer fields alongside them is refused by name at parse
/// time — guard integrity (semantic keys only).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WrappedOverlay {
    #[serde(default)]
    base_sha: Option<String>,
    #[serde(default)]
    entries: Vec<SparseEntry>,
}

/// A sparse-delta overlay attached to a model at runtime.
pub struct SparseOverlaySidecar {
    overlay: Arc<SparseDeltaOverlay>,
    enabled: AtomicBool,
    /// Base SHA the overlay was recorded against, when the file carries one.
    base_sha: Option<String>,
}

impl Clone for SparseOverlaySidecar {
    fn clone(&self) -> Self {
        Self {
            overlay: self.overlay.clone(),
            enabled: AtomicBool::new(self.enabled.load(Ordering::Relaxed)),
            base_sha: self.base_sha.clone(),
        }
    }
}

impl std::fmt::Debug for SparseOverlaySidecar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SparseOverlaySidecar")
            .field("entries", &self.overlay.len())
            .field("enabled", &self.is_enabled())
            .field("base_sha", &self.base_sha)
            .finish()
    }
}

impl SparseOverlaySidecar {
    pub fn new(overlay: SparseDeltaOverlay) -> Self {
        Self {
            overlay: Arc::new(overlay),
            enabled: AtomicBool::new(true),
            base_sha: None,
        }
    }

    /// Parse an overlay from JSON text. Accepts a bare `[...]` array of
    /// entries or `{"base_sha": ..., "entries": [...]}`.
    ///
    /// Dispatches on the JSON shape rather than using a serde untagged enum,
    /// so a concrete refusal (e.g. `unknown field \`offset\``) surfaces by
    /// name instead of being collapsed into "did not match any variant".
    pub fn from_json_str(text: &str) -> Result<Self> {
        let value: serde_json::Value = serde_json::from_str(text)
            .with_context(|| format!("parse sparse-delta overlay JSON: {text}"))?;
        let (entries, base_sha) = match value {
            serde_json::Value::Array(items) => {
                let entries: Vec<SparseEntry> = serde_json::from_value(
                    serde_json::Value::Array(items),
                )
                .context("parse sparse-delta overlay entries")?;
                (entries, None)
            }
            serde_json::Value::Object(map) => {
                let wrapped: WrappedOverlay = serde_json::from_value(
                    serde_json::Value::Object(map),
                )
                .context("parse sparse-delta overlay file")?;
                (wrapped.entries, wrapped.base_sha)
            }
            other => {
                anyhow::bail!(
                    "parse sparse-delta overlay JSON: expected an array of entries or an object, got {other}"
                )
            }
        };
        Ok(Self {
            overlay: Arc::new(SparseDeltaOverlay::new(entries)),
            enabled: AtomicBool::new(true),
            base_sha,
        })
    }

    /// Load an overlay from a JSON file.
    pub fn from_path(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read sparse-delta overlay {}", path.display()))?;
        Self::from_json_str(&text)
            .with_context(|| format!("load sparse-delta overlay {}", path.display()))
    }

    pub fn overlay(&self) -> &SparseDeltaOverlay {
        &self.overlay
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    /// Runtime toggle. Does not touch base weights.
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Relaxed);
    }

    /// The base SHA this overlay was recorded against, when known.
    pub fn base_sha(&self) -> Option<&str> {
        self.base_sha.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::sparse_delta::SparseEntry;

    fn sample_json() -> String {
        serde_json::to_string(&vec![SparseEntry {
            tensor: "blk.0.attn_q_proj".into(),
            row: 3,
            col: 7,
            delta: 0.25,
            expected_old: Some(0.5),
            expected_old_hash: None,
        }])
        .unwrap()
    }

    #[test]
    fn parses_bare_array() {
        let s = SparseOverlaySidecar::from_json_str(&sample_json()).unwrap();
        assert_eq!(s.overlay().len(), 1);
        assert!(s.is_enabled());
        assert_eq!(s.base_sha(), None);
    }

    #[test]
    fn parses_wrapped_object_with_base_sha() {
        let text = format!(
            r#"{{"base_sha": "{}", "entries": {}}}"#,
            "ab".repeat(32),
            sample_json()
        );
        let s = SparseOverlaySidecar::from_json_str(&text).unwrap();
        assert_eq!(s.overlay().len(), 1);
        assert_eq!(s.base_sha(), Some(&"ab".repeat(32)[..]));
    }

    #[test]
    fn toggle_is_runtime_only() {
        let s = SparseOverlaySidecar::from_json_str(&sample_json()).unwrap();
        assert!(s.is_enabled());
        s.set_enabled(false);
        assert!(!s.is_enabled());
        s.set_enabled(true);
        assert!(s.is_enabled());
    }

    #[test]
    fn malformed_json_is_refused() {
        let err = SparseOverlaySidecar::from_json_str("{not json").unwrap_err();
        assert!(
            err.to_string().contains("parse sparse-delta overlay"),
            "names the failure: {err}"
        );
    }
}
