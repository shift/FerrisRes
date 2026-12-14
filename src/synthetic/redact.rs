//! Redaction helpers for synthetic hosted-generation records.
//!
//! Credential-shaped values are replaced before a prompt leaves the process and
//! again before a generated record is persisted. The provider's exact API key
//! and base URL are also treated as secrets so an echoed value cannot be
//! written to disk.

use serde_json::Value;

pub use crate::corpus::secret::REDACTED_PLACEHOLDER;

/// Replace credential-shaped matches and any exact extra secret values.
///
/// Returns the redacted text and the number of replacements.
pub fn redact_text(text: &str, extra_secrets: &[&str]) -> (String, usize) {
    let (mut out, mut count) = crate::corpus::secret::redact(text);
    for secret in extra_secrets {
        if secret.is_empty() {
            continue;
        }
        let matches = out.matches(secret).count();
        if matches > 0 {
            count += matches;
            out = out.replace(secret, REDACTED_PLACEHOLDER);
        }
    }
    (out, count)
}

/// Redact every string inside a JSON value, including object keys' values.
pub fn redact_value(value: &mut Value, extra_secrets: &[&str]) -> usize {
    match value {
        Value::String(text) => {
            let (redacted, count) = redact_text(text, extra_secrets);
            if count > 0 {
                *text = redacted;
            }
            count
        }
        Value::Array(items) => items
            .iter_mut()
            .map(|item| redact_value(item, extra_secrets))
            .sum(),
        Value::Object(map) => map
            .values_mut()
            .map(|item| redact_value(item, extra_secrets))
            .sum(),
        _ => 0,
    }
}

/// True when the corpus secret scanner finds no remaining credential pattern.
pub fn is_clean(text: &str) -> bool {
    crate::corpus::secret::scan(text).is_empty()
}
