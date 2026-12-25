//! Fail-closed validation that a tokenizer artefact matches a model config or
//! checkpoint.
//!
//! Checks, in order:
//!
//! 1. the tokenizer parses and its vocabulary size equals the model's
//!    `vocab_size` (and, when weights are present, the embedding row count);
//! 2. `tokenizer_sha256`, when recorded in the model config, equals the hash of
//!    the tokenizer file bytes;
//! 3. every fixed special token exists with its canonical id (`SPECIAL_TOKENS`
//!    order), and any ids recorded in the config agree;
//! 4. deterministic sample text (including every ASCII code point, UTF-8,
//!    indentation and trailing whitespace) round-trips through encode/decode;
//! 5. no encoded id is outside the vocabulary, and the tokenizer's `<unk>` id
//!    (if it has one) is never produced.
//!
//! Every refusal is a named [`TokenizerValidationError`] code. There is no
//! silent fallback and no repair.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Serialize;
use tokenizers::Tokenizer;

use super::{sha256_hex, SPECIAL_TOKENS};

/// Named tokenizer-validation failures.
#[derive(Debug, thiserror::Error)]
pub enum TokenizerValidationError {
    #[error("tokenizer_load_failed: {0}")]
    Load(String),
    #[error("tokenizer_config_invalid: {0}")]
    Config(String),
    #[error("tokenizer_config_missing_vocab_size: {0}")]
    MissingVocabSize(String),
    #[error(
        "tokenizer_checkpoint_vocab_mismatch: config vocab_size={config_vocab}, checkpoint embedding rows={checkpoint_vocab} ({origin})"
    )]
    CheckpointVocabMismatch {
        config_vocab: usize,
        checkpoint_vocab: usize,
        origin: String,
    },
    #[error(
        "tokenizer_vocab_mismatch: tokenizer vocab_size={actual}, expected {expected} from {origin}"
    )]
    VocabMismatch {
        expected: usize,
        actual: usize,
        origin: String,
    },
    #[error(
        "tokenizer_sha256_mismatch: tokenizer sha256={actual}, expected {expected} from {origin}"
    )]
    ShaMismatch {
        expected: String,
        actual: String,
        origin: String,
    },
    #[error("tokenizer_special_missing: special token {token:?} is not in the tokenizer")]
    SpecialMissing { token: String },
    #[error(
        "tokenizer_special_id_mismatch: special token {token:?} has id {actual:?}, expected {expected} from {origin}"
    )]
    SpecialIdMismatch {
        token: String,
        expected: u32,
        actual: Option<u32>,
        origin: String,
    },
    #[error("tokenizer_special_id_duplicate: id {id} is shared by {first:?} and {second:?}")]
    SpecialIdDuplicate {
        id: u32,
        first: String,
        second: String,
    },
    #[error("tokenizer_unknown_token: encoded unknown token id {id} (vocab_size={vocab_size})")]
    UnknownToken { id: u32, vocab_size: usize },
    #[error("tokenizer_encode_failed: {0}")]
    EncodeFailed(String),
    #[error("tokenizer_decode_failed: {0}")]
    DecodeFailed(String),
    #[error("tokenizer_roundtrip_mismatch: sample {sample:?} decoded to {actual:?}")]
    RoundTripMismatch { sample: String, actual: String },
    #[error("tokenizer_sample_invalid_utf8: sample {path} is not valid UTF-8: {reason}")]
    SampleInvalidUtf8 { path: String, reason: String },
}

/// What a model config / checkpoint says about its tokenizer.
#[derive(Debug, Clone, Default)]
pub struct ModelTokenSpec {
    /// `vocab_size` from the config JSON (or the training checkpoint header).
    pub vocab_size: usize,
    /// Where `vocab_size` was read from, for error messages.
    pub source: String,
    pub tokenizer: Option<String>,
    pub tokenizer_version: Option<String>,
    pub tokenizer_sha256: Option<String>,
    /// Optional `special_tokens` map (`token -> id`) recorded in the config.
    pub special_tokens: BTreeMap<String, u32>,
    /// Embedding row count from a native `.safetensors` checkpoint, when one
    /// exists next to the config.
    pub checkpoint_vocab_size: Option<usize>,
}

/// What `tokenizer validate` prints on success.
#[derive(Debug, Clone, Serialize)]
pub struct ValidationReport {
    pub tokenizer: PathBuf,
    pub tokenizer_sha256: String,
    pub vocab_size: usize,
    pub model_source: String,
    pub model_vocab_size: usize,
    pub checkpoint_vocab_size: Option<usize>,
    pub tokenizer_name: Option<String>,
    pub tokenizer_version: Option<String>,
    pub special_tokens_checked: usize,
    pub roundtrip_samples: usize,
}

/// Strip a trailing `.json` or `.safetensors` suffix to get the checkpoint
/// prefix used by `checkpoint::load_model`.
pub fn checkpoint_prefix(path: &Path) -> PathBuf {
    if let Some(text) = path.to_str() {
        if let Some(prefix) = text.strip_suffix(".safetensors") {
            return PathBuf::from(prefix);
        }
        if let Some(prefix) = text.strip_suffix(".json") {
            return PathBuf::from(prefix);
        }
    }
    path.to_path_buf()
}

/// Point at `tokenizer.json` if the caller passed the artefact directory.
pub fn tokenizer_file(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join("tokenizer.json")
    } else {
        path.to_path_buf()
    }
}

/// Read the tokenizer metadata a model config or checkpoint carries.
///
/// Accepted paths:
/// - a config JSON (`--config`, or `<prefix>.json`);
/// - a native checkpoint prefix or its `.safetensors` / `.json` file;
/// - an `FRTRAIN1` training checkpoint (vocab size only; it records no
///   tokenizer hash).
pub fn load_model_token_spec(path: &Path) -> Result<ModelTokenSpec, TokenizerValidationError> {
    let mut spec = ModelTokenSpec::default();
    let prefix = checkpoint_prefix(path);

    // A training checkpoint is a flat binary with the FRTRAIN1 magic.
    if let Ok(bytes) = std::fs::read(path) {
        if bytes.len() >= 8 && &bytes[..8] == b"FRTRAIN1" {
            let ckpt = crate::training::export::read_checkpoint(path).map_err(|e| {
                TokenizerValidationError::Config(format!(
                    "cannot read FRTRAIN1 checkpoint {}: {e}",
                    path.display()
                ))
            })?;
            spec.vocab_size = ckpt.config.vocab;
            spec.source = path.display().to_string();
            return Ok(spec);
        }
    }

    let config_path = if path.extension().and_then(|e| e.to_str()) == Some("json") {
        path.to_path_buf()
    } else {
        PathBuf::from(format!("{}.json", prefix.display()))
    };
    let config_text = std::fs::read_to_string(&config_path).map_err(|e| {
        TokenizerValidationError::Config(format!(
            "cannot read model config {}: {e}",
            config_path.display()
        ))
    })?;
    let value: serde_json::Value = serde_json::from_str(&config_text).map_err(|e| {
        TokenizerValidationError::Config(format!(
            "parse model config {}: {e}",
            config_path.display()
        ))
    })?;
    let object = value.as_object().ok_or_else(|| {
        TokenizerValidationError::Config(format!(
            "model config {} is not a JSON object",
            config_path.display()
        ))
    })?;
    let vocab = object
        .get("vocab_size")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| {
            TokenizerValidationError::MissingVocabSize(format!(
                "{} has no integer `vocab_size` field",
                config_path.display()
            ))
        })?;
    if vocab == 0 {
        return Err(TokenizerValidationError::MissingVocabSize(format!(
            "{} has `vocab_size` = 0",
            config_path.display()
        )));
    }
    spec.vocab_size = vocab as usize;
    spec.source = config_path.display().to_string();
    spec.tokenizer = object
        .get("tokenizer")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    spec.tokenizer_version = object
        .get("tokenizer_version")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    spec.tokenizer_sha256 = object
        .get("tokenizer_sha256")
        .and_then(|v| v.as_str())
        .map(|s| normalize_hex(s));
    if let Some(map) = object.get("special_tokens").and_then(|v| v.as_object()) {
        for (token, id) in map {
            let id = id.as_u64().ok_or_else(|| {
                TokenizerValidationError::Config(format!(
                    "special_tokens[{token:?}] in {} is not an integer",
                    config_path.display()
                ))
            })?;
            if id > u32::MAX as u64 {
                return Err(TokenizerValidationError::Config(format!(
                    "special_tokens[{token:?}] in {} exceeds u32",
                    config_path.display()
                )));
            }
            spec.special_tokens.insert(token.clone(), id as u32);
        }
    }

    // If a native checkpoint is present next to the config, its embedding must
    // agree with the configured vocabulary. Missing weights are allowed: the
    // caller may be validating a config before export.
    let st_path = PathBuf::from(format!("{}.safetensors", prefix.display()));
    let explicit_st = path.extension().and_then(|e| e.to_str()) == Some("safetensors");
    if explicit_st && !path.is_file() {
        return Err(TokenizerValidationError::Config(format!(
            "checkpoint weights {} do not exist",
            path.display()
        )));
    }
    if st_path.is_file() || explicit_st {
        let st = if explicit_st { path } else { &st_path };
        let mmap = crate::model::safetensors::MmapedSafetensors::open(st).map_err(|e| {
            TokenizerValidationError::Config(format!(
                "cannot open checkpoint weights {}: {e:?}",
                st.display()
            ))
        })?;
        let shape = mmap.get_shape("embed_tokens").ok_or_else(|| {
            TokenizerValidationError::Config(format!(
                "checkpoint {} has no `embed_tokens` tensor",
                st.display()
            ))
        })?;
        let rows = shape.first().copied().unwrap_or(0);
        spec.checkpoint_vocab_size = Some(rows);
        if rows != spec.vocab_size {
            return Err(TokenizerValidationError::CheckpointVocabMismatch {
                config_vocab: spec.vocab_size,
                checkpoint_vocab: rows,
                origin: st.display().to_string(),
            });
        }
    }

    Ok(spec)
}

fn normalize_hex(value: &str) -> String {
    let trimmed = value.trim();
    let trimmed = trimmed.strip_prefix("sha256:").unwrap_or(trimmed);
    trimmed.to_ascii_lowercase()
}

/// The deterministic validation sample.
pub fn default_sample_texts() -> Vec<String> {
    let ascii: String = (0u8..=127).map(char::from).collect();
    let latin: String = (0x80u8..=0xff).map(char::from).collect();
    vec![
        "The quick brown fox jumps over the lazy dog.\n".to_string(),
        "fn main() {\n\tlet s = \"trailing spaces   \";\n\tprintln!(\"{s}\\\\n\");\n}\n"
            .to_string(),
        "UTF-8: ä ö ü ß 日本語 🦀 – “quotes”\n".to_string(),
        ascii,
        latin,
        String::new(),
    ]
}

/// Encode and decode one UTF-8 sample, refusing out-of-vocabulary ids, `<unk>`
/// and any byte/character mismatch. Shared by validation and the eval runner.
pub fn check_roundtrip(
    tokenizer: &Tokenizer,
    sample: &str,
) -> Result<(), TokenizerValidationError> {
    let vocab_size = tokenizer.get_vocab_size(true);
    let unk_id = tokenizer.get_vocab(true).get("<unk>").copied();
    let encoding = tokenizer
        .encode(sample, false)
        .map_err(|e| TokenizerValidationError::EncodeFailed(format!("{e} (sample {sample:?})")))?;
    for &id in encoding.get_ids() {
        if id as usize >= vocab_size {
            return Err(TokenizerValidationError::UnknownToken { id, vocab_size });
        }
        if Some(id) == unk_id {
            return Err(TokenizerValidationError::UnknownToken { id, vocab_size });
        }
    }
    let decoded = tokenizer
        .decode(encoding.get_ids(), false)
        .map_err(|e| TokenizerValidationError::DecodeFailed(format!("{e} (sample {sample:?})")))?;
    if decoded != sample {
        return Err(TokenizerValidationError::RoundTripMismatch {
            sample: sample.to_string(),
            actual: decoded,
        });
    }
    Ok(())
}

/// Validate the tokenizer at `tokenizer_path` against the model config or
/// checkpoint at `model_path`.
pub fn validate_tokenizer(
    tokenizer_path: &Path,
    model_path: &Path,
    extra_sample: Option<&Path>,
) -> Result<ValidationReport, TokenizerValidationError> {
    let spec = load_model_token_spec(model_path)?;
    let tok_path = tokenizer_file(tokenizer_path);
    let bytes = std::fs::read(&tok_path).map_err(|e| {
        TokenizerValidationError::Load(format!("read tokenizer {}: {e}", tok_path.display()))
    })?;
    let tokenizer = Tokenizer::from_bytes(&bytes).map_err(|e| {
        TokenizerValidationError::Load(format!("parse tokenizer {}: {e}", tok_path.display()))
    })?;
    let actual_sha = sha256_hex(&bytes);
    let actual_vocab = tokenizer.get_vocab_size(true);

    if actual_vocab != spec.vocab_size {
        return Err(TokenizerValidationError::VocabMismatch {
            expected: spec.vocab_size,
            actual: actual_vocab,
            origin: spec.source.clone(),
        });
    }

    if let Some(expected) = &spec.tokenizer_sha256 {
        if expected != &actual_sha {
            return Err(TokenizerValidationError::ShaMismatch {
                expected: expected.clone(),
                actual: actual_sha.clone(),
                origin: spec.source.clone(),
            });
        }
    }

    // Canonical special-token ids are their position in the fixed block.
    let mut seen_ids: BTreeMap<u32, String> = BTreeMap::new();
    for (index, token) in SPECIAL_TOKENS.iter().enumerate() {
        let actual = tokenizer.token_to_id(token);
        let expected = index as u32;
        match actual {
            None => {
                return Err(TokenizerValidationError::SpecialMissing {
                    token: (*token).to_string(),
                });
            }
            Some(id) if id != expected => {
                return Err(TokenizerValidationError::SpecialIdMismatch {
                    token: (*token).to_string(),
                    expected,
                    actual: Some(id),
                    origin: "canonical special-token block".to_string(),
                });
            }
            Some(id) => {
                if let Some(first) = seen_ids.insert(id, (*token).to_string()) {
                    return Err(TokenizerValidationError::SpecialIdDuplicate {
                        id,
                        first,
                        second: (*token).to_string(),
                    });
                }
            }
        }
    }
    // Any ids recorded in the model config must agree too.
    for (token, expected) in &spec.special_tokens {
        let actual = tokenizer.token_to_id(token);
        if actual != Some(*expected) {
            return Err(TokenizerValidationError::SpecialIdMismatch {
                token: token.clone(),
                expected: *expected,
                actual,
                origin: spec.source.clone(),
            });
        }
    }

    // Round-trip samples. The byte-level alphabet includes every byte, so the
    // valid UTF-8 samples below cover ASCII controls, indentation, trailing
    // whitespace and multi-byte UTF-8 sequences.
    let mut samples = default_sample_texts();
    if let Some(path) = extra_sample {
        let bytes = std::fs::read(path).map_err(|e| {
            TokenizerValidationError::Load(format!("read sample {}: {e}", path.display()))
        })?;
        let text =
            String::from_utf8(bytes).map_err(|e| TokenizerValidationError::SampleInvalidUtf8 {
                path: path.display().to_string(),
                reason: e.to_string(),
            })?;
        samples.push(text);
    }
    for sample in &samples {
        check_roundtrip(&tokenizer, sample)?;
    }

    Ok(ValidationReport {
        tokenizer: tok_path,
        tokenizer_sha256: actual_sha,
        vocab_size: actual_vocab,
        model_source: spec.source,
        model_vocab_size: spec.vocab_size,
        checkpoint_vocab_size: spec.checkpoint_vocab_size,
        tokenizer_name: spec.tokenizer,
        tokenizer_version: spec.tokenizer_version,
        special_tokens_checked: SPECIAL_TOKENS.len() + spec.special_tokens.len(),
        roundtrip_samples: samples.len(),
    })
}
