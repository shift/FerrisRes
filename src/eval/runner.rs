//! The suite runner behind `ferrisres eval`.
//!
//! The record shape is fixed by `docs/eval-runner.md`; fields are not added
//! without a spec change. The tokenizer suite is the first implemented suite:
//! it reuses the existing round-trip validator and fertility measurement, needs
//! no trained model, and writes counts plus named failure reasons.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

use crate::tokenizer::validate::{check_roundtrip, tokenizer_file};
use crate::tokenizer::{fertility_text, sha256_hex};

/// Version of the tokenizer suite; bump when its cases or semantics change.
pub const TOKENIZER_SUITE_VERSION: u32 = 1;
pub const RUNNER_SUITE_VERSION: u32 = 1;

/// A model identity in the eval record.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelInfo {
    pub id: String,
    pub version: String,
    pub weights_sha256: String,
}

/// The device a run was recorded on.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeviceInfo {
    pub name: String,
    pub backend: String,
}

/// One metric row in the eval record. Numeric values are JSON numbers so
/// counts serialize as integers and rates as floats, as in the spec example.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Metric {
    pub name: String,
    pub value: serde_json::Value,
    pub unit: String,
    pub threshold: serde_json::Value,
    pub pass: bool,
}

/// One failed case and its reason. A failure without a reason is invalid.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Failure {
    pub case: String,
    pub reason: String,
}

/// The eval record from `docs/eval-runner.md`; exactly these fields.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EvalRecord {
    pub model: ModelInfo,
    pub suite: String,
    pub suite_version: u32,
    pub code_commit: String,
    pub tokenizer_sha256: String,
    pub device: DeviceInfo,
    pub repeats: u32,
    pub seed: u64,
    pub cases: usize,
    pub passed: usize,
    pub failed: usize,
    pub metrics: Vec<Metric>,
    pub failures: Vec<Failure>,
    pub started: String,
    pub finished: String,
}

/// Options for one `ferrisres eval` run.
#[derive(Debug, Clone)]
pub struct EvalRunOptions {
    /// Suite name, currently `tokenizer`.
    pub suite: String,
    /// Model/config/tokenizer artefact path. For the tokenizer suite this may
    /// point at a tokenizer artefact directory or `tokenizer.json` when no
    /// trained model exists yet.
    pub model: PathBuf,
    /// Explicit tokenizer path; derived from `model` when omitted.
    pub tokenizer: Option<PathBuf>,
    /// Optional fixture suite JSON (used by tests and custom held-out sets).
    pub fixtures: Option<PathBuf>,
    pub repeats: u32,
    pub seed: u64,
    /// Recorded device; defaults to `cpu`.
    pub device: String,
}

impl EvalRunOptions {
    pub fn new(suite: impl Into<String>, model: impl Into<PathBuf>) -> Self {
        Self {
            suite: suite.into(),
            model: model.into(),
            tokenizer: None,
            fixtures: None,
            repeats: 1,
            seed: 0,
            device: "cpu".to_string(),
        }
    }
}

/// Tokenizer suite fixture manifest. This is an input fixture format, not part
/// of the result record: `{"cases": [...]}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FixtureSuite {
    pub cases: Vec<FixtureCase>,
}

/// One deterministic tokenizer fixture case.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FixtureCase {
    /// Encode/decode must return the exact text with no unknown tokens.
    RoundTrip { case: String, text: String },
    /// Tokens per byte must not exceed `max_tokens_per_byte`.
    Fertility {
        case: String,
        text: String,
        max_tokens_per_byte: f64,
    },
}

impl FixtureCase {
    fn name(&self) -> &str {
        match self {
            FixtureCase::RoundTrip { case, .. } | FixtureCase::Fertility { case, .. } => case,
        }
    }
}

/// Run one suite and return its record. The caller writes the record and
/// chooses the process exit status from `record.failed`.
pub fn run_suite(options: &EvalRunOptions) -> Result<EvalRecord> {
    let suite = options.suite.trim();
    if suite.is_empty() {
        anyhow::bail!("eval_suite_empty: suite name is empty");
    }
    match suite {
        "tokenizer" => run_tokenizer_suite(options),
        other => anyhow::bail!(
            "eval_suite_unknown: unknown suite {other:?}; implemented suites: tokenizer"
        ),
    }
}

/// Run one suite, write the record as pretty JSON to `out`, and return it.
pub fn run_suite_to_file(options: &EvalRunOptions, out: &Path) -> Result<EvalRecord> {
    let record = run_suite(options)?;
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("eval_out_write_failed: create {}", parent.display())
            })?;
        }
    }
    let json = serde_json::to_string_pretty(&record)?;
    std::fs::write(out, format!("{json}\n"))
        .with_context(|| format!("eval_out_write_failed: write {}", out.display()))?;
    Ok(record)
}

fn default_tokenizer_fixtures() -> Vec<FixtureCase> {
    let roundtrip = [
        (
            "roundtrip-ascii",
            "The quick brown fox jumps over the lazy dog.\n",
        ),
        (
            "roundtrip-rust-whitespace",
            "fn main() {\n\tlet s = \"trailing spaces   \";\n\tprintln!(\"{s}\\\\n\");\n}\n",
        ),
        (
            "roundtrip-utf8",
            "UTF-8: ä ö ü ß 日本語 🦀 – “quotes”\n",
        ),
        (
            "roundtrip-german",
            "Die Quelle bleibt unverändert. Groß- und Kleinschreibung ist wichtig.\n",
        ),
    ];
    let fertility = [
        (
            "fertility-rust",
            "use std::collections::HashMap;\n\npub struct Cache {\n\tentries: HashMap<String, Vec<u8>>,\n}\n",
        ),
        (
            "fertility-json",
            "{\n\t\"name\": \"ferrisres\",\n\t\"tools\": [{\"name\": \"read_file\"}]\n}\n",
        ),
    ];
    let mut cases: Vec<FixtureCase> = roundtrip
        .into_iter()
        .map(|(case, text)| FixtureCase::RoundTrip {
            case: case.to_string(),
            text: text.to_string(),
        })
        .collect();
    cases.extend(fertility.into_iter().map(|(case, text)| FixtureCase::Fertility {
        case: case.to_string(),
        text: text.to_string(),
        // A byte-fallback tokenizer cannot exceed one token per byte; the
        // fixture gate catches expansion rather than claiming a teacher ratio.
        max_tokens_per_byte: 1.0,
    }));
    cases
}

fn load_fixtures(options: &EvalRunOptions) -> Result<Vec<FixtureCase>> {
    let cases = match &options.fixtures {
        Some(path) => {
            let text = std::fs::read_to_string(path).with_context(|| {
                format!("eval_fixtures_read_failed: read {}", path.display())
            })?;
            let suite: FixtureSuite = serde_json::from_str(&text).map_err(|e| {
                anyhow::anyhow!(
                    "eval_fixtures_invalid: parse {}: {e}",
                    path.display()
                )
            })?;
            suite.cases
        }
        None => default_tokenizer_fixtures(),
    };
    if cases.is_empty() {
        anyhow::bail!("eval_suite_empty: suite tokenizer has no cases");
    }
    for case in &cases {
        if case.name().trim().is_empty() {
            anyhow::bail!("eval_fixtures_invalid: a case has an empty name");
        }
    }
    Ok(cases)
}

fn resolve_tokenizer_path(options: &EvalRunOptions) -> Result<PathBuf> {
    if let Some(path) = &options.tokenizer {
        return Ok(tokenizer_file(path));
    }
    let model = &options.model;
    if model.is_dir() {
        let candidate = model.join("tokenizer.json");
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    if model.file_name().and_then(|n| n.to_str()) == Some("tokenizer.json") && model.is_file() {
        return Ok(model.clone());
    }
    if let Some(parent) = model.parent() {
        let candidate = parent.join("tokenizer.json");
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    anyhow::bail!(
        "eval_tokenizer_required: pass --tokenizer <tokenizer.json> or point --model at a tokenizer artefact containing tokenizer.json"
    )
}

fn run_tokenizer_suite(options: &EvalRunOptions) -> Result<EvalRecord> {
    if options.repeats == 0 {
        anyhow::bail!("eval_repeats_invalid: --repeats must be at least 1");
    }
    // Reject an empty fixture suite before loading the tokenizer so the named
    // error is independent of the model/tokenizer fixture.
    let cases = load_fixtures(options)?;
    let tokenizer_path = resolve_tokenizer_path(options)?;
    let bytes = std::fs::read(&tokenizer_path).map_err(|e| {
        anyhow::anyhow!(
            "eval_tokenizer_load_failed: cannot read {}: {e}",
            tokenizer_path.display()
        )
    })?;
    let tokenizer_sha256 = sha256_hex(&bytes);
    let tokenizer = Tokenizer::from_bytes(&bytes).map_err(|e| {
        anyhow::anyhow!(
            "eval_tokenizer_load_failed: cannot parse {}: {e}",
            tokenizer_path.display()
        )
    })?;

    let started = utc_timestamp();
    let mut passed = 0usize;
    let mut failures = Vec::new();
    let mut metrics = Vec::new();
    let mut roundtrip_total = 0usize;
    let mut roundtrip_passed = 0usize;
    let mut fertility_total = 0usize;
    let mut fertility_passed = 0usize;

    for case in &cases {
        let mut case_passed = true;
        let mut first_failure: Option<String> = None;
        match case {
            FixtureCase::RoundTrip { case: name, text } => {
                roundtrip_total += 1;
                for repeat in 0..options.repeats {
                    if let Err(err) = check_roundtrip(&tokenizer, text) {
                        case_passed = false;
                        let reason = err.to_string();
                        first_failure.get_or_insert_with(|| {
                            if options.repeats > 1 {
                                format!("repeat {}: {reason}", repeat + 1)
                            } else {
                                reason
                            }
                        });
                    }
                }
                if case_passed {
                    roundtrip_passed += 1;
                }
                let _ = name;
            }
            FixtureCase::Fertility {
                case: name,
                text,
                max_tokens_per_byte,
            } => {
                fertility_total += 1;
                let mut case_reason = None;
                let mut observed: Option<f64> = None;
                for repeat in 0..options.repeats {
                    match fertility_text(&tokenizer, text) {
                        Ok(report) => {
                            observed = Some(report.tokens_per_byte);
                            if report.tokens_per_byte > *max_tokens_per_byte {
                                case_passed = false;
                                let reason = format!(
                                    "tokens/byte {:.6} exceeds threshold {:.6}",
                                    report.tokens_per_byte, max_tokens_per_byte
                                );
                                case_reason.get_or_insert_with(|| {
                                    if options.repeats > 1 {
                                        format!("repeat {}: {reason}", repeat + 1)
                                    } else {
                                        reason
                                    }
                                });
                            }
                        }
                        Err(err) => {
                            case_passed = false;
                            let reason = err.to_string();
                            case_reason.get_or_insert_with(|| {
                                if options.repeats > 1 {
                                    format!("repeat {}: {reason}", repeat + 1)
                                } else {
                                    reason
                                }
                            });
                        }
                    }
                }
                if case_passed {
                    fertility_passed += 1;
                } else {
                    first_failure = case_reason;
                }
                let value = observed.unwrap_or(0.0);
                metrics.push(Metric {
                    name: format!("tokens_per_byte.{name}"),
                    value: serde_json::json!(value),
                    unit: "tokens/byte".to_string(),
                    threshold: serde_json::json!(*max_tokens_per_byte),
                    pass: case_passed,
                });
            }
        }
        if case_passed {
            passed += 1;
        } else {
            failures.push(Failure {
                case: case.name().to_string(),
                reason: first_failure
                    .filter(|r| !r.is_empty())
                    .unwrap_or_else(|| "case failed without a diagnostic".to_string()),
            });
        }
    }

    let total = cases.len();
    let failed = failures.len();
    debug_assert_eq!(passed + failed, total);
    if roundtrip_total > 0 {
        metrics.insert(
            0,
            Metric {
                name: "tokenizer_roundtrip".to_string(),
                value: serde_json::json!(roundtrip_passed),
                unit: "cases".to_string(),
                threshold: serde_json::json!(roundtrip_total),
                pass: roundtrip_passed == roundtrip_total,
            },
        );
    }
    if fertility_total > 0 {
        let insert_at = usize::from(roundtrip_total > 0);
        metrics.insert(
            insert_at,
            Metric {
                name: "tokenizer_fertility".to_string(),
                value: serde_json::json!(fertility_passed),
                unit: "cases".to_string(),
                threshold: serde_json::json!(fertility_total),
                pass: fertility_passed == fertility_total,
            },
        );
    }
    let finished = utc_timestamp();
    let model = model_info(&options.model);
    let device = options.device.trim();
    let device = if device.is_empty() { "cpu" } else { device };
    Ok(EvalRecord {
        model,
        suite: "tokenizer".to_string(),
        suite_version: TOKENIZER_SUITE_VERSION,
        code_commit: code_commit(),
        tokenizer_sha256,
        device: DeviceInfo {
            name: device.to_string(),
            backend: device.to_string(),
        },
        repeats: options.repeats,
        seed: options.seed,
        cases: total,
        passed,
        failed,
        metrics,
        failures,
        started,
        finished,
    })
}

fn looks_like_version(name: &str) -> bool {
    name.chars().next().is_some_and(|c| c.is_ascii_digit())
        && name.chars().any(|c| c == '.')
}

fn parse_json_object(path: &Path) -> Option<serde_json::Value> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

fn model_info(model: &Path) -> ModelInfo {
    let mut id: Option<String> = None;
    let mut version: Option<String> = None;
    let mut weights_path: Option<PathBuf> = None;

    let config_path = if model.is_dir() {
        let candidate = model.join("config.json");
        candidate.is_file().then_some(candidate)
    } else if model.extension().and_then(|e| e.to_str()) == Some("json")
        && model.file_name().and_then(|n| n.to_str()) != Some("tokenizer.json")
    {
        Some(model.to_path_buf())
    } else {
        None
    };
    if let Some(cfg_path) = &config_path {
        if let Some(cfg) = parse_json_object(cfg_path) {
            if let Some(obj) = cfg.as_object() {
                id = obj
                    .get("model_id")
                    .or_else(|| obj.get("id"))
                    .or_else(|| obj.get("tokenizer"))
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                version = obj
                    .get("model_version")
                    .or_else(|| obj.get("tokenizer_version"))
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
            }
        }
        let stem = cfg_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        if id.is_none() {
            id = Some(stem.to_string());
        }
        let sibling = PathBuf::from(format!("{}.safetensors", crate::tokenizer::validate::checkpoint_prefix(cfg_path).display()));
        if sibling.is_file() {
            weights_path = Some(sibling);
        }
    } else if model.is_dir() {
        let name = model
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("tokenizer");
        if looks_like_version(name) {
            version = Some(name.to_string());
            id = model
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .map(str::to_string);
        } else {
            id = Some(name.to_string());
        }
    } else if model.file_name().and_then(|n| n.to_str()) == Some("tokenizer.json") {
        if let Some(parent) = model.parent() {
            let name = parent
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("tokenizer");
            if looks_like_version(name) {
                version = Some(name.to_string());
                id = parent
                    .parent()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                    .map(str::to_string);
            } else {
                id = Some(name.to_string());
            }
        }
        let sibling = PathBuf::from(format!(
            "{}.safetensors",
            crate::tokenizer::validate::checkpoint_prefix(model).display()
        ));
        if sibling.is_file() {
            weights_path = Some(sibling);
        }
    } else {
        id = model
            .file_stem()
            .and_then(|n| n.to_str())
            .map(str::to_string);
        if let Some(prefix) = crate::tokenizer::validate::checkpoint_prefix(model)
            .to_str()
            .map(PathBuf::from)
        {
            let sibling = PathBuf::from(format!("{}.safetensors", prefix.display()));
            if sibling.is_file() {
                weights_path = Some(sibling);
            }
        }
        if model.extension().and_then(|e| e.to_str()) == Some("safetensors") && model.is_file() {
            weights_path = Some(model.to_path_buf());
        }
    }

    let weights_sha256 = weights_path
        .as_ref()
        .and_then(|p| file_sha256(p).ok())
        .unwrap_or_default();
    ModelInfo {
        id: id.unwrap_or_else(|| "unknown".to_string()),
        version: version.unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string()),
        weights_sha256,
    }
}

fn file_sha256(path: &Path) -> Result<String> {
    use std::io::Read as _;
    let mut file = std::fs::File::open(path)
        .with_context(|| format!("open {} for hashing", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    Ok(out)
}

fn code_commit() -> String {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    resolve_git_commit(manifest_dir).unwrap_or_else(|| "unknown".to_string())
}

fn resolve_git_commit(start: &Path) -> Option<String> {
    let mut dir = Some(start);
    while let Some(current) = dir {
        let dot_git = current.join(".git");
        if dot_git.is_dir() {
            return read_git_commit(&dot_git);
        }
        if dot_git.is_file() {
            let text = std::fs::read_to_string(&dot_git).ok()?;
            let gitdir = text.trim().strip_prefix("gitdir:")?.trim();
            let path = Path::new(gitdir);
            let resolved = if path.is_absolute() {
                path.to_path_buf()
            } else {
                current.join(path)
            };
            return read_git_commit(&resolved);
        }
        dir = current.parent();
    }
    None
}

fn read_git_commit(git_dir: &Path) -> Option<String> {
    let head = std::fs::read_to_string(git_dir.join("HEAD")).ok()?;
    let head = head.trim();
    if let Some(reference) = head.strip_prefix("ref:") {
        let reference = reference.trim();
        // A linked worktree keeps refs in the common git directory.
        let mut dirs = vec![git_dir.to_path_buf()];
        if let Ok(common) = std::fs::read_to_string(git_dir.join("commondir")) {
            let common = common.trim();
            let common_path = Path::new(common);
            dirs.push(if common_path.is_absolute() {
                common_path.to_path_buf()
            } else {
                git_dir.join(common_path)
            });
        }
        for dir in &dirs {
            if let Ok(value) = std::fs::read_to_string(dir.join(reference)) {
                return Some(value.trim().to_string());
            }
        }
        for dir in &dirs {
            let Ok(packed) = std::fs::read_to_string(dir.join("packed-refs")) else {
                continue;
            };
            for line in packed.lines() {
                let line = line.trim();
                if line.starts_with('#') || line.is_empty() {
                    continue;
                }
                let mut parts = line.split_whitespace();
                let sha = parts.next()?;
                let name = parts.next()?;
                if name == reference {
                    return Some(sha.to_string());
                }
            }
        }
        None
    } else if head.len() >= 7 {
        Some(head.to_string())
    } else {
        None
    }
}

fn utc_timestamp() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Howard Hinnant's days-from-civil inverse, valid for Unix timestamps.
fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { year + 1 } else { year };
    (year, month as u32, day as u32)
}

#[allow(dead_code)]
fn _assert_runner_version() -> u32 {
    RUNNER_SUITE_VERSION
}
