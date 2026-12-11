//! Hugging Face Hub `eval_results` YAML support.
//!
//! The Hub reads evaluation scores from a model repository's
//! `.eval_results/*.yaml`. Each file is a YAML sequence of entries; one entry
//! names a benchmark dataset and task, carries the metric value, and may add
//! attribution and provenance fields.
//!
//! This module is **write-only**. It validates values and emits the fixed
//! schema with a small hand-written emitter, so it does not depend on a general
//! YAML parser. It does not run a benchmark, and it cannot mint the Hub's
//! `verifyToken`. See `docs/eval-results.md` for the field mapping and caveats.
//!
//! Reference:
//! <https://huggingface.co/docs/hub/en/eval-results>

use std::io::Write;
use std::path::{Path, PathBuf};

use chrono::{DateTime, NaiveDate};
use thiserror::Error;

/// One evaluation result in `.eval_results/*.yaml`.
///
/// A file is a sequence of these entries, emitted as a top-level YAML
/// sequence (see [`to_yaml`]).
#[derive(Debug, Clone, PartialEq)]
pub struct EvalResult {
    /// The benchmark dataset and task the score belongs to.
    pub dataset: EvalDataset,
    /// The metric value. Must be finite.
    pub value: f64,
    /// Optional Hub signature proving the evaluation ran in an auditable
    /// environment. FerrisRes does not produce this field.
    pub verify_token: Option<String>,
    /// Optional ISO-8601 date (`YYYY-MM-DD`) or RFC 3339 datetime string.
    pub date: Option<String>,
    /// Optional attribution for the result.
    pub source: Option<EvalSource>,
    /// Optional free-form description of the evaluation setup.
    pub notes: Option<String>,
}

/// The benchmark dataset and task an [`EvalResult`] refers to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalDataset {
    /// Hub dataset id. The Hub requires a registered Benchmark, conventionally
    /// `owner/name`; local dataset ids are accepted here and validated only for
    /// non-emptiness.
    pub id: String,
    /// Task id declared by the dataset's `eval.yaml`.
    pub task_id: String,
    /// Optional dataset revision (usually a commit hash).
    pub revision: Option<String>,
}

/// Attribution for an [`EvalResult`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalSource {
    /// Link to the source, required whenever `source` is present.
    pub url: String,
    /// Optional display name.
    pub name: Option<String>,
    /// Optional Hub user name.
    pub user: Option<String>,
    /// Optional Hub organisation name.
    pub org: Option<String>,
}

/// Errors produced while validating, serialising or writing results.
#[derive(Debug, Error)]
pub enum EvalResultsError {
    #[error("dataset.id must not be empty")]
    EmptyDatasetId,

    #[error("dataset.task_id must not be empty")]
    EmptyTaskId,

    #[error("value must be a finite number, got {0}")]
    NonFiniteValue(f64),

    #[error("date {0:?} is not a YYYY-MM-DD date or an RFC 3339 datetime")]
    InvalidDate(String),

    #[error("source.url must not be empty when source is provided")]
    EmptySourceUrl,

    #[error("filename {0:?} must be a plain file name without path separators")]
    InvalidFilename(String),

    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

impl EvalResult {
    /// Check every constraint the Hub format and this writer care about.
    ///
    /// An empty value or notes string is allowed; identity, value and source
    /// URL are not. A dataset id is not required to be `owner/name` because
    /// local and pre-registration ids are legitimate during development.
    pub fn validate(&self) -> Result<(), EvalResultsError> {
        if self.dataset.id.trim().is_empty() {
            return Err(EvalResultsError::EmptyDatasetId);
        }
        if self.dataset.task_id.trim().is_empty() {
            return Err(EvalResultsError::EmptyTaskId);
        }
        if !self.value.is_finite() {
            return Err(EvalResultsError::NonFiniteValue(self.value));
        }
        if let Some(source) = &self.source {
            if source.url.trim().is_empty() {
                return Err(EvalResultsError::EmptySourceUrl);
            }
        }
        if let Some(date) = &self.date {
            validate_date(date)?;
        }
        Ok(())
    }

    /// Build a stable, filesystem-safe default file name for this entry.
    ///
    /// The name is `{dataset}-{task}.yaml`, with both parts lowercased and
    /// non-alphanumeric runs collapsed to `-`.
    pub fn default_filename(&self) -> String {
        let dataset = slugify(&self.dataset.id);
        let task = slugify(&self.dataset.task_id);
        match (dataset.is_empty(), task.is_empty()) {
            (true, true) => "eval-results.yaml".to_string(),
            (true, false) => format!("{task}.yaml"),
            (false, true) => format!("{dataset}.yaml"),
            (false, false) => format!("{dataset}-{task}.yaml"),
        }
    }
}

/// Validate and serialise results as a top-level YAML sequence.
///
/// Field order is the order used by the Hub documentation. Dates are always
/// emitted as double-quoted strings: a plain `2025-01-15` is valid YAML but
/// YAML 1.1 parsers (including PyYAML) resolve it to a `datetime.date`, while
/// the Hub schema says the field is a string.
pub fn to_yaml(results: &[EvalResult]) -> Result<String, EvalResultsError> {
    for result in results {
        result.validate()?;
    }
    Ok(emit_results(results))
}

/// Write one result to `<out_dir>/.eval_results/<filename>`.
///
/// The `.eval_results` directory is created when absent. `filename` is
/// normalised to end in `.yaml`; when `None`, [`EvalResult::default_filename`]
/// is used. The write is atomic: a temporary file in the destination directory
/// is flushed and renamed over the target.
pub fn write_entry(
    out_dir: impl AsRef<Path>,
    filename: Option<&str>,
    result: &EvalResult,
) -> Result<PathBuf, EvalResultsError> {
    result.validate()?;

    let directory = out_dir.as_ref().join(".eval_results");
    std::fs::create_dir_all(&directory).map_err(|source| EvalResultsError::Io {
        path: directory.clone(),
        source,
    })?;

    let filename = match filename {
        Some(name) => normalise_filename(name)?,
        None => result.default_filename(),
    };
    let path = directory.join(filename);
    let yaml = to_yaml(std::slice::from_ref(result))?;
    write_atomic(&path, yaml.as_bytes())?;
    Ok(path)
}

/// Return true when `id` has the Hub's conventional `owner/name` shape.
///
/// This is a hint for callers, not a validation rule: local ids are accepted by
/// [`EvalResult::validate`] so a result can be prepared before the dataset is
/// registered.
pub fn looks_like_hub_dataset_id(id: &str) -> bool {
    let mut parts = id.split('/');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(owner), Some(name), None) => {
            !owner.trim().is_empty()
                && !name.trim().is_empty()
                && !owner.contains(char::is_whitespace)
                && !name.contains(char::is_whitespace)
        }
        _ => false,
    }
}

fn emit_results(results: &[EvalResult]) -> String {
    if results.is_empty() {
        return "[]\n".to_string();
    }

    let mut output = String::new();
    for result in results {
        emit_entry(&mut output, result);
    }
    output
}

fn emit_entry(output: &mut String, result: &EvalResult) {
    output.push_str("- dataset:\n");
    push_field(output, 4, "id", &scalar(&result.dataset.id));
    push_field(output, 4, "task_id", &scalar(&result.dataset.task_id));
    if let Some(revision) = &result.dataset.revision {
        push_field(output, 4, "revision", &scalar(revision));
    }

    output.push_str("  value: ");
    output.push_str(&result.value.to_string());
    output.push('\n');

    if let Some(token) = &result.verify_token {
        push_field(output, 2, "verifyToken", &scalar(token));
    }
    if let Some(date) = &result.date {
        // Always a quoted string, even though the value is already validated.
        push_field(output, 2, "date", &quote(date));
    }
    if let Some(source) = &result.source {
        output.push_str("  source:\n");
        push_field(output, 4, "url", &scalar(&source.url));
        if let Some(name) = &source.name {
            push_field(output, 4, "name", &scalar(name));
        }
        if let Some(user) = &source.user {
            push_field(output, 4, "user", &scalar(user));
        }
        if let Some(org) = &source.org {
            push_field(output, 4, "org", &scalar(org));
        }
    }
    if let Some(notes) = &result.notes {
        push_field(output, 2, "notes", &scalar(notes));
    }
}

fn push_field(output: &mut String, indent: usize, key: &str, value: &str) {
    for _ in 0..indent {
        output.push(' ');
    }
    output.push_str(key);
    output.push_str(": ");
    output.push_str(value);
    output.push('\n');
}

/// Emit a string as a plain scalar when that is unambiguous, otherwise quote.
fn scalar(value: &str) -> String {
    if is_plain_safe(value) {
        value.to_string()
    } else {
        quote(value)
    }
}

/// Conservative plain-scalar test.
///
/// Plain style is used only for a value that cannot be mistaken for another
/// YAML type and contains none of the characters the Hub examples quote. Any
/// other value is emitted as a double-quoted string.
fn is_plain_safe(value: &str) -> bool {
    if value.is_empty() || value.trim() != value {
        return false;
    }
    if value.chars().any(char::is_control) {
        return false;
    }

    let first = match value.chars().next() {
        Some(first) => first,
        None => return false,
    };
    if first.is_ascii_digit()
        || matches!(
            first,
            '-' | '?'
                | ':'
                | ','
                | '['
                | ']'
                | '{'
                | '}'
                | '#'
                | '&'
                | '*'
                | '!'
                | '|'
                | '>'
                | '\''
                | '"'
                | '%'
                | '@'
                | '`'
                | '~'
        )
    {
        return false;
    }

    if value.chars().any(|character| {
        matches!(
            character,
            ':' | '#'
                | '['
                | ']'
                | '{'
                | '}'
                | ','
                | '"'
                | '\''
                | '\\'
                | '&'
                | '*'
                | '!'
                | '|'
                | '>'
                | '%'
                | '@'
                | '`'
        )
    }) {
        return false;
    }

    !resolves_non_string(value)
}

fn resolves_non_string(value: &str) -> bool {
    let lower = value.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "null"
            | "~"
            | "true"
            | "false"
            | "yes"
            | "no"
            | "on"
            | "off"
            | "y"
            | "n"
            | ".nan"
            | ".inf"
            | "-.inf"
            | "+.inf"
    ) || value.parse::<f64>().is_ok()
        || value.parse::<i64>().is_ok()
}

/// Emit a double-quoted YAML string with escapes for quotes and control bytes.
fn quote(value: &str) -> String {
    let mut quoted = String::with_capacity(value.len() + 2);
    quoted.push('"');
    for character in value.chars() {
        match character {
            '"' => quoted.push_str("\\\""),
            '\\' => quoted.push_str("\\\\"),
            '\n' => quoted.push_str("\\n"),
            '\r' => quoted.push_str("\\r"),
            '\t' => quoted.push_str("\\t"),
            character if character.is_control() => {
                quoted.push_str(&format!("\\u{:04x}", character as u32));
            }
            character => quoted.push(character),
        }
    }
    quoted.push('"');
    quoted
}

fn validate_date(value: &str) -> Result<(), EvalResultsError> {
    // Strict `YYYY-MM-DD`: chrono's numeric parsing is permissive about
    // zero-padding, so compare the canonical rendering as well.
    if let Ok(date) = NaiveDate::parse_from_str(value, "%Y-%m-%d") {
        if date.format("%Y-%m-%d").to_string() == value {
            return Ok(());
        }
    }
    if DateTime::parse_from_rfc3339(value).is_ok() {
        return Ok(());
    }
    Err(EvalResultsError::InvalidDate(value.to_string()))
}

fn normalise_filename(name: &str) -> Result<String, EvalResultsError> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || Path::new(trimmed).components().count() != 1
    {
        return Err(EvalResultsError::InvalidFilename(name.to_string()));
    }
    if trimmed.ends_with(".yaml") {
        Ok(trimmed.to_string())
    } else {
        Ok(format!("{trimmed}.yaml"))
    }
}

fn slugify(value: &str) -> String {
    let mut slug = String::with_capacity(value.len());
    let mut last_was_dash = false;
    for character in value.chars().flat_map(char::to_lowercase) {
        if character.is_ascii_alphanumeric() {
            slug.push(character);
            last_was_dash = false;
        } else if !last_was_dash && !slug.is_empty() {
            slug.push('-');
            last_was_dash = true;
        }
    }
    while slug.ends_with('-') {
        slug.pop();
    }
    slug
}

fn write_atomic(path: &Path, contents: &[u8]) -> Result<(), EvalResultsError> {
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    let directory = path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("eval-results.yaml");

    let mut temporary = None;
    for attempt in 0..100 {
        let nonce = COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = directory.join(format!(
            ".{file_name}.tmp-{}-{nonce}-{attempt}",
            std::process::id()
        ));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                temporary = Some((candidate, file));
                break;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(source) => {
                return Err(EvalResultsError::Io {
                    path: candidate,
                    source,
                })
            }
        }
    }

    let (temporary_path, mut file) = temporary.ok_or_else(|| EvalResultsError::Io {
        path: path.to_path_buf(),
        source: std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not allocate a unique temporary file",
        ),
    })?;

    let write_result = (|| -> std::io::Result<()> {
        file.write_all(contents)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temporary_path, path)
    })();

    if let Err(source) = write_result {
        let _ = std::fs::remove_file(&temporary_path);
        return Err(EvalResultsError::Io {
            path: path.to_path_buf(),
            source,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_result() -> EvalResult {
        EvalResult {
            dataset: EvalDataset {
                id: "Idavidrein/gpqa".to_string(),
                task_id: "gpqa_diamond".to_string(),
                revision: None,
            },
            value: 0.412,
            verify_token: None,
            date: None,
            source: None,
            notes: None,
        }
    }

    fn full_result() -> EvalResult {
        EvalResult {
            dataset: EvalDataset {
                id: "cais/hle".to_string(),
                task_id: "default".to_string(),
                revision: Some("5503434ddd753f426f4b38109466949a1217c2bb".to_string()),
            },
            value: 20.9,
            verify_token: Some("token-from-hf-jobs".to_string()),
            date: Some("2025-01-15T10:30:00Z".to_string()),
            source: Some(EvalSource {
                url: "https://huggingface.co/spaces/SaylorTwift/smollm3-mmlu-pro".to_string(),
                name: Some("Eval traces".to_string()),
                user: Some("SaylorTwift".to_string()),
                org: Some("cais".to_string()),
            }),
            notes: Some("no-tools".to_string()),
        }
    }

    #[test]
    fn emits_the_spec_minimal_example_exactly() {
        let yaml = to_yaml(&[minimal_result()]).expect("serialise");
        assert_eq!(
            yaml,
            "- dataset:\n    id: Idavidrein/gpqa\n    task_id: gpqa_diamond\n  value: 0.412\n"
        );
    }

    #[test]
    fn emits_the_full_spec_example_exactly() {
        let yaml = to_yaml(&[full_result()]).expect("serialise");
        assert_eq!(
            yaml,
            concat!(
                "- dataset:\n",
                "    id: cais/hle\n",
                "    task_id: default\n",
                "    revision: \"5503434ddd753f426f4b38109466949a1217c2bb\"\n",
                "  value: 20.9\n",
                "  verifyToken: token-from-hf-jobs\n",
                "  date: \"2025-01-15T10:30:00Z\"\n",
                "  source:\n",
                "    url: \"https://huggingface.co/spaces/SaylorTwift/smollm3-mmlu-pro\"\n",
                "    name: Eval traces\n",
                "    user: SaylorTwift\n",
                "    org: cais\n",
                "  notes: no-tools\n",
            )
        );
    }

    #[test]
    fn dates_are_always_double_quoted() {
        for date in [
            "2025-01-15",
            "2025-01-15T10:30:00Z",
            "2025-01-15T10:30:00+02:00",
        ] {
            let mut result = minimal_result();
            result.date = Some(date.to_string());
            let yaml = to_yaml(std::slice::from_ref(&result)).expect("serialise");
            assert!(
                yaml.contains(&format!("date: \"{date}\"")),
                "date {date} was not double-quoted: {yaml}"
            );
        }
    }

    #[test]
    fn quotes_special_characters_in_notes_and_source_names() {
        let mut result = minimal_result();
        result.notes = Some(
            "tools: none # no chain-of-thought [experimental] \"quoted\" 'single' &anchor *alias"
                .to_string(),
        );
        result.source = Some(EvalSource {
            url: "https://example.test/report?x=1#section".to_string(),
            name: Some(": leading colon # hash [bracket] \"quote\"".to_string()),
            user: Some("  padded user  ".to_string()),
            org: Some("{braces}".to_string()),
        });

        let yaml = to_yaml(std::slice::from_ref(&result)).expect("serialise");
        assert!(
            yaml.contains(
                "notes: \"tools: none # no chain-of-thought [experimental] \\\"quoted\\\" 'single' &anchor *alias\""
            ),
            "notes were not quoted safely: {yaml}"
        );
        assert!(
            yaml.contains("name: \": leading colon # hash [bracket] \\\"quote\\\"\""),
            "source name was not quoted safely: {yaml}"
        );
        assert!(yaml.contains("user: \"  padded user  \""));
        assert!(yaml.contains("org: \"{braces}\""));
        assert!(yaml.contains("url: \"https://example.test/report?x=1#section\""));
    }

    #[test]
    fn quotes_strings_that_would_resolve_as_non_strings() {
        let mut result = minimal_result();
        result.dataset.id = "true".to_string();
        result.dataset.task_id = "123".to_string();
        result.notes = Some("null".to_string());

        let yaml = to_yaml(std::slice::from_ref(&result)).expect("serialise");
        assert!(yaml.contains("id: \"true\""), "{yaml}");
        assert!(yaml.contains("task_id: \"123\""), "{yaml}");
        assert!(yaml.contains("notes: \"null\""), "{yaml}");
    }

    #[test]
    fn omits_optional_fields_when_absent() {
        let yaml = to_yaml(&[minimal_result()]).expect("serialise");
        for field in ["revision:", "verifyToken:", "date:", "source:", "notes:"] {
            assert!(
                !yaml.contains(field),
                "optional field {field} should be omitted: {yaml}"
            );
        }
    }

    #[test]
    fn top_level_yaml_is_a_sequence() {
        let yaml = to_yaml(&[minimal_result(), full_result()]).expect("serialise");
        assert!(yaml.starts_with("- dataset:\n"), "{yaml}");
        assert_eq!(yaml.matches("- dataset:\n").count(), 2, "{yaml}");
    }

    #[test]
    fn rejects_empty_dataset_and_task_ids() {
        let mut result = minimal_result();
        result.dataset.id = "  ".to_string();
        assert!(matches!(
            result.validate(),
            Err(EvalResultsError::EmptyDatasetId)
        ));

        let mut result = minimal_result();
        result.dataset.task_id = String::new();
        assert!(matches!(
            result.validate(),
            Err(EvalResultsError::EmptyTaskId)
        ));
    }

    #[test]
    fn rejects_non_finite_values() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut result = minimal_result();
            result.value = value;
            assert!(matches!(
                result.validate(),
                Err(EvalResultsError::NonFiniteValue(_))
            ));
            assert!(to_yaml(std::slice::from_ref(&result)).is_err());
        }
    }

    #[test]
    fn rejects_empty_source_url() {
        let mut result = minimal_result();
        result.source = Some(EvalSource {
            url: "  ".to_string(),
            name: None,
            user: None,
            org: None,
        });
        assert!(matches!(
            result.validate(),
            Err(EvalResultsError::EmptySourceUrl)
        ));
    }

    #[test]
    fn accepts_only_supported_dates() {
        let valid = [
            "2025-01-15",
            "2025-01-15T10:30:00Z",
            "2025-01-15T10:30:00+02:00",
        ];
        for date in valid {
            let mut result = minimal_result();
            result.date = Some(date.to_string());
            assert!(result.validate().is_ok(), "{date} should be valid");
        }

        let invalid = [
            "15-01-2025",
            "2025-13-01",
            "2025-02-30",
            "2025-1-5",
            "2025-01-15 10:30:00",
            "not-a-date",
        ];
        for date in invalid {
            let mut result = minimal_result();
            result.date = Some(date.to_string());
            assert!(
                matches!(result.validate(), Err(EvalResultsError::InvalidDate(_))),
                "{date} should be invalid"
            );
        }
    }

    #[test]
    fn writer_creates_the_directory_and_writes_exact_yaml() {
        let unique = format!(
            "frs-eval-results-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let out_dir = std::env::temp_dir().join(unique);
        let result = minimal_result();

        let path = write_entry(&out_dir, None, &result).expect("write entry");
        assert_eq!(
            path,
            out_dir
                .join(".eval_results")
                .join("idavidrein-gpqa-gpqa-diamond.yaml")
        );
        assert!(path.exists());

        let contents = std::fs::read_to_string(&path).expect("read back");
        assert_eq!(
            contents,
            "- dataset:\n    id: Idavidrein/gpqa\n    task_id: gpqa_diamond\n  value: 0.412\n"
        );

        std::fs::remove_dir_all(&out_dir).ok();
    }

    #[test]
    fn writer_appends_yaml_and_rejects_traversal() {
        let unique = format!(
            "frs-eval-results-filename-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let out_dir = std::env::temp_dir().join(unique);
        let path = write_entry(&out_dir, Some("my-score"), &minimal_result()).expect("write entry");
        assert_eq!(path.file_name().unwrap(), "my-score.yaml");

        let error = write_entry(&out_dir, Some("../escape.yaml"), &minimal_result());
        assert!(matches!(error, Err(EvalResultsError::InvalidFilename(_))));

        std::fs::remove_dir_all(&out_dir).ok();
    }

    #[test]
    fn default_filename_is_a_stable_slug() {
        let result = minimal_result();
        assert_eq!(
            result.default_filename(),
            "idavidrein-gpqa-gpqa-diamond.yaml"
        );
    }

    #[test]
    fn hub_id_hint_does_not_reject_local_ids() {
        assert!(looks_like_hub_dataset_id("cais/hle"));
        assert!(!looks_like_hub_dataset_id("local-benchmark"));
        assert!(!looks_like_hub_dataset_id("a/b/c"));

        let mut result = minimal_result();
        result.dataset.id = "local-benchmark".to_string();
        assert!(result.validate().is_ok());
    }
}
