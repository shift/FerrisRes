//! `corpus generate`: spec expansion, teacher calls, attempt log and
//! materialise.
//!
//! The flow is:
//!
//! 1. read the spec and expand each shape into variables (deterministic);
//! 2. render `system` and `prompt`, hash the prompt, and skip prompts that
//!    the attempt log already holds;
//! 3. ask the teacher for every remaining prompt (cache first) with bounded
//!    concurrency and rate, checking each answer against the shape's
//!    `expects` and retrying a rejection with a derived seed;
//! 4. append one line per attempt to `<cache_dir>/attempts/<slice>.jsonl`;
//!    `cache_dir` is resolved against the spec's directory at load, so a spec
//!    carries a location, not one machine's absolute path;
//! 5. optionally materialise the accepted attempts into training records.
//!
//! Substitution happens on strings, never on serialized JSON, so a quote or a
//! newline in model output cannot corrupt a record. Only `{name}` where `name`
//! is one or more ASCII word characters is a placeholder: static JSON such as
//! `{"tool": "read_file"}` is literal text.

use crate::corpus::plan::sha256_hex;
use crate::corpus::teacher::{
    cache_key, classify, default_retry_config, CacheKeyInputs, CachedResponse, ClientConfig,
    ResponseCache, Sampling, TeacherClient,
};
use anyhow::{anyhow, bail, Context, Result};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use regex::Regex;
use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Separator between the rendered system prompt and the rendered prompt.
pub const PROMPT_SEPARATOR: &str = "\n\n---\n\n";

/// Minimum accepted answer length, in characters, when materialising.
pub const MIN_RECORD_CHARS: usize = 40;

/// One sentence recorded once in the slice's `.meta.json`, because it is a
/// property of the endpoint, not of any row: this endpoint ignores the seed.
pub const DERIVATION_NOTE: &str = "The endpoint was measured on 2026-12-02 to ignore the seed: two calls with the same seed and sampling returned different text, so the on-disk cache, not the seed, is what makes a repeat run reproducible.";

/// Characters of the prompt hash kept in an attempt row.
pub const PROMPT_HASH_CHARS: usize = 24;

/// What a dry run reports for an endpoint it could not resolve. This is a
/// statement about the machine, not a default: nothing is sent to it.
pub const UNSET_ENDPOINT: &str = "(unset)";

// ---------------------------------------------------------------------------
// Spec
// ---------------------------------------------------------------------------

/// Ordered axes: the declared key order is kept because serde visits a map in
/// document order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Axes(pub Vec<(String, Vec<String>)>);

impl<'de> Deserialize<'de> for Axes {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct AxesVisitor;

        impl<'de> Visitor<'de> for AxesVisitor {
            type Value = Axes;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a map of axis name to a non-empty list of strings")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Axes, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut axes = Vec::new();
                while let Some((key, values)) = map.next_entry::<String, Vec<String>>()? {
                    if values.is_empty() {
                        return Err(de::Error::custom(format!("axis '{key}' has no values")));
                    }
                    if axes
                        .iter()
                        .any(|(seen, _): &(String, Vec<String>)| seen == &key)
                    {
                        return Err(de::Error::custom(format!("axis '{key}' is repeated")));
                    }
                    axes.push((key, values));
                }
                Ok(Axes(axes))
            }
        }

        deserializer.deserialize_map(AxesVisitor)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Spec {
    pub slice: String,
    pub seed: u64,
    #[serde(default)]
    pub licence: Vec<String>,
    #[serde(default = "default_use_scope")]
    pub use_scope: String,
    #[serde(default)]
    pub grounding: String,
    #[serde(default)]
    pub system: String,
    #[serde(default)]
    pub teacher: TeacherSpec,
    pub shapes: Vec<ShapeSpec>,
}

fn default_use_scope() -> String {
    "release".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct TeacherSpec {
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default = "default_temperature")]
    pub temperature: f64,
    #[serde(default = "default_top_p")]
    pub top_p: f64,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default = "default_max_concurrent")]
    pub max_concurrent: usize,
    #[serde(default = "default_max_prompts_per_minute")]
    pub max_prompts_per_minute: u32,
    #[serde(default = "default_timeout_seconds")]
    pub timeout_seconds: u64,
    #[serde(default = "default_repeat_penalty")]
    pub repeat_penalty: f64,
    #[serde(default = "default_retry_on_429")]
    pub retry_on_429: bool,
    /// Attempts per task, including the first. A rejected answer is retried
    /// with a derived seed, so the attempt gets a new cache key.
    #[serde(default = "default_max_attempts")]
    pub max_attempts: u32,
    /// Where responses are cached. Resolved by [`Spec::load`]: a relative
    /// value is taken from the spec file's own directory, an absolute value is
    /// kept unchanged. The resolved value is what the attempt log and
    /// [`ResponseCache`] see, so the resolution happens once.
    #[serde(default = "default_cache_dir")]
    pub cache_dir: PathBuf,
}

impl Default for TeacherSpec {
    fn default() -> Self {
        Self {
            base_url: None,
            model: None,
            temperature: default_temperature(),
            top_p: default_top_p(),
            max_tokens: default_max_tokens(),
            max_concurrent: default_max_concurrent(),
            max_prompts_per_minute: default_max_prompts_per_minute(),
            timeout_seconds: default_timeout_seconds(),
            repeat_penalty: default_repeat_penalty(),
            retry_on_429: default_retry_on_429(),
            max_attempts: default_max_attempts(),
            cache_dir: default_cache_dir(),
        }
    }
}

fn default_temperature() -> f64 {
    0.7
}
fn default_top_p() -> f64 {
    0.95
}
fn default_max_tokens() -> usize {
    700
}
fn default_max_concurrent() -> usize {
    2
}
fn default_max_prompts_per_minute() -> u32 {
    40
}
fn default_timeout_seconds() -> u64 {
    180
}
fn default_repeat_penalty() -> f64 {
    1.08
}
fn default_retry_on_429() -> bool {
    true
}
fn default_max_attempts() -> u32 {
    3
}
/// Default cache location for a spec that declares no `cache_dir`.
///
/// The value is relative on purpose: [`Spec::load`] resolves it against the
/// spec file's directory, so the cache lands beside the spec
/// (`<spec dir>/.cache/teacher`) instead of under whatever directory the
/// command was run from.
fn default_cache_dir() -> PathBuf {
    PathBuf::from(".cache/teacher")
}

/// Resolve `cache_dir` against the directory that holds the spec file.
///
/// A relative value names a location in the spec's own tree, so a spec can say
/// `"../.cache/teacher"` and mean the same place in every checkout. An
/// absolute value is returned unchanged. `..` is left in place: the filesystem
/// resolves it when the path is opened, so this never reimplements path
/// normalisation.
fn resolve_cache_dir(spec_path: &Path, cache_dir: &Path) -> PathBuf {
    if cache_dir.is_absolute() {
        return cache_dir.to_path_buf();
    }
    match spec_path.parent() {
        Some(parent) => parent.join(cache_dir),
        None => cache_dir.to_path_buf(),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ShapeSpec {
    pub name: String,
    pub n: usize,
    #[serde(default)]
    pub axes: Axes,
    pub prompt: String,
    #[serde(default)]
    pub expects: Expects,
    #[serde(default = "default_record")]
    pub record: Value,
}

/// What the answer must look like, checked against the assistant content the
/// teacher wrote (the final assistant turn of the record; see
/// [`check_expects`]).
///
/// The key vocabulary is closed: an unknown key is a spec error at load, the
/// same rule the eval runner applies to check kinds.
#[derive(Debug, Clone, Default)]
pub struct Expects {
    /// The trimmed answer must start with `{` or `[` and end with the
    /// matching bracket: no markdown fence, no prose wrapper.
    pub bare: bool,
    /// Every literal must appear in the answer, in any order.
    pub must_contain: Vec<String>,
    /// A compiled Rust `regex` (no lookaround) that must not match. The
    /// pattern text is kept so a rejection can name it.
    pub forbid: Vec<(String, Regex)>,
}

impl Expects {
    /// True when this shape asks for no check at all.
    pub fn is_empty(&self) -> bool {
        !self.bare && self.must_contain.is_empty() && self.forbid.is_empty()
    }

    /// A one-line description for the dry-run report.
    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if self.bare {
            parts.push("bare".to_string());
        }
        if !self.must_contain.is_empty() {
            parts.push(format!("must_contain: {}", self.must_contain.join(", ")));
        }
        if !self.forbid.is_empty() {
            let patterns: Vec<&str> = self.forbid.iter().map(|(text, _)| text.as_str()).collect();
            parts.push(format!("forbid: {}", patterns.join(" | ")));
        }
        parts.join("; ")
    }
}

impl<'de> Deserialize<'de> for Expects {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ExpectsVisitor;

        impl<'de> Visitor<'de> for ExpectsVisitor {
            type Value = Expects;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an object with the optional keys bare, must_contain and forbid")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Expects, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut expects = Expects::default();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "bare" => expects.bare = map.next_value::<bool>()?,
                        "must_contain" => {
                            expects.must_contain = map.next_value::<Vec<String>>()?;
                        }
                        "forbid" => {
                            for pattern in map.next_value::<Vec<String>>()? {
                                let regex = Regex::new(&pattern).map_err(|error| {
                                    de::Error::custom(format!(
                                        "invalid regex `{pattern}` in expects.forbid: {error}"
                                    ))
                                })?;
                                expects.forbid.push((pattern, regex));
                            }
                        }
                        // Closed vocabulary: name the key and the whole list.
                        other => {
                            return Err(de::Error::custom(format!(
                                "unknown key `{other}` in expects; the vocabulary is: bare, \
                                 must_contain, forbid"
                            )))
                        }
                    }
                }
                Ok(expects)
            }
        }

        deserializer.deserialize_map(ExpectsVisitor)
    }
}


fn default_record() -> Value {
    serde_json::json!({
        "messages": [
            {"role": "system", "content": "{system}"},
            {"role": "user", "content": "{user_prompt}"},
            {"role": "assistant", "content": "{text}"}
        ]
    })
}

impl Spec {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes =
            fs::read(path).with_context(|| format!("cannot read spec {}", path.display()))?;
        let mut spec: Spec = serde_json::from_slice(&bytes)
            .with_context(|| format!("spec {} cannot be loaded", path.display()))?;
        // Resolve here, once: every later use of `cache_dir` (the response
        // cache and the attempt log) reads the already-resolved path.
        spec.teacher.cache_dir = resolve_cache_dir(path, &spec.teacher.cache_dir);
        spec.validate()?;
        Ok(spec)
    }

    fn validate(&self) -> Result<()> {
        if self.slice.trim().is_empty() {
            bail!("spec slice must not be empty");
        }
        if !self
            .slice
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
        {
            bail!(
                "spec slice '{}' must contain only ASCII letters, digits, '.', '-' or '_'",
                self.slice
            );
        }
        if self.shapes.is_empty() {
            bail!("spec '{}' declares no shapes", self.slice);
        }
        let mut names = BTreeSet::new();
        for shape in &self.shapes {
            if shape.name.trim().is_empty() {
                bail!("spec '{}' has a shape with an empty name", self.slice);
            }
            if !names.insert(shape.name.clone()) {
                bail!(
                    "spec '{}' declares shape '{}' twice",
                    self.slice,
                    shape.name
                );
            }
        }
        if !self.teacher.temperature.is_finite() || self.teacher.temperature < 0.0 {
            bail!("teacher.temperature must be a finite, non-negative number");
        }
        if !self.teacher.top_p.is_finite() || !(0.0..=1.0).contains(&self.teacher.top_p) {
            bail!("teacher.top_p must be between 0 and 1");
        }
        if self.teacher.max_prompts_per_minute == 0 {
            bail!("teacher.max_prompts_per_minute must be greater than zero");
        }
        if self.teacher.max_attempts == 0 {
            bail!("teacher.max_attempts must be greater than zero");
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Expectations
// ---------------------------------------------------------------------------

/// Why one answer was rejected. `class` is the closed name the attempt log
/// records; `detail` names the literal, pattern or bracket that failed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rejection {
    pub class: String,
    pub detail: String,
}

/// Check one answer against a shape's `expects`.
///
/// The subject is the assistant content the teacher wrote: today that is the
/// final assistant turn, the one `{text}` fills. A record's other assistant
/// turns are static text in the spec, so checking them would assert a property
/// of the spec that no retry could change. When a later shape has the teacher
/// author more than one assistant turn, every such turn goes through here.
///
/// Order matters only for which class is reported first: bare, then
/// must_contain, then forbid.
pub fn check_expects(expects: &Expects, answer: &str) -> Option<Rejection> {
    if expects.bare && !is_bare(answer) {
        let preview: String = answer.trim().chars().take(48).collect();
        return Some(Rejection {
            class: "not_bare".to_string(),
            detail: format!(
                "answer must start with '{{' or '[' and end with the matching bracket; it starts \
                 with {preview:?}"
            ),
        });
    }
    for literal in &expects.must_contain {
        if !answer.contains(literal.as_str()) {
            return Some(Rejection {
                class: "missing_required_literal".to_string(),
                detail: format!("answer does not contain the required literal {literal:?}"),
            });
        }
    }
    for (pattern, regex) in &expects.forbid {
        if regex.is_match(answer) {
            return Some(Rejection {
                class: "forbidden_form".to_string(),
                detail: format!("answer matches the forbidden pattern {pattern:?}"),
            });
        }
    }
    None
}

/// True when the trimmed answer is exactly one JSON object or array, with no
/// fence, prelude or trailing text.
fn is_bare(answer: &str) -> bool {
    let trimmed = answer.trim();
    (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

/// True when `{name}` starts at `start`: an opening brace, one or more ASCII
/// word characters, then a closing brace. Anything else, including literal
/// JSON such as `{"tool": ...}`, is not a placeholder.
fn placeholder_at(template: &str, start: usize) -> Option<(usize, &str)> {
    let bytes = template.as_bytes();
    debug_assert_eq!(bytes[start], b'{');
    let mut end = start + 1;
    while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
        end += 1;
    }
    if end == start + 1 || end >= bytes.len() || bytes[end] != b'}' {
        return None;
    }
    Some((end + 1, &template[start + 1..end]))
}

/// Replace `{key}` in one template.
///
/// The scan is single pass over the template, so a substituted value is never
/// re-read: a brace in model output stays literal text. Static JSON braces are
/// left alone because they do not spell `{name}`.
pub fn render(template: &str, vars: &BTreeMap<String, String>) -> Result<String> {
    let mut out = String::with_capacity(template.len());
    let mut index = 0;
    while index < template.len() {
        let ch = template[index..]
            .chars()
            .next()
            .expect("index is a character boundary");
        if ch == '{' {
            if let Some((next, name)) = placeholder_at(template, index) {
                match vars.get(name) {
                    Some(value) => out.push_str(value),
                    None => bail!("unknown placeholder {{{name}}} in template"),
                }
                index = next;
                continue;
            }
        }
        out.push(ch);
        index += ch.len_utf8();
    }
    Ok(out)
}

/// Render every string inside a JSON value. Objects and arrays are rebuilt;
/// numbers, booleans and nulls are copied unchanged.
pub fn substitute_value(value: &Value, vars: &BTreeMap<String, String>) -> Result<Value> {
    Ok(match value {
        Value::String(text) => Value::String(render(text, vars)?),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| substitute_value(item, vars))
                .collect::<Result<_>>()?,
        ),
        Value::Object(map) => {
            let mut out = Map::new();
            for (key, item) in map {
                out.insert(key.clone(), substitute_value(item, vars)?);
            }
            Value::Object(out)
        }
        other => other.clone(),
    })
}

// ---------------------------------------------------------------------------
// Expansion
// ---------------------------------------------------------------------------

/// Cartesian product in declared axis order. The first axis varies slowest.
pub fn cartesian_product(axes: &Axes) -> Vec<Vec<(String, String)>> {
    let mut product: Vec<Vec<(String, String)>> = vec![Vec::new()];
    for (key, values) in &axes.0 {
        let mut next = Vec::with_capacity(product.len() * values.len());
        for prefix in &product {
            for value in values {
                let mut row = prefix.clone();
                row.push((key.clone(), value.clone()));
                next.push(row);
            }
        }
        product = next;
    }
    product
}

/// Seed for one shape, derived from the spec seed and the shape name.
pub fn shape_seed(seed: u64, name: &str) -> u64 {
    let digest = sha256_hex(format!("{seed}:{name}").as_bytes());
    u64::from_str_radix(&digest[..16], 16).unwrap_or(seed)
}

/// Deterministic variable rows for one shape.
///
/// The product is built in cartesian order, shuffled with a seed derived from
/// `"{seed}:{shape.name}"`, then cut to `n` rows, cycling when the product is
/// smaller than `n`. A shape without axes gets `{"i": "0".."n"}`.
pub fn expand_variables(
    shape: &ShapeSpec,
    seed: u64,
    limit: Option<usize>,
) -> Result<Vec<BTreeMap<String, String>>> {
    let n = match limit {
        Some(limit) => shape.n.min(limit),
        None => shape.n,
    };
    if shape.axes.0.is_empty() {
        return Ok((0..n)
            .map(|i| BTreeMap::from([("i".to_string(), i.to_string())]))
            .collect());
    }
    let mut product = cartesian_product(&shape.axes);
    if product.is_empty() {
        bail!("shape '{}' expands to an empty product", shape.name);
    }
    let mut rng = StdRng::seed_from_u64(shape_seed(seed, &shape.name));
    product.shuffle(&mut rng);
    let mut rows = Vec::with_capacity(n);
    for index in 0..n {
        rows.push(product[index % product.len()].iter().cloned().collect());
    }
    Ok(rows)
}

// ---------------------------------------------------------------------------
// Attempts
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttemptRecord {
    pub prompt_sha256: String,
    pub shape: String,
    pub variables: BTreeMap<String, String>,
    /// The model the server reports it used, when it reports one.
    pub model: String,
    /// The model id this run asked for.
    pub requested_model: String,
    #[serde(default)]
    pub system_fingerprint: Option<String>,
    /// `timings.predicted_per_second` when the endpoint reports it.
    #[serde(default)]
    pub predicted_per_second: Option<f64>,
    /// 0-based attempt index for this task. Attempt `n` is sent with
    /// `spec.seed + n`; attempt 0 keeps the seed the first runs used.
    #[serde(default)]
    pub attempt: u32,
    /// The seed actually sent with this attempt.
    #[serde(default)]
    pub seed: u64,
    pub ok: bool,
    pub text: String,
    /// Closed rejection class when `ok` is false because an expectation
    /// failed: `not_bare`, `missing_required_literal` or `forbidden_form`
    /// (or `empty_content` / `truncated` for the transport-side verdicts).
    #[serde(default)]
    pub rejection_class: Option<String>,
    /// The literal, pattern or bracket that failed, in words.
    #[serde(default)]
    pub rejection: Option<String>,
    pub finish_reason: Option<String>,
    pub usage: Option<Value>,
    pub error: Option<String>,
}

/// Drop counts reported by materialise.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Dropped {
    pub not_ok: u64,
    pub too_short: u64,
    pub duplicate: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct MaterialiseSummary {
    pub rows: u64,
    pub chars: u64,
    pub kept_by_shape: BTreeMap<String, u64>,
    pub dropped: Dropped,
    pub out: PathBuf,
    pub meta: PathBuf,
}

#[derive(Debug, Clone)]
pub struct GenerateSummary {
    pub slice: String,
    pub attempts: usize,
    pub accepted: usize,
    pub rejected: usize,
    pub skipped: usize,
    pub aborted: usize,
    pub cache_hits: usize,
    pub calls: u64,
    pub dry_run: bool,
    /// Declared shapes with the number of rows each expanded to, in spec
    /// order. A dry run's report leads with this.
    pub shapes: Vec<(String, usize)>,
    /// Declared shapes that carry `expects`, with a one-line description.
    /// Reported by a dry run so a spec change is visible before it is sent.
    pub expectations: Vec<(String, String)>,
    /// Rejected attempts by class, across every attempt (not per task).
    pub rejections: BTreeMap<String, u64>,
    /// Prompts expanded after `--limit`, across every shape.
    pub tasks: usize,
    /// Prompts the attempt log already answers.
    pub done: usize,
    /// Prompts a real run would ask the teacher for.
    pub would_request: usize,
    /// The resolved endpoint and model. Reported by a dry run; the token is
    /// deliberately not part of the summary.
    pub base_url: String,
    pub model: String,
    /// The resolved cache directory this run read from and would have written
    /// to. Reported so a dry run shows where the spec points.
    pub cache_dir: PathBuf,
    pub samples: Vec<Value>,
    pub warnings: Vec<String>,
}

pub struct GenerateOptions {
    pub spec: PathBuf,
    pub base_url: Option<String>,
    pub model: Option<String>,
    /// Bearer token, already resolved by the caller. `None` is a hard error.
    pub token: Option<String>,
    pub limit: Option<usize>,
    pub concurrency: Option<usize>,
    pub dry_run: bool,
}

fn attempts_path(spec: &Spec) -> PathBuf {
    spec.teacher
        .cache_dir
        .join("attempts")
        .join(format!("{}.jsonl", spec.slice))
}

fn read_attempts(path: &Path) -> Result<Vec<AttemptRecord>> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error).with_context(|| format!("cannot read {}", path.display())),
    };
    let mut rows = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let row: AttemptRecord = serde_json::from_str(line).with_context(|| {
            format!(
                "{} line {} is not an attempt record",
                path.display(),
                index + 1
            )
        })?;
        rows.push(row);
    }
    Ok(rows)
}

fn append_attempts(path: &Path, rows: &[AttemptRecord]) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("cannot create {}", parent.display()))?;
    }
    let mut text = String::new();
    for row in rows {
        text.push_str(&serde_json::to_string(row).context("cannot serialize attempt")?);
        text.push('\n');
    }
    use std::io::Write;
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("cannot open {}", path.display()))?;
    file.write_all(text.as_bytes())
        .with_context(|| format!("cannot append to {}", path.display()))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------

struct Task {
    shape: String,
    variables: BTreeMap<String, String>,
    prompt: String,
    prompt_sha256: String,
    /// The shape's expectations, carried with the task so a worker needs no
    /// lookup through the spec.
    expects: Expects,
}

fn build_tasks(spec: &Spec, limit: Option<usize>) -> Result<Vec<Task>> {
    let system = render(&spec.system, &BTreeMap::new())
        .context("the spec system prompt has an unknown placeholder")?;
    let mut tasks = Vec::new();
    for shape in &spec.shapes {
        for mut variables in expand_variables(shape, spec.seed, limit)? {
            variables.insert("system".to_string(), system.clone());
            let user_prompt = render(&shape.prompt, &variables).with_context(|| {
                format!(
                    "shape '{}' has an unknown placeholder in its prompt",
                    shape.name
                )
            })?;
            variables.insert("user_prompt".to_string(), user_prompt.clone());
            // One user message keeps one code path: the system prompt and the
            // rendered prompt are joined with a fixed separator.
            let prompt = format!("{system}{PROMPT_SEPARATOR}{user_prompt}");
            let hash_material = format!("{0}\0{1}\0{2}", shape.name, system, user_prompt);
            let prompt_sha256 =
                sha256_hex(hash_material.as_bytes())[..PROMPT_HASH_CHARS].to_string();
            tasks.push(Task {
                shape: shape.name.clone(),
                variables,
                prompt,
                prompt_sha256,
                expects: shape.expects.clone(),
            });
        }
    }
    Ok(tasks)
}

fn resolve(
    value: Option<String>,
    env_names: &[&str],
    spec_value: &Option<String>,
    name: &str,
    flag: &str,
    spec_key: &str,
) -> Result<String> {
    let mut candidates = vec![value];
    for env in env_names {
        candidates.push(std::env::var(env).ok());
    }
    candidates.push(spec_value.clone());
    if let Some(candidate) = first_set(&candidates) {
        return Ok(candidate);
    }
    let envs = env_names.join(" or ");
    bail!(
        "teacher {name} is not set: pass --{flag}, set {envs}, or set teacher.{spec_key} in the spec"
    )
}

/// First non-empty value, trimmed. Order is the caller's precedence order.
fn first_set(candidates: &[Option<String>]) -> Option<String> {
    candidates
        .iter()
        .flatten()
        .map(|candidate| candidate.trim())
        .find(|candidate| !candidate.is_empty())
        .map(str::to_string)
}

/// Read the bearer token from the environment only. A key is never read from a
/// file, an argument or the spec.
pub fn api_token() -> Option<String> {
    std::env::var("OPENAI_API_KEY")
        .ok()
        .map(|token| token.trim().to_string())
        .filter(|token| !token.is_empty())
}

/// Seed for one attempt of a task.
///
/// Attempt 0 reuses the spec seed, so the first attempt keeps the cache key and
/// request body it always had. Each later attempt adds its index, which is the
/// smallest change that produces a different `cache_key`: the seed is already
/// part of the key and already sent to the endpoint, so no new input, field or
/// protocol detail is invented to retry.
pub fn attempt_seed(seed: u64, attempt: u32) -> u64 {
    seed.wrapping_add(attempt as u64)
}

/// Classify one response: the transport verdict first, then the shape's
/// expectations. Returns `(ok, rejection_class, error)`.
fn judge(response: &CachedResponse, expects: &Expects) -> (bool, Option<String>, Option<String>) {
    let verdict = classify(response);
    if !verdict.ok {
        let class = if response.content.trim().is_empty() {
            "empty_content"
        } else if response.finish_reason.as_deref() == Some("length") {
            "truncated"
        } else {
            "rejected"
        };
        return (false, Some(class.to_string()), verdict.error);
    }
    match check_expects(expects, &response.content) {
        Some(rejection) => (false, Some(rejection.class), Some(rejection.detail)),
        None => (true, None, None),
    }
}

#[allow(clippy::too_many_arguments)]
fn attempt_from(
    task: &Task,
    requested_model: &str,
    response: &CachedResponse,
    attempt: u32,
    seed: u64,
    ok: bool,
    rejection_class: Option<String>,
    error: Option<String>,
) -> AttemptRecord {
    AttemptRecord {
        prompt_sha256: task.prompt_sha256.clone(),
        shape: task.shape.clone(),
        variables: task.variables.clone(),
        model: response
            .model
            .clone()
            .unwrap_or_else(|| requested_model.to_string()),
        requested_model: requested_model.to_string(),
        system_fingerprint: response.system_fingerprint.clone(),
        predicted_per_second: response.predicted_per_second,
        attempt,
        seed,
        ok,
        text: response.content.clone(),
        rejection_class,
        rejection: error.clone(),
        finish_reason: response.finish_reason.clone(),
        usage: response.usage.clone(),
        error,
    }
}

fn failed_attempt(
    task: &Task,
    requested_model: &str,
    attempt: u32,
    seed: u64,
    error: String,
) -> AttemptRecord {
    AttemptRecord {
        prompt_sha256: task.prompt_sha256.clone(),
        shape: task.shape.clone(),
        variables: task.variables.clone(),
        model: requested_model.to_string(),
        requested_model: requested_model.to_string(),
        system_fingerprint: None,
        predicted_per_second: None,
        attempt,
        seed,
        ok: false,
        text: String::new(),
        rejection_class: None,
        rejection: None,
        finish_reason: None,
        usage: None,
        error: Some(error),
    }
}

/// One attempt for one prompt, cache first.
///
/// `cache_hit` is true when the answer came from disk. `responded` is false
/// only for a transport or cache-read failure: those are not rejections, so the
/// caller does not burn a retry on them.
struct AttemptOutcome {
    record: AttemptRecord,
    cache_hit: bool,
    responded: bool,
}

async fn attempt_one(
    client: &TeacherClient,
    cache: &ResponseCache,
    task: &Task,
    sampling: &Sampling,
    attempt: u32,
) -> AttemptOutcome {
    let key = cache_key(&CacheKeyInputs {
        base_url: client.base_url(),
        model: client.model(),
        seed: sampling.seed,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        max_tokens: sampling.max_tokens,
        repeat_penalty: sampling.repeat_penalty,
        prompt: &task.prompt,
    });
    match cache.get(&key) {
        Ok(Some(response)) => {
            let (ok, class, error) = judge(&response, &task.expects);
            let record = attempt_from(
                task,
                client.model(),
                &response,
                attempt,
                sampling.seed,
                ok,
                class,
                error,
            );
            AttemptOutcome {
                record,
                cache_hit: true,
                responded: true,
            }
        }
        Ok(None) => match client.complete(&task.prompt, sampling).await {
            Ok(response) => {
                if let Err(error) = cache.put(&key, &response) {
                    eprintln!("warning: cache write failed: {error}");
                }
                let (ok, class, error) = judge(&response, &task.expects);
                let record = attempt_from(
                    task,
                    client.model(),
                    &response,
                    attempt,
                    sampling.seed,
                    ok,
                    class,
                    error,
                );
                AttemptOutcome {
                    record,
                    cache_hit: false,
                    responded: true,
                }
            }
            Err(error) => AttemptOutcome {
                record: failed_attempt(
                    task,
                    client.model(),
                    attempt,
                    sampling.seed,
                    error.to_string(),
                ),
                cache_hit: false,
                responded: false,
            },
        },
        Err(error) => AttemptOutcome {
            record: failed_attempt(
                task,
                client.model(),
                attempt,
                sampling.seed,
                format!("cache read failed: {error}"),
            ),
            cache_hit: false,
            responded: false,
        },
    }
}

/// Attempt one task until it is accepted or `max_attempts` is reached.
///
/// Every attempt is kept, rejected ones included, so the log says what was
/// tried and why it failed. A transport failure stops the task early: a retry
/// with a new seed would not fix an unreachable endpoint.
async fn attempt_task(
    client: &TeacherClient,
    cache: &ResponseCache,
    task: &Task,
    sampling: &Sampling,
    max_attempts: u32,
) -> (Vec<AttemptRecord>, usize, bool) {
    let mut rows = Vec::new();
    let mut cache_hits = 0usize;
    for attempt in 0..max_attempts {
        if attempt > 0 && client.is_dead() {
            break;
        }
        let attempt_sampling = Sampling {
            seed: attempt_seed(sampling.seed, attempt),
            ..*sampling
        };
        let outcome = attempt_one(client, cache, task, &attempt_sampling, attempt).await;
        if outcome.cache_hit {
            cache_hits += 1;
        }
        let accepted = outcome.record.ok;
        let responded = outcome.responded;
        rows.push(outcome.record);
        if accepted || !responded {
            return (rows, cache_hits, accepted);
        }
    }
    (rows, cache_hits, false)
}


/// Generate attempts per task, cache first, then append the new rows.
pub async fn generate(options: &GenerateOptions) -> Result<GenerateSummary> {
    let spec = Spec::load(&options.spec)?;
    // A dry run reports an unresolved endpoint as "(unset)" instead of failing.
    // A spec must be checkable on a machine that has no endpoint configured,
    // and filling in a host there would leak that machine into the spec's
    // report. A real run keeps the error it always had.
    let base_url = match resolve(
        options.base_url.clone(),
        &["OPENAI_BASE_URL", "OLLAMA_BASE_URL"],
        &spec.teacher.base_url,
        "base URL",
        "base-url",
        "base_url",
    ) {
        Ok(value) => value,
        Err(_) if options.dry_run => UNSET_ENDPOINT.to_string(),
        Err(error) => return Err(error),
    };
    let model = match resolve(
        options.model.clone(),
        &["OPENAI_MODEL", "OLLAMA_MODEL"],
        &spec.teacher.model,
        "model",
        "model",
        "model",
    ) {
        Ok(value) => value,
        Err(_) if options.dry_run => UNSET_ENDPOINT.to_string(),
        Err(error) => return Err(error),
    };
    let mut warnings = Vec::new();
    if let Some(requested) = options.concurrency {
        if requested > spec.teacher.max_concurrent {
            warnings.push(format!(
                "--concurrency {requested} is above teacher.max_concurrent {}; the endpoint allows \
                 at most that many requests per IP address and will answer 429 beyond it",
                spec.teacher.max_concurrent
            ));
        }
    }
    let concurrency = options
        .concurrency
        .unwrap_or(spec.teacher.max_concurrent)
        .max(1);
    let tasks = build_tasks(&spec, options.limit)?;
    let shapes: Vec<(String, usize)> = spec
        .shapes
        .iter()
        .map(|shape| {
            let count = tasks
                .iter()
                .filter(|task| task.shape == shape.name)
                .count();
            (shape.name.clone(), count)
        })
        .collect();

    let expectations: Vec<(String, String)> = spec
        .shapes
        .iter()
        .filter(|shape| !shape.expects.is_empty())
        .map(|shape| (shape.name.clone(), shape.expects.describe()))
        .collect();

    // Reading is not writing: the log is read on both paths so a dry run can
    // report how much of the work a real run would skip. A task is done only
    // when an *accepted* attempt exists: a task whose every attempt was
    // rejected stays queued, so a later run can try it again (with a larger
    // `max_attempts`, at seeds no earlier run used).
    let log_path = attempts_path(&spec);
    let done: BTreeSet<String> = read_attempts(&log_path)?
        .into_iter()
        .filter(|row| row.ok)
        .map(|row| row.prompt_sha256)
        .collect();
    let skipped = tasks
        .iter()
        .filter(|task| done.contains(&task.prompt_sha256))
        .count();
    let queue: Vec<usize> = (0..tasks.len())
        .filter(|index| !done.contains(&tasks[*index].prompt_sha256))
        .collect();

    // A dry run reports what the real run would do and stops here. Building
    // the client below is what demands OPENAI_API_KEY, so returning before it
    // is what lets a rehearsal run without a credential; returning before the
    // worker loop is what keeps every request, cache write and attempt row
    // out of a dry run.
    if options.dry_run {
        return Ok(GenerateSummary {
            slice: spec.slice.clone(),
            attempts: 0,
            accepted: 0,
            rejected: 0,
            skipped,
            aborted: 0,
            cache_hits: 0,
            calls: 0,
            dry_run: true,
            shapes,
            expectations,
            rejections: BTreeMap::new(),
            tasks: tasks.len(),
            done: skipped,
            would_request: queue.len(),
            base_url,
            model,
            cache_dir: spec.teacher.cache_dir.clone(),
            samples: Vec::new(),
            warnings,
        });
    }

    let client = Arc::new(TeacherClient::new(ClientConfig {
        base_url: base_url.clone(),
        model: model.clone(),
        token: options.token.clone(),
        timeout_secs: spec.teacher.timeout_seconds,
        max_prompts_per_minute: spec.teacher.max_prompts_per_minute,
        retry: default_retry_config(),
    })?);
    let cache = Arc::new(ResponseCache::new(&spec.teacher.cache_dir));
    let tasks = Arc::new(tasks);
    let sampling = Sampling {
        seed: spec.seed,
        temperature: spec.teacher.temperature,
        top_p: spec.teacher.top_p,
        max_tokens: spec.teacher.max_tokens,
        repeat_penalty: spec.teacher.repeat_penalty,
    };

    let max_attempts = spec.teacher.max_attempts;
    let mut results: Vec<Option<(Vec<AttemptRecord>, bool)>> =
        (0..tasks.len()).map(|_| None).collect();
    let mut next = 0usize;
    let mut in_flight = 0usize;
    let mut cache_hits = 0usize;
    let mut set = tokio::task::JoinSet::new();

    loop {
        // One spawn per permit: never more than `concurrency` requests in
        // flight, and every permit applies the same rate limiter. A retry
        // replaces the permit it holds, so a task's attempts are in order but
        // different tasks still overlap.
        while in_flight < concurrency && next < queue.len() && !client.is_dead() {
            let index = queue[next];
            next += 1;
            let client = Arc::clone(&client);
            let cache = Arc::clone(&cache);
            let tasks = Arc::clone(&tasks);
            set.spawn(async move {
                let (rows, hits, accepted) =
                    attempt_task(&client, &cache, &tasks[index], &sampling, max_attempts).await;
                (index, rows, hits, accepted)
            });
            in_flight += 1;
        }
        if in_flight == 0 {
            break;
        }
        match set.join_next().await {
            Some(Ok((index, rows, hits, accepted))) => {
                cache_hits += hits;
                results[index] = Some((rows, accepted));
                in_flight -= 1;
            }
            Some(Err(error)) => bail!("teacher worker failed: {error}"),
            None => break,
        }
    }

    let aborted = queue
        .iter()
        .filter(|index| results[**index].is_none())
        .count();
    // A task's outcome is its final attempt: a task accepted on retry is
    // accepted, not one accepted row and one rejection.
    let accepted = results
        .iter()
        .flatten()
        .filter(|result| result.1)
        .count();
    let rejected = results
        .iter()
        .flatten()
        .filter(|result| !result.0.is_empty() && !result.1)
        .count();
    let mut rejections: BTreeMap<String, u64> = BTreeMap::new();
    let mut rows: Vec<AttemptRecord> = Vec::new();
    for (task_rows, _) in results.into_iter().flatten() {
        for row in task_rows {
            if let Some(class) = &row.rejection_class {
                *rejections.entry(class.clone()).or_insert(0) += 1;
            }
            rows.push(row);
        }
    }

    append_attempts(&log_path, &rows)?;

    Ok(GenerateSummary {
        slice: spec.slice.clone(),
        attempts: rows.len(),
        accepted,
        rejected,
        skipped,
        aborted,
        cache_hits,
        calls: client.requests(),
        dry_run: false,
        shapes,
        expectations,
        rejections,
        tasks: tasks.len(),
        done: skipped,
        would_request: queue.len(),
        base_url,
        model,
        cache_dir: spec.teacher.cache_dir.clone(),
        samples: Vec::new(),
        warnings,
    })
}

// ---------------------------------------------------------------------------
// Materialise
// ---------------------------------------------------------------------------

fn meta_path(out: &Path) -> PathBuf {
    if out.extension().and_then(|ext| ext.to_str()) == Some("jsonl") {
        out.with_extension("meta.json")
    } else {
        let mut value = out.as_os_str().to_os_string();
        value.push(".meta.json");
        PathBuf::from(value)
    }
}

/// Render the accepted attempts into training records.
pub fn materialise(spec_path: &Path, out: &Path) -> Result<MaterialiseSummary> {
    let spec = Spec::load(spec_path)?;
    let log_path = attempts_path(&spec);
    let attempts = read_attempts(&log_path)?;
    // `model` is the requested id for the meta file, not what answered: each
    // row names the served model in its own derivation.
    let model = first_set(&[
        std::env::var("OPENAI_MODEL").ok(),
        std::env::var("OLLAMA_MODEL").ok(),
        spec.teacher.model.clone(),
        attempts.first().map(|row| row.requested_model.clone()),
    ])
    .unwrap_or_else(|| "unknown".to_string());

    let mut dropped = Dropped::default();
    let mut kept_by_shape: BTreeMap<String, u64> = BTreeMap::new();
    let mut seen_text = BTreeSet::new();
    let mut chars = 0u64;
    let mut records: Vec<Value> = Vec::new();

    for row in &attempts {
        if !row.ok {
            dropped.not_ok += 1;
            continue;
        }
        if row.text.chars().count() < MIN_RECORD_CHARS {
            dropped.too_short += 1;
            continue;
        }
        let text_hash = sha256_hex(row.text.as_bytes());
        if !seen_text.insert(text_hash) {
            dropped.duplicate += 1;
            continue;
        }
        let Some(shape) = spec.shapes.iter().find(|shape| shape.name == row.shape) else {
            bail!(
                "attempt log {} names shape '{}' but the spec does not",
                log_path.display(),
                row.shape
            );
        };
        let mut vars = row.variables.clone();
        vars.insert("text".to_string(), row.text.clone());
        let mut record = substitute_value(&shape.record, &vars)?;
        let Some(object) = record.as_object_mut() else {
            bail!(
                "shape '{}' record template is not a JSON object",
                shape.name
            );
        };
        object.insert("shape".to_string(), Value::String(row.shape.clone()));
        object.insert(
            "licence".to_string(),
            serde_json::to_value(&spec.licence).context("cannot serialize licence")?,
        );
        object.insert(
            "use_scope".to_string(),
            Value::String(spec.use_scope.clone()),
        );
        object.insert(
            "release_ok".to_string(),
            Value::Bool(spec.use_scope == "release"),
        );
        object.insert(
            "derivation".to_string(),
            serde_json::json!({
                "kind": "model-generated",
                "model": row.requested_model,
                "served_model": row.model,
                "prompt_sha256": row.prompt_sha256,
                "seed": spec.seed,
                "temperature": spec.teacher.temperature,
                "grounding": spec.grounding,
            }),
        );
        chars += row.text.chars().count() as u64;
        *kept_by_shape.entry(row.shape.clone()).or_insert(0) += 1;
        records.push(record);
    }

    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("cannot create {}", parent.display()))?;
        }
    }
    let mut body = String::new();
    for record in &records {
        body.push_str(&serde_json::to_string(record).context("cannot serialize record")?);
        body.push('\n');
    }
    fs::write(out, body.as_bytes()).with_context(|| format!("cannot write {}", out.display()))?;

    let meta_path = meta_path(out);
    let meta = serde_json::json!({
        "slice": spec.slice,
        "rows": records.len(),
        "chars": chars,
        "kept_by_shape": kept_by_shape,
        "dropped": dropped,
        "seed": spec.seed,
        "spec": spec_path.display().to_string(),
        "model": model,
        // Once per slice: this is a measurement of the endpoint, and repeating
        // it inside every row would present it as per-row evidence.
        "endpoint_note": DERIVATION_NOTE,
    });
    let text = serde_json::to_string_pretty(&meta).context("cannot serialize meta")?;
    fs::write(&meta_path, text.as_bytes())
        .with_context(|| format!("cannot write {}", meta_path.display()))?;

    Ok(MaterialiseSummary {
        rows: records.len() as u64,
        chars,
        kept_by_shape,
        dropped,
        out: out.to_path_buf(),
        meta: meta_path,
    })
}

/// A summary line for the CLI.
pub fn describe(summary: &GenerateSummary) -> String {
    if summary.dry_run {
        let shapes = if summary.shapes.is_empty() {
            "none".to_string()
        } else {
            summary
                .shapes
                .iter()
                .map(|(name, count)| format!("{name}={count}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let expectations = if summary.expectations.is_empty() {
            "none".to_string()
        } else {
            summary
                .expectations
                .iter()
                .map(|(name, text)| format!("{name} ({text})"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        return format!(
            "slice {}: dry run (nothing written); shapes {}; {} tasks expanded, {} already in \
             the attempt log, {} would be requested; base url {}, model {}; cache {}; \
             expectations: {}",
            summary.slice,
            shapes,
            summary.tasks,
            summary.done,
            summary.would_request,
            summary.base_url,
            summary.model,
            summary.cache_dir.display(),
            expectations
        );
    }
    let rejections = if summary.rejections.is_empty() {
        "none".to_string()
    } else {
        summary
            .rejections
            .iter()
            .map(|(class, count)| format!("{class}={count}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "slice {}: {} attempts ({} accepted, {} rejected), {} skipped, {} aborted, {} cache hits, {} calls; rejections: {}; cache {}",
        summary.slice,
        summary.attempts,
        summary.accepted,
        summary.rejected,
        summary.skipped,
        summary.aborted,
        summary.cache_hits,
        summary.calls,
        rejections,
        summary.cache_dir.display()
    )
}

/// Materialise summary line, with per-shape counts.
pub fn describe_materialise(summary: &MaterialiseSummary) -> String {
    let mut shapes: Vec<String> = Vec::new();
    for (shape, count) in &summary.kept_by_shape {
        shapes.push(format!("{shape}={count}"));
    }
    format!(
        "materialised {} rows, {} chars to {} (kept: {}; dropped: not_ok={}, too_short={}, duplicate={})",
        summary.rows,
        summary.chars,
        summary.out.display(),
        if shapes.is_empty() { "none".to_string() } else { shapes.join(", ") },
        summary.dropped.not_ok,
        summary.dropped.too_short,
        summary.dropped.duplicate
    )
}

/// Validate that `--materialise` got an output path.
pub fn require_out(out: &Option<PathBuf>) -> Result<PathBuf> {
    out.clone()
        .ok_or_else(|| anyhow!("--materialise requires --out <file.jsonl>"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::thread;
    use std::time::Duration;

    const FIXTURE_OK: &str = include_str!("testdata/teacher-response-ok.json");
    const SPEC_DE: &str = include_str!("testdata/de-register.json");
    const SPEC_TOOL: &str = include_str!("testdata/harness-toolcall.json");
    const EXPECTED_ROWS: &str = include_str!("testdata/expected-rows.json");

    fn unique_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        std::env::temp_dir().join(format!(
            "ferrisres-corpus-generate-{tag}-{}-{n}",
            std::process::id()
        ))
    }

    fn spec_json(slice: &str, seed: u64, cache_dir: &Path) -> String {
        serde_json::json!({
            "slice": slice,
            "seed": seed,
            "licence": ["synthetic, generated by this build (no third-party text)"],
            "use_scope": "release",
            "grounding": "prompt-only",
            "system": "You are a careful teacher.",
            "teacher": {
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": 64,
                "max_concurrent": 2,
                "max_prompts_per_minute": 6000,
                "timeout_seconds": 5,
                "retry_on_429": true,
                "cache_dir": cache_dir.display().to_string()
            },
            "shapes": [{
                "name": "explain",
                "n": 3,
                "axes": {"topic": ["alpha", "beta", "gamma"]},
                "prompt": "Explain {topic} for a learner.",
                "record": {
                    "messages": [
                        {"role": "system", "content": "{system}"},
                        {"role": "user", "content": "{user_prompt}"},
                        {"role": "assistant", "content": "{text}"}
                    ]
                }
            }]
        })
        .to_string()
    }

    fn write_spec(dir: &Path, slice: &str, seed: u64) -> PathBuf {
        fs::create_dir_all(dir).expect("create spec dir");
        let path = dir.join("spec.json");
        fs::write(&path, spec_json(slice, seed, &dir.join("cache"))).expect("write spec");
        path
    }

    /// Write a spec whose `cache_dir` is exactly `cache_dir`, or absent when it
    /// is `None`, so a test can exercise resolution instead of an absolute path.
    fn write_spec_with_cache(dir: &Path, slice: &str, cache_dir: Option<&str>) -> PathBuf {
        fs::create_dir_all(dir).expect("create spec dir");
        let mut value: Value =
            serde_json::from_str(&spec_json(slice, 1, &dir.join("cache"))).expect("spec template");
        let teacher = value["teacher"].as_object_mut().expect("teacher object");
        match cache_dir {
            Some(text) => {
                teacher.insert("cache_dir".to_string(), Value::String(text.to_string()));
            }
            None => {
                teacher.remove("cache_dir");
            }
        }
        let path = dir.join("spec.json");
        fs::write(&path, value.to_string()).expect("write spec");
        path
    }

    fn parse_shape(value: Value) -> ShapeSpec {
        serde_json::from_value(value).expect("shape parses")
    }

    fn write_spec_value(dir: &Path, value: &Value) -> PathBuf {
        fs::create_dir_all(dir).expect("create spec dir");
        let path = dir.join("spec.json");
        fs::write(&path, value.to_string()).expect("write spec");
        path
    }

    /// A one-shape spec whose answer must satisfy `expects`, with the retry
    /// budget set explicitly. `n` is one task so a request count is a count of
    /// attempts.
    fn write_expects_spec(
        dir: &Path,
        slice: &str,
        seed: u64,
        expects: Value,
        max_attempts: u32,
    ) -> PathBuf {
        let value = serde_json::json!({
            "slice": slice,
            "seed": seed,
            "licence": ["synthetic, generated by this build (no third-party text)"],
            "use_scope": "release",
            "grounding": "prompt-only",
            "system": "You are a careful teacher.",
            "teacher": {
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": 64,
                "max_concurrent": 1,
                "max_prompts_per_minute": 6000,
                "timeout_seconds": 5,
                "retry_on_429": true,
                "max_attempts": max_attempts,
                "cache_dir": dir.join("cache").display().to_string()
            },
            "shapes": [{
                "name": "json_answer",
                "n": 1,
                "prompt": "Return one JSON object and nothing else.",
                "expects": expects,
            }]
        });
        write_spec_value(dir, &value)
    }

    /// One chat-completion body carrying `content`, for a scripted server.
    fn response_body(content: &str) -> String {
        serde_json::json!({
            "id": "chatcmpl-scripted",
            "object": "chat.completion",
            "created": 1764547200,
            "model": "fixture-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop"
            }]
        })
        .to_string()
    }

    fn sample_shape(axes: Value, n: usize) -> ShapeSpec {
        parse_shape(serde_json::json!({
            "name": "shape",
            "n": n,
            "axes": axes,
            "prompt": "p {a} {b}",
        }))
    }

    #[test]
    fn expansion_is_deterministic_and_seeded() {
        let shape = sample_shape(
            serde_json::json!({
                "a": ["a1", "a2", "a3"],
                "b": ["b1", "b2"],
            }),
            6,
        );
        let first = expand_variables(&shape, 20261201, None).expect("expand");
        let second = expand_variables(&shape, 20261201, None).expect("expand");
        assert_eq!(first, second);
        assert_eq!(first.len(), 6);
        let other = expand_variables(&shape, 7, None).expect("expand");
        assert_ne!(
            first.iter().map(|row| row["a"].clone()).collect::<Vec<_>>(),
            other.iter().map(|row| row["a"].clone()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn product_order_is_cartesian_before_shuffle() {
        let shape = sample_shape(
            serde_json::json!({
                "a": ["a1", "a2"],
                "b": ["b1", "b2"],
            }),
            4,
        );
        let product = cartesian_product(&shape.axes);
        let compact: Vec<String> = product
            .iter()
            .map(|row| {
                row.iter()
                    .map(|(_, value)| value.clone())
                    .collect::<Vec<_>>()
                    .join("/")
            })
            .collect();
        assert_eq!(compact, vec!["a1/b1", "a1/b2", "a2/b1", "a2/b2"]);
    }

    #[test]
    fn expansion_cycles_when_the_product_is_small() {
        let shape = sample_shape(serde_json::json!({"a": ["only"]}), 5);
        let rows = expand_variables(&shape, 1, None).expect("expand");
        assert_eq!(rows.len(), 5);
        assert!(rows.iter().all(|row| row["a"] == "only"));
    }

    #[test]
    fn expansion_without_axes_uses_index_axis() {
        let shape = parse_shape(serde_json::json!({
            "name": "plain",
            "n": 3,
            "prompt": "p",
        }));
        let rows = expand_variables(&shape, 1, Some(2)).expect("expand");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["i"], "0");
        assert_eq!(rows[1]["i"], "1");
    }

    #[test]
    fn shipped_specs_expand_to_the_declared_row_counts() {
        let der: Spec = serde_json::from_str(SPEC_DE).expect("shipped spec parses");
        let tool: Spec = serde_json::from_str(SPEC_TOOL).expect("shipped spec parses");
        assert_eq!(der.shapes.len(), 4);
        assert_eq!(tool.shapes.len(), 4);
        assert_eq!(build_tasks(&der, None).expect("expand").len(), 24);
        assert_eq!(build_tasks(&tool, None).expect("expand").len(), 18);
        assert!(der.teacher.base_url.is_none());
        assert!(der.teacher.model.is_none());
    }

    #[test]
    fn substitution_keeps_static_json_and_model_output_intact() {
        let text = "he said \"stop\" and {left} a newline\nhere \\ and a tab\t.";
        let mut vars = BTreeMap::new();
        vars.insert("system".to_string(), "system text".to_string());
        vars.insert("user_prompt".to_string(), "ask".to_string());
        vars.insert("text".to_string(), text.to_string());
        let record = serde_json::json!({
            "messages": [
                {"role": "system", "content": "{system}"},
                {"role": "user", "content": "{user_prompt}"},
                {"role": "assistant", "content": "{text}"},
            ]
        });
        let rendered = substitute_value(&record, &vars).expect("render");
        let parsed: Value =
            serde_json::from_str(&serde_json::to_string(&rendered).expect("serialize"))
                .expect("record is valid JSON");
        assert_eq!(
            parsed["messages"][2]["content"],
            Value::String(text.to_string())
        );
        assert_eq!(
            parsed["messages"][1]["content"],
            Value::String("ask".to_string())
        );
    }

    #[test]
    fn static_json_braces_are_not_placeholders() {
        let mut vars = BTreeMap::new();
        vars.insert("query".to_string(), "retry_after".to_string());
        vars.insert("observation".to_string(), "ok".to_string());
        let template =
            r#"{"tool": "search", "arguments": {"query": "{query}", "scope": "filenames"}}"#;
        let rendered = render(template, &vars).expect("literal braces survive");
        assert_eq!(
            rendered,
            r#"{"tool": "search", "arguments": {"query": "retry_after", "scope": "filenames"}}"#
        );
        // An unknown placeholder is still an error.
        assert!(render("value {missing}", &vars).is_err());
        assert_eq!(
            render("brace { open", &vars).expect("literal"),
            "brace { open"
        );
    }

    #[test]
    fn fenced_answer_is_rejected_when_bare_is_expected() {
        let expects: Expects = serde_json::from_value(serde_json::json!({"bare": true}))
            .expect("expects parses");
        let fenced = "```json\n{\"tool\": \"read_file\", \"arguments\": {\"path\": \"Cargo.toml\"}}\n```";
        let rejection = check_expects(&expects, fenced).expect("a fenced answer is rejected");
        assert_eq!(rejection.class, "not_bare");
        assert!(
            rejection.detail.contains("```json"),
            "the detail names what was seen: {}",
            rejection.detail
        );
        // A prose prelude and a trailing comment are wrappers too.
        assert_eq!(
            check_expects(&expects, "Here is the call: {\"tool\": \"search\"}")
                .expect("prelude is rejected")
                .class,
            "not_bare"
        );
        assert_eq!(
            check_expects(&expects, "{\"tool\": \"search\"} and nothing else")
                .expect("trailing prose is rejected")
                .class,
            "not_bare"
        );
        // The same object without the wrapper passes, and so does an array.
        assert!(check_expects(&expects, "{\"tool\": \"search\"}").is_none());
        assert!(check_expects(&expects, "  [1, 2, 3]\n").is_none());
    }

    #[test]
    fn missing_required_literal_is_rejected_by_name() {
        let expects: Expects =
            serde_json::from_value(serde_json::json!({"must_contain": ["[Name]", "[Datum]"]}))
                .expect("expects parses");
        let answer = "Sehr geehrte Frau Lehrerin, mein Sohn ist am [Datum] krank.";
        let rejection = check_expects(&expects, answer).expect("a missing literal is rejected");
        assert_eq!(rejection.class, "missing_required_literal");
        assert!(
            rejection.detail.contains("[Name]"),
            "the first missing literal is named: {}",
            rejection.detail
        );
        // Both literals present: accepted.
        assert!(check_expects(&expects, "Am [Datum] entschuldigt: [Name]").is_none());
    }

    #[test]
    fn forbidden_form_is_rejected_by_pattern() {
        let expects: Expects =
            serde_json::from_value(serde_json::json!({"forbid": ["(?i)ich weiße"]}))
                .expect("expects parses");
        let rejection =
            check_expects(&expects, "Ich weiße die Frist nicht genau.").expect("rejected");
        assert_eq!(rejection.class, "forbidden_form");
        assert!(
            rejection.detail.contains("(?i)ich weiße"),
            "the failing pattern is named: {}",
            rejection.detail
        );
        // The correct verb is not the forbidden form.
        assert!(check_expects(&expects, "Ich weiß die Frist nicht genau.").is_none());
        // A numeric date is a forbidden form for a letter that must use
        // [Datum]; the pattern is a plain Rust regex with no lookaround.
        let date: Expects = serde_json::from_value(
            serde_json::json!({"forbid": ["\\b\\d{1,2}\\.\\d{1,2}\\.\\d{2,4}\\b"]}),
        )
        .expect("expects parses");
        assert_eq!(
            check_expects(&date, "Entschuldigung für den 03.12.2026.")
                .expect("a real date is rejected")
                .class,
            "forbidden_form"
        );
        assert!(check_expects(&date, "Entschuldigung am [Datum].").is_none());
    }

    #[test]
    fn unknown_expects_key_is_a_spec_error() {
        let dir = unique_dir("expects-unknown");
        let path = write_expects_spec(
            &dir,
            "expects-unknown",
            1,
            serde_json::json!({"bares": true}),
            3,
        );
        let error = Spec::load(&path).expect_err("an unknown key must fail the load");
        let message = format!("{error:#}");
        assert!(
            message.contains("unknown key `bares` in expects"),
            "the error names the key: {message}"
        );
        assert!(
            message.contains("bare, must_contain, forbid"),
            "the error lists the vocabulary: {message}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prompt_hash_is_stable_and_shape_specific() {
        let dir = unique_dir("hash");
        let path = write_spec(&dir, "hash", 5);
        let spec = Spec::load(&path).expect("load");
        let first = build_tasks(&spec, None).expect("tasks");
        let second = build_tasks(&spec, None).expect("tasks");
        assert_eq!(
            first
                .iter()
                .map(|task| task.prompt_sha256.clone())
                .collect::<Vec<_>>(),
            second
                .iter()
                .map(|task| task.prompt_sha256.clone())
                .collect::<Vec<_>>()
        );
        assert!(first
            .iter()
            .all(|task| task.prompt_sha256.len() == PROMPT_HASH_CHARS));
        assert!(first
            .iter()
            .all(|task| task.prompt.contains(PROMPT_SEPARATOR)));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn relative_cache_dir_resolves_beside_the_spec() {
        let dir = unique_dir("cache-relative");
        let spec_path = write_spec_with_cache(&dir, "cache-relative", Some("cache"));
        let spec = Spec::load(&spec_path).expect("load");
        // Beside the spec, never relative to the directory the command ran in.
        assert_eq!(spec.teacher.cache_dir, dir.join("cache"));
        assert!(spec.teacher.cache_dir.is_absolute());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn absolute_cache_dir_is_used_as_is() {
        let dir = unique_dir("cache-absolute");
        let absolute = dir.join("elsewhere").join("teacher-cache");
        let spec_path = write_spec_with_cache(
            &dir,
            "cache-absolute",
            Some(&absolute.display().to_string()),
        );
        let spec = Spec::load(&spec_path).expect("load");
        assert_eq!(spec.teacher.cache_dir, absolute);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn spec_without_cache_dir_gets_a_default_beside_the_spec() {
        let dir = unique_dir("cache-default");
        let spec_path = write_spec_with_cache(&dir, "cache-default", None);
        let spec = Spec::load(&spec_path).expect("load");
        assert!(
            spec.teacher.cache_dir.starts_with(&dir),
            "{} is not under {}",
            spec.teacher.cache_dir.display(),
            dir.display()
        );
        assert_eq!(spec.teacher.cache_dir, dir.join(".cache/teacher"));
        let _ = fs::remove_dir_all(&dir);
    }

    /// Minimal one-thread HTTP/1.1 server used by the generate tests.
    struct MockServer {
        base_url: String,
        requests: Arc<AtomicUsize>,
        stop: Arc<AtomicBool>,
        handle: Option<thread::JoinHandle<()>>,
        bodies: Arc<Mutex<Vec<Value>>>,
    }

    impl MockServer {
        fn start() -> Self {
            Self::start_with(vec![FIXTURE_OK.to_string()])
        }

        /// Serve `fixtures` in order, repeating the last one once the list is
        /// exhausted, so a test can script "reject, then accept".
        fn start_with(fixtures: Vec<String>) -> Self {
            assert!(!fixtures.is_empty(), "a mock server needs one fixture");
            let fixtures = Arc::new(fixtures);
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
            let addr = listener.local_addr().expect("addr");
            listener.set_nonblocking(true).expect("non-blocking");
            let requests = Arc::new(AtomicUsize::new(0));
            let stop = Arc::new(AtomicBool::new(false));
            let counter = Arc::clone(&requests);
            let flag = Arc::clone(&stop);
            let bodies = Arc::new(Mutex::new(Vec::new()));
            let seen = Arc::clone(&bodies);
            let handle = thread::spawn(move || {
                let mut served = 0usize;
                while !flag.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            counter.fetch_add(1, Ordering::SeqCst);
                            let mut reader = BufReader::new(stream.try_clone().expect("clone"));
                            let mut length = 0usize;
                            loop {
                                let mut line = String::new();
                                if reader.read_line(&mut line).is_err()
                                    || line == "\r\n"
                                    || line == "\n"
                                {
                                    break;
                                }
                                if let Some(value) =
                                    line.to_ascii_lowercase().strip_prefix("content-length:")
                                {
                                    length = value.trim().parse().unwrap_or(0);
                                }
                            }
                            if length > 0 {
                                let mut raw = vec![0u8; length];
                                let _ = reader.read_exact(&mut raw);
                                if let Ok(body) = serde_json::from_slice::<Value>(&raw) {
                                    if let Ok(mut seen) = seen.lock() {
                                        seen.push(body);
                                    }
                                }
                            }
                            let fixture = &fixtures[served.min(fixtures.len() - 1)];
                            served += 1;
                            let response = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                fixture.len(),
                                fixture
                            );
                            let _ = stream.write_all(response.as_bytes());
                            let _ = stream.flush();
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(1));
                        }
                        Err(_) => break,
                    }
                }
            });
            Self {
                base_url: format!("http://{addr}"),
                requests,
                stop,
                handle: Some(handle),
                bodies,
            }
        }

        fn requests(&self) -> usize {
            self.requests.load(Ordering::SeqCst)
        }

        fn bodies(&self) -> Vec<Value> {
            self.bodies
                .lock()
                .map(|guard| guard.clone())
                .unwrap_or_default()
        }
    }

    impl Drop for MockServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn options(spec: PathBuf, server: &MockServer) -> GenerateOptions {
        GenerateOptions {
            spec,
            base_url: Some(server.base_url.clone()),
            model: Some("test-model".to_string()),
            token: Some("test-token".to_string()),
            limit: None,
            concurrency: Some(2),
            dry_run: false,
        }
    }

    fn attempt_lines(path: &Path) -> Vec<AttemptRecord> {
        let text = fs::read_to_string(path).expect("attempts readable");
        text.lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| serde_json::from_str(line).expect("attempt parses"))
            .collect()
    }

    /// Sorted `(path relative to `dir`, bytes)` for every file at or below
    /// `dir`. An absent directory is the empty tree, not an error, so a test
    /// can say "this changed nothing" whether or not it existed first.
    fn tree(dir: &Path) -> Vec<(String, Vec<u8>)> {
        let mut files = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(current) = stack.pop() {
            let entries = match fs::read_dir(&current) {
                Ok(entries) => entries,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => panic!("cannot read {}: {error}", current.display()),
            };
            for entry in entries {
                let path = entry.expect("entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else {
                    let relative = path
                        .strip_prefix(dir)
                        .expect("file is under dir")
                        .display()
                        .to_string();
                    files.push((relative, fs::read(&path).expect("file readable")));
                }
            }
        }
        files.sort();
        files
    }

    /// Remove the endpoint variables for as long as this guard lives, then put
    /// back exactly what it found. Only the two no-endpoint tests need it: the
    /// rest pass the endpoint explicitly, so a flag still wins over any
    /// variable left in place.
    struct NoEndpointEnv {
        _lock: std::sync::MutexGuard<'static, ()>,
        saved: Vec<(&'static str, Option<String>)>,
    }

    impl NoEndpointEnv {
        fn clear() -> Self {
            const NAMES: [&str; 5] = [
                "OPENAI_BASE_URL",
                "OLLAMA_BASE_URL",
                "OPENAI_MODEL",
                "OLLAMA_MODEL",
                "OPENAI_API_KEY",
            ];
            static LOCK: Mutex<()> = Mutex::new(());
            let lock = LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
            let saved: Vec<(&'static str, Option<String>)> = NAMES
                .iter()
                .map(|name| (*name, std::env::var(name).ok()))
                .collect();
            for name in NAMES {
                std::env::remove_var(name);
            }
            Self { _lock: lock, saved }
        }
    }

    impl Drop for NoEndpointEnv {
        fn drop(&mut self) {
            for (name, value) in &self.saved {
                match value {
                    Some(value) => std::env::set_var(name, value),
                    None => std::env::remove_var(name),
                }
            }
        }
    }

    #[test]
    fn endpoint_sources_are_tried_in_order() {
        let flag = Some("flag-value".to_string());
        let first_env = Some("first-env".to_string());
        let second_env = Some("second-env".to_string());
        let spec = Some("spec-value".to_string());
        assert_eq!(
            first_set(&[
                flag.clone(),
                first_env.clone(),
                second_env.clone(),
                spec.clone()
            ]),
            Some("flag-value".to_string())
        );
        assert_eq!(
            first_set(&[None, first_env.clone(), second_env.clone(), spec.clone()]),
            Some("first-env".to_string())
        );
        assert_eq!(
            first_set(&[None, None, second_env.clone(), spec.clone()]),
            Some("second-env".to_string())
        );
        assert_eq!(
            first_set(&[None, None, None, spec]),
            Some("spec-value".to_string())
        );
        // Blank values never win, so an exported-but-empty variable is ignored.
        assert_eq!(first_set(&[Some("  ".to_string()), None]), None);
    }

    #[tokio::test]
    async fn a_concurrency_override_above_the_spec_warns() {
        let server = MockServer::start();
        let dir = unique_dir("warn");
        let spec_path = write_spec(&dir, "warn", 4);
        let mut opts = options(spec_path, &server);
        opts.concurrency = Some(4);
        opts.dry_run = true;
        let summary = generate(&opts).await.expect("dry run");
        assert_eq!(summary.warnings.len(), 1);
        assert!(summary.warnings[0].contains("max_concurrent 2"));
        drop(server);
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn second_run_resumes_from_the_attempt_log() {
        let server = MockServer::start();
        let dir = unique_dir("resume");
        let spec_path = write_spec(&dir, "resume", 20261201);
        let spec = Spec::load(&spec_path).expect("load");
        let log = attempts_path(&spec);
        let options = options(spec_path.clone(), &server);

        let first = generate(&options).await.expect("first run");
        assert_eq!(first.attempts, 3);
        assert_eq!(first.accepted, 3);
        assert_eq!(first.calls, 3);
        assert_eq!(server.requests(), 3);
        let rows = attempt_lines(&log);
        assert_eq!(rows.len(), 3);
        // The attempt records the model the server reported, not the request.
        assert!(rows.iter().all(|row| row.model == "fixture-model"));
        assert!(rows.iter().all(|row| row.requested_model == "test-model"));
        let body = &server.bodies()[0];
        assert_eq!(body["model"], "test-model");
        // The provider's canonical builder omits `stream` when it is false,
        // which is the protocol default; it never sends `true` here.
        assert!(body.get("stream").is_none());
        assert_eq!(body["repeat_penalty"], 1.08);
        assert!(body.get("stop").is_none());
        assert!(body.get("n_predict").is_none());
        assert!(body["seed"].is_number());

        let second = generate(&options).await.expect("second run");
        assert_eq!(second.skipped, 3);
        assert_eq!(second.attempts, 0);
        assert_eq!(second.calls, 0);
        assert_eq!(server.requests(), 3);
        assert_eq!(attempt_lines(&log).len(), 3);

        // A run with a cold log and a warm cache comes from disk.
        fs::remove_file(&log).expect("remove attempt log");
        let third = generate(&options).await.expect("third run");
        assert_eq!(third.skipped, 0);
        assert_eq!(third.attempts, 3);
        assert_eq!(third.cache_hits, 3);
        assert_eq!(third.calls, 0);
        assert_eq!(server.requests(), 3);
        assert_eq!(attempt_lines(&log).len(), 3);

        // Remove the response cache but keep the attempt log: resume alone
        // must skip every prompt and issue no request.
        for entry in fs::read_dir(&spec.teacher.cache_dir).expect("cache dir") {
            let path = entry.expect("entry").path();
            if path.is_file() {
                fs::remove_file(&path).expect("remove cache entry");
            }
        }
        let fourth = generate(&options).await.expect("fourth run");
        assert_eq!(fourth.skipped, 3);
        assert_eq!(fourth.calls, 0);
        assert_eq!(server.requests(), 3);
        assert_eq!(attempt_lines(&log).len(), 3);

        drop(server);
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn a_rejection_retries_with_a_derived_seed() {
        let bare = "{\"tool\": \"search\", \"arguments\": {\"query\": \"retry_after\"}}";
        let fenced = format!("```json\n{bare}\n```");
        let server = MockServer::start_with(vec![response_body(&fenced), response_body(bare)]);
        let dir = unique_dir("retry-derived-seed");
        let seed = 20261202;
        let spec_path = write_expects_spec(&dir, "retry-derived-seed", seed, serde_json::json!({"bare": true}), 3);
        let spec = Spec::load(&spec_path).expect("load");
        let log = attempts_path(&spec);
        let task = build_tasks(&spec, None).expect("tasks").remove(0);

        let mut opts = options(spec_path, &server);
        opts.concurrency = Some(1);
        let summary = generate(&opts).await.expect("run");

        // Two attempts, two requests, and the task ends accepted.
        assert_eq!(server.requests(), 2);
        assert_eq!(summary.attempts, 2);
        assert_eq!(summary.accepted, 1);
        assert_eq!(summary.rejected, 0);
        assert_eq!(summary.rejections.get("not_bare"), Some(&1));

        let rows = attempt_lines(&log);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].attempt, 0);
        assert_eq!(rows[0].seed, seed);
        assert!(!rows[0].ok);
        assert_eq!(rows[0].rejection_class.as_deref(), Some("not_bare"));
        assert_eq!(rows[1].attempt, 1);
        assert_eq!(rows[1].seed, attempt_seed(seed, 1));
        assert_eq!(rows[1].seed, seed + 1);
        assert!(rows[1].ok);

        // The derived seed is what produced a second key: both are on disk,
        // and they are different keys.
        let cache = ResponseCache::new(&spec.teacher.cache_dir);
        let key_of = |seed: u64| {
            cache_key(&CacheKeyInputs {
                base_url: &server.base_url,
                model: "test-model",
                seed,
                temperature: spec.teacher.temperature,
                top_p: spec.teacher.top_p,
                max_tokens: spec.teacher.max_tokens,
                repeat_penalty: spec.teacher.repeat_penalty,
                prompt: &task.prompt,
            })
        };
        assert_ne!(key_of(seed), key_of(seed + 1));
        assert!(cache.get(&key_of(seed)).expect("cache readable").is_some());
        assert!(
            cache.get(&key_of(seed + 1))
                .expect("cache readable")
                .is_some()
        );

        drop(server);
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn retries_stop_at_max_attempts() {
        let fenced = "```json\n{\"tool\": \"search\", \"arguments\": {}}\n```";
        let server = MockServer::start_with(vec![response_body(fenced)]);
        let dir = unique_dir("retry-cap");
        let seed = 20261202;
        let spec_path = write_expects_spec(
            &dir,
            "retry-cap",
            seed,
            serde_json::json!({"bare": true}),
            2,
        );
        let spec = Spec::load(&spec_path).expect("load");
        let log = attempts_path(&spec);

        let mut opts = options(spec_path, &server);
        opts.concurrency = Some(1);
        let summary = generate(&opts).await.expect("run");

        assert_eq!(server.requests(), 2, "a cap of two sends two requests");
        assert_eq!(summary.attempts, 2);
        assert_eq!(summary.accepted, 0);
        assert_eq!(summary.rejected, 1);
        assert_eq!(summary.rejections.get("not_bare"), Some(&2));

        let rows = attempt_lines(&log);
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows.iter().map(|row| row.seed).collect::<Vec<_>>(),
            vec![seed, seed + 1]
        );
        assert!(rows.iter().all(|row| !row.ok));
        assert!(rows
            .iter()
            .all(|row| row.rejection_class.as_deref() == Some("not_bare")));

        drop(server);
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn dry_run_issues_no_request() {
        let server = MockServer::start();
        let dir = unique_dir("dry-no-request");
        let spec_path = write_spec(&dir, "dry-no-request", 4);
        let spec = Spec::load(&spec_path).expect("load");
        let log = attempts_path(&spec);

        let mut opts = options(spec_path, &server);
        opts.dry_run = true;
        opts.limit = Some(2);
        let summary = generate(&opts).await.expect("dry run");

        // Nothing was asked, and no socket was even opened.
        assert_eq!(server.requests(), 0);
        assert!(server.bodies().is_empty());
        // Nothing was written: no attempt log, no cache directory, no output.
        assert!(!log.exists());
        assert!(!spec.teacher.cache_dir.exists());
        assert!(tree(&spec.teacher.cache_dir).is_empty());

        // The report names what a real run would have done.
        assert!(summary.dry_run);
        assert_eq!(summary.tasks, 2);
        assert_eq!(summary.done, 0);
        assert_eq!(summary.would_request, 2);
        assert_eq!(summary.calls, 0);
        assert_eq!(summary.shapes, vec![("explain".to_string(), 2)]);
        assert_eq!(summary.base_url, server.base_url);
        assert_eq!(summary.model, "test-model");
        assert_eq!(summary.cache_dir, spec.teacher.cache_dir);

        drop(server);
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn dry_run_needs_no_api_key() {
        let server = MockServer::start();
        let dir = unique_dir("dry-no-key");
        let spec_path = write_spec(&dir, "dry-no-key", 5);
        let spec = Spec::load(&spec_path).expect("load");

        let mut opts = options(spec_path, &server);
        opts.token = None;
        opts.dry_run = true;
        let summary = generate(&opts)
            .await
            .expect("a dry run must not need OPENAI_API_KEY");

        assert_eq!(server.requests(), 0);
        assert!(server.bodies().is_empty());
        assert_eq!(summary.tasks, 3);
        assert_eq!(summary.would_request, 3);
        assert!(!attempts_path(&spec).exists());
        assert!(!spec.teacher.cache_dir.exists());

        drop(server);
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn dry_run_without_an_endpoint_succeeds() {
        let _env = NoEndpointEnv::clear();
        let server = MockServer::start();
        let dir = unique_dir("dry-no-endpoint");
        let spec_path = write_spec(&dir, "dry-no-endpoint", 7);
        let spec = Spec::load(&spec_path).expect("load");
        assert!(spec.teacher.base_url.is_none());

        let mut opts = options(spec_path, &server);
        opts.base_url = None;
        opts.model = None;
        opts.token = None;
        opts.limit = Some(2);
        opts.dry_run = true;
        let summary = generate(&opts)
            .await
            .expect("a dry run must not need an endpoint");

        // The report states the absence; it does not fill one in.
        assert_eq!(summary.base_url, UNSET_ENDPOINT);
        assert_eq!(summary.model, UNSET_ENDPOINT);
        let line = describe(&summary);
        assert!(line.contains("base url (unset)"), "line was {line}");
        assert!(line.contains("model (unset)"), "line was {line}");
        assert!(line.contains("dry run"), "line was {line}");

        // The rest of the dry run still happened.
        assert!(summary.dry_run);
        assert_eq!(summary.tasks, 2);
        assert_eq!(summary.would_request, 2);
        assert!(summary.would_request > 0);

        // And it still asked nothing and wrote nothing.
        assert_eq!(server.requests(), 0);
        assert!(server.bodies().is_empty());
        assert!(!attempts_path(&spec).exists());
        assert!(!spec.teacher.cache_dir.exists());

        drop(server);
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn real_run_without_an_endpoint_still_fails() {
        let _env = NoEndpointEnv::clear();
        let server = MockServer::start();
        let dir = unique_dir("real-no-endpoint");
        let spec_path = write_spec(&dir, "real-no-endpoint", 8);

        let mut opts = options(spec_path, &server);
        opts.base_url = None;
        opts.model = None;
        opts.token = Some("test-token".to_string());
        let error = generate(&opts)
            .await
            .expect_err("a real run without an endpoint must fail");
        assert_eq!(
            format!("{error:#}"),
            "teacher base URL is not set: pass --base-url, set OPENAI_BASE_URL or \
             OLLAMA_BASE_URL, or set teacher.base_url in the spec"
        );
        assert_eq!(server.requests(), 0);

        drop(server);
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn real_run_still_requires_a_key() {
        let server = MockServer::start();
        let dir = unique_dir("real-no-key");
        let spec_path = write_spec(&dir, "real-no-key", 6);

        let mut opts = options(spec_path, &server);
        opts.token = None;
        let error = generate(&opts)
            .await
            .expect_err("a real run without a key must fail");
        let text = format!("{error:#}");
        assert!(text.contains("OPENAI_API_KEY"), "error was {text}");
        assert_eq!(server.requests(), 0);

        drop(server);
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn dry_run_writes_nothing() {
        let server = MockServer::start();
        let dir = unique_dir("dry");
        let spec_path = write_spec(&dir, "dry", 3);
        let spec = Spec::load(&spec_path).expect("load");
        let log = attempts_path(&spec);

        // Seed one real attempt plus its cache entry, so the dry run has state
        // to leave exactly as it found it.
        let mut opts = options(spec_path, &server);
        opts.limit = Some(1);
        generate(&opts).await.expect("seeding run");
        assert!(log.exists());
        let log_before = fs::read(&log).expect("log readable");
        let cache_before = tree(&spec.teacher.cache_dir);
        assert!(!cache_before.is_empty());
        assert_eq!(server.requests(), 1);

        opts.limit = Some(2);
        opts.dry_run = true;
        let summary = generate(&opts).await.expect("dry run");
        assert!(summary.dry_run);
        assert_eq!(summary.tasks, 2);
        assert_eq!(summary.done, 1);
        assert_eq!(summary.would_request, 1);
        assert_eq!(summary.calls, 0);
        assert_eq!(server.requests(), 1, "the dry run must not add a request");
        assert_eq!(fs::read(&log).expect("log readable"), log_before);
        assert_eq!(tree(&spec.teacher.cache_dir), cache_before);

        drop(server);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn materialise_keeps_only_accepted_and_unique_text() {
        let dir = unique_dir("mat");
        let spec_path = write_spec(&dir, "mat", 11);
        let spec = Spec::load(&spec_path).expect("load");
        let log = attempts_path(&spec);
        let long = "A".repeat(60);
        let mut rows = Vec::new();
        for (index, (text, ok)) in [
            (long.clone(), true),
            (long.clone(), true),
            ("short".to_string(), true),
            (
                "rejected text that is long enough to pass the length check but was not accepted"
                    .to_string(),
                false,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            rows.push(AttemptRecord {
                prompt_sha256: format!("{index:024}"),
                shape: "explain".to_string(),
                variables: BTreeMap::from([
                    ("system".to_string(), "s".to_string()),
                    ("user_prompt".to_string(), "u".to_string()),
                ]),
                model: "test-model".to_string(),
                requested_model: "test-model".to_string(),
                system_fingerprint: None,
                predicted_per_second: None,
                attempt: 0,
                seed: 11,
                ok,
                text,
                rejection_class: if ok {
                    None
                } else {
                    Some("rejected".to_string())
                },
                rejection: None,
                finish_reason: Some("stop".to_string()),
                usage: None,
                error: None,
            });
        }
        append_attempts(&log, &rows).expect("append");

        let out = dir.join("out.jsonl");
        let summary = materialise(&spec_path, &out).expect("materialise");
        assert_eq!(summary.rows, 1);
        assert_eq!(summary.chars, 60);
        assert_eq!(summary.dropped.duplicate, 1);
        assert_eq!(summary.dropped.too_short, 1);
        assert_eq!(summary.dropped.not_ok, 1);
        assert_eq!(summary.kept_by_shape.get("explain"), Some(&1));

        let line = fs::read_to_string(&out).expect("output");
        let record: Value =
            serde_json::from_str(line.lines().next().expect("one row")).expect("json");
        assert_eq!(record["shape"], "explain");
        assert_eq!(
            record["licence"][0],
            "synthetic, generated by this build (no third-party text)"
        );
        assert_eq!(record["use_scope"], "release");
        assert_eq!(record["release_ok"], true);
        assert_eq!(record["derivation"]["kind"], "model-generated");
        assert_eq!(record["derivation"]["temperature"], 0.0);
        assert_eq!(record["derivation"]["seed"], 11);
        assert_eq!(record["messages"][2]["content"], long);

        let meta = dir.join("out.meta.json");
        assert!(meta.exists());
        let meta: Value =
            serde_json::from_str(&fs::read_to_string(&meta).expect("meta")).expect("meta json");
        assert_eq!(meta["rows"], 1);
        assert_eq!(meta["slice"], "mat");
        assert_eq!(meta["kept_by_shape"]["explain"], 1);

        let _ = fs::remove_dir_all(&dir);
    }

    /// The row contract from `expected-rows.json`, applied to the shipped
    /// `harness-toolcall` spec, whose record template carries static JSON.
    #[test]
    fn materialised_rows_match_the_expected_contract() {
        let expected: Value = serde_json::from_str(EXPECTED_ROWS).expect("expected-rows fixture");
        let dir = unique_dir("contract");
        let spec_path = dir.join("harness-toolcall.json");
        fs::create_dir_all(&dir).expect("dir");
        let spec_text = SPEC_TOOL.replace(
            "/home/shift/corpus/build/.cache/teacher",
            &dir.join("cache").display().to_string(),
        );
        fs::write(&spec_path, spec_text).expect("spec");
        let spec = Spec::load(&spec_path).expect("load");

        let shape = spec
            .shapes
            .iter()
            .find(|shape| shape.name == "tool_call_then_answer")
            .expect("shape present");
        let text = "The observation says the retry policy allows three attempts in total.";
        let variables = BTreeMap::from([
            ("system".to_string(), spec.system.clone()),
            ("user_prompt".to_string(), "ask".to_string()),
            ("query".to_string(), "retry_after".to_string()),
            (
                "observation".to_string(),
                "The retry policy allows 3 attempts in total.".to_string(),
            ),
        ]);
        append_attempts(
            &attempts_path(&spec),
            &[AttemptRecord {
                prompt_sha256: "0123456789abcdef01234567".to_string(),
                shape: shape.name.clone(),
                variables,
                model: "/models/served-fixture.gguf".to_string(),
                requested_model: "requested-model".to_string(),
                system_fingerprint: Some("fp_fixture".to_string()),
                predicted_per_second: Some(9.5),
                attempt: 0,
                seed: 20261202,
                ok: true,
                text: text.to_string(),
                rejection_class: None,
                rejection: None,
                finish_reason: Some("stop".to_string()),
                usage: None,
                error: None,
            }],
        )
        .expect("append");

        let out = dir.join("rows.jsonl");
        materialise(&spec_path, &out).expect("materialise");
        let record: Value = serde_json::from_str(
            fs::read_to_string(&out)
                .expect("rows")
                .lines()
                .next()
                .expect("one row"),
        )
        .expect("row json");

        let contract = expected["specs"]
            .as_array()
            .expect("specs")
            .iter()
            .find(|entry| entry["shape"] == "tool_call_then_answer")
            .expect("contract for the shape");
        for field in contract["required_fields"].as_array().expect("fields") {
            let name = field.as_str().expect("field name");
            assert!(record.get(name).is_some(), "row is missing {name}");
        }
        let derivation = record["derivation"].as_object().expect("derivation");
        for key in contract["derivation_keys"].as_array().expect("keys") {
            let name = key.as_str().expect("key name");
            assert!(
                derivation.contains_key(name),
                "derivation is missing {name}"
            );
        }
        assert_eq!(record["derivation"]["model"], "requested-model");
        assert_eq!(
            record["derivation"]["served_model"],
            "/models/served-fixture.gguf"
        );
        // The endpoint note is a property of the slice, not of the row: it is
        // in the meta file once, never repeated per row.
        assert!(
            derivation.get("note").is_none(),
            "a row must not carry the endpoint note"
        );
        let meta: Value = serde_json::from_str(
            &fs::read_to_string(dir.join("rows.meta.json")).expect("meta readable"),
        )
        .expect("meta json");
        assert!(meta["endpoint_note"]
            .as_str()
            .unwrap_or_default()
            .contains("2026-12-02"));
        let expected_values = contract["expected_values"].as_object().expect("values");
        assert_eq!(
            record["derivation"]["kind"],
            expected_values["derivation.kind"]
        );
        assert_eq!(
            record["derivation"]["temperature"],
            expected_values["derivation.temperature"]
        );
        assert_eq!(
            record["derivation"]["seed"],
            expected_values["derivation.seed"]
        );
        assert_eq!(record["shape"], expected_values["shape"]);
        assert_eq!(record["licence"], expected_values["licence"]);
        assert_eq!(record["use_scope"], expected_values["use_scope"]);
        assert_eq!(record["release_ok"], expected_values["release_ok"]);
        assert!(record.get("licence_class").is_none());

        let messages = record["messages"].as_array().expect("messages");
        for message in messages {
            let keys: BTreeSet<&String> = message.as_object().expect("message").keys().collect();
            assert_eq!(
                keys,
                BTreeSet::from([&"role".to_string(), &"content".to_string()])
            );
        }
        // The static tool-call JSON in the assistant turn survives rendering
        // and only its own placeholder was substituted.
        assert_eq!(
            messages[2]["content"],
            Value::String(
                r#"{"tool": "search", "arguments": {"query": "retry_after"}}"#.to_string()
            )
        );
        assert_eq!(
            messages[3]["content"],
            Value::String("The retry policy allows 3 attempts in total.".to_string())
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
