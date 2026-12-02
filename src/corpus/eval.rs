//! `corpus eval`: run a model-agnostic suite against one endpoint and write a
//! report.
//!
//! The contract is `/home/shift/corpus/build/evals/README.md`. A suite is a
//! closed vocabulary of mechanical checks; a case is one point and passes only
//! when every check passes. An unknown check `kind` is a hard error that names
//! the kind and the case, never a silent failure.
//!
//! Transport, pacing, retry and the response cache come from
//! [`crate::corpus::teacher::TeacherClient`]; this module has no second HTTP
//! path.
//!
//! ## Sentence splitting
//!
//! Sentences split on `[.!?]` followed by whitespace or end of text. Rust's
//! `regex` has no lookaround, so the delimiter is consumed rather than
//! asserted. A German abbreviation therefore splits: `z. B.` is two fragments
//! and `Dr.` ends a sentence. A suite must not depend on German abbreviation
//! handling.
//!
//! ## Implicit rules
//!
//! Every case is judged by three rules the suite cannot disable: the answer is
//! non-empty, `finish_reason` is not `length`, and an answer that is only
//! reasoning tokens with empty `content` fails. They are recorded in the case's
//! `checks` list with `implicit_` kinds, so a failure is visible in
//! `totals.by_check` instead of only in the boolean.

use crate::corpus::teacher::{
    cache_key, default_retry_config, CacheKeyInputs, CachedResponse, ClientConfig, ResponseCache,
    Sampling, TeacherClient,
};
use anyhow::{anyhow, bail, Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Default directory for reports when `--out` is not given.
pub const DEFAULT_REPORT_DIR: &str = "build/eval-reports";

/// Fixed sampling so two models run under the same parameters. The seed is
/// sent because it is part of the request identity; an endpoint may ignore it.
pub const EVAL_SEED: u64 = 20261202;
pub const EVAL_TEMPERATURE: f64 = 0.7;
pub const EVAL_TOP_P: f64 = 0.95;
pub const EVAL_MAX_TOKENS: usize = 700;
pub const EVAL_REPEAT_PENALTY: f64 = 1.08;
/// The endpoint allows 2 concurrent requests per IP for the whole machine; the
/// default stays at 1 so a run does not compete with a corpus generator.
pub const DEFAULT_CONCURRENCY: usize = 1;
pub const MAX_PROMPTS_PER_MINUTE: u32 = 40;
pub const TIMEOUT_SECONDS: u64 = 180;

// ---------------------------------------------------------------------------
// Suite parsing
// ---------------------------------------------------------------------------

/// One compiled suite.
#[derive(Debug, Clone)]
pub struct Suite {
    pub suite: String,
    pub version: u32,
    pub purpose: String,
    pub system: String,
    pub global_forbid: Vec<GlobalForbid>,
    pub scale: Scale,
    pub cases: Vec<Case>,
}

#[derive(Debug, Clone)]
pub struct GlobalForbid {
    pub regex: Regex,
    pub why: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Scale {
    pub max_points: u32,
    #[serde(default)]
    pub rule: String,
}

#[derive(Debug, Clone)]
pub struct Case {
    pub id: String,
    pub weight: u32,
    pub prompt: String,
    pub checks: Vec<Check>,
}

/// The closed check vocabulary from the README. Regexes are compiled at parse
/// time, so an invalid pattern fails before any request is sent.
#[derive(Debug, Clone)]
pub enum Check {
    Match { regex: Regex, min: usize },
    Forbid { regex: Regex },
    ContainsAny { values: Vec<String> },
    Sentences { min: usize, max: usize },
    Words { min: usize, max: usize },
    WordsPerSentence { max: usize },
    Json { required_keys: Vec<String> },
    JsonFenced { required_keys: Vec<String> },
    JsonTool { allow: Vec<String> },
    JsonArgumentAny { values: Vec<String> },
    JsonArgumentsObject,
}

impl Check {
    /// The vocabulary name, used as the report's check key.
    pub fn kind(&self) -> &'static str {
        match self {
            Check::Match { .. } => "match",
            Check::Forbid { .. } => "forbid",
            Check::ContainsAny { .. } => "contains_any",
            Check::Sentences { .. } => "sentences",
            Check::Words { .. } => "words",
            Check::WordsPerSentence { .. } => "words_per_sentence",
            Check::Json { .. } => "json",
            Check::JsonFenced { .. } => "json_fenced",
            Check::JsonTool { .. } => "json_tool",
            Check::JsonArgumentAny { .. } => "json_argument_any",
            Check::JsonArgumentsObject => "json_arguments_object",
        }
    }
}

#[derive(Debug, Deserialize)]
struct RawSuite {
    suite: String,
    #[serde(default)]
    version: u32,
    #[serde(default)]
    purpose: String,
    #[serde(default)]
    system: String,
    #[serde(default)]
    global_forbid: Vec<RawForbid>,
    scale: RawScale,
    cases: Vec<RawCase>,
}

#[derive(Debug, Deserialize)]
struct RawScale {
    max_points: u32,
    #[serde(default)]
    rule: String,
}

#[derive(Debug, Deserialize)]
struct RawForbid {
    pattern: String,
    #[serde(default)]
    why: String,
}

#[derive(Debug, Deserialize)]
struct RawCase {
    id: String,
    #[serde(default = "one")]
    weight: u32,
    prompt: String,
    checks: Vec<Value>,
}

fn one() -> u32 {
    1
}

/// Read and parse a suite file.
pub fn load_suite(path: &Path) -> Result<Suite> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("cannot read eval suite {}", path.display()))?;
    parse_suite(&text).with_context(|| format!("invalid eval suite {}", path.display()))
}

/// Parse a suite from text. An unknown check `kind` or an invalid regex is an
/// error naming the case, never a scored failure.
pub fn parse_suite(text: &str) -> Result<Suite> {
    let raw: RawSuite = serde_json::from_str(text).context("cannot parse eval suite JSON")?;
    if raw.cases.is_empty() {
        bail!("eval suite `{}` has no cases", raw.suite);
    }

    let mut global_forbid = Vec::new();
    for forbid in raw.global_forbid {
        let regex = Regex::new(&forbid.pattern).with_context(|| {
            format!(
                "eval suite `{}`: invalid global_forbid pattern `{}`",
                raw.suite, forbid.pattern
            )
        })?;
        global_forbid.push(GlobalForbid {
            regex,
            why: forbid.why,
        });
    }

    let mut cases = Vec::new();
    for raw_case in raw.cases {
        if raw_case.weight != 1 {
            bail!(
                "eval suite `{}`: case `{}` has weight {}; the contract fixes weight at 1",
                raw.suite,
                raw_case.id,
                raw_case.weight
            );
        }
        let mut checks = Vec::new();
        for value in &raw_case.checks {
            checks.push(parse_check(&raw_case.id, value)?);
        }
        cases.push(Case {
            id: raw_case.id,
            weight: raw_case.weight,
            prompt: raw_case.prompt,
            checks,
        });
    }

    Ok(Suite {
        suite: raw.suite,
        version: raw.version,
        purpose: raw.purpose,
        system: raw.system,
        global_forbid,
        scale: Scale {
            max_points: raw.scale.max_points,
            rule: raw.scale.rule,
        },
        cases,
    })
}

fn parse_check(case_id: &str, value: &Value) -> Result<Check> {
    let kind = value
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("eval case `{case_id}`: a check has no `kind`"))?;
    match kind {
        "match" => Ok(Check::Match {
            regex: regex_field(case_id, kind, value, "pattern")?,
            min: usize_field(case_id, kind, value, "min").unwrap_or(1),
        }),
        "forbid" => Ok(Check::Forbid {
            regex: regex_field(case_id, kind, value, "pattern")?,
        }),
        "contains_any" => Ok(Check::ContainsAny {
            values: strings_field(case_id, kind, value, "values")?,
        }),
        "sentences" => Ok(Check::Sentences {
            min: usize_field(case_id, kind, value, "min").unwrap_or(0),
            max: usize_field(case_id, kind, value, "max").unwrap_or(usize::MAX),
        }),
        "words" => Ok(Check::Words {
            min: usize_field(case_id, kind, value, "min").unwrap_or(0),
            max: usize_field(case_id, kind, value, "max").unwrap_or(usize::MAX),
        }),
        "words_per_sentence" => Ok(Check::WordsPerSentence {
            max: usize_field(case_id, kind, value, "max").ok_or_else(|| {
                anyhow!("eval case `{case_id}`: `words_per_sentence` needs `max`")
            })?,
        }),
        "json" => Ok(Check::Json {
            required_keys: strings_field(case_id, kind, value, "required_keys")?,
        }),
        "json_fenced" => Ok(Check::JsonFenced {
            required_keys: strings_field(case_id, kind, value, "required_keys")?,
        }),
        "json_tool" => Ok(Check::JsonTool {
            allow: strings_field(case_id, kind, value, "allow")?,
        }),
        "json_argument_any" => Ok(Check::JsonArgumentAny {
            values: strings_field(case_id, kind, value, "values")?,
        }),
        "json_arguments_object" => Ok(Check::JsonArgumentsObject),
        // The closed vocabulary is the contract: name both the kind and the
        // case and refuse the run rather than score it.
        other => bail!(
            "eval case `{case_id}`: unknown check kind `{other}`. The vocabulary is: match, \
             forbid, contains_any, sentences, words, words_per_sentence, json, json_fenced, \
             json_tool, json_argument_any, json_arguments_object"
        ),
    }
}

fn regex_field(case_id: &str, kind: &str, value: &Value, field: &str) -> Result<Regex> {
    let pattern = value
        .get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("eval case `{case_id}`: `{kind}` needs `{field}`"))?;
    Regex::new(pattern)
        .with_context(|| format!("eval case `{case_id}`: invalid `{kind}` regex `{pattern}`"))
}

fn usize_field(_case_id: &str, _kind: &str, value: &Value, field: &str) -> Option<usize> {
    value
        .get(field)
        .and_then(Value::as_u64)
        .map(|number| number as usize)
}

fn strings_field(case_id: &str, kind: &str, value: &Value, field: &str) -> Result<Vec<String>> {
    value
        .get(field)
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("eval case `{case_id}`: `{kind}` needs an array `{field}`"))?
        .iter()
        .map(|item| {
            item.as_str().map(str::to_string).ok_or_else(|| {
                anyhow!("eval case `{case_id}`: `{kind}.{field}` must contain only strings")
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Sentence and word helpers
// ---------------------------------------------------------------------------

/// Split on `[.!?]` followed by whitespace or end of text.
///
/// No lookaround: the delimiter is consumed. `z. B.` and `Dr.` therefore split
/// into separate fragments; suites must not rely on German abbreviations.
pub fn sentences(text: &str) -> Vec<&str> {
    let mut result = Vec::new();
    let mut start = 0usize;
    let bytes = text.as_bytes();
    for (index, byte) in bytes.iter().enumerate() {
        if matches!(*byte, b'.' | b'!' | b'?') {
            let next = bytes.get(index + 1);
            let boundary = match next {
                None => true,
                Some(next) => next.is_ascii_whitespace(),
            };
            if boundary {
                let fragment = text[start..index].trim();
                if !fragment.is_empty() {
                    result.push(fragment);
                }
                start = index + 1;
            }
        }
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        result.push(tail);
    }
    result
}

fn word_count(text: &str) -> usize {
    text.split_whitespace().count()
}

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

/// Inputs for one run.
#[derive(Debug, Clone)]
pub struct EvalOptions {
    pub suite: PathBuf,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub token: Option<String>,
    pub concurrency: usize,
    pub limit: Option<usize>,
    pub out: Option<PathBuf>,
    /// Read every case's response from this directory first. A hit issues no
    /// request; a miss is fetched and written back unless `offline` is set.
    pub cache: Option<PathBuf>,
    /// Refuse a cache miss instead of fetching. Requires `cache`.
    pub offline: bool,
}

/// One check's result. `kind` is the vocabulary name, or an `implicit_` name
/// for a rule the suite cannot disable.
#[derive(Debug, Clone, Serialize)]
pub struct CheckResult {
    pub kind: String,
    pub pass: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CaseResult {
    pub id: String,
    pub pass: bool,
    pub checks: Vec<CheckResult>,
    pub latency_ms: u64,
    pub completion_tokens: u64,
    pub tokens_per_second: Option<f64>,
    pub content: String,
    /// True when the answer was read from `--cache`; no request was issued.
    pub from_cache: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct TpsStats {
    pub mean: Option<f64>,
    pub p50: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Totals {
    pub pass: usize,
    pub fail: usize,
    pub by_check: BTreeMap<String, usize>,
    pub tokens_per_second: TpsStats,
    /// HTTP requests issued by the client, retries included.
    pub requests: u64,
    /// Cases served from `--cache` with no request.
    pub cache_hits: usize,
}

/// The report shape fixed by the README.
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub suite: String,
    pub model: String,
    pub served_model: String,
    pub cases: usize,
    pub points: u32,
    pub max_points: u32,
    pub results: Vec<CaseResult>,
    pub totals: Totals,
}

struct CaseOutcome {
    result: CaseResult,
    served_model: Option<String>,
}

/// Resolve inputs, load the suite, run it and write the report.
pub async fn run(options: EvalOptions) -> Result<(Report, PathBuf)> {
    let suite = load_suite(&options.suite)?;
    let base_url = resolve(
        options.base_url.clone(),
        &["OPENAI_BASE_URL", "OLLAMA_BASE_URL"],
        "base URL",
        "base-url",
    )?;
    let model = resolve(
        options.model.clone(),
        &["OPENAI_MODEL", "OLLAMA_MODEL"],
        "model",
        "model",
    )?;
    let selected = options
        .limit
        .map(|limit| limit.min(suite.cases.len()))
        .unwrap_or(suite.cases.len());
    let report = evaluate(
        &suite,
        &base_url,
        &model,
        options.token.clone(),
        &options,
        selected,
    )
    .await?;
    let out = report_path(&suite.suite, &model, &options.out);
    write_report(&report, &out)?;
    Ok((report, out))
}

fn resolve(value: Option<String>, env_names: &[&str], name: &str, flag: &str) -> Result<String> {
    let mut candidates = vec![value];
    for env in env_names {
        candidates.push(std::env::var(env).ok());
    }
    candidates
        .iter()
        .flatten()
        .map(|candidate| candidate.trim())
        .find(|candidate| !candidate.is_empty())
        .map(str::to_string)
        .ok_or_else(|| {
            anyhow!(
                "eval {name} is not set: pass --{flag} or set {}",
                env_names.join(" or ")
            )
        })
}

fn report_path(suite: &str, model: &str, out: &Option<PathBuf>) -> PathBuf {
    if let Some(out) = out {
        return out.clone();
    }
    let safe_model = model.replace(['/', '\\'], "_");
    Path::new(DEFAULT_REPORT_DIR).join(format!("{suite}.{safe_model}.json"))
}

fn write_report(report: &Report, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("cannot create {}", parent.display()))?;
        }
    }
    let text = serde_json::to_string_pretty(report).context("cannot serialize eval report")?;
    std::fs::write(path, format!("{text}\n"))
        .with_context(|| format!("cannot write eval report {}", path.display()))
}

/// Run the selected cases, no report writing.
pub async fn evaluate(
    suite: &Suite,
    base_url: &str,
    model: &str,
    token: Option<String>,
    options: &EvalOptions,
    selected: usize,
) -> Result<Report> {
    if options.offline && options.cache.is_none() {
        bail!(
            "--offline requires --cache <dir>: an offline run can only score responses already \
             on disk"
        );
    }
    let cache = options
        .cache
        .as_ref()
        .map(|dir| Arc::new(ResponseCache::new(dir)));
    let client = Arc::new(TeacherClient::new(ClientConfig {
        base_url: base_url.to_string(),
        model: model.to_string(),
        token,
        timeout_secs: TIMEOUT_SECONDS,
        max_prompts_per_minute: MAX_PROMPTS_PER_MINUTE,
        retry: default_retry_config(),
    })?);
    let sampling = Sampling {
        seed: EVAL_SEED,
        temperature: EVAL_TEMPERATURE,
        top_p: EVAL_TOP_P,
        max_tokens: EVAL_MAX_TOKENS,
        repeat_penalty: EVAL_REPEAT_PENALTY,
    };
    let concurrency = options.concurrency.max(1);
    let cases: Vec<Case> = suite.cases.iter().take(selected).cloned().collect();

    let mut outcomes: Vec<Option<CaseOutcome>> = (0..cases.len()).map(|_| None).collect();
    let mut next = 0usize;
    let mut in_flight = 0usize;
    let mut set = tokio::task::JoinSet::new();
    loop {
        while in_flight < concurrency && next < cases.len() && !client.is_dead() {
            let index = next;
            next += 1;
            let client = Arc::clone(&client);
            let cache = cache.clone();
            let offline = options.offline;
            let system = suite.system.clone();
            let forbids = suite.global_forbid.clone();
            let case = cases[index].clone();
            set.spawn(async move {
                let outcome = run_case(
                    &client,
                    cache.as_deref(),
                    offline,
                    &system,
                    &forbids,
                    &case,
                    &sampling,
                )
                .await;
                (index, outcome)
            });
            in_flight += 1;
        }
        if in_flight == 0 {
            break;
        }
        match set.join_next().await {
            Some(Ok((index, outcome))) => {
                in_flight -= 1;
                outcomes[index] = Some(outcome?);
            }
            Some(Err(error)) => bail!("eval worker failed: {error}"),
            None => break,
        }
    }

    let mut results = Vec::new();
    let mut served_model: Option<String> = None;
    for outcome in outcomes.into_iter().flatten() {
        if served_model.is_none() {
            served_model = outcome.served_model.clone();
        }
        results.push(outcome.result);
    }

    let points: u32 = results
        .iter()
        .zip(cases.iter())
        .filter(|(result, _)| result.pass)
        .map(|(_, case)| case.weight)
        .sum();
    let max_points: u32 = cases.iter().map(|case| case.weight).sum();
    let pass = results.iter().filter(|result| result.pass).count();
    let fail = results.len() - pass;

    let mut by_check: BTreeMap<String, usize> = BTreeMap::new();
    for result in &results {
        for check in &result.checks {
            if !check.pass {
                *by_check.entry(check.kind.clone()).or_insert(0) += 1;
            }
        }
    }

    let tps: Vec<f64> = results
        .iter()
        .filter_map(|result| result.tokens_per_second)
        .collect();
    let cache_hits = results.iter().filter(|result| result.from_cache).count();
    let totals = Totals {
        pass,
        fail,
        by_check,
        tokens_per_second: TpsStats {
            mean: mean(&tps),
            p50: p50(&tps),
        },
        requests: client.requests(),
        cache_hits,
    };

    Ok(Report {
        suite: suite.suite.clone(),
        model: model.to_string(),
        served_model: served_model.unwrap_or_else(|| model.to_string()),
        cases: results.len(),
        points,
        max_points,
        results,
        totals,
    })
}

/// The exact user message sent for a case: the suite's system prompt, a blank
/// line, then the case prompt. The cache key is computed over this string, so
/// the helper is shared with the tests that pre-populate a cache.
fn prompt_for(system: &str, case: &Case) -> String {
    if system.trim().is_empty() {
        case.prompt.clone()
    } else {
        format!("{}\n\n{}", system.trim_end(), case.prompt)
    }
}

/// The cache key for one case, over exactly the inputs of the request.
fn eval_cache_key(base_url: &str, model: &str, prompt: &str, sampling: &Sampling) -> String {
    cache_key(&CacheKeyInputs {
        base_url,
        model,
        seed: sampling.seed,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        max_tokens: sampling.max_tokens,
        repeat_penalty: sampling.repeat_penalty,
        prompt,
    })
}

async fn run_case(
    client: &TeacherClient,
    cache: Option<&ResponseCache>,
    offline: bool,
    system: &str,
    forbids: &[GlobalForbid],
    case: &Case,
    sampling: &Sampling,
) -> Result<CaseOutcome> {
    // `TeacherClient` sends one user message. The suite's system prompt is
    // sent ahead of the case prompt in that message; the transport stays the
    // generator's, not a second HTTP path.
    let prompt = prompt_for(system, case);
    let started = Instant::now();
    let (response, from_cache) = match cache {
        Some(cache) => {
            let key = eval_cache_key(client.base_url(), client.model(), &prompt, sampling);
            match cache.get(&key).with_context(|| {
                format!("eval case `{}`: cannot read cache entry {key}", case.id)
            })? {
                Some(response) => (Ok(response), true),
                None if offline => bail!(
                    "eval case `{}` is not in the cache at {} and --offline was given; no \
                     request was made",
                    case.id,
                    cache.dir().display()
                ),
                None => {
                    let response = client.complete(&prompt, sampling).await;
                    if let Ok(response) = &response {
                        if let Err(error) = cache.put(&key, response) {
                            eprintln!(
                                "warning: cache write failed for case `{}`: {error}",
                                case.id
                            );
                        }
                    }
                    (response, false)
                }
            }
        }
        None => (client.complete(&prompt, sampling).await, false),
    };
    let latency_ms = started.elapsed().as_millis() as u64;

    match response {
        Ok(response) => {
            let (checks, pass) = judge(case, forbids, &response);
            let completion_tokens = completion_tokens(&response);
            Ok(CaseOutcome {
                result: CaseResult {
                    id: case.id.clone(),
                    pass,
                    checks,
                    latency_ms,
                    completion_tokens,
                    tokens_per_second: response.predicted_per_second,
                    content: response.content.clone(),
                    from_cache,
                },
                served_model: response.model.clone(),
            })
        }
        Err(error) => Ok(CaseOutcome {
            result: CaseResult {
                id: case.id.clone(),
                pass: false,
                checks: vec![CheckResult {
                    kind: "request".to_string(),
                    pass: false,
                    detail: error.to_string(),
                }],
                latency_ms,
                completion_tokens: 0,
                tokens_per_second: None,
                content: String::new(),
                from_cache,
            },
            served_model: None,
        }),
    }
}

/// Apply the three implicit rules, every global forbid and every case check.
fn judge(
    case: &Case,
    forbids: &[GlobalForbid],
    response: &CachedResponse,
) -> (Vec<CheckResult>, bool) {
    let text = response.content.as_str();
    let trimmed = text.trim();
    let mut checks = Vec::new();

    checks.push(CheckResult {
        kind: "implicit_non_empty".to_string(),
        pass: !trimmed.is_empty(),
        detail: if trimmed.is_empty() {
            "the answer is empty".to_string()
        } else {
            "the answer is not empty".to_string()
        },
    });

    let truncated = response.finish_reason.as_deref() == Some("length");
    checks.push(CheckResult {
        kind: "implicit_not_truncated".to_string(),
        pass: !truncated,
        detail: if truncated {
            "finish_reason is `length`, so the answer was cut off".to_string()
        } else {
            format!(
                "finish_reason is `{}`",
                response.finish_reason.as_deref().unwrap_or("absent")
            )
        },
    });

    let reasoning_tokens = response.reasoning_tokens.unwrap_or(0);
    let reasoning_only = trimmed.is_empty() && reasoning_tokens > 0;
    checks.push(CheckResult {
        kind: "implicit_not_reasoning_only".to_string(),
        pass: !reasoning_only,
        detail: if reasoning_only {
            format!("the answer has empty content and {reasoning_tokens} reasoning tokens only")
        } else if reasoning_tokens > 0 {
            format!("the answer has content and {reasoning_tokens} reasoning tokens")
        } else {
            "no reasoning tokens reported".to_string()
        },
    });

    for forbid in forbids {
        if forbid.regex.is_match(text) {
            checks.push(CheckResult {
                kind: "forbid".to_string(),
                pass: false,
                detail: format!("global_forbid `{}`: {}", forbid.why, forbid.regex),
            });
        }
    }

    for check in &case.checks {
        checks.push(evaluate_check(check, text));
    }

    let pass = checks.iter().all(|check| check.pass);
    (checks, pass)
}

fn evaluate_check(check: &Check, text: &str) -> CheckResult {
    let kind = check.kind().to_string();
    let (pass, detail) = match check {
        Check::Match { regex, min } => {
            let count = regex.find_iter(text).count();
            (
                count >= *min,
                format!("matched {count} time(s), needs at least {min}"),
            )
        }
        Check::Forbid { regex } => {
            let count = regex.find_iter(text).count();
            (
                count == 0,
                if count == 0 {
                    "no forbidden match".to_string()
                } else {
                    format!("forbidden pattern matched {count} time(s)")
                },
            )
        }
        Check::ContainsAny { values } => {
            let found: Vec<&str> = values
                .iter()
                .map(String::as_str)
                .filter(|value| text.contains(value))
                .collect();
            if found.is_empty() {
                (false, format!("none of {values:?} appears in the answer"))
            } else {
                (true, format!("found {found:?}"))
            }
        }
        Check::Sentences { min, max } => {
            let count = sentences(text).len();
            (
                count >= *min && count <= *max,
                format!("{count} sentence(s), allowed {min}..={max}"),
            )
        }
        Check::Words { min, max } => {
            let count = word_count(text);
            (
                count >= *min && count <= *max,
                format!("{count} word(s), allowed {min}..={max}"),
            )
        }
        Check::WordsPerSentence { max } => {
            let counts: Vec<usize> = sentences(text).iter().map(|s| word_count(s)).collect();
            let longest = counts.iter().copied().max().unwrap_or(0);
            (
                longest <= *max,
                format!("longest sentence has {longest} word(s), allowed at most {max}"),
            )
        }
        Check::Json { required_keys } => match parse_object(text) {
            Err(error) => (false, error),
            Ok(object) => {
                let actual: BTreeSet<&str> = object.keys().map(String::as_str).collect();
                let expected: BTreeSet<&str> = required_keys.iter().map(String::as_str).collect();
                if actual == expected {
                    (true, format!("object keys are exactly {required_keys:?}"))
                } else {
                    (
                        false,
                        format!("object keys are {actual:?}, expected exactly {expected:?}"),
                    )
                }
            }
        },
        Check::JsonFenced { required_keys } => {
            let (fenced, body) = match strip_one_fence(text) {
                Some(inner) => (true, inner),
                None => (false, text.trim()),
            };
            let envelope = if fenced {
                "fenced: true"
            } else {
                "fenced: false"
            };
            match parse_object(body) {
                Err(error) => (false, format!("{envelope}; {error}")),
                Ok(object) => {
                    let actual: BTreeSet<&str> = object.keys().map(String::as_str).collect();
                    let expected: BTreeSet<&str> =
                        required_keys.iter().map(String::as_str).collect();
                    if actual == expected {
                        (
                            true,
                            format!("{envelope}; object keys are exactly {required_keys:?}"),
                        )
                    } else {
                        (
                            false,
                            format!(
                                "{envelope}; object keys are {actual:?}, expected exactly \
                                 {expected:?}"
                            ),
                        )
                    }
                }
            }
        }
        Check::JsonTool { allow } => match parse_object_through_fence(text) {
            Err(error) => (false, error),
            Ok((object, unwrapped)) => {
                let note = unwrapped_note(unwrapped);
                match object.get("tool").and_then(Value::as_str) {
                    Some(tool) if allow.iter().any(|allowed| allowed == tool) => {
                        (true, format!("tool `{tool}` is allowed{note}"))
                    }
                    Some(tool) => (false, format!("tool `{tool}` is not in {allow:?}{note}")),
                    None => (false, format!("the object has no string `tool`{note}")),
                }
            }
        },
        Check::JsonArgumentAny { values } => match parse_object_through_fence(text) {
            Err(error) => (false, error),
            Ok((object, unwrapped)) => {
                let note = unwrapped_note(unwrapped);
                match object.get("arguments") {
                    None => (false, format!("the object has no `arguments`{note}")),
                    Some(arguments) => {
                        let serialised = serde_json::to_string(arguments).unwrap_or_default();
                        let found: Vec<&str> = values
                            .iter()
                            .map(String::as_str)
                            .filter(|value| serialised.contains(value))
                            .collect();
                        if found.is_empty() {
                            (
                                false,
                                format!(
                                    "`arguments` {serialised} contains none of {values:?}{note}"
                                ),
                            )
                        } else {
                            (true, format!("`arguments` contains {found:?}{note}"))
                        }
                    }
                }
            }
        },
        Check::JsonArgumentsObject => match parse_object_through_fence(text) {
            Err(error) => (false, error),
            Ok((object, unwrapped)) => {
                let note = unwrapped_note(unwrapped);
                match object.get("arguments") {
                    Some(Value::Object(_)) => {
                        (true, format!("`arguments` is an object{note}"))
                    }
                    Some(other) => (
                        false,
                        format!(
                            "`arguments` is {}, not an object{note}",
                            json_type_name(other)
                        ),
                    ),
                    None => (false, format!("the object has no `arguments`{note}")),
                }
            }
        },
    };
    CheckResult { kind, pass, detail }
}

/// Remove at most one leading fenced block.
///
/// The accepted openers are a line that is exactly ``` or ```json at the start
/// of the trimmed answer, and the matching ``` must be the last thing in it.
/// Text before the opening fence or after the closing fence means no fence is
/// removed: a block quoted inside prose is not the answer's envelope.
fn strip_one_fence(text: &str) -> Option<&str> {
    let trimmed = text.trim();
    let after = trimmed.strip_prefix("```")?;
    let after = after.strip_prefix("json").unwrap_or(after);
    let line_end = after.find('\n')?;
    if !after[..line_end].trim().is_empty() {
        return None;
    }
    let body = after[line_end + 1..].trim_end();
    body.strip_suffix("```")
}

/// Parse one JSON object from the answer, seeing through one fence.
///
/// The structural checks (`json_tool`, `json_argument_any`,
/// `json_arguments_object`) use this so a correct call inside a ```` ```json ````
/// block is judged on its body. A bare answer parses exactly as before. A fence
/// with prose before or after it is not stripped, so such an answer still fails.
///
/// The flag reports whether a fence was removed; the caller states that in the
/// detail so a reader can tell which path was taken. `Check::Json` deliberately
/// does not use this: it keeps demanding bare JSON, which is what makes a fenced
/// answer show `json` failed and `json_fenced` passed.
fn parse_object_through_fence(
    text: &str,
) -> std::result::Result<(serde_json::Map<String, Value>, bool), String> {
    match strip_one_fence(text) {
        Some(body) => parse_object(body).map(|object| (object, true)),
        None => parse_object(text).map(|object| (object, false)),
    }
}

fn unwrapped_note(unwrapped: bool) -> &'static str {
    if unwrapped {
        " (unwrapped one fence)"
    } else {
        ""
    }
}

fn parse_object(text: &str) -> std::result::Result<serde_json::Map<String, Value>, String> {
    match serde_json::from_str::<Value>(text.trim()) {
        Ok(Value::Object(object)) => Ok(object),
        Ok(other) => Err(format!(
            "the answer is {}, not one JSON object",
            json_type_name(&other)
        )),
        Err(error) => Err(format!("the answer is not valid JSON: {error}")),
    }
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

fn completion_tokens(response: &CachedResponse) -> u64 {
    response
        .usage
        .as_ref()
        .and_then(|usage| usage.get("completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0)
}

fn mean(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        None
    } else {
        Some(values.iter().sum::<f64>() / values.len() as f64)
    }
}

/// Median of the sample. An even count returns the lower of the two middle
/// values, not their average; the README's p50 is a reported sample, so it is
/// always a value that actually occurred.
fn p50(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(sorted[(sorted.len() - 1) / 2])
}

/// One-line summary for the CLI.
pub fn describe(report: &Report) -> String {
    let mut text = format!(
        "eval {}: {}/{} points on {} (served {}) — {} passed, {} failed",
        report.suite,
        report.points,
        report.max_points,
        report.model,
        report.served_model,
        report.totals.pass,
        report.totals.fail
    );
    for (kind, count) in &report.totals.by_check {
        text.push_str(&format!("\n  {kind}: {count} failing"));
    }
    text.push_str(&format!(
        "\n  {} cache hit(s), {} request(s) issued",
        report.totals.cache_hits, report.totals.requests
    ));
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;

    const FIXTURE_SUITE: &str = include_str!("testdata/eval-suite.json");
    const FIXTURE_UNKNOWN: &str = include_str!("testdata/eval-unknown-kind.json");

    #[test]
    fn eval_suite_parses_the_shipped_shape() {
        let suite = parse_suite(FIXTURE_SUITE).expect("fixture suite parses");
        assert_eq!(suite.suite, "eval-fixture");
        assert_eq!(suite.version, 1);
        assert_eq!(suite.cases.len(), 2);
        assert_eq!(suite.scale.max_points, 2);
        assert_eq!(suite.global_forbid.len(), 1);
        assert_eq!(suite.cases[0].id, "capital");
        assert_eq!(suite.cases[0].weight, 1);
        assert_eq!(suite.cases[0].checks.len(), 3);
        assert_eq!(suite.cases[0].checks[0].kind(), "match");
        assert_eq!(suite.cases[1].checks[0].kind(), "forbid");
    }

    #[test]
    fn eval_unknown_check_kind_is_an_error() {
        let error = parse_suite(FIXTURE_UNKNOWN).expect_err("unknown kind must fail");
        let message = error.to_string();
        assert!(
            message.contains("spelling"),
            "the error must name the kind: {message}"
        );
        assert!(
            message.contains("broken_case"),
            "the error must name the case: {message}"
        );
    }

    #[test]
    fn sentences_split_without_lookaround() {
        assert_eq!(sentences("One. Two! Three?").len(), 3);
        // German abbreviations split; a suite may not rely on them.
        assert_eq!(sentences("z. B. das ist so.").len(), 3);
        assert_eq!(sentences("Kein Satzende").len(), 1);
        assert!(sentences("   ").is_empty());
    }

    #[tokio::test]
    async fn eval_length_truncated_answer_fails() {
        let server = MockServer::start(vec![response_body(
            "Ein abgeschnittener Satz",
            "length",
            None,
            Some(12.0),
        )]);
        let suite = parse_suite(FIXTURE_SUITE).expect("suite");
        let options = test_options(&server.base_url);
        let report = evaluate(
            &suite,
            &server.base_url,
            "test-model",
            Some("test-token".to_string()),
            &options,
            1,
        )
        .await
        .expect("eval run");

        let result = &report.results[0];
        assert!(!result.pass, "a `length` answer must fail");
        assert!(result
            .checks
            .iter()
            .any(|check| check.kind == "implicit_not_truncated" && !check.pass));
        assert!(report
            .totals
            .by_check
            .contains_key("implicit_not_truncated"));
        drop(server);
    }

    #[tokio::test]
    async fn eval_reasoning_only_answer_fails() {
        let server = MockServer::start(vec![response_body("", "stop", Some(37), Some(9.0))]);
        let suite = parse_suite(FIXTURE_SUITE).expect("suite");
        let options = test_options(&server.base_url);
        let report = evaluate(
            &suite,
            &server.base_url,
            "test-model",
            Some("test-token".to_string()),
            &options,
            1,
        )
        .await
        .expect("eval run");

        let result = &report.results[0];
        assert!(!result.pass, "a reasoning-only answer must fail");
        let reasoning = result
            .checks
            .iter()
            .find(|check| check.kind == "implicit_not_reasoning_only")
            .expect("reasoning check is recorded");
        assert!(!reasoning.pass);
        assert!(reasoning.detail.contains("37"));
        assert!(report.totals.by_check.contains_key("implicit_non_empty"));
        drop(server);
    }

    #[tokio::test]
    async fn eval_report_shape_and_totals() {
        // Case 1 passes; case 2 contains the forbidden word and fails.
        let server = MockServer::start(vec![
            response_body(
                "Paris ist die Hauptstadt von Frankreich.",
                "stop",
                None,
                Some(10.0),
            ),
            response_body("Paris ist verboten.", "stop", None, Some(20.0)),
        ]);
        let suite = parse_suite(FIXTURE_SUITE).expect("suite");
        let options = test_options(&server.base_url);
        let dir = unique_dir("shape");
        let out = dir.join("report.json");
        std::fs::create_dir_all(&dir).expect("dir");

        let report = evaluate(
            &suite,
            &server.base_url,
            "test-model",
            Some("test-token".to_string()),
            &options,
            suite.cases.len(),
        )
        .await
        .expect("eval run");
        write_report(&report, &out).expect("write report");

        assert_eq!(report.cases, 2);
        assert_eq!(report.points, 1);
        assert_eq!(report.max_points, 2);
        assert_eq!(report.totals.pass, 1);
        assert_eq!(report.totals.fail, 1);
        assert_eq!(report.totals.by_check.get("forbid"), Some(&1));
        // p50 of [10.0, 20.0] is the lower middle value, 10.0, not the mean.
        assert_eq!(report.totals.tokens_per_second.p50, Some(10.0));
        assert_eq!(report.totals.tokens_per_second.mean, Some(15.0));
        assert_eq!(report.served_model, "fixture-model");
        assert_eq!(report.results[0].tokens_per_second, Some(10.0));
        assert_eq!(report.results[0].completion_tokens, 5);

        let written: Value =
            serde_json::from_str(&std::fs::read_to_string(&out).expect("read report"))
                .expect("report JSON");
        for key in [
            "suite",
            "model",
            "served_model",
            "cases",
            "points",
            "max_points",
            "results",
            "totals",
        ] {
            assert!(written.get(key).is_some(), "report is missing {key}");
        }
        assert!(written["results"][0].get("latency_ms").is_some());
        assert!(written["results"][1]["pass"] == false);
        assert!(written["totals"]["by_check"]["forbid"] == 1);
        assert!(written["totals"]["tokens_per_second"]["p50"] == 10.0);

        drop(server);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn eval_json_fenced_accepts_a_fenced_object() {
        let check = Check::JsonFenced {
            required_keys: vec!["tool".to_string(), "arguments".to_string()],
        };
        let body = "{\"tool\":\"read_file\",\"arguments\":{\"path\":\"src/main.rs\"}}";
        for answer in [format!("```json\n{body}\n```"), format!("```\n{body}\n```")] {
            let result = evaluate_check(&check, &answer);
            assert!(result.pass, "a fenced object must pass: {answer}");
            assert!(
                result.detail.contains("fenced: true"),
                "the detail must name the envelope: {}",
                result.detail
            );
            assert!(
                result.detail.contains("keys are exactly"),
                "the detail must state whether the keys matched: {}",
                result.detail
            );
        }

        // At most one fence means a bare object is also accepted, and the
        // detail then says so.
        let unfenced = evaluate_check(&check, body);
        assert!(unfenced.pass, "an unfenced object must pass");
        assert!(
            unfenced.detail.contains("fenced: false"),
            "the detail must distinguish the envelope: {}",
            unfenced.detail
        );
    }

    #[test]
    fn eval_json_fenced_rejects_prose_around_a_fence() {
        let check = Check::JsonFenced {
            required_keys: vec!["tool".to_string(), "arguments".to_string()],
        };
        let body = "{\"tool\":\"read_file\",\"arguments\":{\"path\":\"src/main.rs\"}}";
        for answer in [
            // Text before the opening fence.
            format!("Here is the call:\n```json\n{body}\n```"),
            // Text after the closing fence.
            format!("```json\n{body}\n```\nHope that helps."),
            // Text after the closing fence on the same line.
            format!("```json\n{body}\n``` and that is all"),
        ] {
            let result = evaluate_check(&check, &answer);
            assert!(!result.pass, "prose around a fence must fail: {answer}");
            assert!(
                result.detail.contains("fenced: false"),
                "no fence is stripped when prose surrounds it: {}",
                result.detail
            );
        }
    }

    #[test]
    fn eval_json_fenced_still_requires_the_keys() {
        let check = Check::JsonFenced {
            required_keys: vec!["tool".to_string(), "arguments".to_string()],
        };
        let result = evaluate_check(
            &check,
            "```json\n{\"tool\":\"read_file\",\"args\":{\"path\":\"src/main.rs\"}}\n```",
        );
        assert!(!result.pass, "a wrong key set must fail");
        assert!(
            result.detail.contains("fenced: true"),
            "the envelope is still reported: {}",
            result.detail
        );
        assert!(
            result.detail.contains("expected exactly"),
            "the detail must state the expected keys: {}",
            result.detail
        );
    }

    /// The three structural checks, configured for the fixture call below.
    fn structural_checks() -> Vec<Check> {
        vec![
            Check::JsonTool {
                allow: vec!["read_file".to_string()],
            },
            Check::JsonArgumentAny {
                values: vec!["src/main.rs".to_string()],
            },
            Check::JsonArgumentsObject,
        ]
    }

    const STRUCTURAL_BODY: &str = r#"{"tool":"read_file","arguments":{"path":"src/main.rs"}}"#;

    #[test]
    fn structural_checks_accept_a_fenced_object() {
        for answer in [
            format!("```json\n{STRUCTURAL_BODY}\n```"),
            format!("```\n{STRUCTURAL_BODY}\n```"),
        ] {
            for check in structural_checks() {
                let result = evaluate_check(&check, &answer);
                assert!(
                    result.pass,
                    "{} must see through one fence: {}",
                    check.kind(),
                    result.detail
                );
                assert!(
                    result.detail.contains("(unwrapped one fence)"),
                    "{} must say it unwrapped the fence: {}",
                    check.kind(),
                    result.detail
                );
            }
        }
    }

    #[test]
    fn json_stays_strict_beside_them() {
        let answer = format!("```json\n{STRUCTURAL_BODY}\n```");

        let strict = evaluate_check(
            &Check::Json {
                required_keys: vec!["tool".to_string(), "arguments".to_string()],
            },
            &answer,
        );
        assert!(!strict.pass, "`json` must still demand bare JSON");
        assert!(
            strict.detail.contains("not valid JSON"),
            "`json` reports the raw answer as unparsable: {}",
            strict.detail
        );

        let fenced = evaluate_check(
            &Check::JsonFenced {
                required_keys: vec!["tool".to_string(), "arguments".to_string()],
            },
            &answer,
        );
        assert!(fenced.pass, "`json_fenced` must pass: {}", fenced.detail);
        assert!(
            fenced.detail.contains("fenced: true"),
            "`json_fenced` names the envelope: {}",
            fenced.detail
        );

        for check in structural_checks() {
            let result = evaluate_check(&check, &answer);
            assert!(
                result.pass,
                "{} must pass beside a strict `json`: {}",
                check.kind(),
                result.detail
            );
        }
    }

    #[test]
    fn a_fence_with_surrounding_prose_is_not_unwrapped() {
        for answer in [
            // Text before the opening fence.
            format!("Here is the call:\n```json\n{STRUCTURAL_BODY}\n```"),
            // Text after the closing fence.
            format!("```json\n{STRUCTURAL_BODY}\n```\nHope that helps."),
            // Text after the closing fence on the same line.
            format!("```json\n{STRUCTURAL_BODY}\n``` and that is all"),
        ] {
            for check in structural_checks() {
                let result = evaluate_check(&check, &answer);
                assert!(
                    !result.pass,
                    "{} must not unwrap a fence quoted in prose: {}",
                    check.kind(),
                    result.detail
                );
                assert!(
                    !result.detail.contains("unwrapped"),
                    "{} must not claim an unwrap: {}",
                    check.kind(),
                    result.detail
                );
            }
        }
    }

    #[test]
    fn a_bare_object_behaves_as_before() {
        let expected = [
            ("json_tool", "tool `read_file` is allowed"),
            (
                "json_argument_any",
                "`arguments` contains [\"src/main.rs\"]",
            ),
            ("json_arguments_object", "`arguments` is an object"),
        ];
        for (check, (kind, detail)) in structural_checks().into_iter().zip(expected) {
            let result = evaluate_check(&check, STRUCTURAL_BODY);
            assert!(result.pass, "{kind} must pass on a bare object");
            assert_eq!(result.kind, kind);
            assert_eq!(result.detail, detail, "{kind} keeps its old detail");
            assert!(
                !result.detail.contains("unwrapped"),
                "{kind} must not mention an unwrap: {}",
                result.detail
            );
        }

        let strict = evaluate_check(
            &Check::Json {
                required_keys: vec!["tool".to_string(), "arguments".to_string()],
            },
            STRUCTURAL_BODY,
        );
        assert!(strict.pass, "a bare object still passes `json`");
        assert_eq!(
            strict.detail,
            "object keys are exactly [\"tool\", \"arguments\"]"
        );
    }

    #[tokio::test]
    async fn eval_json_fenced_counts_as_its_own_kind_in_by_check() {
        let suite = parse_suite(
            r#"{
                "suite": "fenced-fixture",
                "version": 1,
                "purpose": "One fenced answer scored by `json` and `json_fenced`.",
                "system": "",
                "global_forbid": [],
                "scale": {"max_points": 1, "rule": "one case"},
                "cases": [
                    {
                        "id": "fenced_call",
                        "weight": 1,
                        "prompt": "Emit one tool call.",
                        "checks": [
                            {"kind": "json", "required_keys": ["tool", "arguments"]},
                            {"kind": "json_fenced", "required_keys": ["tool", "arguments"]}
                        ]
                    }
                ]
            }"#,
        )
        .expect("suite");
        let answer =
            "```json\n{\"tool\":\"read_file\",\"arguments\":{\"path\":\"src/main.rs\"}}\n```";
        let server = MockServer::start(vec![response_body(answer, "stop", None, Some(10.0))]);
        let options = test_options(&server.base_url);
        let report = evaluate(
            &suite,
            &server.base_url,
            "test-model",
            Some("test-token".to_string()),
            &options,
            1,
        )
        .await
        .expect("eval run");

        let fenced = report.results[0]
            .checks
            .iter()
            .find(|check| check.kind == "json_fenced")
            .expect("`json_fenced` is recorded");
        assert!(fenced.pass, "the call itself is correct");
        assert!(
            fenced.detail.contains("fenced: true"),
            "the envelope is reported: {}",
            fenced.detail
        );
        assert_eq!(
            report.points, 0,
            "`json` still fails on the envelope, so the case still fails"
        );
        assert_eq!(
            report.totals.by_check.get("json"),
            Some(&1),
            "`json` must still fail on the envelope"
        );
        assert!(
            !report.totals.by_check.contains_key("json_fenced"),
            "`json_fenced` passed, so it must not appear in by_check"
        );
        drop(server);
    }

    #[tokio::test]
    async fn eval_scores_from_cache_without_a_request() {
        let server = MockServer::start(Vec::new());
        let suite = parse_suite(FIXTURE_SUITE).expect("suite");
        let dir = unique_dir("offline-hit");
        let cache = ResponseCache::new(&dir);
        seed_cache(
            &cache,
            &server.base_url,
            &suite,
            &[
                ("Paris ist die Hauptstadt von Frankreich.", Some(10.0)),
                ("Paris liegt in Frankreich.", Some(20.0)),
            ],
        );

        let options = cache_options(&server.base_url, &dir, true);
        let report = evaluate(
            &suite,
            &server.base_url,
            "test-model",
            Some("test-token".to_string()),
            &options,
            suite.cases.len(),
        )
        .await
        .expect("offline eval scores from the cache");

        assert_eq!(server.requests(), 0, "a cache hit must issue no request");
        assert!(report.results.iter().all(|result| result.from_cache));
        assert_eq!(report.totals.requests, 0);
        assert_eq!(report.totals.cache_hits, 2);
        assert_eq!(report.cases, 2);
        assert_eq!(report.points, 2);
        assert_eq!(report.max_points, 2);

        drop(server);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn eval_offline_miss_is_a_named_error() {
        let server = MockServer::start(Vec::new());
        let suite = parse_suite(FIXTURE_SUITE).expect("suite");
        let dir = unique_dir("offline-miss");
        let cache = ResponseCache::new(&dir);
        // Only the first case is cached; the second must stop the run.
        seed_cache(
            &cache,
            &server.base_url,
            &suite,
            &[("Paris ist die Hauptstadt von Frankreich.", Some(10.0))],
        );

        let options = cache_options(&server.base_url, &dir, true);
        let error = evaluate(
            &suite,
            &server.base_url,
            "test-model",
            Some("test-token".to_string()),
            &options,
            suite.cases.len(),
        )
        .await
        .expect_err("an offline miss must fail");

        let message = error.to_string();
        assert!(
            message.contains("forbidden_word"),
            "the error must name the missing case: {message}"
        );
        assert_eq!(
            server.requests(),
            0,
            "an offline miss must not issue a request"
        );

        drop(server);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn eval_cache_miss_fetches_and_populates() {
        let server = MockServer::start(vec![
            response_body(
                "Paris ist die Hauptstadt von Frankreich.",
                "stop",
                None,
                Some(10.0),
            ),
            response_body("Paris liegt in Frankreich.", "stop", None, Some(20.0)),
        ]);
        let suite = parse_suite(FIXTURE_SUITE).expect("suite");
        let dir = unique_dir("cache-fill");

        let cold = cache_options(&server.base_url, &dir, false);
        let first = evaluate(
            &suite,
            &server.base_url,
            "test-model",
            Some("test-token".to_string()),
            &cold,
            suite.cases.len(),
        )
        .await
        .expect("cold eval fetches and caches");
        assert_eq!(server.requests(), 2);
        assert_eq!(first.totals.requests, 2);
        assert_eq!(first.totals.cache_hits, 0);
        assert!(first.results.iter().all(|result| !result.from_cache));

        // The second run is offline and warm: no request, two hits.
        let warm = cache_options(&server.base_url, &dir, true);
        let second = evaluate(
            &suite,
            &server.base_url,
            "test-model",
            Some("test-token".to_string()),
            &warm,
            suite.cases.len(),
        )
        .await
        .expect("warm offline eval scores from the cache");
        assert_eq!(
            server.requests(),
            2,
            "the warm run must not touch the server"
        );
        assert_eq!(second.totals.requests, 0);
        assert_eq!(second.totals.cache_hits, 2);
        assert!(second.results.iter().all(|result| result.from_cache));
        assert_eq!(second.points, 2);

        drop(server);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn eval_offline_with_concurrency_scores_without_requests() {
        let server = MockServer::start(Vec::new());
        let suite = parse_suite(FIXTURE_SUITE).expect("suite");
        let dir = unique_dir("offline-concurrent");
        let cache = ResponseCache::new(&dir);
        seed_cache(
            &cache,
            &server.base_url,
            &suite,
            &[
                ("Paris ist die Hauptstadt von Frankreich.", Some(10.0)),
                ("Paris liegt in Frankreich.", Some(20.0)),
            ],
        );

        let mut options = cache_options(&server.base_url, &dir, true);
        options.concurrency = 2;
        let report = evaluate(
            &suite,
            &server.base_url,
            "test-model",
            Some("test-token".to_string()),
            &options,
            suite.cases.len(),
        )
        .await
        .expect("an offline run with two workers scores from the cache");

        assert_eq!(
            server.requests(),
            0,
            "an offline run must issue no request, whatever the concurrency"
        );
        assert_eq!(report.cases, 2, "both cases are scored");
        assert_eq!(report.totals.requests, 0);
        assert_eq!(report.totals.cache_hits, 2);
        assert!(
            report.results.iter().all(|result| result.from_cache),
            "every case must be marked as a cache hit"
        );
        assert_eq!(report.points, 2, "both cached answers pass");

        drop(server);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two workers on an empty cache, with the server holding the first request
    /// until the second arrives, then answering both at the same instant. That
    /// makes the two cache writes overlap, so a shared or mishandled temporary
    /// file would be visible afterwards.
    #[tokio::test]
    async fn eval_concurrent_misses_do_not_corrupt_the_cache() {
        let server = GateServer::start();
        let suite = parse_suite(
            r#"{
                "suite": "concurrent-fixture",
                "version": 1,
                "purpose": "Two cases fetched at once on an empty cache.",
                "system": "",
                "global_forbid": [],
                "scale": {"max_points": 2, "rule": "one point per case"},
                "cases": [
                    {"id": "first", "weight": 1, "prompt": "First question.", "checks": []},
                    {"id": "second", "weight": 1, "prompt": "Second question.", "checks": []}
                ]
            }"#,
        )
        .expect("suite");
        let dir = unique_dir("concurrent-misses");

        let mut options = cache_options(&server.base_url, &dir, false);
        options.concurrency = 2;
        let report = evaluate(
            &suite,
            &server.base_url,
            "test-model",
            Some("test-token".to_string()),
            &options,
            suite.cases.len(),
        )
        .await
        .expect("a two-worker cold run fetches and caches");

        assert_eq!(server.requests(), 2, "each case was a cache miss");
        assert_eq!(report.cases, 2);
        assert_eq!(report.totals.requests, 2);
        assert_eq!(report.totals.cache_hits, 0);
        assert!(report.results.iter().all(|result| !result.from_cache));

        // Every file must parse, and the answer inside it must be the answer
        // for this file's own key, rebuilt from that case's prompt.
        let sampling = eval_sampling();
        let mut expected_files = Vec::new();
        for case in &suite.cases {
            let prompt = prompt_for(&suite.system, case);
            let key = eval_cache_key(&server.base_url, "test-model", &prompt, &sampling);
            let path = dir.join(format!("{key}.json"));
            let bytes = std::fs::read(&path)
                .unwrap_or_else(|error| panic!("cache file for `{}`: {error}", case.id));
            let entry: CachedResponse = serde_json::from_slice(&bytes).unwrap_or_else(|error| {
                panic!("cache file for `{}` does not parse: {error}", case.id)
            });
            assert_eq!(
                entry.content,
                format!("answer for {prompt}"),
                "the entry under key {key} must be the answer for its own prompt"
            );
            expected_files.push(path);
        }

        let entries: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("read cache dir")
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .collect();
        assert_eq!(
            entries.len(),
            expected_files.len(),
            "the cache holds one file per case and no temporary files: {entries:?}"
        );
        for path in &expected_files {
            assert!(
                entries.contains(path),
                "missing cache file {}",
                path.display()
            );
        }

        drop(server);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn eval_report_counts_cache_hits_and_requests() {
        // Case 1 is cached; case 2 is fetched.
        let server = MockServer::start(vec![response_body(
            "Paris liegt in Frankreich.",
            "stop",
            None,
            Some(20.0),
        )]);
        let suite = parse_suite(FIXTURE_SUITE).expect("suite");
        let dir = unique_dir("mixed");
        let cache = ResponseCache::new(&dir);
        seed_cache(
            &cache,
            &server.base_url,
            &suite,
            &[("Paris ist die Hauptstadt von Frankreich.", Some(10.0))],
        );

        let options = cache_options(&server.base_url, &dir, false);
        let report = evaluate(
            &suite,
            &server.base_url,
            "test-model",
            Some("test-token".to_string()),
            &options,
            suite.cases.len(),
        )
        .await
        .expect("mixed run");

        assert_eq!(server.requests(), 1, "one case was a miss");
        assert_eq!(report.totals.requests, 1);
        assert_eq!(report.totals.cache_hits, 1);
        assert!(report.results[0].from_cache);
        assert!(!report.results[1].from_cache);

        let out = dir.join("report.json");
        write_report(&report, &out).expect("write report");
        let written: Value =
            serde_json::from_str(&std::fs::read_to_string(&out).expect("read report"))
                .expect("report JSON");
        assert_eq!(written["results"][0]["from_cache"], true);
        assert_eq!(written["results"][1]["from_cache"], false);
        assert_eq!(written["totals"]["requests"], 1);
        assert_eq!(written["totals"]["cache_hits"], 1);
        // The fields an older report already had are still there.
        for key in [
            "suite",
            "model",
            "served_model",
            "cases",
            "points",
            "max_points",
            "results",
            "totals",
        ] {
            assert!(written.get(key).is_some(), "report is missing {key}");
        }

        drop(server);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn eval_offline_without_cache_is_a_usage_error() {
        let suite = parse_suite(FIXTURE_SUITE).expect("suite");
        let options = EvalOptions {
            offline: true,
            ..test_options("http://127.0.0.1:1")
        };
        let error = evaluate(
            &suite,
            "http://127.0.0.1:1",
            "test-model",
            Some("test-token".to_string()),
            &options,
            suite.cases.len(),
        )
        .await
        .expect_err("--offline without --cache must be refused");
        assert!(
            error.to_string().contains("--cache"),
            "the usage error must name --cache: {}",
            error
        );
    }

    fn eval_sampling() -> Sampling {
        Sampling {
            seed: EVAL_SEED,
            temperature: EVAL_TEMPERATURE,
            top_p: EVAL_TOP_P,
            max_tokens: EVAL_MAX_TOKENS,
            repeat_penalty: EVAL_REPEAT_PENALTY,
        }
    }

    fn cache_options(base_url: &str, cache: &Path, offline: bool) -> EvalOptions {
        EvalOptions {
            cache: Some(cache.to_path_buf()),
            offline,
            ..test_options(base_url)
        }
    }

    /// Pre-populate the cache with one answer per case, keyed exactly as the
    /// runner keys a request.
    fn seed_cache(
        cache: &ResponseCache,
        base_url: &str,
        suite: &Suite,
        answers: &[(&str, Option<f64>)],
    ) {
        let sampling = eval_sampling();
        for (case, (content, predicted_per_second)) in suite.cases.iter().zip(answers) {
            let prompt = prompt_for(&suite.system, case);
            let key = eval_cache_key(base_url, "test-model", &prompt, &sampling);
            cache
                .put(&key, &cached_response(content, *predicted_per_second))
                .expect("cache write");
        }
    }

    fn cached_response(content: &str, predicted_per_second: Option<f64>) -> CachedResponse {
        CachedResponse {
            content: content.to_string(),
            finish_reason: Some("stop".to_string()),
            usage: Some(serde_json::json!({
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15
            })),
            model: Some("fixture-model".to_string()),
            system_fingerprint: None,
            predicted_per_second,
            reasoning_tokens: None,
        }
    }

    fn test_options(base_url: &str) -> EvalOptions {
        EvalOptions {
            suite: PathBuf::from("unused.json"),
            base_url: Some(base_url.to_string()),
            model: Some("test-model".to_string()),
            token: Some("test-token".to_string()),
            concurrency: 1,
            limit: None,
            out: None,
            cache: None,
            offline: false,
        }
    }

    fn unique_dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "ferrisres-eval-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|value| value.as_nanos())
                .unwrap_or(0)
        ))
    }

    fn response_body(
        content: &str,
        finish_reason: &str,
        reasoning_tokens: Option<u64>,
        predicted_per_second: Option<f64>,
    ) -> String {
        let mut usage = serde_json::json!({
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15
        });
        if let Some(tokens) = reasoning_tokens {
            // The wire shape is `completion_tokens_details.reasoning_tokens`,
            // as a subset of `completion_tokens`; a top-level field is ignored
            // by the pinned client and would make this test prove nothing.
            usage["completion_tokens_details"] =
                serde_json::json!({"reasoning_tokens": tokens});
        }
        let mut body = serde_json::json!({
            "id": "chatcmpl-eval",
            "object": "chat.completion",
            "created": 1764547200,
            "model": "fixture-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason
            }],
            "usage": usage
        });
        if let Some(tps) = predicted_per_second {
            body["timings"] = serde_json::json!({"predicted_per_second": tps});
        }
        serde_json::to_string(&body).expect("response serializes")
    }

    /// A one-thread HTTP/1.1 server that replays `responses` in order.
    struct MockServer {
        base_url: String,
        requests: Arc<AtomicUsize>,
        stop: Arc<AtomicBool>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl MockServer {
        fn start(responses: Vec<String>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
            let addr = listener.local_addr().expect("mock server address");
            listener
                .set_nonblocking(true)
                .expect("non-blocking listener");
            let requests = Arc::new(AtomicUsize::new(0));
            let stop = Arc::new(AtomicBool::new(false));
            let counter = Arc::clone(&requests);
            let flag = Arc::clone(&stop);
            let handle = thread::spawn(move || {
                while !flag.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let index = counter.fetch_add(1, Ordering::SeqCst);
                            // The queue holds response *bodies*; the framing is
                            // added here so a test cannot send JSON as if it
                            // were an HTTP response, which the client rejects
                            // as a transport error rather than a scored answer.
                            let body = responses
                                .get(index)
                                .cloned()
                                .unwrap_or_else(|| "{}".to_string());
                            serve_once(stream, &http_response(&body));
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
            }
        }

        fn requests(&self) -> usize {
            self.requests.load(Ordering::SeqCst)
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

    fn serve_once(mut stream: std::net::TcpStream, response: &str) {
        let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
        let mut content_length = 0usize;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).is_err() || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
        if content_length > 0 {
            let mut body = vec![0u8; content_length];
            let _ = reader.read_exact(&mut body);
        }
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
    }

    /// A one-thread HTTP/1.1 server that holds a request until a second one
    /// arrives, then answers both at once.
    ///
    /// The point is a forced race: two eval workers finish together, so their
    /// cache writes overlap. Each answer is derived from the request's own
    /// prompt, so a cached entry can be checked against the key it sits under.
    struct GateServer {
        base_url: String,
        requests: Arc<AtomicUsize>,
        stop: Arc<AtomicBool>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl GateServer {
        fn start() -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind gate server");
            let addr = listener.local_addr().expect("gate server address");
            listener
                .set_nonblocking(true)
                .expect("non-blocking listener");
            let requests = Arc::new(AtomicUsize::new(0));
            let stop = Arc::new(AtomicBool::new(false));
            let counter = Arc::clone(&requests);
            let flag = Arc::clone(&stop);
            let handle = thread::spawn(move || {
                let mut pending: Vec<(std::net::TcpStream, String)> = Vec::new();
                let mut held_since: Option<Instant> = None;
                while !flag.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            counter.fetch_add(1, Ordering::SeqCst);
                            let prompt = request_prompt(&stream);
                            pending.push((stream, prompt));
                            held_since.get_or_insert_with(Instant::now);
                            if pending.len() >= 2 {
                                release_pending(&mut pending);
                                held_since = None;
                            }
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            // Never hold a lone request forever: a bug would
                            // otherwise turn into a client timeout, not a test
                            // failure. The client's own timeout is 180 seconds.
                            let expired = held_since
                                .map(|at| at.elapsed() > Duration::from_secs(2))
                                .unwrap_or(false);
                            if expired {
                                release_pending(&mut pending);
                                held_since = None;
                            }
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
            }
        }

        fn requests(&self) -> usize {
            self.requests.load(Ordering::SeqCst)
        }
    }

    impl Drop for GateServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    /// Answer every held request with text derived from its own prompt.
    fn release_pending(pending: &mut Vec<(std::net::TcpStream, String)>) {
        for (mut stream, prompt) in pending.drain(..) {
            let body = response_body(&format!("answer for {prompt}"), "stop", None, Some(10.0));
            let _ = stream.write_all(http_response(&body).as_bytes());
            let _ = stream.flush();
        }
    }

    /// Read one request and return its user message content.
    fn request_prompt(stream: &std::net::TcpStream) -> String {
        let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
        let mut content_length = 0usize;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).is_err() || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
        let mut body = vec![0u8; content_length];
        if reader.read_exact(&mut body).is_err() {
            return String::new();
        }
        serde_json::from_slice::<Value>(&body)
            .ok()
            .and_then(|value| value["messages"][0]["content"].as_str().map(str::to_string))
            .expect("the eval request carries one user message")
    }

    fn http_response(body: &str) -> String {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }
}
