//! Synthetic SFT and tool-trace generation through a hosted text endpoint.
//!
//! This module only produces SFT/tool-trace text records. It does not request
//! or produce teacher hidden states or KD logits; the distillation path is
//! untouched and remains fail-closed.

use crate::synthetic::client::{ApiMessage, CompletionRequest, HostedProvider};
use crate::synthetic::redact::{is_clean, redact_text, redact_value};
use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// What kind of training text the synthetic generator emits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenerateTask {
    Sft,
    ToolTrace,
}

impl GenerateTask {
    pub fn as_str(self) -> &'static str {
        match self {
            GenerateTask::Sft => "sft",
            GenerateTask::ToolTrace => "tool-trace",
        }
    }

    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "sft" => Ok(GenerateTask::Sft),
            "tool-trace" | "tool_trace" | "tool" => Ok(GenerateTask::ToolTrace),
            other => bail!(
                "synthetic_task_unknown: expected `sft` or `tool-trace`, got {:?}",
                other
            ),
        }
    }
}

/// Options for one generation run.
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    pub task: GenerateTask,
    /// Explicit licence string. Must not be empty/unknown/unspecified.
    pub licence: String,
    pub lang: String,
    pub split: String,
    pub seed: u64,
    pub limit: Option<usize>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    /// Fixed Unix timestamp for reproducible tests; otherwise the wall clock.
    pub timestamp: Option<u64>,
}

impl GenerateOptions {
    pub fn new(task: GenerateTask, licence: impl Into<String>) -> Self {
        Self {
            task,
            licence: licence.into(),
            lang: "en".to_string(),
            split: "train".to_string(),
            seed: 42,
            limit: None,
            max_tokens: Some(512),
            temperature: Some(0.7),
            timestamp: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct RecordRejection {
    pub line: u64,
    pub reason: String,
}

/// Summary of one generation run.
#[derive(Debug, Clone, Serialize)]
pub struct GenerateSummary {
    pub task: String,
    pub source: String,
    pub provider_class: String,
    pub model: String,
    pub licence: String,
    pub lang: String,
    pub split: String,
    pub output: String,
    pub generated: u64,
    pub rejected: u64,
    pub redactions: u64,
    pub rejections: Vec<RecordRejection>,
}

#[derive(Debug, Deserialize)]
struct RawSeed {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    instruction: Option<String>,
    #[serde(default)]
    input: Option<String>,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    tools: Option<Value>,
    #[serde(default)]
    tool_result: Option<Value>,
    #[serde(default)]
    tool_results: Option<Value>,
    #[serde(default)]
    messages: Option<Vec<ApiMessage>>,
    #[serde(default)]
    seed: Option<u64>,
}

struct PreparedSeed {
    prompt_id: String,
    seed: Option<u64>,
    messages: Vec<ApiMessage>,
    tools: Option<Value>,
    tool_result: Option<Value>,
    tool_results: Option<Value>,
    redactions: usize,
}

enum OneOutcome {
    Accepted { record: Value, redactions: usize },
    Rejected(String),
}

/// Validate and normalise generation options before any network request.
pub fn validate_options(options: &GenerateOptions) -> Result<()> {
    let licence = options.licence.trim();
    if licence.is_empty()
        || matches!(
            licence.to_ascii_lowercase().as_str(),
            "unknown" | "unspecified" | "none" | "tbd" | "?"
        )
    {
        bail!(
            "synthetic_licence_required: pass an explicit --licence that names the licence or terms for the generated records; empty/unknown/unspecified is refused"
        );
    }
    if options.lang.trim().is_empty() {
        bail!("synthetic_lang_required: --lang must not be empty");
    }
    if options.split.trim().is_empty() {
        bail!("synthetic_split_required: --split must not be empty");
    }
    if options.max_tokens == Some(0) {
        bail!("synthetic_max_tokens_invalid: max_tokens must be greater than zero");
    }
    if let Some(temperature) = options.temperature {
        if !temperature.is_finite() || temperature < 0.0 {
            bail!("synthetic_temperature_invalid: temperature must be finite and >= 0");
        }
    }
    Ok(())
}

/// Stream seeds from `input`, call the provider, and write generated JSONL
/// records to `output` atomically through a temporary sibling file.
pub fn generate_jsonl(
    provider: &HostedProvider,
    input: &Path,
    output: &Path,
    options: &GenerateOptions,
    overwrite: bool,
) -> Result<GenerateSummary> {
    validate_options(options)?;
    if output.exists() && !overwrite {
        bail!(
            "synthetic_output_exists: {} already exists (pass --overwrite to replace it)",
            output.display()
        );
    }

    let input_file = File::open(input).map_err(|e| {
        anyhow!(
            "synthetic_input_unreadable: cannot open {}: {}",
            input.display(),
            e.kind()
        )
    })?;

    let mut tmp_os = output.as_os_str().to_os_string();
    tmp_os.push(format!(".tmp.{}", std::process::id()));
    let tmp_path = PathBuf::from(tmp_os);

    let result = (|| -> Result<GenerateSummary> {
        let tmp_file = File::create(&tmp_path).map_err(|e| {
            anyhow!(
                "synthetic_output_unwritable: cannot create {}: {}",
                tmp_path.display(),
                e.kind()
            )
        })?;
        let mut writer = BufWriter::new(tmp_file);
        let reader = BufReader::new(input_file);
        let run_timestamp = options.timestamp.unwrap_or_else(current_unix_timestamp);
        let secrets = provider.redaction_secrets();

        let mut generated = 0u64;
        let mut rejected = 0u64;
        let mut redactions = 0u64;
        let mut rejections = Vec::new();
        let mut processed = 0usize;

        for (idx, line_result) in reader.lines().enumerate() {
            let line_no = idx as u64 + 1;
            let line = line_result.map_err(|e| {
                anyhow!("synthetic_input_unreadable: line {}: {}", line_no, e.kind())
            })?;
            if line.trim().is_empty() {
                continue;
            }
            if let Some(limit) = options.limit {
                if processed >= limit {
                    break;
                }
            }
            processed += 1;

            let seed = prepare_seed(&line, line_no, options, &secrets)?;
            redactions += seed.redactions as u64;
            let effective_seed = seed.seed.unwrap_or(options.seed);

            match generate_one(provider, options, &seed, effective_seed, run_timestamp)? {
                OneOutcome::Accepted {
                    record,
                    redactions: record_redactions,
                } => {
                    let line_json = serde_json::to_string(&record)
                        .map_err(|e| anyhow!("synthetic_record_serialize_failed: {e}"))?;
                    writer.write_all(line_json.as_bytes()).map_err(|e| {
                        anyhow!("synthetic_output_write_failed: {}: {}", output.display(), e)
                    })?;
                    writer.write_all(b"\n").map_err(|e| {
                        anyhow!("synthetic_output_write_failed: {}: {}", output.display(), e)
                    })?;
                    generated += 1;
                    redactions += record_redactions as u64;
                }
                OneOutcome::Rejected(reason) => {
                    rejected += 1;
                    tracing::warn!(
                        event = "synthetic_record_rejected",
                        line = line_no,
                        reason = %reason,
                        "synthetic record rejected"
                    );
                    rejections.push(RecordRejection {
                        line: line_no,
                        reason,
                    });
                }
            }
        }

        writer
            .flush()
            .map_err(|e| anyhow!("synthetic_output_write_failed: {}: {}", output.display(), e))?;
        drop(writer);
        fs::rename(&tmp_path, output).map_err(|e| {
            anyhow!(
                "synthetic_output_write_failed: cannot move {} to {}: {}",
                tmp_path.display(),
                output.display(),
                e
            )
        })?;

        Ok(GenerateSummary {
            task: options.task.as_str().to_string(),
            source: provider.source_id(),
            provider_class: provider.provider_class().to_string(),
            model: provider.model().to_string(),
            licence: options.licence.trim().to_string(),
            lang: options.lang.trim().to_string(),
            split: options.split.trim().to_string(),
            output: output.display().to_string(),
            generated,
            rejected,
            redactions,
            rejections,
        })
    })();

    if result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    result
}

fn current_unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn prepare_seed(
    line: &str,
    line_no: u64,
    options: &GenerateOptions,
    secrets: &[&str],
) -> Result<PreparedSeed> {
    let raw: RawSeed = serde_json::from_str(line).map_err(|e| {
        anyhow!(
            "synthetic_seed_invalid: line {}: invalid JSON (line {}, column {})",
            line_no,
            e.line(),
            e.column()
        )
    })?;

    let mut redactions = 0usize;
    let mut redact_string = |text: String| -> String {
        let (out, count) = redact_text(&text, secrets);
        redactions += count;
        out
    };

    if raw.messages.is_some() && (raw.prompt.is_some() || raw.instruction.is_some()) {
        bail!(
            "synthetic_seed_invalid: line {}: use either `messages` or `prompt`/`instruction`, not both",
            line_no
        );
    }
    if raw.messages.is_some() && raw.system.is_some() {
        bail!(
            "synthetic_seed_invalid: line {}: `system` cannot be combined with `messages`; include the system message in `messages`",
            line_no
        );
    }
    if raw.prompt.is_some() && raw.instruction.is_some() {
        bail!(
            "synthetic_seed_invalid: line {}: use either `prompt` or `instruction`, not both",
            line_no
        );
    }

    let prompt_id = match raw.id {
        Some(id) => {
            let clean = redact_string(id);
            let trimmed = clean.trim();
            if trimmed.is_empty() {
                format!("line-{line_no}")
            } else {
                trimmed.chars().take(128).collect()
            }
        }
        None => format!("line-{line_no}"),
    };

    let mut messages: Vec<ApiMessage> = Vec::new();
    if let Some(mut seed_messages) = raw.messages {
        if seed_messages.is_empty() {
            bail!(
                "synthetic_seed_invalid: line {}: `messages` must not be empty",
                line_no
            );
        }
        for message in seed_messages.iter_mut() {
            if message.role.trim().is_empty() {
                bail!(
                    "synthetic_seed_invalid: line {}: every message needs a non-empty role",
                    line_no
                );
            }
            if let Some(content) = message.content.take() {
                message.content = Some(redact_string(content));
            }
            if let Some(name) = message.name.take() {
                message.name = Some(redact_string(name));
            }
        }
        if seed_messages
            .last()
            .map(|m| m.role == "assistant")
            .unwrap_or(false)
        {
            bail!(
                "synthetic_seed_invalid: line {}: `messages` must end with a non-assistant turn to answer",
                line_no
            );
        }
        messages = seed_messages;
    } else {
        if let Some(system) = raw.system {
            let clean = redact_string(system);
            if !clean.trim().is_empty() {
                messages.push(ApiMessage::text("system", clean));
            }
        }
        let base = match (raw.prompt, raw.instruction) {
            (Some(prompt), None) => Some(redact_string(prompt)),
            (None, Some(instruction)) => Some(redact_string(instruction)),
            (Some(_), Some(_)) => unreachable!("checked above"),
            (None, None) => None,
        };
        let input_text = raw.input.map(&mut redact_string);
        let prompt = match (base, input_text) {
            (Some(base), Some(input)) if !input.trim().is_empty() => {
                format!("{}\n\n{}", base.trim_end(), input.trim())
            }
            (Some(base), _) => base,
            (None, Some(input)) => input,
            (None, None) => String::new(),
        };
        if prompt.trim().is_empty() {
            bail!(
                "synthetic_seed_invalid: line {}: seed needs `prompt`, `instruction`, `input`, or `messages`",
                line_no
            );
        }
        messages.push(ApiMessage::text("user", prompt));
    }

    let mut tools = raw.tools;
    if let Some(value) = tools.as_mut() {
        redactions += redact_value(value, secrets);
    }
    let mut tool_result = raw.tool_result;
    if let Some(value) = tool_result.as_mut() {
        redactions += redact_value(value, secrets);
    }
    let mut tool_results = raw.tool_results;
    if let Some(value) = tool_results.as_mut() {
        redactions += redact_value(value, secrets);
    }

    // Fail closed if any credential-shaped pattern somehow survived redaction.
    for message in &messages {
        if let Some(content) = &message.content {
            if !is_clean(content) {
                bail!(
                    "synthetic_seed_secret_remaining: line {}: credential-shaped value remained after redaction",
                    line_no
                );
            }
        }
    }
    if let Some(value) = &tools {
        if !is_clean(&value.to_string()) {
            bail!(
                "synthetic_seed_secret_remaining: line {}: credential-shaped value remained in tools after redaction",
                line_no
            );
        }
    }
    let _ = options;

    Ok(PreparedSeed {
        prompt_id,
        seed: raw.seed,
        messages,
        tools,
        tool_result,
        tool_results,
        redactions,
    })
}

fn generate_one(
    provider: &HostedProvider,
    options: &GenerateOptions,
    seed: &PreparedSeed,
    effective_seed: u64,
    timestamp: u64,
) -> Result<OneOutcome> {
    let secrets = provider.redaction_secrets();
    match options.task {
        GenerateTask::Sft => {
            generate_sft(provider, options, seed, effective_seed, timestamp, &secrets)
        }
        GenerateTask::ToolTrace => {
            generate_tool_trace(provider, options, seed, effective_seed, timestamp, &secrets)
        }
    }
}

fn generate_sft(
    provider: &HostedProvider,
    options: &GenerateOptions,
    seed: &PreparedSeed,
    effective_seed: u64,
    timestamp: u64,
    secrets: &[&str],
) -> Result<OneOutcome> {
    let request = CompletionRequest {
        messages: seed.messages.clone(),
        tools: None,
        max_tokens: options.max_tokens,
        temperature: options.temperature,
    };
    let response = provider.chat_completions(&request)?;
    let raw_content = response.message.content.unwrap_or_default();
    let (content, redactions) = redact_text(&raw_content, secrets);
    if content.trim().is_empty() {
        return Ok(OneOutcome::Rejected("empty_response_content".to_string()));
    }
    if !is_clean(&content) {
        return Ok(OneOutcome::Rejected(
            "secret_remained_after_redaction".to_string(),
        ));
    }
    let mut messages = seed.messages.clone();
    messages.push(ApiMessage::text("assistant", content));
    let record = build_record(
        provider,
        options,
        &seed.prompt_id,
        effective_seed,
        timestamp,
        messages,
        seed.tools.clone(),
        None,
        redactions,
    );
    Ok(OneOutcome::Accepted { record, redactions })
}

fn generate_tool_trace(
    provider: &HostedProvider,
    options: &GenerateOptions,
    seed: &PreparedSeed,
    effective_seed: u64,
    timestamp: u64,
    secrets: &[&str],
) -> Result<OneOutcome> {
    // Always keep a system turn in tool traces. The generation instruction is
    // added only to the request, not to the persisted training record.
    let mut record_prefix = seed.messages.clone();
    let system_index = record_prefix.iter().position(|m| m.role == "system");
    if system_index.is_none() {
        record_prefix.insert(
            0,
            ApiMessage::text("system", "You are a helpful assistant."),
        );
    }

    let tools_json = seed
        .tools
        .as_ref()
        .map(|tools| serde_json::to_string_pretty(tools).unwrap_or_else(|_| "[]".to_string()))
        .unwrap_or_else(|| "[]".to_string());
    let instruction = format!(
        "You are generating one synthetic tool-use trace for supervised training.\n\
         Use only the tool schemas below if any are present. Return exactly one JSON object and nothing else, with this shape:\n\
         {{\"tool_calls\":[{{\"id\":\"call_1\",\"type\":\"function\",\"function\":{{\"name\":\"<tool>\",\"arguments\":{{}}}}}}],\
         \"tool_results\":[{{\"tool_call_id\":\"call_1\",\"content\":\"<string result>\"}}],\
         \"assistant\":\"<final answer>\",\"reasoning\":\"<optional short reasoning>\"}}\n\
         The tool results are synthetic text authored by you for training, not executed observations.\n\
         Tool schemas:\n{}",
        tools_json
    );

    let mut request_messages = record_prefix.clone();
    let req_system_index = request_messages
        .iter()
        .position(|m| m.role == "system")
        .expect("system turn inserted above");
    let existing_system = request_messages[req_system_index]
        .content
        .clone()
        .unwrap_or_default();
    request_messages[req_system_index].content =
        Some(format!("{}\n\n{}", existing_system.trim(), instruction));

    let request = CompletionRequest {
        messages: request_messages,
        // Tool schemas are rendered into the prompt so any OpenAI-compatible
        // text endpoint can answer with one JSON trace; no iterative tool loop
        // or hidden-state access is involved.
        tools: None,
        max_tokens: options.max_tokens,
        temperature: options.temperature,
    };
    let response = provider.chat_completions(&request)?;
    let raw_content = response.message.content.unwrap_or_default();
    let (content, response_redactions) = redact_text(&raw_content, secrets);
    if content.trim().is_empty() {
        return Ok(OneOutcome::Rejected("empty_response_content".to_string()));
    }
    let value = match parse_json_content(&content) {
        Ok(value) => value,
        Err(reason) => return Ok(OneOutcome::Rejected(reason)),
    };
    let obj = match value.as_object() {
        Some(obj) => obj,
        None => {
            return Ok(OneOutcome::Rejected(
                "tool_trace_response_not_object".to_string(),
            ))
        }
    };

    let calls_value = match obj.get("tool_calls") {
        Some(value) => value,
        None => {
            return Ok(OneOutcome::Rejected(
                "tool_trace_missing_tool_calls".to_string(),
            ))
        }
    };
    let calls = match normalize_tool_calls(calls_value) {
        Ok(calls) => calls,
        Err(reason) => return Ok(OneOutcome::Rejected(reason)),
    };
    let call_ids: Vec<String> = calls
        .iter()
        .map(|call| call["id"].as_str().unwrap_or_default().to_string())
        .collect();

    let results_value = obj
        .get("tool_results")
        .or_else(|| obj.get("tool_result"))
        .or(seed.tool_results.as_ref())
        .or(seed.tool_result.as_ref());
    let Some(results_value) = results_value else {
        return Ok(OneOutcome::Rejected(
            "tool_trace_missing_tool_results".to_string(),
        ));
    };
    let tool_messages = match normalize_tool_results(results_value, &call_ids) {
        Ok(messages) => messages,
        Err(reason) => return Ok(OneOutcome::Rejected(reason)),
    };

    let answer_raw = obj
        .get("assistant")
        .or_else(|| obj.get("answer"))
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();
    let (answer, answer_redactions) = redact_text(&answer_raw, secrets);
    if answer.trim().is_empty() {
        return Ok(OneOutcome::Rejected(
            "tool_trace_missing_assistant_answer".to_string(),
        ));
    }
    let reasoning = obj
        .get("reasoning")
        .and_then(|v| v.as_str())
        .map(|text| redact_text(text, secrets))
        .filter(|(text, _)| !text.trim().is_empty());
    let reasoning_redactions = reasoning.as_ref().map(|(_, n)| *n).unwrap_or(0);
    let reasoning = reasoning.map(|(text, _)| text);

    let redactions = response_redactions + answer_redactions + reasoning_redactions;
    if !is_clean(&answer)
        || reasoning.as_deref().is_some_and(|text| !is_clean(text))
        || calls.iter().any(|call| !is_clean(&call.to_string()))
        || tool_messages
            .iter()
            .any(|m| m.content.as_deref().is_some_and(|c| !is_clean(c)))
    {
        return Ok(OneOutcome::Rejected(
            "secret_remained_after_redaction".to_string(),
        ));
    }

    let mut messages = record_prefix;
    messages.push(ApiMessage {
        role: "assistant".to_string(),
        content: Some(String::new()),
        tool_calls: Some(Value::Array(calls)),
        tool_call_id: None,
        name: None,
    });
    messages.extend(tool_messages);
    messages.push(ApiMessage::text("assistant", answer));

    let record = build_record(
        provider,
        options,
        &seed.prompt_id,
        effective_seed,
        timestamp,
        messages,
        seed.tools.clone(),
        reasoning,
        redactions,
    );
    Ok(OneOutcome::Accepted { record, redactions })
}

fn parse_json_content(content: &str) -> std::result::Result<Value, String> {
    let trimmed = content.trim();
    let body = if let Some(after_fence) = trimmed.strip_prefix("```") {
        let after_lang = after_fence
            .strip_prefix("json")
            .or_else(|| after_fence.strip_prefix("JSON"))
            .unwrap_or(after_fence)
            .trim_start();
        let end = after_lang
            .rfind("```")
            .ok_or_else(|| "tool_trace_json_unterminated_fence".to_string())?;
        &after_lang[..end]
    } else {
        trimmed
    };
    serde_json::from_str(body).map_err(|e| format!("tool_trace_json_invalid: {e}"))
}

fn normalize_tool_calls(value: &Value) -> std::result::Result<Vec<Value>, String> {
    let items: Vec<&Value> = match value {
        Value::Array(items) if !items.is_empty() => items.iter().collect(),
        Value::Array(_) => return Err("tool_trace_empty_tool_calls".to_string()),
        Value::Object(_) => vec![value],
        _ => return Err("tool_trace_tool_calls_not_array".to_string()),
    };
    let mut calls = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| "tool_trace_tool_call_not_object".to_string())?;
        let id = obj
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("call_{}", index + 1));
        let (name, arguments) = if let Some(function) = obj.get("function") {
            let fn_obj = function
                .as_object()
                .ok_or_else(|| "tool_trace_function_not_object".to_string())?;
            let name = fn_obj
                .get("name")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "tool_trace_function_name_missing".to_string())?;
            let arguments = fn_obj
                .get("arguments")
                .cloned()
                .ok_or_else(|| "tool_trace_function_arguments_missing".to_string())?;
            if !arguments.is_object() && !arguments.is_string() {
                return Err("tool_trace_function_arguments_invalid".to_string());
            }
            (name.to_string(), arguments)
        } else {
            let name = obj
                .get("name")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "tool_trace_function_name_missing".to_string())?;
            let arguments = obj.get("arguments").cloned().unwrap_or_else(|| json!({}));
            if !arguments.is_object() && !arguments.is_string() {
                return Err("tool_trace_function_arguments_invalid".to_string());
            }
            (name.to_string(), arguments)
        };
        let call_type = obj
            .get("type")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("function");
        calls.push(json!({
            "id": id,
            "type": call_type,
            "function": {
                "name": name,
                "arguments": arguments,
            }
        }));
    }
    Ok(calls)
}

fn normalize_tool_results(
    value: &Value,
    call_ids: &[String],
) -> std::result::Result<Vec<ApiMessage>, String> {
    let items: Vec<&Value> = match value {
        Value::Array(items) if !items.is_empty() => items.iter().collect(),
        Value::Array(_) => return Err("tool_trace_empty_tool_results".to_string()),
        Value::String(_) | Value::Object(_) => vec![value],
        _ => return Err("tool_trace_tool_results_invalid".to_string()),
    };
    let mut messages = Vec::with_capacity(items.len());
    for item in items {
        let (id, content) = match item {
            Value::String(text) => {
                if call_ids.len() != 1 {
                    return Err("tool_trace_tool_result_needs_id".to_string());
                }
                (call_ids[0].clone(), text.clone())
            }
            Value::Object(obj) => {
                let id = obj
                    .get("tool_call_id")
                    .or_else(|| obj.get("call_id"))
                    .or_else(|| obj.get("id"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.to_string())
                    .or_else(|| {
                        if call_ids.len() == 1 {
                            Some(call_ids[0].clone())
                        } else {
                            None
                        }
                    })
                    .ok_or_else(|| "tool_trace_tool_result_missing_id".to_string())?;
                let content_value = obj
                    .get("content")
                    .or_else(|| obj.get("result"))
                    .ok_or_else(|| "tool_trace_tool_result_missing_content".to_string())?;
                let content = match content_value {
                    Value::String(s) => s.clone(),
                    Value::Null => return Err("tool_trace_tool_result_missing_content".to_string()),
                    other => serde_json::to_string(other)
                        .map_err(|_| "tool_trace_tool_result_invalid_content".to_string())?,
                };
                (id, content)
            }
            _ => return Err("tool_trace_tool_result_invalid".to_string()),
        };
        if !call_ids.iter().any(|known| known == &id) {
            return Err("tool_trace_tool_result_unknown_call_id".to_string());
        }
        messages.push(ApiMessage {
            role: "tool".to_string(),
            content: Some(content),
            tool_calls: None,
            tool_call_id: Some(id),
            name: None,
        });
    }
    for call_id in call_ids {
        if !messages
            .iter()
            .any(|message| message.tool_call_id.as_deref() == Some(call_id.as_str()))
        {
            return Err("tool_trace_tool_result_missing_for_call".to_string());
        }
    }
    Ok(messages)
}

#[allow(clippy::too_many_arguments)]
fn build_record(
    provider: &HostedProvider,
    options: &GenerateOptions,
    prompt_id: &str,
    effective_seed: u64,
    timestamp: u64,
    messages: Vec<ApiMessage>,
    tools: Option<Value>,
    reasoning: Option<String>,
    redactions: usize,
) -> Value {
    let mut content = Map::new();
    content.insert(
        "messages".to_string(),
        serde_json::to_value(&messages).expect("messages serialize"),
    );
    if let Some(tools) = &tools {
        content.insert("tools".to_string(), tools.clone());
    }
    if let Some(reasoning) = &reasoning {
        content.insert("reasoning".to_string(), Value::String(reasoning.clone()));
    }
    let content_value = Value::Object(content);
    let content_sha256 = hash_hex(&content_value);

    let licence = options.licence.trim().to_string();
    let lang = options.lang.trim().to_string();
    let split = options.split.trim().to_string();
    let source = provider.source_id();
    let provider_class = provider.provider_class().to_string();
    let model = provider.model().to_string();

    let id_material = json!({
        "task": options.task.as_str(),
        "content_sha256": content_sha256,
        "licence": licence,
        "lang": lang,
        "model": model,
        "provider_class": provider_class,
        "prompt_id": prompt_id,
        "seed": effective_seed,
        "split": split,
    });
    let id = hash_hex(&id_material);

    let mut record = match content_value {
        Value::Object(map) => map,
        _ => unreachable!("content is an object"),
    };
    record.insert("id".to_string(), Value::String(id));
    record.insert("content_sha256".to_string(), Value::String(content_sha256));
    record.insert("source".to_string(), Value::String(source));
    record.insert("licence".to_string(), Value::String(licence));
    record.insert("redacted".to_string(), Value::Bool(true));
    record.insert("lang".to_string(), Value::String(lang));
    record.insert("timestamp".to_string(), json!(timestamp));
    record.insert("split".to_string(), Value::String(split));
    record.insert("provider_class".to_string(), Value::String(provider_class));
    record.insert("model".to_string(), Value::String(model));
    record.insert(
        "prompt_id".to_string(),
        Value::String(prompt_id.to_string()),
    );
    record.insert("seed".to_string(), json!(effective_seed));
    record.insert("redactions".to_string(), json!(redactions));
    Value::Object(record)
}

fn hash_hex(value: &Value) -> String {
    let bytes = serde_json::to_vec(value).expect("json value serializes");
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}
