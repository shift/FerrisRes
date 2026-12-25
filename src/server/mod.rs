//! OpenAI-compatible API server for FerrisRes.
//!
//! The HTTP layer is `axum` + `tokio`: concurrent connections, a request body
//! limit, optional Bearer auth and graceful shutdown. Requests are translated
//! into the agentic chat template and decoded by the same KV-cached CPU path
//! used by `ferrisres infer`; generation runs on a blocking thread so it never
//! stalls the async runtime.
//!
//! Endpoints:
//! - `POST /v1/chat/completions` (streaming and non-streaming)
//! - `POST /v1/completions`
//! - `POST /v1/embeddings`
//! - `GET  /v1/models`
//! - `GET  /health`
//! - `/native/v1/*` (see [`native`]): capabilities, respond, jobs
//!
//! See `docs/api-compatibility.md` for supported fields and known gaps.

pub mod native;

use crate::inference::tool_search::parse_tool_call_blocks;
use crate::model::tokenizer::HfTokenizer;
use crate::training::dataset::{ChatTemplate, Message as DatasetMessage};
use crate::SimpleTokenizer;
use native::{NativeCapabilities, NativeEvent};

use axum::{
    extract::{rejection::JsonRejection, DefaultBodyLimit, State},
    http::{header::AUTHORIZATION, HeaderMap, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use futures_util::{stream, StreamExt};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

// ---------------------------------------------------------------------------
// OpenAI wire types
// ---------------------------------------------------------------------------

/// Maximum number of tokens when a request omits `max_tokens`.
pub const DEFAULT_MAX_TOKENS: usize = 256;

/// A chat completion request (the fields agentic-loop actually sends).
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    /// Tool definitions the model may call.
    #[serde(default)]
    pub tools: Option<Vec<Tool>>,
    /// `"none"`, `"auto"`, `"required"` or a named function object.
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Non-standard but widely used (llama.cpp / vLLM): 0 disables.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// `max_tokens` with the newer OpenAI spelling as an alias.
    #[serde(default, alias = "max_completion_tokens")]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub stop: Option<Stop>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub seed: Option<u64>,
    /// Only 1 is supported; other values return 400.
    #[serde(default)]
    pub n: Option<usize>,
    #[serde(default)]
    pub response_format: Option<Value>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    /// Non-standard: multiplicative repetition penalty (1.0 = disabled).
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    /// Accepted and ignored (documented gap).
    #[serde(default)]
    pub logprobs: Option<bool>,
}

/// One chat message. `content` may be a string, `null`, or an array of
/// `{type:"text", text:...}` parts (text parts are concatenated).
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct ChatMessage {
    #[serde(default)]
    pub role: String,
    #[serde(default, deserialize_with = "deserialize_content")]
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Assistant tool calls, preserved verbatim for the template renderer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: content.into(),
            ..Default::default()
        }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
            ..Default::default()
        }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
            ..Default::default()
        }
    }

    fn to_dataset_message(&self) -> DatasetMessage {
        let mut message = DatasetMessage::new(self.role.clone(), self.content.clone());
        message.name = self.name.clone();
        message.tool_calls = self.tool_calls.clone();
        message.tool_call_id = self.tool_call_id.clone();
        message
    }
}

fn deserialize_content<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    Ok(match value {
        Value::Null => String::new(),
        Value::String(text) => text,
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| part.get("text").and_then(|text| text.as_str()))
            .collect::<Vec<_>>()
            .join(""),
        other => other.to_string(),
    })
}

/// A function tool definition (`tools[]`).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Tool {
    #[serde(rename = "type", default = "function_type")]
    pub kind: String,
    pub function: FunctionDefinition,
}

fn function_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FunctionDefinition {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

/// `stop` accepts a string or an array of strings, as OpenAI does.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Stop {
    Single(String),
    Multiple(Vec<String>),
}

impl Stop {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Stop::Single(stop) => vec![stop],
            Stop::Multiple(stops) => stops,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

impl Usage {
    pub fn new(prompt_tokens: usize, completion_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    /// JSON-encoded arguments string, per the OpenAI wire format.
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionCall,
}

impl ToolCall {
    pub fn new(
        name: impl Into<String>,
        arguments: impl Into<String>,
        id: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            kind: "function".to_string(),
            function: FunctionCall {
                name: name.into(),
                arguments: arguments.into(),
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ResponseMessage,
    pub finish_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

/// One SSE `chat.completion.chunk`.
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChunkChoice {
    pub index: usize,
    pub delta: Delta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolCallDelta {
    pub index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    pub function: FunctionCallDelta,
}

#[derive(Debug, Clone, Serialize)]
pub struct FunctionCallDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

/// Text completion request.
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default, deserialize_with = "deserialize_prompt")]
    pub prompt: String,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<Stop>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
}

fn deserialize_prompt<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    Ok(match value {
        Value::String(prompt) => prompt,
        Value::Array(prompts) => prompts
            .iter()
            .filter_map(|prompt| prompt.as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Null => String::new(),
        other => other.to_string(),
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionChoice {
    pub text: String,
    pub index: usize,
    pub finish_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub input: EmbeddingInput,
    #[serde(default)]
    pub encoding_format: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    String(String),
    Strings(Vec<String>),
}

impl EmbeddingInput {
    fn into_vec(self) -> Vec<String> {
        match self {
            EmbeddingInput::String(text) => vec![text],
            EmbeddingInput::Strings(texts) => texts,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct EmbeddingData {
    pub object: String,
    pub index: usize,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EmbeddingResponse {
    pub object: String,
    pub data: Vec<EmbeddingData>,
    pub model: String,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
    /// `"passed"`, `"skipped"` or absent when no overlay is loaded. An
    /// overlay that skipped its gate must be visible, not silently served as
    /// if it had been evaluated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlay_eval: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelList {
    pub object: String,
    pub data: Vec<ModelInfo>,
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: StatusCode,
    pub message: String,
    pub kind: &'static str,
    pub param: Option<String>,
    pub code: Option<String>,
}

impl ApiError {
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            kind: "invalid_request_error",
            param: None,
            code: None,
        }
    }
    pub fn unauthorized() -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            message: "Incorrect API key provided.".to_string(),
            kind: "authentication_error",
            param: None,
            code: Some("invalid_api_key".to_string()),
        }
    }
    pub fn service_unavailable(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: message.into(),
            kind: "server_error",
            param: None,
            code: Some("model_not_loaded".to_string()),
        }
    }
    pub fn not_implemented(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_IMPLEMENTED,
            message: message.into(),
            kind: "invalid_request_error",
            param: None,
            code: Some("not_implemented".to_string()),
        }
    }
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
            kind: "server_error",
            param: None,
            code: None,
        }
    }
    /// A named 400 for a feature or event the backend cannot produce.
    pub fn unsupported_feature(name: impl Into<String>) -> Self {
        let name = name.into();
        Self {
            status: StatusCode::BAD_REQUEST,
            message: format!(
                "Unsupported feature or event `{name}`: this backend cannot produce it."
            ),
            kind: "invalid_request_error",
            param: Some(name),
            code: Some("unsupported_feature".to_string()),
        }
    }
    pub fn too_many_requests(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::TOO_MANY_REQUESTS,
            message: message.into(),
            kind: "rate_limit_error",
            param: None,
            code: Some("job_capacity_exceeded".to_string()),
        }
    }
    pub fn gone(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::GONE,
            message: message.into(),
            kind: "invalid_request_error",
            param: None,
            code: Some("job_gone".to_string()),
        }
    }
    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: message.into(),
            kind: "invalid_request_error",
            param: None,
            code: Some("not_found".to_string()),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({
            "error": {
                "message": self.message,
                "type": self.kind,
                "param": self.param,
                "code": self.code,
            }
        });
        (self.status, Json(body)).into_response()
    }
}

fn json_rejection(error: JsonRejection) -> ApiError {
    let mut api_error = ApiError::bad_request(error.body_text());
    api_error.status = error.status();
    api_error
}

// ---------------------------------------------------------------------------
// Handler contract
// ---------------------------------------------------------------------------

/// The result of one generation pass, before it is shaped into OpenAI JSON.
#[derive(Debug, Clone)]
pub struct GenerationOutput {
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

impl GenerationOutput {
    pub fn usage(&self) -> Usage {
        Usage::new(self.prompt_tokens, self.completion_tokens)
    }
}

#[derive(Debug, Clone)]
pub struct EmbeddingOutput {
    pub embeddings: Vec<Vec<f32>>,
    pub prompt_tokens: usize,
}

/// Events a handler pushes to the SSE bridge while it generates.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    /// A decoded text delta.
    Content(String),
    /// Tool calls detected after generation finished.
    ToolCalls(Vec<ToolCall>),
    /// Terminal event with usage.
    Finish { finish_reason: String, usage: Usage },
    /// An error that happened after the SSE headers were sent.
    Error(String),
    /// A typed native event (plan, citation, memory, ...). The OpenAI adapter
    /// ignores these; `/native/v1/respond` maps them to typed SSE events. A
    /// backend must only send data it actually has.
    Native(NativeEvent),
}

/// Model backend used by the HTTP routes.
///
/// `list_models` and `ready` may be called concurrently with generation, so
/// the whole handler is wrapped in `Arc<Mutex<..>>` by [`ApiServer`].
pub trait ApiHandler: Send + Sync {
    /// Whether a model is loaded. Real endpoints return 503 when false.
    fn ready(&self) -> bool {
        true
    }

    fn list_models(&self) -> Vec<ModelInfo>;

    /// Machine-readable server capabilities. `/v1/capabilities` returns this
    /// object verbatim; the default is an empty capability set.
    fn capabilities(&self) -> Value {
        json!({ "object": "capabilities" })
    }

    fn chat_completion(
        &mut self,
        req: &ChatCompletionRequest,
    ) -> Result<GenerationOutput, ApiError>;

    fn completion(&mut self, req: &CompletionRequest) -> Result<GenerationOutput, ApiError>;

    /// Streaming chat. The default implementation degrades gracefully by
    /// emitting one content delta for a non-streaming generation.
    fn chat_completion_stream(
        &mut self,
        req: &ChatCompletionRequest,
        tx: mpsc::UnboundedSender<StreamEvent>,
    ) -> Result<(), ApiError> {
        let output = self.chat_completion(req)?;
        if !output.text.is_empty() {
            let _ = tx.send(StreamEvent::Content(output.text.clone()));
        }
        if !output.tool_calls.is_empty() {
            let _ = tx.send(StreamEvent::ToolCalls(output.tool_calls.clone()));
        }
        let _ = tx.send(StreamEvent::Finish {
            finish_reason: output.finish_reason.clone(),
            usage: output.usage(),
        });
        Ok(())
    }

    /// Mean-pooled token embeddings. Defaults to a clear 501.
    fn embeddings(&mut self, _inputs: &[String]) -> Result<EmbeddingOutput, ApiError> {
        Err(ApiError::not_implemented(
            "This server does not expose an embedding matrix; /v1/embeddings is unavailable.",
        ))
    }

    /// Describe what this backend can actually produce for the native
    /// protocol. Defaults are deliberately conservative: plain text and tool
    /// calls only, because every other feature needs the backend to emit data
    /// the server must never invent.
    fn native_capabilities(&self) -> NativeCapabilities {
        NativeCapabilities::default()
    }
}

// ---------------------------------------------------------------------------
// Tokenizer used for both prompt encoding and output decoding
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum TokenizerInner {
    Hf(HfTokenizer),
    /// The 259-byte fallback; it has no state, so it is built on demand.
    Simple,
}

/// A tokenizer that is cloned cheaply into the handler and used for BOTH
/// encode and decode. The byte-level `SimpleTokenizer` is only a fallback for
/// models that were trained on it; real HF tokenizers never decode through it.
#[derive(Clone)]
pub struct PromptTokenizer {
    inner: Arc<TokenizerInner>,
}

impl PromptTokenizer {
    pub fn hf(tokenizer: HfTokenizer) -> Self {
        Self {
            inner: Arc::new(TokenizerInner::Hf(tokenizer)),
        }
    }

    pub fn simple() -> Self {
        Self {
            inner: Arc::new(TokenizerInner::Simple),
        }
    }

    pub fn is_hf(&self) -> bool {
        matches!(*self.inner, TokenizerInner::Hf(_))
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        match &*self.inner {
            TokenizerInner::Hf(tokenizer) => tokenizer.encode(text),
            TokenizerInner::Simple => SimpleTokenizer::new().encode(text),
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        match &*self.inner {
            TokenizerInner::Hf(tokenizer) => tokenizer.decode(ids),
            TokenizerInner::Simple => SimpleTokenizer::new().decode(ids),
        }
    }

    /// Decode while retaining special/control tokens, for tool-call parsing.
    pub fn decode_raw(&self, ids: &[u32]) -> String {
        match &*self.inner {
            TokenizerInner::Hf(tokenizer) => tokenizer.decode_raw(ids),
            TokenizerInner::Simple => SimpleTokenizer::new().decode(ids),
        }
    }

    pub fn eos_id(&self) -> Option<u32> {
        match &*self.inner {
            TokenizerInner::Hf(tokenizer) => tokenizer.eos_id(),
            TokenizerInner::Simple => Some(SimpleTokenizer::new().eos_id()),
        }
    }

    pub fn vocab_size(&self) -> usize {
        match &*self.inner {
            TokenizerInner::Hf(tokenizer) => tokenizer.vocab_size(),
            TokenizerInner::Simple => SimpleTokenizer::new().vocab_size(),
        }
    }

    /// Resolve stop strings to token ids, preferring a single special token and
    /// falling back to raw BPE/byte encoding for multi-token stops.
    pub fn resolve_stops(&self, stops: &[String]) -> Vec<Vec<u32>> {
        stops
            .iter()
            .filter(|stop| !stop.is_empty())
            .filter_map(|stop| match &*self.inner {
                TokenizerInner::Hf(tokenizer) => {
                    tokenizer.token_id(stop).map(|id| vec![id]).or_else(|| {
                        let ids = tokenizer.encode_stop_sequence(stop);
                        (!ids.is_empty()).then_some(ids)
                    })
                }
                TokenizerInner::Simple => {
                    let ids = SimpleTokenizer::new().encode(stop);
                    (!ids.is_empty()).then_some(ids)
                }
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Shared rendering / parsing helpers
// ---------------------------------------------------------------------------

/// Render an OpenAI request into the model's chat prompt.
///
/// Messages are converted to [`DatasetMessage`] and rendered by the shared
/// `training::dataset` renderer, so tools become vocab-native `<tool>` blocks
/// and `role: tool` messages become `<tool_result>` blocks.
pub fn render_chat_request(req: &ChatCompletionRequest, template: ChatTemplate) -> String {
    render_chat_request_with_identity(req, template, true, None, None)
}

/// Render an OpenAI request, optionally adding the default FerrisRes persona.
///
/// The persona is added only when the request has no `system` message. A
/// client system message is never replaced, appended to, or duplicated.
pub fn render_chat_request_with_persona(
    req: &ChatCompletionRequest,
    template: ChatTemplate,
    use_default_persona: bool,
) -> String {
    render_chat_request_with_identity(req, template, use_default_persona, None, None)
}

/// Render an OpenAI request with the startup agent and principal identities.
///
/// `agent` becomes the first line of the first `<system>` span and `principal`
/// the first line of every `<user>` span (agentic template only). The OpenAI
/// adapter has no per-request principal field: a caller cannot override these,
/// and this function does not pretend otherwise.
pub fn render_chat_request_with_identity(
    req: &ChatCompletionRequest,
    template: ChatTemplate,
    use_default_persona: bool,
    agent: Option<&crate::training::Identity>,
    principal: Option<&crate::training::Identity>,
) -> String {
    let mut messages: Vec<DatasetMessage> = req
        .messages
        .iter()
        .map(ChatMessage::to_dataset_message)
        .collect();
    let has_system = messages.iter().any(|message| message.role == "system");
    if use_default_persona && !has_system {
        messages.insert(
            0,
            DatasetMessage::new("system", crate::inference::persona::DEFAULT_PERSONA),
        );
    }
    let tools = req
        .tools
        .as_ref()
        .and_then(|tools| serde_json::to_value(tools).ok());
    crate::training::dataset::render_chat_prompt_with_identity(
        template,
        &messages,
        tools.as_ref(),
        agent,
        principal,
    )
}

/// Convert the model's `<tool_call>` blocks into OpenAI `tool_calls`.
pub fn tool_calls_from_text(text: &str) -> Vec<ToolCall> {
    parse_tool_call_blocks(text)
        .into_iter()
        .map(|call| ToolCall::new(call.tool_name, call.arguments, call.call_id))
        .collect()
}

/// OpenAI `finish_reason` for a completed generation.
pub fn finish_reason(generated: usize, max_tokens: usize, has_tool_calls: bool) -> &'static str {
    if has_tool_calls {
        "tool_calls"
    } else if generated >= max_tokens {
        "length"
    } else {
        "stop"
    }
}

// ---------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------

/// API server configuration.
#[derive(Debug, Clone)]
pub struct ApiServerConfig {
    pub host: String,
    pub port: u16,
    pub model_name: String,
    /// Optional Bearer token. `/v1/*` requires it when set.
    pub api_key: Option<String>,
    /// Maximum accepted request body.
    pub max_body_bytes: usize,
}

impl Default for ApiServerConfig {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            port: 8080,
            model_name: "ferrisres".to_string(),
            api_key: None,
            max_body_bytes: 4 * 1024 * 1024,
        }
    }
}

type SharedHandler = Arc<Mutex<Box<dyn ApiHandler + Send + Sync>>>;

#[derive(Clone)]
struct AppState {
    handler: SharedHandler,
    config: Arc<ApiServerConfig>,
    /// Bounded in-memory native inference jobs (`/native/v1/*`).
    jobs: Arc<native::JobStore>,
}

/// The API server.
pub struct ApiServer {
    config: ApiServerConfig,
    handler: SharedHandler,
}

impl ApiServer {
    pub fn new(config: ApiServerConfig, handler: Box<dyn ApiHandler + Send + Sync>) -> Self {
        Self {
            config,
            handler: Arc::new(Mutex::new(handler)),
        }
    }

    /// Run until Ctrl-C / SIGTERM.
    ///
    /// When a supervisor started this process it owns the listening socket
    /// and hands it over systemd-style (`LISTEN_FDS=1`, fd 3). In that case the
    /// server adopts the socket instead of binding `host:port`, so a restart
    /// never drops the port. Without `LISTEN_FDS` the behaviour is unchanged.
    pub async fn serve(self) -> std::io::Result<()> {
        let addr = format!("{}:{}", self.config.host, self.config.port);
        let listener = match crate::supervisor::inherited_listener() {
            Some(listener) => {
                println!(
                    "FerrisRes API server adopting the supervisor's socket on {}",
                    addr
                );
                tokio::net::TcpListener::from_std(listener)?
            }
            None => tokio::net::TcpListener::bind(&addr).await?,
        };
        println!("FerrisRes API server listening on {}", addr);

        let state = AppState {
            handler: self.handler,
            config: Arc::new(self.config),
            jobs: Arc::new(native::JobStore::default()),
        };

        let app = build_router(state);

        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown_signal())
            .await
    }
}

/// Build the full router, including the native protocol. Extracted so handler
/// tests use exactly the routes `serve()` exposes.
fn build_router(state: AppState) -> Router {
    let max_body = state.config.max_body_bytes;
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/capabilities", get(capabilities))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/embeddings", post(embeddings))
        .merge(native::routes())
        .fallback(not_found)
        .layer(DefaultBodyLimit::max(max_body))
        .with_state(state)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut signal) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            signal.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

fn lock_handler(
    handler: &SharedHandler,
) -> std::sync::MutexGuard<'_, Box<dyn ApiHandler + Send + Sync>> {
    handler
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn check_auth(state: &AppState, headers: &HeaderMap) -> Result<(), ApiError> {
    let Some(ref expected) = state.config.api_key else {
        return Ok(());
    };
    let supplied = headers
        .get(AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "));
    if supplied == Some(expected.as_str()) {
        Ok(())
    } else {
        Err(ApiError::unauthorized())
    }
}

fn ensure_ready(state: &AppState) -> Result<(), ApiError> {
    if lock_handler(&state.handler).ready() {
        Ok(())
    } else {
        Err(ApiError::service_unavailable(
            "No model is loaded. Start the server with --model-path to use this endpoint.",
        ))
    }
}

async fn health(State(state): State<AppState>) -> Response {
    let ready = lock_handler(&state.handler).ready();
    Json(json!({
        "status": if ready { "ok" } else { "no_model" },
        "model_loaded": ready,
        "model": state.config.model_name,
    }))
    .into_response()
}

async fn list_models(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<ModelList>, ApiError> {
    check_auth(&state, &headers)?;
    let data = lock_handler(&state.handler).list_models();
    Ok(Json(ModelList {
        object: "list".to_string(),
        data,
    }))
}

async fn capabilities(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    let capabilities = lock_handler(&state.handler).capabilities();
    Ok(Json(capabilities))
}

async fn not_found() -> ApiError {
    ApiError {
        status: StatusCode::NOT_FOUND,
        message: "Unknown endpoint.".to_string(),
        kind: "invalid_request_error",
        param: None,
        code: Some("not_found".to_string()),
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn request_id(prefix: &str) -> String {
    let counter = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}{}", now_secs(), counter)
}

fn response_model(state: &AppState, requested: &Option<String>) -> String {
    requested
        .clone()
        .unwrap_or_else(|| state.config.model_name.clone())
}

async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    if let Err(error) = check_auth(&state, &headers) {
        return error.into_response();
    }
    let Json(request) = match payload {
        Ok(payload) => payload,
        Err(rejection) => return json_rejection(rejection).into_response(),
    };
    if request.messages.is_empty() {
        return ApiError::bad_request("`messages` must not be empty.").into_response();
    }
    if request.n.unwrap_or(1) != 1 {
        return ApiError::bad_request(
            "Only n=1 is supported; batched completions are not implemented.",
        )
        .into_response();
    }
    if let Err(error) = ensure_ready(&state) {
        return error.into_response();
    }

    if request.stream {
        return stream_chat(state, request).await;
    }

    let id = request_id("chatcmpl");
    let created = now_secs();
    let model = response_model(&state, &request.model);
    let handler = state.handler.clone();
    let joined = tokio::task::spawn_blocking(move || {
        let mut handler = lock_handler(&handler);
        handler.chat_completion(&request)
    })
    .await;

    let output = match joined {
        Ok(Ok(output)) => output,
        Ok(Err(error)) => return error.into_response(),
        Err(error) => {
            return ApiError::internal(format!("generation task failed: {error}")).into_response()
        }
    };

    let usage = output.usage();
    let content = (!output.text.is_empty()).then_some(output.text);
    let tool_calls = (!output.tool_calls.is_empty()).then_some(output.tool_calls);
    Json(ChatCompletionResponse {
        id,
        object: "chat.completion".to_string(),
        created,
        model,
        choices: vec![ChatChoice {
            index: 0,
            message: ResponseMessage {
                role: "assistant".to_string(),
                content,
                tool_calls,
            },
            finish_reason: Some(output.finish_reason),
            logprobs: None,
        }],
        usage: Some(usage),
    })
    .into_response()
}

async fn stream_chat(state: AppState, request: ChatCompletionRequest) -> Response {
    let include_usage = request
        .stream_options
        .as_ref()
        .and_then(|options| options.include_usage)
        .unwrap_or(false);
    let id = request_id("chatcmpl");
    let created = now_secs();
    let model = response_model(&state, &request.model);
    let (tx, rx) = mpsc::unbounded_channel::<StreamEvent>();
    let handler = state.handler.clone();
    let task_tx = tx.clone();

    tokio::spawn(async move {
        let join = tokio::task::spawn_blocking(move || {
            let mut handler = lock_handler(&handler);
            handler.chat_completion_stream(&request, task_tx)
        })
        .await;
        if let Err(error) = join {
            let _ = tx.send(StreamEvent::Error(format!(
                "generation task failed: {error}"
            )));
        } else if let Ok(Err(error)) = join {
            let _ = tx.send(StreamEvent::Error(error.message));
        }
    });

    let id_for_stream = id.clone();
    let model_for_stream = model.clone();
    let initial = stream::once(async move {
        let chunk = ChatCompletionChunk {
            id: id_for_stream.clone(),
            object: "chat.completion.chunk".to_string(),
            created,
            model: model_for_stream.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: Some("assistant".to_string()),
                    ..Default::default()
                },
                finish_reason: None,
            }],
            usage: None,
        };
        Ok::<Event, Infallible>(sse_event(&chunk))
    });

    // The OpenAI adapter owns no generation logic: native-only events are
    // dropped here, exactly as the design requires.
    let body = UnboundedReceiverStream::new(rx).filter_map(move |event| {
        let result = (|| -> Option<Result<Event, Infallible>> {
            let chunk = match event {
                StreamEvent::Content(text) => Some(ChatCompletionChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created,
                    model: model.clone(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: Delta {
                            content: Some(text),
                            ..Default::default()
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                }),
                StreamEvent::ToolCalls(calls) => Some(ChatCompletionChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created,
                    model: model.clone(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: Delta {
                            tool_calls: Some(
                                calls
                                    .into_iter()
                                    .enumerate()
                                    .map(|(index, call)| ToolCallDelta {
                                        index,
                                        id: Some(call.id),
                                        kind: Some(call.kind),
                                        function: FunctionCallDelta {
                                            name: Some(call.function.name),
                                            arguments: Some(call.function.arguments),
                                        },
                                    })
                                    .collect(),
                            ),
                            ..Default::default()
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                }),
                StreamEvent::Finish {
                    finish_reason,
                    usage,
                } => Some(ChatCompletionChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created,
                    model: model.clone(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: Delta::default(),
                        finish_reason: Some(finish_reason),
                    }],
                    usage: include_usage.then_some(usage),
                }),
                StreamEvent::Error(message) => {
                    let error = json!({
                        "error": {
                            "message": message,
                            "type": "server_error",
                            "param": null,
                            "code": null,
                        }
                    });
                    return Some(Ok(Event::default().data(error.to_string())));
                }
                StreamEvent::Native(_) => None,
            };
            chunk.map(|chunk| Ok::<Event, Infallible>(sse_event(&chunk)))
        })();
        async move { result }
    });

    let done = stream::once(async { Ok::<Event, Infallible>(Event::default().data("[DONE]")) });

    Sse::new(initial.chain(body).chain(done))
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn sse_event(chunk: &ChatCompletionChunk) -> Event {
    Event::default().data(serde_json::to_string(chunk).unwrap_or_else(|_| "{}".to_string()))
}

async fn completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    payload: Result<Json<CompletionRequest>, JsonRejection>,
) -> Response {
    if let Err(error) = check_auth(&state, &headers) {
        return error.into_response();
    }
    let Json(request) = match payload {
        Ok(payload) => payload,
        Err(rejection) => return json_rejection(rejection).into_response(),
    };
    if request.stream {
        return ApiError::bad_request("Streaming is only supported on /v1/chat/completions.")
            .into_response();
    }
    if let Err(error) = ensure_ready(&state) {
        return error.into_response();
    }

    let id = request_id("cmpl");
    let created = now_secs();
    let model = response_model(&state, &request.model);
    let handler = state.handler.clone();
    let joined = tokio::task::spawn_blocking(move || {
        let mut handler = lock_handler(&handler);
        handler.completion(&request)
    })
    .await;
    let output = match joined {
        Ok(Ok(output)) => output,
        Ok(Err(error)) => return error.into_response(),
        Err(error) => {
            return ApiError::internal(format!("generation task failed: {error}")).into_response()
        }
    };

    let usage = output.usage();
    Json(CompletionResponse {
        id,
        object: "text_completion".to_string(),
        created,
        model,
        choices: vec![CompletionChoice {
            text: output.text,
            index: 0,
            finish_reason: Some(output.finish_reason),
            logprobs: None,
        }],
        usage: Some(usage),
    })
    .into_response()
}

async fn embeddings(
    State(state): State<AppState>,
    headers: HeaderMap,
    payload: Result<Json<EmbeddingRequest>, JsonRejection>,
) -> Response {
    if let Err(error) = check_auth(&state, &headers) {
        return error.into_response();
    }
    let Json(request) = match payload {
        Ok(payload) => payload,
        Err(rejection) => return json_rejection(rejection).into_response(),
    };
    if let Err(error) = ensure_ready(&state) {
        return error.into_response();
    }
    let model = response_model(&state, &request.model);
    let inputs = request.input.into_vec();
    let handler = state.handler.clone();
    let joined = tokio::task::spawn_blocking(move || {
        let mut handler = lock_handler(&handler);
        handler.embeddings(&inputs)
    })
    .await;
    let output = match joined {
        Ok(Ok(output)) => output,
        Ok(Err(error)) => return error.into_response(),
        Err(error) => {
            return ApiError::internal(format!("embedding task failed: {error}")).into_response()
        }
    };

    Json(EmbeddingResponse {
        object: "list".to_string(),
        data: output
            .embeddings
            .into_iter()
            .enumerate()
            .map(|(index, embedding)| EmbeddingData {
                object: "embedding".to_string(),
                index,
                embedding,
            })
            .collect(),
        model,
        usage: Usage::new(output.prompt_tokens, 0),
    })
    .into_response()
}

// Keep the old module-level helpers available to embedders.
pub fn sse_chunk(data: &str) -> String {
    format!("data: {data}\n\n")
}

pub fn sse_done() -> String {
    "data: [DONE]\n\n".to_string()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn request_json() -> &'static str {
        r#"{
            "model": "ferrisres",
            "messages": [
                {"role":"system","content":"You are a tool user."},
                {"role":"user","content":"What is 2+2?"}
            ],
            "tools": [{
                "type":"function",
                "function":{
                    "name":"math_eval",
                    "description":"Evaluate math",
                    "parameters":{"type":"object","properties":{"expression":{"type":"string"}}}
                }
            }],
            "tool_choice":"auto",
            "temperature":0.2,
            "top_p":0.9,
            "top_k":40,
            "max_tokens":64,
            "stop":["<done>","</tool_call>"],
            "stream":true,
            "stream_options":{"include_usage":true},
            "seed":7,
            "n":1,
            "response_format":{"type":"text"}
        }"#
    }

    #[test]
    fn chat_request_serde_round_trip() {
        let request: ChatCompletionRequest = serde_json::from_str(request_json()).unwrap();
        assert_eq!(request.model.as_deref(), Some("ferrisres"));
        assert_eq!(request.messages.len(), 2);
        assert_eq!(request.messages[1].content, "What is 2+2?");
        assert_eq!(
            request.tools.as_ref().unwrap()[0].function.name,
            "math_eval"
        );
        assert_eq!(request.max_tokens, Some(64));
        assert_eq!(
            request.stop.clone().unwrap().into_vec(),
            vec!["<done>", "</tool_call>"]
        );
        assert!(request.stream);
        assert!(request
            .stream_options
            .as_ref()
            .unwrap()
            .include_usage
            .unwrap());

        let encoded = serde_json::to_string(&request).unwrap();
        let decoded: ChatCompletionRequest = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.messages.len(), 2);
        assert_eq!(decoded.top_k, Some(40));
    }

    #[test]
    fn stop_accepts_string_or_array() {
        let single: ChatCompletionRequest = serde_json::from_str(
            r#"{"stop":"<done>","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert_eq!(single.stop.unwrap().into_vec(), vec!["<done>"]);

        let array: ChatCompletionRequest = serde_json::from_str(
            r#"{"stop":["a","b"],"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert_eq!(array.stop.unwrap().into_vec(), vec!["a", "b"]);
    }

    #[test]
    fn content_null_and_parts() {
        let request: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages":[
                {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]},
                {"role":"user","content":[{"type":"text","text":"hello "},{"type":"text","text":"world"}]}
            ]}"#,
        )
        .unwrap();
        assert_eq!(request.messages[0].content, "");
        assert_eq!(request.messages[1].content, "hello world");
    }

    #[test]
    fn template_renders_tools_and_tool_results() {
        let request: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "messages":[
                    {"role":"system","content":"Plan the work."},
                    {"role":"user","content":"What is 2+2?"},
                    {"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"math_eval","arguments":"{\"expression\":\"2+2\"}"}}]},
                    {"role":"tool","tool_call_id":"call_1","content":"4"}
                ],
                "tools":[{"type":"function","function":{"name":"math_eval","parameters":{"type":"object"}}}]
            }"#,
        )
        .unwrap();
        let prompt = render_chat_request(&request, ChatTemplate::Agentic);
        assert!(prompt.contains("<tool>"), "{prompt}");
        assert!(prompt.contains("math_eval"), "{prompt}");
        assert!(prompt.contains("<tool_call>"), "{prompt}");
        assert!(prompt.contains("<tool_result>"), "{prompt}");
        assert!(prompt.starts_with("<system>\n"), "{prompt}");
        assert!(!prompt.contains("<plan>"), "{prompt}");
        assert!(prompt.contains("Plan the work."), "{prompt}");
        // A generation prompt must not start the model after a terminal sentinel.
        assert!(!prompt.ends_with("<done>\n"), "{prompt}");
    }

    #[test]
    fn default_persona_is_added_once_to_agentic_and_plain_requests() {
        let request: ChatCompletionRequest =
            serde_json::from_str(r#"{"messages":[{"role":"user","content":"What is 2+2?"}]}"#)
                .unwrap();
        for template in [ChatTemplate::Agentic, ChatTemplate::Plain] {
            let prompt = render_chat_request_with_persona(&request, template, true);
            assert_eq!(
                prompt
                    .matches(crate::inference::persona::DEFAULT_PERSONA)
                    .count(),
                1,
                "{template:?}: {prompt}"
            );
            assert!(prompt.contains("What is 2+2?"), "{template:?}: {prompt}");
        }
    }

    #[test]
    fn client_system_message_replaces_the_default_persona() {
        let request: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages":[
                {"role":"system","content":"Speak like a pirate."},
                {"role":"user","content":"Hello."}
            ]}"#,
        )
        .unwrap();
        let prompt = render_chat_request_with_persona(&request, ChatTemplate::Agentic, true);
        assert!(prompt.contains("Speak like a pirate."), "{prompt}");
        assert!(
            !prompt.contains(crate::inference::persona::DEFAULT_PERSONA),
            "{prompt}"
        );
    }

    #[test]
    fn startup_identities_reach_every_system_and_user_turn() {
        use crate::training::Identity;

        let request: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages":[
                {"role":"user","content":"What is 2+2?"},
                {"role":"assistant","content":"4."},
                {"role":"user","content":"And 3+3?"}
            ]}"#,
        )
        .unwrap();
        let agent = Identity::parse("ferrisres!service@ferrisres").unwrap();
        let principal = Identity::parse("alice!admin+approver@ferrisres").unwrap();
        let prompt = render_chat_request_with_identity(
            &request,
            ChatTemplate::Agentic,
            true,
            Some(&agent),
            Some(&principal),
        );
        assert!(
            prompt.starts_with("<system>\nferrisres!service@ferrisres> "),
            "{prompt}"
        );
        assert_eq!(prompt.matches("<user>").count(), 2, "{prompt}");
        assert_eq!(
            prompt.matches("alice!approver+admin@ferrisres> ").count(),
            2,
            "the fixed principal speaks on every user turn: {prompt}"
        );
        assert!(
            !prompt.contains("<plan>"),
            "v2 reserves <plan> for plans: {prompt}"
        );
    }

    #[test]
    fn no_default_persona_is_not_added() {
        let request: ChatCompletionRequest =
            serde_json::from_str(r#"{"messages":[{"role":"user","content":"Hello."}]}"#).unwrap();
        let prompt = render_chat_request_with_persona(&request, ChatTemplate::Plain, false);
        assert!(
            !prompt.contains(crate::inference::persona::DEFAULT_PERSONA),
            "{prompt}"
        );
        assert!(prompt.contains("Hello."), "{prompt}");
    }

    #[test]
    fn parses_tool_call_to_openai_shape() {
        let text = r#"Let me check. <tool_call>{"name":"math_eval","arguments":{"expression":"2+2"}}</tool_call>"#;
        let calls = tool_calls_from_text(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].kind, "function");
        assert_eq!(calls[0].function.name, "math_eval");
        assert!(calls[0].id.starts_with("call_"));
        let arguments: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(arguments["expression"], "2+2");

        // The OpenAI envelope is accepted too, and arguments stay a string.
        let envelope = r#"<tool_call>{"type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}</tool_call>"#;
        let calls = tool_calls_from_text(envelope);
        assert_eq!(calls[0].function.name, "f");
        assert_eq!(calls[0].function.arguments, r#"{"x":1}"#);
    }

    #[test]
    fn finish_reason_precedence() {
        assert_eq!(finish_reason(10, 10, true), "tool_calls");
        assert_eq!(finish_reason(10, 10, false), "length");
        assert_eq!(finish_reason(3, 10, false), "stop");
    }

    #[test]
    fn usage_totals() {
        let usage = Usage::new(11, 5);
        assert_eq!(usage.total_tokens, 16);
        assert_eq!(
            GenerationOutput {
                text: String::new(),
                tool_calls: Vec::new(),
                finish_reason: "stop".to_string(),
                prompt_tokens: 11,
                completion_tokens: 5,
            }
            .usage(),
            usage
        );
    }

    #[test]
    fn error_body_is_openai_shaped() {
        let response = ApiError::bad_request("bad").into_response();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn response_serialises_tool_calls_with_string_arguments() {
        let response = ChatCompletionResponse {
            id: "chatcmpl-1".to_string(),
            object: "chat.completion".to_string(),
            created: 1,
            model: "m".to_string(),
            choices: vec![ChatChoice {
                index: 0,
                message: ResponseMessage {
                    role: "assistant".to_string(),
                    content: None,
                    tool_calls: Some(vec![ToolCall::new("f", "{\"x\":1}", "call_1")]),
                },
                finish_reason: Some("tool_calls".to_string()),
                logprobs: None,
            }],
            usage: Some(Usage::new(2, 3)),
        };
        let value = serde_json::to_value(&response).unwrap();
        assert_eq!(value["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            value["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
            "{\"x\":1}"
        );
        assert_eq!(value["usage"]["total_tokens"], 5);
    }

    #[test]
    fn sse_helpers() {
        assert_eq!(sse_chunk("{}"), "data: {}\n\n");
        assert_eq!(sse_done(), "data: [DONE]\n\n");
    }

    #[test]
    fn api_config_defaults() {
        let config = ApiServerConfig::default();
        assert_eq!(config.port, 8080);
        assert_eq!(config.model_name, "ferrisres");
        assert!(config.api_key.is_none());
    }

    #[test]
    fn prompt_tokenizer_simple_round_trip() {
        let tokenizer = PromptTokenizer::simple();
        let ids = tokenizer.encode("hello");
        assert!(!ids.is_empty());
        assert_eq!(tokenizer.decode(&ids), "hello");
        assert!(tokenizer.eos_id().is_some());
    }
}
