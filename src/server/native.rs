//! Native FerrisRes inference protocol (`ferrisres.native.v1`).
//!
//! This module is additive: it reuses the existing
//! [`ApiHandler::chat_completion_stream`](super::ApiHandler::chat_completion_stream)
//! generation seam and the OpenAI routes stay untouched. The native surface
//! exposes the inference-level concepts the OpenAI schema cannot carry (typed
//! plan/citation/memory events, MTP drafts, long-running jobs).
//!
//! Routes:
//! - `GET    /native/v1/capabilities`
//! - `POST   /native/v1/respond`
//! - `GET    /native/v1/jobs/{id}`
//! - `GET    /native/v1/jobs/{id}/events`
//! - `DELETE /native/v1/jobs/{id}`
//!
//! Every route uses the same Bearer check as `/v1/*`. A feature or event name
//! the backend cannot produce is a named `unsupported_feature` 400, never a
//! silent omission.

use super::{
    check_auth, ensure_ready, lock_handler, now_secs, request_id, ApiError, AppState,
    ChatCompletionRequest, ChatMessage, FunctionDefinition, SharedHandler, StreamEvent, Tool,
    ToolCall, Usage,
};

use axum::{
    extract::{rejection::JsonRejection, Path, State},
    http::{
        header::{HeaderValue, LOCATION, RETRY_AFTER},
        HeaderMap, StatusCode,
    },
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    Json,
};
use futures_util::{stream, Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::convert::Infallible;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, watch};
use tokio_stream::wrappers::UnboundedReceiverStream;

/// Protocol identifier accepted by `POST /native/v1/respond`.
pub const PROTOCOL: &str = "ferrisres.native.v1";

/// Default number of live jobs retained before admission is refused.
pub const DEFAULT_JOB_CAPACITY: usize = 16;

/// Default time a finished job is kept for replay.
pub const DEFAULT_JOB_RETENTION: Duration = Duration::from_secs(300);

/// How often a job events stream emits a typed heartbeat when one is asked for.
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(15);

/// Number of evicted job ids remembered so `GET` can answer `410 Gone`.
const EVICTED_TOMBSTONES: usize = 256;

/// All event names the protocol defines. An unknown name is a 400.
pub const KNOWN_EVENTS: &[&str] = &[
    "session.started",
    "plan",
    "step.started",
    "token",
    "tool_call",
    "tool_result",
    "memory",
    "delegate",
    "citation",
    "uncertainty",
    "draft",
    "usage",
    "step.done",
    "done",
    "error",
    "heartbeat",
];

// ---------------------------------------------------------------------------
// Capabilities
// ---------------------------------------------------------------------------

/// MTP speculative-decoding descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MtpCapability {
    /// e.g. `"speculative"`.
    pub mode: String,
    /// Draft tokens per speculative round.
    pub draft_tokens: usize,
}

/// What the backend can actually produce.
///
/// Every flag defaults to `false` except the transport-level ones, because a
/// feature is only true when the backend emits the data for it. A backend that
/// has no plan parser must not claim `plan`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeFeatureSet {
    pub sync: bool,
    pub stream: bool,
    #[serde(rename = "async")]
    pub async_mode: bool,
    pub tool_calls: bool,
    /// The event envelope (`seq`, `ts`, `session_id`, `job_id`, `type`).
    pub trace: bool,
    pub plan: bool,
    pub step: bool,
    pub tool_result: bool,
    pub memory: bool,
    pub delegate: bool,
    pub citations: bool,
    pub uncertainty: bool,
    pub draft: bool,
}

impl Default for NativeFeatureSet {
    fn default() -> Self {
        Self {
            sync: true,
            stream: true,
            async_mode: true,
            tool_calls: true,
            trace: true,
            plan: false,
            step: false,
            tool_result: false,
            memory: false,
            delegate: false,
            citations: false,
            uncertainty: false,
            draft: false,
        }
    }
}

impl NativeFeatureSet {
    /// Event names the capability document advertises.
    pub fn supported_events(&self) -> Vec<String> {
        let mut events: Vec<String> = vec![
            "session.started",
            "token",
            "usage",
            "done",
            "error",
            "heartbeat",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        let mut optional = Vec::new();
        if self.tool_calls {
            optional.push("tool_call");
        }
        if self.plan {
            optional.push("plan");
        }
        if self.step {
            optional.push("step.started");
            optional.push("step.done");
        }
        if self.tool_result {
            optional.push("tool_result");
        }
        if self.memory {
            optional.push("memory");
        }
        if self.delegate {
            optional.push("delegate");
        }
        if self.citations {
            optional.push("citation");
        }
        if self.uncertainty {
            optional.push("uncertainty");
        }
        if self.draft {
            optional.push("draft");
        }
        events.extend(optional.into_iter().map(str::to_string));
        events
    }

    /// Whether a named event can be produced by this backend.
    pub fn supports_event(&self, event: &str) -> bool {
        match event {
            "session.started" | "token" | "usage" | "done" | "error" | "heartbeat" => true,
            "tool_call" => self.tool_calls,
            "plan" => self.plan,
            "step.started" | "step.done" => self.step,
            "tool_result" => self.tool_result,
            "memory" => self.memory,
            "delegate" => self.delegate,
            "citation" => self.citations,
            "uncertainty" => self.uncertainty,
            "draft" => self.draft,
            _ => false,
        }
    }
}

/// `GET /native/v1/capabilities` body.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NativeCapabilities {
    #[serde(default = "protocol_id")]
    pub protocol: String,
    /// Model name from the server configuration.
    #[serde(default)]
    pub model: String,
    /// Checkpoint path, only when a model is loaded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_id: Option<String>,
    /// `"dense"`, `"hybrid"`, `"sliding-window"` or `"unknown"`.
    #[serde(default = "unknown_attention")]
    pub attention_mode: String,
    /// `null` when the model cannot emit MTP drafts.
    #[serde(default)]
    pub mtp: Option<MtpCapability>,
    #[serde(default)]
    pub features: NativeFeatureSet,
    /// Event names derived from `features`.
    #[serde(default)]
    pub events: Vec<String>,
}

fn protocol_id() -> String {
    PROTOCOL.to_string()
}

fn unknown_attention() -> String {
    "unknown".to_string()
}

// ---------------------------------------------------------------------------
// Native backend event (emitted through `StreamEvent::Native`)
// ---------------------------------------------------------------------------

/// A typed event the backend can supply during streaming.
///
/// This is the additive half of the generation seam: `/v1/chat/completions`
/// ignores these variants, `/native/v1/respond` maps them to typed SSE events.
/// Nothing here is synthesised by the server; if the backend does not send it,
/// the event never appears.
#[derive(Debug, Clone)]
pub enum NativeEvent {
    Plan {
        plan: Value,
    },
    StepStarted {
        step_id: String,
        intent: String,
    },
    StepDone {
        step_id: String,
        outcome: String,
    },
    ToolResult {
        call_id: String,
        result: Option<Value>,
        error: Option<String>,
    },
    Memory {
        op: String,
        entity_type: String,
        id: String,
        project_id: String,
    },
    Delegate {
        capability: String,
        model: Option<String>,
        reason: String,
        budget: Option<Value>,
    },
    Citation {
        dataset: String,
        revision: String,
        doc_id: String,
        span: Value,
        verified: bool,
        text: Option<String>,
    },
    Uncertainty {
        score: f32,
        abstain: bool,
        reason: Option<String>,
    },
    Draft {
        proposed_tokens: Vec<String>,
        accepted: usize,
    },
}

impl NativeEvent {
    /// Stable SSE event name.
    pub fn event_type(&self) -> &'static str {
        match self {
            NativeEvent::Plan { .. } => "plan",
            NativeEvent::StepStarted { .. } => "step.started",
            NativeEvent::StepDone { .. } => "step.done",
            NativeEvent::ToolResult { .. } => "tool_result",
            NativeEvent::Memory { .. } => "memory",
            NativeEvent::Delegate { .. } => "delegate",
            NativeEvent::Citation { .. } => "citation",
            NativeEvent::Uncertainty { .. } => "uncertainty",
            NativeEvent::Draft { .. } => "draft",
        }
    }

    /// Flat event payload, merged with the envelope.
    pub fn payload(&self) -> Value {
        match self {
            NativeEvent::Plan { plan } => json!({ "plan": plan }),
            NativeEvent::StepStarted { step_id, intent } => {
                json!({ "step_id": step_id, "intent": intent })
            }
            NativeEvent::StepDone { step_id, outcome } => {
                json!({ "step_id": step_id, "outcome": outcome })
            }
            NativeEvent::ToolResult {
                call_id,
                result,
                error,
            } => json!({ "call_id": call_id, "result": result, "error": error }),
            NativeEvent::Memory {
                op,
                entity_type,
                id,
                project_id,
            } => json!({
                "op": op,
                "entity_type": entity_type,
                "id": id,
                "project_id": project_id,
            }),
            NativeEvent::Delegate {
                capability,
                model,
                reason,
                budget,
            } => json!({
                "capability": capability,
                "model": model,
                "reason": reason,
                "budget": budget,
            }),
            NativeEvent::Citation {
                dataset,
                revision,
                doc_id,
                span,
                verified,
                text,
            } => json!({
                "dataset": dataset,
                "revision": revision,
                "doc_id": doc_id,
                "span": span,
                "verified": verified,
                "text": text,
            }),
            NativeEvent::Uncertainty {
                score,
                abstain,
                reason,
            } => json!({
                "score": score,
                "abstain": abstain,
                "reason": reason,
                "calibrated": false,
            }),
            NativeEvent::Draft {
                proposed_tokens,
                accepted,
            } => json!({ "proposed_tokens": proposed_tokens, "accepted": accepted }),
        }
    }
}

// ---------------------------------------------------------------------------
// Request
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct NativeRequest {
    #[serde(default)]
    pub protocol: String,
    #[serde(default)]
    pub project_id: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub input: NativeInput,
    #[serde(default)]
    pub tools: Vec<NativeTool>,
    #[serde(default)]
    pub generation: NativeGeneration,
    /// Feature flags by name. Unknown names are rejected, not ignored.
    #[serde(default)]
    pub features: Map<String, Value>,
    #[serde(default)]
    pub response: NativeResponseConfig,
    #[serde(default)]
    pub budget: Option<NativeBudget>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct NativeInput {
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    /// Engram/context references. Accepted; resolution belongs to the runner.
    #[serde(default)]
    pub context: Vec<Value>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct NativeGeneration {
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub stop: Option<super::Stop>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub mtp_draft_tokens: Option<usize>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct NativeResponseConfig {
    /// `sync` (default), `stream` or `async`.
    #[serde(default)]
    pub mode: Option<String>,
    /// Event names to emit. Absent means every event the backend produces.
    #[serde(default)]
    pub events: Option<Vec<String>>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct NativeBudget {
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_wall_ms: Option<u64>,
}

/// Tool definition in native (`{name, schema}`) or OpenAI
/// (`{type, function}`) shape.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum NativeTool {
    Named(NamedTool),
    OpenAi(Tool),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NamedTool {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub schema: Option<Value>,
    #[serde(default)]
    pub parameters: Option<Value>,
}

impl NativeTool {
    fn into_tool(self) -> Tool {
        match self {
            NativeTool::OpenAi(tool) => tool,
            NativeTool::Named(named) => Tool {
                kind: "function".to_string(),
                function: FunctionDefinition {
                    name: named.name,
                    description: named.description,
                    parameters: named.schema.or(named.parameters),
                    strict: None,
                },
            },
        }
    }
}

/// The three response modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseMode {
    Sync,
    Stream,
    Async,
}

impl ResponseMode {
    fn parse(request: &NativeRequest) -> Result<Self, ApiError> {
        match request.response.mode.as_deref().unwrap_or("sync") {
            "sync" => Ok(ResponseMode::Sync),
            "stream" => Ok(ResponseMode::Stream),
            "async" => Ok(ResponseMode::Async),
            other => Err(ApiError::bad_request(format!(
                "Unsupported response.mode `{other}`; expected sync, stream or async."
            ))),
        }
    }
}

// ---------------------------------------------------------------------------
// Sync response
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeToolCall {
    pub call_id: String,
    pub name: String,
    /// Parsed JSON arguments when the model emitted valid JSON, otherwise the
    /// raw string.
    pub arguments: Value,
}

impl NativeToolCall {
    fn from_tool_call(call: ToolCall) -> Self {
        let arguments = serde_json::from_str(&call.function.arguments)
            .unwrap_or_else(|_| Value::String(call.function.arguments.clone()));
        Self {
            call_id: call.id,
            name: call.function.name,
            arguments,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeSyncResponse {
    pub protocol: String,
    pub session_id: String,
    pub model: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<NativeToolCall>>,
    pub stop_reason: String,
    pub usage: Usage,
}

// ---------------------------------------------------------------------------
// Event wire format
// ---------------------------------------------------------------------------

/// One fully serialised event, ready for SSE or the job history.
#[derive(Debug, Clone)]
pub struct WireEvent {
    pub seq: u64,
    pub kind: String,
    /// Complete JSON data line (envelope + payload, flattened).
    pub data: String,
}

fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

fn wire_event(
    seq: u64,
    session_id: &str,
    job_id: Option<&str>,
    kind: &str,
    payload: Value,
) -> WireEvent {
    let mut body = match payload {
        Value::Object(map) => map,
        other => {
            let mut map = Map::new();
            map.insert("payload".to_string(), other);
            map
        }
    };
    body.insert("seq".to_string(), json!(seq));
    body.insert("ts".to_string(), json!(now_millis()));
    body.insert("session_id".to_string(), json!(session_id));
    body.insert("job_id".to_string(), json!(job_id));
    body.insert("type".to_string(), json!(kind));
    WireEvent {
        seq,
        kind: kind.to_string(),
        data: Value::Object(body).to_string(),
    }
}

fn mandatory_event(kind: &str) -> bool {
    matches!(kind, "session.started" | "usage" | "done" | "error")
}

/// Builds filtered native events and owns the sequence counter.
#[derive(Debug, Clone)]
struct NativeEmitter {
    seq: Arc<AtomicU64>,
    session_id: String,
    job_id: Option<String>,
    requested: Option<HashSet<String>>,
}

impl NativeEmitter {
    fn new(
        seq: Arc<AtomicU64>,
        session_id: String,
        job_id: Option<String>,
        requested: Option<HashSet<String>>,
    ) -> Self {
        Self {
            seq,
            session_id,
            job_id,
            requested,
        }
    }

    fn allows(&self, kind: &str) -> bool {
        mandatory_event(kind)
            || self
                .requested
                .as_ref()
                .map(|requested| requested.contains(kind))
                .unwrap_or(true)
    }

    fn event(&mut self, kind: &str, payload: Value) -> Option<WireEvent> {
        if !self.allows(kind) {
            return None;
        }
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        Some(wire_event(
            seq,
            &self.session_id,
            self.job_id.as_deref(),
            kind,
            payload,
        ))
    }
}

fn event_to_sse(event: &WireEvent) -> Event {
    Event::default()
        .id(event.seq.to_string())
        .event(event.kind.clone())
        .data(event.data.clone())
}

fn heartbeat_sse() -> Event {
    Event::default()
        .event("heartbeat")
        .data(json!({ "ts": now_millis(), "type": "heartbeat" }).to_string())
}

// ---------------------------------------------------------------------------
// Job store
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobState {
    Queued,
    Running,
    Completed,
    Cancelled,
    Failed,
}

impl JobState {
    fn is_terminal(self) -> bool {
        matches!(
            self,
            JobState::Completed | JobState::Cancelled | JobState::Failed
        )
    }

    pub fn as_str(self) -> &'static str {
        match self {
            JobState::Queued => "queued",
            JobState::Running => "running",
            JobState::Completed => "completed",
            JobState::Cancelled => "cancelled",
            JobState::Failed => "failed",
        }
    }
}

struct JobInner {
    state: JobState,
    stop_reason: Option<String>,
    usage: Option<Usage>,
    events: Vec<Arc<WireEvent>>,
    created_at: u64,
    finished_at: Option<u64>,
}

impl JobInner {
    fn new() -> Self {
        Self {
            state: JobState::Queued,
            stop_reason: None,
            usage: None,
            events: Vec::new(),
            created_at: now_secs(),
            finished_at: None,
        }
    }
}

/// A bounded, in-memory inference job.
pub struct Job {
    id: String,
    session_id: String,
    seq: Arc<AtomicU64>,
    requested_heartbeat: bool,
    cancelled: AtomicBool,
    inner: Mutex<JobInner>,
    changed: watch::Sender<u64>,
}

impl Job {
    fn new(id: String, session_id: String, requested_heartbeat: bool) -> Self {
        let (changed, _) = watch::channel(0);
        Self {
            id,
            session_id,
            seq: Arc::new(AtomicU64::new(1)),
            requested_heartbeat,
            cancelled: AtomicBool::new(false),
            inner: Mutex::new(JobInner::new()),
            changed,
        }
    }

    fn next_seq(&self) -> u64 {
        self.seq.fetch_add(1, Ordering::Relaxed)
    }

    fn lock_inner(&self) -> std::sync::MutexGuard<'_, JobInner> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn state(&self) -> JobState {
        self.lock_inner().state
    }

    fn is_terminal(&self) -> bool {
        self.state().is_terminal()
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    /// Push an event unless the job is already terminal or cancelled.
    fn push_active(&self, event: WireEvent) -> bool {
        let mut inner = self.lock_inner();
        if inner.state.is_terminal() || self.cancelled.load(Ordering::Relaxed) {
            return false;
        }
        let seq = event.seq;
        inner.events.push(Arc::new(event));
        self.changed.send_replace(seq);
        true
    }

    /// Mark the job running unless it was cancelled while queued.
    fn start(&self) -> bool {
        let mut inner = self.lock_inner();
        if inner.state.is_terminal() || self.cancelled.load(Ordering::Relaxed) {
            return false;
        }
        inner.state = JobState::Running;
        true
    }

    fn complete(&self, stop_reason: String, usage: Option<Usage>) {
        let mut inner = self.lock_inner();
        if inner.state.is_terminal() {
            return;
        }
        inner.state = JobState::Completed;
        inner.stop_reason = Some(stop_reason);
        inner.usage = usage;
        inner.finished_at = Some(now_secs());
        // Wake a live events reader so it can observe the terminal state even
        // when the final event and the transition race.
        let seq = inner.events.last().map(|event| event.seq).unwrap_or(0);
        self.changed.send_replace(seq);
    }

    fn fail(&self, reason: String) {
        let mut inner = self.lock_inner();
        if inner.state.is_terminal() {
            return;
        }
        inner.state = JobState::Failed;
        inner.stop_reason = Some(reason);
        inner.finished_at = Some(now_secs());
        let seq = inner.events.last().map(|event| event.seq).unwrap_or(0);
        self.changed.send_replace(seq);
    }

    /// Cancel under the same lock the worker uses to push, so no event can be
    /// appended after the terminal `done`.
    fn cancel(&self) -> bool {
        let mut inner = self.lock_inner();
        if inner.state.is_terminal() {
            return false;
        }
        self.cancelled.store(true, Ordering::Relaxed);
        let seq = self.next_seq();
        let event = wire_event(
            seq,
            &self.session_id,
            Some(&self.id),
            "done",
            json!({ "stop_reason": "cancelled", "cancelled": true }),
        );
        inner.events.push(Arc::new(event));
        inner.state = JobState::Cancelled;
        inner.stop_reason = Some("cancelled".to_string());
        inner.finished_at = Some(now_secs());
        self.changed.send_replace(seq);
        true
    }

    fn first_event_after(&self, seq: u64) -> Option<WireEvent> {
        let inner = self.lock_inner();
        inner
            .events
            .iter()
            .find(|event| event.seq > seq)
            .map(|event| (**event).clone())
    }

    fn snapshot(&self) -> Value {
        let inner = self.lock_inner();
        json!({
            "protocol": PROTOCOL,
            "job_id": self.id,
            "session_id": self.session_id,
            "state": inner.state.as_str(),
            "stop_reason": inner.stop_reason,
            "usage": inner.usage,
            "created_at": inner.created_at,
            "finished_at": inner.finished_at,
            "events_url": format!("/native/v1/jobs/{}/events", self.id),
            "last_seq": inner.events.last().map(|event| event.seq).unwrap_or(0),
        })
    }
}

enum JobLookup {
    Live(Arc<Job>),
    Gone,
    Unknown,
}

struct JobStoreInner {
    jobs: HashMap<String, Arc<Job>>,
    order: VecDeque<String>,
    idempotency: HashMap<String, String>,
    evicted: VecDeque<String>,
    evicted_set: HashSet<String>,
}

/// Bounded job queue with idempotency, retention and tombstones.
pub struct JobStore {
    capacity: usize,
    retention: Duration,
    inner: Mutex<JobStoreInner>,
}

impl Default for JobStore {
    fn default() -> Self {
        Self::new(DEFAULT_JOB_CAPACITY, DEFAULT_JOB_RETENTION)
    }
}

impl JobStore {
    pub fn new(capacity: usize, retention: Duration) -> Self {
        Self {
            capacity,
            retention,
            inner: Mutex::new(JobStoreInner {
                jobs: HashMap::new(),
                order: VecDeque::new(),
                idempotency: HashMap::new(),
                evicted: VecDeque::new(),
                evicted_set: HashSet::new(),
            }),
        }
    }

    fn lock_inner(&self) -> std::sync::MutexGuard<'_, JobStoreInner> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Evict finished jobs older than the retention window and record
    /// tombstones. Called under the store lock.
    fn sweep(inner: &mut JobStoreInner, retention: Duration) {
        let now = now_secs();
        let retention_secs = retention.as_secs();
        let mut keep = VecDeque::with_capacity(inner.order.len());
        while let Some(id) = inner.order.pop_front() {
            let expired = inner
                .jobs
                .get(&id)
                .map(|job| {
                    let job_inner = job.lock_inner();
                    job_inner.state.is_terminal()
                        && job_inner
                            .finished_at
                            .map(|finished| now >= finished.saturating_add(retention_secs))
                            .unwrap_or(false)
                })
                .unwrap_or(false);
            if expired {
                inner.jobs.remove(&id);
                inner
                    .idempotency
                    .retain(|_, value| value.as_str() != id.as_str());
                inner.evicted.push_back(id.clone());
                inner.evicted_set.insert(id);
                while inner.evicted.len() > EVICTED_TOMBSTONES {
                    if let Some(old) = inner.evicted.pop_front() {
                        inner.evicted_set.remove(&old);
                    }
                }
            } else {
                keep.push_back(id);
            }
        }
        inner.order = keep;
    }

    /// Admit a job, reusing an idempotent retry, or refuse over capacity.
    fn admit(
        &self,
        idempotency_key: Option<String>,
        job_id: String,
        session_id: String,
        requested_heartbeat: bool,
    ) -> Result<(Arc<Job>, bool), ()> {
        let mut inner = self.lock_inner();
        Self::sweep(&mut inner, self.retention);
        if let Some(key) = idempotency_key.as_deref() {
            if let Some(existing) = inner
                .idempotency
                .get(key)
                .and_then(|id| inner.jobs.get(id).map(Arc::clone))
            {
                return Ok((existing, false));
            }
        }
        if inner.jobs.len() >= self.capacity {
            return Err(());
        }
        let job = Arc::new(Job::new(job_id.clone(), session_id, requested_heartbeat));
        inner.jobs.insert(job_id.clone(), Arc::clone(&job));
        inner.order.push_back(job_id.clone());
        if let Some(key) = idempotency_key {
            inner.idempotency.insert(key, job_id);
        }
        Ok((job, true))
    }

    fn get(&self, id: &str) -> JobLookup {
        let mut inner = self.lock_inner();
        Self::sweep(&mut inner, self.retention);
        if let Some(job) = inner.jobs.get(id) {
            JobLookup::Live(Arc::clone(job))
        } else if inner.evicted_set.contains(id) {
            JobLookup::Gone
        } else {
            JobLookup::Unknown
        }
    }
}

// ---------------------------------------------------------------------------
// Routes
// ---------------------------------------------------------------------------

/// Native routes, mounted next to the OpenAI ones. The state type is applied
/// by the caller.
pub(crate) fn routes() -> axum::Router<AppState> {
    use axum::routing::{delete, get, post};
    axum::Router::new()
        .route("/native/v1/capabilities", get(capabilities))
        .route("/native/v1/respond", post(respond))
        .route("/native/v1/jobs/{id}", get(get_job))
        .route("/native/v1/jobs/{id}/events", get(job_events))
        .route("/native/v1/jobs/{id}", delete(cancel_job))
}

fn effective_capabilities(state: &AppState) -> NativeCapabilities {
    let mut capabilities = {
        let handler = lock_handler(&state.handler);
        handler.native_capabilities()
    };
    capabilities.protocol = PROTOCOL.to_string();
    capabilities.model = state.config.model_name.clone();
    if capabilities.attention_mode.is_empty() {
        capabilities.attention_mode = "unknown".to_string();
    }
    capabilities.events = capabilities.features.supported_events();
    capabilities
}

fn session_started_payload(capabilities: &NativeCapabilities) -> Value {
    json!({
        "model": capabilities.model,
        "checkpoint": capabilities.checkpoint,
        "attention_mode": capabilities.attention_mode,
        "tokenizer": capabilities.tokenizer_id,
        "mtp": capabilities.mtp,
        "protocol": PROTOCOL,
    })
}

async fn capabilities(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(error) = check_auth(&state, &headers) {
        return error.into_response();
    }
    let mut capabilities = effective_capabilities(&state);
    let ready = lock_handler(&state.handler).ready();
    if !ready {
        // Nothing is loaded, so there is no checkpoint or context to describe.
        capabilities.checkpoint = None;
        capabilities.context_length = None;
        capabilities.mtp = None;
    }
    Json(capabilities).into_response()
}

fn validate_features(
    request: &NativeRequest,
    capabilities: &NativeCapabilities,
) -> Result<(), ApiError> {
    for (name, value) in &request.features {
        let require = |capability: bool| -> Result<(), ApiError> {
            if capability {
                Ok(())
            } else {
                Err(ApiError::unsupported_feature(format!("features.{name}")))
            }
        };
        match name.as_str() {
            "plan" => match value.as_bool() {
                Some(true) => require(capabilities.features.plan)?,
                Some(false) => {}
                None => return Err(ApiError::bad_request("features.plan must be a boolean.")),
            },
            "delegate" => match value.as_bool() {
                Some(true) => require(capabilities.features.delegate)?,
                Some(false) => {}
                None => {
                    return Err(ApiError::bad_request(
                        "features.delegate must be a boolean.",
                    ))
                }
            },
            "citations" => match value.as_bool() {
                Some(true) => require(capabilities.features.citations)?,
                Some(false) => {}
                None => {
                    return Err(ApiError::bad_request(
                        "features.citations must be a boolean.",
                    ))
                }
            },
            "uncertainty" => match value.as_bool() {
                Some(true) => require(capabilities.features.uncertainty)?,
                Some(false) => {}
                None => {
                    return Err(ApiError::bad_request(
                        "features.uncertainty must be a boolean.",
                    ))
                }
            },
            "trace" => match value.as_bool() {
                Some(_) => {}
                None => return Err(ApiError::bad_request("features.trace must be a boolean.")),
            },
            "memory" => match value.as_str() {
                Some("off") => {}
                Some("server") | Some("client") => require(capabilities.features.memory)?,
                _ => {
                    return Err(ApiError::bad_request(
                        "features.memory must be \"off\", \"server\" or \"client\".",
                    ))
                }
            },
            _ => return Err(ApiError::unsupported_feature(format!("features.{name}"))),
        }
    }

    if let Some(events) = &request.response.events {
        for (index, event) in events.iter().enumerate() {
            if !KNOWN_EVENTS.contains(&event.as_str())
                || !capabilities.features.supports_event(event)
            {
                return Err(ApiError::unsupported_feature(format!(
                    "response.events[{index}] ({event})"
                )));
            }
        }
    }
    Ok(())
}

fn to_chat_request(
    request: &NativeRequest,
    capabilities: &NativeCapabilities,
) -> Result<ChatCompletionRequest, ApiError> {
    if request.input.messages.is_empty() {
        return Err(ApiError::bad_request("`input.messages` must not be empty."));
    }
    if let Some(draft_tokens) = request.generation.mtp_draft_tokens {
        if draft_tokens > 0 && capabilities.mtp.is_none() {
            return Err(ApiError::unsupported_feature("generation.mtp_draft_tokens"));
        }
    }
    let budget_tokens = request.budget.as_ref().and_then(|budget| budget.max_tokens);
    let max_tokens = budget_tokens
        .into_iter()
        .chain(request.generation.max_tokens)
        .min()
        .unwrap_or(super::DEFAULT_MAX_TOKENS)
        .max(1);
    let tools: Vec<Tool> = request
        .tools
        .iter()
        .cloned()
        .map(NativeTool::into_tool)
        .collect();
    Ok(ChatCompletionRequest {
        model: None,
        messages: request.input.messages.clone(),
        tools: (!tools.is_empty()).then_some(tools),
        tool_choice: None,
        temperature: request.generation.temperature,
        top_p: request.generation.top_p,
        top_k: request.generation.top_k,
        max_tokens: Some(max_tokens),
        stop: request.generation.stop.clone(),
        stream: true,
        stream_options: None,
        seed: request.generation.seed,
        n: Some(1),
        response_format: None,
        presence_penalty: None,
        frequency_penalty: None,
        repetition_penalty: request.generation.repetition_penalty,
        logprobs: None,
    })
}

async fn respond(
    State(state): State<AppState>,
    headers: HeaderMap,
    payload: Result<Json<NativeRequest>, JsonRejection>,
) -> Response {
    if let Err(error) = check_auth(&state, &headers) {
        return error.into_response();
    }
    let Json(request) = match payload {
        Ok(payload) => payload,
        Err(rejection) => return super::json_rejection(rejection).into_response(),
    };
    if !request.protocol.is_empty() && request.protocol != PROTOCOL {
        return ApiError::bad_request(format!(
            "Unsupported protocol `{}`; this server speaks `{PROTOCOL}`.",
            request.protocol
        ))
        .into_response();
    }
    let mode = match ResponseMode::parse(&request) {
        Ok(mode) => mode,
        Err(error) => return error.into_response(),
    };
    if let Err(error) = ensure_ready(&state) {
        return error.into_response();
    }
    let capabilities = effective_capabilities(&state);
    if let Err(error) = validate_features(&request, &capabilities) {
        return error.into_response();
    }
    let chat = match to_chat_request(&request, &capabilities) {
        Ok(chat) => chat,
        Err(error) => return error.into_response(),
    };

    match mode {
        ResponseMode::Sync => respond_sync(state, request, capabilities, chat).await,
        ResponseMode::Stream => respond_stream(state, request, capabilities, chat),
        ResponseMode::Async => respond_async(state, &headers, request, capabilities, chat).await,
    }
}

async fn respond_sync(
    state: AppState,
    request: NativeRequest,
    capabilities: NativeCapabilities,
    chat: ChatCompletionRequest,
) -> Response {
    let session_id = request
        .session_id
        .clone()
        .unwrap_or_else(|| request_id("sess"));
    let handler = state.handler.clone();
    let joined = tokio::task::spawn_blocking(move || {
        let mut handler = lock_handler(&handler);
        handler.chat_completion(&chat)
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
    let tool_calls = (!output.tool_calls.is_empty()).then(|| {
        output
            .tool_calls
            .into_iter()
            .map(NativeToolCall::from_tool_call)
            .collect()
    });
    Json(NativeSyncResponse {
        protocol: PROTOCOL.to_string(),
        session_id,
        model: capabilities.model,
        content: output.text,
        tool_calls,
        stop_reason: output.finish_reason,
        usage,
    })
    .into_response()
}

fn requested_event_set(request: &NativeRequest) -> Option<HashSet<String>> {
    request
        .response
        .events
        .as_ref()
        .map(|events| events.iter().cloned().collect())
}

fn respond_stream(
    state: AppState,
    request: NativeRequest,
    capabilities: NativeCapabilities,
    chat: ChatCompletionRequest,
) -> Response {
    let session_id = request
        .session_id
        .clone()
        .unwrap_or_else(|| request_id("sess"));
    let requested = requested_event_set(&request);
    let heartbeat = request
        .response
        .events
        .as_ref()
        .map(|events| events.iter().any(|event| event == "heartbeat"))
        .unwrap_or(false);
    let (tx, rx) = mpsc::unbounded_channel::<WireEvent>();
    let mut emitter = NativeEmitter::new(Arc::new(AtomicU64::new(1)), session_id, None, requested);
    if let Some(event) = emitter.event("session.started", session_started_payload(&capabilities)) {
        let _ = tx.send(event);
    }
    let handler = state.handler.clone();
    tokio::spawn(run_generation(
        handler,
        chat,
        emitter,
        GenerationSink::Stream(tx),
    ));

    // `heartbeat` is only meaningful for replayable job streams; here the
    // transport keep-alive already holds the connection open.
    let _ = heartbeat;
    let body =
        UnboundedReceiverStream::new(rx).map(|event| Ok::<Event, Infallible>(event_to_sse(&event)));
    Sse::new(body)
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn respond_async(
    state: AppState,
    headers: &HeaderMap,
    request: NativeRequest,
    capabilities: NativeCapabilities,
    chat: ChatCompletionRequest,
) -> Response {
    let session_id = request
        .session_id
        .clone()
        .unwrap_or_else(|| request_id("sess"));
    let requested = requested_event_set(&request);
    let heartbeat = request
        .response
        .events
        .as_ref()
        .map(|events| events.iter().any(|event| event == "heartbeat"))
        .unwrap_or(false);
    let idempotency_key = headers
        .get("idempotency-key")
        .and_then(|value| value.to_str().ok())
        .map(|key| format!("{}:{}", request.project_id.as_deref().unwrap_or(""), key));

    let job_id = request_id("job");
    let (job, created) =
        match state
            .jobs
            .admit(idempotency_key, job_id, session_id.clone(), heartbeat)
        {
            Ok(admitted) => admitted,
            Err(()) => {
                let mut response = ApiError::too_many_requests(
                    "The native job queue is full. Retry after the indicated delay.",
                )
                .into_response();
                response
                    .headers_mut()
                    .insert(RETRY_AFTER, HeaderValue::from_static("1"));
                return response;
            }
        };

    if created {
        let mut emitter = NativeEmitter::new(
            Arc::clone(&job.seq),
            session_id,
            Some(job.id.clone()),
            requested,
        );
        if let Some(event) =
            emitter.event("session.started", session_started_payload(&capabilities))
        {
            job.push_active(event);
        }
        let handler = state.handler.clone();
        let job_for_task = Arc::clone(&job);
        tokio::spawn(async move {
            run_generation(handler, chat, emitter, GenerationSink::Job(job_for_task)).await;
        });
    }

    let events_url = format!("/native/v1/jobs/{}/events", job.id);
    let body = Json(json!({
        "protocol": PROTOCOL,
        "job_id": job.id,
        "events_url": events_url,
        "state": job.state().as_str(),
    }));
    let mut response = (StatusCode::ACCEPTED, body).into_response();
    if let Ok(location) = HeaderValue::from_str(&events_url) {
        response.headers_mut().insert(LOCATION, location);
    }
    response
}

async fn get_job(
    State(state): State<AppState>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if let Err(error) = check_auth(&state, &headers) {
        return error.into_response();
    }
    match state.jobs.get(&id) {
        JobLookup::Live(job) => Json(job.snapshot()).into_response(),
        JobLookup::Gone => ApiError::gone(format!("Job `{id}` was evicted.")).into_response(),
        JobLookup::Unknown => ApiError::not_found(format!("Unknown job `{id}`.")).into_response(),
    }
}

async fn cancel_job(
    State(state): State<AppState>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if let Err(error) = check_auth(&state, &headers) {
        return error.into_response();
    }
    match state.jobs.get(&id) {
        JobLookup::Live(job) => {
            job.cancel();
            Json(json!({
                "protocol": PROTOCOL,
                "job_id": job.id,
                "state": job.state().as_str(),
                "cancelled": true,
            }))
            .into_response()
        }
        JobLookup::Gone => ApiError::gone(format!("Job `{id}` was evicted.")).into_response(),
        JobLookup::Unknown => ApiError::not_found(format!("Unknown job `{id}`.")).into_response(),
    }
}

async fn job_events(
    State(state): State<AppState>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if let Err(error) = check_auth(&state, &headers) {
        return error.into_response();
    }
    let job = match state.jobs.get(&id) {
        JobLookup::Live(job) => job,
        JobLookup::Gone => {
            return ApiError::gone(format!("Job `{id}` was evicted.")).into_response()
        }
        JobLookup::Unknown => {
            return ApiError::not_found(format!("Unknown job `{id}`.")).into_response()
        }
    };
    let after = match headers.get("last-event-id") {
        Some(value) => match value
            .to_str()
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
        {
            Some(seq) => seq,
            None => {
                return ApiError::bad_request("`Last-Event-ID` must be a sequence number.")
                    .into_response()
            }
        },
        None => 0,
    };
    let heartbeat = job.requested_heartbeat;
    Sse::new(job_event_stream(job, after, heartbeat))
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn job_event_stream(
    job: Arc<Job>,
    after: u64,
    heartbeat: bool,
) -> impl Stream<Item = Result<Event, Infallible>> {
    stream::unfold(
        (job, after, heartbeat),
        |(job, after, heartbeat)| async move {
            loop {
                if let Some(event) = job.first_event_after(after) {
                    let seq = event.seq;
                    return Some((Ok(event_to_sse(&event)), (job, seq, heartbeat)));
                }
                if job.is_terminal() {
                    return None;
                }
                let mut rx = job.changed.subscribe();
                {
                    let latest = *rx.borrow_and_update();
                    if latest > after {
                        continue;
                    }
                }
                match tokio::time::timeout(HEARTBEAT_INTERVAL, rx.changed()).await {
                    Ok(Ok(())) => continue,
                    Ok(Err(_)) => return None,
                    Err(_) => {
                        if heartbeat {
                            return Some((Ok(heartbeat_sse()), (job, after, heartbeat)));
                        }
                    }
                }
            }
        },
    )
}

// ---------------------------------------------------------------------------
// Generation driver
// ---------------------------------------------------------------------------

enum GenerationSink {
    Stream(mpsc::UnboundedSender<WireEvent>),
    Job(Arc<Job>),
}

impl GenerationSink {
    fn emit(&self, event: WireEvent) -> bool {
        match self {
            GenerationSink::Stream(tx) => tx.send(event).is_ok(),
            GenerationSink::Job(job) => job.push_active(event),
        }
    }

    fn is_cancelled(&self) -> bool {
        match self {
            GenerationSink::Stream(_) => false,
            GenerationSink::Job(job) => job.is_cancelled(),
        }
    }

    fn job(&self) -> Option<&Arc<Job>> {
        match self {
            GenerationSink::Stream(_) => None,
            GenerationSink::Job(job) => Some(job),
        }
    }
}

/// Consume the backend stream once and project it onto either SSE or a job.
async fn run_generation(
    handler: SharedHandler,
    chat: ChatCompletionRequest,
    mut emitter: NativeEmitter,
    sink: GenerationSink,
) {
    if let Some(job) = sink.job() {
        if !job.start() {
            return;
        }
    }

    let (tx, mut rx) = mpsc::unbounded_channel::<StreamEvent>();
    let joined = tokio::task::spawn_blocking(move || {
        let mut handler = lock_handler(&handler);
        handler.chat_completion_stream(&chat, tx)
    });

    let mut terminal = false;
    while !sink.is_cancelled() {
        let Some(event) = rx.recv().await else {
            break;
        };
        match event {
            StreamEvent::Content(text) => {
                if let Some(event) = emitter.event("token", json!({ "text": text })) {
                    if !sink.emit(event) {
                        terminal = true;
                        break;
                    }
                }
            }
            StreamEvent::ToolCalls(calls) => {
                for call in calls {
                    let native = NativeToolCall::from_tool_call(call);
                    let payload = json!({
                        "call_id": native.call_id,
                        "name": native.name,
                        "arguments": native.arguments,
                    });
                    if let Some(event) = emitter.event("tool_call", payload) {
                        if !sink.emit(event) {
                            terminal = true;
                            break;
                        }
                    }
                }
                if terminal {
                    break;
                }
            }
            StreamEvent::Native(native) => {
                if let Some(event) = emitter.event(native.event_type(), native.payload()) {
                    if !sink.emit(event) {
                        terminal = true;
                        break;
                    }
                }
            }
            StreamEvent::Finish {
                finish_reason,
                usage,
            } => {
                let usage_event = emitter.event(
                    "usage",
                    json!({
                        "prompt_tokens": usage.prompt_tokens,
                        "completion_tokens": usage.completion_tokens,
                        "total_tokens": usage.total_tokens,
                    }),
                );
                if let Some(event) = usage_event {
                    if !sink.emit(event) {
                        terminal = true;
                        break;
                    }
                }
                let done_payload = json!({
                    "stop_reason": finish_reason,
                    "usage": {
                        "prompt_tokens": usage.prompt_tokens,
                        "completion_tokens": usage.completion_tokens,
                        "total_tokens": usage.total_tokens,
                    },
                });
                if let Some(event) = emitter.event("done", done_payload) {
                    if !sink.emit(event) {
                        terminal = true;
                        break;
                    }
                }
                if let Some(job) = sink.job() {
                    job.complete(finish_reason, Some(usage));
                }
                terminal = true;
                break;
            }
            StreamEvent::Error(message) => {
                if let Some(event) = emitter.event(
                    "error",
                    json!({
                        "code": "backend_error",
                        "message": message,
                        "retryable": false,
                    }),
                ) {
                    sink.emit(event);
                }
                if let Some(job) = sink.job() {
                    job.fail("backend_error".to_string());
                }
                terminal = true;
                break;
            }
        }
    }

    if sink.is_cancelled() {
        // `DELETE` already wrote the terminal `done` under the job lock.
        return;
    }

    // The backend sends its terminal event explicitly. If the channel closed
    // without one, say so rather than pretending the answer finished.
    if !terminal {
        let message = match joined.await {
            Ok(Ok(())) => "backend closed the stream without a terminal event".to_string(),
            Ok(Err(error)) => error.message,
            Err(error) => format!("generation task failed: {error}"),
        };
        if let Some(event) = emitter.event(
            "error",
            json!({
                "code": "incomplete_stream",
                "message": message,
                "retryable": false,
            }),
        ) {
            sink.emit(event);
        }
        if let Some(job) = sink.job() {
            job.fail("incomplete_stream".to_string());
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use std::sync::atomic::AtomicUsize;
    use tower::ServiceExt;

    struct FakeBackend {
        text: String,
        tool_calls: Vec<ToolCall>,
        capabilities: NativeCapabilities,
        token_delay: Duration,
        ready: bool,
        calls: Arc<AtomicUsize>,
    }

    impl FakeBackend {
        fn new(text: &str, capabilities: NativeCapabilities) -> Self {
            Self {
                text: text.to_string(),
                tool_calls: Vec::new(),
                capabilities,
                token_delay: Duration::ZERO,
                ready: true,
                calls: Arc::new(AtomicUsize::new(0)),
            }
        }

        fn with_tool_call(mut self, name: &str, arguments: &str) -> Self {
            self.tool_calls
                .push(ToolCall::new(name, arguments, "call_test"));
            self
        }

        fn slow(mut self, delay_ms: u64) -> Self {
            self.token_delay = Duration::from_millis(delay_ms);
            self
        }

        fn generate(&self) -> super::super::GenerationOutput {
            let prompt_tokens = 7;
            let completion_tokens = self.text.split_whitespace().count().max(1);
            super::super::GenerationOutput {
                text: self.text.clone(),
                tool_calls: self.tool_calls.clone(),
                finish_reason: if self.tool_calls.is_empty() {
                    "stop".to_string()
                } else {
                    "tool_calls".to_string()
                },
                prompt_tokens,
                completion_tokens,
            }
        }
    }

    impl super::super::ApiHandler for FakeBackend {
        fn ready(&self) -> bool {
            self.ready
        }

        fn list_models(&self) -> Vec<super::super::ModelInfo> {
            Vec::new()
        }

        fn chat_completion(
            &mut self,
            _req: &ChatCompletionRequest,
        ) -> Result<super::super::GenerationOutput, ApiError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(self.generate())
        }

        fn completion(
            &mut self,
            _req: &super::super::CompletionRequest,
        ) -> Result<super::super::GenerationOutput, ApiError> {
            Ok(self.generate())
        }

        fn chat_completion_stream(
            &mut self,
            _req: &ChatCompletionRequest,
            tx: mpsc::UnboundedSender<StreamEvent>,
        ) -> Result<(), ApiError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let words: Vec<String> = self.text.split_inclusive(' ').map(str::to_string).collect();
            for word in words {
                if self.token_delay > Duration::ZERO {
                    std::thread::sleep(self.token_delay);
                }
                let _ = tx.send(StreamEvent::Content(word));
            }
            if !self.tool_calls.is_empty() {
                let _ = tx.send(StreamEvent::ToolCalls(self.tool_calls.clone()));
            }
            let output = self.generate();
            let usage = output.usage();
            let _ = tx.send(StreamEvent::Finish {
                finish_reason: output.finish_reason,
                usage,
            });
            Ok(())
        }

        fn native_capabilities(&self) -> NativeCapabilities {
            self.capabilities.clone()
        }
    }

    fn full_capabilities() -> NativeCapabilities {
        let mut capabilities = NativeCapabilities::default();
        capabilities.checkpoint = Some("/models/test.gguf".to_string());
        capabilities.context_length = Some(4096);
        capabilities.tokenizer_id = Some("test-tokenizer".to_string());
        capabilities.attention_mode = "dense".to_string();
        capabilities
    }

    fn test_app(backend: FakeBackend, api_key: Option<&str>) -> axum::Router {
        let state = AppState {
            handler: Arc::new(Mutex::new(Box::new(backend))),
            config: Arc::new(super::super::ApiServerConfig {
                model_name: "ferrisres-test".to_string(),
                api_key: api_key.map(str::to_string),
                ..Default::default()
            }),
            jobs: Arc::new(JobStore::default()),
        };
        super::super::build_router(state)
    }

    fn respond_body(mode: &str, events: Option<&[&str]>, text: &str) -> String {
        let mut value = json!({
            "protocol": PROTOCOL,
            "session_id": "sess-test",
            "input": {
                "messages": [{"role": "user", "content": text}]
            },
            "generation": {"max_tokens": 32},
            "response": {"mode": mode}
        });
        if let Some(events) = events {
            value["response"]["events"] = json!(events);
        }
        value.to_string()
    }

    async fn call(app: &axum::Router, request: Request<Body>) -> (StatusCode, HeaderMap, String) {
        let response = app.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let headers = response.headers().clone();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, headers, String::from_utf8_lossy(&body).to_string())
    }

    fn json_request(method: &str, uri: &str, body: Option<String>) -> Request<Body> {
        let mut builder = Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json");
        if let Some(key) = TEST_KEY {
            builder = builder.header("authorization", format!("Bearer {key}"));
        }
        builder
            .body(body.map(Body::from).unwrap_or_else(Body::empty))
            .unwrap()
    }

    const TEST_KEY: Option<&str> = None;

    fn with_header(mut request: Request<Body>, name: &'static str, value: String) -> Request<Body> {
        request.headers_mut().insert(
            axum::http::HeaderName::from_static(name),
            axum::http::HeaderValue::from_str(&value).unwrap(),
        );
        request
    }

    fn parse_sse(body: &str) -> Vec<(String, String)> {
        let mut events = Vec::new();
        for block in body.split("\n\n") {
            let mut name = None;
            let mut data = None;
            for line in block.lines() {
                if let Some(value) = line.strip_prefix("event: ") {
                    name = Some(value.to_string());
                } else if let Some(value) = line.strip_prefix("data: ") {
                    data = Some(value.to_string());
                }
            }
            if let (Some(name), Some(data)) = (name, data) {
                events.push((name, data));
            }
        }
        events
    }

    fn event_sequence(events: &[(String, String)]) -> Vec<u64> {
        events
            .iter()
            .map(|(_, data)| {
                let value: Value = serde_json::from_str(data).unwrap();
                value["seq"]
                    .as_u64()
                    .unwrap_or_else(|| panic!("event without seq: {data}"))
            })
            .collect()
    }

    #[tokio::test]
    async fn capabilities_reports_the_loaded_model_and_honest_features() {
        let app = test_app(FakeBackend::new("hi", full_capabilities()), None);
        let (status, _, body) =
            call(&app, json_request("GET", "/native/v1/capabilities", None)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let value: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(value["protocol"], PROTOCOL);
        assert_eq!(value["model"], "ferrisres-test");
        assert_eq!(value["checkpoint"], "/models/test.gguf");
        assert_eq!(value["context_length"], 4096);
        assert_eq!(value["tokenizer_id"], "test-tokenizer");
        assert_eq!(value["attention_mode"], "dense");
        assert_eq!(value["features"]["tool_calls"], true);
        // The fake backend cannot produce any of these.
        assert_eq!(value["features"]["plan"], false);
        assert_eq!(value["features"]["citations"], false);
        assert_eq!(value["features"]["memory"], false);
        assert_eq!(value["features"]["uncertainty"], false);
        assert_eq!(value["features"]["draft"], false);
        assert!(value["mtp"].is_null());
        assert!(value["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|event| event == "done"));
    }

    #[tokio::test]
    async fn sync_returns_content_and_usage() {
        let app = test_app(FakeBackend::new("Hello world.", full_capabilities()), None);
        let (status, _, body) = call(
            &app,
            json_request(
                "POST",
                "/native/v1/respond",
                Some(respond_body("sync", None, "Say hello")),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let value: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(value["protocol"], PROTOCOL);
        assert_eq!(value["session_id"], "sess-test");
        assert_eq!(value["content"], "Hello world.");
        assert_eq!(value["stop_reason"], "stop");
        assert_eq!(value["usage"]["prompt_tokens"], 7);
        assert_eq!(value["usage"]["completion_tokens"], 2);
        assert_eq!(value["usage"]["total_tokens"], 9);
        assert!(value["tool_calls"].is_null());
    }

    #[tokio::test]
    async fn stream_emits_ordered_typed_events_ending_in_done() {
        let app = test_app(FakeBackend::new("one two three", full_capabilities()), None);
        let (status, headers, body) = call(
            &app,
            json_request(
                "POST",
                "/native/v1/respond",
                Some(respond_body("stream", None, "count")),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(
            headers.get("content-type").and_then(|v| v.to_str().ok()),
            Some("text/event-stream")
        );
        let events = parse_sse(&body);
        let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names.first(), Some(&"session.started"));
        assert_eq!(names.last(), Some(&"done"));
        let tokens: Vec<&str> = names
            .iter()
            .copied()
            .filter(|name| *name == "token")
            .collect();
        assert_eq!(tokens.len(), 3, "{names:?}");
        let usage_index = names.iter().position(|name| *name == "usage").unwrap();
        let done_index = names.iter().position(|name| *name == "done").unwrap();
        assert!(usage_index < done_index, "{names:?}");
        let seqs = event_sequence(&events);
        assert!(seqs.windows(2).all(|pair| pair[0] < pair[1]), "{seqs:?}");
        let done_data: Value = serde_json::from_str(&events.last().unwrap().1).unwrap();
        assert_eq!(done_data["stop_reason"], "stop");
        assert_eq!(done_data["type"], "done");
        assert_eq!(done_data["job_id"], Value::Null);
    }

    #[tokio::test]
    async fn stream_emits_tool_call_events() {
        let backend = FakeBackend::new("Calling.", full_capabilities())
            .with_tool_call("memory_store", r#"{"text":"x"}"#);
        let app = test_app(backend, None);
        let (status, _, body) = call(
            &app,
            json_request(
                "POST",
                "/native/v1/respond",
                Some(respond_body("stream", None, "remember")),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let events = parse_sse(&body);
        let tool_event = events
            .iter()
            .find(|(name, _)| name == "tool_call")
            .expect("tool_call event");
        let data: Value = serde_json::from_str(&tool_event.1).unwrap();
        assert_eq!(data["name"], "memory_store");
        assert_eq!(data["call_id"], "call_test");
        assert_eq!(data["arguments"]["text"], "x");
    }

    #[tokio::test]
    async fn async_job_returns_202_and_events_replay_from_last_event_id() {
        let app = test_app(
            FakeBackend::new("alpha beta gamma", full_capabilities()),
            None,
        );
        let (status, headers, body) = call(
            &app,
            json_request(
                "POST",
                "/native/v1/respond",
                Some(respond_body("async", None, "replay")),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        let created: Value = serde_json::from_str(&body).unwrap();
        let job_id = created["job_id"].as_str().unwrap().to_string();
        let expected_location = format!("/native/v1/jobs/{job_id}/events");
        assert_eq!(
            headers.get("location").and_then(|v| v.to_str().ok()),
            Some(expected_location.as_str())
        );
        assert_eq!(created["state"], "queued");
        assert_eq!(
            created["events_url"],
            format!("/native/v1/jobs/{job_id}/events")
        );

        // The job runs in the background; wait for its terminal state.
        wait_for_state(&app, &job_id, "completed").await;

        let (status, _, body) = call(
            &app,
            json_request("GET", &format!("/native/v1/jobs/{job_id}/events"), None),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let events = parse_sse(&body);
        let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names.first(), Some(&"session.started"));
        assert_eq!(names.last(), Some(&"done"));
        assert_eq!(
            names.iter().filter(|name| **name == "token").count(),
            3,
            "{names:?}"
        );

        // Reconnect from the third event: nothing at or before it is replayed.
        let seqs = event_sequence(&events);
        let after = seqs[2];
        let request = with_header(
            json_request("GET", &format!("/native/v1/jobs/{job_id}/events"), None),
            "last-event-id",
            after.to_string(),
        );
        let (status, _, body) = call(&app, request).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let replayed = parse_sse(&body);
        assert!(!replayed.is_empty());
        let replayed_seqs = event_sequence(&replayed);
        assert_eq!(replayed_seqs.first(), Some(&(after + 1)));
        assert!(
            replayed_seqs.iter().all(|seq| *seq > after),
            "{replayed_seqs:?}"
        );
        assert_eq!(replayed.last().map(|(name, _)| name.as_str()), Some("done"));
    }

    #[tokio::test]
    async fn events_endpoint_tails_a_running_job() {
        let app = test_app(
            FakeBackend::new("one two three", full_capabilities()).slow(40),
            None,
        );
        let (status, _, body) = call(
            &app,
            json_request(
                "POST",
                "/native/v1/respond",
                Some(respond_body("async", None, "tail me")),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        let job_id = serde_json::from_str::<Value>(&body).unwrap()["job_id"]
            .as_str()
            .unwrap()
            .to_string();

        // Subscribe while the job is still generating; the SSE body ends only
        // at the terminal event.
        let (status, _, body) = call(
            &app,
            json_request("GET", &format!("/native/v1/jobs/{job_id}/events"), None),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let events = parse_sse(&body);
        let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names.first(), Some(&"session.started"));
        assert_eq!(
            names.iter().filter(|name| **name == "token").count(),
            3,
            "{names:?}"
        );
        assert_eq!(names.last(), Some(&"done"));
    }

    #[tokio::test]
    async fn idempotency_key_returns_the_same_job() {
        let app = test_app(FakeBackend::new("hello", full_capabilities()), None);
        let body = respond_body("async", None, "idempotent");
        let first = call(
            &app,
            with_header(
                json_request("POST", "/native/v1/respond", Some(body.clone())),
                "idempotency-key",
                "key-1".to_string(),
            ),
        )
        .await;
        let second = call(
            &app,
            with_header(
                json_request("POST", "/native/v1/respond", Some(body)),
                "idempotency-key",
                "key-1".to_string(),
            ),
        )
        .await;
        assert_eq!(first.0, StatusCode::ACCEPTED);
        assert_eq!(second.0, StatusCode::ACCEPTED);
        let first: Value = serde_json::from_str(&first.2).unwrap();
        let second: Value = serde_json::from_str(&second.2).unwrap();
        assert_eq!(first["job_id"], second["job_id"]);
    }

    #[tokio::test]
    async fn cancel_is_idempotent_and_ends_in_done_cancelled() {
        let app = test_app(
            FakeBackend::new("one two three four five", full_capabilities()).slow(40),
            None,
        );
        let (status, _, body) = call(
            &app,
            json_request(
                "POST",
                "/native/v1/respond",
                Some(respond_body("async", None, "cancel me")),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        let created: Value = serde_json::from_str(&body).unwrap();
        let job_id = created["job_id"].as_str().unwrap().to_string();

        // Let generation begin before cancelling.
        tokio::time::sleep(Duration::from_millis(20)).await;
        let (status, _, body) = call(
            &app,
            json_request("DELETE", &format!("/native/v1/jobs/{job_id}"), None),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let value: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(value["state"], "cancelled");
        assert_eq!(value["cancelled"], true);

        // A repeated DELETE still succeeds.
        let (status, _, body) = call(
            &app,
            json_request("DELETE", &format!("/native/v1/jobs/{job_id}"), None),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");

        wait_for_state(&app, &job_id, "cancelled").await;
        let (status, _, body) = call(
            &app,
            json_request("GET", &format!("/native/v1/jobs/{job_id}/events"), None),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let events = parse_sse(&body);
        let (last_name, last_data) = events.last().expect("terminal event");
        assert_eq!(last_name, "done");
        let data: Value = serde_json::from_str(last_data).unwrap();
        assert_eq!(data["stop_reason"], "cancelled");
    }

    #[tokio::test]
    async fn over_capacity_returns_429_with_retry_after() {
        let app = test_app(FakeBackend::new("hello", full_capabilities()), None);
        for index in 0..DEFAULT_JOB_CAPACITY {
            let (status, _, body) = call(
                &app,
                json_request(
                    "POST",
                    "/native/v1/respond",
                    Some(respond_body("async", None, &format!("job {index}"))),
                ),
            )
            .await;
            assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        }
        let (status, headers, body) = call(
            &app,
            json_request(
                "POST",
                "/native/v1/respond",
                Some(respond_body("async", None, "one too many")),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");
        assert_eq!(
            headers.get("retry-after").and_then(|v| v.to_str().ok()),
            Some("1")
        );
        let value: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(value["error"]["code"], "job_capacity_exceeded");
    }

    #[tokio::test]
    async fn unsupported_feature_and_event_are_named_400s() {
        let app = test_app(FakeBackend::new("hi", full_capabilities()), None);

        let mut body: Value =
            serde_json::from_str(&respond_body("sync", None, "unsupported")).unwrap();
        body["features"] = json!({"plan": true});
        let (status, _, text) = call(
            &app,
            json_request("POST", "/native/v1/respond", Some(body.to_string())),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
        let value: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["error"]["code"], "unsupported_feature");
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("features.plan"));

        // Unknown feature names are errors too, not silent no-ops.
        let mut body: Value = serde_json::from_str(&respond_body("sync", None, "unknown")).unwrap();
        body["features"] = json!({"telepathy": true});
        let (status, _, text) = call(
            &app,
            json_request("POST", "/native/v1/respond", Some(body.to_string())),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
        let value: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["error"]["code"], "unsupported_feature");
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("telepathy"));

        // A known event the backend cannot produce is rejected, not omitted.
        let mut body: Value =
            serde_json::from_str(&respond_body("stream", Some(&["token", "citation"]), "x"))
                .unwrap();
        body["features"] = json!({});
        let (status, _, text) = call(
            &app,
            json_request("POST", "/native/v1/respond", Some(body.to_string())),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
        let value: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["error"]["code"], "unsupported_feature");
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("citation"));

        // An event name that is not in the protocol at all is also a 400.
        let body = respond_body("stream", Some(&["token", "telepathy"]), "x");
        let (status, _, text) =
            call(&app, json_request("POST", "/native/v1/respond", Some(body))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
        let value: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["error"]["code"], "unsupported_feature");
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("telepathy"));
    }

    #[tokio::test]
    async fn native_events_are_emitted_only_when_the_backend_supplies_them() {
        let mut capabilities = full_capabilities();
        capabilities.features.plan = true;
        let app = test_app(FakeBackend::new("planned", capabilities), None);
        let (status, _, body) = call(
            &app,
            json_request(
                "POST",
                "/native/v1/respond",
                Some(respond_body(
                    "stream",
                    Some(&["plan", "token", "done"]),
                    "plan",
                )),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let events = parse_sse(&body);
        let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
        // The fake backend cannot produce a plan, so none is invented even
        // though the capability claims it can.
        assert!(!names.contains(&"plan"), "{names:?}");
        assert!(names.contains(&"token"));
        assert_eq!(names.last(), Some(&"done"));
    }

    #[tokio::test]
    async fn adapter_equivalence_chat_completions_matches_native_sync() {
        let backend = FakeBackend::new("The answer is 4.", full_capabilities())
            .with_tool_call("math_eval", r#"{"expression":"2+2"}"#);
        let app = test_app(backend, None);

        let openai_body = json!({
            "model": "ferrisres-test",
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "max_tokens": 32,
            "stream": false
        })
        .to_string();
        let (status, _, openai_text) = call(
            &app,
            json_request("POST", "/v1/chat/completions", Some(openai_body)),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{openai_text}");
        let openai: Value = serde_json::from_str(&openai_text).unwrap();

        let native_body = respond_body("sync", None, "What is 2+2?");
        let (status, _, native_text) = call(
            &app,
            json_request("POST", "/native/v1/respond", Some(native_body)),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{native_text}");
        let native: Value = serde_json::from_str(&native_text).unwrap();

        assert_eq!(
            openai["choices"][0]["message"]["content"],
            native["content"]
        );
        assert_eq!(
            openai["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            native["tool_calls"][0]["name"]
        );
        let openai_arguments: Value = serde_json::from_str(
            openai["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(openai_arguments, native["tool_calls"][0]["arguments"]);
        assert_eq!(openai["choices"][0]["finish_reason"], native["stop_reason"]);
    }

    #[tokio::test]
    async fn native_routes_require_bearer_auth() {
        let app = test_app(FakeBackend::new("hi", full_capabilities()), Some("secret"));
        let (status, _, _) = call(
            &app,
            Request::builder()
                .method("GET")
                .uri("/native/v1/capabilities")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);

        let (status, _, _) = call(
            &app,
            Request::builder()
                .method("GET")
                .uri("/native/v1/capabilities")
                .header("authorization", "Bearer secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn retention_evicts_a_finished_job_and_get_returns_410() {
        let state = AppState {
            handler: Arc::new(Mutex::new(Box::new(FakeBackend::new(
                "hi",
                full_capabilities(),
            )))),
            config: Arc::new(super::super::ApiServerConfig::default()),
            jobs: Arc::new(JobStore::new(DEFAULT_JOB_CAPACITY, Duration::ZERO)),
        };
        let app = super::super::build_router(state);
        let (status, _, body) = call(
            &app,
            json_request(
                "POST",
                "/native/v1/respond",
                Some(respond_body("async", None, "evict")),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        let job_id = serde_json::from_str::<Value>(&body).unwrap()["job_id"]
            .as_str()
            .unwrap()
            .to_string();
        // Zero retention evicts a finished job on the next store access, so
        // poll until the tombstone answers `410 Gone`.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let (status, _, body) = call(
                &app,
                json_request("GET", &format!("/native/v1/jobs/{job_id}"), None),
            )
            .await;
            if status == StatusCode::GONE {
                break;
            }
            assert_eq!(status, StatusCode::OK, "{body}");
            assert!(
                tokio::time::Instant::now() < deadline,
                "job {job_id} was never evicted"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    async fn wait_for_state(app: &axum::Router, job_id: &str, wanted: &str) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let (status, _, body) = call(
                app,
                json_request("GET", &format!("/native/v1/jobs/{job_id}"), None),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let value: Value = serde_json::from_str(&body).unwrap();
            if value["state"] == wanted {
                return;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "job {job_id} did not reach {wanted}: {value}"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
}
