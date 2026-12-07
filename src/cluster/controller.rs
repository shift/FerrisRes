//! Cluster controller: node registry, benchmark ingestion, capability-aware
//! placement, and an OpenAI-compatible request proxy.
//!
//! The controller only routes whole requests. It never splits a model across
//! nodes; cross-node tensor/pipeline sharding is a later phase.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::{
    extract::{DefaultBodyLimit, State},
    http::{header::AUTHORIZATION, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::server::ApiError;

use super::{
    missing_models, place, validate_benchmark, BenchmarkSubmission, CapabilitySet,
    HeartbeatRequest, HeartbeatResponse, ModelManifest, NodeRecord, NodeRegistration, NodeSnapshot,
    PlacementDecision, PlacementError, PlacementRequest, PrefetchPlan, RegisterResponse,
    DEFAULT_HEARTBEAT_MS, DEFAULT_HEARTBEAT_TIMEOUT_MS, DEFAULT_REQUEST_TIMEOUT_MS, PROBE_VERSION,
};

/// Controller policy. Everything here is deliberately data, so tests and
/// operators can change limits without touching routing code.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControllerConfig {
    #[serde(default = "default_listen")]
    pub listen: String,
    /// Shared token required from nodes and API clients. Empty disables auth
    /// for loopback-only development; production must set it.
    #[serde(default)]
    pub token: String,
    #[serde(default = "default_heartbeat_timeout")]
    pub heartbeat_timeout_ms: u64,
    #[serde(default = "default_request_timeout")]
    pub request_timeout_ms: u64,
    #[serde(default = "default_max_body")]
    pub max_body_bytes: usize,
    #[serde(default = "default_failover_attempts")]
    pub max_failover_attempts: usize,
    /// Model id to substitute when an OpenAI request says `ferrisres` or omits
    /// `model`. Operators normally point clients at a real node model id.
    #[serde(default)]
    pub default_model: Option<String>,
}

fn default_listen() -> String {
    "0.0.0.0:8090".to_string()
}
fn default_heartbeat_timeout() -> u64 {
    DEFAULT_HEARTBEAT_TIMEOUT_MS
}
fn default_request_timeout() -> u64 {
    DEFAULT_REQUEST_TIMEOUT_MS
}
fn default_max_body() -> usize {
    8 * 1024 * 1024
}
fn default_failover_attempts() -> usize {
    3
}

impl Default for ControllerConfig {
    fn default() -> Self {
        Self {
            listen: default_listen(),
            token: String::new(),
            heartbeat_timeout_ms: default_heartbeat_timeout(),
            request_timeout_ms: default_request_timeout(),
            max_body_bytes: default_max_body(),
            max_failover_attempts: default_failover_attempts(),
            default_model: None,
        }
    }
}

/// Load a JSON policy file, merging it with CLI values. The file is optional;
/// a missing path is an error so a typo never silently changes policy.
pub fn load_config(path: &str) -> anyhow::Result<ControllerConfig> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| anyhow::anyhow!("read controller config {path}: {error}"))?;
    let config: ControllerConfig = serde_json::from_str(&text)
        .map_err(|error| anyhow::anyhow!("parse controller config {path}: {error}"))?;
    Ok(config)
}

#[derive(Debug, Clone)]
struct CachedResponse {
    status: u16,
    content_type: Option<String>,
    body: Vec<u8>,
    node_id: String,
    backend: String,
}

#[derive(Default)]
struct Idempotency {
    entries: HashMap<String, CachedResponse>,
    order: VecDeque<String>,
}

const IDEMPOTENCY_CAPACITY: usize = 1024;

impl Idempotency {
    fn get(&self, key: &str) -> Option<&CachedResponse> {
        self.entries.get(key)
    }

    fn insert(&mut self, key: String, response: CachedResponse) {
        if self.entries.insert(key.clone(), response).is_none() {
            self.order.push_back(key);
        }
        while self.order.len() > IDEMPOTENCY_CAPACITY {
            if let Some(old) = self.order.pop_front() {
                self.entries.remove(&old);
            }
        }
    }
}

/// Shared controller state. Public so integration tests can exercise the
/// registry/placement path without binding a port.
#[derive(Clone)]
pub struct ControllerState {
    config: Arc<ControllerConfig>,
    nodes: Arc<RwLock<BTreeMap<String, NodeRecord>>>,
    idempotency: Arc<Mutex<Idempotency>>,
    ticket_counter: Arc<AtomicU64>,
    request_counter: Arc<AtomicU64>,
}

impl ControllerState {
    pub fn new(config: ControllerConfig) -> Self {
        Self {
            config: Arc::new(config),
            nodes: Arc::new(RwLock::new(BTreeMap::new())),
            idempotency: Arc::new(Mutex::new(Idempotency::default())),
            ticket_counter: Arc::new(AtomicU64::new(0)),
            request_counter: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn config(&self) -> &ControllerConfig {
        &self.config
    }

    fn next_ticket(&self, node_id: &str) -> String {
        let counter = self.ticket_counter.fetch_add(1, Ordering::Relaxed);
        super::sha256_bytes(format!("{node_id}:{counter}:{}", now_ms()).as_bytes())
    }

    fn next_request_id(&self) -> String {
        let counter = self.request_counter.fetch_add(1, Ordering::Relaxed);
        format!("req-{}-{counter}", now_ms())
    }

    fn snapshots(&self) -> Vec<NodeSnapshot> {
        let nodes = self.nodes.read().unwrap_or_else(|e| e.into_inner());
        let now = now_ms();
        let timeout = self.config.heartbeat_timeout_ms;
        nodes
            .values()
            .map(|node| {
                let mut snapshot = NodeSnapshot::from(node);
                snapshot.healthy = node.is_live(now, timeout);
                snapshot
            })
            .collect()
    }

    fn place_request(
        &self,
        request: &PlacementRequest,
    ) -> Result<PlacementDecision, PlacementError> {
        let nodes = self.nodes.read().unwrap_or_else(|e| e.into_inner());
        let records: Vec<NodeRecord> = nodes.values().cloned().collect();
        place(
            &records,
            request,
            now_ms(),
            self.config.heartbeat_timeout_ms,
        )
    }

    /// Register (or re-register) a node and issue its first probe ticket.
    pub fn register(&self, registration: NodeRegistration) -> RegisterResponse {
        let mut nodes = self.nodes.write().unwrap_or_else(|e| e.into_inner());
        let node_id = registration.node_id.clone();
        let ticket = self.next_ticket(&node_id);
        let now = now_ms();
        let registered_ms = nodes
            .get(&node_id)
            .map(|node| node.registered_ms)
            .unwrap_or(now);
        let mut record =
            NodeRecord::new(&node_id, registration.endpoint, registration.inventory, now);
        record.registered_ms = registered_ms;
        record.queue_depth = registration.queue_depth;
        // Embedded benchmarks are deliberately not trusted: the node must
        // submit them through /cluster/benchmark with the ticket below.
        record.benchmarks = Vec::new();
        record.probe_ticket = ticket.clone();
        nodes.insert(node_id.clone(), record);
        RegisterResponse {
            node_id,
            probe_ticket: ticket,
            probe_version: PROBE_VERSION,
            heartbeat_interval_ms: DEFAULT_HEARTBEAT_MS,
        }
    }

    /// Apply a heartbeat. Returns a fresh ticket when the node asks for one
    /// or when it has no benchmark yet.
    pub fn heartbeat(&self, node_id: &str, request: HeartbeatRequest) -> Option<HeartbeatResponse> {
        let mut nodes = self.nodes.write().unwrap_or_else(|e| e.into_inner());
        let node = nodes.get_mut(node_id)?;
        node.last_heartbeat_ms = now_ms();
        node.healthy = true;
        node.queue_depth = request.queue_depth;
        if let Some(inventory) = request.inventory {
            node.inventory = inventory;
        }
        if let Some(cache) = request.cache {
            node.inventory.cache = cache;
        }
        let benchmark_requested = request.request_probe_ticket || node.benchmarks.is_empty();
        if request.request_probe_ticket {
            node.probe_ticket = self.next_ticket(node_id);
        }
        Some(HeartbeatResponse {
            probe_ticket: node.probe_ticket.clone(),
            probe_version: PROBE_VERSION,
            heartbeat_interval_ms: DEFAULT_HEARTBEAT_MS,
            benchmark_requested,
        })
    }

    /// Store a benchmark after validating the ticket and probe version.
    pub fn benchmark(&self, submission: BenchmarkSubmission) -> Result<(), PlacementError> {
        let mut nodes = self.nodes.write().unwrap_or_else(|e| e.into_inner());
        let Some(node) = nodes.get_mut(&submission.node_id) else {
            return Err(PlacementError::new(
                super::PlacementErrorCode::InvalidRequest,
                format!("node {:?} is not registered", submission.node_id),
            ));
        };
        validate_benchmark(node, &submission, PROBE_VERSION)?;
        let vector = submission.benchmark;
        node.benchmarks.retain(|existing| {
            !(existing.backend == vector.backend && existing.model_id == vector.model_id)
        });
        // The probe is authoritative: replace the backend's advertised feature
        // set with what the probe actually proved.
        if let Some(profile) = node
            .inventory
            .backends
            .iter_mut()
            .find(|profile| profile.backend == vector.backend)
        {
            profile.capabilities = vector.capabilities.clone();
            profile.probe_version = vector.probe_version;
        }
        node.benchmarks.push(vector);
        Ok(())
    }

    /// Record a controller-observed round-trip time. Placement uses this as a
    /// multiplier; it is never taken from a node's self-report.
    pub fn set_rtt_ms(&self, node_id: &str, rtt_ms: f64) {
        if let Some(node) = self
            .nodes
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(node_id)
        {
            node.rtt_ms = rtt_ms.max(0.0);
        }
    }

    /// Run placement against the current registry. Kept sync so it can be
    /// called from tests and from the async proxy before any await.
    pub fn placement(
        &self,
        request: &PlacementRequest,
    ) -> Result<PlacementDecision, PlacementError> {
        self.place_request(request)
    }

    pub fn nodes_snapshot(&self) -> Vec<NodeSnapshot> {
        self.snapshots()
    }

    /// Compute which desired artifacts each live node is missing. The
    /// controller does not copy bytes in phase 1; it returns a concrete plan
    /// so an operator or artifact service can act without guessing.
    pub fn prefetch_plan(&self, desired: &[ModelManifest]) -> Vec<PrefetchPlan> {
        let nodes = self.nodes.read().unwrap_or_else(|e| e.into_inner());
        let now = now_ms();
        let timeout = self.config.heartbeat_timeout_ms;
        nodes
            .values()
            .filter(|node| node.is_live(now, timeout))
            .map(|node| PrefetchPlan {
                node_id: node.node_id.clone(),
                endpoint: node.endpoint.clone(),
                missing_models: missing_models(&node.inventory, desired),
            })
            .filter(|plan| !plan.missing_models.is_empty())
            .collect()
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

fn check_auth(config: &ControllerConfig, headers: &HeaderMap) -> Result<(), ApiError> {
    if config.token.is_empty() {
        return Ok(());
    }
    let supplied = headers
        .get("x-ferrisres-token")
        .and_then(|value| value.to_str().ok())
        .or_else(|| {
            headers
                .get(AUTHORIZATION)
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.strip_prefix("Bearer "))
        });
    if supplied == Some(config.token.as_str()) {
        Ok(())
    } else {
        Err(ApiError::unauthorized())
    }
}

fn placement_api_error(error: PlacementError) -> ApiError {
    let status = StatusCode::from_u16(error.status_code()).unwrap_or(StatusCode::BAD_REQUEST);
    ApiError {
        status,
        message: error.message,
        kind: "invalid_request_error",
        param: None,
        code: Some(error.code.as_str().to_string()),
    }
}

fn json_rejection(error: axum::extract::rejection::JsonRejection) -> ApiError {
    let mut api_error = ApiError::bad_request(error.body_text());
    api_error.status = error.status();
    api_error
}

/// Start the controller HTTP server until Ctrl-C/SIGTERM.
pub async fn run(config: ControllerConfig) -> anyhow::Result<()> {
    let addr = config.listen.clone();
    let max_body = config.max_body_bytes;
    let state = ControllerState::new(config);
    let app = Router::new()
        .route("/health", get(health))
        .route("/cluster/register", post(register))
        .route("/cluster/heartbeat", post(heartbeat))
        .route("/cluster/benchmark", post(benchmark))
        .route("/cluster/nodes", get(nodes))
        .route("/cluster/place", post(place_handler))
        .route("/cluster/prefetch", post(prefetch_handler))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .layer(DefaultBodyLimit::max(max_body))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("FerrisRes cluster controller listening on {addr}");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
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

async fn health(State(state): State<ControllerState>) -> Response {
    let snapshots = state.nodes_snapshot();
    let healthy = snapshots.iter().filter(|node| node.healthy).count();
    Json(json!({
        "status": "ok",
        "service": "ferrisres-cluster-controller",
        "probe_version": PROBE_VERSION,
        "nodes": snapshots.len(),
        "healthy_nodes": healthy,
    }))
    .into_response()
}

async fn register(
    State(state): State<ControllerState>,
    headers: HeaderMap,
    payload: Result<Json<NodeRegistration>, axum::extract::rejection::JsonRejection>,
) -> Response {
    if let Err(error) = check_auth(&state.config, &headers) {
        return error.into_response();
    }
    let Json(registration) = match payload {
        Ok(payload) => payload,
        Err(rejection) => return json_rejection(rejection).into_response(),
    };
    if registration.node_id.trim().is_empty() {
        return ApiError::bad_request("node_id is required").into_response();
    }
    if !registration.endpoint.starts_with("http://")
        && !registration.endpoint.starts_with("https://")
    {
        return ApiError::bad_request("endpoint must be an http(s) URL").into_response();
    }
    let node_id = registration.node_id.clone();
    let endpoint = registration.endpoint.clone();
    let rtt_ms = tokio::task::spawn_blocking(move || measure_rtt_ms(&endpoint))
        .await
        .unwrap_or(0.0);
    let response = state.register(registration);
    state.set_rtt_ms(&node_id, rtt_ms);
    Json(response).into_response()
}

fn measure_rtt_ms(endpoint: &str) -> f64 {
    let url = format!("{}/health", endpoint.trim_end_matches('/'));
    let start = std::time::Instant::now();
    match ureq::get(&url).timeout(Duration::from_secs(2)).call() {
        Ok(_) => start.elapsed().as_secs_f64() * 1000.0,
        Err(_) => 0.0,
    }
}

async fn heartbeat(
    State(state): State<ControllerState>,
    headers: HeaderMap,
    payload: Result<Json<HeartbeatRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    if let Err(error) = check_auth(&state.config, &headers) {
        return error.into_response();
    }
    let Json(request) = match payload {
        Ok(payload) => payload,
        Err(rejection) => return json_rejection(rejection).into_response(),
    };
    let node_id = request.node_id.clone();
    match state.heartbeat(&node_id, request) {
        Some(response) => Json(response).into_response(),
        None => ApiError {
            status: StatusCode::NOT_FOUND,
            message: format!("node {node_id:?} is not registered"),
            kind: "invalid_request_error",
            param: None,
            code: Some("unknown_node".to_string()),
        }
        .into_response(),
    }
}

async fn benchmark(
    State(state): State<ControllerState>,
    headers: HeaderMap,
    payload: Result<Json<BenchmarkSubmission>, axum::extract::rejection::JsonRejection>,
) -> Response {
    if let Err(error) = check_auth(&state.config, &headers) {
        return error.into_response();
    }
    let Json(submission) = match payload {
        Ok(payload) => payload,
        Err(rejection) => return json_rejection(rejection).into_response(),
    };
    match state.benchmark(submission) {
        Ok(()) => Json(json!({"accepted": true, "probe_version": PROBE_VERSION})).into_response(),
        Err(error) => placement_api_error(error).into_response(),
    }
}

async fn nodes(State(state): State<ControllerState>, headers: HeaderMap) -> Response {
    if let Err(error) = check_auth(&state.config, &headers) {
        return error.into_response();
    }
    Json(json!({"object": "list", "data": state.nodes_snapshot()})).into_response()
}

async fn place_handler(
    State(state): State<ControllerState>,
    headers: HeaderMap,
    payload: Result<Json<PlacementRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    if let Err(error) = check_auth(&state.config, &headers) {
        return error.into_response();
    }
    let Json(request) = match payload {
        Ok(payload) => payload,
        Err(rejection) => return json_rejection(rejection).into_response(),
    };
    match state.placement(&request) {
        Ok(decision) => Json(decision).into_response(),
        Err(error) => placement_api_error(error).into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct PrefetchRequest {
    models: Vec<ModelManifest>,
}

async fn prefetch_handler(
    State(state): State<ControllerState>,
    headers: HeaderMap,
    payload: Result<Json<PrefetchRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    if let Err(error) = check_auth(&state.config, &headers) {
        return error.into_response();
    }
    let Json(request) = match payload {
        Ok(payload) => payload,
        Err(rejection) => return json_rejection(rejection).into_response(),
    };
    Json(json!({
        "object": "list",
        "data": state.prefetch_plan(&request.models),
    }))
    .into_response()
}

async fn models(State(state): State<ControllerState>, headers: HeaderMap) -> Response {
    if let Err(error) = check_auth(&state.config, &headers) {
        return error.into_response();
    }
    let mut ids = BTreeMap::<String, usize>::new();
    for node in state.nodes_snapshot() {
        for model in node.models {
            *ids.entry(model).or_default() += 1;
        }
    }
    let data: Vec<Value> = ids
        .into_iter()
        .map(|(id, nodes)| {
            json!({
                "id": id,
                "object": "model",
                "owned_by": "ferrisres-cluster",
                "nodes": nodes,
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data})).into_response()
}

/// OpenAI-compatible chat proxy. Placement runs first, then the request is
/// forwarded to the chosen node. A failed node is excluded and the request is
/// re-placed; the same `X-Request-Id` returns the cached first success.
async fn chat_completions(
    State(state): State<ControllerState>,
    headers: HeaderMap,
    payload: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    proxy_openai(state, headers, payload, "/v1/chat/completions").await
}

async fn completions(
    State(state): State<ControllerState>,
    headers: HeaderMap,
    payload: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    proxy_openai(state, headers, payload, "/v1/completions").await
}

async fn proxy_openai(
    state: ControllerState,
    headers: HeaderMap,
    payload: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
    path: &'static str,
) -> Response {
    let config = state.config.clone();
    if let Err(error) = check_auth(&config, &headers) {
        return error.into_response();
    }
    let Json(mut body) = match payload {
        Ok(payload) => payload,
        Err(rejection) => return json_rejection(rejection).into_response(),
    };
    if !body.is_object() {
        return ApiError::bad_request("request body must be a JSON object").into_response();
    }

    let request_id = headers
        .get("x-request-id")
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.trim().is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| state.next_request_id());

    if let Some(cached) = state
        .idempotency
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&request_id)
        .cloned()
    {
        return cached_response(cached, &request_id);
    }

    let model_from_body = body
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string);
    let model_id = match (model_from_body, config.default_model.clone()) {
        (Some(model), _) if !model.is_empty() && model != "ferrisres" => model,
        (_, Some(default)) => default,
        (Some(model), None) if !model.is_empty() => model,
        _ => {
            return ApiError::bad_request(
                "model is required; set `model` or configure `default_model`",
            )
            .into_response()
        }
    };
    body["model"] = Value::String(model_id.clone());

    let required_capabilities = match header_string(&headers, "x-ferrisres-require") {
        Some(value) => match CapabilitySet::parse_csv(&value) {
            Ok(caps) => caps,
            Err(error) => {
                return ApiError::bad_request(format!(
                    "invalid X-FerrisRes-Require header: {error}"
                ))
                .into_response()
            }
        },
        None => CapabilitySet::new(),
    };
    let prefix_key = header_string(&headers, "x-ferrisres-prefix-key");
    let tool_prefix_key = header_string(&headers, "x-ferrisres-tool-prefix-key");
    let prompt_tokens = estimate_prompt_tokens(&body, path);
    let max_tokens = body
        .get("max_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(256) as usize;

    let mut excluded = Vec::new();
    let mut last_error: Option<ApiError> = None;
    for _attempt in 0..config.max_failover_attempts.max(1) {
        let request = PlacementRequest {
            request_id: request_id.clone(),
            model_id: model_id.clone(),
            model_sha256: None,
            required_capabilities: required_capabilities.clone(),
            prompt_tokens,
            max_tokens,
            expected_context: None,
            prefix_key: prefix_key.clone(),
            tool_prefix_key: tool_prefix_key.clone(),
            exclude_nodes: excluded.clone(),
        };
        let decision = match state.placement(&request) {
            Ok(decision) => decision,
            Err(error) => {
                if let Some(api_error) = last_error {
                    return api_error.into_response();
                }
                return placement_api_error(error).into_response();
            }
        };

        let endpoint = decision.endpoint.clone();
        let node_id = decision.node_id.clone();
        let backend = decision.backend;
        let token = config.token.clone();
        let timeout = Duration::from_millis(config.request_timeout_ms);
        let body_bytes = body.to_string();
        let path_owned = path.to_string();
        let result = tokio::task::spawn_blocking(move || {
            proxy_post(&endpoint, &path_owned, &token, &body_bytes, timeout)
        })
        .await;

        match result {
            Ok(Ok(outcome)) if outcome.status < 500 => {
                let cached = CachedResponse {
                    status: outcome.status,
                    content_type: outcome.content_type,
                    body: outcome.body,
                    node_id,
                    backend: backend.as_str().to_string(),
                };
                state
                    .idempotency
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(request_id.clone(), cached.clone());
                return cached_response(cached, &request_id);
            }
            Ok(Ok(outcome)) => {
                last_error = Some(ApiError::internal(format!(
                    "node {node_id} ({backend}) returned HTTP {}: {}",
                    outcome.status,
                    String::from_utf8_lossy(&outcome.body)
                        .chars()
                        .take(300)
                        .collect::<String>()
                )));
                excluded.push(node_id);
            }
            Ok(Err(error)) => {
                last_error = Some(ApiError::service_unavailable(format!(
                    "node {node_id} ({backend}) is unreachable: {error}"
                )));
                excluded.push(node_id);
            }
            Err(error) => {
                last_error = Some(ApiError::internal(format!(
                    "proxy task for node {node_id} failed: {error}"
                )));
                excluded.push(node_id);
            }
        }
    }

    last_error
        .unwrap_or_else(|| {
            ApiError::service_unavailable("no node could serve the request after failover")
        })
        .into_response()
}

fn header_string(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.trim().is_empty())
        .map(str::to_string)
}

fn estimate_prompt_tokens(body: &Value, path: &str) -> usize {
    let mut chars = 0usize;
    if path.ends_with("/chat/completions") {
        if let Some(messages) = body.get("messages").and_then(Value::as_array) {
            for message in messages {
                chars += message
                    .get("content")
                    .and_then(Value::as_str)
                    .map(str::len)
                    .unwrap_or(0);
            }
        }
    } else if let Some(prompt) = body.get("prompt").and_then(Value::as_str) {
        chars += prompt.len();
    }
    if let Some(tools) = body.get("tools") {
        chars += tools.to_string().len();
    }
    // Four bytes per token is the usual conservative English estimate. The
    // node's real tokenizer decides the exact count; placement only needs a
    // stable request-shape estimate.
    (chars / 4).max(1)
}

struct ProxyOutcome {
    status: u16,
    content_type: Option<String>,
    body: Vec<u8>,
}

fn proxy_post(
    endpoint: &str,
    path: &str,
    token: &str,
    body: &str,
    timeout: Duration,
) -> Result<ProxyOutcome, String> {
    let url = format!("{}{}", endpoint.trim_end_matches('/'), path);
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(5))
        .timeout_read(timeout)
        .timeout_write(timeout)
        .build();
    let mut request = agent
        .post(&url)
        .set("Content-Type", "application/json")
        .set("Accept", "application/json, text/event-stream");
    if !token.is_empty() {
        request = request.set("Authorization", &format!("Bearer {token}"));
    }
    match request.send_string(body) {
        Ok(response) => {
            let status = response.status();
            let content_type = response.header("content-type").map(str::to_string);
            let mut bytes = Vec::new();
            response
                .into_reader()
                .read_to_end(&mut bytes)
                .map_err(|error| format!("read response: {error}"))?;
            Ok(ProxyOutcome {
                status,
                content_type,
                body: bytes,
            })
        }
        Err(ureq::Error::Status(status, response)) => {
            let content_type = response.header("content-type").map(str::to_string);
            let mut bytes = Vec::new();
            let _ = response.into_reader().read_to_end(&mut bytes);
            Ok(ProxyOutcome {
                status,
                content_type,
                body: bytes,
            })
        }
        Err(error) => Err(error.to_string()),
    }
}

fn cached_response(cached: CachedResponse, request_id: &str) -> Response {
    let status = StatusCode::from_u16(cached.status).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut response = Response::new(axum::body::Body::from(cached.body));
    *response.status_mut() = status;
    if let Some(content_type) = cached.content_type {
        if let Ok(value) = content_type.parse() {
            response.headers_mut().insert("content-type", value);
        }
    }
    if let Ok(value) = request_id.parse() {
        response.headers_mut().insert("x-request-id", value);
    }
    if let Ok(value) = cached.node_id.parse() {
        response.headers_mut().insert("x-ferrisres-node", value);
    }
    if let Ok(value) = cached.backend.parse() {
        response.headers_mut().insert("x-ferrisres-backend", value);
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::{
        bench::synthetic_vector, Architecture, Backend, BackendProfile, BenchmarkVector,
        Capability, CapabilitySet, ModelFormat, ModelManifest, NodeInventory, Precision, QuantType,
    };

    fn manifest() -> ModelManifest {
        ModelManifest {
            id: "m".into(),
            sha256: "abc".into(),
            size_bytes: 1_000_000,
            format: ModelFormat::Gguf,
            quant: QuantType::Q4K,
            architecture: Architecture::Llama,
            tokenizer_sha256: "tok".into(),
            precision: Precision::F32,
            required: CapabilitySet::from_iter([Capability::KvCache]),
        }
    }

    fn inventory(model: &ModelManifest, backend: Backend, caps: &[Capability]) -> NodeInventory {
        NodeInventory {
            models: vec![model.clone()],
            backends: vec![BackendProfile {
                backend,
                capabilities: CapabilitySet::from_iter(caps.iter().copied()),
                max_context_tokens: 8192,
                memory_bytes: 8 << 30,
                threads: 4,
                adapter: "test".into(),
                probe_version: PROBE_VERSION,
            }],
            cache: Vec::new(),
        }
    }

    fn node(id: &str, backend: Backend, prefill: f64, decode: f64) -> NodeRecord {
        let model = manifest();
        let caps: Vec<Capability> = model.capabilities().iter().copied().collect();
        let mut record = NodeRecord::new(
            id,
            format!("http://{id}"),
            inventory(&model, backend, &caps),
            0,
        );
        record.probe_ticket = format!("ticket-{id}");
        record.benchmarks = vec![synthetic_vector(backend, &model, prefill, decode)];
        record
    }

    #[test]
    fn register_issues_ticket_and_benchmark_requires_it() {
        let state = ControllerState::new(ControllerConfig::default());
        let model = manifest();
        let caps: Vec<Capability> = model.capabilities().iter().copied().collect();
        let response = state.register(NodeRegistration {
            node_id: "n1".into(),
            endpoint: "http://n1".into(),
            inventory: inventory(&model, Backend::Cpu, &caps),
            benchmarks: Vec::new(),
            queue_depth: 0,
            started_at_ms: 0,
        });
        assert!(!response.probe_ticket.is_empty());

        let vector = synthetic_vector(Backend::Cpu, &model, 100.0, 50.0);
        let mut submission = BenchmarkSubmission {
            node_id: "n1".into(),
            probe_ticket: "stale".into(),
            probe_version: PROBE_VERSION,
            benchmark: vector.clone(),
        };
        assert!(state.benchmark(submission.clone()).is_err());
        submission.probe_ticket = response.probe_ticket;
        submission.probe_version = PROBE_VERSION;
        assert!(state.benchmark(submission).is_ok());
    }

    #[test]
    fn probe_version_mismatch_is_rejected() {
        let state = ControllerState::new(ControllerConfig::default());
        let model = manifest();
        let caps: Vec<Capability> = model.capabilities().iter().copied().collect();
        let response = state.register(NodeRegistration {
            node_id: "n1".into(),
            endpoint: "http://n1".into(),
            inventory: inventory(&model, Backend::Cpu, &caps),
            benchmarks: Vec::new(),
            queue_depth: 0,
            started_at_ms: 0,
        });
        let mut vector: BenchmarkVector = synthetic_vector(Backend::Cpu, &model, 100.0, 50.0);
        vector.probe_version = PROBE_VERSION + 1;
        let error = state
            .benchmark(BenchmarkSubmission {
                node_id: "n1".into(),
                probe_ticket: response.probe_ticket,
                probe_version: PROBE_VERSION + 1,
                benchmark: vector,
            })
            .unwrap_err();
        assert!(error.message.contains("probe version"));
    }

    #[test]
    fn heartbeat_updates_queue_and_requests_fresh_ticket() {
        let state = ControllerState::new(ControllerConfig::default());
        let model = manifest();
        let caps: Vec<Capability> = model.capabilities().iter().copied().collect();
        let response = state.register(NodeRegistration {
            node_id: "n1".into(),
            endpoint: "http://n1".into(),
            inventory: inventory(&model, Backend::Cpu, &caps),
            benchmarks: Vec::new(),
            queue_depth: 0,
            started_at_ms: 0,
        });
        let heartbeat = state
            .heartbeat(
                "n1",
                HeartbeatRequest {
                    node_id: "n1".into(),
                    queue_depth: 7,
                    inventory: None,
                    request_probe_ticket: true,
                    cache: None,
                },
            )
            .unwrap();
        assert!(heartbeat.benchmark_requested);
        assert_ne!(heartbeat.probe_ticket, response.probe_ticket);
        assert_eq!(state.nodes_snapshot()[0].queue_depth, 7);
    }

    #[test]
    fn placement_through_state_uses_registered_benchmarks() {
        let state = ControllerState::new(ControllerConfig::default());
        let model = manifest();
        let caps: Vec<Capability> = model.capabilities().iter().copied().collect();
        for (id, decode) in [("slow", 10.0), ("fast", 100.0)] {
            let response = state.register(NodeRegistration {
                node_id: id.into(),
                endpoint: format!("http://{id}"),
                inventory: inventory(&model, Backend::Cpu, &caps),
                benchmarks: Vec::new(),
                queue_depth: 0,
                started_at_ms: 0,
            });
            state
                .benchmark(BenchmarkSubmission {
                    node_id: id.into(),
                    probe_ticket: response.probe_ticket,
                    probe_version: PROBE_VERSION,
                    benchmark: synthetic_vector(Backend::Cpu, &model, decode * 2.0, decode),
                })
                .unwrap();
        }
        let request = PlacementRequest {
            request_id: "r".into(),
            model_id: "m".into(),
            model_sha256: None,
            required_capabilities: CapabilitySet::new(),
            prompt_tokens: 32,
            max_tokens: 32,
            expected_context: None,
            prefix_key: None,
            tool_prefix_key: None,
            exclude_nodes: Vec::new(),
        };
        assert_eq!(state.placement(&request).unwrap().node_id, "fast");
    }

    #[test]
    fn synthetic_node_helper_is_usable() {
        let _ = node("a", Backend::Cpu, 10.0, 10.0);
    }

    #[test]
    fn idempotency_cache_returns_the_first_success_and_stays_bounded() {
        let mut cache = Idempotency::default();
        cache.insert(
            "r1".into(),
            CachedResponse {
                status: 200,
                content_type: Some("application/json".into()),
                body: b"first".to_vec(),
                node_id: "n1".into(),
                backend: "cpu".into(),
            },
        );
        assert_eq!(cache.get("r1").unwrap().body, b"first");
        cache.insert(
            "r1".into(),
            CachedResponse {
                status: 200,
                content_type: None,
                body: b"second".to_vec(),
                node_id: "n2".into(),
                backend: "vulkan".into(),
            },
        );
        assert_eq!(cache.get("r1").unwrap().body, b"second");
        assert_eq!(cache.order.len(), 1);
        for index in 0..(IDEMPOTENCY_CAPACITY + 5) {
            cache.insert(
                format!("k{index}"),
                CachedResponse {
                    status: 200,
                    content_type: None,
                    body: Vec::new(),
                    node_id: "n".into(),
                    backend: "cpu".into(),
                },
            );
        }
        assert!(cache.entries.len() <= IDEMPOTENCY_CAPACITY);
    }

    #[test]
    fn accepted_benchmark_replaces_backend_capabilities() {
        let state = ControllerState::new(ControllerConfig::default());
        let model = manifest();
        let mut caps: Vec<Capability> = model.capabilities().iter().copied().collect();
        caps.push(Capability::Moe);
        let response = state.register(NodeRegistration {
            node_id: "n1".into(),
            endpoint: "http://n1".into(),
            inventory: inventory(&model, Backend::Cpu, &caps),
            benchmarks: Vec::new(),
            queue_depth: 0,
            started_at_ms: 0,
        });
        let request = PlacementRequest {
            request_id: "r".into(),
            model_id: "m".into(),
            model_sha256: None,
            required_capabilities: CapabilitySet::from_iter([Capability::Moe]),
            prompt_tokens: 8,
            max_tokens: 8,
            expected_context: None,
            prefix_key: None,
            tool_prefix_key: None,
            exclude_nodes: Vec::new(),
        };

        // A probe that proves MoE makes the node eligible.
        let mut vector = synthetic_vector(Backend::Cpu, &model, 100.0, 50.0);
        vector.capabilities = CapabilitySet::from_iter(caps.iter().copied());
        state
            .benchmark(BenchmarkSubmission {
                node_id: "n1".into(),
                probe_ticket: response.probe_ticket.clone(),
                probe_version: PROBE_VERSION,
                benchmark: vector,
            })
            .unwrap();
        assert_eq!(state.placement(&request).unwrap().node_id, "n1");

        // A later probe that no longer proves MoE replaces the advertised set;
        // the node is then rejected instead of silently inheriting old claims.
        let mut narrowed = synthetic_vector(Backend::Cpu, &model, 100.0, 50.0);
        narrowed.capabilities = model.capabilities();
        state
            .benchmark(BenchmarkSubmission {
                node_id: "n1".into(),
                probe_ticket: response.probe_ticket,
                probe_version: PROBE_VERSION,
                benchmark: narrowed,
            })
            .unwrap();
        let error = state.placement(&request).unwrap_err();
        assert_eq!(
            error.code,
            crate::cluster::PlacementErrorCode::CapabilityMismatch
        );
    }
}
