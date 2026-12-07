//! Cluster node agent.
//!
//! A node loads a model through the existing `ferrisres serve` path (as a
//! loopback child process), registers its inventory and measured capabilities
//! with the controller, heartbeats, runs the standardized probe, and forwards
//! OpenAI requests to the child. No new inference engine lives here.

use std::io::Read;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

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

use super::bench::{
    build_vector, kv_bytes_per_token, model_config_for_name, peak_rss_bytes, probe_micro,
    probe_model, profile_capabilities, ModelProbeResult,
};
use super::{
    sha256_bytes, Architecture, Backend, BackendProfile, BenchControls, BenchmarkSubmission,
    BenchmarkVector, Capability, CapabilitySet, ModelFormat, ModelManifest, NodeInventory,
    NodeRegistration, Precision, QuantType, RegisterResponse, PROBE_VERSION,
};

/// Explicit backend choice. `Auto` prefers Vulkan only when its measured
/// micro-kernel score beats CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendSelection {
    Auto,
    Cpu,
    Vulkan,
}

impl std::str::FromStr for BackendSelection {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "vulkan" | "gpu" => Ok(Self::Vulkan),
            other => Err(format!(
                "unknown backend {other:?}; expected auto, cpu, or vulkan"
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeConfig {
    /// Base URL of the controller, e.g. `http://127.0.0.1:8090`.
    pub controller: String,
    /// Bind address for the node's own HTTP endpoint.
    pub listen: String,
    /// URL the controller should call. Defaults to `http://{listen}` with
    /// loopback substituted for `0.0.0.0`.
    pub advertise: Option<String>,
    pub token: String,
    #[serde(default = "default_backend")]
    pub backend: String,
    #[serde(default = "default_threads")]
    pub threads: usize,
    pub model_path: Option<String>,
    /// Unique node identity. Defaults to host-model-port; never required to
    /// match the model id, so two nodes can serve the same model.
    pub node_id: Option<String>,
    #[serde(default = "default_model_id")]
    pub model_id: String,
    #[serde(default = "default_model_format")]
    pub model_format: String,
    #[serde(default = "default_model_config")]
    pub model_config: String,
    pub tokenizer: Option<String>,
    #[serde(default = "default_chat_template")]
    pub chat_template: String,
    /// Internal loopback port for the `serve` child. Chosen automatically when
    /// omitted.
    pub internal_port: Option<u16>,
    #[serde(default = "default_warmup")]
    pub warmup: u32,
    #[serde(default = "default_iterations")]
    pub iterations: u32,
    #[serde(default = "default_start_timeout")]
    pub start_timeout_ms: u64,
    /// Extra feature capabilities the model requires on this node.
    #[serde(default)]
    pub require_capabilities: Vec<String>,
    /// Precision used for KV sizing and the manifest.
    #[serde(default = "default_precision")]
    pub precision: String,
    /// Quant type of the artifact. Defaults to unknown.
    #[serde(default)]
    pub quant: String,
    /// Architecture of the artifact. Defaults to the preset name.
    #[serde(default)]
    pub architecture: Option<String>,
}

fn default_backend() -> String {
    "auto".into()
}
fn default_threads() -> usize {
    1
}
fn default_model_id() -> String {
    "ferrisres".into()
}
fn default_model_format() -> String {
    "gguf".into()
}
fn default_model_config() -> String {
    "e2b".into()
}
fn default_chat_template() -> String {
    "qwen".into()
}
fn default_warmup() -> u32 {
    1
}
fn default_iterations() -> u32 {
    3
}
fn default_start_timeout() -> u64 {
    300_000
}
fn default_precision() -> String {
    "f32".into()
}

impl Default for NodeConfig {
    fn default() -> Self {
        Self {
            controller: "http://127.0.0.1:8090".into(),
            listen: "0.0.0.0:8091".into(),
            advertise: None,
            token: String::new(),
            backend: default_backend(),
            threads: default_threads(),
            model_path: None,
            node_id: None,
            model_id: default_model_id(),
            model_format: default_model_format(),
            model_config: default_model_config(),
            tokenizer: None,
            chat_template: default_chat_template(),
            internal_port: None,
            warmup: default_warmup(),
            iterations: default_iterations(),
            start_timeout_ms: default_start_timeout(),
            require_capabilities: Vec::new(),
            precision: default_precision(),
            quant: String::new(),
            architecture: None,
        }
    }
}

#[derive(Clone)]
struct NodeState {
    config: Arc<NodeConfig>,
    backend: Backend,
    upstream: Option<String>,
    token: String,
    inventory: Arc<RwLock<NodeInventory>>,
    benchmark: Arc<Mutex<Option<BenchmarkVector>>>,
    queue_depth: Arc<AtomicU32>,
    /// PID of the loopback serve child, used to report its real peak RSS.
    serve_pid: Option<u32>,
}

impl NodeState {
    fn peak_rss(&self) -> u64 {
        self.serve_pid
            .and_then(|pid| {
                let value = super::bench::peak_rss_of_pid(pid);
                (value > 0).then_some(value)
            })
            .unwrap_or_else(peak_rss_bytes)
    }

    fn auth(&self, headers: &HeaderMap) -> Result<(), ApiError> {
        if self.token.is_empty() {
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
        if supplied == Some(self.token.as_str()) {
            Ok(())
        } else {
            Err(ApiError::unauthorized())
        }
    }
}

impl NodeConfig {
    /// Stable unique node id. Two nodes may serve the same `model_id`; they
    /// must not share a registration key.
    pub fn effective_node_id(&self) -> String {
        if let Some(node_id) = &self.node_id {
            if !node_id.trim().is_empty() {
                return node_id.clone();
            }
        }
        let host = std::env::var("HOSTNAME")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| "node".to_string());
        let port = self
            .listen
            .rsplit(':')
            .next()
            .unwrap_or("0")
            .trim_matches(']');
        let model = if self.model_id.is_empty() {
            "unloaded"
        } else {
            &self.model_id
        };
        format!("{host}-{model}-{port}")
    }
}

/// Start a node until Ctrl-C/SIGTERM. The controller is optional at startup:
/// the node keeps serving and retries registration with backoff.
pub async fn run(config: NodeConfig) -> anyhow::Result<()> {
    let mut config = config;
    let node_id = config.effective_node_id();
    config.node_id = Some(node_id.clone());
    let selection: BackendSelection = config
        .backend
        .parse()
        .map_err(|error| anyhow::anyhow!("--backend: {error}"))?;
    let threads = config.threads.max(1);
    let cpu_micro = probe_micro(Backend::Cpu, threads).await;
    let vulkan_micro = probe_micro(Backend::Vulkan, threads).await;

    let backend = match selection {
        BackendSelection::Cpu => Backend::Cpu,
        BackendSelection::Vulkan => {
            if !vulkan_micro.available {
                anyhow::bail!(
                    "--backend vulkan requested but no usable Vulkan adapter was found ({}); \
                     refusing to silently run on CPU",
                    vulkan_micro.adapter
                );
            }
            Backend::Vulkan
        }
        BackendSelection::Auto => {
            if vulkan_micro.available && vulkan_micro.matmul_gflops > cpu_micro.matmul_gflops {
                tracing::info!(
                    event = "backend_selected",
                    backend = "vulkan",
                    vulkan_gflops = vulkan_micro.matmul_gflops,
                    cpu_gflops = cpu_micro.matmul_gflops,
                    "auto selected Vulkan because its measured score is higher"
                );
                Backend::Vulkan
            } else {
                tracing::info!(
                    event = "backend_selected",
                    backend = "cpu",
                    vulkan_gflops = vulkan_micro.matmul_gflops,
                    cpu_gflops = cpu_micro.matmul_gflops,
                    "auto selected CPU"
                );
                Backend::Cpu
            }
        }
    };
    let micro = match backend {
        Backend::Cpu => cpu_micro,
        Backend::Vulkan => vulkan_micro,
    };

    // Spawn the existing serve path as a loopback child. This is the only
    // inference implementation used by the node.
    let mut child = match config.model_path.as_deref() {
        Some(path) => Some(spawn_serve_child(&config, path, threads)?),
        None => {
            tracing::warn!(
                event = "no_model",
                "cluster node started without --model-path; it will register but placement \
                 will return a clear missing_model error"
            );
            None
        }
    };
    let internal_port = child.as_ref().map(|(_, port)| *port);
    let upstream = internal_port.map(|port| format!("http://127.0.0.1:{port}"));

    if let Some(upstream) = &upstream {
        wait_for_upstream(upstream, config.start_timeout_ms)?;
        tracing::info!(event = "upstream_ready", %upstream, "serve child is ready");
    }

    let precision: Precision = config
        .precision
        .parse()
        .map_err(|error| anyhow::anyhow!("--precision: {error}"))?;
    let mut required = CapabilitySet::new();
    for cap in &config.require_capabilities {
        required.insert(
            cap.parse()
                .map_err(|error| anyhow::anyhow!("--require: {error}"))?,
        );
    }
    if required.is_empty() {
        // The standardized probe proves kv_cache; declare it so a node without
        // it is never selected for a normal chat request.
        required.insert(Capability::KvCache);
    }

    let models = build_models(&config, &required)?;
    let capabilities = profile_capabilities(backend, &models, micro.available);
    let max_context = model_config_for_name(&config.model_config)
        .map(|config| config.max_position_embeddings)
        .unwrap_or(8_192);
    let memory_bytes = match backend {
        Backend::Cpu => total_ram_bytes(),
        Backend::Vulkan => vulkan_vram_bytes().await.max(total_ram_bytes()),
    };
    let inventory = NodeInventory {
        models: models.clone(),
        backends: vec![BackendProfile {
            backend,
            capabilities,
            max_context_tokens: max_context,
            memory_bytes,
            threads,
            adapter: micro.adapter.clone(),
            probe_version: PROBE_VERSION,
        }],
        cache: Vec::new(),
    };

    let queue_depth = Arc::new(AtomicU32::new(0));
    let state = NodeState {
        config: Arc::new(config.clone()),
        backend,
        upstream: upstream.clone(),
        token: config.token.clone(),
        inventory: Arc::new(RwLock::new(inventory.clone())),
        benchmark: Arc::new(Mutex::new(None)),
        queue_depth: queue_depth.clone(),
        serve_pid: child.as_ref().map(|(child, _)| child.id()),
    };

    let advertise = config
        .advertise
        .clone()
        .unwrap_or_else(|| advertise_url(&config.listen));

    // Start the node's HTTP listener before the first probe. A slow probe must
    // not make the node unreachable or unregistered; the controller can already
    // see the inventory and report missing_model/missing benchmark clearly.
    let app_state = state.clone();
    let listener = tokio::net::TcpListener::bind(&config.listen).await?;
    let max_body = 8 * 1024 * 1024;
    let app = Router::new()
        .route("/health", get(health))
        .route("/node/inventory", get(inventory_handler))
        .route(
            "/node/benchmark",
            get(benchmark_handler).post(run_benchmark_handler),
        )
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .layer(DefaultBodyLimit::max(max_body))
        .with_state(app_state);
    println!(
        "FerrisRes cluster node listening on {} (backend {}, upstream {})",
        config.listen,
        backend,
        upstream.as_deref().unwrap_or("none")
    );
    let server = tokio::spawn(async move {
        if let Err(error) = axum::serve(listener, app).await {
            tracing::error!(event = "node_server_failed", %error, "node HTTP server stopped");
        }
    });

    let registration = NodeRegistration {
        node_id: node_id.clone(),
        endpoint: advertise,
        inventory,
        // Registration never carries trusted numbers; the vector below is
        // submitted separately with the controller-issued ticket.
        benchmarks: Vec::new(),
        queue_depth: 0,
        started_at_ms: now_ms(),
    };
    let mut initially_registered = false;
    match register_with_retry(&config, &registration).await {
        Ok(response) => {
            initially_registered = true;
            // Probe only after registration succeeded. The ticket is required
            // before the controller will accept numbers.
            let vector = if let Some(upstream) = &state.upstream {
                run_probe(&state, upstream, &models, &micro, precision).await
            } else {
                Some(build_vector(
                    backend,
                    &config.model_id,
                    models.first().map(|m| m.sha256.as_str()).unwrap_or(""),
                    micro.clone(),
                    None,
                    controls(&config, precision),
                    profile_capabilities(backend, &models, micro.available),
                    kv_bytes_per_token(&config.model_config, precision),
                    state.peak_rss(),
                ))
            };
            if let Some(vector) = vector {
                match submit_benchmark(&config, &response.probe_ticket, vector) {
                    Ok(()) => tracing::info!(
                        event = "benchmark_submitted",
                        "initial probe accepted with registration ticket"
                    ),
                    Err(error) => tracing::warn!(
                        event = "benchmark_rejected",
                        %error,
                        "initial probe rejected; a heartbeat will request a fresh one"
                    ),
                }
            }
        }
        Err(error) => {
            tracing::warn!(
                event = "registration_deferred",
                %error,
                "controller unavailable; node is serving and will retry in the heartbeat loop"
            );
        }
    }

    let heartbeat_state = state.clone();
    let heartbeat_config = config.clone();
    let mut shutdown = Box::pin(shutdown_signal());
    let mut heartbeat = Box::pin(heartbeat_loop(
        heartbeat_state,
        heartbeat_config,
        initially_registered,
    ));
    tokio::select! {
        _ = &mut shutdown => {
            tracing::info!(event = "node_shutdown", "shutdown signal received");
        }
        _ = &mut heartbeat => {
            tracing::warn!(event = "heartbeat_stopped", "heartbeat loop ended");
        }
    }
    server.abort();
    if let Some((child, _)) = child.as_mut() {
        let _ = child.kill();
        let _ = child.wait();
    }
    Ok(())
}

fn architecture_from_config(config_name: &str) -> Architecture {
    let name = config_name.to_ascii_lowercase();
    if name.contains("minicpm") {
        Architecture::MiniCpm
    } else if name.contains("qwen") {
        Architecture::Qwen
    } else if name.contains("mixtral") || name.contains("moe") || name.contains("a4b") {
        Architecture::Moe
    } else if name.contains("mamba") || name.contains("ssm") {
        Architecture::Ssm
    } else if name.contains("llama") || name.contains("mistral") {
        Architecture::Llama
    } else if name.contains("gemma")
        || matches!(
            name.as_str(),
            "e2b" | "e4b" | "12b" | "27b" | "27b-mm" | "31b"
        )
    {
        Architecture::Gemma
    } else {
        Architecture::Generic
    }
}

fn controls(config: &NodeConfig, precision: Precision) -> BenchControls {
    BenchControls {
        temperature: 0.0,
        warmup: config.warmup,
        iterations: config.iterations,
        threads: config.threads.max(1),
        quant: config.quant.parse().unwrap_or(QuantType::Unknown),
        engine_flags: vec![
            format!("serve/model_config={}", config.model_config),
            format!("precision={}", precision.as_str()),
        ],
        seed: Some(0),
        prompt_tokens: super::bench::PROBE_PROMPT.split_whitespace().count(),
        max_tokens: super::bench::PROBE_MAX_TOKENS,
    }
}

fn build_models(
    config: &NodeConfig,
    required: &CapabilitySet,
) -> anyhow::Result<Vec<ModelManifest>> {
    let Some(path) = config.model_path.as_deref() else {
        return Ok(Vec::new());
    };
    let format: ModelFormat = config
        .model_format
        .parse()
        .map_err(|error| anyhow::anyhow!("--model-format: {error}"))?;
    let quant: QuantType = config
        .quant
        .parse()
        .map_err(|error| anyhow::anyhow!("--quant: {error}"))?;
    let architecture: Architecture = match config.architecture.as_deref() {
        Some(value) => value
            .parse()
            .map_err(|error| anyhow::anyhow!("--architecture: {error}"))?,
        None => architecture_from_config(&config.model_config),
    };
    let precision: Precision = config
        .precision
        .parse()
        .map_err(|error| anyhow::anyhow!("--precision: {error}"))?;
    let manifest = ModelManifest::from_file(
        &config.model_id,
        std::path::Path::new(path),
        format,
        quant,
        architecture,
        precision,
        config.tokenizer.as_deref().map(std::path::Path::new),
        required.clone(),
    )
    .map_err(|error| anyhow::anyhow!("build model manifest for {path}: {error}"))?;
    Ok(vec![manifest])
}

async fn run_probe(
    state: &NodeState,
    upstream: &str,
    models: &[ModelManifest],
    micro: &super::MicroBench,
    precision: Precision,
) -> Option<BenchmarkVector> {
    let config = &state.config;
    let upstream_owned = upstream.to_string();
    let model_id = config.model_id.clone();
    let warmup = config.warmup;
    let iterations = config.iterations;
    let model: Option<ModelProbeResult> = tokio::task::spawn_blocking(move || {
        probe_model(&upstream_owned, "", &model_id, warmup, iterations)
    })
    .await
    .ok()
    .flatten();

    let capabilities = profile_capabilities(state.backend, models, micro.available);
    if let Some(profile) = state
        .inventory
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .backends
        .iter_mut()
        .find(|profile| profile.backend == state.backend)
    {
        profile.capabilities = capabilities.clone();
        profile.probe_version = PROBE_VERSION;
    }
    let vector = build_vector(
        state.backend,
        &config.model_id,
        models.first().map(|m| m.sha256.as_str()).unwrap_or(""),
        micro.clone(),
        model,
        controls(config, precision),
        capabilities,
        kv_bytes_per_token(&config.model_config, precision),
        state.peak_rss(),
    );
    *state.benchmark.lock().unwrap_or_else(|e| e.into_inner()) = Some(vector.clone());
    Some(vector)
}

fn spawn_serve_child(
    config: &NodeConfig,
    model_path: &str,
    threads: usize,
) -> anyhow::Result<(std::process::Child, u16)> {
    let port = match config.internal_port {
        Some(port) => port,
        None => free_port()?,
    };
    let exe = std::env::current_exe()
        .map_err(|error| anyhow::anyhow!("resolve current executable: {error}"))?;
    let mut command = std::process::Command::new(exe);
    command
        .arg("serve")
        .arg("--model-path")
        .arg(model_path)
        .arg("--config")
        .arg(&config.model_config)
        .arg("--model-format")
        .arg(&config.model_format)
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("--model-name")
        .arg(&config.model_id)
        .arg("--chat-template")
        .arg(&config.chat_template)
        .env("RAYON_NUM_THREADS", threads.to_string())
        .env("FERRISRES_THREADS", threads.to_string())
        .stdout(std::process::Stdio::inherit())
        .stderr(std::process::Stdio::inherit());
    if let Some(tokenizer) = &config.tokenizer {
        command.arg("--tokenizer").arg(tokenizer);
    }
    let child = command
        .spawn()
        .map_err(|error| anyhow::anyhow!("spawn serve child: {error}"))?;
    tracing::info!(
        event = "serve_child_spawned",
        pid = child.id(),
        port,
        threads,
        "started existing serve path as loopback child"
    );
    Ok((child, port))
}

fn free_port() -> std::io::Result<u16> {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0))?;
    let port = listener.local_addr()?.port();
    drop(listener);
    Ok(port)
}

fn wait_for_upstream(upstream: &str, timeout_ms: u64) -> anyhow::Result<()> {
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let url = format!("{upstream}/health");
    loop {
        if Instant::now() > deadline {
            anyhow::bail!(
                "serve child did not become healthy at {upstream} within {timeout_ms} ms"
            );
        }
        match ureq::get(&url).timeout(Duration::from_secs(2)).call() {
            Ok(response) if response.status() == 200 => return Ok(()),
            _ => std::thread::sleep(Duration::from_millis(250)),
        }
    }
}

fn advertise_url(listen: &str) -> String {
    let listen = listen
        .replace("0.0.0.0", "127.0.0.1")
        .replace("[::]", "127.0.0.1");
    if listen.starts_with("http://") || listen.starts_with("https://") {
        listen
    } else {
        format!("http://{listen}")
    }
}

fn submit_benchmark(
    config: &NodeConfig,
    ticket: &str,
    vector: BenchmarkVector,
) -> Result<(), String> {
    let submission = BenchmarkSubmission {
        node_id: config.effective_node_id(),
        probe_ticket: ticket.to_string(),
        probe_version: PROBE_VERSION,
        benchmark: vector,
    };
    post_json::<BenchmarkSubmission, Value>(
        &format!(
            "{}/cluster/benchmark",
            config.controller.trim_end_matches('/')
        ),
        &config.token,
        &submission,
    )
    .map(|_| ())
}

async fn register_with_retry(
    config: &NodeConfig,
    registration: &NodeRegistration,
) -> anyhow::Result<RegisterResponse> {
    let mut last_error = None;
    for attempt in 0..10 {
        match post_json::<NodeRegistration, RegisterResponse>(
            &format!(
                "{}/cluster/register",
                config.controller.trim_end_matches('/')
            ),
            &config.token,
            registration,
        ) {
            Ok(response) => return Ok(response),
            Err(error) => {
                last_error = Some(error);
                tokio::time::sleep(Duration::from_millis(500 * (attempt + 1) as u64)).await;
            }
        }
    }
    Err(anyhow::anyhow!(
        "controller registration failed: {}",
        last_error.unwrap_or_else(|| "unknown error".to_string())
    ))
}

async fn heartbeat_loop(
    state: NodeState,
    config: NodeConfig,
    mut registered: bool,
) -> anyhow::Result<()> {
    let mut interval = Duration::from_millis(super::DEFAULT_HEARTBEAT_MS);
    loop {
        tokio::time::sleep(interval).await;
        if !registered {
            let registration = NodeRegistration {
                node_id: config.effective_node_id(),
                endpoint: config
                    .advertise
                    .clone()
                    .unwrap_or_else(|| advertise_url(&config.listen)),
                inventory: state
                    .inventory
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone(),
                benchmarks: Vec::new(),
                queue_depth: state.queue_depth.load(Ordering::Relaxed),
                started_at_ms: now_ms(),
            };
            match post_json::<NodeRegistration, RegisterResponse>(
                &format!(
                    "{}/cluster/register",
                    config.controller.trim_end_matches('/')
                ),
                &config.token,
                &registration,
            ) {
                Ok(response) => {
                    interval = Duration::from_millis(response.heartbeat_interval_ms);
                    registered = true;
                    tracing::info!(event = "registered", probe_version = response.probe_version);
                }
                Err(error) => {
                    tracing::warn!(event = "register_retry", %error);
                    continue;
                }
            }
        }

        let inventory = state
            .inventory
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let heartbeat = super::HeartbeatRequest {
            node_id: config.effective_node_id(),
            queue_depth: state.queue_depth.load(Ordering::Relaxed),
            inventory: Some(inventory),
            request_probe_ticket: false,
            cache: None,
        };
        let response: super::HeartbeatResponse = match post_json(
            &format!(
                "{}/cluster/heartbeat",
                config.controller.trim_end_matches('/')
            ),
            &config.token,
            &heartbeat,
        ) {
            Ok(response) => response,
            Err(error) => {
                tracing::warn!(event = "heartbeat_failed", %error);
                registered = false;
                continue;
            }
        };
        interval = Duration::from_millis(response.heartbeat_interval_ms);

        if response.benchmark_requested {
            let Some(upstream) = state.upstream.as_deref() else {
                continue;
            };
            let models = state
                .inventory
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .models
                .clone();
            let precision: Precision = config.precision.parse().unwrap_or(Precision::F32);
            let micro = probe_micro(state.backend, config.threads.max(1)).await;
            if let Some(vector) = run_probe(&state, upstream, &models, &micro, precision).await {
                match submit_benchmark(&config, &response.probe_ticket, vector) {
                    Ok(()) => {
                        tracing::info!(event = "benchmark_submitted", "controller accepted probe")
                    }
                    Err(error) => tracing::warn!(event = "benchmark_rejected", %error),
                }
            }
        }
    }
}

fn post_json<B: Serialize, R: for<'de> Deserialize<'de>>(
    url: &str,
    token: &str,
    body: &B,
) -> Result<R, String> {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(5))
        .timeout_read(Duration::from_secs(30))
        .build();
    let mut request = agent.post(url).set("Content-Type", "application/json");
    if !token.is_empty() {
        request = request.set("Authorization", &format!("Bearer {token}"));
    }
    let response = request.send_json(body).map_err(|error| error.to_string())?;
    response
        .into_json::<R>()
        .map_err(|error| format!("decode response: {error}"))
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

async fn health(State(state): State<NodeState>) -> Response {
    Json(json!({
        "status": "ok",
        "service": "ferrisres-cluster-node",
        "backend": state.backend.as_str(),
        "model": state.config.model_id,
        "upstream_ready": state.upstream.is_some(),
        "queue_depth": state.queue_depth.load(Ordering::Relaxed),
        "probe_version": PROBE_VERSION,
    }))
    .into_response()
}

async fn inventory_handler(State(state): State<NodeState>, headers: HeaderMap) -> Response {
    if let Err(error) = state.auth(&headers) {
        return error.into_response();
    }
    Json(
        state
            .inventory
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone(),
    )
    .into_response()
}

async fn benchmark_handler(State(state): State<NodeState>, headers: HeaderMap) -> Response {
    if let Err(error) = state.auth(&headers) {
        return error.into_response();
    }
    Json(
        state
            .benchmark
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone(),
    )
    .into_response()
}

async fn run_benchmark_handler(State(state): State<NodeState>, headers: HeaderMap) -> Response {
    if let Err(error) = state.auth(&headers) {
        return error.into_response();
    }
    let Some(upstream) = state.upstream.clone() else {
        return ApiError::service_unavailable("no model is loaded on this node").into_response();
    };
    let models = state
        .inventory
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .models
        .clone();
    let precision: Precision = state.config.precision.parse().unwrap_or(Precision::F32);
    let micro = probe_micro(state.backend, state.config.threads.max(1)).await;
    match run_probe(&state, &upstream, &models, &micro, precision).await {
        Some(vector) => Json(vector).into_response(),
        None => {
            ApiError::internal("model probe failed; no benchmark vector produced").into_response()
        }
    }
}

async fn models_handler(State(state): State<NodeState>, headers: HeaderMap) -> Response {
    if let Err(error) = state.auth(&headers) {
        return error.into_response();
    }
    let inventory = state
        .inventory
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let data: Vec<Value> = inventory
        .models
        .iter()
        .map(|model| {
            json!({
                "id": model.id,
                "object": "model",
                "owned_by": "ferrisres-node",
                "sha256": model.sha256,
                "backend": state.backend.as_str(),
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data})).into_response()
}

async fn chat_completions(
    State(state): State<NodeState>,
    headers: HeaderMap,
    payload: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    forward(state, headers, payload, "/v1/chat/completions").await
}

async fn completions(
    State(state): State<NodeState>,
    headers: HeaderMap,
    payload: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    forward(state, headers, payload, "/v1/completions").await
}

async fn forward(
    state: NodeState,
    headers: HeaderMap,
    payload: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
    path: &'static str,
) -> Response {
    if let Err(error) = state.auth(&headers) {
        return error.into_response();
    }
    let Json(body) = match payload {
        Ok(payload) => payload,
        Err(rejection) => {
            let mut error = ApiError::bad_request(rejection.body_text());
            error.status = rejection.status();
            return error.into_response();
        }
    };
    let Some(upstream) = state.upstream.clone() else {
        return ApiError {
            status: StatusCode::NOT_FOUND,
            message: "missing_model: this node has no model loaded".to_string(),
            kind: "invalid_request_error",
            param: None,
            code: Some("missing_model".to_string()),
        }
        .into_response();
    };
    state.queue_depth.fetch_add(1, Ordering::Relaxed);
    let body_text = body.to_string();
    let token = state.token.clone();
    let result = tokio::task::spawn_blocking(move || {
        proxy_post(
            &upstream,
            path,
            &token,
            &body_text,
            Duration::from_secs(120),
        )
    })
    .await;
    state.queue_depth.fetch_sub(1, Ordering::Relaxed);
    match result {
        Ok(Ok(outcome)) => {
            let status = StatusCode::from_u16(outcome.status).unwrap_or(StatusCode::BAD_GATEWAY);
            let mut response = Response::new(axum::body::Body::from(outcome.body));
            *response.status_mut() = status;
            if let Some(content_type) = outcome.content_type {
                if let Ok(value) = content_type.parse() {
                    response.headers_mut().insert("content-type", value);
                }
            }
            response
        }
        Ok(Err(error)) => {
            ApiError::service_unavailable(format!("upstream failed: {error}")).into_response()
        }
        Err(error) => ApiError::internal(format!("upstream task failed: {error}")).into_response(),
    }
}

struct ProxyOutcome {
    status: u16,
    content_type: Option<String>,
    body: Vec<u8>,
}

fn proxy_post(
    upstream: &str,
    path: &str,
    token: &str,
    body: &str,
    timeout: Duration,
) -> Result<ProxyOutcome, String> {
    let url = format!("{}{}", upstream.trim_end_matches('/'), path);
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

fn total_ram_bytes() -> u64 {
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|value| value.parse::<u64>().ok())
                    .unwrap_or(0);
                return kb.saturating_mul(1024);
            }
        }
    }
    0
}

async fn vulkan_vram_bytes() -> u64 {
    match crate::compute::WgpuCompute::new().await {
        Ok(compute) => compute
            .detect_capability()
            .vram_mb
            .saturating_mul(1024 * 1024),
        Err(_) => 0,
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

/// Content-addressed helper used when a caller wants a manifest without a
/// file (tests, dry runs). Tiny wrapper kept here so node tests do not need to
/// construct identity bytes by hand.
pub fn manifest_fingerprint(manifest: &ModelManifest) -> String {
    sha256_bytes(
        format!(
            "{}\0{}\0{}\0{}\0{}",
            manifest.id,
            manifest.sha256,
            manifest.tokenizer_sha256,
            manifest.quant.as_str(),
            manifest.architecture.as_str()
        )
        .as_bytes(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_selection_parses_explicitly() {
        assert_eq!(
            "cpu".parse::<BackendSelection>().unwrap(),
            BackendSelection::Cpu
        );
        assert_eq!(
            "vulkan".parse::<BackendSelection>().unwrap(),
            BackendSelection::Vulkan
        );
        assert_eq!(
            "auto".parse::<BackendSelection>().unwrap(),
            BackendSelection::Auto
        );
        assert!("tpu".parse::<BackendSelection>().is_err());
    }

    #[test]
    fn advertise_url_never_advertises_a_bind_all_address() {
        assert_eq!(advertise_url("0.0.0.0:9000"), "http://127.0.0.1:9000");
        assert_eq!(advertise_url("127.0.0.1:9000"), "http://127.0.0.1:9000");
    }

    #[test]
    fn unknown_model_id_has_no_kv_estimate() {
        assert_eq!(kv_bytes_per_token("not-a-model", Precision::F32), 0);
        assert!(kv_bytes_per_token("minicpm5-1b", Precision::F32) > 0);
    }
}
