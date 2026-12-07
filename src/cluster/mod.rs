//! Phase 1 heterogeneous inference cluster: capabilities, manifests, and
//! benchmark-driven request placement.
//!
//! Scope is deliberately request-level. A controller routes whole OpenAI
//! requests to the node that can run them fastest; it does **not** shard a
//! model across nodes. Cross-node tensor/pipeline sharding remains a later
//! phase built on `compute::distributed` and `compute::transport`.
//!
//! The central rule is that CPU and Vulkan are two implementations of one
//! capability set, not two different products. Every node advertises what it
//! can do **per backend**, and every workload declares what it needs. A node
//! that lacks a required capability is never selected, even if it is faster.
//!
//! Nothing in this module talks to a GPU or opens a socket, so all of the
//! placement policy is testable with fake nodes and benchmark vectors.

pub mod bench;
pub mod controller;
pub mod node;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Version of the standardized probe. Scores are never mixed across versions:
/// the controller rejects a submission whose version differs from its own.
pub const PROBE_VERSION: u32 = 1;
/// Default heartbeat interval requested from nodes.
pub const DEFAULT_HEARTBEAT_MS: u64 = 5_000;
/// Default time after which an unheard-from node is considered unhealthy.
pub const DEFAULT_HEARTBEAT_TIMEOUT_MS: u64 = 30_000;
/// Default controller request timeout for proxied inference.
pub const DEFAULT_REQUEST_TIMEOUT_MS: u64 = 120_000;

// ---------------------------------------------------------------------------
// Backends
// ---------------------------------------------------------------------------

/// Execution backend. `Cpu` and `Vulkan` are peers, not a fallback hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    Cpu,
    Vulkan,
}

impl Backend {
    pub const ALL: [Backend; 2] = [Backend::Cpu, Backend::Vulkan];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Vulkan => "vulkan",
        }
    }

    /// Deterministic tie-break rank. CPU sorts first only when scores are
    /// exactly equal; a measured Vulkan win still wins.
    pub fn tie_rank(self) -> u8 {
        match self {
            Self::Cpu => 0,
            Self::Vulkan => 1,
        }
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Backend {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "vulkan" | "gpu" => Ok(Self::Vulkan),
            other => Err(format!("unknown backend {other:?}; expected cpu or vulkan")),
        }
    }
}

// ---------------------------------------------------------------------------
// Capabilities
// ---------------------------------------------------------------------------

/// One thing an engine can do on one backend. Format, architecture, and quant
/// capabilities are emitted from a [`ModelManifest`]; feature capabilities are
/// declared by the workload and proven (or not) by the benchmark probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    // Container formats.
    Gguf,
    Safetensors,
    // Architectures / structural features that change the execution path.
    ArchLlama,
    ArchGemma,
    ArchQwen,
    ArchMiniCpm,
    ArchMoe,
    ArchSsm,
    // Weight encodings.
    QuantF32,
    QuantF16,
    QuantQ8_0,
    QuantQ4K,
    QuantQ4_0,
    QuantTernary,
    // Runtime features.
    KvCache,
    PrefixCache,
    ToolPrefixCache,
    Mtp,
    Moe,
    Ssm,
    Qsa,
    Ple,
    Lora,
    Speculative,
}

impl Capability {
    /// Every runtime feature the cluster knows how to reason about. Formats,
    /// architectures, and quants are derived from a manifest instead.
    pub fn features() -> &'static [Capability] {
        &[
            Capability::KvCache,
            Capability::PrefixCache,
            Capability::ToolPrefixCache,
            Capability::Mtp,
            Capability::Moe,
            Capability::Ssm,
            Capability::Qsa,
            Capability::Ple,
            Capability::Lora,
            Capability::Speculative,
        ]
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gguf => "gguf",
            Self::Safetensors => "safetensors",
            Self::ArchLlama => "arch_llama",
            Self::ArchGemma => "arch_gemma",
            Self::ArchQwen => "arch_qwen",
            Self::ArchMiniCpm => "arch_minicpm",
            Self::ArchMoe => "arch_moe",
            Self::ArchSsm => "arch_ssm",
            Self::QuantF32 => "quant_f32",
            Self::QuantF16 => "quant_f16",
            Self::QuantQ8_0 => "quant_q8_0",
            Self::QuantQ4K => "quant_q4_k",
            Self::QuantQ4_0 => "quant_q4_0",
            Self::QuantTernary => "quant_ternary",
            Self::KvCache => "kv_cache",
            Self::PrefixCache => "prefix_cache",
            Self::ToolPrefixCache => "tool_prefix_cache",
            Self::Mtp => "mtp",
            Self::Moe => "moe",
            Self::Ssm => "ssm",
            Self::Qsa => "qsa",
            Self::Ple => "ple",
            Self::Lora => "lora",
            Self::Speculative => "speculative",
        }
    }
}

impl fmt::Display for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Capability {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let value = value.trim().to_ascii_lowercase();
        let capability = match value.as_str() {
            "gguf" => Self::Gguf,
            "safetensors" => Self::Safetensors,
            "arch_llama" | "llama" => Self::ArchLlama,
            "arch_gemma" | "gemma" => Self::ArchGemma,
            "arch_qwen" | "qwen" => Self::ArchQwen,
            "arch_minicpm" | "minicpm" => Self::ArchMiniCpm,
            "arch_moe" | "moe_arch" => Self::ArchMoe,
            "arch_ssm" | "ssm_arch" => Self::ArchSsm,
            "quant_f32" | "f32" => Self::QuantF32,
            "quant_f16" | "f16" => Self::QuantF16,
            "quant_q8_0" | "q8_0" | "q8" => Self::QuantQ8_0,
            "quant_q4_k" | "q4_k" | "q4k" => Self::QuantQ4K,
            "quant_q4_0" | "q4_0" | "q4" => Self::QuantQ4_0,
            "quant_ternary" | "ternary" => Self::QuantTernary,
            "kv_cache" | "kvcache" => Self::KvCache,
            "prefix_cache" => Self::PrefixCache,
            "tool_prefix_cache" => Self::ToolPrefixCache,
            "mtp" => Self::Mtp,
            "moe" => Self::Moe,
            "ssm" => Self::Ssm,
            "qsa" => Self::Qsa,
            "ple" => Self::Ple,
            "lora" => Self::Lora,
            "speculative" => Self::Speculative,
            other => return Err(format!("unknown capability {other:?}")),
        };
        Ok(capability)
    }
}

/// A sorted, serialized set of capabilities. Order is canonical so
/// comparisons, reports, and tie-breaks are deterministic.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CapabilitySet(pub BTreeSet<Capability>);

impl CapabilitySet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, capability: Capability) {
        self.0.insert(capability);
    }

    pub fn extend<I: IntoIterator<Item = Capability>>(&mut self, capabilities: I) {
        self.0.extend(capabilities);
    }

    pub fn contains(&self, capability: Capability) -> bool {
        self.0.contains(&capability)
    }

    pub fn is_superset(&self, required: &CapabilitySet) -> bool {
        required.0.is_subset(&self.0)
    }

    /// Capabilities required by `required` that are absent from `self`.
    pub fn missing(&self, required: &CapabilitySet) -> CapabilitySet {
        CapabilitySet(required.0.difference(&self.0).copied().collect())
    }

    pub fn iter(&self) -> impl Iterator<Item = &Capability> {
        self.0.iter()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn from_iter<I: IntoIterator<Item = Capability>>(items: I) -> Self {
        Self(items.into_iter().collect())
    }

    /// Comma-separated form used by headers and error messages.
    pub fn csv(&self) -> String {
        self.0
            .iter()
            .map(|c| c.as_str())
            .collect::<Vec<_>>()
            .join(",")
    }

    /// Parse a comma-separated header value (empty means none).
    pub fn parse_csv(value: &str) -> Result<Self, String> {
        let mut set = Self::new();
        for part in value.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            set.insert(part.parse()?);
        }
        Ok(set)
    }
}

impl FromIterator<Capability> for CapabilitySet {
    fn from_iter<T: IntoIterator<Item = Capability>>(iter: T) -> Self {
        Self(iter.into_iter().collect())
    }
}

impl fmt::Display for CapabilitySet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.csv())
    }
}

// ---------------------------------------------------------------------------
// Manifest identity
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelFormat {
    Gguf,
    Safetensors,
}

impl ModelFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gguf => "gguf",
            Self::Safetensors => "safetensors",
        }
    }

    pub fn capability(self) -> Capability {
        match self {
            Self::Gguf => Capability::Gguf,
            Self::Safetensors => Capability::Safetensors,
        }
    }
}

impl std::str::FromStr for ModelFormat {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "gguf" => Ok(Self::Gguf),
            "safetensors" | "safetensor" => Ok(Self::Safetensors),
            other => Err(format!("unknown model format {other:?}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantType {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q4K,
    Q4_0,
    Ternary,
    Unknown,
}

impl QuantType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Q8_0 => "q8_0",
            Self::Q4K => "q4_k",
            Self::Q4_0 => "q4_0",
            Self::Ternary => "ternary",
            Self::Unknown => "unknown",
        }
    }

    pub fn capability(self) -> Option<Capability> {
        match self {
            Self::F32 => Some(Capability::QuantF32),
            Self::F16 => Some(Capability::QuantF16),
            Self::Q8_0 => Some(Capability::QuantQ8_0),
            Self::Q4K => Some(Capability::QuantQ4K),
            Self::Q4_0 => Some(Capability::QuantQ4_0),
            Self::Ternary => Some(Capability::QuantTernary),
            Self::Bf16 | Self::Unknown => None,
        }
    }
}

impl std::str::FromStr for QuantType {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Ok(Self::F32),
            "f16" | "fp16" => Ok(Self::F16),
            "bf16" => Ok(Self::Bf16),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "q4_k" | "q4k" | "q4_k_m" => Ok(Self::Q4K),
            "q4_0" | "q4" => Ok(Self::Q4_0),
            "ternary" => Ok(Self::Ternary),
            "unknown" | "" => Ok(Self::Unknown),
            other => Err(format!("unknown quant type {other:?}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Architecture {
    Generic,
    Llama,
    Gemma,
    Qwen,
    MiniCpm,
    Moe,
    Ssm,
}

impl Architecture {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Generic => "generic",
            Self::Llama => "llama",
            Self::Gemma => "gemma",
            Self::Qwen => "qwen",
            Self::MiniCpm => "minicpm",
            Self::Moe => "moe",
            Self::Ssm => "ssm",
        }
    }

    pub fn capability(self) -> Option<Capability> {
        match self {
            Self::Generic => None,
            Self::Llama => Some(Capability::ArchLlama),
            Self::Gemma => Some(Capability::ArchGemma),
            Self::Qwen => Some(Capability::ArchQwen),
            Self::MiniCpm => Some(Capability::ArchMiniCpm),
            Self::Moe => Some(Capability::ArchMoe),
            Self::Ssm => Some(Capability::ArchSsm),
        }
    }
}

impl std::str::FromStr for Architecture {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "generic" => Ok(Self::Generic),
            "llama" | "llama3" => Ok(Self::Llama),
            "gemma" | "gemma4" => Ok(Self::Gemma),
            "qwen" | "qwen2" => Ok(Self::Qwen),
            "minicpm" | "minicpm5" => Ok(Self::MiniCpm),
            "moe" | "mixtral" => Ok(Self::Moe),
            "ssm" | "mamba" => Ok(Self::Ssm),
            other => Err(format!("unknown architecture {other:?}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    F32,
    F16,
    Bf16,
}

impl Precision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
        }
    }
}

impl std::str::FromStr for Precision {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Ok(Self::F32),
            "f16" | "fp16" | "half" => Ok(Self::F16),
            "bf16" => Ok(Self::Bf16),
            other => Err(format!("unknown precision {other:?}")),
        }
    }
}

/// Content-addressed identity of a model artifact plus the tokenizer and
/// precision it was validated with.
///
/// `required` holds feature capabilities the workload needs; format,
/// architecture, and quant capabilities are always derived from the fields
/// above. This is what makes manifest drift visible: changing the bytes,
/// tokenizer, quant, or architecture changes the advertised capability set.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelManifest {
    pub id: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub format: ModelFormat,
    pub quant: QuantType,
    pub architecture: Architecture,
    pub tokenizer_sha256: String,
    pub precision: Precision,
    /// Feature capabilities this model needs (kv_cache, moe, lora, ...).
    #[serde(default)]
    pub required: CapabilitySet,
}

impl ModelManifest {
    /// Build a manifest from an artifact on disk. Hashing is streaming, so a
    /// multi-gigabyte GGUF does not have to fit in memory.
    pub fn from_file(
        id: impl Into<String>,
        path: &Path,
        format: ModelFormat,
        quant: QuantType,
        architecture: Architecture,
        precision: Precision,
        tokenizer: Option<&Path>,
        required: CapabilitySet,
    ) -> std::io::Result<Self> {
        let metadata = std::fs::metadata(path)?;
        let tokenizer_sha256 = match tokenizer {
            Some(path) => sha256_file(path)?,
            None => String::new(),
        };
        Ok(Self {
            id: id.into(),
            sha256: sha256_file(path)?,
            size_bytes: metadata.len(),
            format,
            quant,
            architecture,
            tokenizer_sha256,
            precision,
            required,
        })
    }

    /// Capabilities implied by the manifest itself, without `required`.
    pub fn structural_capabilities(&self) -> CapabilitySet {
        let mut caps = CapabilitySet::new();
        caps.insert(self.format.capability());
        if let Some(cap) = self.architecture.capability() {
            caps.insert(cap);
        }
        if let Some(cap) = self.quant.capability() {
            caps.insert(cap);
        }
        caps
    }

    /// Full capability requirement: structural identity plus declared features.
    pub fn capabilities(&self) -> CapabilitySet {
        let mut caps = self.structural_capabilities();
        caps.extend(self.required.iter().copied());
        caps
    }

    /// True when the identity fields (not the declared feature list) match.
    /// A node with the same id but different bytes is a manifest-drift failure,
    /// not a cache hit.
    pub fn same_artifact(&self, other: &ModelManifest) -> bool {
        self.id == other.id
            && self.sha256 == other.sha256
            && self.tokenizer_sha256 == other.tokenizer_sha256
            && self.quant == other.quant
            && self.architecture == other.architecture
            && self.precision == other.precision
    }
}

/// SHA-256 of a file, lowercase hex, streamed in 1 MiB chunks.
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex(&hasher.finalize()))
}

/// SHA-256 of a byte slice, lowercase hex.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex(&hasher.finalize())
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

// ---------------------------------------------------------------------------
// Benchmarks
// ---------------------------------------------------------------------------

/// Fixed controls recorded with every benchmark so scores are reproducible
/// and never silently mixed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchControls {
    /// Always 0 for the standardized probe: greedy decode is reproducible.
    pub temperature: f32,
    /// Discarded iterations before measurement.
    pub warmup: u32,
    /// Measured iterations; the reported value is the median.
    pub iterations: u32,
    /// Worker threads used by the backend.
    pub threads: usize,
    /// Quantization of the artifact benchmarked.
    pub quant: QuantType,
    /// Engine flags that can change execution (`--student`, `--prefix-cache`, ...).
    pub engine_flags: Vec<String>,
    pub seed: Option<u64>,
    /// Prompt length in tokens and generated length for the model probe.
    pub prompt_tokens: usize,
    pub max_tokens: usize,
}

impl Default for BenchControls {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            warmup: 1,
            iterations: 3,
            threads: 1,
            quant: QuantType::Unknown,
            engine_flags: Vec::new(),
            seed: Some(0),
            prompt_tokens: 0,
            max_tokens: 16,
        }
    }
}

/// Backend micro-kernel numbers. Present even when the model is absent, so a
/// node can advertise measured capability without guessing model performance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MicroBench {
    /// Backend that produced these numbers.
    pub backend: Backend,
    /// Dense f32 matmul throughput on this backend.
    pub matmul_gflops: f64,
    /// Effective local memory bandwidth, GiB/s, if measured.
    pub memory_gib_s: f64,
    /// Adapter/CPU description used for the measurement.
    pub adapter: String,
    pub threads: usize,
    /// True when the backend initialized and every micro-kernel ran.
    pub available: bool,
}

impl Default for MicroBench {
    fn default() -> Self {
        Self {
            backend: Backend::Cpu,
            matmul_gflops: 0.0,
            memory_gib_s: 0.0,
            adapter: String::new(),
            threads: 1,
            available: false,
        }
    }
}

/// One measured result for one `(backend, model)` pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkVector {
    pub probe_version: u32,
    pub backend: Backend,
    pub model_id: String,
    pub model_sha256: String,
    pub prefill_tokens_per_sec: f64,
    pub decode_tokens_per_sec: f64,
    pub ttft_ms: f64,
    pub peak_rss_bytes: u64,
    pub kv_bytes_per_token: u64,
    /// Number of samples after warmup; the fields above are medians.
    pub samples: u32,
    pub controls: BenchControls,
    /// Capabilities the probe actually exercised successfully on this backend.
    pub capabilities: CapabilitySet,
    pub micro: MicroBench,
}

impl BenchmarkVector {
    /// End-to-end tokens per second for a request shape. Prefill and decode
    /// are weighted by the actual token counts, not blended into one number.
    pub fn request_tokens_per_sec(&self, prompt_tokens: usize, max_tokens: usize) -> f64 {
        self.effective_request_tokens_per_sec(prompt_tokens, prompt_tokens, max_tokens)
    }

    /// Throughput when `compute_prompt_tokens` must be prefilled but the
    /// request logically contains `total_prompt_tokens` (the rest came from a
    /// warm cache). Useful work still counts toward the score; only the
    /// prefill time shrinks.
    pub fn effective_request_tokens_per_sec(
        &self,
        compute_prompt_tokens: usize,
        total_prompt_tokens: usize,
        max_tokens: usize,
    ) -> f64 {
        let prefill = if self.prefill_tokens_per_sec > 0.0 {
            compute_prompt_tokens as f64 / self.prefill_tokens_per_sec
        } else {
            0.0
        };
        let decode = if self.decode_tokens_per_sec > 0.0 {
            max_tokens as f64 / self.decode_tokens_per_sec
        } else {
            0.0
        };
        let total_secs = prefill + decode;
        if total_secs <= 0.0 {
            0.0
        } else {
            (total_prompt_tokens + max_tokens) as f64 / total_secs
        }
    }
}

/// A controller-issued benchmark ticket. A node may only submit numbers after
/// the controller has registered it and handed it the current ticket, which
/// prevents replaying stale self-reported scores.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkSubmission {
    pub node_id: String,
    pub probe_ticket: String,
    pub probe_version: u32,
    pub benchmark: BenchmarkVector,
}

// ---------------------------------------------------------------------------
// Node inventory
// ---------------------------------------------------------------------------

/// A cache entry the node can actually reuse. `warm_prefix_tokens` is the
/// token count the entry saves; the controller never assumes warmth that was
/// not advertised.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheEntry {
    pub key: String,
    pub kind: CacheKind,
    pub warm_prefix_tokens: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheKind {
    Prefix,
    ToolPrefix,
}

/// One node's capabilities on one backend, with measured hardware limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackendProfile {
    pub backend: Backend,
    pub capabilities: CapabilitySet,
    pub max_context_tokens: usize,
    /// Memory available to this backend (VRAM for Vulkan, usable RAM for CPU).
    pub memory_bytes: u64,
    pub threads: usize,
    pub adapter: String,
    pub probe_version: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NodeInventory {
    pub models: Vec<ModelManifest>,
    pub backends: Vec<BackendProfile>,
    #[serde(default)]
    pub cache: Vec<CacheEntry>,
}

impl NodeInventory {
    pub fn model(&self, model_id: &str, sha256: Option<&str>) -> Option<&ModelManifest> {
        self.models
            .iter()
            .find(|model| model.id == model_id && sha256.map_or(true, |sha| model.sha256 == sha))
    }

    pub fn backend(&self, backend: Backend) -> Option<&BackendProfile> {
        self.backends
            .iter()
            .find(|profile| profile.backend == backend)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeRegistration {
    pub node_id: String,
    pub endpoint: String,
    pub inventory: NodeInventory,
    #[serde(default)]
    pub benchmarks: Vec<BenchmarkVector>,
    #[serde(default)]
    pub queue_depth: u32,
    #[serde(default)]
    pub started_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegisterResponse {
    pub node_id: String,
    pub probe_ticket: String,
    pub probe_version: u32,
    pub heartbeat_interval_ms: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HeartbeatRequest {
    /// Registered node id. The plain `/cluster/heartbeat` route reads it here.
    #[serde(default)]
    pub node_id: String,
    #[serde(default)]
    pub queue_depth: u32,
    #[serde(default)]
    pub inventory: Option<NodeInventory>,
    /// Request a fresh benchmark ticket (after a restart or config change).
    #[serde(default)]
    pub request_probe_ticket: bool,
    #[serde(default)]
    pub cache: Option<Vec<CacheEntry>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeartbeatResponse {
    pub probe_ticket: String,
    pub probe_version: u32,
    pub heartbeat_interval_ms: u64,
    /// The controller wants a fresh standardized probe.
    pub benchmark_requested: bool,
}

/// Controller's view of one node. This type is public so tests can build fake
/// nodes without starting a server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeRecord {
    pub node_id: String,
    pub endpoint: String,
    pub inventory: NodeInventory,
    pub benchmarks: Vec<BenchmarkVector>,
    pub queue_depth: u32,
    pub rtt_ms: f64,
    pub last_heartbeat_ms: u64,
    pub registered_ms: u64,
    pub healthy: bool,
    /// Current controller-issued ticket. Benchmark submissions must match it.
    pub probe_ticket: String,
}

impl NodeRecord {
    pub fn new(
        node_id: impl Into<String>,
        endpoint: impl Into<String>,
        inventory: NodeInventory,
        now_ms: u64,
    ) -> Self {
        Self {
            node_id: node_id.into(),
            endpoint: endpoint.into(),
            inventory,
            benchmarks: Vec::new(),
            queue_depth: 0,
            rtt_ms: 0.0,
            last_heartbeat_ms: now_ms,
            registered_ms: now_ms,
            healthy: true,
            probe_ticket: String::new(),
        }
    }

    pub fn benchmark(&self, backend: Backend, model_id: &str) -> Option<&BenchmarkVector> {
        self.benchmarks
            .iter()
            .find(|bench| bench.backend == backend && bench.model_id == model_id)
    }

    pub fn backend_profile(&self, backend: Backend) -> Option<&BackendProfile> {
        self.inventory.backend(backend)
    }

    /// Warm prefix length for a request, or zero when nothing matches.
    pub fn warm_prefix_tokens(&self, request: &PlacementRequest) -> usize {
        let mut warm = 0usize;
        for entry in &self.inventory.cache {
            let matches = match entry.kind {
                CacheKind::Prefix => request.prefix_key.as_deref() == Some(entry.key.as_str()),
                CacheKind::ToolPrefix => {
                    request.tool_prefix_key.as_deref() == Some(entry.key.as_str())
                }
            };
            if matches {
                warm = warm.max(entry.warm_prefix_tokens);
            }
        }
        warm
    }

    /// Mark stale after a heartbeat timeout.
    pub fn is_live(&self, now_ms: u64, timeout_ms: u64) -> bool {
        self.healthy && now_ms.saturating_sub(self.last_heartbeat_ms) <= timeout_ms
    }
}

// ---------------------------------------------------------------------------
// Placement
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacementRequest {
    pub request_id: String,
    pub model_id: String,
    #[serde(default)]
    pub model_sha256: Option<String>,
    /// Extra capabilities the request needs beyond the manifest's requirements.
    #[serde(default)]
    pub required_capabilities: CapabilitySet,
    pub prompt_tokens: usize,
    pub max_tokens: usize,
    #[serde(default)]
    pub expected_context: Option<usize>,
    #[serde(default)]
    pub prefix_key: Option<String>,
    #[serde(default)]
    pub tool_prefix_key: Option<String>,
    /// Nodes to skip (previous failed attempts during failover).
    #[serde(default)]
    pub exclude_nodes: Vec<String>,
}

impl PlacementRequest {
    pub fn expected_context(&self) -> usize {
        self.expected_context
            .unwrap_or(self.prompt_tokens.saturating_add(self.max_tokens))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreBreakdown {
    /// End-to-end tokens/sec for the request shape.
    pub tokens_per_sec: f64,
    /// Local cache warmth multiplier (1.0 = cold).
    pub cache_multiplier: f64,
    /// Memory-headroom multiplier in [0.8, 1.0].
    pub memory_multiplier: f64,
    /// Queue-depth multiplier in (0, 1].
    pub queue_multiplier: f64,
    /// Network RTT multiplier in (0, 1].
    pub rtt_multiplier: f64,
    /// Final product; compared descending.
    pub score: f64,
    /// Warm prefix tokens the node claims for this request.
    pub warm_prefix_tokens: usize,
    pub estimated_kv_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacementDecision {
    pub request_id: String,
    pub node_id: String,
    pub endpoint: String,
    pub backend: Backend,
    pub model_id: String,
    pub model_sha256: String,
    pub score: f64,
    pub breakdown: ScoreBreakdown,
    /// Human-readable reason for the decision, useful in logs.
    pub reason: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlacementErrorCode {
    MissingModel,
    CapabilityMismatch,
    ContextTooLong,
    InsufficientMemory,
    NoHealthyNode,
    InvalidRequest,
}

impl PlacementErrorCode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MissingModel => "missing_model",
            Self::CapabilityMismatch => "capability_mismatch",
            Self::ContextTooLong => "context_too_long",
            Self::InsufficientMemory => "insufficient_memory",
            Self::NoHealthyNode => "no_healthy_node",
            Self::InvalidRequest => "invalid_request",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacementError {
    pub code: PlacementErrorCode,
    pub message: String,
    #[serde(default)]
    pub details: Vec<String>,
}

impl PlacementError {
    pub fn new(code: PlacementErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            details: Vec::new(),
        }
    }

    pub fn with_details(mut self, details: Vec<String>) -> Self {
        self.details = details;
        self
    }

    pub fn status_code(&self) -> u16 {
        match self.code {
            PlacementErrorCode::MissingModel => 409,
            PlacementErrorCode::CapabilityMismatch => 422,
            PlacementErrorCode::ContextTooLong => 413,
            PlacementErrorCode::InsufficientMemory => 507,
            PlacementErrorCode::NoHealthyNode => 503,
            PlacementErrorCode::InvalidRequest => 400,
        }
    }
}

impl fmt::Display for PlacementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for PlacementError {}

#[derive(Debug, Clone)]
struct Candidate {
    node_index: usize,
    decision: PlacementDecision,
}

/// Choose the best node for a request.
///
/// Order of operations is the policy:
/// 1. Hard filters: live node, not excluded, model present (and sha match),
///    manifest capabilities plus request capabilities supported on a backend,
///    context fits, memory fits.
/// 2. Per-node best backend: only a backend that passes every hard filter is
///    scored. A node is never selected for a capability it has on another
///    backend.
/// 3. Score: measured end-to-end throughput for the request shape, then cache
///    warmth, memory headroom, queue depth, and network RTT multipliers.
/// 4. Deterministic tie-break: score desc, queue asc, node id asc, backend rank.
pub fn place(
    nodes: &[NodeRecord],
    request: &PlacementRequest,
    now_ms: u64,
    heartbeat_timeout_ms: u64,
) -> Result<PlacementDecision, PlacementError> {
    if request.prompt_tokens == 0 && request.max_tokens == 0 {
        return Err(PlacementError::new(
            PlacementErrorCode::InvalidRequest,
            "prompt_tokens and max_tokens cannot both be zero",
        ));
    }

    let expected_context = request.expected_context();
    let mut candidates: Vec<Candidate> = Vec::new();
    let mut missing_model = Vec::new();
    let mut capability_details = Vec::new();
    let mut context_details = Vec::new();
    let mut memory_details = Vec::new();
    let mut saw_model = false;

    for (index, node) in nodes.iter().enumerate() {
        if request.exclude_nodes.iter().any(|id| id == &node.node_id) {
            continue;
        }
        if !node.is_live(now_ms, heartbeat_timeout_ms) {
            continue;
        }

        let Some(manifest) = node
            .inventory
            .model(&request.model_id, request.model_sha256.as_deref())
        else {
            missing_model.push(node.node_id.clone());
            continue;
        };
        saw_model = true;

        let mut required = manifest.capabilities();
        required.extend(request.required_capabilities.iter().copied());

        let mut node_candidate: Option<Candidate> = None;
        for profile in &node.inventory.backends {
            if !profile.capabilities.is_superset(&required) {
                let missing = profile.capabilities.missing(&required);
                capability_details.push(format!(
                    "{}:{} missing [{}] (has [{}])",
                    node.node_id,
                    profile.backend,
                    missing.csv(),
                    profile.capabilities.csv()
                ));
                continue;
            }
            if expected_context > profile.max_context_tokens {
                context_details.push(format!(
                    "{}:{} max_context {} < requested {}",
                    node.node_id, profile.backend, profile.max_context_tokens, expected_context
                ));
                continue;
            }

            let Some(bench) = node.benchmark(profile.backend, &request.model_id) else {
                capability_details.push(format!(
                    "{}:{} has no probe for model {}",
                    node.node_id, profile.backend, request.model_id
                ));
                continue;
            };
            if bench.probe_version != PROBE_VERSION {
                capability_details.push(format!(
                    "{}:{} probe version {} != {}",
                    node.node_id, profile.backend, bench.probe_version, PROBE_VERSION
                ));
                continue;
            }
            if !bench.model_sha256.is_empty() && bench.model_sha256 != manifest.sha256 {
                capability_details.push(format!(
                    "{}:{} benchmark is for model bytes {}, inventory has {}",
                    node.node_id, profile.backend, bench.model_sha256, manifest.sha256
                ));
                continue;
            }

            let warm = node.warm_prefix_tokens(request);
            let effective_prompt = request.prompt_tokens.saturating_sub(warm);
            let tokens_per_sec = bench.effective_request_tokens_per_sec(
                effective_prompt,
                request.prompt_tokens,
                request.max_tokens,
            );
            if tokens_per_sec <= 0.0 {
                capability_details.push(format!(
                    "{}:{} has no usable throughput probe",
                    node.node_id, profile.backend
                ));
                continue;
            }

            let estimated_kv_bytes = bench
                .kv_bytes_per_token
                .saturating_mul(expected_context as u64);
            let required_bytes = manifest.size_bytes.saturating_add(estimated_kv_bytes);
            if profile.memory_bytes > 0 && required_bytes > profile.memory_bytes {
                memory_details.push(format!(
                    "{}:{} needs {} bytes (model {} + kv {}), has {}",
                    node.node_id,
                    profile.backend,
                    required_bytes,
                    manifest.size_bytes,
                    estimated_kv_bytes,
                    profile.memory_bytes
                ));
                continue;
            }

            let headroom = if profile.memory_bytes == 0 {
                1.0
            } else {
                (profile.memory_bytes.saturating_sub(required_bytes)) as f64
                    / profile.memory_bytes as f64
            };
            let memory_multiplier = 0.8 + 0.2 * headroom.clamp(0.0, 1.0);
            let cache_multiplier = if warm == 0 || request.prompt_tokens == 0 {
                1.0
            } else {
                1.0 + 0.25 * (warm.min(request.prompt_tokens) as f64 / request.prompt_tokens as f64)
            };
            let queue_multiplier = 1.0 / (1.0 + 0.5 * node.queue_depth as f64);
            let rtt_multiplier = 1.0 / (1.0 + node.rtt_ms.max(0.0) / 1000.0);
            let score = tokens_per_sec
                * cache_multiplier
                * memory_multiplier
                * queue_multiplier
                * rtt_multiplier;

            let breakdown = ScoreBreakdown {
                tokens_per_sec,
                cache_multiplier,
                memory_multiplier,
                queue_multiplier,
                rtt_multiplier,
                score,
                warm_prefix_tokens: warm,
                estimated_kv_bytes,
            };
            let decision = PlacementDecision {
                request_id: request.request_id.clone(),
                node_id: node.node_id.clone(),
                endpoint: node.endpoint.clone(),
                backend: profile.backend,
                model_id: manifest.id.clone(),
                model_sha256: manifest.sha256.clone(),
                score,
                breakdown,
                reason: String::new(),
            };

            let better = match &node_candidate {
                None => true,
                Some(existing) => candidate_better(
                    &decision,
                    &existing.decision,
                    node.queue_depth,
                    node.queue_depth,
                ),
            };
            if better {
                node_candidate = Some(Candidate {
                    node_index: index,
                    decision,
                });
            }
        }

        if let Some(candidate) = node_candidate {
            candidates.push(candidate);
        }
    }

    let Some(mut best) = candidates.into_iter().reduce(|best, candidate| {
        let queue = nodes[candidate.node_index].queue_depth;
        let best_queue = nodes[best.node_index].queue_depth;
        if candidate_better(&candidate.decision, &best.decision, queue, best_queue)
            && !candidate_better(&best.decision, &candidate.decision, best_queue, queue)
        {
            candidate
        } else {
            best
        }
    }) else {
        if !saw_model {
            let mut details = missing_model;
            details.sort();
            return Err(PlacementError::new(
                PlacementErrorCode::MissingModel,
                format!(
                    "no node has model {:?}{}; add the artifact or prefetch it before retrying",
                    request.model_id,
                    request
                        .model_sha256
                        .as_ref()
                        .map(|sha| format!(" (sha256 {sha})"))
                        .unwrap_or_default()
                ),
            )
            .with_details(details));
        }
        if !capability_details.is_empty() {
            let mut details = capability_details;
            details.sort();
            return Err(PlacementError::new(
                PlacementErrorCode::CapabilityMismatch,
                format!(
                    "no healthy node supports the required capabilities [{}] for model {:?}",
                    request.required_capabilities.csv(),
                    request.model_id
                ),
            )
            .with_details(details));
        }
        if !context_details.is_empty() {
            return Err(PlacementError::new(
                PlacementErrorCode::ContextTooLong,
                format!(
                    "no node can hold the expected context of {} tokens for model {:?}",
                    expected_context, request.model_id
                ),
            )
            .with_details(context_details));
        }
        if !memory_details.is_empty() {
            return Err(PlacementError::new(
                PlacementErrorCode::InsufficientMemory,
                format!(
                    "no node has enough memory for model {:?} at {} tokens",
                    request.model_id, expected_context
                ),
            )
            .with_details(memory_details));
        }
        return Err(PlacementError::new(
            PlacementErrorCode::NoHealthyNode,
            "no live node passed the placement filters; check heartbeats and node inventory",
        ));
    };

    let queue = nodes[best.node_index].queue_depth;
    best.decision.reason = format!(
        "{} wins on {} with {:.2} tok/s (cache x{:.2}, memory x{:.2}, queue x{:.2}, rtt x{:.2}); queue depth {}",
        best.decision.node_id,
        best.decision.backend,
        best.decision.breakdown.tokens_per_sec,
        best.decision.breakdown.cache_multiplier,
        best.decision.breakdown.memory_multiplier,
        best.decision.breakdown.queue_multiplier,
        best.decision.breakdown.rtt_multiplier,
        queue
    );
    Ok(best.decision)
}

/// Deterministic ordering used both inside a node (choose its best backend)
/// and across nodes. Floating scores are compared with `total_cmp`, never `==`.
fn candidate_better(
    left: &PlacementDecision,
    right: &PlacementDecision,
    left_queue: u32,
    right_queue: u32,
) -> bool {
    match left.score.total_cmp(&right.score) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => {
            if left_queue != right_queue {
                return left_queue < right_queue;
            }
            if left.node_id != right.node_id {
                return left.node_id < right.node_id;
            }
            left.backend.tie_rank() < right.backend.tie_rank()
        }
    }
}

/// Median of samples, ignoring NaN. Returns 0 for an empty set.
pub fn median(samples: &[f64]) -> f64 {
    let mut values: Vec<f64> = samples.iter().copied().filter(|v| !v.is_nan()).collect();
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

/// Validate a benchmark submission against the controller's current ticket and
/// probe version. Used by the controller before storing any numbers.
pub fn validate_benchmark(
    node: &NodeRecord,
    submission: &BenchmarkSubmission,
    controller_probe_version: u32,
) -> Result<(), PlacementError> {
    if submission.node_id != node.node_id {
        return Err(PlacementError::new(
            PlacementErrorCode::InvalidRequest,
            format!(
                "benchmark node id {:?} does not match registered node {:?}",
                submission.node_id, node.node_id
            ),
        ));
    }
    if submission.probe_version != controller_probe_version {
        return Err(PlacementError::new(
            PlacementErrorCode::InvalidRequest,
            format!(
                "probe version {} rejected: controller requires {}",
                submission.probe_version, controller_probe_version
            ),
        ));
    }
    if submission.probe_ticket.is_empty() || submission.probe_ticket != node.probe_ticket {
        return Err(PlacementError::new(
            PlacementErrorCode::InvalidRequest,
            "benchmark ticket is missing or stale; request a fresh ticket with a heartbeat",
        ));
    }
    if submission.benchmark.probe_version != controller_probe_version {
        return Err(PlacementError::new(
            PlacementErrorCode::InvalidRequest,
            format!(
                "benchmark vector version {} rejected: controller requires {}",
                submission.benchmark.probe_version, controller_probe_version
            ),
        ));
    }
    if submission.benchmark.backend != submission.benchmark.micro.backend {
        return Err(PlacementError::new(
            PlacementErrorCode::InvalidRequest,
            "benchmark backend and micro-kernel backend disagree",
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Health / snapshots
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeSnapshot {
    pub node_id: String,
    pub endpoint: String,
    pub healthy: bool,
    pub queue_depth: u32,
    pub rtt_ms: f64,
    pub last_heartbeat_ms: u64,
    pub models: Vec<String>,
    pub backends: Vec<Backend>,
    pub benchmarks: Vec<BenchmarkVector>,
    pub cache_entries: usize,
}

impl From<&NodeRecord> for NodeSnapshot {
    fn from(node: &NodeRecord) -> Self {
        Self {
            node_id: node.node_id.clone(),
            endpoint: node.endpoint.clone(),
            healthy: node.healthy,
            queue_depth: node.queue_depth,
            rtt_ms: node.rtt_ms,
            last_heartbeat_ms: node.last_heartbeat_ms,
            models: node.inventory.models.iter().map(|m| m.id.clone()).collect(),
            backends: node.inventory.backends.iter().map(|p| p.backend).collect(),
            benchmarks: node.benchmarks.clone(),
            cache_entries: node.inventory.cache.len(),
        }
    }
}

/// Compute which artifacts a node is missing relative to a desired model set.
/// The controller uses this to prefetch; a node that cannot fetch reports a
/// clear `missing_model` at placement time rather than failing silently.
pub fn missing_models(node: &NodeInventory, desired: &[ModelManifest]) -> Vec<ModelManifest> {
    desired
        .iter()
        .filter(|want| node.model(&want.id, Some(&want.sha256)).is_none())
        .cloned()
        .collect()
}

/// What one node still needs before it can serve a desired model set. Phase 1
/// reports this plan; moving bytes is left to an operator or a later artifact
/// transfer service.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefetchPlan {
    pub node_id: String,
    pub endpoint: String,
    pub missing_models: Vec<ModelManifest>,
}

/// Per-backend capability matrix reported for a node. This exists so a node
/// that has, say, `kv_cache` on CPU but not on Vulkan cannot claim parity by
/// accident.
pub fn capability_matrix(inventory: &NodeInventory) -> BTreeMap<Backend, CapabilitySet> {
    inventory
        .backends
        .iter()
        .map(|profile| (profile.backend, profile.capabilities.clone()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::bench::{synthetic_vector, PROBE_MAX_TOKENS};
    use std::path::PathBuf;

    fn manifest(required: &[Capability]) -> ModelManifest {
        ModelManifest {
            id: "mini".into(),
            sha256: "sha256-model-mini".into(),
            size_bytes: 700 * 1024 * 1024,
            format: ModelFormat::Gguf,
            quant: QuantType::Q4K,
            architecture: Architecture::Llama,
            tokenizer_sha256: "sha256-tokenizer".into(),
            precision: Precision::F32,
            required: CapabilitySet::from_iter(required.iter().copied()),
        }
    }

    fn profile(
        backend: Backend,
        model: &ModelManifest,
        extra: &[Capability],
        memory_bytes: u64,
    ) -> BackendProfile {
        let mut caps = model.capabilities();
        caps.extend(extra.iter().copied());
        BackendProfile {
            backend,
            capabilities: caps,
            max_context_tokens: 32_768,
            memory_bytes,
            threads: 4,
            adapter: format!("{backend}-test"),
            probe_version: PROBE_VERSION,
        }
    }

    fn inventory(model: &ModelManifest, profiles: Vec<BackendProfile>) -> NodeInventory {
        NodeInventory {
            models: vec![model.clone()],
            backends: profiles,
            cache: Vec::new(),
        }
    }

    fn fake_node(
        id: &str,
        model: &ModelManifest,
        backend: Backend,
        prefill: f64,
        decode: f64,
    ) -> NodeRecord {
        fake_node_with(id, model, backend, prefill, decode, 0)
    }

    fn fake_node_with(
        id: &str,
        model: &ModelManifest,
        backend: Backend,
        prefill: f64,
        decode: f64,
        queue_depth: u32,
    ) -> NodeRecord {
        let mut node = NodeRecord::new(
            id,
            format!("http://{id}:9000"),
            inventory(
                model,
                vec![profile(backend, model, &[], 8 * 1024 * 1024 * 1024)],
            ),
            0,
        );
        node.queue_depth = queue_depth;
        node.benchmarks = vec![synthetic_vector(backend, model, prefill, decode)];
        node
    }

    fn request(required: &[Capability]) -> PlacementRequest {
        PlacementRequest {
            request_id: "req-1".into(),
            model_id: "mini".into(),
            model_sha256: None,
            required_capabilities: CapabilitySet::from_iter(required.iter().copied()),
            prompt_tokens: 128,
            max_tokens: PROBE_MAX_TOKENS,
            expected_context: None,
            prefix_key: None,
            tool_prefix_key: None,
            exclude_nodes: Vec::new(),
        }
    }

    #[test]
    fn fastest_capability_compatible_node_wins() {
        let model = manifest(&[Capability::KvCache]);
        let slow = fake_node("slow", &model, Backend::Cpu, 100.0, 20.0);
        let fast = fake_node("fast", &model, Backend::Cpu, 400.0, 80.0);
        let decision = place(&[slow, fast], &request(&[]), 1_000, 30_000).unwrap();
        assert_eq!(decision.node_id, "fast");
        assert_eq!(decision.backend, Backend::Cpu);
        assert!(decision.breakdown.tokens_per_sec > 0.0);
    }

    #[test]
    fn vulkan_with_a_better_measured_score_wins_over_cpu() {
        let model = manifest(&[Capability::KvCache]);
        let cpu = fake_node("cpu-node", &model, Backend::Cpu, 200.0, 40.0);
        let vulkan = fake_node("vulkan-node", &model, Backend::Vulkan, 800.0, 160.0);
        let decision = place(&[cpu, vulkan], &request(&[]), 1_000, 30_000).unwrap();
        assert_eq!(decision.node_id, "vulkan-node");
        assert_eq!(decision.backend, Backend::Vulkan);
    }

    #[test]
    fn a_node_lacking_a_required_capability_is_never_selected() {
        let model = manifest(&[Capability::KvCache]);
        let mut capable = fake_node("cpu-capable", &model, Backend::Cpu, 100.0, 20.0);
        capable.inventory.backends[0]
            .capabilities
            .insert(Capability::Moe);
        // Vulkan is much faster but has no MoE conformance.
        let fast_incapable = fake_node("vulkan-fast", &model, Backend::Vulkan, 900.0, 200.0);
        let mut incapable = fast_incapable.clone();
        incapable.inventory.backends[0]
            .capabilities
            .0
            .remove(&Capability::Moe);

        let decision = place(
            &[capable.clone(), incapable.clone()],
            &request(&[Capability::Moe]),
            1_000,
            30_000,
        )
        .unwrap();
        assert_eq!(decision.node_id, "cpu-capable");

        let error = place(&[incapable], &request(&[Capability::Moe]), 1_000, 30_000).unwrap_err();
        assert_eq!(error.code, PlacementErrorCode::CapabilityMismatch);
        assert!(error.details.iter().any(|detail| detail.contains("moe")));
    }

    #[test]
    fn per_backend_capabilities_do_not_leak_across_backends() {
        let model = manifest(&[Capability::KvCache]);
        let mut node = fake_node("hybrid", &model, Backend::Cpu, 50.0, 10.0);
        // CPU passes; Vulkan on the same node is faster but lacks kv_cache.
        let mut vulkan_profile = profile(Backend::Vulkan, &model, &[], 8 << 30);
        vulkan_profile.capabilities.0.remove(&Capability::KvCache);
        node.inventory.backends.push(vulkan_profile);
        node.benchmarks
            .push(synthetic_vector(Backend::Vulkan, &model, 900.0, 200.0));

        let decision = place(&[node], &request(&[]), 1_000, 30_000).unwrap();
        assert_eq!(decision.backend, Backend::Cpu);
    }

    #[test]
    fn cache_warmth_is_preferred_when_throughput_ties() {
        let model = manifest(&[Capability::KvCache]);
        let cold = fake_node("cold", &model, Backend::Cpu, 300.0, 60.0);
        let mut warm = fake_node("warm", &model, Backend::Cpu, 300.0, 60.0);
        warm.inventory.cache.push(CacheEntry {
            key: "prefix-abc".into(),
            kind: CacheKind::Prefix,
            warm_prefix_tokens: 96,
        });
        let mut req = request(&[]);
        req.prefix_key = Some("prefix-abc".into());
        let decision = place(&[cold, warm], &req, 1_000, 30_000).unwrap();
        assert_eq!(decision.node_id, "warm");
        assert_eq!(decision.breakdown.warm_prefix_tokens, 96);
        assert!(decision.breakdown.cache_multiplier > 1.0);
    }

    #[test]
    fn queue_depth_breaks_a_throughput_tie() {
        let model = manifest(&[Capability::KvCache]);
        let busy = fake_node_with("busy", &model, Backend::Cpu, 300.0, 60.0, 8);
        let idle = fake_node_with("idle", &model, Backend::Cpu, 300.0, 60.0, 0);
        let decision = place(&[busy, idle], &request(&[]), 1_000, 30_000).unwrap();
        assert_eq!(decision.node_id, "idle");
        assert!(decision.breakdown.queue_multiplier > 0.9);
    }

    #[test]
    fn unhealthy_nodes_are_skipped_and_excluded_nodes_fail_over() {
        let model = manifest(&[Capability::KvCache]);
        let first = fake_node_with("first", &model, Backend::Cpu, 900.0, 180.0, 0);
        let second = fake_node_with("second", &model, Backend::Cpu, 300.0, 60.0, 0);

        // First choice is the fast node.
        assert_eq!(
            place(
                &[first.clone(), second.clone()],
                &request(&[]),
                1_000,
                30_000
            )
            .unwrap()
            .node_id,
            "first"
        );

        // Failover: exclude it and land on the next best.
        let mut failover = request(&[]);
        failover.exclude_nodes = vec!["first".into()];
        assert_eq!(
            place(&[first.clone(), second.clone()], &failover, 1_000, 30_000)
                .unwrap()
                .node_id,
            "second"
        );

        // A stale heartbeat is unhealthy even without an explicit exclusion.
        let mut stale = first.clone();
        stale.last_heartbeat_ms = 0;
        let mut fresh = second;
        fresh.last_heartbeat_ms = 99_000;
        assert_eq!(
            place(&[stale, fresh], &request(&[]), 100_000, 30_000)
                .unwrap()
                .node_id,
            "second"
        );
    }

    #[test]
    fn missing_model_is_a_clear_error_not_a_silent_failure() {
        let model = manifest(&[Capability::KvCache]);
        let other = {
            let mut other = model.clone();
            other.id = "other".into();
            other
        };
        let mut node = fake_node("n", &model, Backend::Cpu, 100.0, 20.0);
        node.inventory.models = vec![other];
        let error = place(&[node], &request(&[]), 1_000, 30_000).unwrap_err();
        assert_eq!(error.code, PlacementErrorCode::MissingModel);
        assert!(error.message.contains("mini"));
        assert_eq!(error.status_code(), 409);
    }

    #[test]
    fn manifest_drift_sha_mismatch_is_missing_model() {
        let model = manifest(&[Capability::KvCache]);
        let node = fake_node("n", &model, Backend::Cpu, 100.0, 20.0);
        let mut req = request(&[]);
        req.model_sha256 = Some("different-bytes".into());
        let error = place(&[node], &req, 1_000, 30_000).unwrap_err();
        assert_eq!(error.code, PlacementErrorCode::MissingModel);
    }

    #[test]
    fn benchmark_for_different_model_bytes_is_not_used() {
        let model = manifest(&[Capability::KvCache]);
        let mut node = fake_node("n", &model, Backend::Cpu, 100.0, 20.0);
        node.benchmarks[0].model_sha256 = "old-bytes".into();
        let error = place(&[node], &request(&[]), 1_000, 30_000).unwrap_err();
        assert_eq!(error.code, PlacementErrorCode::CapabilityMismatch);
        assert!(error
            .details
            .iter()
            .any(|detail| detail.contains("benchmark is for model bytes")));
    }

    #[test]
    fn stale_probe_versions_are_never_used() {
        let model = manifest(&[Capability::KvCache]);
        let mut node = fake_node("n", &model, Backend::Cpu, 100.0, 20.0);
        node.benchmarks[0].probe_version = PROBE_VERSION + 1;
        let error = place(&[node], &request(&[]), 1_000, 30_000).unwrap_err();
        assert_eq!(error.code, PlacementErrorCode::CapabilityMismatch);
        assert!(error
            .details
            .iter()
            .any(|detail| detail.contains("probe version")));
    }

    #[test]
    fn exact_ties_are_broken_deterministically_by_node_id() {
        let model = manifest(&[Capability::KvCache]);
        let a = fake_node("alpha", &model, Backend::Cpu, 300.0, 60.0);
        let b = fake_node("beta", &model, Backend::Cpu, 300.0, 60.0);
        let first = place(&[a.clone(), b.clone()], &request(&[]), 1_000, 30_000).unwrap();
        let second = place(&[b, a], &request(&[]), 1_000, 30_000).unwrap();
        assert_eq!(first.node_id, "alpha");
        assert_eq!(second.node_id, "alpha");
        assert_eq!(first.score, second.score);
    }

    #[test]
    fn capability_sets_are_per_backend_and_order_independent() {
        let model = manifest(&[Capability::KvCache]);
        let inv = inventory(
            &model,
            vec![
                profile(Backend::Cpu, &model, &[Capability::PrefixCache], 8 << 30),
                profile(Backend::Vulkan, &model, &[], 8 << 30),
            ],
        );
        let matrix = capability_matrix(&inv);
        assert!(matrix[&Backend::Cpu].contains(Capability::PrefixCache));
        assert!(!matrix[&Backend::Vulkan].contains(Capability::PrefixCache));
        let other = NodeInventory {
            models: inv.models.clone(),
            backends: inv.backends.iter().rev().cloned().collect(),
            cache: Vec::new(),
        };
        assert_eq!(matrix, capability_matrix(&other));
    }

    #[test]
    fn context_and_memory_limits_are_hard_filters() {
        let model = manifest(&[Capability::KvCache]);
        let mut node = fake_node("n", &model, Backend::Cpu, 100.0, 20.0);
        node.inventory.backends[0].max_context_tokens = 64;
        let mut req = request(&[]);
        req.prompt_tokens = 100;
        req.max_tokens = 20;
        let error = place(&[node], &req, 1_000, 30_000).unwrap_err();
        assert_eq!(error.code, PlacementErrorCode::ContextTooLong);

        let mut node = fake_node("n", &model, Backend::Cpu, 100.0, 20.0);
        node.inventory.backends[0].memory_bytes = 1024;
        let error = place(&[node], &request(&[]), 1_000, 30_000).unwrap_err();
        assert_eq!(error.code, PlacementErrorCode::InsufficientMemory);
    }

    #[test]
    fn missing_models_lists_the_prefetch_set() {
        let model = manifest(&[Capability::KvCache]);
        let node = fake_node("n", &model, Backend::Cpu, 100.0, 20.0);
        let inventory = node.inventory.clone();
        assert!(missing_models(&inventory, &[model.clone()]).is_empty());
        let mut other = model.clone();
        other.id = "other".into();
        let missing = missing_models(&inventory, &[other.clone()]);
        assert_eq!(missing, vec![other]);
    }

    #[test]
    fn manifest_hash_changes_when_identity_changes() {
        let a = manifest(&[Capability::KvCache]);
        let mut b = a.clone();
        assert!(a.same_artifact(&b));
        b.quant = QuantType::Q4_0;
        assert!(!a.same_artifact(&b));
        b = a.clone();
        b.tokenizer_sha256 = "other-tokenizer".into();
        assert!(!a.same_artifact(&b));
    }

    #[test]
    fn sha256_file_matches_known_bytes() {
        let dir =
            std::env::temp_dir().join(format!("ferrisres-cluster-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path: PathBuf = dir.join("bytes.bin");
        std::fs::write(&path, b"abc").unwrap();
        let expected = sha256_bytes(b"abc");
        assert_eq!(sha256_file(&path).unwrap(), expected);
        assert_eq!(
            expected,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn median_is_stable_and_ignores_nan() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
        assert_eq!(median(&[f64::NAN, 5.0]), 5.0);
        assert_eq!(median(&[]), 0.0);
    }

    #[test]
    fn request_tokens_per_sec_weights_prefill_and_decode() {
        let model = manifest(&[Capability::KvCache]);
        let vector = synthetic_vector(Backend::Cpu, &model, 1000.0, 100.0);
        // 100 prefill tokens: 0.1 s. 100 decode tokens: 1.0 s. 200 / 1.1.
        let tps = vector.request_tokens_per_sec(100, 100);
        assert!((tps - 200.0 / 1.1).abs() < 1e-9);
    }
}
