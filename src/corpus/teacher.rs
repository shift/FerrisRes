//! Teacher endpoint client and on-disk response cache.
//!
//! Transport is delegated to `vincents-llm`'s OpenAI-compatible provider, so
//! there is exactly one reviewed HTTP client in the stack. This module adds
//! what the generator needs on top of it: local pacing, a retry policy,
//! response classification and a cache that makes a repeat run free.
//!
//! Two invariants live here:
//!
//! - every successful response is cached under a key derived from
//!   `model|seed|temperature|prompt`, so a repeat run issues no request;
//! - a request that fails for any reason other than a rate limit or a 5xx
//!   marks the client dead, and no further request is issued.
//!
//! The bearer token comes from the caller (which reads `OPENAI_API_KEY` only),
//! is placed in the provider's configuration, and is never logged, cached or
//! written to disk.

use crate::corpus::plan::sha256_hex;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;
use vincents_llm::openai::{OpenAIConfig, OpenAIProvider};
use vincents_llm::types::{ChatCompletionRequest, ChatMessage};
use vincents_llm::{LLMError, LLMProvider, RateLimiter, RetryConfig, RetryPolicy, RetryStrategy};

/// Attempts after the first one, for a retryable failure.
pub const MAX_RETRIES: u32 = 3;

/// Backoff used when a rate-limit error carries no `retry_after`.
pub const DEFAULT_INITIAL_DELAY: Duration = Duration::from_secs(1);

/// Upper bound on one backoff step.
pub const DEFAULT_MAX_DELAY: Duration = Duration::from_secs(60);

/// Length of a cache key, in lowercase hex characters.
pub const CACHE_KEY_CHARS: usize = 32;

// ---------------------------------------------------------------------------
// Responses and classification
// ---------------------------------------------------------------------------

/// What the endpoint answered, and what it cost.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CachedResponse {
    pub content: String,
    #[serde(default)]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub usage: Option<Value>,
    /// The model id the server reports it used, when it reports one.
    ///
    /// Alias ids route to other models, so this is kept separate from the
    /// requested id: a record should say what answered.
    #[serde(default)]
    pub model: Option<String>,
    /// The server's `system_fingerprint`, when it sends one.
    #[serde(default)]
    pub system_fingerprint: Option<String>,
    /// `timings.predicted_per_second`, when the endpoint reports it.
    #[serde(default)]
    pub predicted_per_second: Option<f64>,
    /// Reasoning tokens reported in `usage`, when the endpoint sent them.
    ///
    /// The pinned `vincents-llm` revision parses `choices[0].message` into
    /// `ChatMessage` and does not keep `reasoning_content`, so this is the
    /// signal the client can actually surface. It is never used as text.
    #[serde(default)]
    pub reasoning_tokens: Option<u32>,
}

/// Whether a response may become a training record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    pub ok: bool,
    pub error: Option<String>,
}

/// Classify a response. Empty content and truncated content are not records.
pub fn classify(response: &CachedResponse) -> Verdict {
    if response.content.trim().is_empty() {
        let error = match response.reasoning_tokens {
            Some(tokens) if tokens > 0 => {
                format!("empty content: {tokens} reasoning tokens, no answer text")
            }
            _ => "empty content".to_string(),
        };
        return Verdict {
            ok: false,
            error: Some(error),
        };
    }
    if response.finish_reason.as_deref() == Some("length") {
        return Verdict {
            ok: false,
            error: Some("truncated: finish_reason is length".to_string()),
        };
    }
    Verdict {
        ok: true,
        error: None,
    }
}

// ---------------------------------------------------------------------------
// Cache key and cache
// ---------------------------------------------------------------------------

/// Monotonic counter that makes a temporary file name unique per write.
///
/// The name is `{key}.{pid}.{counter}.tmp`, so two writers for the same key
/// create two different inodes. A shared `{key}.json.tmp` name does not work:
/// `File::create` truncates, so the second writer would truncate the first
/// writer's inode and write over it, and a reader could see a spliced file
/// after either writer renames it.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Every input that reaches the request body, plus the endpoint.
///
/// A struct rather than positional arguments: a mis-ordered call cannot be
/// written, and a new field is a compile error at every call site until it is
/// supplied.
#[derive(Debug, Clone, Copy)]
pub struct CacheKeyInputs<'a> {
    pub base_url: &'a str,
    pub model: &'a str,
    pub seed: u64,
    pub temperature: f64,
    pub top_p: f64,
    pub max_tokens: usize,
    pub repeat_penalty: f64,
    pub prompt: &'a str,
}

/// Stable cache key for one request.
///
/// Floats are formatted with their shortest round-trip representation, so the
/// same spec always produces the same key. The seed is part of the key because
/// the request carries it; a server may ignore it, so a cache hit is a statement
/// about this machine's cache, not a claim about model determinism. The endpoint
/// is part of the key because two servers exposing the same model id must not
/// share entries: `served_model` is the only evidence of which one answered.
pub fn cache_key(inputs: &CacheKeyInputs<'_>) -> String {
    let material = format!(
        "{}|{}|{}|{}|{}|{}|{}|{}",
        inputs.base_url,
        inputs.model,
        inputs.seed,
        inputs.temperature,
        inputs.top_p,
        inputs.max_tokens,
        inputs.repeat_penalty,
        inputs.prompt
    );
    sha256_hex(material.as_bytes())[..CACHE_KEY_CHARS].to_string()
}

/// One JSON file per response, written atomically.
pub struct ResponseCache {
    dir: PathBuf,
}

impl ResponseCache {
    pub fn new(dir: &Path) -> Self {
        Self {
            dir: dir.to_path_buf(),
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// A parsed entry, or `None` when the file is absent or unreadable.
    /// A corrupt entry is treated as a miss, never as an error: the response
    /// is fetched again and rewritten.
    pub fn get(&self, key: &str) -> Result<Option<CachedResponse>> {
        let path = self.dir.join(format!("{key}.json"));
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => {
                return Err(error).with_context(|| format!("cannot read {}", path.display()))
            }
        };
        Ok(serde_json::from_slice(&bytes).ok())
    }

    /// Write the entry through a temporary file and a rename, so a crash
    /// leaves either the old entry or the new one, never half of one.
    ///
    /// The temporary name is unique per writer (pid plus a process-wide
    /// counter), so concurrent writers for one key never share an inode. Each
    /// writer renames a complete file onto the final name; the last rename
    /// wins, and a reader sees one complete entry, never a half-written one.
    /// A shared temporary name would let one writer truncate another writer's
    /// inode, and a reader could then read a partial or spliced entry.
    pub fn put(&self, key: &str, response: &CachedResponse) -> Result<()> {
        fs::create_dir_all(&self.dir)
            .with_context(|| format!("cannot create cache dir {}", self.dir.display()))?;
        let path = self.dir.join(format!("{key}.json"));
        let unique = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = self
            .dir
            .join(format!("{key}.{}.{unique}.tmp", std::process::id()));
        let bytes = serde_json::to_vec_pretty(response)
            .with_context(|| format!("cannot serialize cache entry {key}"))?;

        // A failed write or rename must not leave this writer's temporary file
        // behind: the directory is shared, so a stray file is visible to every
        // later run and to any test that counts entries.
        let write = || -> Result<()> {
            let mut file = fs::File::create(&tmp)
                .with_context(|| format!("cannot create {}", tmp.display()))?;
            file.write_all(&bytes)
                .with_context(|| format!("cannot write {}", tmp.display()))?;
            file.sync_all()
                .with_context(|| format!("cannot flush {}", tmp.display()))?;
            Ok(())
        };
        if let Err(error) = write() {
            let _ = fs::remove_file(&tmp);
            return Err(error);
        }
        if let Err(error) = fs::rename(&tmp, &path) {
            let _ = fs::remove_file(&tmp);
            return Err(error)
                .with_context(|| format!("cannot rename {} to {}", tmp.display(), path.display()));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// Sampling and seed for one request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    pub seed: u64,
    pub temperature: f64,
    pub top_p: f64,
    pub max_tokens: usize,
    /// Sent as the top-level `repeat_penalty` field of the chat body.
    pub repeat_penalty: f64,
}

/// Everything the client needs, already resolved by the caller.
pub struct ClientConfig {
    /// OpenAI-compatible root. May or may not end in a version segment.
    pub base_url: String,
    pub model: String,
    /// Bearer token. `None` is refused: see [`TeacherClient::new`].
    pub token: Option<String>,
    pub timeout_secs: u64,
    pub max_prompts_per_minute: u32,
    pub retry: RetryConfig,
}

/// The default retry policy: exponential backoff with jitter, 3 retries.
pub fn default_retry_config() -> RetryConfig {
    RetryConfig {
        strategy: RetryStrategy::Exponential {
            initial_delay_ms: DEFAULT_INITIAL_DELAY.as_millis() as u64,
            max_delay_ms: DEFAULT_MAX_DELAY.as_millis() as u64,
            multiplier: 2.0,
            max_retries: MAX_RETRIES,
        },
        jitter: true,
        jitter_factor: 0.1,
        max_total_time_sec: 300,
        retry_on_status: &[429, 500, 502, 503, 504],
    }
}

/// True for the failures the retry policy is allowed to absorb.
fn is_retryable(error: &LLMError) -> bool {
    match error {
        LLMError::RateLimitError { .. } => true,
        LLMError::HttpError {
            status_code: Some(status),
            ..
        } => (500..600).contains(status),
        LLMError::ProviderRequest { status, .. } => (500..600).contains(status),
        _ => false,
    }
}

/// The delay before the next attempt.
///
/// A `retry_after` on a rate-limit error wins over the computed backoff, as the
/// endpoint asked for it explicitly. `None` means "do not retry".
pub fn retry_delay(policy: &mut RetryPolicy, error: &LLMError) -> Option<Duration> {
    if !is_retryable(error) {
        return None;
    }
    if let LLMError::RateLimitError {
        retry_after: Some(seconds),
        ..
    } = error
    {
        return Some(Duration::from_secs(*seconds));
    }
    policy.next_delay()
}

/// The endpoint client. One instance is shared by all workers.
pub struct TeacherClient {
    provider: OpenAIProvider,
    base_url: String,
    model: String,
    timeout: Duration,
    limiter: RateLimiter,
    retry: RetryConfig,
    dead: AtomicBool,
    requests: AtomicU64,
}

impl TeacherClient {
    /// Build the provider.
    ///
    /// The pinned `vincents-llm` revision rejects an empty key in
    /// `OpenAIProvider::with_config` (`src/openai.rs`, the
    /// `LLMError::ConfigurationError` branch), so the key is refused here by
    /// name before the provider is built. No fake key is generated.
    pub fn new(config: ClientConfig) -> Result<Self> {
        let api_key = config.token.unwrap_or_default();
        if api_key.trim().is_empty() {
            bail!(
                "OPENAI_API_KEY is required (the pinned vincents-llm revision refuses an empty \
                 key). For an endpoint that ignores the bearer token, pass the placeholder value \
                 ollama: OPENAI_API_KEY=ollama"
            );
        }
        if config.max_prompts_per_minute == 0 {
            bail!("teacher.max_prompts_per_minute must be greater than zero");
        }

        let base_url = config.base_url.trim_end_matches('/').to_string();
        let provider = OpenAIProvider::with_config(OpenAIConfig {
            api_key,
            organization_id: None,
            project_id: None,
            base_url: Some(base_url.clone()),
            default_model: Some(config.model.clone()),
            timeout_secs: Some(config.timeout_secs),
            default_service_tier: None,
        })
        .map_err(|error| anyhow!("cannot build the teacher provider: {error}"))?;

        Ok(Self {
            provider,
            base_url,
            model: config.model,
            timeout: Duration::from_secs(config.timeout_secs.max(1)),
            limiter: RateLimiter::new(config.max_prompts_per_minute as u64),
            retry: config.retry,
            dead: AtomicBool::new(false),
            requests: AtomicU64::new(0),
        })
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// The endpoint root the client sends to, without a trailing slash.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// HTTP requests issued so far, retries included.
    pub fn requests(&self) -> u64 {
        self.requests.load(Ordering::SeqCst)
    }

    pub fn is_dead(&self) -> bool {
        self.dead.load(Ordering::SeqCst)
    }

    /// One completion, paced and retried.
    pub async fn complete(&self, prompt: &str, sampling: &Sampling) -> Result<CachedResponse> {
        if self.is_dead() {
            bail!("teacher client is dead after an earlier request failed");
        }
        let request = ChatCompletionRequest {
            model: self.model.clone(),
            messages: vec![ChatMessage::user(prompt)],
            max_tokens: Some(sampling.max_tokens as u32),
            temperature: Some(sampling.temperature),
            top_p: Some(sampling.top_p),
            stream: Some(false),
            seed: Some(sampling.seed as i64),
            extra_params: [(
                "repeat_penalty".to_string(),
                serde_json::json!(sampling.repeat_penalty),
            )]
            .into_iter()
            .collect(),
            ..Default::default()
        };

        let mut policy = RetryPolicy::new(self.retry.clone());
        let mut attempt = 0u32;
        loop {
            self.limiter
                .acquire()
                .await
                .map_err(|error| anyhow!("teacher pacing failed: {error}"))?;
            self.requests.fetch_add(1, Ordering::SeqCst);

            let outcome = match tokio::time::timeout(
                self.timeout,
                self.provider.chat_completion(request.clone()),
            )
            .await
            {
                Ok(result) => result,
                Err(_) => {
                    self.dead.store(true, Ordering::SeqCst);
                    bail!(
                        "teacher request timed out after {} seconds",
                        self.timeout.as_secs()
                    );
                }
            };

            match outcome {
                Ok(response) => return cached_from_response(response),
                Err(error) => {
                    let delay = retry_delay(&mut policy, &error);
                    match delay {
                        Some(delay) if attempt < self.retry.strategy.max_retries() => {
                            attempt += 1;
                            tokio::time::sleep(delay).await;
                        }
                        _ => {
                            self.dead.store(true, Ordering::SeqCst);
                            bail!("{error}");
                        }
                    }
                }
            }
        }
    }
}

fn cached_from_response(
    response: vincents_llm::types::ChatCompletionResponse,
) -> Result<CachedResponse> {
    let choice = response
        .choices
        .first()
        .ok_or_else(|| anyhow!("teacher response has no choices"))?;
    let content = choice.message.content().unwrap_or_default().to_string();
    let finish_reason = choice.finish_reason.clone();
    let reasoning_tokens = response
        .usage
        .as_ref()
        .and_then(|usage| usage.reasoning_tokens);
    let model = Some(response.model.clone()).filter(|model| !model.trim().is_empty());
    let system_fingerprint = response.system_fingerprint.clone();
    // `timings` is not modelled by the client, so it arrives in the unknown
    // field map. It is provenance, never record text.
    let predicted_per_second = response
        .unknown("timings")
        .and_then(|timings| timings.get("predicted_per_second"))
        .and_then(Value::as_f64);
    let usage = response
        .usage
        .as_ref()
        .map(serde_json::to_value)
        .transpose()
        .context("cannot serialize teacher usage")?;
    Ok(CachedResponse {
        content,
        finish_reason,
        usage,
        model,
        system_fingerprint,
        predicted_per_second,
        reasoning_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read};
    use std::net::TcpListener;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;
    use std::thread;

    const FIXTURE_429: &str = include_str!("testdata/teacher-response-429.json");
    const FIXTURE_OK: &str = include_str!("testdata/teacher-response-ok.json");
    const FIXTURE_LENGTH: &str = include_str!("testdata/teacher-response-length.json");
    const FIXTURE_REASONING: &str =
        include_str!("testdata/teacher-response-reasoning-truncated.json");

    fn unique_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        std::env::temp_dir().join(format!(
            "ferrisres-corpus-gen-{tag}-{}-{n}",
            std::process::id()
        ))
    }

    fn sampling() -> Sampling {
        Sampling {
            seed: 7,
            temperature: 0.0,
            top_p: 1.0,
            max_tokens: 32,
            repeat_penalty: 1.08,
        }
    }

    /// A test retry policy with millisecond delays, so a retry costs no time.
    fn fast_retry() -> RetryConfig {
        RetryConfig {
            strategy: RetryStrategy::Exponential {
                initial_delay_ms: 1,
                max_delay_ms: 2,
                multiplier: 2.0,
                max_retries: MAX_RETRIES,
            },
            jitter: false,
            jitter_factor: 0.0,
            max_total_time_sec: 5,
            retry_on_status: &[429, 500, 502, 503, 504],
        }
    }

    fn client(base_url: String, retry: RetryConfig) -> TeacherClient {
        TeacherClient::new(ClientConfig {
            base_url,
            model: "test-model".to_string(),
            token: Some("test-token".to_string()),
            timeout_secs: 5,
            max_prompts_per_minute: 6000,
            retry,
        })
        .expect("client builds")
    }

    fn fixture_body(fixture: &str) -> String {
        let value: Value = serde_json::from_str(fixture).expect("fixture is JSON");
        serde_json::to_string(&value).expect("fixture serializes")
    }

    fn content_of(fixture: &str) -> String {
        let value: Value = serde_json::from_str(fixture).expect("fixture is JSON");
        value["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_default()
            .to_string()
    }

    /// A one-thread HTTP/1.1 server that replays `responses` in order and
    /// counts the requests it received.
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
                            let response = responses
                                .get(index)
                                .cloned()
                                .unwrap_or_else(|| http_response(200, &[], "{}"));
                            serve_once(stream, &response);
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

    fn http_response(status: u16, headers: &[(&str, &str)], body: &str) -> String {
        let reason = match status {
            200 => "OK",
            429 => "Too Many Requests",
            _ => "Error",
        };
        let extra: String = headers
            .iter()
            .map(|(name, value)| format!("{name}: {value}\r\n"))
            .collect();
        format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{extra}\r\n{body}",
            body.len()
        )
    }

    /// Build the fixture's 429 as a wire response: status and headers come
    /// from the fixture so the test speaks the same shape as the corpus build.
    fn fixture_429_response() -> String {
        let value: Value = serde_json::from_str(FIXTURE_429).expect("429 fixture");
        let status = value["status_code"].as_u64().expect("status_code") as u16;
        let mut headers = Vec::new();
        if let Some(map) = value["headers"].as_object() {
            for (name, value) in map {
                headers.push((name.as_str(), value.as_str().unwrap_or_default()));
            }
        }
        let body = serde_json::to_string(&value["body"]).expect("429 body");
        let borrowed: Vec<(&str, &str)> = headers
            .iter()
            .map(|(name, value)| (*name, *value))
            .collect();
        http_response(status, &borrowed, &body)
    }

    /// One baseline; each test below flips exactly one field.
    fn key_inputs<'a>(prompt: &'a str) -> CacheKeyInputs<'a> {
        CacheKeyInputs {
            base_url: "http://127.0.0.1:1/v1",
            model: "m",
            seed: 1,
            temperature: 0.7,
            top_p: 0.95,
            max_tokens: 80,
            repeat_penalty: 1.08,
            prompt,
        }
    }

    #[test]
    fn cache_key_changes_with_every_sampling_input() {
        let base = key_inputs("prompt");
        let key = cache_key(&base);
        assert_eq!(key.len(), CACHE_KEY_CHARS);
        assert!(key
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()));
        // Two identical requests share one entry.
        assert_eq!(key, cache_key(&key_inputs("prompt")));

        let mut changed = base;
        changed.base_url = "http://127.0.0.1:2/v1";
        assert_ne!(key, cache_key(&changed), "base_url must key the entry");

        let mut changed = base;
        changed.model = "other";
        assert_ne!(key, cache_key(&changed), "model must key the entry");

        let mut changed = base;
        changed.seed = 2;
        assert_ne!(key, cache_key(&changed), "seed must key the entry");

        let mut changed = base;
        changed.temperature = 0.1;
        assert_ne!(key, cache_key(&changed), "temperature must key the entry");

        let mut changed = base;
        changed.top_p = 0.5;
        assert_ne!(key, cache_key(&changed), "top_p must key the entry");

        let mut changed = base;
        changed.max_tokens = 81;
        assert_ne!(key, cache_key(&changed), "max_tokens must key the entry");

        let mut changed = base;
        changed.repeat_penalty = 1.2;
        assert_ne!(
            key,
            cache_key(&changed),
            "repeat_penalty must key the entry"
        );

        assert_ne!(
            key,
            cache_key(&key_inputs("another prompt")),
            "prompt must key the entry"
        );
    }

    #[test]
    fn truncation_classification_uses_the_fixtures() {
        for fixture in [FIXTURE_LENGTH, FIXTURE_REASONING] {
            let response = CachedResponse {
                content: content_of(fixture),
                finish_reason: Some("length".to_string()),
                usage: None,
                model: None,
                system_fingerprint: None,
                predicted_per_second: None,
                reasoning_tokens: None,
            };
            let verdict = classify(&response);
            assert!(!verdict.ok, "a truncated fixture must be rejected");
            assert!(verdict.error.is_some());
        }

        let ok = CachedResponse {
            content: content_of(FIXTURE_OK),
            finish_reason: Some("stop".to_string()),
            usage: None,
            model: None,
            system_fingerprint: None,
            predicted_per_second: None,
            reasoning_tokens: None,
        };
        assert!(classify(&ok).ok);

        let reasoning_only = CachedResponse {
            content: String::new(),
            finish_reason: Some("stop".to_string()),
            usage: None,
            model: None,
            system_fingerprint: None,
            predicted_per_second: None,
            reasoning_tokens: Some(12),
        };
        let verdict = classify(&reasoning_only);
        assert!(!verdict.ok);
        assert!(verdict.error.unwrap().contains("reasoning"));
    }

    #[test]
    fn retry_after_header_wins_over_backoff() {
        let fixture: Value = serde_json::from_str(FIXTURE_429).expect("429 fixture");
        let wait_seconds = fixture["client_expectation"]["wait_seconds"]
            .as_u64()
            .expect("wait_seconds");
        assert!(fixture["client_expectation"]["should_retry"]
            .as_bool()
            .unwrap_or(false));

        let mut policy = RetryPolicy::new(fast_retry());
        let header_error = LLMError::RateLimitError {
            message: "rate limited".to_string(),
            retry_after: Some(wait_seconds),
            limit: None,
        };
        assert_eq!(
            retry_delay(&mut policy, &header_error),
            Some(Duration::from_secs(wait_seconds))
        );

        // The pinned client drops the header and reports no `retry_after`; the
        // policy then supplies its own backoff, which must not be the header
        // value. See the report: the header path needs a newer revision.
        let mut policy = RetryPolicy::new(fast_retry());
        let no_header = LLMError::RateLimitError {
            message: "rate limited".to_string(),
            retry_after: None,
            limit: None,
        };
        assert_eq!(
            retry_delay(&mut policy, &no_header),
            Some(Duration::from_millis(1))
        );
    }

    #[test]
    fn non_retryable_errors_are_not_retried() {
        let mut policy = RetryPolicy::new(fast_retry());
        let error = LLMError::AuthenticationError {
            message: "bad key".to_string(),
            retry_after: None,
        };
        assert_eq!(retry_delay(&mut policy, &error), None);
    }

    #[test]
    fn an_empty_key_is_refused_by_name() {
        let error = match TeacherClient::new(ClientConfig {
            base_url: "http://127.0.0.1:1".to_string(),
            model: "test-model".to_string(),
            token: None,
            timeout_secs: 5,
            max_prompts_per_minute: 60,
            retry: fast_retry(),
        }) {
            Ok(_) => panic!("an empty key must be refused"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("OPENAI_API_KEY"));
        assert!(error.to_string().contains("ollama"));
    }

    /// The fixture's response has no `timings` and no `system_fingerprint`, so
    /// provenance parsing is checked against the documented shape.
    #[test]
    fn provenance_is_taken_from_the_response() {
        let body = serde_json::json!({
            "id": "chatcmpl-probe",
            "object": "chat.completion",
            "created": 1,
            "model": "/models/served-model.gguf",
            "system_fingerprint": "fp_abc",
            "timings": {"predicted_per_second": 12.5},
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Paris"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        });
        let response: vincents_llm::types::ChatCompletionResponse =
            serde_json::from_value(body).expect("response parses");
        let cached = cached_from_response(response).expect("converted");
        assert_eq!(cached.content, "Paris");
        assert_eq!(cached.model.as_deref(), Some("/models/served-model.gguf"));
        assert_eq!(cached.system_fingerprint.as_deref(), Some("fp_abc"));
        assert_eq!(cached.predicted_per_second, Some(12.5));
    }

    #[tokio::test]
    async fn retries_once_on_429_then_caches() {
        let server = MockServer::start(vec![
            fixture_429_response(),
            http_response(200, &[], &fixture_body(FIXTURE_OK)),
        ]);
        let dir = unique_dir("retry");
        let client = client(server.base_url.clone(), fast_retry());
        let cache = ResponseCache::new(&dir);

        let response = client
            .complete("a prompt", &sampling())
            .await
            .expect("completion");
        assert_eq!(response.content, content_of(FIXTURE_OK));
        assert_eq!(response.finish_reason.as_deref(), Some("stop"));
        assert_eq!(server.requests(), 2);
        assert_eq!(client.requests(), 2);

        let key = cache_key(&CacheKeyInputs {
            base_url: client.base_url(),
            model: client.model(),
            seed: sampling().seed,
            temperature: sampling().temperature,
            top_p: sampling().top_p,
            max_tokens: sampling().max_tokens,
            repeat_penalty: sampling().repeat_penalty,
            prompt: "a prompt",
        });
        cache.put(&key, &response).expect("cache write");
        let hit = cache.get(&key).expect("cache read").expect("entry present");
        assert_eq!(hit, response);
        assert_eq!(server.requests(), 2);
        drop(server);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Concurrent writers for one key, and readers running alongside them.
    ///
    /// Each writer has a different content length, so a shared temporary file
    /// (truncate-and-rewrite on one inode) would leave a spliced or short entry
    /// instead of one writer's complete response. Readers must see either
    /// nothing or one complete candidate, never a partial entry.
    #[test]
    fn cache_writes_are_atomic_under_concurrency() {
        use std::sync::Barrier;

        let dir = unique_dir("concurrent-put");
        let cache = ResponseCache::new(&dir);
        let key = cache_key(&key_inputs("a concurrent prompt"));
        let writers = 8;

        let candidates: Vec<CachedResponse> = (0..writers)
            .map(|index| CachedResponse {
                content: format!("answer-{index}-{}", "x".repeat(index * 137)),
                finish_reason: Some("stop".to_string()),
                usage: None,
                model: Some(format!("writer-{index}")),
                system_fingerprint: None,
                predicted_per_second: Some(index as f64),
                reasoning_tokens: None,
            })
            .collect();

        let barrier = Barrier::new(writers);
        let finished = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            // Readers run for as long as at least one writer is still writing,
            // so a rename that exposes a partial entry is observed.
            for _ in 0..2 {
                let cache = &cache;
                let key = &key;
                let candidates = &candidates;
                let finished = &finished;
                scope.spawn(move || {
                    while finished.load(Ordering::SeqCst) < writers {
                        if let Some(hit) = cache.get(key).expect("cache read") {
                            assert!(
                                candidates.contains(&hit),
                                "a reader saw a partial or spliced entry: {hit:?}"
                            );
                        }
                    }
                });
            }

            for response in &candidates {
                let cache = &cache;
                let key = &key;
                let barrier = &barrier;
                let finished = &finished;
                scope.spawn(move || {
                    barrier.wait();
                    let put = cache.put(key, response);
                    // Counted before the assertion, so the readers stop (and
                    // the test fails) instead of waiting for a writer that
                    // already gave up.
                    finished.fetch_add(1, Ordering::SeqCst);
                    put.expect("concurrent cache write");
                });
            }
        });

        let hit = cache
            .get(&key)
            .expect("cache read")
            .expect("one entry survives");
        assert!(
            candidates.contains(&hit),
            "the entry must be one writer's complete response, got {hit:?}"
        );

        let entries: Vec<PathBuf> = fs::read_dir(&dir)
            .expect("read cache dir")
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .collect();
        let finals: Vec<&PathBuf> = entries
            .iter()
            .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("json"))
            .collect();
        assert_eq!(
            finals.len(),
            1,
            "exactly one file may exist for one key: {entries:?}"
        );
        assert_eq!(finals[0], &dir.join(format!("{key}.json")));
        assert!(
            !entries
                .iter()
                .any(|path| path.extension().and_then(|ext| ext.to_str()) == Some("tmp")),
            "no temporary file may survive a write: {entries:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn a_non_rate_limit_failure_kills_the_client() {
        let server = MockServer::start(vec![
            http_response(401, &[], "{}"),
            http_response(200, &[], &fixture_body(FIXTURE_OK)),
        ]);
        let dir = unique_dir("dead");
        let client = client(server.base_url.clone(), fast_retry());
        let error = client
            .complete("p", &sampling())
            .await
            .expect_err("401 must fail");
        assert!(error.to_string().to_lowercase().contains("auth"));
        assert!(client.is_dead());
        assert!(client.complete("p2", &sampling()).await.is_err());
        assert_eq!(server.requests(), 1);
        drop(server);
        let _ = fs::remove_dir_all(&dir);
    }
}
