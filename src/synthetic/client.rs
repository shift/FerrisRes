//! Minimal OpenAI-compatible chat-completions client.
//!
//! The endpoint, key and model come from environment variables or a local
//! provider JSON file (by default `.ferris-hosted.json`, gitignored). They are
//! never accepted as command-line flags and never included in provenance or
//! logs. Requests and responses are size-bounded, transport calls are
//! time-bounded, 429/5xx responses are retried with exponential backoff, and
//! 401/403 responses fail closed without retry.

use crate::synthetic::redact::redact_text;
use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const ENV_BASE_URL: &str = "FERRIS_HOSTED_BASE_URL";
pub const ENV_API_KEY: &str = "FERRIS_HOSTED_API_KEY";
pub const ENV_MODEL: &str = "FERRIS_HOSTED_MODEL";
pub const ENV_CONFIG: &str = "FERRIS_HOSTED_CONFIG";
pub const DEFAULT_CONFIG_FILE: &str = ".ferris-hosted.json";
pub const DEFAULT_PROVIDER_CLASS: &str = "openai-compatible";
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);
pub const DEFAULT_MAX_RETRIES: u32 = 3;
pub const DEFAULT_RETRY_BASE_DELAY: Duration = Duration::from_millis(500);
pub const DEFAULT_MAX_REQUEST_BYTES: usize = 1024 * 1024;
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;
const MAX_CONFIG_FILE_BYTES: u64 = 64 * 1024;
const MAX_ERROR_BODY_PREVIEW_CHARS: usize = 256;
const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);

#[derive(Debug, Deserialize)]
struct ProviderFile {
    #[serde(default)]
    base_url: Option<String>,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    provider_class: Option<String>,
}

/// A configured hosted chat-completions provider.
///
/// `Debug` redacts the base URL and API key so accidental logging is safe.
#[derive(Clone)]
pub struct HostedProvider {
    base_url: String,
    api_key: String,
    model: String,
    provider_class: String,
    timeout: Duration,
    max_retries: u32,
    retry_base_delay: Duration,
    max_request_bytes: usize,
    max_response_bytes: usize,
}

impl fmt::Debug for HostedProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostedProvider")
            .field("base_url", &"<redacted-endpoint>")
            .field("api_key", &"<redacted>")
            .field("model", &self.model)
            .field("provider_class", &self.provider_class)
            .field("timeout", &self.timeout)
            .field("max_retries", &self.max_retries)
            .field("retry_base_delay", &self.retry_base_delay)
            .field("max_request_bytes", &self.max_request_bytes)
            .field("max_response_bytes", &self.max_response_bytes)
            .finish()
    }
}

impl HostedProvider {
    /// Build a provider from explicit values.
    ///
    /// The CLI uses [`HostedProvider::from_env_and_file`] instead; this
    /// constructor is for library callers and deterministic tests.
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            base_url: base_url.into().trim().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
            model: model.into().trim().to_string(),
            provider_class: DEFAULT_PROVIDER_CLASS.to_string(),
            timeout: DEFAULT_TIMEOUT,
            max_retries: DEFAULT_MAX_RETRIES,
            retry_base_delay: DEFAULT_RETRY_BASE_DELAY,
            max_request_bytes: DEFAULT_MAX_REQUEST_BYTES,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
        }
    }

    pub fn with_provider_class(mut self, provider_class: impl Into<String>) -> Self {
        self.provider_class = provider_class.into();
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn with_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = max_retries;
        self
    }

    pub fn with_retry_base_delay(mut self, delay: Duration) -> Self {
        self.retry_base_delay = delay;
        self
    }

    pub fn with_limits(mut self, max_request_bytes: usize, max_response_bytes: usize) -> Self {
        self.max_request_bytes = max_request_bytes;
        self.max_response_bytes = max_response_bytes;
        self
    }

    pub fn provider_class(&self) -> &str {
        &self.provider_class
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// Provenance source identifier. Deliberately contains only the model id.
    pub fn source_id(&self) -> String {
        format!("hosted:{}", self.model)
    }

    pub(crate) fn redaction_secrets(&self) -> Vec<&str> {
        let mut values = Vec::new();
        if !self.api_key.is_empty() {
            values.push(self.api_key.as_str());
        }
        let base = self.base_url.trim().trim_end_matches('/');
        if !base.is_empty() {
            values.push(base);
        }
        values
    }

    /// Resolve provider settings from environment variables and an optional
    /// local JSON file.
    ///
    /// Precedence: environment variables override file fields. Without an
    /// explicit `--provider-config`/`FERRIS_HOSTED_CONFIG`, the gitignored
    /// `.ferris-hosted.json` in the working directory is read when present.
    pub fn from_env_and_file(config_path: Option<&Path>) -> Result<Self> {
        Self::from_lookup(
            config_path,
            |name| std::env::var(name).ok(),
            |path| path.exists(),
        )
    }

    /// Testable resolution with injected env/file lookups.
    ///
    /// `path_exists` decides whether the default config file is consulted when
    /// neither an explicit path nor `FERRIS_HOSTED_CONFIG` is given.
    pub fn from_lookup<F, E>(config_path: Option<&Path>, lookup: F, path_exists: E) -> Result<Self>
    where
        F: Fn(&str) -> Option<String>,
        E: Fn(&Path) -> bool,
    {
        let nonempty = |value: Option<String>| -> Option<String> {
            value
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };

        let selected_path: Option<PathBuf> = if let Some(path) = config_path {
            Some(path.to_path_buf())
        } else if let Some(env_path) = nonempty(lookup(ENV_CONFIG)) {
            Some(PathBuf::from(env_path))
        } else {
            let default = Path::new(DEFAULT_CONFIG_FILE);
            if path_exists(default) {
                Some(default.to_path_buf())
            } else {
                None
            }
        };

        let mut file_values = ProviderFile {
            base_url: None,
            api_key: None,
            model: None,
            provider_class: None,
        };
        if let Some(path) = selected_path.as_deref() {
            let meta = fs::metadata(path).map_err(|e| {
                anyhow!(
                    "hosted_config_unreadable: cannot stat provider config `{}`: {}",
                    path.display(),
                    e.kind()
                )
            })?;
            if meta.len() > MAX_CONFIG_FILE_BYTES {
                bail!(
                    "hosted_config_too_large: provider config `{}` is {} bytes (limit {})",
                    path.display(),
                    meta.len(),
                    MAX_CONFIG_FILE_BYTES
                );
            }
            let text = fs::read_to_string(path).map_err(|e| {
                anyhow!(
                    "hosted_config_unreadable: cannot read provider config `{}`: {}",
                    path.display(),
                    e.kind()
                )
            })?;
            file_values = serde_json::from_str(&text).map_err(|e| {
                anyhow!(
                    "hosted_config_invalid: provider config `{}` is not valid JSON (line {}, column {})",
                    path.display(),
                    e.line(),
                    e.column()
                )
            })?;
        }

        let base_url = nonempty(lookup(ENV_BASE_URL)).or(nonempty(file_values.base_url));
        let api_key = nonempty(lookup(ENV_API_KEY)).or(nonempty(file_values.api_key));
        let model = nonempty(lookup(ENV_MODEL)).or(nonempty(file_values.model));
        let provider_class = nonempty(lookup("FERRIS_HOSTED_PROVIDER_CLASS"))
            .or(nonempty(file_values.provider_class))
            .unwrap_or_else(|| DEFAULT_PROVIDER_CLASS.to_string());

        let mut missing = Vec::new();
        if base_url.is_none() {
            missing.push(format!(
                "base_url (set {ENV_BASE_URL} or `base_url` in the local provider config)"
            ));
        }
        if api_key.is_none() {
            missing.push(format!(
                "api_key (set {ENV_API_KEY} or `api_key` in the local provider config)"
            ));
        }
        if model.is_none() {
            missing.push(format!(
                "model (set {ENV_MODEL} or `model` in the local provider config)"
            ));
        }
        if !missing.is_empty() {
            bail!(
                "hosted_provider_config_missing: missing {}",
                missing.join("; ")
            );
        }

        let base_url = base_url.expect("checked above");
        validate_base_url(&base_url)?;
        let model = model.expect("checked above");
        if model.trim().is_empty() {
            bail!("hosted_provider_config_invalid: model must not be empty");
        }
        if provider_class.trim().is_empty() {
            bail!("hosted_provider_config_invalid: provider_class must not be empty");
        }

        Ok(Self::new(base_url, api_key.expect("checked above"), model)
            .with_provider_class(provider_class))
    }

    fn endpoint(&self) -> Result<String> {
        let base = self.base_url.trim().trim_end_matches('/');
        if base.is_empty() {
            bail!("hosted_provider_config_invalid: base_url must not be empty");
        }
        if base.ends_with("/chat/completions") {
            Ok(base.to_string())
        } else {
            Ok(format!("{base}/chat/completions"))
        }
    }

    fn sanitize(&self, input: &str) -> String {
        let secrets = self.redaction_secrets();
        let (out, _) = redact_text(input, &secrets);
        out
    }

    fn preview(&self, input: &str, max_chars: usize) -> String {
        let clean = self.sanitize(input);
        let mut chars = clean.chars();
        let mut out: String = chars.by_ref().take(max_chars).collect();
        if chars.next().is_some() {
            out.push_str("...");
        }
        out
    }

    /// Send one chat-completions request and return the first choice.
    pub fn chat_completions(&self, request: &CompletionRequest) -> Result<CompletionResponse> {
        let endpoint = self.endpoint()?;
        let payload = ChatRequest {
            model: &self.model,
            messages: &request.messages,
            tools: request.tools.as_ref(),
            max_tokens: request.max_tokens,
            temperature: request.temperature,
        };
        let body = serde_json::to_string(&payload)
            .map_err(|e| anyhow!("hosted_request_invalid: cannot serialize request: {e}"))?;
        if body.len() > self.max_request_bytes {
            bail!(
                "hosted_request_too_large: serialized request is {} bytes (limit {})",
                body.len(),
                self.max_request_bytes
            );
        }

        let agent = ureq::AgentBuilder::new()
            .timeout_connect(self.timeout)
            .timeout_read(self.timeout)
            .timeout_write(self.timeout)
            .timeout(self.timeout)
            .build();

        let mut attempt: u32 = 0;
        loop {
            let result = agent
                .post(&endpoint)
                .set("Authorization", &format!("Bearer {}", self.api_key))
                .set("Content-Type", "application/json")
                .set("Accept", "application/json")
                .send_string(&body);

            match result {
                Ok(response) => {
                    let status = response.status();
                    if !(200..300).contains(&status) {
                        let preview = match read_limited_body(
                            response.into_reader(),
                            self.max_response_bytes,
                        ) {
                            Ok(bytes) => {
                                let text = String::from_utf8_lossy(&bytes);
                                self.preview(&text, MAX_ERROR_BODY_PREVIEW_CHARS)
                            }
                            Err(_) => "<response body exceeded size limit>".to_string(),
                        };
                        bail!(
                            "hosted_http_{}: provider returned HTTP {} with body: {}",
                            status,
                            status,
                            preview
                        );
                    }
                    let bytes = read_limited_body(response.into_reader(), self.max_response_bytes)?;
                    let text = String::from_utf8(bytes).map_err(|_| {
                        anyhow!("hosted_response_invalid: response body is not valid UTF-8")
                    })?;
                    let parsed: ApiResponse = serde_json::from_str(&text).map_err(|e| {
                        anyhow!(
                            "hosted_response_invalid: cannot parse JSON response: {}",
                            self.preview(&e.to_string(), MAX_ERROR_BODY_PREVIEW_CHARS)
                        )
                    })?;
                    let choice = parsed.choices.into_iter().next().ok_or_else(|| {
                        anyhow!("hosted_response_invalid: response contains no choices")
                    })?;
                    return Ok(CompletionResponse {
                        id: parsed.id,
                        model: parsed.model,
                        message: choice.message,
                        finish_reason: choice.finish_reason,
                        usage: parsed.usage,
                    });
                }
                Err(ureq::Error::Status(code, response)) => {
                    let retry_after = response
                        .header("retry-after")
                        .and_then(|value| value.trim().parse::<u64>().ok())
                        .map(Duration::from_secs)
                        .map(|d| d.min(MAX_RETRY_AFTER));
                    let body_preview =
                        match read_limited_body(response.into_reader(), self.max_response_bytes) {
                            Ok(bytes) => {
                                let text = String::from_utf8_lossy(&bytes);
                                self.preview(&text, MAX_ERROR_BODY_PREVIEW_CHARS)
                            }
                            Err(_) => "<response body exceeded size limit>".to_string(),
                        };
                    let retryable = code == 429 || (500..=599).contains(&code);
                    if retryable && attempt < self.max_retries {
                        let factor = 1u32 << attempt.min(10);
                        let delay = retry_after
                            .unwrap_or_else(|| self.retry_base_delay * factor)
                            .min(MAX_RETRY_AFTER);
                        std::thread::sleep(delay);
                        attempt += 1;
                        continue;
                    }
                    if code == 401 || code == 403 {
                        bail!(
                            "hosted_auth_failed: provider rejected the configured credentials with HTTP {} (not retried)",
                            code
                        );
                    }
                    let retried = if attempt > 0 {
                        format!(" after {} retry attempt(s)", attempt)
                    } else {
                        String::new()
                    };
                    bail!(
                        "hosted_http_{}: provider returned HTTP {}{} with body: {}",
                        code,
                        code,
                        retried,
                        body_preview
                    );
                }
                Err(ureq::Error::Transport(transport)) => {
                    let kind = format!("{:?}", transport.kind());
                    let detail = self.preview(&transport.to_string(), MAX_ERROR_BODY_PREVIEW_CHARS);
                    bail!("hosted_transport_error: {} ({})", kind, detail);
                }
            }
        }
    }
}

fn validate_base_url(base_url: &str) -> Result<()> {
    let rest = base_url
        .strip_prefix("https://")
        .or_else(|| base_url.strip_prefix("http://"))
        .ok_or_else(|| {
            anyhow!("hosted_provider_config_invalid: base_url must start with http:// or https://")
        })?;
    if rest.is_empty() {
        bail!("hosted_provider_config_invalid: base_url must include a host");
    }
    if base_url.contains('?') || base_url.contains('#') {
        bail!("hosted_provider_config_invalid: base_url must not contain a query or fragment");
    }
    let authority = rest.split('/').next().unwrap_or("");
    if authority.contains('@') {
        bail!(
            "hosted_provider_url_credentials: base_url must not embed credentials; use {ENV_API_KEY} instead"
        );
    }
    Ok(())
}

fn read_limited_body<R: Read>(reader: R, limit: usize) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    reader
        .take(limit as u64 + 1)
        .read_to_end(&mut buf)
        .map_err(|e| anyhow!("hosted_response_read_failed: {e}"))?;
    if buf.len() > limit {
        bail!(
            "hosted_response_too_large: response body exceeds {} byte limit",
            limit
        );
    }
    Ok(buf)
}

/// One chat message in a request or response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApiMessage {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ApiMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }
}

/// Request body for one chat completion.
#[derive(Debug, Clone)]
pub struct CompletionRequest {
    pub messages: Vec<ApiMessage>,
    pub tools: Option<Value>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
}

impl CompletionRequest {
    pub fn new(messages: Vec<ApiMessage>) -> Self {
        Self {
            messages,
            tools: None,
            max_tokens: None,
            temperature: None,
        }
    }
}

/// First choice returned by the provider.
#[derive(Debug, Clone)]
pub struct CompletionResponse {
    pub id: Option<String>,
    pub model: Option<String>,
    pub message: ApiMessage,
    pub finish_reason: Option<String>,
    pub usage: Option<Value>,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [ApiMessage],
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
}

#[derive(Deserialize)]
struct ApiResponse {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    model: Option<String>,
    choices: Vec<ApiChoice>,
    #[serde(default)]
    usage: Option<Value>,
}

#[derive(Deserialize)]
struct ApiChoice {
    message: ApiMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}
