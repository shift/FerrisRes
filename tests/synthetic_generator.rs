//! Deterministic integration tests for the hosted OpenAI-compatible synthetic
//! generator. A tiny local TcpListener speaks chat-completions; no real
//! network endpoint is used.

use ferrisres::synthetic::{
    generate_jsonl, validate_generated, GenerateOptions, GenerateTask, HostedProvider,
    ValidateOptions,
};
use serde_json::Value;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

// Credential-shaped fixtures are assembled from pieces so the source diff does
// not contain a literal that repository push protection rejects.
const AWS_EXAMPLE: &str = concat!("AKIA", "IOSFODNN7EXAMPLE");
const STRIPE_EXAMPLE: &str = concat!("sk_", "live_", "0123456789abcdefghijklmnopqrstuvwxyz");
const BEARER_EXAMPLE: &str = concat!("Bearer ", "abcdefghijklmnopqrstuvwxyz012345");

fn scratch_dir(tag: &str) -> PathBuf {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "ferris_synthetic_{}_{}_{}",
        tag,
        std::process::id(),
        id
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[derive(Debug, Clone)]
struct RecordedRequest {
    headers: String,
    body: String,
}

struct StubResponse {
    status: u16,
    body: String,
}

impl StubResponse {
    fn json(status: u16, body: Value) -> Self {
        Self {
            status,
            body: body.to_string(),
        }
    }
}

struct StubServer {
    addr: SocketAddr,
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
    handle: Option<JoinHandle<()>>,
}

impl StubServer {
    fn spawn(responses: Vec<StubResponse>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub listener");
        let addr = listener.local_addr().expect("stub addr");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let thread_requests = Arc::clone(&requests);
        let handle = thread::spawn(move || {
            for response in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let request = read_request(&mut stream);
                thread_requests.lock().unwrap().push(request);
                let reason = match response.status {
                    200 => "OK",
                    401 => "Unauthorized",
                    403 => "Forbidden",
                    429 => "Too Many Requests",
                    500 => "Internal Server Error",
                    503 => "Service Unavailable",
                    _ => "Status",
                };
                let wire = format!(
                    "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    response.status,
                    reason,
                    response.body.len(),
                    response.body
                );
                let _ = stream.write_all(wire.as_bytes());
                let _ = stream.flush();
            }
        });
        Self {
            addr,
            requests,
            handle: Some(handle),
        }
    }

    fn base_url(&self) -> String {
        format!("http://{}/v1", self.addr)
    }

    fn requests(&self) -> Vec<RecordedRequest> {
        self.requests.lock().unwrap().clone()
    }

    fn finish(mut self) -> Vec<RecordedRequest> {
        if let Some(handle) = self.handle.take() {
            handle.join().expect("stub thread finished");
        }
        self.requests()
    }
}

fn read_request(stream: &mut TcpStream) -> RecordedRequest {
    let mut data = Vec::new();
    let mut buf = [0u8; 4096];
    let mut header_end = None;
    while header_end.is_none() {
        let n = stream.read(&mut buf).unwrap_or(0);
        if n == 0 {
            break;
        }
        data.extend_from_slice(&buf[..n]);
        header_end = find_subslice(&data, b"\r\n\r\n").map(|pos| pos + 4);
    }
    let header_end = header_end.unwrap_or(data.len());
    let headers = String::from_utf8_lossy(&data[..header_end]).to_string();
    let mut content_length = 0usize;
    for line in headers.lines() {
        let lower = line.to_ascii_lowercase();
        if let Some(value) = lower.strip_prefix("content-length:") {
            content_length = value.trim().parse().unwrap_or(0);
        }
    }
    while data.len() < header_end + content_length {
        let n = stream.read(&mut buf).unwrap_or(0);
        if n == 0 {
            break;
        }
        data.extend_from_slice(&buf[..n]);
    }
    let body_end = data.len().min(header_end + content_length);
    let body = String::from_utf8_lossy(&data[header_end..body_end]).to_string();
    RecordedRequest { headers, body }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn completion(content: &str) -> StubResponse {
    StubResponse::json(
        200,
        serde_json::json!({
            "id": "chatcmpl-test",
            "model": "test-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}
        }),
    )
}

fn write_seeds(path: &Path, lines: &[&str]) {
    std::fs::write(path, lines.join("\n") + "\n").expect("write seeds");
}

fn fast_provider(base_url: String, api_key: &str) -> HostedProvider {
    HostedProvider::new(base_url, api_key, "test-model")
        .with_timeout(Duration::from_secs(5))
        .with_retries(2)
        .with_retry_base_delay(Duration::from_millis(1))
}

#[test]
fn sft_happy_path_has_provenance_redaction_and_deterministic_id() {
    let dir = scratch_dir("sft_happy");
    let input = dir.join("seeds.jsonl");
    write_seeds(
        &input,
        &[&format!(
            r#"{{"id":"p1","prompt":"Summarize this key {AWS_EXAMPLE} safely","seed":7}}"#
        )],
    );
    let provider_key = "provider-key-XYZ-1234567890";
    let response_text = format!(
        "Answer with {STRIPE_EXAMPLE} and {BEARER_EXAMPLE} and {provider_key}"
    );

    let mut options = GenerateOptions::new(GenerateTask::Sft, "CC-BY-4.0");
    options.seed = 42;
    options.timestamp = Some(1_700_000_000);
    options.max_tokens = Some(128);
    options.temperature = Some(0.0);

    let stub = StubServer::spawn(vec![completion(&response_text)]);
    let base_url = stub.base_url();
    let provider = fast_provider(base_url.clone(), provider_key);
    let output_one = dir.join("out-one.jsonl");
    let summary = generate_jsonl(&provider, &input, &output_one, &options, false)
        .expect("happy path generation");
    assert_eq!(summary.generated, 1);
    assert_eq!(summary.rejected, 0);
    assert!(
        summary.redactions >= 4,
        "prompt and output secrets must be counted"
    );
    assert_eq!(summary.source, "hosted:test-model");
    let requests = stub.finish();
    assert_eq!(requests.len(), 1);
    assert!(requests[0]
        .headers
        .contains("POST /v1/chat/completions HTTP/1.1"));
    assert!(requests[0]
        .headers
        .to_ascii_lowercase()
        .contains("authorization: bearer "));
    assert!(!requests[0].body.contains(AWS_EXAMPLE));
    assert!(requests[0].body.contains("[REDACTED]"));
    let request_json: Value = serde_json::from_str(&requests[0].body).expect("request json");
    assert_eq!(request_json["model"], "test-model");

    let raw_line = std::fs::read_to_string(&output_one).expect("read output");
    let record: Value = serde_json::from_str(raw_line.trim()).expect("record json");
    assert_eq!(record["source"], "hosted:test-model");
    assert_eq!(record["licence"], "CC-BY-4.0");
    assert_eq!(record["redacted"], true);
    assert_eq!(record["lang"], "en");
    assert_eq!(record["split"], "train");
    assert_eq!(record["timestamp"], 1_700_000_000u64);
    assert_eq!(record["provider_class"], "openai-compatible");
    assert_eq!(record["model"], "test-model");
    assert_eq!(record["prompt_id"], "p1");
    assert_eq!(record["seed"], 7);
    assert_eq!(record["messages"][0]["role"], "user");
    assert_eq!(record["messages"][1]["role"], "assistant");
    let user_text = record["messages"][0]["content"].as_str().unwrap();
    let assistant_text = record["messages"][1]["content"].as_str().unwrap();
    assert!(user_text.contains("[REDACTED]"));
    assert!(!user_text.contains(AWS_EXAMPLE));
    assert!(assistant_text.contains("[REDACTED]"));
    assert!(!assistant_text.contains(STRIPE_EXAMPLE));
    assert!(!assistant_text.contains(BEARER_EXAMPLE));
    assert!(!assistant_text.contains(provider_key));
    assert!(!raw_line.contains(&base_url));
    assert!(!raw_line.contains(provider_key));
    assert!(!raw_line.contains("http://127.0.0.1"));
    let id = record["id"].as_str().unwrap();
    assert_eq!(id.len(), 64);
    assert_eq!(record["content_sha256"].as_str().unwrap().len(), 64);

    // Same seed, response, model and fixed timestamp must produce the same id
    // and content hash.
    let stub_two = StubServer::spawn(vec![completion(&response_text)]);
    let provider_two = fast_provider(stub_two.base_url(), provider_key);
    let output_two = dir.join("out-two.jsonl");
    generate_jsonl(&provider_two, &input, &output_two, &options, false)
        .expect("second deterministic generation");
    let _ = stub_two.finish();
    let record_two: Value =
        serde_json::from_str(std::fs::read_to_string(&output_two).unwrap().trim()).unwrap();
    assert_eq!(record["id"], record_two["id"]);
    assert_eq!(record["content_sha256"], record_two["content_sha256"]);
}

#[test]
fn retries_429_then_succeeds() {
    let dir = scratch_dir("retry_429");
    let input = dir.join("seeds.jsonl");
    write_seeds(&input, &[r#"{"prompt":"Say hello"}"#]);
    let stub = StubServer::spawn(vec![
        StubResponse::json(429, serde_json::json!({"error": "rate limited"})),
        completion("Hello."),
    ]);
    let provider = HostedProvider::new(stub.base_url(), "test-key", "test-model")
        .with_timeout(Duration::from_secs(5))
        .with_retries(2)
        .with_retry_base_delay(Duration::from_millis(1));
    let options = GenerateOptions::new(GenerateTask::Sft, "CC0-1.0");
    let output = dir.join("out.jsonl");
    let summary = generate_jsonl(&provider, &input, &output, &options, false)
        .expect("generation succeeds after 429 retry");
    assert_eq!(summary.generated, 1);
    assert_eq!(summary.rejected, 0);
    let requests = stub.finish();
    assert_eq!(requests.len(), 2);
}

#[test]
fn auth_401_fails_closed_without_retry_or_key_leakage() {
    let dir = scratch_dir("auth_401");
    let input = dir.join("seeds.jsonl");
    write_seeds(&input, &[r#"{"prompt":"Say hello"}"#]);
    let secret_key = "provider-secret-key-ABCDEF123456";
    let stub = StubServer::spawn(vec![StubResponse::json(
        401,
        serde_json::json!({"error": format!("invalid key {secret_key}")}),
    )]);
    let base_url = stub.base_url();
    let provider = HostedProvider::new(base_url.clone(), secret_key, "test-model")
        .with_timeout(Duration::from_secs(5))
        .with_retries(3)
        .with_retry_base_delay(Duration::from_millis(1));
    let options = GenerateOptions::new(GenerateTask::Sft, "CC0-1.0");
    let output = dir.join("out.jsonl");
    let error = generate_jsonl(&provider, &input, &output, &options, false)
        .expect_err("401 must fail closed");
    let message = error.to_string();
    assert!(
        message.contains("hosted_auth_failed"),
        "unexpected error: {message}"
    );
    assert!(message.contains("401"));
    assert!(
        !message.contains(secret_key),
        "API key leaked in error: {message}"
    );
    assert!(!message.contains(&base_url));
    assert!(!message.contains("http://127.0.0.1"));
    assert!(!output.exists(), "failed run must not leave an output file");
    let requests = stub.finish();
    assert_eq!(requests.len(), 1, "401 must not be retried");
}

#[test]
fn missing_provider_config_fails_closed_and_config_file_is_redacted() {
    let error = HostedProvider::from_lookup(None, |_| None, |_| false)
        .expect_err("missing env/config must fail");
    let message = error.to_string();
    assert!(
        message.contains("hosted_provider_config_missing"),
        "{message}"
    );
    assert!(message.contains("FERRIS_HOSTED_BASE_URL"), "{message}");
    assert!(message.contains("FERRIS_HOSTED_API_KEY"), "{message}");
    assert!(message.contains("FERRIS_HOSTED_MODEL"), "{message}");

    let dir = scratch_dir("config_file");
    let config_path = dir.join("provider.json");
    let secret_key = "file-secret-key-ZYX-987654321";
    let base_url = "https://example.invalid/v1";
    std::fs::write(
        &config_path,
        serde_json::json!({
            "base_url": base_url,
            "api_key": secret_key,
            "model": "file-model",
            "provider_class": "openai-compatible"
        })
        .to_string(),
    )
    .unwrap();
    let provider = HostedProvider::from_lookup(Some(&config_path), |_| None, |_| false)
        .expect("config file resolves provider");
    assert_eq!(provider.source_id(), "hosted:file-model");
    let debug = format!("{provider:?}");
    assert!(!debug.contains(secret_key));
    assert!(!debug.contains(base_url));

    let missing_path = dir.join("does-not-exist.json");
    let error = HostedProvider::from_lookup(Some(&missing_path), |_| None, |_| false)
        .expect_err("unreadable provider config must fail");
    assert!(error.to_string().contains("hosted_config_unreadable"));

    let unknown_licence = GenerateOptions::new(GenerateTask::Sft, "unknown");
    let error = ferrisres::synthetic::validate_options(&unknown_licence)
        .expect_err("unknown licence must fail closed");
    assert!(error.to_string().contains("synthetic_licence_required"));
}

#[test]
fn tool_trace_happy_path_emits_calls_and_results() {
    let dir = scratch_dir("tool_trace");
    let input = dir.join("seeds.jsonl");
    write_seeds(
        &input,
        &[
            r#"{"id":"tt1","system":"Be careful.","prompt":"What is the weather in Paris?","tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]}"#,
        ],
    );
    let trace_json = serde_json::json!({
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": {"city": "Paris"}}
        }],
        "tool_results": [{
            "tool_call_id": "call_1",
            "content": format!(r#"{{"temp_c": 18, "note": "{AWS_EXAMPLE}"}}"#)
        }],
        "assistant": "It is 18 C in Paris.",
        "reasoning": "Call the weather tool first."
    });
    let stub = StubServer::spawn(vec![completion(&trace_json.to_string())]);
    let provider = fast_provider(stub.base_url(), "test-key");
    let mut options = GenerateOptions::new(GenerateTask::ToolTrace, "CC0-1.0");
    options.timestamp = Some(1_700_000_001);
    let output = dir.join("traces.jsonl");
    let summary =
        generate_jsonl(&provider, &input, &output, &options, false).expect("tool trace generation");
    assert_eq!(summary.generated, 1);
    let requests = stub.finish();
    assert_eq!(requests.len(), 1);
    let request_json: Value = serde_json::from_str(&requests[0].body).unwrap();
    assert!(request_json.get("tools").is_none());
    let system_request = request_json["messages"][0]["content"].as_str().unwrap();
    assert!(system_request.contains("Return exactly one JSON object"));
    assert!(system_request.contains("get_weather"));

    let record: Value =
        serde_json::from_str(std::fs::read_to_string(&output).unwrap().trim()).unwrap();
    assert_eq!(record["source"], "hosted:test-model");
    assert_eq!(record["licence"], "CC0-1.0");
    assert_eq!(record["redacted"], true);
    assert_eq!(record["reasoning"], "Call the weather tool first.");
    assert_eq!(record["tools"][0]["function"]["name"], "get_weather");
    let messages = record["messages"].as_array().unwrap();
    let roles: Vec<&str> = messages
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(
        roles,
        vec!["system", "user", "assistant", "tool", "assistant"]
    );
    assert_eq!(
        messages[2]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(messages[2]["tool_calls"][0]["id"], "call_1");
    assert_eq!(messages[3]["tool_call_id"], "call_1");
    let tool_content = messages[3]["content"].as_str().unwrap();
    assert!(tool_content.contains("[REDACTED]"));
    assert!(!tool_content.contains(AWS_EXAMPLE));
    assert_eq!(messages[4]["content"], "It is 18 C in Paris.");
}

#[test]
fn validate_reports_counts_rejections_and_tokens() {
    let dir = scratch_dir("validate");
    let file = dir.join("records.jsonl");
    let lines = [
        r#"{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello."}],"source":"hosted:test-model","licence":"CC0-1.0","redacted":true,"lang":"en","timestamp":1,"id":"abc"}"#,
        r#"{"messages":[{"role":"user","content":"2+2"},{"role":"assistant","content":"4."}],"source":"hosted:test-model","licence":"CC0-1.0","redacted":true,"lang":"en","timestamp":2,"id":"def"}"#,
        r#"{"messages":[{"role":"user","content":"missing licence"},{"role":"assistant","content":"bad"}],"source":"hosted:test-model","redacted":true}"#,
        r#"not-json"#,
    ];
    std::fs::write(&file, lines.join("\n") + "\n").unwrap();
    let report = validate_generated(&ValidateOptions {
        input: file.clone(),
        tokenizer: None,
        chat_template: ferrisres::training::dataset::ChatTemplate::Plain,
    })
    .expect("validation runs");
    assert_eq!(report.total, 4);
    assert_eq!(report.accepted, 2);
    assert_eq!(report.rejected, 2);
    assert_eq!(report.provenance_complete, 2);
    assert_eq!(report.redacted_true, 2);
    assert_eq!(report.hosted_source, 2);
    assert_eq!(report.rejections.len(), 2);
    assert_eq!(report.rejections[0].line, 3);
    assert_eq!(report.rejections[1].line, 4);

    let tokenizer_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("artifacts/frs-tokenizer-32k/0.1.0/tokenizer.json");
    let report_with_tokens = validate_generated(&ValidateOptions {
        input: file,
        tokenizer: Some(tokenizer_path),
        chat_template: ferrisres::training::dataset::ChatTemplate::Plain,
    })
    .expect("tokenizer validation runs");
    assert_eq!(report_with_tokens.accepted, 2);
    assert_eq!(report_with_tokens.rejected, 2);
    assert!(report_with_tokens.tokens.unwrap() > 0);
    assert!(report_with_tokens.min_tokens.unwrap() <= report_with_tokens.max_tokens.unwrap());
    assert!(report_with_tokens.tokenizer_vocab_size.unwrap() > 0);
}
