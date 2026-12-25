//! Eval runner tests: record shape, counts/failure reasons/non-zero exit, and
//! named rejection of unknown and empty suites.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use ferrisres::tokenizer::train::{train, TrainConfig};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "ferris_eval_runner_{}_{}_{}",
        tag,
        std::process::id(),
        id
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn tiny_tokenizer(dir: &Path) -> PathBuf {
    let corpus = dir.join("tok-corpus");
    std::fs::create_dir_all(corpus.join("src")).unwrap();
    let text = "fn main() {\n\tlet mut cache = Cache::new();\n\tcache.insert(\"answer\", 42);\n\tprintln!(\"{:?}\", cache.get(\"answer\"));\n}\n\
                pub struct Cache { entries: Vec<(String, i32)> }\n\
                The tokenizer preserves whitespace, indentation and case.\n\
                Die Quelle bleibt unverändert; Umlaute: ä ö ü ß.\n";
    for i in 0..3 {
        std::fs::write(
            corpus.join(format!("src/file{i}.rs")),
            format!("{text}\n// sample {i}\n{text}"),
        )
        .unwrap();
    }
    let out = dir.join("tokenizer");
    let report = train(&TrainConfig::new(&corpus, 320, &out)).unwrap();
    assert!(out.join("tokenizer.json").is_file());
    assert_eq!(report.vocab_size, 320);
    out
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_ferrisres")
}

const RECORD_KEYS: [&str; 15] = [
    "model",
    "suite",
    "suite_version",
    "code_commit",
    "tokenizer_sha256",
    "device",
    "repeats",
    "seed",
    "cases",
    "passed",
    "failed",
    "metrics",
    "failures",
    "started",
    "finished",
];

fn assert_record_shape(record: &serde_json::Value) {
    let obj = record.as_object().expect("record is an object");
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort_unstable();
    let mut expected = RECORD_KEYS.to_vec();
    expected.sort_unstable();
    assert_eq!(
        keys, expected,
        "record must match docs/eval-runner.md exactly"
    );
    let model = record["model"].as_object().unwrap();
    let mut model_keys: Vec<&str> = model.keys().map(String::as_str).collect();
    model_keys.sort_unstable();
    assert_eq!(model_keys, ["id", "version", "weights_sha256"]);
    let device = record["device"].as_object().unwrap();
    let mut device_keys: Vec<&str> = device.keys().map(String::as_str).collect();
    device_keys.sort_unstable();
    assert_eq!(device_keys, ["backend", "name"]);
}

#[test]
fn eval_runner_writes_counts_and_fails_on_a_failed_case() {
    let dir = scratch_dir("failed-case");
    let tokenizer = tiny_tokenizer(&dir);
    let fixtures = dir.join("fixtures.json");
    std::fs::write(
        &fixtures,
        serde_json::to_string_pretty(&serde_json::json!({
            "cases": [
                {
                    "case": "roundtrip-plain",
                    "kind": "round_trip",
                    "text": "hello, tokenizer\n"
                },
                {
                    "case": "fertility-rust",
                    "kind": "fertility",
                    "text": "fn main() { println!(\"hello\"); }\n",
                    "max_tokens_per_byte": 1.0
                },
                {
                    "case": "fertility-over-threshold",
                    "kind": "fertility",
                    "text": "this fixture must fail its fertility threshold\n",
                    "max_tokens_per_byte": 0.0
                }
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let out = dir.join("results/record.json");

    let output = Command::new(bin())
        .args(["eval", "--suite", "tokenizer", "--model"])
        .arg(&tokenizer)
        .arg("--fixtures")
        .arg(&fixtures)
        .arg("--out")
        .arg(&out)
        .output()
        .unwrap();

    assert!(
        !output.status.success(),
        "a failed case must exit non-zero; stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("passed=2 failed=1"),
        "stdout must print counts: {stdout}"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("eval_suite_failed"), "stderr was {stderr}");

    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_record_shape(&record);
    assert_eq!(record["suite"], "tokenizer");
    assert_eq!(record["suite_version"], 1);
    assert_eq!(record["cases"], 3);
    assert_eq!(record["passed"], 2);
    assert_eq!(record["failed"], 1);
    assert_eq!(record["repeats"], 1);
    assert_eq!(record["seed"], 0);
    assert_eq!(record["tokenizer_sha256"].as_str().unwrap().len(), 64);
    assert!(!record["started"].as_str().unwrap().is_empty());
    assert!(!record["finished"].as_str().unwrap().is_empty());

    let failures = record["failures"].as_array().unwrap();
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0]["case"], "fertility-over-threshold");
    let reason = failures[0]["reason"].as_str().unwrap();
    assert!(reason.contains("threshold"), "reason was {reason}");

    let metrics = record["metrics"].as_array().unwrap();
    assert!(!metrics.is_empty());
    for metric in metrics {
        let obj = metric.as_object().unwrap();
        for field in ["name", "value", "unit", "threshold", "pass"] {
            assert!(obj.contains_key(field), "metric missing {field}: {metric}");
        }
    }
    let roundtrip = metrics
        .iter()
        .find(|m| m["name"] == "tokenizer_roundtrip")
        .unwrap();
    assert_eq!(roundtrip["value"], 1);
    assert_eq!(roundtrip["threshold"], 1);
    assert_eq!(roundtrip["unit"], "cases");
    assert_eq!(roundtrip["pass"], true);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn eval_runner_rejects_an_empty_suite() {
    let dir = scratch_dir("empty-suite");
    let tokenizer = tiny_tokenizer(&dir);
    let fixtures = dir.join("empty.json");
    std::fs::write(&fixtures, r#"{"cases":[]}"#).unwrap();
    let out = dir.join("record.json");

    let output = Command::new(bin())
        .args(["eval", "--suite", "tokenizer", "--model"])
        .arg(&tokenizer)
        .arg("--fixtures")
        .arg(&fixtures)
        .arg("--out")
        .arg(&out)
        .output()
        .unwrap();
    assert!(!output.status.success(), "empty suite must be refused");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("eval_suite_empty"),
        "expected named empty-suite error, stderr was {stderr}"
    );
    assert!(!out.exists(), "refused suite must not write a record");

    // Unknown suites are refused by name too.
    let unknown = Command::new(bin())
        .args(["eval", "--suite", "not-a-suite", "--model"])
        .arg(&tokenizer)
        .arg("--out")
        .arg(&out)
        .output()
        .unwrap();
    assert!(!unknown.status.success());
    let stderr = String::from_utf8_lossy(&unknown.stderr);
    assert!(
        stderr.contains("eval_suite_unknown"),
        "expected named unknown-suite error, stderr was {stderr}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn eval_runner_default_tokenizer_fixtures_pass_and_write_the_record() {
    let dir = scratch_dir("default");
    let tokenizer = tiny_tokenizer(&dir);
    let out = dir.join("record.json");

    let output = Command::new(bin())
        .args(["eval", "--suite", "tokenizer", "--model"])
        .arg(&tokenizer)
        .arg("--repeats")
        .arg("2")
        .arg("--seed")
        .arg("7")
        .arg("--out")
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "default tokenizer suite failed: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("failed=0"), "stdout was {stdout}");

    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_record_shape(&record);
    assert_eq!(record["suite"], "tokenizer");
    assert_eq!(record["repeats"], 2);
    assert_eq!(record["seed"], 7);
    assert_eq!(record["failed"], 0);
    assert_eq!(record["cases"], record["passed"].as_u64().unwrap());
    assert!(record["cases"].as_u64().unwrap() > 0);
    assert!(record["failures"].as_array().unwrap().is_empty());
    assert_eq!(record["tokenizer_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(record["model"]["id"], "tokenizer");
    assert_eq!(record["device"]["name"], "cpu");

    let _ = std::fs::remove_dir_all(&dir);
}
