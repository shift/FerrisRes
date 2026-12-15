//! Validation helper for generated synthetic records.
//!
//! Parses every JSONL line with the training dataset loader's rules, checks
//! that provenance fields are present, and optionally renders each example
//! with a chat template and tokenises it with `tokenizer.json`. It reports
//! counts and rejections; it does not claim model quality or verify factual
//! correctness.

use crate::model::tokenizer::HfTokenizer;
use crate::tokenizer::validate::tokenizer_file;
use crate::training::dataset::{parse_example_line, ChatTemplate, TrainingExample};
use anyhow::{anyhow, Result};
use serde::Serialize;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

const MAX_REPORTED_REJECTIONS: usize = 100;

#[derive(Debug, Clone)]
pub struct ValidateOptions {
    pub input: PathBuf,
    pub tokenizer: Option<PathBuf>,
    pub chat_template: ChatTemplate,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ValidationRejection {
    pub line: u64,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ValidationReport {
    pub input: String,
    pub total: u64,
    pub accepted: u64,
    pub rejected: u64,
    pub provenance_complete: u64,
    pub redacted_true: u64,
    pub hosted_source: u64,
    pub tokens: Option<u64>,
    pub min_tokens: Option<usize>,
    pub max_tokens: Option<usize>,
    pub tokenizer_vocab_size: Option<usize>,
    pub chat_template: String,
    pub rejections: Vec<ValidationRejection>,
    pub rejections_truncated: bool,
}

/// Validate generated JSONL against the dataset format and optional tokenizer.
pub fn validate_generated(options: &ValidateOptions) -> Result<ValidationReport> {
    let file = File::open(&options.input).map_err(|e| {
        anyhow!(
            "synthetic_validate_input_unreadable: cannot open {}: {}",
            options.input.display(),
            e.kind()
        )
    })?;

    let tokenizer = match &options.tokenizer {
        Some(path) => {
            let token_file = tokenizer_file(path);
            let tok = HfTokenizer::from_tokenizer_json(&token_file)
                .map_err(|e| anyhow!("synthetic_validate_tokenizer: {e}"))?;
            Some(tok)
        }
        None => None,
    };
    let tokenizer_vocab_size = tokenizer.as_ref().map(|tok| tok.vocab_size());

    let reader = BufReader::new(file);
    let mut total = 0u64;
    let mut accepted = 0u64;
    let mut rejected = 0u64;
    let mut provenance_complete = 0u64;
    let mut redacted_true = 0u64;
    let mut hosted_source = 0u64;
    let mut tokens_total = 0u64;
    let mut min_tokens: Option<usize> = None;
    let mut max_tokens: Option<usize> = None;
    let mut rejections = Vec::new();
    let mut rejections_truncated = false;

    let mut push_rejection = |line: u64, reason: String| {
        if rejections.len() < MAX_REPORTED_REJECTIONS {
            rejections.push(ValidationRejection { line, reason });
        } else {
            rejections_truncated = true;
        }
    };

    for (idx, line_result) in reader.lines().enumerate() {
        let line_no = idx as u64 + 1;
        let line = line_result.map_err(|e| {
            anyhow!(
                "synthetic_validate_input_unreadable: line {}: {}",
                line_no,
                e.kind()
            )
        })?;
        if line.trim().is_empty() {
            continue;
        }
        total += 1;
        let example = match parse_example_line(line_no, &line) {
            Ok(example) => example,
            Err(error) => {
                rejected += 1;
                push_rejection(line_no, error.to_string());
                continue;
            }
        };
        let missing = example.missing_provenance();
        if !missing.is_empty() {
            rejected += 1;
            push_rejection(
                line_no,
                format!(
                    "missing required provenance field(s): {}",
                    missing.join(", ")
                ),
            );
            continue;
        }
        provenance_complete += 1;
        if let Some(true) = example_redacted(&example) {
            redacted_true += 1;
        }
        if example_source(&example).is_some_and(|s| s.starts_with("hosted:")) {
            hosted_source += 1;
        }

        if let Some(tok) = tokenizer.as_ref() {
            let rendered = example.render(options.chat_template);
            let ids = tok.encode_raw(&rendered);
            if ids.is_empty() {
                rejected += 1;
                push_rejection(line_no, "rendered example produced zero tokens".to_string());
                continue;
            }
            let count = ids.len();
            tokens_total += count as u64;
            min_tokens = Some(min_tokens.map_or(count, |current| current.min(count)));
            max_tokens = Some(max_tokens.map_or(count, |current| current.max(count)));
        }
        accepted += 1;
    }

    Ok(ValidationReport {
        input: options.input.display().to_string(),
        total,
        accepted,
        rejected,
        provenance_complete,
        redacted_true,
        hosted_source,
        tokens: tokenizer.as_ref().map(|_| tokens_total),
        min_tokens,
        max_tokens,
        tokenizer_vocab_size,
        chat_template: options.chat_template.as_str().to_string(),
        rejections,
        rejections_truncated,
    })
}

fn example_source(example: &TrainingExample) -> Option<&str> {
    match example {
        TrainingExample::Text { source, .. } => source.as_deref(),
        TrainingExample::Chat { source, .. } => source.as_deref(),
    }
}

fn example_redacted(example: &TrainingExample) -> Option<bool> {
    match example {
        TrainingExample::Text { redacted, .. } => *redacted,
        TrainingExample::Chat { redacted, .. } => *redacted,
    }
}
