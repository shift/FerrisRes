//! Hosted OpenAI-compatible synthetic text generation and validation.
//!
//! # Scope and limits
//!
//! `synthetic generate` produces **SFT instruction/chat text and synthetic
//! tool-trace text only**. A hosted text endpoint returns tokens, not teacher
//! hidden states or top-k/KD logits, so this module cannot produce distillation
//! data. The `distill` path is unchanged and remains fail-closed.
//!
//! # Provider configuration
//!
//! The endpoint URL, API key and model id come only from environment variables
//! ([`client::ENV_BASE_URL`], [`client::ENV_API_KEY`], [`client::ENV_MODEL`])
//! or a local provider JSON file (default `.ferris-hosted.json`, gitignored).
//! They are never CLI flags and never written to provenance. Provenance records
//! only the provider class and model id, with `source` set to `hosted:<model>`.
//!
//! # Licence and redaction
//!
//! An explicit `--licence` is required and values such as `unknown` or
//! `unspecified` are refused. No model is consulted to decide payment, licence
//! or revocation. Credential-shaped values and the provider's exact key/URL are
//! redacted before the request and before records are persisted.

pub mod client;
pub mod generate;
pub mod redact;
pub mod validate;

pub use client::{ApiMessage, CompletionRequest, CompletionResponse, HostedProvider};
pub use generate::{
    generate_jsonl, validate_options, GenerateOptions, GenerateSummary, GenerateTask,
};
pub use validate::{validate_generated, ValidateOptions, ValidationReport};

use anyhow::{anyhow, Result};
use clap::{Args, Subcommand, ValueEnum};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum TaskArg {
    #[value(name = "sft")]
    Sft,
    #[value(name = "tool-trace")]
    ToolTrace,
}

impl From<TaskArg> for GenerateTask {
    fn from(value: TaskArg) -> Self {
        match value {
            TaskArg::Sft => GenerateTask::Sft,
            TaskArg::ToolTrace => GenerateTask::ToolTrace,
        }
    }
}

#[derive(Debug, Args)]
pub struct GenerateArgs {
    /// Record kind: `sft` chat text or `tool-trace` synthetic tool-call text.
    #[arg(long, value_enum, default_value = "sft")]
    pub task: TaskArg,
    /// Input JSONL file of prompts/seed objects.
    #[arg(long)]
    pub input: PathBuf,
    /// Output JSONL file written in the documented dataset format.
    #[arg(long)]
    pub output: PathBuf,
    /// Explicit licence/terms for generated records. Required; unknown or
    /// unspecified values are refused.
    #[arg(long)]
    pub licence: String,
    /// Language code recorded per row.
    #[arg(long, default_value = "en")]
    pub lang: String,
    /// Split recorded per row (for example train, dev, test).
    #[arg(long, default_value = "train")]
    pub split: String,
    /// Local provider JSON file (base_url, api_key, model, optional
    /// provider_class). Env vars override file fields. Defaults to
    /// `.ferris-hosted.json` when present.
    #[arg(long)]
    pub provider_config: Option<PathBuf>,
    /// Seed recorded per row and used when a seed line has no seed field.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Maximum number of non-blank seed lines to process.
    #[arg(long)]
    pub limit: Option<usize>,
    /// Maximum completion tokens per request.
    #[arg(long, default_value_t = 512)]
    pub max_tokens: u32,
    /// Sampling temperature (use 0 for greedy where supported).
    #[arg(long, default_value_t = 0.7)]
    pub temperature: f32,
    /// Per-request timeout in seconds.
    #[arg(long, default_value_t = 30)]
    pub timeout_secs: u64,
    /// Retries on HTTP 429/5xx (401/403 always fail immediately).
    #[arg(long, default_value_t = 3)]
    pub max_retries: u32,
    /// Base delay in milliseconds for exponential retry backoff.
    #[arg(long, default_value_t = 500)]
    pub retry_base_ms: u64,
    /// Fixed Unix timestamp for reproducible records (defaults to now).
    #[arg(long)]
    pub timestamp: Option<u64>,
    /// Replace an existing output file.
    #[arg(long)]
    pub overwrite: bool,
}

#[derive(Debug, Args)]
pub struct ValidateArgs {
    /// Generated JSONL file to validate.
    #[arg(long)]
    pub input: PathBuf,
    /// Optional `tokenizer.json` (or tokenizer artefact directory) to tokenise
    /// rendered examples and report token counts.
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,
    /// Chat template used when rendering messages for tokenisation.
    #[arg(long, default_value = "gemma")]
    pub chat_template: crate::training::dataset::ChatTemplate,
    /// Emit the validation report as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Subcommand)]
pub enum SyntheticCommand {
    /// Generate SFT/tool-trace text records through an OpenAI-compatible chat endpoint.
    ///
    /// Produces SFT/tool-trace text ONLY. It cannot produce teacher hidden
    /// states or KD logits; distillation remains on the separate `distill` path.
    Generate(GenerateArgs),
    /// Validate generated records against the dataset format and optional tokenizer.
    Validate(ValidateArgs),
}

/// Execute a synthetic-data subcommand.
pub fn run(command: SyntheticCommand) -> Result<()> {
    match command {
        SyntheticCommand::Generate(args) => run_generate(args),
        SyntheticCommand::Validate(args) => run_validate(args),
    }
}

fn run_generate(args: GenerateArgs) -> Result<()> {
    let provider = HostedProvider::from_env_and_file(args.provider_config.as_deref())?
        .with_timeout(std::time::Duration::from_secs(args.timeout_secs.max(1)))
        .with_retries(args.max_retries)
        .with_retry_base_delay(std::time::Duration::from_millis(args.retry_base_ms));

    let mut options = GenerateOptions::new(args.task.into(), args.licence);
    options.lang = args.lang;
    options.split = args.split;
    options.seed = args.seed;
    options.limit = args.limit;
    options.max_tokens = Some(args.max_tokens);
    options.temperature = Some(args.temperature);
    options.timestamp = args.timestamp;

    let summary = generate_jsonl(
        &provider,
        &args.input,
        &args.output,
        &options,
        args.overwrite,
    )?;

    println!(
        "scope: hosted text generation produces SFT/tool-trace text only; it cannot produce teacher hidden states or KD logits"
    );
    println!("task            {}", summary.task);
    println!(
        "provider        {} model={} source={}",
        summary.provider_class, summary.model, summary.source
    );
    println!("licence         {}", summary.licence);
    println!("lang/split      {}/{}", summary.lang, summary.split);
    println!("output          {}", summary.output);
    println!(
        "generated       {} (rejected {}, redactions {})",
        summary.generated, summary.rejected, summary.redactions
    );
    for rejection in &summary.rejections {
        println!("  rejected line {}: {}", rejection.line, rejection.reason);
    }
    Ok(())
}

fn run_validate(args: ValidateArgs) -> Result<()> {
    let options = ValidateOptions {
        input: args.input,
        tokenizer: args.tokenizer,
        chat_template: args.chat_template,
    };
    let report = validate_generated(&options)?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report)
                .map_err(|e| anyhow!("synthetic_validate_report_serialize_failed: {e}"))?
        );
        return Ok(());
    }
    println!("input              {}", report.input);
    println!("chat_template      {}", report.chat_template);
    println!(
        "records            {} total, {} accepted, {} rejected",
        report.total, report.accepted, report.rejected
    );
    println!(
        "provenance         {} complete, {} redacted=true, {} hosted source",
        report.provenance_complete, report.redacted_true, report.hosted_source
    );
    if let Some(tokens) = report.tokens {
        println!(
            "tokens             {} total (min {}, max {}), vocab {}",
            tokens,
            report.min_tokens.unwrap_or(0),
            report.max_tokens.unwrap_or(0),
            report.tokenizer_vocab_size.unwrap_or(0)
        );
    }
    for rejection in &report.rejections {
        println!("  rejected line {}: {}", rejection.line, rejection.reason);
    }
    if report.rejections_truncated {
        println!("  (additional rejections omitted)");
    }
    Ok(())
}
