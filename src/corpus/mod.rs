//! Corpus builder: licensed sources -> reproducible token shards.
//!
//! See `docs/corpus-builder.md` for the full design. This module implements the
//! local, git and hf source adapters, the local-file stages (transforms,
//! filters, exact and MinHash near-dedupe), and byte or BPE tokenization.

pub mod build;
pub mod eval;
pub mod generate;
pub mod inspect;
pub mod near_dedupe;
pub mod plan;
pub mod secret;
pub mod sources;
pub mod stats;
pub mod teacher;
pub mod text;

pub use build::{build, BuildSummary, Index, Manifest, ShardRecord};
pub use eval::{describe as describe_eval, run as run_eval, EvalOptions, Report as EvalReport};
pub use generate::{
    describe, describe_materialise, generate, materialise, GenerateOptions, GenerateSummary,
    MaterialiseSummary,
};
pub use inspect::{sample, stats, verify, SampleOutput, VerifySummary};
pub use plan::{classify_split, Plan, SourceKind, SourceSpec, Split};
pub use sources::{acquire, AcquiredFile, AcquiredSource, Source};
pub use stats::Stats;

use anyhow::{bail, Context, Result};
use clap::Subcommand;
use std::path::PathBuf;

#[derive(Debug, Subcommand)]
pub enum CorpusCommand {
    /// Build a corpus from a JSON plan of local files.
    Build {
        /// Path to the JSON plan.
        #[arg(long)]
        plan: PathBuf,
        /// Output directory for shards and manifest.
        #[arg(long)]
        out: PathBuf,
        /// Reuse a completed build in --out (re-verified before use).
        #[arg(long)]
        resume: bool,
    },
    /// Re-hash shards and check the manifest.
    Verify {
        /// Corpus directory produced by `corpus build`.
        dir: PathBuf,
    },
    /// Report tokens, documents, splits, licence mix and drop reasons.
    Stats {
        /// Corpus directory produced by `corpus build`.
        dir: PathBuf,
        /// Emit JSON instead of human-readable text.
        #[arg(long)]
        json: bool,
    },
    /// Sample tokens from a shard and print them (optionally decoded).
    Sample {
        /// Corpus directory produced by `corpus build`.
        dir: PathBuf,
        /// Number of tokens to sample.
        #[arg(long, default_value_t = 20)]
        n: usize,
        /// Split to sample: train, val or heldout (default: first non-empty).
        #[arg(long)]
        split: Option<String>,
        /// Decode the sampled ids back to text.
        #[arg(long)]
        decode: bool,
    },
    /// Run a model-agnostic eval suite against one endpoint and write a JSON
    /// report.
    ///
    /// The suite is the closed vocabulary in `build/evals/README.md`. Transport
    /// is the same `TeacherClient` as `corpus generate`: flags and
    /// `OPENAI_BASE_URL` / `OLLAMA_BASE_URL`, `OPENAI_MODEL` / `OLLAMA_MODEL`,
    /// and `OPENAI_API_KEY` for the bearer token. The report records the model
    /// the server says answered, so an alias is proven rather than assumed.
    Eval {
        /// Path to the `.eval.json` suite.
        #[arg(long)]
        suite: PathBuf,
        /// Chat endpoint root, e.g. `https://host/v1`.
        #[arg(long)]
        base_url: Option<String>,
        /// Model id to request. No id is assumed.
        #[arg(long)]
        model: Option<String>,
        /// Requests in flight. Defaults to 1; the endpoint allows 2 per IP for
        /// the whole machine.
        #[arg(long, default_value_t = crate::corpus::eval::DEFAULT_CONCURRENCY)]
        concurrency: usize,
        /// Run only the first N cases.
        #[arg(long)]
        limit: Option<usize>,
        /// Report path. Defaults to `build/eval-reports/<suite>.<model>.json`.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Directory of cached responses. A case reads its answer from here
        /// first; a hit issues no request. A miss is fetched and written back.
        #[arg(long)]
        cache: Option<PathBuf>,
        /// Refuse a cache miss instead of fetching. Requires `--cache`.
        #[arg(long)]
        offline: bool,
    },
    /// Generate training records from an OpenAI-compatible chat endpoint,
    /// then materialise the accepted answers.
    ///
    /// The endpoint comes from `--base-url` / `OPENAI_BASE_URL` /
    /// `OLLAMA_BASE_URL` and `--model` / `OPENAI_MODEL` / `OLLAMA_MODEL`. The
    /// bearer token comes from `OPENAI_API_KEY` only. Successful responses are
    /// cached under the spec's `teacher.cache_dir`, so a repeat run issues no
    /// request. A relative `cache_dir` is resolved against the spec file's
    /// directory, so it moves with the checkout. The cache does not make the
    /// server deterministic.
    Generate {
        /// Path to the generation spec.
        #[arg(long)]
        spec: PathBuf,
        /// Chat endpoint root, e.g. `https://host/v1`. Appended with
        /// `/chat/completions` after trimming one trailing slash.
        #[arg(long)]
        base_url: Option<String>,
        /// Model id to request. No id is assumed.
        #[arg(long)]
        model: Option<String>,
        /// Cap the rows per shape below the spec's `n`.
        #[arg(long)]
        limit: Option<usize>,
        /// Requests in flight. Defaults to `teacher.max_concurrent`.
        ///
        /// The endpoint allows 2 concurrent requests per IP address, and the
        /// limit counts the whole machine, not one process: two agents sharing
        /// this host share the limit. A value above the spec's
        /// `max_concurrent` is honoured but warned about, because the server
        /// answers 429 beyond it.
        #[arg(long)]
        concurrency: Option<usize>,
        /// Expand the spec and report what a real run would request: shapes,
        /// expanded tasks, how many are already in the attempt log, and the
        /// resolved endpoint and cache directory. Issues no request, writes no
        /// cache entry or attempt row, and needs no `OPENAI_API_KEY`.
        #[arg(long)]
        dry_run: bool,
        /// Render accepted attempts into JSONL instead of calling the endpoint.
        #[arg(long)]
        materialise: bool,
        /// Output file for `--materialise`. The meta file is written beside it
        /// with `.jsonl` replaced by `.meta.json`.
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

/// Execute a corpus subcommand.
pub async fn run(command: CorpusCommand) -> Result<()> {
    match command {
        CorpusCommand::Build { plan, out, resume } => {
            let summary = build(&plan, &out, resume)?;
            println!(
                "built corpus at {} ({}{} documents, {} tokens, manifest sha256 {})",
                out.display(),
                if summary.resumed { "resumed, " } else { "" },
                summary.documents,
                summary.tokens,
                summary.manifest_sha256
            );
            for shard in &summary.shards {
                println!(
                    "  {}: {} tokens, {} documents, sha256 {}",
                    shard.file, shard.tokens, shard.documents, shard.sha256
                );
            }
            Ok(())
        }
        CorpusCommand::Verify { dir } => {
            let summary = verify(&dir)?;
            println!(
                "verified {}: {} shards, {} documents, {} tokens, {} checks",
                dir.display(),
                summary.shards.len(),
                summary.documents,
                summary.tokens,
                summary.checks
            );
            println!("manifest sha256 {}", summary.manifest_sha256);
            Ok(())
        }
        CorpusCommand::Stats { dir, json } => {
            let stats = stats(&dir)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&stats).context("cannot serialize stats JSON")?
                );
            } else {
                print!("{}", stats.to_human());
            }
            Ok(())
        }
        CorpusCommand::Sample {
            dir,
            n,
            split,
            decode,
        } => {
            let split = match split.as_deref() {
                Some(value) => Some(Split::parse(value)?),
                None => None,
            };
            let output = sample(&dir, n, split)?;
            println!(
                "sampled {} tokens from {} ({} at offset {})",
                output.ids.len(),
                output.file,
                output.split.as_str(),
                output.offset
            );
            if decode {
                print!("{}", output.text);
                if !output.text.ends_with('\n') {
                    println!();
                }
            } else {
                println!("{:?}", output.ids);
            }
            Ok(())
        }
        CorpusCommand::Eval {
            suite,
            base_url,
            model,
            concurrency,
            limit,
            out,
            cache,
            offline,
        } => {
            if offline && cache.is_none() {
                bail!("--offline requires --cache <dir>");
            }
            let options = EvalOptions {
                suite,
                base_url,
                model,
                token: generate::api_token(),
                concurrency,
                limit,
                out,
                cache,
                offline,
            };
            let (report, path) = run_eval(options).await?;
            println!("{}", describe_eval(&report));
            println!("report written to {}", path.display());
            Ok(())
        }
        CorpusCommand::Generate {
            spec,
            base_url,
            model,
            limit,
            concurrency,
            dry_run,
            materialise,
            out,
        } => {
            if materialise && dry_run {
                bail!("--materialise and --dry-run cannot be combined");
            }
            if materialise {
                let out = generate::require_out(&out)?;
                let summary = generate::materialise(&spec, &out)?;
                println!("{}", generate::describe_materialise(&summary));
                return Ok(());
            }
            if out.is_some() {
                bail!("--out is only used with --materialise");
            }
            let options = GenerateOptions {
                spec,
                base_url,
                model,
                token: generate::api_token(),
                limit,
                concurrency,
                dry_run,
            };
            let summary = generate::generate(&options).await?;
            for warning in &summary.warnings {
                eprintln!("warning: {warning}");
            }
            println!("{}", generate::describe(&summary));
            for sample in &summary.samples {
                println!(
                    "{}",
                    serde_json::to_string_pretty(sample).context("cannot serialize sample")?
                );
            }
            Ok(())
        }
    }
}
