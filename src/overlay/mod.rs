//! Load-time weights overlay with a mandatory evaluation gate.
//!
//! The contract is `ferrisres.overlay.v1`: sparse element-wise deltas bound to
//! one exact safetensors base, plus the author's gate evidence. Serving an
//! overlay runs the same suite again, on the applied model, before the port is
//! bound. A manifest claim never substitutes for that run.
//!
//! Commands:
//!
//! ```text
//! ferrisres overlay inspect <manifest> [--base <safetensors>]
//! ferrisres overlay apply --base <safetensors> --delta <manifest> --out <safetensors>
//! ferrisres overlay eval --model <safetensors> --suite overlay-v1 --out <evidence.json>
//! ```
//!
//! `ferrisres serve --overlay <manifest>` defaults to `--overlay-eval required`.
//! `--overlay-eval skip` is explicit, logs a warning, and is reported as
//! `overlay_eval: "skipped"` by `/v1/models` and `/v1/capabilities`.

pub mod apply;
pub mod gate;
pub mod lowmem;
pub mod manifest;

use anyhow::{bail, Context, Result};
use clap::{Subcommand, ValueEnum};
use std::path::{Path, PathBuf};

pub use apply::{
    apply_to_file, config_from_hf_json, derived_manifest, load_overlaid_model, load_plain_model,
    sibling, WrittenFile,
};
pub use gate::{run_gate, GateOutcome, DEFAULT_EVAL_TEXT};
pub use manifest::{
    delta_element_bytes, file_sha256, read_index, refuse_non_safetensors, verify, BaseRef,
    CaseResult, Delta, OverlayEval, OverlayManifest, VerifiedOverlay, OVERLAY_FORMAT,
    OVERLAY_SUITE, PPL_CEILING_RATIO,
};

/// Whether the load-time gate is mandatory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default)]
pub enum OverlayEvalMode {
    #[default]
    Required,
    Skip,
}

impl OverlayEvalMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Required => "required",
            Self::Skip => "skipped",
        }
    }
}

#[derive(Debug, Subcommand)]
pub enum OverlayCommand {
    /// Validate a manifest and print its tensors, offsets and eval verdict.
    Inspect {
        /// Path to the `ferrisres.overlay.v1` manifest.
        manifest: PathBuf,
        /// Optional base safetensors. When given, the base hash, every tensor
        /// name, dtype and offset+length bound is verified.
        #[arg(long)]
        base: Option<PathBuf>,
    },
    /// Verify, apply, and write a new safetensors plus a derived manifest.
    Apply {
        /// Base safetensors the deltas are bound to.
        #[arg(long)]
        base: PathBuf,
        /// The `ferrisres.overlay.v1` delta manifest.
        #[arg(long)]
        delta: PathBuf,
        /// Output safetensors (never the base file).
        #[arg(long)]
        out: PathBuf,
        /// Derived manifest path. Defaults to `<out>.overlay.json`.
        #[arg(long)]
        manifest_out: Option<PathBuf>,
    },
    /// Run the `overlay-v1` suite and write the evidence JSON.
    Eval {
        /// Safetensors model to evaluate (base or overlaid output).
        #[arg(long)]
        model: PathBuf,
        /// Suite to run. Only `overlay-v1` is implemented.
        #[arg(long, default_value = OVERLAY_SUITE)]
        suite: String,
        /// Output evidence JSON.
        #[arg(long)]
        out: PathBuf,
        /// Fixed perplexity text. Defaults to the built-in gate text.
        #[arg(long)]
        eval_data: Option<PathBuf>,
        /// tokenizer.json. Defaults to the model file's sibling.
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// config.json. Defaults to the model file's sibling.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Compare perplexity against this base value instead of recording it.
        #[arg(long)]
        baseline_ppl: Option<f64>,
    },
}

pub async fn run(command: OverlayCommand) -> Result<()> {
    match command {
        OverlayCommand::Inspect { manifest, base } => inspect(&manifest, base.as_deref()),
        OverlayCommand::Apply {
            base,
            delta,
            out,
            manifest_out,
        } => run_apply(&base, &delta, &out, manifest_out.as_deref()),
        OverlayCommand::Eval {
            model,
            suite,
            out,
            eval_data,
            tokenizer,
            config,
            baseline_ppl,
        } => run_eval(
            &model,
            &suite,
            &out,
            eval_data.as_deref(),
            tokenizer.as_deref(),
            config.as_deref(),
            baseline_ppl,
        ),
    }
}

fn inspect(manifest_path: &Path, base_path: Option<&Path>) -> Result<()> {
    let manifest = OverlayManifest::load(manifest_path)?;
    println!("format:      {}", manifest.format);
    println!("base sha256: {}", manifest.base.sha256);
    println!("base bytes:  {}", manifest.base.bytes);
    if let Some(base) = base_path {
        let verified = verify(manifest_path, base)?;
        println!("base binding: verified against {}", base.display());
        println!(
            "tensors:     {} in base, {} touched by the overlay",
            verified.index.tensors.len(),
            verified.deltas.len()
        );
        println!();
        println!(
            "{:<52} {:<5} {:>10} {:>10}  {}",
            "tensor", "dtype", "offset", "length", "element range"
        );
        for (name, deltas) in &verified.deltas {
            let info = &verified.index.tensors[name];
            for delta in deltas {
                println!(
                    "{:<52} {:<5} {:>10} {:>10}  [{}, {}) of {}",
                    name,
                    info.dtype,
                    delta.offset_elements,
                    delta.values.len(),
                    delta.offset_elements,
                    delta.offset_elements + delta.values.len(),
                    info.elements()
                );
            }
        }
    } else {
        // Without the base only file-level rules can be proven.
        println!("base binding: NOT verified (no --base given)");
        println!();
        println!(
            "{:<52} {:<4} {:>12} {:>10}  {}",
            "tensor", "dtype", "offset", "length", "delta file"
        );
        let dir = OverlayManifest::base_dir(manifest_path);
        for (index, delta) in manifest.deltas.iter().enumerate() {
            let path = dir.join(&delta.file);
            refuse_non_safetensors(&path)?;
            let actual = file_sha256(&path)
                .with_context(|| format!("hash delta file {}", path.display()))?;
            if actual != delta.sha256 {
                bail!(
                    "delta[{index}] file hash mismatch: manifest says {}, {} hashes to {}",
                    delta.sha256,
                    path.display(),
                    actual
                );
            }
            let want = delta.length as u128 * delta_element_bytes(&delta.dtype)? as u128;
            let got = std::fs::metadata(&path)?.len() as u128;
            if want != got {
                bail!(
                    "delta[{index}] file size mismatch: expected {} bytes, {} is {} bytes",
                    want,
                    path.display(),
                    got
                );
            }
            println!(
                "{:<52} {:<4} {:>12} {:>10}  {}",
                delta.tensor, delta.dtype, delta.offset_elements, delta.length, delta.file
            );
        }
    }
    println!();
    print_eval(&manifest.eval);
    Ok(())
}

fn print_eval(eval: &OverlayEval) {
    println!("eval suite:  {}", eval.suite);
    println!("eval result: {}", eval.result);
    println!("eval ppl:    {:.4}", eval.ppl);
    if let Some(base) = eval.base_ppl {
        println!("base ppl:    {base:.4} (gate ceiling +10%)");
    }
    println!("recorded_at: {}", eval.recorded_at);
    println!("cases:");
    for case in &eval.cases {
        println!(
            "  [{}] {:<28} {}",
            if case.pass { "pass" } else { "FAIL" },
            case.id,
            case.reason
        );
    }
}

fn run_apply(
    base_path: &Path,
    manifest_path: &Path,
    out_path: &Path,
    manifest_out: Option<&Path>,
) -> Result<()> {
    let verified = verify(manifest_path, base_path)?;
    let written = apply_to_file(base_path, out_path, &verified)?;
    let derived = derived_manifest(&verified.manifest, &written, manifest_path);
    let manifest_out = manifest_out
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(format!("{}.overlay.json", out_path.display())));
    let json = serde_json::to_string_pretty(&derived)?;
    std::fs::write(&manifest_out, json)
        .with_context(|| format!("write derived manifest {}", manifest_out.display()))?;

    println!("base:        {}", base_path.display());
    println!("delta:       {}", manifest_path.display());
    println!("out:         {}", out_path.display());
    println!("out sha256:  {}", written.sha256);
    println!("out bytes:   {}", written.bytes);
    println!("derived:     {}", manifest_out.display());
    println!(
        "applied {} delta(s) over {} tensor(s), {} elements",
        verified.manifest.deltas.len(),
        verified.deltas.len(),
        verified
            .deltas
            .values()
            .flatten()
            .map(|d| d.values.len())
            .sum::<usize>()
    );
    Ok(())
}

fn run_eval(
    model_path: &Path,
    suite: &str,
    out_path: &Path,
    eval_data: Option<&Path>,
    tokenizer_path: Option<&Path>,
    config_path: Option<&Path>,
    baseline_ppl: Option<f64>,
) -> Result<()> {
    if suite != OVERLAY_SUITE {
        bail!("unknown suite {suite:?}; only {OVERLAY_SUITE:?} is implemented");
    }
    refuse_non_safetensors(model_path)?;
    let config_path = config_path
        .map(Path::to_path_buf)
        .or_else(|| sibling(model_path, "config.json"))
        .context("no --config and no sibling config.json; cannot infer the model shape")?;
    let tokenizer_path = tokenizer_path
        .map(Path::to_path_buf)
        .or_else(|| sibling(model_path, "tokenizer.json"))
        .context(
            "no --tokenizer and no sibling tokenizer.json; the gate needs the model tokenizer",
        )?;
    let config = config_from_hf_json(&config_path)?;
    let tokenizer = crate::model::tokenizer::HfTokenizer::from_tokenizer_json(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("load tokenizer {}: {}", tokenizer_path.display(), e))?;

    println!(
        "loading {} ({} layers, hidden {}, vocab {})",
        model_path.display(),
        config.num_layers,
        config.hidden_dim,
        config.vocab_size
    );
    let model = load_plain_model(config, model_path)?;
    let teacher = crate::model::model_mapper::ModelTeacher::new(model);

    let eval_text = match eval_data {
        Some(path) => std::fs::read_to_string(path)
            .with_context(|| format!("read eval data {}", path.display()))?,
        None => DEFAULT_EVAL_TEXT.to_string(),
    };
    let outcome = run_gate(&teacher, &tokenizer, &eval_text, baseline_ppl);
    let json = serde_json::to_string_pretty(&outcome.eval)?;
    std::fs::write(out_path, json)
        .with_context(|| format!("write evidence {}", out_path.display()))?;

    println!("{}", outcome.summary());
    println!("evidence: {}", out_path.display());
    if !outcome.passed() {
        bail!("overlay-v1 failed on {}", model_path.display());
    }
    Ok(())
}

/// UTC timestamp in ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`) without a time crate.
pub fn now_iso8601() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// Howard Hinnant's days-from-civil inverse.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m as u32, d as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_is_iso8601() {
        let stamp = now_iso8601();
        assert_eq!(stamp.len(), 20, "{stamp}");
        assert!(stamp.ends_with('Z'));
        assert_eq!(&stamp[4..5], "-");
        assert_eq!(&stamp[10..11], "T");
    }

    #[test]
    fn civil_date_epoch() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_723), (2024, 1, 1));
    }
}
