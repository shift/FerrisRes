//! Held-out language-modelling evaluation for native Block-MoE-Res
//! checkpoints.
//!
//! This is the file-based held-out harness behind `ferrisres evaluate`. It
//! reuses the training dataset loader and the existing CPU (or GPU, when no
//! opt-in MoE flag is active) forward pass. There is no model download and no
//! network access.
//!
//! # Chunking
//!
//! Tokenisation matches training (`src/main.rs` `cmd_train`): each rendered
//! dataset example is followed by `\n`. The token stream is then scored with
//! deterministic windows of at most `seq_len` input tokens. The default stride
//! is `seq_len - 1`: consecutive windows overlap by one token, so every target
//! token after position 0 is scored exactly once and every scored token has at
//! least the preceding context available. A caller may pass a larger stride;
//! then only the first occurrence of each target is scored and the reported
//! `tokens_scored` count says how many were actually used.
//!
//! Before each forward call the EDA router carried state (when enabled) is
//! reset to zero, so a chunk does not inherit router state from the previous
//! chunk. Within a chunk the state still carries across layers as designed.

pub mod runner;

pub use runner::{
    run_suite, run_suite_to_file, DeviceInfo, EvalRecord, EvalRunOptions, Failure, FixtureCase,
    FixtureSuite, Metric, ModelInfo, TOKENIZER_SUITE_VERSION,
};

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Serialize;
use tokenizers::Tokenizer;

use crate::model::checkpoint::{self, BlockMoeResConfig};
use crate::tokenizer::validate::{checkpoint_prefix, tokenizer_file, validate_tokenizer};
use crate::training::dataset::{load_dataset_with, ChatTemplate, DataFormat, DatasetOptions};

/// Opt-in architecture flags reported by every evaluation run.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct AblationFlags {
    /// Flags as recorded in the checkpoint config.
    pub use_packed_moe_experts: bool,
    pub moe_skip_expert: bool,
    pub moe_skip_bias: f32,
    pub use_eda_router: bool,
    pub eda_router_hidden: usize,
    pub eda_router_state_dim: usize,
    pub router_states_scale: f32,
    pub visits: usize,
    pub kv_sharing: String,
    /// Flags actually present on the loaded model's MoE layers.
    pub effective_packed_moe_experts: bool,
    pub effective_moe_skip_expert: bool,
    pub effective_eda_router: bool,
}

impl AblationFlags {
    /// Names of the opt-in flags that are active.
    pub fn active(&self) -> Vec<String> {
        let mut names = Vec::new();
        if self.effective_packed_moe_experts {
            names.push("use_packed_moe_experts".to_string());
        }
        if self.effective_moe_skip_expert {
            names.push("moe_skip_expert".to_string());
        }
        if self.effective_eda_router {
            names.push("use_eda_router".to_string());
        }
        if self.visits > 1 {
            names.push(format!("visits={}", self.visits));
        }
        if self.kv_sharing != "per_visit" {
            names.push(format!("kv_sharing={}", self.kv_sharing));
        }
        names
    }
}

/// Options for one held-out evaluation.
#[derive(Debug, Clone)]
pub struct EvalOptions {
    /// Native checkpoint prefix, or its `.safetensors` / `.json` path.
    pub checkpoint: PathBuf,
    /// `tokenizer.json` or the tokenizer artefact directory.
    pub tokenizer: PathBuf,
    /// Held-out text, JSONL or packed token shard.
    pub data: PathBuf,
    pub data_format: DataFormat,
    pub chat_template: ChatTemplate,
    pub seq_len: usize,
    /// Defaults to `seq_len - 1`.
    pub stride: Option<usize>,
    /// `cpu` (default) or `gpu`. GPU is refused when an opt-in MoE flag is
    /// active because the GPU forward has no ablation path yet.
    pub device: String,
}

impl EvalOptions {
    pub fn new(
        checkpoint: impl Into<PathBuf>,
        tokenizer: impl Into<PathBuf>,
        data: impl Into<PathBuf>,
    ) -> Self {
        Self {
            checkpoint: checkpoint.into(),
            tokenizer: tokenizer.into(),
            data: data.into(),
            data_format: DataFormat::Auto,
            chat_template: ChatTemplate::Gemma,
            seq_len: 128,
            stride: None,
            device: "cpu".to_string(),
        }
    }
}

/// The evaluation record.
#[derive(Debug, Clone, Serialize)]
pub struct HeldoutEvalReport {
    pub checkpoint: String,
    pub tokenizer: String,
    pub tokenizer_sha256: String,
    pub tokenizer_vocab_size: usize,
    pub data: String,
    pub data_format: String,
    pub chat_template: String,
    pub device: String,
    pub seq_len: usize,
    pub stride: usize,
    pub tokens_total: usize,
    pub tokens_scored: usize,
    pub chunks: usize,
    pub mean_nll: f64,
    pub perplexity: f64,
    pub elapsed_ms: f64,
    pub tokens_per_sec: f64,
    pub ablation_flags: AblationFlags,
    pub active_flags: Vec<String>,
}

struct EvalTokenizer {
    inner: Tokenizer,
    vocab_size: usize,
    unk_id: Option<u32>,
}

impl EvalTokenizer {
    fn load(path: &Path) -> anyhow::Result<Self> {
        let file = tokenizer_file(path);
        let bytes = std::fs::read(&file).map_err(|e| {
            anyhow::anyhow!(
                "eval_tokenizer_load_failed: cannot read {}: {e}",
                file.display()
            )
        })?;
        let inner = Tokenizer::from_bytes(&bytes).map_err(|e| {
            anyhow::anyhow!(
                "eval_tokenizer_load_failed: cannot parse {}: {e}",
                file.display()
            )
        })?;
        let vocab_size = inner.get_vocab_size(true);
        let unk_id = inner.get_vocab(true).get("<unk>").copied();
        Ok(Self {
            inner,
            vocab_size,
            unk_id,
        })
    }

    fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("eval_tokenizer_encode_failed: {e}"))?;
        let mut ids = Vec::with_capacity(encoding.len());
        for &id in encoding.get_ids() {
            if id as usize >= self.vocab_size {
                return Err(anyhow::anyhow!(
                    "eval_unknown_token: tokenizer produced id {id} outside vocab_size {}",
                    self.vocab_size
                ));
            }
            if Some(id) == self.unk_id {
                return Err(anyhow::anyhow!(
                    "eval_unknown_token: tokenizer produced its <unk> id {id} on held-out data; the tokenizer has no byte fallback for this input"
                ));
            }
            ids.push(id);
        }
        Ok(ids)
    }
}

fn parse_config(prefix: &Path) -> anyhow::Result<BlockMoeResConfig> {
    let json_path = PathBuf::from(format!("{}.json", prefix.display()));
    let text = std::fs::read_to_string(&json_path).map_err(|e| {
        anyhow::anyhow!(
            "eval_checkpoint_config_invalid: cannot read {}: {e}",
            json_path.display()
        )
    })?;
    serde_json::from_str(&text).map_err(|e| {
        anyhow::anyhow!(
            "eval_checkpoint_config_invalid: cannot parse {}: {e}",
            json_path.display()
        )
    })
}

fn ablation_flags(
    config: &BlockMoeResConfig,
    model: &crate::model::cpu_block_attn_res::CpuBlockAttnResModel,
) -> AblationFlags {
    let effective_packed = model
        .layers
        .iter()
        .any(|l| l.moe.as_ref().is_some_and(|m| m.packed_experts.is_some()));
    let effective_skip = model
        .layers
        .iter()
        .any(|l| l.moe.as_ref().is_some_and(|m| m.skip_bias.is_some()));
    let effective_eda = model
        .layers
        .iter()
        .any(|l| l.moe.as_ref().is_some_and(|m| m.eda_router.is_some()));
    let has_moe = model.layers.iter().any(|l| l.moe.is_some());
    if has_moe {
        if config.use_packed_moe_experts != effective_packed {
            // Only possible if the loader silently ignored the flag.
            tracing::warn!(
                event = "eval_ablation_flag_mismatch",
                flag = "use_packed_moe_experts",
                config = config.use_packed_moe_experts,
                effective = effective_packed,
                "loaded model disagrees with checkpoint config"
            );
        }
    }
    AblationFlags {
        use_packed_moe_experts: config.use_packed_moe_experts,
        moe_skip_expert: config.moe_skip_expert,
        moe_skip_bias: config.moe_skip_bias,
        use_eda_router: config.use_eda_router,
        eda_router_hidden: config.eda_router_hidden,
        eda_router_state_dim: config.eda_router_state_dim,
        router_states_scale: config.router_states_scale,
        visits: model.visits,
        kv_sharing: match model.kv_sharing {
            crate::model::cpu_block_attn_res::KvSharing::PerVisit => "per_visit".to_string(),
            crate::model::cpu_block_attn_res::KvSharing::FirstVisitShared => {
                "first_visit_shared".to_string()
            }
        },
        effective_packed_moe_experts: effective_packed,
        effective_moe_skip_expert: effective_skip,
        effective_eda_router: effective_eda,
    }
}

fn load_token_ids(
    options: &EvalOptions,
    tok: &EvalTokenizer,
) -> anyhow::Result<(Vec<u32>, String)> {
    // Empty files are refused before format handling: a zero-byte file is not
    // "zero tokens", it is missing data.
    let meta = std::fs::metadata(&options.data).map_err(|e| {
        anyhow::anyhow!(
            "eval_corpus_read_failed: cannot stat {}: {e}",
            options.data.display()
        )
    })?;
    if meta.len() == 0 {
        return Err(anyhow::anyhow!(
            "eval_corpus_empty: {} is empty",
            options.data.display()
        ));
    }

    let format = options
        .data_format
        .resolve(&options.data)
        .map_err(|e| anyhow::anyhow!("eval_data_format: {e}"))?;
    if format == DataFormat::Tokens {
        let bytes = std::fs::read(&options.data).map_err(|e| {
            anyhow::anyhow!(
                "eval_corpus_read_failed: cannot read {}: {e}",
                options.data.display()
            )
        })?;
        if bytes.len() % 2 != 0 {
            return Err(anyhow::anyhow!(
                "eval_token_shard_invalid: {} has odd byte length {}; expected u16 LE ids",
                options.data.display(),
                bytes.len()
            ));
        }
        let ids: Vec<u32> = bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]) as u32)
            .collect();
        for &id in &ids {
            if id as usize >= tok.vocab_size {
                return Err(anyhow::anyhow!(
                    "eval_unknown_token: token shard id {id} is outside tokenizer vocab_size {}",
                    tok.vocab_size
                ));
            }
        }
        return Ok((ids, "tokens".to_string()));
    }

    let mut ids: Vec<u32> = Vec::new();
    let mut examples = load_dataset_with(&options.data, format, &DatasetOptions::default())
        .map_err(|e| anyhow::anyhow!("eval_corpus_read_failed: {e}"))?;
    while let Some(example) = examples.next() {
        let example = example.map_err(|e| anyhow::anyhow!("eval_corpus_read_failed: {e}"))?;
        let rendered = example.render(options.chat_template);
        let mut text = rendered;
        text.push('\n');
        ids.extend(tok.encode(&text)?);
    }
    Ok((ids, format.as_str().to_string()))
}

/// Reset EDA carried state before a chunk so chunk scoring is deterministic
/// and independent of the previous chunk. This touches state only, not math.
fn reset_eda_state(model: &crate::model::cpu_block_attn_res::CpuBlockAttnResModel) {
    for layer in &model.layers {
        if let Some(moe) = &layer.moe {
            if let Some(router) = &moe.eda_router {
                router.lock().unwrap().reset_state();
            }
        }
    }
}

fn row_nll(logits: &[f32], target: usize, vocab: usize) -> anyhow::Result<f64> {
    if logits.len() != vocab || target >= vocab {
        return Err(anyhow::anyhow!(
            "eval_shape_error: logits row has {} values, target={target}, vocab={vocab}",
            logits.len()
        ));
    }
    let mut max_logit = f32::NEG_INFINITY;
    for &l in logits {
        if !l.is_finite() {
            return Err(anyhow::anyhow!(
                "eval_non_finite_logits: model produced a non-finite logit"
            ));
        }
        if l > max_logit {
            max_logit = l;
        }
    }
    if !max_logit.is_finite() {
        return Err(anyhow::anyhow!(
            "eval_non_finite_logits: model produced no finite logit"
        ));
    }
    let mut sum_exp = 0.0f64;
    for &l in logits {
        sum_exp += ((l - max_logit) as f64).exp();
    }
    let logsumexp = max_logit as f64 + sum_exp.ln();
    Ok(logsumexp - logits[target] as f64)
}

/// Evaluate a native checkpoint on a held-out file.
pub fn evaluate_heldout(options: &EvalOptions) -> anyhow::Result<HeldoutEvalReport> {
    if options.seq_len < 2 {
        return Err(anyhow::anyhow!(
            "eval_invalid_seq_len: seq_len must be >= 2, got {}",
            options.seq_len
        ));
    }
    let stride = options.stride.unwrap_or(options.seq_len - 1);
    if stride == 0 || stride > options.seq_len {
        return Err(anyhow::anyhow!(
            "eval_invalid_stride: stride must be in 1..={}, got {stride}",
            options.seq_len
        ));
    }
    if options.device != "cpu" && options.device != "gpu" {
        return Err(anyhow::anyhow!(
            "eval_device_unknown: expected `cpu` or `gpu`, got {:?}",
            options.device
        ));
    }

    let prefix = checkpoint_prefix(&options.checkpoint);
    let prefix_str = prefix.to_string_lossy().to_string();
    let config = parse_config(&prefix)
        .map_err(|e| anyhow::anyhow!("eval_checkpoint_config_invalid: {e}"))?;

    // Fail closed on tokenizer/config/checkpoint mismatch before loading weights
    // or scoring anything.
    let validation =
        validate_tokenizer(&options.tokenizer, &prefix, None).map_err(anyhow::Error::new)?;
    let tok = EvalTokenizer::load(&options.tokenizer)?;
    if tok.vocab_size != config.vocab_size || validation.vocab_size != config.vocab_size {
        return Err(anyhow::anyhow!(
            "tokenizer_vocab_mismatch: tokenizer vocab_size={}, checkpoint config vocab_size={}",
            tok.vocab_size,
            config.vocab_size
        ));
    }

    let (tokens, data_format) = load_token_ids(options, &tok)?;
    if tokens.is_empty() {
        return Err(anyhow::anyhow!(
            "eval_corpus_empty: {} produced zero tokens",
            options.data.display()
        ));
    }
    if tokens.len() < options.seq_len + 1 {
        return Err(anyhow::anyhow!(
            "eval_corpus_too_short: {} tokenized to {} token(s), need at least seq_len+1 = {} (seq_len={})",
            options.data.display(),
            tokens.len(),
            options.seq_len + 1,
            options.seq_len
        ));
    }
    for &id in &tokens {
        if id as usize >= config.vocab_size {
            return Err(anyhow::anyhow!(
                "eval_unknown_token: token id {id} is outside checkpoint vocab_size {}",
                config.vocab_size
            ));
        }
    }

    let model = checkpoint::load_model(&prefix_str)
        .map_err(|e| anyhow::anyhow!("eval_checkpoint_load_failed: {e}"))?;
    let flags = ablation_flags(&config, &model);

    let mut gpu_accel: Option<crate::model::gpu_forward::GpuMatmulAccelerator> = None;
    let mut gpu_dispatch: Option<crate::device::DispatchPlan> = None;
    if options.device == "gpu" {
        let any_ablation = flags.effective_packed_moe_experts
            || flags.effective_moe_skip_expert
            || flags.effective_eda_router;
        if any_ablation {
            return Err(anyhow::anyhow!(
                "eval_device_unsupported: `--device gpu` does not implement the active MoE ablation flags ({:?}); use `--device cpu`",
                flags.active()
            ));
        }
        let accel = crate::model::gpu_forward::GpuMatmulAccelerator::new()
            .map_err(|e| anyhow::anyhow!("eval_device_unavailable: GPU init failed: {e}"))?;
        let first = model.layers.first();
        let dispatch = crate::device::DispatchPlan::new(
            accel.profile(),
            0,
            accel.estimated_vram_bytes(),
            accel.max_buffer_bytes(),
            model.hidden_dim as u64,
            first.map_or(8, |l| l.num_heads as u64),
            first.map_or(64, |l| l.head_dim as u64),
            first.map_or((4 * model.hidden_dim) as u64, |l| l.intermediate_dim as u64),
            model.vocab_size as u64,
            options.seq_len as u64,
            first.map_or(1, |l| l.num_kv_heads as u64),
        );
        gpu_dispatch = Some(dispatch);
        gpu_accel = Some(accel);
    }

    let mut total_nll = 0.0f64;
    let mut tokens_scored = 0usize;
    let mut chunks = 0usize;
    let mut last_scored: Option<usize> = None;
    let started = Instant::now();

    let mut start = 0usize;
    while start + 1 < tokens.len() {
        let end = (start + options.seq_len).min(tokens.len());
        if end - start < 2 {
            break;
        }
        let chunk = &tokens[start..end];
        reset_eda_state(&model);
        let logits =
            if let (Some(gpu), Some(dispatch)) = (gpu_accel.as_ref(), gpu_dispatch.as_ref()) {
                model.forward_gpu(chunk, gpu, dispatch)
            } else {
                model.forward(chunk)
            };
        let vocab = model.vocab_size;
        if logits.len() != chunk.len() * vocab {
            return Err(anyhow::anyhow!(
                "eval_shape_error: forward returned {} logits for {} tokens × vocab {}",
                logits.len(),
                chunk.len(),
                vocab
            ));
        }
        chunks += 1;
        // Row i predicts the token after chunk[i], i.e. absolute target start+i+1.
        for i in 0..chunk.len() - 1 {
            let target_pos = start + i + 1;
            if last_scored.is_some_and(|prev| target_pos <= prev) {
                continue;
            }
            let target = tokens[target_pos] as usize;
            let row = &logits[i * vocab..(i + 1) * vocab];
            let nll = row_nll(row, target, vocab)?;
            if !nll.is_finite() {
                return Err(anyhow::anyhow!(
                    "eval_non_finite_loss: NLL is not finite at target position {target_pos}"
                ));
            }
            total_nll += nll;
            tokens_scored += 1;
            last_scored = Some(target_pos);
        }
        if end == tokens.len() {
            break;
        }
        start += stride;
    }
    let elapsed = started.elapsed().as_secs_f64();
    let elapsed_ms = elapsed * 1000.0;
    if tokens_scored == 0 {
        return Err(anyhow::anyhow!(
            "eval_no_tokens_scored: {} tokens produced no next-token target with seq_len={}, stride={stride}",
            tokens.len(),
            options.seq_len
        ));
    }
    let mean_nll = total_nll / tokens_scored as f64;
    let perplexity = if mean_nll.is_finite() && mean_nll < 700.0 {
        mean_nll.exp()
    } else {
        f64::INFINITY
    };
    let tokens_per_sec = if elapsed > 0.0 {
        tokens_scored as f64 / elapsed
    } else {
        0.0
    };

    Ok(HeldoutEvalReport {
        checkpoint: prefix.display().to_string(),
        tokenizer: validation.tokenizer.display().to_string(),
        tokenizer_sha256: validation.tokenizer_sha256,
        tokenizer_vocab_size: tok.vocab_size,
        data: options.data.display().to_string(),
        data_format,
        chat_template: options.chat_template.as_str().to_string(),
        device: options.device.clone(),
        seq_len: options.seq_len,
        stride,
        tokens_total: tokens.len(),
        tokens_scored,
        chunks,
        mean_nll,
        perplexity,
        elapsed_ms,
        tokens_per_sec,
        ablation_flags: flags.clone(),
        active_flags: flags.active(),
    })
}

/// Convenience wrapper used by tests and callers that already have options.
pub fn evaluate_heldout_summary(options: &EvalOptions) -> anyhow::Result<serde_json::Value> {
    let report = evaluate_heldout(options)?;
    Ok(serde_json::to_value(report)?)
}

/// Keep the map type in this module's public surface deterministic for callers
/// that extend the report in tests.
pub fn special_token_map() -> BTreeMap<String, u32> {
    crate::tokenizer::SPECIAL_TOKENS
        .iter()
        .enumerate()
        .map(|(i, token)| ((*token).to_string(), i as u32))
        .collect()
}
