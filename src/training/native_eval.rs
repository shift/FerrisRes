//! Held-out evaluation for an `FRTRAIN1` checkpoint on the native forward.
//!
//! `ferrisres evaluate` scores Gemma presets, and `eval-results` records a
//! score; neither could evaluate a checkpoint this repository trains. This
//! module is the missing path: it loads a checkpoint’s stored `F32Config`, runs
//! the **same GPU graph the trainer uses** (RiRoPE reindexing, MTP module,
//! looped visits and routed MoE intact), and reports mean cross-entropy and
//! perplexity over the first N windows of a packed token shard.
//!
//! The model build mirrors `gpu_train_loop::run`’s resume branch exactly:
//! `load_checkpoint`, the world-size and precision checks, the stored-config
//! check, `GpuModel::from_f32_model_with_precision`, and visit checkpointing for
//! long sequences. The window loop is shared with training validation through
//! `gpu_train_loop::validation_window_losses`, so there is one definition of
//! the forward pass under test.
//!
//! Determinism: windows are always the first `windows` windows in token order,
//! never sampled, so two runs on one checkpoint and shard score the same
//! examples and produce the same cross-entropy.

use std::path::PathBuf;
use std::sync::Arc;

use crate::compute::pipeline::WgpuCompute;
use crate::error::{FerrisResError, Result};
use crate::multi_gpu::check_resume_world_size;
use crate::training::f32_trainer::{F32BlockConfig, F32Config, F32Model};
use crate::training::gpu_train_loop::{configure_visit_checkpointing, validation_window_losses};
use crate::training::gpu_trainer::GpuModel;
use crate::training::rirope::RopeReindexSpec;
use crate::training::ternary::{Precision, TernaryConfig};
use crate::training::train_loop::load_checkpoint;
use crate::training::validation::{read_packed_tokens, ValidationData};

/// What `eval-native` was asked to evaluate.
#[derive(Debug, Clone)]
pub struct NativeEvalOptions {
    /// `FRTRAIN1` checkpoint written by `train`.
    pub checkpoint: PathBuf,
    /// Packed little-endian `u16` token shard.
    pub data: PathBuf,
    /// Only `tokens` is supported; any other format is refused by name.
    pub data_format: String,
    /// Window length. Must not exceed the checkpoint’s stored `max_seq`.
    pub seq_len: usize,
    /// Maximum windows to score, in token order from the shard start.
    pub windows: usize,
    /// `gpu` only: the exact training forward is the GPU graph.
    pub device: String,
    /// Assert the checkpoint precision. `None` uses the stored precision.
    pub precision: Option<Precision>,
    /// Ternary weight group size. Not stored in the checkpoint header; the
    /// trainer’s default is 64.
    pub ternary_group_size: usize,
    /// Optional assertion: the checkpoint must carry MTP with this weight.
    /// `None` accepts whatever the checkpoint stores. Tests use this to prove
    /// the feature contract is enforced rather than silently ignored.
    pub expect_mtp_loss_weight: Option<f32>,
    /// Optional assertion: the checkpoint must carry exactly this RiRoPE spec.
    pub expect_rirope: Option<RopeReindexSpec>,
}

impl NativeEvalOptions {
    /// Options for a native evaluation with the training defaults.
    pub fn new(checkpoint: impl Into<PathBuf>, data: impl Into<PathBuf>, seq_len: usize) -> Self {
        Self {
            checkpoint: checkpoint.into(),
            data: data.into(),
            data_format: "tokens".to_string(),
            seq_len,
            windows: 64,
            device: "gpu".to_string(),
            precision: None,
            ternary_group_size: 64,
            expect_mtp_loss_weight: None,
            expect_rirope: None,
        }
    }
}

/// What one native evaluation measured.
#[derive(Debug, Clone)]
pub struct NativeEvalReport {
    pub checkpoint: PathBuf,
    pub data: PathBuf,
    pub step: u64,
    pub precision: Precision,
    pub adapter: String,
    pub config: F32Config,
    pub mtp_loss_weight: Option<f32>,
    pub rirope: Option<RopeReindexSpec>,
    pub seq_len: usize,
    pub windows: usize,
    /// Input tokens scored (`windows * seq_len`).
    pub tokens_evaluated: usize,
    pub mean_ce: f32,
    pub perplexity: f32,
    pub min_ce: f32,
    pub max_ce: f32,
    pub per_window_ce: Vec<f32>,
}

impl NativeEvalReport {
    /// Cross-entropy for one window, in shard order.
    pub fn per_window_ce(&self) -> &[f32] {
        &self.per_window_ce
    }
}

/// Evaluate `options` and return the measured cross-entropy.
///
/// Every refusal happens before a device is created or a byte of the shard is
/// read for scoring, so a rejected invocation does no GPU work.
pub async fn evaluate(options: &NativeEvalOptions) -> Result<NativeEvalReport> {
    validate_options(options)?;

    let (model, _adam, step, checkpoint_precision, _seed, world_size) =
        load_checkpoint(&options.checkpoint)?;

    // A multi-rank checkpoint holds rank-local weights; evaluating it as one
    // model would score a fraction of the run under the name of the whole.
    check_resume_world_size(world_size, 1).map_err(|error| {
        FerrisResError::Shape(format!(
            "checkpoint {} was written by a world_size={} run; eval-native evaluates one \
             complete model, so it refuses a sharded checkpoint ({})",
            options.checkpoint.display(),
            world_size,
            error
        ))
    })?;

    let precision = options.precision.unwrap_or(checkpoint_precision);
    if precision != checkpoint_precision {
        return Err(FerrisResError::PrecisionMismatch(format!(
            "checkpoint {} was trained with --precision {} but this evaluation requests {}; \
             refusing to mix precisions",
            options.checkpoint.display(),
            checkpoint_precision.as_str(),
            precision.as_str()
        )));
    }
    if model.block_config != F32BlockConfig::plain() {
        return Err(FerrisResError::Unsupported(format!(
            "checkpoint {} uses block boundaries; the native evaluation graph is plain-only",
            options.checkpoint.display()
        )));
    }
    GpuModel::ensure_supported_attention(&model.config)?;
    if options.seq_len > model.config.max_seq {
        return Err(FerrisResError::Shape(format!(
            "--seq-len {} exceeds checkpoint {}'s stored max_seq {}; build the checkpoint for a \
             longer context or pass a smaller --seq-len",
            options.seq_len,
            options.checkpoint.display(),
            model.config.max_seq
        )));
    }
    if model.mtp.is_some() && precision != Precision::F32 {
        return Err(FerrisResError::Unsupported(format!(
            "checkpoint {} contains an MTP module, which currently requires f32 (this \
             evaluation uses {})",
            options.checkpoint.display(),
            precision.as_str()
        )));
    }
    ensure_expected_features(options, &model)?;

    // Reading and validating the shard is cheap and CPU-only. Doing it before
    // the device is created means a bad shard never costs an adapter upload.
    let tokens = read_packed_tokens(&options.data, model.config.vocab)?;
    let data = ValidationData::new(tokens, options.windows);
    data.validate(options.seq_len, model.config.vocab)?;

    let compute = WgpuCompute::new()
        .await
        .map_err(|e| FerrisResError::Device(format!("GPU device for --device gpu: {}", e)))?;
    compute.ensure_logits_fit(options.seq_len, model.config.vocab)?;
    let info = compute.adapter_info();
    let adapter = format!("{} ({:?})", info.name, info.backend);
    let device = Arc::new(compute.device().clone());
    let queue = Arc::new(compute.queue().clone());
    let ternary_config = TernaryConfig::with_group_size(options.ternary_group_size);
    ternary_config.validate().map_err(FerrisResError::Shape)?;

    let mut gpu =
        GpuModel::from_f32_model_with_precision(device, queue, &model, precision, ternary_config)?;
    configure_visit_checkpointing(&mut gpu, options.seq_len, model.config.visits);

    let per_window_ce = validation_window_losses(&mut gpu, &data, options.seq_len, step)?;
    let mean_ce = per_window_ce.iter().sum::<f32>() / per_window_ce.len() as f32;
    let min_ce = per_window_ce.iter().copied().fold(f32::INFINITY, f32::min);
    let max_ce = per_window_ce
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let perplexity = mean_ce.exp();

    Ok(NativeEvalReport {
        checkpoint: options.checkpoint.clone(),
        data: options.data.clone(),
        step,
        precision,
        adapter,
        config: model.config,
        mtp_loss_weight: model.mtp.as_ref().map(|mtp| mtp.loss_weight),
        rirope: model.rope_reindex,
        seq_len: options.seq_len,
        windows: per_window_ce.len(),
        tokens_evaluated: per_window_ce.len() * options.seq_len,
        mean_ce,
        perplexity,
        min_ce,
        max_ce,
        per_window_ce,
    })
}

/// Refuse inputs this command cannot honour, before any I/O beyond `stat`.
fn validate_options(options: &NativeEvalOptions) -> Result<()> {
    if options.device != "gpu" {
        return Err(FerrisResError::Unsupported(format!(
            "eval-native runs the native training forward on the GPU graph; --device {} is not \
             implemented (use --device gpu)",
            options.device
        )));
    }
    if options.data_format != "tokens" {
        return Err(FerrisResError::Unsupported(format!(
            "--data-format {} is not supported by eval-native; pass a packed u16 LE shard with \
             --data-format tokens",
            options.data_format
        )));
    }
    if options.seq_len == 0 {
        return Err(FerrisResError::Shape(
            "--seq-len must be greater than zero".to_string(),
        ));
    }
    if options.windows == 0 {
        return Err(FerrisResError::Shape(
            "--windows must be greater than zero".to_string(),
        ));
    }
    Ok(())
}

/// Refuse an evaluation whose requested architecture features the checkpoint
/// cannot supply. The checkpoint is the source of truth; these assertions only
/// catch a caller that believes it is evaluating a different model.
fn ensure_expected_features(options: &NativeEvalOptions, model: &F32Model) -> Result<()> {
    match (model.mtp.as_ref(), options.expect_mtp_loss_weight) {
        (None, Some(weight)) => {
            return Err(FerrisResError::Unsupported(format!(
                "checkpoint {} has no MTP module but this evaluation expects \
                 --mtp-loss-weight {}; evaluate the checkpoint as stored or train MTP from the \
                 first step",
                options.checkpoint.display(),
                weight
            )));
        }
        (Some(mtp), Some(weight)) if mtp.loss_weight != weight => {
            return Err(FerrisResError::Unsupported(format!(
                "checkpoint {} stores MTP loss weight {} but this evaluation expects {}; \
                 refusing to report a score for a different objective",
                options.checkpoint.display(),
                mtp.loss_weight,
                weight
            )));
        }
        _ => {}
    }
    match (model.rope_reindex, options.expect_rirope) {
        (None, Some(spec)) => {
            return Err(FerrisResError::Unsupported(format!(
                "checkpoint {} has no RiRoPE spec but this evaluation expects {:?}; evaluate the \
                 checkpoint as stored or train RiRoPE from the first step",
                options.checkpoint.display(),
                spec
            )));
        }
        (Some(actual), Some(expected)) if actual != expected => {
            return Err(FerrisResError::Unsupported(format!(
                "checkpoint {} stores RiRoPE {:?} but this evaluation expects {:?}; refusing to \
                 report a score for a different position geometry",
                options.checkpoint.display(),
                actual,
                expected
            )));
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::f32_trainer::Adam;
    use crate::training::train_loop::save_checkpoint;
    use std::path::Path;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ferrisres-native-eval-{}-{}",
            std::process::id(),
            name
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn tiny_config() -> F32Config {
        F32Config {
            hidden: 16,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate: 32,
            vocab: 32,
            max_seq: 64,
            rope_theta: 10_000.0,
            eps: 1e-5,
            visits: 1,
            experts: 1,
            tie_embeddings: true,
            attention: crate::model::linear_attention::AttentionPattern::Full,
        }
    }

    fn write_tokens(path: &Path, ids: &[u16]) {
        let mut bytes = Vec::with_capacity(ids.len() * 2);
        for id in ids {
            bytes.extend_from_slice(&id.to_le_bytes());
        }
        std::fs::write(path, bytes).unwrap();
    }

    /// Save a tiny random f32 checkpoint at `step` and return its path.
    fn save_tiny_checkpoint(dir: &Path, name: &str, step: u64) -> PathBuf {
        let model = F32Model::new_random(tiny_config(), 1234);
        let adam = Adam::new(&model);
        let path = dir.join(name);
        save_checkpoint(
            &path,
            &model,
            &adam,
            step,
            1.0,
            Precision::F32,
            1234,
            1,
            false,
            false,
        )
        .unwrap();
        path
    }

    fn token_shard(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        // 4 complete seq=8 windows plus one spare token, all in vocab.
        let ids: Vec<u16> = (0..33).map(|i| (i % 32) as u16).collect();
        write_tokens(&path, &ids);
        path
    }

    fn options(checkpoint: PathBuf, data: PathBuf) -> NativeEvalOptions {
        NativeEvalOptions {
            checkpoint,
            data,
            data_format: "tokens".to_string(),
            seq_len: 8,
            windows: 2,
            device: "gpu".to_string(),
            precision: None,
            ternary_group_size: 64,
            expect_mtp_loss_weight: None,
            expect_rirope: None,
        }
    }

    // The software adapter is selected by the environment CI already uses.
    // `FERRISRES_ALLOW_SOFTWARE=1` is set in the command line; without an
    // adapter the test is skipped rather than reported as a model failure.
    #[tokio::test]
    async fn native_eval_scores_a_tiny_checkpoint_with_finite_ce() {
        let dir = scratch("finite");
        let checkpoint = save_tiny_checkpoint(&dir, "tiny.bin", 7);
        let data = token_shard(&dir, "tokens.bin");

        std::env::set_var("FERRISRES_ALLOW_SOFTWARE", "1");
        let report = match evaluate(&options(checkpoint.clone(), data.clone())).await {
            Ok(report) => report,
            Err(FerrisResError::Device(message)) => {
                eprintln!("skipping native eval test: no GPU adapter ({message})");
                return;
            }
            Err(error) => panic!("eval-native failed: {error}"),
        };

        assert_eq!(report.step, 7);
        assert_eq!(report.precision, Precision::F32);
        assert_eq!(report.windows, 2);
        assert_eq!(report.tokens_evaluated, 16);
        assert!(report.mean_ce.is_finite() && report.mean_ce > 0.0);
        assert!(report.perplexity.is_finite() && report.perplexity > 1.0);
        assert!(report.min_ce <= report.mean_ce);
        assert!(report.max_ce >= report.mean_ce);
        // Random weights on a 32-token vocabulary are near uniform, so the
        // cross-entropy is close to ln(32) = 3.47. The tolerance is wide: the
        // point is to catch a wrong reduction (sum, wrong row count) or a
        // forward that produces a constant.
        let uniform = (report.config.vocab as f32).ln();
        assert!(
            (report.mean_ce - uniform).abs() < 1.5,
            "random-weight CE {} is not near ln(vocab) {}",
            report.mean_ce,
            uniform
        );
        assert!(report.mtp_loss_weight.is_none());
        assert!(report.rirope.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn native_eval_is_identical_across_two_runs() {
        let dir = scratch("deterministic");
        let checkpoint = save_tiny_checkpoint(&dir, "tiny.bin", 3);
        let data = token_shard(&dir, "tokens.bin");

        std::env::set_var("FERRISRES_ALLOW_SOFTWARE", "1");
        let first = match evaluate(&options(checkpoint.clone(), data.clone())).await {
            Ok(report) => report,
            Err(FerrisResError::Device(message)) => {
                eprintln!("skipping native eval test: no GPU adapter ({message})");
                return;
            }
            Err(error) => panic!("first eval-native run failed: {error}"),
        };
        let second = evaluate(&options(checkpoint, data))
            .await
            .expect("second eval-native run");
        assert_eq!(first.mean_ce.to_bits(), second.mean_ce.to_bits());
        assert_eq!(first.per_window_ce, second.per_window_ce);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn a_precision_other_than_the_checkpoint_is_refused() {
        let dir = scratch("precision");
        let checkpoint = save_tiny_checkpoint(&dir, "tiny.bin", 1);
        let data = token_shard(&dir, "tokens.bin");
        let mut opts = options(checkpoint, data);
        opts.precision = Some(Precision::Ternary);

        let error = evaluate(&opts)
            .await
            .expect_err("precision must be refused");
        assert!(matches!(error, FerrisResError::PrecisionMismatch(_)));
        assert!(error.to_string().contains("f32"));
        assert!(error.to_string().contains("ternary"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn a_seq_len_beyond_the_checkpoint_context_is_refused() {
        let dir = scratch("seq-len");
        let checkpoint = save_tiny_checkpoint(&dir, "tiny.bin", 1);
        let data = token_shard(&dir, "tokens.bin");
        let mut opts = options(checkpoint, data);
        opts.seq_len = 128;

        let error = evaluate(&opts).await.expect_err("seq-len must be refused");
        assert!(matches!(error, FerrisResError::Shape(_)));
        assert!(error.to_string().contains("max_seq 64"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn a_checkpoint_without_the_expected_features_is_refused() {
        let dir = scratch("features");
        let checkpoint = save_tiny_checkpoint(&dir, "tiny.bin", 1);
        let data = token_shard(&dir, "tokens.bin");

        let mut with_mtp = options(checkpoint.clone(), data.clone());
        with_mtp.expect_mtp_loss_weight = Some(0.1);
        let error = evaluate(&with_mtp)
            .await
            .expect_err("missing MTP must be refused");
        assert!(matches!(error, FerrisResError::Unsupported(_)));
        assert!(error.to_string().contains("no MTP module"));

        let mut with_rirope = options(checkpoint, data);
        with_rirope.expect_rirope = Some(RopeReindexSpec {
            kind: crate::training::rirope::ReindexKind::BlockLocal,
            block_size: 16,
            anchor_stride: None,
        });
        let error = evaluate(&with_rirope)
            .await
            .expect_err("missing RiRoPE must be refused");
        assert!(matches!(error, FerrisResError::Unsupported(_)));
        assert!(error.to_string().contains("no RiRoPE spec"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn an_mtp_checkpoint_at_a_non_f32_precision_is_refused() {
        let dir = scratch("mtp-precision");
        let mut model = F32Model::new_random(tiny_config(), 9);
        model.set_mtp(0.2, 11);
        let adam = Adam::new(&model);
        let checkpoint = dir.join("mtp-bf16.bin");
        // The writer accepts this; training would not produce it, which is
        // exactly why the reader must refuse it rather than evaluate MTP on a
        // graph that cannot run it.
        save_checkpoint(
            &checkpoint,
            &model,
            &adam,
            1,
            1.0,
            Precision::Bf16,
            9,
            1,
            false,
            false,
        )
        .unwrap();
        let data = token_shard(&dir, "tokens.bin");

        let error = evaluate(&options(checkpoint, data))
            .await
            .expect_err("MTP at bf16 must be refused");
        assert!(matches!(error, FerrisResError::Unsupported(_)));
        assert!(error.to_string().contains("MTP"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn a_sharded_checkpoint_is_refused() {
        let dir = scratch("world");
        let model = F32Model::new_random(tiny_config(), 5);
        let adam = Adam::new(&model);
        let checkpoint = dir.join("world2.bin");
        save_checkpoint(
            &checkpoint,
            &model,
            &adam,
            1,
            1.0,
            Precision::F32,
            5,
            2,
            false,
            false,
        )
        .unwrap();
        let data = token_shard(&dir, "tokens.bin");

        let error = evaluate(&options(checkpoint, data))
            .await
            .expect_err("world_size=2 must be refused");
        assert!(matches!(error, FerrisResError::Shape(_)));
        assert!(error.to_string().contains("world_size=2"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn a_short_shard_is_refused_with_the_window_count() {
        let dir = scratch("short");
        let checkpoint = save_tiny_checkpoint(&dir, "tiny.bin", 1);
        let data = dir.join("tiny.bin.tokens");
        write_tokens(&data, &[1, 2, 3]);
        let error = evaluate(&options(checkpoint, data))
            .await
            .expect_err("short shard must be refused");
        assert!(matches!(error, FerrisResError::Shape(_)));
        assert!(error.to_string().contains("one 8 token window"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
