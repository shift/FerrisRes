//! Real training loop over the f32 reference model.
//!
//! [`crate::training::f32_trainer`] owns the maths (forward, hand-written
//! backward, Adam) but deliberately knows nothing about files or the CLI.
//! This module is the thin policy layer between them: next-token windows,
//! gradient accumulation, checkpointing and resume.
//!
//! The forward pass has no batch axis, so `batch_size` means "windows whose
//! gradients are averaged into one Adam step". Training is deterministic for a
//! fixed seed and a fixed token stream: [`super::sampler::WindowSampler`] walks
//! a seeded per-epoch permutation and advances by `batch_size` *new* windows
//! per step, so consecutive steps never overlap. The sampler seed is stored in
//! the checkpoint so a resume continues the same permutation.
//!
//! Block AttnRes boundaries are not used here. `F32BlockConfig::plain()` keeps
//! the path identical to the verified reference trainer; the block+LoRA path
//! has a separate open gradient defect.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::error::{FerrisResError, Result};

use super::checkpoint::{
    ensure_finite_checkpoint, ensure_finite_loss, ensure_finite_state, ensure_step_finite,
};
use super::f32_trainer::{Adam, F32BlockConfig, F32Config, F32Model, Gradients};
use super::sampler::WindowSampler;
use super::ternary::{self, Precision, TernaryConfig, TernaryTensor};
use super::validation::{write_loss_csv, LossRow, ValidationData};
use crate::model::halting::HaltingConfig;

/// Everything the loop needs that is not the token stream itself.
#[derive(Debug, Clone)]
pub struct TrainOptions {
    pub config: F32Config,
    /// Loop only this layer range, e.g. `(2, 6)`, `config.visits` times;
    /// layers outside the range run once. `None` (the default) loops the whole
    /// stack (the historical behaviour). The scope is stored in the checkpoint
    /// and must match on resume. CPU trainer only.
    pub loop_range: Option<(usize, usize)>,
    /// Per-visit loop schedule (U-Loop style, arXiv 2612.41726): segments
    /// `(start, end, Option<visits>)`; a segment with `None` visits runs
    /// `config.visits` times. Adjacent segments with different counts give
    /// the looped span a contracting/expanding schedule. Mutually exclusive
    /// with `loop_range`; stored in the checkpoint and must match on resume.
    pub loop_schedule: Option<Vec<(usize, usize, Option<usize>)>>,
    /// Window length in tokens. One step predicts `tokens[i + 1]` from
    /// `tokens[..=i]` inside the window.
    pub seq_len: usize,
    /// Windows averaged into a single Adam step.
    pub batch_size: usize,
    /// Epochs to run *from the resume point*. One epoch is one pass over the
    /// corpus: `ceil(windows_per_epoch / batch_size)` optimizer steps, because
    /// one step consumes `batch_size` windows.
    pub epochs: u32,
    /// Explicit token target for this run, over the resume point. When set it
    /// takes precedence over `epochs` and computes
    /// `ceil(tokens / (batch_size * seq_len))` optimizer steps. This is the
    /// knob unattended runs should use: `steps` is otherwise a function of the
    /// corpus size, which made a 5M-token job schedule four epochs of a 205M
    /// token shard.
    pub tokens: Option<u64>,
    /// Held-out token windows evaluated every `val_every` optimizer steps.
    /// `None` means the run logs training loss only, which is how the
    /// 2.048M-token run missed that it had memorised the corpus.
    pub val_data: Option<ValidationData>,
    /// Steps between validation passes. The final step is always validated
    /// when validation data is present.
    pub val_every: u64,
    pub learning_rate: f32,
    pub seed: u64,
    /// Save a checkpoint every N optimizer steps. Zero disables periodic
    /// saves; the final checkpoint is always written.
    pub checkpoint_every: u64,
    /// Checkpoint path. Also the path written at the end of a run.
    pub output: PathBuf,
    /// Restore model and Adam state from this checkpoint before training.
    pub resume: Option<PathBuf>,
    /// Log one loss line every N steps. Zero logs only the first and last.
    pub log_every: u64,
    /// Precision the model is trained in. `F32` is the historical path.
    /// `Bf16`/`Ternary` keep a full-precision master and derive the forward
    /// weights, so gradients flow through the quantiser (STE).
    pub precision: Precision,
    /// Weights sharing one ternary scale (64 or 128). Unused for f32/bf16.
    pub ternary_group_size: usize,
    /// Refresh the shipping-precision forward copy every N optimizer steps.
    /// `1` reproduces the historical per-step refresh. Larger values let the
    /// quantised copy lag the f32 master; the STE master still receives every
    /// gradient. The final step always refreshes.
    pub ternary_refresh_every: u64,
    /// Ternary refresh path: quantise on the device (true, default) or read
    /// the master back and quantise on the host (false, the fallback).
    pub ternary_quantise_device: bool,
    /// RiRoPE (arXiv 2611.37952): block size for native block-local position
    /// reindexing during training. `None` (default) keeps absolute RoPE,
    /// bit-identical to before. Must be set before training starts: the
    /// model learns the reindexed phase geometry it will use at inference.
    pub rirope_block_size: Option<usize>,
    /// Anchor stride for block-local reindexing; `None` tiles blocks
    /// contiguously.
    pub rirope_anchor_stride: Option<usize>,
    /// Enable the native MTP module (DMTP, arXiv 2611.37561) with this
    /// auxiliary-loss weight. `None` (default) keeps the single-token head.
    /// Must be set before training starts: the module trains alongside the
    /// target model and cannot be added to a finished checkpoint. Only
    /// supported at `Precision::F32` and on fresh runs (no resume).
    pub mtp_loss_weight: Option<f32>,
    /// Coefficient of the MoE load-balance auxiliary loss
    /// `num_experts * sum_e(f_e * P_e)`, averaged over the routing sites in a
    /// forward pass. `0.0` (default) disables it and reproduces the historical
    /// path. GPU host-routing path only; the CPU trainer refuses it.
    pub moe_load_balance_weight: f32,
    /// Local-SGD rank and world size. `1/0` is the original single-process
    /// path. A world size above one requires `--device gpu`; the GPU loop owns
    /// sharding and the weight exchange.
    pub rank: usize,
    pub world_size: usize,
    /// Shared directory for whole-weight files. `None` means the run-id based
    /// default in [`crate::multi_gpu::default_exchange_dir`].
    pub exchange_dir: Option<PathBuf>,
    /// Optimizer steps between local-SGD weight averages. Zero disables
    /// averaging (and is refused when `world_size > 1`).
    pub average_every: u64,
    /// Deadline for one local-SGD weight-exchange barrier. `60 s` is the
    /// historical default; a rank that checkpoints inside the same step can
    /// outlast it, so the CLI can raise it without changing the default.
    pub exchange_timeout: Duration,
    /// Global L2 norm bound on the accumulated gradients before the optimizer
    /// step. `0.0` (the default) disables clipping and leaves the GPU step
    /// byte-for-byte unchanged. Only the GPU path consumes this today.
    pub grad_clip: f32,
    /// Per-step looped-depth sampling `(min, max)`: each optimizer step draws
    /// its visit count uniformly from `min..=max` instead of always applying
    /// `config.visits`. `None` (the default) keeps the fixed depth. Only the
    /// GPU path consumes this today; the CPU path refuses it by name.
    pub visit_sample: Option<(usize, usize)>,
    /// Store the latent master weights as bf16 in the checkpoint (M1.2).
    pub latent_bf16: bool,
    /// Store Adam m/v moments as 8-bit blockwise (M1.2).
    pub adam_int8: bool,
}

/// Deterministic per-step visit count for `--visit-sample-min/--visit-sample-max`.
///
/// Hashes `(seed, step)` into `min..=max` with a splitmix64-style finaliser,
/// so a resumed run samples the same depth sequence the original run did and
/// every local-SGD rank sees the same depth for a given step.
pub fn sample_visits(seed: u64, step: u64, min: usize, max: usize) -> usize {
    debug_assert!(min >= 1);
    debug_assert!(min <= max);
    if max <= min {
        return min;
    }
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ step.wrapping_add(0xA24B_AED4_963E_E407);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    min + (x as usize) % (max - min + 1)
}

/// What one invocation did. Enough for the CLI to report and for a test to
/// assert that learning happened without parsing logs.
#[derive(Debug, Clone)]
pub struct TrainReport {
    /// Mean loss of the first step, before its update.
    pub initial_loss: f32,
    /// Mean loss of the last step, before its update.
    pub final_loss: f32,
    /// Mean held-out NLL of the last validation pass, when validation ran.
    pub final_val_loss: Option<f32>,
    /// Optimizer steps run by this invocation.
    pub steps_run: u64,
    /// Window visits by this invocation (`steps_run * batch_size`).
    pub windows_seen: u64,
    /// Distinct global windows behind those visits, bounded by one epoch.
    pub unique_windows: u64,
    /// Tokens read by the forward passes, including replayed windows.
    pub token_passes: u64,
    /// Distinct training tokens the run actually covered.
    pub unique_tokens: u64,
    /// Step restored from the checkpoint (0 when training from scratch).
    pub resumed_from: u64,
    /// Step the run finished at.
    pub total_step: u64,
    /// Whether at least one parameter tensor changed.
    pub params_changed: bool,
    /// Exact scalar-parameter count of the trained architecture.
    pub parameter_count: usize,
    /// Path of the final checkpoint.
    pub checkpoint: PathBuf,
}

const CHECKPOINT_MAGIC: &[u8; 8] = b"FRTRAIN1";
/// Version 6 is the single-rank format and stays byte-for-byte unchanged for
/// models without adaptive halting. Version 7 appends the world size after the
/// sampler seed, and is written only by a run with more than one rank.
/// Version 8 appends the adaptive-halting configuration after the RiRoPE spec
/// (the head parameters ride in the normal tensor section); its header is only
/// written when the model has halting enabled.
/// Version 9 appends the latent/Adam storage dtypes.
const CHECKPOINT_VERSION: u32 = 9;
/// Version 10 appends the per-group loop scope (`loop_groups`). Written only
/// when the model declares loop groups; readers accept it and treat its
/// absence as "whole-stack `visits`".
const LOOP_GROUPS_VERSION: u32 = 10;
const ADAM_BETA1: f32 = 0.9;
const ADAM_BETA2: f32 = 0.999;
const ADAM_EPS: f32 = 1e-8;

/// Train `tokens` with the reference model and return the measured losses.
///
/// `tokens` must contain at least `seq_len + 1` values, and every value must
/// be a valid index into `options.config.vocab`.
pub fn run(options: &TrainOptions, tokens: &[u32]) -> Result<TrainReport> {
    validate(options, tokens)?;
    if options.moe_load_balance_weight > 0.0 {
        return Err(FerrisResError::Unsupported(
            "CPU training does not implement --moe-load-balance-weight; use --device gpu or pass 0.0"
                .to_string(),
        ));
    }
    let cfg = options.config;
    let ternary_config = TernaryConfig::with_group_size(options.ternary_group_size);
    ternary_config.validate().map_err(FerrisResError::Shape)?;

    let (mut model, mut adam, start_step, sampler_seed) = match &options.resume {
        Some(path) => {
            let (model, adam, step, checkpoint_precision, checkpoint_seed, checkpoint_world) =
                load_checkpoint(path)?;
            crate::multi_gpu::check_resume_world_size(checkpoint_world, options.world_size)
                .map_err(|err| FerrisResError::Shape(err.to_string()))?;
            ensure_precision(path, checkpoint_precision, options.precision)?;
            ensure_architecture(path, &model.config, &cfg)?;
            if model.config != cfg {
                return Err(FerrisResError::Shape(format!(
                    "checkpoint {} has config {:?} but the CLI flags build {:?}",
                    path.display(),
                    model.config,
                    cfg
                )));
            }
            if model.block_config != F32BlockConfig::plain() {
                return Err(FerrisResError::Unsupported(format!(
                    "checkpoint {} uses block boundaries; this trainer only resumes plain checkpoints",
                    path.display()
                )));
            }
            // Loop scope: the checkpoint is authoritative. A repeated
            // --loop-range must match what was stored; omitting it keeps the
            // stored scope. Changing the scope mid-run is refused by name.
            if let Some((start, end)) = options.loop_range {
                let stored = &model.loop_groups;
                let matches = stored.len() == 1
                    && stored[0].start == start
                    && stored[0].end == end
                    && stored[0].visits == cfg.visits;
                if !matches {
                    return Err(FerrisResError::Unsupported(format!(
                        "checkpoint {} stores loop scope {:?} but --loop-range {}..{} was given; \n                         resume with the stored scope or start a fresh run",
                        path.display(),
                        stored,
                        start,
                        end
                    )));
                }
            }
            if let Some(schedule) = &options.loop_schedule {
                let stored = &model.loop_groups;
                let groups = crate::model::cpu_block_attn_res::loop_groups_from_schedule(
                    schedule,
                    cfg.visits,
                    cfg.num_layers,
                )?;
                if *stored != groups {
                    return Err(FerrisResError::Unsupported(format!(
                        "checkpoint {} stores loop scope {:?} but --loop-schedule was given; \n                         resume with the stored scope or start a fresh run",
                        path.display(),
                        stored
                    )));
                }
            }
            ensure_checkpoint_features(path, &model, options)?;
            ensure_mtp_precision(path, &model, options.precision)?;
            tracing::info!(
                event = "resuming_checkpoint_step",
                "Resuming {} at step {}",
                path.display(),
                step
            );
            (model, adam, step, checkpoint_seed.unwrap_or(options.seed))
        }
        None => {
            let mut model = F32Model::new_random(cfg, options.seed);
            // Loop scope: a grouped scope loops only the given layer range.
            // Validated here so a bad range fails before the first step, and
            // stored in the checkpoint (version 10) so a resume keeps it.
            if let Some((start, end)) = options.loop_range {
                let group = crate::model::cpu_block_attn_res::LoopGroup {
                    start,
                    end,
                    visits: cfg.visits,
                    step_embedding: false,
                    exit: false,
                };
                crate::model::cpu_block_attn_res::validate_loop_groups(
                    std::slice::from_ref(&group),
                    cfg.num_layers,
                    cfg.visits,
                )?;
                model.loop_groups = vec![group];
            }
            if let Some(schedule) = &options.loop_schedule {
                model.loop_groups = crate::model::cpu_block_attn_res::loop_groups_from_schedule(
                    schedule,
                    cfg.visits,
                    cfg.num_layers,
                )?;
            }
            // RiRoPE: reindexing must be native, so the model learns the
            // compressed phase geometry it will use at inference
            // (arXiv 2611.37952). Inference-only reindexing of an
            // absolutely-trained model costs up to 21.2 RULER points at 256K.
            if let Some(block_size) = options.rirope_block_size {
                model.set_rope_reindex(Some(crate::training::rirope::RopeReindexSpec {
                    kind: crate::training::rirope::ReindexKind::BlockLocal,
                    block_size,
                    anchor_stride: options.rirope_anchor_stride,
                }));
            }
            // DMTP: the auxiliary head must exist before the first step so it
            // trains alongside the target model (arXiv 2611.37561).
            if let Some(weight) = options.mtp_loss_weight {
                model.set_mtp(weight, options.seed ^ 0x4D5450_5F48_4541);
            }
            let adam = Adam::new(&model);
            (model, adam, 0, options.seed)
        }
    };
    if options.resume.is_none()
        && options.mtp_loss_weight.is_some()
        && options.precision != Precision::F32
    {
        return Err(FerrisResError::Unsupported(
            "--mtp-loss-weight currently requires --precision f32".to_string(),
        ));
    }

    let windows_per_epoch = (tokens.len() - 1) / options.seq_len;
    if let Some(val) = &options.val_data {
        if options.val_every == 0 {
            return Err(FerrisResError::Shape(
                "--val-data needs --val-every > 0".to_string(),
            ));
        }
        val.validate(options.seq_len, cfg.vocab)?;
    }
    let sampler = WindowSampler::new(sampler_seed, windows_per_epoch, options.batch_size);
    let total_step = total_steps(start_step, windows_per_epoch, options)?;
    let before = params_fingerprint(&model);

    let mut initial_loss = f32::NAN;
    let mut final_loss = f32::NAN;
    let mut final_val_loss: Option<f32> = None;
    let mut loss_rows: Vec<LossRow> = Vec::new();
    // The shipping-precision copy is rebuilt from the master after every
    // optimizer step. f32 keeps no copy at all, so the historical path pays
    // nothing.
    let mut forward_model = if options.precision.is_transformed() {
        Some(precision_copy(&model, options.precision, ternary_config))
    } else {
        None
    };

    for step in (start_step + 1)..=total_step {
        let step_started = std::time::Instant::now();
        let mut ms_forward = 0.0f64;
        let mut ms_cross_entropy = 0.0f64;
        let mut ms_backward = 0.0f64;
        let mut ms_optimizer = 0.0f64;
        let mut ms_checkpoint = 0.0f64;
        let windows = sampler.windows_for_step(step);
        let mut grads = Gradients::zeros(&cfg);
        if model.mtp.is_some() {
            grads.init_mtp(cfg.hidden);
        }
        let mut step_loss = 0.0f32;
        // The master weights stay full precision; the forward/backward pass
        // runs on the shipping-precision copy. Gradients computed there are
        // applied to the master unchanged, which is the STE.
        let compute_model = forward_model.as_ref().unwrap_or(&model);
        let should_log =
            options.log_every > 0 && (step % options.log_every == 0 || step == total_step);
        let capture_norms = options.precision == Precision::Ternary;
        let mut layer_output_norms: Vec<f32> = Vec::new();

        for (b, &window) in windows.iter().enumerate() {
            let begin = window * options.seq_len;
            let input = &tokens[begin..begin + options.seq_len];

            let t = std::time::Instant::now();
            let (logits, cache) = compute_model.forward(input);
            ms_forward += t.elapsed().as_secs_f64() * 1e3;
            if capture_norms && b + 1 == options.batch_size {
                layer_output_norms = cache
                    .layers
                    .iter()
                    .map(|layer| ternary::l2_norm(&layer.x_out))
                    .collect();
            }
            let t = std::time::Instant::now();
            // `cross_entropy` shifts internally; a pre-shifted slice made the
            // gradient and the logged loss predict two tokens ahead.
            let (loss, d_logits) = F32Model::cross_entropy(&logits, input, cfg.vocab);
            ms_cross_entropy += t.elapsed().as_secs_f64() * 1e3;
            ensure_finite_loss(step, loss)?;
            step_loss += loss;
            let t = std::time::Instant::now();
            let gradients = if compute_model.mtp.is_some() {
                let (_aux_loss, d_mtp) =
                    compute_model.mtp_loss_and_dlogits(&cache, input, cfg.vocab);
                compute_model.backward_with_mtp(&cache, &d_logits, &d_mtp)
            } else {
                compute_model.backward(&cache, &d_logits)
            };
            ms_backward += t.elapsed().as_secs_f64() * 1e3;
            grads.accumulate(&gradients, 1.0 / options.batch_size as f32);
        }

        let mean_loss = step_loss / options.batch_size as f32;
        if step == start_step + 1 {
            initial_loss = mean_loss;
        }
        final_loss = mean_loss;

        let guard_stats: Vec<(usize, f32, f32)> = layer_output_norms
            .iter()
            .enumerate()
            .map(|(layer, &norm)| (layer, 0.0, norm))
            .collect();
        ensure_step_finite(
            step,
            mean_loss,
            if capture_norms {
                Some(&guard_stats)
            } else {
                None
            },
        )?;

        let t = std::time::Instant::now();
        adam.step(
            &mut model,
            &grads,
            options.learning_rate,
            ADAM_BETA1,
            ADAM_BETA2,
            ADAM_EPS,
        );
        ms_optimizer += t.elapsed().as_secs_f64() * 1e3;
        // Refresh the quantised copy from the updated master so the next
        // forward pass sees the optimizer's result (STE, not post-hoc
        // conversion). `--ternary-refresh-every` may let the copy lag.
        if let Some(copy) = forward_model.as_mut() {
            if should_refresh(step, total_step, options.ternary_refresh_every) {
                let t = std::time::Instant::now();
                *copy = precision_copy(&model, options.precision, ternary_config);
                ms_optimizer += t.elapsed().as_secs_f64() * 1e3;
            }
        }

        let should_validate = options.val_data.is_some()
            && options.val_every > 0
            && (step % options.val_every == 0 || step == total_step);
        let val_loss = if should_validate {
            let data = options.val_data.as_ref().expect("checked above");
            let value = validation_loss(&model, forward_model.as_ref(), data, options, step)?;
            final_val_loss = Some(value);
            tracing::info!(
                event = "val_step_loss",
                step,
                val_loss = value,
                windows = data.window_count(options.seq_len),
                "step {}/{} val_loss={:.6}",
                step,
                total_step,
                value
            );
            Some(value)
        } else {
            None
        };
        loss_rows.push(LossRow {
            step,
            train_loss: mean_loss,
            val_loss,
        });

        if options.checkpoint_every > 0 && step % options.checkpoint_every == 0 {
            let t = std::time::Instant::now();
            save_checkpoint(
                &options.output,
                &model,
                &adam,
                step,
                mean_loss,
                options.precision,
                sampler.seed(),
                options.world_size,
                options.latent_bf16,
                options.adam_int8,
            )?;
            ms_checkpoint += t.elapsed().as_secs_f64() * 1e3;
            tracing::info!(
                event = "checkpoint_saved_step_path",
                "Checkpoint saved: step={} path={}",
                step,
                options.output.display()
            );
        }

        let total_ms = step_started.elapsed().as_secs_f64() * 1e3;
        let tokens = (options.batch_size as u64) * (options.seq_len as u64);
        if should_log {
            tracing::info!(
                event = "train_step_loss",
                "step {}/{} loss={:.6}",
                step,
                total_step,
                mean_loss
            );
            tracing::info!(
                event = "train_step_timing",
                step,
                total_ms,
                forward_ms = ms_forward,
                cross_entropy_ms = ms_cross_entropy,
                backward_ms = ms_backward,
                optimizer_ms = ms_optimizer,
                checkpoint_ms = ms_checkpoint,
                tokens_per_s = tokens as f64 / (total_ms / 1e3),
                "step timing: total={:.1}ms fwd={:.1} ce={:.1} bwd={:.1} opt={:.1} ckpt={:.1}",
                total_ms,
                ms_forward,
                ms_cross_entropy,
                ms_backward,
                ms_optimizer,
                ms_checkpoint
            );
            if options.precision == Precision::Ternary {
                log_ternary_stats(
                    step,
                    forward_model.as_ref().unwrap_or(&model),
                    ternary_config,
                    &layer_output_norms,
                );
            }
        }
    }

    save_checkpoint(
        &options.output,
        &model,
        &adam,
        total_step,
        final_loss,
        options.precision,
        sampler.seed(),
        options.world_size,
        options.latent_bf16,
        options.adam_int8,
    )?;
    write_loss_csv(&options.output, &loss_rows)?;

    let steps_run = total_step - start_step;
    let windows_seen = steps_run.saturating_mul(options.batch_size as u64);
    let unique_windows = sampler.unique_windows_after(steps_run);
    let report = TrainReport {
        initial_loss,
        final_loss,
        final_val_loss,
        steps_run,
        windows_seen,
        unique_windows,
        token_passes: windows_seen.saturating_mul(options.seq_len as u64),
        unique_tokens: unique_windows.saturating_mul(options.seq_len as u64),
        resumed_from: start_step,
        total_step,
        params_changed: params_fingerprint(&model) != before,
        parameter_count: model.param_count(),
        checkpoint: options.output.clone(),
    };
    tracing::info!(
        event = "training_complete_initial_final_loss",
        "Training complete: steps={} initial_loss={:.6} final_loss={:.6} val_loss={:?} unique_windows={}/{} token_passes={} unique_tokens={}",
        report.steps_run,
        report.initial_loss,
        report.final_loss,
        report.final_val_loss,
        report.unique_windows,
        report.windows_seen,
        report.token_passes,
        report.unique_tokens
    );
    Ok(report)
}

/// Mean NLL over the fixed validation windows.
///
/// Reads no gradients and mutates no model state. `forward_model` is the
/// shipping-precision copy when one exists; `master` is only a fallback for the
/// f32 path.
fn validation_loss(
    master: &F32Model,
    forward_model: Option<&F32Model>,
    data: &ValidationData,
    options: &TrainOptions,
    step: u64,
) -> Result<f32> {
    let model = forward_model.unwrap_or(master);
    let mut total = 0.0f32;
    let mut count = 0u32;
    for window in data.windows(options.seq_len) {
        let (logits, _cache) = model.forward(window);
        let (loss, _) = F32Model::cross_entropy(&logits, window, options.config.vocab);
        ensure_finite_loss(step, loss)?;
        total += loss;
        count += 1;
    }
    assert!(
        count > 0,
        "validation data was validated to have one window"
    );
    Ok(total / count as f32)
}

/// The GPU loop's `should_refresh`, for the CPU reference path.
fn should_refresh(step: u64, total_step: u64, refresh_every: u64) -> bool {
    refresh_every <= 1 || step % refresh_every == 0 || step == total_step
}

/// An epoch-based run may not silently schedule more than this many optimizer
/// steps. At the measured 122 s/step that is about 28 days; a run that really
/// needs more must say so with `--tokens`, which is an explicit target rather
/// than a side effect of corpus size and batch size.
pub(crate) const MAX_EPOCH_SCHEDULED_STEPS: u64 = 20_000;

/// Number of optimizer steps this invocation will run.
///
/// `--tokens N` is the explicit knob: one step consumes
/// `batch_size * seq_len` tokens, so `N` tokens is
/// `ceil(N / (batch_size * seq_len))` steps. Without it, one epoch means one
/// pass over the corpus (`ceil(windows_per_epoch / batch_size)` steps); the
/// batch factor is divided out because each step already consumes that many
/// windows. The old formula multiplied by `batch_size`, which is why a 205M
/// token shard and `--epochs 1 --batch-size 4` scheduled four epochs.
pub(crate) fn total_steps(
    start_step: u64,
    windows_per_epoch: usize,
    options: &TrainOptions,
) -> Result<u64> {
    let world = options.world_size.max(1) as u64;
    let batch = options.batch_size as u64 * world;
    let tokens_per_step = batch.saturating_mul(options.seq_len as u64).max(1);
    let scheduled = match options.tokens {
        Some(target) => {
            if target == 0 {
                return Err(FerrisResError::Shape("--tokens must be > 0".to_string()));
            }
            target.div_ceil(tokens_per_step)
        }
        None => {
            let windows = (options.epochs as u64).saturating_mul(windows_per_epoch as u64);
            windows.div_ceil(batch)
        }
    };
    if options.tokens.is_none() && scheduled > MAX_EPOCH_SCHEDULED_STEPS {
        return Err(FerrisResError::Shape(format!(
            "refusing an epoch-based run of {} optimizer steps ({} tokens at {} tokens/step); \
             a run this long is almost certainly a corpus-size accident. Pass --tokens N to \
             state the target explicitly",
            scheduled,
            scheduled.saturating_mul(tokens_per_step),
            tokens_per_step
        )));
    }
    Ok(start_step.saturating_add(scheduled))
}

pub(crate) fn validate(options: &TrainOptions, tokens: &[u32]) -> Result<()> {
    if options.world_size == 0 {
        return Err(FerrisResError::Shape(
            "world_size must be > 0 (use 1 for a single process)".to_string(),
        ));
    }
    if options.rank >= options.world_size {
        return Err(FerrisResError::Shape(format!(
            "rank {} is not in 0..{}",
            options.rank, options.world_size
        )));
    }
    if options.world_size > 1 && options.average_every == 0 {
        return Err(FerrisResError::Shape(
            "world_size > 1 needs --average-every > 0".to_string(),
        ));
    }
    if options.seq_len == 0 || options.seq_len > options.config.max_seq {
        return Err(FerrisResError::Shape(format!(
            "seq_len {} must be in 1..={} (the model's max_seq)",
            options.seq_len, options.config.max_seq
        )));
    }
    if options.batch_size == 0 {
        return Err(FerrisResError::Shape("batch_size must be > 0".to_string()));
    }
    if options.epochs == 0 && options.tokens.is_none() {
        return Err(FerrisResError::Shape(
            "pass --tokens N (preferred) or --epochs N: neither was given".to_string(),
        ));
    }
    if options.config.visits == 0 {
        return Err(FerrisResError::Shape("visits must be > 0".to_string()));
    }
    if options.config.experts == 0 {
        return Err(FerrisResError::Shape("experts must be > 0".to_string()));
    }
    if !options.moe_load_balance_weight.is_finite() || options.moe_load_balance_weight < 0.0 {
        return Err(FerrisResError::Shape(
            "moe_load_balance_weight must be finite and >= 0".to_string(),
        ));
    }
    if tokens.len() < options.seq_len + 1 {
        return Err(FerrisResError::Shape(format!(
            "need at least {} tokens for one window, got {}",
            options.seq_len + 1,
            tokens.len()
        )));
    }
    if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= options.config.vocab) {
        return Err(FerrisResError::Shape(format!(
            "token {} is outside vocab {}; pass a matching --vocab",
            bad, options.config.vocab
        )));
    }
    Ok(())
}

/// FNV-1a over every parameter's bit pattern. Used to tell the caller whether
/// the optimizer touched anything, without keeping a second copy of the model.
fn params_fingerprint(model: &F32Model) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for (_, values) in model.tensors() {
        for value in values {
            hash ^= value.to_bits() as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

// ---------------------------------------------------------------------------
// Precision helpers
// ---------------------------------------------------------------------------

/// Copy `model` and replace every eligible tensor with its forward-only
/// shipping-precision value. The original (master) model is not touched.
fn precision_copy(model: &F32Model, precision: Precision, config: TernaryConfig) -> F32Model {
    let mut copy = model.clone();
    for (name, values) in copy.tensors_mut() {
        if let Some(transformed) = ternary::forward_weight(&name, values, precision, config) {
            values.copy_from_slice(&transformed);
        }
    }
    copy
}

/// One line per layer with the fraction of zero ternary weights and the norm
/// of the layer's output from the most recent forward pass. A layer drifting
/// to all-zero is visible as `zero_fraction -> 1` together with a collapsing
/// `output_norm`.
fn log_ternary_stats(
    step: u64,
    model: &F32Model,
    config: TernaryConfig,
    layer_output_norms: &[f32],
) {
    for (layer, params) in model.layers.iter().enumerate() {
        let mut weights: Vec<&[f32]> = vec![
            &params.q,
            &params.k,
            &params.v,
            &params.o,
            &params.gate,
            &params.up,
            &params.down,
        ];
        for expert in &params.extra_experts {
            weights.push(&expert.gate);
            weights.push(&expert.up);
            weights.push(&expert.down);
        }
        let mut zeros = 0usize;
        let mut total = 0usize;
        for values in weights {
            let quantised = TernaryTensor::quantise(values, config);
            zeros += quantised.values.iter().filter(|&&v| v == 0).count();
            total += quantised.values.len();
        }
        let zero_fraction = if total == 0 {
            0.0
        } else {
            zeros as f32 / total as f32
        };
        let output_norm = layer_output_norms.get(layer).copied().unwrap_or(f32::NAN);
        tracing::info!(
            event = "ternary_layer_stats",
            step,
            layer,
            zero_fraction,
            output_norm,
            "ternary layer: step={} layer={} zero_fraction={:.4} output_norm={:.4}",
            step,
            layer,
            zero_fraction,
            output_norm
        );
    }
}

/// Refuse to resume a checkpoint trained at a different precision. Named
/// error rather than silently mixing a ternary master with an f32 run.
fn ensure_precision(path: &Path, checkpoint: Precision, requested: Precision) -> Result<()> {
    if checkpoint != requested {
        return Err(FerrisResError::PrecisionMismatch(format!(
            "checkpoint {} was trained with --precision {} but this run uses --precision {}; refusing to mix precisions",
            path.display(),
            checkpoint,
            requested
        )));
    }
    Ok(())
}

/// Refuse to resume when the loop/MoE shape differs. The stored weights would
/// otherwise be interpreted as a different model: a checkpoint with 8 stored
/// layers and 10 visits is not an 8-visit checkpoint, and a 2-expert block is
/// not a dense block with extra tensors lying around.
fn ensure_architecture(path: &Path, checkpoint: &F32Config, requested: &F32Config) -> Result<()> {
    let fields = [
        ("stored layers", checkpoint.num_layers, requested.num_layers),
        ("visits", checkpoint.visits, requested.visits),
        ("experts", checkpoint.experts, requested.experts),
    ];
    for (name, have, want) in fields {
        if have != want {
            return Err(FerrisResError::ArchitectureMismatch(format!(
                "checkpoint {} has {} {} but this run uses {}; refusing to reinterpret the weights",
                path.display(),
                have,
                name,
                want
            )));
        }
    }
    if checkpoint.tie_embeddings != requested.tie_embeddings {
        return Err(FerrisResError::ArchitectureMismatch(format!(
            "checkpoint {} has tie_embeddings={} but this run uses {}; refusing to reinterpret the weights",
            path.display(),
            checkpoint.tie_embeddings,
            requested.tie_embeddings
        )));
    }
    if checkpoint.attention != requested.attention {
        return Err(FerrisResError::ArchitectureMismatch(format!(
            "checkpoint {} has attention={} but this run uses {}; refusing to reinterpret the weights",
            path.display(),
            checkpoint.attention.name(),
            requested.attention.name()
        )));
    }
    Ok(())
}

/// Reconcile the optional MTP and RiRoPE features with a checkpoint.
///
/// A resumed run inherits both specs from the checkpoint. Passing the same
/// flag explicitly is allowed only when it matches exactly; a mismatch (or
/// asking for a feature the checkpoint does not contain) is refused by name
/// instead of silently training a different model.
pub(crate) fn ensure_checkpoint_features(
    path: &Path,
    model: &F32Model,
    options: &TrainOptions,
) -> Result<()> {
    match (&model.mtp, options.mtp_loss_weight) {
        (Some(mtp), Some(requested)) if requested != mtp.loss_weight => {
            return Err(FerrisResError::Unsupported(format!(
                "checkpoint {} was trained with --mtp-loss-weight {} but this run passes {}; \
                 resume with the stored weight or omit the flag",
                path.display(),
                mtp.loss_weight,
                requested
            )));
        }
        (None, Some(_)) => {
            return Err(FerrisResError::Unsupported(format!(
                "checkpoint {} has no MTP module, so --mtp-loss-weight cannot be enabled on \
                 resume; start a fresh run with MTP from the first step",
                path.display()
            )));
        }
        _ => {}
    }

    match (model.rope_reindex, options.rirope_block_size) {
        (Some(spec), Some(block_size)) => {
            let requested = crate::training::rirope::RopeReindexSpec {
                kind: crate::training::rirope::ReindexKind::BlockLocal,
                block_size,
                anchor_stride: options.rirope_anchor_stride,
            };
            if requested != spec {
                return Err(FerrisResError::Unsupported(format!(
                    "checkpoint {} was trained with RiRoPE {:?}, but this run passes \
                     --rirope-block-size {} --rirope-anchor-stride {:?}; resume with the stored \
                     spec or omit the RiRoPE flags",
                    path.display(),
                    spec,
                    block_size,
                    options.rirope_anchor_stride
                )));
            }
        }
        (Some(spec), None) if options.rirope_anchor_stride.is_some() => {
            return Err(FerrisResError::Unsupported(format!(
                "checkpoint {} was trained with RiRoPE {:?} but this run passes only \
                 --rirope-anchor-stride; pass --rirope-block-size {} to match the checkpoint \
                 or omit both flags",
                path.display(),
                spec,
                spec.block_size
            )));
        }
        (None, _)
            if options.rirope_block_size.is_some() || options.rirope_anchor_stride.is_some() =>
        {
            return Err(FerrisResError::Unsupported(format!(
                "checkpoint {} has no RiRoPE spec, so the RiRoPE flags cannot be enabled on \
                 resume; start a fresh run with RiRoPE from the first step",
                path.display()
            )));
        }
        _ => {}
    }
    Ok(())
}

/// MTP is only implemented by the f32 training path. Check both the CLI flag
/// and a checkpoint that already carries the module.
fn ensure_mtp_precision(path: &Path, model: &F32Model, precision: Precision) -> Result<()> {
    if (model.mtp.is_some()) && precision != Precision::F32 {
        return Err(FerrisResError::Unsupported(format!(
            "checkpoint {} contains an MTP module, which currently requires --precision f32 \
             (this run uses {})",
            path.display(),
            precision.as_str()
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Checkpoint format
// ---------------------------------------------------------------------------
//
// Version 3, little-endian throughout:
//
//   magic[8] = "FRTRAIN1", version u32, step u64, precision u32,
//   stored_layers u64, visits u64, experts u64, tie_embeddings u32
//   config: 8 x u64 (hidden, layers, heads, kv_heads, head_dim, intermediate,
//           vocab, max_seq) + rope_theta f32 + eps f32
//   block: num_blocks u64, layers_per_block u64, boundary count u64, boundaries
//   features (version 6 onwards):
//       mtp_present u32; if present, loss_weight f32
//       rirope_present u32; if present, kind u32, block_size u64,
//           anchor_present u32; if present, anchor_stride u64
//       halting_present u32 (version 8 onwards); if present,
//           max_visits u64, threshold f32, ponder_weight f32, min_visits u64
//   tensors: count u64, then name (len u64 + UTF-8), element count u64, f32s
//   adam: t u32, m (len u64 + f32s), v (len u64 + f32s)
//   sampler_seed u64 (version 5 onwards)
//
// Version 2 added the precision code. Version 3 adds the loop/MoE/tied-head
// metadata; a version 1 or 2 checkpoint is read as 1 visit, 1 expert, untied.
// Version 4 adds the per-layer attention pattern; versions 1-3 are read as
// full attention. Version 5 adds the window-sampler seed, so a resume continues
// the same shuffled permutation instead of restarting it. Version 6 adds the
// optional MTP module's loss weight and the RiRoPE reindexing spec. The MTP
// parameter tensors were already saved by `F32Model::tensors()`; the version 6
// header is what tells the loader to rebuild `mtp` before reading them. A
// version 1-5 checkpoint has no feature block and loads with both features
// disabled, exactly as before. The header duplicates
// `num_layers`/`visits`/`experts`/`tie_embeddings`/`attention` so a resume
// refuses a mismatch before it rebuilds a tensor layout.

/// Write a checkpoint only when the loss, every parameter and every Adam
/// moment are finite. The file is written to a sibling temporary path and
/// renamed into place, so an abort or a refused write leaves the previous
/// good checkpoint byte-for-byte intact.
pub(crate) fn save_checkpoint(
    path: &Path,
    model: &F32Model,
    adam: &Adam,
    step: u64,
    loss: f32,
    precision: Precision,
    sampler_seed: u64,
    world_size: usize,
    latent_bf16: bool,
    adam_int8: bool,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tensors = model.tensors();
    ensure_finite_checkpoint(step, loss, &tensors, adam)?;

    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("checkpoint");
    let tmp = path.with_file_name(format!(".{}.tmp", file_name));

    let write = |tmp: &Path| -> Result<()> {
        let file = File::create(tmp)?;
        let mut w = BufWriter::new(file);

        w.write_all(CHECKPOINT_MAGIC)?;
        let version = if latent_bf16 || adam_int8 {
            CHECKPOINT_VERSION
        } else if model.halting.is_some() {
            CHECKPOINT_VERSION - 1
        } else if world_size > 1 {
            7
        } else {
            6
        };
        // Loop groups need the version-10 block; the version-9 dtype block is
        // written too (as all-f32 flags) so readers stay order-consistent.
        let version = if model.loop_groups.is_empty() {
            version
        } else {
            version.max(LOOP_GROUPS_VERSION)
        };
        write_u32(&mut w, version)?;
        write_u64(&mut w, step)?;
        write_u32(&mut w, precision.code())?;
        // Architecture metadata. `num_layers` is repeated from the config so a
        // reader can check it before allocating a tensor layout.
        write_u64(&mut w, model.config.num_layers as u64)?;
        write_u64(&mut w, model.config.visits as u64)?;
        write_u64(&mut w, model.config.experts as u64)?;
        write_u32(&mut w, u32::from(model.config.tie_embeddings))?;
        write_u32(&mut w, model.config.attention.code())?;
        write_config(&mut w, &model.config)?;
        write_u64(&mut w, model.block_config.num_blocks as u64)?;
        write_u64(&mut w, model.block_config.layers_per_block as u64)?;
        write_u64(&mut w, model.block_config.boundary_layers.len() as u64)?;
        for &boundary in &model.block_config.boundary_layers {
            write_u64(&mut w, boundary as u64)?;
        }

        // Version 6 feature block. The MTP tensor values are written in the
        // normal tensor section; only the loss weight (which is not a tensor)
        // and the RiRoPE spec need their own fields. The MTP initialisation
        // seed is not needed: a resume reads every MTP parameter back, and
        // `set_mtp` is only used to allocate the same shapes before that read.
        match &model.mtp {
            Some(mtp) => {
                write_u32(&mut w, 1)?;
                write_f32(&mut w, mtp.loss_weight)?;
            }
            None => write_u32(&mut w, 0)?,
        }
        match &model.rope_reindex {
            Some(spec) => {
                write_u32(&mut w, 1)?;
                write_u32(&mut w, spec.kind.code())?;
                write_u64(&mut w, spec.block_size as u64)?;
                match spec.anchor_stride {
                    Some(stride) => {
                        write_u32(&mut w, 1)?;
                        write_u64(&mut w, stride as u64)?;
                    }
                    None => write_u32(&mut w, 0)?,
                }
            }
            None => write_u32(&mut w, 0)?,
        }
        if version >= 8 {
            match &model.halting {
                Some(halting) => {
                    write_u32(&mut w, 1)?;
                    write_u64(&mut w, halting.config.max_visits as u64)?;
                    write_f32(&mut w, halting.config.threshold)?;
                    write_f32(&mut w, halting.config.ponder_weight)?;
                    write_u64(&mut w, halting.config.min_visits as u64)?;
                }
                None => write_u32(&mut w, 0)?,
            }
        }
        if version >= 9 {
            write_u32(&mut w, if latent_bf16 { 1 } else { 0 })?;
            write_u32(&mut w, if adam_int8 { 1 } else { 0 })?;
        }
        if version >= 10 {
            write_u32(&mut w, model.loop_groups.len() as u32)?;
            for group in &model.loop_groups {
                write_u64(&mut w, group.start as u64)?;
                write_u64(&mut w, group.end as u64)?;
                write_u64(&mut w, group.visits as u64)?;
                write_u32(&mut w, u32::from(group.step_embedding))?;
                write_u32(&mut w, u32::from(group.exit))?;
            }
        }

        write_u64(&mut w, tensors.len() as u64)?;
        for (name, values) in &tensors {
            write_u64(&mut w, name.len() as u64)?;
            w.write_all(name.as_bytes())?;
            if latent_bf16 {
                write_u64(&mut w, values.len() as u64)?;
                let mut buf = Vec::with_capacity(values.len() * 2);
                for v in values.iter() {
                    buf.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
                }
                w.write_all(&buf)?;
            } else {
                write_f32_slice(&mut w, values)?;
            }
        }

        write_u32(&mut w, adam.t)?;
        if adam_int8 {
            // Blockwise 8-bit: per-block f32 scale + i8 values.
            let block = 256usize;
            for data in [&adam.m, &adam.v] {
                let nblocks = (data.len() + block - 1) / block;
                write_u64(&mut w, nblocks as u64)?;
                write_u64(&mut w, block as u64)?;
                for b in 0..nblocks {
                    let start = b * block;
                    let end = (start + block).min(data.len());
                    let slice = &data[start..end];
                    let amax = slice.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                    let scale = if amax == 0.0 { 1.0 } else { amax / 127.0 };
                    write_f32(&mut w, scale)?;
                    for &x in slice {
                        let q = (x / scale).round().clamp(-127.0, 127.0) as i8;
                        w.write_all(&[q as u8])?;
                    }
                }
            }
        } else {
            write_f32_slice(&mut w, &adam.m)?;
            write_f32_slice(&mut w, &adam.v)?;
        }
        write_u64(&mut w, sampler_seed)?;
        if version >= 7 {
            write_u64(&mut w, world_size as u64)?;
        }
        w.flush()?;
        w.get_ref().sync_all()?;
        Ok(())
    };

    if let Err(error) = write(&tmp) {
        let _ = fs::remove_file(&tmp);
        return Err(error);
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

pub(crate) fn load_checkpoint(
    path: &Path,
) -> Result<(F32Model, Adam, u64, Precision, Option<u64>, usize)> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != CHECKPOINT_MAGIC {
        return Err(FerrisResError::Shape(format!(
            "{} is not a FerrisRes f32 checkpoint",
            path.display()
        )));
    }
    let version = read_u32(&mut r)?;
    if !(1..=LOOP_GROUPS_VERSION).contains(&version) {
        return Err(FerrisResError::Unsupported(format!(
            "checkpoint version {} is not supported (expected 1, 2 or {})",
            version, LOOP_GROUPS_VERSION
        )));
    }
    let step = read_u64(&mut r)?;
    let precision = if version >= 2 {
        let code = read_u32(&mut r)?;
        Precision::from_code(code).ok_or_else(|| {
            FerrisResError::Shape(format!(
                "checkpoint {} records unknown precision code {}",
                path.display(),
                code
            ))
        })?
    } else {
        // Version 1 predates precision selection: its weights are f32.
        Precision::F32
    };
    let (header_layers, header_visits, header_experts, header_tied, header_attention) = if version
        >= 3
    {
        let layers = read_u64(&mut r)? as usize;
        let visits = read_u64(&mut r)? as usize;
        let experts = read_u64(&mut r)? as usize;
        let tied = read_u32(&mut r)? != 0;
        let attention = if version >= 4 {
            let code = read_u32(&mut r)?;
            crate::model::linear_attention::AttentionPattern::from_code(code).ok_or_else(|| {
                FerrisResError::Shape(format!(
                    "checkpoint {} records unknown attention code {}",
                    path.display(),
                    code
                ))
            })?
        } else {
            crate::model::linear_attention::AttentionPattern::Full
        };
        (layers, visits, experts, tied, attention)
    } else {
        // Versions 1 and 2 are dense, single-visit, untied, full attention.
        (
            0,
            1,
            1,
            false,
            crate::model::linear_attention::AttentionPattern::Full,
        )
    };
    let config = read_config(&mut r, version)?;
    if version >= 3
        && (header_layers != config.num_layers
            || header_visits != config.visits
            || header_experts != config.experts
            || header_tied != config.tie_embeddings
            || header_attention != config.attention)
    {
        return Err(FerrisResError::ArchitectureMismatch(format!(
            "checkpoint {} header says layers={} visits={} experts={} tied={} attention={} but its config says layers={} visits={} experts={} tied={} attention={}",
            path.display(),
            header_layers,
            header_visits,
            header_experts,
            header_tied,
            header_attention.name(),
            config.num_layers,
            config.visits,
            config.experts,
            config.tie_embeddings,
            config.attention.name()
        )));
    }
    let block_config = F32BlockConfig {
        num_blocks: read_u64(&mut r)? as usize,
        layers_per_block: read_u64(&mut r)? as usize,
        boundary_layers: {
            let n = read_u64(&mut r)? as usize;
            let mut boundaries = Vec::with_capacity(n);
            for _ in 0..n {
                boundaries.push(read_u64(&mut r)? as usize);
            }
            boundaries
        },
    };

    let (mtp_loss_weight, rirope, halting_config) = if version >= 6 {
        let mtp_loss_weight = match read_u32(&mut r)? {
            0 => None,
            1 => Some(read_f32(&mut r)?),
            other => {
                return Err(FerrisResError::Shape(format!(
                    "checkpoint {} records invalid MTP presence {}",
                    path.display(),
                    other
                )))
            }
        };
        let rirope = match read_u32(&mut r)? {
            0 => None,
            1 => {
                let code = read_u32(&mut r)?;
                let kind =
                    crate::training::rirope::ReindexKind::from_code(code).ok_or_else(|| {
                        FerrisResError::Shape(format!(
                            "checkpoint {} records unknown RiRoPE kind code {}",
                            path.display(),
                            code
                        ))
                    })?;
                let block_size = read_u64(&mut r)? as usize;
                let anchor_stride = match read_u32(&mut r)? {
                    0 => None,
                    1 => Some(read_u64(&mut r)? as usize),
                    other => {
                        return Err(FerrisResError::Shape(format!(
                            "checkpoint {} records invalid RiRoPE anchor presence {}",
                            path.display(),
                            other
                        )))
                    }
                };
                Some(crate::training::rirope::RopeReindexSpec {
                    kind,
                    block_size,
                    anchor_stride,
                })
            }
            other => {
                return Err(FerrisResError::Shape(format!(
                    "checkpoint {} records invalid RiRoPE presence {}",
                    path.display(),
                    other
                )))
            }
        };
        let halting = if version >= 8 {
            match read_u32(&mut r)? {
                0 => None,
                1 => {
                    let max_visits = read_u64(&mut r)? as usize;
                    let threshold = read_f32(&mut r)?;
                    let ponder_weight = read_f32(&mut r)?;
                    let min_visits = read_u64(&mut r)? as usize;
                    Some(HaltingConfig {
                        max_visits,
                        threshold,
                        ponder_weight,
                        min_visits,
                    })
                }
                other => {
                    return Err(FerrisResError::Shape(format!(
                        "checkpoint {} records invalid halting presence {}",
                        path.display(),
                        other
                    )))
                }
            }
        } else {
            None
        };
        (mtp_loss_weight, rirope, halting)
    } else {
        (None, None, None)
    };

    let mut model = F32Model::new_random_with_blocks(config, block_config, 0);
    // Rebuild the optional modules before `tensors_mut()`, so the tensor
    // layout includes `mtp.norm`/`mtp.proj` and `halting_head.*` and their
    // values can be read. The seeds are irrelevant here because every module
    // parameter is overwritten from the checkpoint's tensor section below.
    if let Some(weight) = mtp_loss_weight {
        model.set_mtp(weight, 0);
    }
    if let Some(config) = halting_config {
        model.set_halting(config, 0);
    }
    model.set_rope_reindex(rirope);
    let (latent_bf16, adam_int8) = if version >= 9 {
        let l = read_u32(&mut r)? == 1;
        let a = read_u32(&mut r)? == 1;
        (l, a)
    } else {
        (false, false)
    };
    let loop_groups = if version >= 10 {
        let count = read_u32(&mut r)? as usize;
        let mut groups = Vec::with_capacity(count);
        for _ in 0..count {
            let start = read_u64(&mut r)? as usize;
            let end = read_u64(&mut r)? as usize;
            let visits = read_u64(&mut r)? as usize;
            let step_embedding = read_u32(&mut r)? != 0;
            let exit = read_u32(&mut r)? != 0;
            groups.push(crate::model::cpu_block_attn_res::LoopGroup {
                start,
                end,
                visits,
                step_embedding,
                exit,
            });
        }
        groups
    } else {
        Vec::new()
    };
    crate::model::cpu_block_attn_res::validate_loop_groups(
        &loop_groups,
        model.config.num_layers,
        model.config.visits,
    )?;
    model.loop_groups = loop_groups;
    let tensor_count = read_u64(&mut r)? as usize;
    {
        let mut tensors = model.tensors_mut();
        if tensor_count != tensors.len() {
            return Err(FerrisResError::Shape(format!(
                "checkpoint has {} tensors, model expects {}",
                tensor_count,
                tensors.len()
            )));
        }
        for (expected_name, values) in tensors.iter_mut() {
            let name_len = read_u64(&mut r)? as usize;
            let mut name = vec![0u8; name_len];
            r.read_exact(&mut name)?;
            let name = String::from_utf8(name)
                .map_err(|_| FerrisResError::Shape("tensor name is not UTF-8".to_string()))?;
            if &name != expected_name {
                return Err(FerrisResError::Shape(format!(
                    "checkpoint tensor `{}` does not match expected `{}`",
                    name, expected_name
                )));
            }
            if latent_bf16 {
                let count = read_u64(&mut r)? as usize;
                if count != values.len() {
                    return Err(FerrisResError::Shape(format!(
                        "tensor `{}` has {} elements, model expects {}",
                        name,
                        count,
                        values.len()
                    )));
                }
                let mut buf = vec![0u8; values.len() * 2];
                r.read_exact(&mut buf)?;
                for (i, v) in values.iter_mut().enumerate() {
                    let bits = u16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]) as u32;
                    *v = f32::from_bits(bits << 16);
                }
            } else {
                read_f32_slice(&mut r, values, &name)?;
            }
        }
    }

    let adam_t = read_u32(&mut r)?;
    let mut m = vec![0.0f32; model.param_count()];
    let mut v = vec![0.0f32; model.param_count()];
    if adam_int8 {
        for data in [&mut m, &mut v] {
            let nblocks = read_u64(&mut r)? as usize;
            let block = read_u64(&mut r)? as usize;
            let mut off = 0usize;
            for _ in 0..nblocks {
                let scale = read_f32(&mut r)?;
                let n = block.min(data.len() - off);
                let mut buf = vec![0u8; n];
                r.read_exact(&mut buf)?;
                for i in 0..n {
                    data[off + i] = buf[i] as i8 as f32 * scale;
                }
                off += n;
            }
        }
    } else {
        read_f32_slice(&mut r, &mut m, "adam.m")?;
        read_f32_slice(&mut r, &mut v, "adam.v")?;
    }

    let adam = Adam { m, v, t: adam_t };
    // Version 5 stores the sampler seed after the Adam state. Older
    // checkpoints predate shuffled sampling; the caller falls back to its
    // requested seed, which is the only order that checkpoint can have had.
    let sampler_seed = if version >= 5 {
        Some(read_u64(&mut r)?)
    } else {
        None
    };
    // Version 7 appends the world size. Version 6 and older are single-rank by
    // construction, so a missing field means one rank, not an unknown value.
    let world_size = if version >= 7 {
        read_u64(&mut r)? as usize
    } else {
        1
    };
    // A checkpoint from an older trainer may already contain NaN. Refuse it
    // here so a resume cannot start from a model that this run's guard would
    // immediately reject.
    ensure_finite_state(step, &model.tensors(), &adam)?;
    Ok((model, adam, step, precision, sampler_seed, world_size))
}

fn write_config<W: Write>(w: &mut W, cfg: &F32Config) -> std::io::Result<()> {
    for value in [
        cfg.hidden,
        cfg.num_layers,
        cfg.num_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.intermediate,
        cfg.vocab,
        cfg.max_seq,
    ] {
        write_u64(w, value as u64)?;
    }
    write_f32(w, cfg.rope_theta)?;
    write_f32(w, cfg.eps)?;
    write_u64(w, cfg.visits as u64)?;
    write_u64(w, cfg.experts as u64)?;
    write_u32(w, u32::from(cfg.tie_embeddings))?;
    write_u32(w, cfg.attention.code())
}

fn read_config<R: Read>(r: &mut R, version: u32) -> Result<F32Config> {
    let mut config = F32Config {
        hidden: read_u64(r)? as usize,
        num_layers: read_u64(r)? as usize,
        num_heads: read_u64(r)? as usize,
        num_kv_heads: read_u64(r)? as usize,
        head_dim: read_u64(r)? as usize,
        intermediate: read_u64(r)? as usize,
        vocab: read_u64(r)? as usize,
        max_seq: read_u64(r)? as usize,
        rope_theta: read_f32(r)?,
        eps: read_f32(r)?,
        visits: 1,
        experts: 1,
        tie_embeddings: false,
        attention: crate::model::linear_attention::AttentionPattern::Full,
    };
    if version >= 3 {
        config.visits = read_u64(r)? as usize;
        config.experts = read_u64(r)? as usize;
        config.tie_embeddings = read_u32(r)? != 0;
    }
    if version >= 4 {
        let code = read_u32(r)?;
        config.attention = crate::model::linear_attention::AttentionPattern::from_code(code)
            .ok_or_else(|| {
                FerrisResError::Shape(format!("checkpoint records unknown attention code {code}"))
            })?;
    }
    Ok(config)
}

fn write_u32<W: Write>(w: &mut W, value: u32) -> std::io::Result<()> {
    w.write_all(&value.to_le_bytes())
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut bytes = [0u8; 4];
    r.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn write_u64<W: Write>(w: &mut W, value: u64) -> std::io::Result<()> {
    w.write_all(&value.to_le_bytes())
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut bytes = [0u8; 8];
    r.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn write_f32<W: Write>(w: &mut W, value: f32) -> std::io::Result<()> {
    w.write_all(&value.to_le_bytes())
}

fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut bytes = [0u8; 4];
    r.read_exact(&mut bytes)?;
    Ok(f32::from_le_bytes(bytes))
}

fn write_f32_slice<W: Write>(w: &mut W, values: &[f32]) -> std::io::Result<()> {
    write_u64(w, values.len() as u64)?;
    for &value in values {
        write_f32(w, value)?;
    }
    Ok(())
}

fn read_f32_slice<R: Read>(r: &mut R, values: &mut [f32], label: &str) -> Result<()> {
    let count = read_u64(r)? as usize;
    if count != values.len() {
        return Err(FerrisResError::Shape(format!(
            "{} has {} elements, model expects {}",
            label,
            count,
            values.len()
        )));
    }
    for value in values.iter_mut() {
        *value = read_f32(r)?;
    }
    Ok(())
}

#[cfg(test)]
mod schedule_tests {
    use super::*;

    fn options(
        batch_size: usize,
        seq_len: usize,
        epochs: u32,
        tokens: Option<u64>,
    ) -> TrainOptions {
        TrainOptions {
            loop_range: None,
            loop_schedule: None,
            config: F32Config {
                hidden: 16,
                num_layers: 1,
                num_heads: 1,
                num_kv_heads: 1,
                head_dim: 16,
                intermediate: 32,
                vocab: 32,
                max_seq: seq_len,
                rope_theta: 10_000.0,
                eps: 1e-6,
                visits: 1,
                experts: 1,
                tie_embeddings: false,
                attention: crate::model::linear_attention::AttentionPattern::Full,
            },
            seq_len,
            batch_size,
            epochs,
            tokens,
            val_data: None,
            val_every: 250,
            learning_rate: 1e-3,
            seed: 1,
            checkpoint_every: 0,
            output: PathBuf::from("unused.bin"),
            resume: None,
            log_every: 0,
            precision: Precision::F32,
            ternary_group_size: 64,
            ternary_refresh_every: 10,
            ternary_quantise_device: true,
            rirope_block_size: None,
            rirope_anchor_stride: None,
            mtp_loss_weight: None,
            moe_load_balance_weight: 0.0,
            rank: 0,
            world_size: 1,
            exchange_dir: None,
            average_every: 25,
            exchange_timeout: std::time::Duration::from_secs(60),
            grad_clip: 0.0,
            visit_sample: None,
            latent_bf16: false,
            adam_int8: false,
        }
    }

    #[test]
    fn load_balance_weight_is_validated_and_cpu_refuses_nonzero() {
        let tokens: Vec<u32> = (0..9).map(|i| i as u32).collect();
        let mut opts = options(1, 8, 1, Some(8));

        opts.moe_load_balance_weight = -0.1;
        let err = validate(&opts, &tokens).expect_err("negative weight must be refused");
        assert!(err.to_string().contains("moe_load_balance_weight"));

        opts.moe_load_balance_weight = f32::NAN;
        let err = validate(&opts, &tokens).expect_err("NaN weight must be refused");
        assert!(err.to_string().contains("moe_load_balance_weight"));

        opts.moe_load_balance_weight = 0.01;
        validate(&opts, &tokens).expect("positive weight is valid at the shared layer");
        let err = run(&opts, &tokens).expect_err("CPU trainer must refuse nonzero weight");
        assert!(err.to_string().contains("--moe-load-balance-weight"));
    }

    #[test]
    fn five_million_tokens_is_1221_steps_not_200762() {
        let steps = total_steps(0, 200_762, &options(4, 1024, 1, Some(5_000_000))).unwrap();
        assert_eq!(steps, 1_221);
    }

    #[test]
    fn one_epoch_divides_the_batch_out_of_the_step_count() {
        // 80,000 windows at four windows per step is one pass, not four.
        let steps = total_steps(0, 80_000, &options(4, 1024, 1, None)).unwrap();
        assert_eq!(steps, 20_000);
    }

    #[test]
    fn the_old_four_epoch_schedule_is_refused_without_tokens() {
        let error = total_steps(0, 200_762, &options(4, 1024, 1, None))
            .expect_err("the 205M-token one-epoch schedule must be refused");
        assert!(error.to_string().contains("--tokens"));
        let steps = total_steps(0, 200_762, &options(4, 1024, 1, Some(5_000_000))).unwrap();
        assert_eq!(steps, 1_221);
    }

    #[test]
    fn hybrid_attention_checkpoint_round_trips_at_version_4() {
        let cfg = F32Config {
            hidden: 8,
            num_layers: 4,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            intermediate: 16,
            vocab: 16,
            max_seq: 8,
            rope_theta: 10_000.0,
            eps: 1e-6,
            visits: 1,
            experts: 1,
            tie_embeddings: false,
            attention: crate::model::linear_attention::AttentionPattern::Hybrid3To1,
        };
        let model = F32Model::new_random(cfg, 7);
        let adam = Adam::new(&model);
        let path =
            std::env::temp_dir().join(format!("frs-hybrid-checkpoint-{}.bin", std::process::id()));
        save_checkpoint(
            &path,
            &model,
            &adam,
            1,
            1.0,
            Precision::F32,
            0x5EED,
            1,
            false,
            false,
        )
        .expect("hybrid checkpoint saves");
        let (loaded, loaded_adam, step, _, sampler_seed, _) = load_checkpoint(&path).unwrap();
        assert_eq!(step, 1);
        assert_eq!(sampler_seed, Some(0x5EED));
        assert_eq!(
            loaded.config.attention,
            crate::model::linear_attention::AttentionPattern::Hybrid3To1
        );
        assert_eq!(loaded.param_count(), model.param_count());
        assert_eq!(loaded_adam.m.len(), model.param_count());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn checkpoint_records_world_size_only_for_multi_rank_runs() {
        let cfg = F32Config {
            hidden: 8,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            intermediate: 16,
            vocab: 16,
            max_seq: 8,
            rope_theta: 10_000.0,
            eps: 1e-6,
            visits: 1,
            experts: 1,
            tie_embeddings: false,
            attention: crate::model::linear_attention::AttentionPattern::Full,
        };
        let model = F32Model::new_random(cfg, 7);
        let adam = Adam::new(&model);
        let dir = std::env::temp_dir().join(format!("frs-world-checkpoint-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let single = dir.join("single.bin");
        save_checkpoint(
            &single,
            &model,
            &adam,
            1,
            1.0,
            Precision::F32,
            1,
            1,
            false,
            false,
        )
        .unwrap();
        let bytes = std::fs::read(&single).unwrap();
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        assert_eq!(version, 6, "single-rank keeps the historic format");
        let (_, _, _, _, _, world) = load_checkpoint(&single).unwrap();
        assert_eq!(world, 1);

        let multi = dir.join("multi.bin");
        save_checkpoint(
            &multi,
            &model,
            &adam,
            1,
            1.0,
            Precision::F32,
            1,
            2,
            false,
            false,
        )
        .unwrap();
        let bytes = std::fs::read(&multi).unwrap();
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        assert_eq!(version, 7);
        let (_, _, _, _, _, world) = load_checkpoint(&multi).unwrap();
        assert_eq!(world, 2);
        assert!(crate::multi_gpu::check_resume_world_size(world, 1).is_err());
        crate::multi_gpu::check_resume_world_size(world, 2).unwrap();

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn checkpoint_round_trip_preserves_mtp_and_rirope() {
        use crate::training::rirope::{ReindexKind, RopeReindexSpec};

        let cfg = F32Config {
            hidden: 8,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            intermediate: 16,
            vocab: 16,
            max_seq: 8,
            rope_theta: 10_000.0,
            eps: 1e-6,
            visits: 1,
            experts: 1,
            tie_embeddings: false,
            attention: crate::model::linear_attention::AttentionPattern::Full,
        };
        let mut model = F32Model::new_random(cfg, 7);
        model.set_mtp(0.5, 99);
        let spec = RopeReindexSpec {
            kind: ReindexKind::BlockLocal,
            block_size: 4,
            anchor_stride: Some(6),
        };
        model.set_rope_reindex(Some(spec));
        let adam = Adam::new(&model);
        let path =
            std::env::temp_dir().join(format!("frs-feature-checkpoint-{}.bin", std::process::id()));
        save_checkpoint(
            &path,
            &model,
            &adam,
            3,
            1.0,
            Precision::F32,
            0x5EED,
            1,
            false,
            false,
        )
        .expect("feature checkpoint saves");

        let (loaded, loaded_adam, step, _, sampler_seed, _) = load_checkpoint(&path).unwrap();
        assert_eq!(step, 3);
        assert_eq!(sampler_seed, Some(0x5EED));
        assert_eq!(loaded.rope_reindex, Some(spec));
        let mtp = loaded.mtp.as_ref().expect("MTP module must be rebuilt");
        assert_eq!(mtp.loss_weight, 0.5);
        let original = model.mtp.as_ref().unwrap();
        assert_eq!(mtp.norm_w, original.norm_w);
        assert_eq!(mtp.proj, original.proj);
        assert_eq!(loaded_adam.m.len(), model.param_count());
        let _ = std::fs::remove_file(&path);
    }

    /// A checkpoint with loop groups records version 10 and round-trips the
    /// groups exactly; a checkpoint without them stays on the older version
    /// and loads with an empty group list (docs/loop-scope-config.md
    /// acceptance #4).
    #[test]
    fn checkpoint_round_trip_preserves_loop_groups() {
        let cfg = F32Config {
            hidden: 8,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            intermediate: 16,
            vocab: 16,
            max_seq: 8,
            rope_theta: 10_000.0,
            eps: 1e-6,
            visits: 1,
            experts: 1,
            tie_embeddings: false,
            attention: crate::model::linear_attention::AttentionPattern::Full,
        };
        let mut model = F32Model::new_random(cfg, 7);
        model.loop_groups = vec![
            crate::model::cpu_block_attn_res::LoopGroup {
                start: 0,
                end: 1,
                visits: 1,
                step_embedding: false,
                exit: false,
            },
            crate::model::cpu_block_attn_res::LoopGroup {
                start: 1,
                end: 2,
                visits: 3,
                step_embedding: false,
                exit: false,
            },
        ];
        let adam = Adam::new(&model);
        let path = std::env::temp_dir().join(format!(
            "frs-loop-groups-checkpoint-{}.bin",
            std::process::id()
        ));
        save_checkpoint(
            &path,
            &model,
            &adam,
            3,
            1.0,
            Precision::F32,
            0x5EED,
            1,
            false,
            false,
        )
        .expect("grouped checkpoint saves");

        // The grouped checkpoint must carry the version-10 block.
        let bytes = std::fs::read(&path).expect("read checkpoint");
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        assert_eq!(version, 10, "grouped checkpoints record version 10");

        let (loaded, _, _, _, _, _) = load_checkpoint(&path).unwrap();
        assert_eq!(loaded.loop_groups, model.loop_groups);
        let _ = std::fs::remove_file(&path);

        // The same model without groups saves on the older version and loads
        // back with an empty group list.
        model.loop_groups = Vec::new();
        let plain_path =
            std::env::temp_dir().join(format!("frs-plain-checkpoint-{}.bin", std::process::id()));
        save_checkpoint(
            &plain_path,
            &model,
            &adam,
            3,
            1.0,
            Precision::F32,
            0x5EED,
            1,
            false,
            false,
        )
        .expect("plain checkpoint saves");
        let bytes = std::fs::read(&plain_path).expect("read checkpoint");
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        assert_eq!(
            version, 6,
            "group-free checkpoints stay on their pre-groups version"
        );
        let (loaded, _, _, _, _, _) = load_checkpoint(&plain_path).unwrap();
        assert!(loaded.loop_groups.is_empty());
        let _ = std::fs::remove_file(&plain_path);
    }

    #[test]
    fn checkpoint_round_trip_preserves_halting_config_and_head() {
        use crate::model::halting::HaltingConfig;

        let cfg = F32Config {
            hidden: 8,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            intermediate: 16,
            vocab: 16,
            max_seq: 8,
            rope_theta: 10_000.0,
            eps: 1e-6,
            visits: 3,
            experts: 1,
            tie_embeddings: false,
            attention: crate::model::linear_attention::AttentionPattern::Full,
        };
        let mut model = F32Model::new_random(cfg, 7);
        let halting = HaltingConfig {
            max_visits: 2,
            threshold: 0.75,
            ponder_weight: 0.05,
            min_visits: 2,
        };
        model.set_halting(halting, 0xA11_7E);
        let adam = Adam::new(&model);
        let path =
            std::env::temp_dir().join(format!("frs-halting-checkpoint-{}.bin", std::process::id()));
        save_checkpoint(
            &path,
            &model,
            &adam,
            4,
            1.0,
            Precision::F32,
            0x5EED,
            1,
            false,
            false,
        )
        .expect("halting checkpoint saves");
        let bytes = std::fs::read(&path).unwrap();
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        assert_eq!(version, 8, "halting checkpoints use the version 8 header");

        let (loaded, loaded_adam, step, _, sampler_seed, _) = load_checkpoint(&path).unwrap();
        assert_eq!(step, 4);
        assert_eq!(sampler_seed, Some(0x5EED));
        let recovered = loaded
            .halting
            .as_ref()
            .expect("halting config+head rebuilt");
        assert_eq!(recovered.config.max_visits, 2);
        assert_eq!(recovered.config.threshold, 0.75);
        assert_eq!(recovered.config.ponder_weight, 0.05);
        assert_eq!(recovered.config.min_visits, 2);
        let original = model.halting.as_ref().unwrap();
        assert_eq!(recovered.head.weight, original.head.weight);
        assert_eq!(recovered.head.bias, original.head.bias);
        assert_eq!(loaded_adam.m.len(), model.param_count());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_version_5_checkpoint_without_features_still_loads() {
        use std::io::{Cursor, Read};

        let cfg = F32Config {
            hidden: 8,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            intermediate: 16,
            vocab: 16,
            max_seq: 8,
            rope_theta: 10_000.0,
            eps: 1e-6,
            visits: 1,
            experts: 1,
            tie_embeddings: false,
            attention: crate::model::linear_attention::AttentionPattern::Full,
        };
        let model = F32Model::new_random(cfg, 7);
        let adam = Adam::new(&model);
        let path =
            std::env::temp_dir().join(format!("frs-v6-checkpoint-{}.bin", std::process::id()));
        save_checkpoint(
            &path,
            &model,
            &adam,
            3,
            1.0,
            Precision::F32,
            0x5EED,
            1,
            false,
            false,
        )
        .expect("checkpoint saves");
        let bytes = std::fs::read(&path).unwrap();

        // Locate the version 6 feature block after the block-boundary list,
        // then rewrite the file as a version 5 checkpoint: no feature fields.
        let mut r = Cursor::new(bytes.as_slice());
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, CHECKPOINT_MAGIC);
        let _version = read_u32(&mut r).unwrap();
        let _step = read_u64(&mut r).unwrap();
        let _precision = read_u32(&mut r).unwrap();
        for _ in 0..3 {
            let _ = read_u64(&mut r).unwrap();
        }
        let _tied = read_u32(&mut r).unwrap();
        let _attention = read_u32(&mut r).unwrap();
        let _config = read_config(&mut r, 6).unwrap();
        let _num_blocks = read_u64(&mut r).unwrap();
        let _layers_per_block = read_u64(&mut r).unwrap();
        let boundaries = read_u64(&mut r).unwrap() as usize;
        for _ in 0..boundaries {
            let _ = read_u64(&mut r).unwrap();
        }
        let feature_start = r.position() as usize;
        let feature_end = feature_start + 8; // mtp_present + rirope_present
        let mut legacy = Vec::with_capacity(bytes.len() - 8);
        legacy.extend_from_slice(&bytes[..feature_start]);
        legacy.extend_from_slice(&bytes[feature_end..]);
        legacy[8..12].copy_from_slice(&5u32.to_le_bytes());
        std::fs::write(&path, &legacy).unwrap();

        let (loaded, loaded_adam, step, _, sampler_seed, _) = load_checkpoint(&path).unwrap();
        assert_eq!(step, 3);
        assert_eq!(sampler_seed, Some(0x5EED));
        assert!(loaded.mtp.is_none(), "v5 checkpoint must load without MTP");
        assert!(
            loaded.rope_reindex.is_none(),
            "v5 checkpoint must load without RiRoPE"
        );
        assert_eq!(loaded_adam.m.len(), model.param_count());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn an_epoch_run_that_would_take_months_is_refused() {
        let mut opts = options(1, 1024, 1, None);
        let error = total_steps(0, 50_000, &opts).expect_err("50k epoch steps must be refused");
        assert!(error.to_string().contains("--tokens"));
        opts.tokens = Some(5_000_000);
        assert_eq!(total_steps(0, 50_000, &opts).unwrap(), 4_883);
    }

    #[test]
    fn visit_sampling_stays_in_range_and_is_deterministic() {
        // Same (seed, step) always yields the same depth, so a resumed run
        // and every local-SGD rank see the same sequence.
        for step in 0..500u64 {
            let a = super::sample_visits(42, step, 2, 10);
            let b = super::sample_visits(42, step, 2, 10);
            assert_eq!(a, b, "sampling must be deterministic for step {}", step);
            assert!(
                (2..=10).contains(&a),
                "step {} drew {} outside 2..=10",
                step,
                a
            );
        }
    }

    #[test]
    fn visit_sampling_covers_the_range_and_degenerates_when_pinned() {
        // Over enough steps every value in the range appears; a pinned range
        // (min == max) always returns that value.
        let mut seen = std::collections::BTreeSet::new();
        for step in 0..5_000u64 {
            seen.insert(super::sample_visits(7, step, 2, 6));
        }
        for v in 2..=6 {
            assert!(seen.contains(&v), "value {} never sampled", v);
        }
        assert_eq!(super::sample_visits(7, 123, 4, 4), 4);
    }

    #[test]
    fn visit_sampling_varies_across_steps() {
        // The point of sampling: not every step gets the stored depth.
        let depths: std::collections::BTreeSet<usize> = (0..64)
            .map(|step| super::sample_visits(99, step, 2, 10))
            .collect();
        assert!(
            depths.len() > 1,
            "sampling produced only one depth {:?}",
            depths
        );
    }
}
