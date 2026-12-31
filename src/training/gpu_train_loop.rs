//! CLI/daemon policy for the GPU training path.
//!
//! Mirrors [`crate::training::train_loop`] step for step — the same seeded
//! shuffled window sampler, `batch_size` new windows averaged into one Adam
//! step, the same checkpoint cadence — but the forward, backward and optimizer
//! run on the GPU graph. The
//! checkpoint is still `FRTRAIN1`: GPU weights and Adam moments are read back
//! into an [`F32Model`] and written by the existing writer. There is no second
//! format, so `--device cpu` can resume a GPU run and vice versa.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Once;

use crate::compute::pipeline::WgpuCompute;
use crate::error::{FerrisResError, Result};
use crate::multi_gpu::{
    available_space, check_resume_world_size, default_exchange_dir, MultiGpuError, ShardPlan,
    WeightExchange,
};
use crate::training::checkpoint::{ensure_finite_loss, ensure_step_finite};
use crate::training::f32_trainer::{Adam, F32BlockConfig, F32Model};
use crate::training::gpu_trainer::GpuModel;
use crate::training::sampler::WindowSampler;
use crate::training::ternary::{Precision, TernaryConfig};
use crate::training::train_loop::{
    ensure_checkpoint_features, load_checkpoint, save_checkpoint, total_steps, validate,
    TrainOptions, TrainReport,
};
use crate::training::validation::{write_loss_csv, LossRow, ValidationData};

/// Whether both visits' activations are too large to hold at once.
///
/// Pure so the production threshold is unit-tested without a GPU. The value
/// comes from the T4 measurement in `run`: seq 1024/2 visits peaks at 8.5 GiB
/// and fits; seq 4096/2 visits exhausts a 16 GB card. 2048 is the first
/// power-of-two sequence that must checkpoint.
pub(crate) fn needs_visit_checkpointing(seq_len: usize, visits: usize) -> bool {
    seq_len >= 2048 && visits > 1
}

/// Enable visit-level checkpointing when a forward pass cannot hold every
/// visit's activations at once.
///
/// Long sequences hold every visit's activation buffers at once, and the
/// logits block is allocated on top of them. Measured on a 16 GB T4:
/// seq 1024 (2 visits) peaks at 8.5 GiB and fits; seq 4096 OOMs while
/// allocating the 512 MiB logits block after both visits, even with the
/// attention-backward scratch chunked. Keeping one visit's activations and
/// recomputing them in backward peaks at 9.5 GiB and passes. The threshold
/// sits at 2048 so the production 4096 run never takes the path that does
/// not fit. `FERRISRES_CHECKPOINT_VISITS=0` disables it for a measurement.
///
/// Evaluation shares this decision so it runs the same forward graph the
/// trainer does.
pub(crate) fn configure_visit_checkpointing(model: &mut GpuModel, seq_len: usize, visits: usize) {
    let visits_env = std::env::var("FERRISRES_CHECKPOINT_VISITS").ok();
    let force_off = matches!(
        visits_env.as_deref(),
        Some("0") | Some("false") | Some("FALSE")
    );
    let force_on = matches!(
        visits_env.as_deref(),
        Some("1") | Some("true") | Some("TRUE")
    );
    let long_sequence = needs_visit_checkpointing(seq_len, visits);
    if !force_off && (force_on || long_sequence) {
        model.set_visit_checkpointing(true);
        tracing::info!(
            event = "visit_checkpointing_enabled",
            seq_len,
            visits,
            forced = force_on,
            "visit checkpointing enabled: seq 4096 does not hold both visits' activations"
        );
    }
}

/// Train on the GPU and write the same `FRTRAIN1` checkpoint the CPU path does.
pub async fn run(options: &TrainOptions, tokens: &[u32]) -> Result<TrainReport> {
    validate(options, tokens)?;
    let cfg = options.config;
    // Refuse before creating a device: the point is that no work is done and
    // no checkpoint can be written for an architecture this path cannot run.
    GpuModel::ensure_supported_attention(&cfg)?;
    if options.resume.is_none()
        && options.mtp_loss_weight.is_some()
        && options.precision != Precision::F32
    {
        return Err(FerrisResError::Unsupported(
            "--mtp-loss-weight currently requires --precision f32".to_string(),
        ));
    }
    let ternary_config = TernaryConfig::with_group_size(options.ternary_group_size);
    ternary_config.validate().map_err(FerrisResError::Shape)?;

    let compute = WgpuCompute::new()
        .await
        .map_err(|e| FerrisResError::Device(format!("GPU device for --device gpu: {}", e)))?;
    // Refuse before any allocation or step: a 4096×32768 f32 logits block is
    // 512 MiB and must fit one buffer and one storage binding. Without this the
    // teacher fails as an opaque `wgpu error: Out of Memory` after step 0.
    compute.ensure_logits_fit(options.seq_len, cfg.vocab)?;
    let info = compute.adapter_info();
    tracing::info!(
        event = "gpu_train_device",
        "GPU training on {} ({:?})",
        info.name,
        info.backend
    );
    let device = std::sync::Arc::new(compute.device().clone());
    let queue = std::sync::Arc::new(compute.queue().clone());

    if options.moe_load_balance_weight > 0.0
        && cfg.experts > 1
        && std::env::var_os("FERRISRES_GPU_ROUTING").is_some()
    {
        return Err(FerrisResError::Unsupported(
            "--moe-load-balance-weight currently requires the host MoE routing path; unset FERRISRES_GPU_ROUTING"
                .to_string(),
        ));
    }
    let (mut model, start_step, sampler_seed) = match &options.resume {
        Some(path) => {
            let (
                cpu_model,
                cpu_adam,
                step,
                checkpoint_precision,
                checkpoint_seed,
                checkpoint_world,
            ) = load_checkpoint(path)?;
            check_resume_world_size(checkpoint_world, options.world_size)
                .map_err(|err| FerrisResError::Shape(err.to_string()))?;
            if checkpoint_precision != options.precision {
                return Err(FerrisResError::PrecisionMismatch(format!(
                    "checkpoint {} was trained with --precision {} but this run uses --precision {}; refusing to mix precisions",
                    path.display(),
                    checkpoint_precision,
                    options.precision
                )));
            }
            if cpu_model.config != cfg {
                return Err(FerrisResError::Shape(format!(
                    "checkpoint {} has config {:?} but the CLI flags build {:?}",
                    path.display(),
                    cpu_model.config,
                    cfg
                )));
            }
            if cpu_model.block_config != F32BlockConfig::plain() {
                return Err(FerrisResError::Unsupported(format!(
                    "checkpoint {} uses block boundaries; the GPU trainer is plain-only",
                    path.display()
                )));
            }
            // Loop scope: the checkpoint is authoritative. A repeated
            // --loop-range must match what was stored; omitting it keeps the
            // stored scope. Changing the scope mid-run is refused by name.
            if let Some((start, end)) = options.loop_range {
                let stored = &cpu_model.loop_groups;
                let matches = stored.len() == 1
                    && stored[0].start == start
                    && stored[0].end == end
                    && stored[0].visits == cfg.visits;
                if !matches {
                    return Err(FerrisResError::Unsupported(format!(
                        "checkpoint {} stores loop scope {:?} but --loop-range {}..{} was given; \
                         resume with the stored scope or start a fresh run",
                        path.display(),
                        stored,
                        start,
                        end
                    )));
                }
            }
            if let Some(schedule) = &options.loop_schedule {
                let stored = &cpu_model.loop_groups;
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
            ensure_checkpoint_features(path, &cpu_model, options)?;
            if cpu_model.mtp.is_some() && options.precision != Precision::F32 {
                return Err(FerrisResError::Unsupported(format!(
                    "checkpoint {} contains an MTP module, which currently requires --precision f32 (this run uses {})",
                    path.display(),
                    options.precision.as_str()
                )));
            }
            let mut model = GpuModel::from_f32_model_with_precision(
                std::sync::Arc::clone(&device),
                std::sync::Arc::clone(&queue),
                &cpu_model,
                options.precision,
                ternary_config,
            )?;
            restore_adam(&mut model, &cpu_model, &cpu_adam)?;
            tracing::info!(
                event = "resuming_checkpoint_step",
                "Resuming {} at step {}",
                path.display(),
                step
            );
            (model, step, checkpoint_seed.unwrap_or(options.seed))
        }
        None => {
            let mut cpu_model =
                crate::training::f32_trainer::F32Model::new_random(cfg, options.seed);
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
                cpu_model.loop_groups = vec![group];
            }
            if let Some(schedule) = &options.loop_schedule {
                cpu_model.loop_groups =
                    crate::model::cpu_block_attn_res::loop_groups_from_schedule(
                        schedule,
                        cfg.visits,
                        cfg.num_layers,
                    )?;
            }
            if let Some(weight) = options.mtp_loss_weight {
                // Same seed derivation as the CPU training loop, so a GPU run
                // initializes the MTP projection identically to a CPU run.
                cpu_model.set_mtp(weight, options.seed ^ 0x4D5450_5F48_4541);
            }
            if let Some(block_size) = options.rirope_block_size {
                // RiRoPE reindexing is part of the model: set it before the
                // parameter upload so the GPU path starts from the same spec
                // the CPU trainer would use.
                cpu_model.set_rope_reindex(Some(crate::training::rirope::RopeReindexSpec {
                    kind: crate::training::rirope::ReindexKind::BlockLocal,
                    block_size,
                    anchor_stride: options.rirope_anchor_stride,
                }));
            }
            let model = GpuModel::from_f32_model_with_precision(
                std::sync::Arc::clone(&device),
                std::sync::Arc::clone(&queue),
                &cpu_model,
                options.precision,
                ternary_config,
            )?;
            (model, 0, options.seed)
        }
    };

    // With per-step visit sampling the deepest possible step decides whether
    // one graph can hold every visit's activations, not the configured depth.
    let effective_max_visits = options
        .visit_sample
        .map(|(_, max)| max)
        .unwrap_or(cfg.visits);
    configure_visit_checkpointing(&mut model, options.seq_len, effective_max_visits);
    if effective_max_visits >= 4 {
        // The constructor only enables checkpointing from `config.visits`;
        // a sampled maximum above that needs it explicitly.
        model.set_visit_checkpointing(true);
    }
    let mut visit_rng_state = options.visit_sample.map(|(lo, hi)| {
        assert!(
            lo >= 1 && lo <= hi,
            "visit sample range must satisfy 1 <= min <= max"
        );
        (lo, hi)
    });

    model.moe_load_balance_weight = options.moe_load_balance_weight;
    if options.moe_load_balance_weight > 0.0 && cfg.experts > 1 {
        tracing::info!(
            event = "moe_load_balance_enabled",
            weight = options.moe_load_balance_weight,
            experts = cfg.experts,
            "MoE load-balance auxiliary loss enabled"
        );
    }

    // Opt-in global-norm clipping. `0.0` leaves the step path untouched.
    model.grad_clip = options.grad_clip;
    if model.grad_clip > 0.0 {
        tracing::info!(
            event = "gradient_clip_enabled",
            grad_clip = model.grad_clip,
            "global L2 gradient clipping at {}",
            model.grad_clip
        );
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
    let sampler = WindowSampler::new(
        sampler_seed,
        windows_per_epoch,
        options.batch_size * options.world_size.max(1),
    );
    let plan = if options.world_size > 1 {
        Some(
            ShardPlan::new(options.world_size, options.rank, sampler_seed)
                .map_err(multi_gpu_error)?,
        )
    } else {
        None
    };
    let exchange = if options.world_size > 1 {
        Some(build_exchange(options)?)
    } else {
        None
    };
    let terminate = install_sigterm_handler();
    let total_step = total_steps(start_step, windows_per_epoch, options)?;
    let before = model.read_param("embed")?;

    let mut initial_loss = f32::NAN;
    let mut final_loss = f32::NAN;
    let mut final_val_loss: Option<f32> = None;
    let mut loss_rows: Vec<LossRow> = Vec::new();
    let mut completed_step = start_step;

    for step in (start_step + 1)..=total_step {
        let step_started = std::time::Instant::now();
        if let Some((lo, hi)) = visit_rng_state {
            let r = crate::training::train_loop::sample_visits(options.seed, step, lo, hi);
            model.set_visits_this_step(r);
            tracing::info!(
                event = "visit_sample",
                step,
                visits = r,
                "sampled loop depth"
            );
            println!("visit_sample: step={} visits={}", step, r);
        }
        let mut ms_forward = 0.0f64;
        let mut ms_backward = 0.0f64;
        let mut ms_accumulate = 0.0f64;
        let mut ms_adam = 0.0f64;
        let mut ms_reset = 0.0f64;
        let mut ms_refresh = 0.0f64;
        let mut refresh_stats = crate::training::gpu_trainer::RefreshStats::default();
        let mut ms_checkpoint = 0.0f64;
        let mut ms_exchange = 0.0f64;
        let windows = match &plan {
            Some(plan) => sharded_windows(&sampler, plan, step, options.batch_size),
            None => sampler.windows_for_step(step),
        };
        let mut step_loss = 0.0f32;
        let mut step_layer_stats: Option<Vec<(usize, f32, f32)>> = None;

        for (b, &window) in windows.iter().enumerate() {
            let begin = window * options.seq_len;
            let input = &tokens[begin..begin + options.seq_len];

            let t = std::time::Instant::now();
            let (_logits_node, loss_node) = model.forward(input)?;
            ms_forward += t.elapsed().as_secs_f64() * 1e3;

            // Read the ternary diagnostics now, while this forward pass's
            // activation trace is still alive. `clear_activations()` runs after
            // the backward pass, and reading the trace later is what produced
            // `output_norm=NaN` on every logged step of the looped-MoE run.
            if options.precision == Precision::Ternary && b + 1 == options.batch_size {
                step_layer_stats = Some(model.ternary_layer_stats()?);
            }

            // The GPU already records the loss value; read it directly instead of
            // copying all logits back to the CPU and recomputing softmax.
            let loss = model.read_scalar(loss_node)?;
            if let Err(error) = ensure_finite_loss(step, loss) {
                note_last_finite_checkpoint(&options.output);
                return Err(error);
            }
            step_loss += loss;

            let t = std::time::Instant::now();
            model.backward(loss_node)?;
            // The activations are dead once the backward pass has run. Free
            // them before the accumulation buffers are allocated: a looped
            // forward holds ten visits of every activation, and keeping them
            // alive through the first accumulation is what pushed a T4 out of
            // memory.
            model.clear_activations();
            ms_backward += t.elapsed().as_secs_f64() * 1e3;

            let t = std::time::Instant::now();
            model.accumulate_grads()?;
            ms_accumulate += t.elapsed().as_secs_f64() * 1e3;
        }

        // MoE gate statistics: one line per routing site per rank and step, so
        // the M0 gate can check that expert utilisation does not collapse.
        // Routing stats are recorded during the forward visits only; backward
        // recomputation must not append duplicate lines.
        if cfg.experts > 1 {
            for stats in model.routing_stats() {
                let frac: Vec<String> = stats
                    .expert_counts
                    .iter()
                    .map(|c| format!("{:.3}", *c as f32 / stats.tokens.max(1) as f32))
                    .collect();
                let gate_prob_mean = stats.gate_prob_sum / stats.tokens.max(1) as f32;
                println!(
                    "moe_gate: step={} rank={}/{} application={} expert_frac={} gate_prob_mean={:.4} balance_loss={:.4} usage_entropy={:.4}",
                    step,
                    options.rank,
                    options.world_size,
                    stats.application,
                    frac.join("/"),
                    gate_prob_mean,
                    stats.load_balance_loss,
                    stats.usage_entropy
                );
            }
        }

        let mean_loss = step_loss / options.batch_size as f32;
        if step == start_step + 1 {
            initial_loss = mean_loss;
        }
        final_loss = mean_loss;

        // Guard before the optimizer update: a diverged step must not move the
        // parameters or overwrite the last good checkpoint.
        if let Err(error) = ensure_step_finite(step, mean_loss, step_layer_stats.as_deref()) {
            note_last_finite_checkpoint(&options.output);
            return Err(error);
        }

        let t = std::time::Instant::now();
        model.step_accumulated(options.learning_rate, options.batch_size as u32)?;
        ms_adam += t.elapsed().as_secs_f64() * 1e3;

        let t = std::time::Instant::now();
        model.reset_accumulators()?;
        ms_reset += t.elapsed().as_secs_f64() * 1e3;

        // Refresh the forward-only weights from the updated f32 master. The
        // next forward pass therefore trains through the quantiser (STE).
        // `--ternary-refresh-every 1` refreshes after every step, which is the
        // historical behaviour; the default lags the quantised copy and keeps
        // the STE master receiving every gradient.
        let t = std::time::Instant::now();
        if should_refresh(step, total_step, options.ternary_refresh_every) {
            refresh_stats = model.refresh_forward_weights_timed(options.ternary_quantise_device)?;
        }
        ms_refresh += t.elapsed().as_secs_f64() * 1e3;

        // Local-SGD sync. Every rank reaches this on the same global step, so
        // the barrier is deterministic. Rank 0 averages the whole f32 vectors
        // and writes the result; every rank then loads the same bytes back.
        // Adam moments describe a different data shard after the average, so
        // they are reset unless a future mode averages them explicitly.
        if let Some(exchange) = &exchange {
            if step % options.average_every == 0 || step == total_step {
                let t = std::time::Instant::now();
                let local = model.flat_weights()?;
                let averaged = exchange
                    .round_and_cleanup(step, &local)
                    .map_err(multi_gpu_error)?;
                model.load_flat_weights(&averaged)?;
                model.adam.reset_state()?;
                ms_exchange += t.elapsed().as_secs_f64() * 1e3;
                if options.rank == 0 {
                    tracing::info!(
                        event = "local_sgd_sync",
                        step,
                        world_size = options.world_size,
                        bytes = averaged.len() * std::mem::size_of::<f32>(),
                        exchange_ms = ms_exchange,
                        "local-SGD averaged weights over {} ranks at step {} ({:.1} ms)",
                        options.world_size,
                        step,
                        ms_exchange
                    );
                }
            }
        }

        let should_validate = options.rank == 0
            && options.val_data.is_some()
            && options.val_every > 0
            && (step % options.val_every == 0 || step == total_step);
        let val_loss = if should_validate {
            let data = options.val_data.as_ref().expect("checked above");
            let value = validation_loss(&mut model, data, options, step)?;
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

        if options.rank == 0 && options.checkpoint_every > 0 && step % options.checkpoint_every == 0
        {
            let t = std::time::Instant::now();
            if let Err(error) = save_gpu_checkpoint(
                &options.output,
                &model,
                step,
                mean_loss,
                options.precision,
                sampler.seed(),
                options.world_size,
                options.latent_bf16,
                options.adam_int8,
            ) {
                note_last_finite_checkpoint(&options.output);
                return Err(error);
            }
            ms_checkpoint += t.elapsed().as_secs_f64() * 1e3;
        }

        let total_ms = step_started.elapsed().as_secs_f64() * 1e3;
        let tokens = (options.batch_size as u64) * (options.seq_len as u64);
        let log_now =
            options.log_every > 0 && (step % options.log_every == 0 || step == total_step);
        if log_now && options.rank != 0 {
            // Other ranks log the step only. Loss and validation belong to
            // rank 0 so a multi-rank run has one authoritative log.
            tracing::info!(
                event = "train_rank_step",
                step,
                total_step,
                rank = options.rank,
                world_size = options.world_size,
                elapsed_ms = total_ms,
                "rank {}/{} step {}/{}",
                options.rank,
                options.world_size,
                step,
                total_step
            );
        }
        if log_now && options.rank == 0 {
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
                backward_ms = ms_backward,
                accumulate_ms = ms_accumulate,
                adam_ms = ms_adam,
                reset_ms = ms_reset,
                refresh_ms = ms_refresh,
                refresh_read_ms = refresh_stats.read_ms,
                refresh_quantise_ms = refresh_stats.quantise_ms,
                refresh_upload_ms = refresh_stats.upload_ms,
                refresh_tensors = refresh_stats.tensors,
                refresh_bytes_read = refresh_stats.bytes_read,
                refresh_bytes_written = refresh_stats.bytes_written,
                refresh_device = refresh_stats.used_device,
                refresh_device_bytes = refresh_stats.device_bytes,
                checkpoint_ms = ms_checkpoint,
                exchange_ms = ms_exchange,
                tokens_per_s = tokens as f64 / (total_ms / 1e3),
                "step timing: total={:.1}ms fwd={:.1} bwd={:.1} acc={:.1} adam={:.1} reset={:.1} refresh={:.1} (read={:.1} quant={:.1} upload={:.1}, {} tensors, {}/{} B, device={} {} B) ckpt={:.1} exchange={:.1}",
                total_ms,
                ms_forward,
                ms_backward,
                ms_accumulate,
                ms_adam,
                ms_reset,
                ms_refresh,
                refresh_stats.read_ms,
                refresh_stats.quantise_ms,
                refresh_stats.upload_ms,
                refresh_stats.tensors,
                refresh_stats.bytes_read,
                refresh_stats.bytes_written,
                refresh_stats.used_device,
                refresh_stats.device_bytes,
                ms_checkpoint,
                ms_exchange
            );
            if options.precision == Precision::Ternary {
                for &(layer, zero_fraction, output_norm) in
                    step_layer_stats.as_deref().unwrap_or(&[])
                {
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
        }
        completed_step = step;
        if terminate.load(Ordering::SeqCst) {
            tracing::warn!(
                event = "sigterm_graceful_stop",
                step,
                rank = options.rank,
                world_size = options.world_size,
                "SIGTERM: finishing at the last completed step; the checkpoint writer is atomic"
            );
            break;
        }
    }

    if options.rank == 0 {
        if let Err(error) = save_gpu_checkpoint(
            &options.output,
            &model,
            completed_step,
            final_loss,
            options.precision,
            sampler.seed(),
            options.world_size,
            options.latent_bf16,
            options.adam_int8,
        ) {
            note_last_finite_checkpoint(&options.output);
            return Err(error);
        }
        write_loss_csv(&options.output, &loss_rows)?;
    }

    let after = model.read_param("embed")?;
    let steps_run = completed_step - start_step;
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
        total_step: completed_step,
        params_changed: before != after,
        parameter_count: options.config.param_count(),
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

/// Mean held-out NLL on the GPU path.
///
/// Runs a forward pass per fixed validation window, reads the logits back and
/// scores them on the CPU exactly as training does. It never calls `backward`
/// and drops the activations immediately, so no validation gradient can reach
/// the optimizer.
fn validation_loss(
    model: &mut GpuModel,
    data: &ValidationData,
    options: &TrainOptions,
    step: u64,
) -> Result<f32> {
    let losses = validation_window_losses(model, data, options.seq_len, step)?;
    Ok(losses.iter().sum::<f32>() / losses.len() as f32)
}

/// Per-window held-out NLL for the fixed validation windows.
///
/// The training, GPU and native-evaluation paths all call this one loop, so
/// there is a single definition of "the exact training forward on a validation
/// window". It never calls `backward` and drops the activations immediately, so
/// no validation gradient can reach the optimizer.
pub(crate) fn validation_window_losses(
    model: &mut GpuModel,
    data: &ValidationData,
    seq_len: usize,
    step: u64,
) -> Result<Vec<f32>> {
    let mut losses = Vec::with_capacity(data.window_count(seq_len));
    for window in data.windows(seq_len) {
        let (_logits_node, loss_node) = model.forward(window)?;
        let loss = model.read_scalar(loss_node)?;
        ensure_finite_loss(step, loss)?;
        model.clear_activations();
        losses.push(loss);
    }
    assert!(
        !losses.is_empty(),
        "validation data was validated to have one window"
    );
    Ok(losses)
}

/// On divergence, say which on-disk checkpoint is the usable one. The writer
/// only ever renames a finite checkpoint into place, so this is a report, not
/// a rollback: the previous good file was never overwritten.
fn note_last_finite_checkpoint(path: &PathBuf) {
    match load_checkpoint(path) {
        Ok((_, _, step, _, _, _)) => tracing::error!(
            event = "training_diverged_kept_checkpoint",
            step,
            path = %path.display(),
            "Training aborted; the last finite checkpoint is step {} at {}",
            step,
            path.display()
        ),
        Err(error) => tracing::error!(
            event = "training_diverged_no_checkpoint",
            path = %path.display(),
            "Training aborted with no usable checkpoint at {}: {}",
            path.display(),
            error
        ),
    }
}

/// Build the `FRTRAIN1` writer's [`Adam`] from the GPU optimizer state. Reads
/// one tensor at a time; only called at checkpoint boundaries.
fn save_gpu_checkpoint(
    path: &PathBuf,
    model: &GpuModel,
    step: u64,
    loss: f32,
    precision: Precision,
    sampler_seed: u64,
    world_size: usize,
    latent_bf16: bool,
    adam_int8: bool,
) -> Result<()> {
    let cpu = model.to_f32_model()?;
    let mut m = Vec::with_capacity(cpu.param_count());
    let mut v = Vec::with_capacity(cpu.param_count());
    for (name, values) in cpu.tensors() {
        let (mt, vt) = model.adam.read_state(&name, values.len())?;
        m.extend_from_slice(&mt);
        v.extend_from_slice(&vt);
    }
    let adam = Adam {
        m,
        v,
        t: model.adam.timestep(),
    };
    save_checkpoint(
        path,
        &cpu,
        &adam,
        step,
        loss,
        precision,
        sampler_seed,
        world_size,
        latent_bf16,
        adam_int8,
    )?;
    tracing::info!(
        event = "checkpoint_saved_step_path",
        "Checkpoint saved: step={} path={}",
        step,
        path.display()
    );
    Ok(())
}

fn restore_adam(model: &mut GpuModel, cpu: &F32Model, adam: &Adam) -> Result<()> {
    let mut offset = 0usize;
    for (name, values) in cpu.tensors() {
        let n = values.len();
        if offset + n > adam.m.len() || offset + n > adam.v.len() {
            return Err(FerrisResError::Shape(format!(
                "checkpoint Adam state is shorter than the model at tensor `{}`",
                name
            )));
        }
        model.adam.load_state(
            &name,
            &adam.m[offset..offset + n],
            &adam.v[offset..offset + n],
        )?;
        offset += n;
    }
    model.adam.set_timestep(adam.t);
    Ok(())
}

/// Whether this optimizer step refreshes the shipping-precision forward copy.
///
/// `refresh_every <= 1` refreshes after every step, which is the historical
/// behaviour and the reference for "N=1 is identical". `refresh_every = N`
/// refreshes on steps N, 2N, …. The final step always refreshes so a resumed
/// run starts from a copy that reflects the checkpoint's master.
fn should_refresh(step: u64, total_step: u64, refresh_every: u64) -> bool {
    refresh_every <= 1 || step % refresh_every == 0 || step == total_step
}

/// The slice of one global step's windows this rank owns.
///
/// The sampler is constructed with `batch_size * world_size` windows per step,
/// and [`ShardPlan`] chooses which contiguous slice this rank takes. The plan's
/// rotation is deterministic, so ranks are disjoint at every step and a resume
/// reproduces the same windows.
fn sharded_windows(
    sampler: &WindowSampler,
    plan: &ShardPlan,
    global_step: u64,
    batch_size: usize,
) -> Vec<usize> {
    let windows = sampler.windows_for_step(global_step);
    let slot = (plan.batch_index(global_step) % plan.world_size() as u64) as usize;
    let start = slot * batch_size;
    windows[start..start + batch_size].to_vec()
}

/// Resolve the exchange directory and refuse to start when one round cannot
/// fit. A default `/dev/shm` directory that is too small falls back to the
/// system temp directory, which is normally disk-backed.
///
/// The barrier deadline is [`TrainOptions::exchange_timeout`], set by
/// `--exchange-timeout`: the historical 60 s when the flag is absent.
fn build_exchange(options: &TrainOptions) -> Result<WeightExchange> {
    let world_size = options.world_size;
    let weights_bytes = options.config.param_count() * std::mem::size_of::<f32>();
    // rank files + rank 0's average
    let needed = (world_size as u64 + 1) * weights_bytes as u64;
    let mut dir = options
        .exchange_dir
        .clone()
        .unwrap_or_else(|| default_exchange_dir(options.seed, world_size));
    if let Err(source) = std::fs::create_dir_all(&dir) {
        return Err(multi_gpu_error(MultiGpuError::Io {
            path: dir.display().to_string(),
            source,
        }));
    }
    if let Some(available) = available_space(&dir) {
        if available < needed {
            if dir.starts_with("/dev/shm") {
                let fallback = std::env::temp_dir().join(
                    dir.file_name()
                        .map(|name| name.to_os_string())
                        .unwrap_or_else(|| "ferrisres-exchange".into()),
                );
                tracing::warn!(
                    event = "exchange_dir_fallback",
                    from = %dir.display(),
                    to = %fallback.display(),
                    needed,
                    available,
                    "exchange directory has {available} bytes but one round needs {needed}; \
                     falling back to {}",
                    fallback.display()
                );
                dir = fallback;
                std::fs::create_dir_all(&dir).map_err(|source| {
                    multi_gpu_error(MultiGpuError::Io {
                        path: dir.display().to_string(),
                        source,
                    })
                })?;
            }
        }
    }
    if let Some(available) = available_space(&dir) {
        if available < needed {
            return Err(multi_gpu_error(MultiGpuError::InsufficientExchangeSpace {
                dir: dir.display().to_string(),
                needed,
                available,
                world_size,
            }));
        }
    }
    WeightExchange::new(dir, world_size, options.rank, options.exchange_timeout)
        .map_err(multi_gpu_error)
}

fn multi_gpu_error(error: MultiGpuError) -> FerrisResError {
    FerrisResError::Device(error.to_string())
}

static TERMINATE: AtomicBool = AtomicBool::new(false);
static INSTALL_SIGNAL_HANDLER: Once = Once::new();

extern "C" fn note_sigterm(_signal: i32) {
    TERMINATE.store(true, Ordering::SeqCst);
}

/// Install SIGTERM/SIGINT handlers once, so a killed multi-rank run stops at a
/// step boundary instead of in the middle of an exchange. The checkpoint writer
/// is already atomic (temporary file plus rename), so even SIGKILL cannot leave
/// a half-written checkpoint.
fn install_sigterm_handler() -> &'static AtomicBool {
    INSTALL_SIGNAL_HANDLER.call_once(|| {
        extern "C" {
            fn signal(signal: i32, handler: extern "C" fn(i32)) -> usize;
        }
        unsafe {
            signal(15, note_sigterm);
            signal(2, note_sigterm);
        }
    });
    &TERMINATE
}

#[cfg(test)]
mod tests {
    use super::{build_exchange, sharded_windows, should_refresh};
    use crate::model::linear_attention::AttentionPattern;
    use crate::multi_gpu::ShardPlan;
    use crate::training::f32_trainer::F32Config;
    use crate::training::sampler::WindowSampler;
    use crate::training::ternary::Precision;
    use crate::training::train_loop::TrainOptions;
    use std::collections::BTreeSet;
    use std::time::Duration;

    fn exchange_options(dir: &std::path::Path, exchange_timeout: Duration) -> TrainOptions {
        TrainOptions {
            loop_range: None,
            loop_schedule: None,
            config: F32Config {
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
                attention: AttentionPattern::Full,
            },
            seq_len: 8,
            batch_size: 1,
            epochs: 0,
            tokens: Some(8),
            val_data: None,
            val_every: 0,
            learning_rate: 1e-3,
            seed: 1,
            checkpoint_every: 0,
            output: dir.join("unused.bin"),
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
            world_size: 2,
            exchange_dir: Some(dir.to_path_buf()),
            average_every: 100,
            exchange_timeout,
            grad_clip: 0.0,
            visit_sample: None,
            latent_bf16: false,
            adam_int8: false,
        }
    }

    #[test]
    fn exchange_barrier_uses_the_configured_timeout() {
        let dir =
            std::env::temp_dir().join(format!("ferrisres-exchange-timeout-{}", std::process::id()));
        let exchange = build_exchange(&exchange_options(&dir, Duration::from_secs(300)))
            .expect("construct the exchange");
        assert_eq!(
            exchange.timeout(),
            Duration::from_secs(300),
            "the CLI's --exchange-timeout must reach WeightExchange"
        );
        assert_eq!(exchange.dir(), dir.as_path());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn refresh_every_one_is_every_step() {
        for step in 1..=7 {
            assert!(should_refresh(step, 7, 1), "step {step}");
            assert!(should_refresh(step, 7, 0), "zero means every step");
        }
    }

    #[test]
    fn refresh_every_n_lags_the_copy() {
        for step in 1..=19u64 {
            assert_eq!(should_refresh(step, 100, 10), step % 10 == 0, "step {step}");
        }
        // The last step is always refreshed, even when it is not a multiple.
        assert!(should_refresh(23, 23, 10));
    }

    #[test]
    fn sharded_windows_are_disjoint_and_cover_each_global_step() {
        let world = 3usize;
        let batch = 4usize;
        let sampler = WindowSampler::new(7, 10_000, batch * world);
        let plans: Vec<ShardPlan> = (0..world)
            .map(|rank| ShardPlan::new(world, rank, 7).unwrap())
            .collect();

        let mut all = BTreeSet::new();
        for step in 1..=40u64 {
            let mut owned = BTreeSet::new();
            for plan in &plans {
                let windows = sharded_windows(&sampler, plan, step, batch);
                assert_eq!(windows.len(), batch);
                for window in windows {
                    assert!(
                        owned.insert(window),
                        "step {step}: two ranks share a window"
                    );
                    assert!(
                        all.insert(window),
                        "step {step}: a window repeats across steps"
                    );
                }
            }
            assert_eq!(owned.len(), world * batch);
        }
        assert_eq!(all.len(), 40 * world * batch);
    }

    #[test]
    fn one_rank_matches_the_unsharded_sampler() {
        let batch = 5usize;
        let sampler = WindowSampler::new(99, 1_000, batch);
        let plan = ShardPlan::new(1, 0, 99).unwrap();
        for step in 1..=20u64 {
            assert_eq!(
                sharded_windows(&sampler, &plan, step, batch),
                sampler.windows_for_step(step),
                "single-rank step {step} changed"
            );
        }
    }

    #[test]
    fn long_sequences_checkpoint_visits_and_short_ones_do_not() {
        // The T4 measurement: 1024/2 fits at 8.5 GiB, 4096/2 needs 9.5 GiB
        // only with one visit held. 2048 is the first sequence that must.
        assert!(!super::needs_visit_checkpointing(1024, 2));
        assert!(!super::needs_visit_checkpointing(2047, 2));
        assert!(super::needs_visit_checkpointing(2048, 2));
        assert!(super::needs_visit_checkpointing(4096, 2));
        // A single visit has nothing to checkpoint.
        assert!(!super::needs_visit_checkpointing(4096, 1));
    }
}
