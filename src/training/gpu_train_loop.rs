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

use crate::compute::pipeline::WgpuCompute;
use crate::error::{FerrisResError, Result};
use crate::training::checkpoint::{ensure_finite_loss, ensure_step_finite};
use crate::training::f32_trainer::{Adam, F32BlockConfig, F32Model};
use crate::training::gpu_trainer::GpuModel;
use crate::training::sampler::WindowSampler;
use crate::training::ternary::{Precision, TernaryConfig};
use crate::training::train_loop::{
    load_checkpoint, save_checkpoint, total_steps, validate, TrainOptions, TrainReport,
};
use crate::training::validation::{write_loss_csv, LossRow, ValidationData};

/// Train on the GPU and write the same `FRTRAIN1` checkpoint the CPU path does.
pub async fn run(options: &TrainOptions, tokens: &[u32]) -> Result<TrainReport> {
    validate(options, tokens)?;
    let cfg = options.config;
    // Refuse before creating a device: the point is that no work is done and
    // no checkpoint can be written for an architecture this path cannot run.
    GpuModel::ensure_supported_attention(&cfg)?;
    if options.rirope_block_size.is_some() && options.resume.is_some() {
        return Err(FerrisResError::Unsupported(
            "--rirope-block-size cannot be combined with --resume: position\n\
             reindexing must be native from the first training step; start a\n\
             fresh run or continue the checkpoint as-is"
                .to_string(),
        ));
    }
    if options.mtp_loss_weight.is_some() && options.resume.is_some() {
        return Err(FerrisResError::Unsupported(
            "--mtp-loss-weight cannot be combined with --resume: the MTP module\n\
             must be present from the first training step; add it to a fresh run\n\
             or continue the checkpoint as-is"
                .to_string(),
        ));
    }
    if options.mtp_loss_weight.is_some() && options.precision != Precision::F32 {
        return Err(FerrisResError::Unsupported(
            "--mtp-loss-weight currently requires --precision f32".to_string(),
        ));
    }
    let ternary_config = TernaryConfig::with_group_size(options.ternary_group_size);
    ternary_config.validate().map_err(FerrisResError::Shape)?;

    let compute = WgpuCompute::new()
        .await
        .map_err(|e| FerrisResError::Device(format!("GPU device for --device gpu: {}", e)))?;
    let info = compute.adapter_info();
    tracing::info!(
        event = "gpu_train_device",
        "GPU training on {} ({:?})",
        info.name,
        info.backend
    );
    let device = std::sync::Arc::new(compute.device().clone());
    let queue = std::sync::Arc::new(compute.queue().clone());

    let (mut model, start_step, sampler_seed) = match &options.resume {
        Some(path) => {
            let (cpu_model, cpu_adam, step, checkpoint_precision, checkpoint_seed) =
                load_checkpoint(path)?;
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
            let mut cpu_model = crate::training::f32_trainer::F32Model::new_random(cfg, options.seed);
            if let Some(weight) = options.mtp_loss_weight {
                // Same seed derivation as the CPU training loop, so a GPU run
                // initializes the MTP projection identically to a CPU run.
                cpu_model.set_mtp(weight, options.seed ^ 0x4D5450_5F48_4541);
            }
            if let Some(block_size) = options.rirope_block_size {
                // RiRoPE reindexing is part of the model: set it before the
                // parameter upload so the GPU path starts from the same spec
                // the CPU trainer would use.
                cpu_model.set_rope_reindex(Some(
                    crate::training::rirope::RopeReindexSpec {
                        kind: crate::training::rirope::ReindexKind::BlockLocal,
                        block_size,
                        anchor_stride: options.rirope_anchor_stride,
                    },
                ));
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
    let before = model.read_param("embed")?;

    let mut initial_loss = f32::NAN;
    let mut final_loss = f32::NAN;
    let mut final_val_loss: Option<f32> = None;
    let mut loss_rows: Vec<LossRow> = Vec::new();

    for step in (start_step + 1)..=total_step {
        let step_started = std::time::Instant::now();
        let mut ms_forward = 0.0f64;
        let mut ms_backward = 0.0f64;
        let mut ms_accumulate = 0.0f64;
        let mut ms_adam = 0.0f64;
        let mut ms_reset = 0.0f64;
        let mut ms_refresh = 0.0f64;
        let mut refresh_stats = crate::training::gpu_trainer::RefreshStats::default();
        let mut ms_checkpoint = 0.0f64;
        let windows = sampler.windows_for_step(step);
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

        let should_validate = options.val_data.is_some()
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

        if options.checkpoint_every > 0 && step % options.checkpoint_every == 0 {
            let t = std::time::Instant::now();
            if let Err(error) = save_gpu_checkpoint(
                &options.output,
                &model,
                step,
                mean_loss,
                options.precision,
                sampler.seed(),
            ) {
                note_last_finite_checkpoint(&options.output);
                return Err(error);
            }
            ms_checkpoint += t.elapsed().as_secs_f64() * 1e3;
        }

        let total_ms = step_started.elapsed().as_secs_f64() * 1e3;
        let tokens = (options.batch_size as u64) * (options.seq_len as u64);
        if options.log_every > 0 && (step % options.log_every == 0 || step == total_step) {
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
                tokens_per_s = tokens as f64 / (total_ms / 1e3),
                "step timing: total={:.1}ms fwd={:.1} bwd={:.1} acc={:.1} adam={:.1} reset={:.1} refresh={:.1} (read={:.1} quant={:.1} upload={:.1}, {} tensors, {}/{} B, device={} {} B) ckpt={:.1}",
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
                ms_checkpoint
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
    }

    if let Err(error) = save_gpu_checkpoint(
        &options.output,
        &model,
        total_step,
        final_loss,
        options.precision,
        sampler.seed(),
    ) {
        note_last_finite_checkpoint(&options.output);
        return Err(error);
    }
    write_loss_csv(&options.output, &loss_rows)?;

    let after = model.read_param("embed")?;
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
    let mut total = 0.0f32;
    let mut count = 0u32;
    for window in data.windows(options.seq_len) {
        let (_logits_node, loss_node) = model.forward(window)?;
        let loss = model.read_scalar(loss_node)?;
        ensure_finite_loss(step, loss)?;
        model.clear_activations();
        total += loss;
        count += 1;
    }
    assert!(
        count > 0,
        "validation data was validated to have one window"
    );
    Ok(total / count as f32)
}

/// On divergence, say which on-disk checkpoint is the usable one. The writer
/// only ever renames a finite checkpoint into place, so this is a report, not
/// a rollback: the previous good file was never overwritten.
fn note_last_finite_checkpoint(path: &PathBuf) {
    match load_checkpoint(path) {
        Ok((_, _, step, _, _)) => tracing::error!(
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
    save_checkpoint(path, &cpu, &adam, step, loss, precision, sampler_seed)?;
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

#[cfg(test)]
mod tests {
    use super::should_refresh;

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
}
