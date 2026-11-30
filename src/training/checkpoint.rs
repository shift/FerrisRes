//! Finite-checkpoint and divergence guards shared by both training loops.
//!
//! A training run must never leave a checkpoint that cannot be loaded, and it
//! must stop as soon as a metric becomes non-finite. These helpers are the one
//! place that decides what "finite enough to keep" means, so the CPU and GPU
//! paths cannot drift apart.

use crate::error::{FerrisResError, Result};
use crate::training::f32_trainer::Adam;

fn diverged(step: u64, metric: impl Into<String>, value: f32) -> FerrisResError {
    FerrisResError::TrainingDiverged {
        step,
        metric: metric.into(),
        value,
    }
}

/// Reject a non-finite loss before it is logged, checkpointed or fed back into
/// the optimizer.
pub(crate) fn ensure_finite_loss(step: u64, loss: f32) -> Result<()> {
    if loss.is_finite() {
        Ok(())
    } else {
        Err(diverged(step, "loss", loss))
    }
}

/// Reject a non-finite layer output norm. `stats` is the
/// `(layer, zero_fraction, output_norm)` tuple returned by the ternary
/// diagnostic; a layer whose output norm is NaN has already blown up even if
/// the scalar loss still looks plausible.
pub(crate) fn ensure_finite_layer_norms(
    step: u64,
    stats: Option<&[(usize, f32, f32)]>,
) -> Result<()> {
    for &(layer, _zero_fraction, output_norm) in stats.unwrap_or_default() {
        if !output_norm.is_finite() {
            return Err(diverged(step, format!("L{layer}.output_norm"), output_norm));
        }
    }
    Ok(())
}

/// Check both metrics the loop can observe for one step.
pub(crate) fn ensure_step_finite(
    step: u64,
    loss: f32,
    stats: Option<&[(usize, f32, f32)]>,
) -> Result<()> {
    ensure_finite_loss(step, loss)?;
    ensure_finite_layer_norms(step, stats)
}

/// Reject a checkpoint whose parameters or Adam moments contain a non-finite
/// value. The loss is not stored in the file, but it is the metric that made
/// the step untrustworthy, so it is checked first.
pub(crate) fn ensure_finite_state(
    step: u64,
    tensors: &[(String, &[f32])],
    adam: &Adam,
) -> Result<()> {
    for (name, values) in tensors {
        for (index, &value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(diverged(step, format!("parameter.{name}[{index}]"), value));
            }
        }
    }
    for (name, values) in [("adam.m", adam.m.as_slice()), ("adam.v", adam.v.as_slice())] {
        for (index, &value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(diverged(step, format!("{name}[{index}]"), value));
            }
        }
    }
    Ok(())
}

/// The full precondition for writing a checkpoint.
pub(crate) fn ensure_finite_checkpoint(
    step: u64,
    loss: f32,
    tensors: &[(String, &[f32])],
    adam: &Adam,
) -> Result<()> {
    ensure_finite_loss(step, loss)?;
    ensure_finite_state(step, tensors, adam)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adam(values: &[f32]) -> Adam {
        Adam {
            m: values.to_vec(),
            v: values.to_vec(),
            t: 1,
        }
    }

    #[test]
    fn a_nan_loss_is_a_named_divergence() {
        let err = ensure_finite_loss(7, f32::NAN).expect_err("NaN loss must be rejected");
        assert!(matches!(
            err,
            FerrisResError::TrainingDiverged { step: 7, .. }
        ));
        assert!(err.to_string().contains("training diverged at step 7"));
    }

    #[test]
    fn a_nan_parameter_is_a_named_divergence() {
        let good = vec![1.0f32, 2.0, 3.0];
        let bad = vec![1.0f32, f32::NAN, 3.0];
        let tensors = vec![("w".to_string(), bad.as_slice())];
        let err = ensure_finite_state(3, &tensors, &adam(&good))
            .expect_err("a NaN parameter must be rejected");
        assert!(matches!(
            err,
            FerrisResError::TrainingDiverged { step: 3, .. }
        ));
        assert!(err.to_string().contains("parameter.w[1]"));
    }

    #[test]
    fn a_nan_adam_moment_is_a_named_divergence() {
        let good = vec![1.0f32, 2.0];
        let tensors = vec![("w".to_string(), good.as_slice())];
        let bad = Adam {
            m: vec![0.0, f32::NAN],
            v: vec![0.0, 1.0],
            t: 1,
        };
        let err =
            ensure_finite_state(4, &tensors, &bad).expect_err("a NaN Adam moment must be rejected");
        assert!(err.to_string().contains("adam.m[1]"));
    }

    #[test]
    fn a_nan_layer_norm_is_a_named_divergence() {
        let stats = [(0usize, 0.25f32, 1.5f32), (1, 0.25, f32::NAN)];
        let err = ensure_finite_layer_norms(9, Some(&stats))
            .expect_err("a NaN layer norm must be rejected");
        assert!(err.to_string().contains("L1.output_norm"));
    }

    #[test]
    fn finite_values_are_accepted() {
        let values = vec![1.0f32, -2.0, 0.0];
        let tensors = vec![("w".to_string(), values.as_slice())];
        ensure_finite_checkpoint(1, 2.5, &tensors, &adam(&values)).expect("finite state");
        ensure_step_finite(1, 2.5, Some(&[(0, 0.1, 3.0)])).expect("finite step");
    }
}
