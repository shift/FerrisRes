//! Ternary (1.58-bit) training with a straight-through estimator.
//!
//! This module is the precision layer shared by the CPU reference trainer and
//! the wgpu trainer. It contains no GPU code: the trainers keep a full-precision
//! *master* copy of every parameter, derive a forward-only copy here, and apply
//! the optimizer to the master. Gradient flow is the identity because
//! [`ste_gradient`] returns the incoming gradient unchanged — that is the
//! straight-through estimator (STE). A post-hoc conversion is deliberately not
//! what this module models: the quantised weights are recomputed from the
//! updated master after every optimizer step, so the model is trained through
//! the quantiser rather than quantised after training.
//!
//! # Scale rule
//!
//! The default is [`ScaleRule::AbsMean`]: one scale per group of
//! [`DEFAULT_GROUP_SIZE`] (64, optionally 128) weights, where
//! `scale = mean(|w|)` over the group and
//! `q = clamp(round(w / scale), -1, 1)`, so the dequantised weight is
//! `q * scale`. This is the BitNet b1.58 recipe. Abs-mean was chosen over
//! max-abs because the threshold becomes `0.5 * mean(|w|)` rather than
//! `0.5 * max(|w|)`: a single large weight moves the mean by `1/group_size`
//! instead of setting the threshold for the whole group. The group bound keeps
//! an outlier local; the per-group scale keeps the error bounded by
//! `0.5 * scale` for every element.
//!
//! # What is not quantised
//!
//! The token embedding and the LM head stay in their running precision: a 32k
//! lookup table and its projection carry the information the head needs, and
//! ternarising them destroys it. Norms and scalar parameters also stay
//! full-precision. Under [`Precision::Bf16`] everything, including embedding
//! and head, is rounded to bf16, which is what "train in the shipping
//! precision" means for that mode.

use std::fmt;
use std::str::FromStr;

/// Default number of weights that share one ternary scale.
pub const DEFAULT_GROUP_SIZE: usize = 64;

/// Training precision selected by `train --precision`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Precision {
    /// Full f32 master weights, no transform. The historical behaviour.
    #[default]
    F32,
    /// Master weights are f32; the forward weights are rounded to bf16.
    Bf16,
    /// Master weights are f32; the forward weights are ternary with per-group
    /// scales. Gradients reach the master unchanged (STE).
    Ternary,
}

impl Precision {
    /// CLI spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Precision::F32 => "f32",
            Precision::Bf16 => "bf16",
            Precision::Ternary => "ternary",
        }
    }

    /// Stable integer used by the checkpoint header. Keep this mapping stable:
    /// a checkpoint written by one build must be readable by the next.
    pub fn code(self) -> u32 {
        match self {
            Precision::F32 => 0,
            Precision::Bf16 => 1,
            Precision::Ternary => 2,
        }
    }

    /// Inverse of [`Precision::code`].
    pub fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Precision::F32),
            1 => Some(Precision::Bf16),
            2 => Some(Precision::Ternary),
            _ => None,
        }
    }

    /// Whether this precision derives forward weights from a master copy.
    pub fn is_transformed(self) -> bool {
        !matches!(self, Precision::F32)
    }
}

impl fmt::Display for Precision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Precision {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "f32" => Ok(Precision::F32),
            "bf16" => Ok(Precision::Bf16),
            "ternary" => Ok(Precision::Ternary),
            other => Err(format!(
                "--precision must be `f32`, `bf16` or `ternary`, got {:?}",
                other
            )),
        }
    }
}

/// How a ternary group's scale is derived from its weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleRule {
    /// `mean(|w|)` over the group (BitNet b1.58). This is the default.
    AbsMean,
    /// `max(|w|)` over the group. Kept for comparison; a single outlier
    /// raises the threshold for the whole group.
    MaxAbs,
}

/// Group size and scale rule for ternary quantisation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TernaryConfig {
    pub group_size: usize,
    pub scale_rule: ScaleRule,
}

impl Default for TernaryConfig {
    fn default() -> Self {
        Self {
            group_size: DEFAULT_GROUP_SIZE,
            scale_rule: ScaleRule::AbsMean,
        }
    }
}

impl TernaryConfig {
    /// Config with the default rule and the given group size.
    pub fn with_group_size(group_size: usize) -> Self {
        Self {
            group_size,
            ..Default::default()
        }
    }

    /// The CLI accepts 64 (default) or 128.
    pub fn validate(&self) -> Result<(), String> {
        if self.group_size != 64 && self.group_size != 128 {
            return Err(format!(
                "--ternary-group-size must be 64 or 128, got {}",
                self.group_size
            ));
        }
        Ok(())
    }
}

/// One tensor quantised to {-1, 0, +1} with one scale per group.
#[derive(Debug, Clone, PartialEq)]
pub struct TernaryTensor {
    pub group_size: usize,
    pub scale_rule: ScaleRule,
    /// One of -1, 0, +1 per original element.
    pub values: Vec<i8>,
    /// One scale per group, `ceil(values.len() / group_size)` entries.
    pub scales: Vec<f32>,
}

impl TernaryTensor {
    /// Quantise `values` group by group.
    ///
    /// An all-zero (or non-finite) group gets scale `1.0`, so the dequantised
    /// result is exactly zero rather than NaN. The scale is never zero, which
    /// is what keeps `w / scale` finite.
    pub fn quantise(values: &[f32], config: TernaryConfig) -> Self {
        Self::quantise_with_saliency(values, &vec![1.0; values.len()], config, 0.0)
    }

    /// Activation-aware (AWQ-lite) quantisation (M3.2).
    ///
    /// `saliency` must have the same length as `values` and holds a per-element
    /// importance weight (typically the mean activation magnitude seen during
    /// calibration). `alpha` controls how much the saliency rescales each
    /// group's scale: `0.0` reproduces `quantise` (uniform saliency), `1.0`
    /// fully protects salient groups. Values outside `[0, 1]` are clamped.
    pub fn quantise_with_saliency(
        values: &[f32],
        saliency: &[f32],
        config: TernaryConfig,
        alpha: f32,
    ) -> Self {
        assert!(config.group_size > 0, "ternary group size must be > 0");
        assert_eq!(
            values.len(),
            saliency.len(),
            "saliency must match values length"
        );
        let group_size = config.group_size;
        let alpha = alpha.clamp(0.0, 1.0);
        let num_groups = values.len().div_ceil(group_size);

        // Per-group saliency: sum of saliency[i] * |values[i]|.
        let mut group_saliencies = Vec::with_capacity(num_groups);
        for group_idx in 0..num_groups {
            let start = group_idx * group_size;
            let end = (start + group_size).min(values.len());
            let s: f32 = (start..end).map(|i| saliency[i] * values[i].abs()).sum();
            group_saliencies.push(s);
        }
        let mean_saliency = if group_saliencies.is_empty() {
            1.0
        } else {
            let s: f32 = group_saliencies.iter().sum();
            if s > 0.0 && s.is_finite() {
                s / group_saliencies.len() as f32
            } else {
                1.0
            }
        };

        let mut quantised = Vec::with_capacity(values.len());
        let mut scales = Vec::with_capacity(num_groups);

        for (group_idx, group) in values.chunks(group_size).enumerate() {
            let base = group_scale(group, config.scale_rule);
            let gs = group_saliencies[group_idx];
            let factor = if mean_saliency > 0.0 && gs.is_finite() {
                (gs / mean_saliency).powf(alpha)
            } else {
                1.0
            };
            let scale = if base.is_finite() && base > 0.0 {
                base * factor
            } else {
                1.0
            };
            let scale = if scale.is_finite() && scale > 0.0 {
                scale
            } else {
                1.0
            };
            scales.push(scale);
            for &value in group {
                let q = if value.is_finite() {
                    (value / scale).round().clamp(-1.0, 1.0) as i8
                } else {
                    0
                };
                quantised.push(q);
            }
        }

        Self {
            group_size,
            scale_rule: config.scale_rule,
            values: quantised,
            scales,
        }
    }

    /// Reconstruct the forward-pass weights `q * scale`.
    pub fn dequantise(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.values.len()];
        self.dequantise_into(&mut out);
        out
    }

    /// Reconstruct into an existing buffer of the same length.
    pub fn dequantise_into(&self, out: &mut [f32]) {
        assert_eq!(
            out.len(),
            self.values.len(),
            "dequantise output length must match the quantised tensor"
        );
        for (i, &q) in self.values.iter().enumerate() {
            out[i] = q as f32 * self.scales[i / self.group_size];
        }
    }

    /// Fraction of quantised weights that are exactly zero.
    pub fn zero_fraction(&self) -> f32 {
        zero_fraction(&self.values)
    }
}

/// Fraction of `values` that are exactly zero. Empty input is `0.0`.
pub fn zero_fraction(values: &[i8]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let zeros = values.iter().filter(|&&v| v == 0).count();
    zeros as f32 / values.len() as f32
}

/// A group's scale. A non-finite or zero scale is replaced by `1.0` so that
/// `value / scale` cannot produce NaN/Inf and an all-zero group dequantises to
/// zero.
fn group_scale(group: &[f32], rule: ScaleRule) -> f32 {
    if group.is_empty() {
        return 1.0;
    }
    let scale = match rule {
        ScaleRule::AbsMean => group.iter().map(|v| v.abs()).sum::<f32>() / group.len() as f32,
        ScaleRule::MaxAbs => group.iter().fold(0.0f32, |acc, v| acc.max(v.abs())),
    };
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

/// A ternary tensor packed for the GPU kernel: 2-bit codes, 16 per `u32`,
/// row-major over the tensor's stored `[rows, cols]` layout, plus the same
/// per-group scales the quantiser produced.
///
/// The layout is deliberately the *flat* group layout of
/// [`TernaryTensor::quantise`], not a per-stored-row layout. For a tensor whose
/// `cols` is a multiple of the group size the two coincide, and the scale of
/// element `(r, c)` is `scales[r * (cols / group) + c / group]`. For a tensor
/// such as a `[768, 48]` value projection they do not, and reproducing the
/// training numerics requires the flat index `(r * cols + c) / group`.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedTernary {
    pub rows: usize,
    pub cols: usize,
    pub group_size: usize,
    /// `rows * ceil(cols / 16)` words; code `0b00 = -1`, `0b01 = 0`, `0b10 = +1`.
    pub packed: Vec<u32>,
    /// One scale per flat group, in `TernaryTensor::quantise` order.
    pub scales: Vec<f32>,
}

impl PackedTernary {
    pub fn cols_packed(&self) -> usize {
        self.cols.div_ceil(16)
    }

    pub fn numel(&self) -> usize {
        self.rows * self.cols
    }

    /// Pack a quantised tensor. `rows * cols` must equal `tensor.values.len()`,
    /// so a caller cannot silently pack a differently shaped view.
    pub fn from_ternary(tensor: &TernaryTensor, rows: usize, cols: usize) -> Self {
        assert_eq!(
            rows * cols,
            tensor.values.len(),
            "packed shape {}x{} does not match {} ternary values",
            rows,
            cols,
            tensor.values.len()
        );
        let cols_packed = cols.div_ceil(16);
        let mut packed = vec![0u32; rows * cols_packed];
        for r in 0..rows {
            for c in 0..cols {
                let code = match tensor.values[r * cols + c] {
                    -1 => 0u32,
                    0 => 1u32,
                    1 => 2u32,
                    other => panic!("ternary value {other} is not in {{-1, 0, +1}}"),
                };
                packed[r * cols_packed + c / 16] |= code << ((c % 16) * 2);
            }
        }
        Self {
            rows,
            cols,
            group_size: tensor.group_size,
            packed,
            scales: tensor.scales.clone(),
        }
    }

    /// The 2-bit code at `(row, col)` as `-1`, `0` or `+1`.
    pub fn value(&self, row: usize, col: usize) -> i8 {
        let word = self.packed[row * self.cols_packed() + col / 16];
        match (word >> ((col % 16) * 2)) & 3 {
            0 => -1,
            2 => 1,
            _ => 0,
        }
    }

    /// The dequantised value `q * scale`, i.e. exactly what the f32 forward
    /// buffer would hold for this element.
    pub fn dequantised(&self, row: usize, col: usize) -> f32 {
        self.value(row, col) as f32 * self.scales[(row * self.cols + col) / self.group_size]
    }

    /// All worlds as `f32`, for equality tests against `TernaryTensor::dequantise`.
    pub fn dequantise(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.numel());
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.push(self.dequantised(r, c));
            }
        }
        out
    }
}

/// The straight-through estimator: the gradient with respect to the master
/// weight is the gradient with respect to the quantised forward weight. The
/// function returns the same slice, and [`ste_gradient_owned`] copies it
/// bit-for-bit; there is no scaling or clipping inside the estimator.
pub fn ste_gradient(grad: &[f32]) -> &[f32] {
    grad
}

/// Owned form of [`ste_gradient`], for call sites that need a buffer.
pub fn ste_gradient_owned(grad: &[f32]) -> Vec<f32> {
    grad.to_vec()
}

/// Round an f32 to the nearest bf16 and back. Used to make `--precision bf16`
/// mean "the weights the model ships with", not "f32 weights labelled bf16".
pub fn round_to_bf16(value: f32) -> f32 {
    half::bf16::from_f32(value).to_f32()
}

/// Round every element to bf16.
pub fn round_slice_to_bf16(values: &[f32]) -> Vec<f32> {
    values.iter().copied().map(round_to_bf16).collect()
}

/// True for 2-D linear weights that are ternarised. Norms, scalars, the token
/// embedding and the LM head are deliberately excluded.
pub fn should_quantise_tensor(name: &str) -> bool {
    match name.rsplit('.').next() {
        Some("q") | Some("k") | Some("v") | Some("o") | Some("gate") | Some("up")
        | Some("down") => true,
        _ => false,
    }
}

/// Forward weights for one parameter tensor, or `None` when the master copy is
/// used unchanged.
///
/// * `f32`     — never transforms; the master is the forward weight.
/// * `bf16`    — rounds every tensor, including embedding and head.
/// * `ternary` — ternarises only [`should_quantise_tensor`] tensors and leaves
///   embedding, head, norms and scalars at f32.
pub fn forward_weight(
    name: &str,
    values: &[f32],
    precision: Precision,
    config: TernaryConfig,
) -> Option<Vec<f32>> {
    match precision {
        Precision::F32 => None,
        Precision::Bf16 => Some(round_slice_to_bf16(values)),
        Precision::Ternary => {
            if should_quantise_tensor(name) {
                Some(TernaryTensor::quantise(values, config).dequantise())
            } else {
                None
            }
        }
    }
}

/// L2 norm, used for the per-layer output-norm diagnostic.
pub fn l2_norm(values: &[f32]) -> f32 {
    values.iter().map(|v| v * v).sum::<f32>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varied(len: usize) -> Vec<f32> {
        // Deterministic mix of signs and magnitudes, no NaN.
        (0..len)
            .map(|i| {
                let x = i as f32 * 0.37;
                (x.sin() * 1.7 + (i % 5) as f32 * 0.11) - 0.4
            })
            .collect()
    }

    #[test]
    fn round_trip_within_half_group_scale() {
        let values = varied(257);
        let cfg = TernaryConfig::default();
        let quantised = TernaryTensor::quantise(&values, cfg);
        let restored = quantised.dequantise();
        assert_eq!(restored.len(), values.len());
        for (i, (&original, &round_tripped)) in values.iter().zip(restored.iter()).enumerate() {
            let scale = quantised.scales[i / cfg.group_size];
            // Nearest representable values are {-scale, 0, +scale}. Within
            // |w| <= 1.5*scale the error is at most 0.5*scale; above that the
            // clamp to +-1 makes the error |w| - scale.
            let abs = original.abs();
            let bound = if abs <= 1.5 * scale {
                0.5 * scale + 1e-6
            } else {
                abs - scale + 1e-6
            };
            assert!(
                (original - round_tripped).abs() <= bound,
                "index {}: |{} - {}| > {}",
                i,
                original,
                round_tripped,
                bound
            );
        }
    }

    #[test]
    fn all_three_ternary_values_occur() {
        // Values near zero become 0, large positive become +1, large negative -1.
        let mut values = vec![0.0f32; 64];
        for (i, value) in values.iter_mut().enumerate() {
            *value = match i % 3 {
                0 => 0.01,
                1 => 5.0,
                _ => -5.0,
            };
        }
        let quantised = TernaryTensor::quantise(&values, TernaryConfig::default());
        assert!(quantised.values.contains(&-1), "no -1 produced");
        assert!(quantised.values.contains(&0), "no 0 produced");
        assert!(quantised.values.contains(&1), "no +1 produced");
    }

    #[test]
    fn ste_gradient_is_bit_identical() {
        let grad: Vec<f32> = varied(129)
            .into_iter()
            .chain([f32::NAN, f32::INFINITY, -0.0, 0.0])
            .collect();
        let ste = ste_gradient(&grad);
        assert_eq!(ste.len(), grad.len());
        for (a, b) in grad.iter().zip(ste.iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "STE changed a gradient bit: {} vs {}",
                a,
                b
            );
        }
        let owned = ste_gradient_owned(&grad);
        for (a, b) in grad.iter().zip(owned.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn group_boundary_contains_outlier() {
        // One 8.0 outlier in a group of 64 values of magnitude 0.5. Abs-mean
        // scale is (63*0.5 + 8)/64 = 0.6172, threshold 0.3086, so the normal
        // weights stay non-zero: the outlier does not zero the group.
        let mut values = vec![0.5f32; 64];
        values[37] = 8.0;
        let quantised = TernaryTensor::quantise(&values, TernaryConfig::default());
        assert_eq!(quantised.scales.len(), 1);
        assert!((quantised.scales[0] - 0.6172).abs() < 1e-3);
        let normal_zeros = quantised.values.iter().filter(|&&v| v == 0).count();
        assert_eq!(
            normal_zeros, 0,
            "the 0.5 weights must stay non-zero with one outlier in the group"
        );
        assert_eq!(quantised.values[37], 1);

        // A second group at index 64 is independent: an outlier there cannot
        // change the first group's scale.
        values.extend(std::iter::repeat(0.5).take(64));
        values[64 + 3] = 1e6;
        let quantised = TernaryTensor::quantise(&values, TernaryConfig::default());
        assert_eq!(quantised.scales.len(), 2);
        assert!((quantised.scales[0] - 0.6172).abs() < 1e-3);
        assert!(quantised.scales[1] > 1000.0);
        // Only the huge outlier's own group collapses; the first group is intact.
        for (i, &q) in quantised.values[..64].iter().enumerate() {
            assert_ne!(q, 0, "first group index {} was zeroed by a later group", i);
        }
    }

    #[test]
    fn zero_fraction_on_known_inputs() {
        assert_eq!(zero_fraction(&[]), 0.0);
        assert_eq!(zero_fraction(&[0, 0, 0]), 1.0);
        assert_eq!(zero_fraction(&[1, -1, 1]), 0.0);
        assert_eq!(zero_fraction(&[0, 1, 0, -1]), 0.5);

        // A tensor of four exact zeros in group size 4.
        let quantised = TernaryTensor::quantise(&[0.0, 0.0, 0.0, 0.0], TernaryConfig::default());
        assert_eq!(quantised.zero_fraction(), 1.0);
        // Alternating large/small: the small values quantise to zero.
        let quantised = TernaryTensor::quantise(
            &[10.0, 0.0, -10.0, 0.0, 10.0, 0.0],
            TernaryConfig::default(),
        );
        assert!((quantised.zero_fraction() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn all_zero_group_is_not_nan_or_inf() {
        let mut values = vec![0.0f32; 130];
        // One non-zero group at the end, to prove the guard is per group.
        for value in values.iter_mut().skip(128) {
            *value = 0.25;
        }
        let quantised = TernaryTensor::quantise(&values, TernaryConfig::default());
        assert_eq!(quantised.scales.len(), 3);
        assert!(quantised.scales.iter().all(|s| s.is_finite()));
        assert_eq!(quantised.scales[0], 1.0);
        assert_eq!(quantised.scales[1], 1.0);
        let restored = quantised.dequantise();
        assert!(restored.iter().all(|v| v.is_finite()));
        assert!(restored[..128].iter().all(|&v| v == 0.0));

        // Non-finite input must not leak NaN/Inf either.
        let quantised = TernaryTensor::quantise(
            &[f32::NAN, f32::INFINITY, -f32::INFINITY, 1.0],
            TernaryConfig::default(),
        );
        assert!(quantised.dequantise().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn group_128_supported() {
        let values = varied(300);
        let cfg = TernaryConfig::with_group_size(128);
        assert!(cfg.validate().is_ok());
        let quantised = TernaryTensor::quantise(&values, cfg);
        assert_eq!(quantised.scales.len(), 3);
        assert_eq!(quantised.values.len(), 300);
        assert!(!TernaryConfig::with_group_size(32).validate().is_ok());
    }

    #[test]
    fn embedding_and_head_are_not_ternarised() {
        assert!(should_quantise_tensor("layer0.q"));
        assert!(should_quantise_tensor("layer3.down"));
        assert!(!should_quantise_tensor("embed"));
        assert!(!should_quantise_tensor("lm_head"));
        assert!(!should_quantise_tensor("layer0.attn_norm"));
        assert!(!should_quantise_tensor("layer0.q_norm"));
        assert!(!should_quantise_tensor("layer0.layer_scalar"));

        let values = vec![0.3f32; 8];
        assert!(forward_weight(
            "embed",
            &values,
            Precision::Ternary,
            TernaryConfig::default()
        )
        .is_none());
        assert!(forward_weight(
            "lm_head",
            &values,
            Precision::Ternary,
            TernaryConfig::default()
        )
        .is_none());
        assert!(forward_weight(
            "layer0.q",
            &values,
            Precision::Ternary,
            TernaryConfig::default()
        )
        .is_some());
        // MoE: every expert's FFN is quantised; the f32 router is not.
        assert!(forward_weight(
            "layer0.expert1.gate",
            &values,
            Precision::Ternary,
            TernaryConfig::default()
        )
        .is_some());
        assert!(forward_weight(
            "layer0.expert1.down",
            &values,
            Precision::Ternary,
            TernaryConfig::default()
        )
        .is_some());
        assert!(forward_weight(
            "layer0.router",
            &values,
            Precision::Ternary,
            TernaryConfig::default()
        )
        .is_none());
        // f32 never transforms, even for a linear weight.
        assert!(forward_weight(
            "layer0.q",
            &values,
            Precision::F32,
            TernaryConfig::default()
        )
        .is_none());
        // bf16 transforms every tensor, including embedding and head.
        assert!(
            forward_weight("embed", &values, Precision::Bf16, TernaryConfig::default()).is_some()
        );
    }

    #[test]
    fn bf16_rounding_is_idempotent_and_bounded() {
        let values = varied(100);
        let rounded = round_slice_to_bf16(&values);
        let again = round_slice_to_bf16(&rounded);
        assert_eq!(rounded, again);
        for (&original, &value) in values.iter().zip(rounded.iter()) {
            let tolerance = original.abs() * (1.0 / 128.0) + 1e-30;
            assert!((original - value).abs() <= tolerance);
        }
    }

    #[test]
    fn packing_is_lossless_and_keeps_the_quantised_scales() {
        // Shapes that matter: the documented Small projections (all multiples
        // of the group size except the 48-wide KV projections), the parity
        // shapes that are smaller than one group, and a group-128 case.
        for (rows, cols, group_size) in [
            (64usize, 128usize, 64usize),
            (96, 64, 64),
            (768, 48, 64), // v/k projection: groups cross stored rows
            (48, 768, 64),
            (7, 5, 64), // smaller than one group
            (300, 130, 128),
        ] {
            let values = varied(rows * cols);
            let cfg = TernaryConfig::with_group_size(group_size);
            let quantised = TernaryTensor::quantise(&values, cfg);
            let packed = PackedTernary::from_ternary(&quantised, rows, cols);

            assert_eq!(packed.scales, quantised.scales, "{rows}x{cols} scales");
            assert_eq!(
                packed.packed.len(),
                rows * cols.div_ceil(16),
                "{rows}x{cols} word count"
            );
            for r in 0..rows {
                for c in 0..cols {
                    assert_eq!(
                        packed.value(r, c),
                        quantised.values[r * cols + c],
                        "{rows}x{cols} value at ({r}, {c})"
                    );
                }
            }
            // The kernel folds `q * scale` into the weight tile. That product
            // must be the same f32 the dequantised forward buffer holds, or a
            // packed matmul and the dense f32 matmul would start from
            // different inputs.
            let dequantised = quantised.dequantise();
            let repacked = packed.dequantise();
            for (i, (want, got)) in dequantised.iter().zip(repacked.iter()).enumerate() {
                assert_eq!(
                    want.to_bits(),
                    got.to_bits(),
                    "{rows}x{cols} dequantise bit {}",
                    i
                );
            }
        }
    }

    #[test]
    fn awq_saliency_alpha_zero_matches_plain_quantise() {
        let values: Vec<f32> = (0..256)
            .map(|i| ((i * 17) % 23) as f32 / 10.0 - 1.1)
            .collect();
        let saliency: Vec<f32> = (0..256).map(|i| 1.0 + (i % 7) as f32).collect();
        let config = TernaryConfig::with_group_size(64);
        let plain = TernaryTensor::quantise(&values, config);
        let awq = TernaryTensor::quantise_with_saliency(&values, &saliency, config, 0.0);
        assert_eq!(plain.values, awq.values);
        assert_eq!(plain.scales, awq.scales);
    }

    #[test]
    fn awq_saliency_protects_high_saliency_group() {
        // Two groups with identical weights; give the second group a larger
        // saliency and check only its scale grows.
        let values: Vec<f32> = vec![1.0, -0.5, 0.25, -1.0]
            .into_iter()
            .cycle()
            .take(128)
            .collect();
        let mut saliency = vec![1.0f32; 128];
        saliency[64..].fill(4.0);
        let config = TernaryConfig::with_group_size(64);
        let plain = TernaryTensor::quantise(&values, config);
        let awq = TernaryTensor::quantise_with_saliency(&values, &saliency, config, 0.5);
        assert_eq!(plain.scales.len(), 2);
        // The two groups have identical weights, so plain scales are equal;
        // AWQ keeps the ratio between them in favour of the salient group.
        assert!((plain.scales[0] - plain.scales[1]).abs() < 1e-6);
        let ratio = awq.scales[1] / awq.scales[0];
        let expected = (4.0f32).powf(0.5);
        assert!(
            (ratio - expected).abs() < 1e-4,
            "expected saliency ratio {expected}, got {ratio}"
        );
    }

    #[test]
    fn precision_codes_round_trip() {
        for precision in [Precision::F32, Precision::Bf16, Precision::Ternary] {
            assert_eq!(Precision::from_code(precision.code()), Some(precision));
            assert_eq!(precision.as_str().parse::<Precision>(), Ok(precision));
        }
        assert_eq!(Precision::from_code(99), None);
        assert!("int8".parse::<Precision>().is_err());
        assert_eq!(Precision::default(), Precision::F32);
    }
}
