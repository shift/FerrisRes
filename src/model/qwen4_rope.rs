//! Partial multi-section RoPE for Qwen4-Exp.
//!
//! Qwen4-Exp rotates the first `rope.dimension_count = 64` values of every
//! 256-wide attention head (NeoX pair layout) and copies the remaining values
//! unchanged. The rotary positions are four-dimensional (M-RoPE): temporal,
//! height, width and an extra channel. `rope.dimension_sections = [11, 11, 10,
//! 0]` assigns the 32 rotary pairs to those position axes in order; the last
//! section is empty for text.
//!
//! This mirrors `ggml_mrope_cache_init` + `rotate_pairs` in
//! `ggml/src/ggml-cpu/ops.cpp` for the qwen4exp call site: no YaRN scaling,
//! `freq_scale = 1`, no frequency factors, no offset. The frequency for pair
//! `k` is `freq_base^(-2k/dimension_count)`, with the four position counters
//! advanced exactly as the reference does.

use crate::error::{FerrisResError, Result};

/// M-RoPE parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MRopeConfig {
    /// `rope.dimension_count`: number of rotated values per head (even).
    pub n_dims: usize,
    /// `rope.dimension_sections`: pairs assigned to t / h / w / extra.
    pub sections: [usize; 4],
    /// `rope.freq_base`.
    pub freq_base: f32,
}

impl MRopeConfig {
    /// The parameters in the Qwen4-35B-A3B header.
    pub fn qwen4exp() -> Self {
        Self {
            n_dims: 64,
            sections: [11, 11, 10, 0],
            freq_base: 10_000_000.0,
        }
    }

    pub fn validate(&self, head_dim: usize) -> Result<()> {
        if self.n_dims > head_dim {
            return Err(FerrisResError::Shape(format!(
                "RoPE dimension_count {} exceeds head width {}",
                self.n_dims, head_dim
            )));
        }
        if self.n_dims % 2 != 0 {
            return Err(FerrisResError::Shape(format!(
                "RoPE dimension_count {} must be even",
                self.n_dims
            )));
        }
        let sum: usize = self.sections.iter().sum();
        if sum == 0 {
            return Err(FerrisResError::Shape(
                "RoPE dimension sections must not all be zero".into(),
            ));
        }
        if !(self.freq_base.is_finite() && self.freq_base > 0.0) {
            return Err(FerrisResError::Shape(format!(
                "RoPE freq_base must be positive and finite, got {}",
                self.freq_base
            )));
        }
        Ok(())
    }
}

/// One token's four M-RoPE positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MRopePosition {
    pub temporal: i64,
    pub height: i64,
    pub width: i64,
    pub extra: i64,
}

impl MRopePosition {
    pub fn new(temporal: i64, height: i64, width: i64, extra: i64) -> Self {
        Self {
            temporal,
            height,
            width,
            extra,
        }
    }

    /// Text-only positions use the same value on the temporal axis and zero on
    /// the spatial axes, as Qwen VL does for text tokens.
    pub fn text(pos: i64) -> Self {
        Self::new(pos, pos, pos, 0)
    }
}

/// Apply M-RoPE in place.
///
/// `x` is `[n_tokens, n_heads, head_dim]` (token-major), the natural layout for
/// the per-token CPU path. `positions` has one entry per token.
pub fn apply(
    x: &mut [f32],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    positions: &[MRopePosition],
    cfg: &MRopeConfig,
) -> Result<()> {
    cfg.validate(head_dim)?;
    if positions.len() != n_tokens {
        return Err(FerrisResError::Shape(format!(
            "M-RoPE needs {} positions, got {}",
            n_tokens,
            positions.len()
        )));
    }
    let expected = n_tokens
        .checked_mul(n_heads)
        .and_then(|n| n.checked_mul(head_dim))
        .ok_or_else(|| FerrisResError::Shape("M-RoPE tensor size overflows".into()))?;
    if x.len() != expected {
        return Err(FerrisResError::Shape(format!(
            "M-RoPE input has {} values, expected {} ({} tokens x {} heads x {})",
            x.len(),
            expected,
            n_tokens,
            n_heads,
            head_dim
        )));
    }
    if cfg.n_dims == 0 {
        return Ok(());
    }

    let half = cfg.n_dims / 2;
    let sect_dims: usize = cfg.sections.iter().sum();
    let theta_scale = cfg.freq_base.powf(-2.0 / cfg.n_dims as f32);

    for t in 0..n_tokens {
        let p = positions[t];
        // The reference advances all four counters on every pair, whether or
        // not that pair uses the axis. Keep the same f32 multiply order.
        let mut theta = [
            p.temporal as f32,
            p.height as f32,
            p.width as f32,
            p.extra as f32,
        ];

        let token_base = t * n_heads * head_dim;
        for k in 0..half {
            let sector = k % sect_dims;
            let axis = if sector < cfg.sections[0] {
                0
            } else if sector < cfg.sections[0] + cfg.sections[1] {
                1
            } else if sector < cfg.sections[0] + cfg.sections[1] + cfg.sections[2] {
                2
            } else {
                3
            };

            let angle = theta[axis];
            let (sin, cos) = angle.sin_cos();

            let a = k;
            let b = k + half;
            for h in 0..n_heads {
                let base = token_base + h * head_dim;
                let x0 = x[base + a];
                let x1 = x[base + b];
                x[base + a] = x0 * cos - x1 * sin;
                x[base + b] = x0 * sin + x1 * cos;
            }

            for v in &mut theta {
                *v *= theta_scale;
            }
        }
    }
    Ok(())
}

/// Rotate a single head vector. Useful for layer tests; `positions` is ignored
/// beyond `[token]`.
pub fn apply_head(head: &mut [f32], position: MRopePosition, cfg: &MRopeConfig) -> Result<()> {
    apply(head, 1, 1, head.len(), &[position], cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input_vec() -> Vec<f32> {
        (0..64).map(|i| i as f32 * 0.01 - 0.3).collect()
    }

    // Generated by a Python mirror of ggml_mrope_cache_init/rotate_pairs with
    // f32 rounding: n_dims=64, sections=[11,11,10,0], base=1e7.
    const EXPECTED_3_5_7_11: [f32; 64] = [
        0.29417536,
        0.04039796,
        -0.16368966,
        -0.24369863,
        -0.26283836,
        -0.25948828,
        -0.24908915,
        -0.23703936,
        -0.22501931,
        -0.21343647,
        -0.20229967,
        -0.19251399,
        -0.18164729,
        -0.17107038,
        -0.16069126,
        -0.15044430,
        -0.14028443,
        -0.13018148,
        -0.12011545,
        -0.11007327,
        -0.10004639,
        -0.09002931,
        -0.08002587,
        -0.07001629,
        -0.06001023,
        -0.05000642,
        -0.04000402,
        -0.03000252,
        -0.02000157,
        -0.01000098,
        -0.00000061,
        0.00999962,
        -0.06213585,
        -0.28873515,
        -0.23066360,
        -0.12653452,
        -0.04599994,
        0.00811322,
        0.04421074,
        0.06937106,
        0.08812665,
        0.10317399,
        0.11608118,
        0.12624723,
        0.13785598,
        0.14877810,
        0.15930574,
        0.16960695,
        0.17977843,
        0.18987569,
        0.19993068,
        0.20996159,
        0.21997891,
        0.22998853,
        0.23999137,
        0.24999544,
        0.25999764,
        0.26999882,
        0.27999943,
        0.28999972,
        0.29999989,
        0.30999997,
        0.31999999,
        0.33000001,
    ];

    const EXPECTED_100_200_300_400: [f32; 64] = [
        -0.24856836,
        0.23449239,
        -0.06920817,
        0.27302259,
        -0.22858416,
        -0.01778740,
        0.04141925,
        0.20768684,
        -0.05253577,
        -0.19671059,
        -0.23185486,
        -0.22629790,
        -0.22406943,
        -0.20546992,
        -0.18517886,
        -0.16693893,
        -0.15109670,
        -0.13716492,
        -0.12458672,
        -0.11292008,
        -0.10185189,
        -0.09117105,
        -0.08110788,
        -0.07069766,
        -0.06043854,
        -0.05027523,
        -0.04017249,
        -0.03010796,
        -0.02006749,
        -0.01004214,
        -0.00002629,
        0.00998362,
        0.16915607,
        0.17324349,
        0.27424484,
        -0.02930292,
        -0.13765636,
        -0.25900504,
        0.24956851,
        -0.13366441,
        -0.23588130,
        -0.13230625,
        -0.02536386,
        -0.04229963,
        0.04234257,
        0.09582335,
        0.13003381,
        0.15339947,
        0.17079166,
        0.18489398,
        0.19717544,
        0.20844436,
        0.21914878,
        0.22953832,
        0.23962785,
        0.24980362,
        0.25989839,
        0.26994890,
        0.27997530,
        0.28998882,
        0.29999551,
        0.30999863,
        0.31999999,
        0.33000052,
    ];

    fn assert_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 2e-6,
                "index {}: got {:.8}, want {:.8}",
                i,
                g,
                w
            );
        }
    }

    #[test]
    fn full_64_rotation_matches_reference() {
        let cfg = MRopeConfig::qwen4exp();
        let mut x = input_vec();
        apply_head(&mut x, MRopePosition::new(3, 5, 7, 11), &cfg).unwrap();
        assert_close(&x, &EXPECTED_3_5_7_11);
    }

    #[test]
    fn large_positions_match_reference() {
        let cfg = MRopeConfig::qwen4exp();
        let mut x = input_vec();
        apply_head(&mut x, MRopePosition::new(100, 200, 300, 400), &cfg).unwrap();
        assert_close(&x, &EXPECTED_100_200_300_400);
    }

    #[test]
    fn partial_dimension_copies_the_tail() {
        let cfg = MRopeConfig::qwen4exp();
        let mut x = vec![0.0f32; 256];
        x[..64].copy_from_slice(&input_vec());
        for (i, v) in x[64..].iter_mut().enumerate() {
            *v = 10.0 + i as f32;
        }
        let tail_before = x[64..].to_vec();
        apply_head(&mut x, MRopePosition::new(3, 5, 7, 11), &cfg).unwrap();
        assert_close(&x[..64], &EXPECTED_3_5_7_11);
        assert_eq!(&x[64..], &tail_before[..]);
    }

    #[test]
    fn zero_extra_section_ignores_extra_position() {
        let cfg = MRopeConfig::qwen4exp();
        let mut a = input_vec();
        let mut b = input_vec();
        apply_head(&mut a, MRopePosition::new(3, 5, 7, 11), &cfg).unwrap();
        apply_head(&mut b, MRopePosition::new(3, 5, 7, 999_999), &cfg).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn multiple_heads_and_tokens_are_independent() {
        let cfg = MRopeConfig::new_test();
        let mut x = input_vec()[..16].to_vec();
        x.extend_from_slice(&input_vec()[..16]);
        let mut per_head = vec![input_vec()[..16].to_vec(), input_vec()[..16].to_vec()];
        for h in &mut per_head {
            apply_head(h, MRopePosition::text(9), &cfg).unwrap();
        }
        apply(&mut x, 1, 2, 16, &[MRopePosition::text(9)], &cfg).unwrap();
        assert_eq!(&x[..16], &per_head[0][..]);
        assert_eq!(&x[16..], &per_head[1][..]);
    }

    #[test]
    fn rejects_malformed_config() {
        let mut cfg = MRopeConfig::qwen4exp();
        cfg.n_dims = 65;
        assert!(cfg.validate(64).is_err());
        cfg = MRopeConfig::qwen4exp();
        cfg.sections = [0, 0, 0, 0];
        assert!(cfg.validate(64).is_err());
        cfg = MRopeConfig::qwen4exp();
        cfg.n_dims = 128;
        assert!(cfg.validate(64).is_err());
    }

    impl MRopeConfig {
        fn new_test() -> Self {
            Self {
                n_dims: 16,
                sections: [2, 2, 2, 2],
                freq_base: 10_000.0,
            }
        }
    }
}
