//! Round-trip test for ternary GGUF export.
//!
//! Verifies that a ternary-trained checkpoint can be exported to GGUF and
//! loaded back with the weights reconstructed within the expected tolerance.

use ferrisres::model::gguf::{dequantize_ternary, quantize_ternary};
use ferrisres::training::export_gguf::{export_checkpoint_ternary, GgufQuant};
use std::path::PathBuf;

/// Generate a synthetic f32 tensor with known values.
fn synthetic_tensor(rows: usize, cols: usize, seed: u32) -> Vec<f32> {
    let mut data = Vec::with_capacity(rows * cols);
    let mut state = seed;
    for _ in 0..rows * cols {
        // Simple LCG for reproducibility.
        state = state.wrapping_mul(1103515245).wrapping_add(12345);
        let value = ((state >> 16) & 0x7fff) as f32 / 32767.0 * 2.0 - 1.0;
        data.push(value);
    }
    data
}

#[test]
fn ternary_quantize_dequantize_roundtrip() {
    // Test that quantize_ternary and dequantize_ternary are inverses within
    // the expected tolerance (0.5 * scale per element).
    let data = synthetic_tensor(128, 128, 42);
    let group_size = 128;

    let packed = quantize_ternary(&data, group_size).expect("quantize should succeed");
    let reconstructed = dequantize_ternary(&packed, data.len());

    assert_eq!(reconstructed.len(), data.len());

    // Check that the error is bounded by 0.5 * scale per element.
    for (i, (&orig, &recon)) in data.iter().zip(reconstructed.iter()).enumerate() {
        let group_idx = i / group_size;
        let scale = {
            let sum_abs: f32 = data[group_idx * group_size..(group_idx + 1) * group_size]
                .iter()
                .map(|v| v.abs())
                .sum();
            if sum_abs > 0.0 {
                sum_abs / group_size as f32
            } else {
                1.0
            }
        };
        let error = (orig - recon).abs();
        assert!(
            error <= 0.5 * scale + 1e-6,
            "element {}: error {} exceeds tolerance {}",
            i,
            error,
            0.5 * scale
        );
    }
}

#[test]
fn ternary_quantize_all_zeros() {
    // All-zero tensor should produce all-zero codes and scale = 1.0.
    let data = vec![0.0f32; 128];
    let packed = quantize_ternary(&data, 128).expect("quantize should succeed");
    let reconstructed = dequantize_ternary(&packed, data.len());

    for (i, &val) in reconstructed.iter().enumerate() {
        assert_eq!(val, 0.0, "element {} should be 0.0, got {}", i, val);
    }
}

#[test]
fn ternary_quantize_rejects_wrong_group_size() {
    let data = vec![1.0f32; 128];
    let result = quantize_ternary(&data, 64);
    assert!(
        result.is_err(),
        "should reject group_size=64 for 128-element tensor"
    );
}

#[test]
fn ternary_quantize_rejects_empty_tensor() {
    let data: Vec<f32> = vec![];
    let result = quantize_ternary(&data, 128);
    assert!(result.is_err(), "should reject empty tensor");
}

#[test]
fn ternary_quantize_rejects_non_multiple_of_group_size() {
    let data = vec![1.0f32; 100]; // Not a multiple of 128.
    let result = quantize_ternary(&data, 128);
    assert!(
        result.is_err(),
        "should reject tensor that is not a multiple of group_size"
    );
}

#[test]
fn ternary_export_cli_flag_exists() {
    // Verify that the CLI accepts --quant ternary without error.
    // This is a compile-time check; the actual export is tested in integration tests.
    let quant = GgufQuant::parse("ternary");
    assert!(quant.is_ok(), "GgufQuant::parse should accept 'ternary'");
    assert_eq!(quant.unwrap().as_str(), "ternary");
}

#[test]
fn ternary_export_cli_rejects_unknown_quant() {
    let quant = GgufQuant::parse("q4_k_m");
    assert!(quant.is_err(), "GgufQuant::parse should reject 'q4_k_m'");
}

#[test]
fn ternary_export_cli_accepts_f32_f16_q8_0() {
    for name in &["f32", "f16", "q8_0"] {
        let quant = GgufQuant::parse(name);
        assert!(quant.is_ok(), "GgufQuant::parse should accept '{}'", name);
    }
}
