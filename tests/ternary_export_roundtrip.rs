//! Round-trip tests for the FerrisRes ternary GGUF format (M1.1).
//!
//! These are fast, offline, CPU-only unit tests for the 2-bit packing codec
//! (`quantize_ternary` / `dequantize_ternary`) and the `--quant ternary` CLI
//! surface. The full export -> load -> forward path is covered by
//! `tests/gguf_export.rs::ternary_export_round_trips_and_loads`.

use ferrisres::model::gguf::{dequantize_ternary, quantize_ternary};
use ferrisres::model::ternary::ABSMEAN_NORM;
use ferrisres::training::export_gguf::GgufQuant;

/// Generate a synthetic f32 tensor with deterministic pseudo-random values in
/// `[-1, 1]` via a simple LCG, so the test is reproducible.
fn synthetic_tensor(rows: usize, cols: usize, seed: u32) -> Vec<f32> {
    let mut data = Vec::with_capacity(rows * cols);
    let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
    for _ in 0..rows * cols {
        state = state.wrapping_mul(1103515245).wrapping_add(12345);
        let value = ((state >> 16) & 0x7fff) as f32 / 32767.0 * 2.0 - 1.0;
        data.push(value);
    }
    data
}

/// The AbsMean scale rule, matching `CpuLinear::from_weight`:
/// `mean(|w|) / sqrt(2/π)` over the group, or 1.0 for an all-zero group.
/// Uses the library's own `ABSMEAN_NORM` constant so the expected scale is
/// bit-identical to the one the quantiser stores.
fn group_scale(group: &[f32]) -> f32 {
    let sum_abs: f32 = group.iter().map(|v| v.abs()).sum();
    if sum_abs > 0.0 {
        (sum_abs / group.len() as f32) / ABSMEAN_NORM
    } else {
        1.0
    }
}

#[test]
fn ternary_quantize_dequantize_roundtrip() {
    // Every dequantised value must equal `clamp(round(w / scale), -1, 1) *
    // scale` for its group's AbsMean scale. This is the exact codec contract;
    // asserting a loose error bound instead would hide off-by-one packing bugs.
    let data = synthetic_tensor(128, 128, 42);
    let group_size = 128;

    let packed = quantize_ternary(&data, group_size).expect("quantize should succeed");
    // 4 (f32 scale) + 128/4 (packed codes) = 36 bytes per group.
    assert_eq!(packed.len(), (data.len() / group_size) * 36);

    let reconstructed = dequantize_ternary(&packed, data.len());
    assert_eq!(reconstructed.len(), data.len());

    for (g, group) in data.chunks(group_size).enumerate() {
        let scale = group_scale(group);
        for (i, (&orig, &recon)) in group
            .iter()
            .zip(&reconstructed[g * group_size..(g + 1) * group_size])
            .enumerate()
        {
            let q = (orig / scale).round().clamp(-1.0, 1.0);
            let expected = q * scale;
            assert!(
                (recon - expected).abs() <= 1e-6,
                "group {g} element {i}: dequantised {recon}, expected {expected} (scale {scale})"
            );
            // The reconstructed value must be one of {-scale, 0, +scale}.
            let mag = recon.abs();
            assert!(
                mag <= 1e-6 || (mag - scale).abs() <= 1e-6,
                "group {g} element {i}: magnitude {mag} is not 0 or scale {scale}"
            );
        }
    }
}

#[test]
fn ternary_quantize_group_size_64_pack_size() {
    // group_size 64 is a legal in-memory alternative (4 + 64/4 = 20 bytes per
    // group). The on-disk GGUF format is fixed at 128-element blocks, so this
    // only checks the packing size, not a dequantise round-trip.
    let data = synthetic_tensor(64, 64, 7);
    let packed = quantize_ternary(&data, 64).expect("quantize with group 64");
    assert_eq!(packed.len(), (data.len() / 64) * 20);
}

#[test]
fn ternary_quantize_all_zeros() {
    // All-zero tensor: scale falls back to 1.0, every code is 0 (value 0).
    let data = vec![0.0f32; 128];
    let packed = quantize_ternary(&data, 128).expect("quantize should succeed");
    let reconstructed = dequantize_ternary(&packed, data.len());
    for (i, &val) in reconstructed.iter().enumerate() {
        assert_eq!(val, 0.0, "element {} should be 0.0, got {}", i, val);
    }
}

#[test]
fn ternary_quantize_rejects_invalid_group_size() {
    // Only 64 and 128 are legal group sizes.
    let data = vec![1.0f32; 128];
    assert!(
        quantize_ternary(&data, 32).is_err(),
        "group_size=32 must be rejected"
    );
    assert!(
        quantize_ternary(&data, 96).is_err(),
        "group_size=96 must be rejected"
    );
    assert!(
        quantize_ternary(&data, 64).is_ok(),
        "group_size=64 must be accepted"
    );
    assert!(
        quantize_ternary(&data, 128).is_ok(),
        "group_size=128 must be accepted"
    );
}

#[test]
fn ternary_quantize_rejects_empty_tensor() {
    let data: Vec<f32> = vec![];
    assert!(
        quantize_ternary(&data, 128).is_err(),
        "should reject empty tensor"
    );
}

#[test]
fn ternary_quantize_rejects_non_multiple_of_group_size() {
    let data = vec![1.0f32; 100]; // Not a multiple of 128.
    assert!(
        quantize_ternary(&data, 128).is_err(),
        "should reject tensor that is not a multiple of group_size"
    );
}

#[test]
fn ternary_dequantize_truncates_partial_last_group() {
    // The writer zero-pads the final partial group; the reader must truncate
    // the output back to `n_elements` rather than returning padded zeros.
    let data = vec![0.5f32; 100]; // 100 elements, not a multiple of 128.
                                  // quantize_ternary rejects non-multiples, so build the blob by hand:
                                  // one full group of 128 (scale 0.5, codes for 0.5 -> round(0.5/0.5)=1 -> +1).
    let mut blob = Vec::new();
    blob.extend_from_slice(&0.5f32.to_le_bytes());
    // 32 code bytes: first 100 codes = 0b10 (+1), rest 0b00 (padding, unused).
    let mut codes = [0u8; 32];
    for i in 0..100 {
        codes[i / 4] |= 0b10 << ((i % 4) * 2);
    }
    blob.extend_from_slice(&codes);

    let out = dequantize_ternary(&blob, 100);
    assert_eq!(
        out.len(),
        100,
        "must truncate to n_elements, got {}",
        out.len()
    );
    for (i, &v) in out.iter().enumerate() {
        assert!(
            (v - 0.5).abs() <= 1e-6,
            "element {} = {} expected 0.5",
            i,
            v
        );
    }
}

#[test]
fn ternary_cli_parse_accepts_supported_and_refuses_unknown() {
    // The CLI `--quant` surface: ternary is now supported; q4_k_m is not.
    let quant = GgufQuant::parse("ternary");
    assert!(quant.is_ok(), "GgufQuant::parse should accept 'ternary'");
    assert_eq!(quant.unwrap().as_str(), "ternary");

    for name in &["f32", "f16", "q8_0"] {
        let quant = GgufQuant::parse(name);
        assert!(quant.is_ok(), "GgufQuant::parse should accept '{}'", name);
    }
    assert!(
        GgufQuant::parse("q4_k_m").is_err(),
        "GgufQuant::parse should reject 'q4_k_m'"
    );
    assert!(
        GgufQuant::parse("bf16").is_err(),
        "GgufQuant::parse should reject 'bf16'"
    );
}
