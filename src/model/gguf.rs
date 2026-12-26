//! GGUF model weight loader.
//!
//! Parses the GGUF (GGML Universal File) format used by llama.cpp and
//! many quantized model distributions. Supports GGUFv2/v3 with common
//! quantization types (Q8_0, Q5_0, Q5_1, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K,
//! Q2_K, Q3_K) dequantized to f32 on load.
//!
//! Format reference: https://github.com/ggerstman/llama.cpp (gguf-py/gguf/)
//!
//! File layout:
//!   [magic: "GGUF" (3 bytes) + version (1 byte for v1-2, u32 for v3)]
//!   [tensor_count: u64]
//!   [metadata_kv_count: u64]
//!   [metadata_kv pairs...]
//!   [tensor infos...]
//!   [padding to alignment]
//!   [tensor data...]

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use wgpu::{BufferDescriptor, BufferUsages, Device, Queue};

use crate::compute::GpuBuffer;
use crate::error::{FerrisResError, Result};
use crate::model::iq2_tables::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
use crate::model::iq3s_tables::IQ3S_GRID;

// ---------------------------------------------------------------------------
// GGUF constants
// ---------------------------------------------------------------------------

const GGUF_MAGIC: [u8; 4] = [b'G', b'G', b'U', b'F'];

// GGUF metadata value types
const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

// GGML tensor types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    // Q4_2 = 4 (deprecated)
    // Q4_3 = 5 (deprecated)
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2xxxs = 16,
    IQ2xs = 17,
    IQ3xxxs = 18,
    IQ1s = 19,
    IQ4nl = 20,
    IQ3s = 21,
    IQ2s = 22,
    IQ4xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1m = 29,
    Bf16 = 30,
    /// FerrisRes ternary: packed 2-bit codes (4 per byte) plus a sidecar
    /// scale block. Type id 31 is FerrisRes-private (not a GGUF standard).
    Ternary = 31,
    Unknown = 255,
}

impl GgmlType {
    /// Canonical GGUF type name used by overlay manifests.
    pub fn name(&self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::IQ2xxxs => "IQ2_XXS",
            Self::IQ2xs => "IQ2_XS",
            Self::IQ3xxxs => "IQ3_XXS",
            Self::IQ1s => "IQ1_S",
            Self::IQ4nl => "IQ4_NL",
            Self::IQ3s => "IQ3_S",
            Self::IQ2s => "IQ2_S",
            Self::IQ4xs => "IQ4_XS",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::IQ1m => "IQ1_M",
            Self::Bf16 => "BF16",
            Self::Ternary => "TQ1_0",
            Self::Unknown => "UNKNOWN",
        }
    }

    fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::IQ2xxxs,
            17 => Self::IQ2xs,
            18 => Self::IQ3xxxs,
            19 => Self::IQ1s,
            20 => Self::IQ4nl,
            21 => Self::IQ3s,
            22 => Self::IQ2s,
            23 => Self::IQ4xs,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::IQ1m,
            30 => Self::Bf16,
            31 => Self::Ternary,
            _ => Self::Unknown,
        }
    }

    /// Block size (number of values per quantization block).
    pub fn block_size(&self) -> usize {
        match self {
            Self::F32
            | Self::F16
            | Self::Bf16
            | Self::I8
            | Self::I16
            | Self::I32
            | Self::I64
            | Self::F64 => 1,
            Self::Q4_0 | Self::Q4_1 => 32,
            Self::Q5_0 | Self::Q5_1 => 32,
            Self::Q8_0 => 32,
            Self::Q8_1 => 32,
            Self::Q2K => 256,
            Self::Q3K => 256,
            Self::Q4K => 256,
            Self::Q5K => 256,
            Self::Q6K => 256,
            Self::Q8K => 256,
            // IQ2_XXS also uses QK_K = 256 elements per super-block.
            Self::IQ2xxxs => 256,
            Self::IQ2xs => 256,
            Self::IQ2s => 256,
            Self::IQ3xxxs => 256,
            Self::IQ3s => 256,
            Self::IQ4xs => 256,
            // Ternary: one f32 scale per group of 128 weights (4 bytes) plus
            // 128/4 = 32 packed bytes = 36 bytes per block.
            Self::Ternary => 128,
            _ => 1,
        }
    }

    /// Bytes per quantization block.
    pub fn bytes_per_block(&self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Bf16 => 2,
            Self::I8 => 1,
            Self::I16 => 2,
            Self::I32 => 4,
            Self::I64 => 8,
            Self::F64 => 8,
            // Q4_0: 2 bytes scale + 16 bytes quants (4 bits × 32 / 8)
            Self::Q4_0 => 18,
            // Q4_1: 2 bytes scale + 2 bytes min + 16 bytes quants
            Self::Q4_1 => 20,
            // Q5_0: 2 bytes scale + 4 bits × 32 / 8 = 16 + 4 bytes for 5th bit
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            // Q8_0: 2 bytes scale + 32 bytes quants
            Self::Q8_0 => 34,
            Self::Q8_1 => 40,
            // K-quants use super-blocks of 256 elements (QK_K = 256)
            // Q2_K: d(2) + dmin(2) + scales[16] + qs[64] = 84
            Self::Q2K => 84,
            // Q3_K: d(2) + hmask[32] + qs[64] + scales[12] = 110
            Self::Q3K => 110,
            // Q4_K: d(2) + dmin(2) + scales[12] + qs[128] = 144
            Self::Q4K => 144,
            // Q5_K: d(2) + dmin(2) + scales[12] + qh[32] + qs[128] = 176
            Self::Q5K => 176,
            // Q6_K: ql[128] + qh[64] + scales[16] + d(2) = 210
            Self::Q6K => 210,
            // Q8_K: d(2) + dmin(2) + qs[256] = 292 (approximate)
            Self::Q8K => 292,
            // IQ2_XXS: d(2) + qs[QK_K/8 = 32] * 2 bytes = 66
            // (sizeof(block_iq2_xxs), verified in ggml-common.h).
            Self::IQ2xxxs => 66,
            // IQ2_XS: d(2) + qs[32] u16 (64) + scales[8] = 74.
            Self::IQ2xs => 74,
            // IQ2_S: d(2) + qs[64] + qh[8] + scales[8] = 82.
            Self::IQ2s => 82,
            // IQ3_XXS: d(2) + qs[3*(QK_K/8)] = 2 + 96 = 98
            Self::IQ3xxxs => 98,
            // IQ3_S: d(2) + qs[64] + qh[8] + signs[32] + scales[4] = 110.
            Self::IQ3s => 110,
            // IQ4_XS: d(2) + scales_h(2) + scales_l[4] + qs[128] = 136.
            Self::IQ4xs => 136,
            // Ternary: f32 scale (4) + 128/4 packed bytes (32) = 36 per block.
            Self::Ternary => 36,
            _ => 4,
        }
    }

    /// Whether [`dequantize`] (and therefore the mmap'd quantised path) can
    /// decode this type. Unsupported types must fail loudly instead of being
    /// silently treated as zeros.
    pub fn supports_dequant(&self) -> bool {
        matches!(
            self,
            Self::F32
                | Self::F16
                | Self::Bf16
                | Self::Q8_0
                | Self::Q4_0
                | Self::Q2K
                | Self::Q4K
                | Self::Q5K
                | Self::Q6K
                | Self::IQ2xxxs
                | Self::IQ2xs
                | Self::IQ2s
                | Self::IQ3xxxs
                | Self::IQ3s
                | Self::IQ4xs
                | Self::Ternary
        )
    }

    /// Whether this is a quantized type requiring dequantization.
    pub fn is_quantized(&self) -> bool {
        matches!(
            self,
            Self::Q4_0
                | Self::Q4_1
                | Self::Q5_0
                | Self::Q5_1
                | Self::Q8_0
                | Self::Q8_1
                | Self::Q2K
                | Self::Q3K
                | Self::Q4K
                | Self::Q5K
                | Self::Q6K
                | Self::Q8K
                | Self::IQ2xxxs
                | Self::IQ2xs
                | Self::IQ2s
                | Self::IQ3xxxs
                | Self::IQ3s
                | Self::IQ4xs
                | Self::IQ1s
                | Self::IQ4nl
                | Self::IQ1m
                | Self::Ternary
        )
    }
}

// ---------------------------------------------------------------------------
// GGUF data types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum GgufValue {
    UInt8(u8),
    Int8(i8),
    UInt16(u16),
    Int16(i16),
    UInt32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    UInt64(u64),
    Int64(i64),
    Float64(f64),
    Array(Vec<GgufValue>),
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub n_dimensions: u32,
    pub dimensions: Vec<u64>,
    pub ggml_type: GgmlType,
    pub offset: u64,
}

#[derive(Debug)]
pub struct GgufFile {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata: HashMap<String, GgufValue>,
    pub tensor_infos: HashMap<String, GgufTensorInfo>,
    pub data_offset: u64,
    pub alignment: u64,
    pub path: PathBuf,
}

#[derive(Debug)]
pub struct LoadedGgufTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

// ---------------------------------------------------------------------------
// Binary reader helpers
// ---------------------------------------------------------------------------

fn read_u8(r: &mut impl Read) -> Result<u8> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf)?;
    Ok(buf[0])
}

fn read_i32(r: &mut impl Read) -> Result<i32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(i32::from_le_bytes(buf))
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64(r: &mut impl Read) -> Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_f32(r: &mut impl Read) -> Result<f32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

fn read_f64(r: &mut impl Read) -> Result<f64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(f64::from_le_bytes(buf))
}

fn read_string(r: &mut impl Read) -> Result<String> {
    let len = read_u64(r)?;
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| FerrisResError::Shape(format!("Invalid GGUF string: {}", e)))
}

fn read_value(r: &mut impl Read, vtype: u32) -> Result<GgufValue> {
    match vtype {
        GGUF_TYPE_UINT8 => Ok(GgufValue::UInt8(read_u8(r)?)),
        GGUF_TYPE_INT8 => {
            let v = read_u8(r)?;
            Ok(GgufValue::Int8(v as i8))
        }
        GGUF_TYPE_UINT16 => {
            let mut buf = [0u8; 2];
            r.read_exact(&mut buf)?;
            Ok(GgufValue::UInt16(u16::from_le_bytes(buf)))
        }
        GGUF_TYPE_INT16 => {
            let mut buf = [0u8; 2];
            r.read_exact(&mut buf)?;
            Ok(GgufValue::Int16(i16::from_le_bytes(buf)))
        }
        GGUF_TYPE_UINT32 => Ok(GgufValue::UInt32(read_u32(r)?)),
        GGUF_TYPE_INT32 => Ok(GgufValue::Int32(read_i32(r)?)),
        GGUF_TYPE_FLOAT32 => Ok(GgufValue::Float32(read_f32(r)?)),
        GGUF_TYPE_BOOL => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        GGUF_TYPE_STRING => Ok(GgufValue::String(read_string(r)?)),
        GGUF_TYPE_UINT64 => Ok(GgufValue::UInt64(read_u64(r)?)),
        GGUF_TYPE_INT64 => {
            let mut buf = [0u8; 8];
            r.read_exact(&mut buf)?;
            Ok(GgufValue::Int64(i64::from_le_bytes(buf)))
        }
        GGUF_TYPE_FLOAT64 => Ok(GgufValue::Float64(read_f64(r)?)),
        GGUF_TYPE_ARRAY => {
            let elem_type = read_u32(r)?;
            let len = read_u64(r)?;
            let mut items = Vec::with_capacity(len as usize);
            for _ in 0..len {
                items.push(read_value(r, elem_type)?);
            }
            Ok(GgufValue::Array(items))
        }
        other => Err(FerrisResError::Unsupported(format!(
            "Unsupported GGUF value type: {}",
            other
        ))),
    }
}

// ---------------------------------------------------------------------------
// Dequantization
// ---------------------------------------------------------------------------

/// Dequantize a block of Q8_0 data to f32.
/// Q8_0: [f16 scale, i8 × 32] per block of 32.
fn dequantize_q8_0(raw: &[u8], n_elements: usize) -> Vec<f32> {
    let block_size = 32usize;
    let bytes_per_block = 34usize; // 2 (f16 scale) + 32 (i8 values)
    let n_blocks = (n_elements + block_size - 1) / block_size;
    let mut out = Vec::with_capacity(n_elements);

    for b in 0..n_blocks {
        let block_start = b * bytes_per_block;
        if block_start + 2 > raw.len() {
            break;
        }
        let scale_bytes = [raw[block_start], raw[block_start + 1]];
        let scale_bits = u16::from_le_bytes(scale_bytes);
        let scale = f16_to_f32(scale_bits);

        let vals_start = block_start + 2;
        for i in 0..block_size {
            let idx = b * block_size + i;
            if idx >= n_elements {
                break;
            }
            if vals_start + i < raw.len() {
                let q = raw[vals_start + i] as i8 as f32;
                out.push(q * scale);
            } else {
                out.push(0.0);
            }
        }
    }
    out
}

/// Quantise f32 data to GGUF Q8_0 (32-element blocks: f16 scale + 32 i8).
///
/// The block scale is `max_abs / 127`, stored as f16, and each value is
/// rounded to the nearest i8 with that scale. The round-trip error is at most
/// half a quantisation step plus the f16 scale error; the overlay gate records
/// this path as `q8_replacement` because it is a lossy replacement of the
/// edited tensor, not a bit-identical patch.
pub fn quantize_q8_0(data: &[f32]) -> Result<Vec<u8>> {
    const BLOCK: usize = 32;
    if data.is_empty() {
        return Err(FerrisResError::Shape("Q8_0 quantise: empty tensor".into()));
    }
    if data.len() % BLOCK != 0 {
        return Err(FerrisResError::Shape(format!(
            "Q8_0 quantise: {} elements is not a multiple of {BLOCK}",
            data.len()
        )));
    }
    let mut out = Vec::with_capacity((data.len() / BLOCK) * 34);
    for block in data.chunks_exact(BLOCK) {
        let max_abs = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = max_abs / 127.0;
        let scale_bits = half::f16::from_f32(scale).to_bits();
        let stored_scale = half::f16::from_bits(scale_bits).to_f32();
        let inv = if stored_scale != 0.0 {
            1.0 / stored_scale
        } else {
            0.0
        };
        out.extend_from_slice(&scale_bits.to_le_bytes());
        for &value in block {
            let q = (value * inv).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    Ok(out)
}

/// Dequantize Q4_0: [f16 scale, 16 bytes (4 bits each)] per block of 32.
fn dequantize_q4_0(raw: &[u8], n_elements: usize) -> Vec<f32> {
    let block_size = 32usize;
    let bytes_per_block = 18usize; // 2 (scale) + 16 (4-bit packed)
    let n_blocks = (n_elements + block_size - 1) / block_size;
    let mut out = Vec::with_capacity(n_elements);

    for b in 0..n_blocks {
        let block_start = b * bytes_per_block;
        if block_start + 2 > raw.len() {
            break;
        }
        let scale = f16_to_f32(u16::from_le_bytes([raw[block_start], raw[block_start + 1]]));

        let qs_start = block_start + 2;
        // llama.cpp layout: byte j holds the low nibble for element j and the
        // high nibble for element j + 16 (not an interleaved pair).
        for j in 0..block_size {
            let idx = b * block_size + j;
            if idx >= n_elements {
                break;
            }
            let byte = raw[qs_start + (j % (block_size / 2))];
            let nib = if j < block_size / 2 {
                byte & 0x0F
            } else {
                byte >> 4
            };
            out.push((nib as f32 - 8.0) * scale);
        }
    }
    out
}

/// Helper: extract scale and min from Q4_K/Q5_K packed scales.
#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    let (sc, m) = if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    };
    (sc, m)
}

/// Bit-accurate Q2_K dequantization.
/// Block layout (84 bytes, 256 elements):
///   scales[16]: scale/min pairs, 4 bits each
///   qs[64]: 2-bit quantized values
///   d: f16 super-block scale
///   dmin: f16 super-block min scale
/// Reference: llama.cpp dequantize_row_q2_K()
fn dequantize_q2_k(raw: &[u8], n_elements: usize) -> Vec<f32> {
    let block_size = 256usize;
    let bytes_per_block = 84usize; // scales(16) + qs(64) + d(2) + dmin(2)
    let n_blocks = (n_elements + block_size - 1) / block_size;
    let mut out = Vec::with_capacity(n_elements);

    for b in 0..n_blocks {
        let bs = b * bytes_per_block;
        if bs + bytes_per_block > raw.len() {
            let remaining = n_elements.saturating_sub(b * block_size);
            out.extend(std::iter::repeat(0.0f32).take(remaining));
            continue;
        }

        // Layout: scales[0..16] + qs[0..64] + d(f16) + dmin(f16)
        let d = f16_to_f32(u16::from_le_bytes([raw[bs + 80], raw[bs + 81]]));
        let min = f16_to_f32(u16::from_le_bytes([raw[bs + 82], raw[bs + 83]]));

        let mut is = 0usize;
        let mut q_offset = 16usize; // qs starts after scales

        for _n in (0..block_size).step_by(128) {
            let mut shift = 0u32;
            for _j in 0..4 {
                let sc = raw[bs + is];
                is += 1;
                let dl = d * (sc & 0xF) as f32;
                let ml = min * (sc >> 4) as f32;
                for l in 0..16 {
                    let q_val = ((raw[bs + q_offset + l] >> shift) & 3) as i8;
                    out.push(dl * q_val as f32 - ml);
                }

                let sc = raw[bs + is];
                is += 1;
                let dl = d * (sc & 0xF) as f32;
                let ml = min * (sc >> 4) as f32;
                for l in 0..16 {
                    let q_val = ((raw[bs + q_offset + l + 16] >> shift) & 3) as i8;
                    out.push(dl * q_val as f32 - ml);
                }

                shift += 2;
            }
            q_offset += 32;
        }
    }

    out.truncate(n_elements);
    out
}

/// Bit-accurate Q4_K dequantization.
/// Block layout (144 bytes, 256 elements):
///   d: f16 super-block scale
///   dmin: f16 super-block min scale
///   scales[12]: 6-bit packed scale+min pairs (8 sub-blocks)
///   qs[128]: 4-bit quantized values
/// Reference: llama.cpp dequantize_row_q4_K()
fn dequantize_q4_k(raw: &[u8], n_elements: usize) -> Vec<f32> {
    let block_size = 256usize;
    let bytes_per_block = 144usize;
    let n_blocks = (n_elements + block_size - 1) / block_size;
    let mut out = Vec::with_capacity(n_elements);

    for b in 0..n_blocks {
        let bs = b * bytes_per_block;
        if bs + bytes_per_block > raw.len() {
            let remaining = n_elements.saturating_sub(b * block_size);
            out.extend(std::iter::repeat(0.0f32).take(remaining));
            continue;
        }

        // Layout: d(2) + dmin(2) + scales(12) + qs(128)
        let d = f16_to_f32(u16::from_le_bytes([raw[bs], raw[bs + 1]]));
        let min = f16_to_f32(u16::from_le_bytes([raw[bs + 2], raw[bs + 3]]));

        let qs_start = bs + 4 + 12; // qs starts after d+dmin+scales
        let mut is = 0usize;

        for j in (0..block_size).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, &raw[bs + 4..bs + 16]);
            let d1 = d * sc1 as f32;
            let m1 = min * m1 as f32;
            is += 1;

            let (sc2, m2) = get_scale_min_k4(is, &raw[bs + 4..bs + 16]);
            let d2 = d * sc2 as f32;
            let m2 = min * m2 as f32;
            is += 1;

            let q_base = qs_start + (j / 2); // Each byte holds 2 nibbles
            for l in 0..32 {
                out.push(d1 * (raw[q_base + l] & 0x0F) as f32 - m1);
            }
            for l in 0..32 {
                out.push(d2 * (raw[q_base + l] >> 4) as f32 - m2);
            }
        }
    }

    out.truncate(n_elements);
    out
}

/// Bit-accurate Q5_K dequantization.
/// Block layout (176 bytes, 256 elements):
///   d: f16 super-block scale
///   dmin: f16 super-block min scale
///   scales[12]: 6-bit packed scale+min pairs (8 sub-blocks)
///   qh[32]: high bits (5th bit per element)
///   qs[128]: low 4 bits per element
/// Reference: llama.cpp dequantize_row_q5_K()
fn dequantize_q5_k(raw: &[u8], n_elements: usize) -> Vec<f32> {
    let block_size = 256usize;
    let bytes_per_block = 176usize;
    let n_blocks = (n_elements + block_size - 1) / block_size;
    let mut out = Vec::with_capacity(n_elements);

    for b in 0..n_blocks {
        let bs = b * bytes_per_block;
        if bs + bytes_per_block > raw.len() {
            let remaining = n_elements.saturating_sub(b * block_size);
            out.extend(std::iter::repeat(0.0f32).take(remaining));
            continue;
        }

        // Layout: d(2) + dmin(2) + scales(12) + qh(32) + qs(128)
        let d = f16_to_f32(u16::from_le_bytes([raw[bs], raw[bs + 1]]));
        let min = f16_to_f32(u16::from_le_bytes([raw[bs + 2], raw[bs + 3]]));
        let scales_start = bs + 4;
        let qh_start = bs + 4 + 12;
        let qs_start = bs + 4 + 12 + 32;

        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;

        for j in (0..block_size).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, &raw[scales_start..scales_start + 12]);
            let d1 = d * sc1 as f32;
            let m1 = min * m1 as f32;

            let (sc2, m2) = get_scale_min_k4(is + 1, &raw[scales_start..scales_start + 12]);
            let d2 = d * sc2 as f32;
            let m2 = min * m2 as f32;
            is += 2;

            let ql_base = qs_start + (j / 2);
            // `qh` is a fixed 32-byte window re-read for every 64-element
            // group; only the bit masks (u1/u2) advance. Advancing the base
            // reads into `qs` and corrupts the high bit of later groups.
            let qh_base = qh_start;

            for l in 0..32 {
                let low4 = raw[ql_base + l] & 0x0F;
                let high = if raw[qh_base + l] & u1 != 0 { 16 } else { 0 };
                out.push(d1 * (low4 + high) as f32 - m1);
            }
            for l in 0..32 {
                let low4 = raw[ql_base + l] >> 4;
                let high = if raw[qh_base + l] & u2 != 0 { 16 } else { 0 };
                out.push(d2 * (low4 + high) as f32 - m2);
            }

            u1 <<= 2;
            u2 <<= 2;
        }
    }

    out.truncate(n_elements);
    out
}

/// Bit-accurate Q6_K dequantization.
/// Block layout (210 bytes, 256 elements), matching `block_q6_K` in
/// llama.cpp/ggml:
///   ql[128]: lower 4 bits
///   qh[64]: upper 2 bits
///   scales[16]: int8 per-sub-block scales
///   d[2]: f16 super-block scale (negative: quantiser uses max / -128)
/// Reference: llama.cpp dequantize_row_q6_K()
fn dequantize_q6_k(raw: &[u8], n_elements: usize) -> Vec<f32> {
    let block_size = 256usize;
    let bytes_per_block = 210usize;
    let n_blocks = (n_elements + block_size - 1) / block_size;
    let mut out = vec![0.0f32; n_elements];

    for b in 0..n_blocks {
        let bs = b * bytes_per_block;
        if bs + bytes_per_block > raw.len() {
            continue;
        }

        // Layout: ql(128) + qh(64) + scales(16) + d(2)
        let d = f16_to_f32(u16::from_le_bytes([raw[bs + 208], raw[bs + 209]]));
        let ql_start = bs;
        let qh_start = bs + 128;
        let sc_start = bs + 192;

        let mut ql_off = 0usize;
        let mut qh_off = 0usize;
        let mut sc_off = 0usize;

        for (g, _n) in (0..block_size).step_by(128).enumerate() {
            let y = b * block_size + g * 128;
            let sc = &raw[sc_start..sc_start + 16];
            for l in 0..32 {
                let is_idx = l / 16;

                let q1 = (((raw[ql_start + ql_off + l] & 0x0F) as i32)
                    | (((raw[qh_start + qh_off + l] >> 0) & 3) as i32) << 4)
                    - 32;
                let q2 = (((raw[ql_start + ql_off + l + 32] & 0x0F) as i32)
                    | (((raw[qh_start + qh_off + l] >> 2) & 3) as i32) << 4)
                    - 32;
                let q3 = (((raw[ql_start + ql_off + l] >> 4) as i32)
                    | (((raw[qh_start + qh_off + l] >> 4) & 3) as i32) << 4)
                    - 32;
                let q4 = (((raw[ql_start + ql_off + l + 32] >> 4) as i32)
                    | (((raw[qh_start + qh_off + l] >> 6) & 3) as i32) << 4)
                    - 32;

                // ggml writes four contiguous 32-value lanes, not interleaved:
                // y[l], y[l+32], y[l+64], y[l+96].
                let vals = [
                    (l, d * (sc[sc_off + is_idx] as i8) as f32 * q1 as f32),
                    (
                        l + 32,
                        d * (sc[sc_off + is_idx + 2] as i8) as f32 * q2 as f32,
                    ),
                    (
                        l + 64,
                        d * (sc[sc_off + is_idx + 4] as i8) as f32 * q3 as f32,
                    ),
                    (
                        l + 96,
                        d * (sc[sc_off + is_idx + 6] as i8) as f32 * q4 as f32,
                    ),
                ];
                for (off, v) in vals {
                    if y + off < n_elements {
                        out[y + off] = v;
                    }
                }
            }
            ql_off += 64;
            qh_off += 32;
            sc_off += 8;
        }
    }

    out
}

// ---------------------------------------------------------------------------
// IQ2 family
// ---------------------------------------------------------------------------

/// Bit-accurate IQ2_XXS dequantization.
///
/// Block layout (66 bytes, 256 elements), matching `block_iq2_xxs`:
///   d: f16 super-block scale (2 bytes)
///   qs[32]: 32 u16 (64 bytes); each group of four u16 (8 bytes) encodes one
///           32-element sub-block:
///     - first u32: four 8-bit indices into `iq2xxs_grid`
///     - second u32: four 7-bit sign indices (bits 0..27) + 4-bit scale
///       (bits 28..31)
/// Reference: llama.cpp `dequantize_row_iq2_xxs()`.
fn dequantize_iq2_xxs(raw: &[u8], n_elements: usize) -> Vec<f32> {
    const BLOCK_SIZE: usize = 256;
    const BYTES_PER_BLOCK: usize = 66;
    let n_blocks = n_elements.div_ceil(BLOCK_SIZE);
    let mut out = Vec::with_capacity(n_elements);

    for b in 0..n_blocks {
        let bs = b * BYTES_PER_BLOCK;
        if bs + BYTES_PER_BLOCK > raw.len() {
            let remaining = n_elements.saturating_sub(b * BLOCK_SIZE);
            out.extend(std::iter::repeat(0.0f32).take(remaining));
            continue;
        }

        let d = f16_to_f32(u16::from_le_bytes([raw[bs], raw[bs + 1]]));

        for ib32 in 0..BLOCK_SIZE / 32 {
            // `memcpy(aux32, x[i].qs + 4*ib32, 2*sizeof(uint32_t))`:
            // 4 u16 == 8 bytes == two u32, little-endian.
            let qs = bs + 2 + 8 * ib32;
            let aux32_0 = u32::from_le_bytes([raw[qs], raw[qs + 1], raw[qs + 2], raw[qs + 3]]);
            let aux32_1 = u32::from_le_bytes([raw[qs + 4], raw[qs + 5], raw[qs + 6], raw[qs + 7]]);
            let db = d * (0.5 + (aux32_1 >> 28) as f32) * 0.25;

            let aux8 = aux32_0.to_le_bytes();
            for l in 0..4 {
                let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux32_1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    let sign = if signs & KMASK_IQ2XS[j] != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    out.push(db * grid[j] as f32 * sign);
                }
            }
        }
    }

    out.truncate(n_elements);
    out
}

/// Bit-accurate IQ2_XS dequantization.
///
/// Block layout (74 bytes, 256 elements), matching `block_iq2_xs`:
///   d: f16 super-block scale (2 bytes)
///   qs[32]: 32 u16 (64 bytes), four per 32-element sub-block. Low 9 bits are
///           an index into `iq2xs_grid`; high 7 bits are a `ksigns_iq2xs`
///           index.
///   scales[8]: one byte per sub-block; low nibble scales the first two grid
///              entries (16 values), high nibble the last two (16 values).
/// Reference: llama.cpp `dequantize_row_iq2_xs()`.
fn dequantize_iq2_xs(raw: &[u8], n_elements: usize) -> Vec<f32> {
    const BLOCK_SIZE: usize = 256;
    const BYTES_PER_BLOCK: usize = 74;
    let n_blocks = n_elements.div_ceil(BLOCK_SIZE);
    let mut out = Vec::with_capacity(n_elements);

    for b in 0..n_blocks {
        let bs = b * BYTES_PER_BLOCK;
        if bs + BYTES_PER_BLOCK > raw.len() {
            let remaining = n_elements.saturating_sub(b * BLOCK_SIZE);
            out.extend(std::iter::repeat(0.0f32).take(remaining));
            continue;
        }

        let d = f16_to_f32(u16::from_le_bytes([raw[bs], raw[bs + 1]]));
        let scales = bs + 2 + 64;

        for ib32 in 0..BLOCK_SIZE / 32 {
            let sc = raw[scales + ib32];
            let db = [
                d * (0.5 + (sc & 0x0f) as f32) * 0.25,
                d * (0.5 + (sc >> 4) as f32) * 0.25,
            ];

            for l in 0..4 {
                let qoff = bs + 2 + 2 * (4 * ib32 + l);
                let q = u16::from_le_bytes([raw[qoff], raw[qoff + 1]]);
                let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                let dl = db[l / 2];
                for j in 0..8 {
                    let sign = if signs & KMASK_IQ2XS[j] != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    out.push(dl * grid[j] as f32 * sign);
                }
            }
        }
    }

    out.truncate(n_elements);
    out
}

/// Bit-accurate IQ2_S dequantization.
///
/// Block layout (82 bytes, 256 elements), matching `block_iq2_s`:
///   d: f16 super-block scale (2 bytes)
///   qs[64]: first 32 bytes are low 8 bits of the grid index, next 32 bytes
///           are the per-entry sign masks (the reference derives `signs` from
///           `qs + QK_K/8`).
///   qh[8]: one byte per 32-element sub-block; two high grid-index bits per
///          entry, packed as bits (0,1), (2,3), (4,5), (6,7).
///   scales[8]: low/high nibbles scale the first/last two grid entries.
/// Reference: llama.cpp `dequantize_row_iq2_s()`.
fn dequantize_iq2_s(raw: &[u8], n_elements: usize) -> Vec<f32> {
    const BLOCK_SIZE: usize = 256;
    const BYTES_PER_BLOCK: usize = 82;
    let n_blocks = n_elements.div_ceil(BLOCK_SIZE);
    let mut out = Vec::with_capacity(n_elements);

    for b in 0..n_blocks {
        let bs = b * BYTES_PER_BLOCK;
        if bs + BYTES_PER_BLOCK > raw.len() {
            let remaining = n_elements.saturating_sub(b * BLOCK_SIZE);
            out.extend(std::iter::repeat(0.0f32).take(remaining));
            continue;
        }

        let d = f16_to_f32(u16::from_le_bytes([raw[bs], raw[bs + 1]]));
        let qs = bs + 2;
        let qh = bs + 2 + 64;
        let signs = qs + 32;
        let scales = qh + 8;

        for ib32 in 0..BLOCK_SIZE / 32 {
            let sc = raw[scales + ib32];
            let db = [
                d * (0.5 + (sc & 0x0f) as f32) * 0.25,
                d * (0.5 + (sc >> 4) as f32) * 0.25,
            ];

            for l in 0..4 {
                let low = raw[qs + 4 * ib32 + l] as u32;
                let high = ((raw[qh + ib32] as u32) << (8 - 2 * l)) & 0x300;
                let grid = IQ2S_GRID[(low | high) as usize].to_le_bytes();
                let sign_mask = raw[signs + 4 * ib32 + l];
                let dl = db[l / 2];
                for j in 0..8 {
                    let sign = if sign_mask & KMASK_IQ2XS[j] != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    out.push(dl * grid[j] as f32 * sign);
                }
            }
        }
    }

    out.truncate(n_elements);
    out
}

// ---------------------------------------------------------------------------
// IQ3_XXS lookup tables
// ---------------------------------------------------------------------------
//
// Copied verbatim from llama.cpp `ggml/src/ggml-common.h` (master @
// 5bc3f57a4c96b5dc1e3537404643a969db190c2e, fetched 2026-12-07), matching the
// upstream block layout used by
// `dequantize_row_iq3_xxs`. Each `u32` entry packs four 8-bit grid values; the
// dequantiser reads them with `to_le_bytes()`.

#[rustfmt::skip]
pub(crate) const IQ3XXS_GRID: [u32; 256] = [
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
];

/// Bit-accurate IQ3_XXS dequantization.
/// Block layout (98 bytes, 256 elements), matching `block_iq3_xxs` in
/// llama.cpp/ggml:
///   d[2]: f16 super-block scale
///   qs[96]: 64 low-bit grid indices followed by eight 4-byte aux words
///           (scale in the top nibble, 28 bits of sign data)
/// Reference: llama.cpp dequantize_row_iq3_xxs()
fn dequantize_iq3_xxs(raw: &[u8], n_elements: usize) -> Vec<f32> {
    const BLOCK_SIZE: usize = 256;
    const BYTES_PER_BLOCK: usize = 98;
    let n_blocks = n_elements / BLOCK_SIZE;
    let mut out = vec![0.0f32; n_elements];

    for b in 0..n_blocks {
        let bs = b * BYTES_PER_BLOCK;
        if bs + BYTES_PER_BLOCK > raw.len() {
            break;
        }

        let d = f16_to_f32(u16::from_le_bytes([raw[bs], raw[bs + 1]]));
        let qs_start = bs + 2;
        let scales_and_signs = qs_start + 64;
        let y_base = b * BLOCK_SIZE;

        for ib32 in 0..8 {
            let ss = scales_and_signs + 4 * ib32;
            let aux32 = u32::from_le_bytes([raw[ss], raw[ss + 1], raw[ss + 2], raw[ss + 3]]);
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;

            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let grid1 = IQ3XXS_GRID[raw[qs_start + 8 * ib32 + 2 * l] as usize].to_le_bytes();
                let grid2 =
                    IQ3XXS_GRID[raw[qs_start + 8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
                let y = y_base + 32 * ib32 + 8 * l;
                for j in 0..4 {
                    let s1 = if signs & KMASK_IQ2XS[j] != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    let s2 = if signs & KMASK_IQ2XS[j + 4] != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    out[y + j] = db * grid1[j] as f32 * s1;
                    out[y + j + 4] = db * grid2[j] as f32 * s2;
                }
            }
        }
    }

    out
}

/// Bit-accurate IQ3_S dequantization.
/// Block layout (110 bytes, 256 elements), matching `block_iq3_s`:
///   d[2]: f16 super-block scale
///   qs[64]: low 8 bits of each 9-bit grid index
///   qh[8]: high grid bits
///   signs[32]: sign masks
///   scales[4]: two 4-bit sub-block scales per byte
/// Reference: llama.cpp dequantize_row_iq3_s()
fn dequantize_iq3_s(raw: &[u8], n_elements: usize) -> Vec<f32> {
    const BLOCK_SIZE: usize = 256;
    const BYTES_PER_BLOCK: usize = 110;
    let n_blocks = n_elements / BLOCK_SIZE;
    let mut out = vec![0.0f32; n_elements];

    for b in 0..n_blocks {
        let bs = b * BYTES_PER_BLOCK;
        if bs + BYTES_PER_BLOCK > raw.len() {
            break;
        }

        let d = f16_to_f32(u16::from_le_bytes([raw[bs], raw[bs + 1]]));
        let qs_base = bs + 2;
        let qh_base = qs_base + 64;
        let signs_base = qh_base + 8;
        let scales_base = signs_base + 32;
        let y_base = b * BLOCK_SIZE;

        for pair in 0..4 {
            let scale = raw[scales_base + pair];
            let db1 = d * (1.0 + 2.0 * (scale & 0xf) as f32);
            let db2 = d * (1.0 + 2.0 * (scale >> 4) as f32);
            let qs = qs_base + pair * 16;
            let signs = signs_base + pair * 8;

            // First 32 values: qh[0], db1.
            for l in 0..4 {
                let idx1 = (raw[qs + 2 * l] as usize)
                    | ((((raw[qh_base + pair * 2] as u32) << (8 - 2 * l)) & 256) as usize);
                let idx2 = (raw[qs + 2 * l + 1] as usize)
                    | ((((raw[qh_base + pair * 2] as u32) << (7 - 2 * l)) & 256) as usize);
                let grid1 = IQ3S_GRID[idx1].to_le_bytes();
                let grid2 = IQ3S_GRID[idx2].to_le_bytes();
                let sign = raw[signs + l];
                let y = y_base + pair * 64 + 8 * l;
                for j in 0..4 {
                    let s1 = if sign & KMASK_IQ2XS[j] != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    let s2 = if sign & KMASK_IQ2XS[j + 4] != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    out[y + j] = db1 * grid1[j] as f32 * s1;
                    out[y + j + 4] = db1 * grid2[j] as f32 * s2;
                }
            }

            // Second 32 values: qh[1], db2, next qs/signs bytes.
            for l in 0..4 {
                let idx1 = (raw[qs + 8 + 2 * l] as usize)
                    | ((((raw[qh_base + pair * 2 + 1] as u32) << (8 - 2 * l)) & 256) as usize);
                let idx2 = (raw[qs + 8 + 2 * l + 1] as usize)
                    | ((((raw[qh_base + pair * 2 + 1] as u32) << (7 - 2 * l)) & 256) as usize);
                let grid1 = IQ3S_GRID[idx1].to_le_bytes();
                let grid2 = IQ3S_GRID[idx2].to_le_bytes();
                let sign = raw[signs + 4 + l];
                let y = y_base + pair * 64 + 32 + 8 * l;
                for j in 0..4 {
                    let s1 = if sign & KMASK_IQ2XS[j] != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    let s2 = if sign & KMASK_IQ2XS[j + 4] != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    out[y + j] = db2 * grid1[j] as f32 * s1;
                    out[y + j + 4] = db2 * grid2[j] as f32 * s2;
                }
            }
        }
    }

    out
}

/// Non-linear 4-bit lookup used by IQ4_XS.
pub(crate) const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Bit-accurate IQ4_XS dequantization.
/// Block layout (136 bytes, 256 elements), matching `block_iq4_xs`:
///   d[2]: f16 super-block scale
///   scales_h[2]: two high bits per 32-element sub-block
///   scales_l[4]: four low bits per sub-block
///   qs[128]: 4-bit non-linear quant values
/// Reference: llama.cpp dequantize_row_iq4_xs()
fn dequantize_iq4_xs(raw: &[u8], n_elements: usize) -> Vec<f32> {
    const BLOCK_SIZE: usize = 256;
    const BYTES_PER_BLOCK: usize = 136;
    let n_blocks = n_elements / BLOCK_SIZE;
    let mut out = vec![0.0f32; n_elements];

    for b in 0..n_blocks {
        let bs = b * BYTES_PER_BLOCK;
        if bs + BYTES_PER_BLOCK > raw.len() {
            break;
        }

        let d = f16_to_f32(u16::from_le_bytes([raw[bs], raw[bs + 1]]));
        let scales_h = u16::from_le_bytes([raw[bs + 2], raw[bs + 3]]);
        let scales_l = bs + 4;
        let qs = bs + 8;
        let y_base = b * BLOCK_SIZE;

        for ib in 0..8 {
            let low = (raw[scales_l + ib / 2] >> (4 * (ib % 2))) & 0xf;
            let high = ((scales_h >> (2 * ib)) & 3) as u8;
            let ls = (low | (high << 4)) as i32;
            let dl = d * (ls - 32) as f32;
            for j in 0..16 {
                let byte = raw[qs + ib * 16 + j];
                out[y_base + ib * 32 + j] = dl * KVALUES_IQ4NL[(byte & 0xf) as usize] as f32;
                out[y_base + ib * 32 + 16 + j] = dl * KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
            }
        }
    }

    out
}

// Reuse the f16_to_f32 from safetensors.rs
pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = (h >> 15) & 1;
    let exp = (h >> 10) & 0x1F;
    let mant = h & 0x3FF;

    if exp == 0 {
        if mant == 0 {
            return if sign == 1 { -0.0 } else { 0.0 };
        }
        let val = (mant as f32) * 2f32.powi(-24);
        return if sign == 1 { -val } else { val };
    }
    if exp == 31 {
        if mant == 0 {
            return if sign == 1 {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
        }
        return f32::NAN;
    }
    let val = (1.0 + (mant as f32) / 1024.0) * 2f32.powi(exp as i32 - 15);
    if sign == 1 {
        -val
    } else {
        val
    }
}

fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Dequantize raw tensor data to f32 based on GGML type.
pub fn dequantize(raw: &[u8], ggml_type: GgmlType, n_elements: usize) -> Result<Vec<f32>> {
    match ggml_type {
        GgmlType::F32 => {
            if raw.len() < n_elements * 4 {
                return Err(FerrisResError::Shape(format!(
                    "F32 tensor: need {} bytes, got {}",
                    n_elements * 4,
                    raw.len()
                )));
            }
            Ok(raw
                .chunks_exact(4)
                .take(n_elements)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        GgmlType::F16 => {
            if raw.len() < n_elements * 2 {
                return Err(FerrisResError::Shape(format!(
                    "F16 tensor: need {} bytes, got {}",
                    n_elements * 2,
                    raw.len()
                )));
            }
            Ok(raw
                .chunks_exact(2)
                .take(n_elements)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        GgmlType::Bf16 => {
            if raw.len() < n_elements * 2 {
                return Err(FerrisResError::Shape(format!(
                    "BF16 tensor: need {} bytes, got {}",
                    n_elements * 2,
                    raw.len()
                )));
            }
            Ok(raw
                .chunks_exact(2)
                .take(n_elements)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        GgmlType::Q8_0 => Ok(dequantize_q8_0(raw, n_elements)),
        GgmlType::Q4_0 => Ok(dequantize_q4_0(raw, n_elements)),
        GgmlType::Q2K => Ok(dequantize_q2_k(raw, n_elements)),
        GgmlType::Q4K => Ok(dequantize_q4_k(raw, n_elements)),
        GgmlType::Q5K => Ok(dequantize_q5_k(raw, n_elements)),
        GgmlType::Q6K => Ok(dequantize_q6_k(raw, n_elements)),
        GgmlType::IQ2xxxs => Ok(dequantize_iq2_xxs(raw, n_elements)),
        GgmlType::IQ2xs => Ok(dequantize_iq2_xs(raw, n_elements)),
        GgmlType::IQ2s => Ok(dequantize_iq2_s(raw, n_elements)),
        GgmlType::IQ3xxxs => {
            if n_elements % 256 != 0 {
                return Err(FerrisResError::Shape(format!(
                    "IQ3_XXS tensor: element count {} is not a multiple of 256",
                    n_elements
                )));
            }
            Ok(dequantize_iq3_xxs(raw, n_elements))
        }
        GgmlType::IQ3s => {
            if n_elements % 256 != 0 {
                return Err(FerrisResError::Shape(format!(
                    "IQ3_S tensor: element count {} is not a multiple of 256",
                    n_elements
                )));
            }
            Ok(dequantize_iq3_s(raw, n_elements))
        }
        GgmlType::IQ4xs => {
            if n_elements % 256 != 0 {
                return Err(FerrisResError::Shape(format!(
                    "IQ4_XS tensor: element count {} is not a multiple of 256",
                    n_elements
                )));
            }
            Ok(dequantize_iq4_xs(raw, n_elements))
        }
        GgmlType::Ternary => {
            // The writer zero-pads the final partial group, so the blob always
            // holds `ceil(n_elements / 128)` full blocks; `dequantize_ternary`
            // truncates the output back to `n_elements`. Any element count is
            // therefore valid here.
            Ok(dequantize_ternary(raw, n_elements))
        }
        other => Err(FerrisResError::Unsupported(format!(
            "Cannot dequantize GGML type {:?}",
            other
        ))),
    }
}

/// Dequantize a FerrisRes ternary block: f32 scale (4 bytes) + 32 packed
/// bytes (128 two-bit codes, 4 per byte). Codes: 0b00 = -1, 0b01 = 0, 0b10 = +1.
///
/// The final partial group (when `n_elements` is not a multiple of 128) is
/// zero-padded by the writer; this function truncates the output to
/// `n_elements`. A trailing partial block that runs past the end of `raw`
/// yields zeros for the missing elements.
pub fn dequantize_ternary(raw: &[u8], n_elements: usize) -> Vec<f32> {
    const BLOCK: usize = 128;
    const BLOCK_BYTES: usize = 36; // 4 (f32 scale) + 32 (packed codes)
    let n_blocks = (n_elements + BLOCK - 1) / BLOCK;
    let mut out = Vec::with_capacity(n_elements);

    for b in 0..n_blocks {
        let block_start = b * BLOCK_BYTES;
        if block_start + 4 > raw.len() {
            break;
        }
        let scale = f32::from_le_bytes([
            raw[block_start],
            raw[block_start + 1],
            raw[block_start + 2],
            raw[block_start + 3],
        ]);
        let codes_start = block_start + 4;
        for i in 0..BLOCK {
            let idx = b * BLOCK + i;
            if idx >= n_elements {
                break;
            }
            let byte_idx = codes_start + i / 4;
            if byte_idx < raw.len() {
                let byte = raw[byte_idx];
                let shift = (i % 4) * 2;
                let code = (byte >> shift) & 3;
                let value = match code {
                    0 => -1.0,
                    1 => 0.0,
                    2 => 1.0,
                    _ => 0.0, // 0b11 is unused; treat as 0
                };
                out.push(value * scale);
            } else {
                out.push(0.0);
            }
        }
    }
    out
}

/// Quantise f32 data to FerrisRes ternary format: f32 scale per 128-element
/// group + 32 packed bytes (128 two-bit codes, 4 per byte).
///
/// Codes: 0b00 = -1, 0b01 = 0, 0b10 = +1. The scale is `mean(|w|) / sqrt(2/π)`
/// over the group — the same AbsMean rule `CpuLinear::from_weight` uses, so a
/// model loaded from this artefact reproduces the training-time ternary
/// weights exactly. Stored as f32. Each value is `clamp(round(w / scale), -1, 1)`.
pub fn quantize_ternary(data: &[f32], group_size: usize) -> Result<Vec<u8>> {
    if data.is_empty() {
        return Err(FerrisResError::Shape(
            "Ternary quantise: empty tensor".into(),
        ));
    }
    if group_size != 64 && group_size != 128 {
        return Err(FerrisResError::Shape(format!(
            "Ternary quantise: group_size must be 64 or 128, got {}",
            group_size
        )));
    }
    if data.len() % group_size != 0 {
        return Err(FerrisResError::Shape(format!(
            "Ternary quantise: {} elements is not a multiple of {}",
            data.len(),
            group_size
        )));
    }

    let mut out = Vec::with_capacity((data.len() / group_size) * (4 + group_size / 4));
    for group in data.chunks_exact(group_size) {
        // AbsMean scale rule, matching `crate::model::ternary::quantize_ternary`
        // (α = mean(|W|) / sqrt(2/π)) so the loader's re-quantisation reproduces
        // the training-time ternary weights.
        let sum_abs: f32 = group.iter().map(|v| v.abs()).sum();
        let scale = if sum_abs > 0.0 {
            (sum_abs / group.len() as f32) / crate::model::ternary::ABSMEAN_NORM
        } else {
            1.0 // Avoid division by zero for all-zero groups.
        };
        out.extend_from_slice(&scale.to_le_bytes());

        // Pack 4 codes per byte.
        let mut codes = vec![0u8; group_size / 4];
        for (i, &value) in group.iter().enumerate() {
            let q = (value / scale).round().clamp(-1.0, 1.0) as i8;
            let code = match q {
                -1 => 0u8,
                0 => 1u8,
                1 => 2u8,
                _ => 1u8,
            };
            let byte_idx = i / 4;
            let shift = (i % 4) * 2;
            codes[byte_idx] |= code << shift;
        }
        out.extend_from_slice(&codes);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Parse a GGUF file and load all tensors.
pub fn load_gguf(path: &Path) -> Result<GgufFile> {
    let mut reader = BufReader::new(File::open(path)?);
    let _file_len = reader.get_ref().metadata()?.len();

    // Read magic
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if magic != GGUF_MAGIC {
        return Err(FerrisResError::Shape(format!(
            "Invalid GGUF magic: expected {:?}, got {:?}",
            GGUF_MAGIC, magic
        )));
    }

    let version = read_u32(&mut reader)?;
    if version < 2 || version > 3 {
        return Err(FerrisResError::Unsupported(format!(
            "Unsupported GGUF version: {} (only v2 and v3)",
            version
        )));
    }

    let tensor_count = read_u64(&mut reader)?;
    let metadata_kv_count = read_u64(&mut reader)?;

    // Parse metadata
    let mut metadata = HashMap::new();
    for _ in 0..metadata_kv_count {
        let key = read_string(&mut reader)?;
        let value_type = read_u32(&mut reader)?;
        let value = read_value(&mut reader, value_type)?;
        metadata.insert(key, value);
    }

    // Parse alignment (default 32)
    let alignment = metadata
        .get("general.alignment")
        .and_then(|v| match v {
            GgufValue::UInt32(n) => Some(*n as u64),
            GgufValue::UInt64(n) => Some(*n),
            _ => None,
        })
        .unwrap_or(32);

    // Parse tensor infos
    let mut tensor_infos = HashMap::new();
    for _ in 0..tensor_count {
        let name = read_string(&mut reader)?;
        let n_dimensions = read_u32(&mut reader)?;
        let mut dimensions = Vec::with_capacity(n_dimensions as usize);
        for _ in 0..n_dimensions {
            dimensions.push(read_u64(&mut reader)?);
        }
        let ggml_type_raw = read_u32(&mut reader)?;
        let ggml_type = GgmlType::from_u32(ggml_type_raw);
        let offset = read_u64(&mut reader)?;

        tensor_infos.insert(
            name.clone(),
            GgufTensorInfo {
                name,
                n_dimensions,
                dimensions,
                ggml_type,
                offset,
            },
        );
    }

    // Calculate data offset (aligned)
    let current_pos = reader.stream_position()?;
    let data_offset = ((current_pos + alignment - 1) / alignment) * alignment;

    tracing::info!(
        "GGUF v{}: {} tensors, {} metadata keys, data at offset {}",
        version,
        tensor_count,
        metadata.len(),
        data_offset
    );

    Ok(GgufFile {
        version,
        tensor_count,
        metadata,
        tensor_infos,
        data_offset,
        alignment,
        path: path.to_path_buf(),
    })
}

impl GgufFile {
    /// Get a metadata value as u32.
    pub fn metadata_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(|v| match v {
            GgufValue::UInt32(n) => Some(*n),
            GgufValue::Int32(n) => Some(*n as u32),
            _ => None,
        })
    }

    /// Get a metadata value as f64 (floats and integer scalars).
    pub fn metadata_f64(&self, key: &str) -> Option<f64> {
        self.metadata.get(key).and_then(|v| match v {
            GgufValue::Float32(n) => Some(*n as f64),
            GgufValue::Float64(n) => Some(*n),
            GgufValue::UInt32(n) => Some(*n as f64),
            GgufValue::Int32(n) => Some(*n as f64),
            GgufValue::UInt64(n) => Some(*n as f64),
            GgufValue::Int64(n) => Some(*n as f64),
            _ => None,
        })
    }

    /// Get a metadata value as bool.
    pub fn metadata_bool(&self, key: &str) -> Option<bool> {
        self.metadata.get(key).and_then(|v| match v {
            GgufValue::Bool(b) => Some(*b),
            _ => None,
        })
    }

    /// Get a metadata value as string.
    pub fn metadata_string(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| match v {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        })
    }

    /// Get a metadata value as f32.
    ///
    /// Integer metadata is accepted too, because converters disagree about
    /// whether e.g. `rope.freq_base` is stored as F32 or U32.
    pub fn metadata_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(|v| match v {
            GgufValue::Float32(n) => Some(*n),
            GgufValue::Float64(n) => Some(*n as f32),
            GgufValue::UInt32(n) => Some(*n as f32),
            GgufValue::Int32(n) => Some(*n as f32),
            GgufValue::UInt64(n) => Some(*n as f32),
            GgufValue::Int64(n) => Some(*n as f32),
            _ => None,
        })
    }

    /// Get a metadata value as usize, accepting any integer width.
    pub fn metadata_usize(&self, key: &str) -> Option<usize> {
        self.metadata.get(key).and_then(|v| match v {
            GgufValue::UInt8(n) => Some(*n as usize),
            GgufValue::Int8(n) => Some(*n as usize),
            GgufValue::UInt16(n) => Some(*n as usize),
            GgufValue::Int16(n) => Some(*n as usize),
            GgufValue::UInt32(n) => Some(*n as usize),
            GgufValue::Int32(n) => Some(*n as usize),
            GgufValue::UInt64(n) => Some(*n as usize),
            GgufValue::Int64(n) => Some(*n as usize),
            _ => None,
        })
    }

    /// Vocabulary size from the tokenizer token list.
    ///
    /// Some GGUFs omit `<arch>.vocab_size`; the tokenizer array is the
    /// authoritative fallback (and agrees with `token_embd` for Qwen3).
    pub fn tokenizer_vocab_size(&self) -> Option<usize> {
        match self.metadata.get("tokenizer.ggml.tokens") {
            Some(GgufValue::Array(tokens)) if !tokens.is_empty() => Some(tokens.len()),
            _ => None,
        }
    }

    /// Get the model architecture name (e.g., "llama", "mistral").
    pub fn architecture(&self) -> &str {
        self.metadata_string("general.architecture")
            .unwrap_or("unknown")
    }

    /// Get the model name.
    pub fn model_name(&self) -> &str {
        self.metadata_string("general.name").unwrap_or("unknown")
    }

    /// Load a specific tensor from the file.
    pub fn load_tensor(&self, name: &str) -> Result<LoadedGgufTensor> {
        let info = self.tensor_infos.get(name).ok_or_else(|| {
            FerrisResError::Shape(format!("Tensor '{}' not found in GGUF file", name))
        })?;

        let n_elements: usize = info.dimensions.iter().product::<u64>() as usize;
        let byte_size = if info.ggml_type == GgmlType::F32 {
            n_elements * 4
        } else if info.ggml_type == GgmlType::F16 || info.ggml_type == GgmlType::Bf16 {
            n_elements * 2
        } else {
            // For quantized types, read the full block data
            let block_size = info.ggml_type.block_size();
            let n_blocks = (n_elements + block_size - 1) / block_size;
            n_blocks * info.ggml_type.bytes_per_block()
        };

        let abs_offset = self.data_offset + info.offset;
        let mut file = BufReader::new(File::open(&self.path)?);
        file.seek(SeekFrom::Start(abs_offset))?;

        let mut raw = vec![0u8; byte_size];
        file.read_exact(&mut raw)?;

        let data = dequantize(&raw, info.ggml_type, n_elements)?;
        let shape: Vec<usize> = info.dimensions.iter().map(|&d| d as usize).collect();

        Ok(LoadedGgufTensor {
            name: name.to_string(),
            shape,
            data,
        })
    }

    /// Load all tensors from the file.
    pub fn load_all_tensors(&self) -> Result<Vec<LoadedGgufTensor>> {
        let names: Vec<String> = self.tensor_infos.keys().cloned().collect();
        let mut tensors = Vec::with_capacity(names.len());
        for name in &names {
            tensors.push(self.load_tensor(name)?);
        }
        Ok(tensors)
    }

    /// Find latent projection tensors by kind ("q", "k", "v", "out").
    ///
    /// GGUF stores latent projections under names containing
    /// `group_q_latent`, `group_k_latent`, `group_v_latent`, or plain
    /// `q_latent`, etc. (e.g. `blk.N.attn.q_latent.weight`).
    pub fn find_latent_tensor(&self, kind: &str) -> Option<&GgufTensorInfo> {
        let needle = format!("{}_latent", kind);
        self.tensor_infos
            .values()
            .find(|info| info.name.contains(&needle))
    }

    /// Find all latent projection tensors, keyed by kind.
    pub fn latent_tensors(&self) -> std::collections::HashMap<String, &GgufTensorInfo> {
        let mut map = std::collections::HashMap::new();
        for kind in ["q", "k", "v", "out"] {
            if let Some(t) = self.find_latent_tensor(kind) {
                map.insert(kind.to_string(), t);
            }
        }
        map
    }

    /// Upload a tensor to GPU.
    pub fn upload_tensor(
        &self,
        name: &str,
        device: &Arc<Device>,
        queue: &Arc<Queue>,
    ) -> Result<GpuBuffer> {
        let tensor = self.load_tensor(name)?;
        let byte_size = tensor.data.len() * std::mem::size_of::<f32>();
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some(name),
            size: byte_size as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&tensor.data));
        Ok(GpuBuffer::from_existing(buffer, byte_size))
    }

    /// Infer the number of layers from tensor names.
    pub fn infer_num_layers(&self) -> usize {
        let mut max_layer = 0;
        for name in self.tensor_infos.keys() {
            // blk.N.xxx pattern
            if let Some(rest) = name.strip_prefix("blk.") {
                if let Some(dot) = rest.find('.') {
                    if let Ok(n) = rest[..dot].parse::<usize>() {
                        max_layer = max_layer.max(n + 1);
                    }
                }
            }
        }
        max_layer
    }

    /// Infer hidden dimension from an embedding tensor.
    /// GGML convention: ne[0] = innermost dimension = hidden_dim for embedding.
    pub fn infer_hidden_dim(&self) -> Option<usize> {
        for name in ["token_embd.weight", "model.embed_tokens.weight"] {
            if let Some(info) = self.tensor_infos.get(name) {
                if info.dimensions.len() == 2 {
                    // GGML: dimensions[0] = ne[0] = innermost = hidden_dim
                    return Some(info.dimensions[0] as usize);
                }
            }
        }
        None
    }

    /// Infer vocabulary size.
    /// GGML convention: ne[1] = outer dimension = vocab_size for embedding.
    pub fn infer_vocab_size(&self) -> Option<usize> {
        for name in ["token_embd.weight", "model.embed_tokens.weight"] {
            if let Some(info) = self.tensor_infos.get(name) {
                if info.dimensions.len() == 2 {
                    // GGML: dimensions[1] = ne[1] = outer = vocab_size
                    return Some(info.dimensions[1] as usize);
                }
            }
        }
        None
    }

    /// Map GGUF tensor names to standard FerrisRes names.
    pub fn standard_name_map(&self) -> HashMap<String, String> {
        let _arch = self.architecture();
        let mut map = HashMap::new();

        let n_layers = self.infer_num_layers();

        // Common embedding
        map.insert("token_embd.weight".into(), "embedding.weight".into());
        map.insert("output_norm.weight".into(), "final_norm.weight".into());
        map.insert("output.weight".into(), "lm_head.weight".into());

        // Per-layer mapping (LLaMA/Mistral style)
        for i in 0..n_layers {
            let prefix = format!("blk.{}.", i);
            map.insert(
                format!("{}attn_norm.weight", prefix),
                format!("layers.{}.attn_norm.weight", i),
            );
            map.insert(
                format!("{}attn_q.weight", prefix),
                format!("layers.{}.q_proj.weight", i),
            );
            map.insert(
                format!("{}attn_k.weight", prefix),
                format!("layers.{}.k_proj.weight", i),
            );
            map.insert(
                format!("{}attn_v.weight", prefix),
                format!("layers.{}.v_proj.weight", i),
            );
            // Qwen2/2.5 projection biases (absent from LLaMA/Gemma).
            map.insert(
                format!("{}attn_q.bias", prefix),
                format!("layers.{}.q_proj.bias", i),
            );
            map.insert(
                format!("{}attn_k.bias", prefix),
                format!("layers.{}.k_proj.bias", i),
            );
            map.insert(
                format!("{}attn_v.bias", prefix),
                format!("layers.{}.v_proj.bias", i),
            );
            map.insert(
                format!("{}attn_output.weight", prefix),
                format!("layers.{}.out_proj.weight", i),
            );
            map.insert(
                format!("{}ffn_norm.weight", prefix),
                format!("layers.{}.ff_norm.weight", i),
            );

            // FFN: gate is used by most modern architectures (GeGLU, SwiGLU)
            map.insert(
                format!("{}ffn_gate.weight", prefix),
                format!("layers.{}.ff_gate.weight", i),
            );
            map.insert(
                format!("{}ffn_up.weight", prefix),
                format!("layers.{}.ff_up.weight", i),
            );
            map.insert(
                format!("{}ffn_down.weight", prefix),
                format!("layers.{}.ff_down.weight", i),
            );

            // Sparse MoE (Mixtral / Qwen2-MoE / Qwen3-MoE).
            // `ffn_gate_inp` is the router [num_experts, hidden].
            // The `*_exps` tensors are stacked [in, out, num_experts] in
            // GGML order; the loader splits them per expert.
            map.insert(
                format!("{}ffn_gate_inp.weight", prefix),
                format!("layers.{}.moe_router.weight", i),
            );
            map.insert(
                format!("{}ffn_gate_exps.weight", prefix),
                format!("layers.{}.moe_expert_gate.weight", i),
            );
            map.insert(
                format!("{}ffn_up_exps.weight", prefix),
                format!("layers.{}.moe_expert_up.weight", i),
            );
            map.insert(
                format!("{}ffn_down_exps.weight", prefix),
                format!("layers.{}.moe_expert_down.weight", i),
            );

            // Optional shared expert (Qwen2-MoE style). Qwen3-MoE and Mixtral
            // have no shared expert, so these names are simply absent there.
            map.insert(
                format!("{}ffn_gate_inp_shexp.weight", prefix),
                format!("layers.{}.moe_shared_router.weight", i),
            );
            map.insert(
                format!("{}ffn_gate_shexp.weight", prefix),
                format!("layers.{}.moe_shared_gate.weight", i),
            );
            map.insert(
                format!("{}ffn_up_shexp.weight", prefix),
                format!("layers.{}.moe_shared_up.weight", i),
            );
            map.insert(
                format!("{}ffn_down_shexp.weight", prefix),
                format!("layers.{}.moe_shared_down.weight", i),
            );

            // Gemma 4 extras
            map.insert(
                format!("{}post_attention_norm.weight", prefix),
                format!("layers.{}.post_attn_norm.weight", i),
            );
            map.insert(
                format!("{}post_ffw_norm.weight", prefix),
                format!("layers.{}.post_ff_norm.weight", i),
            );
            map.insert(
                format!("{}pre_ffw_norm.weight", prefix),
                format!("layers.{}.pre_ff_norm.weight", i),
            );
            map.insert(
                format!("{}attn_q_norm.weight", prefix),
                format!("layers.{}.q_norm.weight", i),
            );
            map.insert(
                format!("{}attn_k_norm.weight", prefix),
                format!("layers.{}.k_norm.weight", i),
            );

            // Gemma 4 PLE (Per-Layer Embeddings)
            // Actual GGUF names from unsloth conversion: inp_gate, proj, post_norm
            map.insert(
                format!("{}inp_gate.weight", prefix),
                format!("model.layers.{}.per_layer_input_gate.weight", i),
            );
            map.insert(
                format!("{}proj.weight", prefix),
                format!("model.layers.{}.per_layer_projection.weight", i),
            );
            map.insert(
                format!("{}post_norm.weight", prefix),
                format!("model.layers.{}.post_per_layer_input_norm.weight", i),
            );
            // Also map the HuggingFace-style names in case other converters use them
            map.insert(
                format!("{}per_layer_input_gate.weight", prefix),
                format!("model.layers.{}.per_layer_input_gate.weight", i),
            );
            map.insert(
                format!("{}per_layer_projection.weight", prefix),
                format!("model.layers.{}.per_layer_projection.weight", i),
            );
            map.insert(
                format!("{}post_per_layer_input_norm.weight", prefix),
                format!("model.layers.{}.post_per_layer_input_norm.weight", i),
            );
            // Layer scalar / output scale
            map.insert(
                format!("{}layer_output_scale.weight", prefix),
                format!("model.layers.{}.layer_scalar", i),
            );
        }

        // PLE embedding table (not present in GGUF — would need token_embd_per_layer.weight)
        map.insert(
            "token_embd_per_layer.weight".into(),
            "model.language_model.embed_tokens_per_layer.weight".into(),
        );

        // Generic bias passthrough: for every `X.bias` present in the file,
        // derive its target from the mapped `X.weight` (same target name with
        // the suffix changed). This covers attention, dense FFN, router and
        // stacked expert biases without enumerating each one above.
        let bias_names: Vec<String> = self
            .tensor_infos
            .keys()
            .filter(|n| n.ends_with(".bias"))
            .cloned()
            .collect();
        for bias in bias_names {
            let weight_name = format!("{}.weight", bias.trim_end_matches(".bias"));
            if let Some(target) = map.get(&weight_name) {
                let target_bias = target
                    .strip_suffix(".weight")
                    .map(|p| format!("{}.bias", p))
                    .unwrap_or_else(|| format!("{}.bias", target));
                map.insert(bias, target_bias);
            }
        }

        map
    }

    /// Total parameter count across all tensors.
    pub fn total_parameters(&self) -> usize {
        self.tensor_infos
            .values()
            .map(|info| info.dimensions.iter().product::<u64>() as usize)
            .sum()
    }

    /// Detect the model architecture from GGUF metadata.
    pub fn detect_architecture(&self) -> crate::model::safetensors::ModelArchitecture {
        match self.architecture() {
            "llama" => crate::model::safetensors::ModelArchitecture::Llama,
            "mistral" => crate::model::safetensors::ModelArchitecture::Mistral,
            "gpt-neox" | "gpt_neox" => crate::model::safetensors::ModelArchitecture::GptNeoX,
            "mla" => crate::model::safetensors::ModelArchitecture::Mla,
            "ghlat" => crate::model::safetensors::ModelArchitecture::Ghlat,
            _ => crate::model::safetensors::ModelArchitecture::Standard,
        }
    }

    /// Map Qwen4 GGUF tensor names to canonical HuggingFace-style names.
    ///
    /// Qwen4 uses a fused `attn_qkv_gate` projection and MoE expert weights
    /// (`ffn_*_exps` / `ffn_*_shexp`).  This map covers the non-fused parts
    /// (embedding, output, norms) and records the fused/MoE names for the
    /// loader to handle specially.  The fused QKV split and MoE expert
    /// routing require tensor-data processing in the loader, not a pure
    /// string map.
    pub fn qwen4_name_map(&self) -> HashMap<String, String> {
        let mut map = HashMap::new();

        // Embedding and output
        map.insert("token_embd.weight".into(), "embedding.weight".into());
        map.insert(
            "per_layer_token_embd.weight".into(),
            "model.language_model.embed_tokens_per_layer.weight".into(),
        );
        map.insert("output.weight".into(), "lm_head.weight".into());
        map.insert("output_hc_norm.weight".into(), "final_norm.weight".into());
        map.insert(
            "output_hc_down.weight".into(),
            "lm_head.hc_down.weight".into(),
        );
        map.insert("output_hc_up.weight".into(), "lm_head.hc_up.weight".into());

        // Per-layer weights (blk.N.*)
        let n_layers = self.infer_num_layers();
        for i in 0..n_layers {
            let prefix = format!("blk.{}.", i);

            // Fused QKV+gate (loader must split into q/k/v/gate)
            map.insert(
                format!("{}attn_qkv_gate.weight", prefix),
                format!("model.layers.{}.qkv_gate.weight", i),
            );

            // Router / input gate
            map.insert(
                format!("{}ffn_gate_inp.weight", prefix),
                format!("model.layers.{}.ffn_gate_inp.weight", i),
            );
            map.insert(
                format!("{}ffn_gate_inp_shexp.weight", prefix),
                format!("model.layers.{}.ffn_gate_inp_shexp.weight", i),
            );

            // Shared expert (shexp)
            map.insert(
                format!("{}ffn_gate_shexp.weight", prefix),
                format!("model.layers.{}.ffn_gate_shexp.weight", i),
            );
            map.insert(
                format!("{}ffn_up_shexp.weight", prefix),
                format!("model.layers.{}.ffn_up_shexp.weight", i),
            );
            map.insert(
                format!("{}ffn_down_shexp.weight", prefix),
                format!("model.layers.{}.ffn_down_shexp.weight", i),
            );

            // Routed experts (exps) - loader must map expert dimension
            map.insert(
                format!("{}ffn_gate_exps.weight", prefix),
                format!("model.layers.{}.ffn_gate_exps.weight", i),
            );
            map.insert(
                format!("{}ffn_up_exps.weight", prefix),
                format!("model.layers.{}.ffn_up_exps.weight", i),
            );
            map.insert(
                format!("{}ffn_down_exps.weight", prefix),
                format!("model.layers.{}.ffn_down_exps.weight", i),
            );

            // Hyper-connection norms
            map.insert(
                format!("{}hc_attn_norm.weight", prefix),
                format!("model.layers.{}.hc_attn_norm.weight", i),
            );
            map.insert(
                format!("{}hc_ffn_norm.weight", prefix),
                format!("model.layers.{}.hc_ffn_norm.weight", i),
            );

            // SSM state space model
            map.insert(
                format!("{}ssm_a", prefix),
                format!("model.layers.{}.ssm_a", i),
            );
            map.insert(
                format!("{}ssm_beta_alpha.weight", prefix),
                format!("model.layers.{}.ssm_beta_alpha.weight", i),
            );
            map.insert(
                format!("{}ssm_conv1d.weight", prefix),
                format!("model.layers.{}.ssm_conv1d.weight", i),
            );
            map.insert(
                format!("{}ssm_dt.bias", prefix),
                format!("model.layers.{}.ssm_dt.bias", i),
            );
            map.insert(
                format!("{}ssm_norm.weight", prefix),
                format!("model.layers.{}.ssm_norm.weight", i),
            );
            map.insert(
                format!("{}ssm_out.weight", prefix),
                format!("model.layers.{}.ssm_out.weight", i),
            );

            // PLE per-layer embeddings
            map.insert(
                format!("{}ple_conv1d.weight", prefix),
                format!("model.layers.{}.ple_conv1d.weight", i),
            );
            map.insert(
                format!("{}ple_key.weight", prefix),
                format!("model.layers.{}.ple_key.weight", i),
            );
            map.insert(
                format!("{}ple_value.weight", prefix),
                format!("model.layers.{}.ple_value.weight", i),
            );
        }

        map
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metadata_helpers_for_teacher_spec() {
        let mut metadata = std::collections::HashMap::new();
        metadata.insert("qwen3.block_count".to_string(), GgufValue::UInt32(28));
        metadata.insert(
            "qwen3.rope.freq_base".to_string(),
            GgufValue::Float32(1_000_000.0),
        );
        metadata.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(vec![
                GgufValue::String("a".into()),
                GgufValue::String("b".into()),
                GgufValue::String("c".into()),
            ]),
        );
        let gguf = GgufFile {
            version: 3,
            tensor_count: 0,
            metadata,
            tensor_infos: std::collections::HashMap::new(),
            data_offset: 0,
            alignment: 32,
            path: std::path::PathBuf::from("test.gguf"),
        };
        assert_eq!(gguf.metadata_usize("qwen3.block_count"), Some(28));
        assert_eq!(gguf.metadata_f32("qwen3.rope.freq_base"), Some(1_000_000.0));
        assert_eq!(gguf.tokenizer_vocab_size(), Some(3));
        assert_eq!(gguf.metadata_usize("missing"), None);
        assert_eq!(gguf.metadata_f32("missing"), None);
    }

    #[test]
    fn test_ggml_type_from_u32() {
        assert_eq!(GgmlType::from_u32(0), GgmlType::F32);
        assert_eq!(GgmlType::from_u32(1), GgmlType::F16);
        assert_eq!(GgmlType::from_u32(2), GgmlType::Q4_0);
        assert_eq!(GgmlType::from_u32(8), GgmlType::Q8_0);
        assert_eq!(GgmlType::from_u32(12), GgmlType::Q4K);
        assert_eq!(GgmlType::from_u32(18), GgmlType::IQ3xxxs);
        assert_eq!(GgmlType::from_u32(29), GgmlType::IQ1m);
        assert_eq!(GgmlType::from_u32(255), GgmlType::Unknown);
    }

    #[test]
    fn test_ggml_type_is_quantized() {
        assert!(GgmlType::Q4_0.is_quantized());
        assert!(GgmlType::Q8_0.is_quantized());
        assert!(GgmlType::Q4K.is_quantized());
        assert!(GgmlType::IQ3xxxs.is_quantized());
        assert!(!GgmlType::F32.is_quantized());
        assert!(!GgmlType::F16.is_quantized());
    }

    #[test]
    fn test_iq3_xxs_block_layout() {
        assert_eq!(GgmlType::IQ3xxxs.block_size(), 256);
        assert_eq!(GgmlType::IQ3xxxs.bytes_per_block(), 98);
        assert!(GgmlType::IQ3xxxs.supports_dequant());
        assert!(GgmlType::IQ3xxxs.is_quantized());
    }

    #[test]
    fn test_dequantize_q8_0() {
        // 1 block of 32 values: scale=2.0 (f16), then 32 i8 values
        let scale_f16 = f32_to_f16(2.0);
        let mut raw = vec![0u8; 34];
        raw[0] = scale_f16 as u8;
        raw[1] = (scale_f16 >> 8) as u8;
        for i in 0..32 {
            raw[2 + i] = (i as i8) as u8; // values 0..31 as i8 (0..31)
        }
        let result = dequantize_q8_0(&raw, 32);
        assert_eq!(result.len(), 32);
        assert!((result[0] - 0.0).abs() < 0.01); // 0 * 2.0
        assert!((result[10] - 20.0).abs() < 0.1); // 10 * 2.0
    }

    #[test]
    fn test_dequantize_q4_0() {
        // 1 block of 32 values: scale=1.0, then 16 bytes packed
        let scale_f16 = f32_to_f16(1.0);
        let mut raw = vec![0u8; 18];
        raw[0] = scale_f16 as u8;
        raw[1] = (scale_f16 >> 8) as u8;
        // Pack values: first two values as nibbles in byte 2
        raw[2] = 0x89; // low nibble=9, high nibble=8
        let result = dequantize_q4_0(&raw, 32);
        assert_eq!(result.len(), 32);
        // value 0: (9 - 8) * 1.0 = 1.0
        assert!((result[0] - 1.0).abs() < 0.01);
        // high nibble of byte 2 belongs to element 16: (8 - 8) = 0.0
        assert!((result[16] - 0.0).abs() < 0.01);
    }

    #[test]
    fn test_dequantize_q6_k_block_layout() {
        // block_q6_K: ql[128] at 0, qh[64] at 128, scales[16] at 192,
        // d(f16) at 208. With d=1, qh=0, scales=1 and every ql byte 0x21
        // (low nibble 1, high nibble 2):
        //   y[l]    = 1 - 32 = -31
        //   y[l+32] = 1 - 32 = -31
        //   y[l+64] = 2 - 32 = -30
        //   y[l+96] = 2 - 32 = -30
        // This catches the four 32-wide lanes being interleaved incorrectly.
        let mut raw = vec![0u8; 210];
        let d = f32_to_f16(1.0);
        raw[208] = d as u8;
        raw[209] = (d >> 8) as u8;
        for i in 0..128 {
            raw[i] = 0x21;
        }
        for i in 0..16 {
            raw[192 + i] = 1;
        }
        let out = dequantize_q6_k(&raw, 256);
        assert_eq!(out.len(), 256);
        for l in 0..32 {
            assert!((out[l] - (-31.0)).abs() < 1e-5);
            assert!((out[l + 32] - (-31.0)).abs() < 1e-5);
            assert!((out[l + 64] - (-30.0)).abs() < 1e-5);
            assert!((out[l + 96] - (-30.0)).abs() < 1e-5);
            assert!((out[128 + l] - (-31.0)).abs() < 1e-5);
            assert!((out[128 + l + 64] - (-30.0)).abs() < 1e-5);
        }
    }

    /// Hand-picked IQ2_XXS block. Expected values below were produced by a
    /// standalone Python reference (`dequantize_row_iq2_xxs` semantics plus
    /// the tables from `ggml-common.h`), not by this Rust code.
    ///
    /// d = 1.0; the eight 32-element sub-blocks exercise every grid index
    /// width, all four sign selectors, and scale nibbles 0,2,7,1,15,3,8,0.
    const IQ2_XXS_GOLDEN_BLOCK: [u8; 66] = [
        0, 60, 0, 1, 2, 3, 0, 0, 0, 0, 255, 128, 42, 7, 1, 193, 224, 47, 10, 20, 30, 40, 192, 160,
        255, 127, 4, 5, 6, 7, 4, 4, 4, 20, 8, 9, 10, 11, 33, 225, 152, 252, 12, 13, 14, 15, 5, 5,
        5, 53, 16, 17, 18, 19, 80, 50, 254, 143, 20, 21, 22, 23, 255, 223, 231, 1,
    ];

    #[rustfmt::skip]
    const IQ2_XXS_GOLDEN_BITS: [u32; 256] = [
        0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
        0x40ac0000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
        0x40480000, 0x40480000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
        0x3f800000, 0x40ac0000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
        0xc0a00000, 0x417a0000, 0x40a00000, 0x40a00000, 0x417a0000, 0x41d70000, 0x41d70000, 0xc1d70000,
        0x40a00000, 0xc1d70000, 0x40a00000, 0x40a00000, 0x40a00000, 0x41d70000, 0x41d70000, 0xc0a00000,
        0xc0a00000, 0xc17a0000, 0x40a00000, 0x41d70000, 0x40a00000, 0x417a0000, 0x40a00000, 0x40a00000,
        0xc0a00000, 0xc0a00000, 0xc1d70000, 0xc0a00000, 0xc0a00000, 0xc0a00000, 0xc0a00000, 0xc0a00000,
        0x42a14000, 0x42a14000, 0x42a14000, 0x41700000, 0x41700000, 0x41700000, 0xc1700000, 0xc1700000,
        0xc2a14000, 0x41700000, 0x42a14000, 0x42a14000, 0x41700000, 0x41700000, 0xc1700000, 0x41700000,
        0x42a14000, 0xc1700000, 0xc2a14000, 0xc1700000, 0xc2a14000, 0xc1700000, 0xc1700000, 0x41700000,
        0xc1700000, 0xc1700000, 0xc2a14000, 0xc23b8000, 0xc1700000, 0xc23b8000, 0xc1700000, 0xc1700000,
        0x41810000, 0x41810000, 0xc0400000, 0x40400000, 0x40400000, 0x40400000, 0x40400000, 0xc0400000,
        0x41160000, 0x40400000, 0x41160000, 0xc0400000, 0x40400000, 0x40400000, 0x40400000, 0xc0400000,
        0x40400000, 0x41160000, 0x41160000, 0x40400000, 0xc0400000, 0x40400000, 0x40400000, 0xc0400000,
        0x40400000, 0x40400000, 0x41810000, 0x40400000, 0x40400000, 0xc0400000, 0x40400000, 0xc0400000,
        0xc326a000, 0x41f80000, 0x4326a000, 0x41f80000, 0x41f80000, 0xc1f80000, 0x41f80000, 0x41f80000,
        0x41f80000, 0xc326a000, 0x4326a000, 0x41f80000, 0x41f80000, 0x41f80000, 0xc1f80000, 0x41f80000,
        0xc326a000, 0xc326a000, 0x4326a000, 0x41f80000, 0x41f80000, 0xc1f80000, 0xc1f80000, 0x41f80000,
        0x42c1c000, 0x41f80000, 0xc1f80000, 0x42c1c000, 0x41f80000, 0xc1f80000, 0xc1f80000, 0xc1f80000,
        0xc0e00000, 0x41af0000, 0xc0e00000, 0x41af0000, 0x40e00000, 0x40e00000, 0x40e00000, 0x40e00000,
        0x40e00000, 0xc0e00000, 0x41af0000, 0xc1af0000, 0x40e00000, 0x40e00000, 0x40e00000, 0x40e00000,
        0x40e00000, 0x42168000, 0xc1af0000, 0x41af0000, 0xc0e00000, 0x40e00000, 0x40e00000, 0x40e00000,
        0x41af0000, 0x40e00000, 0x42168000, 0xc1af0000, 0x40e00000, 0xc0e00000, 0x40e00000, 0x40e00000,
        0x41880000, 0x42548000, 0x42b6c000, 0x42548000, 0xc1880000, 0x41880000, 0xc1880000, 0x41880000,
        0x41880000, 0x41880000, 0xc1880000, 0x42b6c000, 0x41880000, 0xc1880000, 0xc1880000, 0xc1880000,
        0x42b6c000, 0x41880000, 0x41880000, 0xc2b6c000, 0xc1880000, 0xc1880000, 0xc1880000, 0x41880000,
        0xc2b6c000, 0xc2b6c000, 0xc1880000, 0xc2b6c000, 0xc1880000, 0xc1880000, 0xc1880000, 0xc1880000,
        0xc0ac0000, 0xbf800000, 0xc0ac0000, 0xc0ac0000, 0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000,
        0xc0480000, 0xbf800000, 0xbf800000, 0xbf800000, 0xc0480000, 0xbf800000, 0x3f800000, 0x3f800000,
        0xbf800000, 0xc0480000, 0xbf800000, 0xbf800000, 0xc0480000, 0x3f800000, 0x3f800000, 0xbf800000,
        0xbf800000, 0xbf800000, 0xc0480000, 0xbf800000, 0x40480000, 0x3f800000, 0x3f800000, 0x3f800000,
    ];

    /// Hand-picked IQ2_XS block; expected values generated by the same
    /// independent Python reference as IQ2_XXS (see `scripts/iq2_ref.py`).
    /// Exercises 9-bit grid indices, 7-bit sign indices, and every scale
    /// nibble 0..15 in both halves of each sub-block.
    #[rustfmt::skip]
    const IQ2_XS_GOLDEN_BLOCK: [u8; 74] = [
        0, 60, 0, 0, 1, 0, 2, 0, 3, 0, 255,
        3, 0, 5, 100, 6, 7, 254, 10, 128, 20, 130,
        30, 252, 40, 254, 4, 8, 5, 16, 6, 32, 7,
        64, 244, 67, 245, 133, 246, 199, 247, 201, 8, 10,
        9, 20, 10, 40, 11, 80, 12, 160, 13, 200, 14,
        240, 15, 254, 255, 254, 127, 126, 63, 62, 31, 30,
        0, 33, 115, 21, 254, 72, 191, 10,
    ];

    #[rustfmt::skip]
    const IQ2_XS_GOLDEN_BITS: [u32; 256] = [
        0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
        0x40ac0000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
        0x40480000, 0x40480000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
        0x3f800000, 0x40ac0000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
        0xc1810000, 0x41810000, 0x41810000, 0x41810000, 0x41810000, 0x41810000, 0x41810000, 0xc1810000,
        0x41810000, 0xc1160000, 0x40400000, 0x40400000, 0x40400000, 0x40400000, 0x40400000, 0xc1160000,
        0xc0a00000, 0xc17a0000, 0x40a00000, 0x40a00000, 0x41d70000, 0x417a0000, 0x40a00000, 0x40a00000,
        0xc1d70000, 0xc17a0000, 0xc17a0000, 0xc0a00000, 0xc0a00000, 0xc0a00000, 0xc0a00000, 0xc0a00000,
        0x42168000, 0x40e00000, 0x42168000, 0x40e00000, 0x40e00000, 0x40e00000, 0xc0e00000, 0xc0e00000,
        0xc0e00000, 0x42168000, 0x41af0000, 0x41af0000, 0x40e00000, 0x40e00000, 0xc0e00000, 0x40e00000,
        0x41700000, 0xc1700000, 0xc2a14000, 0xc2a14000, 0xc1700000, 0xc1700000, 0xc1700000, 0x41700000,
        0xc23b8000, 0xc1700000, 0xc2a14000, 0xc1700000, 0xc23b8000, 0xc1700000, 0xc1700000, 0xc1700000,
        0x426c8000, 0x426c8000, 0xc1300000, 0x41300000, 0x41300000, 0x41300000, 0x41300000, 0xc1300000,
        0x42098000, 0x41300000, 0x42098000, 0xc1300000, 0x41300000, 0x41300000, 0x41300000, 0xc1300000,
        0x40400000, 0x41160000, 0x41160000, 0x40400000, 0xc0400000, 0x40400000, 0x40400000, 0xc0400000,
        0x41810000, 0x41160000, 0x41160000, 0x40400000, 0x40400000, 0xc0400000, 0x40400000, 0xc0400000,
        0xc1e80000, 0x41e80000, 0x431be000, 0x41e80000, 0x41e80000, 0xc31be000, 0x431be000, 0x431be000,
        0x431be000, 0xc1e80000, 0x431be000, 0x41e80000, 0x41e80000, 0x431be000, 0xc31be000, 0x431be000,
        0xc1f80000, 0xc326a000, 0x4326a000, 0x41f80000, 0x41f80000, 0xc326a000, 0xc326a000, 0x4326a000,
        0x41f80000, 0x41f80000, 0xc326a000, 0x4326a000, 0x41f80000, 0xc326a000, 0xc326a000, 0xc326a000,
        0xc2548000, 0x42b6c000, 0xc2548000, 0x41880000, 0x41880000, 0x41880000, 0x41880000, 0x41880000,
        0x41880000, 0xc1880000, 0x42b6c000, 0xc1880000, 0x41880000, 0x41880000, 0x41880000, 0x41880000,
        0x42418000, 0x41100000, 0xc2418000, 0x41100000, 0xc1100000, 0x41100000, 0x41100000, 0x41100000,
        0x41e10000, 0x41e10000, 0x42418000, 0xc1100000, 0x41100000, 0xc1100000, 0x41100000, 0x41100000,
        0x41f80000, 0x4326a000, 0x4326a000, 0x41f80000, 0xc1f80000, 0x41f80000, 0xc1f80000, 0x41f80000,
        0x42c1c000, 0x41f80000, 0xc1f80000, 0x42c1c000, 0x41f80000, 0xc1f80000, 0xc1f80000, 0xc1f80000,
        0x41b80000, 0x428fc000, 0x41b80000, 0xc28fc000, 0xc1b80000, 0xc1b80000, 0xc1b80000, 0x41b80000,
        0xc2f74000, 0xc28fc000, 0xc1b80000, 0xc28fc000, 0xc1b80000, 0xc1b80000, 0xc1b80000, 0xc1b80000,
        0xc1a80000, 0xc2834000, 0xc1a80000, 0xc1a80000, 0xc1a80000, 0xc1a80000, 0xc1a80000, 0xc2834000,
        0xc2834000, 0xc2e1c000, 0xc1a80000, 0xc2e1c000, 0xc2834000, 0xc2e1c000, 0x41a80000, 0x41a80000,
        0xc0480000, 0xc0480000, 0xc0480000, 0xc0480000, 0xc0ac0000, 0x3f800000, 0x3f800000, 0xbf800000,
        0xc0480000, 0xbf800000, 0xbf800000, 0xbf800000, 0x40480000, 0x3f800000, 0x3f800000, 0x3f800000,
    ];

    /// Hand-picked IQ2_S block; expected values generated by the same
    /// independent Python reference. Exercises the 8-bit + 2-bit high
    /// grid addressing, all sign masks, and both scale halves.
    #[rustfmt::skip]
    const IQ2_S_GOLDEN_BLOCK: [u8; 82] = [
        0, 60, 0, 1, 2, 3, 0, 1, 2, 3, 255,
        128, 42, 7, 4, 5, 6, 7, 200, 201, 202, 203,
        8, 9, 10, 11, 12, 13, 14, 15, 100, 150, 200,
        250, 0, 0, 0, 0, 1, 2, 3, 127, 64, 65,
        126, 127, 4, 8, 16, 32, 33, 66, 99, 100, 5,
        10, 20, 40, 80, 100, 120, 127, 127, 63, 31, 15,
        0, 27, 228, 255, 17, 170, 228, 57, 0, 33, 115,
        21, 254, 72, 191, 10,
    ];

    #[rustfmt::skip]
    const IQ2_S_GOLDEN_BITS: [u32; 256] = [
        0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
        0x40ac0000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
        0x40480000, 0x40480000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
        0x3f800000, 0x40ac0000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
        0xc0400000, 0x41810000, 0x40400000, 0x41160000, 0x40400000, 0x40400000, 0x41810000, 0x41160000,
        0x41160000, 0xc0400000, 0x40400000, 0x41160000, 0x41160000, 0x40400000, 0x40400000, 0x41160000,
        0xc17a0000, 0xc0a00000, 0x41d70000, 0x417a0000, 0x417a0000, 0x40a00000, 0x417a0000, 0x40a00000,
        0xc0a00000, 0xc1d70000, 0xc0a00000, 0xc0a00000, 0xc0a00000, 0xc0a00000, 0xc0a00000, 0x40a00000,
        0x42168000, 0x40e00000, 0x41af0000, 0x41af0000, 0x41af0000, 0x40e00000, 0xc1af0000, 0x40e00000,
        0xc0e00000, 0x41af0000, 0x40e00000, 0x41af0000, 0x40e00000, 0x40e00000, 0xc2168000, 0x40e00000,
        0x41700000, 0xc1700000, 0xc2a14000, 0xc1700000, 0xc1700000, 0xc23b8000, 0xc1700000, 0x423b8000,
        0xc2a14000, 0xc1700000, 0xc1700000, 0xc1700000, 0xc23b8000, 0xc1700000, 0xc2a14000, 0x423b8000,
        0x41300000, 0x42098000, 0xc1300000, 0x426c8000, 0x41300000, 0x41300000, 0x426c8000, 0x42098000,
        0x41300000, 0x41300000, 0x42098000, 0xc26c8000, 0x41300000, 0x41300000, 0x426c8000, 0x42098000,
        0x40400000, 0x40400000, 0x40400000, 0x40400000, 0xc1160000, 0x40400000, 0x41810000, 0x41160000,
        0x41810000, 0x40400000, 0x40400000, 0x40400000, 0x41160000, 0xc0400000, 0x41810000, 0x41160000,
        0xc1e80000, 0x42b54000, 0x42b54000, 0x41e80000, 0x41e80000, 0xc31be000, 0x431be000, 0x41e80000,
        0x431be000, 0xc1e80000, 0x431be000, 0x41e80000, 0x431be000, 0x431be000, 0xc1e80000, 0x41e80000,
        0xc1f80000, 0xc2c1c000, 0x41f80000, 0x42c1c000, 0x41f80000, 0xc326a000, 0xc326a000, 0x41f80000,
        0x4326a000, 0x4326a000, 0xc326a000, 0x41f80000, 0x4326a000, 0xc326a000, 0xc1f80000, 0x41f80000,
        0xc1880000, 0x42b6c000, 0xc2548000, 0x42548000, 0x42548000, 0x41880000, 0x41880000, 0x42548000,
        0x42548000, 0xc1880000, 0x42b6c000, 0xc2548000, 0x42548000, 0x41880000, 0x41880000, 0x42548000,
        0x41100000, 0x41e10000, 0xc2418000, 0x41e10000, 0xc1e10000, 0x41100000, 0x41100000, 0x41e10000,
        0x41100000, 0x41100000, 0x41100000, 0xc2418000, 0x41e10000, 0xc1100000, 0x41100000, 0x41e10000,
        0x41f80000, 0x4326a000, 0x4326a000, 0x41f80000, 0xc1f80000, 0x41f80000, 0xc1f80000, 0x41f80000,
        0x41f80000, 0x41f80000, 0xc2c1c000, 0x41f80000, 0x4326a000, 0xc1f80000, 0xc2c1c000, 0x41f80000,
        0x41b80000, 0x42f74000, 0x41b80000, 0xc2f74000, 0xc28fc000, 0xc1b80000, 0xc1b80000, 0x428fc000,
        0xc1b80000, 0xc1b80000, 0xc28fc000, 0xc28fc000, 0xc28fc000, 0xc1b80000, 0xc2f74000, 0x428fc000,
        0xc1a80000, 0xc1a80000, 0xc1a80000, 0xc1a80000, 0xc2834000, 0xc2e1c000, 0xc2834000, 0x41a80000,
        0xc2834000, 0xc1a80000, 0xc2e1c000, 0xc2834000, 0xc1a80000, 0xc1a80000, 0x42834000, 0x42834000,
        0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000, 0xc0ac0000, 0x40480000, 0x40480000, 0x40ac0000,
        0xc0480000, 0xbf800000, 0xbf800000, 0xc0480000, 0x40480000, 0x3f800000, 0x40480000, 0x3f800000,
    ];

    #[test]
    fn iq2_xs_golden_vector_matches_python_reference() {
        let vals = dequantize(&IQ2_XS_GOLDEN_BLOCK, GgmlType::IQ2xs, 256)
            .expect("golden IQ2_XS dequantises");
        assert_eq!(vals.len(), 256);
        for (i, (got, want)) in vals.iter().zip(IQ2_XS_GOLDEN_BITS.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                *want,
                "dequant[{}] = {} ({:#010x}), want {} ({:#010x})",
                i,
                got,
                got.to_bits(),
                f32::from_bits(*want),
                want
            );
        }
    }

    #[test]
    fn iq2_s_golden_vector_matches_python_reference() {
        let vals =
            dequantize(&IQ2_S_GOLDEN_BLOCK, GgmlType::IQ2s, 256).expect("golden IQ2_S dequantises");
        assert_eq!(vals.len(), 256);
        for (i, (got, want)) in vals.iter().zip(IQ2_S_GOLDEN_BITS.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                *want,
                "dequant[{}] = {} ({:#010x}), want {} ({:#010x})",
                i,
                got,
                got.to_bits(),
                f32::from_bits(*want),
                want
            );
        }
    }

    #[test]
    fn iq2_tables_have_expected_lengths() {
        assert_eq!(IQ2XXS_GRID.len(), 256);
        assert_eq!(IQ2XS_GRID.len(), 512);
        assert_eq!(IQ2S_GRID.len(), 1024);
        assert_eq!(KSIGNS_IQ2XS.len(), 128);
        assert_eq!(KMASK_IQ2XS.len(), 8);
    }

    #[test]
    fn iq2_metadata_is_correct() {
        assert_eq!(GgmlType::from_u32(16), GgmlType::IQ2xxxs);
        assert_eq!(GgmlType::from_u32(17), GgmlType::IQ2xs);
        assert_eq!(GgmlType::from_u32(22), GgmlType::IQ2s);

        assert_eq!(GgmlType::IQ2xxxs.block_size(), 256);
        assert_eq!(GgmlType::IQ2xs.block_size(), 256);
        assert_eq!(GgmlType::IQ2s.block_size(), 256);

        assert_eq!(GgmlType::IQ2xxxs.bytes_per_block(), 66);
        assert_eq!(GgmlType::IQ2xs.bytes_per_block(), 74);
        assert_eq!(GgmlType::IQ2s.bytes_per_block(), 82);

        for ty in [GgmlType::IQ2xxxs, GgmlType::IQ2xs, GgmlType::IQ2s] {
            assert!(ty.is_quantized(), "{:?} must be quantized", ty);
            assert!(ty.supports_dequant(), "{:?} must dequantize", ty);
        }
    }

    #[test]
    fn iq2_xxs_golden_vector_matches_python_reference() {
        let vals = dequantize(&IQ2_XXS_GOLDEN_BLOCK, GgmlType::IQ2xxxs, 256)
            .expect("golden IQ2_XXS dequantises");
        assert_eq!(vals.len(), 256);
        for (i, (got, want)) in vals.iter().zip(IQ2_XXS_GOLDEN_BITS.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                *want,
                "dequant[{}] = {} ({:#010x}), want {} ({:#010x})",
                i,
                got,
                got.to_bits(),
                f32::from_bits(*want),
                want
            );
        }
    }

    /// Test-local reimplementation of the reference loop, used to check a real
    /// block when a GGUF prefix/full model contains IQ2_XXS data before EOF.
    fn iq2_xxs_reference_block(block: &[u8]) -> Vec<f32> {
        assert_eq!(block.len(), 66);
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let mut out = Vec::with_capacity(256);
        for ib32 in 0..8 {
            let qs = 2 + 8 * ib32;
            let idx_word =
                u32::from_le_bytes([block[qs], block[qs + 1], block[qs + 2], block[qs + 3]]);
            let sign_word =
                u32::from_le_bytes([block[qs + 4], block[qs + 5], block[qs + 6], block[qs + 7]]);
            let db = d * (0.5 + (sign_word >> 28) as f32) * 0.25;
            for l in 0..4 {
                let g = IQ2XXS_GRID[((idx_word >> (8 * l)) & 0xff) as usize];
                let signs = KSIGNS_IQ2XS[((sign_word >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    let grid_byte = ((g >> (8 * j)) & 0xff) as f32;
                    let sign = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                    out.push(db * grid_byte * sign);
                }
            }
        }
        out
    }

    #[test]
    fn iq2_xxs_real_block_if_prefix_contains_one() {
        use std::io::{Read, Seek, SeekFrom};

        let path = Path::new("/tmp/qwen4_iq2_head.gguf");
        if !path.exists() {
            eprintln!("skip: {} not present", path.display());
            return;
        }
        let gguf = load_gguf(path).expect("parse IQ2_XXS GGUF prefix");
        let mut iq2: Vec<_> = gguf
            .tensor_infos
            .values()
            .filter(|i| i.ggml_type == GgmlType::IQ2xxxs)
            .collect();
        iq2.sort_by_key(|i| i.offset);
        let Some(info) = iq2.first() else {
            eprintln!("skip: no IQ2_XXS tensors in {}", path.display());
            return;
        };

        let file_len = std::fs::metadata(path).expect("stat prefix").len();
        let abs = gguf.data_offset + info.offset;
        if abs + 66 > file_len {
            eprintln!(
                "skip: first IQ2_XXS block ({}) at byte {} is beyond prefix length {}",
                info.name, abs, file_len
            );
            return;
        }

        let mut file = File::open(path).expect("open prefix");
        file.seek(SeekFrom::Start(abs)).expect("seek block");
        let mut block = [0u8; 66];
        file.read_exact(&mut block).expect("read block");

        let got = dequantize(&block, GgmlType::IQ2xxxs, 256).expect("dequantise real block");
        let want = iq2_xxs_reference_block(&block);
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{}[{}]: {} vs {}",
                info.name,
                i,
                g,
                w
            );
        }
    }

    #[test]
    fn gw_iq2_mixed_quant_inventory_is_fully_supported() {
        let path = Path::new("/tmp/qwen4_iq2_head.gguf");
        if !path.exists() {
            eprintln!("skip: {} not present", path.display());
            return;
        }
        let gguf = load_gguf(path).expect("parse mixed-quant Qwen4 GGUF prefix");

        let mut present = Vec::new();
        for info in gguf.tensor_infos.values() {
            assert!(
                info.ggml_type.supports_dequant(),
                "tensor {} has unsupported/unmapped type {:?}",
                info.name,
                info.ggml_type
            );
            assert_ne!(
                info.ggml_type,
                GgmlType::Unknown,
                "tensor {} parsed as Unknown",
                info.name
            );
            if !present.contains(&info.ggml_type) {
                present.push(info.ggml_type);
            }
        }

        // Inventory observed in the gw IQ2_XXS prefix (GGML type ids).
        let expected = [
            GgmlType::F32,     // 0
            GgmlType::Q4_0,    // 2
            GgmlType::Q4K,     // 12
            GgmlType::Q5K,     // 13
            GgmlType::Q6K,     // 14
            GgmlType::IQ2xxxs, // 16
            GgmlType::IQ2xs,   // 17
            GgmlType::IQ2s,    // 22
            GgmlType::Bf16,    // 30
        ];
        for ty in expected {
            assert!(
                present.contains(&ty),
                "expected {:?} in Qwen4 IQ2_XXS inventory, present types: {:?}",
                ty,
                present
            );
        }
    }

    #[test]
    fn test_dequantize_f32() {
        let data: Vec<f32> = vec![1.0, -2.5, 3.14];
        let raw: Vec<u8> = bytemuck::cast_slice(&data).to_vec();
        let result = dequantize(&raw, GgmlType::F32, 3).unwrap();
        assert_eq!(result.len(), 3);
        assert!((result[0] - 1.0).abs() < 1e-6);
        assert!((result[1] - (-2.5)).abs() < 1e-6);
    }

    #[test]
    fn test_dequantize_f16() {
        let data = [f32_to_f16(1.0), f32_to_f16(-2.0)];
        let raw: Vec<u8> = data.iter().flat_map(|h| h.to_le_bytes()).collect();
        let result = dequantize(&raw, GgmlType::F16, 2).unwrap();
        assert_eq!(result.len(), 2);
        assert!((result[0] - 1.0).abs() < 0.01);
        assert!((result[1] - (-2.0)).abs() < 0.01);
    }

    #[test]
    fn test_gguf_magic_check() {
        assert_eq!(GGUF_MAGIC, [b'G', b'G', b'U', b'F']);
    }

    #[test]
    fn test_standard_name_map() {
        // Create a minimal GGUF file struct
        let mut tensor_infos = HashMap::new();
        tensor_infos.insert(
            "token_embd.weight".into(),
            GgufTensorInfo {
                name: "token_embd.weight".into(),
                n_dimensions: 2,
                dimensions: vec![32000, 512],
                ggml_type: GgmlType::F16,
                offset: 0,
            },
        );
        for i in 0..4 {
            tensor_infos.insert(
                format!("blk.{}.attn_q.weight", i),
                GgufTensorInfo {
                    name: format!("blk.{}.attn_q.weight", i),
                    n_dimensions: 2,
                    dimensions: vec![512, 512],
                    ggml_type: GgmlType::Q8_0,
                    offset: 0,
                },
            );
        }

        let mut metadata = HashMap::new();
        metadata.insert(
            "general.architecture".into(),
            GgufValue::String("llama".into()),
        );

        let file = GgufFile {
            version: 3,
            tensor_count: 5,
            metadata,
            tensor_infos,
            data_offset: 4096,
            alignment: 32,
            path: PathBuf::from("test.gguf"),
        };

        assert_eq!(file.architecture(), "llama");
        assert_eq!(file.infer_num_layers(), 4);
        // GGML convention: dimensions[0] = ne[0] = innermost = hidden_dim,
        // dimensions[1] = ne[1] = outer = vocab_size
        // The test tensor has dimensions=[32000, 512], so hidden_dim=32000, vocab=512
        // (This is a minimal test fixture; real files would have [hidden_dim, vocab_size])
        assert_eq!(file.infer_hidden_dim(), Some(32000));
        assert_eq!(file.infer_vocab_size(), Some(512));

        let name_map = file.standard_name_map();
        assert_eq!(
            name_map.get("token_embd.weight"),
            Some(&"embedding.weight".to_string())
        );
        assert_eq!(
            name_map.get("blk.2.attn_q.weight"),
            Some(&"layers.2.q_proj.weight".to_string())
        );
    }

    #[test]
    fn test_find_latent_tensor() {
        let mut tensor_infos = HashMap::new();
        for kind in ["q", "k", "v", "out"] {
            let name = format!("layers.0.attn.{}_latent.weight", kind);
            tensor_infos.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    n_dimensions: 2,
                    dimensions: vec![8, 16],
                    ggml_type: GgmlType::F32,
                    offset: 0,
                },
            );
        }

        let mut metadata = HashMap::new();
        metadata.insert(
            "general.architecture".into(),
            GgufValue::String("mla".into()),
        );

        let file = GgufFile {
            version: 3,
            tensor_count: 5,
            metadata,
            tensor_infos,
            data_offset: 4096,
            alignment: 32,
            path: PathBuf::from("test_mla.gguf"),
        };

        assert!(file.find_latent_tensor("q").is_some());
        assert!(file.find_latent_tensor("v").is_some());
        assert!(file.find_latent_tensor("k").is_some());
        assert!(file.find_latent_tensor("out").is_some());
        assert_eq!(file.latent_tensors().len(), 4);
    }

    fn moe_gguf_fixture() -> GgufFile {
        let hd = 64usize;
        let inter = 32usize;
        let experts = 4usize;
        let mut tensor_infos = HashMap::new();
        let mut add = |name: &str, dims: Vec<u64>| {
            tensor_infos.insert(
                name.to_string(),
                GgufTensorInfo {
                    name: name.to_string(),
                    n_dimensions: dims.len() as u32,
                    dimensions: dims,
                    ggml_type: GgmlType::F16,
                    offset: 0,
                },
            );
        };
        add("token_embd.weight", vec![hd as u64, 128]);
        for i in 0..2 {
            let p = format!("blk.{}.", i);
            // GGML order: ne[0] = input, ne[1] = output (x experts).
            add(
                &format!("{}ffn_gate_inp.weight", p),
                vec![hd as u64, experts as u64],
            );
            add(
                &format!("{}ffn_gate_exps.weight", p),
                vec![hd as u64, inter as u64, experts as u64],
            );
            add(
                &format!("{}ffn_up_exps.weight", p),
                vec![hd as u64, inter as u64, experts as u64],
            );
            add(
                &format!("{}ffn_down_exps.weight", p),
                vec![inter as u64, hd as u64, experts as u64],
            );
            add(
                &format!("{}ffn_gate_exps.bias", p),
                vec![inter as u64, experts as u64],
            );
            add(
                &format!("{}ffn_up_exps.bias", p),
                vec![inter as u64, experts as u64],
            );
            add(
                &format!("{}ffn_down_exps.bias", p),
                vec![hd as u64, experts as u64],
            );
            add(&format!("{}ffn_gate_inp.bias", p), vec![experts as u64]);
        }
        let mut metadata = HashMap::new();
        metadata.insert(
            "general.architecture".into(),
            GgufValue::String("qwen3".into()),
        );
        GgufFile {
            version: 3,
            tensor_count: tensor_infos.len() as u64,
            metadata,
            tensor_infos,
            data_offset: 4096,
            alignment: 32,
            path: PathBuf::from("moe.gguf"),
        }
    }

    #[test]
    fn test_standard_name_map_moe() {
        let file = moe_gguf_fixture();
        assert_eq!(file.infer_num_layers(), 2);
        assert_eq!(file.architecture(), "qwen3");
        let map = file.standard_name_map();
        assert_eq!(
            map.get("blk.1.ffn_gate_inp.weight"),
            Some(&"layers.1.moe_router.weight".to_string())
        );
        assert_eq!(
            map.get("blk.0.ffn_gate_exps.weight"),
            Some(&"layers.0.moe_expert_gate.weight".to_string())
        );
        assert_eq!(
            map.get("blk.0.ffn_up_exps.weight"),
            Some(&"layers.0.moe_expert_up.weight".to_string())
        );
        assert_eq!(
            map.get("blk.1.ffn_down_exps.weight"),
            Some(&"layers.1.moe_expert_down.weight".to_string())
        );
        // Generic `*.bias` derivation.
        assert_eq!(
            map.get("blk.0.ffn_gate_exps.bias"),
            Some(&"layers.0.moe_expert_gate.bias".to_string())
        );
        assert_eq!(
            map.get("blk.1.ffn_down_exps.bias"),
            Some(&"layers.1.moe_expert_down.bias".to_string())
        );
        assert_eq!(
            map.get("blk.0.ffn_gate_inp.bias"),
            Some(&"layers.0.moe_router.bias".to_string())
        );
    }

    #[test]
    fn test_moe_stacked_tensor_shapes() {
        let file = moe_gguf_fixture();
        let gate = &file.tensor_infos["blk.0.ffn_gate_exps.weight"];
        // 3-D stacked expert: ne[0]=hidden, ne[1]=intermediate, ne[2]=experts.
        assert_eq!(gate.dimensions, vec![64, 32, 4]);
        assert_eq!(gate.dimensions[0], 64);
        let rows: usize = gate.dimensions[1..].iter().map(|&d| d as usize).product();
        assert_eq!(rows, 128); // 4 experts x 32 rows
        let down = &file.tensor_infos["blk.0.ffn_down_exps.weight"];
        assert_eq!(down.dimensions, vec![32, 64, 4]);
        let down_rows: usize = down.dimensions[1..].iter().map(|&d| d as usize).product();
        assert_eq!(down_rows, 256); // 4 experts x 64 rows
    }

    #[test]
    fn iq3_s_metadata_and_dequant_layout() {
        assert_eq!(GgmlType::from_u32(21), GgmlType::IQ3s);
        assert_eq!(GgmlType::IQ3s.block_size(), 256);
        assert_eq!(GgmlType::IQ3s.bytes_per_block(), 110);
        assert!(GgmlType::IQ3s.supports_dequant());

        // d=1, scales[0]=0x21 -> db1=3, db2=5. The first grid index is 1
        // (0x01010103 -> bytes [3,1,1,1]) and signs[0]=1 flips its first value;
        // the second grid index is 0. All other sub-blocks stay at 1.
        let mut raw = vec![0u8; 110];
        raw[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        raw[2] = 1; // qs[0]
        raw[74] = 1; // signs[0]
        raw[106] = 0x21; // scales[0]
        let out = dequantize(&raw, GgmlType::IQ3s, 256).expect("IQ3_S dequantises");
        assert_eq!(out.len(), 256);
        assert!((out[0] - (-9.0)).abs() < 1e-6, "out[0]={}", out[0]);
        for i in 1..32 {
            assert!((out[i] - 3.0).abs() < 1e-6, "out[{}]={}", i, out[i]);
        }
        for i in 32..64 {
            assert!((out[i] - 5.0).abs() < 1e-6, "out[{}]={}", i, out[i]);
        }
        for i in 64..256 {
            assert!((out[i] - 1.0).abs() < 1e-6, "out[{}]={}", i, out[i]);
        }
    }

    #[test]
    fn iq4_xs_metadata_and_dequant_layout() {
        assert_eq!(GgmlType::from_u32(23), GgmlType::IQ4xs);
        assert_eq!(GgmlType::IQ4xs.block_size(), 256);
        assert_eq!(GgmlType::IQ4xs.bytes_per_block(), 136);
        assert!(GgmlType::IQ4xs.supports_dequant());

        let mut raw = vec![0u8; 136];
        raw[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        raw[2] = 0x30; // scales_h: sub-block 2 high bits = 3
        raw[4] = 0x21; // scales_l: ib0 low=1, ib1 low=2
        raw[8] = 0x10; // ib0 j0: low index 0 (-127), high index 1 (-104)
        let out = dequantize(&raw, GgmlType::IQ4xs, 256).expect("IQ4_XS dequantises");
        assert_eq!(out.len(), 256);
        // ib0: dl = 1*(1-32) = -31; kvalues[0]=-127, kvalues[1]=-104.
        assert!((out[0] - 3937.0).abs() < 1e-4, "out[0]={}", out[0]);
        assert!((out[16] - 3224.0).abs() < 1e-4, "out[16]={}", out[16]);
        // ib1: low scale 2 -> dl=-30, index 0.
        assert!((out[32] - 3810.0).abs() < 1e-4, "out[32]={}", out[32]);
        // ib2: high bits 3 -> ls=48 -> dl=16, index 0.
        assert!((out[64] - (-2032.0)).abs() < 1e-4, "out[64]={}", out[64]);
    }

    // -----------------------------------------------------------------
    // IQ3_XXS
    // -----------------------------------------------------------------

    fn decode_hex(s: &str) -> Vec<u8> {
        assert!(s.len() % 2 == 0, "odd hex length");
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("valid hex"))
            .collect()
    }

    /// Hand-built golden block (see `scripts/iq3_ref.py::golden_block`):
    /// d = 0.75, qs[i] = (13*i + 5) & 0xff, aux32[i] = (i << 28) |
    /// ((0x01234567 * (i+1)) & 0x0fffffff). Exercises every scale nibble and
    /// all four sign groups of every aux word.
    const GOLDEN_HEX: &str = concat!(
        "003a05121f2c394653606d7a8794a1aebbc8d5e2effc091623303d4a5764717e",
        "8b98a5b2bfccd9e6f3000d1a2734414e5b6875828f9ca9b6c3d0ddeaf704111e",
        "2b3867452301ce8a461235d069239c158d34035bb0456aa0d356d1e5f667382b",
        "1a79",
    );

    /// Expected output of `scripts/iq3_ref.py --golden` (independent Python
    /// reference), rounded only for source readability.
    #[rustfmt::skip]
    const GOLDEN_VALUES: [f32; 256] = [
        -11.625, -2.25, -0.75, 0.75, 0.75, -5.25, -2.25, -0.75,
        11.625, -5.25, 3.75, -0.75, 11.625, 8.25, 6.75, 0.75,
        -2.25, 9.75, -11.625, -0.75, 3.75, 0.75, 2.25, -2.25,
        -0.75, 3.75, 5.25, -2.25, 0.75, 6.75, 11.625, 2.25,
        2.25, -6.75, -6.75, -11.25, 34.875, 15.75, -11.25, 11.25,
        -20.25, 34.875, -24.75, 11.25, -2.25, 2.25, 6.75, -15.75,
        15.75, -15.75, 15.75, -15.75, -20.25, 2.25, 2.25, -20.25,
        24.75, -20.25, 15.75, 20.25, -2.25, 34.875, 2.25, 24.75,
        -18.75, 58.125, -33.75, 41.25, -33.75, -48.75, 18.75, 48.75,
        18.75, 26.25, 3.75, 58.125, 3.75, -3.75, 41.25, -58.125,
        -18.75, -33.75, -3.75, 3.75, 3.75, -58.125, 11.25, 3.75,
        -11.25, -3.75, 26.25, -3.75, -58.125, 3.75, 41.25, 3.75,
        26.25, 15.75, -5.25, -15.75, -15.75, 5.25, 26.25, -15.75,
        -15.75, -5.25, 47.25, -15.75, 36.75, -15.75, 5.25, 26.25,
        36.75, 68.25, -15.75, 26.25, -5.25, -15.75, 36.75, -26.25,
        57.75, 47.25, -81.375, 26.25, 47.25, -47.25, 15.75, 36.75,
        -6.75, -6.75, 74.25, 47.25, 47.25, 74.25, 6.75, 60.75,
        74.25, -33.75, -74.25, 60.75, -74.25, -74.25, 20.25, 74.25,
        -60.75, 33.75, 104.625, 74.25, 74.25, 6.75, -74.25, 87.75,
        -33.75, 20.25, -33.75, -104.625, 6.75, -6.75, 6.75, 6.75,
        57.75, -8.25, 24.75, -8.25, 24.75, -24.75, -41.25, 8.25,
        90.75, 41.25, 57.75, 8.25, 74.25, 107.25, -107.25, -8.25,
        41.25, -57.75, -8.25, -24.75, 24.75, 41.25, -41.25, 24.75,
        74.25, -41.25, -90.75, 24.75, -24.75, -57.75, 8.25, 41.25,
        -48.75, 9.75, 48.75, 48.75, -107.25, 68.25, -87.75, -48.75,
        -29.25, -48.75, 9.75, -68.25, 9.75, 29.25, -48.75, 68.25,
        -87.75, -29.25, 126.75, -68.25, -151.125, 68.25, -48.75, -87.75,
        -9.75, -29.25, -151.125, -87.75, -48.75, -9.75, 68.25, 107.25,
        146.25, 101.25, 11.25, -146.25, -33.75, -56.25, 174.375, -146.25,
        123.75, -33.75, -78.75, 174.375, -78.75, 33.75, -11.25, 11.25,
        123.75, 56.25, 33.75, -11.25, 78.75, -78.75, -56.25, -11.25,
        101.25, 101.25, 101.25, -11.25, 78.75, 101.25, -174.375, 11.25,
    ];

    #[test]
    fn iq3_xxs_tables_have_expected_shape() {
        assert_eq!(IQ3XXS_GRID.len(), 256);
        assert_eq!(KSIGNS_IQ2XS.len(), 128);
        assert_eq!(KMASK_IQ2XS, [1, 2, 4, 8, 16, 32, 64, 128]);
        assert_eq!(IQ3XXS_GRID[0], 0x0404_0404);
        assert_eq!(IQ3XXS_GRID[255], 0x3e34_1c04);
        assert_eq!(KSIGNS_IQ2XS[0], 0);
        assert_eq!(KSIGNS_IQ2XS[127], 255);
    }

    #[test]
    fn iq3_xxs_golden_vector_matches_python_reference() {
        let raw = decode_hex(GOLDEN_HEX);
        assert_eq!(raw.len(), 98);
        let got = dequantize(&raw, GgmlType::IQ3xxxs, 256).expect("golden IQ3_XXS dequantises");
        assert_eq!(got.len(), 256);
        for (i, (&g, &w)) in got.iter().zip(GOLDEN_VALUES.iter()).enumerate() {
            let tol = 1e-4 * w.abs().max(1.0);
            assert!((g - w).abs() <= tol, "index {}: got {}, want {}", i, g, w);
        }

        // All four 7-bit sign groups of every aux word must be covered.
        for ib32 in 0..8 {
            let aux = u32::from_le_bytes([
                raw[66 + 4 * ib32],
                raw[67 + 4 * ib32],
                raw[68 + 4 * ib32],
                raw[69 + 4 * ib32],
            ]);
            assert_eq!(aux >> 28, ib32 as u32);
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                assert_ne!(signs, 0);
            }
        }
    }

    #[test]
    fn iq3_xxs_rejects_partial_block() {
        let raw = vec![0u8; 98];
        let err = dequantize(&raw, GgmlType::IQ3xxxs, 255).expect_err("partial block must error");
        assert!(format!("{}", err).contains("multiple of 256"), "{}", err);
    }

    fn json_str_field(json: &str, key: &str) -> Option<String> {
        let pat = format!("\"{}\": \"", key);
        let start = json.find(&pat)? + pat.len();
        let rest = &json[start..];
        let end = rest.find('"')?;
        Some(rest[..end].to_string())
    }

    fn json_u64_field(json: &str, key: &str) -> Option<u64> {
        let pat = format!("\"{}\": ", key);
        let start = json.find(&pat)? + pat.len();
        let rest = &json[start..];
        let end = rest
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(rest.len());
        rest[..end].parse().ok()
    }

    fn script_path() -> Option<PathBuf> {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/iq3_ref.py");
        p.exists().then_some(p)
    }

    /// Compare a genuine IQ3_XXS block from the installed Qwen4 shard with the
    /// independent Python reference. Skips loudly when the model (or a
    /// readable IQ3_XXS block within the first shard) is unavailable.
    #[test]
    fn iq3_xxs_real_block_matches_python_reference() {
        let py = match script_path() {
            Some(p) => p,
            None => {
                eprintln!("skipping: scripts/iq3_ref.py not found");
                return;
            }
        };

        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(p) = std::env::var("FERRISRES_IQ3XXS_GGUF") {
            candidates.push(PathBuf::from(p));
        }
        candidates.push(PathBuf::from("/tmp/qwen4_head.gguf"));
        candidates.push(PathBuf::from(
            "/home/shift/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        ));

        for path in candidates.iter().filter(|p| p.exists()) {
            let out = match std::process::Command::new("python3")
                .arg(&py)
                .arg("--gguf-block")
                .arg(path)
                .output()
            {
                Ok(o) if o.status.success() => o,
                _ => continue,
            };
            let stdout = String::from_utf8_lossy(&out.stdout);
            let hex = match json_str_field(&stdout, "hex") {
                Some(h) => h,
                None => continue,
            };
            let offset = match json_u64_field(&stdout, "offset") {
                Some(o) => o,
                None => continue,
            };
            let raw = decode_hex(&hex);
            assert_eq!(raw.len(), 98, "real IQ3_XXS block must be 98 bytes");

            // Independently confirm the bytes really live at that file offset.
            let mut f = File::open(path).expect("open model");
            f.seek(SeekFrom::Start(offset)).expect("seek block");
            let mut on_disk = [0u8; 98];
            if f.read_exact(&mut on_disk).is_err() {
                continue;
            }
            assert_eq!(on_disk.to_vec(), raw, "block bytes differ on disk");

            let got = dequantize(&raw, GgmlType::IQ3xxxs, 256).expect("real block dequantises");

            let ref_out = std::process::Command::new("python3")
                .arg(&py)
                .arg("--block")
                .arg(&hex)
                .output()
                .expect("run python reference");
            assert!(ref_out.status.success(), "python reference failed");
            let ref_json = String::from_utf8_lossy(&ref_out.stdout);
            let want: Vec<f32> = ref_json
                .trim()
                .trim_start_matches('[')
                .trim_end_matches(']')
                .split(',')
                .map(|s| s.trim().parse::<f32>().expect("float"))
                .collect();
            assert_eq!(want.len(), 256);
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                let tol = 1e-4 * w.abs().max(1.0);
                assert!((g - w).abs() <= tol, "index {}: got {}, want {}", i, g, w);
            }
            eprintln!(
                "iq3_xxs real-block test: matched python reference for {} ({})",
                path.display(),
                json_str_field(&stdout, "name").unwrap_or_default()
            );
            return;
        }

        eprintln!(
            "skipping iq3_xxs real-block test: no readable IQ3_XXS block in /tmp/qwen4_head.gguf \
             or the Qwen4 shard (tensor offsets may point past the available shard)"
        );
    }

    // Helper: convert f32 to f16 bits (simplified)
    fn f32_to_f16(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = (bits >> 31) & 1;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x7FFFFF;

        if val == 0.0 {
            return (sign as u16) << 15;
        }
        if val.is_infinite() {
            return ((sign as u16) << 15) | 0x7C00;
        }
        if val.is_nan() {
            return ((sign as u16) << 15) | 0x7E00;
        }

        let new_exp = exp - 127 + 15;
        if new_exp <= 0 {
            // Subnormal
            let shift = 1 - new_exp;
            let new_mant = (0x400000 + mant) >> (shift + 1);
            ((sign as u16) << 15) | (new_mant as u16 & 0x3FF)
        } else if new_exp >= 31 {
            ((sign as u16) << 15) | 0x7C00
        } else {
            ((sign as u16) << 15) | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
        }
    }
}
