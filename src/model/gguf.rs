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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    Unknown = 255,
}

impl GgmlType {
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
            Self::IQ3xxxs => 256,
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
            // IQ3_XXS: d(2) + qs[3*(QK_K/8)] = 2 + 96 = 98
            Self::IQ3xxxs => 98,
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
                | Self::IQ3xxxs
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
                | Self::IQ3xxxs
                | Self::IQ1s
                | Self::IQ4nl
                | Self::IQ3s
                | Self::IQ2s
                | Self::IQ4xs
                | Self::IQ1m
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
        for i in 0..block_size {
            let idx = b * block_size + i;
            if idx >= n_elements {
                break;
            }
            let byte_idx = i / 2;
            let nibble = if i % 2 == 0 {
                raw[qs_start + byte_idx] & 0x0F
            } else {
                (raw[qs_start + byte_idx] >> 4) & 0x0F
            };
            let q = nibble as f32 - 8.0; // signed: [0..15] → [-8..7]
            out.push(q * scale);
        }
    }
    out
}

/// Helper: extract scale and min from Q4_K/Q5_K packed scales.
/// The 12-byte scales array encodes 8 scale+min pairs using 6-bit packing.
/// Reference: llama.cpp ggml-quants.c get_scale_min_k4()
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
// IQ3_XXS lookup tables
// ---------------------------------------------------------------------------
//
// Copied verbatim from llama.cpp `ggml/src/ggml-common.h` (master @
// 5bc3f57a4c96b5dc1e3537404643a969db190c2e, fetched 2026-12-07), matching the
// upstream block layout used by
// `dequantize_row_iq3_xxs`. Each `u32` entry packs four 8-bit grid values; the
// dequantiser reads them with `to_le_bytes()`.

#[rustfmt::skip]
const IQ3XXS_GRID: [u32; 256] = [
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

#[rustfmt::skip]
const KSIGNS_IQ2XS: [u8; 128] = [
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
];

const KMASK_IQ2XS: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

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
pub(crate) fn dequantize(raw: &[u8], ggml_type: GgmlType, n_elements: usize) -> Result<Vec<f32>> {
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
        GgmlType::IQ3xxxs => {
            if n_elements % 256 != 0 {
                return Err(FerrisResError::Shape(format!(
                    "IQ3_XXS tensor: element count {} is not a multiple of 256",
                    n_elements
                )));
            }
            Ok(dequantize_iq3_xxs(raw, n_elements))
        }
        other => Err(FerrisResError::Unsupported(format!(
            "Cannot dequantize GGML type {:?}",
            other
        ))),
    }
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

    /// Get a metadata value as string.
    pub fn metadata_string(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| match v {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        })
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
            _ => crate::model::safetensors::ModelArchitecture::Standard,
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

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
        // value 1: (8 - 8) * 1.0 = 0.0
        assert!((result[1] - 0.0).abs() < 0.01);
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
