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
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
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
            // IQ2_XXS also uses QK_K = 256 elements per super-block.
            Self::IQ2xxxs => 256,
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
// IQ2_XXS
// ---------------------------------------------------------------------------

// Verbatim from llama.cpp `ggml-common.h` (llama b13016):
//   GGML_TABLE_BEGIN(uint64_t, iq2xxs_grid, 256)
// Each u64 is addressed as eight little-endian grid bytes, matching the
// reference's `(const uint8_t *)(iq2xxs_grid + idx)` cast.
const IQ2XXS_GRID: [u64; 256] = [
    0x0808080808080808,
    0x080808080808082b,
    0x0808080808081919,
    0x0808080808082b08,
    0x0808080808082b2b,
    0x0808080808190819,
    0x0808080808191908,
    0x08080808082b0808,
    0x08080808082b082b,
    0x08080808082b2b08,
    0x08080808082b2b2b,
    0x0808080819080819,
    0x0808080819081908,
    0x0808080819190808,
    0x0808080819192b08,
    0x08080808192b0819,
    0x08080808192b1908,
    0x080808082b080808,
    0x080808082b08082b,
    0x080808082b082b2b,
    0x080808082b2b082b,
    0x0808081908080819,
    0x0808081908081908,
    0x0808081908190808,
    0x0808081908191919,
    0x0808081919080808,
    0x080808192b081908,
    0x080808192b192b08,
    0x0808082b08080808,
    0x0808082b0808082b,
    0x0808082b082b082b,
    0x0808082b2b08082b,
    0x0808190808080819,
    0x0808190808081908,
    0x0808190808190808,
    0x08081908082b0819,
    0x08081908082b1908,
    0x0808190819080808,
    0x080819081908082b,
    0x0808190819082b08,
    0x08081908192b0808,
    0x080819082b080819,
    0x080819082b081908,
    0x080819082b190808,
    0x080819082b2b1908,
    0x0808191908080808,
    0x080819190808082b,
    0x0808191908082b08,
    0x08081919082b0808,
    0x080819191908192b,
    0x08081919192b2b19,
    0x080819192b080808,
    0x080819192b190819,
    0x0808192b08082b19,
    0x0808192b08190808,
    0x0808192b19080808,
    0x0808192b2b081908,
    0x0808192b2b2b1908,
    0x08082b0808080808,
    0x08082b0808081919,
    0x08082b0808082b08,
    0x08082b0808191908,
    0x08082b08082b2b08,
    0x08082b0819080819,
    0x08082b0819081908,
    0x08082b0819190808,
    0x08082b081919082b,
    0x08082b082b082b08,
    0x08082b1908081908,
    0x08082b1919080808,
    0x08082b2b0808082b,
    0x08082b2b08191908,
    0x0819080808080819,
    0x0819080808081908,
    0x0819080808190808,
    0x08190808082b0819,
    0x0819080819080808,
    0x08190808192b0808,
    0x081908082b081908,
    0x081908082b190808,
    0x081908082b191919,
    0x0819081908080808,
    0x0819081908082b08,
    0x08190819082b0808,
    0x0819081919190808,
    0x0819081919192b2b,
    0x081908192b080808,
    0x0819082b082b1908,
    0x0819082b19081919,
    0x0819190808080808,
    0x0819190808082b08,
    0x08191908082b0808,
    0x08191908082b1919,
    0x0819190819082b19,
    0x081919082b080808,
    0x0819191908192b08,
    0x08191919192b082b,
    0x0819192b08080808,
    0x0819192b0819192b,
    0x08192b0808080819,
    0x08192b0808081908,
    0x08192b0808190808,
    0x08192b0819080808,
    0x08192b082b080819,
    0x08192b1908080808,
    0x08192b1908081919,
    0x08192b192b2b0808,
    0x08192b2b19190819,
    0x082b080808080808,
    0x082b08080808082b,
    0x082b080808082b2b,
    0x082b080819081908,
    0x082b0808192b0819,
    0x082b08082b080808,
    0x082b08082b08082b,
    0x082b0819082b2b19,
    0x082b081919082b08,
    0x082b082b08080808,
    0x082b082b0808082b,
    0x082b190808080819,
    0x082b190808081908,
    0x082b190808190808,
    0x082b190819080808,
    0x082b19081919192b,
    0x082b191908080808,
    0x082b191919080819,
    0x082b1919192b1908,
    0x082b192b2b190808,
    0x082b2b0808082b08,
    0x082b2b08082b0808,
    0x082b2b082b191908,
    0x082b2b2b19081908,
    0x1908080808080819,
    0x1908080808081908,
    0x1908080808190808,
    0x1908080808192b08,
    0x19080808082b0819,
    0x19080808082b1908,
    0x1908080819080808,
    0x1908080819082b08,
    0x190808081919192b,
    0x19080808192b0808,
    0x190808082b080819,
    0x190808082b081908,
    0x190808082b190808,
    0x1908081908080808,
    0x19080819082b0808,
    0x19080819192b0819,
    0x190808192b080808,
    0x190808192b081919,
    0x1908082b08080819,
    0x1908082b08190808,
    0x1908082b19082b08,
    0x1908082b1919192b,
    0x1908082b192b2b08,
    0x1908190808080808,
    0x1908190808082b08,
    0x19081908082b0808,
    0x190819082b080808,
    0x190819082b192b19,
    0x190819190819082b,
    0x19081919082b1908,
    0x1908192b08080808,
    0x19082b0808080819,
    0x19082b0808081908,
    0x19082b0808190808,
    0x19082b0819080808,
    0x19082b0819081919,
    0x19082b1908080808,
    0x19082b1919192b08,
    0x19082b19192b0819,
    0x19082b192b08082b,
    0x19082b2b19081919,
    0x19082b2b2b190808,
    0x1919080808080808,
    0x1919080808082b08,
    0x1919080808190819,
    0x1919080808192b19,
    0x19190808082b0808,
    0x191908082b080808,
    0x191908082b082b08,
    0x1919081908081908,
    0x191908191908082b,
    0x191908192b2b1908,
    0x1919082b2b190819,
    0x191919082b190808,
    0x191919082b19082b,
    0x1919191908082b2b,
    0x1919192b08080819,
    0x1919192b19191908,
    0x19192b0808080808,
    0x19192b0808190819,
    0x19192b0808192b19,
    0x19192b08192b1908,
    0x19192b1919080808,
    0x19192b2b08082b08,
    0x192b080808081908,
    0x192b080808190808,
    0x192b080819080808,
    0x192b0808192b2b08,
    0x192b081908080808,
    0x192b081919191919,
    0x192b082b08192b08,
    0x192b082b192b0808,
    0x192b190808080808,
    0x192b190808081919,
    0x192b191908190808,
    0x192b19190819082b,
    0x192b19192b081908,
    0x192b2b081908082b,
    0x2b08080808080808,
    0x2b0808080808082b,
    0x2b08080808082b2b,
    0x2b08080819080819,
    0x2b0808082b08082b,
    0x2b08081908081908,
    0x2b08081908192b08,
    0x2b08081919080808,
    0x2b08082b08190819,
    0x2b08190808080819,
    0x2b08190808081908,
    0x2b08190808190808,
    0x2b08190808191919,
    0x2b08190819080808,
    0x2b081908192b0808,
    0x2b08191908080808,
    0x2b0819191908192b,
    0x2b0819192b191908,
    0x2b08192b08082b19,
    0x2b08192b19080808,
    0x2b08192b192b0808,
    0x2b082b080808082b,
    0x2b082b1908081908,
    0x2b082b2b08190819,
    0x2b19080808081908,
    0x2b19080808190808,
    0x2b190808082b1908,
    0x2b19080819080808,
    0x2b1908082b2b0819,
    0x2b1908190819192b,
    0x2b1908192b080808,
    0x2b19082b19081919,
    0x2b19190808080808,
    0x2b191908082b082b,
    0x2b19190819081908,
    0x2b19191919190819,
    0x2b192b082b080819,
    0x2b192b19082b0808,
    0x2b2b08080808082b,
    0x2b2b080819190808,
    0x2b2b08082b081919,
    0x2b2b081908082b19,
    0x2b2b082b08080808,
    0x2b2b190808192b08,
    0x2b2b2b0819190808,
    0x2b2b2b1908081908,
];

// GGML_TABLE_BEGIN(uint8_t, ksigns_iq2xs, 128)
const KSIGNS_IQ2XS: [u8; 128] = [
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15, 144, 17, 18, 147, 20, 149,
    150, 23, 24, 153, 154, 27, 156, 29, 30, 159, 160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170,
    43, 172, 45, 46, 175, 48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207, 80, 209, 210, 83, 212,
    85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95, 96, 225, 226, 99, 228, 101, 102, 231, 232,
    105, 106, 235, 108, 237, 238, 111, 240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123,
    252, 125, 126, 255,
];

// GGML_TABLE_BEGIN(uint8_t, kmask_iq2xs, 8)
const KMASK_IQ2XS: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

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
        GgmlType::IQ2xxxs => Ok(dequantize_iq2_xxs(raw, n_elements)),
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
        assert_eq!(GgmlType::from_u32(255), GgmlType::Unknown);
    }

    #[test]
    fn test_ggml_type_is_quantized() {
        assert!(GgmlType::Q4_0.is_quantized());
        assert!(GgmlType::Q8_0.is_quantized());
        assert!(GgmlType::Q4K.is_quantized());
        assert!(!GgmlType::F32.is_quantized());
        assert!(!GgmlType::F16.is_quantized());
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

    #[test]
    fn iq2_xxs_tables_have_expected_lengths() {
        assert_eq!(IQ2XXS_GRID.len(), 256);
        assert_eq!(KSIGNS_IQ2XS.len(), 128);
        assert_eq!(KMASK_IQ2XS.len(), 8);
    }

    #[test]
    fn iq2_xxs_metadata_is_correct() {
        assert_eq!(GgmlType::from_u32(16), GgmlType::IQ2xxxs);
        assert_eq!(GgmlType::IQ2xxxs.block_size(), 256);
        assert_eq!(GgmlType::IQ2xxxs.bytes_per_block(), 66);
        assert!(GgmlType::IQ2xxxs.is_quantized());
        assert!(GgmlType::IQ2xxxs.supports_dequant());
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
