//! Qwen4-Exp PLE n-gram hash embeddings, with lazily read rows.
//!
//! The `per_layer_token_embd.weight` tensor is enormous (for the 35B-A3B
//! checkpoint: `[128, 160003584]`, 20.5B values, ~11.5 GB at Q4_0). Almost all
//! of it is never touched by a given request, so this module never materialises
//! the table. A [`PleTable`] wraps either an `mmap` or a `pread` handle and
//! dequantises only the rows a token hashes to.
//!
//! # Hash
//!
//! For a token at position `i`, let `ctx[0]` be the token itself and
//! `ctx[s]` (`s = 1 .. ngram_size-1`) be the `s`-th predecessor. A missing
//! predecessor, or one at/after an EOS, becomes EOS; an EOS in the current
//! token does **not** cut its own context. Then, for every n-gram length
//! `n = 2 .. ngram_size`:
//!
//! ```text
//! mixed_n = ctx[0] * mult[0]  XOR  ctx[1] * mult[1]  ... XOR  ctx[n-1] * mult[n-1]
//! row[h]  = mixed_n % head_vocab_sizes[h] + head_offsets[h]
//!           for h in (n-2)*heads_per_ngram .. (n-1)*heads_per_ngram
//! ```
//!
//! All multiplications are wrapping `u64`. This mirrors the host-side loop in
//! `src/models/qwen4exp.cpp` (`llm_graph_input_qwen4exp_ple::set_input`).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex};

use memmap2::{Mmap, MmapOptions};

use crate::error::{FerrisResError, Result};
use crate::model::gguf::{dequantize, GgmlType, GgufFile, GgufValue};

/// llama.cpp `LLAMA_MAX_PLE_NGRAM`.
pub const MAX_PLE_NGRAM: usize = 8;
/// llama.cpp `LLAMA_MAX_PLE_HEADS`.
pub const MAX_PLE_HEADS: usize = 64;

/// Sentinel the reference uses for a missing predecessor (`LLAMA_TOKEN_NULL`).
pub const TOKEN_NULL: i32 = -1;

/// The hash constants of one PLE module (all are GGUF metadata).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleConfig {
    /// `ple.ngram_size` (3 in Qwen4-Exp).
    pub ngram_size: usize,
    /// `ple.heads_per_ngram` (8).
    pub heads_per_ngram: usize,
    /// `ple.conv_kernel` (4); consumed later by the PLE depthwise conv.
    pub conv_kernel: usize,
    /// `ple.eos_token_id`; resets the n-gram window.
    pub eos_token_id: i32,
    /// `ple.image_token_id`; hashed in place of an embd-batch row.
    pub image_token_id: Option<i32>,
    /// `embedding_length_per_layer_input`; the row width (128).
    pub head_dim: usize,
    /// `ple.layers`: zero-based layer indices that own a PLE module.
    pub layers: Vec<usize>,
    /// `ple.layer_multipliers`, one per context position.
    pub layer_multipliers: Vec<u64>,
    /// `ple.head_offsets`, one per head.
    pub head_offsets: Vec<u64>,
    /// `ple.head_vocab_sizes`, one per head.
    pub head_vocab_sizes: Vec<u64>,
}

impl PleConfig {
    /// Number of hash heads: `(ngram_size - 1) * heads_per_ngram`.
    pub fn n_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    /// Number of predecessors needed per token.
    pub fn n_prev(&self) -> usize {
        self.ngram_size.saturating_sub(1)
    }

    /// Validate every bound the reference checks before using the table.
    pub fn validate(&self) -> Result<()> {
        if self.layers.len() != 1 {
            return Err(FerrisResError::Unsupported(format!(
                "PLE layers lists {} entries; only one PLE module is supported",
                self.layers.len()
            )));
        }
        if self.ngram_size < 2 || self.ngram_size > MAX_PLE_NGRAM {
            return Err(FerrisResError::Shape(format!(
                "PLE n-gram size {} is out of range 2..={}",
                self.ngram_size, MAX_PLE_NGRAM
            )));
        }
        if self.heads_per_ngram == 0 {
            return Err(FerrisResError::Shape(
                "PLE heads_per_ngram must be greater than zero".into(),
            ));
        }
        if self.head_dim == 0 {
            return Err(FerrisResError::Shape(
                "PLE head dimension must be greater than zero".into(),
            ));
        }
        if self.conv_kernel == 0 {
            return Err(FerrisResError::Shape(
                "PLE conv kernel must be greater than zero".into(),
            ));
        }
        let n_heads = self.n_heads();
        if n_heads == 0 || n_heads > MAX_PLE_HEADS {
            return Err(FerrisResError::Shape(format!(
                "PLE head count {} is out of range 1..={}",
                n_heads, MAX_PLE_HEADS
            )));
        }
        if self.layer_multipliers.len() < self.ngram_size {
            return Err(FerrisResError::Shape(format!(
                "PLE layer multipliers has {} entries, need {}",
                self.layer_multipliers.len(),
                self.ngram_size
            )));
        }
        if self.head_offsets.len() < n_heads || self.head_vocab_sizes.len() < n_heads {
            return Err(FerrisResError::Shape(format!(
                "PLE head tables have {} offsets and {} vocab sizes, need {}",
                self.head_offsets.len(),
                self.head_vocab_sizes.len(),
                n_heads
            )));
        }
        for h in 0..n_heads {
            let off = self.head_offsets[h];
            let size = self.head_vocab_sizes[h];
            if size == 0 {
                return Err(FerrisResError::Shape(format!(
                    "PLE head {} has an empty vocabulary",
                    h
                )));
            }
            // The gather uses int32 row indices in llama.cpp.
            let end = off
                .checked_add(size)
                .ok_or_else(|| FerrisResError::Shape(format!("PLE head {} range overflows", h)))?;
            if end > i32::MAX as u64 {
                return Err(FerrisResError::Shape(format!(
                    "PLE head {} range does not fit an int32 row index",
                    h
                )));
            }
        }
        Ok(())
    }

    /// Read the PLE metadata of `gguf`, or `None` when the file has no PLE
    /// module (the key group is absent).
    pub fn from_gguf(gguf: &GgufFile) -> Result<Option<Self>> {
        let arch = gguf.architecture();
        let key = |suffix: &str| format!("{}.ple.{}", arch, suffix);

        let layers = match gguf.metadata.get(&key("layers")) {
            Some(v) => metadata_array_u64(v, "ple.layers")?,
            None => return Ok(None),
        };
        if layers.is_empty() {
            return Ok(None);
        }
        if layers.len() != 1 {
            return Err(FerrisResError::Unsupported(format!(
                "ple.layers lists {} layers; only one PLE module is supported",
                layers.len()
            )));
        }

        let ngram_size = metadata_scalar_u64(gguf, &key("ngram_size"))? as usize;
        let heads_per_ngram = metadata_scalar_u64(gguf, &key("heads_per_ngram"))? as usize;
        let conv_kernel = metadata_scalar_u64(gguf, &key("conv_kernel"))? as usize;
        let eos_token_id = metadata_scalar_i64(gguf, &key("eos_token_id"))? as i32;
        let image_token_id = gguf
            .metadata
            .get(&key("image_token_id"))
            .map(|v| metadata_scalar_i64_value(v, "ple.image_token_id").map(|x| x as i32))
            .transpose()?;
        let head_dim =
            metadata_scalar_u64(gguf, &format!("{}.embedding_length_per_layer_input", arch))?
                as usize;

        let cfg = Self {
            ngram_size,
            heads_per_ngram,
            conv_kernel,
            eos_token_id,
            image_token_id,
            head_dim,
            layers: layers.iter().map(|&l| l as usize).collect(),
            layer_multipliers: metadata_array_u64(
                gguf.metadata
                    .get(&key("layer_multipliers"))
                    .ok_or_else(|| missing_metadata(&key("layer_multipliers")))?,
                "ple.layer_multipliers",
            )?,
            head_offsets: metadata_array_u64(
                gguf.metadata
                    .get(&key("head_offsets"))
                    .ok_or_else(|| missing_metadata(&key("head_offsets")))?,
                "ple.head_offsets",
            )?,
            head_vocab_sizes: metadata_array_u64(
                gguf.metadata
                    .get(&key("head_vocab_sizes"))
                    .ok_or_else(|| missing_metadata(&key("head_vocab_sizes")))?,
                "ple.head_vocab_sizes",
            )?,
        };
        cfg.validate()?;
        Ok(Some(cfg))
    }
}

fn missing_metadata(key: &str) -> FerrisResError {
    FerrisResError::Shape(format!("missing GGUF metadata key '{}'", key))
}

fn metadata_scalar_u64(gguf: &GgufFile, key: &str) -> Result<u64> {
    let v = gguf
        .metadata
        .get(key)
        .ok_or_else(|| missing_metadata(key))?;
    metadata_scalar_u64_value(v, key)
}

fn metadata_scalar_i64(gguf: &GgufFile, key: &str) -> Result<i64> {
    let v = gguf
        .metadata
        .get(key)
        .ok_or_else(|| missing_metadata(key))?;
    metadata_scalar_i64_value(v, key)
}

fn metadata_scalar_u64_value(v: &GgufValue, key: &str) -> Result<u64> {
    match v {
        GgufValue::UInt8(x) => Ok(*x as u64),
        GgufValue::UInt16(x) => Ok(*x as u64),
        GgufValue::UInt32(x) => Ok(*x as u64),
        GgufValue::UInt64(x) => Ok(*x),
        GgufValue::Int8(x) if *x >= 0 => Ok(*x as u64),
        GgufValue::Int16(x) if *x >= 0 => Ok(*x as u64),
        GgufValue::Int32(x) if *x >= 0 => Ok(*x as u64),
        GgufValue::Int64(x) if *x >= 0 => Ok(*x as u64),
        _ => Err(FerrisResError::Shape(format!(
            "GGUF key '{}' is not a non-negative integer",
            key
        ))),
    }
}

fn metadata_scalar_i64_value(v: &GgufValue, key: &str) -> Result<i64> {
    match v {
        GgufValue::UInt8(x) => Ok(*x as i64),
        GgufValue::Int8(x) => Ok(*x as i64),
        GgufValue::UInt16(x) => Ok(*x as i64),
        GgufValue::Int16(x) => Ok(*x as i64),
        GgufValue::UInt32(x) => Ok(*x as i64),
        GgufValue::Int32(x) => Ok(*x as i64),
        GgufValue::UInt64(x) if *x <= i64::MAX as u64 => Ok(*x as i64),
        GgufValue::Int64(x) => Ok(*x),
        _ => Err(FerrisResError::Shape(format!(
            "GGUF key '{}' is not an integer",
            key
        ))),
    }
}

fn metadata_array_u64(v: &GgufValue, key: &str) -> Result<Vec<u64>> {
    let arr = match v {
        GgufValue::Array(items) => items,
        _ => {
            return Err(FerrisResError::Shape(format!(
                "GGUF key '{}' is not an array",
                key
            )))
        }
    };
    arr.iter()
        .map(|item| metadata_scalar_u64_value(item, key))
        .collect()
}

// ---------------------------------------------------------------------------
// Hash rows
// ---------------------------------------------------------------------------

/// Build the `ctx` window for one token. `prev_oldest` has exactly
/// `ngram_size - 1` entries, oldest first; a missing predecessor is
/// [`TOKEN_NULL`]. EOS resets the window at or before it.
fn context_window(cfg: &PleConfig, token: i32, prev_oldest: &[i32]) -> Result<Vec<i64>> {
    if token < 0 {
        return Err(FerrisResError::Shape(format!(
            "PLE current token must be non-negative, got {}",
            token
        )));
    }
    if prev_oldest.len() != cfg.n_prev() {
        return Err(FerrisResError::Shape(format!(
            "PLE needs {} predecessor tokens, got {}",
            cfg.n_prev(),
            prev_oldest.len()
        )));
    }

    let eos = cfg.eos_token_id as i64;
    let mut ctx = vec![0i64; cfg.ngram_size];
    ctx[0] = token as i64;
    let mut cut = false;
    for s in 1..cfg.ngram_size {
        let t = if cut {
            TOKEN_NULL
        } else {
            prev_oldest[cfg.n_prev() - s]
        };
        cut = cut || t < 0 || t as i64 == eos;
        ctx[s] = if cut { eos } else { t as i64 };
    }
    Ok(ctx)
}

/// Hash one token to `n_heads` table row indices, in head order.
///
/// `prev_oldest` is oldest-first (the layout of llama.cpp's `get_prev_tokens`
/// rows), length `ngram_size - 1`.
pub fn token_rows(cfg: &PleConfig, token: i32, prev_oldest: &[i32]) -> Result<Vec<u32>> {
    cfg.validate()?;
    let ctx = context_window(cfg, token, prev_oldest)?;
    let n_heads = cfg.n_heads();
    let mut rows = vec![0u32; n_heads];

    for n in 2..=cfg.ngram_size {
        let mut mixed = (ctx[0] as u64).wrapping_mul(cfg.layer_multipliers[0]);
        for j in 1..n {
            mixed ^= (ctx[j] as u64).wrapping_mul(cfg.layer_multipliers[j]);
        }
        let base = (n - 2) * cfg.heads_per_ngram;
        for g in 0..cfg.heads_per_ngram {
            let h = base + g;
            rows[h] = (mixed % cfg.head_vocab_sizes[h] + cfg.head_offsets[h]) as u32;
        }
    }
    Ok(rows)
}

/// Hash a whole ubatch. `prev` is laid out like llama.cpp's `get_prev_tokens`:
/// `n_tokens * (ngram_size - 1)` entries, each token's predecessors oldest
/// first. The result is `n_tokens * n_heads`, token-major, exactly the order
/// the gather consumes.
pub fn batch_rows(cfg: &PleConfig, tokens: &[i32], prev: &[i32]) -> Result<Vec<u32>> {
    cfg.validate()?;
    let n_prev = cfg.n_prev();
    let n_heads = cfg.n_heads();
    if prev.len() != tokens.len() * n_prev {
        return Err(FerrisResError::Shape(format!(
            "PLE predecessor buffer has {} entries, need {} ({} tokens x {})",
            prev.len(),
            tokens.len() * n_prev,
            tokens.len(),
            n_prev
        )));
    }

    let mut out = Vec::with_capacity(tokens.len() * n_heads);
    for (i, &token) in tokens.iter().enumerate() {
        out.extend(token_rows(cfg, token, &prev[i * n_prev..(i + 1) * n_prev])?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Lazy row sources
// ---------------------------------------------------------------------------

/// A random-access source of fixed-size quantised rows.
pub trait PleRowSource: Send + Sync {
    /// Total rows in the table.
    fn rows(&self) -> u64;
    /// Bytes in one row (already block-aligned).
    fn row_bytes(&self) -> usize;
    /// Read exactly one row into `out` (`out.len() == row_bytes()`).
    fn read_raw(&self, row: u64, out: &mut [u8]) -> Result<()>;
}

fn checked_bounds(source: &dyn PleRowSource, row: u64) -> Result<usize> {
    if row >= source.rows() {
        return Err(FerrisResError::Shape(format!(
            "PLE row {} is outside the table ({} rows)",
            row,
            source.rows()
        )));
    }
    usize::try_from(row)
        .ok()
        .and_then(|r| r.checked_mul(source.row_bytes()))
        .ok_or_else(|| FerrisResError::Shape("PLE row byte offset overflows".into()))
}

/// Row byte width for a `cols`-wide row of `ggml_type`.
pub fn quantized_row_bytes(ggml_type: GgmlType, cols: usize) -> Result<usize> {
    if !ggml_type.supports_dequant() {
        return Err(FerrisResError::Unsupported(format!(
            "PLE table type {:?} cannot be dequantised",
            ggml_type
        )));
    }
    let block = ggml_type.block_size().max(1);
    if cols == 0 || cols % block != 0 {
        return Err(FerrisResError::Unsupported(format!(
            "PLE row width {} is not a whole number of {:?} blocks (block {})",
            cols, ggml_type, block
        )));
    }
    Ok((cols / block) * ggml_type.bytes_per_block())
}

/// An `mmap`ed row source. Mapping is virtual; touching a row faults in only
/// the pages of that row, so the table stays on disk / in page cache.
pub struct MmapRowSource {
    map: Arc<Mmap>,
    base: usize,
    row_bytes: usize,
    rows: u64,
}

impl MmapRowSource {
    /// Map `gguf` and point at `tensor`. `cols` is the tensor's `ne[0]`.
    pub fn from_gguf(gguf: &GgufFile, tensor: &str) -> Result<Self> {
        let info = gguf.tensor_infos.get(tensor).ok_or_else(|| {
            FerrisResError::Shape(format!("tensor '{}' not found in GGUF", tensor))
        })?;
        if info.dimensions.len() < 2 {
            return Err(FerrisResError::Shape(format!(
                "PLE tensor '{}' must be 2-D, got {} dimensions",
                tensor,
                info.dimensions.len()
            )));
        }
        let cols = info.dimensions[0] as usize;
        let rows = info.dimensions[1];
        let row_bytes = quantized_row_bytes(info.ggml_type, cols)?;
        let base = usize::try_from(gguf.data_offset + info.offset)
            .map_err(|_| FerrisResError::Shape("PLE tensor offset does not fit usize".into()))?;
        let need = base
            .checked_add(
                usize::try_from(rows)
                    .ok()
                    .and_then(|r| r.checked_mul(row_bytes))
                    .ok_or_else(|| {
                        FerrisResError::Shape("PLE tensor size overflows usize".into())
                    })?,
            )
            .ok_or_else(|| FerrisResError::Shape("PLE tensor end offset overflows".into()))?;

        let file = File::open(&gguf.path)?;
        let map = unsafe { MmapOptions::new().map(&file)? };
        if need > map.len() {
            return Err(FerrisResError::Shape(format!(
                "PLE tensor '{}' needs {} bytes, file has {}",
                tensor,
                need,
                map.len()
            )));
        }

        Ok(Self {
            map: Arc::new(map),
            base,
            row_bytes,
            rows,
        })
    }
}

impl PleRowSource for MmapRowSource {
    fn rows(&self) -> u64 {
        self.rows
    }

    fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    fn read_raw(&self, row: u64, out: &mut [u8]) -> Result<()> {
        if out.len() != self.row_bytes {
            return Err(FerrisResError::Shape(format!(
                "PLE row buffer is {} bytes, need {}",
                out.len(),
                self.row_bytes
            )));
        }
        let start = self.base + checked_bounds(self, row)?;
        out.copy_from_slice(&self.map[start..start + self.row_bytes]);
        Ok(())
    }
}

/// A `pread`-backed row source. Only one row is read per call; no part of the
/// table is cached here.
pub struct PreadRowSource {
    file: Mutex<File>,
    base: u64,
    row_bytes: usize,
    rows: u64,
}

impl PreadRowSource {
    /// Open `gguf` and point at `tensor`.
    pub fn from_gguf(gguf: &GgufFile, tensor: &str) -> Result<Self> {
        let info = gguf.tensor_infos.get(tensor).ok_or_else(|| {
            FerrisResError::Shape(format!("tensor '{}' not found in GGUF", tensor))
        })?;
        if info.dimensions.len() < 2 {
            return Err(FerrisResError::Shape(format!(
                "PLE tensor '{}' must be 2-D, got {} dimensions",
                tensor,
                info.dimensions.len()
            )));
        }
        let cols = info.dimensions[0] as usize;
        let row_bytes = quantized_row_bytes(info.ggml_type, cols)?;
        Ok(Self {
            file: Mutex::new(File::open(&gguf.path)?),
            base: gguf.data_offset + info.offset,
            row_bytes,
            rows: info.dimensions[1],
        })
    }
}

impl PleRowSource for PreadRowSource {
    fn rows(&self) -> u64 {
        self.rows
    }

    fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    fn read_raw(&self, row: u64, out: &mut [u8]) -> Result<()> {
        if out.len() != self.row_bytes {
            return Err(FerrisResError::Shape(format!(
                "PLE row buffer is {} bytes, need {}",
                out.len(),
                self.row_bytes
            )));
        }
        let offset = self.base + checked_bounds(self, row)? as u64;
        let mut file = self
            .file
            .lock()
            .map_err(|_| FerrisResError::Device("PLE pread mutex poisoned".into()))?;
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(out)?;
        Ok(())
    }
}

/// An in-memory row source, for tests and small synthetic tables.
pub struct OwnedRowSource {
    data: Arc<Vec<u8>>,
    base: usize,
    row_bytes: usize,
    rows: u64,
}

impl OwnedRowSource {
    pub fn new(data: Vec<u8>, row_bytes: usize, rows: u64) -> Result<Self> {
        let need = usize::try_from(rows)
            .ok()
            .and_then(|r| r.checked_mul(row_bytes))
            .ok_or_else(|| FerrisResError::Shape("PLE owned table size overflows".into()))?;
        if data.len() < need {
            return Err(FerrisResError::Shape(format!(
                "PLE owned table has {} bytes, need {}",
                data.len(),
                need
            )));
        }
        Ok(Self {
            data: Arc::new(data),
            base: 0,
            row_bytes,
            rows,
        })
    }
}

impl PleRowSource for OwnedRowSource {
    fn rows(&self) -> u64 {
        self.rows
    }

    fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    fn read_raw(&self, row: u64, out: &mut [u8]) -> Result<()> {
        if out.len() != self.row_bytes {
            return Err(FerrisResError::Shape(format!(
                "PLE row buffer is {} bytes, need {}",
                out.len(),
                self.row_bytes
            )));
        }
        let start = self.base + checked_bounds(self, row)?;
        out.copy_from_slice(&self.data[start..start + self.row_bytes]);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Lazy table + lookup
// ---------------------------------------------------------------------------

/// Bounded direct-mapped cache of dequantised PLE rows.
///
/// A request hashes to at most `(ngram_size - 1) * heads_per_ngram` rows per
/// token, and adjacent tokens re-hash many of the same n-grams, so a small hot
/// set avoids the per-token `pread` + dequantise. The table is never
/// materialised: only cache slots that were actually touched hold memory.
struct RowCache {
    slots: Vec<Option<(u64, Box<[f32]>)>>,
    hits: u64,
    misses: u64,
}

impl RowCache {
    fn new(slots: usize) -> Self {
        Self {
            slots: vec![None; slots.max(1)],
            hits: 0,
            misses: 0,
        }
    }
}

/// A dequantising view over a PLE row source. `cols` is the head dimension.
pub struct PleTable<S: PleRowSource> {
    source: S,
    ggml_type: GgmlType,
    cols: usize,
    cache: Mutex<RowCache>,
}

impl<S: PleRowSource> PleTable<S> {
    pub fn new(source: S, ggml_type: GgmlType, cols: usize) -> Result<Self> {
        let expected = quantized_row_bytes(ggml_type, cols)?;
        if source.row_bytes() != expected {
            return Err(FerrisResError::Shape(format!(
                "PLE source row is {} bytes, {:?} x {} needs {}",
                source.row_bytes(),
                ggml_type,
                cols,
                expected
            )));
        }
        Ok(Self {
            source,
            ggml_type,
            cols,
            cache: Mutex::new(RowCache::new(4096)),
        })
    }

    /// Cache hit/miss counters since load.
    pub fn cache_stats(&self) -> (u64, u64) {
        let c = self.cache.lock().expect("PLE cache mutex");
        (c.hits, c.misses)
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn rows(&self) -> u64 {
        self.source.rows()
    }

    pub fn ggml_type(&self) -> GgmlType {
        self.ggml_type
    }

    /// Read and dequantise exactly one row, consulting the hot-row cache.
    pub fn read_row_into(&self, row: u64, out: &mut [f32]) -> Result<()> {
        assert!(out.len() >= self.cols, "PLE row output too short");
        let n_slots = self.cache.lock().expect("PLE cache mutex").slots.len();
        let idx = (row as usize) % n_slots;
        {
            let mut cache = self.cache.lock().expect("PLE cache mutex");
            if let Some((key, vals)) = &cache.slots[idx] {
                if *key == row {
                    out[..self.cols].copy_from_slice(vals);
                    cache.hits += 1;
                    return Ok(());
                }
            }
        }
        // Miss: pread + dequantise, then install into the direct-mapped slot.
        let mut raw = vec![0u8; self.source.row_bytes()];
        self.source.read_raw(row, &mut raw)?;
        let vals = dequantize(&raw, self.ggml_type, self.cols)?;
        out[..self.cols].copy_from_slice(&vals);
        let mut cache = self.cache.lock().expect("PLE cache mutex");
        cache.slots[idx] = Some((row, vals.into_boxed_slice()));
        cache.misses += 1;
        Ok(())
    }

    /// Read and dequantise exactly one row.
    pub fn read_row(&self, row: u64) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.cols];
        self.read_row_into(row, &mut out)?;
        Ok(out)
    }

    /// Read and dequantise the given rows, in order. The output is flat, one
    /// `cols`-wide row per index.
    pub fn gather(&self, rows: &[u32]) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; rows.len() * self.cols];
        for (i, &row) in rows.iter().enumerate() {
            self.read_row_into(row as u64, &mut out[i * self.cols..(i + 1) * self.cols])?;
        }
        Ok(out)
    }
}

impl PleTable<MmapRowSource> {
    /// Map the GGUF's PLE table. Nothing is read until [`Self::gather`].
    pub fn mmap_gguf(gguf: &GgufFile, tensor: &str) -> Result<Self> {
        let info = gguf.tensor_infos.get(tensor).ok_or_else(|| {
            FerrisResError::Shape(format!("tensor '{}' not found in GGUF", tensor))
        })?;
        let cols = info.dimensions[0] as usize;
        let ggml_type = info.ggml_type;
        let source = MmapRowSource::from_gguf(gguf, tensor)?;
        Self::new(source, ggml_type, cols)
    }
}

impl PleTable<PreadRowSource> {
    /// Open the GGUF's PLE table with `pread`; one row is read per lookup.
    pub fn pread_gguf(gguf: &GgufFile, tensor: &str) -> Result<Self> {
        let info = gguf.tensor_infos.get(tensor).ok_or_else(|| {
            FerrisResError::Shape(format!("tensor '{}' not found in GGUF", tensor))
        })?;
        let cols = info.dimensions[0] as usize;
        let ggml_type = info.ggml_type;
        let source = PreadRowSource::from_gguf(gguf, tensor)?;
        Self::new(source, ggml_type, cols)
    }
}

/// Config + table, the unit the generator calls per ubatch.
pub struct PleLookup<S: PleRowSource> {
    config: PleConfig,
    table: PleTable<S>,
}

impl<S: PleRowSource> PleLookup<S> {
    pub fn new(config: PleConfig, table: PleTable<S>) -> Result<Self> {
        config.validate()?;
        if table.cols() != config.head_dim {
            return Err(FerrisResError::Shape(format!(
                "PLE table row is {} wide, config head_dim is {}",
                table.cols(),
                config.head_dim
            )));
        }
        Ok(Self { config, table })
    }

    pub fn config(&self) -> &PleConfig {
        &self.config
    }

    pub fn table(&self) -> &PleTable<S> {
        &self.table
    }

    /// Hash a ubatch to row indices (no table access).
    pub fn indices(&self, tokens: &[i32], prev: &[i32]) -> Result<Vec<u32>> {
        batch_rows(&self.config, tokens, prev)
    }

    /// Hash a ubatch and read exactly the rows it needs.
    pub fn embed(&self, tokens: &[i32], prev: &[i32]) -> Result<Vec<f32>> {
        let rows = self.indices(tokens, prev)?;
        self.table.gather(&rows)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn qwen4_config() -> PleConfig {
        // The constants embedded in the Qwen4-35B-A3B GGUF metadata.
        PleConfig {
            ngram_size: 3,
            heads_per_ngram: 8,
            conv_kernel: 4,
            eos_token_id: 248044,
            image_token_id: Some(248056),
            head_dim: 32,
            layers: vec![1],
            layer_multipliers: vec![23703573157769, 20109073645365, 8052911324071],
            head_offsets: vec![
                0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960,
                90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
            ],
            head_vocab_sizes: vec![
                10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
            ],
        }
    }

    // Expected indices generated by the Python reference implementation of
    // llm_graph_input_qwen4exp_ple::set_input (see docs/research/qwen4exp-port.md).
    #[test]
    fn hash_matches_reference_vectors() {
        let cfg = qwen4_config();
        let cases: &[(&str, i32, [i32; 2], [u32; 16])] = &[
            (
                "plain",
                1000,
                [2000, 1500],
                [
                    1141605, 14288823, 21905950, 30253155, 48715645, 55218649, 66408845, 71715231,
                    81420596, 91903835, 103360600, 113848855, 127835147, 135320881, 141298038,
                    154314973,
                ],
            ),
            (
                "first_token",
                42,
                [-1, -1],
                [
                    5998820, 14601799, 24612208, 37333136, 42379258, 50490979, 65956499, 74891934,
                    89619142, 92046996, 108749534, 110789850, 124470921, 136329843, 141801273,
                    152159428,
                ],
            ),
            (
                "missing_prev2",
                77,
                [-1, 33],
                [
                    1629865, 12126407, 24348535, 33523933, 42706873, 50394425, 68028684, 74921381,
                    81910173, 95758047, 105934183, 115537448, 123913254, 132980121, 144852167,
                    154628612,
                ],
            ),
            (
                "eos_prev1",
                55,
                [11, 248044],
                [
                    2835010, 11279627, 23231483, 39910322, 48915903, 59689913, 62428734, 77990481,
                    87948805, 96166934, 100240924, 118072662, 126141973, 130986735, 144017794,
                    159137978,
                ],
            ),
            (
                "eos_prev2",
                66,
                [248044, 22],
                [
                    9776701, 16308686, 28944911, 35930820, 42924235, 51479631, 61263368, 76834465,
                    86517790, 96971511, 106965507, 113174673, 123691873, 130435392, 140873175,
                    150286652,
                ],
            ),
            (
                "self_eos_does_not_cut",
                248044,
                [7, 8],
                [
                    2135899, 18849238, 20066714, 35429090, 48890484, 53849137, 62656612, 73961405,
                    87062150, 92874485, 105709955, 118454823, 125365836, 132087196, 142611925,
                    159624529,
                ],
            ),
            (
                "vocab_edge",
                248319,
                [248318, 0],
                [
                    4881280, 15480285, 28380322, 30052447, 49865016, 53309646, 60974477, 77238518,
                    83155052, 94366409, 101168899, 117826409, 129376246, 130966885, 140137455,
                    154242807,
                ],
            ),
        ];

        for (name, token, prev, expected) in cases {
            let got = token_rows(&cfg, *token, prev).unwrap();
            assert_eq!(&got[..], &expected[..], "case {}", name);
        }
    }

    #[test]
    fn batch_layout_is_token_major() {
        let cfg = qwen4_config();
        let tokens = [1000, 55];
        let prev = [2000, 1500, 11, 248044];
        let rows = batch_rows(&cfg, &tokens, &prev).unwrap();
        assert_eq!(rows.len(), 2 * cfg.n_heads());
        assert_eq!(
            &rows[..16],
            &token_rows(&cfg, 1000, &[2000, 1500]).unwrap()[..]
        );
        assert_eq!(
            &rows[16..],
            &token_rows(&cfg, 55, &[11, 248044]).unwrap()[..]
        );
    }

    #[test]
    fn config_rejects_bad_shapes() {
        let mut cfg = qwen4_config();
        cfg.ngram_size = 1;
        assert!(cfg.validate().is_err());
        cfg = qwen4_config();
        cfg.head_vocab_sizes[3] = 0;
        assert!(cfg.validate().is_err());
        cfg = qwen4_config();
        cfg.head_offsets[15] = i32::MAX as u64;
        assert!(cfg.validate().is_err());
    }

    /// A source that records which rows are read, to prove laziness.
    struct CountingSource {
        data: Vec<u8>,
        row_bytes: usize,
        rows: u64,
        reads: Mutex<Vec<u64>>,
    }

    impl CountingSource {
        fn new(data: Vec<u8>, row_bytes: usize, rows: u64) -> Self {
            Self {
                data,
                row_bytes,
                rows,
                reads: Mutex::new(Vec::new()),
            }
        }

        fn read_rows(&self) -> Vec<u64> {
            self.reads.lock().unwrap().clone()
        }
    }

    impl PleRowSource for CountingSource {
        fn rows(&self) -> u64 {
            self.rows
        }

        fn row_bytes(&self) -> usize {
            self.row_bytes
        }

        fn read_raw(&self, row: u64, out: &mut [u8]) -> Result<()> {
            assert!(row < self.rows);
            self.reads.lock().unwrap().push(row);
            let start = row as usize * self.row_bytes;
            out.copy_from_slice(&self.data[start..start + self.row_bytes]);
            Ok(())
        }
    }

    fn q4_0_row(row: u64, cols: usize) -> Vec<u8> {
        // scale 1.0, every nibble encodes (row + i) % 16 -> value -8..7.
        let mut bytes = Vec::with_capacity(cols / 32 * 18);
        for block in 0..cols / 32 {
            bytes.extend_from_slice(&0x3c00u16.to_le_bytes()); // f16 1.0
            for i in 0..16 {
                let lo = ((row as usize + block * 32 + i * 2) % 16) as u8;
                let hi = ((row as usize + block * 32 + i * 2 + 1) % 16) as u8;
                bytes.push(lo | (hi << 4));
            }
        }
        bytes
    }

    #[test]
    fn lazy_gather_reads_only_requested_rows() {
        let cfg = qwen4_config();
        let cols = cfg.head_dim; // 32 -> one Q4_0 block
        let rows = 64u64;
        let mut data = Vec::new();
        for r in 0..rows {
            data.extend_from_slice(&q4_0_row(r, cols));
        }
        let source = CountingSource::new(data, cols / 32 * 18, rows);
        let table = PleTable::new(source, GgmlType::Q4_0, cols).unwrap();

        // The hashed rows of the real model far exceed this synthetic table,
        // so gather a small in-range list and check the source saw exactly it.
        let picked: Vec<u32> = vec![3, 17, 3, 42];
        let out = table.gather(&picked).unwrap();
        // The second lookup of row 3 is served from the hot-row cache, so the
        // source sees each distinct row once (still only requested rows).
        assert_eq!(table.source.read_rows(), vec![3, 17, 42]);
        assert_eq!(table.cache_stats(), (1, 3));
        assert_eq!(out.len(), picked.len() * cols);
        assert_eq!(
            out[..cols],
            table.read_row(3).unwrap()[..],
            "gather dequantises the requested row"
        );

        // The real hash list still has one row per head and the table width.
        let indices = token_rows(&cfg, 1000, &[2000, 1500]).unwrap();
        assert_eq!(indices.len(), cfg.n_heads());
    }

    #[test]
    fn owned_source_dequantises_arbitrary_rows() {
        let cols = 32usize;
        let rows = 8u64;
        let mut data = Vec::new();
        for r in 0..rows {
            data.extend_from_slice(&q4_0_row(r, cols));
        }
        let source = OwnedRowSource::new(data, cols / 32 * 18, rows).unwrap();
        let table = PleTable::new(source, GgmlType::Q4_0, cols).unwrap();
        for r in 0..rows {
            let row = table.read_row(r).unwrap();
            assert_eq!(row.len(), cols);
            assert_eq!(row[0], ((r % 16) as f32) - 8.0);
        }
    }

    #[test]
    fn mmap_and_pread_read_requested_rows() {
        use std::io::Write;
        use std::time::{SystemTime, UNIX_EPOCH};

        let cols = 32usize;
        let rows = 8u64;
        let _row_bytes = cols / 32 * 18;
        let mut body = vec![0u8; 4]; // data_offset padding
        for r in 0..rows {
            body.extend_from_slice(&q4_0_row(r, cols));
        }
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("ferris_ple_{}_{}.bin", std::process::id(), unique));
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&body).unwrap();
        }

        let mut infos = std::collections::HashMap::new();
        infos.insert(
            "per_layer_token_embd.weight".to_string(),
            crate::model::gguf::GgufTensorInfo {
                name: "per_layer_token_embd.weight".into(),
                n_dimensions: 2,
                dimensions: vec![cols as u64, rows],
                ggml_type: GgmlType::Q4_0,
                offset: 0,
            },
        );
        let gguf = GgufFile {
            version: 3,
            tensor_count: 1,
            metadata: std::collections::HashMap::new(),
            tensor_infos: infos,
            data_offset: 4,
            alignment: 32,
            path: path.clone(),
        };

        let mmap = PleTable::mmap_gguf(&gguf, "per_layer_token_embd.weight").unwrap();
        let pread = PleTable::pread_gguf(&gguf, "per_layer_token_embd.weight").unwrap();
        let picked = [1u32, 6];
        assert_eq!(
            mmap.gather(&picked).unwrap(),
            pread.gather(&picked).unwrap()
        );
        assert_eq!(mmap.read_row(6).unwrap()[0], 6.0 - 8.0);
        assert!(mmap.read_row(rows).is_err());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rejects_unaligned_quant_row() {
        // Q4_K has 256-value blocks; a 128-wide PLE row cannot be read alone.
        assert!(quantized_row_bytes(GgmlType::Q4K, 128).is_err());
        assert_eq!(quantized_row_bytes(GgmlType::Q4_0, 128).unwrap(), 72);
    }

    #[test]
    fn config_from_synthetic_metadata() {
        use std::collections::HashMap;
        let mut metadata = HashMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            GgufValue::String("qwen4exp".into()),
        );
        metadata.insert(
            "qwen4exp.ple.layers".to_string(),
            GgufValue::Array(vec![GgufValue::UInt32(1)]),
        );
        metadata.insert("qwen4exp.ple.ngram_size".to_string(), GgufValue::UInt32(3));
        metadata.insert(
            "qwen4exp.ple.heads_per_ngram".to_string(),
            GgufValue::UInt32(8),
        );
        metadata.insert("qwen4exp.ple.conv_kernel".to_string(), GgufValue::UInt32(4));
        metadata.insert(
            "qwen4exp.ple.eos_token_id".to_string(),
            GgufValue::UInt32(248044),
        );
        metadata.insert(
            "qwen4exp.embedding_length_per_layer_input".to_string(),
            GgufValue::UInt32(128),
        );
        let cfg = qwen4_config();
        metadata.insert(
            "qwen4exp.ple.layer_multipliers".to_string(),
            GgufValue::Array(
                cfg.layer_multipliers
                    .iter()
                    .map(|&x| GgufValue::UInt64(x))
                    .collect(),
            ),
        );
        metadata.insert(
            "qwen4exp.ple.head_offsets".to_string(),
            GgufValue::Array(
                cfg.head_offsets
                    .iter()
                    .map(|&x| GgufValue::UInt64(x))
                    .collect(),
            ),
        );
        metadata.insert(
            "qwen4exp.ple.head_vocab_sizes".to_string(),
            GgufValue::Array(
                cfg.head_vocab_sizes
                    .iter()
                    .map(|&x| GgufValue::UInt64(x))
                    .collect(),
            ),
        );
        let gguf = GgufFile {
            version: 3,
            tensor_count: 0,
            metadata,
            tensor_infos: HashMap::new(),
            data_offset: 0,
            alignment: 32,
            path: PathBuf::from("/nonexistent"),
        };
        let parsed = PleConfig::from_gguf(&gguf).unwrap().unwrap();
        assert_eq!(parsed.ngram_size, 3);
        assert_eq!(parsed.n_heads(), 16);
        assert_eq!(parsed.head_dim, 128);
        assert_eq!(parsed.image_token_id, None);
        assert_eq!(parsed.layers, vec![1]);
        assert_eq!(parsed.layer_multipliers, cfg.layer_multipliers);
    }
}
