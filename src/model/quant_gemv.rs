//! Memory-mapped, quantised weight views with fused GEMV.
//!
//! A [`QuantTensor`] keeps the GGUF tensor in its native `[out, in]` row-major
//! layout and decodes one block at a time inside the dot product. No f32 copy
//! of the matrix is ever materialised, so decode reads only the quantised
//! bytes (roughly 0.56 B/weight for Q4_K) instead of 4 B/weight.
//!
//! The fused row functions mirror the block layouts in
//! [`crate::model::gguf`] exactly; correctness is checked against the
//! dequantise-then-dot reference in the unit tests below.

use std::sync::Arc;

use memmap2::Mmap;
use rayon::prelude::*;

use crate::model::gguf::{f16_to_f32, GgmlType, KVALUES_IQ4NL};
use crate::model::iq2_tables::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
use crate::model::iq3s_tables::IQ3S_GRID;

/// Opt-in per-shape matmul accounting (`FERRISRES_SHAPE_TRACE=1`).
///
/// One aggregate table is printed at process exit, keyed by
/// `(ggml_type, rows, cols, m, path)`: call count, wall time and effective
/// GMAC/s. It exists to decide which geometries belong on the row-outer
/// schedule; it is compiled in but does nothing unless the variable is set.
/// When `FERRISRES_SHAPE_TRACE_PATH` is set the same aggregates are written as
/// JSONL to that path.
mod shape_trace {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    use crate::model::gguf::GgmlType;

    type Key = (GgmlType, usize, usize, usize, &'static str);

    #[derive(Default)]
    struct Entry {
        calls: u64,
        total_ns: u128,
    }

    static TABLE: OnceLock<Option<Mutex<HashMap<Key, Entry>>>> = OnceLock::new();

    fn trace_on() -> bool {
        std::env::var("FERRISRES_SHAPE_TRACE").is_ok_and(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no" | ""
            )
        })
    }

    pub fn enabled() -> bool {
        TABLE
            .get_or_init(|| {
                if !trace_on() {
                    return None;
                }
                #[cfg(unix)]
                // SAFETY: `report` only touches process-static state and is
                // safe to run during exit. Failure to register is non-fatal.
                unsafe {
                    register_exit_report();
                }
                Some(Mutex::new(HashMap::new()))
            })
            .is_some()
    }

    #[inline]
    pub fn start() -> Option<Instant> {
        if enabled() {
            Some(Instant::now())
        } else {
            None
        }
    }

    pub fn record(
        ty: GgmlType,
        rows: usize,
        cols: usize,
        m: usize,
        path: &'static str,
        start: Option<Instant>,
    ) {
        let Some(t0) = start else { return };
        let Some(table) = TABLE.get().and_then(|t| t.as_ref()) else {
            return;
        };
        // Never let tracing poison the model: a lock failure loses a sample.
        let Ok(mut table) = table.lock() else { return };
        let entry = table.entry((ty, rows, cols, m, path)).or_default();
        entry.calls += 1;
        entry.total_ns += t0.elapsed().as_nanos();
    }

    fn report() {
        let Some(table) = TABLE.get().and_then(|t| t.as_ref()) else {
            return;
        };
        let Ok(table) = table.lock() else { return };
        let mut rows: Vec<(Key, u64, u128)> = table
            .iter()
            .map(|(&k, e)| (k, e.calls, e.total_ns))
            .collect();
        // Slowest first: the shapes worth a special rule are at the top.
        rows.sort_by(|a, b| b.2.cmp(&a.2));

        let tiling = std::env::var("FERRISRES_TILING").unwrap_or_else(|_| "auto".into());
        eprintln!(
            "shape_trace tiling={} shapes={} (type rows cols m path calls total_ms GMAC/s)",
            tiling,
            rows.len()
        );
        for ((ty, r, c, m, path), calls, ns) in &rows {
            let secs = *ns as f64 / 1e9;
            let gmacs = if secs > 0.0 {
                (*calls as f64 * *r as f64 * *c as f64 * *m as f64) / secs / 1e9
            } else {
                0.0
            };
            eprintln!(
                "{:?} {} {} {} {} {} {:.3} {:.3}",
                ty,
                r,
                c,
                m,
                path,
                calls,
                *ns as f64 / 1e6,
                gmacs
            );
        }

        if let Ok(path) = std::env::var("FERRISRES_SHAPE_TRACE_PATH") {
            use std::io::Write;
            match std::fs::File::create(&path) {
                Ok(mut f) => {
                    for ((ty, r, c, m, path), calls, ns) in &rows {
                        let secs = *ns as f64 / 1e9;
                        let gmacs = if secs > 0.0 {
                            (*calls as f64 * *r as f64 * *c as f64 * *m as f64) / secs / 1e9
                        } else {
                            0.0
                        };
                        let _ = writeln!(
                            f,
                            "{{\"type\":\"{:?}\",\"rows\":{},\"cols\":{},\"m\":{},\"path\":\"{}\",\"calls\":{},\"total_ms\":{:.3},\"gmacs\":{:.3}}}",
                            ty, r, c, m, path, calls, *ns as f64 / 1e6, gmacs
                        );
                    }
                }
                Err(e) => eprintln!("shape_trace: cannot write {}: {}", path, e),
            }
        }
    }

    #[cfg(unix)]
    unsafe fn register_exit_report() {
        extern "C" {
            fn atexit(cb: extern "C" fn()) -> i32;
        }
        extern "C" fn report_hook() {
            // A panic across the FFI boundary aborts the process; suppress it.
            let _ = std::panic::catch_unwind(report);
        }
        let _ = atexit(report_hook);
    }
}

/// Which prefill schedule `QuantTensor::matmul` uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TilingMode {
    /// Use the measured shape rule in [`should_tile`].
    Auto,
    /// Always tile long prompts and use the multi-row kernels from m >= 2.
    On,
    /// Always use the per-token `dot_row` path (the pre-tiling schedule).
    Off,
}

/// `FERRISRES_TILING=auto|on|off`; `FERRISRES_MULTIROW=0` still forces off.
fn tiling_mode() -> TilingMode {
    use std::sync::OnceLock;
    static MODE: OnceLock<TilingMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        if !env_flag("FERRISRES_MULTIROW", true) {
            return TilingMode::Off;
        }
        match std::env::var("FERRISRES_TILING") {
            Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
                "on" | "1" | "true" => TilingMode::On,
                "off" | "0" | "false" => TilingMode::Off,
                _ => TilingMode::Auto,
            },
            Err(_) => TilingMode::Auto,
        }
    })
}

/// Shape rule for `TilingMode::Auto`, derived from the 2026-12-10 gw trace.
///
/// Conditions, all measured:
///
/// 1. **Only types with a shared-decode multi-row kernel.** IQ2_XXS and the
///    K-quants decode each packed block once for the token batch. For every
///    other type (IQ2_XS, IQ2_S, F32, Bf16) `matmul_row_outer` falls through to
///    the generic row loop, which still calls `dot_row` per token: it pays the
///    row-major transpose and a worse parallel split for no decode reuse. On gw
///    at 126 tokens that path was 1.1–2.0× slower than token-outer, and at 5
///    tokens 1.2–1.9× slower.
/// 2. **Large matrices need a batch of six.** A 5-token prefill is faster on
///    the token-outer path end to end: the 35 W package loses more in the
///    phases after a row-outer burst over the dense matrices than the kernel
///    gains (5-token A/B: token-outer 1.67 s vs tiled 1.91 s, mostly MoE). From
///    56 tokens the tiles win, so large matrices require `m >= 6`. Small
///    expert/shared-expert slices (≤ 1 Mi weights) are exempt: they are a tiny
///    fraction of the burst and still gain from the shared decode at m=2–5.
/// 3. **Enough outputs per row pass.** With `rows * min(m, 8)` below 1024 the
///    rayon split and transpose dominate; Q6K 64×2048 at 126 tokens (8-token
///    tiles) measured 1.31× slower than token-outer, and m=5 at 5 tokens
///    1.36× slower.
///
/// Q8_0 is deliberately excluded: the shared-decode kernel exists, but the
/// synthetic sweep measured it neutral-to-slower at every tested shape.
fn should_tile(ty: GgmlType, rows: usize, cols: usize, m: usize) -> bool {
    let shared_decode = matches!(
        ty,
        GgmlType::IQ2xxxs | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K
    );
    if !shared_decode || m < 2 {
        return false;
    }
    // Expert and shared-expert slices are 512×2048 / 2048×512 (1 Mi weights).
    let small_matrix = rows.saturating_mul(cols) <= (1 << 20);
    if m < 6 && !small_matrix {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !(cols % 256 == 0 && has_avx2_fma()) {
            return false;
        }
        let pass = m.min(8);
        rows.saturating_mul(pass) >= 1024
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (cols, rows, m);
        false
    }
}

#[derive(Clone)]
enum Storage {
    Mmap(Arc<Mmap>),
    Owned(Arc<Vec<u8>>),
}

impl Storage {
    fn as_slice(&self) -> &[u8] {
        match self {
            Storage::Mmap(m) => m,
            Storage::Owned(v) => v,
        }
    }
}

/// A quantised matrix view in GGUF's native `[rows = out, cols = in]` layout.
#[derive(Clone)]
pub struct QuantTensor {
    storage: Storage,
    /// Absolute byte offset of the first row.
    offset: usize,
    pub ggml_type: GgmlType,
    pub rows: usize,
    pub cols: usize,
}

impl std::fmt::Debug for QuantTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuantTensor")
            .field("ggml_type", &self.ggml_type)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("offset", &self.offset)
            .finish()
    }
}

impl QuantTensor {
    /// Wrap a region of an mmap as a quantised matrix.
    pub fn from_mmap(
        map: Arc<Mmap>,
        offset: usize,
        ggml_type: GgmlType,
        rows: usize,
        cols: usize,
    ) -> Result<Self, String> {
        let t = Self {
            storage: Storage::Mmap(map),
            offset,
            ggml_type,
            rows,
            cols,
        };
        t.validate()?;
        Ok(t)
    }

    /// Wrap owned bytes (used by tests and callers that already hold a buffer).
    pub fn from_owned(
        data: Vec<u8>,
        ggml_type: GgmlType,
        rows: usize,
        cols: usize,
    ) -> Result<Self, String> {
        let t = Self {
            storage: Storage::Owned(Arc::new(data)),
            offset: 0,
            ggml_type,
            rows,
            cols,
        };
        t.validate()?;
        Ok(t)
    }

    /// Wrap owned f32 data (used when tensors are already dequantized to f32,
    /// as from [`gguf::GgufFile::load_tensor`]).
    pub fn from_owned_f32(
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<Self, String> {
        // Convert f32 data to bytes (row-major, contiguous).
        let bytes: Vec<u8> = data.iter()
            .flat_map(|&v| v.to_le_bytes())
            .collect();
        let t = Self {
            storage: Storage::Owned(Arc::new(bytes)),
            offset: 0,
            ggml_type: GgmlType::F32,
            rows,
            cols,
        };
        t.validate()?;
        Ok(t)
    }

    /// View a contiguous range of rows as an independent tensor.
    ///
    /// GGUF stacks experts along the outer dimension, so expert `e` of a
    /// `[num_experts * out, in]` tensor is `slice_rows(e * out, out)`. The
    /// returned view aliases the same storage; only the byte offset changes.
    pub fn slice_rows(&self, start_row: usize, num_rows: usize) -> Result<Self, String> {
        if num_rows == 0 || start_row.saturating_add(num_rows) > self.rows {
            return Err(format!(
                "row slice out of bounds: start={} count={} rows={}",
                start_row, num_rows, self.rows
            ));
        }
        let t = Self {
            storage: self.storage.clone(),
            offset: self.offset + start_row * self.row_bytes(),
            ggml_type: self.ggml_type,
            rows: num_rows,
            cols: self.cols,
        };
        t.validate()?;
        Ok(t)
    }

    fn validate(&self) -> Result<(), String> {
        if !self.ggml_type.supports_dequant() {
            return Err(format!(
                "unsupported GGML type {:?} for quantised mmap path",
                self.ggml_type
            ));
        }
        if self.cols == 0 || self.rows == 0 {
            return Err("quant tensor has a zero dimension".into());
        }
        let need = self.offset + self.row_bytes() * self.rows;
        if need > self.storage.as_slice().len() {
            return Err(format!(
                "quant tensor view out of bounds: need {} bytes, have {}",
                need,
                self.storage.as_slice().len()
            ));
        }
        Ok(())
    }

    /// Elements per quantisation block (1 for unquantised types).
    pub fn block_size(&self) -> usize {
        self.ggml_type.block_size().max(1)
    }

    /// Number of bytes in one output row.
    pub fn bytes_per_row(&self) -> usize {
        let bs = self.block_size();
        let n_blocks = self.cols.div_ceil(bs);
        n_blocks * self.ggml_type.bytes_per_block()
    }

    /// Contiguous raw bytes for the whole tensor, in GGUF row-major layout.
    ///
    /// Used by the GPU uploader: the block layout is copied verbatim so the
    /// shader decodes the same bytes the CPU [`Self::gemv`] path reads.
    pub fn raw_bytes(&self) -> &[u8] {
        let len = self.bytes_per_row() * self.rows;
        &self.storage.as_slice()[self.offset..self.offset + len]
    }

    /// Aliased for readability at call sites.
    fn row_bytes(&self) -> usize {
        self.bytes_per_row()
    }

    fn row_raw(&self, row: usize) -> &[u8] {
        let rb = self.row_bytes();
        let start = self.offset + row * rb;
        &self.storage.as_slice()[start..start + rb]
    }

    /// Fully dequantise this tensor to row-major f32 `[rows, cols]`.
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.rows * self.cols);
        for r in 0..self.rows {
            let mut row = vec![0.0f32; self.cols];
            self.row_f32_into(r, &mut row);
            out.extend_from_slice(&row);
        }
        out
    }

    /// Dequantise a single row into `out` (`out.len() >= cols`).
    pub fn row_f32_into(&self, row: usize, out: &mut [f32]) {
        let raw = self.row_raw(row);
        match self.ggml_type {
            GgmlType::F32 => {
                // Avoid `bytemuck::cast_slice`: the mmap offset is only
                // byte-aligned, so an f32-alignment cast can panic.
                for (o, c) in out[..self.cols].iter_mut().zip(raw.chunks_exact(4)) {
                    *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            GgmlType::F16 => {
                for (o, c) in out[..self.cols]
                    .iter_mut()
                    .zip(raw.chunks_exact(2).take(self.cols))
                {
                    *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            GgmlType::Bf16 => {
                for (o, c) in out[..self.cols]
                    .iter_mut()
                    .zip(raw.chunks_exact(2).take(self.cols))
                {
                    *o = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
                }
            }
            ty => {
                // Reuse the audited dequantiser for the whole row. The tensor
                // constructor rejects unsupported types, so this must succeed;
                // never silently substitute zeros.
                let v = crate::model::gguf::dequantize(raw, ty, self.cols)
                    .unwrap_or_else(|e| panic!("dequantize {:?} row failed: {}", ty, e));
                out[..self.cols].copy_from_slice(&v);
            }
        }
    }

    /// Fused dot of one quantised row against `x` (f32 activations).
    fn dot_row(&self, row: usize, x: &[f32]) -> f32 {
        let raw = self.row_raw(row);
        match self.ggml_type {
            GgmlType::Q4K => dot_q4_k_dispatch(raw, x, self.cols),
            GgmlType::Q6K => dot_q6_k_dispatch(raw, x, self.cols),
            GgmlType::Q5K => dot_q5_k_dispatch(raw, x, self.cols),
            GgmlType::Q8_0 => dot_q8_0(raw, x, self.cols),
            GgmlType::IQ2xxxs => dot_iq2_xxs_dispatch(raw, x, self.cols),
            GgmlType::IQ2xs => dot_iq2_xs_dispatch(raw, x, self.cols),
            GgmlType::IQ2s => dot_iq2_s_dispatch(raw, x, self.cols),
            GgmlType::IQ3xxxs => dot_iq3_xxs_dispatch(raw, x, self.cols),
            GgmlType::IQ3s => dot_iq3_s_dispatch(raw, x, self.cols),
            GgmlType::IQ4xs => dot_iq4_xs_dispatch(raw, x, self.cols),
            GgmlType::F32 => {
                let mut acc = 0.0f32;
                for (c, &xv) in raw.chunks_exact(4).zip(x.iter()).take(self.cols) {
                    acc += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * xv;
                }
                acc
            }
            GgmlType::F16 => {
                let mut acc = 0.0f32;
                for (c, &xv) in raw.chunks_exact(2).zip(x.iter()).take(self.cols) {
                    acc += f16_to_f32(u16::from_le_bytes([c[0], c[1]])) * xv;
                }
                acc
            }
            GgmlType::Bf16 => {
                let mut acc = 0.0f32;
                for (c, &xv) in raw.chunks_exact(2).zip(x.iter()).take(self.cols) {
                    let v = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
                    acc += v * xv;
                }
                acc
            }
            _ => {
                // Unknown/unsupported: fall back to the dequantiser.
                let mut tmp = vec![0.0f32; self.cols];
                self.row_f32_into(row, &mut tmp);
                dot_f32(&tmp, x, self.cols)
            }
        }
    }

    /// Can this row use the quantised-activation integer kernels?
    ///
    /// Q8_K-style activations are reused across rows and kernels, so it is
    /// profitable for every block layout with a fused integer dot: the IQ
    /// grids, the K-quants (Q4_K/Q5_K/Q6_K) and Q8_0.
    pub(crate) fn q8_supported(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            let iq = matches!(
                self.ggml_type,
                GgmlType::IQ2xxxs
                    | GgmlType::IQ2xs
                    | GgmlType::IQ2s
                    | GgmlType::IQ3xxxs
                    | GgmlType::IQ3s
                    | GgmlType::IQ4xs
            );
            let kquant = matches!(
                self.ggml_type,
                GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0
            );
            q8_enabled() && (iq || kquant) && self.cols % 256 == 0 && has_avx2_fma()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Quantise an activation vector once for one or more Q8 GEMVs.
    pub(crate) fn quantize_activations(x: &[f32]) -> Q8Activations {
        Q8Activations::quantize(x)
    }

    /// Fused quantised row dot against reused Q8 activations.
    fn dot_row_q8(&self, row: usize, act: &Q8Activations) -> f32 {
        let raw = self.row_raw(row);
        let cols = self.cols;
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2_fma() {
                // SAFETY: guarded by the feature check.
                return unsafe {
                    match self.ggml_type {
                        GgmlType::IQ2xxxs => dot_iq2_xxs_q8(raw, act, cols),
                        GgmlType::IQ2xs => dot_iq2_xs_q8(raw, act, cols),
                        GgmlType::IQ2s => dot_iq2_s_q8(raw, act, cols),
                        GgmlType::IQ3xxxs => dot_iq3_xxs_q8(raw, act, cols),
                        GgmlType::IQ3s => dot_iq3_s_q8(raw, act, cols),
                        GgmlType::IQ4xs => dot_iq4_xs_q8(raw, act, cols),
                        GgmlType::Q4K => dot_q4_k_q8(raw, act, cols),
                        GgmlType::Q5K => dot_q5_k_q8(raw, act, cols),
                        GgmlType::Q6K => dot_q6_k_q8(raw, act, cols),
                        GgmlType::Q8_0 => dot_q8_0_q8(raw, act, cols),
                        _ => unreachable!("q8_supported checked the type"),
                    }
                };
            }
        }
        // q8_supported() gates this call site, so this is unreachable on the
        // supported targets; on other targets the scalar path is used.
        unreachable!("dot_row_q8 called without AVX2 FMA support")
    }

    /// `out = W · x` for a single activation vector (decode GEMV).
    pub fn gemv_into(&self, x: &[f32], out: &mut [f32]) {
        self.gemv_rows_into(x, out, 0, self.rows);
    }

    /// `out[..n] = W[row_start .. row_start+n] · x`, used by expert slices of a
    /// stacked `[n_expert * rows, cols]` tensor.
    pub fn gemv_rows_into(&self, x: &[f32], out: &mut [f32], row_start: usize, n: usize) {
        assert!(x.len() >= self.cols, "gemv: activation too short");
        assert!(out.len() >= n, "gemv: output too short");
        assert!(row_start + n <= self.rows, "gemv: row range out of bounds");

        let cols = self.cols;
        let x = &x[..cols];
        let q8 = if self.q8_supported() {
            Some(Q8Activations::quantize(x))
        } else {
            None
        };
        let work = n.saturating_mul(cols);
        let nt = rayon::current_num_threads().max(1);
        if work >= (1 << 15) && n > 1 {
            // Chunk the output rows instead of one rayon task per row: with
            // 512-2048 rows of packed IQ weights the per-task overhead would
            // otherwise dominate the actual dot product.
            let chunk = n.div_ceil(nt * 4).max(1);
            out[..n]
                .par_chunks_mut(chunk)
                .enumerate()
                .for_each(|(ci, chunk_out)| {
                    let r0 = row_start + ci * chunk;
                    for (i, o) in chunk_out.iter_mut().enumerate() {
                        *o = match &q8 {
                            Some(act) => self.dot_row_q8(r0 + i, act),
                            None => self.dot_row(r0 + i, x),
                        };
                    }
                });
        } else {
            for (r, o) in out[..n].iter_mut().enumerate() {
                *o = match &q8 {
                    Some(act) => self.dot_row_q8(row_start + r, act),
                    None => self.dot_row(row_start + r, x),
                };
            }
        }
    }

    /// Like [`Self::gemv_rows_into`] but always single-threaded. Used when the
    /// caller already parallelises at a coarser granularity (MoE experts).
    pub fn gemv_rows_into_serial(&self, x: &[f32], out: &mut [f32], row_start: usize, n: usize) {
        assert!(x.len() >= self.cols, "gemv: activation too short");
        assert!(out.len() >= n, "gemv: output too short");
        assert!(row_start + n <= self.rows, "gemv: row range out of bounds");
        let x = &x[..self.cols];
        let q8 = if self.q8_supported() {
            Some(Q8Activations::quantize(x))
        } else {
            None
        };
        for (r, o) in out[..n].iter_mut().enumerate() {
            *o = match &q8 {
                Some(act) => self.dot_row_q8(row_start + r, act),
                None => self.dot_row(row_start + r, x),
            };
        }
    }

    /// GEMV using activation quantised once by the caller.
    ///
    /// The same `act` is valid for every row of every tensor with the same
    /// `cols`, so MoE gate/up (and all selected experts) share one
    /// quantisation pass instead of one per projection.
    pub(crate) fn gemv_rows_into_q8_serial(
        &self,
        act: &Q8Activations,
        out: &mut [f32],
        row_start: usize,
        n: usize,
    ) {
        assert!(act.q.len() >= self.cols, "q8 gemv: activation too short");
        assert!(out.len() >= n, "gemv: output too short");
        assert!(row_start + n <= self.rows, "gemv: row range out of bounds");
        assert!(
            self.q8_supported(),
            "q8 gemv requested for an unsupported tensor"
        );
        for (r, o) in out[..n].iter_mut().enumerate() {
            *o = self.dot_row_q8(row_start + r, act);
        }
    }

    /// Whole-tensor Q8 GEMV, parallelised over output rows like
    /// [`Self::gemv_rows_into`].
    pub(crate) fn gemv_into_q8(&self, act: &Q8Activations, out: &mut [f32]) {
        let n = self.rows;
        assert!(act.q.len() >= self.cols, "q8 gemv: activation too short");
        assert!(out.len() >= n, "gemv: output too short");
        assert!(
            self.q8_supported(),
            "q8 gemv requested for an unsupported tensor"
        );
        let work = n.saturating_mul(self.cols);
        let nt = rayon::current_num_threads().max(1);
        if work >= (1 << 15) && n > 1 {
            let chunk = n.div_ceil(nt * 4).max(1);
            out[..n]
                .par_chunks_mut(chunk)
                .enumerate()
                .for_each(|(ci, chunk_out)| {
                    let r0 = ci * chunk;
                    for (i, o) in chunk_out.iter_mut().enumerate() {
                        *o = self.dot_row_q8(r0 + i, act);
                    }
                });
        } else {
            self.gemv_rows_into_q8_serial(act, out, 0, n);
        }
    }

    /// `out = W · x` for a single activation vector (decode GEMV).
    pub fn gemv(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows];
        self.gemv_into(x, &mut out);
        out
    }

    /// `out[m, rows] = A[m, cols] · Wᵀ`, matching [`crate::model::model_mapper::matmul`].
    ///
    /// Prefill may use this row-parallel quantised matmul; decode uses
    /// [`Self::gemv`], which has no per-token output allocation.
    pub fn matmul(&self, a: &[f32], m: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * self.rows];
        if m == 0 {
            return out;
        }
        assert!(
            a.len() >= m * self.cols,
            "quant matmul: activation too short"
        );

        let rows = self.rows;
        let cols = self.cols;
        if m == 1 {
            // Decode: parallelise over output rows, not over the single token.
            let trace = shape_trace::start();
            self.gemv_into(a, &mut out);
            shape_trace::record(self.ggml_type, rows, cols, m, "gemv", trace);
            return out;
        }
        // Small expert batches (2-3 tokens) used to fall back to one fused dot
        // per token, but the row-outer schedule reuses the packed row even for
        // two tokens and measured slightly faster on every Qwen4 type. Only
        // decode (m == 1, handled above) keeps the plain GEMV path.
        const MULTIROW_MIN_TOKENS: usize = 2;
        let tile = m >= MULTIROW_MIN_TOKENS
            && match tiling_mode() {
                TilingMode::On => true,
                TilingMode::Off => false,
                TilingMode::Auto => should_tile(self.ggml_type, rows, cols, m),
            };
        if !tile {
            let trace = shape_trace::start();
            if self.rows.saturating_mul(self.cols).saturating_mul(m) >= (1 << 16) {
                out.par_iter_mut().enumerate().for_each(|(i, ov)| {
                    let t = i / rows;
                    let r = i % rows;
                    *ov = self.dot_row(r, &a[t * cols..(t + 1) * cols]);
                });
            } else {
                for t in 0..m {
                    let x = &a[t * cols..(t + 1) * cols];
                    for r in 0..rows {
                        out[t * rows + r] = self.dot_row(r, x);
                    }
                }
            }
            shape_trace::record(self.ggml_type, rows, cols, m, "token_outer", trace);
            return out;
        }

        // Long prompts are tiled rather than dropped back to one weight scan per
        // token. Row-outer reuse only pays while the token activations fit in
        // cache, so each pass covers at most eight rows; tiling gives both:
        // bounded activation working set and one packed-row decode per tile
        // instead of one per token.
        const MULTIROW_TILE: usize = 8;
        if m > MULTIROW_TILE {
            for t0 in (0..m).step_by(MULTIROW_TILE) {
                let t = (m - t0).min(MULTIROW_TILE);
                let out_slice = &mut out[t0 * rows..(t0 + t) * rows];
                if t == 1 {
                    // The last tile of m = 8k + 1 is a single token; the
                    // multi-row kernels are only valid for 2..=8 tokens.
                    self.gemv_into(&a[t0 * cols..(t0 + 1) * cols], out_slice);
                } else {
                    let tile = self.matmul_row_outer(&a[t0 * cols..(t0 + t) * cols], t);
                    out_slice.copy_from_slice(&tile);
                }
            }
            return out;
        }
        self.matmul_row_outer(a, m)
    }

    /// Prefill for 2–8 tokens: walk weight rows outermost so each packed row is
    /// decoded once for the whole batch.
    ///
    /// Dequantising the row into an f32 tile first loses on these block formats:
    /// the f32 dot then costs far more than the packed kernel it replaced.
    /// Reusing the packed row keeps the per-token arithmetic identical to decode
    /// (same top-1) and removes the repeated read of the weight matrix.
    fn matmul_row_outer(&self, a: &[f32], m: usize) -> Vec<f32> {
        let rows = self.rows;
        let cols = self.cols;

        // IQ2_XXS decodes a packed 32-value group (grid and sign lookups) inside
        // every token dot. Reusing that decode across the token batch is the
        // same optimisation one level down; the arithmetic stays identical.
        #[cfg(target_arch = "x86_64")]
        if self.ggml_type == GgmlType::IQ2xxxs && cols % 256 == 0 && has_avx2_fma() {
            let trace = shape_trace::start();
            let out = self.matmul_iq2_xxs_multirow(a, m);
            shape_trace::record(self.ggml_type, rows, cols, m, "iq2_multirow", trace);
            return out;
        }
        // K-quants Qwen4 uses decode the same 32-value sub-block for every
        // token; the multi-row kernels do it once per batch.
        #[cfg(target_arch = "x86_64")]
        if cols % 256 == 0 && has_avx2_fma() {
            let kernel: Option<unsafe fn(&[u8], &[*const f32], usize, &mut [f32])> =
                match self.ggml_type {
                    GgmlType::Q4K => Some(dot_q4_k_avx2_multirow),
                    GgmlType::Q5K => Some(dot_q5_k_avx2_multirow),
                    GgmlType::Q6K => Some(dot_q6_k_avx2_multirow),
                    GgmlType::Q8_0 => Some(dot_q8_0_multirow),
                    _ => None,
                };
            if let Some(kernel) = kernel {
                let trace = shape_trace::start();
                let out = self.matmul_k_quant_multirow(a, m, kernel);
                shape_trace::record(self.ggml_type, rows, cols, m, "kquant_multirow", trace);
                return out;
            }
        }
        let trace = shape_trace::start();
        let mut out = vec![0.0f32; m * rows];
        let mut row_major = vec![0.0f32; rows * m];
        let compute = |r: usize, dst: &mut [f32]| {
            for (t, d) in dst.iter_mut().enumerate() {
                *d = self.dot_row(r, &a[t * cols..(t + 1) * cols]);
            }
        };
        if rows.saturating_mul(cols).saturating_mul(m) >= (1 << 16) {
            row_major
                .par_chunks_mut(m)
                .enumerate()
                .for_each(|(r, dst)| compute(r, dst));
        } else {
            for (r, dst) in row_major.chunks_mut(m).enumerate() {
                compute(r, dst);
            }
        }
        // QuantTensor matmul is token-major: out[t, r].
        for t in 0..m {
            for r in 0..rows {
                out[t * rows + r] = row_major[r * m + t];
            }
        }
        shape_trace::record(self.ggml_type, rows, cols, m, "row_outer", trace);
        out
    }

    /// K-quant prefill path: one packed-row decode per token batch.
    ///
    /// Rows are parallelised exactly like the generic row-outer schedule. Each
    /// token's arithmetic is the same order as the single-row kernel, so the
    /// output is bit-identical to `dot_row`.
    #[cfg(target_arch = "x86_64")]
    fn matmul_k_quant_multirow(
        &self,
        a: &[f32],
        m: usize,
        kernel: unsafe fn(&[u8], &[*const f32], usize, &mut [f32]),
    ) -> Vec<f32> {
        let rows = self.rows;
        let cols = self.cols;
        debug_assert!((2..=8).contains(&m));
        let mut out = vec![0.0f32; m * rows];
        let mut row_major = vec![0.0f32; rows * m];
        let compute = |r: usize, dst: &mut [f32]| {
            let raw = self.row_raw(r);
            let mut xs = [std::ptr::null(); 8];
            for (t, p) in xs.iter_mut().enumerate().take(m) {
                // SAFETY: t < m and the caller asserted a.len() >= m * cols.
                *p = unsafe { a.as_ptr().add(t * cols) };
            }
            // SAFETY: the caller checked AVX2/FMA and cols % 256 == 0, m <= 8.
            unsafe { kernel(raw, &xs[..m], cols, dst) };
        };
        if rows.saturating_mul(cols).saturating_mul(m) >= (1 << 16) {
            row_major
                .par_chunks_mut(m)
                .enumerate()
                .for_each(|(r, dst)| compute(r, dst));
        } else {
            for (r, dst) in row_major.chunks_mut(m).enumerate() {
                compute(r, dst);
            }
        }
        for t in 0..m {
            for r in 0..rows {
                out[t * rows + r] = row_major[r * m + t];
            }
        }
        out
    }

    /// IQ2_XXS prefill path: one packed-row decode per token batch.
    ///
    /// Rows are parallelised exactly like the generic row-outer schedule, and
    /// each token's dot uses the same accumulation order as the single-row
    /// kernel, so this is bit-identical to `dot_row` and keeps top-1 parity.
    #[cfg(target_arch = "x86_64")]
    fn matmul_iq2_xxs_multirow(&self, a: &[f32], m: usize) -> Vec<f32> {
        let rows = self.rows;
        let cols = self.cols;
        debug_assert!((2..=8).contains(&m));
        let mut out = vec![0.0f32; m * rows];
        let mut row_major = vec![0.0f32; rows * m];
        let compute = |r: usize, dst: &mut [f32]| {
            let raw = self.row_raw(r);
            let mut xs = [std::ptr::null(); 8];
            for (t, p) in xs.iter_mut().enumerate().take(m) {
                // SAFETY: t < m and the caller asserted a.len() >= m * cols.
                *p = unsafe { a.as_ptr().add(t * cols) };
            }
            // SAFETY: AVX2/FMA was checked by the caller, cols is a multiple of
            // 256, and m <= 8. Each pointer is valid for `cols` f32 values.
            unsafe { dot_iq2_xxs_avx2_multirow(raw, &xs[..m], cols, dst) };
        };
        if rows.saturating_mul(cols).saturating_mul(m) >= (1 << 16) {
            row_major
                .par_chunks_mut(m)
                .enumerate()
                .for_each(|(r, dst)| compute(r, dst));
        } else {
            for (r, dst) in row_major.chunks_mut(m).enumerate() {
                compute(r, dst);
            }
        }
        for t in 0..m {
            for r in 0..rows {
                out[t * rows + r] = row_major[r * m + t];
            }
        }
        out
    }
}

#[inline]
fn dot_f32(vals: &[f32], x: &[f32], n: usize) -> f32 {
    let mut acc = 0.0f32;
    for (&v, &xv) in vals.iter().zip(x.iter()).take(n) {
        acc += v * xv;
    }
    acc
}

#[inline]
fn f16_at(raw: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]))
}

/// `get_scale_min_k4` from llama.cpp: unpack one 6-bit scale/min pair.
#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

/// Fused Q4_K row dot. Layout: d(2) dmin(2) scales(12) qs(128).
fn dot_q4_k(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    const BS: usize = 256;
    if cols % BS != 0 {
        return dot_via_dequant(raw, x, cols, GgmlType::Q4K);
    }
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 144;
        let d = f16_at(raw, bs);
        let dmin = f16_at(raw, bs + 2);
        let scales = &raw[bs + 4..bs + 16];
        let qs = &raw[bs + 16..bs + 144];
        let xb = &x[b * BS..(b + 1) * BS];

        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * g, scales);
            let (sc2, m2) = get_scale_min_k4(2 * g + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let qb = g * 32;
            let x0 = &xb[g * 64..g * 64 + 32];
            let x1 = &xb[g * 64 + 32..g * 64 + 64];
            let mut s1 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut sx2 = 0.0f32;
            for l in 0..32 {
                let q = qs[qb + l];
                let xv0 = x0[l];
                let xv1 = x1[l];
                s1 += (q & 0x0F) as f32 * xv0;
                sx1 += xv0;
                s2 += (q >> 4) as f32 * xv1;
                sx2 += xv1;
            }
            sum += d1 * s1 - min1 * sx1 + d2 * s2 - min2 * sx2;
        }
    }
    sum
}

/// Fused Q5_K row dot. Layout: d(2) dmin(2) scales(12) qh(32) qs(128).
fn dot_q5_k(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    const BS: usize = 256;
    if cols % BS != 0 {
        return dot_via_dequant(raw, x, cols, GgmlType::Q5K);
    }
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 144 + b * 32; // 176 bytes per block
        let d = f16_at(raw, bs);
        let dmin = f16_at(raw, bs + 2);
        let scales = &raw[bs + 4..bs + 16];
        // qh is a fixed 32-byte window re-read for every 64-element group; only
        // the masks advance (see gguf::dequantize_q5_k).
        let qh = &raw[bs + 16..bs + 48];
        let qs = &raw[bs + 48..bs + 176];
        let xb = &x[b * BS..(b + 1) * BS];

        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * g, scales);
            let (sc2, m2) = get_scale_min_k4(2 * g + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let u1 = 1u8 << (2 * g);
            let u2 = 2u8 << (2 * g);
            let qb = g * 32;
            let x0 = &xb[g * 64..g * 64 + 32];
            let x1 = &xb[g * 64 + 32..g * 64 + 64];
            let mut s1 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut sx2 = 0.0f32;
            for l in 0..32 {
                let q = qs[qb + l];
                let hv = qh[l];
                let lo0 = (q & 0x0F) + if hv & u1 != 0 { 16 } else { 0 };
                let lo1 = (q >> 4) + if hv & u2 != 0 { 16 } else { 0 };
                let xv0 = x0[l];
                let xv1 = x1[l];
                s1 += lo0 as f32 * xv0;
                sx1 += xv0;
                s2 += lo1 as f32 * xv1;
                sx2 += xv1;
            }
            sum += d1 * s1 - min1 * sx1 + d2 * s2 - min2 * sx2;
        }
    }
    sum
}

/// Fused Q6_K row dot. Layout: ql(128) qh(64) scales(16) d(2).
fn dot_q6_k(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    const BS: usize = 256;
    if cols % BS != 0 {
        return dot_via_dequant(raw, x, cols, GgmlType::Q6K);
    }
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 210;
        let d = f16_at(raw, bs + 208);
        let xb = &x[b * BS..(b + 1) * BS];

        for g in 0..2 {
            let ql = &raw[bs + g * 64..bs + g * 64 + 64];
            let qh = &raw[bs + 128 + g * 32..bs + 128 + g * 32 + 32];
            let sc = &raw[bs + 192 + g * 8..bs + 192 + g * 8 + 8];
            let y = g * 128;
            let mut block_sum = 0.0f32;
            for l in 0..32 {
                let is_idx = l / 16;
                let q1 = (((ql[l] & 0x0F) as i32) | (((qh[l] & 3) as i32) << 4)) - 32;
                let q2 = (((ql[l + 32] & 0x0F) as i32) | ((((qh[l] >> 2) & 3) as i32) << 4)) - 32;
                let q3 = (((ql[l] >> 4) as i32) | ((((qh[l] >> 4) & 3) as i32) << 4)) - 32;
                let q4 = (((ql[l + 32] >> 4) as i32) | ((((qh[l] >> 6) & 3) as i32) << 4)) - 32;

                let s1 = (sc[is_idx] as i8) as f32;
                let s2 = (sc[is_idx + 2] as i8) as f32;
                let s3 = (sc[is_idx + 4] as i8) as f32;
                let s4 = (sc[is_idx + 6] as i8) as f32;

                block_sum += s1 * q1 as f32 * xb[y + l]
                    + s2 * q2 as f32 * xb[y + l + 32]
                    + s3 * q3 as f32 * xb[y + l + 64]
                    + s4 * q4 as f32 * xb[y + l + 96];
            }
            sum += d * block_sum;
        }
    }
    sum
}

/// Fused Q8_0 row dot. Layout: f16 scale + 32 i8 values.
fn dot_q8_0(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    const BS: usize = 32;
    if cols % BS != 0 {
        return dot_via_dequant(raw, x, cols, GgmlType::Q8_0);
    }
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 34;
        let d = f16_at(raw, bs);
        let qs = &raw[bs + 2..bs + 34];
        let xb = &x[b * BS..(b + 1) * BS];
        let mut s = 0.0f32;
        for l in 0..32 {
            s += qs[l] as i8 as f32 * xb[l];
        }
        sum += d * s;
    }
    sum
}

// ---------------------------------------------------------------------------
// IQ2 / IQ3 fused row dots
// ---------------------------------------------------------------------------
//
// These consume the packed super-block directly: one 256-value block is
// expanded eight values at a time, multiplied by the matching activation
// slice and reduced into the row accumulator. No f32 row is ever created, so
// the two per-row allocations of the old `dequantize` fallback disappear.

/// Accumulate `grid`-byte values with per-lane signs and the activation span
/// `xb` into `acc`. Shared by the scalar IQ kernels.
#[inline]
fn iq2_group_scalar(grid: u64, signs: u8, xb: &[f32], acc: &mut f32) {
    let g = grid.to_le_bytes();
    for j in 0..8 {
        let v = g[j] as f32;
        let sign = if signs & KMASK_IQ2XS[j] != 0 { -v } else { v };
        *acc += sign * xb[j];
    }
}

/// Fused IQ2_XXS row dot. Layout: d(2) + qs[32](64).
fn dot_iq2_xxs(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    const BS: usize = 256;
    if cols % BS != 0 {
        return dot_via_dequant(raw, x, cols, GgmlType::IQ2xxxs);
    }
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 66;
        let d = f16_at(raw, bs);
        let xb = &x[b * BS..(b + 1) * BS];
        for ib32 in 0..8 {
            let qs = bs + 2 + 8 * ib32;
            let aux0 = u32::from_le_bytes([raw[qs], raw[qs + 1], raw[qs + 2], raw[qs + 3]]);
            let aux1 = u32::from_le_bytes([raw[qs + 4], raw[qs + 5], raw[qs + 6], raw[qs + 7]]);
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            let aux8 = aux0.to_le_bytes();
            let xg = &xb[ib32 * 32..ib32 * 32 + 32];
            let mut acc = 0.0f32;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[aux8[l] as usize];
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                iq2_group_scalar(grid, signs, &xg[l * 8..l * 8 + 8], &mut acc);
            }
            sum += db * acc;
        }
    }
    sum
}

/// Fused IQ2_XS row dot. Layout: d(2) + qs[32 u16](64) + scales[8].
fn dot_iq2_xs(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    const BS: usize = 256;
    if cols % BS != 0 {
        return dot_via_dequant(raw, x, cols, GgmlType::IQ2xs);
    }
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 74;
        let d = f16_at(raw, bs);
        let scales = bs + 2 + 64;
        let xb = &x[b * BS..(b + 1) * BS];
        for ib32 in 0..8 {
            let sc = raw[scales + ib32];
            let db = [
                d * (0.5 + (sc & 0x0F) as f32) * 0.25,
                d * (0.5 + (sc >> 4) as f32) * 0.25,
            ];
            let xg = &xb[ib32 * 32..ib32 * 32 + 32];
            let mut acc = [0.0f32; 2];
            for l in 0..4 {
                let qoff = bs + 2 + 2 * (4 * ib32 + l);
                let q = u16::from_le_bytes([raw[qoff], raw[qoff + 1]]);
                let grid = IQ2XS_GRID[(q & 511) as usize];
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                iq2_group_scalar(grid, signs, &xg[l * 8..l * 8 + 8], &mut acc[l / 2]);
            }
            sum += db[0] * acc[0] + db[1] * acc[1];
        }
    }
    sum
}

/// Fused IQ2_S row dot. Layout: d(2) + qs[32] + signs[32] + qh[8] + scales[8].
fn dot_iq2_s(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    const BS: usize = 256;
    if cols % BS != 0 {
        return dot_via_dequant(raw, x, cols, GgmlType::IQ2s);
    }
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 82;
        let d = f16_at(raw, bs);
        let qs = bs + 2;
        let signs = bs + 34;
        let qh = bs + 66;
        let scales = bs + 74;
        let xb = &x[b * BS..(b + 1) * BS];
        for ib32 in 0..8 {
            let sc = raw[scales + ib32];
            let db = [
                d * (0.5 + (sc & 0x0F) as f32) * 0.25,
                d * (0.5 + (sc >> 4) as f32) * 0.25,
            ];
            let xg = &xb[ib32 * 32..ib32 * 32 + 32];
            let qhb = raw[qh + ib32] as u32;
            let mut acc = [0.0f32; 2];
            for l in 0..4 {
                let low = raw[qs + 4 * ib32 + l] as u32;
                let high = (qhb << (8 - 2 * l)) & 0x300;
                let grid = IQ2S_GRID[(low | high) as usize];
                let sign_mask = raw[signs + 4 * ib32 + l];
                iq2_group_scalar(grid, sign_mask, &xg[l * 8..l * 8 + 8], &mut acc[l / 2]);
            }
            sum += db[0] * acc[0] + db[1] * acc[1];
        }
    }
    sum
}

/// Fused IQ3_XXS row dot. Layout: d(2) + qs[64] + aux[8 u32](32).
fn dot_iq3_xxs(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    use crate::model::gguf::IQ3XXS_GRID;
    const BS: usize = 256;
    if cols % BS != 0 {
        return dot_via_dequant(raw, x, cols, GgmlType::IQ3xxxs);
    }
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 98;
        let d = f16_at(raw, bs);
        let qs = bs + 2;
        let aux_base = qs + 64;
        let xb = &x[b * BS..(b + 1) * BS];
        for ib32 in 0..8 {
            let ss = aux_base + 4 * ib32;
            let aux = u32::from_le_bytes([raw[ss], raw[ss + 1], raw[ss + 2], raw[ss + 3]]);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            let xg = &xb[ib32 * 32..ib32 * 32 + 32];
            let mut acc = 0.0f32;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[raw[qs + 8 * ib32 + 2 * l] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[raw[qs + 8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
                let y = l * 8;
                for j in 0..4 {
                    let s1 = if signs & KMASK_IQ2XS[j] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    let s2 = if signs & KMASK_IQ2XS[j + 4] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    acc += db * g1[j] as f32 * s1 * xg[y + j];
                    acc += db * g2[j] as f32 * s2 * xg[y + j + 4];
                }
            }
            sum += acc;
        }
    }
    sum
}

/// Fused IQ3_S row dot. Layout: d(2) + qs[64] + qh[8] + signs[32] + scales[4].
///
/// Mirrors [`crate::model::gguf`]'s `dequantize_iq3_s`: eight 32-value groups
/// per super-block, each with its own sub-block scale and sign mask. The packed
/// 9-bit grid indices are resolved on the fly and multiplied into the matching
/// activation slice; no f32 row is materialised.
fn dot_iq3_s(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    const BS: usize = 256;
    if cols % BS != 0 {
        return dot_via_dequant(raw, x, cols, GgmlType::IQ3s);
    }
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 110;
        let d = f16_at(raw, bs);
        let qs = bs + 2;
        let qh = qs + 64;
        let signs = qh + 8;
        let scales = signs + 32;
        let xb = &x[b * BS..(b + 1) * BS];
        for pair in 0..4 {
            let sc = raw[scales + pair];
            let db1 = d * (1.0 + 2.0 * (sc & 0x0F) as f32);
            let db2 = d * (1.0 + 2.0 * (sc >> 4) as f32);
            for half in 0..2 {
                let db = if half == 0 { db1 } else { db2 };
                let qhb = raw[qh + pair * 2 + half] as u32;
                let qsb = qs + pair * 16 + half * 8;
                let sgb = signs + pair * 8 + half * 4;
                let yb = pair * 64 + half * 32;
                let mut acc = 0.0f32;
                for l in 0..4 {
                    let idx1 =
                        (raw[qsb + 2 * l] as usize) | (((qhb << (8 - 2 * l)) & 256) as usize);
                    let idx2 =
                        (raw[qsb + 2 * l + 1] as usize) | (((qhb << (7 - 2 * l)) & 256) as usize);
                    let grid = IQ3S_GRID[idx1] as u64 | ((IQ3S_GRID[idx2] as u64) << 32);
                    let sign = raw[sgb + l];
                    iq2_group_scalar(grid, sign, &xb[yb + 8 * l..yb + 8 * l + 8], &mut acc);
                }
                sum += db * acc;
            }
        }
    }
    sum
}

/// Fused IQ4_XS row dot. Layout: d(2) + scales_h(2) + scales_l[4] + qs[128].
///
/// Mirrors [`crate::model::gguf`]'s `dequantize_iq4_xs`: eight 32-value
/// sub-blocks, each with a 6-bit signed scale and 4-bit non-linear values.
fn dot_iq4_xs(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    const BS: usize = 256;
    if cols % BS != 0 {
        return dot_via_dequant(raw, x, cols, GgmlType::IQ4xs);
    }
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 136;
        let d = f16_at(raw, bs);
        let scales_h = u16::from_le_bytes([raw[bs + 2], raw[bs + 3]]);
        let scales_l = bs + 4;
        let qs = bs + 8;
        let xb = &x[b * BS..(b + 1) * BS];
        for ib in 0..8 {
            let low = (raw[scales_l + ib / 2] >> (4 * (ib % 2))) & 0x0F;
            let high = ((scales_h >> (2 * ib)) & 3) as u8;
            let ls = (low | (high << 4)) as i32;
            let dl = d * (ls - 32) as f32;
            let qsb = qs + ib * 16;
            let xg = &xb[ib * 32..ib * 32 + 32];
            let mut acc = 0.0f32;
            for j in 0..16 {
                let byte = raw[qsb + j];
                acc += KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32 * xg[j];
                acc += KVALUES_IQ4NL[(byte >> 4) as usize] as f32 * xg[16 + j];
            }
            sum += dl * acc;
        }
    }
    sum
}

// ---------------------------------------------------------------------------
// Q8 activation quantisation (IQ / integer kernels)
// ---------------------------------------------------------------------------
//
// The IQ grid values are small non-negative bytes and the sign is a bit mask,
// so the product is an unsigned-byte × signed-byte dot. Quantising the
// activation vector to i8 once per GEMV lets the AVX2 kernels use
// `vpmaddubsw`/`vpmaddwd`, which do four 8-bit multiply-accumulates per lane
// instead of two f32 FMAs. This mirrors the reference's Q8_K activation path.

/// An activation vector quantised to symmetric i8 in 32-value blocks.
///
/// This mirrors llama.cpp's Q8_K activation layout: one shared quantised
/// vector plus per-block scales, reused by every weight row. The integer
/// kernels consume `q` directly; `s` carries the per-32 sum used by the
/// min-correction in Q4_K/Q5_K so it does not have to be re-reduced.
pub(crate) struct Q8Activations {
    q: Vec<i8>,
    /// Per-32-block scale (`max_abs / 127`); zero blocks stay zero.
    d: Vec<f32>,
    /// Per-32-block integer sum of `q` (`Σ round(x / d)`).
    s: Vec<i32>,
}

impl Q8Activations {
    fn quantize(x: &[f32]) -> Self {
        let n = x.len();
        let nb = n.div_ceil(32);
        let mut q = vec![0i8; nb * 32];
        let mut d = vec![0.0f32; nb];
        let mut s = vec![0i32; nb];
        for b in 0..nb {
            let start = b * 32;
            let end = (start + 32).min(n);
            let mut amax = 0.0f32;
            for &v in &x[start..end] {
                amax = amax.max(v.abs());
            }
            if amax == 0.0 {
                continue;
            }
            let scale = amax / 127.0;
            let inv = 1.0 / scale;
            d[b] = scale;
            let mut ssum = 0i32;
            for (i, &v) in x[start..end].iter().enumerate() {
                let qi = (v * inv).round().clamp(-127.0, 127.0) as i8;
                q[start + i] = qi;
                ssum += qi as i32;
            }
            s[b] = ssum;
        }
        Self { q, d, s }
    }
}

/// Per-sign-mask sign lanes: `-1` where the grid lane is negative, `+1`
/// otherwise. Fed to `vpsignb` to negate the quantised activation lanes.
#[cfg(target_arch = "x86_64")]
fn sign_bytes_table() -> &'static [u64; 256] {
    use std::sync::OnceLock;
    static T: OnceLock<Box<[u64; 256]>> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = Box::new([0u64; 256]);
        for (s, out) in t.iter_mut().enumerate() {
            let mut bytes = [1u8; 8];
            for (j, b) in bytes.iter_mut().enumerate() {
                if s & (1 << j) != 0 {
                    *b = 0xFF;
                }
            }
            *out = u64::from_le_bytes(bytes);
        }
        t
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn hsum128_epi32(v: std::arch::x86_64::__m128i) -> i32 {
    use std::arch::x86_64::*;
    let s = _mm_hadd_epi32(v, v);
    let s = _mm_hadd_epi32(s, s);
    _mm_cvtsi128_si32(s)
}

// ---------------------------------------------------------------------------
// AVX2 kernels (x86_64)
// ---------------------------------------------------------------------------
//
// The scalar kernels above are the reference. On x86_64 we dispatch to these
// 8-wide FMA variants, which cut the decode cost roughly in half on the
// Haswell-era CPUs this target runs on. They dequantise inside the dot, just
// like the scalar code, but keep the activations untouched in f32.

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    _mm_cvtss_f32(s)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_k_avx2(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    const BS: usize = 256;
    let nblocks = cols / BS;
    let mask = _mm256_set1_epi32(0x0F);
    let mut acc = _mm256_setzero_ps();
    for b in 0..nblocks {
        let bs = b * 144;
        let d = f16_at(raw, bs);
        let dmin = f16_at(raw, bs + 2);
        let scales = &raw[bs + 4..bs + 16];
        let qs = &raw[bs + 16..bs + 144];
        let xb = &x[b * BS..(b + 1) * BS];
        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * g, scales);
            let (sc2, m2) = get_scale_min_k4(2 * g + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;
            let qb = g * 32;
            let x0 = xb.as_ptr().add(g * 64);
            let x1 = xb.as_ptr().add(g * 64 + 32);
            let mut s1 = _mm256_setzero_ps();
            let mut sx1 = _mm256_setzero_ps();
            let mut s2 = _mm256_setzero_ps();
            let mut sx2 = _mm256_setzero_ps();
            for c in 0..4 {
                let bytes = _mm_loadl_epi64(qs.as_ptr().add(qb + c * 8) as *const __m128i);
                let q = _mm256_cvtepu8_epi32(bytes);
                let lo = _mm256_cvtepi32_ps(_mm256_and_si256(q, mask));
                let hi = _mm256_cvtepi32_ps(_mm256_srli_epi32(q, 4));
                let xv0 = _mm256_loadu_ps(x0.add(c * 8));
                let xv1 = _mm256_loadu_ps(x1.add(c * 8));
                s1 = _mm256_fmadd_ps(lo, xv0, s1);
                sx1 = _mm256_add_ps(sx1, xv0);
                s2 = _mm256_fmadd_ps(hi, xv1, s2);
                sx2 = _mm256_add_ps(sx2, xv1);
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d1), s1, acc);
            acc = _mm256_fnmadd_ps(_mm256_set1_ps(min1), sx1, acc);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d2), s2, acc);
            acc = _mm256_fnmadd_ps(_mm256_set1_ps(min2), sx2, acc);
        }
    }
    hsum256(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q6_k_avx2(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    const BS: usize = 256;
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    let mask = _mm256_set1_epi32(0x0F);
    let mask3 = _mm256_set1_epi32(3);
    let sub32 = _mm256_set1_epi32(32);
    for b in 0..nblocks {
        let bs = b * 210;
        let d = f16_at(raw, bs + 208);
        let xb = x.as_ptr().add(b * BS);
        for g in 0..2 {
            let ql = raw.as_ptr().add(bs + g * 64);
            let qh = raw.as_ptr().add(bs + 128 + g * 32);
            let sc = &raw[bs + 192 + g * 8..bs + 192 + g * 8 + 8];
            let y = g * 128;
            let mut acc = _mm256_setzero_ps();
            // Four 8-lane chunks. Each chunk keeps one scale index (l/16).
            for i in 0..4 {
                let l = i * 8;
                let idx = i / 2;
                let l0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ql.add(l) as *const __m128i));
                let l1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ql.add(l + 32) as *const __m128i));
                let h = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qh.add(l) as *const __m128i));
                let q1 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(l0, mask),
                        _mm256_slli_epi32(_mm256_and_si256(h, mask3), 4),
                    ),
                    sub32,
                );
                let q2 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(l1, mask),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 2), mask3), 4),
                    ),
                    sub32,
                );
                let q3 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi32(l0, 4), mask),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 4), mask3), 4),
                    ),
                    sub32,
                );
                let q4 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi32(l1, 4), mask),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 6), mask3), 4),
                    ),
                    sub32,
                );
                let s1 = _mm256_set1_ps((sc[idx] as i8) as f32);
                let s2 = _mm256_set1_ps((sc[idx + 2] as i8) as f32);
                let s3 = _mm256_set1_ps((sc[idx + 4] as i8) as f32);
                let s4 = _mm256_set1_ps((sc[idx + 6] as i8) as f32);
                let xp = xb.add(y + l);
                acc = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q1), s1),
                    _mm256_loadu_ps(xp),
                    acc,
                );
                acc = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q2), s2),
                    _mm256_loadu_ps(xp.add(32)),
                    acc,
                );
                acc = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q3), s3),
                    _mm256_loadu_ps(xp.add(64)),
                    acc,
                );
                acc = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q4), s4),
                    _mm256_loadu_ps(xp.add(96)),
                    acc,
                );
            }
            sum += d * hsum256(acc);
        }
    }
    sum
}

/// Pre-expanded sign masks: lane `j` is `0x8000_0000` when the sign bit is set.
/// A 4 KiB table beats the five vector ops needed to synthesise the mask.
#[cfg(target_arch = "x86_64")]
fn sign_mask_table() -> &'static [[i32; 8]; 256] {
    use std::sync::OnceLock;
    static T: OnceLock<Box<[[i32; 8]; 256]>> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = Box::new([[0i32; 8]; 256]);
        for (s, row) in t.iter_mut().enumerate() {
            for (j, lane) in row.iter_mut().enumerate() {
                if s & (1 << j) != 0 {
                    *lane = i32::MIN;
                }
            }
        }
        t
    })
}

/// Expand one 8-value grid entry into eight signed f32 lanes.
///
/// Split out of [`iq_group_avx2`] so a multi-row kernel can expand a weight
/// group once and reuse it for several token activations.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn iq_grid_avx2(grid: u64, sign_mask: *const i32) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let g = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(grid as i64));
    let gf = _mm256_cvtepi32_ps(g);
    let sm = _mm256_loadu_si256(sign_mask as *const __m256i);
    _mm256_xor_ps(gf, _mm256_castsi256_ps(sm))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn iq_group_avx2(
    grid: u64,
    sign_mask: *const i32,
    xp: *const f32,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let signed = iq_grid_avx2(grid, sign_mask);
    _mm256_mul_ps(signed, _mm256_loadu_ps(xp))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_xxs_avx2(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    const BS: usize = 256;
    let nblocks = cols / BS;
    let stable = sign_mask_table();
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 66;
        let d = f16_at(raw, bs);
        let xb = x.as_ptr().add(b * BS);
        for ib32 in 0..8 {
            let qs = bs + 2 + 8 * ib32;
            let aux0 = u32::from_le_bytes([raw[qs], raw[qs + 1], raw[qs + 2], raw[qs + 3]]);
            let aux1 = u32::from_le_bytes([raw[qs + 4], raw[qs + 5], raw[qs + 6], raw[qs + 7]]);
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            let aux8 = aux0.to_le_bytes();
            let xp = xb.add(ib32 * 32);
            let mut acc = _mm256_setzero_ps();
            for l in 0..4 {
                let grid = IQ2XXS_GRID[aux8[l] as usize];
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                acc = _mm256_add_ps(
                    acc,
                    iq_group_avx2(grid, stable[signs as usize].as_ptr(), xp.add(l * 8)),
                );
            }
            sum += db * hsum256(acc);
        }
    }
    sum
}

/// Multi-row IQ2_XXS dot: expand each weight group once, then run the same
/// per-token accumulation for every activation row.
///
/// The weight is packed, so decoding a 32-value group (two `aux` words, four
/// grid lookups and four sign lookups) is repeated for every token on the
/// single-row path. Prefill usually calls this kernel with 2–8 tokens of the
/// same matrix, so sharing the decode removes that repetition without changing
/// any token's arithmetic: each `acc` still adds `signed * x` in the same
/// order as [`dot_iq2_xxs_avx2`].
///
/// `out[t]` is the dot for `xs[t]`; the caller zeroes `out` first.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_xxs_avx2_multirow(raw: &[u8], xs: &[*const f32], cols: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    const BS: usize = 256;
    const MAX_ROWS: usize = 8;
    let m = xs.len();
    assert!(m <= MAX_ROWS, "multi-row IQ2_XXS supports at most 8 rows");
    assert!(out.len() >= m, "multi-row IQ2_XXS output too short");
    let nblocks = cols / BS;
    let stable = sign_mask_table();
    let mut totals = [0.0f32; MAX_ROWS];
    for b in 0..nblocks {
        let bs = b * 66;
        let d = f16_at(raw, bs);
        for ib32 in 0..8 {
            let qs = bs + 2 + 8 * ib32;
            let aux0 = u32::from_le_bytes([raw[qs], raw[qs + 1], raw[qs + 2], raw[qs + 3]]);
            let aux1 = u32::from_le_bytes([raw[qs + 4], raw[qs + 5], raw[qs + 6], raw[qs + 7]]);
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            let aux8 = aux0.to_le_bytes();
            // Expand the four 8-value grids once for the whole token batch.
            // The sign/sign-mask tables are random-access loads and the
            // expand is three vector ops, so repeating it per token was most
            // of the remaining per-token cost after the table decode was
            // hoisted.
            let mut groups = [_mm256_setzero_ps(); 4];
            for (l, group) in groups.iter_mut().enumerate() {
                let grid = IQ2XXS_GRID[aux8[l] as usize];
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                *group = iq_grid_avx2(grid, stable[signs as usize].as_ptr());
            }
            for (t, &xp) in xs.iter().enumerate() {
                let mut acc = _mm256_setzero_ps();
                for (l, &group) in groups.iter().enumerate() {
                    // Same mul-then-add as iq_group_avx2, with the signed
                    // grid computed once above. FP contraction is the same on
                    // both paths, so the result stays bit-identical.
                    acc = _mm256_add_ps(
                        acc,
                        _mm256_mul_ps(group, _mm256_loadu_ps(xp.add(b * BS + ib32 * 32 + l * 8))),
                    );
                }
                totals[t] += db * hsum256(acc);
            }
        }
    }
    out[..m].copy_from_slice(&totals[..m]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_xs_avx2(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    const BS: usize = 256;
    let nblocks = cols / BS;
    let stable = sign_mask_table();
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 74;
        let d = f16_at(raw, bs);
        let scales = bs + 2 + 64;
        let xb = x.as_ptr().add(b * BS);
        for ib32 in 0..8 {
            let sc = raw[scales + ib32];
            let db = [
                d * (0.5 + (sc & 0x0F) as f32) * 0.25,
                d * (0.5 + (sc >> 4) as f32) * 0.25,
            ];
            let xp = xb.add(ib32 * 32);
            let mut acc = [_mm256_setzero_ps(); 2];
            for l in 0..4 {
                let qoff = bs + 2 + 2 * (4 * ib32 + l);
                let q = u16::from_le_bytes([raw[qoff], raw[qoff + 1]]);
                let grid = IQ2XS_GRID[(q & 511) as usize];
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                let v = iq_group_avx2(grid, stable[signs as usize].as_ptr(), xp.add(l * 8));
                acc[l / 2] = _mm256_add_ps(acc[l / 2], v);
            }
            sum += db[0] * hsum256(acc[0]) + db[1] * hsum256(acc[1]);
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_s_avx2(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    const BS: usize = 256;
    let nblocks = cols / BS;
    let stable = sign_mask_table();
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 82;
        let d = f16_at(raw, bs);
        let qs = bs + 2;
        let signs_off = bs + 34;
        let qh = bs + 66;
        let scales = bs + 74;
        let xb = x.as_ptr().add(b * BS);
        for ib32 in 0..8 {
            let sc = raw[scales + ib32];
            let db = [
                d * (0.5 + (sc & 0x0F) as f32) * 0.25,
                d * (0.5 + (sc >> 4) as f32) * 0.25,
            ];
            let xp = xb.add(ib32 * 32);
            let qhb = raw[qh + ib32] as u32;
            let mut acc = [_mm256_setzero_ps(); 2];
            for l in 0..4 {
                let low = raw[qs + 4 * ib32 + l] as u32;
                let high = (qhb << (8 - 2 * l)) & 0x300;
                let grid = IQ2S_GRID[(low | high) as usize];
                let sign_mask = raw[signs_off + 4 * ib32 + l];
                let v = iq_group_avx2(grid, stable[sign_mask as usize].as_ptr(), xp.add(l * 8));
                acc[l / 2] = _mm256_add_ps(acc[l / 2], v);
            }
            sum += db[0] * hsum256(acc[0]) + db[1] * hsum256(acc[1]);
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq3_xxs_avx2(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    use crate::model::gguf::IQ3XXS_GRID;
    use std::arch::x86_64::*;
    const BS: usize = 256;
    let nblocks = cols / BS;
    let stable = sign_mask_table();
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 98;
        let d = f16_at(raw, bs);
        let qs = bs + 2;
        let aux_base = qs + 64;
        let xb = x.as_ptr().add(b * BS);
        for ib32 in 0..8 {
            let ss = aux_base + 4 * ib32;
            let aux = u32::from_le_bytes([raw[ss], raw[ss + 1], raw[ss + 2], raw[ss + 3]]);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            let xp = xb.add(ib32 * 32);
            let mut acc = _mm256_setzero_ps();
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[raw[qs + 8 * ib32 + 2 * l] as usize] as u64;
                let g2 = IQ3XXS_GRID[raw[qs + 8 * ib32 + 2 * l + 1] as usize] as u64;
                let grid = g1 | (g2 << 32);
                acc = _mm256_add_ps(
                    acc,
                    iq_group_avx2(grid, stable[signs as usize].as_ptr(), xp.add(l * 8)),
                );
            }
            sum += db * hsum256(acc);
        }
    }
    sum
}

/// One 32-value IQ block against quantised activations. `grids` holds the
/// four 8-byte grid entries, `signs` the matching sign masks; returns the
/// integer partial sums of the first and second 16 values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq3_s_avx2(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    const BS: usize = 256;
    let nblocks = cols / BS;
    let stable = sign_mask_table();
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 110;
        let d = f16_at(raw, bs);
        let qs = bs + 2;
        let qh = qs + 64;
        let signs = qh + 8;
        let scales = signs + 32;
        let xb = x.as_ptr().add(b * BS);
        for pair in 0..4 {
            let sc = raw[scales + pair];
            let db1 = d * (1.0 + 2.0 * (sc & 0x0F) as f32);
            let db2 = d * (1.0 + 2.0 * (sc >> 4) as f32);
            for half in 0..2 {
                let db = if half == 0 { db1 } else { db2 };
                let qhb = raw[qh + pair * 2 + half] as u32;
                let qsb = qs + pair * 16 + half * 8;
                let sgb = signs + pair * 8 + half * 4;
                let yb = pair * 64 + half * 32;
                let mut acc = _mm256_setzero_ps();
                for l in 0..4 {
                    let idx1 =
                        (raw[qsb + 2 * l] as usize) | (((qhb << (8 - 2 * l)) & 256) as usize);
                    let idx2 =
                        (raw[qsb + 2 * l + 1] as usize) | (((qhb << (7 - 2 * l)) & 256) as usize);
                    let grid = IQ3S_GRID[idx1] as u64 | ((IQ3S_GRID[idx2] as u64) << 32);
                    let sign = raw[sgb + l];
                    acc = _mm256_add_ps(
                        acc,
                        iq_group_avx2(grid, stable[sign as usize].as_ptr(), xb.add(yb + 8 * l)),
                    );
                }
                sum += db * hsum256(acc);
            }
        }
    }
    sum
}

/// IQ4_XS non-linear 4-bit lookup as 16 signed bytes, for `vpshufb`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn iq4_lut() -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq4_xs_avx2(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    const BS: usize = 256;
    let nblocks = cols / BS;
    let lut = iq4_lut();
    let nib = _mm_set1_epi8(0x0F);
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 136;
        let d = f16_at(raw, bs);
        let scales_h = u16::from_le_bytes([raw[bs + 2], raw[bs + 3]]);
        let scales_l = bs + 4;
        let qs = raw.as_ptr().add(bs + 8);
        let xb = x.as_ptr().add(b * BS);
        for ib in 0..8 {
            let low = (raw[scales_l + ib / 2] >> (4 * (ib % 2))) & 0x0F;
            let high = ((scales_h >> (2 * ib)) & 3) as u8;
            let ls = (low | (high << 4)) as i32;
            let dl = d * (ls - 32) as f32;

            let bytes = _mm_loadu_si128(qs.add(ib * 16) as *const __m128i);
            let lo = _mm_and_si128(bytes, nib);
            let hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), nib);
            let vlo = _mm_shuffle_epi8(lut, lo);
            let vhi = _mm_shuffle_epi8(lut, hi);

            let xg = xb.add(ib * 32);
            let mut acc = _mm256_setzero_ps();
            let l0 = _mm256_cvtepi8_epi32(vlo);
            let l1 = _mm256_cvtepi8_epi32(_mm_srli_si128(vlo, 8));
            let h0 = _mm256_cvtepi8_epi32(vhi);
            let h1 = _mm256_cvtepi8_epi32(_mm_srli_si128(vhi, 8));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(l0), _mm256_loadu_ps(xg), acc);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(l1), _mm256_loadu_ps(xg.add(8)), acc);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(h0), _mm256_loadu_ps(xg.add(16)), acc);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(h1), _mm256_loadu_ps(xg.add(24)), acc);
            sum += dl * hsum256(acc);
        }
    }
    sum
}

/// One 32-value IQ block against quantised activations. `grids` holds the
/// four 8-byte grid entries, `signs` the matching sign masks; returns the
/// integer partial sums of the first and second 16 values.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn iq32_q8(grids: [u64; 4], signs: [u8; 4], xq: &[i8]) -> (i32, i32) {
    use std::arch::x86_64::*;
    let sb = sign_bytes_table();
    let g = _mm256_set_epi64x(
        grids[3] as i64,
        grids[2] as i64,
        grids[1] as i64,
        grids[0] as i64,
    );
    let s = _mm256_set_epi64x(
        sb[signs[3] as usize] as i64,
        sb[signs[2] as usize] as i64,
        sb[signs[1] as usize] as i64,
        sb[signs[0] as usize] as i64,
    );
    let xv = _mm256_loadu_si256(xq.as_ptr() as *const __m256i);
    let xs = _mm256_sign_epi8(xv, s);
    let prod = _mm256_maddubs_epi16(g, xs);
    let sums = _mm256_madd_epi16(prod, _mm256_set1_epi16(1));
    let lo = hsum128_epi32(_mm256_castsi256_si128(sums));
    let hi = hsum128_epi32(_mm256_extracti128_si256(sums, 1));
    (lo, hi)
}

/// 32 unsigned-byte weights × 32 signed-byte activations → integer sum.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dot_u8_i8_32(wv: std::arch::x86_64::__m256i, x: *const i8) -> i32 {
    use std::arch::x86_64::*;
    let xv = _mm256_loadu_si256(x as *const __m256i);
    let prod = _mm256_maddubs_epi16(wv, xv);
    let sums = _mm256_madd_epi16(prod, _mm256_set1_epi16(1));
    hsum128_epi32(_mm256_castsi256_si128(sums)) + hsum128_epi32(_mm256_extracti128_si256(sums, 1))
}

/// 32 signed-byte weights × 32 signed-byte activations → integer sum.
///
/// `vpmaddubsw` wants its first operand unsigned, so abs(weight) is used and
/// the activation lane is negated wherever the weight is negative.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_i8_32(w: *const i8, x: *const i8) -> i32 {
    use std::arch::x86_64::*;
    let wv = _mm256_loadu_si256(w as *const __m256i);
    let xv = _mm256_loadu_si256(x as *const __m256i);
    let aw = _mm256_abs_epi8(wv);
    let xs = _mm256_sign_epi8(xv, wv);
    let prod = _mm256_maddubs_epi16(aw, xs);
    let sums = _mm256_madd_epi16(prod, _mm256_set1_epi16(1));
    hsum128_epi32(_mm256_castsi256_si128(sums)) + hsum128_epi32(_mm256_extracti128_si256(sums, 1))
}

/// 16 signed-byte weights × 16 signed-byte activations → integer sum.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_i8_16(w: *const i8, x: *const i8) -> i32 {
    use std::arch::x86_64::*;
    let wv = _mm_loadu_si128(w as *const __m128i);
    let xv = _mm_loadu_si128(x as *const __m128i);
    let aw = _mm_abs_epi8(wv);
    let xs = _mm_sign_epi8(xv, wv);
    let prod = _mm_maddubs_epi16(aw, xs);
    let sums = _mm_madd_epi16(prod, _mm_set1_epi16(1));
    hsum128_epi32(sums)
}

/// Expand 32 packed 4-bit K-quant weights, optionally adding the 5th bit
/// from `qh` at position `bit`, into 32 unsigned bytes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn k_weights32(
    qs: *const u8,
    high: bool,
    qh: *const u8,
    bit: u8,
    add_high: bool,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let qv = _mm256_loadu_si256(qs as *const __m256i);
    let mut w = if high {
        _mm256_and_si256(_mm256_srli_epi16(qv, 4), _mm256_set1_epi8(0x0F))
    } else {
        _mm256_and_si256(qv, _mm256_set1_epi8(0x0F))
    };
    if add_high {
        let bitv = _mm256_set1_epi8(bit as i8);
        let hv = _mm256_loadu_si256(qh as *const __m256i);
        let m = _mm256_cmpeq_epi8(_mm256_and_si256(hv, bitv), bitv);
        w = _mm256_or_si256(w, _mm256_and_si256(m, _mm256_set1_epi8(16)));
    }
    w
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_k_q8(raw: &[u8], act: &Q8Activations, cols: usize) -> f32 {
    const BS: usize = 256;
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 144;
        let d = f16_at(raw, bs);
        let dmin = f16_at(raw, bs + 2);
        let scales = &raw[bs + 4..bs + 16];
        let qs = raw.as_ptr().add(bs + 16);
        let xq = act.q.as_ptr().add(b * BS);
        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * g, scales);
            let (sc2, m2) = get_scale_min_k4(2 * g + 1, scales);
            let wlo = k_weights32(qs.add(g * 32), false, std::ptr::null(), 0, false);
            let whi = k_weights32(qs.add(g * 32), true, std::ptr::null(), 0, false);
            let ilo = dot_u8_i8_32(wlo, xq.add(g * 64));
            let ihi = dot_u8_i8_32(whi, xq.add(g * 64 + 32));
            let ad0 = act.d[b * 8 + 2 * g];
            let ad1 = act.d[b * 8 + 2 * g + 1];
            let sx0 = ad0 * act.s[b * 8 + 2 * g] as f32;
            let sx1 = ad1 * act.s[b * 8 + 2 * g + 1] as f32;
            sum += d * sc1 as f32 * ad0 * ilo as f32 - dmin * m1 as f32 * sx0
                + d * sc2 as f32 * ad1 * ihi as f32
                - dmin * m2 as f32 * sx1;
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q5_k_q8(raw: &[u8], act: &Q8Activations, cols: usize) -> f32 {
    const BS: usize = 256;
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 176;
        let d = f16_at(raw, bs);
        let dmin = f16_at(raw, bs + 2);
        let scales = &raw[bs + 4..bs + 16];
        let qh = raw.as_ptr().add(bs + 16);
        let qs = raw.as_ptr().add(bs + 48);
        let xq = act.q.as_ptr().add(b * BS);
        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * g, scales);
            let (sc2, m2) = get_scale_min_k4(2 * g + 1, scales);
            let wlo = k_weights32(qs.add(g * 32), false, qh, 1 << (2 * g), true);
            let whi = k_weights32(qs.add(g * 32), true, qh, 1 << (2 * g + 1), true);
            let ilo = dot_u8_i8_32(wlo, xq.add(g * 64));
            let ihi = dot_u8_i8_32(whi, xq.add(g * 64 + 32));
            let ad0 = act.d[b * 8 + 2 * g];
            let ad1 = act.d[b * 8 + 2 * g + 1];
            let sx0 = ad0 * act.s[b * 8 + 2 * g] as f32;
            let sx1 = ad1 * act.s[b * 8 + 2 * g + 1] as f32;
            sum += d * sc1 as f32 * ad0 * ilo as f32 - dmin * m1 as f32 * sx0
                + d * sc2 as f32 * ad1 * ihi as f32
                - dmin * m2 as f32 * sx1;
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q6_k_q8(raw: &[u8], act: &Q8Activations, cols: usize) -> f32 {
    use std::arch::x86_64::*;
    const BS: usize = 256;
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 210;
        let d = f16_at(raw, bs + 208);
        let xq = act.q.as_ptr().add(b * BS);
        for g in 0..2 {
            let ql = raw.as_ptr().add(bs + g * 64);
            let qh = raw.as_ptr().add(bs + 128 + g * 32);
            let sc = &raw[bs + 192 + g * 8..bs + 192 + g * 8 + 8];
            let y = g * 128;
            for h in 0..2 {
                let l = h * 16;
                let mut w = [_mm_setzero_si128(); 4];
                for (j, wslot) in w.iter_mut().enumerate() {
                    let (qlp, shift) = match j {
                        0 => (ql.add(l), 0),
                        1 => (ql.add(l + 32), 2),
                        2 => (ql.add(l), 4),
                        _ => (ql.add(l + 32), 6),
                    };
                    let qb = _mm_loadu_si128(qlp as *const __m128i);
                    let hb = _mm_loadu_si128(qh.add(l) as *const __m128i);
                    let lo = if j < 2 {
                        _mm_and_si128(qb, _mm_set1_epi8(0x0F))
                    } else {
                        _mm_and_si128(_mm_srli_epi16(qb, 4), _mm_set1_epi8(0x0F))
                    };
                    let hi = _mm_and_si128(
                        _mm_slli_epi16(
                            _mm_and_si128(
                                _mm_srl_epi16(hb, _mm_cvtsi32_si128(shift as i32)),
                                _mm_set1_epi8(0x03),
                            ),
                            4,
                        ),
                        _mm_set1_epi8(0xF0u8 as i8),
                    );
                    *wslot = _mm_sub_epi8(_mm_or_si128(lo, hi), _mm_set1_epi8(32));
                }
                for (j, wslice) in w.iter().enumerate() {
                    let i = dot_i8_i8_16(
                        wslice as *const __m128i as *const i8,
                        xq.add(y + l + j * 32),
                    );
                    let s = (sc[h + 2 * j] as i8) as f32;
                    sum += act.d[b * 8 + g * 4 + j] * d * s * i as f32;
                }
            }
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_0_q8(raw: &[u8], act: &Q8Activations, cols: usize) -> f32 {
    const BS: usize = 32;
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 34;
        let d = f16_at(raw, bs);
        let w = raw.as_ptr().add(bs + 2) as *const i8;
        let xq = act.q.as_ptr().add(b * BS);
        let i = dot_i8_i8_32(w, xq);
        sum += d * act.d[b] * i as f32;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq3_s_q8(raw: &[u8], act: &Q8Activations, cols: usize) -> f32 {
    const BS: usize = 256;
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 110;
        let d = f16_at(raw, bs);
        let qs = bs + 2;
        let qh = qs + 64;
        let signs = qh + 8;
        let scales = signs + 32;
        let xq = &act.q[b * BS..(b + 1) * BS];
        for pair in 0..4 {
            let sc = raw[scales + pair];
            let db1 = d * (1.0 + 2.0 * (sc & 0x0F) as f32);
            let db2 = d * (1.0 + 2.0 * (sc >> 4) as f32);
            for half in 0..2 {
                let db = if half == 0 { db1 } else { db2 };
                let qhb = raw[qh + pair * 2 + half] as u32;
                let qsb = qs + pair * 16 + half * 8;
                let sgb = signs + pair * 8 + half * 4;
                let yb = pair * 64 + half * 32;
                let mut grids = [0u64; 4];
                let mut sign_masks = [0u8; 4];
                for l in 0..4 {
                    let idx1 =
                        (raw[qsb + 2 * l] as usize) | (((qhb << (8 - 2 * l)) & 256) as usize);
                    let idx2 =
                        (raw[qsb + 2 * l + 1] as usize) | (((qhb << (7 - 2 * l)) & 256) as usize);
                    grids[l] = IQ3S_GRID[idx1] as u64 | ((IQ3S_GRID[idx2] as u64) << 32);
                    sign_masks[l] = raw[sgb + l];
                }
                let (lo, hi) = iq32_q8(grids, sign_masks, &xq[yb..yb + 32]);
                sum += act.d[b * 8 + pair * 2 + half] * db * (lo + hi) as f32;
            }
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq4_xs_q8(raw: &[u8], act: &Q8Activations, cols: usize) -> f32 {
    use std::arch::x86_64::*;
    const BS: usize = 256;
    let nblocks = cols / BS;
    let lut = iq4_lut();
    let nib = _mm_set1_epi8(0x0F);
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 136;
        let d = f16_at(raw, bs);
        let scales_h = u16::from_le_bytes([raw[bs + 2], raw[bs + 3]]);
        let scales_l = bs + 4;
        let qs = raw.as_ptr().add(bs + 8);
        let xq = act.q.as_ptr().add(b * BS);
        for ib in 0..8 {
            let low = (raw[scales_l + ib / 2] >> (4 * (ib % 2))) & 0x0F;
            let high = ((scales_h >> (2 * ib)) & 3) as u8;
            let ls = (low | (high << 4)) as i32;
            let dl = d * (ls - 32) as f32;
            let bytes = _mm_loadu_si128(qs.add(ib * 16) as *const __m128i);
            let lo = _mm_shuffle_epi8(lut, _mm_and_si128(bytes, nib));
            let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(bytes, 4), nib));
            let a0 = _mm_loadu_si128(xq.add(ib * 32) as *const __m128i);
            let a1 = _mm_loadu_si128(xq.add(ib * 32 + 16) as *const __m128i);
            let prod0 = _mm_maddubs_epi16(_mm_abs_epi8(lo), _mm_sign_epi8(a0, lo));
            let prod1 = _mm_maddubs_epi16(_mm_abs_epi8(hi), _mm_sign_epi8(a1, hi));
            let s0 = hsum128_epi32(_mm_madd_epi16(prod0, _mm_set1_epi16(1)));
            let s1 = hsum128_epi32(_mm_madd_epi16(prod1, _mm_set1_epi16(1)));
            sum += act.d[b * 8 + ib] * dl * (s0 + s1) as f32;
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_xxs_q8(raw: &[u8], act: &Q8Activations, cols: usize) -> f32 {
    const BS: usize = 256;
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 66;
        let d = f16_at(raw, bs);
        let xq = &act.q[b * BS..(b + 1) * BS];
        for ib32 in 0..8 {
            let qs = bs + 2 + 8 * ib32;
            let aux0 = u32::from_le_bytes([raw[qs], raw[qs + 1], raw[qs + 2], raw[qs + 3]]);
            let aux1 = u32::from_le_bytes([raw[qs + 4], raw[qs + 5], raw[qs + 6], raw[qs + 7]]);
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            let aux8 = aux0.to_le_bytes();
            let mut grids = [0u64; 4];
            let mut signs = [0u8; 4];
            for l in 0..4 {
                grids[l] = IQ2XXS_GRID[aux8[l] as usize];
                signs[l] = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            }
            let (lo, hi) = iq32_q8(grids, signs, &xq[ib32 * 32..ib32 * 32 + 32]);
            let sx = act.d[b * 8 + ib32];
            sum += sx * db * (lo + hi) as f32;
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_xs_q8(raw: &[u8], act: &Q8Activations, cols: usize) -> f32 {
    const BS: usize = 256;
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 74;
        let d = f16_at(raw, bs);
        let scales = bs + 2 + 64;
        let xq = &act.q[b * BS..(b + 1) * BS];
        for ib32 in 0..8 {
            let sc = raw[scales + ib32];
            let db0 = d * (0.5 + (sc & 0x0F) as f32) * 0.25;
            let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
            let mut grids = [0u64; 4];
            let mut signs = [0u8; 4];
            for l in 0..4 {
                let qoff = bs + 2 + 2 * (4 * ib32 + l);
                let q = u16::from_le_bytes([raw[qoff], raw[qoff + 1]]);
                grids[l] = IQ2XS_GRID[(q & 511) as usize];
                signs[l] = KSIGNS_IQ2XS[(q >> 9) as usize];
            }
            let (lo, hi) = iq32_q8(grids, signs, &xq[ib32 * 32..ib32 * 32 + 32]);
            let sx = act.d[b * 8 + ib32];
            sum += sx * (db0 * lo as f32 + db1 * hi as f32);
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_s_q8(raw: &[u8], act: &Q8Activations, cols: usize) -> f32 {
    const BS: usize = 256;
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 82;
        let d = f16_at(raw, bs);
        let qs = bs + 2;
        let signs_off = bs + 34;
        let qh = bs + 66;
        let scales = bs + 74;
        let xq = &act.q[b * BS..(b + 1) * BS];
        for ib32 in 0..8 {
            let sc = raw[scales + ib32];
            let db0 = d * (0.5 + (sc & 0x0F) as f32) * 0.25;
            let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
            let qhb = raw[qh + ib32] as u32;
            let mut grids = [0u64; 4];
            let mut signs = [0u8; 4];
            for l in 0..4 {
                let low = raw[qs + 4 * ib32 + l] as u32;
                let high = (qhb << (8 - 2 * l)) & 0x300;
                grids[l] = IQ2S_GRID[(low | high) as usize];
                signs[l] = raw[signs_off + 4 * ib32 + l];
            }
            let (lo, hi) = iq32_q8(grids, signs, &xq[ib32 * 32..ib32 * 32 + 32]);
            let sx = act.d[b * 8 + ib32];
            sum += sx * (db0 * lo as f32 + db1 * hi as f32);
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq3_xxs_q8(raw: &[u8], act: &Q8Activations, cols: usize) -> f32 {
    use crate::model::gguf::IQ3XXS_GRID;
    const BS: usize = 256;
    let nblocks = cols / BS;
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let bs = b * 98;
        let d = f16_at(raw, bs);
        let qs = bs + 2;
        let aux_base = qs + 64;
        let xq = &act.q[b * BS..(b + 1) * BS];
        for ib32 in 0..8 {
            let ss = aux_base + 4 * ib32;
            let aux = u32::from_le_bytes([raw[ss], raw[ss + 1], raw[ss + 2], raw[ss + 3]]);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            let mut grids = [0u64; 4];
            let mut signs = [0u8; 4];
            for l in 0..4 {
                let g1 = IQ3XXS_GRID[raw[qs + 8 * ib32 + 2 * l] as usize] as u64;
                let g2 = IQ3XXS_GRID[raw[qs + 8 * ib32 + 2 * l + 1] as usize] as u64;
                grids[l] = g1 | (g2 << 32);
                signs[l] = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            }
            let (lo, hi) = iq32_q8(grids, signs, &xq[ib32 * 32..ib32 * 32 + 32]);
            let sx = act.d[b * 8 + ib32];
            sum += sx * db * (lo + hi) as f32;
        }
    }
    sum
}

/// Fused Q5_K row dot, AVX2. Layout matches [`dot_q5_k`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q5_k_avx2(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    const BS: usize = 256;
    let nblocks = cols / BS;
    let mut acc = _mm256_setzero_ps();
    let mask = _mm256_set1_epi32(0x0F);
    let one = _mm256_set1_epi32(1);
    for b in 0..nblocks {
        let bs = b * 176;
        let d = f16_at(raw, bs);
        let dmin = f16_at(raw, bs + 2);
        let scales = &raw[bs + 4..bs + 16];
        let qh = raw.as_ptr().add(bs + 16);
        let qs = raw.as_ptr().add(bs + 48);
        let xb = &x[b * BS..(b + 1) * BS];
        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * g, scales);
            let (sc2, m2) = get_scale_min_k4(2 * g + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let sh1 = 2 * g;
            let sh2 = 2 * g + 1;
            let qb = g * 32;
            let x0 = xb.as_ptr().add(g * 64);
            let x1 = xb.as_ptr().add(g * 64 + 32);
            let mut s1 = _mm256_setzero_ps();
            let mut sx1 = _mm256_setzero_ps();
            let mut s2 = _mm256_setzero_ps();
            let mut sx2 = _mm256_setzero_ps();
            for c in 0..4 {
                let bytes = _mm_loadl_epi64(qs.add(qb + c * 8) as *const __m128i);
                let q = _mm256_cvtepu8_epi32(bytes);
                let hb = _mm_loadl_epi64(qh.add(c * 8) as *const __m128i);
                let h = _mm256_cvtepu8_epi32(hb);
                let lo_bit =
                    _mm256_and_si256(_mm256_srlv_epi32(h, _mm256_set1_epi32(sh1 as i32)), one);
                let hi_bit =
                    _mm256_and_si256(_mm256_srlv_epi32(h, _mm256_set1_epi32(sh2 as i32)), one);
                let lo = _mm256_add_epi32(_mm256_and_si256(q, mask), _mm256_slli_epi32(lo_bit, 4));
                let hi = _mm256_add_epi32(_mm256_srli_epi32(q, 4), _mm256_slli_epi32(hi_bit, 4));
                let lof = _mm256_cvtepi32_ps(lo);
                let hif = _mm256_cvtepi32_ps(hi);
                let xv0 = _mm256_loadu_ps(x0.add(c * 8));
                let xv1 = _mm256_loadu_ps(x1.add(c * 8));
                s1 = _mm256_fmadd_ps(lof, xv0, s1);
                sx1 = _mm256_add_ps(sx1, xv0);
                s2 = _mm256_fmadd_ps(hif, xv1, s2);
                sx2 = _mm256_add_ps(sx2, xv1);
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d1), s1, acc);
            acc = _mm256_fnmadd_ps(_mm256_set1_ps(min1), sx1, acc);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d2), s2, acc);
            acc = _mm256_fnmadd_ps(_mm256_set1_ps(min2), sx2, acc);
        }
    }
    hsum256(acc)
}

// ---------------------------------------------------------------------------
// K-quant multi-row dots (Q4_K / Q5_K / Q6_K / Q8_0)
// ---------------------------------------------------------------------------
//
// The single-row K-quant kernels decode the packed scale/min and the nibble
// pair of every 32-value sub-block for each token. A prefill batch of 2–8
// tokens therefore repeats that decode (and the `cvtepi32_ps` conversions)
// once per token. These kernels hoist the decode out of the token loop and
// replay the same multiply/add order for each token, so the result is
// bit-identical to the single-row kernels (checked in the tests below).

/// Maximum token window accepted by the multi-row K-quant kernels.
const MULTIROW_MAX: usize = 8;

/// Q4_K multi-row dot. Layout matches [`dot_q4_k_avx2`].
///
/// `out[t]` is the dot for `xs[t]`; the caller zeroes `out` first.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_k_avx2_multirow(raw: &[u8], xs: &[*const f32], cols: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    const BS: usize = 256;
    let m = xs.len();
    assert!(m <= MULTIROW_MAX, "multi-row Q4_K supports at most 8 rows");
    assert!(out.len() >= m, "multi-row Q4_K output too short");
    let nblocks = cols / BS;
    let mask = _mm256_set1_epi32(0x0F);
    let mut acc = [_mm256_setzero_ps(); MULTIROW_MAX];
    for b in 0..nblocks {
        let bs = b * 144;
        let d = f16_at(raw, bs);
        let dmin = f16_at(raw, bs + 2);
        let scales = &raw[bs + 4..bs + 16];
        let qs = raw.as_ptr().add(bs + 16);
        let xb = b * BS;
        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * g, scales);
            let (sc2, m2) = get_scale_min_k4(2 * g + 1, scales);
            let d1v = _mm256_set1_ps(d * sc1 as f32);
            let m1v = _mm256_set1_ps(dmin * m1 as f32);
            let d2v = _mm256_set1_ps(d * sc2 as f32);
            let m2v = _mm256_set1_ps(dmin * m2 as f32);
            let qb = g * 32;
            // Decode both nibbles once for the whole token batch.
            let mut lo = [_mm256_setzero_ps(); 4];
            let mut hi = [_mm256_setzero_ps(); 4];
            for c in 0..4 {
                let bytes = _mm_loadl_epi64(qs.add(qb + c * 8) as *const __m128i);
                let q = _mm256_cvtepu8_epi32(bytes);
                lo[c] = _mm256_cvtepi32_ps(_mm256_and_si256(q, mask));
                hi[c] = _mm256_cvtepi32_ps(_mm256_srli_epi32(q, 4));
            }
            for (t, &xp) in xs.iter().enumerate() {
                let x0 = xp.add(xb + g * 64);
                let x1 = x0.add(32);
                let mut s1 = _mm256_setzero_ps();
                let mut sx1 = _mm256_setzero_ps();
                let mut s2 = _mm256_setzero_ps();
                let mut sx2 = _mm256_setzero_ps();
                for c in 0..4 {
                    let xv0 = _mm256_loadu_ps(x0.add(c * 8));
                    let xv1 = _mm256_loadu_ps(x1.add(c * 8));
                    s1 = _mm256_fmadd_ps(lo[c], xv0, s1);
                    sx1 = _mm256_add_ps(sx1, xv0);
                    s2 = _mm256_fmadd_ps(hi[c], xv1, s2);
                    sx2 = _mm256_add_ps(sx2, xv1);
                }
                acc[t] = _mm256_fmadd_ps(d1v, s1, acc[t]);
                acc[t] = _mm256_fnmadd_ps(m1v, sx1, acc[t]);
                acc[t] = _mm256_fmadd_ps(d2v, s2, acc[t]);
                acc[t] = _mm256_fnmadd_ps(m2v, sx2, acc[t]);
            }
        }
    }
    for (t, &a) in acc.iter().enumerate().take(m) {
        out[t] = hsum256(a);
    }
}

/// Q5_K multi-row dot. Layout matches [`dot_q5_k_avx2`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q5_k_avx2_multirow(raw: &[u8], xs: &[*const f32], cols: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    const BS: usize = 256;
    let m = xs.len();
    assert!(m <= MULTIROW_MAX, "multi-row Q5_K supports at most 8 rows");
    assert!(out.len() >= m, "multi-row Q5_K output too short");
    let nblocks = cols / BS;
    let mask = _mm256_set1_epi32(0x0F);
    let one = _mm256_set1_epi32(1);
    let mut acc = [_mm256_setzero_ps(); MULTIROW_MAX];
    for b in 0..nblocks {
        let bs = b * 176;
        let d = f16_at(raw, bs);
        let dmin = f16_at(raw, bs + 2);
        let scales = &raw[bs + 4..bs + 16];
        let qh = raw.as_ptr().add(bs + 16);
        let qs = raw.as_ptr().add(bs + 48);
        let xb = b * BS;
        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * g, scales);
            let (sc2, m2) = get_scale_min_k4(2 * g + 1, scales);
            let d1v = _mm256_set1_ps(d * sc1 as f32);
            let m1v = _mm256_set1_ps(dmin * m1 as f32);
            let d2v = _mm256_set1_ps(d * sc2 as f32);
            let m2v = _mm256_set1_ps(dmin * m2 as f32);
            let sh1 = _mm256_set1_epi32((2 * g) as i32);
            let sh2 = _mm256_set1_epi32((2 * g + 1) as i32);
            let qb = g * 32;
            let mut lo = [_mm256_setzero_ps(); 4];
            let mut hi = [_mm256_setzero_ps(); 4];
            for c in 0..4 {
                let bytes = _mm_loadl_epi64(qs.add(qb + c * 8) as *const __m128i);
                let q = _mm256_cvtepu8_epi32(bytes);
                let hb = _mm_loadl_epi64(qh.add(c * 8) as *const __m128i);
                let h = _mm256_cvtepu8_epi32(hb);
                let lo_bit = _mm256_and_si256(_mm256_srlv_epi32(h, sh1), one);
                let hi_bit = _mm256_and_si256(_mm256_srlv_epi32(h, sh2), one);
                let lo_i =
                    _mm256_add_epi32(_mm256_and_si256(q, mask), _mm256_slli_epi32(lo_bit, 4));
                let hi_i = _mm256_add_epi32(_mm256_srli_epi32(q, 4), _mm256_slli_epi32(hi_bit, 4));
                lo[c] = _mm256_cvtepi32_ps(lo_i);
                hi[c] = _mm256_cvtepi32_ps(hi_i);
            }
            for (t, &xp) in xs.iter().enumerate() {
                let x0 = xp.add(xb + g * 64);
                let x1 = x0.add(32);
                let mut s1 = _mm256_setzero_ps();
                let mut sx1 = _mm256_setzero_ps();
                let mut s2 = _mm256_setzero_ps();
                let mut sx2 = _mm256_setzero_ps();
                for c in 0..4 {
                    let xv0 = _mm256_loadu_ps(x0.add(c * 8));
                    let xv1 = _mm256_loadu_ps(x1.add(c * 8));
                    s1 = _mm256_fmadd_ps(lo[c], xv0, s1);
                    sx1 = _mm256_add_ps(sx1, xv0);
                    s2 = _mm256_fmadd_ps(hi[c], xv1, s2);
                    sx2 = _mm256_add_ps(sx2, xv1);
                }
                acc[t] = _mm256_fmadd_ps(d1v, s1, acc[t]);
                acc[t] = _mm256_fnmadd_ps(m1v, sx1, acc[t]);
                acc[t] = _mm256_fmadd_ps(d2v, s2, acc[t]);
                acc[t] = _mm256_fnmadd_ps(m2v, sx2, acc[t]);
            }
        }
    }
    for (t, &a) in acc.iter().enumerate().take(m) {
        out[t] = hsum256(a);
    }
}

/// Q6_K multi-row dot. Layout matches [`dot_q6_k_avx2`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q6_k_avx2_multirow(raw: &[u8], xs: &[*const f32], cols: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    const BS: usize = 256;
    let m = xs.len();
    assert!(m <= MULTIROW_MAX, "multi-row Q6_K supports at most 8 rows");
    assert!(out.len() >= m, "multi-row Q6_K output too short");
    let nblocks = cols / BS;
    let mask = _mm256_set1_epi32(0x0F);
    let mask3 = _mm256_set1_epi32(3);
    let sub32 = _mm256_set1_epi32(32);
    let mut totals = [0.0f32; MULTIROW_MAX];
    for b in 0..nblocks {
        let bs = b * 210;
        let d = f16_at(raw, bs + 208);
        let xb = b * BS;
        for g in 0..2 {
            let ql = raw.as_ptr().add(bs + g * 64);
            let qh = raw.as_ptr().add(bs + 128 + g * 32);
            let sc = &raw[bs + 192 + g * 8..bs + 192 + g * 8 + 8];
            let y = g * 128;
            let mut acc = [_mm256_setzero_ps(); MULTIROW_MAX];
            for i in 0..4 {
                let l = i * 8;
                let idx = i / 2;
                let l0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ql.add(l) as *const __m128i));
                let l1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ql.add(l + 32) as *const __m128i));
                let h = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qh.add(l) as *const __m128i));
                let q1 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(l0, mask),
                        _mm256_slli_epi32(_mm256_and_si256(h, mask3), 4),
                    ),
                    sub32,
                );
                let q2 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(l1, mask),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 2), mask3), 4),
                    ),
                    sub32,
                );
                let q3 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi32(l0, 4), mask),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 4), mask3), 4),
                    ),
                    sub32,
                );
                let q4 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi32(l1, 4), mask),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 6), mask3), 4),
                    ),
                    sub32,
                );
                let s1 = _mm256_set1_ps((sc[idx] as i8) as f32);
                let s2 = _mm256_set1_ps((sc[idx + 2] as i8) as f32);
                let s3 = _mm256_set1_ps((sc[idx + 4] as i8) as f32);
                let s4 = _mm256_set1_ps((sc[idx + 6] as i8) as f32);
                // Same mul-then-fma as the single-row kernel.
                let w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(q1), s1);
                let w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(q2), s2);
                let w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(q3), s3);
                let w4 = _mm256_mul_ps(_mm256_cvtepi32_ps(q4), s4);
                for (t, &xp) in xs.iter().enumerate() {
                    let x = xp.add(xb + y + l);
                    acc[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x), acc[t]);
                    acc[t] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x.add(32)), acc[t]);
                    acc[t] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x.add(64)), acc[t]);
                    acc[t] = _mm256_fmadd_ps(w4, _mm256_loadu_ps(x.add(96)), acc[t]);
                }
            }
            for (t, &a) in acc.iter().enumerate().take(m) {
                totals[t] += d * hsum256(a);
            }
        }
    }
    out[..m].copy_from_slice(&totals[..m]);
}

/// Q8_0 multi-row dot. Layout matches [`dot_q8_0`].
///
/// The block decode is a 32-byte sign-extending load, so this only hoists the
/// `i8`→`f32` conversion and keeps the scalar per-block accumulation order of
/// the single-row kernel. It is bit-identical to [`dot_q8_0`].
#[cfg(target_arch = "x86_64")]
unsafe fn dot_q8_0_multirow(raw: &[u8], xs: &[*const f32], cols: usize, out: &mut [f32]) {
    const BS: usize = 32;
    let m = xs.len();
    assert!(m <= MULTIROW_MAX, "multi-row Q8_0 supports at most 8 rows");
    assert!(out.len() >= m, "multi-row Q8_0 output too short");
    let nblocks = cols / BS;
    let mut totals = [0.0f32; MULTIROW_MAX];
    let mut w = [0.0f32; BS];
    for b in 0..nblocks {
        let bs = b * 34;
        let d = f16_at(raw, bs);
        let qs = &raw[bs + 2..bs + 34];
        for (l, v) in w.iter_mut().enumerate() {
            *v = qs[l] as i8 as f32;
        }
        for (t, &xp) in xs.iter().enumerate() {
            let mut s = 0.0f32;
            for l in 0..BS {
                // SAFETY: xp points at a row of at least `cols` f32 values and
                // b * BS + BS <= cols.
                s += w[l] * unsafe { *xp.add(b * BS + l) };
            }
            totals[t] += d * s;
        }
    }
    out[..m].copy_from_slice(&totals[..m]);
}

/// Dispatch Q4_K rows to AVX2 when available, otherwise the scalar kernel.
#[inline]
fn dot_q4_k_dispatch(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if cols % 256 == 0
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: feature detection above guarantees the required ISA.
            return unsafe { dot_q4_k_avx2(raw, x, cols) };
        }
    }
    dot_q4_k(raw, x, cols)
}

/// Dispatch Q6_K rows to AVX2 when available, otherwise the scalar kernel.
#[inline]
fn dot_q6_k_dispatch(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if cols % 256 == 0
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: feature detection above guarantees the required ISA.
            return unsafe { dot_q6_k_avx2(raw, x, cols) };
        }
    }
    dot_q6_k(raw, x, cols)
}

/// IQ quantised-activation kernels are opt-in via `FERRISRES_Q8=1`.
///
/// They are not the default: on the 35 W Coffee Lake target the f32 kernels
/// are equally fast once the package is power-limited, and f32 activations
/// keep the reference-parity top-1 identical. Enabled they are useful for
/// comparison and for CPUs with more power headroom.
#[cfg(target_arch = "x86_64")]
#[inline]
fn q8_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_flag("FERRISRES_Q8", false))
}

/// Parse a boolean environment flag. A set variable is not automatically
/// true: `FERRISRES_Q8=0` must disable the path, otherwise an A/B run that
/// passes `0` silently measures the feature it meant to turn off.
fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(value) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no" | ""
        ),
        Err(_) => default,
    }
}

/// Do the CPU support AVX2 + FMA? Cached per process.
#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma() -> bool {
    use std::sync::OnceLock;
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

#[inline]
fn dot_q5_k_dispatch(raw: &[u8], x: &[f32], cols: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if cols % 256 == 0 && has_avx2_fma() {
            // SAFETY: feature detection above guarantees the required ISA.
            return unsafe { dot_q5_k_avx2(raw, x, cols) };
        }
    }
    dot_q5_k(raw, x, cols)
}

macro_rules! iq_dispatch {
    ($name:ident, $avx:ident, $scalar:ident, $ty:ident) => {
        #[inline]
        fn $name(raw: &[u8], x: &[f32], cols: usize) -> f32 {
            #[cfg(target_arch = "x86_64")]
            {
                if cols % 256 == 0 && has_avx2_fma() {
                    // SAFETY: feature detection above guarantees the required ISA.
                    return unsafe { $avx(raw, x, cols) };
                }
            }
            $scalar(raw, x, cols)
        }
    };
}

iq_dispatch!(dot_iq2_xxs_dispatch, dot_iq2_xxs_avx2, dot_iq2_xxs, IQ2xxxs);
iq_dispatch!(dot_iq2_xs_dispatch, dot_iq2_xs_avx2, dot_iq2_xs, IQ2xs);
iq_dispatch!(dot_iq2_s_dispatch, dot_iq2_s_avx2, dot_iq2_s, IQ2s);
iq_dispatch!(dot_iq3_xxs_dispatch, dot_iq3_xxs_avx2, dot_iq3_xxs, IQ3xxxs);
iq_dispatch!(dot_iq3_s_dispatch, dot_iq3_s_avx2, dot_iq3_s, IQ3s);
iq_dispatch!(dot_iq4_xs_dispatch, dot_iq4_xs_avx2, dot_iq4_xs, IQ4xs);

/// Scalar reference path: dequantise the row, then dot.
fn dot_via_dequant(raw: &[u8], x: &[f32], cols: usize, ty: GgmlType) -> f32 {
    let v = crate::model::gguf::dequantize(raw, ty, cols)
        .unwrap_or_else(|e| panic!("dequantize {:?} row failed: {}", ty, e));
    dot_f32(&v, x, cols)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::gguf::dequantize;

    /// Deterministic xorshift so tests do not depend on `rand` version details.
    struct Rng(u64);
    impl Rng {
        fn next_u8(&mut self) -> u8 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x >> 24) as u8
        }
        fn fill(&mut self, buf: &mut [u8]) {
            for b in buf.iter_mut() {
                *b = self.next_u8();
            }
        }
        fn f32(&mut self) -> f32 {
            ((self.next_u8() as f32) / 255.0) * 2.0 - 1.0
        }
    }

    const D_BITS: [u8; 2] = [0x00, 0x30]; // f16 0.125, always finite
    const DMIN_BITS: [u8; 2] = [0x00, 0x2c]; // f16 0.0625

    fn ref_dot(raw: &[u8], ty: GgmlType, x: &[f32]) -> f32 {
        let vals = dequantize(raw, ty, x.len()).unwrap();
        dot_f32(&vals, x, x.len())
    }

    fn rel(a: f32, b: f32) -> f32 {
        (a - b).abs() / b.abs().max(1.0)
    }

    #[test]
    fn fused_q4_k_matches_dequantised_dot() {
        let mut rng = Rng(0x9e3779b97f4a7c15);
        for block in 0..16 {
            let mut raw = vec![0u8; 144];
            rng.fill(&mut raw[4..]);
            raw[0..2].copy_from_slice(&D_BITS);
            raw[2..4].copy_from_slice(&DMIN_BITS);
            let x: Vec<f32> = (0..256).map(|_| rng.f32()).collect();
            let got = dot_q4_k(&raw, &x, 256);
            let want = ref_dot(&raw, GgmlType::Q4K, &x);
            assert!(
                rel(got, want) <= 1e-3,
                "block {}: fused={} ref={} rel={}",
                block,
                got,
                want,
                rel(got, want)
            );
        }
    }

    #[test]
    fn fused_q6_k_matches_dequantised_dot() {
        let mut rng = Rng(0x123456789abcdef);
        for block in 0..16 {
            let mut raw = vec![0u8; 210];
            rng.fill(&mut raw[..208]);
            raw[208..210].copy_from_slice(&D_BITS);
            let x: Vec<f32> = (0..256).map(|_| rng.f32()).collect();
            let got = dot_q6_k(&raw, &x, 256);
            let want = ref_dot(&raw, GgmlType::Q6K, &x);
            assert!(
                rel(got, want) <= 1e-4,
                "block {}: fused={} ref={} rel={}",
                block,
                got,
                want,
                rel(got, want)
            );
        }
    }

    fn fused_iq_matches(ty: GgmlType, block_bytes: usize) {
        let mut rng = Rng(0x6a09e667f3bcc909 ^ block_bytes as u64);
        for block in 0..16 {
            let mut raw = vec![0u8; block_bytes * 2];
            for b in 0..2 {
                rng.fill(&mut raw[b * block_bytes + 2..(b + 1) * block_bytes]);
                raw[b * block_bytes..b * block_bytes + 2].copy_from_slice(&D_BITS);
            }
            let x: Vec<f32> = (0..512).map(|_| rng.f32()).collect();
            let want = ref_dot(&raw, ty, &x);
            let got = match ty {
                GgmlType::IQ2xxxs => dot_iq2_xxs(&raw, &x, 512),
                GgmlType::IQ2xs => dot_iq2_xs(&raw, &x, 512),
                GgmlType::IQ2s => dot_iq2_s(&raw, &x, 512),
                GgmlType::IQ3xxxs => dot_iq3_xxs(&raw, &x, 512),
                GgmlType::IQ3s => dot_iq3_s(&raw, &x, 512),
                GgmlType::IQ4xs => dot_iq4_xs(&raw, &x, 512),
                _ => unreachable!(),
            };
            assert!(
                rel(got, want) <= 1e-4,
                "{:?} block {}: fused={} ref={} rel={}",
                ty,
                block,
                got,
                want,
                rel(got, want)
            );
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma() {
                let avx = unsafe {
                    match ty {
                        GgmlType::IQ2xxxs => dot_iq2_xxs_avx2(&raw, &x, 512),
                        GgmlType::IQ2xs => dot_iq2_xs_avx2(&raw, &x, 512),
                        GgmlType::IQ2s => dot_iq2_s_avx2(&raw, &x, 512),
                        GgmlType::IQ3xxxs => dot_iq3_xxs_avx2(&raw, &x, 512),
                        GgmlType::IQ3s => dot_iq3_s_avx2(&raw, &x, 512),
                        GgmlType::IQ4xs => dot_iq4_xs_avx2(&raw, &x, 512),
                        _ => unreachable!(),
                    }
                };
                assert!(
                    rel(avx, want) <= 1e-4,
                    "{:?} avx block {}: {} vs {}",
                    ty,
                    block,
                    avx,
                    want
                );
                let act = Q8Activations::quantize(&x);
                let q8_supported = matches!(
                    ty,
                    GgmlType::IQ2xxxs | GgmlType::IQ2xs | GgmlType::IQ2s | GgmlType::IQ3xxxs
                );
                if q8_supported {
                    let q8 = unsafe {
                        match ty {
                            GgmlType::IQ2xxxs => dot_iq2_xxs_q8(&raw, &act, 512),
                            GgmlType::IQ2xs => dot_iq2_xs_q8(&raw, &act, 512),
                            GgmlType::IQ2s => dot_iq2_s_q8(&raw, &act, 512),
                            GgmlType::IQ3xxxs => dot_iq3_xxs_q8(&raw, &act, 512),
                            _ => unreachable!(),
                        }
                    };
                    // Compare against the exact dot with the same quantised
                    // activations: this checks the integer kernel, not the
                    // (expected) Q8 approximation error.
                    let xq: Vec<f32> = act
                        .q
                        .iter()
                        .enumerate()
                        .map(|(i, &q)| q as f32 * act.d[i / 32])
                        .collect();
                    let vals = dequantize(&raw, ty, 512).unwrap();
                    let want_q8 = dot_f32(&vals, &xq, 512);
                    assert!(
                        rel(q8, want_q8) <= 1e-3,
                        "{:?} q8 block {}: {} vs exact-q8 {}",
                        ty,
                        block,
                        q8,
                        want_q8
                    );
                }
            }
        }
    }

    #[test]
    fn fused_iq2_xxs_matches_dequantised_dot() {
        fused_iq_matches(GgmlType::IQ2xxxs, 66);
    }

    #[test]
    fn fused_iq2_xs_matches_dequantised_dot() {
        fused_iq_matches(GgmlType::IQ2xs, 74);
    }

    #[test]
    fn fused_iq2_s_matches_dequantised_dot() {
        fused_iq_matches(GgmlType::IQ2s, 82);
    }

    #[test]
    fn fused_iq3_xxs_matches_dequantised_dot() {
        fused_iq_matches(GgmlType::IQ3xxxs, 98);
    }

    #[test]
    fn fused_iq3_s_matches_dequantised_dot() {
        fused_iq_matches(GgmlType::IQ3s, 110);
    }

    #[test]
    fn fused_iq4_xs_matches_dequantised_dot() {
        fused_iq_matches(GgmlType::IQ4xs, 136);
    }

    /// Deterministic block bytes with a finite `d` header for the new IQ types.
    fn iq_block(rng: &mut Rng, ty: GgmlType, d_bits: [u8; 2]) -> Vec<u8> {
        let n = ty.bytes_per_block();
        let mut raw = vec![0u8; n];
        rng.fill(&mut raw[2..]);
        raw[0..2].copy_from_slice(&d_bits);
        raw
    }

    /// Exercise the full `QuantTensor` route (gemv + matmul) for one IQ type:
    /// multiple rows, 1/2/3 tokens, a row offset, and an activation vector
    /// longer than `cols` (the trailing lanes must never be read).
    fn fused_iq_tensor_route(ty: GgmlType) {
        let mut rng = Rng(0x243f6a8885a308d3 ^ ty.bytes_per_block() as u64);
        let rows = 5usize;
        let cols = 512usize;
        let blocks_per_row = cols / 256;
        let mut data = Vec::new();
        for _ in 0..rows * blocks_per_row {
            data.extend(iq_block(&mut rng, ty, D_BITS));
        }
        let t = QuantTensor::from_owned(data, ty, rows, cols).unwrap();

        // Reference from the audited dequantiser.
        let deq = t.dequantize();
        let mut x = vec![0.0f32; cols];
        for v in x.iter_mut() {
            *v = rng.f32();
        }

        // Full GEMV, with extra trailing activation lanes and extra output space.
        let mut x_padded = x.clone();
        x_padded.extend([123.0f32, -456.0, 789.0]);
        let mut out = vec![0.0f32; rows + 2];
        t.gemv_into(&x_padded, &mut out);
        for r in 0..rows {
            let want = dot_f32(&deq[r * cols..(r + 1) * cols], &x, cols);
            assert!(
                rel(out[r], want) <= 1e-4,
                "{:?} gemv row {}: got {} want {}",
                ty,
                r,
                out[r],
                want
            );
        }

        // Row offset view (expert slice): rows 1..4.
        let view = t.slice_rows(1, 3).unwrap();
        let mut sub = vec![0.0f32; 3];
        view.gemv_into(&x, &mut sub);
        for r in 0..3 {
            let want = dot_f32(&deq[(r + 1) * cols..(r + 2) * cols], &x, cols);
            assert!(
                rel(sub[r], want) <= 1e-4,
                "{:?} slice row {}: got {} want {}",
                ty,
                r,
                sub[r],
                want
            );
        }
        let mut off = vec![0.0f32; 3];
        t.gemv_rows_into(&x, &mut off, 1, 3);
        assert_eq!(off, sub);

        // Prefill matmul with 1, 2 and 3 tokens plus the row-reuse window.
        for m in 1..=8usize {
            let a: Vec<f32> = (0..m * cols).map(|_| rng.f32()).collect();
            let got = t.matmul(&a, m);
            for tok in 0..m {
                let xt = &a[tok * cols..(tok + 1) * cols];
                for r in 0..rows {
                    let want = dot_f32(&deq[r * cols..(r + 1) * cols], xt, cols);
                    assert!(
                        rel(got[tok * rows + r], want) <= 1e-4,
                        "{:?} matmul m={} row {} tok {}: got {} want {}",
                        ty,
                        m,
                        r,
                        tok,
                        got[tok * rows + r],
                        want
                    );
                }
            }
        }
    }

    #[test]
    fn iq3_s_tensor_gemv_matmul_matches_dequant() {
        fused_iq_tensor_route(GgmlType::IQ3s);
    }

    #[test]
    fn iq4_xs_tensor_gemv_matmul_matches_dequant() {
        fused_iq_tensor_route(GgmlType::IQ4xs);
    }

    #[test]
    fn iq3_s_multi_block_row_stride() {
        assert_iq2_flat_multi_block(GgmlType::IQ3s);
    }

    /// IQ4_XS block decoding to a constant `v` in every lane. `d = v`, with
    /// every sub-block scale at `ls = 33` (`dl = d`) and every 4-bit value at
    /// index 8 (`kv = 1`).
    fn golden_iq4_flat_block(v: f32) -> Vec<u8> {
        let mut block = vec![0u8; 136];
        block[0..2].copy_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&0xAAAAu16.to_le_bytes()); // high = 2 everywhere
        block[4..8].fill(0x11); // low = 1 everywhere -> ls = 33
        block[8..].fill(0x88); // both nibbles -> kv index 8 == 1.0
        block
    }

    #[test]
    fn iq4_xs_multi_block_row_stride() {
        let factors = [1.0f32, 2.0, 3.0];
        let mut data = Vec::new();
        for f in factors {
            data.extend(golden_iq4_flat_block(f));
        }
        let t = QuantTensor::from_owned(data, GgmlType::IQ4xs, factors.len(), 256).unwrap();
        let mut row = vec![0.0f32; 256];
        t.row_f32_into(0, &mut row);
        for (i, v) in row.iter().enumerate() {
            assert!((v - 1.0).abs() <= 1e-6, "golden dequant[{}] = {}", i, v);
        }
        let x = vec![1.0f32; 256];
        let got = t.gemv(&x);
        for (r, f) in factors.iter().enumerate() {
            let want = 256.0 * f;
            assert!(
                (got[r] - want).abs() <= 1e-2,
                "row {}: got {}, want {} (d={})",
                r,
                got[r],
                want,
                f
            );
        }
    }

    #[test]
    fn avx2_q5_k_matches_scalar() {
        if !has_avx2_fma() {
            return;
        }
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for _ in 0..8 {
            let mut raw = vec![0u8; 176 * 3];
            for b in 0..3 {
                rng.fill(&mut raw[b * 176 + 4..(b + 1) * 176]);
                raw[b * 176..b * 176 + 2].copy_from_slice(&D_BITS);
                raw[b * 176 + 2..b * 176 + 4].copy_from_slice(&DMIN_BITS);
            }
            let x: Vec<f32> = (0..768).map(|_| rng.f32()).collect();
            let got = unsafe { dot_q5_k_avx2(&raw, &x, 768) };
            let want = dot_q5_k(&raw, &x, 768);
            assert!(rel(got, want) <= 1e-4, "q5 avx {} vs {}", got, want);
        }
    }

    #[test]
    fn fused_q8_0_matches_dequantised_dot() {
        let mut rng = Rng(0xdeadbeefcafef00d);
        let cols = 32 * 8;
        let mut raw = vec![0u8; 34 * 8];
        for b in 0..8 {
            raw[b * 34..b * 34 + 2].copy_from_slice(&D_BITS);
            rng.fill(&mut raw[b * 34 + 2..(b + 1) * 34]);
        }
        let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();
        let got = dot_q8_0(&raw, &x, cols);
        let want = ref_dot(&raw, GgmlType::Q8_0, &x);
        assert!(rel(got, want) <= 1e-5, "got={} want={}", got, want);
    }

    /// Integer Q8 kernels must equal the f32 dot against the *same* quantised
    /// activations. This isolates the kernel from Q8 approximation error.
    #[test]
    fn q8_integer_kernels_match_exact_quantised_dot() {
        if !has_avx2_fma() {
            return;
        }
        let mut rng = Rng(0x5b8d_37a1_c0ff_ee11);
        let cols = 512usize;
        let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();
        let act = Q8Activations::quantize(&x);
        let xq: Vec<f32> = act
            .q
            .iter()
            .enumerate()
            .map(|(i, &q)| q as f32 * act.d[i / 32])
            .collect();

        let q4 = {
            let mut raw = vec![0u8; 144 * 2];
            for b in 0..2 {
                rng.fill(&mut raw[b * 144 + 4..(b + 1) * 144]);
                raw[b * 144..b * 144 + 2].copy_from_slice(&D_BITS);
                raw[b * 144 + 2..b * 144 + 4].copy_from_slice(&DMIN_BITS);
            }
            raw
        };
        let q5 = {
            let mut raw = vec![0u8; 176 * 2];
            for b in 0..2 {
                rng.fill(&mut raw[b * 176 + 4..(b + 1) * 176]);
                raw[b * 176..b * 176 + 2].copy_from_slice(&D_BITS);
                raw[b * 176 + 2..b * 176 + 4].copy_from_slice(&DMIN_BITS);
            }
            raw
        };
        let q6 = {
            let mut raw = vec![0u8; 210 * 2];
            for b in 0..2 {
                rng.fill(&mut raw[b * 210..b * 210 + 208]);
                raw[b * 210 + 208..b * 210 + 210].copy_from_slice(&D_BITS);
            }
            raw
        };
        let q8 = {
            let mut raw = vec![0u8; 34 * 16];
            for b in 0..16 {
                raw[b * 34..b * 34 + 2].copy_from_slice(&D_BITS);
                rng.fill(&mut raw[b * 34 + 2..(b + 1) * 34]);
            }
            raw
        };
        let iq3 = {
            let mut raw = vec![0u8; 110 * 2];
            for b in 0..2 {
                rng.fill(&mut raw[b * 110 + 2..(b + 1) * 110]);
                raw[b * 110..b * 110 + 2].copy_from_slice(&D_BITS);
            }
            raw
        };
        let iq4 = {
            let mut raw = vec![0u8; 136 * 2];
            for b in 0..2 {
                rng.fill(&mut raw[b * 136 + 2..(b + 1) * 136]);
                raw[b * 136..b * 136 + 2].copy_from_slice(&D_BITS);
            }
            raw
        };

        let cases: [(
            GgmlType,
            &[u8],
            unsafe fn(&[u8], &Q8Activations, usize) -> f32,
        ); 6] = [
            (GgmlType::Q4K, &q4, dot_q4_k_q8),
            (GgmlType::Q5K, &q5, dot_q5_k_q8),
            (GgmlType::Q6K, &q6, dot_q6_k_q8),
            (GgmlType::Q8_0, &q8, dot_q8_0_q8),
            (GgmlType::IQ3s, &iq3, dot_iq3_s_q8),
            (GgmlType::IQ4xs, &iq4, dot_iq4_xs_q8),
        ];
        let mut worst = 0.0f32;
        for (ty, raw, kernel) in cases {
            let vals = dequantize(raw, ty, cols).unwrap();
            let want = dot_f32(&vals, &xq, cols);
            let got = unsafe { kernel(raw, &act, cols) };
            let err = (got - want).abs();
            worst = worst.max(err);
            assert!(
                err <= 2e-2,
                "{:?} q8 integer kernel: got {} want {} (abs err {})",
                ty,
                got,
                want,
                err
            );
        }
        eprintln!("q8 integer kernels: worst |err| = {:.3e}", worst);
    }

    /// A tiled prefill whose last tile is one token (m = 8k + 1, e.g. a
    /// 9-token prompt) must use GEMV for that tail, not the 2..=8 token
    /// multi-row kernels.
    #[test]
    fn tiled_matmul_handles_single_token_tail_tile() {
        let mut rng = Rng(0x9e3779b97f4a7c15);
        for ty in [GgmlType::Q4K, GgmlType::Q6K] {
            let bs = ty.bytes_per_block();
            let block_elems = ty.block_size();
            let cols = block_elems * 2;
            let rows = 128usize;
            let mut data = Vec::new();
            for _ in 0..rows * 2 {
                let mut blk = vec![0u8; bs];
                rng.fill(&mut blk);
                blk[0..2].copy_from_slice(&D_BITS);
                if ty == GgmlType::Q6K {
                    blk[bs - 2..].copy_from_slice(&D_BITS);
                } else {
                    blk[2..4].copy_from_slice(&DMIN_BITS);
                }
                data.extend(blk);
            }
            let t = QuantTensor::from_owned(data, ty, rows, cols).unwrap();
            let deq = t.dequantize();
            for m in [9usize, 17] {
                let a: Vec<f32> = (0..m * cols).map(|_| rng.f32()).collect();
                let got = t.matmul(&a, m);
                for tok in 0..m {
                    let xt = &a[tok * cols..(tok + 1) * cols];
                    for r in 0..rows {
                        let want = dot_f32(&deq[r * cols..(r + 1) * cols], xt, cols);
                        assert!(
                            (got[tok * rows + r] - want).abs() <= 5e-3,
                            "{:?} tiled m={} tok {} row {}: got {} want {}",
                            ty,
                            m,
                            tok,
                            r,
                            got[tok * rows + r],
                            want
                        );
                    }
                }
            }
        }
    }

    /// Multi-row prefill path must match the dequantise-then-dot reference for
    /// every K-quant it now feeds.
    #[test]
    fn multi_row_matmul_matches_dequant_for_k_quants() {
        let mut rng = Rng(0x13198a2e03707344);
        for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0] {
            let bs = ty.bytes_per_block();
            let block_elems = ty.block_size();
            let cols = block_elems * 2;
            let rows = 3usize;
            let mut data = Vec::new();
            for _ in 0..rows * 2 {
                let mut blk = vec![0u8; bs];
                rng.fill(&mut blk);
                if ty == GgmlType::Q6K {
                    blk[bs - 2..].copy_from_slice(&D_BITS);
                } else if ty == GgmlType::Q8_0 {
                    blk[0..2].copy_from_slice(&D_BITS);
                } else {
                    blk[0..2].copy_from_slice(&D_BITS);
                    blk[2..4].copy_from_slice(&DMIN_BITS);
                }
                data.extend(blk);
            }
            let t = QuantTensor::from_owned(data, ty, rows, cols).unwrap();
            let deq = t.dequantize();
            for m in 2..=8usize {
                let a: Vec<f32> = (0..m * cols).map(|_| rng.f32()).collect();
                let got = t.matmul(&a, m);
                let mut worst = 0.0f32;
                for tok in 0..m {
                    for r in 0..rows {
                        let want = dot_f32(
                            &deq[r * cols..(r + 1) * cols],
                            &a[tok * cols..(tok + 1) * cols],
                            cols,
                        );
                        worst = worst.max((got[tok * rows + r] - want).abs());
                    }
                }
                assert!(
                    worst <= 5e-3,
                    "{:?} multi-row m={}: worst abs err {}",
                    ty,
                    m,
                    worst
                );
            }
        }
    }

    /// IQ2_XXS prefill must reuse the packed-group decode without changing any
    /// token's result: the multi-row kernel is bit-identical to the per-token
    /// dot, so top-1 parity against the reference cannot move.
    #[test]
    fn iq2_xxs_multi_row_is_bit_identical_to_single_row() {
        let mut rng = Rng(0xa4093822299f31d0);
        let ty = GgmlType::IQ2xxxs;
        let bs = ty.bytes_per_block();
        let cols = ty.block_size() * 2;
        let rows = 3usize;
        let mut data = Vec::new();
        for _ in 0..rows * 2 {
            let mut blk = vec![0u8; bs];
            rng.fill(&mut blk[2..]);
            blk[0..2].copy_from_slice(&D_BITS);
            data.extend(blk);
        }
        let t = QuantTensor::from_owned(data, ty, rows, cols).unwrap();
        for m in [2usize, 4, 8, 16, 32] {
            let a: Vec<f32> = (0..m * cols).map(|_| rng.f32()).collect();
            let got = t.matmul(&a, m);
            for tok in 0..m {
                for r in 0..rows {
                    let want = t.dot_row(r, &a[tok * cols..(tok + 1) * cols]);
                    assert_eq!(
                        got[tok * rows + r].to_bits(),
                        want.to_bits(),
                        "IQ2_XXS m={} tok={} row={}: multi-row {} single-row {}",
                        m,
                        tok,
                        r,
                        got[tok * rows + r],
                        want
                    );
                }
            }
        }
    }

    /// Synthetic shape sweep for the shape-aware tiling rule.
    ///
    /// Ignored by default because it is a measurement. Run once per arm:
    /// `FERRISRES_TILING=on  cargo test --release --lib shape_aware_sweep -- --ignored --nocapture`
    /// `FERRISRES_TILING=off cargo test --release --lib shape_aware_sweep -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn shape_aware_sweep() {
        let mut rng = Rng(0x243f6a8885a308d3);
        let cases: Vec<(GgmlType, usize, usize, Vec<usize>)> = vec![
            // HC up projection (Qwen4: 8192 x 256), HC down/inject (260 x 8192).
            (
                GgmlType::IQ2xxxs,
                8192,
                256,
                vec![1, 2, 3, 4, 5, 6, 8, 16, 32, 64, 126],
            ),
            (
                GgmlType::IQ2xxxs,
                260,
                8192,
                vec![1, 2, 3, 5, 8, 16, 32, 64, 126],
            ),
            // Routed expert slice (512 x 2048 gate/up, 2048 x 512 down).
            (GgmlType::IQ2xxxs, 512, 2048, vec![1, 2, 3, 4, 5, 6, 8, 16]),
            (GgmlType::IQ2xxxs, 2048, 512, vec![1, 2, 3, 4, 5, 6, 8, 16]),
            // Dense projection (8192 x 2048).
            (GgmlType::IQ2xxxs, 8192, 2048, vec![1, 2, 3, 5, 8, 16, 32]),
            // K-quant variants of the narrow HC-up shape and an expert slice.
            (GgmlType::Q4K, 8192, 256, vec![1, 2, 3, 4, 5, 6, 8, 16]),
            (GgmlType::Q4K, 512, 2048, vec![1, 2, 3, 4, 5, 6, 8]),
            (GgmlType::Q5K, 8192, 256, vec![1, 2, 3, 4, 5, 6, 8]),
            (GgmlType::Q6K, 8192, 256, vec![1, 2, 3, 4, 5, 6, 8]),
            (GgmlType::Q8_0, 8192, 256, vec![1, 2, 3, 4, 5, 6, 8]),
            (GgmlType::Q8_0, 512, 2048, vec![1, 2, 3, 4, 5, 6, 8]),
        ];
        let mode = std::env::var("FERRISRES_TILING").unwrap_or_else(|_| "auto".into());
        eprintln!("shape_aware_sweep tiling={}", mode);
        eprintln!("type rows cols m GMAC/s");
        for (ty, rows, cols, ms) in cases {
            let bs = ty.bytes_per_block();
            let be = ty.block_size();
            let mut data = Vec::with_capacity(rows * cols / be * bs);
            for _ in 0..rows * cols / be {
                let mut blk = vec![0u8; bs];
                rng.fill(&mut blk);
                match ty {
                    GgmlType::Q6K => blk[bs - 2..].copy_from_slice(&D_BITS),
                    GgmlType::Q8_0 => blk[0..2].copy_from_slice(&D_BITS),
                    GgmlType::IQ2xxxs => blk[0..2].copy_from_slice(&D_BITS),
                    _ => {
                        blk[0..2].copy_from_slice(&D_BITS);
                        blk[2..4].copy_from_slice(&DMIN_BITS);
                    }
                }
                data.extend(blk);
            }
            let t = QuantTensor::from_owned(data, ty, rows, cols).unwrap();
            for m in ms {
                let a: Vec<f32> = (0..m * cols).map(|_| rng.f32()).collect();
                let macs = (rows * cols * m) as u64;
                let iters: u32 = if macs >= 400_000_000 {
                    1
                } else if macs >= 80_000_000 {
                    3
                } else {
                    10
                };
                let mut sink = 0.0f32;
                sink += t.matmul(&a, m)[0]; // warm-up
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    sink += t.matmul(&a, m)[0];
                }
                let secs = t0.elapsed().as_secs_f64();
                let gmacs = (iters as f64 * macs as f64) / secs / 1e9;
                eprintln!(
                    "{:?} {} {} {} {:.3} (sink {:.3})",
                    ty,
                    rows,
                    cols,
                    m,
                    gmacs,
                    sink % 7.0
                );
            }
        }
    }

    /// Throughput A/B for the IQ2_XXS multi-row window.
    ///
    /// Ignored by default because it is a measurement, not an assertion. Run:
    /// `cargo test --release --lib iq2_xxs_multirow_throughput -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn iq2_xxs_multirow_throughput() {
        let mut rng = Rng(0x243f6a8885a308d3);
        let ty = GgmlType::IQ2xxxs;
        let bs = ty.bytes_per_block();
        let cols = ty.block_size() * 8; // 8 super-blocks
        let rows = 512usize;
        let mut data = Vec::with_capacity(rows * cols / ty.block_size() * bs);
        for _ in 0..rows * cols / ty.block_size() {
            let mut blk = vec![0u8; bs];
            rng.fill(&mut blk[2..]);
            blk[0..2].copy_from_slice(&D_BITS);
            data.extend(blk);
        }
        let t = QuantTensor::from_owned(data, ty, rows, cols).unwrap();
        for m in [2usize, 4, 8, 16, 32, 64] {
            let a: Vec<f32> = (0..m * cols).map(|_| rng.f32()).collect();
            let iters = if m <= 8 { 40 } else { 10 };
            let t0 = std::time::Instant::now();
            let mut sink = 0.0f32;
            for _ in 0..iters {
                let out = t.matmul(&a, m);
                sink += out[0];
            }
            let multi = t0.elapsed();
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                for tok in 0..m {
                    let x = &a[tok * cols..(tok + 1) * cols];
                    for r in 0..rows {
                        sink += t.dot_row(r, x);
                    }
                }
            }
            let single = t1.elapsed();
            let gmacs =
                |d: std::time::Duration| (iters * m * rows * cols) as f64 / d.as_secs_f64() / 1e9;
            eprintln!(
                "m={} multirow={:.3} GMAC/s single={:.3} GMAC/s speedup={:.2}x (sink {:.1})",
                m,
                gmacs(multi),
                gmacs(single),
                gmacs(multi) / gmacs(single),
                sink % 7.0
            );
        }
    }

    /// K-quant multi-row kernels must reproduce the per-token dot exactly: the
    /// decode is hoisted but every token keeps the single-row accumulation
    /// order, so top-1 parity against the reference cannot move.
    #[test]
    fn k_quant_multi_row_is_bit_identical_to_single_row() {
        let mut rng = Rng(0x452821e638d01377);
        for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0] {
            let bs = ty.bytes_per_block();
            let block_elems = ty.block_size();
            // 512 columns is a multiple of 256 for every type here, so the
            // AVX2 multi-row dispatch is actually exercised (Q8_0 blocks are
            // 32 values, the K-quants 256).
            let cols = 512usize;
            let rows = 3usize;
            let mut data = Vec::new();
            for _ in 0..rows * cols / block_elems {
                let mut blk = vec![0u8; bs];
                rng.fill(&mut blk);
                if ty == GgmlType::Q6K {
                    blk[bs - 2..].copy_from_slice(&D_BITS);
                } else if ty == GgmlType::Q8_0 {
                    blk[0..2].copy_from_slice(&D_BITS);
                } else {
                    blk[0..2].copy_from_slice(&D_BITS);
                    blk[2..4].copy_from_slice(&DMIN_BITS);
                }
                data.extend(blk);
            }
            let t = QuantTensor::from_owned(data, ty, rows, cols).unwrap();
            for m in [2usize, 4, 8, 16, 32] {
                let a: Vec<f32> = (0..m * cols).map(|_| rng.f32()).collect();
                let got = t.matmul(&a, m);
                for tok in 0..m {
                    for r in 0..rows {
                        let want = t.dot_row(r, &a[tok * cols..(tok + 1) * cols]);
                        assert_eq!(
                            got[tok * rows + r].to_bits(),
                            want.to_bits(),
                            "{:?} m={} tok={} row={}: multi-row {} single-row {}",
                            ty,
                            m,
                            tok,
                            r,
                            got[tok * rows + r],
                            want
                        );
                    }
                }
            }
        }
    }

    /// The auto rule must reproduce the measured geometry, not a guess: types
    /// without a shared-decode kernel and tiny row passes stay token-outer.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn auto_tiling_rule_matches_measured_geometry() {
        if !has_avx2_fma() {
            return;
        }
        // Losing shapes measured on gw.
        assert!(!should_tile(GgmlType::IQ2xs, 512, 2048, 8));
        assert!(!should_tile(GgmlType::IQ2xs, 2048, 512, 4));
        assert!(!should_tile(GgmlType::IQ2s, 2048, 512, 4));
        assert!(!should_tile(GgmlType::F32, 256, 2048, 8));
        assert!(!should_tile(GgmlType::Bf16, 512, 2048, 8));
        assert!(!should_tile(GgmlType::Q6K, 64, 2048, 8));
        assert!(!should_tile(GgmlType::Q6K, 64, 2048, 126));
        // A 5-token batch keeps the large matrices on token-outer; small
        // expert slices may still tile.
        assert!(!should_tile(GgmlType::IQ2xxxs, 8192, 2048, 5));
        assert!(should_tile(GgmlType::Q6K, 512, 2048, 5));
        assert!(should_tile(GgmlType::Q6K, 2048, 512, 3));
        // Q8_0 has a kernel but measured no gain.
        assert!(!should_tile(GgmlType::Q8_0, 8192, 256, 8));
        // Winning shapes: shared decode, enough outputs per pass, m >= 6.
        assert!(should_tile(GgmlType::IQ2xxxs, 512, 2048, 8));
        assert!(should_tile(GgmlType::Q6K, 512, 2048, 6));
        assert!(should_tile(GgmlType::Q5K, 260, 8192, 8));
        assert!(should_tile(GgmlType::Q6K, 12288, 2048, 126));
        assert!(should_tile(GgmlType::Q5K, 8192, 256, 126));
        // Column counts that do not reach the multi-row kernel stay token-outer.
        assert!(!should_tile(GgmlType::Q4K, 8192, 100, 8));
    }

    /// The auto rule must still be bit-identical to the single-row path.
    #[test]
    fn auto_tiling_is_bit_identical_to_single_row() {
        let mut rng = Rng(0x452821e638d01377);
        for ty in [GgmlType::Q4K, GgmlType::Q6K, GgmlType::IQ2xxxs] {
            let bs = ty.bytes_per_block();
            let block_elems = ty.block_size();
            let cols = 512usize;
            let rows = 128usize;
            let mut data = Vec::new();
            for _ in 0..rows * cols / block_elems {
                let mut blk = vec![0u8; bs];
                rng.fill(&mut blk);
                match ty {
                    GgmlType::Q6K => blk[bs - 2..].copy_from_slice(&D_BITS),
                    GgmlType::Q8_0 | GgmlType::IQ2xxxs => blk[0..2].copy_from_slice(&D_BITS),
                    _ => {
                        blk[0..2].copy_from_slice(&D_BITS);
                        blk[2..4].copy_from_slice(&DMIN_BITS);
                    }
                }
                data.extend(blk);
            }
            let t = QuantTensor::from_owned(data, ty, rows, cols).unwrap();
            for m in [2usize, 5, 8, 16, 24] {
                let a: Vec<f32> = (0..m * cols).map(|_| rng.f32()).collect();
                let got = t.matmul(&a, m);
                for tok in 0..m {
                    for r in 0..rows {
                        let want = t.dot_row(r, &a[tok * cols..(tok + 1) * cols]);
                        assert_eq!(
                            got[tok * rows + r].to_bits(),
                            want.to_bits(),
                            "{:?} m={} tok={} row={}",
                            ty,
                            m,
                            tok,
                            r
                        );
                    }
                }
            }
        }
    }

    /// Throughput A/B for the K-quant multi-row window: tiled multi-row
    /// `matmul` against one fused dot per token.
    ///
    /// Ignored by default because it is a measurement, not an assertion. Run:
    /// `cargo test --release --lib k_quant_multirow_throughput -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn k_quant_multirow_throughput() {
        let mut rng = Rng(0x243f6a8885a308d3);
        let cols = 256 * 8; // 8 super-blocks
        let rows = 512usize;
        for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0] {
            let bs = ty.bytes_per_block();
            let block_elems = ty.block_size();
            let mut data = Vec::with_capacity(rows * cols / block_elems * bs);
            for _ in 0..rows * cols / block_elems {
                let mut blk = vec![0u8; bs];
                rng.fill(&mut blk);
                if ty == GgmlType::Q6K {
                    blk[bs - 2..].copy_from_slice(&D_BITS);
                } else if ty == GgmlType::Q8_0 {
                    blk[0..2].copy_from_slice(&D_BITS);
                } else {
                    blk[0..2].copy_from_slice(&D_BITS);
                    blk[2..4].copy_from_slice(&DMIN_BITS);
                }
                data.extend(blk);
            }
            let t = QuantTensor::from_owned(data, ty, rows, cols).unwrap();
            for m in [4usize, 8, 16, 32] {
                let a: Vec<f32> = (0..m * cols).map(|_| rng.f32()).collect();
                let iters = if m <= 8 { 20 } else { 8 };
                let t0 = std::time::Instant::now();
                let mut sink = 0.0f32;
                for _ in 0..iters {
                    let out = t.matmul(&a, m);
                    sink += out[0];
                }
                let multi = t0.elapsed();
                let t1 = std::time::Instant::now();
                for _ in 0..iters {
                    for tok in 0..m {
                        let x = &a[tok * cols..(tok + 1) * cols];
                        for r in 0..rows {
                            sink += t.dot_row(r, x);
                        }
                    }
                }
                let single = t1.elapsed();
                let gmacs = |d: std::time::Duration| {
                    (iters * m * rows * cols) as f64 / d.as_secs_f64() / 1e9
                };
                eprintln!(
                    "{:?} m={} multirow={:.3} GMAC/s single={:.3} GMAC/s speedup={:.2}x (sink {:.1})",
                    ty,
                    m,
                    gmacs(multi),
                    gmacs(single),
                    gmacs(multi) / gmacs(single),
                    sink % 7.0
                );
            }
        }
    }

    /// Hand-built Q5_K block with known dequantised values (independent of
    /// `dequantize_q5_k`). Layout: d(2) dmin(2) scales(12) qh(32) qs(128).
    ///
    /// `d` is the super-block scale; the low/high nibbles and `qh` bits are
    /// chosen so each 64-element group exercises a different mask. The `qh`
    /// window is intentionally read at a fixed offset for every group: bits 2,
    /// 6 and 7 are set in `qh[0]`, while `qh[8..]` stay zero, so an
    /// implementation that advances the `qh` base per group fails.
    fn golden_q5_k_block(d: f32) -> Vec<u8> {
        let mut raw = vec![0u8; 176];
        raw[0..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        raw[2..4].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());

        // scales[0..8] = low 6-bit scales for j=0..3 and minima for j=0..3.
        // scales[8..12] = scales for j=4..7 (low nibble), minima high nibble 0.
        raw[4] = 1; // j=0 sc
        raw[5] = 2; // j=1 sc
        raw[6] = 3; // j=2 sc
        raw[7] = 4; // j=3 sc
        raw[8..12].fill(0); // minima for j<4
        raw[12] = 5; // j=4 sc
        raw[13] = 6; // j=5 sc
        raw[14] = 7; // j=6 sc
        raw[15] = 8; // j=7 sc

        // bit2 = u1 of group 1, bit6 = u1 of group 3, bit7 = u2 of group 3.
        raw[16] = 0b1100_0100;

        // First quant byte of each group: g0..g3.
        raw[48] = 0x35; // low 5, high 3
        raw[80] = 0x42; // low 2, high 4
        raw[112] = 0x21; // low 1, high 2
        raw[144] = 0x13; // low 3, high 1
        raw
    }

    /// Non-zero expected values for `golden_q5_k_block(1.0)`, by index.
    const Q5_K_GOLDEN: [(usize, f32); 8] = [
        (0, 5.0),     // d1 * (5 + 0)
        (32, 6.0),    // d2 * (3 + 0)
        (64, 54.0),   // d1 * (2 + 16)   high bit via qh[0] & 4
        (96, 16.0),   // d2 * (4 + 0)
        (128, 5.0),   // d1 * (1 + 0)
        (160, 12.0),  // d2 * (2 + 0)
        (192, 133.0), // d1 * (3 + 16)   high bit via qh[0] & 64
        (224, 136.0), // d2 * (1 + 16)   high bit via qh[0] & 128
    ];

    #[test]
    fn q5_k_golden_vector_matches_spec() {
        let raw = golden_q5_k_block(1.0);
        let vals = dequantize(&raw, GgmlType::Q5K, 256).expect("golden Q5_K dequantises");
        assert_eq!(vals.len(), 256);
        for (idx, want) in Q5_K_GOLDEN {
            assert!(
                (vals[idx] - want).abs() <= 1e-4,
                "dequant[{}] = {}, want {}",
                idx,
                vals[idx],
                want
            );
        }
        for (i, &v) in vals.iter().enumerate() {
            if !Q5_K_GOLDEN.iter().any(|(j, _)| *j == i) {
                assert_eq!(v, 0.0, "unexpected value at index {}", i);
            }
        }

        let mut x = vec![0.0f32; 256];
        for (idx, _) in Q5_K_GOLDEN {
            x[idx] = 1.0;
        }
        // 5 + 6 + 54 + 16 + 5 + 12 + 133 + 136
        let got = dot_q5_k(&raw, &x, 256);
        assert!(
            (got - 367.0).abs() <= 1e-3,
            "golden dot = {}, want 367",
            got
        );
    }

    #[test]
    fn q5_k_multi_block_row_stride() {
        // Three consecutive blocks with d = 1, 2, 3. A row-stride bug reads the
        // wrong block for rows 1 and 2; each row's dot must scale with its own d.
        let factors = [1.0f32, 2.0, 3.0];
        let mut data = Vec::new();
        for f in factors {
            data.extend(golden_q5_k_block(f));
        }
        let t = QuantTensor::from_owned(data, GgmlType::Q5K, factors.len(), 256).unwrap();
        let mut x = vec![0.0f32; 256];
        for (idx, _) in Q5_K_GOLDEN {
            x[idx] = 1.0;
        }
        let got = t.gemv(&x);
        for (r, f) in factors.iter().enumerate() {
            let want = 367.0 * f;
            assert!(
                (got[r] - want).abs() <= 1e-3,
                "row {}: got {}, want {} (d={})",
                r,
                got[r],
                want,
                f
            );
        }
    }

    /// IQ2 block that decodes to a constant `d` in every lane: d is the
    /// super-block scale, grid index 0 is all 0x08, and all signs/scales are
    /// zero, so `db = d * 0.125` and `08 * db = d`.
    fn golden_iq2_flat_block(ty: GgmlType, d: f32) -> Vec<u8> {
        let mut block = vec![0u8; ty.bytes_per_block()];
        block[0..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        block
    }

    fn assert_iq2_flat_multi_block(ty: GgmlType) {
        // Three consecutive blocks with d = 1, 2, 3. A row-stride bug reads the
        // wrong block for rows 1 and 2; each row's dot must scale with its d.
        let factors = [1.0f32, 2.0, 3.0];
        let mut data = Vec::new();
        for f in factors {
            data.extend(golden_iq2_flat_block(ty, f));
        }
        let t = QuantTensor::from_owned(data, ty, factors.len(), 256)
            .unwrap_or_else(|e| panic!("{:?} quant tensor validates: {}", ty, e));

        for (r, f) in factors.iter().enumerate() {
            let mut row = vec![0.0f32; 256];
            t.row_f32_into(r, &mut row);
            for (i, v) in row.iter().enumerate() {
                assert_eq!(
                    v.to_bits(),
                    f.to_bits(),
                    "{:?} row {} dequant[{}] = {}, want {}",
                    ty,
                    r,
                    i,
                    v,
                    f
                );
            }
        }

        let x = vec![1.0f32; 256];
        let got = t.gemv(&x);
        for (r, f) in factors.iter().enumerate() {
            let want = 256.0 * f;
            assert!(
                (got[r] - want).abs() <= 1e-3,
                "{:?} row {}: got {}, want {} (d={})",
                ty,
                r,
                got[r],
                want,
                f
            );
        }
    }

    #[test]
    fn iq2_xxs_multi_block_row_stride() {
        assert_iq2_flat_multi_block(GgmlType::IQ2xxxs);
    }

    #[test]
    fn iq2_xs_multi_block_row_stride() {
        assert_iq2_flat_multi_block(GgmlType::IQ2xs);
    }

    #[test]
    fn iq2_s_multi_block_row_stride() {
        assert_iq2_flat_multi_block(GgmlType::IQ2s);
    }


    /// Build a deterministic 98-byte IQ3_XXS block with the given f16 scale.
    fn iq3_xxs_block(d: f32) -> Vec<u8> {
        let mut raw = vec![0u8; 98];
        raw[0..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        for i in 0..64 {
            raw[2 + i] = ((i * 13 + 5) & 0xFF) as u8;
        }
        for i in 0..8 {
            let aux = ((i as u32) << 28) | ((0x0123_4567u32 * (i as u32 + 1)) & 0x0FFF_FFFF);
            raw[2 + 64 + 4 * i..2 + 68 + 4 * i].copy_from_slice(&aux.to_le_bytes());
        }
        raw
    }

    #[test]
    fn iq3_xxs_quant_tensor_validate_row_and_dot() {
        let raw = iq3_xxs_block(0.75);
        // Construction runs `validate`, so this asserts IQ3_XXS is accepted.
        let t = QuantTensor::from_owned(raw.clone(), GgmlType::IQ3xxxs, 1, 256)
            .expect("IQ3_XXS must pass validate");

        let mut row = vec![0.0f32; 256];
        t.row_f32_into(0, &mut row);
        let want = dequantize(&raw, GgmlType::IQ3xxxs, 256).unwrap();
        for (i, (&g, &w)) in row.iter().zip(want.iter()).enumerate() {
            assert!(g.is_finite(), "row[{}] not finite: {}", i, g);
            assert!((g - w).abs() <= 1e-5, "row[{}]: {} vs {}", i, g, w);
        }

        let x: Vec<f32> = (0..256).map(|i| ((i % 11) as f32 - 5.0) * 0.125).collect();
        let got = t.dot_row(0, &x);
        let expected = dot_f32(&want, &x, 256);
        assert!(got.is_finite(), "dot not finite: {}", got);
        assert!(
            (got - expected).abs() <= 1e-4 * expected.abs().max(1.0),
            "dot {} vs dequantised {}",
            got,
            expected
        );

        let mut out = [0.0f32; 1];
        t.gemv_into(&x, &mut out);
        assert!(out[0].is_finite());
        assert!((out[0] - expected).abs() <= 1e-4 * expected.abs().max(1.0));
    }

    #[test]
    fn iq3_xxs_multi_block_row_stride() {
        // Three rows with the same body but d = 1, 2, 3. A row-stride bug would
        // decode the wrong block for rows 1 and 2.
        let factors = [1.0f32, 2.0, 3.0];
        let mut data = Vec::new();
        for f in factors {
            data.extend(iq3_xxs_block(f));
        }
        let t = QuantTensor::from_owned(data, GgmlType::IQ3xxxs, factors.len(), 256).unwrap();
        let x: Vec<f32> = (0..256).map(|i| ((i % 13) as f32 - 6.0) * 0.0625).collect();
        let got = t.gemv(&x);

        let mut base = vec![0.0f32; 256];
        t.row_f32_into(0, &mut base);
        let unit = dot_f32(&base, &x, 256);
        for (r, f) in factors.iter().enumerate() {
            let want = unit * f;
            assert!(
                (got[r] - want).abs() <= 1e-4 * want.abs().max(1.0),
                "row {}: got {}, want {} (d={})",
                r,
                got[r],
                want,
                f
            );
        }
    }

    #[test]
    fn rejects_unsupported_ggml_type() {
        assert!(GgmlType::Q4K.supports_dequant());
        assert!(!GgmlType::Q3K.supports_dequant());
        // The mmap path must refuse Q3_K rather than decoding it as zeros, so
        // `load_gguf_model` falls back to the loud f32 loader.
        let err = QuantTensor::from_owned(vec![0u8; 110], GgmlType::Q3K, 1, 256)
            .expect_err("Q3_K must be rejected");
        assert!(err.contains("unsupported"), "unexpected error: {}", err);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_q4_q6_match_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        let mut rng = Rng(0x55aa55aa12344321);
        for _ in 0..8 {
            let mut raw4 = vec![0u8; 144 * 3];
            for b in 0..3 {
                rng.fill(&mut raw4[b * 144 + 4..(b + 1) * 144]);
                raw4[b * 144..b * 144 + 2].copy_from_slice(&D_BITS);
                raw4[b * 144 + 2..b * 144 + 4].copy_from_slice(&DMIN_BITS);
            }
            let x: Vec<f32> = (0..768).map(|_| rng.f32()).collect();
            let got = unsafe { dot_q4_k_avx2(&raw4, &x, 768) };
            let want = dot_q4_k(&raw4, &x, 768);
            assert!(rel(got, want) <= 1e-4, "q4 avx {} vs {}", got, want);

            let mut raw6 = vec![0u8; 210 * 3];
            for b in 0..3 {
                rng.fill(&mut raw6[b * 210..(b + 1) * 210 - 2]);
                raw6[(b + 1) * 210 - 2..(b + 1) * 210].copy_from_slice(&D_BITS);
            }
            let got = unsafe { dot_q6_k_avx2(&raw6, &x, 768) };
            let want = dot_q6_k(&raw6, &x, 768);
            assert!(rel(got, want) <= 1e-4, "q6 avx {} vs {}", got, want);
        }
    }

    #[test]
    fn fused_f16_gemv_matches_f32() {
        let mut rng = Rng(0xabcddcba98765432);
        let rows = 7;
        let cols = 64;
        let mut data = vec![0u8; rows * cols * 2];
        for c in data.chunks_exact_mut(2) {
            let v = half::f16::from_f32(rng.f32() * 2.0);
            c.copy_from_slice(&v.to_bits().to_le_bytes());
        }
        let t = QuantTensor::from_owned(data, GgmlType::F16, rows, cols).unwrap();
        let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();
        let got = t.gemv(&x);
        let deq = t.dequantize();
        for r in 0..rows {
            let want = dot_f32(&deq[r * cols..(r + 1) * cols], &x, cols);
            assert!(
                rel(got[r], want) <= 1e-3,
                "row {}: {} vs {}",
                r,
                got[r],
                want
            );
        }
    }

    #[test]
    fn slice_rows_views_stacked_experts() {
        // Stack of 3 experts, each 2 rows x 4 cols, stored as F16.
        let experts = 3usize;
        let per = 2usize;
        let cols = 4usize;
        let mut data = vec![0u8; experts * per * cols * 2];
        let mut val = 1.0f32;
        for chunk in data.chunks_exact_mut(2) {
            chunk.copy_from_slice(&half::f16::from_f32(val).to_bits().to_le_bytes());
            val += 1.0;
        }
        let stack = QuantTensor::from_owned(data, GgmlType::F16, experts * per, cols).unwrap();
        assert_eq!((stack.rows, stack.cols), (6, 4));
        for e in 0..experts {
            let view = stack.slice_rows(e * per, per).unwrap();
            assert_eq!((view.rows, view.cols), (per, cols));
            assert_eq!(
                view.dequantize(),
                stack.dequantize()[e * per * cols..(e + 1) * per * cols]
            );
        }
        assert!(stack.slice_rows(5, 2).is_err());
        assert!(stack.slice_rows(0, 0).is_err());
    }
}
