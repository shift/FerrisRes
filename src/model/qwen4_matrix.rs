//! Matrix views shared by the Qwen4 primitives.
//!
//! Tests and small references use plain f32 row-major matrices; the real model
//! uses memory-mapped [`QuantTensor`] views. Both implement the same GEMV so a
//! primitive does not care which one it received.

use crate::model::quant_gemv::QuantTensor;

/// A row-major `[rows, cols]` matrix that can multiply one activation vector.
#[derive(Debug, Clone, Copy)]
pub enum Qwen4Matrix<'a> {
    F32 {
        data: &'a [f32],
        rows: usize,
        cols: usize,
    },
    Quant(&'a QuantTensor),
}

impl<'a> Qwen4Matrix<'a> {
    pub fn f32(data: &'a [f32], rows: usize, cols: usize) -> Self {
        Self::F32 { data, rows, cols }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. } => *rows,
            Self::Quant(t) => t.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. } => *cols,
            Self::Quant(t) => t.cols,
        }
    }

    pub fn gemv_into(&self, x: &[f32], out: &mut [f32]) {
        let rows = self.rows();
        let cols = self.cols();
        assert!(x.len() >= cols, "gemv: activation too short");
        assert!(out.len() >= rows, "gemv: output too short");
        match self {
            Self::F32 { data, .. } => {
                for o in 0..rows {
                    let row = &data[o * cols..(o + 1) * cols];
                    let mut acc = 0.0f32;
                    for i in 0..cols {
                        acc += row[i] * x[i];
                    }
                    out[o] = acc;
                }
            }
            Self::Quant(t) => t.gemv_into(x, out),
        }
    }

    pub fn gemv(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows()];
        self.gemv_into(x, &mut out);
        out
    }

    pub fn validate(&self, rows: usize, cols: usize) -> bool {
        self.rows() == rows && self.cols() == cols
    }
}

/// A stack of `n_expert` row-major `[rows, cols]` matrices (GGUF `ne[2]`).
/// Expert `e` starts at `e * rows * cols`.
#[derive(Debug, Clone, Copy)]
pub enum Qwen4ExpertMatrix<'a> {
    F32 {
        data: &'a [f32],
        rows: usize,
        cols: usize,
        n_expert: usize,
    },
    Quant {
        tensor: &'a QuantTensor,
        rows: usize,
        cols: usize,
        n_expert: usize,
    },
}

impl<'a> Qwen4ExpertMatrix<'a> {
    pub fn f32(data: &'a [f32], rows: usize, cols: usize, n_expert: usize) -> Self {
        Self::F32 {
            data,
            rows,
            cols,
            n_expert,
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. } | Self::Quant { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. } | Self::Quant { cols, .. } => *cols,
        }
    }

    pub fn n_expert(&self) -> usize {
        match self {
            Self::F32 { n_expert, .. } | Self::Quant { n_expert, .. } => *n_expert,
        }
    }

    pub fn gemv_expert_into(&self, expert: usize, x: &[f32], out: &mut [f32]) {
        assert!(expert < self.n_expert(), "expert index out of range");
        let rows = self.rows();
        let cols = self.cols();
        assert!(x.len() >= cols, "expert gemv: activation too short");
        assert!(out.len() >= rows, "expert gemv: output too short");
        match self {
            Self::F32 { data, .. } => {
                let base = expert * rows * cols;
                for o in 0..rows {
                    let row = &data[base + o * cols..base + (o + 1) * cols];
                    let mut acc = 0.0f32;
                    for i in 0..cols {
                        acc += row[i] * x[i];
                    }
                    out[o] = acc;
                }
            }
            Self::Quant { tensor, .. } => {
                tensor.gemv_rows_into(x, out, expert * rows, rows);
            }
        }
    }

    /// Single-threaded expert GEMV; the MoE kernel parallelises over experts.
    pub fn gemv_expert_into_serial(&self, expert: usize, x: &[f32], out: &mut [f32]) {
        assert!(expert < self.n_expert(), "expert index out of range");
        let rows = self.rows();
        let cols = self.cols();
        assert!(x.len() >= cols, "expert gemv: activation too short");
        assert!(out.len() >= rows, "expert gemv: output too short");
        match self {
            Self::F32 { data, .. } => {
                let base = expert * rows * cols;
                for o in 0..rows {
                    let row = &data[base + o * cols..base + (o + 1) * cols];
                    let mut acc = 0.0f32;
                    for i in 0..cols {
                        acc += row[i] * x[i];
                    }
                    out[o] = acc;
                }
            }
            Self::Quant { tensor, .. } => {
                tensor.gemv_rows_into_serial(x, out, expert * rows, rows);
            }
        }
    }

    pub fn validate(&self, rows: usize, cols: usize, n_expert: usize) -> bool {
        self.rows() == rows && self.cols() == cols && self.n_expert() == n_expert
    }
}
