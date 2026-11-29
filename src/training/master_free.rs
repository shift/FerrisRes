//! Prototype: train a ternary model with no continuous per-weight state.
//!
//! The shipping `--precision ternary` path (`train_loop`) keeps an f32 master
//! copy of every weight, derives the quantised forward copy, and lets Adam
//! update the master. That master is three times the size of the ternary
//! weights and dominates the checkpoint. This module explores two alternatives
//! that keep only the per-group scales (one f32 per 64 weights) as continuous
//! parameters:
//!
//! * [`TernaryUpdate::Discrete`] — weights live in `{-1, 0, +1}`. The
//!   straight-through gradient is used for a stateless, thresholded sign step on
//!   each integer weight plus an analytic gradient step on the group scale.
//! * [`TernaryUpdate::Adapter`] — the base ternary weights (and their scales)
//!   are frozen at initialisation; a rank-`r` f32 adapter `A·B` per ternarised
//!   matrix carries the learning.
//!
//! Nothing here is wired into a shipped code path: `--ternary-update ste` (the
//! default) still runs [`super::train_loop::run`] unchanged. The only entry
//! point is [`run`], selected by an explicit CLI flag.
//!
//! # Exact discrete rule
//!
//! Let `q_i ∈ {-1, 0, +1}` and `s_g` be the scale of the group containing `i`.
//! Writing `w_i = q_i·s_g`, the straight-through gradient `g_i = ∂L/∂w_i`
//! (computed on the dequantised forward weights) gives
//!
//! ```text
//! q_i ← clamp(q_i − sign(g_i) · 1[ |g_i| > τ · rms(g) ], −1, +1)
//! s_g ← Adam( s_g, Σ_{i∈g} q_i · g_i )
//! ```
//!
//! where `rms(g)` is the root-mean-square of the current tensor's gradient and
//! `τ = 1.0` by default. This is the prompt's
//! `round((w·s − lr·g)/s)` re-quantisation expressed in quantisation units,
//! with the step size fixed at one unit and the effective `lr·|g|/s` replaced by
//! the dimensionless threshold `τ`. The threshold is what keeps a single step
//! from moving every weight: with a Gaussian gradient about 32% of weights
//! exceed `1·rms`, so the step is sparse and comparable to the `0.5·s` rounding
//! boundary of the master-latent path. Nothing continuous is stored per weight;
//! the only per-weight state is the `i8`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::str::FromStr;

use crate::error::{FerrisResError, Result};

use super::f32_trainer::{F32Config, F32Model, Gradients};
use super::ternary::{self, TernaryConfig, TernaryTensor};
use super::train_loop::{TrainOptions, TrainReport};

/// Which master-free rule to run. [`TernaryUpdate::Ste`] is the unchanged
/// shipping behaviour and is handled by `train_loop`, never by this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TernaryUpdate {
    /// Today's path: f32 latent master + straight-through estimator.
    Ste,
    /// Integer weights updated directly; only group scales are continuous.
    Discrete,
    /// Frozen ternary base plus a low-rank f32 adapter per matrix.
    Adapter,
}

impl TernaryUpdate {
    pub fn as_str(self) -> &'static str {
        match self {
            TernaryUpdate::Ste => "ste",
            TernaryUpdate::Discrete => "discrete",
            TernaryUpdate::Adapter => "adapter",
        }
    }
}

impl FromStr for TernaryUpdate {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "ste" => Ok(TernaryUpdate::Ste),
            "discrete" => Ok(TernaryUpdate::Discrete),
            "adapter" => Ok(TernaryUpdate::Adapter),
            other => Err(format!(
                "--ternary-update must be `ste`, `discrete` or `adapter`, got {:?}",
                other
            )),
        }
    }
}

/// Default gradient threshold for [`discrete_weight_step`], in units of the
/// tensor's gradient RMS.
pub const DEFAULT_DISCRETE_THRESHOLD: f32 = 1.0;
/// Default adapter rank for [`TernaryUpdate::Adapter`].
pub const DEFAULT_ADAPTER_RANK: usize = 8;

const ADAM_BETA1: f32 = 0.9;
const ADAM_BETA2: f32 = 0.999;
const ADAM_EPS: f32 = 1e-8;
const CHECKPOINT_MAGIC: &[u8; 8] = b"FRMFREE1";

/// Configuration for a master-free run.
#[derive(Debug, Clone, Copy)]
pub struct MasterFreeConfig {
    pub update: TernaryUpdate,
    pub group_size: usize,
    /// Threshold τ for the discrete rule (`|g| > τ·rms(g)`).
    pub discrete_threshold: f32,
    /// Adapter rank for [`TernaryUpdate::Adapter`].
    pub adapter_rank: usize,
}

impl Default for MasterFreeConfig {
    fn default() -> Self {
        Self {
            update: TernaryUpdate::Discrete,
            group_size: ternary::DEFAULT_GROUP_SIZE,
            discrete_threshold: DEFAULT_DISCRETE_THRESHOLD,
            adapter_rank: DEFAULT_ADAPTER_RANK,
        }
    }
}

/// One ternarised matrix: integer weights, per-group scales and optional
/// low-rank adapter state.
#[derive(Debug, Clone)]
struct QuantTensor {
    name: String,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    q: Vec<i8>,
    scales: Vec<f32>,
    /// Adam moments for the scales (1 per group, not per weight).
    scale_m: Vec<f32>,
    scale_v: Vec<f32>,
    adapter: Option<Adapter>,
}

#[derive(Debug, Clone)]
struct Adapter {
    rank: usize,
    /// `[in_dim, rank]`, row-major.
    a: Vec<f32>,
    /// `[rank, out_dim]`, row-major.
    b: Vec<f32>,
    a_m: Vec<f32>,
    a_v: Vec<f32>,
    b_m: Vec<f32>,
    b_v: Vec<f32>,
}

/// Adam state for the non-ternarised tensors only. The ternarised tensors have
/// no per-weight moments, which is the whole point of the prototype.
struct DenseAdam {
    offsets: HashMap<String, (usize, usize)>,
    m: Vec<f32>,
    v: Vec<f32>,
}

/// Master-free training state: canonical integer weights and scales plus Adam
/// for the dense parameters (norms, embedding, head, router, scalars).
pub struct MasterFreeTrainer {
    mode: TernaryUpdate,
    threshold: f32,
    t: u32,
    tensors: Vec<QuantTensor>,
    index: HashMap<String, usize>,
    dense: DenseAdam,
}

impl MasterFreeTrainer {
    /// Build canonical state from the freshly initialised f32 model. The model
    /// is modified in place to hold the dequantised forward weights.
    pub fn new(config: MasterFreeConfig, model: &mut F32Model) -> Self {
        let mut tensors = Vec::new();
        let mut index = HashMap::new();
        let mut dense_names = Vec::new();
        let mut dense_len = 0usize;

        for (name, values) in model.tensors() {
            if ternary::should_quantise_tensor(&name) {
                let (in_dim, out_dim) = tensor_shape(&name, &model.config).expect("known shape");
                assert_eq!(
                    in_dim * out_dim,
                    values.len(),
                    "tensor `{}` has {} elements, shape {}x{}",
                    name,
                    values.len(),
                    in_dim,
                    out_dim
                );
                let ternary_config = TernaryConfig::with_group_size(config.group_size);
                let quantised = TernaryTensor::quantise(values, ternary_config);
                let groups = quantised.scales.len();
                let adapter = (config.update == TernaryUpdate::Adapter).then(|| {
                    let seed = fnv1a(&name);
                    let mut a = vec![0.0f32; in_dim * config.adapter_rank];
                    // Deterministic small init; B stays zero so the adapter
                    // starts as the identity correction (ΔW = 0).
                    fill_uniform(&mut a, 1.0 / ((in_dim * config.adapter_rank) as f32).sqrt(), seed);
                    Adapter {
                        rank: config.adapter_rank,
                        a,
                        b: vec![0.0; config.adapter_rank * out_dim],
                        a_m: vec![0.0; in_dim * config.adapter_rank],
                        a_v: vec![0.0; in_dim * config.adapter_rank],
                        b_m: vec![0.0; config.adapter_rank * out_dim],
                        b_v: vec![0.0; config.adapter_rank * out_dim],
                    }
                });
                index.insert(name.clone(), tensors.len());
                tensors.push(QuantTensor {
                    name,
                    in_dim,
                    out_dim,
                    group_size: config.group_size,
                    q: quantised.values,
                    scales: quantised.scales,
                    scale_m: vec![0.0; groups],
                    scale_v: vec![0.0; groups],
                    adapter,
                });
            } else {
                dense_names.push(name);
                dense_len += values.len();
            }
        }

        let mut offsets = HashMap::new();
        let mut off = 0usize;
        for name in dense_names {
            let len = model
                .tensors()
                .iter()
                .find(|(n, _)| n == &name)
                .map(|(_, v)| v.len())
                .expect("dense tensor exists");
            offsets.insert(name, (off, len));
            off += len;
        }
        assert_eq!(off, dense_len);

        let trainer = Self {
            mode: config.update,
            threshold: config.discrete_threshold,
            t: 0,
            tensors,
            index,
            dense: DenseAdam {
                offsets,
                m: vec![0.0; dense_len],
                v: vec![0.0; dense_len],
            },
        };
        trainer.materialise(model);
        trainer
    }

    /// Write the forward weights for every ternarised tensor into `model`.
    /// Dense tensors are already canonical and untouched.
    pub fn materialise(&self, model: &mut F32Model) {
        for (name, values) in model.tensors_mut() {
            if let Some(&i) = self.index.get(&name) {
                let qt = &self.tensors[i];
                for (j, v) in values.iter_mut().enumerate() {
                    *v = qt.q[j] as f32 * qt.scales[j / qt.group_size];
                }
                if let Some(adapter) = &qt.adapter {
                    add_adapter(qt.in_dim, qt.out_dim, adapter, values);
                }
            }
        }
    }

    /// One optimizer step. `grads` are the straight-through gradients with
    /// respect to the forward weights just materialised.
    pub fn step(&mut self, model: &mut F32Model, grads: &Gradients, lr: f32) {
        self.t += 1;
        let bc1 = 1.0 - ADAM_BETA1.powi(self.t as i32);
        let bc2 = 1.0 - ADAM_BETA2.powi(self.t as i32);

        let grad_tensors = grads.tensors();
        let grad_map: HashMap<&str, &[f32]> = grad_tensors
            .iter()
            .map(|(name, values)| (name.as_str(), *values))
            .collect();

        // Dense parameters: ordinary Adam.
        {
            let dense = &mut self.dense;
            for (name, values) in model.tensors_mut() {
                if let Some(&(off, len)) = dense.offsets.get(name.as_str()) {
                    let g = grad_map[name.as_str()];
                    assert_eq!(g.len(), len);
                    adam_update_slice(
                        values,
                        &g[..len],
                        &mut dense.m[off..off + len],
                        &mut dense.v[off..off + len],
                        lr,
                        bc1,
                        bc2,
                    );
                }
            }
        }

        match self.mode {
            TernaryUpdate::Ste => unreachable!("ste is handled by train_loop"),
            TernaryUpdate::Discrete => {
                for qt in &mut self.tensors {
                    let g = grad_map[qt.name.as_str()];
                    let scale_grad = scale_gradient(&qt.q, g, qt.group_size);
                    discrete_weight_step(&mut qt.q, g, self.threshold);
                    for (s, (gs, (m, v))) in qt.scales.iter_mut().zip(
                        scale_grad
                            .iter()
                            .zip(qt.scale_m.iter_mut().zip(qt.scale_v.iter_mut())),
                    ) {
                        adam_update_scalar(s, *gs, m, v, lr, bc1, bc2);
                    }
                }
            }
            TernaryUpdate::Adapter => {
                for qt in &mut self.tensors {
                    let adapter = qt.adapter.as_mut().expect("adapter state");
                    let g = grad_map[qt.name.as_str()];
                    let (ga, gb) =
                        adapter_gradients(&adapter.a, &adapter.b, g, qt.in_dim, qt.out_dim, adapter.rank);
                    adam_update_slice(
                        &mut adapter.a,
                        &ga,
                        &mut adapter.a_m,
                        &mut adapter.a_v,
                        lr,
                        bc1,
                        bc2,
                    );
                    adam_update_slice(
                        &mut adapter.b,
                        &gb,
                        &mut adapter.b_m,
                        &mut adapter.b_v,
                        lr,
                        bc1,
                        bc2,
                    );
                }
            }
        }

        self.materialise(model);
    }

    /// Fraction of zero integer weights per stored layer. Logged for every arm
    /// so a rule that collapses most weights to zero is visible.
    pub fn zero_fractions(&self) -> Vec<f32> {
        let mut out = Vec::new();
        for layer in 0..64 {
            let prefix = format!("layer{}.", layer);
            let mut zeros = 0usize;
            let mut total = 0usize;
            let mut seen = false;
            for qt in &self.tensors {
                if qt.name.starts_with(&prefix) {
                    seen = true;
                    zeros += qt.q.iter().filter(|&&v| v == 0).count();
                    total += qt.q.len();
                }
            }
            if !seen {
                break;
            }
            out.push(if total == 0 {
                0.0
            } else {
                zeros as f32 / total as f32
            });
        }
        out
    }

    /// Counts used by the storage report.
    fn counts(&self) -> (usize, usize, usize) {
        let ternary_weights: usize = self.tensors.iter().map(|t| t.q.len()).sum();
        let groups: usize = self.tensors.iter().map(|t| t.scales.len()).sum();
        let adapter_parameters: usize = self
            .tensors
            .iter()
            .filter_map(|t| t.adapter.as_ref())
            .map(|a| a.a.len() + a.b.len())
            .sum();
        (ternary_weights, groups, adapter_parameters)
    }

    /// Write the canonical weights (no Adam state) in a compact prototype
    /// format: i8 + f32 scales for ternary tensors, f32 for the rest.
    fn write_checkpoint(&self, path: &Path, model: &F32Model, step: u64) -> Result<u64> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        w.write_all(CHECKPOINT_MAGIC)?;
        write_u32(&mut w, 1)?;
        write_u32(&mut w, step as u32)?;
        write_u32(&mut w, match self.mode {
            TernaryUpdate::Ste => 0,
            TernaryUpdate::Discrete => 1,
            TernaryUpdate::Adapter => 2,
        })?;
        let tensors = model.tensors();
        write_u32(&mut w, tensors.len() as u32)?;
        for (name, values) in tensors {
            write_u32(&mut w, name.len() as u32)?;
            w.write_all(name.as_bytes())?;
            match self.index.get(&name) {
                Some(&i) => {
                    let qt = &self.tensors[i];
                    w.write_all(&[1u8])?;
                    write_u32(&mut w, qt.group_size as u32)?;
                    write_u32(&mut w, qt.q.len() as u32)?;
                    let bytes: Vec<u8> = qt.q.iter().map(|&v| v as u8).collect();
                    w.write_all(&bytes)?;
                    write_u32(&mut w, qt.scales.len() as u32)?;
                    for &s in &qt.scales {
                        w.write_all(&s.to_le_bytes())?;
                    }
                    match &qt.adapter {
                        Some(adapter) => {
                            w.write_all(&[1u8])?;
                            write_u32(&mut w, adapter.rank as u32)?;
                            write_u32(&mut w, adapter.a.len() as u32)?;
                            for &v in &adapter.a {
                                w.write_all(&v.to_le_bytes())?;
                            }
                            write_u32(&mut w, adapter.b.len() as u32)?;
                            for &v in &adapter.b {
                                w.write_all(&v.to_le_bytes())?;
                            }
                        }
                        None => w.write_all(&[0u8])?,
                    }
                }
                None => {
                    w.write_all(&[0u8])?;
                    write_u32(&mut w, values.len() as u32)?;
                    for &v in values {
                        w.write_all(&v.to_le_bytes())?;
                    }
                }
            }
        }
        w.flush()?;
        Ok(fs::metadata(path)?.len())
    }
}

fn write_u32<W: Write>(w: &mut W, value: u32) -> std::io::Result<()> {
    w.write_all(&value.to_le_bytes())
}

/// Pure discrete update rule. Deterministic for a fixed gradient.
///
/// `q_i ← clamp(q_i − sign(g_i)·1[|g_i| > τ·rms(g)], −1, +1)`.
/// `rms(g)` is the root-mean-square of the slice; an all-zero gradient leaves
/// every weight unchanged.
pub fn discrete_weight_step(q: &mut [i8], grad: &[f32], threshold: f32) {
    assert_eq!(q.len(), grad.len(), "q/gradient length mismatch");
    if grad.is_empty() {
        return;
    }
    let sum_sq: f32 = grad.iter().map(|g| g * g).sum();
    let rms = (sum_sq / grad.len() as f32).sqrt();
    if !rms.is_finite() || rms == 0.0 {
        return;
    }
    let cutoff = threshold * rms;
    for (qi, &gi) in q.iter_mut().zip(grad.iter()) {
        if gi.abs() > cutoff {
            let step = if gi > 0.0 { -1 } else { 1 };
            *qi = (*qi as i16 + step as i16).clamp(-1, 1) as i8;
        }
    }
}

/// `∂L/∂s_g = Σ_{i∈g} q_i · ∂L/∂w_i`.
pub fn scale_gradient(q: &[i8], grad: &[f32], group_size: usize) -> Vec<f32> {
    assert_eq!(q.len(), grad.len(), "q/gradient length mismatch");
    assert!(group_size > 0, "group size must be > 0");
    let groups = q.len().div_ceil(group_size);
    let mut out = vec![0.0f32; groups];
    for (i, (&qi, &gi)) in q.iter().zip(grad.iter()).enumerate() {
        out[i / group_size] += qi as f32 * gi;
    }
    out
}

/// Adapter forward correction `ΔW = A·B` added into `w` (shape `in×out`).
fn add_adapter(in_dim: usize, out_dim: usize, adapter: &Adapter, w: &mut [f32]) {
    assert_eq!(w.len(), in_dim * out_dim);
    let r = adapter.rank;
    for i in 0..in_dim {
        for o in 0..out_dim {
            let mut acc = 0.0f32;
            for k in 0..r {
                acc += adapter.a[i * r + k] * adapter.b[k * out_dim + o];
            }
            w[i * out_dim + o] += acc;
        }
    }
}

/// Gradients for the adapter given `G = ∂L/∂W` on `W = base + A·B`:
/// `∂L/∂A = G·Bᵀ` (`[in, r]`) and `∂L/∂B = Aᵀ·G` (`[r, out]`).
pub fn adapter_gradients(
    a: &[f32],
    b: &[f32],
    g: &[f32],
    in_dim: usize,
    out_dim: usize,
    rank: usize,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(a.len(), in_dim * rank);
    assert_eq!(b.len(), rank * out_dim);
    assert_eq!(g.len(), in_dim * out_dim);
    let mut ga = vec![0.0f32; in_dim * rank];
    let mut gb = vec![0.0f32; rank * out_dim];
    for i in 0..in_dim {
        for k in 0..rank {
            let mut acc = 0.0f32;
            for o in 0..out_dim {
                acc += g[i * out_dim + o] * b[k * out_dim + o];
            }
            ga[i * rank + k] = acc;
        }
    }
    for k in 0..rank {
        for o in 0..out_dim {
            let mut acc = 0.0f32;
            for i in 0..in_dim {
                acc += a[i * rank + k] * g[i * out_dim + o];
            }
            gb[k * out_dim + o] = acc;
        }
    }
    (ga, gb)
}

fn adam_update_scalar(
    value: &mut f32,
    grad: f32,
    m: &mut f32,
    v: &mut f32,
    lr: f32,
    bc1: f32,
    bc2: f32,
) {
    *m = ADAM_BETA1 * *m + (1.0 - ADAM_BETA1) * grad;
    *v = ADAM_BETA2 * *v + (1.0 - ADAM_BETA2) * grad * grad;
    let m_hat = *m / bc1;
    let v_hat = *v / bc2;
    *value -= lr * m_hat / (v_hat.sqrt() + ADAM_EPS);
}

fn adam_update_slice(
    values: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    bc1: f32,
    bc2: f32,
) {
    assert_eq!(values.len(), grads.len());
    assert_eq!(values.len(), m.len());
    assert_eq!(values.len(), v.len());
    for ((value, &g), (mi, vi)) in values.iter_mut().zip(grads).zip(m.iter_mut().zip(v.iter_mut()))
    {
        adam_update_scalar(value, g, mi, vi, lr, bc1, bc2);
    }
}

/// Shape of a ternarised weight in the `F32Model` layout (`[in, out]`).
fn tensor_shape(name: &str, cfg: &F32Config) -> Option<(usize, usize)> {
    match name.rsplit('.').next()? {
        "q" => Some((cfg.hidden, cfg.q_dim())),
        "k" | "v" => Some((cfg.hidden, cfg.kv_dim())),
        "o" => Some((cfg.q_dim(), cfg.hidden)),
        "gate" | "up" => Some((cfg.hidden, cfg.intermediate)),
        "down" => Some((cfg.intermediate, cfg.hidden)),
        _ => None,
    }
}

fn fnv1a(name: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in name.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Deterministic uniform init in `[-scale, scale]` from a splitmix64 seed.
fn fill_uniform(values: &mut [f32], scale: f32, seed: u64) {
    let mut state = seed;
    for v in values {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let unit = (z >> 40) as f32 / (1u64 << 24) as f32;
        *v = (unit * 2.0 - 1.0) * scale;
    }
}

fn fingerprint(model: &F32Model, trainer: &MasterFreeTrainer) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |x: u32| {
        h ^= x as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    };
    for (_, values) in model.tensors() {
        for &v in values {
            mix(v.to_bits());
        }
    }
    for qt in &trainer.tensors {
        for &v in &qt.q {
            mix(v as u32);
        }
        for &s in &qt.scales {
            mix(s.to_bits());
        }
        if let Some(a) = &qt.adapter {
            for &v in &a.a {
                mix(v.to_bits());
            }
            for &v in &a.b {
                mix(v.to_bits());
            }
        }
    }
    h
}

/// Run the selected master-free arm. Mirrors `train_loop::run` step for step so
/// the three arms see the same windows, seed and number of steps.
pub fn run(
    options: &TrainOptions,
    tokens: &[u32],
    config: MasterFreeConfig,
) -> Result<TrainReport> {
    if config.update == TernaryUpdate::Ste {
        return Err(FerrisResError::Unsupported(
            "master_free::run handles discrete and adapter only; ste runs in train_loop".into(),
        ));
    }
    if tokens.len() < options.seq_len + 1 {
        return Err(FerrisResError::Shape(format!(
            "corpus has {} tokens but one window needs {}",
            tokens.len(),
            options.seq_len + 1
        )));
    }
    if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= options.config.vocab) {
        return Err(FerrisResError::Shape(format!(
            "token id {} is outside vocabulary {}",
            bad, options.config.vocab
        )));
    }

    let cfg = options.config;
    let mut model = F32Model::new_random(cfg, options.seed);
    let mut trainer = MasterFreeTrainer::new(config, &mut model);
    let before = fingerprint(&model, &trainer);

    let windows_per_epoch = (tokens.len() - 1) / options.seq_len;
    let total_step = options.epochs as u64 * windows_per_epoch as u64;
    let mut initial_loss = f32::NAN;
    let mut final_loss = f32::NAN;

    for step in 1..=total_step {
        let window = ((step - 1) % windows_per_epoch as u64) as usize;
        let mut grads = Gradients::zeros(&cfg);
        let mut step_loss = 0.0f32;
        let should_log = options.log_every > 0
            && (step % options.log_every == 0 || step == total_step);

        for b in 0..options.batch_size {
            let window = (window + b) % windows_per_epoch;
            let begin = window * options.seq_len;
            let input = &tokens[begin..begin + options.seq_len];
            let (logits, cache) = model.forward(input);
            let (loss, d_logits) = F32Model::cross_entropy(&logits, input, cfg.vocab);
            if !loss.is_finite() {
                return Err(FerrisResError::Shape(format!(
                    "non-finite loss at step {}: {}",
                    step, loss
                )));
            }
            step_loss += loss;
            let gradients = model.backward(&cache, &d_logits);
            grads.accumulate(&gradients, 1.0 / options.batch_size as f32);
        }

        let mean_loss = step_loss / options.batch_size as f32;
        if step == 1 {
            initial_loss = mean_loss;
        }
        final_loss = mean_loss;

        trainer.step(&mut model, &grads, options.learning_rate);

        if should_log {
            tracing::info!(
                event = "train_step_loss",
                "step {}/{} loss={:.6}",
                step,
                total_step,
                mean_loss
            );
            let zero_fractions = trainer.zero_fractions();
            for (layer, zf) in zero_fractions.iter().enumerate() {
                tracing::info!(
                    event = "ternary_layer_stats",
                    step,
                    layer,
                    zero_fraction = *zf,
                    "ternary layer: step={} layer={} zero_fraction={:.4}",
                    step,
                    layer,
                    zf
                );
            }
        }
    }

    let checkpoint = options.output.clone();
    let checkpoint_bytes = trainer.write_checkpoint(&checkpoint, &model, total_step)?;
    let (ternary_weights, groups, adapter_parameters) = trainer.counts();
    let parameters = model.param_count();
    let dense_weights = parameters - ternary_weights;
    let (weights_bytes, state_bytes) = match config.update {
        TernaryUpdate::Discrete => (
            dense_weights * 4 + ternary_weights + groups * 4,
            dense_weights * 4 * 2 + groups * 4 * 2,
        ),
        TernaryUpdate::Adapter => (
            dense_weights * 4 + ternary_weights + groups * 4 + adapter_parameters * 4,
            dense_weights * 4 * 2 + adapter_parameters * 4 * 2,
        ),
        TernaryUpdate::Ste => (parameters * 4, parameters * 4 * 2),
    };
    println!(
        "master_free_storage arm={} parameters={} ternary_weights={} dense_weights={} groups={} adapter_parameters={} weights_bytes={} train_state_bytes={} checkpoint_bytes={} steps={} initial_loss={:.6} final_loss={:.6}",
        config.update.as_str(),
        parameters,
        ternary_weights,
        dense_weights,
        groups,
        adapter_parameters,
        weights_bytes,
        state_bytes,
        checkpoint_bytes,
        total_step,
        initial_loss,
        final_loss
    );

    Ok(TrainReport {
        initial_loss,
        final_loss,
        steps_run: total_step,
        resumed_from: 0,
        total_step,
        params_changed: fingerprint(&model, &trainer) != before,
        parameter_count: parameters,
        checkpoint,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_config() -> F32Config {
        F32Config {
            hidden: 4,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 2,
            intermediate: 8,
            vocab: 16,
            max_seq: 8,
            rope_theta: 10_000.0,
            eps: 1e-6,
            visits: 2,
            experts: 2,
            tie_embeddings: false,
        }
    }

    #[test]
    fn discrete_step_is_deterministic_for_a_fixed_gradient() {
        let mut q1 = vec![1i8, -1, 0, 1, -1, 0, 1, -1];
        let mut q2 = q1.clone();
        let grad = vec![2.0f32, -2.0, 0.1, -0.1, 0.9, -0.9, 0.0, 3.0];
        discrete_weight_step(&mut q1, &grad, 1.0);
        discrete_weight_step(&mut q2, &grad, 1.0);
        assert_eq!(q1, q2);
        // rms = sqrt((4+4+0.01+0.01+0.81+0.81+0+9)/8) ≈ 1.532
        // Only |g| > 1.532 moves: indices 0, 1, 7. Index 7 is already -1 and a
        // positive gradient pushes it further down, so the clamp keeps it at -1.
        assert_eq!(q1, vec![0, 0, 0, 1, -1, 0, 1, -1]);
    }

    #[test]
    fn discrete_step_leaves_zero_gradient_unchanged() {
        let mut q = vec![1i8, -1, 0, 1];
        let before = q.clone();
        discrete_weight_step(&mut q, &[0.0; 4], 1.0);
        assert_eq!(q, before);
    }

    #[test]
    fn discrete_step_moves_opposing_signs_toward_zero() {
        // Opposite-signed gradients push +/-1 toward 0; they do not flip the
        // sign of a weight in one step. This documents the rule's behaviour,
        // not a desired outcome.
        let mut q = vec![1i8, -1, 1, -1];
        discrete_weight_step(&mut q, &[1.0, -1.0, 1.0, -1.0], 0.5);
        assert_eq!(q, vec![0, 0, 0, 0]);
    }

    #[test]
    fn scale_gradient_sums_q_times_g() {
        let q = vec![1i8, 0, -1, 1];
        let g = vec![0.5f32, 9.0, 2.0, -1.0];
        let gs = scale_gradient(&q, &g, 2);
        assert_eq!(gs.len(), 2);
        assert!((gs[0] - 0.5).abs() < 1e-6);
        // group 1: q=[-1, 1], g=[2, -1] -> -2 - 1 = -3
        assert!((gs[1] + 3.0).abs() < 1e-6);
    }

    #[test]
    fn adapter_gradients_match_finite_difference() {
        let in_dim = 3;
        let out_dim = 2;
        let rank = 2;
        let a = vec![0.2f32, -0.1, 0.4, 0.3, -0.5, 0.6];
        let b = vec![0.1f32, -0.7, 0.2, 0.4];
        let g = vec![1.0f32, -0.5, 0.3, 0.8, -0.2, 0.6];
        let (ga, gb) = adapter_gradients(&a, &b, &g, in_dim, out_dim, rank);

        // Numerically check one element of each gradient against ΔW·G.
        let loss = |a: &[f32], b: &[f32]| {
            let mut w = vec![0.0f32; in_dim * out_dim];
            let adapter = Adapter {
                rank,
                a: a.to_vec(),
                b: b.to_vec(),
                a_m: vec![],
                a_v: vec![],
                b_m: vec![],
                b_v: vec![],
            };
            add_adapter(in_dim, out_dim, &adapter, &mut w);
            w.iter().zip(&g).map(|(w, g)| w * g).sum::<f32>()
        };
        let eps = 1e-4;
        for idx in 0..a.len() {
            let mut ap = a.clone();
            let mut am = a.clone();
            ap[idx] += eps;
            am[idx] -= eps;
            let numeric = (loss(&ap, &b) - loss(&am, &b)) / (2.0 * eps);
            assert!((numeric - ga[idx]).abs() < 1e-3, "A[{}]: {} vs {}", idx, numeric, ga[idx]);
        }
        for idx in 0..b.len() {
            let mut bp = b.clone();
            let mut bm = b.clone();
            bp[idx] += eps;
            bm[idx] -= eps;
            let numeric = (loss(&a, &bp) - loss(&a, &bm)) / (2.0 * eps);
            assert!((numeric - gb[idx]).abs() < 1e-3, "B[{}]: {} vs {}", idx, numeric, gb[idx]);
        }
    }

    #[test]
    fn discrete_trainer_keeps_weights_ternary_and_zero_fraction_finite() {
        let cfg = small_config();
        let mut model = F32Model::new_random(cfg, 7);
        let trainer = MasterFreeTrainer::new(
            MasterFreeConfig {
                update: TernaryUpdate::Discrete,
                group_size: 8,
                discrete_threshold: 1.0,
                adapter_rank: 2,
            },
            &mut model,
        );
        for qt in &trainer.tensors {
            assert!(qt.q.iter().all(|q| (-1..=1).contains(q)));
            assert!(qt.q.len() == qt.in_dim * qt.out_dim);
        }
        let zf = trainer.zero_fractions();
        assert!(!zf.is_empty());
        assert!(zf.iter().all(|z| (0.0..=1.0).contains(z)));
    }

    #[test]
    fn adapter_trainer_starts_at_zero_correction() {
        let cfg = small_config();
        let model = F32Model::new_random(cfg, 11);
        let mut base = model.clone();
        let trainer = MasterFreeTrainer::new(
            MasterFreeConfig {
                update: TernaryUpdate::Adapter,
                group_size: 8,
                discrete_threshold: 1.0,
                adapter_rank: 2,
            },
            &mut base,
        );
        // B is zero at init, so materialising must reproduce the plain
        // dequantised ternary forward exactly.
        let mut expected = base.clone();
        for (name, values) in expected.tensors_mut() {
            if let Some(&i) = trainer.index.get(&name) {
                let qt = &trainer.tensors[i];
                for (j, v) in values.iter_mut().enumerate() {
                    *v = qt.q[j] as f32 * qt.scales[j / qt.group_size];
                }
            }
        }
        trainer.materialise(&mut base);
        for (a, b) in base.tensors().iter().zip(expected.tensors().iter()) {
            assert_eq!(a.1, b.1, "tensor {} differs", a.0);
        }
    }
}
