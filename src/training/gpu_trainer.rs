//! GPU training path for the f32 reference transformer.
//!
//! The model is the same architecture as
//! [`crate::training::f32_trainer::F32Model`]: pre-norm Gemma-style layers with
//! per-head Q/K RMSNorm, RoPE, causal GQA attention (scale 1), SwiGLU, a
//! post-attention/post-FFN norm before each residual, and one `layer_scalar`
//! per layer. Parameters live in `GpuBuffer`s, the forward pass records a
//! [`ComputationGraph`] tape, [`BackwardPass`] fills parameter gradients, and
//! [`AdamOptimizer`] updates in place. `tests/gpu_train_parity.rs` checks the
//! whole path against the CPU oracle; it is the only claim this module makes.
//!
//! Block AttnRes boundaries and LoRA are deliberately absent: the block path
//! has a separate open gradient defect.

use std::collections::BTreeMap;
use std::sync::Arc;

use wgpu::{Device, Queue};

use crate::autodiff::gpu_ops::TrainOps;
use crate::autodiff::{BackwardPass, ComputationGraph, NodeId};
use crate::compute::kernels::elementwise::ElementWiseOp;
use crate::compute::kernels::sgemm4::Sgemm4Op;
use crate::compute::kernels::ternary_matmul::TernaryMatMulOp;
use crate::compute::kernels::ternary_pack::TernaryPackOp;
use crate::compute::kernels::ternary_quantise::TernaryQuantiseOp;
use crate::compute::GpuBuffer;
use crate::error::{FerrisResError, Result};
use crate::model::linear_attention::AttentionPattern;
use crate::training::f32_trainer::{F32Config, F32Model};
use crate::training::optimizer::AdamOptimizer;
use crate::training::ternary::{self, PackedTernary, Precision, TernaryConfig};

/// Reads a buffer back as f32. The controller needs logits and checkpoints on
/// the CPU; no activation leaves the device during a training step.
pub fn read_f32(device: &Device, queue: &Queue, buf: &GpuBuffer, len: usize) -> Result<Vec<f32>> {
    let bytes = len * std::mem::size_of::<f32>();
    let mut out = vec![0u8; bytes];
    buf.read(device, queue, &mut out)?;
    Ok(bytemuck::cast_slice(&out).to_vec())
}

/// Where a forward-weight refresh spent its time, and how much it moved.
///
/// Instrumentation only: the trainer logs it, nothing branches on it. The
/// fields are a `u64`/`f64` so one line per step can be compared across steps.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RefreshStats {
    /// Number of tensors read back and rewritten.
    pub tensors: usize,
    /// Master bytes read from the device (PCIe device→host).
    pub bytes_read: u64,
    /// Forward-copy bytes written to the device (PCIe host→device).
    pub bytes_written: u64,
    pub read_ms: f64,
    pub quantise_ms: f64,
    pub upload_ms: f64,
    /// True when the ternary master was quantised on the device, so the bytes
    /// above are only the zero-count readback.
    pub used_device: bool,
    /// Master bytes read and written entirely on the device (no PCIe).
    pub device_bytes: u64,
}

/// Host-side MoE routing statistics for one layer application of a forward
/// pass. Collected from the host-readback routing path, where the selected
/// expert ids and gate probabilities are already on the host. Instrumentation
/// only: the trainer logs it, nothing branches on it.
#[derive(Debug, Clone, PartialEq)]
pub struct RoutingStats {
    /// Stable name of the routing site, e.g. `S0.L3.router` (visit, layer).
    pub application: String,
    /// Tokens routed to each expert, in expert order.
    pub expert_counts: Vec<usize>,
    /// Sum of the selected expert's gate probability over all tokens.
    pub gate_prob_sum: f32,
    /// Per-site unweighted load-balance loss `experts * sum_e(f_e * P_e)`,
    /// where `f_e` is the routed token fraction and `P_e` the mean full-softmax
    /// probability of expert e. `1.0` is perfectly balanced.
    pub load_balance_loss: f32,
    /// Normalised Shannon entropy of the routed-token fractions,
    /// `-sum_e f_e ln f_e / ln(experts)`: `1.0` is perfectly balanced,
    /// `0.0` is one expert taking every token. The aux loss can *reward*
    /// dead experts (arXiv 2612.49105), so collapse is measured here, not
    /// inferred from the loss term alone.
    pub usage_entropy: f32,
    /// Tokens that were routed at all.
    pub tokens: usize,
}

/// One parameter's packed ternary weights: 2-bit words plus flat group scales.
#[derive(Clone)]
struct PackedWeightBuffers {
    packed: GpuBuffer,
    scales: GpuBuffer,
    rows: u32,
    cols: u32,
    group_size: u32,
    /// Bytes of the f32 forward copy this replaces (removed, not duplicated).
    replaced_f32_bytes: u64,
}

/// Packed bytes for one parameter, and the f32 forward copy they replace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedMemory {
    pub name: String,
    pub packed_bytes: u64,
    pub scale_bytes: u64,
    pub replaced_f32_bytes: u64,
}

/// The stored shape `[rows, cols]` of a training linear. The f32 trainer keeps
/// every projection as `[in, out]`, so `rows` is the input width (the
/// reduction dimension of the forward product).
fn linear_shape(name: &str, cfg: &F32Config) -> Result<(usize, usize)> {
    let h = cfg.hidden;
    match name.rsplit('.').next() {
        Some("q") => Ok((h, cfg.q_dim())),
        Some("k") | Some("v") => Ok((h, cfg.kv_dim())),
        Some("o") => Ok((cfg.q_dim(), h)),
        Some("gate") | Some("up") => Ok((h, cfg.intermediate)),
        Some("down") => Ok((cfg.intermediate, h)),
        other => Err(FerrisResError::Unsupported(format!(
            "no packed ternary shape for tensor suffix {other:?} of {name}"
        ))),
    }
}

fn alloc_packed(
    device: &Arc<Device>,
    queue: &Arc<Queue>,
    name: &str,
    packed: &PackedTernary,
) -> Result<PackedWeightBuffers> {
    let packed_buf = GpuBuffer::new_device_local(
        device,
        queue,
        bytemuck::cast_slice(&packed.packed),
        Some(&format!("param_packed_{}", name)),
    )?;
    let scales_buf = GpuBuffer::new_device_local(
        device,
        queue,
        bytemuck::cast_slice(&packed.scales),
        Some(&format!("param_scales_{}", name)),
    )?;
    Ok(PackedWeightBuffers {
        packed: packed_buf,
        scales: scales_buf,
        rows: packed.rows as u32,
        cols: packed.cols as u32,
        group_size: packed.group_size as u32,
        replaced_f32_bytes: (packed.numel() * std::mem::size_of::<f32>()) as u64,
    })
}

pub struct GpuModel {
    pub config: F32Config,
    device: Arc<Device>,
    queue: Arc<Queue>,
    graph: ComputationGraph,
    ops: TrainOps,
    /// Register-blocked products for the training graph.
    sgemm: Sgemm4Op,
    elementwise: ElementWiseOp,
    backward: BackwardPass,
    /// One buffer per parameter, in `F32Model::tensors` order. The graph holds
    /// a second handle to the same allocation, so updating either updates both.
    /// This is the **master** copy the optimizer updates; it stays f32.
    weights: BTreeMap<String, GpuBuffer>,
    /// Shipping-precision copies used only as forward inputs. Empty for
    /// `--precision f32`. The matmul reads this buffer, while the graph records
    /// the master parameter node, so the backward pass accumulates the STE
    /// gradient into the master's gradient buffer.
    forward_weights: BTreeMap<String, GpuBuffer>,
    /// Per-layer zero fraction of ternary weights, refreshed with the forward
    /// weights so the diagnostic does not need a second readback.
    ternary_zero_fractions: BTreeMap<usize, f32>,
    precision: Precision,
    ternary_config: TernaryConfig,
    /// Device quantiser for `--precision ternary`; `None` for f32/bf16 and for
    /// a host-only build. The host path remains the fallback.
    ternary_quantise: Option<TernaryQuantiseOp>,
    /// Group-scaled packed product for forward and dA when `packed_ternary`.
    ternary_matmul: Option<TernaryMatMulOp>,
    /// Device packer for the refresh. `None` when not packing ternary.
    ternary_pack: Option<TernaryPackOp>,
    /// Packed views of every quantised linear, by parameter name. When present
    /// these *replace* the f32 forward copy: the master is the graph parameter
    /// node (for Adam and STE) and the packed words are what the matmul reads.
    packed_weights: BTreeMap<String, PackedWeightBuffers>,
    /// Whether this model uses the packed ternary path. Tests set it false to
    /// reproduce the f32-forward-copy path for a parity comparison.
    packed_ternary: bool,
    /// One `atomic<u32>` zero counter per parameter, read once per refresh.
    quantise_zeros: Option<GpuBuffer>,
    param_nodes: BTreeMap<String, NodeId>,
    param_order: Vec<String>,
    /// One-shot split profiler, enabled by `FERRISRES_PROFILE_BWD_SPLIT=1`.
    /// It consumes the first backward call only, so training continues.
    profile_bwd_split: bool,
    /// Gradient accumulation across `batch_size` windows.
    grad_acc: BTreeMap<String, GpuBuffer>,
    /// Windows accumulated since the last reset. The first window copies into
    /// the accumulator instead of adding to it, which avoids both a host zero
    /// fill and an aliasing temp on the common batch-size-1 path.
    windows_accumulated: u32,
    /// Node ids from the most recent forward pass, keyed by a stable name.
    /// Tests read them back to localise a parity failure to one op.
    trace: BTreeMap<String, NodeId>,
    /// Per-visit `x` checkpoints for `visits` too deep to keep in one graph.
    /// Each is `[seq, hidden]` and is the only activation that survives a
    /// visit; the backward pass rebuilds that visit and seeds it with the
    /// upstream gradient.
    visit_checkpoints: Vec<GpuBuffer>,
    /// The input node that feeds the final norm/head in checkpointed mode.
    visit_final_input: Option<NodeId>,
    /// Last-visit per-layer output norms, captured before the graph is freed.
    /// Only `--precision ternary` consumes these; f32 leaves the vector empty.
    last_layer_norms: Vec<f32>,
    /// Host-sync trace for the most recent forward. Printed only when
    /// `FERRISRES_HOST_SYNC_TRACE=1`; diagnostic, never part of training.
    host_sync_router_ms: f64,
    host_sync_router_calls: u32,
    host_sync_norm_ms: f64,
    host_sync_norm_calls: u32,
    /// Token window of the most recent forward, kept so the checkpointed
    /// backward can rebuild visit 0's embedding.
    last_tokens: Vec<u32>,
    /// Enable visit-level checkpointing. Set from `visits` at construction and
    /// overridable by tests.
    checkpoint_visits: bool,
    /// Visits applied by the next forward pass. Equals `config.visits` unless
    /// per-step visit sampling (`--visit-sample-min/--visit-sample-max`) is
    /// active, in which case the training loop sets it before every step.
    visits_this_step: usize,
    /// Per-layer visit budgets from the configured loop scope
    /// (`--loop-range`). Empty means whole-stack looping: every layer gets
    /// `visits_this_step`, which reproduces the uniform path bit-identically.
    /// Halting refuses to combine with a grouped scope, so the trainer never
    /// has to reconcile halting exits with these budgets.
    loop_budgets: Vec<usize>,
    /// Host-side routing statistics from the most recent forward pass, one
    /// entry per layer application with MoE routing. Collected from the
    /// host-readback routing path's `top1_routing` output; empty on the
    /// device-routing path (`FERRISRES_GPU_ROUTING`).
    last_routing_stats: Vec<RoutingStats>,
    /// Stage 4 opt-in f16 attention kernels. Selected by
    /// `FERRISRES_ATTN_F16=1` when the device exposes `SHADER_F16`; the graph
    /// path stays f32 and the attention kernels convert at their boundaries.
    f16_attention: bool,
    /// Weight of the auxiliary MTP (DMTP) loss. `0.0` means the MTP module is
    /// absent; the forward records the MTP subgraph only when this is non-zero
    /// *and* the `mtp.norm`/`mtp.proj` parameters were uploaded. The main LM
    /// loss always uses scale `1.0`, so this never changes the existing path.
    mtp_loss_weight: f32,
    /// Coefficient of the MoE load-balance auxiliary loss. The per-site share
    /// is divided by the number of routing applications in the forward pass.
    /// `0.0` (default) leaves the router gradient bit-identical.
    pub moe_load_balance_weight: f32,
    /// RiRoPE reindexing spec. `None` keeps the standard absolute-position
    /// RoPE path bit-identical; `Some` switches q/k rotation to reindexed
    /// per-token positions and restricts attention to block-local keys.
    rirope: Option<crate::training::rirope::RopeReindexSpec>,
    /// Global L2 norm bound applied to the accumulated gradients before Adam.
    /// `0.0` (the default) disables clipping and leaves the step byte-for-byte
    /// unchanged: no norm readback, no extra submission.
    pub grad_clip: f32,
    pub adam: AdamOptimizer,
}

impl GpuModel {
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        config: F32Config,
        seed: u64,
    ) -> Result<Self> {
        Self::new_with_precision(
            device,
            queue,
            config,
            seed,
            Precision::F32,
            TernaryConfig::default(),
        )
    }

    /// As [`Self::new`], with an explicit training precision.
    pub fn new_with_precision(
        device: Arc<Device>,
        queue: Arc<Queue>,
        config: F32Config,
        seed: u64,
        precision: Precision,
        ternary_config: TernaryConfig,
    ) -> Result<Self> {
        Self::new_with_precision_and_packing(
            device,
            queue,
            config,
            seed,
            precision,
            ternary_config,
            true,
        )
    }

    /// As [`Self::new_with_precision`], with an explicit packed-path switch.
    /// Production always packs; the parity test builds one model with packing
    /// off to get the current f32-forward-copy path from the same seed.
    pub fn new_with_precision_and_packing(
        device: Arc<Device>,
        queue: Arc<Queue>,
        config: F32Config,
        seed: u64,
        precision: Precision,
        ternary_config: TernaryConfig,
        packed_ternary: bool,
    ) -> Result<Self> {
        let model = F32Model::new_random(config, seed);
        Self::from_f32_model_with_precision_and_packing(
            device,
            queue,
            &model,
            precision,
            ternary_config,
            packed_ternary,
        )
    }

    /// Upload a CPU model's parameters. Both paths therefore start from the
    /// exact same tensor values, which is what the parity gate needs.
    pub fn from_f32_model(
        device: Arc<Device>,
        queue: Arc<Queue>,
        model: &F32Model,
    ) -> Result<Self> {
        Self::from_f32_model_with_precision(
            device,
            queue,
            model,
            Precision::F32,
            TernaryConfig::default(),
        )
    }

    /// Refuse an attention pattern this path cannot execute.
    ///
    /// The GPU trainer dispatches causal GQA attention on every layer. For a
    /// hybrid model that would upload the linear gate tensors, never read
    /// them, train full attention, and then write a checkpoint labelled with
    /// the requested pattern. Refusing here is the same rule the decode and
    /// export paths follow: name the pattern and say it is not implemented.
    pub fn ensure_supported_attention(config: &F32Config) -> Result<()> {
        if config.attention != AttentionPattern::Full {
            return Err(FerrisResError::Unsupported(format!(
                "GPU training does not implement {}; this path runs causal GQA attention only",
                config.attention.name()
            )));
        }
        Ok(())
    }

    /// Upload a CPU model's parameters as f32 master weights and derive the
    /// forward-only shipping-precision copies.
    pub fn from_f32_model_with_precision(
        device: Arc<Device>,
        queue: Arc<Queue>,
        model: &F32Model,
        precision: Precision,
        ternary_config: TernaryConfig,
    ) -> Result<Self> {
        Self::from_f32_model_with_precision_and_packing(
            device,
            queue,
            model,
            precision,
            ternary_config,
            true,
        )
    }

    /// As [`Self::from_f32_model_with_precision`], with the packed switch.
    pub fn from_f32_model_with_precision_and_packing(
        device: Arc<Device>,
        queue: Arc<Queue>,
        model: &F32Model,
        precision: Precision,
        ternary_config: TernaryConfig,
        packed_ternary: bool,
    ) -> Result<Self> {
        Self::ensure_supported_attention(&model.config)?;
        if model.block_config != crate::training::f32_trainer::F32BlockConfig::plain() {
            return Err(FerrisResError::Unsupported(
                "GPU trainer supports the plain transformer only; block boundaries have a separate gradient defect".to_string(),
            ));
        }
        let ops = TrainOps::new(Arc::clone(&device), Arc::clone(&queue));
        let sgemm = Sgemm4Op::new(&device, &queue)?;
        let elementwise = ElementWiseOp::new(&device, &queue);
        let backward = BackwardPass::new(Arc::clone(&device), Arc::clone(&queue));
        let mut graph = ComputationGraph::new(Arc::clone(&device), Arc::clone(&queue));

        let mut weights = BTreeMap::new();
        // For a transformed precision this holds the shipping-precision buffer
        // registered as the graph parameter, so backward uses the same weights
        // the forward pass used. The master stays optimizer-only.
        let mut forward_weights = BTreeMap::new();
        let mut param_nodes = BTreeMap::new();
        let mut param_order = Vec::new();
        let mut adam = AdamOptimizer::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            0.001,
            0.9,
            0.999,
            1e-8,
        );

        let mut packed_weights: BTreeMap<String, PackedWeightBuffers> = BTreeMap::new();
        for (name, values) in model.tensors() {
            let master = GpuBuffer::new_device_local(
                &device,
                &queue,
                bytemuck::cast_slice(values),
                Some(&format!("param_master_{}", name)),
            )?;
            let pack_this = packed_ternary
                && precision == Precision::Ternary
                && ternary::should_quantise_tensor(&name);
            let param_buf = if pack_this {
                // The master stays the graph parameter node: backward needs its
                // gradient buffer for STE, and Adam updates it. The forward
                // matmul reads the packed words, so no f32 forward copy exists.
                let (rows, cols) = linear_shape(&name, &model.config)?;
                let tensor = ternary::TernaryTensor::quantise(values, ternary_config);
                let packed = PackedTernary::from_ternary(&tensor, rows, cols);
                let buffers = alloc_packed(&device, &queue, &name, &packed)?;
                packed_weights.insert(name.clone(), buffers);
                master.clone()
            } else {
                match ternary::forward_weight(&name, values, precision, ternary_config) {
                    Some(transformed) => {
                        let buf = GpuBuffer::new_device_local(
                            &device,
                            &queue,
                            bytemuck::cast_slice(&transformed),
                            Some(&format!("param_forward_{}", name)),
                        )?;
                        forward_weights.insert(name.clone(), buf.clone());
                        buf
                    }
                    None => master.clone(),
                }
            };
            let numel = values.len();
            let id = graph.add_parameter(&name, param_buf)?;
            if let Some(buffers) = packed_weights.get(&name) {
                graph.register_packed_weight(
                    id,
                    crate::autodiff::graph::PackedWeight {
                        packed: buffers.packed.clone(),
                        scales: buffers.scales.clone(),
                        rows: buffers.rows,
                        cols: buffers.cols,
                        group_size: buffers.group_size,
                    },
                );
            }
            adam.register_param(&name, numel)?;
            param_nodes.insert(name.clone(), id);
            param_order.push(name.clone());
            weights.insert(name, master);
        }
        let ternary_zero_fractions = if precision == Precision::Ternary {
            layer_zero_fractions_from_cpu(model, ternary_config)
        } else {
            BTreeMap::new()
        };
        let ternary_quantise = if precision == Precision::Ternary {
            Some(TernaryQuantiseOp::new(&device, &queue)?)
        } else {
            None
        };
        let (ternary_matmul, ternary_pack) = if !packed_weights.is_empty() {
            (
                Some(TernaryMatMulOp::new(&device, &queue)?),
                Some(TernaryPackOp::new(&device, &queue)?),
            )
        } else {
            (None, None)
        };
        let quantise_zeros = if precision == Precision::Ternary {
            Some(GpuBuffer::zeros(
                &device,
                &queue,
                param_order.len() * std::mem::size_of::<u32>(),
                Some("ternary_zero_counts"),
            )?)
        } else {
            None
        };

        Ok(Self {
            config: model.config,
            device,
            queue,
            graph,
            ops,
            sgemm,
            elementwise,
            backward,
            weights,
            forward_weights,
            ternary_zero_fractions,
            precision,
            ternary_config,
            ternary_quantise,
            ternary_matmul,
            ternary_pack,
            packed_weights,
            packed_ternary,
            quantise_zeros,
            param_nodes,
            param_order,
            profile_bwd_split: std::env::var_os("FERRISRES_PROFILE_BWD_SPLIT").is_some(),
            f16_attention: std::env::var_os("FERRISRES_ATTN_F16").is_some(),
            grad_acc: BTreeMap::new(),
            windows_accumulated: 0,
            trace: BTreeMap::new(),
            visit_checkpoints: Vec::new(),
            visit_final_input: None,
            last_layer_norms: Vec::new(),
            host_sync_router_ms: 0.0,
            host_sync_router_calls: 0,
            host_sync_norm_ms: 0.0,
            host_sync_norm_calls: 0,
            last_tokens: Vec::new(),
            // Ten visits of Small activations do not fit in a T4's 16 GB when
            // one graph holds every visit. Four is comfortably inside the
            // single-graph budget; the threshold is deliberately based on the
            // visit count, not on measured free memory.
            checkpoint_visits: model.config.visits >= 4,
            visits_this_step: model.config.visits,
            loop_budgets: {
                let budgets = crate::model::cpu_block_attn_res::loop_group_budgets(
                    &model.loop_groups,
                    model.config.visits,
                    model.config.num_layers,
                );
                if model.loop_groups.is_empty() {
                    Vec::new()
                } else {
                    budgets
                }
            },
            last_routing_stats: Vec::new(),
            mtp_loss_weight: model.mtp.as_ref().map(|m| m.loss_weight).unwrap_or(0.0),
            moe_load_balance_weight: 0.0,
            rirope: model.rope_reindex,
            grad_clip: 0.0,
            adam,
        })
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    pub fn queue(&self) -> &Arc<Queue> {
        &self.queue
    }

    pub fn param_numel(&self, name: &str) -> usize {
        self.weights[name].size() / std::mem::size_of::<f32>()
    }

    pub fn packed_ternary_enabled(&self) -> bool {
        self.packed_ternary && !self.packed_weights.is_empty()
    }

    /// Read back a packed parameter's words, scales and shape. Used by the
    /// packing parity test; no training code reads these buffers on the host.
    pub fn read_packed(&self, name: &str) -> Result<Option<(Vec<u32>, Vec<f32>)>> {
        let Some(packed) = self.packed_weights.get(name) else {
            return Ok(None);
        };
        let mut word_bytes = vec![0u8; packed.packed.size()];
        packed
            .packed
            .read(&self.device, &self.queue, &mut word_bytes)?;
        let mut scale_bytes = vec![0u8; packed.scales.size()];
        packed
            .scales
            .read(&self.device, &self.queue, &mut scale_bytes)?;
        Ok(Some((
            bytemuck::cast_slice(&word_bytes).to_vec(),
            bytemuck::cast_slice(&scale_bytes).to_vec(),
        )))
    }

    /// Per-tensor packed bytes, scale bytes, and the f32 forward bytes the
    /// packed view replaces. The f32 *master* is not in this list because Adam
    /// still needs it.
    pub fn packed_memory(&self) -> Vec<PackedMemory> {
        self.packed_weights
            .iter()
            .map(|(name, packed)| {
                let packed_bytes = (packed.packed.size() as u64)
                    .max(packed.rows as u64 * (packed.cols as u64).div_ceil(16) * 4);
                PackedMemory {
                    name: name.clone(),
                    packed_bytes,
                    scale_bytes: packed.scales.size() as u64,
                    replaced_f32_bytes: packed.replaced_f32_bytes,
                }
            })
            .collect()
    }

    /// Copy every parameter back into `F32Model::tensors` order.
    ///
    /// The optional MTP module and RiRoPE spec are part of the model, not just
    /// the parameter buffers, so they are reconstructed here too. Without
    /// this, a GPU checkpoint would silently drop both even though the GPU
    /// forward pass trained them.
    pub fn to_f32_model(&self) -> Result<F32Model> {
        let mut model = F32Model::new_random(self.config, 0);
        if self.weights.contains_key("mtp.norm") {
            // Presence comes from the uploaded tensors, not the loss weight: a
            // zero-weight MTP module is still part of the checkpoint. The seed
            // only shapes the buffers; every value is overwritten from the
            // GPU's `mtp.norm`/`mtp.proj` below.
            model.set_mtp(self.mtp_loss_weight, 0);
        }
        model.set_rope_reindex(self.rirope);
        {
            let mut tensors = model.tensors_mut();
            for (name, values) in tensors.iter_mut() {
                let gpu = &self.weights[name];
                let cpu = read_f32(
                    &self.device,
                    &self.queue,
                    gpu,
                    gpu.size() / std::mem::size_of::<f32>(),
                )?;
                values.copy_from_slice(&cpu);
            }
        }
        Ok(model)
    }

    pub fn read_param(&self, name: &str) -> Result<Vec<f32>> {
        let buf = &self.weights[name];
        read_f32(
            &self.device,
            &self.queue,
            buf,
            buf.size() / std::mem::size_of::<f32>(),
        )
    }

    /// Every master parameter, flattened in `F32Model::tensors` order.
    ///
    /// This is the vector local-SGD averages. It reads each parameter exactly
    /// once, at a sync boundary, not every step.
    pub fn flat_weights(&self) -> Result<Vec<f32>> {
        let mut flat = Vec::with_capacity(self.parameter_count());
        for name in &self.param_order {
            let buf = &self.weights[name];
            let values = read_f32(
                &self.device,
                &self.queue,
                buf,
                buf.size() / std::mem::size_of::<f32>(),
            )?;
            flat.extend_from_slice(&values);
        }
        Ok(flat)
    }

    /// Replace every master parameter with a flattened vector in
    /// `F32Model::tensors` order, then rebuild the forward copies.
    pub fn load_flat_weights(&mut self, flat: &[f32]) -> Result<()> {
        let expected = self.parameter_count();
        if flat.len() != expected {
            return Err(FerrisResError::Shape(format!(
                "averaged weight vector has {} values, expected {}",
                flat.len(),
                expected
            )));
        }
        let mut offset = 0usize;
        for name in &self.param_order {
            let buf = &self.weights[name];
            let numel = buf.size() / std::mem::size_of::<f32>();
            self.queue.write_buffer(
                buf.buffer(),
                0,
                bytemuck::cast_slice(&flat[offset..offset + numel]),
            );
            offset += numel;
        }
        if self.precision != Precision::F32 {
            self.refresh_forward_weights_timed(true)?;
        }
        Ok(())
    }

    /// Total number of f32 master parameters.
    pub fn parameter_count(&self) -> usize {
        self.param_order
            .iter()
            .map(|name| self.weights[name].size() / std::mem::size_of::<f32>())
            .sum()
    }

    /// Read a parameter's gradient buffer. Used by the parity and
    /// finite-difference tests; training itself never reads gradients back.
    pub fn read_grad(&self, name: &str) -> Result<Vec<f32>> {
        let node = self.graph.get_node(self.param_nodes[name]).unwrap();
        read_f32(
            &self.device,
            &self.queue,
            node.grad(),
            node.grad().size() / std::mem::size_of::<f32>(),
        )
    }

    fn alloc(&self, numel: usize, label: &str) -> Result<GpuBuffer> {
        // Not `zeros`: every activation output is written by the op that
        // records it, and a host-side zero fill of seq x hidden x layers is
        // hundreds of MiB of pointless PCIe traffic per step. Gradient buffers
        // are cleared on the device by `zero_all_grads` before backward.
        GpuBuffer::new(
            &self.device,
            numel * std::mem::size_of::<f32>(),
            Some(label),
        )
    }

    fn node_buf(&self, id: NodeId) -> GpuBuffer {
        self.graph.get_node(id).expect("graph node").buf().clone()
    }

    /// The buffer the forward pass must read for `name`: the shipping-precision
    /// copy when one exists, otherwise the f32 master.
    fn weight_buf(&self, name: &str) -> &GpuBuffer {
        self.forward_weights
            .get(name)
            .unwrap_or(&self.weights[name])
    }

    fn param_id(&self, name: &str) -> NodeId {
        self.param_nodes[name]
    }

    /// Submit the work encoded so far and start a fresh encoder. Needed only
    /// when the next graph edge depends on a value that has to be read back
    /// (top-1 routing); the rest of the forward pass stays one submission.
    fn flush_encoder(&mut self, enc: &mut wgpu::CommandEncoder) -> Result<()> {
        let mut finished = std::mem::replace(
            enc,
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gpu_train_forward_resume"),
                }),
        );
        crate::compute::profile::resolve(&mut finished);
        self.queue.submit(std::iter::once(finished.finish()));
        self.device.poll(wgpu::PollType::wait_indefinitely()).ok();
        crate::compute::profile::drain(&self.device, &self.queue);
        Ok(())
    }

    /// Wrap an add: forward dispatch, then record. `a` and `b` have `numel`
    /// elements; the result is a new node.
    fn add(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        a: NodeId,
        b: NodeId,
        numel: usize,
        label: &str,
    ) -> Result<NodeId> {
        let out = self.alloc(numel, label)?;
        self.elementwise.dispatch_add(
            enc,
            &self.node_buf(a),
            &self.node_buf(b),
            &out,
            numel as u32,
        )?;
        self.graph.record_add(a, b, out, numel as u32)
    }

    fn matmul(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        input: NodeId,
        weight: &str,
        m: usize,
        k: usize,
        n: usize,
        label: &str,
    ) -> Result<NodeId> {
        let out = self.alloc(m * n, label)?;
        if let Some(packed) = self.packed_weights.get(weight) {
            self.ternary_matmul
                .as_ref()
                .expect("packed ternary matmul op")
                .dispatch_grouped_nn(
                    enc,
                    &packed.packed,
                    &packed.scales,
                    &self.node_buf(input),
                    &out,
                    m as u32,
                    k as u32,
                    n as u32,
                    packed.rows,
                    packed.cols,
                    packed.group_size,
                )?;
        } else {
            self.sgemm.dispatch_nn(
                enc,
                &self.node_buf(input),
                self.weight_buf(weight),
                &out,
                m as u32,
                k as u32,
                n as u32,
            )?;
        }
        let wid = self.param_id(weight);
        self.graph
            .record_matmul(input, wid, out, m as u32, k as u32, n as u32)
    }

    /// `out = rmsnorm(x) * weight`, recorded as the two ops the backward pass
    /// knows how to differentiate.
    fn rmsnorm_weighted(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        x: NodeId,
        rows: usize,
        dim: usize,
        weight: &str,
        label: &str,
    ) -> Result<NodeId> {
        let eps = self.config.eps;
        let normed = self.alloc(rows * dim, label)?;
        self.ops.rmsnorm_forward(
            enc,
            &self.node_buf(x),
            &normed,
            rows as u32,
            dim as u32,
            eps,
        )?;
        let n = self
            .graph
            .record_rmsnorm_no_scale(x, normed, rows as u32, dim as u32, eps)?;
        let out = self.alloc(rows * dim, label)?;
        self.ops.mul_broadcast_forward(
            enc,
            &self.node_buf(n),
            self.weight_buf(weight),
            &out,
            rows as u32,
            dim as u32,
        )?;
        let wid = self.param_id(weight);
        self.graph
            .record_mul_broadcast(n, wid, out, rows as u32, dim as u32)
    }

    /// Token gather plus `sqrt(hidden)` scale. Extracted so the checkpointed
    /// backward can rebuild visit 0's input and produce the embedding
    /// gradient, which lives outside the stored layer stack.
    fn embedding_forward(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        tokens: &[u32],
        seq: usize,
    ) -> Result<NodeId> {
        let cfg = self.config;
        let h = cfg.hidden;
        let ids_buf = GpuBuffer::new_device_local(
            &self.device,
            &self.queue,
            bytemuck::cast_slice(tokens),
            Some("token_ids"),
        )?;
        let ids = self.graph.add_input("token_ids", ids_buf)?;
        let emb = self.alloc(seq * h, "embed")?;
        self.ops.embedding_forward(
            enc,
            &self.node_buf(ids),
            &self.weights["embed"],
            &emb,
            seq as u32,
            cfg.vocab as u32,
            h as u32,
        )?;
        let embed_w = self.param_id("embed");
        let emb =
            self.graph
                .record_embedding_gather(ids, embed_w, emb, cfg.vocab as u32, h as u32)?;
        let sqrt_h = (h as f32).sqrt();
        let scaled = self.alloc(seq * h, "embed_scaled")?;
        self.elementwise.dispatch_scale(
            enc,
            &self.node_buf(emb),
            &scaled,
            sqrt_h,
            (seq * h) as u32,
        )?;
        self.graph
            .record_scale(emb, scaled, sqrt_h, (seq * h) as u32)
    }

    /// Apply the stored layer stack once, from `x_in` to the scaled
    /// output. `visit` only selects the trace names and is not otherwise
    /// part of the maths: the same parameter nodes are reused every time.
    fn apply_stack(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        x_in: NodeId,
        seq: usize,
        visit: usize,
        trace: bool,
        record_stats: bool,
    ) -> Result<NodeId> {
        let cfg = self.config;

        // f16 opt-in (env-gated): when the device advertises SHADER_F16 and
        // FERRISRES_ATTN_F16=1 is set, prefer the f16 kernels over the f32
        // tiled ones. The flag is derived from std::env::var("FERRISRES_ATTN_F16").
        if self.f16_attention {
            tracing::debug!("f16 attention requested; dispatch depends on SHADER_F16 support");
        }
        // Loop scope: layers whose budget is exhausted at this visit are
        // skipped, so a grouped scope loops only its layer range. Empty
        // budgets give the uniform whole-stack path bit-identically.
        let budgets = self.layer_budgets(self.visits_this_step);
        let routing_sites = budgets.iter().sum::<usize>().max(1);
        let balance_weight = if cfg.experts > 1 && self.moe_load_balance_weight > 0.0 {
            self.moe_load_balance_weight / routing_sites as f32
        } else {
            0.0
        };
        let h = cfg.hidden;
        let heads = cfg.num_heads;
        let kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate;
        let eps = cfg.eps;
        let mut x = x_in;
        for layer in 0..cfg.num_layers {
            // Loop scope: a layer whose budget is exhausted at this visit is
            // skipped, so only the grouped range loops. Uniform budgets skip
            // nothing and the path is unchanged.
            if visit >= budgets[layer] {
                continue;
            }
            let step = visit * cfg.num_layers + layer;
            let n = |suffix: &str| format!("layer{}.{}", layer, suffix);
            let tag = |name: &str| format!("S{}.L{}.{}", step, layer, name);
            let attn_norm = self.rmsnorm_weighted(enc, x, seq, h, &n("attn_norm"), "h_attn")?;
            if trace {
                self.trace.insert(tag("h_attn"), attn_norm);
            }
            let q_proj = self.matmul(enc, attn_norm, &n("q"), seq, h, q_dim, "q_proj")?;
            if trace {
                self.trace.insert(tag("q_proj"), q_proj);
            }
            let k_proj = self.matmul(enc, attn_norm, &n("k"), seq, h, kv_dim, "k_proj")?;
            let v_raw = self.matmul(enc, attn_norm, &n("v"), seq, h, kv_dim, "v_raw")?;

            // Per-head V norm without a learned scale.
            let v_norm = self.alloc(seq * kv_dim, "v_norm")?;
            self.ops.rmsnorm_forward(
                enc,
                &self.node_buf(v_raw),
                &v_norm,
                (seq * kv_heads) as u32,
                head_dim as u32,
                eps,
            )?;
            let v = self.graph.record_rmsnorm_no_scale(
                v_raw,
                v_norm,
                (seq * kv_heads) as u32,
                head_dim as u32,
                eps,
            )?;
            if trace {
                self.trace.insert(tag("v_norm"), v);
            }

            let q_normed = self.rmsnorm_weighted(
                enc,
                q_proj,
                seq * heads,
                head_dim,
                &n("q_norm"),
                "q_normed",
            )?;
            let k_normed = self.rmsnorm_weighted(
                enc,
                k_proj,
                seq * kv_heads,
                head_dim,
                &n("k_norm"),
                "k_normed",
            )?;

            // RiRoPE: rotate q with `(t/B)*S + t%B` and k with `t%B` (the key's
            // rank within its own block), then run block-local attention.
            // Without a spec the absolute-position path is unchanged.
            let (rope_block, rope_stride) = match self.rirope {
                Some(spec) => (
                    spec.block_size as u32,
                    spec.anchor_stride.unwrap_or(spec.block_size) as u32,
                ),
                None => (0, 0),
            };

            let q_rope = self.alloc(seq * q_dim, "q_rope")?;
            let q = if self.rirope.is_some() {
                self.ops.rirope_forward(
                    enc,
                    &self.node_buf(q_normed),
                    &q_rope,
                    seq as u32,
                    heads as u32,
                    head_dim as u32,
                    rope_block,
                    rope_stride,
                    cfg.rope_theta,
                    0,
                )?;
                self.graph.record_rope_reindexed(
                    q_normed,
                    q_rope,
                    seq as u32,
                    heads as u32,
                    head_dim as u32,
                    cfg.rope_theta,
                    rope_block,
                    rope_stride,
                    0,
                )?
            } else {
                self.ops.rope_forward(
                    enc,
                    &self.node_buf(q_normed),
                    &q_rope,
                    seq as u32,
                    heads as u32,
                    head_dim as u32,
                    cfg.rope_theta,
                    0,
                )?;
                self.graph.record_rope(
                    q_normed,
                    q_rope,
                    seq as u32,
                    heads as u32,
                    head_dim as u32,
                    cfg.rope_theta,
                    0,
                )?
            };
            if trace {
                self.trace.insert(tag("q_rope"), q);
            }

            let k_rope = self.alloc(seq * kv_dim, "k_rope")?;
            let k = if self.rirope.is_some() {
                self.ops.rirope_forward(
                    enc,
                    &self.node_buf(k_normed),
                    &k_rope,
                    seq as u32,
                    kv_heads as u32,
                    head_dim as u32,
                    rope_block,
                    rope_stride,
                    cfg.rope_theta,
                    1,
                )?;
                self.graph.record_rope_reindexed(
                    k_normed,
                    k_rope,
                    seq as u32,
                    kv_heads as u32,
                    head_dim as u32,
                    cfg.rope_theta,
                    rope_block,
                    rope_stride,
                    1,
                )?
            } else {
                self.ops.rope_forward(
                    enc,
                    &self.node_buf(k_normed),
                    &k_rope,
                    seq as u32,
                    kv_heads as u32,
                    head_dim as u32,
                    cfg.rope_theta,
                    0,
                )?;
                self.graph.record_rope(
                    k_normed,
                    k_rope,
                    seq as u32,
                    kv_heads as u32,
                    head_dim as u32,
                    cfg.rope_theta,
                    0,
                )?
            };
            if trace {
                self.trace.insert(tag("k_rope"), k);
            }

            // GQA: attention reads K/V directly in `[seq, kv_heads, head_dim]`
            // layout, so no expanded copies are materialised in the forward.
            let attn = self.alloc(seq * q_dim, "attn")?;
            let lse = if self
                .ops
                .tiled_attention_eligible(rope_block, head_dim as u32)
            {
                let lse = self.alloc(heads * seq, "attn_lse")?;
                let ran = self.ops.attention_forward_block_lse_kv(
                    enc,
                    &self.node_buf(q),
                    &self.node_buf(k),
                    &self.node_buf(v),
                    &attn,
                    &lse,
                    seq as u32,
                    heads as u32,
                    kv_heads as u32,
                    head_dim as u32,
                    1.0,
                    rope_block,
                )?;
                ran.then_some(lse)
            } else {
                self.ops.attention_forward_block_kv(
                    enc,
                    &self.node_buf(q),
                    &self.node_buf(k),
                    &self.node_buf(v),
                    &attn,
                    seq as u32,
                    heads as u32,
                    kv_heads as u32,
                    head_dim as u32,
                    1.0,
                    rope_block,
                )?;
                None
            };
            let attn = self.graph.record_attention_block_kv(
                q,
                k,
                v,
                attn,
                seq as u32,
                heads as u32,
                kv_heads as u32,
                head_dim as u32,
                1.0,
                rope_block,
            )?;
            if let Some(lse) = lse {
                self.graph.set_attention_lse(attn, lse);
            }

            if trace {
                self.trace.insert(tag("attn"), attn);
            }
            let attn_out = self.matmul(enc, attn, &n("o"), seq, q_dim, h, "attn_out")?;
            if trace {
                self.trace.insert(tag("attn_out"), attn_out);
            }
            let post_attn =
                self.rmsnorm_weighted(enc, attn_out, seq, h, &n("post_attn_norm"), "post_attn")?;
            if trace {
                self.trace.insert(tag("post_attn"), post_attn);
            }
            let x_mid = self.add(enc, x, post_attn, seq * h, "x_mid")?;
            if trace {
                self.trace.insert(tag("x_mid"), x_mid);
            }

            let h_ffn = self.rmsnorm_weighted(enc, x_mid, seq, h, &n("pre_ffn_norm"), "h_ffn")?;
            if trace {
                self.trace.insert(tag("h_ffn"), h_ffn);
            }
            let ffn_out = if cfg.experts == 1 {
                let gate = self.matmul(enc, h_ffn, &n("gate"), seq, h, inter, "gate")?;
                let up = self.matmul(enc, h_ffn, &n("up"), seq, h, inter, "up")?;
                let act = self.alloc(seq * inter, "act")?;
                self.ops.silu_mul_forward(
                    enc,
                    &self.node_buf(gate),
                    &self.node_buf(up),
                    &act,
                    (seq * inter) as u32,
                )?;
                let act = self
                    .graph
                    .record_silu_mul(gate, up, act, (seq * inter) as u32)?;
                if trace {
                    self.trace.insert(tag("gate"), gate);
                }
                if trace {
                    self.trace.insert(tag("act"), act);
                }
                self.matmul(enc, act, &n("down"), seq, inter, h, "ffn_out")?
            } else if std::env::var_os("FERRISRES_GPU_ROUTING").is_none() {
                // Host-readback routing. The router is an f32
                // `[hidden, experts]` matmul; only the selected experts' FFNs
                // are dispatched, on their own gathered rows. It is the
                // default because the device path below, which runs both
                // experts densely, measured slower at seq 4096.
                let router_logits = self.matmul(
                    enc,
                    h_ffn,
                    &n("router"),
                    seq,
                    h,
                    cfg.experts,
                    "router_logits",
                )?;
                // The selection is data, so read the router logits once and
                // resume the graph with a fresh encoder. This is one small
                // readback per layer application (seq x experts floats).
                let host_sync_started = std::time::Instant::now();
                self.flush_encoder(enc)?;
                let raw = read_f32(
                    &self.device,
                    &self.queue,
                    &self.node_buf(router_logits),
                    seq * cfg.experts,
                )?;
                self.host_sync_router_ms += host_sync_started.elapsed().as_secs_f64() * 1e3;
                self.host_sync_router_calls += 1;
                let (selected, probs, gate_scale) = top1_routing(&raw, seq, cfg.experts);

                // Instrumentation: the routing decision is already on the
                // host, so record per-expert utilisation for the gate
                // statistics the M0 gate checks (collapse = one expert takes
                // every token, or gate probabilities decay toward zero).
                let need_counts = record_stats || balance_weight > 0.0;
                let mut expert_counts = vec![0usize; cfg.experts];
                if need_counts {
                    for &s in selected.iter() {
                        if (s as usize) < expert_counts.len() {
                            expert_counts[s as usize] += 1;
                        }
                    }
                }
                let fractions: Vec<f32> = if need_counts {
                    let denom = seq.max(1) as f32;
                    expert_counts.iter().map(|&c| c as f32 / denom).collect()
                } else {
                    Vec::new()
                };
                if record_stats {
                    let denom = seq.max(1) as f32;
                    let mut mean_probs = vec![0.0f32; cfg.experts];
                    for t in 0..seq {
                        for e in 0..cfg.experts {
                            mean_probs[e] += probs[t * cfg.experts + e];
                        }
                    }
                    for p in &mut mean_probs {
                        *p /= denom;
                    }
                    let load_balance_loss = cfg.experts as f32
                        * fractions
                            .iter()
                            .zip(mean_probs.iter())
                            .map(|(f, p)| f * p)
                            .sum::<f32>();
                    self.last_routing_stats.push(RoutingStats {
                        application: tag("router"),
                        expert_counts,
                        gate_prob_sum: gate_scale.iter().sum(),
                        load_balance_loss,
                        usage_entropy: expert_usage_entropy(&fractions),
                        tokens: seq,
                    });
                }
                let balance_fractions = if balance_weight > 0.0 {
                    fractions
                } else {
                    Vec::new()
                };

                let gate_buf = self.alloc(seq, "router_gate")?;
                self.queue
                    .write_buffer(gate_buf.buffer(), 0, bytemuck::cast_slice(&gate_scale));
                let gate_scale_node = self.graph.record_router_top1(
                    router_logits,
                    gate_buf,
                    seq as u32,
                    cfg.experts as u32,
                    selected.clone(),
                    probs,
                    balance_weight,
                    balance_fractions,
                )?;
                if trace {
                    self.trace.insert(tag("router_logits"), router_logits);
                }
                if trace {
                    self.trace.insert(tag("gate_scale"), gate_scale_node);
                }

                let mut contributions: Vec<NodeId> = Vec::new();
                for e in 0..cfg.experts {
                    let rows: Vec<u32> = selected
                        .iter()
                        .enumerate()
                        .filter_map(|(t, &s)| {
                            if s as usize == e {
                                Some(t as u32)
                            } else {
                                None
                            }
                        })
                        .collect();
                    if rows.is_empty() {
                        continue;
                    }
                    let nrows = rows.len();
                    let idx_buf = GpuBuffer::new_device_local(
                        &self.device,
                        &self.queue,
                        bytemuck::cast_slice(&rows),
                        Some("expert_row_indices"),
                    )?;
                    let gathered = self.alloc(nrows * h, "expert_rows")?;
                    self.ops.row_gather_forward(
                        enc,
                        &self.node_buf(h_ffn),
                        &idx_buf,
                        &gathered,
                        nrows as u32,
                        h as u32,
                    )?;
                    let h_rows = self.graph.record_row_gather(
                        h_ffn,
                        gathered,
                        nrows as u32,
                        h as u32,
                        rows.clone(),
                    )?;

                    let weight = |suffix: &str| {
                        if e == 0 {
                            n(suffix)
                        } else {
                            format!("layer{}.expert{}.{}", layer, e, suffix)
                        }
                    };
                    let gate =
                        self.matmul(enc, h_rows, &weight("gate"), nrows, h, inter, "expert_gate")?;
                    let up =
                        self.matmul(enc, h_rows, &weight("up"), nrows, h, inter, "expert_up")?;
                    let act = self.alloc(nrows * inter, "expert_act")?;
                    self.ops.silu_mul_forward(
                        enc,
                        &self.node_buf(gate),
                        &self.node_buf(up),
                        &act,
                        (nrows * inter) as u32,
                    )?;
                    let act = self
                        .graph
                        .record_silu_mul(gate, up, act, (nrows * inter) as u32)?;
                    let out =
                        self.matmul(enc, act, &weight("down"), nrows, inter, h, "expert_out")?;

                    // The expert output is multiplied by the selected softmax
                    // probability, which is what makes the router differentiable.
                    let scale_buf = self.alloc(nrows, "expert_prob")?;
                    self.ops.row_gather_forward(
                        enc,
                        &self.node_buf(gate_scale_node),
                        &idx_buf,
                        &scale_buf,
                        nrows as u32,
                        1,
                    )?;
                    let row_prob = self.graph.record_row_gather(
                        gate_scale_node,
                        scale_buf,
                        nrows as u32,
                        1,
                        rows.clone(),
                    )?;

                    let scattered = self.alloc(seq * h, "expert_scatter")?;
                    self.ops.row_scatter_scale_forward(
                        enc,
                        &self.node_buf(out),
                        &self.node_buf(row_prob),
                        &idx_buf,
                        &scattered,
                        nrows as u32,
                        h as u32,
                    )?;
                    contributions.push(self.graph.record_row_scatter_scale(
                        out,
                        row_prob,
                        scattered,
                        nrows as u32,
                        h as u32,
                        rows,
                    )?);
                }
                let mut sum = contributions.remove(0);
                for other in contributions {
                    sum = self.add(enc, sum, other, seq * h, "moe_sum")?;
                }
                sum
            } else {
                // Device-resident top-1 routing. The router logits stay on the
                // GPU; a one-invocation-per-token kernel writes the softmax
                // probabilities, the selected expert and its gate probability.
                // No `flush_encoder`/`read_f32` happens here, so there is no
                // per-layer host round-trip.
                let router_logits = self.matmul(
                    enc,
                    h_ffn,
                    &n("router"),
                    seq,
                    h,
                    cfg.experts,
                    "router_logits",
                )?;
                let probs_buf = self.alloc(seq * cfg.experts, "router_probs")?;
                let selected_buf = self.alloc(seq, "router_selected")?;
                let gate_buf = self.alloc(seq, "router_gate")?;
                self.ops.router_top1_forward(
                    enc,
                    &self.node_buf(router_logits),
                    &probs_buf,
                    &selected_buf,
                    &gate_buf,
                    seq as u32,
                    cfg.experts as u32,
                )?;
                let probs_id = self.graph.add_input("router_probs", probs_buf)?;
                let selected_id = self.graph.add_input("router_selected", selected_buf)?;
                let gate_scale_node = self.graph.record_router_top1_gpu(
                    router_logits,
                    probs_id,
                    selected_id,
                    gate_buf,
                    seq as u32,
                    cfg.experts as u32,
                )?;
                if trace {
                    self.trace.insert(tag("router_logits"), router_logits);
                    self.trace.insert(tag("gate_scale"), gate_scale_node);
                }

                // Both experts run densely for every token and the unselected
                // contribution is multiplied by exactly zero. This keeps the
                // selected rows' forward values and gradients identical to the
                // gathered path (the extra expert's product is `0 * finite`),
                // while avoiding the per-expert host compaction that would
                // otherwise need an indirect dispatch. The measured surplus is
                // one extra expert FFN; the measured saving is one host
                // round-trip per layer application.
                let identity: Vec<u32> = (0..seq as u32).collect();
                let identity_buf = GpuBuffer::new_device_local(
                    &self.device,
                    &self.queue,
                    bytemuck::cast_slice(&identity),
                    Some("expert_identity_indices"),
                )?;
                let mut contributions: Vec<NodeId> = Vec::new();
                for e in 0..cfg.experts {
                    let mask_buf = self.alloc(seq, "expert_mask")?;
                    self.ops.router_mask_forward(
                        enc,
                        &self.node_buf(selected_id),
                        &self.node_buf(gate_scale_node),
                        &mask_buf,
                        seq as u32,
                        e as u32,
                    )?;
                    let mask_node = self.graph.record_router_mask(
                        gate_scale_node,
                        selected_id,
                        mask_buf,
                        seq as u32,
                        e as u32,
                    )?;

                    let weight = |suffix: &str| {
                        if e == 0 {
                            n(suffix)
                        } else {
                            format!("layer{}.expert{}.{}", layer, e, suffix)
                        }
                    };
                    let gate =
                        self.matmul(enc, h_ffn, &weight("gate"), seq, h, inter, "expert_gate")?;
                    let up = self.matmul(enc, h_ffn, &weight("up"), seq, h, inter, "expert_up")?;
                    let act = self.alloc(seq * inter, "expert_act")?;
                    self.ops.silu_mul_forward(
                        enc,
                        &self.node_buf(gate),
                        &self.node_buf(up),
                        &act,
                        (seq * inter) as u32,
                    )?;
                    let act = self
                        .graph
                        .record_silu_mul(gate, up, act, (seq * inter) as u32)?;
                    let out =
                        self.matmul(enc, act, &weight("down"), seq, inter, h, "expert_out")?;

                    let scaled = self.alloc(seq * h, "expert_scaled")?;
                    self.ops.row_scatter_scale_forward(
                        enc,
                        &self.node_buf(out),
                        &self.node_buf(mask_node),
                        &identity_buf,
                        &scaled,
                        seq as u32,
                        h as u32,
                    )?;
                    contributions.push(self.graph.record_row_scatter_scale(
                        out,
                        mask_node,
                        scaled,
                        seq as u32,
                        h as u32,
                        identity.clone(),
                    )?);
                }
                let mut sum = contributions.remove(0);
                for other in contributions {
                    sum = self.add(enc, sum, other, seq * h, "moe_sum")?;
                }
                sum
            };
            if trace {
                self.trace.insert(tag("ffn_out"), ffn_out);
            }
            let post_ffn =
                self.rmsnorm_weighted(enc, ffn_out, seq, h, &n("post_ffn_norm"), "post_ffn")?;
            let summed = self.add(enc, x_mid, post_ffn, seq * h, "x_sum")?;

            let scaled = self.alloc(seq * h, "layer_out")?;
            let scalar_id = self.param_id(&n("layer_scalar"));
            self.ops.layer_scale_forward(
                enc,
                &self.node_buf(summed),
                &self.node_buf(scalar_id),
                &scaled,
                (seq * h) as u32,
            )?;
            x = self
                .graph
                .record_layer_scale(summed, scalar_id, scaled, (seq * h) as u32)?;
            if trace {
                self.trace.insert(tag("x_out"), x);
            }
        }
        Ok(x)
    }

    /// Record one forward pass. Returns `(logits_node, loss_node)`; the logits
    /// node's buffer can be read back for the loss value. The tape is rebuilt
    /// every step while parameter nodes stay put.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<(NodeId, NodeId)> {
        let forward_started = std::time::Instant::now();
        let cfg = self.config;
        let seq = tokens.len();
        if seq == 0 || seq > cfg.max_seq {
            return Err(FerrisResError::Shape(format!(
                "sequence length {} outside 1..={}",
                seq, cfg.max_seq
            )));
        }
        let h = cfg.hidden;
        if cfg.experts > 1
            && self.moe_load_balance_weight > 0.0
            && std::env::var_os("FERRISRES_GPU_ROUTING").is_some()
        {
            return Err(FerrisResError::Unsupported(
                "MoE load-balance auxiliary loss requires the host routing path; unset FERRISRES_GPU_ROUTING"
                    .to_string(),
            ));
        }

        self.graph.clear_activations();
        self.trace.clear();
        self.host_sync_router_ms = 0.0;
        self.host_sync_router_calls = 0;
        self.host_sync_norm_ms = 0.0;
        self.host_sync_norm_calls = 0;
        // Drop the previous step's visit checkpoints; the graph no longer
        // references them and the backward pass has consumed them.
        self.visit_checkpoints.clear();
        self.visit_final_input = None;

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gpu_train_forward"),
            });

        let mut x = self.embedding_forward(&mut enc, tokens, seq)?;
        self.trace.insert("embed_scaled".to_string(), x);
        self.last_tokens = tokens.to_vec();

        // Looped depth: the stored layer stack is applied `visits` times.
        self.last_layer_norms.clear();
        self.last_routing_stats.clear();
        if self.checkpoint_visits {
            // One visit at a time. Only its `[seq, hidden]` output survives;
            // the backward pass rebuilds the visit and seeds it with the
            // upstream gradient, so ten visits cost one visit's activations.
            self.visit_checkpoints.clear();
            let mut x_node = x;
            // Per-layer budget decides which visit is that layer's last one.
            // A grouped scope gives non-looping layers budget 1, so they run
            // only at visit 0; reading their norm at the final visit would
            // miss them and desync `last_layer_norms` from layer indices.
            let budgets = self.layer_budgets(self.visits_this_step);
            let last_visit = last_visit_plan(&budgets);
            let visits_now = budgets.iter().copied().max().unwrap_or(1);
            // Indexed by layer so a grouped scope's early-stopping layers keep
            // their own slot instead of shifting the vector.
            self.last_layer_norms = vec![f32::NAN; cfg.num_layers];
            for visit in 0..visits_now {
                let last = visit + 1 == visits_now;
                // Trace the visit when some layer's last application happens
                // here, so the diagnostic below can read it. For a uniform
                // scope that is only the final visit, unchanged.
                let trace_here = last_visit.contains(&visit);
                let x_out = self.apply_stack(&mut enc, x_node, seq, visit, trace_here, true)?;
                let cp = self.alloc(seq * h, "visit_checkpoint")?;
                enc.copy_buffer_to_buffer(
                    self.node_buf(x_out).buffer(),
                    0,
                    cp.buffer(),
                    0,
                    (seq * h * std::mem::size_of::<f32>()) as u64,
                );
                self.flush_encoder(&mut enc)?;
                // `last_layer_norms` is a ternary diagnostic only. Reading
                // every layer's [seq, hidden] output back here cost eight
                // synchronous round-trips per f32 forward and was a measured
                // host gap at seq 4096. Keep it for ternary, where
                // `ternary_layer_stats` consumes it every step; skip it for
                // f32/bf16, whose checkpoint does not carry the value. Each
                // layer is read at its own last visit and stored at its layer
                // index, so a grouped scope's non-looping layers (which stop
                // early) still get a finite norm instead of a false NaN.
                if self.precision == Precision::Ternary {
                    let host_sync_started = std::time::Instant::now();
                    let mut read_any = false;
                    for layer in 0..cfg.num_layers {
                        if last_visit[layer] != visit {
                            continue;
                        }
                        let step = visit * cfg.num_layers + layer;
                        if let Some(&id) = self.trace.get(&format!("S{}.L{}.x_out", step, layer)) {
                            let buf = self.node_buf(id);
                            let values = read_f32(
                                &self.device,
                                &self.queue,
                                &buf,
                                buf.size() / std::mem::size_of::<f32>(),
                            )?;
                            self.host_sync_norm_calls += 1;
                            self.last_layer_norms[layer] = ternary::l2_norm(&values);
                            read_any = true;
                        }
                    }
                    if read_any {
                        self.host_sync_norm_ms += host_sync_started.elapsed().as_secs_f64() * 1e3;
                    }
                }
                self.graph.clear_activations();
                self.trace.clear();
                self.visit_checkpoints.push(cp.clone());
                if !last {
                    x_node = self.graph.add_input("visit_input", cp)?;
                }
            }
            let final_buf = self.visit_checkpoints.last().unwrap().clone();
            let x_final = self.graph.add_input("visit_final", final_buf)?;
            self.visit_final_input = Some(x_final);
            x = x_final;
        } else {
            self.visit_final_input = None;
            let visits_now = self.max_layer_visits();
            for visit in 0..visits_now {
                x = self.apply_stack(&mut enc, x, seq, visit, true, true)?;
            }
        }

        let h_final = self.rmsnorm_weighted(&mut enc, x, seq, h, "final_norm", "h_final")?;
        self.trace.insert("h_final".to_string(), h_final);
        let logits = if cfg.tie_embeddings {
            // Tied head: logits = h @ embed^T with embed stored [vocab, hidden].
            // The embedding parameter node is the one the token gather already
            // used, so its gradient accumulates from both uses.
            let out = self.alloc(seq * cfg.vocab, "logits")?;
            self.ops.tied_head_forward(
                &mut enc,
                &self.node_buf(h_final),
                &self.weight_buf("embed"),
                &out,
                seq as u32,
                h as u32,
                cfg.vocab as u32,
            )?;
            let embed_id = self.param_id("embed");
            self.graph.record_tied_head(
                h_final,
                embed_id,
                out,
                seq as u32,
                h as u32,
                cfg.vocab as u32,
            )?
        } else {
            self.matmul(&mut enc, h_final, "lm_head", seq, h, cfg.vocab, "logits")?
        };

        // Next-token targets: row t predicts tokens[t + 1]. The loss op divides
        // by `batch_size`, so pass seq - 1 rows to match the CPU loss exactly.
        let targets: Vec<u32> = tokens[1..].to_vec();
        let target_buf = GpuBuffer::new_device_local(
            &self.device,
            &self.queue,
            bytemuck::cast_slice(&targets),
            Some("targets"),
        )?;
        let targets_id = self.graph.add_input("targets", target_buf)?;
        let loss_buf = self.alloc(1, "loss")?;
        let loss = self.graph.record_loss(
            logits,
            targets_id,
            loss_buf,
            (seq - 1) as u32,
            cfg.vocab as u32,
        )?;

        // Record the loss the loop logs. `record_loss` only adds the tape entry;
        // without this dispatch the loss node's buffer is never written, so a
        // reader sees the zero the allocation starts with. `seq == 1` has no
        // prediction, and the CPU loss is 0 there too.
        if seq > 1 {
            let rows = (seq - 1) as u32;
            let row_loss = self.alloc(seq - 1, "loss_rows")?;
            // `[row_max, 1/sum(exp)]` per row, handed to the backward pass so it
            // does not read the logit block a second time.
            let row_stats = self.alloc((seq - 1) * 2, "loss_row_stats")?;
            self.ops.loss_value(
                &mut enc,
                &self.node_buf(logits),
                &self.node_buf(targets_id),
                &row_loss,
                &row_stats,
                &self.node_buf(loss),
                rows,
                cfg.vocab as u32,
            )?;
            self.graph.record_loss_stats(loss, row_stats);
        }

        // MTP (DMTP) auxiliary subgraph. Row t of the module predicts token
        // t+2 from the concatenation [h_final[t], embed[tokens[t+1]]]; its loss
        // carries the module's own weight, so the main LM loss (scale 1.0) is
        // untouched. Recorded only when the module is present, which keeps the
        // default path bit-identical.
        if self.mtp_loss_weight != 0.0 {
            let mtp_rows = seq.saturating_sub(2);
            if mtp_rows > 0 {
                let two_h = 2 * h;
                // Shifted embedding gather: row t reads tokens[t + 1]. The CPU
                // concat copies the raw embedding row, so no sqrt(hidden) scale
                // is applied here (unlike the main input embedding).
                let mtp_tokens: Vec<u32> = tokens[1..1 + mtp_rows].to_vec();
                let mtp_ids_buf = GpuBuffer::new_device_local(
                    &self.device,
                    &self.queue,
                    bytemuck::cast_slice(&mtp_tokens),
                    Some("mtp_token_ids"),
                )?;
                let mtp_ids = self.graph.add_input("mtp_token_ids", mtp_ids_buf)?;
                let mtp_emb_buf = self.alloc(mtp_rows * h, "mtp_emb")?;
                self.ops.embedding_forward(
                    &mut enc,
                    &self.node_buf(mtp_ids),
                    &self.weights["embed"],
                    &mtp_emb_buf,
                    mtp_rows as u32,
                    cfg.vocab as u32,
                    h as u32,
                )?;
                let embed_w = self.param_id("embed");
                let mtp_emb = self.graph.record_embedding_gather(
                    mtp_ids,
                    embed_w,
                    mtp_emb_buf,
                    cfg.vocab as u32,
                    h as u32,
                )?;
                // concat([h_final[t], mtp_emb[t]]) -> [mtp_rows, 2h]. The first
                // input is h_final itself; the kernel reads its first mtp_rows
                // rows and the backward accumulates into both inputs.
                let mtp_concat_buf = self.alloc(mtp_rows * two_h, "mtp_concat")?;
                self.ops.concat_forward(
                    &mut enc,
                    &self.node_buf(h_final),
                    &self.node_buf(mtp_emb),
                    &mtp_concat_buf,
                    mtp_rows as u32,
                    h as u32,
                )?;
                let mtp_concat = self.graph.record_concat(
                    h_final,
                    mtp_emb,
                    mtp_concat_buf,
                    mtp_rows as u32,
                    h as u32,
                )?;
                let mtp_normed = self.rmsnorm_weighted(
                    &mut enc,
                    mtp_concat,
                    mtp_rows,
                    two_h,
                    "mtp.norm",
                    "mtp_normed",
                )?;
                let mtp_hidden = self.matmul(
                    &mut enc,
                    mtp_normed,
                    "mtp.proj",
                    mtp_rows,
                    two_h,
                    h,
                    "mtp_hidden",
                )?;
                let mtp_logits = if cfg.tie_embeddings {
                    let out = self.alloc(mtp_rows * cfg.vocab, "mtp_logits")?;
                    self.ops.tied_head_forward(
                        &mut enc,
                        &self.node_buf(mtp_hidden),
                        &self.weight_buf("embed"),
                        &out,
                        mtp_rows as u32,
                        h as u32,
                        cfg.vocab as u32,
                    )?;
                    let embed_id = self.param_id("embed");
                    self.graph.record_tied_head(
                        mtp_hidden,
                        embed_id,
                        out,
                        mtp_rows as u32,
                        h as u32,
                        cfg.vocab as u32,
                    )?
                } else {
                    self.matmul(
                        &mut enc,
                        mtp_hidden,
                        "lm_head",
                        mtp_rows,
                        h,
                        cfg.vocab,
                        "mtp_logits",
                    )?
                };
                // Row t of the MTP head predicts tokens[t + 2].
                let mtp_targets: Vec<u32> = tokens[2..].to_vec();
                let mtp_target_buf = GpuBuffer::new_device_local(
                    &self.device,
                    &self.queue,
                    bytemuck::cast_slice(&mtp_targets),
                    Some("mtp_targets"),
                )?;
                let mtp_targets_id = self.graph.add_input("mtp_targets", mtp_target_buf)?;
                let mtp_loss_buf = self.alloc(1, "mtp_loss")?;
                let mtp_loss = self.graph.record_loss_weighted(
                    mtp_logits,
                    mtp_targets_id,
                    mtp_loss_buf,
                    mtp_rows as u32,
                    cfg.vocab as u32,
                    self.mtp_loss_weight,
                )?;
                // Compute the auxiliary loss value and cache its softmax stats
                // so the backward pass does not re-read the logit block.
                let row_loss = self.alloc(mtp_rows, "mtp_loss_rows")?;
                let row_stats = self.alloc(mtp_rows * 2, "mtp_loss_row_stats")?;
                self.ops.loss_value(
                    &mut enc,
                    &self.node_buf(mtp_logits),
                    &self.node_buf(mtp_targets_id),
                    &row_loss,
                    &row_stats,
                    &self.node_buf(mtp_loss),
                    mtp_rows as u32,
                    cfg.vocab as u32,
                )?;
                self.graph.record_loss_stats(mtp_loss, row_stats);
                // Diagnostic traces so parity tests can localise the first
                // diverging MTP activation without re-deriving node ids.
                self.trace.insert("mtp_logits".to_string(), mtp_logits);
                self.trace.insert("mtp_loss".to_string(), mtp_loss);
                self.trace.insert("mtp_concat".to_string(), mtp_concat);
                self.trace.insert("mtp_hidden".to_string(), mtp_hidden);
                self.trace.insert("mtp_normed".to_string(), mtp_normed);
            }
        }

        crate::compute::profile::resolve(&mut enc);
        self.queue.submit(std::iter::once(enc.finish()));
        self.device.poll(wgpu::PollType::wait_indefinitely()).ok();
        crate::compute::profile::drain(&self.device, &self.queue);
        if std::env::var_os("FERRISRES_HOST_SYNC_TRACE").is_some() {
            let forward_ms = forward_started.elapsed().as_secs_f64() * 1e3;
            println!(
                "host sync: forward={:.1}ms router={:.1}ms/{} norm={:.1}ms/{} precision={}",
                forward_ms,
                self.host_sync_router_ms,
                self.host_sync_router_calls,
                self.host_sync_norm_ms,
                self.host_sync_norm_calls,
                self.precision.as_str(),
            );
        }
        Ok((logits, loss))
    }

    /// Drop every activation node from the tape. Safe once the backward pass
    /// has run: parameter gradients live on the parameter nodes, which are
    /// kept. The training loop calls this before allocating the accumulation
    /// buffers, so a deep (looped) forward does not have to coexist with them.
    pub fn clear_activations(&mut self) {
        self.graph.clear_activations();
        self.trace.clear();
    }

    /// Force (or disable) visit-level checkpointing. The parity tests set it
    /// explicitly so both graphs are checked.
    pub fn set_visit_checkpointing(&mut self, on: bool) {
        self.checkpoint_visits = on;
    }

    /// Set the visit count the next forward pass applies. Per-step visit
    /// sampling calls this before every step; without sampling the value stays
    /// at `config.visits`.
    pub fn set_visits_this_step(&mut self, visits: usize) {
        self.visits_this_step = visits;
    }

    /// Per-layer visit budgets for the next forward/backward. Empty means the
    /// uniform whole-stack path (`visits_this_step` for every layer).
    pub fn loop_budgets(&self) -> &[usize] {
        &self.loop_budgets
    }

    /// The number of visits the deepest layer receives. Visit sampling scales
    /// this with the sampled depth so a grouped scope keeps its shape.
    pub fn max_layer_visits(&self) -> usize {
        self.layer_budgets(self.visits_this_step)
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
    }

    /// Resolve per-layer budgets for `visits`, scaling grouped budgets by
    /// `visits / config.visits` so per-step visit sampling keeps the scope's
    /// relative shape. Empty groups give the uniform budget for every layer.
    fn layer_budgets(&self, visits: usize) -> Vec<usize> {
        if self.loop_budgets.is_empty() {
            return vec![visits.max(1); self.config.num_layers];
        }
        let base = self.config.visits.max(1) as f32;
        let scale = visits.max(1) as f32 / base;
        self.loop_budgets
            .iter()
            .map(|b| ((*b).max(1) as f32 * scale).round().max(1.0) as usize)
            .collect()
    }

    /// The visit count the next forward pass will apply.
    pub fn visits_this_step(&self) -> usize {
        self.visits_this_step
    }

    /// Host-side routing statistics from the most recent forward pass. Empty
    /// when routing stayed on the device (`FERRISRES_GPU_ROUTING`) or the
    /// model is dense.
    pub fn routing_stats(&self) -> Vec<RoutingStats> {
        self.last_routing_stats.clone()
    }

    pub fn node_id(&self, name: &str) -> Option<NodeId> {
        self.trace.get(name).copied()
    }

    pub fn read_logits(&self, logits: NodeId, len: usize) -> Result<Vec<f32>> {
        let buf = self.node_buf(logits);
        read_f32(&self.device, &self.queue, &buf, len)
    }

    /// Read a single f32 value from a node (e.g., the loss node).
    pub fn read_scalar(&self, node: NodeId) -> Result<f32> {
        let buf = self.node_buf(node);
        let vals = read_f32(&self.device, &self.queue, &buf, 1)?;
        Ok(vals[0])
    }

    /// Run the recorded backward pass. Parameter gradients land in each
    /// parameter node's `grad` buffer, zeroed first by the pass.
    pub fn backward(&mut self, loss: NodeId) -> Result<()> {
        if self.profile_bwd_split {
            self.profile_bwd_split = false;
            let stats = self.backward.profile_split(&mut self.graph, loss)?;
            tracing::info!(
                event = "backward_split",
                da_ms = stats.da_ms,
                dw_ms = stats.dw_ms,
                other_ms = stats.other_ms,
                da_calls = stats.da_calls,
                dw_calls = stats.dw_calls,
                other_calls = stats.other_calls,
                "backward split: dA={:.1}ms ({} calls) dW={:.1}ms ({} calls) other={:.1}ms ({} calls)",
                stats.da_ms,
                stats.da_calls,
                stats.dw_ms,
                stats.dw_calls,
                stats.other_ms,
                stats.other_calls
            );
            for (label, ms, calls) in &stats.by_kind {
                tracing::info!(
                    event = "backward_split_kind",
                    "backward split kind: {}={:.1}ms ({} calls)",
                    label,
                    ms,
                    calls
                );
            }
            return Ok(());
        }
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gpu_train_backward"),
            });
        // The first window of a step starts from zero; later windows add to the
        // gradients already in the parameter nodes.
        let zero_grads = self.windows_accumulated == 0;
        if !self.checkpoint_visits {
            self.backward
                .run(&mut self.graph, &mut enc, loss, zero_grads)?;
            crate::compute::profile::resolve(&mut enc);
            self.queue.submit(std::iter::once(enc.finish()));
            self.device.poll(wgpu::PollType::wait_indefinitely()).ok();
            crate::compute::profile::drain(&self.device, &self.queue);
            return Ok(());
        }

        let h = self.config.hidden;
        let final_input = self.visit_final_input.ok_or_else(|| {
            FerrisResError::Device("checkpointed backward needs the final visit input node".into())
        })?;
        let final_size = self
            .graph
            .get_node(final_input)
            .ok_or_else(|| FerrisResError::Device("final visit input node missing".into()))?
            .buf()
            .size();
        let seq = final_size / std::mem::size_of::<f32>() / h;
        let dx_bytes = seq * h * std::mem::size_of::<f32>();

        // Head graph: zero every gradient (parameters included) exactly once,
        // then propagate the loss to `dL/dx_final`.
        self.backward
            .run(&mut self.graph, &mut enc, loss, zero_grads)?;
        let mut dx = self.alloc(seq * h, "dx_visit")?;
        {
            let grad = self
                .graph
                .get_node(final_input)
                .unwrap()
                .grad()
                .buffer()
                .clone();
            enc.copy_buffer_to_buffer(&grad, 0, dx.buffer(), 0, dx_bytes as u64);
        }
        self.flush_encoder(&mut enc)?;
        self.graph.clear_activations();
        self.trace.clear();
        self.visit_final_input = None;

        // Rebuild each visit from its checkpoint and seed the rebuilt output
        // with the gradient that arrived from the following visit. Parameter
        // gradients accumulate across all rebuilds; nothing is zeroed here.
        for visit in (0..self.visit_checkpoints.len()).rev() {
            // Visit 0's input is the embedding graph, not a checkpoint, and its
            // gradient must reach the embedding table.
            let x_in = if visit == 0 {
                let tokens = self.last_tokens.clone();
                self.embedding_forward(&mut enc, &tokens, seq)?
            } else {
                // The input of visit v is the output of visit v-1.
                let checkpoint = self.visit_checkpoints[visit - 1].clone();
                self.graph.add_input("visit_back_in", checkpoint)?
            };
            let x_out = self.apply_stack(&mut enc, x_in, seq, visit, false, false)?;
            self.backward
                .run_seeded(&mut self.graph, &mut enc, x_out, &dx)?;
            let next = self.alloc(seq * h, "dx_visit")?;
            {
                let grad = self
                    .graph
                    .get_node(x_in)
                    .ok_or_else(|| FerrisResError::Device("visit input vanished".into()))?
                    .grad()
                    .buffer()
                    .clone();
                enc.copy_buffer_to_buffer(&grad, 0, next.buffer(), 0, dx_bytes as u64);
            }
            self.flush_encoder(&mut enc)?;
            self.graph.clear_activations();
            self.trace.clear();
            dx = next;
        }
        Ok(())
    }

    fn ensure_accumulators(&mut self) -> Result<()> {
        if !self.grad_acc.is_empty() {
            return Ok(());
        }
        for name in &self.param_order {
            let numel = self.param_numel(name);
            self.grad_acc
                .insert(name.clone(), self.alloc(numel, "grad_acc")?);
        }
        Ok(())
    }

    /// Point the accumulators at this step's parameter gradients.
    ///
    /// The backward pass writes each window's gradient into the parameter node's
    /// own gradient buffer and adds to whatever is already there (`matmul_grad_b`
    /// is `grad = grad + acc`). It is the *trainer* that decides when those
    /// buffers start from zero: the first window of a step zeroes them, later
    /// windows do not. So a step needs no accumulation pass at all — only a
    /// first-window alias, and the optimizer then reads the parameter nodes.
    ///
    /// Before this, every step copied every gradient (~1 GB at the Small shape)
    /// into a second set of buffers and then summed the remaining windows into
    /// that copy, for a buffer the optimizer reads exactly once.
    pub fn accumulate_grads(&mut self) -> Result<()> {
        if self.windows_accumulated == 0 {
            for name in &self.param_order {
                let grad = self
                    .graph
                    .get_node(self.param_nodes[name])
                    .expect("parameter node")
                    .grad()
                    .clone();
                self.grad_acc.insert(name.clone(), grad);
            }
        }
        self.windows_accumulated += 1;
        Ok(())
    }

    pub fn reset_accumulators(&mut self) -> Result<()> {
        // The next step's first window **copies** into each accumulator
        // (`windows_accumulated == 0`), so a zero fill here would rewrite
        // every parameter's accumulator — 444 MB at the Small shape — only for
        // the copy to overwrite it. Reset the counter and nothing else. The
        // previous version wrote zero into each accumulator with a scale
        // kernel, and before that copied a host zero buffer over PCIe.
        self.windows_accumulated = 0;
        Ok(())
    }

    /// Global L2 norm of the accumulated gradients.
    ///
    /// Every parameter's gradient buffer is copied into one staging buffer in a
    /// single encoder, then the squared sum is formed on the host after one
    /// submit, one poll and one map. Reading each parameter with [`read_f32`]
    /// would be ~200 synchronous round-trips per step.
    ///
    /// The result depends only on the gradient values, not on parameter names
    /// or their order in `param_order`.
    pub fn gradient_norm(&self) -> Result<f32> {
        let total_bytes: usize = self
            .param_order
            .iter()
            .map(|name| self.weights[name].size())
            .sum();
        if total_bytes == 0 {
            return Ok(0.0);
        }
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grad_norm_staging"),
            size: total_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("grad_norm_copy"),
            });
        let mut offset = 0u64;
        for name in &self.param_order {
            // After `accumulate_grads` the accumulator is the buffer Adam will
            // read; before the first window the parameter node's own gradient
            // buffer is the only one that exists.
            let grad = self
                .grad_acc
                .get(name)
                .unwrap_or_else(|| {
                    self.graph
                        .get_node(self.param_nodes[name])
                        .expect("parameter node")
                        .grad()
                })
                .buffer();
            let bytes = self.weights[name].size() as u64;
            enc.copy_buffer_to_buffer(grad, 0, &staging, offset, bytes);
            offset += bytes;
        }
        self.queue.submit(std::iter::once(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).ok();
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|_| FerrisResError::Device("gradient norm map failed".into()))?
            .map_err(|_| FerrisResError::Device("gradient norm map failed".into()))?;

        let data = slice.get_mapped_range();
        let values: &[f32] = bytemuck::cast_slice(&data);
        let sum_sq: f64 = values.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        drop(data);
        staging.unmap();
        Ok(sum_sq.sqrt() as f32)
    }

    /// Scale applied to the accumulated gradient before Adam.
    ///
    /// `1.0` when clipping is disabled, so the default step is unchanged.
    /// Otherwise `min(clip / (norm + 1e-6), 1.0)`: clipping never amplifies a
    /// small gradient, only shrinks a large one.
    pub fn clip_scale(&self) -> Result<f32> {
        if self.grad_clip <= 0.0 {
            return Ok(1.0);
        }
        let norm = self.gradient_norm()?;
        Ok((self.grad_clip / (norm + 1e-6)).min(1.0))
    }

    /// One Adam step using the accumulated gradients scaled by `1 / windows`.
    pub fn step_accumulated(&mut self, lr: f32, windows: u32) -> Result<()> {
        self.ensure_accumulators()?;
        self.adam.set_learning_rate(lr);
        // A batch's mean is applied by the optimizer kernel, so no pass reads
        // and rewrites every gradient (~1 GB at the Small shape) to divide it.
        let mut grad_scale = 1.0 / windows.max(1) as f32;
        // Optional global-norm clipping. At `grad_clip == 0.0` `clip_scale`
        // returns 1.0 without a norm readback, so the default step allocates
        // no staging buffer, submits no extra work and reads nothing back.
        grad_scale *= self.clip_scale()?;
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gpu_train_step"),
            });
        // Split the fields so the Adam borrow and the parameter/gradient
        // borrows do not overlap through `self`.
        let GpuModel {
            adam,
            weights,
            param_order,
            grad_acc,
            ..
        } = self;
        // The step must use the **accumulated, scaled** gradient. Reading
        // `graph.get_node(node).grad()` here takes only the last window's raw
        // gradient and discards the other windows and the 1/windows scale, which
        // makes an effective learning rate of lr * windows. That diverges for any
        // batch size above 1 while a single-window run looks perfect.
        let items: Vec<(&str, &GpuBuffer, &GpuBuffer, u32)> = param_order
            .iter()
            .map(|name| {
                let numel = (weights[name].size() / std::mem::size_of::<f32>()) as u32;
                (name.as_str(), &weights[name], &grad_acc[name], numel)
            })
            .collect();
        adam.step_all_scaled(&mut enc, &items, grad_scale)?;
        crate::compute::profile::resolve(&mut enc);
        self.queue.submit(std::iter::once(enc.finish()));
        self.device.poll(wgpu::PollType::wait_indefinitely()).ok();
        crate::compute::profile::drain(&self.device, &self.queue);
        Ok(())
    }

    /// Training precision this model was built with.
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Rebuild every shipping-precision forward buffer from the current master
    /// weights. Called after each optimizer step (or every N steps, see
    /// `--ternary-refresh-every`); this is what makes the quantiser part of
    /// training rather than a post-hoc conversion.
    ///
    /// The transform currently runs on the host: the master buffer is read
    /// back, quantised, and written to the forward buffer. A device-side
    /// quantise kernel would remove this readback, but correctness (and the
    /// per-layer zero statistic) is established here first.
    pub fn refresh_forward_weights(&mut self) -> Result<()> {
        self.refresh_forward_weights_timed(true).map(|_| ())
    }

    /// As [`Self::refresh_forward_weights`], returning where the time went.
    ///
    /// Only tensors that actually get a forward copy are read back. Under
    /// `--precision ternary` the embedding and LM head stay f32, so reading
    /// them back every step moved ~200 MiB across PCIe for nothing. The
    /// quantised tensor is reused for the per-layer zero statistic instead of
    /// quantising the same master twice.
    /// `read_ms`, `quantise_ms` and `upload_ms` are summed over every tensor in
    /// this refresh, so a step that refreshes none reports all zero.
    pub fn refresh_forward_weights_timed(&mut self, device_quantise: bool) -> Result<RefreshStats> {
        if self.precision == Precision::Ternary && !self.packed_weights.is_empty() {
            return self.refresh_packed_weights(device_quantise);
        }
        if device_quantise
            && self.precision == Precision::Ternary
            && self.ternary_quantise.is_some()
        {
            return self.refresh_forward_weights_on_device();
        }
        let mut stats = RefreshStats::default();
        if !self.precision.is_transformed() {
            return Ok(stats);
        }
        let mut layer_zeros: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        for name in &self.param_order {
            if !self.forward_weights.contains_key(name) {
                continue;
            }
            let t = std::time::Instant::now();
            let master = self.read_param(name)?;
            stats.read_ms += t.elapsed().as_secs_f64() * 1e3;
            stats.bytes_read += (master.len() * std::mem::size_of::<f32>()) as u64;
            stats.tensors += 1;

            let t = std::time::Instant::now();
            let transformed = match self.precision {
                Precision::Bf16 => ternary::round_slice_to_bf16(&master),
                Precision::Ternary => {
                    let quantised = ternary::TernaryTensor::quantise(&master, self.ternary_config);
                    if let Some(layer) = layer_index(name) {
                        let zeros = quantised.values.iter().filter(|&&v| v == 0).count();
                        let entry = layer_zeros.entry(layer).or_insert((0, 0));
                        entry.0 += zeros;
                        entry.1 += quantised.values.len();
                    }
                    quantised.dequantise()
                }
                Precision::F32 => continue,
            };
            stats.quantise_ms += t.elapsed().as_secs_f64() * 1e3;

            let buf = self.forward_weights.get_mut(name).ok_or_else(|| {
                FerrisResError::Device(format!(
                    "{} precision: no forward buffer registered for `{}`",
                    self.precision, name
                ))
            })?;
            let t = std::time::Instant::now();
            self.queue
                .write_buffer(buf.buffer(), 0, bytemuck::cast_slice(&transformed));
            stats.upload_ms += t.elapsed().as_secs_f64() * 1e3;
            stats.bytes_written += (transformed.len() * std::mem::size_of::<f32>()) as u64;
        }
        self.device.poll(wgpu::PollType::wait_indefinitely()).ok();
        self.ternary_zero_fractions = layer_zeros
            .into_iter()
            .map(|(layer, (zeros, total))| {
                (
                    layer,
                    if total == 0 {
                        0.0
                    } else {
                        zeros as f32 / total as f32
                    },
                )
            })
            .collect();
        Ok(stats)
    }

    /// Packed refresh: the master never has to produce an f32 forward copy.
    /// On the device the packer writes the 2-bit words and the group scales in
    /// two passes and counts zeros; the host fallback reads the master back,
    /// quantises, packs, and uploads, and its transfer is counted.
    fn refresh_packed_weights(&mut self, device_quantise: bool) -> Result<RefreshStats> {
        let zeros_len = self.quantise_zeros.as_ref().map(|b| b.size()).unwrap_or(0);
        if zeros_len > 0 {
            self.queue.write_buffer(
                self.quantise_zeros.as_ref().unwrap().buffer(),
                0,
                &vec![0u8; zeros_len],
            );
        }
        let max_abs = self.ternary_config.scale_rule == ternary::ScaleRule::MaxAbs;
        let group_size = self.ternary_config.group_size as u32;
        let mut stats = RefreshStats::default();
        let mut layer_zeros: BTreeMap<usize, (usize, usize)> = BTreeMap::new();

        if device_quantise && self.ternary_pack.is_some() {
            stats.used_device = true;
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gpu_train_refresh_packed_device"),
                });
            {
                let pack = self.ternary_pack.as_ref().expect("ternary packer");
                let zeros = self.quantise_zeros.as_ref().expect("zero counters");
                for (index, name) in self.param_order.iter().enumerate() {
                    let Some(packed) = self.packed_weights.get(name) else {
                        continue;
                    };
                    let master = &self.weights[name];
                    let numel = (master.size() / std::mem::size_of::<f32>()) as u32;
                    pack.dispatch(
                        &mut enc,
                        master,
                        &packed.packed,
                        &packed.scales,
                        zeros,
                        packed.rows,
                        packed.cols,
                        packed.group_size,
                        max_abs,
                        index as u32,
                    )?;
                    stats.tensors += 1;
                    let groups = (packed.rows * packed.cols).div_ceil(group_size);
                    stats.device_bytes += u64::from(numel) * 4
                        + u64::from(packed.rows * packed.cols.div_ceil(16)) * 4
                        + u64::from(groups) * 4;
                }
            }
            crate::compute::profile::resolve(&mut enc);
            self.queue.submit(std::iter::once(enc.finish()));
            self.device.poll(wgpu::PollType::wait_indefinitely()).ok();
            crate::compute::profile::drain(&self.device, &self.queue);

            if zeros_len > 0 {
                let t = std::time::Instant::now();
                let mut raw = vec![0u8; zeros_len];
                self.quantise_zeros
                    .as_ref()
                    .unwrap()
                    .read(&self.device, &self.queue, &mut raw)?;
                let counts: &[u32] = bytemuck::cast_slice(&raw);
                stats.read_ms += t.elapsed().as_secs_f64() * 1e3;
                stats.bytes_read += zeros_len as u64;
                for (index, name) in self.param_order.iter().enumerate() {
                    let Some(layer) = layer_index(name) else {
                        continue;
                    };
                    let Some(packed) = self.packed_weights.get(name) else {
                        continue;
                    };
                    let entry = layer_zeros.entry(layer).or_insert((0, 0));
                    entry.0 += counts.get(index).copied().unwrap_or(0) as usize;
                    entry.1 += (packed.rows * packed.cols) as usize;
                }
            }
        } else {
            for name in &self.param_order {
                let Some(packed) = self.packed_weights.get(name) else {
                    continue;
                };
                let rows = packed.rows as usize;
                let cols = packed.cols as usize;
                let t = std::time::Instant::now();
                let master = self.read_param(name)?;
                stats.read_ms += t.elapsed().as_secs_f64() * 1e3;
                stats.bytes_read += (master.len() * std::mem::size_of::<f32>()) as u64;
                stats.tensors += 1;

                let t = std::time::Instant::now();
                let tensor = ternary::TernaryTensor::quantise(&master, self.ternary_config);
                let packed_values = PackedTernary::from_ternary(&tensor, rows, cols);
                if let Some(layer) = layer_index(name) {
                    let zeros = tensor.values.iter().filter(|&&v| v == 0).count();
                    let entry = layer_zeros.entry(layer).or_insert((0, 0));
                    entry.0 += zeros;
                    entry.1 += tensor.values.len();
                }
                stats.quantise_ms += t.elapsed().as_secs_f64() * 1e3;

                let packed = self.packed_weights.get(name).expect("packed weight");
                let t = std::time::Instant::now();
                self.queue.write_buffer(
                    packed.packed.buffer(),
                    0,
                    bytemuck::cast_slice(&packed_values.packed),
                );
                self.queue.write_buffer(
                    packed.scales.buffer(),
                    0,
                    bytemuck::cast_slice(&packed_values.scales),
                );
                stats.upload_ms += t.elapsed().as_secs_f64() * 1e3;
                stats.bytes_written += ((packed_values.packed.len() + packed_values.scales.len())
                    * std::mem::size_of::<u32>()) as u64;
            }
            self.device.poll(wgpu::PollType::wait_indefinitely()).ok();
        }

        self.ternary_zero_fractions = layer_zeros
            .into_iter()
            .map(|(layer, (zeros, total))| {
                (
                    layer,
                    if total == 0 {
                        0.0
                    } else {
                        zeros as f32 / total as f32
                    },
                )
            })
            .collect();
        Ok(stats)
    }

    /// Ternary refresh without a master readback: one WGSL pass per tensor
    /// writes the dequantised forward copy in place and counts zeros.
    fn refresh_forward_weights_on_device(&mut self) -> Result<RefreshStats> {
        let mut stats = RefreshStats {
            used_device: true,
            ..RefreshStats::default()
        };
        let zeros_len = self.quantise_zeros.as_ref().map(|b| b.size()).unwrap_or(0);
        if zeros_len > 0 {
            // Clear the counters with a 224-byte host write, not a readback.
            self.queue.write_buffer(
                self.quantise_zeros.as_ref().unwrap().buffer(),
                0,
                &vec![0u8; zeros_len],
            );
        }
        let max_abs = self.ternary_config.scale_rule == ternary::ScaleRule::MaxAbs;
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gpu_train_refresh_device"),
            });
        {
            let quantise = self.ternary_quantise.as_ref().expect("ternary quantiser");
            let zeros = self.quantise_zeros.as_ref().expect("zero counters");
            for (index, name) in self.param_order.iter().enumerate() {
                let Some(forward) = self.forward_weights.get(name) else {
                    continue;
                };
                let master = &self.weights[name];
                let numel = (master.size() / std::mem::size_of::<f32>()) as u32;
                quantise.dispatch(
                    &mut enc,
                    master,
                    forward,
                    zeros,
                    numel,
                    self.ternary_config.group_size as u32,
                    max_abs,
                    index as u32,
                )?;
                stats.tensors += 1;
                stats.device_bytes += u64::from(numel) * 8;
            }
        }
        crate::compute::profile::resolve(&mut enc);
        self.queue.submit(std::iter::once(enc.finish()));
        self.device.poll(wgpu::PollType::wait_indefinitely()).ok();
        crate::compute::profile::drain(&self.device, &self.queue);

        let mut layer_zeros: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        if zeros_len > 0 {
            let t = std::time::Instant::now();
            let mut raw = vec![0u8; zeros_len];
            self.quantise_zeros
                .as_ref()
                .unwrap()
                .read(&self.device, &self.queue, &mut raw)?;
            let counts: &[u32] = bytemuck::cast_slice(&raw);
            stats.read_ms += t.elapsed().as_secs_f64() * 1e3;
            stats.bytes_read += zeros_len as u64;
            for (index, name) in self.param_order.iter().enumerate() {
                let Some(layer) = layer_index(name) else {
                    continue;
                };
                if !self.forward_weights.contains_key(name) {
                    continue;
                }
                let numel = self.param_numel(name);
                let zeros = counts.get(index).copied().unwrap_or(0) as usize;
                let entry = layer_zeros.entry(layer).or_insert((0, 0));
                entry.0 += zeros;
                entry.1 += numel;
            }
        }
        self.ternary_zero_fractions = layer_zeros
            .into_iter()
            .map(|(layer, (zeros, total))| {
                (
                    layer,
                    if total == 0 {
                        0.0
                    } else {
                        zeros as f32 / total as f32
                    },
                )
            })
            .collect();
        Ok(stats)
    }

    /// `(layer, zero_fraction, output_norm)` for every layer, read from the
    /// most recent forward pass. Only meaningful for `--precision ternary`.
    /// `output_norm` is the L2 norm of the layer's residual output, so a layer
    /// collapsing toward all-zero shows both a zero fraction near 1 and an
    /// output norm near 0.
    pub fn ternary_layer_stats(&self) -> Result<Vec<(usize, f32, f32)>> {
        let mut stats = Vec::with_capacity(self.config.num_layers);
        for layer in 0..self.config.num_layers {
            let zero_fraction = self
                .ternary_zero_fractions
                .get(&layer)
                .copied()
                .unwrap_or(f32::NAN);
            let last_step = (self.visits_this_step.max(1) - 1) * self.config.num_layers + layer;
            let cached_norm = self.last_layer_norms.get(layer).copied();
            let output_norm = if let Some(norm) = cached_norm {
                norm
            } else {
                match self.trace.get(&format!("S{}.L{}.x_out", last_step, layer)) {
                    Some(&id) => {
                        let buf = self.graph.get_node(id).expect("trace node").buf().clone();
                        let values = read_f32(
                            &self.device,
                            &self.queue,
                            &buf,
                            buf.size() / std::mem::size_of::<f32>(),
                        )?;
                        ternary::l2_norm(&values)
                    }
                    None => f32::NAN,
                }
            };
            stats.push((layer, zero_fraction, output_norm));
        }
        Ok(stats)
    }
}

/// `layer3.q` -> `Some(3)`.
fn layer_index(name: &str) -> Option<usize> {
    name.split_once('.')
        .and_then(|(prefix, _)| prefix.strip_prefix("layer"))
        .and_then(|index| index.parse::<usize>().ok())
}

/// Per-layer zero fraction of the ternary forward weights, computed from the
/// CPU master at construction time. Every expert's FFN is included, because
/// each one is a quantised parameter tensor the layer owns.
fn layer_zero_fractions_from_cpu(model: &F32Model, config: TernaryConfig) -> BTreeMap<usize, f32> {
    let mut out = BTreeMap::new();
    for (layer, params) in model.layers.iter().enumerate() {
        let mut zeros = 0usize;
        let mut total = 0usize;
        for expert in 0..params.expert_count() {
            let (gate, up, down) = params.expert(expert);
            let weights: [&[f32]; 7] = [&params.q, &params.k, &params.v, &params.o, gate, up, down];
            for values in weights {
                let quantised = ternary::TernaryTensor::quantise(values, config);
                zeros += quantised.values.iter().filter(|&&v| v == 0).count();
                total += quantised.values.len();
            }
        }
        out.insert(
            layer,
            if total == 0 {
                0.0
            } else {
                zeros as f32 / total as f32
            },
        );
    }
    out
}

/// Top-1 routing exactly as [`F32Model::forward`] computes it: a stable
/// softmax over the router logits, the first index with the largest
/// probability, and that probability as the expert-output scale.
fn top1_routing(raw: &[f32], seq: usize, experts: usize) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let mut selected = vec![0u32; seq];
    let mut probs = vec![0.0f32; seq * experts];
    let mut gate_scale = vec![0.0f32; seq];
    for t in 0..seq {
        let row = &raw[t * experts..(t + 1) * experts];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = row.iter().map(|&z| (z - max).exp()).sum();
        let mut best = 0usize;
        let mut best_p = -1.0f32;
        for e in 0..experts {
            let p = (row[e] - max).exp() / sum;
            probs[t * experts + e] = p;
            if p > best_p {
                best_p = p;
                best = e;
            }
        }
        selected[t] = best as u32;
        gate_scale[t] = best_p;
    }
    (selected, probs, gate_scale)
}

#[cfg(test)]
mod grad_clip_tests {
    //! Device tests for the opt-in gradient-norm path. Ignored by default
    //! because they need a WGPU adapter:
    //!
    //! ```text
    //! FERRISRES_ALLOW_SOFTWARE=1 cargo test --lib grad_clip_tests -- --ignored --nocapture
    //! ```
    //!
    //! On a machine with a hardware Vulkan adapter, drop `FERRISRES_ALLOW_SOFTWARE`.

    use super::*;

    fn device() -> (Arc<Device>, Arc<Queue>) {
        let compute = pollster::block_on(crate::compute::pipeline::WgpuCompute::new())
            .expect("GPU device (set FERRISRES_ALLOW_SOFTWARE=1 for the CPU adapter)");
        (
            Arc::new(compute.device().clone()),
            Arc::new(compute.queue().clone()),
        )
    }

    fn tiny_config() -> F32Config {
        F32Config {
            hidden: 8,
            num_layers: 1,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 8,
            intermediate: 16,
            vocab: 16,
            max_seq: 4,
            rope_theta: 10_000.0,
            eps: 1e-6,
            visits: 1,
            experts: 1,
            tie_embeddings: false,
            attention: AttentionPattern::Full,
        }
    }

    fn zero_acc(model: &GpuModel) {
        for name in &model.param_order {
            let buf = &model.grad_acc[name];
            model
                .queue
                .write_buffer(buf.buffer(), 0, &vec![0u8; buf.size()]);
        }
    }

    fn set_first(model: &GpuModel, name: &str, value: f32) {
        let buf = &model.grad_acc[name];
        model
            .queue
            .write_buffer(buf.buffer(), 0, bytemuck::cast_slice(&[value]));
    }

    #[test]
    #[ignore = "needs a WGPU adapter; run with FERRISRES_ALLOW_SOFTWARE=1"]
    fn gradient_norm_is_the_l2_norm_and_ignores_param_order() {
        let (device, queue) = device();
        let mut model = GpuModel::new(Arc::clone(&device), Arc::clone(&queue), tiny_config(), 42)
            .expect("model");
        model.ensure_accumulators().expect("accumulators");
        assert!(
            model.param_order.len() >= 2,
            "tiny model needs two parameters"
        );

        zero_acc(&model);
        set_first(&model, &model.param_order[0], 3.0);
        set_first(&model, &model.param_order[1], 4.0);
        // sqrt(3^2 + 4^2) == 5.
        assert!((model.gradient_norm().expect("norm") - 5.0).abs() < 1e-5);

        // Swapping the values between the two parameters leaves the norm
        // unchanged: the sum is over values, not over names or their order.
        zero_acc(&model);
        set_first(&model, &model.param_order[0], 4.0);
        set_first(&model, &model.param_order[1], 3.0);
        assert!((model.gradient_norm().expect("norm") - 5.0).abs() < 1e-5);
    }

    #[test]
    #[ignore = "needs a WGPU adapter; run with FERRISRES_ALLOW_SOFTWARE=1"]
    fn clip_scale_is_one_when_disabled_and_shrinks_a_large_gradient() {
        let (device, queue) = device();
        let mut model = GpuModel::new(Arc::clone(&device), Arc::clone(&queue), tiny_config(), 42)
            .expect("model");
        model.ensure_accumulators().expect("accumulators");
        zero_acc(&model);
        set_first(&model, &model.param_order[0], 3.0);
        set_first(&model, &model.param_order[1], 4.0);

        model.grad_clip = 0.0;
        assert_eq!(model.clip_scale().expect("scale"), 1.0);

        // A bound above the norm does not amplify: the min() keeps it at 1.
        model.grad_clip = 100.0;
        assert_eq!(model.clip_scale().expect("scale"), 1.0);

        // A bound below the norm scales the gradient by clip / (norm + 1e-6).
        model.grad_clip = 1e-6;
        let scale = model.clip_scale().expect("scale");
        let expected = 1e-6f32 / (5.0 + 1e-6);
        assert!(
            (scale - expected).abs() < 1e-9,
            "scale {scale} expected {expected}"
        );
        assert!(scale < 1.0);
    }
}

/// Normalised Shannon entropy of per-expert routed-token fractions:
/// `-sum_e f_e ln f_e / ln(experts)`, in `[0, 1]` with `1.0` perfectly
/// balanced and `0.0` one expert taking every token. Pure so the collapse
/// metric has a device-free test (arXiv 2612.49105: the aux loss can reward
/// dead experts, so utilisation entropy is measured directly).
pub fn expert_usage_entropy(fractions: &[f32]) -> f32 {
    let live: Vec<f32> = fractions.iter().copied().filter(|f| *f > 0.0).collect();
    if live.len() <= 1 || fractions.is_empty() {
        // One live expert (or none): zero entropy is the collapse signal;
        // an empty site has no routing to measure and reports NaN.
        return if fractions.is_empty() {
            f32::NAN
        } else {
            0.0
        };
    }
    let h = -live.iter().map(|f| f * f.ln()).sum::<f32>();
    let norm = (fractions.len() as f32).ln();
    (h / norm).clamp(0.0, 1.0)
}

/// Per-layer last-visit plan for the looped forward: `last_visit[layer]` is
/// the visit index at which that layer runs for the last time. A grouped
/// scope gives non-looping layers budget 1, so their last visit is 0 — the
/// ternary diagnostic must read each layer at *its own* last visit and store
/// it at its layer index (PR #296). Extracted as a pure function so the
/// indexing invariant has a device-free regression guard.
pub(crate) fn last_visit_plan(budgets: &[usize]) -> Vec<usize> {
    budgets.iter().map(|b| b.saturating_sub(1)).collect()
}

#[cfg(test)]
mod loop_scope_budget_tests {
    //! CPU-side tests for the GPU trainer's loop-scope budget logic. These do
    //! not need a WGPU device: they exercise the pure budget arithmetic that
    //! decides which layers loop and how many visits each receives.

    use super::*;
    use crate::model::cpu_block_attn_res::LoopGroup;

    fn config(num_layers: usize, visits: usize) -> F32Config {
        F32Config {
            hidden: 8,
            num_layers,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 8,
            intermediate: 16,
            vocab: 16,
            max_seq: 4,
            rope_theta: 10_000.0,
            eps: 1e-6,
            visits,
            experts: 1,
            tie_embeddings: false,
            attention: AttentionPattern::Full,
        }
    }

    /// A `GpuModel`-shaped holder for the budget arithmetic, so the tests run
    /// without a device. Mirrors the fields `layer_budgets`/`max_layer_visits`
    /// read.
    struct Budgets {
        config: F32Config,
        loop_budgets: Vec<usize>,
        visits_this_step: usize,
    }

    impl Budgets {
        fn new(config: F32Config, groups: &[LoopGroup]) -> Self {
            let loop_budgets = if groups.is_empty() {
                Vec::new()
            } else {
                crate::model::cpu_block_attn_res::loop_group_budgets(
                    groups,
                    config.visits,
                    config.num_layers,
                )
            };
            Self {
                visits_this_step: config.visits,
                config,
                loop_budgets,
            }
        }

        fn layer_budgets(&self, visits: usize) -> Vec<usize> {
            if self.loop_budgets.is_empty() {
                return vec![visits.max(1); self.config.num_layers];
            }
            let base = self.config.visits.max(1) as f32;
            let scale = visits.max(1) as f32 / base;
            self.loop_budgets
                .iter()
                .map(|b| ((*b).max(1) as f32 * scale).round().max(1.0) as usize)
                .collect()
        }

        fn max_layer_visits(&self) -> usize {
            self.layer_budgets(self.visits_this_step)
                .iter()
                .copied()
                .max()
                .unwrap_or(1)
        }
    }

    /// Regression guard for PR #296: `last_layer_norms` must stay indexed by
    /// layer. The bug was building the vector by pushing only the layers that
    /// ran at the *final* visit, which under a grouped scope (non-looping
    /// layers have budget 1) produced a vector shorter than `num_layers` and
    /// shifted every index after the first early-stopping layer.
    #[test]
    fn grouped_scope_last_visit_plan_keeps_layer_indices() {
        // Grouped scope: layers 1 and 3 loop twice, layers 0 and 2 run once.
        let budgets = vec![1, 2, 1, 2];
        let plan = last_visit_plan(&budgets);
        // One slot per layer, each at its own last visit — never a compacted
        // vector of "layers that ran at the final visit".
        assert_eq!(plan, vec![0, 1, 0, 1]);
        assert_eq!(plan.len(), budgets.len());
        // The old buggy construction would have yielded [1, 3] (only the
        // layers running at the final visit); assert that desync is gone.
        let final_visit = *budgets.iter().max().unwrap() - 1;
        let buggy: Vec<usize> = budgets
            .iter()
            .enumerate()
            .filter(|(_, b)| b.saturating_sub(1) == final_visit)
            .map(|(l, _)| l)
            .collect();
        assert_eq!(buggy, vec![1, 3], "guard setup: buggy path must be shorter");
        assert_ne!(plan, buggy, "plan must not desync like the buggy push");

        // Uniform scope is unchanged: every layer's last visit is the final
        // one, so the final-visit trace reads every slot.
        let uniform = last_visit_plan(&[3, 3, 3]);
        assert_eq!(uniform, vec![2, 2, 2]);
    }

    /// The aux loss can *reward* dead experts (arXiv 2612.49105), so the
    /// collapse metric is the routed-token entropy itself: 1.0 balanced,
    /// 0.0 one expert taking everything.
    #[test]
    fn expert_usage_entropy_measures_collapse() {
        // Perfectly balanced.
        assert!((expert_usage_entropy(&[0.5, 0.5]) - 1.0).abs() < 1e-6);
        assert!((expert_usage_entropy(&[1.0 / 3.0; 3]) - 1.0).abs() < 1e-6);
        // One expert dead: entropy drops below the balanced value.
        let mixed = expert_usage_entropy(&[0.75, 0.25]);
        assert!(mixed < 1.0 && mixed > 0.8, "mixed entropy {mixed}");
        // Total collapse reads 0.0, the signal the M0 gate watches.
        assert_eq!(expert_usage_entropy(&[1.0, 0.0]), 0.0);
        assert_eq!(expert_usage_entropy(&[0.0, 0.0]), 0.0);
        // An empty site has no routing to measure.
        assert!(expert_usage_entropy(&[]).is_nan());
    }

    #[test]
    fn empty_groups_give_uniform_budgets() {
        let b = Budgets::new(config(4, 2), &[]);
        assert_eq!(b.layer_budgets(2), vec![2; 4]);
        assert_eq!(b.max_layer_visits(), 2);
    }

    #[test]
    fn grouped_scope_loops_only_its_range() {
        let group = LoopGroup {
            start: 1,
            end: 3,
            visits: 2,
            step_embedding: false,
            exit: false,
        };
        let b = Budgets::new(config(4, 2), &[group]);
        // Layers 0 and 3 run once; layers 1 and 2 loop twice.
        assert_eq!(b.layer_budgets(2), vec![1, 2, 2, 1]);
        assert_eq!(b.max_layer_visits(), 2);
    }

    /// A U-Loop-style contracting schedule (arXiv 2612.41726) is just
    /// adjacent groups with different visit counts: the tail of the looped
    /// range drops out on the last visit.
    #[test]
    fn contracting_schedule_gives_per_layer_budgets() {
        let groups = crate::model::cpu_block_attn_res::loop_groups_from_schedule(
            &[(1, 2, Some(2)), (2, 4, Some(1))],
            2,
            4,
        )
        .expect("valid contracting schedule");
        let b = Budgets::new(config(4, 2), &groups);
        // Layer 1 loops twice; layers 2 and 3 run once.
        assert_eq!(b.layer_budgets(2), vec![1, 2, 1, 1]);
        assert_eq!(b.max_layer_visits(), 2);
        // Sampling shallower scales the looping layer down, never below 1.
        assert_eq!(b.layer_budgets(1), vec![1, 1, 1, 1]);
    }

    #[test]
    fn visit_sampling_scales_grouped_budgets() {
        let group = LoopGroup {
            start: 0,
            end: 2,
            visits: 3,
            step_embedding: false,
            exit: false,
        };
        let b = Budgets::new(config(4, 3), &[group]);
        // At the configured depth the scope is honoured exactly.
        assert_eq!(b.layer_budgets(3), vec![3, 3, 1, 1]);
        // Sampling deeper scales every budget by visits/config.visits.
        assert_eq!(b.layer_budgets(6), vec![6, 6, 2, 2]);
        // Sampling shallower never drops a budget below 1.
        assert_eq!(b.layer_budgets(1), vec![1, 1, 1, 1]);
    }
}
