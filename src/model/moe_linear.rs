use crate::compute::kernels::eda::EdaRouterOp;
use crate::compute::kernels::moe::{MoEExpertOp, MoEGatingOp, MoePackedExpertOp};
use crate::compute::GpuBuffer;
use crate::error::{FerrisResError, Result};
use crate::model::eda_router::{EdaRouter, EdaRouterConfig};
use crate::model::moe_packed::PackedMoEExperts;
use crate::model::Linear;
use std::sync::Arc;
use wgpu::{Device, Queue};

/// How expert weights are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeExpertFormat {
    /// Unquantised f32 experts. The default, preserving existing models.
    F32,
    /// 2-bit packed ternary experts with per-block absmean scales.
    Packed2Bit,
}

/// Opt-in MoE features. `Default` is the historical behaviour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoELinearOptions {
    pub format: MoeExpertFormat,
    /// Append one extra route class that contributes zero output.
    pub skip_expert: bool,
    /// Bias added to the skip route's logit (learnable via the gate bias).
    pub skip_bias: f32,
    /// Weights per absmean scale for packed experts.
    pub packed_block_size: usize,
    /// Use the three-layer EDA router instead of the dense gate projection.
    pub use_eda_router: bool,
    /// EDA router hidden width (ignored when `use_eda_router` is false).
    pub eda_router_hidden: usize,
    /// EDA router carried-state width.
    pub eda_router_state_dim: usize,
    /// Scale on the carried router state between layers.
    pub router_states_scale: f32,
}

impl Default for MoELinearOptions {
    fn default() -> Self {
        Self {
            format: MoeExpertFormat::F32,
            skip_expert: false,
            skip_bias: 0.0,
            packed_block_size: crate::model::ternary::DEFAULT_BLOCK_SIZE,
            use_eda_router: false,
            eda_router_hidden: 0,
            eda_router_state_dim: 0,
            router_states_scale: 1.0,
        }
    }
}

pub struct MoELinear {
    gate_proj: Linear,
    /// f32 experts (only for [`MoeExpertFormat::F32`]).
    expert_up_weights: Option<GpuBuffer>,
    expert_down_weights: Option<GpuBuffer>,
    /// Packed 2-bit experts (only for [`MoeExpertFormat::Packed2Bit`]).
    packed_up_weights: Option<GpuBuffer>,
    packed_down_weights: Option<GpuBuffer>,
    packed_up_scales: Option<GpuBuffer>,
    packed_down_scales: Option<GpuBuffer>,
    packed_expert_op: Option<MoePackedExpertOp>,
    eda_router: Option<EdaRouter>,
    eda_gpu: Option<EdaGpuRouter>,
    eda_state_buf: Option<GpuBuffer>,
    eda_external_state: Option<GpuBuffer>,
    moe_gating_op: MoEGatingOp,
    moe_expert_op: MoEExpertOp,
    gate_logits_buf: Option<GpuBuffer>,
    selected_experts_buf: Option<GpuBuffer>,
    expert_weights_buf: Option<GpuBuffer>,
    output_buf: Option<GpuBuffer>,
    scratch_buf: Option<GpuBuffer>,
    hidden_dim: usize,
    intermediate_dim: usize,
    num_experts: usize,
    /// Number of router outputs: `num_experts` plus an optional skip class.
    route_count: usize,
    top_k: usize,
    options: MoELinearOptions,
    device: Arc<Device>,
    queue: Arc<Queue>,
}

struct EdaGpuRouter {
    op: EdaRouterOp,
    w1: GpuBuffer,
    b1: GpuBuffer,
    w2: GpuBuffer,
    b2: GpuBuffer,
    w3: GpuBuffer,
    b3: GpuBuffer,
}

fn upload_f32_buffer(
    device: &Arc<Device>,
    queue: &Arc<Queue>,
    data: &[f32],
    label: &str,
) -> Result<GpuBuffer> {
    let buf = GpuBuffer::zeros(
        device,
        queue,
        (data.len().max(1)) * std::mem::size_of::<f32>(),
        Some(label),
    )?;
    queue.write_buffer(buf.buffer(), 0, bytemuck::cast_slice(data));
    Ok(buf)
}

impl EdaGpuRouter {
    fn new(device: &Arc<Device>, queue: &Arc<Queue>, router: &EdaRouter) -> Result<Self> {
        let op = EdaRouterOp::new(device)?;
        let w1 = upload_f32_buffer(device, queue, &router.w1, "EDA w1")?;
        let b1 = upload_f32_buffer(device, queue, &router.b1, "EDA b1")?;
        let w2 = upload_f32_buffer(device, queue, &router.w2, "EDA w2")?;
        let b2 = upload_f32_buffer(device, queue, &router.b2, "EDA b2")?;
        let w3 = upload_f32_buffer(device, queue, &router.w3, "EDA w3")?;
        let b3 = upload_f32_buffer(device, queue, &router.b3, "EDA b3")?;
        Ok(Self {
            op,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
        })
    }
}

fn packed_bytes_per_expert(rows: usize, cols: usize) -> usize {
    (rows * cols).div_ceil(4)
}

fn round_up_4(v: usize) -> usize {
    (v + 3) & !3
}

impl MoELinear {
    /// Historical constructor: f32 experts, no skip route.
    pub fn new(
        device: &Arc<Device>,
        queue: &Arc<wgpu::Queue>,
        hidden_dim: usize,
        intermediate_dim: usize,
        num_experts: usize,
        top_k: usize,
    ) -> Result<Self> {
        Self::new_with_options(
            device,
            queue,
            hidden_dim,
            intermediate_dim,
            num_experts,
            top_k,
            MoELinearOptions::default(),
        )
    }

    /// Constructor for the packed 2-bit expert path.
    pub fn new_packed(
        device: &Arc<Device>,
        queue: &Arc<wgpu::Queue>,
        hidden_dim: usize,
        intermediate_dim: usize,
        num_experts: usize,
        top_k: usize,
        packed_block_size: usize,
    ) -> Result<Self> {
        Self::new_with_options(
            device,
            queue,
            hidden_dim,
            intermediate_dim,
            num_experts,
            top_k,
            MoELinearOptions {
                format: MoeExpertFormat::Packed2Bit,
                packed_block_size,
                ..Default::default()
            },
        )
    }

    /// Full constructor. Existing callers keep using [`Self::new`].
    pub fn new_with_options(
        device: &Arc<Device>,
        queue: &Arc<wgpu::Queue>,
        hidden_dim: usize,
        intermediate_dim: usize,
        num_experts: usize,
        top_k: usize,
        options: MoELinearOptions,
    ) -> Result<Self> {
        assert!(
            options.packed_block_size > 0,
            "packed block size must be positive"
        );
        let route_count = num_experts + usize::from(options.skip_expert);
        let gate_proj = Linear::new(
            Arc::clone(device),
            Arc::clone(queue),
            hidden_dim,
            route_count,
            options.skip_expert,
        )?;
        if options.skip_expert {
            // Gate bias buffer row stride is `route_count`; write the skip entry.
            if let Some(bias) = gate_proj.bias() {
                let offset = (route_count - 1) * std::mem::size_of::<f32>();
                queue.write_buffer(
                    bias.buffer(),
                    offset as u64,
                    bytemuck::cast_slice(&[options.skip_bias]),
                );
            }
        }

        let up_elems = intermediate_dim * hidden_dim;
        let down_elems = hidden_dim * intermediate_dim;

        let (expert_up_weights, expert_down_weights) = if options.format == MoeExpertFormat::F32 {
            let up_bytes = num_experts * up_elems * std::mem::size_of::<f32>();
            let down_bytes = num_experts * down_elems * std::mem::size_of::<f32>();
            (
                Some(GpuBuffer::zeros(
                    device,
                    queue,
                    up_bytes,
                    Some("MoE Expert Up Weights"),
                )?),
                Some(GpuBuffer::zeros(
                    device,
                    queue,
                    down_bytes,
                    Some("MoE Expert Down Weights"),
                )?),
            )
        } else {
            (None, None)
        };

        let (packed_up_weights, packed_down_weights, packed_up_scales, packed_down_scales) =
            if options.format == MoeExpertFormat::Packed2Bit {
                let up_packed =
                    round_up_4(num_experts * packed_bytes_per_expert(intermediate_dim, hidden_dim));
                let down_packed =
                    round_up_4(num_experts * packed_bytes_per_expert(hidden_dim, intermediate_dim));
                let up_scales = num_experts
                    * up_elems.div_ceil(options.packed_block_size)
                    * std::mem::size_of::<f32>();
                let down_scales = num_experts
                    * down_elems.div_ceil(options.packed_block_size)
                    * std::mem::size_of::<f32>();
                (
                    Some(GpuBuffer::zeros(
                        device,
                        queue,
                        up_packed.max(4),
                        Some("MoE Packed Up Weights"),
                    )?),
                    Some(GpuBuffer::zeros(
                        device,
                        queue,
                        down_packed.max(4),
                        Some("MoE Packed Down Weights"),
                    )?),
                    Some(GpuBuffer::zeros(
                        device,
                        queue,
                        up_scales.max(4),
                        Some("MoE Packed Up Scales"),
                    )?),
                    Some(GpuBuffer::zeros(
                        device,
                        queue,
                        down_scales.max(4),
                        Some("MoE Packed Down Scales"),
                    )?),
                )
            } else {
                (None, None, None, None)
            };

        let packed_expert_op = if options.format == MoeExpertFormat::Packed2Bit {
            Some(MoePackedExpertOp::new(device)?)
        } else {
            None
        };

        let eda_router = if options.use_eda_router {
            if options.eda_router_hidden == 0 {
                return Err(FerrisResError::Shape(
                    "use_eda_router requires eda_router_hidden > 0".into(),
                ));
            }
            if options.eda_router_state_dim > options.eda_router_hidden {
                return Err(FerrisResError::Shape(format!(
                    "eda_router_state_dim ({}) must be <= eda_router_hidden ({})",
                    options.eda_router_state_dim, options.eda_router_hidden
                )));
            }
            let mut cfg = EdaRouterConfig {
                enabled: true,
                hidden_dim,
                router_hidden: options.eda_router_hidden,
                state_dim: options.eda_router_state_dim,
                num_experts: route_count,
                router_states_scale: options.router_states_scale,
            };
            cfg.enabled = true;
            let mut router = EdaRouter::new(cfg);
            if options.skip_expert {
                let skip_idx = route_count - 1;
                router.b3[skip_idx] = options.skip_bias;
            }
            Some(router)
        } else {
            None
        };
        let eda_gpu = match eda_router.as_ref() {
            Some(router) => Some(EdaGpuRouter::new(device, queue, router)?),
            None => None,
        };

        let moe_gating_op = MoEGatingOp::new(device)?;
        let moe_expert_op = MoEExpertOp::new(device)?;

        Ok(Self {
            gate_proj,
            expert_up_weights,
            expert_down_weights,
            packed_up_weights,
            packed_down_weights,
            packed_up_scales,
            packed_down_scales,
            packed_expert_op,
            eda_router,
            eda_gpu,
            eda_state_buf: None,
            eda_external_state: None,
            moe_gating_op,
            moe_expert_op,
            gate_logits_buf: None,
            selected_experts_buf: None,
            expert_weights_buf: None,
            output_buf: None,
            scratch_buf: None,
            hidden_dim,
            intermediate_dim,
            num_experts,
            route_count,
            top_k,
            options,
            device: Arc::clone(device),
            queue: Arc::clone(queue),
        })
    }

    pub fn forward(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        input: &GpuBuffer,
        batch_size: usize,
    ) -> Result<&GpuBuffer> {
        let f32_size = std::mem::size_of::<f32>();
        let u32_size = std::mem::size_of::<u32>();

        let gate_logits_bytes = batch_size * self.route_count * f32_size;
        let selected_experts_bytes = batch_size * self.top_k * u32_size;
        let expert_weights_bytes = batch_size * self.top_k * f32_size;
        let output_bytes = batch_size * self.top_k * self.hidden_dim * f32_size;
        let scratch_bytes = batch_size * self.top_k * self.intermediate_dim * f32_size;

        if self
            .gate_logits_buf
            .as_ref()
            .map_or(true, |b| b.size() < gate_logits_bytes)
        {
            self.gate_logits_buf = Some(GpuBuffer::zeros(
                &self.device,
                &self.queue,
                gate_logits_bytes,
                Some("MoE Gate Logits"),
            )?);
        }
        if self
            .selected_experts_buf
            .as_ref()
            .map_or(true, |b| b.size() < selected_experts_bytes)
        {
            self.selected_experts_buf = Some(GpuBuffer::zeros(
                &self.device,
                &self.queue,
                selected_experts_bytes,
                Some("MoE Selected Experts"),
            )?);
        }
        if self
            .expert_weights_buf
            .as_ref()
            .map_or(true, |b| b.size() < expert_weights_bytes)
        {
            self.expert_weights_buf = Some(GpuBuffer::zeros(
                &self.device,
                &self.queue,
                expert_weights_bytes,
                Some("MoE Expert Weights"),
            )?);
        }
        if self
            .output_buf
            .as_ref()
            .map_or(true, |b| b.size() < output_bytes)
        {
            self.output_buf = Some(GpuBuffer::zeros(
                &self.device,
                &self.queue,
                output_bytes,
                Some("MoE Output"),
            )?);
        }
        if self
            .scratch_buf
            .as_ref()
            .map_or(true, |b| b.size() < scratch_bytes)
        {
            self.scratch_buf = Some(GpuBuffer::zeros(
                &self.device,
                &self.queue,
                scratch_bytes,
                Some("MoE Scratch"),
            )?);
        }

        // EDA router scratch/state. Allocated before borrowing the cached
        // buffers so the state buffer can grow when the batch size grows.
        let eda_buffers = if self.options.use_eda_router {
            let state_dim = self.options.eda_router_state_dim;
            let router_hidden = self.options.eda_router_hidden;
            let state_buf = self.eda_state_buffer(batch_size)?;
            let h_bytes = batch_size * router_hidden * std::mem::size_of::<f32>();
            let h1 = GpuBuffer::new(&self.device, h_bytes.max(4), Some("EDA h1"))?;
            let h2 = GpuBuffer::new(&self.device, h_bytes.max(4), Some("EDA h2"))?;
            let _ = state_dim;
            Some((state_buf, h1, h2))
        } else {
            None
        };

        let gate_logits = self.gate_logits_buf.as_ref().unwrap();
        let selected_experts = self.selected_experts_buf.as_ref().unwrap();
        let expert_weights = self.expert_weights_buf.as_ref().unwrap();
        let output = self.output_buf.as_ref().unwrap();
        let scratch = self.scratch_buf.as_ref().unwrap();

        let bs = batch_size as u32;
        // Top-k must consider the skip class too, hence `route_count` here.
        let routes = self.route_count as u32;
        let ne = self.num_experts as u32;
        let tk = self.top_k as u32;
        let hd = self.hidden_dim as u32;
        let id = self.intermediate_dim as u32;

        if self.options.use_eda_router {
            let (ref state_buf, ref h1, ref h2) = eda_buffers.as_ref().unwrap();
            let eda_gpu = self.eda_gpu.as_ref().unwrap();
            eda_gpu.op.dispatch(
                encoder,
                input,
                state_buf,
                &eda_gpu.w1,
                &eda_gpu.b1,
                &eda_gpu.w2,
                &eda_gpu.b2,
                &eda_gpu.w3,
                &eda_gpu.b3,
                h1,
                h2,
                gate_logits,
                bs,
                hd,
                self.options.eda_router_state_dim as u32,
                self.options.eda_router_hidden as u32,
                routes,
                self.options.router_states_scale,
            )?;
        } else {
            self.gate_proj.forward(encoder, input, gate_logits, bs)?;
        }

        self.moe_expert_op.dispatch_top_k(
            encoder,
            gate_logits,
            selected_experts,
            expert_weights,
            bs,
            routes,
            tk,
            hd,
        )?;

        match self.options.format {
            MoeExpertFormat::F32 => {
                self.moe_expert_op.gather_expert_outputs(
                    encoder,
                    input,
                    selected_experts,
                    expert_weights,
                    self.expert_up_weights.as_ref().unwrap(),
                    self.expert_down_weights.as_ref().unwrap(),
                    output,
                    scratch,
                    bs,
                    ne,
                    tk,
                    hd,
                    id,
                )?;
            }
            MoeExpertFormat::Packed2Bit => {
                self.packed_expert_op
                    .as_ref()
                    .unwrap()
                    .gather_expert_outputs(
                        encoder,
                        input,
                        selected_experts,
                        expert_weights,
                        self.packed_up_weights.as_ref().unwrap(),
                        self.packed_up_scales.as_ref().unwrap(),
                        self.packed_down_weights.as_ref().unwrap(),
                        self.packed_down_scales.as_ref().unwrap(),
                        output,
                        scratch,
                        bs,
                        ne,
                        tk,
                        hd,
                        id,
                        self.options.packed_block_size as u32,
                    )?;
            }
        }

        Ok(output)
    }

    fn eda_state_buffer(&mut self, batch_size: usize) -> Result<GpuBuffer> {
        let state_dim = self.options.eda_router_state_dim;
        let bytes = batch_size * state_dim * std::mem::size_of::<f32>();
        if let Some(ext) = &self.eda_external_state {
            if ext.size() < bytes {
                return Err(FerrisResError::Shape(format!(
                    "shared EDA router state buffer is {} bytes, need {}",
                    ext.size(),
                    bytes
                )));
            }
            return Ok(ext.clone());
        }
        if self
            .eda_state_buf
            .as_ref()
            .map_or(true, |b| b.size() < bytes)
        {
            self.eda_state_buf = Some(GpuBuffer::zeros(
                &self.device,
                &self.queue,
                bytes.max(4),
                Some("EDA Router State"),
            )?);
        }
        Ok(self.eda_state_buf.as_ref().unwrap().clone())
    }

    /// Install a router after construction (for checkpoint mapping). The
    /// router must be enabled and match this layer's dimensions.
    pub fn set_eda_router(&mut self, router: EdaRouter) -> Result<()> {
        if !self.options.use_eda_router {
            return Err(FerrisResError::Shape(
                "set_eda_router requires use_eda_router = true".into(),
            ));
        }
        if router.config.hidden_dim != self.hidden_dim
            || router.config.num_experts != self.route_count
            || router.config.router_hidden != self.options.eda_router_hidden
            || router.config.state_dim != self.options.eda_router_state_dim
        {
            return Err(FerrisResError::Shape(format!(
                "EDA router shape mismatch: got hidden={} experts={} hidden_width={} state={}, expected hidden={} experts={} hidden_width={} state={}",
                router.config.hidden_dim,
                router.config.num_experts,
                router.config.router_hidden,
                router.config.state_dim,
                self.hidden_dim,
                self.route_count,
                self.options.eda_router_hidden,
                self.options.eda_router_state_dim
            )));
        }
        self.eda_gpu = Some(EdaGpuRouter::new(&self.device, &self.queue, &router)?);
        self.eda_router = Some(router);
        self.eda_state_buf = None;
        Ok(())
    }

    /// Re-upload host router weights after mutating `eda_router_mut()`.
    pub fn sync_eda_weights(&mut self) -> Result<()> {
        let Some(router) = self.eda_router.as_ref() else {
            return Err(FerrisResError::Shape(
                "EDA router is not enabled on this MoE layer".into(),
            ));
        };
        self.eda_gpu = Some(EdaGpuRouter::new(&self.device, &self.queue, router)?);
        Ok(())
    }

    pub fn eda_router(&self) -> Option<&EdaRouter> {
        self.eda_router.as_ref()
    }

    pub fn eda_router_mut(&mut self) -> Option<&mut EdaRouter> {
        self.eda_router.as_mut()
    }

    /// Zero the carried router state.
    pub fn reset_eda_state(&mut self) {
        if let Some(router) = self.eda_router.as_mut() {
            router.reset_state();
        }
        let mut zero = Vec::new();
        if let Some(buf) = self
            .eda_external_state
            .as_ref()
            .or(self.eda_state_buf.as_ref())
        {
            zero.resize(buf.size(), 0u8);
            self.queue.write_buffer(buf.buffer(), 0, &zero);
        }
    }

    /// Share a router-state buffer across layers (used by the model forward so
    /// layer `l` consumes layer `l-1`'s state). Passing `None` returns the
    /// layer to its private state buffer.
    pub fn set_eda_state_buffer(&mut self, buffer: Option<GpuBuffer>) {
        self.eda_external_state = buffer;
    }

    /// Read back the carried router state `[batch_size * state_dim]`.
    pub fn read_eda_state(&self, batch_size: usize) -> Result<Vec<f32>> {
        let buf = self
            .eda_external_state
            .as_ref()
            .or(self.eda_state_buf.as_ref())
            .ok_or_else(|| {
                FerrisResError::Shape("EDA router state buffer is not allocated".into())
            })?;
        let mut bytes = vec![0u8; buf.size()];
        buf.read(&self.device, &self.queue, &mut bytes)?;
        let count = (batch_size * self.options.eda_router_state_dim)
            .min(bytes.len() / std::mem::size_of::<f32>());
        Ok(bytes[..count * std::mem::size_of::<f32>()]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Upload the dense router/gate projection weights. `weights` is
    /// `[num_experts, hidden_dim]`, or already includes the skip row.
    pub fn upload_gate_weights(&mut self, weights: &[f32]) -> Result<()> {
        let expected_route = self.route_count * self.hidden_dim;
        let expected_experts = self.num_experts * self.hidden_dim;
        let mut data = weights.to_vec();
        if data.len() == expected_experts && self.route_count > self.num_experts {
            data.resize(expected_route, 0.0);
        }
        if data.len() != expected_route {
            return Err(FerrisResError::Shape(format!(
                "router weight size mismatch: got {}, expected {} (or {})",
                weights.len(),
                expected_route,
                expected_experts
            )));
        }
        self.queue.write_buffer(
            self.gate_proj.weight().buffer(),
            0,
            bytemuck::cast_slice(&data),
        );
        Ok(())
    }

    /// Upload f32 experts (`up[e] = [intermediate_dim, hidden_dim]`,
    /// `down[e] = [hidden_dim, intermediate_dim]`).
    pub fn upload_f32_experts(&mut self, up: &[Vec<f32>], down: &[Vec<f32>]) -> Result<()> {
        if self.options.format != MoeExpertFormat::F32 {
            return Err(FerrisResError::Shape(
                "upload_f32_experts requires the F32 format".into(),
            ));
        }
        if up.len() != self.num_experts || down.len() != self.num_experts {
            return Err(FerrisResError::Shape(format!(
                "expert count mismatch: up={} down={} expected {}",
                up.len(),
                down.len(),
                self.num_experts
            )));
        }
        let up_elems = self.hidden_dim * self.intermediate_dim;
        for (e, w) in up.iter().enumerate() {
            if w.len() != up_elems {
                return Err(FerrisResError::Shape(format!(
                    "expert {e} up length {} expected {up_elems}",
                    w.len()
                )));
            }
            self.queue.write_buffer(
                self.expert_up_weights.as_ref().unwrap().buffer(),
                (e * up_elems * std::mem::size_of::<f32>()) as u64,
                bytemuck::cast_slice(w),
            );
        }
        for (e, w) in down.iter().enumerate() {
            if w.len() != up_elems {
                return Err(FerrisResError::Shape(format!(
                    "expert {e} down length {} expected {up_elems}",
                    w.len()
                )));
            }
            self.queue.write_buffer(
                self.expert_down_weights.as_ref().unwrap().buffer(),
                (e * up_elems * std::mem::size_of::<f32>()) as u64,
                bytemuck::cast_slice(w),
            );
        }
        Ok(())
    }

    /// Upload packed experts from host-side f32 matrices. Each `up[e]` is
    /// `[intermediate_dim, hidden_dim]`, each `down[e]` is the transpose shape.
    pub fn upload_packed_experts(&mut self, up: &[Vec<f32>], down: &[Vec<f32>]) -> Result<()> {
        assert_eq!(
            self.options.format,
            MoeExpertFormat::Packed2Bit,
            "upload_packed_experts requires the Packed2Bit format"
        );
        let experts = PackedMoEExperts::from_fp32(
            up,
            down,
            self.hidden_dim,
            self.intermediate_dim,
            self.options.packed_block_size,
        );
        self.upload_packed(&experts)
    }

    /// Upload an already-quantised packed representation.
    pub fn upload_packed(&mut self, experts: &PackedMoEExperts) -> Result<()> {
        assert_eq!(experts.num_experts, self.num_experts);
        assert_eq!(experts.hidden_dim, self.hidden_dim);
        assert_eq!(experts.intermediate_dim, self.intermediate_dim);

        let mut up_packed = experts.up_packed_concat();
        let mut down_packed = experts.down_packed_concat();
        up_packed.resize(round_up_4(up_packed.len()), 0);
        down_packed.resize(round_up_4(down_packed.len()), 0);

        self.queue.write_buffer(
            self.packed_up_weights.as_ref().unwrap().buffer(),
            0,
            &up_packed,
        );
        self.queue.write_buffer(
            self.packed_down_weights.as_ref().unwrap().buffer(),
            0,
            &down_packed,
        );
        self.queue.write_buffer(
            self.packed_up_scales.as_ref().unwrap().buffer(),
            0,
            bytemuck::cast_slice(&experts.up_scales_concat()),
        );
        self.queue.write_buffer(
            self.packed_down_scales.as_ref().unwrap().buffer(),
            0,
            bytemuck::cast_slice(&experts.down_scales_concat()),
        );
        Ok(())
    }

    pub fn expert_up_weights(&self) -> Option<&GpuBuffer> {
        self.expert_up_weights.as_ref()
    }

    pub fn expert_down_weights(&self) -> Option<&GpuBuffer> {
        self.expert_down_weights.as_ref()
    }

    pub fn packed_up_weights(&self) -> Option<&GpuBuffer> {
        self.packed_up_weights.as_ref()
    }

    pub fn packed_down_weights(&self) -> Option<&GpuBuffer> {
        self.packed_down_weights.as_ref()
    }

    pub fn packed_up_scales(&self) -> Option<&GpuBuffer> {
        self.packed_up_scales.as_ref()
    }

    pub fn packed_down_scales(&self) -> Option<&GpuBuffer> {
        self.packed_down_scales.as_ref()
    }

    pub fn format(&self) -> MoeExpertFormat {
        self.options.format
    }

    pub fn skip_expert_enabled(&self) -> bool {
        self.options.skip_expert
    }

    /// Total bytes held by expert weights (packed data + scales, or f32).
    pub fn expert_weight_bytes(&self) -> usize {
        match self.options.format {
            MoeExpertFormat::F32 => {
                self.expert_up_weights.as_ref().map_or(0, |b| b.size())
                    + self.expert_down_weights.as_ref().map_or(0, |b| b.size())
            }
            MoeExpertFormat::Packed2Bit => {
                self.packed_up_weights.as_ref().map_or(0, |b| b.size())
                    + self.packed_down_weights.as_ref().map_or(0, |b| b.size())
                    + self.packed_up_scales.as_ref().map_or(0, |b| b.size())
                    + self.packed_down_scales.as_ref().map_or(0, |b| b.size())
            }
        }
    }

    /// Equivalent f32 expert bytes for the same shape.
    pub fn f32_expert_bytes(&self) -> usize {
        self.num_experts * 2 * self.hidden_dim * self.intermediate_dim * std::mem::size_of::<f32>()
    }

    pub fn gate_proj(&self) -> &Linear {
        &self.gate_proj
    }

    pub fn moe_gating_op(&self) -> &MoEGatingOp {
        &self.moe_gating_op
    }

    pub fn moe_expert_op(&self) -> &MoEExpertOp {
        &self.moe_expert_op
    }

    // -----------------------------------------------------------------------
    // MoE Hot-Swap (task 5256d885)
    // -----------------------------------------------------------------------

    /// Replace an expert's weights at runtime without restarting inference.
    ///
    /// `new_weights` must be `[gate_proj | up_proj | down_proj]` flattened,
    /// each of size `intermediate_dim * hidden_dim`. The gate slice is accepted
    /// for compatibility but not stored (the existing behaviour).
    pub fn swap_expert(
        &mut self,
        expert_idx: usize,
        new_weights: &[f32],
    ) -> std::result::Result<(), String> {
        if expert_idx >= self.num_experts {
            return Err(format!(
                "Expert index {} out of range (max: {})",
                expert_idx, self.num_experts
            ));
        }

        let expected = self.intermediate_dim * self.hidden_dim * 3;
        if new_weights.len() != expected {
            return Err(format!(
                "Weight size mismatch: got {} expected {}",
                new_weights.len(),
                expected
            ));
        }

        let weight_size = self.intermediate_dim * self.hidden_dim;
        let up_slice = &new_weights[weight_size..2 * weight_size];
        let down_slice = &new_weights[2 * weight_size..3 * weight_size];

        match self.options.format {
            MoeExpertFormat::F32 => {
                let up_offset = expert_idx * weight_size * std::mem::size_of::<f32>();
                self.queue.write_buffer(
                    self.expert_up_weights.as_ref().unwrap().buffer(),
                    up_offset as u64,
                    bytemuck::cast_slice(up_slice),
                );
                self.queue.write_buffer(
                    self.expert_down_weights.as_ref().unwrap().buffer(),
                    up_offset as u64,
                    bytemuck::cast_slice(down_slice),
                );
            }
            MoeExpertFormat::Packed2Bit => {
                use crate::model::moe_packed::PackedExpertMatrix;
                let block = self.options.packed_block_size;
                let up = PackedExpertMatrix::from_fp32_with_block(
                    up_slice,
                    self.intermediate_dim,
                    self.hidden_dim,
                    block,
                );
                let down = PackedExpertMatrix::from_fp32_with_block(
                    down_slice,
                    self.hidden_dim,
                    self.intermediate_dim,
                    block,
                );
                let up_bytes = up.packed.len();
                let down_bytes = down.packed.len();
                self.queue.write_buffer(
                    self.packed_up_weights.as_ref().unwrap().buffer(),
                    (expert_idx * up_bytes) as u64,
                    &up.packed,
                );
                self.queue.write_buffer(
                    self.packed_down_weights.as_ref().unwrap().buffer(),
                    (expert_idx * down_bytes) as u64,
                    &down.packed,
                );
                let up_scale_off = expert_idx * up.scales.len() * std::mem::size_of::<f32>();
                let down_scale_off = expert_idx * down.scales.len() * std::mem::size_of::<f32>();
                self.queue.write_buffer(
                    self.packed_up_scales.as_ref().unwrap().buffer(),
                    up_scale_off as u64,
                    bytemuck::cast_slice(&up.scales),
                );
                self.queue.write_buffer(
                    self.packed_down_scales.as_ref().unwrap().buffer(),
                    down_scale_off as u64,
                    bytemuck::cast_slice(&down.scales),
                );
            }
        }

        Ok(())
    }

    /// Get the number of experts (excludes the optional skip route).
    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    /// Number of router output classes (experts + optional skip).
    pub fn route_count(&self) -> usize {
        self.route_count
    }
}

/// Snapshot of a single expert's weights (CPU-side copy read back from GPU).
#[derive(Debug, Clone)]
pub struct ExpertWeights {
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}
