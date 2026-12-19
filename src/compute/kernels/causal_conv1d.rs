//! Causal depthwise/grouped 1-D convolution with decode state.
//!
//! This is the useful half of a compressed-convolutional-attention (CCA) mixer:
//! a short, causal convolution applied to a `[seq, channels]` tensor. It is
//! deliberately small — kernel size 2 is the supported/default case — and has
//! no padding on the output: the first `kernel_size - 1` positions are computed
//! against zero history so the output keeps the input length.
//!
//! # Semantics
//!
//! For a channel `c` in group `g = c / channels_per_group`, with
//! `in_base = g * channels_per_group`:
//!
//! ```text
//! prefill: out[t, c] = sum_k sum_j weight[c, j, k] * in[t - (K-1) + k, in_base + j]
//!          (in[...] is zero when the index is negative)
//!
//! decode:  out[c] = sum_j sum_{k < K-1} weight[c, j, k] * state[k, in_base + j]
//!                 + sum_j weight[c, j, K-1] * x[in_base + j]
//! ```
//!
//! `state` is the previous `kernel_size - 1` input rows, oldest row first.
//! Depthwise is the case `groups == channels`; a single group
//! (`groups == 1`, `channels_per_group == channels`) is a dense channel mix.
//!
//! Weight layout is `[out_channels, channels_per_group, kernel_size]`, which
//! means the flat index is `c * channels_per_group * K + j * K + k`.
//!
//! # Buffers
//!
//! * [`CausalConv1dOp`] owns the pipelines only.
//! * [`CausalConv1d`] owns one state buffer of `(K-1) * channels` f32, plus an
//!   identity weight buffer, and is the per-layer object the model can store.
//! * [`CausalConv1dRef`] is the CPU reference used by tests: it keeps a host
//!   state mirror so prefill-then-decode can be compared token by token.
//!
//! The state buffer is *not* sequence-aware: one `CausalConv1d` instance tracks
//! one stream, the same contract as a KV cache. Callers must `reset_state` when
//! a new sequence starts, and must not interleave two sequences through the
//! same layer instance.

use std::sync::Arc;

use wgpu::{
    BindGroupLayoutEntry, BindingType, BufferBindingType, BufferDescriptor, BufferUsages, Device,
    Queue, ShaderStages,
};

use crate::compute::GpuBuffer;
use crate::error::{FerrisResError, Result};

const CONV1D_PREFILL_WGSL: &str = r#"
    struct Params {
        seq_len:            u32,
        channels:           u32,
        channels_per_group: u32,
        groups:             u32,
        kernel_size:        u32,
        history:            u32,
        _pad0:              u32,
        _pad1:              u32,
    }

    @group(0) @binding(0) var<storage, read>       input:   array<f32>;
    @group(0) @binding(1) var<storage, read>       weights: array<f32>;
    @group(0) @binding(2) var<storage, read_write> output:  array<f32>;
    @group(0) @binding(3) var<uniform>             params:  Params;

    // One invocation per (position, channel). Causal: future positions are
    // never read, and positions before the sequence start read as zero.
    @compute @workgroup_size(256)
    fn conv1d_prefill_main(@builtin(global_invocation_id) gid: vec3<u32>) {
        let idx = gid.x;
        let total = params.seq_len * params.channels;
        if (idx >= total) {
            return;
        }

        let t = idx / params.channels;
        let c = idx % params.channels;
        let cpg = params.channels_per_group;
        let k_size = params.kernel_size;
        let in_base = (c / cpg) * cpg;
        let w_base = c * cpg * k_size;

        var acc: f32 = 0.0;
        for (var k: u32 = 0u; k < k_size; k = k + 1u) {
            let src = i32(t) - i32(k_size - 1u) + i32(k);
            if (src >= 0) {
                let row = u32(src) * params.channels;
                for (var j: u32 = 0u; j < cpg; j = j + 1u) {
                    acc = acc + input[row + in_base + j] * weights[w_base + j * k_size + k];
                }
            }
        }
        output[idx] = acc;
    }
"#;

// The decode/state entry points reuse a different set of bindings than the
// prefill entry point, so they get their own WGSL module. Keeping them apart
// avoids binding declarations that are unused by a given entry point.
const CONV1D_DECODE_WGSL: &str = r#"
    struct Params {
        seq_len:            u32,
        channels:           u32,
        channels_per_group: u32,
        groups:             u32,
        kernel_size:        u32,
        history:            u32,
        _pad0:              u32,
        _pad1:              u32,
    }

    @group(0) @binding(0) var<storage, read>       state:   array<f32>;
    @group(0) @binding(1) var<storage, read>       input:   array<f32>;
    @group(0) @binding(2) var<storage, read>       weights: array<f32>;
    @group(0) @binding(3) var<storage, read_write> output:  array<f32>;
    @group(0) @binding(4) var<uniform>             params:  Params;

    @compute @workgroup_size(64)
    fn conv1d_decode_main(@builtin(global_invocation_id) gid: vec3<u32>) {
        let c = gid.x;
        if (c >= params.channels) {
            return;
        }

        let cpg = params.channels_per_group;
        let k_size = params.kernel_size;
        let in_base = (c / cpg) * cpg;
        let w_base = c * cpg * k_size;

        var acc: f32 = 0.0;
        for (var k: u32 = 0u; k + 1u < k_size; k = k + 1u) {
            let row = k * params.channels;
            for (var j: u32 = 0u; j < cpg; j = j + 1u) {
                acc = acc + state[row + in_base + j] * weights[w_base + j * k_size + k];
            }
        }
        for (var j: u32 = 0u; j < cpg; j = j + 1u) {
            acc = acc + input[in_base + j] * weights[w_base + j * k_size + (k_size - 1u)];
        }
        output[c] = acc;
    }
"#;

const CONV1D_STATE_SHIFT_WGSL: &str = r#"
    struct Params {
        seq_len:            u32,
        channels:           u32,
        channels_per_group: u32,
        groups:             u32,
        kernel_size:        u32,
        history:            u32,
        _pad0:              u32,
        _pad1:              u32,
    }

    @group(0) @binding(0) var<storage, read_write> state:  array<f32>;
    @group(0) @binding(1) var<storage, read>       input:  array<f32>;
    @group(0) @binding(2) var<uniform>             params: Params;

    // One invocation owns one channel column, so the in-place shift is safe.
    @compute @workgroup_size(64)
    fn conv1d_state_shift_main(@builtin(global_invocation_id) gid: vec3<u32>) {
        let c = gid.x;
        if (c >= params.channels) {
            return;
        }
        let history = params.history;
        if (history == 0u) {
            return;
        }
        for (var j: u32 = 0u; j + 1u < history; j = j + 1u) {
            state[j * params.channels + c] = state[(j + 1u) * params.channels + c];
        }
        state[(history - 1u) * params.channels + c] = input[c];
    }
"#;

const CONV1D_STATE_TAIL_WGSL: &str = r#"
    struct Params {
        seq_len:            u32,
        channels:           u32,
        channels_per_group: u32,
        groups:             u32,
        kernel_size:        u32,
        history:            u32,
        _pad0:              u32,
        _pad1:              u32,
    }

    @group(0) @binding(0) var<storage, read_write> state:  array<f32>;
    @group(0) @binding(1) var<storage, read>       input:  array<f32>;
    @group(0) @binding(2) var<uniform>             params: Params;

    // Nearest history rows from the prefill chunk; zeros before chunk start.
    @compute @workgroup_size(64)
    fn conv1d_state_tail_main(@builtin(global_invocation_id) gid: vec3<u32>) {
        let c = gid.x;
        if (c >= params.channels) {
            return;
        }
        let history = params.history;
        for (var j: u32 = 0u; j < history; j = j + 1u) {
            let src = i32(params.seq_len) - i32(history) + i32(j);
            if (src >= 0) {
                state[j * params.channels + c] =
                    input[u32(src) * params.channels + c];
            } else {
                state[j * params.channels + c] = 0.0;
            }
        }
    }
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Conv1dParams {
    seq_len: u32,
    channels: u32,
    channels_per_group: u32,
    groups: u32,
    kernel_size: u32,
    history: u32,
    _pad0: u32,
    _pad1: u32,
}

fn validate_shape(
    channels: usize,
    groups: usize,
    kernel_size: usize,
    input_len: usize,
    weight_len: usize,
) -> Result<()> {
    if channels == 0 {
        return Err(FerrisResError::Shape(
            "causal_conv1d: channels must be > 0".into(),
        ));
    }
    if groups == 0 || channels % groups != 0 {
        return Err(FerrisResError::Shape(format!(
            "causal_conv1d: groups {} must divide channels {}",
            groups, channels
        )));
    }
    if kernel_size == 0 {
        return Err(FerrisResError::Shape(
            "causal_conv1d: kernel_size must be >= 1".into(),
        ));
    }
    let cpg = channels / groups;
    let expected_weights = channels * cpg * kernel_size;
    if weight_len != expected_weights {
        return Err(FerrisResError::Shape(format!(
            "causal_conv1d: weights len {} != channels {} * cpg {} * K {} = {}",
            weight_len, channels, cpg, kernel_size, expected_weights
        )));
    }
    if input_len % channels != 0 {
        return Err(FerrisResError::Shape(format!(
            "causal_conv1d: input len {} is not a multiple of channels {}",
            input_len, channels
        )));
    }
    Ok(())
}

/// GPU pipelines for the causal 1-D convolution.
pub struct CausalConv1dOp {
    prefill_pipeline: wgpu::ComputePipeline,
    prefill_bgl: wgpu::BindGroupLayout,
    decode_pipeline: wgpu::ComputePipeline,
    decode_bgl: wgpu::BindGroupLayout,
    state_shift_pipeline: wgpu::ComputePipeline,
    state_shift_bgl: wgpu::BindGroupLayout,
    state_tail_pipeline: wgpu::ComputePipeline,
    tail_bgl: wgpu::BindGroupLayout,
    device: Arc<Device>,
}

fn storage_entry(binding: u32, read_only: bool) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl CausalConv1dOp {
    pub fn new(device: &Arc<Device>) -> Result<Self> {
        let make = |label: &str, wgsl: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            })
        };

        let prefill_shader = make("CausalConv1d Prefill Shader", CONV1D_PREFILL_WGSL);
        let decode_shader = make("CausalConv1d Decode Shader", CONV1D_DECODE_WGSL);
        let shift_shader = make("CausalConv1d State Shift Shader", CONV1D_STATE_SHIFT_WGSL);
        let tail_shader = make("CausalConv1d State Tail Shader", CONV1D_STATE_TAIL_WGSL);

        let prefill_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CausalConv1d Prefill BGL"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                uniform_entry(3),
            ],
        });
        let decode_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CausalConv1d Decode BGL"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                uniform_entry(4),
            ],
        });
        let shift_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CausalConv1d State Shift BGL"),
            entries: &[
                storage_entry(0, false),
                storage_entry(1, true),
                uniform_entry(2),
            ],
        });
        let tail_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CausalConv1d State Tail BGL"),
            entries: &[
                storage_entry(0, false),
                storage_entry(1, true),
                uniform_entry(2),
            ],
        });

        let pipeline =
            |label: &str, bgl: &wgpu::BindGroupLayout, shader: &wgpu::ShaderModule, entry: &str| {
                let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: &[Some(bgl)],
                    immediate_size: 0,
                });
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    module: shader,
                    entry_point: Some(entry),
                    cache: None,
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                })
            };

        let prefill_pipeline = pipeline(
            "CausalConv1d Prefill Pipeline",
            &prefill_bgl,
            &prefill_shader,
            "conv1d_prefill_main",
        );
        let decode_pipeline = pipeline(
            "CausalConv1d Decode Pipeline",
            &decode_bgl,
            &decode_shader,
            "conv1d_decode_main",
        );
        let state_shift_pipeline = pipeline(
            "CausalConv1d State Shift Pipeline",
            &shift_bgl,
            &shift_shader,
            "conv1d_state_shift_main",
        );
        let state_tail_pipeline = pipeline(
            "CausalConv1d State Tail Pipeline",
            &tail_bgl,
            &tail_shader,
            "conv1d_state_tail_main",
        );

        Ok(Self {
            prefill_pipeline,
            prefill_bgl,
            decode_pipeline,
            decode_bgl,
            state_shift_pipeline,
            state_shift_bgl: shift_bgl,
            state_tail_pipeline,
            tail_bgl,
            device: Arc::clone(device),
        })
    }

    fn params_buffer(&self, p: Conv1dParams) -> wgpu::Buffer {
        let buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("CausalConv1d Params"),
            size: std::mem::size_of::<Conv1dParams>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        buffer
            .slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(bytemuck::bytes_of(&p));
        buffer.unmap();
        buffer
    }

    fn make_params(seq_len: u32, channels: u32, groups: u32, kernel_size: u32) -> Conv1dParams {
        Conv1dParams {
            seq_len,
            channels,
            channels_per_group: channels / groups.max(1),
            groups,
            kernel_size,
            history: kernel_size.saturating_sub(1),
            _pad0: 0,
            _pad1: 0,
        }
    }

    fn dispatch_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        bgl: &wgpu::BindGroupLayout,
        entries: &[wgpu::BindingResource<'_>],
        workgroups: u32,
        label: &str,
    ) {
        if workgroups == 0 {
            return;
        }
        let bind_entries: Vec<wgpu::BindGroupEntry<'_>> = entries
            .iter()
            .enumerate()
            .map(|(i, resource)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: resource.clone(),
            })
            .collect();
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: bgl,
            entries: &bind_entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }

    /// Full-sequence causal convolution. Output keeps the input length; the
    /// first `kernel_size - 1` positions see zero history.
    pub fn dispatch_prefill(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        input: &GpuBuffer,
        weights: &GpuBuffer,
        output: &GpuBuffer,
        seq_len: u32,
        channels: u32,
        groups: u32,
        kernel_size: u32,
    ) -> Result<()> {
        if seq_len == 0 {
            return Ok(());
        }
        let params = Self::make_params(seq_len, channels, groups, kernel_size);
        let params_buf = self.params_buffer(params);
        let total = seq_len * channels;
        let workgroups = (total + 255) / 256;
        self.dispatch_pass(
            encoder,
            &self.prefill_pipeline,
            &self.prefill_bgl,
            &[
                input.buffer().as_entire_binding(),
                weights.buffer().as_entire_binding(),
                output.buffer().as_entire_binding(),
                params_buf.as_entire_binding(),
            ],
            workgroups,
            "CausalConv1d Prefill Pass",
        );
        Ok(())
    }

    /// One decode position from the `(kernel_size - 1) x channels` state.
    /// Does not advance the state; call [`Self::dispatch_state_shift`] after.
    pub fn dispatch_decode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        state: &GpuBuffer,
        input_row: &GpuBuffer,
        weights: &GpuBuffer,
        output: &GpuBuffer,
        channels: u32,
        groups: u32,
        kernel_size: u32,
    ) -> Result<()> {
        let params = Self::make_params(1, channels, groups, kernel_size);
        let params_buf = self.params_buffer(params);
        let workgroups = (channels + 63) / 64;
        self.dispatch_pass(
            encoder,
            &self.decode_pipeline,
            &self.decode_bgl,
            &[
                state.buffer().as_entire_binding(),
                input_row.buffer().as_entire_binding(),
                weights.buffer().as_entire_binding(),
                output.buffer().as_entire_binding(),
                params_buf.as_entire_binding(),
            ],
            workgroups,
            "CausalConv1d Decode Pass",
        );
        Ok(())
    }

    /// Advance the decode state by one row: shift down, append `input_row`.
    pub fn dispatch_state_shift(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        state: &GpuBuffer,
        input_row: &GpuBuffer,
        channels: u32,
        groups: u32,
        kernel_size: u32,
    ) -> Result<()> {
        if kernel_size <= 1 {
            return Ok(());
        }
        let params = Self::make_params(1, channels, groups, kernel_size);
        let params_buf = self.params_buffer(params);
        let workgroups = (channels + 63) / 64;
        self.dispatch_pass(
            encoder,
            &self.state_shift_pipeline,
            &self.state_shift_bgl,
            &[
                state.buffer().as_entire_binding(),
                input_row.buffer().as_entire_binding(),
                params_buf.as_entire_binding(),
            ],
            workgroups,
            "CausalConv1d State Shift Pass",
        );
        Ok(())
    }

    /// Set the decode state to the last `kernel_size - 1` rows of a prefill
    /// chunk (zero-filling rows before the chunk start).
    pub fn dispatch_state_tail(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        state: &GpuBuffer,
        input: &GpuBuffer,
        seq_len: u32,
        channels: u32,
        groups: u32,
        kernel_size: u32,
    ) -> Result<()> {
        if kernel_size <= 1 || seq_len == 0 {
            return Ok(());
        }
        let params = Self::make_params(seq_len, channels, groups, kernel_size);
        let params_buf = self.params_buffer(params);
        let workgroups = (channels + 63) / 64;
        self.dispatch_pass(
            encoder,
            &self.state_tail_pipeline,
            &self.tail_bgl,
            &[
                state.buffer().as_entire_binding(),
                input.buffer().as_entire_binding(),
                params_buf.as_entire_binding(),
            ],
            workgroups,
            "CausalConv1d State Tail Pass",
        );
        Ok(())
    }
}

/// Per-layer causal convolution with its own decode state and identity weights.
///
/// The identity weights make the mixer a no-op until real weights are loaded or
/// trained: for every channel `c`, the tap `K-1` maps `c -> c` with weight 1.
pub struct CausalConv1d {
    op: CausalConv1dOp,
    state: GpuBuffer,
    weights: GpuBuffer,
    channels: usize,
    groups: usize,
    kernel_size: usize,
    device: Arc<Device>,
    queue: Arc<Queue>,
}

impl CausalConv1d {
    /// Allocate the state buffer and an identity weight buffer.
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        channels: usize,
        groups: usize,
        kernel_size: usize,
    ) -> Result<Self> {
        if groups == 0 || channels % groups != 0 {
            return Err(FerrisResError::Shape(format!(
                "causal_conv1d: groups {} must divide channels {}",
                groups, channels
            )));
        }
        if kernel_size == 0 {
            return Err(FerrisResError::Shape(
                "causal_conv1d: kernel_size must be >= 1".into(),
            ));
        }
        let f32_size = std::mem::size_of::<f32>();
        let state_bytes = (kernel_size - 1) * channels * f32_size;
        let state = GpuBuffer::zeros(
            &device,
            &queue,
            state_bytes.max(f32_size),
            Some("CausalConv1d State"),
        )?;
        let weights_data = identity_weights(channels, groups, kernel_size);
        let weight_bytes = weights_data.len() * f32_size;
        let weights = GpuBuffer::zeros(
            &device,
            &queue,
            weight_bytes.max(f32_size),
            Some("CausalConv1d Weights"),
        )?;
        queue.write_buffer(weights.buffer(), 0, bytemuck::cast_slice(&weights_data));

        let op = CausalConv1dOp::new(&device)?;

        Ok(Self {
            op,
            state,
            weights,
            channels,
            groups,
            kernel_size,
            device,
            queue,
        })
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn groups(&self) -> usize {
        self.groups
    }

    pub fn kernel_size(&self) -> usize {
        self.kernel_size
    }

    /// `(kernel_size - 1) * channels` f32, oldest row first.
    pub fn state_buffer(&self) -> &GpuBuffer {
        &self.state
    }

    pub fn weight_buffer(&self) -> &GpuBuffer {
        &self.weights
    }

    /// Replace the weights. Length must be `channels * channels_per_group * K`.
    pub fn set_weights(&self, weights: &[f32]) -> Result<()> {
        validate_shape(
            self.channels,
            self.groups,
            self.kernel_size,
            self.channels,
            weights.len(),
        )?;
        self.queue
            .write_buffer(self.weights.buffer(), 0, bytemuck::cast_slice(weights));
        Ok(())
    }

    /// Zero the history (new sequence).
    pub fn reset_state(&self) {
        let bytes = (self.kernel_size - 1) * self.channels * std::mem::size_of::<f32>();
        if bytes > 0 {
            self.queue
                .write_buffer(self.state.buffer(), 0, &vec![0u8; bytes]);
        }
    }

    /// Run the whole prompt and leave the state holding its last `K-1` rows.
    pub fn prefill(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        input: &GpuBuffer,
        output: &GpuBuffer,
        seq_len: u32,
    ) -> Result<()> {
        self.op.dispatch_prefill(
            encoder,
            input,
            &self.weights,
            output,
            seq_len,
            self.channels as u32,
            self.groups as u32,
            self.kernel_size as u32,
        )?;
        self.op.dispatch_state_tail(
            encoder,
            &self.state,
            input,
            seq_len,
            self.channels as u32,
            self.groups as u32,
            self.kernel_size as u32,
        )
    }

    /// One decode position: read the state, then advance it.
    pub fn decode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        input_row: &GpuBuffer,
        output: &GpuBuffer,
    ) -> Result<()> {
        self.op.dispatch_decode(
            encoder,
            &self.state,
            input_row,
            &self.weights,
            output,
            self.channels as u32,
            self.groups as u32,
            self.kernel_size as u32,
        )?;
        self.op.dispatch_state_shift(
            encoder,
            &self.state,
            input_row,
            self.channels as u32,
            self.groups as u32,
            self.kernel_size as u32,
        )
    }

    /// Allocate an output buffer and run [`Self::prefill`] into it.
    pub fn prefill_into(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        input: &GpuBuffer,
        seq_len: u32,
        label: &str,
    ) -> Result<GpuBuffer> {
        let out = GpuBuffer::new(&self.device, input.size(), Some(label))?;
        self.prefill(encoder, input, &out, seq_len)?;
        Ok(out)
    }

    /// Allocate an output buffer and run [`Self::decode`] into it.
    pub fn decode_into(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        input_row: &GpuBuffer,
        label: &str,
    ) -> Result<GpuBuffer> {
        let out = GpuBuffer::new(&self.device, input_row.size(), Some(label))?;
        self.decode(encoder, input_row, &out)?;
        Ok(out)
    }

    /// Read the state back to the host (tests and diagnostics).
    pub fn read_state(&self) -> Result<Vec<f32>> {
        let bytes = (self.kernel_size - 1) * self.channels * std::mem::size_of::<f32>();
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let mut data = vec![0u8; bytes];
        self.state.read(&self.device, &self.queue, &mut data)?;
        Ok(bytemuck::cast_slice(&data).to_vec())
    }
}

/// Identity weight tensor for a grouped causal conv:
/// `out[c] = in[c]` using the newest tap.
pub fn identity_weights(channels: usize, groups: usize, kernel_size: usize) -> Vec<f32> {
    assert!(groups > 0 && channels % groups == 0 && kernel_size > 0);
    let cpg = channels / groups;
    let mut w = vec![0.0f32; channels * cpg * kernel_size];
    for c in 0..channels {
        let j = c % cpg;
        w[c * cpg * kernel_size + j * kernel_size + (kernel_size - 1)] = 1.0;
    }
    w
}

/// CPU reference for the full-sequence causal convolution.
pub fn causal_conv1d_ref(
    weights: &[f32],
    input: &[f32],
    seq_len: usize,
    channels: usize,
    groups: usize,
    kernel_size: usize,
) -> Result<Vec<f32>> {
    validate_shape(channels, groups, kernel_size, input.len(), weights.len())?;
    if input.len() != seq_len * channels {
        return Err(FerrisResError::Shape(format!(
            "causal_conv1d: input len {} != seq_len {} * channels {}",
            input.len(),
            seq_len,
            channels
        )));
    }
    let cpg = channels / groups;
    let mut out = vec![0.0f32; seq_len * channels];
    for t in 0..seq_len {
        for c in 0..channels {
            let in_base = (c / cpg) * cpg;
            let w_base = c * cpg * kernel_size;
            let mut acc = 0.0f32;
            for k in 0..kernel_size {
                let src = t as isize - (kernel_size as isize - 1) + k as isize;
                if src < 0 {
                    continue;
                }
                let row = src as usize * channels;
                for j in 0..cpg {
                    acc += input[row + in_base + j] * weights[w_base + j * kernel_size + k];
                }
            }
            out[t * channels + c] = acc;
        }
    }
    Ok(out)
}

/// CPU reference for one decode position against `(K-1) x channels` state.
pub fn causal_conv1d_decode_ref(
    weights: &[f32],
    state: &[f32],
    input_row: &[f32],
    channels: usize,
    groups: usize,
    kernel_size: usize,
) -> Result<Vec<f32>> {
    let history = kernel_size - 1;
    if state.len() != history * channels {
        return Err(FerrisResError::Shape(format!(
            "causal_conv1d: state len {} != history {} * channels {}",
            state.len(),
            history,
            channels
        )));
    }
    validate_shape(
        channels,
        groups,
        kernel_size,
        input_row.len(),
        weights.len(),
    )?;
    if input_row.len() != channels {
        return Err(FerrisResError::Shape(format!(
            "causal_conv1d: input row len {} != channels {}",
            input_row.len(),
            channels
        )));
    }
    let cpg = channels / groups;
    let mut out = vec![0.0f32; channels];
    for c in 0..channels {
        let in_base = (c / cpg) * cpg;
        let w_base = c * cpg * kernel_size;
        let mut acc = 0.0f32;
        for k in 0..history {
            let row = k * channels;
            for j in 0..cpg {
                acc += state[row + in_base + j] * weights[w_base + j * kernel_size + k];
            }
        }
        for j in 0..cpg {
            acc += input_row[in_base + j] * weights[w_base + j * kernel_size + (kernel_size - 1)];
        }
        out[c] = acc;
    }
    Ok(out)
}

/// CPU reference for the state after a prefill chunk.
pub fn causal_conv1d_state_tail_ref(
    input: &[f32],
    seq_len: usize,
    channels: usize,
    kernel_size: usize,
) -> Result<Vec<f32>> {
    if channels == 0 || input.len() != seq_len * channels {
        return Err(FerrisResError::Shape(
            "causal_conv1d: state_tail input shape mismatch".into(),
        ));
    }
    let history = kernel_size.saturating_sub(1);
    let mut state = vec![0.0f32; history * channels];
    for j in 0..history {
        let src = seq_len as isize - history as isize + j as isize;
        if src >= 0 {
            let row = src as usize * channels;
            state[j * channels..(j + 1) * channels].copy_from_slice(&input[row..row + channels]);
        }
    }
    Ok(state)
}

/// CPU reference for advancing the decode state by one row.
pub fn causal_conv1d_state_shift_ref(
    state: &[f32],
    input_row: &[f32],
    channels: usize,
    kernel_size: usize,
) -> Result<Vec<f32>> {
    let history = kernel_size.saturating_sub(1);
    if state.len() != history * channels || input_row.len() != channels {
        return Err(FerrisResError::Shape(
            "causal_conv1d: state_shift shape mismatch".into(),
        ));
    }
    let mut next = vec![0.0f32; history * channels];
    for j in 0..history.saturating_sub(1) {
        next[j * channels..(j + 1) * channels]
            .copy_from_slice(&state[(j + 1) * channels..(j + 2) * channels]);
    }
    if history > 0 {
        next[(history - 1) * channels..].copy_from_slice(input_row);
    }
    Ok(next)
}

/// Host-side causal conv with the same state contract as [`CausalConv1d`].
/// Used as the CPU oracle in tests (and as a fallback reference).
pub struct CausalConv1dRef {
    weights: Vec<f32>,
    state: Vec<f32>,
    channels: usize,
    groups: usize,
    kernel_size: usize,
}

impl CausalConv1dRef {
    pub fn new(
        channels: usize,
        groups: usize,
        kernel_size: usize,
        weights: Vec<f32>,
    ) -> Result<Self> {
        validate_shape(channels, groups, kernel_size, channels, weights.len())?;
        let state = vec![0.0f32; (kernel_size - 1) * channels];
        Ok(Self {
            weights,
            state,
            channels,
            groups,
            kernel_size,
        })
    }

    pub fn state(&self) -> &[f32] {
        &self.state
    }

    pub fn prefill(&mut self, input: &[f32], seq_len: usize) -> Result<Vec<f32>> {
        let out = causal_conv1d_ref(
            &self.weights,
            input,
            seq_len,
            self.channels,
            self.groups,
            self.kernel_size,
        )?;
        self.state = causal_conv1d_state_tail_ref(input, seq_len, self.channels, self.kernel_size)?;
        Ok(out)
    }

    pub fn decode(&mut self, input_row: &[f32]) -> Result<Vec<f32>> {
        let out = causal_conv1d_decode_ref(
            &self.weights,
            &self.state,
            input_row,
            self.channels,
            self.groups,
            self.kernel_size,
        )?;
        self.state =
            causal_conv1d_state_shift_ref(&self.state, input_row, self.channels, self.kernel_size)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_conv1d_ref_kernel2_boundary() {
        let channels = 4;
        let groups = 4;
        let k = 2;
        let weights = vec![
            // depthwise: [c][0][k] = previous, current
            0.5, 1.0, 0.25, 1.25, 0.75, 0.5, 0.1, 0.9,
        ];
        let input = vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let out = causal_conv1d_ref(&weights, &input, 2, channels, groups, k).unwrap();
        for c in 0..channels {
            assert!((out[c] - input[c] * weights[c * 2 + 1]).abs() < 1e-6);
            let expect = input[c] * weights[c * 2] + input[channels + c] * weights[c * 2 + 1];
            assert!((out[channels + c] - expect).abs() < 1e-6);
        }
    }

    #[test]
    fn causal_conv1d_ref_grouped_does_not_mix_groups() {
        let channels = 4;
        let groups = 2;
        let k = 2;
        // Two groups of two channels; all weights positive, so any cross-group
        // leak would show up in the zeros.
        let weights = vec![0.1; channels * 2 * 2];
        let mut input = vec![0.0f32; 8];
        input[0] = 1.0;
        let out = causal_conv1d_ref(&weights, &input, 2, channels, groups, k).unwrap();
        // Current position drives only its own group's output channels.
        assert!((out[4] - 0.1).abs() < 1e-6);
        assert!((out[5] - 0.1).abs() < 1e-6);
        assert!(out[6].abs() < 1e-6);
        assert!(out[7].abs() < 1e-6);
    }

    #[test]
    fn causal_conv1d_ref_matches_token_by_token_decode() {
        let channels = 6;
        let groups = 3;
        let k = 3;
        let weights: Vec<f32> = (0..channels * 2 * k)
            .map(|i| ((i * 17 % 11) as f32) * 0.01 - 0.05)
            .collect();
        let seq = 5;
        let input: Vec<f32> = (0..seq * channels)
            .map(|i| ((i * 29 % 13) as f32) * 0.1 - 0.6)
            .collect();

        let full = causal_conv1d_ref(&weights, &input, seq, channels, groups, k).unwrap();
        let mut r = CausalConv1dRef::new(channels, groups, k, weights.clone()).unwrap();
        let mut steps = Vec::new();
        for t in 0..seq {
            steps.extend(r.decode(&input[t * channels..(t + 1) * channels]).unwrap());
        }
        for (i, (a, b)) in full.iter().zip(steps.iter()).enumerate() {
            assert!((a - b).abs() < 1e-6, "mismatch at {i}: {a} vs {b}");
        }
    }

    #[test]
    fn causal_conv1d_ref_prefill_then_decode_matches_full() {
        let channels = 4;
        let groups = 2;
        let k = 2;
        let weights = identity_weights(channels, groups, k);
        let seq = 6;
        let input: Vec<f32> = (0..seq * channels).map(|i| i as f32 * 0.5).collect();

        let full = causal_conv1d_ref(&weights, &input, seq, channels, groups, k).unwrap();
        let mut r = CausalConv1dRef::new(channels, groups, k, weights).unwrap();
        let mut got = r.prefill(&input[..3 * channels], 3).unwrap();
        for t in 3..seq {
            got.extend(r.decode(&input[t * channels..(t + 1) * channels]).unwrap());
        }
        for (i, (a, b)) in full.iter().zip(got.iter()).enumerate() {
            assert!((a - b).abs() < 1e-6, "mismatch at {i}: {a} vs {b}");
        }
    }

    #[test]
    fn causal_conv1d_ref_rejects_bad_group_count() {
        assert!(CausalConv1dRef::new(4, 3, 2, vec![0.0; 4 * 2]).is_err());
    }
}
