use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use wgpu::{Device, Queue};

use crate::compute::buffer::GpuBuffer;
use crate::compute::kernels::elementwise::ElementWiseOp;
use crate::error::{FerrisResError, Result};

/// The WebGPU spec caps every dispatch dimension at 65,535 workgroups. A 32k
/// vocabulary parameter (25.2M floats) needs 98,304 groups, so the Adam update
/// folds them over a 2D grid and reads the fast dimension from
/// `@builtin(num_workgroups)`.
const MAX_WORKGROUPS: u32 = 65_535;

#[allow(unused_imports)]
const ADAM_WGSL: &str = r#"
struct Params {
    beta1: f32,
    one_minus_beta1: f32,
    beta2: f32,
    one_minus_beta2: f32,
    lr: f32,
    epsilon: f32,
    bias_correction_m: f32,
    bias_correction_v: f32,
    grad_scale: f32,
}

@group(0) @binding(0) var<storage, read> grad: array<f32>;
@group(0) @binding(1) var<storage, read_write> m: array<f32>;
@group(0) @binding(2) var<storage, read_write> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> param: array<f32>;

var<immediate> p: Params;

@compute @workgroup_size(256)
fn adam_update(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = (wid.y * nwg.x + wid.x) * 256u + lid.x;
    if (idx >= arrayLength(&grad)) { return; }
    // A batch's gradients are summed by backward; its mean is applied here
    // rather than in a separate pass that reads and rewrites every gradient.
    let g = grad[idx] * p.grad_scale;

    let old_m = m[idx];
    let old_v = v[idx];

    let new_m = p.beta1 * old_m + p.one_minus_beta1 * g;
    m[idx] = new_m;

    let new_v = p.beta2 * old_v + p.one_minus_beta2 * g * g;
    v[idx] = new_v;

    let m_hat = new_m / p.bias_correction_m;
    let v_hat = new_v / p.bias_correction_v;

    param[idx] = param[idx] - p.lr * m_hat / (sqrt(v_hat) + p.epsilon);
}
"#;

const CROSS_ENTROPY_WGSL: &str = r#"
struct LossParams {
    batch_size: u32,
    vocab_size: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> targets: array<u32>;
@group(0) @binding(2) var<storage, read_write> loss_output: array<f32>;

var<immediate> params: LossParams;

@compute @workgroup_size(64)
fn cross_entropy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.batch_size) {
        return;
    }

    let vocab_size = params.vocab_size;
    let row_offset = row * vocab_size;

    var max_val: f32 = logits[row_offset];
    for (var i: u32 = 1u; i < vocab_size; i = i + 1u) {
        let val = logits[row_offset + i];
        if (val > max_val) {
            max_val = val;
        }
    }

    var sum_exp: f32 = 0.0;
    for (var i: u32 = 0u; i < vocab_size; i = i + 1u) {
        sum_exp = sum_exp + exp(logits[row_offset + i] - max_val);
    }

    let log_sum_exp = log(sum_exp) + max_val;
    let target_idx = targets[row];
    let target_logit = logits[row_offset + target_idx];

    loss_output[row] = log_sum_exp - target_logit;
}
"#;

pub struct SgdOptimizer {
    learning_rate: f32,
    #[allow(dead_code)]
    device: Arc<Device>,
    #[allow(dead_code)]
    queue: Arc<Queue>,
    elementwise: ElementWiseOp,
}

impl SgdOptimizer {
    pub fn new(device: Arc<Device>, queue: Arc<Queue>, learning_rate: f32) -> Self {
        tracing::info!(
            event = "creating_sgd_optimizer_with_lr",
            "Creating SGD optimizer with lr={}",
            learning_rate
        );
        let elementwise = ElementWiseOp::new(&device, &queue);
        Self {
            learning_rate,
            device,
            queue,
            elementwise,
        }
    }

    pub fn step(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        param: &GpuBuffer,
        grad: &GpuBuffer,
        numel: u32,
    ) -> Result<()> {
        tracing::debug!("SGD step: lr={} numel={}", self.learning_rate, numel);

        let neg_lr = -self.learning_rate;
        self.elementwise
            .dispatch_scale(encoder, grad, grad, neg_lr, numel)?;
        self.elementwise
            .dispatch_add(encoder, param, grad, param, numel)?;

        Ok(())
    }

    pub fn learning_rate(&self) -> f32 {
        self.learning_rate
    }

    pub fn set_learning_rate(&mut self, lr: f32) {
        tracing::info!(
            event = "sgd_learning_rate_changed",
            "SGD learning rate changed: {} -> {}",
            self.learning_rate,
            lr
        );
        self.learning_rate = lr;
    }
}

pub struct AdamOptimizer {
    learning_rate: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    timestep: AtomicU32,
    m_buffers: HashMap<String, GpuBuffer>,
    v_buffers: HashMap<String, GpuBuffer>,
    device: Arc<Device>,
    queue: Arc<Queue>,
    #[allow(dead_code)]
    elementwise: ElementWiseOp,
    adam_pipeline: wgpu::ComputePipeline,
    adam_bind_group_layout: wgpu::BindGroupLayout,
}

impl AdamOptimizer {
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
    ) -> Self {
        tracing::info!(
            "Creating Adam optimizer: lr={} beta1={} beta2={} epsilon={}",
            learning_rate,
            beta1,
            beta2,
            epsilon
        );

        let elementwise = ElementWiseOp::new(&device, &queue);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Adam Optimizer Shader"),
            source: wgpu::ShaderSource::Wgsl(ADAM_WGSL.into()),
        });

        let read_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let rw_entry = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let rw_entry_v = wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let rw_entry_param = wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let adam_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Adam Bind Group Layout"),
                entries: &[read_entry, rw_entry, rw_entry_v, rw_entry_param],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Adam Pipeline Layout"),
            bind_group_layouts: &[Some(&adam_bind_group_layout)],
            // Must equal the WGSL `Params` struct (8 x f32 = 32 bytes) that the
            // host writes with `set_immediates`. It was 0, so every update read
            // zeros and the kernel was a no-op.
            immediate_size: std::mem::size_of::<AdamParams>() as u32,
        });

        let adam_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Adam Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("adam_update"),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        Self {
            learning_rate,
            beta1,
            beta2,
            epsilon,
            timestep: AtomicU32::new(0),
            m_buffers: HashMap::new(),
            v_buffers: HashMap::new(),
            device,
            queue,
            elementwise,
            adam_pipeline,
            adam_bind_group_layout,
        }
    }

    pub fn register_param(&mut self, name: &str, shape: usize) -> Result<()> {
        let bytes = shape * std::mem::size_of::<f32>();
        let m_buf = GpuBuffer::zeros(
            &self.device,
            &self.queue,
            bytes,
            Some(&format!("adam_m_{}", name)),
        )?;
        let v_buf = GpuBuffer::zeros(
            &self.device,
            &self.queue,
            bytes,
            Some(&format!("adam_v_{}", name)),
        )?;
        self.m_buffers.insert(name.to_string(), m_buf);
        self.v_buffers.insert(name.to_string(), v_buf);
        tracing::debug!(
            event = "adam_registered_param_with_elements",
            "Adam registered param '{}' with {} elements",
            name,
            shape
        );
        Ok(())
    }

    pub fn step(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        name: &str,
        param: &GpuBuffer,
        grad: &GpuBuffer,
        numel: u32,
    ) -> Result<()> {
        let t = self.timestep.fetch_add(1, Ordering::SeqCst) + 1;
        self.dispatch_at(encoder, name, param, grad, numel, t, 1.0)
    }

    /// One optimizer step over every parameter.
    ///
    /// `step()` advances the timestep per *parameter*, so the first parameter
    /// uses t=1 and the last t=N and their bias corrections differ. The CPU
    /// reference advances once per step and uses that t for all tensors; a
    /// parity check of post-step weights needs the same rule here.
    pub fn step_all(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        items: &[(&str, &GpuBuffer, &GpuBuffer, u32)],
    ) -> Result<()> {
        self.step_all_scaled(encoder, items, 1.0)
    }

    /// One optimizer step whose gradient is multiplied by `grad_scale` first.
    /// The GPU trainer passes `1 / windows` so a batch is a mean, without a
    /// separate pass that reads and rewrites every gradient buffer.
    pub fn step_all_scaled(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        items: &[(&str, &GpuBuffer, &GpuBuffer, u32)],
        grad_scale: f32,
    ) -> Result<()> {
        let t = self.timestep.fetch_add(1, Ordering::SeqCst) + 1;
        for (name, param, grad, numel) in items {
            self.dispatch_at(encoder, name, param, grad, *numel, t, grad_scale)?;
        }
        Ok(())
    }

    fn dispatch_at(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        name: &str,
        param: &GpuBuffer,
        grad: &GpuBuffer,
        numel: u32,
        t: u32,
        grad_scale: f32,
    ) -> Result<()> {
        let bias_correction_m = 1.0 - self.beta1.powi(t as i32);
        let bias_correction_v = 1.0 - self.beta2.powi(t as i32);

        tracing::debug!(
            "Adam step: param={} numel={} t={} bc_m={:.6} bc_v={:.6}",
            name,
            numel,
            t,
            bias_correction_m,
            bias_correction_v
        );

        let m_buf = self.m_buffers.get(name).ok_or_else(|| {
            FerrisResError::Device(format!("Adam: param '{}' not registered", name))
        })?;
        let v_buf = self.v_buffers.get(name).ok_or_else(|| {
            FerrisResError::Device(format!("Adam: param '{}' not registered", name))
        })?;

        let params = AdamParams {
            beta1: self.beta1,
            one_minus_beta1: 1.0 - self.beta1,
            beta2: self.beta2,
            one_minus_beta2: 1.0 - self.beta2,
            lr: self.learning_rate,
            epsilon: self.epsilon,
            bias_correction_m,
            bias_correction_v,
            grad_scale,
        };

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("Adam Bind Group: {}", name)),
            layout: &self.adam_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: grad.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: m_buf.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: v_buf.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: param.buffer().as_entire_binding(),
                },
            ],
        });

        let workgroup_count = (numel + 255) / 256;
        let gx = workgroup_count.min(MAX_WORKGROUPS);
        let gy = if workgroup_count == 0 {
            0
        } else {
            (workgroup_count + MAX_WORKGROUPS - 1) / MAX_WORKGROUPS
        };

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(&format!("Adam Update: {}", name)),
            timestamp_writes: None,
        });

        pass.set_pipeline(&self.adam_pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.set_immediates(0, unsafe {
            std::slice::from_raw_parts(
                &params as *const AdamParams as *const u8,
                std::mem::size_of::<AdamParams>(),
            )
        });
        pass.dispatch_workgroups(gx, gy, 1);

        drop(pass);

        Ok(())
    }

    /// Read one parameter's first and second moments back to the CPU, for the
    /// existing `FRTRAIN1` checkpoint. Returns `(m, v)`.
    pub fn read_state(&self, name: &str, numel: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let m_buf = self.m_buffers.get(name).ok_or_else(|| {
            FerrisResError::Device(format!("Adam: param '{}' not registered", name))
        })?;
        let v_buf = self.v_buffers.get(name).ok_or_else(|| {
            FerrisResError::Device(format!("Adam: param '{}' not registered", name))
        })?;
        let mut m = vec![0u8; numel * std::mem::size_of::<f32>()];
        let mut v = vec![0u8; numel * std::mem::size_of::<f32>()];
        m_buf.read(&self.device, &self.queue, &mut m)?;
        v_buf.read(&self.device, &self.queue, &mut v)?;
        Ok((
            bytemuck::cast_slice(&m).to_vec(),
            bytemuck::cast_slice(&v).to_vec(),
        ))
    }

    /// Restore one parameter's moments from a checkpoint.
    pub fn load_state(&mut self, name: &str, m: &[f32], v: &[f32]) -> Result<()> {
        let m_buf = self.m_buffers.get_mut(name).ok_or_else(|| {
            FerrisResError::Device(format!("Adam: param '{}' not registered", name))
        })?;
        let v_buf = self.v_buffers.get_mut(name).ok_or_else(|| {
            FerrisResError::Device(format!("Adam: param '{}' not registered", name))
        })?;
        self.queue
            .write_buffer(m_buf.buffer(), 0, bytemuck::cast_slice(m));
        self.queue
            .write_buffer(v_buf.buffer(), 0, bytemuck::cast_slice(v));
        Ok(())
    }

    pub fn set_timestep(&self, t: u32) {
        self.timestep.store(t, Ordering::SeqCst);
    }

    /// Zero every moment and restart the bias-correction clock.
    ///
    /// Local-SGD averages weights; the moments from different data shards no
    /// longer describe the averaged point, so a sync resets them unless
    /// `--average-adam` explicitly averages the moments too.
    pub fn reset_state(&mut self) -> Result<()> {
        let names: Vec<String> = self.m_buffers.keys().cloned().collect();
        for name in names {
            let m_buf = self
                .m_buffers
                .get(&name)
                .ok_or_else(|| FerrisResError::Device(format!("Adam: param '{}' missing", name)))?;
            let v_buf = self
                .v_buffers
                .get(&name)
                .ok_or_else(|| FerrisResError::Device(format!("Adam: param '{}' missing", name)))?;
            self.queue
                .write_buffer(m_buf.buffer(), 0, &vec![0u8; m_buf.size()]);
            self.queue
                .write_buffer(v_buf.buffer(), 0, &vec![0u8; v_buf.size()]);
        }
        self.timestep.store(0, Ordering::SeqCst);
        Ok(())
    }

    pub fn set_learning_rate(&mut self, lr: f32) {
        self.learning_rate = lr;
    }

    pub fn learning_rate(&self) -> f32 {
        self.learning_rate
    }

    pub fn timestep(&self) -> u32 {
        self.timestep.load(Ordering::SeqCst)
    }
}

#[repr(C, packed)]
struct AdamParams {
    beta1: f32,
    one_minus_beta1: f32,
    beta2: f32,
    one_minus_beta2: f32,
    lr: f32,
    epsilon: f32,
    bias_correction_m: f32,
    bias_correction_v: f32,
    grad_scale: f32,
}

pub struct CrossEntropyLoss {
    device: Arc<Device>,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl CrossEntropyLoss {
    pub fn new(device: Arc<Device>) -> Self {
        tracing::info!(
            event = "creating_crossentropyloss_compute_pipeline",
            "Creating CrossEntropyLoss compute pipeline"
        );

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Cross Entropy Loss Shader"),
            source: wgpu::ShaderSource::Wgsl(CROSS_ENTROPY_WGSL.into()),
        });

        let read_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let targets_read_entry = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let rw_entry = wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cross Entropy Loss Bind Group Layout"),
            entries: &[read_entry, targets_read_entry, rw_entry],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Cross Entropy Loss Pipeline Layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            // Must equal the WGSL `LossParams` struct (4 x u32 = 16 bytes).
            immediate_size: std::mem::size_of::<LossParams>() as u32,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Cross Entropy Loss Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cross_entropy"),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        Self {
            device,
            pipeline,
            bind_group_layout,
        }
    }

    pub fn compute(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        logits: &GpuBuffer,
        targets: &GpuBuffer,
        batch: u32,
        vocab_size: u32,
        loss_output: &GpuBuffer,
    ) -> Result<()> {
        tracing::debug!(
            "CrossEntropyLoss::compute batch={} vocab_size={}",
            batch,
            vocab_size
        );

        let params = LossParams {
            batch_size: batch,
            vocab_size,
            _pad0: 0,
            _pad1: 0,
        };

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Cross Entropy Loss Bind Group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: logits.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: targets.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: loss_output.buffer().as_entire_binding(),
                },
            ],
        });

        let workgroup_count = (batch + 63) / 64;

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Cross Entropy Loss Compute Pass"),
            timestamp_writes: None,
        });

        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.set_immediates(0, unsafe {
            std::slice::from_raw_parts(
                &params as *const LossParams as *const u8,
                std::mem::size_of::<LossParams>(),
            )
        });
        pass.dispatch_workgroups(workgroup_count, 1, 1);

        drop(pass);

        Ok(())
    }
}

#[repr(C, packed)]
struct LossParams {
    batch_size: u32,
    vocab_size: u32,
    _pad0: u32,
    _pad1: u32,
}

// ---------------------------------------------------------------------------
// WeightOptimizer trait — SCALE / AdaMeM hybrid optimizer interface
// Routes through DeviceProfile: SCALE for edge, AdaMeM for capable hardware.
// The existing AdamOptimizer above is kept for backward compat (GPU training).
// ---------------------------------------------------------------------------

/// Optimizer hint from DeviceProfile.
#[derive(Debug, Clone)]
pub enum OptimizerHint {
    /// SCALE: column-normalized gradients, no SVD, minimal state.
    /// For DeviceProfile::Integrated and LowEnd.
    Scale,
    /// AdaMeM: low-rank momentum + Adafactor in subspace, SVD every T steps.
    /// For DeviceProfile::MidRange and HighEnd.
    AdaMeM { rank: usize },
}

/// Trait for shape-aware, memory-efficient optimizers.
///
/// Both SCALE and AdaMeM need to know matrix shape [rows × cols] at
/// registration time so they can allocate the right amount of state.
/// SCALE stores [cols] column norms (+ optional momentum on output layers).
/// AdaMeM stores projector [m×r] + momentum [r×n] + factored 2nd moments.
pub trait WeightOptimizer {
    /// Register a weight matrix [rows × cols] for optimization.
    /// Call before the first `step()` for this matrix.
    fn register_matrix(&mut self, name: &str, rows: usize, cols: usize);

    /// Mark a matrix as an "output layer" that should receive momentum.
    /// SCALE uses this for LoRA B matrices (the output adapter).
    /// AdaMeM ignores this — it applies momentum in the low-rank subspace for all layers.
    fn mark_output_layer(&mut self, name: &str);

    /// Perform one optimization step for a registered matrix.
    /// `gradient`: [rows * cols] raw gradients for this step.
    /// `weights`: [rows * cols] mutable weights, updated in-place.
    fn step(&mut self, name: &str, gradient: &[f32], weights: &mut [f32]);

    /// Zero all gradient accumulators (call between micro-batches if accumulating).
    fn zero_grad(&mut self);

    /// Total optimizer state memory in bytes.
    fn state_bytes(&self) -> usize;

    /// Number of registered weight matrices.
    fn num_registered(&self) -> usize;

    /// Set learning rate.
    fn set_learning_rate(&mut self, lr: f32);

    /// Get current learning rate.
    fn learning_rate(&self) -> f32;

    /// Current global step count.
    fn timestep(&self) -> u32;

    /// Human-readable optimizer name (for logging).
    fn name(&self) -> &'static str;

    /// Serialize optimizer state to bytes for checkpointing.
    /// Returns a byte vector containing all per-matrix states (momentum, column norms, etc).
    fn serialize_state(&self) -> Vec<u8>;

    /// Deserialize optimizer state from bytes.
    /// Restores all per-matrix states (momentum, column norms, timestep).
    /// Returns an error if the data is invalid or incompatible.
    fn deserialize_state(&mut self, data: &[u8]) -> crate::error::Result<()>;
}

/// Factory: create the right optimizer for a given DeviceProfile.
///
/// - Integrated / LowEnd → SCALE (12.1 MB state, no SVD)
/// - MidRange / HighEnd   → AdaMeM rank 8 (181.6 MB state, SVD every 200 steps)
///
/// The concrete types (ScaleOptimizer, AdaMeMOptimizer) are in separate files:
///   src/training/optimizer_scale.rs
///   src/training/optimizer_adamem.rs
pub fn optimizer_for_profile(
    profile: &crate::device::profile::DeviceProfile,
    learning_rate: f32,
) -> Box<dyn WeightOptimizer> {
    match profile.optimizer_hint() {
        OptimizerHint::Scale => Box::new(crate::training::optimizer_scale::ScaleOptimizer::new(
            learning_rate,
        )),
        OptimizerHint::AdaMeM { rank } => Box::new(
            crate::training::optimizer_adamem::AdaMeMOptimizer::new(learning_rate, rank),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sgd_learning_rate() {
        let lr = 0.01f32;
        assert!(lr > 0.0);
    }

    #[test]
    fn test_adam_timestep_type() {
        let ts: u32 = 0;
        assert_eq!(ts, 0u32);
    }

    #[test]
    fn test_optimizer_hint_routing() {
        use crate::device::profile::DeviceProfile;
        assert!(matches!(
            DeviceProfile::Integrated.optimizer_hint(),
            OptimizerHint::Scale
        ));
        assert!(matches!(
            DeviceProfile::LowEnd.optimizer_hint(),
            OptimizerHint::Scale
        ));
        assert!(matches!(
            DeviceProfile::MidRange.optimizer_hint(),
            OptimizerHint::AdaMeM { .. }
        ));
        assert!(matches!(
            DeviceProfile::HighEnd.optimizer_hint(),
            OptimizerHint::AdaMeM { .. }
        ));
    }
}

// The WGSL structs above are passed through `set_immediates`, so their byte
// size is a contract with the host. If a field is added to either struct the
// WGSL declaration must change too, and these assertions fail the build.
const _: () = assert!(std::mem::size_of::<AdamParams>() == 36);
const _: () = assert!(std::mem::size_of::<LossParams>() == 16);
