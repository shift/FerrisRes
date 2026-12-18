use crate::compute::kernels::elementwise::ElementWiseOp;
use crate::compute::kernels::matmul::MatMulOp;
use crate::compute::GpuBuffer;
use crate::error::Result;
use std::sync::Arc;
use wgpu::{Device, Queue};

pub struct Linear {
    weight: GpuBuffer,
    bias: Option<GpuBuffer>,
    in_features: usize,
    out_features: usize,
    matmul_op: MatMulOp,
    elementwise_op: ElementWiseOp,
}

impl Linear {
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        in_features: usize,
        out_features: usize,
        use_bias: bool,
    ) -> Result<Self> {
        tracing::info!(
            "Creating Linear layer: in_features={} out_features={} use_bias={}",
            in_features,
            out_features,
            use_bias
        );

        let weight_bytes = out_features * in_features * std::mem::size_of::<f32>();
        let weight = GpuBuffer::zeros(&device, &queue, weight_bytes, Some("Linear Weight"))?;

        let bias = if use_bias {
            let bias_bytes = out_features * std::mem::size_of::<f32>();
            Some(GpuBuffer::zeros(
                &device,
                &queue,
                bias_bytes,
                Some("Linear Bias"),
            )?)
        } else {
            None
        };

        let matmul_op = MatMulOp::new(&device, &queue);
        let elementwise_op = ElementWiseOp::new(&device, &queue);

        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
            matmul_op,
            elementwise_op,
        })
    }

    /// Create a Linear that shares `other`'s weight allocation (Grouped-Tied
    /// Attention). Both views refer to the same GPU buffer, so uploading
    /// weights through either one updates the shared weights.
    pub fn from_shared_weight(
        other: &Linear,
        device: Arc<Device>,
        queue: Arc<Queue>,
        use_bias: bool,
    ) -> Result<Self> {
        let bias = if use_bias {
            Some(GpuBuffer::zeros(
                &device,
                &queue,
                other.out_features * std::mem::size_of::<f32>(),
                Some("Linear Shared Bias"),
            )?)
        } else {
            None
        };
        Ok(Self {
            weight: other.weight.clone(),
            bias,
            in_features: other.in_features,
            out_features: other.out_features,
            matmul_op: MatMulOp::new(&device, &queue),
            elementwise_op: ElementWiseOp::new(&device, &queue),
        })
    }

    pub fn forward(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        input: &GpuBuffer,
        output: &GpuBuffer,
        batch_size: u32,
    ) -> Result<()> {
        let m = batch_size;
        let k = self.in_features as u32;
        let n = self.out_features as u32;

        tracing::debug!(
            "Linear::forward batch_size={} in_features={} out_features={}",
            m,
            k,
            n
        );

        self.matmul_op
            .dispatch(encoder, input, &self.weight, output, m, k, n)?;

        if let Some(ref bias) = self.bias {
            let numel = m * n;
            self.elementwise_op
                .dispatch_add_with_stride(encoder, output, bias, output, numel, n)?;
        }

        Ok(())
    }

    /// Project input directly into a sub-region of a larger buffer.
    ///
    /// This writes the matmul result at `byte_offset` within `target_buffer`,
    /// sized to `row_bytes`. Used to write K/V projections directly into the
    /// KV cache without a separate copy_buffer_to_buffer.
    ///
    /// Note: bias addition is not supported in this path (bias is rarely
    /// used on Q/K/V projections in modern transformers).
    pub fn forward_into_offset(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        input: &GpuBuffer,
        target_buffer: &wgpu::Buffer,
        byte_offset: u64,
        row_bytes: u64,
        batch_size: u32,
    ) -> Result<()> {
        let m = batch_size;
        let k = self.in_features as u32;
        let n = self.out_features as u32;

        self.matmul_op.dispatch_at_output_offset(
            encoder,
            input,
            &self.weight,
            target_buffer,
            byte_offset,
            row_bytes,
            m,
            k,
            n,
        )?;

        // Note: bias not applied in offset path — Q/K/V typically have no bias
        Ok(())
    }

    pub fn weight(&self) -> &GpuBuffer {
        &self.weight
    }

    /// Upload weights from a CPU slice to the GPU buffer.
    pub fn set_weight(&self, queue: &Queue, data: &[f32]) {
        let expected = self.out_features * self.in_features;
        assert_eq!(
            data.len(),
            expected,
            "set_weight: expected {} floats, got {}",
            expected,
            data.len()
        );
        let bytes = bytemuck::cast_slice(data);
        queue.write_buffer(self.weight.buffer(), 0, bytes);
    }

    pub fn bias(&self) -> Option<&GpuBuffer> {
        self.bias.as_ref()
    }

    pub fn in_features(&self) -> usize {
        self.in_features
    }

    pub fn out_features(&self) -> usize {
        self.out_features
    }
}
