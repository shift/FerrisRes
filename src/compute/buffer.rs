use crate::error::Result;
use wgpu::{util::DeviceExt, Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor};

/// Convert an f32 slice to f16 bits (little-endian word order is irrelevant
/// here; the raw `u16` pattern is what `array<f16>` storage expects).
///
/// Host-side helper for the Stage 4 opt-in f16 attention path: the graph stays
/// f32, and dispatch methods convert q/k/v/out at the kernel boundary with
/// this and [`f16_bytes_to_f32`].
pub fn f32_to_f16_bytes(values: &[f32]) -> Vec<u16> {
    values
        .iter()
        .map(|v| half::f16::from_f32(*v).to_bits())
        .collect()
}

/// Convert f16 bits back into f32 values.
pub fn f16_bytes_to_f32(bytes: &[u16]) -> Vec<f32> {
    bytes
        .iter()
        .map(|b| half::f16::from_bits(*b).to_f32())
        .collect()
}

pub struct GpuBuffer {
    buffer: Buffer,
    size: usize,
}

/// `wgpu::Buffer` is a cheap handle, so cloning a `GpuBuffer` yields a second
/// view of the same allocation. The GPU trainer keeps weights outside the graph
/// and adds them as parameter nodes; both views must refer to one buffer.
impl Clone for GpuBuffer {
    fn clone(&self) -> Self {
        Self {
            buffer: self.buffer.clone(),
            size: self.size,
        }
    }
}

impl GpuBuffer {
    /// Env-gated allocation trace. A T4 OOM before step 1 has no label, so an
    /// operator can set `FERRISRES_ALLOC_TRACE=1` and read the last
    /// `gpu_alloc` line to see which buffer the device refused.
    fn trace_alloc(size: usize, label: Option<&str>) {
        if matches!(
            std::env::var("FERRISRES_ALLOC_TRACE").as_deref(),
            Ok("1") | Ok("true") | Ok("TRUE")
        ) {
            tracing::info!(
                event = "gpu_alloc",
                "gpu_alloc label={} bytes={}",
                label.unwrap_or("<none>"),
                size
            );
        }
    }

    /// Create a GPU buffer with STORAGE + COPY_SRC + COPY_DST.
    /// Note: may end up in host-visible memory on some drivers.
    pub fn new(device: &wgpu::Device, size: usize, label: Option<&str>) -> Result<Self> {
        Self::trace_alloc(size, label);
        let buffer = device.create_buffer(&BufferDescriptor {
            label,
            size: size as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self { buffer, size })
    }

    /// Create a device-local buffer and upload data via staging.
    /// Uses only STORAGE usage (no COPY_DST), forcing device-local VRAM allocation.
    /// Upload goes through a temporary staging buffer + copy command.
    pub fn new_device_local(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[u8],
        label: Option<&str>,
    ) -> Result<Self> {
        let size = data.len();
        Self::trace_alloc(size, label);

        // Staging buffer: host-visible, temporary
        let staging = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: label.map(|l| format!("{}_staging", l)).as_deref(),
            contents: data,
            usage: BufferUsages::COPY_SRC,
        });

        // Destination: device-local (STORAGE + COPY_DST for the initial copy only)
        let dest = device.create_buffer(&BufferDescriptor {
            label,
            size: size as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Copy staging → device-local
        let mut enc = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("upload_device_local"),
        });
        enc.copy_buffer_to_buffer(&staging, 0, &dest, 0, size as u64);
        queue.submit(std::iter::once(enc.finish()));

        // Drop staging — freed when GPU processes the copy
        drop(staging);

        Ok(Self { buffer: dest, size })
    }

    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    pub fn zeros(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: usize,
        label: Option<&str>,
    ) -> Result<Self> {
        Self::trace_alloc(size, label);
        let buffer = device.create_buffer(&BufferDescriptor {
            label,
            size: size as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, &vec![0u8; size]);
        Ok(Self { buffer, size })
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn from_existing(buffer: wgpu::Buffer, size: usize) -> Self {
        Self { buffer, size }
    }

    /// Read buffer contents from GPU to CPU.
    /// Uses a staging buffer approach.
    pub fn read(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        output: &mut [u8],
    ) -> Result<()> {
        // Create staging buffer (host-visible, can be read after map)
        let staging = device.create_buffer(&BufferDescriptor {
            label: Some("read_staging"),
            size: self.size as u64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Copy GPU buffer → staging
        let mut enc = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("read_copy"),
        });
        enc.copy_buffer_to_buffer(&self.buffer, 0, &staging, 0, self.size as u64);
        queue.submit(std::iter::once(enc.finish()));

        // Map and read
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).ok();
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let _ = rx
            .recv()
            .map_err(|_| crate::error::FerrisResError::Device("read failed".into()))?;

        let data = slice.get_mapped_range();
        output.copy_from_slice(&data);
        drop(data);
        staging.unmap();

        Ok(())
    }
}
