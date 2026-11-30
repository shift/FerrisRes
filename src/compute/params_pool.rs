//! Reusable uniform-parameter buffers.
//!
//! Every dispatch used to call `device.create_buffer` for its 12–32 byte
//! uniform. The training graph issues several hundred dispatches per step, and
//! on the T4 that allocation showed up in the step time. This pool allocates a
//! fixed set once and hands out a distinct slot per dispatch, so no slot is
//! written twice inside one command buffer (which would make every dispatch see
//! the last value).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use wgpu::{BufferDescriptor, BufferUsages, Device, Queue};

use crate::compute::GpuBuffer;
use crate::error::Result;

pub struct ParamsPool {
    buffers: Vec<GpuBuffer>,
    next: AtomicUsize,
    queue: Arc<Queue>,
}

impl ParamsPool {
    /// `size` must cover the largest uniform struct (32 bytes is enough for
    /// every kernel in this tree); `count` must exceed the number of dispatches
    /// in one step so a slot is not reused within a command buffer.
    pub fn new(
        device: &Arc<Device>,
        queue: &Arc<Queue>,
        size: usize,
        count: usize,
    ) -> Result<Self> {
        let size = size.max(16).next_multiple_of(16);
        let mut buffers = Vec::with_capacity(count);
        for i in 0..count {
            let buffer = device.create_buffer(&BufferDescriptor {
                label: Some(&format!("params_pool_{i}")),
                size: size as u64,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            buffers.push(GpuBuffer::from_existing(buffer, size));
        }
        Ok(Self {
            buffers,
            next: AtomicUsize::new(0),
            queue: Arc::clone(queue),
        })
    }

    /// Upload `bytes` into the next slot and return a handle to bind.
    pub fn write(&self, bytes: &[u8]) -> GpuBuffer {
        let index = self.next.fetch_add(1, Ordering::Relaxed) % self.buffers.len();
        let buffer = &self.buffers[index];
        self.queue.write_buffer(buffer.buffer(), 0, bytes);
        buffer.clone()
    }
}
