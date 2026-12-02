//! The 8k-context rmsnorm dispatch regression.
//!
//! `rmsnorm_no_scale_fwd`/`_bwd` dispatch one workgroup per row. The per-head
//! V norm at seq 8192 with 12 KV heads is 98,304 rows, over WebGPU's 65,535
//! per-dimension cap, and panicked before the fix. This test runs both
//! directions at exactly that row count and compares a sample of rows against
//! the CPU reference.
//!
//! Like `gpu_train_grid_limit.rs` it prints `skipped: no adapter` on a host
//! without one instead of passing silently.

use std::sync::Arc;

use ferrisres::autodiff::gpu_ops::TrainOps;
use ferrisres::compute::pipeline::WgpuCompute;
use ferrisres::compute::GpuBuffer;

const ROWS: usize = 8192 * 12;
const DIM: usize = 64;
const EPS: f32 = 1e-6;

fn setup() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    match pollster::block_on(WgpuCompute::new()) {
        Ok(compute) => Some((
            Arc::new(compute.device().clone()),
            Arc::new(compute.queue().clone()),
        )),
        Err(e) => {
            eprintln!("skipped: no adapter ({e})");
            None
        }
    }
}

fn buf(device: &wgpu::Device, queue: &wgpu::Queue, data: &[f32]) -> GpuBuffer {
    GpuBuffer::new_device_local(
        device,
        queue,
        bytemuck::cast_slice(data),
        Some("rmsnorm_test"),
    )
    .expect("buffer")
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, b: &GpuBuffer, len: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; len * 4];
    b.read(device, queue, &mut bytes).expect("read");
    bytemuck::cast_slice(&bytes).to_vec()
}

/// Deterministic values in `[-1, 1)`.
fn values(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

fn ref_forward(x: &[f32], row: usize) -> Vec<f32> {
    let start = row * DIM;
    let xs = &x[start..start + DIM];
    let inv = (xs.iter().map(|v| v * v).sum::<f32>() / DIM as f32 + EPS)
        .sqrt()
        .recip();
    xs.iter().map(|v| v * inv).collect()
}

/// Reverse-mode gradient of `y = x / rms(x)` for `dy`, matching the shader.
fn ref_backward(x: &[f32], dy: &[f32], row: usize) -> Vec<f32> {
    let start = row * DIM;
    let xs = &x[start..start + DIM];
    let dys = &dy[start..start + DIM];
    let inv = (xs.iter().map(|v| v * v).sum::<f32>() / DIM as f32 + EPS)
        .sqrt()
        .recip();
    let dot: f32 = xs.iter().zip(dys).map(|(v, d)| v * d).sum();
    let c = inv * inv * inv * dot / DIM as f32;
    dys.iter().zip(xs).map(|(d, v)| inv * d - c * v).collect()
}

#[test]
fn rmsnorm_at_the_8k_row_count_matches_the_cpu_reference() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let ops = TrainOps::new(Arc::clone(&device), Arc::clone(&queue));
    let x = values(ROWS * DIM, 7);
    let dy = values(ROWS * DIM, 11);

    let x_gpu = buf(&device, &queue, &x);
    let dy_gpu = buf(&device, &queue, &dy);
    let y_gpu = buf(&device, &queue, &vec![0.0; ROWS * DIM]);
    let dx_gpu = buf(&device, &queue, &vec![0.0; ROWS * DIM]);

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("rmsnorm_2d"),
    });
    ops.rmsnorm_forward(&mut enc, &x_gpu, &y_gpu, ROWS as u32, DIM as u32, EPS)
        .expect("forward dispatch");
    ops.rmsnorm_backward(
        &mut enc,
        &dy_gpu,
        &x_gpu,
        &dx_gpu,
        ROWS as u32,
        DIM as u32,
        EPS,
    )
    .expect("backward dispatch");
    queue.submit(std::iter::once(enc.finish()));
    device.poll(wgpu::PollType::wait_indefinitely()).ok();
    let error = pollster::block_on(scope.pop());
    assert!(error.is_none(), "dispatch failed validation: {error:?}");

    let y = read(&device, &queue, &y_gpu, ROWS * DIM);
    let dx = read(&device, &queue, &dx_gpu, ROWS * DIM);
    // First, middle (second grid row) and last cover both dispatch dimensions.
    for row in [0usize, 65_535, ROWS - 1] {
        let expected_y = ref_forward(&x, row);
        let expected_dx = ref_backward(&x, &dy, row);
        for i in 0..DIM {
            let got = y[row * DIM + i];
            assert!(
                (got - expected_y[i]).abs() < 1e-4,
                "forward row {row} col {i}: {got} vs {}",
                expected_y[i]
            );
            let got = dx[row * DIM + i];
            assert!(
                (got - expected_dx[i]).abs() < 1e-4,
                "backward row {row} col {i}: {got} vs {}",
                expected_dx[i]
            );
        }
    }
}
