//! The device ternary quantiser must agree with the host path elementwise.
//!
//! `refresh_forward_weights_timed(.., device_quantise = true)` replaces the
//! host readback/quantise/upload with `TernaryQuantiseOp`. Both paths define
//! the weights the model trains through, so a difference is a silent change of
//! model, not a performance detail.
//!
//! Skips loudly when no adapter is present, like `gpu_train_grid_limit.rs`.

use std::sync::Arc;

use ferrisres::compute::kernels::ternary_quantise::TernaryQuantiseOp;
use ferrisres::compute::pipeline::WgpuCompute;
use ferrisres::compute::GpuBuffer;
use ferrisres::training::ternary::{ScaleRule, TernaryConfig, TernaryTensor};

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
        Some("quantise_test"),
    )
    .expect("buffer")
}

fn read_u32(device: &wgpu::Device, queue: &wgpu::Queue, b: &GpuBuffer, len: usize) -> Vec<u32> {
    let mut bytes = vec![0u8; len * 4];
    b.read(device, queue, &mut bytes).expect("read");
    bytemuck::cast_slice(&bytes).to_vec()
}

fn read_f32(device: &wgpu::Device, queue: &wgpu::Queue, b: &GpuBuffer, len: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; len * 4];
    b.read(device, queue, &mut bytes).expect("read");
    bytemuck::cast_slice(&bytes).to_vec()
}

/// Deterministic values in `[-2, 2)` with a few exact ties and a non-finite.
fn values(n: usize) -> Vec<f32> {
    let mut state = 0x1234_5678u32;
    let mut out: Vec<f32> = (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0
        })
        .collect();
    if n >= 8 {
        // A group of 63 x 1.0 and one 0.5 has abs-mean scale exactly 1.0, so
        // 0.5 is a rounding tie: Rust rounds away from zero, WGSL round()
        // would round to even. -0.5 is the negative tie.
        for v in &mut out[..63] {
            *v = 1.0;
        }
        out[63 % n] = -0.5;
    }
    if n > 130 {
        out[130] = f32::NAN;
        out[131] = f32::INFINITY;
    }
    out
}

fn check(group_size: usize, rule: ScaleRule, n: usize) {
    let Some((device, queue)) = setup() else {
        return;
    };
    let op = TernaryQuantiseOp::new(&device, &queue).expect("quantiser");
    let master = values(n);
    let config = TernaryConfig {
        group_size,
        scale_rule: rule,
    };
    let host = TernaryTensor::quantise(&master, config).dequantise();
    let host_zeros = TernaryTensor::quantise(&master, config)
        .values
        .iter()
        .filter(|&&v| v == 0)
        .count() as u32;

    let master_gpu = buf(&device, &queue, &master);
    let forward_gpu = buf(&device, &queue, &vec![7.0f32; n]);
    let zeros = GpuBuffer::zeros(
        &device,
        &queue,
        std::mem::size_of::<u32>(),
        Some("quantise_zeros"),
    )
    .expect("zeros");

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("quantise_parity"),
    });
    op.dispatch(
        &mut enc,
        &master_gpu,
        &forward_gpu,
        &zeros,
        n as u32,
        group_size as u32,
        rule == ScaleRule::MaxAbs,
        0,
    )
    .expect("dispatch");
    queue.submit(std::iter::once(enc.finish()));
    device.poll(wgpu::PollType::wait_indefinitely()).ok();

    let got = read_f32(&device, &queue, &forward_gpu, n);
    for (i, (a, b)) in host.iter().zip(got.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "group_size {group_size} rule {rule:?} index {i}: host {a} device {b}"
        );
    }
    let got_zeros = read_u32(&device, &queue, &zeros, 1)[0];
    assert_eq!(
        got_zeros, host_zeros,
        "group_size {group_size} rule {rule:?}: zero count differs"
    );
}

#[test]
fn device_and_host_quantise_agree_elementwise() {
    for group_size in [64usize, 128] {
        for rule in [ScaleRule::AbsMean, ScaleRule::MaxAbs] {
            check(group_size, rule, 64 * 5 + 3);
            check(group_size, rule, 1000);
        }
    }
}
