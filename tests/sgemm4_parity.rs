//! The 4x4-blocked SGEMM must agree with the 2x2 kernel it replaces.
//!
//! The CPU-oracle gate remains `gpu_train_parity`; this test isolates the
//! kernel so a shape or edge regression is named directly. Reduction order
//! differs between the two kernels, so the comparison is numeric (1e-4
//! absolute on values of order one) rather than bitwise.

use std::sync::Arc;

use ferrisres::compute::kernels::sgemm::SgemmOp;
use ferrisres::compute::kernels::sgemm4::Sgemm4Op;
use ferrisres::compute::pipeline::WgpuCompute;
use ferrisres::compute::GpuBuffer;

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

fn values(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

fn buf(device: &wgpu::Device, queue: &wgpu::Queue, data: &[f32]) -> GpuBuffer {
    GpuBuffer::new_device_local(
        device,
        queue,
        bytemuck::cast_slice(data),
        Some("sgemm4_test"),
    )
    .expect("buffer")
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, b: &GpuBuffer, len: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; len * 4];
    b.read(device, queue, &mut bytes).expect("read");
    bytemuck::cast_slice(&bytes).to_vec()
}

fn run_case(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    old: &SgemmOp,
    new: &Sgemm4Op,
    m: u32,
    k: u32,
    n: u32,
    product: &str,
) {
    let a = values((m * k) as usize, 7 + m);
    let b = values((k * n) as usize, 11 + n);
    let init = values((m * n) as usize, 13 + k);
    let a_g = buf(device, queue, &a);
    let b_g = buf(device, queue, &b);
    let old_c = buf(device, queue, &init);
    let new_c = buf(device, queue, &init);

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sgemm4_parity_old"),
    });
    match product {
        "nn" => old
            .dispatch_nn(&mut enc, &a_g, &b_g, &old_c, m, k, n)
            .unwrap(),
        "nt" => old
            .dispatch_nt(&mut enc, &a_g, &b_g, &old_c, m, k, n)
            .unwrap(),
        "tn" => old
            .dispatch_tn(&mut enc, &a_g, &b_g, &old_c, m, k, n)
            .unwrap(),
        _ => unreachable!(),
    }
    queue.submit(std::iter::once(enc.finish()));

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sgemm4_parity_new"),
    });
    match product {
        "nn" => new
            .dispatch_nn(&mut enc, &a_g, &b_g, &new_c, m, k, n)
            .unwrap(),
        "nt" => new
            .dispatch_nt(&mut enc, &a_g, &b_g, &new_c, m, k, n)
            .unwrap(),
        "tn" => new
            .dispatch_tn(&mut enc, &a_g, &b_g, &new_c, m, k, n)
            .unwrap(),
        _ => unreachable!(),
    }
    queue.submit(std::iter::once(enc.finish()));
    device.poll(wgpu::PollType::wait_indefinitely()).ok();

    let len = (m * n) as usize;
    let want = read(device, queue, &old_c, len);
    let got = read(device, queue, &new_c, len);
    let mut worst = 0.0f32;
    let mut at = 0usize;
    for (i, (x, y)) in want.iter().zip(got.iter()).enumerate() {
        let d = (x - y).abs();
        if d > worst {
            worst = d;
            at = i;
        }
    }
    assert!(
        worst < 1e-4,
        "{product} {m}x{k}x{n}: max_abs={worst:e} at {at} old={} new={}",
        want[at],
        got[at]
    );
}

#[test]
fn blocked_sgemm_matches_the_existing_kernel() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let old = SgemmOp::new(&device, &queue).expect("old sgemm");
    let new = Sgemm4Op::new(&device, &queue).expect("new sgemm");
    for (m, k, n) in [(128, 64, 96), (37, 19, 70), (256, 128, 257), (64, 64, 64)] {
        for product in ["nn", "nt", "tn"] {
            run_case(&device, &queue, &old, &new, m, k, n, product);
        }
    }
}
