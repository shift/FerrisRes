//! The generated SGEMM kernels must agree numerically with the current path.
//!
//! The tuned kernels reduce over the same ascending reduction index as
//! `sgemm4`, so the products should agree to rounding, not just loosely. The
//! comparison is max-abs on the training shapes for NN, NT and TN.

use std::sync::Arc;

use ferrisres::compute::kernels::sgemm4::Sgemm4Op;
use ferrisres::compute::kernels::sgemm_tuned::{SgemmTunedOp, CANDIDATES};
use ferrisres::compute::pipeline::WgpuCompute;
use ferrisres::compute::GpuBuffer;

type Dispatch<'a> = dyn Fn(&mut wgpu::CommandEncoder, &GpuBuffer, &GpuBuffer, &GpuBuffer) + 'a;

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

fn buf(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>, data: &[f32]) -> GpuBuffer {
    GpuBuffer::new_device_local(
        device,
        queue,
        bytemuck::cast_slice(data),
        Some("sgemm_tuned"),
    )
    .expect("buffer")
}

fn zeros(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>, len: usize) -> GpuBuffer {
    GpuBuffer::zeros(device, queue, len * 4, Some("sgemm_tuned_out")).expect("buffer")
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, b: &GpuBuffer, len: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; len * 4];
    b.read(device, queue, &mut bytes).expect("read");
    bytemuck::cast_slice(&bytes).to_vec()
}

/// One dispatch of each kernel into a zeroed buffer, then compare.
fn compare(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    old: &Dispatch<'_>,
    new: &Dispatch<'_>,
    a_g: &GpuBuffer,
    b_g: &GpuBuffer,
    out_len: usize,
    what: &str,
) {
    let old_c = zeros(device, queue, out_len);
    let new_c = zeros(device, queue, out_len);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    old(&mut enc, a_g, b_g, &old_c);
    queue.submit(std::iter::once(enc.finish()));
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    new(&mut enc, a_g, b_g, &new_c);
    queue.submit(std::iter::once(enc.finish()));
    device.poll(wgpu::PollType::wait_indefinitely()).ok();

    let want = read(device, queue, &old_c, out_len);
    let got = read(device, queue, &new_c, out_len);
    let mut worst = 0.0f32;
    for (x, y) in want.iter().zip(got.iter()) {
        worst = worst.max((x - y).abs());
    }
    eprintln!("{what}: max_abs={worst:.3e}");
    assert!(worst < 1e-3, "{what}: max_abs {worst:.3e}");
}

#[test]
#[ignore = "needs a Vulkan/WGPU device"]
fn tuned_sgemm_matches_the_current_training_kernel() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let old = Sgemm4Op::new(&device, &queue).expect("current sgemm");
    for cfg in CANDIDATES {
        if cfg.workgroup_bytes() > u64::from(device.limits().max_compute_workgroup_storage_size) {
            eprintln!("skip {}: workgroup storage", cfg.label());
            continue;
        }
        let new = SgemmTunedOp::new(&device, &queue, *cfg).expect("tuned sgemm");
        for (m, k, n) in [
            (4096u32, 768u32, 768u32),
            (4096, 768, 2048),
            (4096, 2048, 768),
            (64, 64, 64),
            (37, 19, 70),
        ] {
            let a = values((m * k) as usize, 7 + m);
            let b = values((k * n) as usize, 11 + n);
            let a_g = buf(&device, &queue, &a);
            let b_g = buf(&device, &queue, &b);
            let what_nn = format!("{} nn {m}x{k}x{n}", cfg.label());
            compare(
                &device,
                &queue,
                &|e, a, b, c| old.dispatch_nn(e, a, b, c, m, k, n).unwrap(),
                &|e, a, b, c| new.dispatch_nn(e, a, b, c, m, k, n).unwrap(),
                &a_g,
                &b_g,
                (m * n) as usize,
                &what_nn,
            );
            let what_nt = format!("{} nt {m}x{k}x{n}", cfg.label());
            compare(
                &device,
                &queue,
                &|e, a, b, c| old.dispatch_nt(e, a, b, c, m, k, n).unwrap(),
                &|e, a, b, c| new.dispatch_nt(e, a, b, c, m, k, n).unwrap(),
                &a_g,
                &b_g,
                (m * n) as usize,
                &what_nt,
            );
            let what_tn = format!("{} tn {m}x{k}x{n}", cfg.label());
            compare(
                &device,
                &queue,
                &|e, a, b, c| old.dispatch_tn(e, a, b, c, m, k, n).unwrap(),
                &|e, a, b, c| new.dispatch_tn(e, a, b, c, m, k, n).unwrap(),
                &a_g,
                &b_g,
                (k * n) as usize,
                &what_tn,
            );
        }
    }
}
