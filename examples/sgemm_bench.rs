//! Deterministic f32 SGEMM microbenchmark for the training shapes.
//!
//! Times the three products the trainer issues — NN (forward), NT (dA and the
//! tied head) and TN (dW) — on the shapes the 111M model produces at seq 4096,
//! reports GFLOP/s, and checks each candidate against the current kernel and a
//! CPU oracle on a small shape.
//!
//! ```text
//! cargo run --release --example sgemm_bench
//! SGEMM_BENCH_REPS=5 SGEMM_BENCH_CONFIGS=baseline,tuned_r8c8k32 cargo run --release --example sgemm_bench
//! ```
//!
//! Overrides:
//! * `SGEMM_BENCH_REPS`  — measured dispatches per case (default: sized to ~20 GFLOP).
//! * `SGEMM_BENCH_CONFIGS` — comma-separated `baseline` and/or tuned labels.
//! * `SGEMM_BENCH_SKIP_VERIFY=1` — skip the training-shape readback comparison.
//! * `SGEMM_BENCH_HEAD=0` — leave out the 32768-wide head products (the slow ones).

use std::sync::Arc;
use std::time::Instant;

use ferrisres::compute::kernels::sgemm::SgemmOp;
use ferrisres::compute::kernels::sgemm4::Sgemm4Op;
use ferrisres::compute::kernels::sgemm_tuned::{SgemmTunedOp, CANDIDATES};
use ferrisres::compute::pipeline::WgpuCompute;
use ferrisres::compute::GpuBuffer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Product {
    Nn,
    /// NT with the accumulator flag, i.e. the dA shape.
    NtAccum,
    /// NT overwriting, i.e. the tied head.
    NtHead,
    Tn,
}

impl Product {
    fn name(self) -> &'static str {
        match self {
            Product::Nn => "nn",
            Product::NtAccum => "nt_accum",
            Product::NtHead => "nt_head",
            Product::Tn => "tn",
        }
    }

    fn accumulate(self) -> bool {
        matches!(self, Product::NtAccum | Product::Tn)
    }
}

enum Kernel {
    Sgemm2(SgemmOp),
    Sgemm4(Sgemm4Op),
    Tuned(SgemmTunedOp),
}

impl Kernel {
    fn label(&self) -> String {
        match self {
            Kernel::Sgemm2(_) => "sgemm2x2".to_string(),
            Kernel::Sgemm4(_) => "sgemm4".to_string(),
            Kernel::Tuned(op) => format!("tuned_{}", op.config().label()),
        }
    }

    fn dispatch(
        &self,
        enc: &mut wgpu::CommandEncoder,
        product: Product,
        a: &GpuBuffer,
        b: &GpuBuffer,
        c: &GpuBuffer,
        m: u32,
        k: u32,
        n: u32,
    ) {
        let result = match (self, product) {
            (Kernel::Sgemm2(op), Product::Nn) => op.dispatch_nn(enc, a, b, c, m, k, n),
            (Kernel::Sgemm2(op), Product::Tn) => op.dispatch_tn(enc, a, b, c, m, k, n),
            (Kernel::Sgemm2(op), _) => op.dispatch_nt(enc, a, b, c, m, k, n),
            (Kernel::Sgemm4(op), Product::Nn) => op.dispatch_nn(enc, a, b, c, m, k, n),
            (Kernel::Sgemm4(op), Product::Tn) => op.dispatch_tn(enc, a, b, c, m, k, n),
            (Kernel::Sgemm4(op), Product::NtHead) => {
                op.dispatch_nt_overwrite(enc, a, b, c, m, k, n)
            }
            (Kernel::Sgemm4(op), _) => op.dispatch_nt(enc, a, b, c, m, k, n),
            (Kernel::Tuned(op), Product::Nn) => op.dispatch_nn(enc, a, b, c, m, k, n),
            (Kernel::Tuned(op), Product::Tn) => op.dispatch_tn(enc, a, b, c, m, k, n),
            (Kernel::Tuned(op), Product::NtHead) => op.dispatch_nt_overwrite(enc, a, b, c, m, k, n),
            (Kernel::Tuned(op), _) => op.dispatch_nt(enc, a, b, c, m, k, n),
        };
        result.expect("sgemm dispatch");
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
        Some("sgemm_bench"),
    )
    .expect("buffer")
}

fn zeros(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>, len: usize) -> GpuBuffer {
    GpuBuffer::zeros(device, queue, len * 4, Some("sgemm_bench_out")).expect("buffer")
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, b: &GpuBuffer, len: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; len * 4];
    b.read(device, queue, &mut bytes).expect("read");
    bytemuck::cast_slice(&bytes).to_vec()
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = f64::from(*x) - f64::from(*y);
        num += d * d;
        den += f64::from(*y) * f64::from(*y);
    }
    (num / den.max(1e-30)).sqrt()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn out_len(product: Product, m: u32, k: u32, n: u32) -> usize {
    match product {
        Product::Tn => (k * n) as usize,
        _ => (m * n) as usize,
    }
}

fn cpu_oracle(product: Product, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    // f64 accumulation, so the comparison measures the kernel rather than the
    // oracle's rounding.
    if product == Product::Tn {
        let mut out = vec![0.0f32; k * n];
        for r in 0..k {
            for col in 0..n {
                let mut acc = 0.0f64;
                for mm in 0..m {
                    acc += f64::from(a[mm * k + r]) * f64::from(b[mm * n + col]);
                }
                out[r * n + col] = acc as f32;
            }
        }
        return out;
    }
    let transposed = matches!(product, Product::NtAccum | Product::NtHead);
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f64;
            for r in 0..k {
                let (x, y) = if transposed {
                    (a[row * k + r], b[col * k + r])
                } else {
                    (a[row * k + r], b[r * n + col])
                };
                acc += f64::from(x) * f64::from(y);
            }
            out[row * n + col] = acc as f32;
        }
    }
    out
}

fn main() {
    let reps_override: Option<u32> = std::env::var("SGEMM_BENCH_REPS")
        .ok()
        .and_then(|v| v.parse().ok());
    let skip_verify = std::env::var("SGEMM_BENCH_SKIP_VERIFY").is_ok_and(|v| v != "0");
    let include_head = std::env::var("SGEMM_BENCH_HEAD")
        .map(|v| v != "0")
        .unwrap_or(true);
    let configs = std::env::var("SGEMM_BENCH_CONFIGS").unwrap_or_else(|_| {
        "baseline,".to_string()
            + &CANDIDATES
                .iter()
                .map(|c| format!("tuned_{}", c.label()))
                .collect::<Vec<_>>()
                .join(",")
    });
    let configs: Vec<&str> = configs
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    let compute = pollster::block_on(WgpuCompute::new()).expect("GPU device");
    let device = Arc::new(compute.device().clone());
    let queue = Arc::new(compute.queue().clone());
    let info = compute.adapter_info();
    let limits = device.limits();
    println!(
        "adapter: {} backend={:?} features={:?}",
        info.name,
        info.backend,
        device.features()
    );
    println!(
        "limits: max_compute_workgroup_storage_size={} max_storage_buffer_binding_size={} max_buffer_size={} max_compute_invocations_per_workgroup={} max_compute_workgroup_size_x={} max_compute_workgroup_size_y={}",
        limits.max_compute_workgroup_storage_size,
        limits.max_storage_buffer_binding_size,
        limits.max_buffer_size,
        limits.max_compute_invocations_per_workgroup,
        limits.max_compute_workgroup_size_x,
        limits.max_compute_workgroup_size_y,
    );

    let mut kernels: Vec<Kernel> = Vec::new();
    if configs.iter().any(|c| *c == "baseline") {
        kernels.push(Kernel::Sgemm2(SgemmOp::new(&device, &queue).expect("2x2")));
        kernels.push(Kernel::Sgemm4(Sgemm4Op::new(&device, &queue).expect("4x4")));
    }
    for cfg in CANDIDATES {
        let label = format!("tuned_{}", cfg.label());
        if !configs.iter().any(|c| *c == label) {
            continue;
        }
        if cfg.workgroup_bytes() > u64::from(limits.max_compute_workgroup_storage_size) {
            println!(
                "skip {label}: needs {} bytes of workgroup storage, limit {}",
                cfg.workgroup_bytes(),
                limits.max_compute_workgroup_storage_size
            );
            continue;
        }
        match SgemmTunedOp::new(&device, &queue, *cfg) {
            Ok(op) => kernels.push(Kernel::Tuned(op)),
            Err(error) => println!("skip {label}: {error}"),
        }
    }
    println!(
        "kernels: {}",
        kernels
            .iter()
            .map(Kernel::label)
            .collect::<Vec<_>>()
            .join(",")
    );

    // CPU oracle on a small shape: proves the candidates are arithmetic, not
    // just mutually consistent.
    {
        let (m, k, n) = (48u32, 64u32, 40u32);
        let a = values((m * k) as usize, 101);
        let b = values((k * n) as usize, 202);
        let a_g = buf(&device, &queue, &a);
        let b_g = buf(&device, &queue, &b);
        for product in [Product::Nn, Product::NtAccum, Product::Tn] {
            let want = cpu_oracle(product, &a, &b, m as usize, k as usize, n as usize);
            for kernel in &kernels {
                let c_g = zeros(&device, &queue, out_len(product, m, k, n));
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sgemm_bench_cpu"),
                });
                kernel.dispatch(&mut enc, product, &a_g, &b_g, &c_g, m, k, n);
                queue.submit(std::iter::once(enc.finish()));
                device.poll(wgpu::PollType::wait_indefinitely()).ok();
                let got = read(&device, &queue, &c_g, out_len(product, m, k, n));
                println!(
                    "VERIFY_CPU kernel={} product={} shape={}x{}x{} rel_l2={:.3e} max_abs={:.3e}",
                    kernel.label(),
                    product.name(),
                    m,
                    k,
                    n,
                    rel_l2(&got, &want),
                    max_abs(&got, &want)
                );
                if max_abs(&got, &want) > 1e-3 {
                    println!(
                        "  first got={:?} want={:?}",
                        &got[..8.min(got.len())],
                        &want[..8.min(want.len())]
                    );
                }
            }
        }
    }

    let mut shapes: Vec<(u32, u32, u32, &'static [Product])> = vec![
        (
            4096,
            768,
            768,
            &[Product::Nn, Product::NtAccum, Product::Tn],
        ),
        (
            4096,
            768,
            2048,
            &[Product::Nn, Product::NtAccum, Product::Tn],
        ),
        (
            4096,
            2048,
            768,
            &[Product::Nn, Product::NtAccum, Product::Tn],
        ),
        // The backward head forms: dh is NN over the vocabulary reduction and
        // dembed is TN over the same reduction. Both are the same 206 GFLOP as
        // the forward head and dominate the backward pass. The forward head
        // itself is the `nt_head` entry below.
        (
            4096,
            32768,
            768,
            &[Product::Nn, Product::NtAccum, Product::Tn],
        ),
    ];
    if include_head {
        shapes.push((
            4096,
            768,
            32768,
            &[Product::NtHead, Product::Nn, Product::Tn],
        ));
    }

    for (m, k, n, products) in shapes.iter().copied() {
        let a = values((m as usize) * (k as usize), 7 + m);
        // NN/NT read B as [K,N]; TN reads the same buffer as [M,N]. Size it for
        // the larger interpretation so no product reads past the binding.
        let b_len = (k as usize * n as usize).max(m as usize * n as usize);
        let b = values(b_len, 11 + n);
        let a_g = buf(&device, &queue, &a);
        let b_g = buf(&device, &queue, &b);
        for product in products {
            let flops = 2.0 * f64::from(m) * f64::from(k) * f64::from(n);
            let reps =
                reps_override.unwrap_or_else(|| (20e9 / flops).round().clamp(1.0, 8.0) as u32);
            // Reference output: current production kernel for the form.
            let reference = if skip_verify {
                None
            } else {
                let c_g = zeros(&device, &queue, out_len(*product, m, k, n));
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sgemm_bench_ref"),
                });
                if let Some(kernel) = kernels.iter().find(|km| matches!(km, Kernel::Sgemm4(_))) {
                    // One contribution into a zeroed buffer, the same initial
                    // state a fresh gradient has.
                    kernel.dispatch(&mut enc, *product, &a_g, &b_g, &c_g, m, k, n);
                    queue.submit(std::iter::once(enc.finish()));
                    device.poll(wgpu::PollType::wait_indefinitely()).ok();
                    Some(read(&device, &queue, &c_g, out_len(*product, m, k, n)))
                } else {
                    None
                }
            };

            for kernel in &kernels {
                let c_g = zeros(&device, &queue, out_len(*product, m, k, n));
                // Warm-up outside the timed encoder.
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sgemm_bench_warmup"),
                });
                kernel.dispatch(&mut enc, *product, &a_g, &b_g, &c_g, m, k, n);
                queue.submit(std::iter::once(enc.finish()));
                device.poll(wgpu::PollType::wait_indefinitely()).ok();

                // One submission per repetition. Dispatches in one compute pass
                // have no barrier between them and can overlap, which inflates
                // a small GEMM's apparent GFLOP/s by the repetition count.
                // Queue submissions execute in order, so this measures the
                // serial GPU cost.
                let start = Instant::now();
                for _ in 0..reps {
                    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("sgemm_bench_timed"),
                    });
                    kernel.dispatch(&mut enc, *product, &a_g, &b_g, &c_g, m, k, n);
                    queue.submit(std::iter::once(enc.finish()));
                }
                device.poll(wgpu::PollType::wait_indefinitely()).ok();
                let seconds = start.elapsed().as_secs_f64();
                let ms = seconds * 1e3 / f64::from(reps);
                let gflops = flops / 1e9 / (seconds / f64::from(reps));
                println!(
                    "RESULT kernel={} product={} shape={}x{}x{} reps={} ms={:.3} gflops={:.2}",
                    kernel.label(),
                    product.name(),
                    m,
                    k,
                    n,
                    reps,
                    ms,
                    gflops
                );

                if let (Some(want), false) = (&reference, skip_verify) {
                    let got = read(&device, &queue, &c_g, out_len(*product, m, k, n));
                    // Timed accumulate forms ran `reps` times over the same
                    // buffer; verifying a single contribution needs a fresh
                    // dispatch. Redo it into a zeroed buffer.
                    let got = if product.accumulate() {
                        let fresh = zeros(&device, &queue, out_len(*product, m, k, n));
                        let mut enc =
                            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("sgemm_bench_verify"),
                            });
                        kernel.dispatch(&mut enc, *product, &a_g, &b_g, &fresh, m, k, n);
                        queue.submit(std::iter::once(enc.finish()));
                        device.poll(wgpu::PollType::wait_indefinitely()).ok();
                        read(&device, &queue, &fresh, out_len(*product, m, k, n))
                    } else {
                        got
                    };
                    println!(
                        "VERIFY kernel={} product={} shape={}x{}x{} rel_l2={:.3e} max_abs={:.3e}",
                        kernel.label(),
                        product.name(),
                        m,
                        k,
                        n,
                        rel_l2(&got, want),
                        max_abs(&got, want)
                    );
                }
            }
        }
    }
}
