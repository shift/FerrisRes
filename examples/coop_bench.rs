//! f16 cooperative-matrix GEMM prototype on the adapter's real tensor cores.
//!
//! Queries `cooperative_matrix_properties()`, enables
//! `EXPERIMENTAL_COOPERATIVE_MATRIX` with the unsafe experimental token, builds
//! the `coop_mat16x16<f16>` kernel from `coop_matmul_f16`, and times the two
//! model GEMM shapes against the f32 tiled kernel on the same device and
//! buffers. The output is `f32`; A and B are stored as `f16`.
//!
//! ```text
//! cargo run --release --example coop_bench
//! COOP_BENCH_REPS=50 cargo run --release --example coop_bench
//! ```
//!
//! If the adapter does not advertise a 16×16×16 f16-in/f32-accumulate config
//! (or the pipeline is rejected), the example prints the exact reason and
//! exits without claiming a result.

use std::sync::Arc;
use std::time::Instant;

use ferrisres::compute::kernels::coop_matmul_f16::{cpu_reference, COOP_F16_WGSL, KBLOCK, TILE};
use ferrisres::compute::kernels::sgemm4::Sgemm4Op;
use ferrisres::compute::GpuBuffer;
use half::f16;

const SHAPES: &[(u32, u32, u32)] = &[(4096, 768, 2048), (4096, 2048, 768)];

fn values(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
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

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    let halfs: Vec<f16> = values.iter().map(|v| f16::from_f32(*v)).collect();
    bytemuck::cast_slice(&halfs).to_vec()
}

fn bytes(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>, data: &[u8]) -> GpuBuffer {
    GpuBuffer::new_device_local(device, queue, data, Some("coop_bench_in")).expect("buffer")
}

fn zeros(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>, size: usize) -> GpuBuffer {
    GpuBuffer::zeros(device, queue, size, Some("coop_bench_out")).expect("buffer")
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, b: &GpuBuffer, len: usize) -> Vec<f32> {
    let mut out = vec![0u8; len * 4];
    b.read(device, queue, &mut out).expect("read");
    bytemuck::cast_slice(&out).to_vec()
}

fn main() {
    let reps: u32 = std::env::var("COOP_BENCH_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
        display: None,
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    }))
    .expect("adapter");
    let info = adapter.get_info();
    let features = adapter.features();
    println!(
        "adapter: {} backend={:?} features={:?} subgroup={}..{}",
        info.name, info.backend, features, info.subgroup_min_size, info.subgroup_max_size
    );
    println!(
        "cooperative_matrix feature advertised: {}",
        features.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
    );
    println!(
        "shader_f16 advertised: {}",
        features.contains(wgpu::Features::SHADER_F16)
    );

    let props = adapter.cooperative_matrix_properties();
    println!("cooperative_matrix_properties: {}", props.len());
    for p in &props {
        println!(
            "  m={} n={} k={} ab={:?} cr={:?} saturating={}",
            p.m_size, p.n_size, p.k_size, p.ab_type, p.cr_type, p.saturating_accumulation
        );
    }
    let supported = props.iter().any(|p| {
        p.m_size == 16
            && p.n_size == 16
            && p.k_size == 16
            && p.ab_type == wgpu::CooperativeScalarType::F16
            && p.cr_type == wgpu::CooperativeScalarType::F32
    });
    if !supported {
        println!("NO 16x16x16 f16-in/f32-accumulate cooperative matrix config; stopping");
        return;
    }
    if !features.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        || !features.contains(wgpu::Features::SHADER_F16)
    {
        println!("required features are not advertised; stopping");
        return;
    }

    let required = wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX | wgpu::Features::SHADER_F16;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("coop bench device"),
        required_features: required,
        required_limits: adapter.limits(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        // The experimental token, required because the feature is prefixed
        // EXPERIMENTAL_. wgpu 29 refuses the request without it.
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
    }))
    .expect("experimental device");
    device.on_uncaptured_error(Arc::new(|error| {
        eprintln!("WGPU ERROR: {error}");
        std::process::exit(3);
    }));
    let device = Arc::new(device);
    let queue = Arc::new(queue);

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("coop f16 shader"),
        source: wgpu::ShaderSource::Wgsl(COOP_F16_WGSL.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("coop f16 bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("coop f16 layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("coop f16 pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        cache: None,
        compilation_options: wgpu::PipelineCompilationOptions::default(),
    });
    if let Some(error) = pollster::block_on(scope.pop()) {
        println!("PIPELINE REJECTED: {error}");
        return;
    }
    println!("pipeline created");

    // CPU oracle on a tile-aligned small shape, through the same f16 rounding
    // the kernel sees.
    {
        let (m, k, n) = (64u32, 32u32, 64u32);
        let a = values((m * k) as usize, 11);
        let b = values((k * n) as usize, 22);
        let a16: Vec<f32> = a.iter().map(|v| f16::from_f32(*v).to_f32()).collect();
        let b16: Vec<f32> = b.iter().map(|v| f16::from_f32(*v).to_f32()).collect();
        let want = cpu_reference(&a16, &b16, m as usize, k as usize, n as usize);
        let a_g = bytes(&device, &queue, &f16_bytes(&a));
        let b_g = bytes(&device, &queue, &f16_bytes(&b));
        let c_g = zeros(&device, &queue, (m * n * 4) as usize);
        run(
            &device, &queue, &pipeline, &layout, &a_g, &b_g, &c_g, m, k, n, 1,
        );
        let got = read(&device, &queue, &c_g, (m * n) as usize);
        println!(
            "VERIFY_CPU coop_m16n16k16 f16 shape={m}x{k}x{n} rel_l2={:.3e} max_abs={:.3e}",
            rel_l2(&got, &want),
            max_abs(&got, &want)
        );
    }

    let f32_kernel = Sgemm4Op::new(&device, &queue).expect("f32 fallback kernel");

    for &(m, k, n) in SHAPES {
        if m % TILE != 0 || n % TILE != 0 || k % KBLOCK != 0 {
            println!("skip {m}x{k}x{n}: prototype needs M,N % 64 and K % 32");
            continue;
        }
        let flops = 2.0 * f64::from(m) * f64::from(k) * f64::from(n);
        let a = values((m as usize) * (k as usize), 3 + m);
        let b = values((k as usize) * (n as usize), 5 + n);

        // f16 inputs, f32 output.
        let a16_g = bytes(&device, &queue, &f16_bytes(&a));
        let b16_g = bytes(&device, &queue, &f16_bytes(&b));
        let c_g = zeros(&device, &queue, (m as usize) * (n as usize) * 4);
        // f32 reference path on the same device.
        let a32_g = bytes(
            &device,
            &queue,
            bytemuck::cast_slice(&a).to_vec().as_slice(),
        );
        let b32_g = bytes(
            &device,
            &queue,
            bytemuck::cast_slice(&b).to_vec().as_slice(),
        );
        let c32_g = zeros(&device, &queue, (m as usize) * (n as usize) * 4);

        let coop_seconds = time_coop(
            &device, &queue, &pipeline, &layout, &a16_g, &b16_g, &c_g, m, k, n, reps,
        );
        let coop_gflops = flops / 1e9 / (coop_seconds / f64::from(reps));

        let start = Instant::now();
        for _ in 0..reps {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("f32 timed"),
            });
            f32_kernel
                .dispatch_nn(&mut enc, &a32_g, &b32_g, &c32_g, m, k, n)
                .expect("f32 dispatch");
            queue.submit(std::iter::once(enc.finish()));
        }
        device.poll(wgpu::PollType::wait_indefinitely()).ok();
        let f32_seconds = start.elapsed().as_secs_f64();
        let f32_gflops = flops / 1e9 / (f32_seconds / f64::from(reps));
        println!(
            "RESULT coop_m16n16k16 shape={m}x{k}x{n} reps={reps} ms={:.3} gflops={:.2}",
            coop_seconds * 1e3 / f64::from(reps),
            coop_gflops
        );
        println!(
            "RESULT f32_sgemm4 shape={m}x{k}x{n} reps={reps} ms={:.3} gflops={:.2}",
            f32_seconds * 1e3 / f64::from(reps),
            f32_gflops
        );
        println!(
            "RATIO shape={m}x{k}x{n} coop_over_f32={:.2} coop_vs_65tflops={:.3}",
            coop_gflops / f32_gflops,
            coop_gflops / 65_000.0
        );

        let want = read(&device, &queue, &c32_g, (m * n) as usize);
        let got = read(&device, &queue, &c_g, (m * n) as usize);
        println!(
            "VERIFY coop_vs_f32 shape={m}x{k}x{n} rel_l2={:.3e} max_abs={:.3e}",
            rel_l2(&got, &want),
            max_abs(&got, &want)
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    pipeline: &wgpu::ComputePipeline,
    layout: &wgpu::BindGroupLayout,
    a: &GpuBuffer,
    b: &GpuBuffer,
    c: &GpuBuffer,
    m: u32,
    k: u32,
    n: u32,
    reps: u32,
) {
    for _ in 0..reps {
        let params: [u32; 4] = [m, k, n, 0];
        let pb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("coop params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&pb, 0, bytemuck::cast_slice(&params));
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("coop bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: c.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: pb.as_entire_binding(),
                },
            ],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("coop timed"),
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("coop"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(m.div_ceil(TILE), n.div_ceil(TILE), 1);
        drop(pass);
        queue.submit(std::iter::once(enc.finish()));
    }
    device.poll(wgpu::PollType::wait_indefinitely()).ok();
}

#[allow(clippy::too_many_arguments)]
fn time_coop(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    pipeline: &wgpu::ComputePipeline,
    layout: &wgpu::BindGroupLayout,
    a: &GpuBuffer,
    b: &GpuBuffer,
    c: &GpuBuffer,
    m: u32,
    k: u32,
    n: u32,
    reps: u32,
) -> f64 {
    // One warm-up submission outside the timed range.
    run(device, queue, pipeline, layout, a, b, c, m, k, n, 1);
    let start = Instant::now();
    run(device, queue, pipeline, layout, a, b, c, m, k, n, reps);
    start.elapsed().as_secs_f64()
}
