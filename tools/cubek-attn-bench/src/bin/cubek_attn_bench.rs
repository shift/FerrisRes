//! Benchmark CubeK's own tensor-core attention (`BlackboxAcceleratedRoutine`).
//!
//! This deliberately does not hand-roll anything. It calls
//! `cubek_attention::forward::launch::launch_ref` with the
//! `BlackboxAccelerated` strategy, which selects CMMA (tensor-core) matmul
//! instructions from the device's advertised feature set via CubeK's
//! `find_instruction_size`. If CubeK can reach the hardware, this is the
//! number that says so.
//!
//! Shapes are the FerrisRes training shape: f16 Q/K/V, causal, head_dim 48.
//! CubeK's attention model is MHA (`num_heads` shared by Q and KV), so this
//! measures 16 q-heads *and* 16 kv-heads. The model is MQA (1 kv head), which
//! is strictly less work and more bandwidth-bound; the MHA number is the
//! upper bound on tensor-core util for this head layout.
//!
//! Run on a T4: `cargo run --release --bin cubek_attn_bench`.

use std::time::Instant;

use cubecl::cuda::CudaDevice;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::zspace::Shape;
use cubecl::Device;
use half::f16;

use cubek_attention::forward::definition::{AttentionGlobalTypes, AttentionOptions};
use cubek_attention::forward::launch::{launch_ref, BlueprintStrategy, Strategy};
use cubek_attention::forward::routines::blackbox_accelerated::BlackboxAcceleratedStrategy;

fn line(k: &str, v: impl std::fmt::Display) {
    println!("GATE {} = {}", k, v);
}

fn sync(client: &Client) -> Result<(), String> {
    cubecl::future::block_on(client.sync()).map_err(|e| e.to_string())
}

/// f16 attention, causal, no mask tensor. Returns the launch error as string.
fn launch(
    client: &Client,
    q: TensorHandle,
    k: TensorHandle,
    v: TensorHandle,
    out: TensorHandle,
    number_planes: u8,
    seq_q: u8,
    seq_kv: u8,
    causal: bool,
) -> Result<(), String> {
    let dtypes = AttentionGlobalTypes::from_single_float_dtype(
        f16::elem_type_native(),
        AttentionGlobalTypes::mask_dtype(client),
    );
    let options = AttentionOptions {
        causal,
        accumulator_precision: Default::default(),
    };
    let strategy = Strategy::BlackboxAccelerated(BlueprintStrategy::Inferred(
        BlackboxAcceleratedStrategy {
            num_planes: number_planes,
            seq_q,
            seq_kv,
        },
    ));
    launch_ref(
        strategy,
        client,
        q.binding(),
        k.binding(),
        v.binding(),
        None,
        out.binding(),
        &dtypes,
        options,
    )
    .map_err(|e| format!("{e:?}"))
}

fn bench(
    client: &Client,
    batch: usize,
    heads: usize,
    seq: usize,
    d: usize,
    planes: u8,
    sq: u8,
    skv: u8,
    iters: usize,
) -> Result<(), String> {
    let shape = Shape::new([batch, heads, seq, d]);
    let ty = f16::elem_type_native();
    let q = TensorHandle::empty(client, shape.clone(), ty);
    let k = TensorHandle::empty(client, shape.clone(), ty);
    let v = TensorHandle::empty(client, shape.clone(), ty);
    let out = TensorHandle::empty(client, shape, ty);

    // Cold launch: this is where CubeK selects instructions and may return
    // `Unavailable` if the device has no matching CMMA shape.
    let t0 = Instant::now();
    launch(client, q.clone(), k.clone(), v.clone(), out.clone(), planes, sq, skv, true)?;
    sync(client)?;
    let cold = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    for _ in 0..iters {
        launch(client, q.clone(), k.clone(), v.clone(), out.clone(), planes, sq, skv, true)?;
    }
    sync(client)?;
    let ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

    // Causal forward: QK^T plus P·V over the lower triangle, 2 FLOP per MAC.
    let pairs = (seq * (seq + 1) / 2) as f64;
    let flops = 2.0 * 2.0 * batch as f64 * heads as f64 * pairs * d as f64;
    let tf = flops / (ms * 1e-3) / 1e12;
    line(
        &format!(
            "cubek_blackbox_p{}_sq{}_skv{}_b{}_h{}_s{}_d{}",
            planes, sq, skv, batch, heads, seq, d
        ),
        format!("{:.3} ms, {:.3} TFLOP/s, cold {:.1} ms", ms, tf, cold),
    );
    Ok(())
}

fn main() {
    println!("GATE crate = cubek-attention 0.3.1 blackbox (CMMA) bench");
    let device = Device::Cuda(CudaDevice { index: 0 });
    let client = device.client();
    let props = client.properties();
    line("device", &props.identity.name);
    line("fingerprint", &props.identity.fingerprint);
    line(
        "sm_count",
        props
            .hardware
            .num_streaming_multiprocessors
            .map(|v| v.to_string())
            .unwrap_or_else(|| "?".into()),
    );
    // Catalogue the CMMA instructions the device advertises. If f16 is absent,
    // the accelerated routine cannot be expected to beat a SIMT kernel.
    let cmma = &props.features.matmul.cmma;
    line("cmma_count", cmma.len());
    for inst in cmma.iter().take(12) {
        line(
            "cmma",
            format!(
                "{:?}x{:?} m{} n{} k{}",
                inst.a_type, inst.b_type, inst.m, inst.n, inst.k
            ),
        );
    }

    // Production head layout, causal. Sweep the strategy's tiling knobs so a
    // single unlucky choice does not decide the gate.
    for (planes, sq, skv) in [(1u8, 1u8, 1u8), (2, 1, 1), (4, 1, 1), (1, 2, 1), (1, 1, 2)] {
        if let Err(e) = bench(&client, 1, 16, 4096, 48, planes, sq, skv, 3) {
            line(&format!("bench_p{planes}_sq{sq}_skv{skv}_error"), e);
        }
    }
    // A second seq length, to show whether the number is stable.
    if let Err(e) = bench(&client, 1, 16, 1024, 48, 1, 1, 1, 5) {
        line("bench_seq1024_error", e);
    }
    line("status", "completed");
}
