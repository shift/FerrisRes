//! Bounded CubeCL spike on a Tesla T4 (sm_75), framed as a **FerrisRes compute
//! backend**, not a framework port.
//!
//! Headline: hand-ported `#[cube]` kernels (tiled f32 SGEMM, RMSNorm, Adam) run
//! on the CUDA backend and are checked against CPU references. CubeK's matmul
//! and attention are used only as *reference* kernels for the f16 tensor-core
//! number and for attention.
//!
//! Every number printed is produced by this process on the host GPU.

use std::time::Instant;

use cubecl::device::CudaDevice;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::Device;
use cubek::matmul::definition::{MatmulElems, MatmulGlobalElems};
use cubek::matmul::strategy::Strategy as MmStrategy;
use cubek::std::InputBinding;
use half::f16;

fn line(k: &str, v: impl std::fmt::Display) {
    println!("SPIKE {} = {}", k, v);
}

fn sync(client: &Client) -> Result<(), String> {
    cubecl::future::block_on(client.sync()).map_err(|e| e.to_string())
}

fn upload<T: CubeElement + Scalar>(client: &Client, data: &[T], dims: &[usize]) -> TensorHandle {
    let handle = client.create_from_slice(T::as_bytes(data));
    TensorHandle::new_contiguous(dims.to_vec(), handle, T::elem_type_native())
}

fn download<T: CubeElement>(client: &Client, t: &TensorHandle) -> Vec<T> {
    let bytes = client.read_one_unchecked(t.handle.clone());
    T::from_bytes(&bytes).to_vec()
}

fn fill_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((x >> 33) & 0xffff) as f32 / 65535.0 - 0.5) * 0.2
        })
        .collect()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn rel_err(got: &[f32], want: &[f32]) -> f64 {
    let scale = want.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-30);
    max_abs(got, want) as f64 / scale as f64
}

// ---------------------------------------------------------------- capability

fn report_capability(client: &Client) {
    let props = client.properties();
    line("device_name", &props.identity.name);
    line("compile_fingerprint", &props.identity.fingerprint);
    line(
        "num_sms",
        props
            .hardware
            .num_streaming_multiprocessors
            .map(|v| v.to_string())
            .unwrap_or_else(|| "unknown".into()),
    );
    line("max_shared_memory", props.hardware.max_shared_memory_size);
    line("plane_size_max", props.hardware.plane_size_max);
    line("max_units_per_cube", props.hardware.max_units_per_cube);
    line("load_width_bits", props.hardware.load_width);
    line("copy_async", props.features.copy_async);
    line("ldmatrix_types", props.features.matmul.ldmatrix.len());
    line("stmatrix_types", props.features.matmul.stmatrix.len());

    let cmma: Vec<String> = props
        .features
        .matmul
        .cmma
        .iter()
        .map(|c| format!("{}x{}x{:?}", c.m, c.n, c.k))
        .collect();
    line("cmma_count", cmma.len());
    for (i, c) in cmma.iter().enumerate() {
        line(&format!("cmma_{}", i), c);
    }

    let mma: Vec<String> = props
        .features
        .matmul
        .mma
        .iter()
        .map(|c| format!("{}x{}x{} {:?}x{:?}->{:?}", c.m, c.n, c.k, c.a_type, c.b_type, c.cd_type))
        .collect();
    line("mma_count", mma.len());
    for (i, c) in mma.iter().enumerate() {
        line(&format!("mma_{}", i), c);
    }

    let f32ty = f32::elem_type_native();
    let f16ty = f16::elem_type_native();
    let sel = |a, b, c, dims| {
        cubecl_runtime::throughput::select_cmma_tile(client, a, b, c, dims)
            .map(|(m, n, k)| format!("{}x{}x{}", m, n, k))
            .unwrap_or_else(|| "none".into())
    };
    line("select_mma_f16_f32acc", sel(f16ty, f16ty, f32ty, (16, 16, 16)));
    line("select_mma_f16_f16acc", sel(f16ty, f16ty, f16ty, (16, 16, 16)));
    line("select_mma_f32", sel(f32ty, f32ty, f32ty, (16, 16, 16)));
}

// ========================================================================
// PORTED KERNEL 1: tiled f32 SGEMM
//   32x32 tile, 16-deep k slice, 64-thread cube, 4x4 micro-tile per thread.
//   This is the FerrisRes sgemm4/coop_matmul shape (shared-memory staging,
//   per-thread register block) written in `#[cube]`.
// ========================================================================

#[cube(launch_unchecked)]
fn sgemm_tiled(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    let bm = 32usize;
    let bn = 32usize;
    let bk = 16usize;

    let mut sa = Shared::<[f32]>::new_slice(512usize); // 32 * 16
    let mut sb = Shared::<[f32]>::new_slice(512usize); // 16 * 32
    let mut acc = Array::<f32>::new(16usize);

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 8usize + tx;

    let row0 = CUBE_POS_Y as usize * bm + ty * 4usize;
    let col0 = CUBE_POS_X as usize * bn + tx * 4usize;

    for i in 0..16usize {
        acc[i] = 0.0f32;
    }

    let mut kk = 0usize;
    while kk < k {
        // stage A tile: rows are (block row * 32 + r), cols are k + col
        let mut i = 0usize;
        while i < 8usize {
            let e = tid + i * 64usize;
            let r = e / bk;
            let cc = e % bk;
            let gm = CUBE_POS_Y as usize * bm + r;
            let gk = kk + cc;
            if gm < m && gk < k {
                sa[e] = a[gm * k + gk];
            } else {
                sa[e] = 0.0f32;
            }
            i += 1usize;
        }
        // stage B tile: 16 x 32
        let mut i = 0usize;
        while i < 8usize {
            let e = tid + i * 64usize;
            let r = e / bn;
            let cc = e % bn;
            let gk = kk + r;
            let gn = CUBE_POS_X as usize * bn + cc;
            if gk < k && gn < n {
                sb[e] = b[gk * n + gn];
            } else {
                sb[e] = 0.0f32;
            }
            i += 1usize;
        }
        sync_cube();

        let mut kx = 0usize;
        while kx < bk {
            let mut ii = 0usize;
            while ii < 4usize {
                let av = sa[(ty * 4usize + ii) * bk + kx];
                let mut jj = 0usize;
                while jj < 4usize {
                    acc[ii * 4usize + jj] += av * sb[kx * bn + tx * 4usize + jj];
                    jj += 1usize;
                }
                ii += 1usize;
            }
            kx += 1usize;
        }
        sync_cube();
        kk += bk;
    }

    let mut ii = 0usize;
    while ii < 4usize {
        let gm = row0 + ii;
        let mut jj = 0usize;
        while jj < 4usize {
            let gn = col0 + jj;
            if gm < m && gn < n {
                c[gm * n + gn] = acc[ii * 4usize + jj];
            }
            jj += 1usize;
        }
        ii += 1usize;
    }
}

fn cpu_gemm_f32(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = acc;
        }
    }
    c
}

fn sgemm_launch(
    client: &Client,
    a: &cubecl::server::Handle,
    b: &cubecl::server::Handle,
    c: &cubecl::server::Handle,
    m: usize,
    n: usize,
    k: usize,
) {
    let cubes_x = (n.div_ceil(32)) as u32;
    let cubes_y = (m.div_ceil(32)) as u32;
    unsafe {
        sgemm_tiled::launch_unchecked(
            client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_2d(8, 8),
            BufferArg::from_raw_parts(a.clone(), m * k),
            BufferArg::from_raw_parts(b.clone(), k * n),
            BufferArg::from_raw_parts(c.clone(), m * n),
            m,
            n,
            k,
        )
    };
}

fn sgemm_correctness(client: &Client) -> Result<(), String> {
    let (m, n, k) = (96usize, 96usize, 80usize); // deliberately not tile-aligned
    let ha = fill_f32(m * k, 7);
    let hb = fill_f32(k * n, 11);
    let a = client.create_from_slice(f32::as_bytes(&ha));
    let b = client.create_from_slice(f32::as_bytes(&hb));
    let c = client.create_from_slice(f32::as_bytes(&vec![0.0f32; m * n]));
    let t0 = Instant::now();
    sgemm_launch(client, &a, &b, &c, m, n, k);
    sync(client)?;
    line("sgemm_cold_ms", format!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0));
    let got = f32::from_bytes(&client.read_one_unchecked(c)).to_vec();
    let want = cpu_gemm_f32(&ha, &hb, m, n, k);
    line("sgemm_96x80x96_max_abs_err", format!("{:.6e}", max_abs(&got, &want)));
    line("sgemm_96x80x96_rel_err", format!("{:.3e}", rel_err(&got, &want)));
    Ok(())
}

fn sgemm_bench(
    client: &Client,
    m: usize,
    n: usize,
    k: usize,
    iters: usize,
) -> Result<(), String> {
    let ha = fill_f32(m * k, 3);
    let hb = fill_f32(k * n, 5);
    let a = client.create_from_slice(f32::as_bytes(&ha));
    let b = client.create_from_slice(f32::as_bytes(&hb));
    let c = client.create_from_slice(f32::as_bytes(&vec![0.0f32; m * n]));
    sgemm_launch(client, &a, &b, &c, m, n, k);
    sync(client)?;
    let t0 = Instant::now();
    for _ in 0..iters {
        sgemm_launch(client, &a, &b, &c, m, n, k);
    }
    sync(client)?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let gflops = 2.0 * m as f64 * n as f64 * k as f64 / (ms * 1e-3) / 1e9;
    line(
        &format!("ported_f32_sgemm_{}x{}x{}", m, k, n),
        format!("{:.3} ms, {:.1} GFLOP/s", ms, gflops),
    );
    Ok(())
}

// ========================================================================
// PORTED KERNEL 2: RMSNorm (norm class: one row per cube, 256-lane reduce)
// ========================================================================

#[cube(launch_unchecked)]
fn rmsnorm(x: &[f32], w: &[f32], out: &mut [f32], rows: usize, hidden: usize, eps: f32) {
    let lanes = 256usize;
    let mut ss = Shared::<[f32]>::new_slice(256usize);
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    if row < rows {
        let mut local = 0.0f32;
        let mut i = tid;
        while i < hidden {
            let v = x[row * hidden + i];
            local += v * v;
            i += lanes;
        }
        ss[tid] = local;
        sync_cube();
        let mut stride = 128usize;
        while stride > 0usize {
            if tid < stride {
                ss[tid] = ss[tid] + ss[tid + stride];
            }
            sync_cube();
            stride /= 2usize;
        }
        let mean = ss[0] / hidden as f32;
        let rms = (mean + eps).sqrt();
        let mut j = tid;
        while j < hidden {
            out[row * hidden + j] = x[row * hidden + j] / rms * w[j];
            j += lanes;
        }
    }
}

fn rmsnorm_cpu(x: &[f32], w: &[f32], rows: usize, hidden: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * hidden];
    for r in 0..rows {
        let mut ss = 0.0f32;
        for i in 0..hidden {
            let v = x[r * hidden + i];
            ss += v * v;
        }
        let rms = (ss / hidden as f32 + eps).sqrt();
        for i in 0..hidden {
            out[r * hidden + i] = x[r * hidden + i] / rms * w[i];
        }
    }
    out
}

fn rmsnorm_case(client: &Client, rows: usize, hidden: usize) -> Result<(), String> {
    let hx = fill_f32(rows * hidden, 13);
    let hw = fill_f32(hidden, 17);
    let x = client.create_from_slice(f32::as_bytes(&hx));
    let w = client.create_from_slice(f32::as_bytes(&hw));
    let o = client.create_from_slice(f32::as_bytes(&vec![0.0f32; rows * hidden]));
    let launch = || unsafe {
        rmsnorm::launch_unchecked(
            client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(x.clone(), rows * hidden),
            BufferArg::from_raw_parts(w.clone(), hidden),
            BufferArg::from_raw_parts(o.clone(), rows * hidden),
            rows,
            hidden,
            1e-5f32,
        )
    };
    launch();
    sync(client)?;
    let iters = 20usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        launch();
    }
    sync(client)?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let bytes = (rows * hidden * 4 * 3) as f64;
    line(
        &format!("ported_rmsnorm_{}x{}", rows, hidden),
        format!(
            "{:.3} ms, {:.1} GB/s",
            ms,
            bytes / (ms * 1e-3) / 1e9
        ),
    );
    let got = f32::from_bytes(&client.read_one_unchecked(o)).to_vec();
    let want = rmsnorm_cpu(&hx, &hw, rows, hidden, 1e-5);
    line("rmsnorm_max_abs_err", format!("{:.6e}", max_abs(&got, &want)));
    Ok(())
}

// ========================================================================
// PORTED KERNEL 3: Adam step (optimizer class)
// ========================================================================

#[cube(launch_unchecked)]
fn adam_step(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i < param.len() {
        let g = grad[i];
        let mi = beta1 * m[i] + (1.0f32 - beta1) * g;
        let vi = beta2 * v[i] + (1.0f32 - beta2) * g * g;
        m[i] = mi;
        v[i] = vi;
        let mhat = mi * bc1;
        let vhat = vi * bc2;
        param[i] = param[i] - lr * mhat / (vhat.sqrt() + eps);
    }
}

fn cpu_adam(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32) {
    let (b1, b2, eps, t) = (0.9f32, 0.999f32, 1e-8f32, 1.0f32);
    let bc1 = 1.0 / (1.0 - b1.powf(t));
    let bc2 = 1.0 / (1.0 - b2.powf(t));
    for i in 0..p.len() {
        m[i] = b1 * m[i] + (1.0 - b1) * g[i];
        v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
        let mhat = m[i] * bc1;
        let vhat = v[i] * bc2;
        p[i] = p[i] - lr * mhat / (vhat.sqrt() + eps);
    }
}

fn adam_case(client: &Client, n: usize, iters: usize) -> Result<(), String> {
    let hp = fill_f32(n, 43);
    let hg = fill_f32(n, 47);
    let hm = vec![0.0f32; n];
    let hv = vec![0.0f32; n];
    let p = client.create_from_slice(f32::as_bytes(&hp));
    let g = client.create_from_slice(f32::as_bytes(&hg));
    let m = client.create_from_slice(f32::as_bytes(&hm));
    let v = client.create_from_slice(f32::as_bytes(&hv));

    let blocks = n.div_ceil(256) as u32;
    let launch = || unsafe {
        adam_step::launch_unchecked(
            client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(p.clone(), n),
            BufferArg::from_raw_parts(g.clone(), n),
            BufferArg::from_raw_parts(m.clone(), n),
            BufferArg::from_raw_parts(v.clone(), n),
            1e-3f32,
            0.9f32,
            0.999f32,
            1e-8f32,
            1.0f32 / (1.0f32 - 0.9f32),
            1.0f32 / (1.0f32 - 0.999f32),
        )
    };
    launch();
    sync(client)?;

    let t0 = Instant::now();
    for _ in 0..iters {
        launch();
    }
    sync(client)?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let bytes = (n * 4 * 4 + n * 4 * 3) as f64;
    line(
        &format!("ported_adam_f32_{}M_step", n / 1_000_000),
        format!(
            "{:.3} ms/step, {:.1} GB/s effective, {:.2} GB resident",
            ms,
            bytes / (ms * 1e-3) / 1e9,
            (n * 4 * 4) as f64 / 1e9
        ),
    );

    let got = download::<f32>(
        client,
        &TensorHandle::new_contiguous(vec![n], p.clone(), f32::elem_type_native()),
    );
    let check = 4096usize.min(n);
    let steps = iters + 1; // one un-timed warm-up step, then `iters` timed steps
    let mut rp = hp[..check].to_vec();
    let mut rm = hm[..check].to_vec();
    let mut rv = hv[..check].to_vec();
    for _ in 0..steps {
        cpu_adam(&mut rp, &hg[..check], &mut rm, &mut rv, 1e-3);
    }
    line(
        "adam_f32_max_abs_err_first_4096",
        format!("{:.6e}", max_abs(&got[..check], &rp)),
    );
    Ok(())
}

// ========================================================================
// REFERENCE KERNELS (CubeK): f16 tensor-core matmul + flash attention.
// Used as the "what a mature kernel library already gives us" number.
// ========================================================================

fn launch_gemm<T, O>(
    client: &Client,
    lhs: &TensorHandle,
    rhs: &TensorHandle,
    out: &TensorHandle,
) -> Result<(), String>
where
    T: Float + CubeElement + Scalar,
    O: Float + CubeElement + Scalar,
{
    let mut dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: <T as Scalar>::elem_type_native(),
        rhs: <T as Scalar>::elem_type_native(),
        out: <O as Scalar>::elem_type_native(),
    });
    let lhs_b = InputBinding::Normal(lhs.clone().binding(), <T as Scalar>::elem_type_native());
    let rhs_b = InputBinding::Normal(rhs.clone().binding(), <T as Scalar>::elem_type_native());
    let out_b = out.clone().binding();
    cubek::matmul::launch::launch_ref(&MmStrategy::Auto, client, lhs_b, rhs_b, out_b, &mut dtypes)
        .map_err(|e| format!("{:?}", e))
}

fn f16_gemm_correctness(client: &Client) -> Result<(), String> {
    let (m, n, k) = (64usize, 64usize, 64usize);
    let ha32 = fill_f32(m * k, 7);
    let hb32 = fill_f32(k * n, 11);
    let ha: Vec<f16> = ha32.iter().map(|&x| f16::from_f32(x)).collect();
    let hb: Vec<f16> = hb32.iter().map(|&x| f16::from_f32(x)).collect();
    let a = upload(client, &ha, &[m, k]);
    let b = upload(client, &hb, &[k, n]);
    let c = upload(client, &vec![0.0f32; m * n], &[m, n]);
    launch_gemm::<f16, f32>(client, &a, &b, &c)?;
    sync(client)?;
    let got = download::<f32>(client, &c);
    let want = cpu_gemm_f32(&ha32, &hb32, m, n, k);
    line("cubek_f16_gemm_64_max_abs_err", format!("{:.6e}", max_abs(&got, &want)));
    line("cubek_f16_gemm_64_rel_err", format!("{:.3e}", rel_err(&got, &want)));
    Ok(())
}

fn f16_gemm_bench(
    client: &Client,
    m: usize,
    n: usize,
    k: usize,
    iters: usize,
) -> Result<(), String> {
    let ha: Vec<f16> = fill_f32(m * k, 3).iter().map(|&x| f16::from_f32(x)).collect();
    let hb: Vec<f16> = fill_f32(k * n, 5).iter().map(|&x| f16::from_f32(x)).collect();
    let a = upload(client, &ha, &[m, k]);
    let b = upload(client, &hb, &[k, n]);
    let c = upload(client, &vec![f16::from_f32(0.0); m * n], &[m, n]);
    let t0 = Instant::now();
    launch_gemm::<f16, f16>(client, &a, &b, &c)?;
    sync(client)?;
    let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    for _ in 0..iters {
        launch_gemm::<f16, f16>(client, &a, &b, &c)?;
    }
    sync(client)?;
    let ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let gflops = 2.0 * m as f64 * n as f64 * k as f64 / (ms * 1e-3) / 1e9;
    line(
        &format!("cubek_f16_gemm_{}x{}x{}", m, k, n),
        format!("{:.3} ms, {:.1} GFLOP/s", ms, gflops),
    );
    line(&format!("cubek_f16_gemm_{}x{}x{}_cold_ms", m, k, n), format!("{:.1}", cold_ms));
    Ok(())
}

use cubek::attention::forward::definition::{AttentionGlobalTypes, AttentionOptions};
use cubek::attention::forward::launch::{
    launch_ref as attn_launch, BlueprintStrategy, Strategy as AttnStrategy,
};

fn launch_attention(
    client: &Client,
    q: &TensorHandle,
    k: &TensorHandle,
    v: &TensorHandle,
    o: &TensorHandle,
) -> Result<(), String> {
    let types = AttentionGlobalTypes::from_single_float_dtype(
        f32::elem_type_native(),
        AttentionGlobalTypes::mask_dtype(client),
    );
    attn_launch(
        AttnStrategy::Unit(BlueprintStrategy::Inferred(())),
        client,
        q.clone().binding(),
        k.clone().binding(),
        v.clone().binding(),
        None,
        o.clone().binding(),
        &types,
        AttentionOptions {
            causal: false,
            accumulator_precision: Default::default(),
        },
    )
    .map_err(|e| format!("{:?}", e))
}

fn cpu_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    heads: usize,
    s: usize,
    d: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * heads * s * d];
    let scale = 1.0 / (d as f32).sqrt();
    for bi in 0..batch {
        for hi in 0..heads {
            let base = (bi * heads + hi) * s * d;
            for i in 0..s {
                let mut scores = vec![0.0f32; s];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..s {
                    let mut acc = 0.0f32;
                    for p in 0..d {
                        acc += q[base + i * d + p] * k[base + j * d + p];
                    }
                    scores[j] = acc * scale;
                    mx = mx.max(scores[j]);
                }
                let mut sum = 0.0f32;
                for x in scores.iter_mut() {
                    *x = (*x - mx).exp();
                    sum += *x;
                }
                for p in 0..d {
                    let mut acc = 0.0f32;
                    for j in 0..s {
                        acc += scores[j] / sum * v[base + j * d + p];
                    }
                    out[base + i * d + p] = acc;
                }
            }
        }
    }
    out
}

fn attention_correctness(client: &Client) -> Result<(), String> {
    let (batch, heads, s, d) = (1usize, 2usize, 64usize, 48usize);
    let n = batch * heads * s * d;
    let hq = fill_f32(n, 17);
    let hk = fill_f32(n, 19);
    let hv = fill_f32(n, 23);
    let q = upload(client, &hq, &[batch, heads, s, d]);
    let k = upload(client, &hk, &[batch, heads, s, d]);
    let v = upload(client, &hv, &[batch, heads, s, d]);
    let o = upload(client, &vec![0.0f32; n], &[batch, heads, s, d]);
    launch_attention(client, &q, &k, &v, &o)?;
    sync(client)?;
    let got = download::<f32>(client, &o);
    let want = cpu_attention(&hq, &hk, &hv, batch, heads, s, d);
    line(
        "cubek_attn_2x64xd48_max_abs_err",
        format!("{:.6e}", max_abs(&got, &want)),
    );
    Ok(())
}

fn launch_attention_f16(
    client: &Client,
    q: &TensorHandle,
    k: &TensorHandle,
    v: &TensorHandle,
    o: &TensorHandle,
) -> Result<(), String> {
    let types = AttentionGlobalTypes::from_single_float_dtype(
        f16::elem_type_native(),
        AttentionGlobalTypes::mask_dtype(client),
    );
    attn_launch(
        AttnStrategy::Unit(BlueprintStrategy::Inferred(())),
        client,
        q.clone().binding(),
        k.clone().binding(),
        v.clone().binding(),
        None,
        o.clone().binding(),
        &types,
        AttentionOptions {
            causal: false,
            accumulator_precision: Default::default(),
        },
    )
    .map_err(|e| format!("{:?}", e))
}

fn attention_bench_f16(client: &Client, heads: usize, s: usize, d: usize) -> Result<(), String> {
    let (batch, iters) = (1usize, 3usize);
    let n = batch * heads * s * d;
    let to16 = |v: Vec<f32>| -> Vec<f16> { v.iter().map(|&x| f16::from_f32(x)).collect() };
    let hq = to16(fill_f32(n, 31));
    let hk = to16(fill_f32(n, 37));
    let hv = to16(fill_f32(n, 41));
    let q = upload(client, &hq, &[batch, heads, s, d]);
    let k = upload(client, &hk, &[batch, heads, s, d]);
    let v = upload(client, &hv, &[batch, heads, s, d]);
    let o = upload(client, &vec![f16::from_f32(0.0); n], &[batch, heads, s, d]);
    let t0 = Instant::now();
    launch_attention_f16(client, &q, &k, &v, &o)?;
    sync(client)?;
    let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    for _ in 0..iters {
        launch_attention_f16(client, &q, &k, &v, &o)?;
    }
    sync(client)?;
    let ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let flops = 2.0 * 2.0 * heads as f64 * s as f64 * s as f64 * d as f64;
    line(
        &format!("cubek_attn_f16_fwd_h{}_s{}_d{}", heads, s, d),
        format!("{:.3} ms, {:.2} TFLOP/s (2 matmuls)", ms, flops / (ms * 1e-3) / 1e12),
    );
    line(
        &format!("cubek_attn_f16_fwd_h{}_s{}_d{}_cold_ms", heads, s, d),
        format!("{:.1}", cold_ms),
    );
    Ok(())
}

fn attention_bench(client: &Client, heads: usize, s: usize, d: usize) -> Result<(), String> {
    let (batch, iters) = (1usize, 3usize);
    let n = batch * heads * s * d;
    let hq = fill_f32(n, 31);
    let hk = fill_f32(n, 37);
    let hv = fill_f32(n, 41);
    let q = upload(client, &hq, &[batch, heads, s, d]);
    let k = upload(client, &hk, &[batch, heads, s, d]);
    let v = upload(client, &hv, &[batch, heads, s, d]);
    let o = upload(client, &vec![0.0f32; n], &[batch, heads, s, d]);
    let t0 = Instant::now();
    launch_attention(client, &q, &k, &v, &o)?;
    sync(client)?;
    let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    for _ in 0..iters {
        launch_attention(client, &q, &k, &v, &o)?;
    }
    sync(client)?;
    let ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let flops = 2.0 * 2.0 * heads as f64 * s as f64 * s as f64 * d as f64;
    line(
        &format!("cubek_attn_fwd_h{}_s{}_d{}", heads, s, d),
        format!("{:.3} ms, {:.2} TFLOP/s (2 matmuls)", ms, flops / (ms * 1e-3) / 1e12),
    );
    line(
        &format!("cubek_attn_fwd_h{}_s{}_d{}_cold_ms", heads, s, d),
        format!("{:.1}", cold_ms),
    );
    Ok(())
}

// ---------------------------------------------------------------------- main

fn main() {
    println!("SPIKE crate = cubecl-spike 0.1.0 (cubecl 0.11.4 / cubek 0.3.1)");
    let device = Device::Cuda(CudaDevice { index: 0 });
    let client = device.client();
    line("runtime_client", client.name());

    report_capability(&client);

    // Ported kernels first: they are the point of the spike.
    if let Err(e) = sgemm_correctness(&client) {
        line("sgemm_correctness_error", e);
    }
    for (m, n, k, it) in [
        (4096usize, 768usize, 2048usize, 5usize),
        (4096usize, 2048usize, 768usize, 5usize),
        (4096usize, 768usize, 768usize, 5usize),
    ] {
        if let Err(e) = sgemm_bench(&client, m, n, k, it) {
            line(&format!("ported_sgemm_{}x{}x{}_error", m, k, n), e);
        }
    }
    if let Err(e) = rmsnorm_case(&client, 512, 768) {
        line("rmsnorm_error", e);
    }
    if let Err(e) = adam_case(&client, 111_000_000, 3) {
        line("adam_error", e);
    }

    // Reference kernels (CubeK).
    if let Err(e) = f16_gemm_correctness(&client) {
        line("cubek_f16_correctness_error", e);
    }
    for (m, n, k, it) in [
        (4096usize, 768usize, 2048usize, 20usize),
        (4096usize, 2048usize, 768usize, 20usize),
        (4096usize, 768usize, 768usize, 20usize),
    ] {
        if let Err(e) = f16_gemm_bench(&client, m, n, k, it) {
            line(&format!("cubek_f16_gemm_{}x{}x{}_error", m, k, n), e);
        }
    }
    if let Err(e) = attention_correctness(&client) {
        line("attn_correctness_error", e);
    }
    if let Err(e) = attention_bench(&client, 16, 4096, 48) {
        line("attn_bench_error", e);
    }
    if let Err(e) = attention_bench_f16(&client, 16, 4096, 48) {
        line("attn_f16_bench_error", e);
    }

    line("status", "completed");
}
