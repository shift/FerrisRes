# f32 SGEMM on a Tesla T4

The 111M f32 step at seq 4096 spends most of its time in three matrix
products. This note records which kernel answers each one, the T4's limits, the
measured baseline, the generated kernels that were swept, and what was chosen.

Everything below was measured on **one Kaggle Tesla T4 (Vulkan, wgpu 29)** with
the branch `perf/t4-f32-sgemm`. Where a number comes from the local Intel HD
530 instead, it says so.

## Which GEMM each product uses

| product | call site | current kernel |
|---|---|---|
| forward `h @ W` (NN) | `training/gpu_trainer.rs` `matmul` | `Sgemm4Op::dispatch_nn` |
| tied head `h @ embedᵀ` (NT, overwrite) | `autodiff/gpu_ops.rs` `tied_head_forward` | `Sgemm4Op::dispatch_nt_overwrite` |
| dA `dC @ Wᵀ` (NT, accumulate) | `autodiff/backward.rs` `matmul_grad_a` | `Sgemm4Op::dispatch_nt` |
| dW `Aᵀ @ dC` (TN, accumulate) | `autodiff/backward.rs` `matmul_grad_b` | `Sgemm4Op::dispatch_tn` |
| head dh `dlogits @ embed` (NN) | `gpu_ops.rs` `tied_head_backward` | `Sgemm4Op::dispatch_nn` |
| head dembed `dlogitsᵀ @ hidden` (TN) | `gpu_ops.rs` `tied_head_backward` | `Sgemm4Op::dispatch_tn` |

The 2×2 kernel in `sgemm.rs` is not used by the training path; it remains the
reference in the parity tests. `sgemm4` runs a 64×64 tile from 16×16 threads
with 4×4 registers, a 32-row reduction block, and stride-65 shared tiles. Its
TN shader already uses a 128×128/8×8 tile.

## Adapter limits

The Tesla T4 reports, on the same adapter the trainer requests:

```
max_compute_workgroup_storage_size = 49152          (48 KiB)
max_storage_buffer_binding_size    = 2147483644     (~2 GiB)
max_buffer_size                    = 4292870144     (~4 GiB)
max_compute_invocations_per_workgroup = 1024
max_compute_workgroup_size_x/y    = 1024
features: TIMESTAMP_QUERY_INSIDE_PASSES, SUBGROUP
```

So a 128×128 tile with 8×8 registers and a 32-row reduction block needs
`2 · 32 · (128+4 + 128+4) · 4 = 33 792` bytes, under the 48 KiB limit. Two such
workgroups cannot be resident (67.6 KiB > 64 KiB shared per SM); the 128×64
variants need 25.6 KiB and can be.

## Generated kernels

`src/compute/kernels/sgemm_tuned.rs` generates NN/NT and TN shaders from one
template with a `TunedConfig { rows, cols, kblock, double_buffer }`:

* output tile `16·rows × 16·cols` from 16×16 threads;
* `rows×cols` f32 accumulators, strided ownership so a warp reads distinct
  banks for the register rows and broadcasts the columns;
* global operands loaded as four scalars assembled into `vec4<f32>` (no
  alignment requirement, so a partial tile is safe);
* shared tiles `[reduction][output]` with stride `tile + 4` (132 / 68), which is
  bank-conflict free and 16-byte aligned;
* optional double buffering: a 16-row reduction block prefetched while the
  current one is computed, one barrier per reduction tile instead of two.

Every variant is parsed by `naga` in a unit test, so a syntax error fails
`cargo test --lib` rather than the first GPU run.

## Baseline sweep (T4)

`examples/sgemm_bench.rs`, branch commit `275a72c`, kernel
`sectionme/ferrisres-sgemm-t4-bench` (log `ferrisres-sgemm-t4-bench.log`).
GFLOP/s, `2·m·k·n / t`, 16-byte values assembled as `vec4`; one warm-up
dispatch, then the timed dispatches.

Head-sized products (`4096×768×32768`) were timed with one dispatch, so those
absolute numbers are sound. The smaller shapes ran 2–4 repetitions inside one
compute pass in this first sweep; with no barrier between dispatches the
repetitions can overlap, so their absolute GFLOP/s is an upper bound and only
their relative order is used. The follow-up run serialises each repetition.

| shape (m×k×n) | product | sgemm4 | r8c8k32 | r8c4k32 | r4c8k32 |
|---|---|---:|---:|---:|---:|
| 4096×768×768 | NN | 1260 | 1263 | 1070 | **1500** |
| 4096×768×768 | NT acc | 1596 | 1608 | **1685** | 1648 |
| 4096×768×768 | TN | **1872** | 1856 | 1647 | 1621 |
| 4096×768×2048 | NN | **2905** | 2880 | 2864 | 2890 |
| 4096×768×2048 | NT acc | 2273 | **2290** | 1508 | 1397 |
| 4096×768×2048 | TN | 1141 | 1158 | **2431** | 2368 |
| 4096×2048×768 | NN | 2425 | **2848** | 2839 | 2654 |
| 4096×2048×768 | NT acc | 2415 | **2629** | 2567 | 2568 |
| 4096×2048×768 | TN | 1993 | 2300 | **2731** | 2397 |
| 4096×768×32768 (forward head) | NT overwrite | 1881 | 1855 | 2057 | **2217** |
| 4096×768×32768 | NN | 2018 | **2410** | 2001 | 1961 |
| 4096×768×32768 | TN | **2593** | 2592 | 2215 | 2265 |

The backward head products (`dh` = NN over a 32768 reduction, `dembed` = TN
over the same reduction) are the shape `4096×32768×768`; they are in the
follow-up sweep and the profile, not in the table above.

Observations that shape the choice:

* 128×128/8×8 (`r8c8k32`) is the best or within noise of the best NN kernel on
  the large projections and the `dh`-shaped NN, and it is never worse than
  `sgemm4` by more than ~1 %.
* For TN, `r8c4k32` (128×64, 8×4) is ~2× `sgemm4` at `4096×768×2048` and +37 %
  at `4096×2048×768`, but ~15 % slower on the 206 GFLOP forward-head TN at
  `4096×768×32768`. The layer weight gradients (many 12.9 GFLOP products)
  outweigh the single head product in aggregate FLOPs, which is why both
  selections are A/B'd end to end.
* Double-buffering a 16-row block did not beat one 32-row block on the T4 in any
  product; the extra prefetch bookkeeping did not pay for the removed barrier.

## Selection and fallback

`Sgemm4Op::new` builds the generated kernels when the adapter's
`max_compute_workgroup_storage_size` admits the tile, and dispatches them for
shapes where `k % 4 == 0 && n % 4 == 0` (the `vec4` reads cannot cross a row).
Everything else, and every adapter with less shared memory, keeps the original
64×64 kernel. `FERRISRES_SGEMM_TUNED=0` disables the generated path;
`FERRISRES_SGEMM_NN` / `FERRISRES_SGEMM_TN` pick a candidate by label
(`r8c8k32`, `r8c4k32`, ...) for an A/B without a rebuild. The selection is
printed once per model: `sgemm selection: nn=... tn=... (tuned enabled)`.

## Numerics

* CPU oracle, 48×64×40, f64 accumulation: max abs ≤ 2.9e-6 and relative L2
  ≤ 1.6e-7 for NN, NT and TN, identical for `sgemm2x2`, `sgemm4` and every
  candidate.
* Training shapes against `sgemm4`: `rel_l2 = 0.0` and `max_abs = 0.0` for
  NN/NT/TN in the sweep (the generated kernels reduce over `k` in the same
  ascending order).
* `tests/sgemm_tuned_parity.rs` (ignored, needs a GPU) compares every candidate
  with `sgemm4` at four training shapes and two edge shapes with max abs
  < 1e-3.

## Reproduce

```bash
# kernel-only sweep on whatever adapter is present
SGEMM_BENCH_HEAD=0 cargo run --release --example sgemm_bench

# T4: one kernel, builds and runs the sweep (sectionme/ferrisres-sgemm-t4-bench)
kaggle kernels push -p scripts/kaggle/sgemm_bench

# T4: end-to-end 3-step A/B at seq 4096 (sectionme/ferrisres-sgemm-t4-smoke)
kaggle kernels push -p scripts/kaggle/sgemm_smoke
```

## Not verified here

* End-to-end step time and tokens/s are recorded in the smoke kernel section
  once that run completes; a kernel-only GFLOP/s is not a step time.
* The backward head shapes (`4096×32768×768`) are measured in the follow-up
  sweep, not the table above.
* No precision change: this is f32 SIMT, not TF32 or tensor cores. The T4's
  nominal 8.1 TFLOP/s f32 is a ceiling, not an achieved rate.
