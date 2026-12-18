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

## End-to-end at seq 4096 (f32), clean window

The production pretrain (`sectionme/ferrisres-frs-s-pretrain-production`) runs
commit `2f2be24` — the base of this branch — and its own log gives a median of
**12 422 ms/step, fwd 4 756, bwd 7 594, 329.7 tok/s** over 122 logged steps
(LR schedule `3e-4`, MTP 0.5, RiRoPE 8, batch 1, seq 4096, visits 2, experts 2).

The clean A/B (`scripts/kaggle/clean_ab`, kernel
`sectionme/ferrisres-clean-ab-t4`, commit `6067342`) ran the **CLI trainer** with
exactly the production flags (MTP 0.5 + RiRoPE 8, visit checkpointing enabled
automatically) in four rotated arms `off, on, on, off`, 1 warm-up + 5 measured
steps each, and sampled `nvidia-smi` every 5 s during each arm. The production
kernel was COMPLETE for the whole run.

| arm | tuned | median step ms | fwd ms | bwd ms | tok/s |
|---|---|---:|---:|---:|---:|
| off_a (1st) | no | 11 658.4 | 4 552.6 | 7 072.0 | 351.3 |
| on_a (2nd) | yes | 11 663.9 | 4 474.7 | 7 122.1 | 351.2 |
| on_b (3rd) | yes | 11 878.8 | 4 521.9 | 7 316.0 | 344.8 |
| off_b (4th) | no | 12 334.3 | 4 665.1 | 7 587.6 | 332.1 |
| **off, combined** | no | **11 983.4** | 4 611.9 | 7 325.6 | 341.8 |
| **on, combined** | yes | **11 765.0** | 4 502.4 | 7 229.1 | 348.2 |

`on/off = 0.982` on the combined median, but the rotation shows a drift: the
first pair is a tie (11 658 vs 11 664) and the later arms are slower as the GPU
heats (temperature rose to 81 °C, SM clock median 1 410–1 552 MHz). **The honest
reading is neutral within thermal drift, not a 1.8 % win.** There is no evidence
of a regression either. Per-step numbers are in the kernel's
`clean-ab-summary.json`.

Clocks during the arms (GPU 0, the run device): SM **1 275–1 590 MHz** (boost
reached), mem 5 000 MHz, power **26–94 W**, temperature **61–81 °C**,
utilisation 18–100 %. The 300/585 MHz values sampled before/after each arm are
idle/ramp-down states.

### Why the earlier 30 s number was wrong

The earlier `gpu_train_bench` measurement reported 30.1 s/step even in this
clean window (31.2 s with profiling), while the CLI arms in the *same session*
ran at ~12 s. The cause is the harness, not contention or clocks:
`gpu_train_bench` builds `real_config()` with full causal attention and no
RiRoPE/MTP, and its profile shows `attention_bwd_a` 10.9 s (256 calls),
`attention_fwd` recompute 4.4 s and `attention_bwd_b` 1.5 s — ~21 s of attention
in fwd+bwd. The production CLI passes `--rirope-block-size 8`, whose block-local
attention is far cheaper, and its whole backward is 7.3–7.6 s. The earlier
30 s/136 tok/s figure must not be used as a production baseline; the production
12.4 s and the clean CLI 12.0 s agree within 4 %.

## f16 cooperative matrix on the T4

Tested because it is the only tensor-core path on Turing. `examples/coop_bench`
queries the adapter and runs a real `coop_mat16x16<f16>` kernel.

**Enabled interface.** The T4 (driver in the Kaggle image) advertises
`VK_KHR_cooperative_matrix` and wgpu 29 exposes the configs via
`adapter.cooperative_matrix_properties()`:

```
m=16 n=16 k=16 ab=F16 cr=F16 saturating=false
m=16 n=8  k=16 ab=F16 cr=F16 saturating=false
m=16 n=8  k=8  ab=F16 cr=F16 saturating=false
m=16 n=16 k=16 ab=F16 cr=F32 saturating=false
m=16 n=8  k=16 ab=F16 cr=F32 saturating=false
m=16 n=8  k=8  ab=F16 cr=F32 saturating=false
```

So 16×16×16 f16-in/f32-accumulate is available. wgpu 29 gates it behind
`Features::EXPERIMENTAL_COOPERATIVE_MATRIX` **and** the experimental token:
`DeviceDescriptor { experimental_features: unsafe { ExperimentalFeatures::enabled() }, .. }`
(refusing the token makes `request_device` fail). `Features::SHADER_F16` is
also required. Naga 29 accepts, and validates, the WGSL:

```wgsl
enable f16;
enable wgpu_cooperative_matrix;
alias A = coop_mat16x16<f16, A>;   // role is part of the type
var acc = coopLoadT<coop_mat16x16<f32, C>>(&c_s[..], 64u);  // zeroed shared tile
acc = coopMultiplyAdd(a, b, acc);
coopStoreT(acc, &c_s[..], 64u);    // (value, pointer, stride)
```

The prototype (`src/compute/kernels/coop_matmul_f16.rs`) is a 64×64 output tile
from 512 threads (16 warps in a 4×4 grid, one 16×16 MMA each), 32-row reduction
block staged in f16 shared memory, f32 accumulator and f32 output. A naga
parse+validate unit test guards the WGSL.

**Measured (T4, reps=30, one submission per rep):**

| shape | coop f16 GFLOP/s | f32 sgemm4 GFLOP/s | coop/f32 | % of 65 TFLOP/s f16 peak |
|---|---:|---:|---:|---:|
| 4096×768×2048 | 1591.7 | 2252.2 | 0.71× | 2.4 % |
| 4096×2048×768 | 2642.5 | 2580.9 | 1.02× | 4.1 % |

**Correctness.** CPU oracle (64×32×64, f16 inputs): rel L2 9.9e-8, max abs
9.5e-7. Against the f32 kernel on the two shapes: rel L2 2.61e-4, max abs
1.3e-2 and 2.2e-2 (f16 input rounding). That is acceptable for an
inference/prefill path with a ~1e-3 relative contract; it is not a drop-in for
f32 training masters.

**Conclusion — a measured negative for speed.** The kernel is real tensor-core
code and the pipeline is accepted on sm_75, but at this tile it does not beat
the tuned f32 path (0.71× on one shape, a tie on the other) and reaches only
2.4–4.1 % of the 65 TFLOP/s f16 peak. The 64×64 tile is memory/occupancy bound:
one accumulator per warp, a shared-memory round trip for C, and two barriers per
32-row K block. A useful version needs 128×128-class tiles, several MMAs per
warp, and direct cooperative stores to global memory; the model shapes are also
dominated by 768-wide reductions, so operand traffic per FLOP is high.

**Integration cost.** Wiring it into `sgemm4`/matmul needs: an f16 shadow copy
of the weights (and an f16 activation cast for prefill), capability gating on a
16×16×16 f16/f32 config plus `SHADER_F16`, shape gating to the tile (M,N % 16,
K % 16), an f32 output buffer, and a precision-contract change for whichever
path uses it. Attention would need the same tile machinery plus a softmax
boundary in f32. None of that is done here; the f32 `sgemm4`/tuned path remains
the default and the fallback.

## Recommendation

**Keep** the f32 tuned kernels, unmerged until the operator accepts a neutral
result: the clean A/B is neutral within thermal drift (first pair a tie; no
regression), the kernel-level wins are real (NN +17 %, TN +37…113 % on the large
projection shapes), and `FERRISRES_SGEMM_TUNED=0` restores `sgemm4` exactly.
Do not advertise an end-to-end speedup from this branch.

## Not verified here

* The end-to-end A/B is neutral, not a win; the combined 1.8 % is confounded by
  the arm order and 81 °C drift. A longer alternating run would need active
  cooling to separate a <2 % effect.
* Backward-head kernel GFLOP/s (`4096×32768×768`, dh/dembed) are not in the
  kernel table; the step covers them but does not separate them.
* The first sweep's small-shape GFLOP/s ran repetitions in one compute pass;
  treat those absolute values as upper bounds (the head-sized single-dispatch
  numbers are sound).
* Coop-matrix numbers are for a fixed 64×64 prototype tile; no larger tile or
  direct global store was tried. The negative is for this kernel, not for
  `coop_mat16x16` on the T4 in general.
* No precision change was made to the f32 training path.
