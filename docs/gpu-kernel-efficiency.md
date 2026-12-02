# GPU training kernel efficiency

The GPU trainer's measured cost, what was changed, and how to reproduce the
numbers. All figures here were taken on the local Vulkan adapter (an Intel HD
530, Skylake GT2, iGPU). The T4 numbers are **not** measured — the Kaggle quota
is exhausted until 5 December. Every claim below says which device it came
from.

## How the numbers are produced

```bash
# per-kernel GPU time for one forward and one backward, plus per-phase wall time
FERRISRES_KERNEL_PROFILE=1 cargo run --release --example gpu_train_bench

# the same without the kernel table (10 steps is the T4 run)
FERRISRES_BENCH_STEPS=10 cargo run --release --example gpu_train_bench
```

`examples/gpu_train_bench.rs` builds the documented Small shape — hidden 768,
8 stored layers, 1 KV head, head_dim 48 (16 query heads), intermediate 2048,
vocab 32768, tied head, 2 visits, 2 experts (110,729,480 parameters) — on
synthetic tokens, then runs the real step: forward, logits readback, host
cross-entropy, backward, accumulate, Adam, reset. Overrides:
`FERRISRES_BENCH_STEPS`, `FERRISRES_BENCH_SEQ`, `FERRISRES_BENCH_WARMUP`,
`FERRISRES_BENCH_JSON`.

`FERRISRES_KERNEL_PROFILE=1` turns on `src/compute/profile.rs`. Each
instrumented compute pass writes a begin/end timestamp into one `QuerySet`
(4096 queries, the wgpu per-set cap); the range is resolved into a staging
buffer at each submission boundary and folded into a per-label total. There is
no per-kernel submit or poll, so a profiled run is the same command stream as
an unprofiled one. If the adapter has no `TIMESTAMP_QUERY_INSIDE_PASSES`, the
counter says so and nothing is recorded. Matrix products report achieved
GFLOP/s as `2·m·k·n / time`.

## Attribution before the changes

Local adapter, seq 128, one forward and one backward, total kernel time
5,806 ms / 7,944 ms. This shape was used for attribution because it is the
largest that fits the iGPU's memory while every kernel is exercised.

| kernel | calls | total ms | ms/call | GFLOP/s |
|---|---:|---:|---:|---:|
| attention_fwd | 16 | 2707.5 | 169.2 | – |
| tied_head_fwd | 1 | 2172.2 | 2172.2 | 3.0 |
| sgemm (2×2, forward NN) | 176 | 883.7 | 5.0 | 27.7 |
| rmsnorm_no_scale_fwd | 113 | 30.1 | 0.27 | – |
| mul_bcast / gqa / silu / add / rope | 305 | 10.0 | – | – |

| kernel | calls | total ms | ms/call | GFLOP/s |
|---|---:|---:|---:|---:|
| attention_bwd_a | 16 | 5295.2 | 330.9 | – |
| sgemm4_tn_dw | 176 | 721.5 | 4.1 | 33.9 |
| sgemm4_nt_da | 176 | 682.1 | 3.9 | 35.9 |
| tied_head_grad_a | 1 | 632.5 | 632.5 | 4.7 |
| tied_head_grad_b | 1 | 500.1 | 500.1 | 3.2 |
| attention_bwd_b | 16 | 20.5 | 1.3 | – |
| rmsnorm_no_scale_bwd | 113 | 37.5 | 0.33 | – |
| mul_bcast_grad_w | 97 | 19.2 | 0.20 | – |

Two facts decided the work:

1. **Attention was barrier-bound, not FLOP-bound.** The forward kernel ran one
   workgroup of 64 lanes per (t, head) and did a 6-level tree reduction with
   barriers for *every key*, so a row at seq 128 issued ~900 barriers for
   12.7 MFLOP: 0.075 GFLOP/s.
2. **The tied LM head and its gradients were scalar.** One invocation per
   logit with a strided global load per FMA (3 GFLOP/s forward, 3–5 GFLOP/s
   backward). At seq 1024 the head is 51.5 GFLOP forward alone, so this one
   kernel cost seconds.

The matmuls were already 4×4-blocked in backward (`sgemm4`) and 2×2-blocked in
forward; 32–36 GFLOP/s. The adapter's nominal f32 rate is about 0.37 TFLOP/s
(24 EUs × 8 lanes × 2 FLOP per clock at ~0.95 GHz), so that is roughly a tenth
of it — the peak is nominal, not measured, and the T4 run is what should
replace this estimate.

## Changes

| change | file | effect it targets |
|---|---|---|
| per-kernel timestamp profiling | `compute/profile.rs`, dispatch sites | attribution |
| attention fwd/bwd recompute the row in 64-key tiles; one lane owns one key's whole dot; a few hundred bytes of workgroup memory instead of a seq-sized score row | `autodiff/gpu_ops.rs` | attention |
| tied head + both gradients use the blocked GEMM (NT / NN / TN) | `autodiff/gpu_ops.rs`, `compute/kernels/sgemm4.rs` | head |
| forward matmul uses the 4×4-blocked kernel | `training/gpu_trainer.rs` | matmul |
| strided 4×4 register ownership so a warp broadcast-reads shared memory (removes a 4-way bank conflict on 8 loads/iteration) | `compute/kernels/sgemm4.rs` | matmul |
| `reset_accumulators` no longer zeroes 111 M parameters the next step overwrites | `training/gpu_trainer.rs` | per-step |

## Measured effect

Local adapter, same shape (seq 128), kernel time per phase:

| phase | before | after | speedup |
|---|---:|---:|---:|
| attention_fwd (16 calls) | 2707.5 ms | 110.9 ms | 24.4× |
| tied_head_fwd (1 call) | 2172.2 ms | 101.4 ms (`sgemm4_nt_head`) | 21.4× |
| forward matmul (176 calls) | 883.7 ms (2×2) | 571.7 ms (4×4) | 1.55× |
| attention_bwd_a (16) | 5295.2 ms | 152.1 ms | 34.8× |
| tied head dh (1) | 632.5 ms | 99.9 ms (`sgemm4_nn`) | 6.3× |
| tied head dembed (1) | 500.1 ms | inside `sgemm4_tn_dw` (177 calls, 773.1 ms, vs 176 calls, 721.5 ms) | |
| forward kernels total | 5806.4 ms | 824.2 ms | 7.0× |
| backward kernels total | 7943.9 ms | 1688.5 ms | 4.7× |

The attention rewrite had two stages; the numbers above are the final one. The
first stage (lane per key, row still in shared memory) took forward attention
to 516 ms and backward to 765 ms at this shape, so most of the 24×/35× is the
small-footprint tiling, and only 4.7×/5.0× is the lane assignment. At seq 512
the tiling stage alone is worth 1.1× on the step, because at that length the
kernel is already limited by K/V traffic rather than by barriers — see
*What is left*.

At seq 512 (the largest shape the iGPU's 4 GB of free memory ran without an
allocation failure), full step, one window, same adapter:

| phase | before | after |
|---|---:|---:|
| forward | 57 500 ms | 5 343 ms |
| backward | 20 921 ms | 8 519 ms |
| accumulate + Adam + reset | 938 ms | 592 ms |
| **step total** | **79 776 ms** | **15 564 ms** |

Step total on this adapter improved 5.1× at seq 512 and 4.9× at seq 128
(20 925 ms → 4 233 ms), with attention and the head both still present in the
after picture: at seq 512 the GEMMs are 6.2 s and attention 4.3 s of the 15.6 s
step.

## Parity

All of these ran on the local adapter. Relative L2 against the CPU reference:

| gate | result |
|---|---|
| `kernel_efficiency_parity::attention_real_shape_matches_cpu` — seq 1024, 16 heads, head_dim 48 | fwd 4.5e-7, dq 5.5e-7, dk 5.3e-7, dv 4.7e-7, probs 4.3e-7, ds 4.9e-7 |
| `kernel_efficiency_parity::tied_head_and_gradients_match_cpu` — 64×768×1024 | logits 2.2e-7, dh 2.3e-7, dembed 1.2e-7 |
| `kernel_efficiency_parity::blocked_sgemm_matches_2x2_on_training_shapes` — NN/NT/TN at five training shapes | 0.0 (bit-identical to the 2×2 kernel) |
| `gpu_train_ops::attention_causal_mask_and_gradients_match_cpu` | fwd/dq/dk/dv ≤ 6e-8 |
| `gpu_train_ops::attention_backward_64_lane_grid_matches_cpu` — seq 1/2/17/64, head_dim 64/128/256 | ≤ 7.2e-7 |
| `sgemm4_parity::blocked_sgemm_matches_the_existing_kernel` | < 1e-4 abs |
| `gpu_train_parity` (whole graph vs CPU oracle) | logits 1.9e-4 abs, gradient rel 5.1e-5 … 1.7e-4 |
| `gpu_refresh_parity` | pass (2 tests) |

The blocked GEMM is bit-identical to the 2×2 kernel because both accumulate
over the reduction index in ascending order; only the tiling changed, not the
summation order. The attention kernels are *not* bit-identical: the softmax
denominator is reduced in tile order, which is why the gate is 1e-5 relative
rather than exact.

## Verification record

- `cargo test --release --no-fail-fast`: **1750 passed, 0 failed, 2 ignored** in
  the library suite (the baseline count), plus 106 passed across the other
  binaries.
- `ternary_quantise_parity::device_and_host_quantise_agree_elementwise` failed
  once with a 1-ULP host/device difference (`-0.9039138` vs `-0.90391386` at a
  group boundary) in two whole-suite runs and passed 10/10 when run alone. That
  kernel and its test are unmodified by this branch (`git diff origin/main` is
  empty for both), so the flake predates this work; it is recorded here rather
  than rounded off.
- Ignored GPU gates, all run explicitly: `gpu_train_parity` (3),
  `gpu_train_learns` (3, loss 3.56 → 0.0026 over 200 steps, so the accumulator
  change did not break the update), `gpu_train_ops` (7), `kernel_efficiency_parity`
  (3), `sgemm4_parity` (1).

## What is left, and what it would take

Measured ceiling on the local adapter, after the changes, seq 512:

- **GEMM at 55–64 GFLOP/s** (≈15 % of this iGPU's f32 peak). The inner loop
  still issues 8 shared loads per 16 FMAs and the K tile is staged with scalar
  loads. A 128×128 tile with 8×8 registers and `vec4` shared arrays would halve
  the shared traffic per FMA; the bindings would have to require 16-byte-aligned
  rows, which every training shape satisfies but the tiny parity shapes do not,
  so it needs a scalar fallback.
- **Attention at ~2 GFLOP/s.** It is now bandwidth-bound: each (t, head)
  workgroup re-reads K and V for its row, so K/V traffic is `seq²·head_dim` per
  head. Processing 4–8 query rows per workgroup (a flash-style Q tile) divides
  that traffic by 4–8 and is the single largest remaining structural win. On a
  T4 (320 GB/s against this adapter's ~20 GB/s) attention is a much smaller
  fraction of the step, so the ordering of what to do next is device-dependent
  — which is why the T4 run measures before more is written.
- **bf16/f16 with f32 accumulation.** The adapter reports `SHADER_F16`, and
  the T4 does too. It would roughly halve both the FLOP time and the operand
  traffic for the GEMMs, at a 1e-3 relative tolerance rather than 1e-5 and a
  change to the precision contract's validation gate. Not attempted here.

Not in scope and not changed: the model, the optimizer update rule, ternary
weights, the checkpoint format.

## The 5 December T4 benchmark

```bash
FERRISRES_BENCH_STEPS=10 FERRISRES_BENCH_WARMUP=2 \
FERRISRES_BENCH_JSON=/kaggle/working/gpu_bench.json \
  cargo run --release --example gpu_train_bench
```

or, on the Kaggle image, `scripts/bench-gpu-kernels.sh`, which runs the same
command and prints the JSON summary. It reports adapter name, per-phase wall
times for 10 steps, tokens/s and the mean. Run it once on the pre-change commit
(`da4c76f`) and once on this branch to get the T4 relative figure; the local
relative figure above is not a substitute for it.
