# CubeCL as a FerrisRes compute backend — spike and effort estimate

**Status**: spike complete; rerun 2026-12-24 confirms the negative attention gate
**Date**: 2026-12-11 (rerun 2026-12-24)
**Scope**: is `tracel-ai/cubecl` a viable *compute backend for FerrisRes*, not a
separate training stack. No backend was implemented, nothing merged.

## 0. What was asked, and what was actually done

The question is whether FerrisRes's 127 WGSL `@compute` entry points can be
ported to CubeCL's `#[cube]` language so that one kernel source runs on CUDA
(T4), Vulkan/SPIR-V, WebGPU and CPU, replacing the wgpu-specific `GpuBuffer`,
`CommandEncoder`, pipeline/BindGroup construction and the wgpu-node autodiff
graph.

What this spike produced:

- A standalone crate (`/tmp/opencode/cubecl-spike`, also embedded in the Kaggle
  kernel) pinned to `cubecl 0.11.4` + `cubek 0.3.1` with the CUDA runtime.
- **Three hand-ported `#[cube]` kernels**: tiled f32 SGEMM, RMSNorm, Adam.
- Two CubeK *reference* kernels (f16 matmul, flash attention) used only as the
  "what a mature kernel library gives you" number, never as a dependency
  assumption.
- A CPU-reference parity check for each ported kernel.
- **Measured T4 results**: f16 matmul ~6.35 TFLOP/s with `mma.sync` on `sm_75`,
  ported f32 SGEMM 0.5–1.0 TFLOP/s on the first run and 1.25–1.30 TFLOP/s on
  the 2026-12-24 rerun (tuned wgpu `sgemm4` is 1.26–2.90 TFLOP/s on the same
  shapes), RMSNorm at ~80 % of bandwidth, Adam ~12.1 ms for 111 M params, and
  a CubeK attention that does *not* use tensor cores (0.42 TFLOP/s f16 SIMT;
  best rerun hand/framework path 1.2–1.4 TFLOP/s, still under the 3 TFLOP/s
  gate and with no backward) — the finding that moves the project gate.
- This estimate, with the kernel inventory counted from source.

## 1. Measured evidence

Everything in this section is either **measured here** (command + result) or
explicitly marked **inferred**.

### 1.1 Build on a driver-only box (measured, local)

| Item | Result |
|---|---|
| Pinned versions | `cubecl =0.11.4`, `cubecl-runtime =0.11.4`, `cubek =0.3.1` (features `matmul`, `matmul-tiled`, `matmul-multi-level`, `attention`, `stdlib`), `half =2.7.1` |
| Rust | 1.100.0 (workspace toolchain); crates are `edition = 2024`, MSRV 1.95 |
| CUDA SDK | **not needed at build time**. `cubecl-cuda 0.11.4` compiles PTX through `cubecl-llvm` + loads it with `cudarc` (`fallback-dynamic-loading`), so the driver's JIT is enough. `nvcc`/`ptxas` are not invoked. |
| Hidden build dependency | `cubecl-llvm`'s build script downloads a **315 MB prebuilt LLVM 23.1.0** from `github.com/tracel-ai/tracel-llvm` into `~/.local/share/tracel/` and runs its `llvm-config`. Builds therefore need network access and a glibc host. |
| NixOS | **fails out of the box**: the downloaded `llvm-config` is a generic glibc binary, so the build stops with `Could not start dynamically linked executable … /bin/llvm-config`. Workaround used here: `patchelf --set-interpreter` + `--set-rpath` to the nix glibc/libstdc++, after which `cargo check` completes. This is a CI/packaging cost, not a correctness problem, and it is invisible on a normal glibc image (Kaggle, Ubuntu CI). |
| Compile result | `cargo check` clean after one fix (a missing `+ Scalar` bound on a generic upload helper). Full dependency stack (cubecl, cubecl-core, cubecl-ir, cubecl-llvm, cubecl-cuda, cubek, cubek-matmul, cubek-attention) compiles. |
| Release build | `cargo build --release` finished in **11 m 51 s** on 4 shared cores; 166 MB binary. It is the exact command the Kaggle kernel runs, so the build path is proven, not assumed. |
| Runtime deps | The binary needs only the driver: on a GPU-less host it dies at `cudarc` load with *"Unable to dynamically load the `cuda` shared library"*, i.e. no `libcudart`/`libnvrtc`/`nvcc` requirement at start-up. |

### 1.2 Measured on a Tesla T4 (CUDA backend, sm_75)

Kernel: `sectionme/cubecl-ferrisres-t4-spike` (version 3), Kaggle T4 (40 SMs,
64 KiB shared, driver-only, no CUDA SDK) with `rustc 1.100.1`; `nvcc` and
`ptxas` both absent (`command -v` empty), `libcuda` resolved by `cudarc`.

Build on the Kaggle box: **580 s** cold (315 MB LLVM download + full release
build); program run: **31 s**. The kernel ran twice; where the two runs
disagree the range is shown.

| What | Shape | Measured | Against peak |
|---|---|---|---|
| **Ported** f32 tiled SGEMM | 4096×768×2048 | 526–1008 GFLOP/s | 6.5–12.4 % of 8.1 TF/s |
| **Ported** f32 tiled SGEMM | 4096×2048×768 | 556–584 GFLOP/s | 6.9–7.2 % |
| **Ported** f32 tiled SGEMM | 4096×768×768 | 983–997 GFLOP/s | 12.1–12.3 % |
| **Ported** RMSNorm | 512×768 | 254–267 GB/s | ≈80 % of 320 GB/s |
| **Ported** Adam, 111 M f32 params | 1 step | 12.1 ms, 256 GB/s, 1.78 GB device | bandwidth-bound |
| CubeK f16 GEMM (reference) | 4096×768×2048 | **6344 GFLOP/s** | 9.8 % of 65 TF/s |
| CubeK f16 GEMM (reference) | 4096×2048×768 | 4282 GFLOP/s | 6.6 % |
| CubeK f16 GEMM (reference) | 4096×768×768 | 3672 GFLOP/s | 5.6 % |
| CubeK attention f32 | h16, s4096, d48 | 520 ms, **0.10 TFLOP/s** | — |
| CubeK attention f16 | h16, s4096, d48 | 123 ms, **0.42 TFLOP/s** | — |

Parity against CPU references (same process, same seeds):

| Check | Result |
|---|---|
| ported SGEMM 96×80×96 (non-tile-aligned) | max abs **2.6e-8**, rel **2.4e-7** |
| ported RMSNorm | max abs **1.0e-7** |
| ported Adam, first 4096 params after 4 steps | max abs **7.5e-9** (bit-level agreement in f32) |
| CubeK f16 GEMM 64×64×64 vs f32 CPU | max abs 3.1e-5, rel **3.2e-4** (f16 input rounding) |
| CubeK attention 2×64×d48 | max abs **1.0e-8** |

Device and tensor-core evidence (measured from `client.properties()` and from
PTX dumped with `CUBECL_CUDA_DUMP_PTX`):

- `device_name = Tesla T4`, `compile_fingerprint = ptx_sm75`, 40 SMs,
  `max_shared_memory = 65536`, plane 32, `load_width = 128`, no `copy_async`.
- Hardware MMA table: **one** `mma` instruction — `16x8x8 f16×f16→f32` — plus
  six CMMA shapes (`16x16x16`, `8x32x16`, `32x8x16`, and their f16-accumulate
  variants). `select_cmma_tile` for f16→f32 returns `16x16x16`; for f32 it
  returns **none**, i.e. there is no f32 tensor-core path on sm_75 and the
  backend says so.
- Dumped PTX: 6 kernels, **all `.target sm_75`**; the two CubeK f16 matmul
  kernels contain `mma.sync.aligned.row.row.m16n16k16.f32.f32` (16 and 8
  occurrences). The **f16 attention kernel contains 0 `mma.sync`** — it is SIMT,
  which is why it runs at 0.42 TFLOP/s. The ported f32 SGEMM, RMSNorm and Adam
  kernels also contain 0 (by construction).
- JIT cold start (first launch, includes compile + module load): ported SGEMM
  **260 ms**; CubeK matmul **5–349 ms** depending on shape (the 768×768 shape
  hit cache, the 4096×2048×768 shape compiled two variants); CubeK attention
  **6.3–6.4 s** for h16/s4096/d48. Attention's cold start is the deployment
  problem, not matmul's.

### 1.3 Attention gate (hand-written f16 CMMA, production shape)

Kernel: `sectionme/cubecl-attention-gate` (versions 1 and 2), T4, no other
compute process on the card (`nvidia-smi --query-compute-apps` empty), temp
46 °C, power peak 52.5 W, SM clock sampled during the run: min 300 / median 795
/ **max 1590 MHz** (the median includes idle gaps between the 5 timed launches).

Shape: batch 1, seq 4096, 16 query heads, **1 KV head**, head_dim 48, causal,
f16 in, f32 accumulate + out, online softmax. One warp = 16 query rows.

| Config | Time | TFLOP/s |
|---|---|---|
| one head/CTA, q-tile 64, kv-tile 16 (best) | 23.24 ms | **1.109** |
| one head/CTA, q-tile 32, kv-tile 16 | 35.72 ms | 0.722 |
| one head/CTA, q-tile 128, kv-tile 16 | 90.69 ms | 0.284 |
| 4 heads/CTA (MQA batched), kv-tile 64, Q fragments hoisted | 37.82 ms | 0.682 |
| 2 heads/CTA, kv-tile 64 | 35.56 ms | 0.725 |
| 1 head/CTA, kv-tile 64 | 40.47 ms | 0.637 |

- Parity vs f32 CPU reference (causal, 4 heads x 64 rows x d48):
  **rel L2 2.25e-4**, max abs **2.79e-5** — inside the 1e-3 gate.
- PTX: `mma.sync.aligned.row.col.m16n16k16.f32.f32`, 6 instructions in the
  kv-16 kernel and 24 in the kv-64 kernel, `.target sm_75`, `ldmatrix` **0**.
- Cold compile: 58–275 ms per config.

**Gate result: 1.109 TFLOP/s. Below the 2 TFLOP/s "another iteration" bar, so
the recommendation is STOP (negative on the 3 TFLOP/s gate).** The reuse
redesign written after that result compiles but has no measurement, so it does
not change the verdict; a startup `NameError` in one harness (my bug: template
surgery deleted the `log`/`run` helpers) is likewise not a kernel result and the
1.109 stands until a valid run replaces it.

Why the rewrite did not help (measured and inferred, separated):

- *Measured*: batching 4 heads per CTA against one staged K/V tile made it
  **slower** (0.68–0.73 vs 1.11 TFLOP/s).
- *Measured*: K/V traffic cannot be the limiter. For q-tile 64 the whole job
  reads ~400 MB of K/V (~1.3 ms at 320 GB/s, ~5 % of 23 ms), and the entire
  K+V for one head is 786 KB, which fits in the T4's 4 MB L2. The operator's
  hypothesis (16x K/V reload) is real in the code but worth ~5 %, not 16x.
- *Inferred* (not profiled): widening the score tile to kv=64 makes the shared
  row stride 64 f32 = a multiple of the 32-bank width, so the 16 active lanes
  in the softmax hit the same banks and serialize; the kv=16 build had 2-way
  conflicts. That is the most plausible cause of the 1.6x regression. The fix
  would be padding the row stride to a non-multiple of 32 while keeping 16-byte
  fragment alignment (e.g. 72 halves), plus keeping S in registers.
- **ldmatrix is available and is *not* the lever.** `cmma::Matrix::load_matrix`
  is public API and registers `LdMatrixOp`, `cubecl-cuda` advertises `ldmatrix`
  for f16/bf16 when the arch is >= 75, and `cubecl-llvm` lowers it to
  `llvm.nvvm.ldmatrix.sync.aligned.m8n8.x*` (`nvptx/matrix.rs`), with CubeK's
  `LoadMethod::LoadMatrix` as the reference path. But the measured CubeK f16
  matmul on this same T4 reaches **6.34 TFLOP/s with 0 `ldmatrix`**, while this
  attention kernel has 0 `ldmatrix` and 1.109 TFLOP/s. The difference is reuse:
  the matmul inner loop runs 2.0 mma per fragment load (4x4 tile reuse), this
  kernel 0.43. So a `load_matrix` rewrite alone would not reach the gate.
- A reuse redesign (two 16-row blocks per warp, so one K fragment feeds two MMA
  and one V fragment feeds two: 1.5 mma per load) is implemented in
  `src/bin/attn_reuse.rs` and compiles, but had not been measured at the time
  of the first run because the Kaggle push path was wedged (see below). It was
  measured in the 2026-12-24 rerun: 1.234 TFLOP/s, still below the gate.
- The remaining gap to 3 TFLOP/s is instruction-level: with `ldmatrix` never
  emitted, every fragment load is a set of per-lane shared loads, and there are
  as many fragment loads as `mma` instructions in the inner loop (14 loads per
  12 mma at kv=32). A fragment-reuse redesign (S in registers, larger tiles,
  double-buffered K/V) is a multi-day job, not a tuning pass.

How to read this, corrected with the 2026-12-24 rerun and the later T4 wgpu
f32 SGEMM sweep (`docs/gpu-sgemm-t4.md`): CubeCL on T4 is **real and
numerically sound**, but the original "0.5 TFLOP/s wgpu f32 baseline" was
stale and the comparison it implied does not hold. On the same T4, tuned wgpu
`sgemm4` measures **1.26–2.90 TFLOP/s f32** across the training shapes
(`4096×768×2048`: 2.905; `4096×2048×768`: 2.425; `4096×768×768`: 1.260),
while CubeCL's ported f32 SGEMM measured 1.25–1.30 TFLOP/s in the rerun: wgpu
is faster on the large f32 shapes and tied on the smallest. CubeCL's real win
is f16 tensor cores (CubeK f16 GEMM ~6.35 TFLOP/s vs the wgpu cooperative-matrix
prototype 1.59–2.64 TFLOP/s). It does **not** reach cuBLAS: 9.8 % of the
65 TFLOP/s tensor peak means the tensor cores are engaged but the tiling and
autotune are far from tuned. Attention is the weak point: CubeK's attention is
15× slower than its own matmul on the same card, does not emit tensor-core
instructions at this shape on sm_75, and the rerun's best hand/framework
attention result was 1.2–1.4 TFLOP/s (still below the 3 TFLOP/s gate, with the
model's ~287 ms/call wgpu forward as only a f32 SIMT reference).

Caveat: the same shape varied by up to 1.9× between two runs on this shared T4
(526 vs 1008 GFLOP/s for 4096×768×2048 on the first run; 1251–1300 GFLOP/s on
the rerun), with no clock lock available. Treat the first-run f32 numbers as
noisy and use the rerun/wgpu sweep where they exist.

### 1.4 What the ported kernels cost to write (measured here)

| Kernel | `#[cube]` lines | Compile iterations | Notes |
|---|---|---|---|
| tiled f32 SGEMM (32×32 tile, 16-deep k, 4×4 per thread, shared-memory staging) | ~95 | 1 fix | Direct analogue of in-tree `sgemm4`/`coop_matmul`. Needs `Shared::<[f32]>::new_slice`, `sync_cube`, `Array`, `UNIT_POS_X/Y`, `CUBE_POS_X/Y`, explicit bounds masks for non-tile-aligned shapes. |
| RMSNorm (row per cube, 256-lane reduce) | ~35 | 0 | The "easy class" port; same shape as `rmsnorm_main`. |
| Adam (fused elementwise, 4 buffers) | ~25 | 0 | Same shape as `adam_update`. |
| f16 tensor-core GEMM | 0 (CubeK) | — | Used as reference; a hand port would need `cmma::Matrix` + shared-memory staging (`cmma::load` requires a 16-byte-aligned shared slice) — the CubeK `whitebox_fragment` variant is the template. |

So: **elementwise/norm/optimiser kernels port in hours each**; **matmul/attention
port in days each** because the staging (shared memory, ldmatrix/cmma fragments,
double buffering) is where the WGSL versions' 5,148 lines of WGSL actually live.

### 1.5 Capability/diagnostic surface CubeCL exposes (measured from source)

From `client.properties()`: `identity.name`, `identity.fingerprint` (the compile
target, e.g. `ptx_sm75`), `hardware.num_streaming_multiprocessors`,
`hardware.max_shared_memory_size`, `hardware.max_units_per_cube`,
`features.matmul.cmma` / `.mma` (per-instruction `m,n,k` and element types),
`features.matmul.ldmatrix`/`stmatrix`, `features.copy_async`,
`features.tma`, plus `select_cmma_tile()` which resolves the largest hardware
MMA tile for a dtype triple. This is a **richer** capability query than
`GpuCapabilities` gets from wgpu today, and it is what a dispatch table needs.

### 1.6 Framework path retry (measured: 1.300 TFLOP/s, still below the gate)

The earlier gate hand-wrote the CMMA kernel. That is not the only option:
`cubek-attention 0.3.1` (already the pinned version) ships its own
FlashAttention forward with a `BlackboxAccelerated` strategy. That routine
composes `cubek-matmul`'s multi-level engine and selects CMMA from the device's
advertised `features.matmul.cmma` set (`find_instruction_size`), i.e. it is the
framework's SOTA path rather than a bespoke kernel.

Measured on a T4, 2026-12-11 (`sectionme/ferrisres-clean-ab-t4` v8,
`b1 h16 s4096 d48`, causal, f16):

| strategy | ms | TFLOP/s |
|---|---:|---:|
| `BlackboxAccelerated` p4 | 19.833 | **1.300** |
| `BlackboxAccelerated` p1, sq2 | 24.509 | 1.052 |
| `BlackboxAccelerated` p1, skv2 | 22.369 | 1.152 |
| `BlackboxAccelerated` p2 | 29.541 | 0.873 |
| `BlackboxAccelerated` p1 | 38.587 | 0.668 |
| seq 1024, p1 | 1.475 | 1.093 |

The device advertises six f16 CMMA shapes (`m8n32k16`, `m16n16k16`,
`m32n8k16`, `ptx_sm75`; 40 SMs), so the instructions are present and selected.
The limit is not the instruction or the framework: it is the same staging and
fragment-reuse bottleneck the hand-written kernel hit. CubeK's separate f16
matmul reaches 6.34 TFLOP/s on this T4 with 2.0 MMA per fragment load; attention
here is far below that.

Verdict: **1.300 TFLOP/s, below the 3 TFLOP/s gate. Do not fund a CubeCL/CubeK
attention backend.** The forward is only part of a training backend in any case:
`cubek-attention 0.3.1`'s `backward` module is scaffolded (`todo!()`), and in
full attention the backward (`attention_bwd_a` ~10.8 s) dominates the step.

The remaining attention lever is algorithmic (a larger sliding window or a
block-sparse pattern with a real long-context policy), not a framework swap.

### 1.7 Independent rerun (2026-12-24): verdict unchanged

Kernel: `sectionme/ferrisres-cubecl-cubek-rerun-2026-12-22` (version 2, COMPLETE),
branch `spike/cubek-rerun-20261222` at commit `dda6898a`, Kaggle Tesla T4,
`ptx_sm75`, 40 SMs, six f16 CMMA shapes. The standalone crate carries a
`Cargo.lock` pinning `llvm-sys 231.0.4` (newer `231.0.6` breaks
`pliron-llvm 0.19.0`). Build: 598 s cold, all four binaries rc=0; kernel wall
time 679.8 s.

| Measurement | 2026-12-11 | 2026-12-24 rerun |
|---|---:|---:|
| CubeK `BlackboxAccelerated` p4 (best) | 1.300 TFLOP/s | **1.405 TFLOP/s** (18.350 ms) |
| CubeK `BlackboxAccelerated` p2 | 0.873 | 1.266 TFLOP/s (20.352 ms) |
| Hand-written gate best (`attn_gate` v2, w4/kv64) | 0.682 | **1.199 TFLOP/s** (21.496 ms) |
| Reuse redesign w2/kv16 (first measurement) | not measured | **1.234 TFLOP/s** (20.887 ms) |
| Ported f32 SGEMM (3 shapes) | 526–1008 GFLOP/s | **1250.7–1300.0 GFLOP/s** |
| Ported RMSNorm 512x768 | 254–267 GB/s | 272.1 GB/s |
| Ported Adam 111 M f32 | 12.1 ms | 12.131 ms, 256.2 GB/s |
| CubeK f16 attention (SIMT) | 123 ms / 0.42 TFLOP/s | 124.066 ms / 0.42 TFLOP/s |
| CubeK f32 attention | 520 ms / 0.10 TFLOP/s | 522.598 ms / 0.10 TFLOP/s |

Parity is unchanged and inside tolerance: f32 SGEMM max abs 2.61e-8 (rel
2.40e-7), RMSNorm 1.04e-7, Adam 7.45e-9, CubeK f16 GEMM rel 3.25e-4, CubeK
attention 1.02e-8; both hand attention kernels report causal rel L2 2.25e-4 and
max abs 2.79e-5. The reuse redesign is numerically correct and modestly faster
than the hand-written gate configuration (1.234 vs 1.199 TFLOP/s), but remains
well below the 2 TFLOP/s retry bar and 3 TFLOP/s go gate. The CubeK framework
path improved to 1.405 TFLOP/s and its backward is still `todo!()`.

Corrected against T4 wgpu (`docs/gpu-sgemm-t4.md`): wgpu `sgemm4` f32 measures
1.260–2.905 TFLOP/s on the same shapes, so CubeCL's f32 SGEMM does not beat it;
CubeCL wins clearly only on f16 GEMM (~6.35 TFLOP/s vs wgpu coop prototype
1.59–2.64 TFLOP/s). The attention win is kernel-only, f16-vs-f32, and lacks a
backward, so it is not a training backend.

**Rerun verdict: NEGATIVE, unchanged — do not fund a CubeCL/CubeK attention
backend.** Keep the portable wgpu path.

## 2. Kernel inventory and mapping

**Counting method** (reproducible, and the count to use):

- `grep -rho '@compute' --include='*.rs' src | wc -l` → **127 entry points
  across 36 files**. This is the basis for this estimate.
- Of those, **33 are in `src/autodiff/gpu_ops.rs`** (one WGSL constant each:
  `SILU_MUL_BWD`, `ATTENTION_BWD_A/B`, `EMBEDDING_BWD`, `ROPE_BWD`,
  `RIROPE_BWD`, `GQA_EXPAND_BWD`, `MUL_BCAST_GRAD_*`, `ROW_GATHER`,
  `ROW_SCATTER`, …) and **9 in `src/autodiff/backward.rs`** (`matmul_grad_a/b`,
  `softmax_grad`, `relu_grad`, `rmsnorm_grad`, `loss_stats`, `loss_grad`,
  `scatter`, `sum_rows`). So **42 of the 127 are backward kernels that already
  exist** (44 counting the two block-summary backward entries in
  `src/model/model_mapper.rs`) — for those the work is *porting*, not design.
- Older figures: 76 distinct `*_WGSL` constant *names* (77 sites, because
  `ROPE_WGSL` exists in two modules) and 90 entry points counted only inside
  those named constants; 68 `ShaderSource::Wgsl` call sites is a *pipeline*
  count, not a kernel count. The 127 count depends on no naming convention at
  all (plain `@compute` occurrences in `src`), which is why it is the basis.
- Body size: **5,148 lines of WGSL** in the named constants; 15,367 lines of
  host Rust in `src/compute/kernels`.

| Class | Entry points | Fit in CubeCL | CubeK reference | Size |
|---|---|---|---|---|
| **Autodiff backward** (gpu_ops 33 + backward 9 + block-summary backward 2) — **already implemented** | 44 | **Port, don't design.** All are elementwise/scatter/reduce shapes on top of matmul. The hard ones (`ATTENTION_BWD_A/B`, head-chunked scratch) are the same staging problem as forward attention. `EMBEDDING_BWD` needs atomics (CubeCL's `Atomic<T>` container has `fetch_add`). | none | M (port) |
| **SGEMM family** (`SGEMM`, `SGEMM4`, `SGEMM4_TN`, `COOP_MATMUL`, `MATMUL`, tiled, double-buffered) | 10 | **Needs work.** f32 SIMT ports directly (this spike). The f16 tensor-core path needs `cmma::Matrix` + shared-memory staging; on sm_75 the instruction is `m16n8k16`/`m16n8k8` f16→f32. | `cubek-matmul` | L |
| **Attention** (prefill, flash-decode ×3, paged, GQA expand, hull-kv, inter-block, block-summary, circular KV, resident attn) | 19 | **Needs work.** Online softmax + masking + GQA + paged KV is the biggest block. `varlen` is *not* a gap: training uses fixed packed 4096-token windows, so only the causal mask is needed. | `cubek-attention` | L |
| **Ternary / quant** (`TERNARY_PACKED`, sparse ternary, quantise, pack, turboquant ×6, quant GEMV) | 13 | **Needs work, partly blocked.** Bit-packing into `u32` does not map 1:1 from WGSL and `TERNARY_PACKED_WGSL` is the most complex kernel in the tree (352 lines). STE itself is CPU-side (`training/ternary.rs::ste_gradient`), so the *training* path needs the forward matmul + graph scale grads only. | none | L |
| **Elementwise / fused** (`add/scale/copy/relu/gelu/mul`, resident swiglu/add, embedding) | 9 | **Direct.** Same shape as the Adam port. | none | S |
| **MoE** (gather/up/down/accumulate, gating, top-k) | 6 | **Needs work, but forward+backward exist** (`MoEGather` gradient, `router_top1_backward`, expert grads). Grouped GEMM + scatter with dynamic shapes; no library support. | `cubek-matmul` per expert | M–L |
| **RoPE / masks** (rope fwd, yarn, resident rope, causal mask) | 6 | **Direct.** Pure elementwise index math. | none | S |
| **Optimizer / loss** (adam, scale update, scale momentum) | 5 | **Direct.** Adam ported here. | none | S |
| **Norm** (rmsnorm fwd + resident) | 3 | **Direct.** Ported RMSNorm here; `Shared` + `sync_cube`. | none | S |
| **Softmax** (fwd + grad + stats) | 3 | **Direct.** Tree reduce maps to `sync_cube`/plane ops. | `cubek-reduce` | S |
| **Media / inference extras** (FFT radix-2, conv3d, im2col, patch embed, video compression, tome merge) | 9 | **Mixed.** im2col/conv/patch-embed are index math (M); FFT radix-2 is butterfly shared memory (L); video compression and tome merge do not need to move for training. | none | M–L |

Sum: 44 + 10 + 19 + 13 + 9 + 6 + 6 + 5 + 3 + 3 + 9 = **127**.

**Reading**: 42 backward entries are porting work on code that already exists;
~20 forward entries are S (one day each); the training-critical M/L block is
matmul (10) + attention (19) + ternary/quant (13) + MoE (6) ≈ 48 entries, of
which the *new-design* risk is the f16 tensor-core matmul and the attention
variants.

### 2.1 Real gaps (not in the tree today)

These are things the estimate must *add*, and they are all small relative to
the port:

- **Gradient clipping is dead config.** `training/mod.rs:256`
  `gradient_clip_norm: f32` (default 1.0) is never read, and there is no GPU
  norm-reduce/clip-scale kernel. Needs one reduction + one scale kernel
  (~2 days), and a decision about clipping before or after accumulation.
- **AdamW / decoupled weight decay is absent.** No `adamw` or `weight_decay`
  anywhere. The GPU optimiser is Adam only; adding decoupled decay is a 3-line
  change to `adam_update` plus config (~1 day), but it changes the loss curves,
  so it needs its own parity run.
- **No f16/BF16 cast or mixed-precision kernels on main.** `Features::SHADER_F16`
  is *requested* in `compute/adapter.rs` but no kernel uses it; `COOP_F16_WGSL`
  is in flight on a branch; BF16 shadows in `training/bit_moe.rs` are host-side.
  A CubeCL backend gets f16 casts almost free (the dtype is a kernel parameter),
  but the *policy* (master weights in f32, compute in f16, where to round) is new
  work and must be explicit because sm_75 has no BF16.
- **Reductions exist only inline.** `reduce_sum/max` and `argmax` are inlined in
  softmax/attention/quant shaders; there is no standalone primitive. CubeCL has
  plane/shared reductions, so this becomes a utility (S) — not training-critical
  (sampling argmax is CPU).
- **Not a gap**: varlen/padding (fixed packed 4096-token windows), SwiGLU/SiLU
  backward (`SILU_MUL_BWD` + `NodeKind::SiluMul`), embedding backward
  (`EMBEDDING_BWD` atomic scatter-add), causal/GQA attention backward
  (`ATTENTION_BWD_A/B`, RiRoPE backward), MoE backward, and STE/ternary
  (`ste_gradient`, `shadow_weights.rs`, `bit_moe.rs`) — all implemented.

## 3. Backend integration work

### 3.1 What CubeCL gives you

- `Client`: device + stream, buffer create/`read`, `sync`, `exclusive` device
  access. Buffers are `server::Handle`s with a size; `TensorHandle` adds shape,
  strides and dtype.
- `#[cube(launch)]` / `launch_unchecked`: dispatch with `CubeCount`/`CubeDim`, no
  hand-written pipeline, BindGroupLayout, BindGroup or ShaderModule. Today
  FerrisRes on `main` has 69 `create_command_encoder`, 68 `create_shader_module`,
  75 `create_compute_pipeline`, 77 `create_bind_group` and 79
  `begin_compute_pass`/`dispatch_workgroups` call sites (`grep -o` counts over
  `src`), all of which CubeCL removes from the kernel author's path.
- JIT compile store with a disk cache keyed by kernel + device fingerprint, and
  `environment::bundle()` to ship a *warm* autotune/compile cache for
  deployment (cold-start mitigation).
- Runtime selection via `Device::{Cuda,Hip,Metal,Wgpu,Cpu}` + `DeviceId`, and a
  capability table per device.
- Memory pools (`memory_management`), throughput/roofline probes, and
  `select_cmma_tile`.

### 3.2 What must be built (and is not in CubeCL)

1. **`ComputeBackend` boundary** — an enum, not a per-op trait (the repo's ADR
   `docs/architecture/adr-backend-abstraction.md` already rejected a per-op
   trait for good reasons, and that reasoning survives): `alloc(size)`,
   `upload(&[u8]) -> Buffer`, `download(Buffer)`, `launch(Op, args, shape)`,
   `sync()`. Estimate **1–2 eng-weeks** for the boundary + a wgpu impl that is a
   thin façade (it is the only place `GpuBuffer` is constructed).
2. **Funnel the 69 `create_command_encoder` sites** through
   `backend.launch(...)`.
   Mechanical but wide: **3–4 eng-weeks**, and it is the merge-conflict-heavy
   part.
3. **Graph executor split** — `autodiff/graph.rs` has **26 `NodeKind` variants**
   and `gpu_ops.rs` has 32 public op functions. Split "graph records ops" from
   "executor runs ops"; the wgpu executor stays, a CubeCL executor is added.
   **2–3 eng-weeks**.
4. **CubeCL executor kernels** — the inventory above: **6–10 eng-weeks** for the
   training-critical subset, **+8–12 eng-weeks** for full parity including MoE,
   ternary/quant and media.
5. **Runtime selection + capability mapping** — `GpuCapabilities` today is
   wgpu-feature-shaped; map it to `cubecl::Device` + `properties()` and keep the
   dispatch plan. **1 eng-week**.
6. **JIT/cache deployment** — cold-start budget per shape, bundle export in the
   packaging scripts, cache key stability across upgrades. **1–2 eng-weeks**.
7. **Parity harness** — the piece that decides whether this is safe: for every
   entry point, run WGSL and CubeCL on the same seeds and assert per-op maximum
   absolute/relative error, plus a full training-step parity test. **2–3
   eng-weeks** (it also becomes the regression net for the migration).

## 4. Staged plan

| Milestone | Contents | Estimate | Gate |
|---|---|---|---|
| M0 (this spike) | build + capability table + 3 ported kernels + parity on CPU refs | **done** (measured) | does CubeCL even build and run on T4 — **yes** |
| M1 | `ComputeBackend` boundary + wgpu façade + SGEMM/RMSNorm/Adam on CUDA behind a flag | 3–4 wk | T4 f32 SGEMM ≥ 4× the tuned wgpu `sgemm4` (1.26–2.91 TFLOP/s on the same shapes) at full-model shapes, parity ≤ 1e-4 rel; the stale 0.5 TFLOP/s baseline is not a valid gate |
| M2 | f16 tensor-core matmul (`mma.sync` m16n16k16 works today), attention fwd (19 entries), softmax, rope, loss | 5–7 wk | forward pass matches WGSL; **attention must beat the measured 0.42 TFLOP/s** — CubeK's attention emits no tensor-core instructions on sm_75, so this is hand-written work, not a library call |
| M3 | port the 42 existing backward kernels + optimizer + checkpoint I/O, single-GPU training step at parity | 4–5 wk | 100-step loss curve matches within noise |
| M4 | MoE (6), ternary/quant (13), media extras; Vulkan + CPU backends for the same sources | 8–11 wk | per-class parity matrix green |
| M5 | deployment: warm-cache bundle, cold-start budget, CI, packaging | 2–3 wk | cold start ≤ 2 s on T4 |
| M6 | the gaps from §2.1: grad-clip reduction, decoupled weight decay, f16 policy + cast kernels, reduce/argmax primitives | 1–2 wk | clip/decay f16-parity tests |

**MVP ("usable training backend on T4") = M1+M2+M3+M6 ≈ 13–18 engineer-weeks**
(≈3–4 months for one strong Rust/GPU engineer, or ~2 months for two in
parallel if the kernel ports are split from the plumbing).

**Critical path** is M2's attention: the measured CubeK attention is SIMT
(0.42 TFLOP/s f16) and costs 6.4 s to compile, so a training backend needs a
hand-written f16/CMMA attention, which is the single largest kernel task in the
plan. M3's port of the 42 existing backward kernels is mechanical but wide.

**What makes the estimate wrong**: (a) if the T4 run shows CubeCL's f16 GEMM is
not clearly faster than the existing WGSL cooperative-matrix path, M1's gate
fails and everything downstream is moot; (b) if backward parity requires
bit-exactness (it needs a tolerance decision — f16 accumulation order differs);
(c) CubeCL API churn forcing a re-port mid-migration (see §5.1).

## 5. Risks

1. **Alpha API churn (highest)**. Observed first-hand: `cubek 0.3.1` pins
   `cubecl 0.11.1`, `cubek 0.4.0-pre.3` pins `=0.12.0-pre.3`, and between them
   the matmul launch surface changed shape (`InputBinding`/`TensorBinding`
   unified tensors, `Strategy` enum). Pinning is mandatory; upgrading is a
   deliberate task, not a `cargo update`.
2. **Tensor cores are not portable**. CMMA/MMA exist on CUDA, HIP and Metal;
   Vulkan has `cube_mma` on some devices; **WGSL/WebGPU and CPU have none**.
   "One kernel source, best backend" is true, but *performance* is not
   portable: on WebGPU the same source runs at f32 SIMT speed. Measured on the
   T4 itself, the same CubeK attention kernel at f16 emitted **zero**
   tensor-core instructions, so even on CUDA the dtype/shape can silently drop
   you to SIMT (0.42 TFLOP/s). That is exactly today's situation, so it is not
   a regression — but it is not the win either.
3. **T4 is FP16-only** (no BF16). All f16 kernels must accumulate in f32 and
   the numerics policy has to be explicit; f16 parity tolerances are ~1e-2
   relative, not 1e-4.
4. **JIT cold start (measured)**. First launch: 260 ms for the ported SGEMM,
   5–349 ms for CubeK matmul by shape, **6.3–6.4 s for attention** at
   h16/s4096/d48. The attention compile is long enough to matter in a training
   run that spawns workers per shape. `environment::bundle` is the mitigation,
   and it binds cache validity to the cubecl version and device fingerprint, so
   every upgrade invalidates it.
5. **Memory ownership**. CubeCL owns allocation and pooling; FerrisRes currently
   keeps weights outside the graph and adds them as parameter nodes with shared
   `wgpu::Buffer` handles. The equivalent (handles shared across nodes, one pool,
   no aliasing writes) has to be re-established, and `read`/`sync` semantics are
   different (explicit `client.sync()`).
6. **Performance portability** is unproven beyond matmul: reductions and
   elementwise kernels are bandwidth-bound and should port ~1:1, but the
   autotuner chooses tiles per device, so every shipped shape needs a warm cache
   or a cold-start budget.
7. **Two GPU stacks during migration**. wgpu and CubeCL can coexist (both talk
   to the driver), but two memory pools and two queues on one 16 GB T4 during
   migration is a real OOM risk; the flag has to be per-process, not per-op.

## 6. Recommendation

**Attention gate: NEGATIVE — stop before the MVP.** The hand-written f16 CMMA
attention reached **1.109 TFLOP/s** (parity 2.25e-4 rel, real `mma.sync` on
`sm_75`), against a 3 TFLOP/s gate; the 2026-12-24 rerun measured 1.199–1.405
TFLOP/s across the hand/framework paths and 1.234 TFLOP/s for the reuse
redesign, still below the gate. Recommendation: do **not** fund the 13–18 week
MVP; the backends case rests on matmul alone, and on f32 even that loses to
tuned wgpu `sgemm4`.

**Everything below is the pre-gate analysis, kept for the record.**

The measured numbers decide three separate questions:

1. **Does CubeCL work on a T4?** Yes. It builds with no CUDA SDK, compiles for
   `sm_75`, loads through the driver, uses `mma.sync.m16n16k16` for f16 matmul,
   and every kernel matched its CPU reference (≤1e-7 for f32, 3.2e-4 relative
   for f16 GEMM). This is no longer an inference.
2. **Is it faster than what FerrisRes has?** Only for f16 tensor-core matmul:
   **~6.3 TFLOP/s f16 vs the wgpu cooperative-matrix prototype's 1.59–2.64
   TFLOP/s**. In f32 it does **not** beat tuned wgpu: the rerun's ported f32
   SGEMM is 1.25–1.30 TFLOP/s while wgpu `sgemm4` measures 1.26–2.90 TFLOP/s on
   the same T4 shapes (`docs/gpu-sgemm-t4.md`). RMSNorm and Adam port in hours
   and hit ~80 % of memory bandwidth on the first try.
3. **Is it a training backend yet?** No. **Attention is the blocker**: CubeK's
   attention emits no tensor-core instructions on sm_75, runs at 0.42 TFLOP/s
   f16 (0.10 f32) in the SIMT path (best rerun hand/framework result
   1.2–1.4 TFLOP/s, below the 3 TFLOP/s gate), has `todo!()` backward, and
   takes 6.4 s to compile. FerrisRes's training step is attention-heavy, so a
   backend without a fast attention kernel is not usable, regardless of matmul
   speed.

Against the **WGSL path**: CubeCL wins on f16 CUDA tensor-core matmul, and it
wins on tooling (capability table, JIT cache, one kernel source), but it does
not beat tuned wgpu `sgemm4` in f32 (1.25–1.30 vs 1.26–2.90 TFLOP/s on the T4),
and wgpu already runs on Vulkan/Metal/WebGPU today. CubeCL's advantage is
CUDA-only, so the portable wgpu path should not be replaced until a CubeCL
Vulkan backend is measured.

Against **PyTorch/cuBLAS on the same T4**: CubeCL at 9.8 % of the f16 tensor
peak is roughly 5–7× short of what cuBLAS achieves on these shapes. If peak
training throughput is the goal, this is not the answer; the reason to do it is
one language and one artefact across training, inference and edge deployment.

**What to spend next, smallest first:**

- **M1 (3–4 wk)** — boundary + wgpu façade + the three kernels already ported
  here, behind a flag. The matmul gate is already met.
- **Then a 2-week attention spike before M2**: hand-write f16 CMMA attention at
  h16/s4096/d48 using `cmma::Matrix` (the matmul PTX proves the path works) and
  measure. **This is the go/no-go**: if it reaches ≥3 TFLOP/s, fund M2–M6
  (~13–18 more engineer-weeks). If it stalls below ~1 TFLOP/s, stop and put the
  effort into the cooperative-matrix prototype and into reducing the 127 entry
  points instead.

**Evidence that would change this**: attention ≥3 TFLOP/s f16 → strong go; a
CubeCL Vulkan backend measuring within 2× of CUDA → the portability argument
gets strong enough to justify retiring the WGSL path; matmul falling below 2×
the wgpu baseline on a second, quiet T4 (the 1.9× run-to-run variance here is
uncomfortable) → re-measure before committing.

## 7. Artefacts

- Spike crate (ported kernels + reference kernels): `/tmp/opencode/cubecl-spike`
- Rerun (2026-12-24): Kaggle kernel
  **`sectionme/ferrisres-cubecl-cubek-rerun-2026-12-22`** (version 2,
  COMPLETE), branch `spike/cubek-rerun-20261222`,
  `scripts/kaggle/cubek_rerun/`.
- Kaggle kernel: **`sectionme/cubecl-ferrisres-t4-spike`** (version 3,
  COMPLETE, 2026-12-11 12:27), code in `/tmp/opencode/kag-cubecl/`.
  Per-run output (log, summary JSON, dumped PTX) is downloaded with
  `kaggle kernels output sectionme/cubecl-ferrisres-t4-spike -p <dir>`; the run
  used here is in `/tmp/opencode/kag-cubecl-out/`:
  `cubecl-spike.log`, `cubecl-spike-summary.json`, `ptx/*.ptx`, `build.log`.
- Local build logs: `/tmp/opencode/cubecl-check2.log`,
  `/tmp/opencode/cubecl-release.log`
- Queue log (two FerrisRes kernels held both GPU slots for the first hour):
  `/tmp/opencode/kag-cubecl-push.log`
