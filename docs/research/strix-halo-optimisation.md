# Strix Halo optimisation: inference and on-device training

Status: **desk research, 2026-12-19. No Strix Halo run exists.** This is the
plan for the first one, not a result. `[M]` measured or published hardware spec
(source category named), `[E]` estimate or calculation, `[unknown]` no
trustworthy number yet. A calculated number is not a measurement.

Device: AMD Ryzen AI Max ("Strix Halo"), Radeon 8060S iGPU, RDNA 3.5, `gfx1151`; repo row in `docs/hardware-matrix.md`: *designed, unverified*.

## 1. Hardware facts

| fact | value | label |
|---|---|---|
| GPU | Radeon 8060S, RDNA 3.5, `gfx1151`, ~40 CUs | `[M]` AMD spec |
| Memory | unified LPDDR5X, up to 128 GB, no dedicated VRAM | `[M]` AMD spec |
| Peak bandwidth | 256 GB/s (256-bit LPDDR5X-8000) | `[M]` AMD spec |
| Achievable bandwidth | 60-80% of peak, i.e. ~150-205 GB/s | `[E]` typical streaming efficiency; must be measured |
| GPU last-level cache (MALL) | 32 MB | `[M]` AMD spec; `loop-policy.md` already assumes "32 MB+" |
| f32 peak | ~30 TFLOP/s at ~2.9 GHz (40 CU x 128 lanes x 2 FLOP) | `[E]` calculation; sustained clock `[unknown]` |
| f16 peak | ~2x f32 via packed math | `[E]` RDNA dual-issue assumption |
| Cooperative matrix | `VK_KHR_cooperative_matrix` exposed by RADV on GFX11+ | `[M]` repo research doc (driver source); actual gfx1151 f16 configs `[unknown]` |
| BF16 | perftest-gated on gfx11/11.5 in RADV | `[M]` repo research doc |
| FP8 | absent on RDNA 3.5 (RDNA4 only) | `[M]` repo research doc |
| Subgroup | RDNA is wave32 by default, wave64 supported | `[M]` AMD architecture; what the adapter reports is `[unknown]` |
| Power / thermals | OEM-configured envelope; sustained clocks under load | `[unknown]` |

## 2. What bounds inference

The one iGPU measured so far is the limit case to beat. Intel HD 530 resident
Vulkan decode is **1.67 tok/s** at a 6-token prompt `[M]` with **543 MiB** of
resident weights `[M]`. That implies about **0.9 GB/s** of weight traffic `[E]`,
a small fraction of that adapter's bandwidth. So on the only iGPU with numbers,
decode is **submission-bound, not DRAM-bound**. Strix Halo has roughly an
order of magnitude more bandwidth `[E]`; it will only see it if the submission
structure changes.

Likely bottlenecks, ranked:

1. **Dispatch/submission overhead and the per-layer barrier.** The resident
   path holds a non-blocking `wait_idle` after every layer because the Intel
   driver needs it for determinism `[M]`. If that is carried to RADV
   unmeasured, it caps decode regardless of bandwidth. **Rank 1.**
2. **Weight bandwidth per token.** For MiniCPM5-1B Q4_K_M, ~0.6 GB is read
   per token `[M]` (648 MiB peak RSS). At 180 GB/s `[E]` the ceiling is
   ~300 tok/s `[E]`; at the HD 530's effective 0.9 GB/s it is ~1.5 tok/s
   `[E]`, which matches the measured 1.67 `[M]`. **Rank 2** - it becomes rank 1
   once submission is fixed.
3. **Long-context KV traffic.** Dense KV is 49,152 B/token on MiniCPM5-1B
   `[M]` (engine scorecard). At 32k that is 1.5 GiB per sequence `[E]` -
   capacity is irrelevant on 128 GB, but each decode step re-reads the context,
   so KV bytes rival weight bytes at long context. Compressed KV is 5,376
   B/token, 9.14x less `[M]`.
4. **Kernel efficiency / no f16 on the main path.** `SHADER_F16` is requested
   only in an unused helper `[M]`; every bandwidth-bound pass moves f32. On a
   256 GB/s part that is a 2x bytes penalty on exactly the passes that are
   memory-bound.
5. **Workgroup and tile defaults.** `DeviceProfile::Integrated` recommends
   64-lane workgroups and 8x8 tiles `[M]` (source), tuned on a 24-EU HD 530,
   not a 40-CU RDNA part; batch 1, `CpuOffload` and a 2 GiB KV heuristic follow `[M]`.
6. **Vulkan feature set.** Subgroups are requested when advertised, but not
   `SUBGROUP_BARRIER`, and cooperative matrix is never requested on the main
   path `[M]`. `max` subgroup size is used as *the* size in `capability.rs`
   `[M]` (source), which is wrong if RADV reports 32..64.
7. **Unified memory.** Not a bound for inference - it removes the PCIe copy -
   except that CPU embedding gather and uploads share the same bus.

## 3. What bounds self-training

**(a) On-device training / adaptation** (a `train` or LoRA job on this machine):

- **Compute is the bound.** The f32 SIMT matmul path is the step's cost. T4
  reference: 111M at seq 4096, f32, **350 tok/s**, 9.5 GiB peak `[M]`. With no
  wgpu tensor-core path until cooperative matrix is wired, expect a fast f32
  GPU's order, not the T4's tensor-core order `[E]`.
- **Power/thermal envelope** decides sustained clocks over a multi-hour run
  `[unknown]`; measure it before committing a long run.
- **Unified-memory contention** is real (activations, weights, dataloader and
  host loss share 256 GB/s) but is not a capacity limit. The T4's seq-4096
  workarounds exist because of 16 GB `[M]`; on 128 GB, disabling checkpointing
  is a measurement, not a default.
- **Local-SGD is not applicable on one device.** The exchange is
  process-per-adapter `[M]`; with one adapter, `--world-size 1` is the only
  honest configuration. A second rank on llvmpipe is software and slower.
- **Adapter/LoRA vs full fine-tune.** Full f32 fine-tuning of 111M at 4096 fits
  in 128 GB `[E]`; LoRA is cheaper and is what the self-editing loop uses
  `[M]` (docs).
- **Distillation teacher+student on one device** fits in memory `[E]`, but
  teacher forward and student backward share one queue: cost is roughly additive `[E]`. Measure it.

**(b) The supervisor self-improving loop** (propose -> LoRA -> merge ->
re-quantise -> evaluate -> shadow -> human approval, per `self-editing.md`):

- This is **async and bounded** `[M]` (docs), so it is latency-tolerant: the
  power envelope matters less than eval throughput and determinism.
- 128 GB unified memory is the enabler: base model, merged artefact, evaluation
  and shadow replay coexist `[E]`. The real constraints are **evaluation cost
  per candidate** and **reproducibility** (same seed and data -> same adapter on
  RADV), not FLOPs.

## 4. Concrete optimisations, ranked by payoff / effort

| # | change | payoff | effort | measure / acceptance gate |
|---|---|---|---|---|
| 1 | Gate the per-layer `wait_idle` to Intel; submit one encoder per forward on RADV; raise the 128-token prefill chunk | H | S | decode tok/s at 6/128/512/2k; 3 identical runs must give identical greedy tokens and max-abs logit diff 0 before any speed claim |
| 2 | Request `SUBGROUP_BARRIER`, use subgroup reductions in RMSNorm/softmax/flash-decode, and record min/max/actual subgroup size instead of assuming the max | M | S | `FERRISRES_KERNEL_PROFILE=1` ms/call before/after; parity <= 1e-5 relative, greedy tokens identical |
| 3 | f16 storage + f32 accumulate for bandwidth-bound passes (RMSNorm, RoPE, elementwise, attention K/V, dequant staging) | H at long ctx | M | kernel profile; GGUF conformance max-abs still < 1e-2; decode tok/s at 512/2k/8k |
| 4 | A `StrixHalo` device profile: workgroup 128-256, 16x16 tiles, KV budget > 2 GiB, batch > 1 for training | M | S | `gpu_train_bench` step time and decode tok/s vs the current `Integrated` defaults |
| 5 | Enable the resident path by default on this adapter (today only `DiscreteGpu`), measured against hybrid | H | S | `FERRISRES_GPU_RESIDENT=1` vs `0`: TTFT at 512/2k and decode tok/s, same logits |
| 6 | f16 16x16 cooperative-matrix GEMM for prefill and training matmul, behind `coop_bench` | H (train/prefill) | L | `coop_bench` >= 2x `sgemm4` on both shapes; parity 1e-3 relative |
| 7 | KV backend: dense up to ~8k, compressed (turboquant) beyond it once the quality gate exists | M at long ctx | M | engine scorecard at 2k/8k on this host plus ppl and top-5 agreement; never a silent default |
| 8 | Pipeline cache + persisted shader cache | L-M (startup) | S | cold-start seconds before/after |
| 9 | Training memory: disable visit checkpointing at seq 4096 (`FERRISRES_CHECKPOINT_VISITS=0`) and raise batch/seq | M | S | same loss curve within noise, lower s/step, `FERRISRES_ALLOC_TRACE=1` peak |

Notes on the top three:

- **#1 is first because it is the measured bottleneck on the only iGPU.**
  Removing a barrier needs a determinism gate: the Intel driver produced
  non-deterministic logits and a GPU reset without it `[M]`, RADV is untested.
- **#3 is the bandwidth lever.** The repo's own estimate is 1.3-2x on
  memory-bound passes `[E]` (`wgpu-upcoming-features.md`); on a 256 GB/s part
  that compounds with #1. Keep f32 accumulation; parity is the gate.
- **#6 is the compute lever for training and prefill.** RADV exposes
  cooperative matrix on GFX11+ `[M]`, but whether gfx1151 offers a 16x16x16
  f16->f32 config through wgpu is `[unknown]` - `coop_bench` decides.

Do **not** port the embedding gather to the GPU here: on unified memory the CPU
row read is one mmap read plus a small upload `[M]` (docs), while a GPU gather
would dequantise the 185 MB table `[M]`. Bad trade on this part.

## 5. First-day verification checklist

| step | command | what a failure means |
|---|---|---|
| driver | `vulkaninfo --summary` | no RADV entry: install Mesa RADV; do not install ROCm for wgpu |
| adapter | `ferrisres devices --json` | 0 adapters: ICD/loader env (`VK_ICD_FILENAMES`); `llvmpipe`: software fallback, not the GPU |
| limits | `ferrisres info` | record GPU kind, shared RAM, max workgroup, storage buffer, bind groups; the printed Cache size is a KV heuristic, not the MALL; a small storage limit means the limits path, not a weak GPU |
| features | `RUST_LOG=info ferrisres info 2>&1 \| grep gpu_capabilities` | record `subgroups`, `subgroup_size`, `coop_matrix`, `f16`; a subgroup size of 64 while kernels assume 32 is a bug to fix before trusting results |
| microbench | `ferrisres benchmark --iterations 100` | matmul GFLOP/s and per-kernel times; no result means no GPU path |
| bandwidth proxy | `FERRISRES_KERNEL_PROFILE=1 cargo run --release --example gpu_train_bench` | RMSNorm is the bandwidth probe (there is no GPU streaming probe; `probe_vulkan_micro` reports `memory_gib_s = 0`); compute effective GB/s from the row |
| coop matrix | `cargo run --release --example coop_bench` | prints the exact missing config; a printed reason is a valid result, a crash is not |
| inference smoke | the `ferrisres infer --device gpu --model-format gguf ...` command in `vulkan-gguf.md` | CPU and GPU greedy tokens must match; then `FERRISRES_GGUF_CONFORMANCE=1 cargo test --release --test vulkan_gguf_conformance -- --nocapture` (max-abs < 1e-2) |
| prefix cache | repeat the same 256-token prompt with `--prefix-cache /tmp/prefix-kv`, then `FERRISRES_PREFIX_DETERMINISM=1` | warm hit must be bit-identical (`max-abs 0`) and run 0 prefill tokens |
| training smoke | `cargo test --release --test gpu_train_parity -- --ignored --nocapture`, then `cargo test --release --test gpu_train_learns -- --ignored --nocapture`, then `FERRISRES_BENCH_STEPS=10 cargo run --release --example gpu_train_bench` | parity failure: numerics; learns failure: optimiser path; bench crash: memory/limits |
| seq 4096 | `FERRISRES_ALLOC_TRACE=1` with the 4096 production shape, checkpointing on and off | an OOM on 128 GB would mean a limit, not capacity - read the trace |
| thermals | 10 min sustained bench, then `cat /sys/class/drm/card*/device/pp_dpm_sclk` and `hwmon*/power1_average` | sustained drop vs first-minute clocks is the throttle ratio to record |
| multi-adapter | `ferrisres workers --world-size 2 -- <train ...>` | must refuse with one adapter; with `--allow-software` it would use llvmpipe, which is not multi-GPU |

## 6. What NOT to do

- **Do not install ROCm/HIP to make wgpu see the GPU.** wgpu uses Vulkan (Mesa
  RADV or AMDVLK); ROCm is irrelevant to this path.
- **Do not assume dedicated VRAM.** It is a unified-memory iGPU `[M]` (AMD
  spec): size buffers from `max_buffer_size` and shared memory, never from a
  "VRAM" figure.
- **Do not quote T4 tensor-core numbers** (65 TFLOP/s f16, 320 GB/s, 16 GB,
  350 tok/s at seq 4096) as expectations here `[M]` - different machine.
- **Do not assume BF16 or FP8.** gfx1151 bf16 is perftest-gated and FP8 is
  RDNA4-only `[M]`.
- **Do not assume cooperative matrix works** because RADV advertises it: the
  16x16x16 f16 config through wgpu is unverified. `coop_bench` decides.
- **Do not assume wave32 or wave64 in shaders.** Use subgroup built-ins and
  record what the adapter reports; `capability.rs` currently takes the max.
- **Do not carry the Intel per-layer barrier over unmeasured - and do not
  delete it without a determinism test.** Both directions need evidence; "RADV
  is a real driver" is not a gate.
- **Do not copy `loop-policy.md`'s Strix Halo row as measured** (32 MB L3,
  3 cache-resident passes). It is a design assumption; run the pointer-chase
  probe on the real device.
- **Do not run local-SGD with `--world-size 2` on one adapter** and call the
  result multi-GPU.

## Sources

Repo docs: `hardware-matrix.md`, `performance-this-host.md`,
`research/wgpu-upcoming-features.md`, `research/wgpu-4096-memory.md`,
`vulkan-gguf.md`, `adr-pluggable-engine.md`, `engine-scorecard.md`,
`loop-policy.md`, `multi-gpu-training.md`, `hardware-shapes.md`,
`architecture/cubecl-backend-spike.md`, `roadmap.md`, `gpu-kernel-efficiency.md`,
`self-editing.md`. Hardware claims are AMD platform specs or driver facts in
`research/wgpu-upcoming-features.md`; no web search was available.
