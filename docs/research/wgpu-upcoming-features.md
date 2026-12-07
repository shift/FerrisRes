# wgpu / Vulkan features for GPU transformer compute

**Dated 2026-12-07.** Scope: training/inference on Vulkan — AMD RADV gfx1151 (RDNA 3.5),
NVIDIA T4 (Turing), Intel. Repo: `wgpu = "29"`, `naga = "29"`, `vulkan`; ~30 kernel
modules, 114 `@compute` entry points. **[F]** = verified fact; **[I]** = estimate.

## Executive summary

- **Upgrading to wgpu 31 adds no compute capability.** Subgroups, f16, immediates,
  timestamps and cooperative matrix already exist in 29; 30/31 are mostly API cleanup,
  debug-printf and timestamp fixes. **[F]**
- The big released win is **cooperative matrix, f16 inputs, 16×16**, via
  `VK_KHR_cooperative_matrix`. wgpu 29 docs still say "8×8 f32 only", but its Vulkan HAL
  accepts 8/16 sizes and f16/f32, and Naga 29 accepts `coop_mat16x16<f16>` **[F]**. RADV
  exposes it on GFX11+ (thus gfx1151), NVIDIA on Turing+ (driver 532.28+) **[F]**.
  FerrisRes has only a scalar placeholder and never requests it on the main path **[F]**.
- Cheapest real win: **subgroup reductions** for RMSNorm, softmax and decode attention.
  `SUBGROUP` is available in 29 and not requested by `WgpuCompute::new` **[F]**.
- **BF16/FP8 are unusable now**: wgpu/Naga have no bf16 or f8 type. BF16 is an open PR
  (#10596); FP8 is RDNA4-only in RADV and absent from wgpu **[F]**.
- Highest leverage: a gated **f16 16×16 cooperative-matrix SGEMM/prefill-attention** path.

## Version landscape (2026-12-07)

| Channel | Version | Date | Notes |
|---|---|---|---|
| stable | **31.0.1** | 2026-12-05 | latest; MSRV 1.87 |
| stable | 31.0.0 / 30.0.2 / 29.0.4 | 2026-12-04 / 2026-11-12 / 2026-07-02 | 30.0.0: 2026-07-01; 29.0.0: 2026-03-19 |
| pre-release | none | — | no alpha/beta/RC/dev published |
| `trunk` | unreleased | — | v32 milestone due **2027-02-25**; one open bug (#10659) |

There is no wgpu 32 beta to plan around; wgpu uses trunk, not published nightlies. **[F]**

## Candidate features

| Feature / extension | Kernels helped | Vulkan backing | AMD / NVIDIA / Intel | wgpu channel | Effort / risk | Call |
|---|---|---|---|---|---|---|
| **Experimental cooperative matrix**, f16 in / f32 acc, 16×16 | `sgemm4`, matmul, prefill attention, training fwd/bwd | `VK_KHR_cooperative_matrix` (ratified 2023; not core in Vulkan 1.4) | RADV GFX11+; NVIDIA Turing+ 16×16×16 f16; ANV only XMX-capable | **29+**, `EXPERIMENTAL_COOPERATIVE_MATRIX` + unsafe token | High / high | **Prototype** |
| **Subgroups** (`subgroupAdd/Shuffle/Ballot`, barrier) | RMSNorm, softmax, flash decode | Vulkan 1.1+; `subgroup_rotate` core 1.4 but no WGSL builtin | all; wave32 NVIDIA/Intel, wave64 AMD | **29+**, `SUBGROUP` (+`SUBGROUP_BARRIER`) | Low / low–medium | **Enable now** |
| **Pipeline cache** | all pipelines; startup only | `VkPipelineCache`; pipeline binary exists but is not exposed | all Vulkan | 29+, `PIPELINE_CACHE` (Vulkan only) | Low / low | **Enable now** |
| **f16 storage + arithmetic** | elementwise, RMSNorm, RoPE, embedding, matmul inputs | `shaderFloat16` | all; full-rate on Turing/RDNA | 29+, `SHADER_F16` (requested only in unused `adapter.rs`) | Medium / medium | **Prototype** |
| **Integer dot** `dot4I8Packed` | future int8 matmul; **not** 2-bit ternary | `VK_KHR_shader_integer_dot_product`, core Vulkan 1.3; DP4A | all three | 29+; Naga emits `OpSDot`/`OpUDot` | High / high | **Wait** |
| **BF16** type + coop matrix | training matmul, RMSNorm | `VK_KHR_shader_bfloat16` (1.4.311, Mar 2025) | RADV **GFX12+ only**; gfx11/11.5 perftest-gated (precision); ANV gfx12.5+ | **not in wgpu**; PR #10596 | Medium / high | **Wait** |
| **FP8** E4M3/E5M2 | FP8 matmul | `VK_EXT_shader_float8` (1.4.317, Jun 2025) | RADV **RDNA4+ only**; not gfx1151; NVIDIA Blackwell-class | **not in wgpu/Naga** | High / high | **Wait** |
| **Subgroup matrix** (portable WGSL proposal) | matmul/attention, replaces coop matrix | coop matrix / D3D linalg / Metal simdgroup | all, once implemented | **unreleased**; #10827 open; proposal expected 2027 | High / high | **Wait** |
| **Descriptor heaps/buffers, pipeline binaries, cooperative vector** | CPU overhead, startup, small-NN training | `VK_EXT_descriptor_heap` (Jan 2026), `VK_KHR_pipeline_binary` (2024), `VK_EXT_cooperative_vector` (Dec 2026) | RADV/ANV/NVK mostly | **no wgpu API** | — | **Wait** |

Vulkan 1.4 promoted `push_descriptor`, `subgroup_rotate`, `maintenance5/6` and
`shader_float_controls2` to core; none helps wgpu compute. **[F]**

## Enable now / prototype / wait

**Enable now (days)**
1. Request `SUBGROUP | SUBGROUP_BARRIER` and replace the 256-lane shared-memory trees in
   `rmsnorm.rs` and `softmax.rs` with `subgroupAdd` plus one workgroup array of
   per-subgroup results. Wire the dead `FLASH_DECODE_SUBGROUP_WGSL` (currently
   `#[allow(dead_code)]`) and make its `SUBGROUP_SIZE` dynamic.
2. Fix subgroup sizing: `device/capability.rs` hard-codes `subgroup_size = 32` **[F]**.
   Use `AdapterInfo::subgroup_min_size/max_size`; the current value is wrong on AMD wave64
   and some Intel parts, making lane-32 shuffle code incorrect.
3. Add `PipelineCache` and persist it. It caches driver binaries, not Naga WGSL→SPIR-V;
   pair with shader caching if startup still hurts **[I]**.
4. Move to 31 for the Vulkan pass-timestamp fix (#10837) and `debugPrintf`
   (`DEBUG_PRINTF`, Vulkan/Metal). Keep `FERRISRES_KERNEL_PROFILE` as the gate.

**Prototype (1–3 weeks)**
5. Cooperative matrix: require a 16×16×16 f16 config from
   `adapter.cooperative_matrix_properties()`, build subgroup-32 and subgroup-64 shader
   variants, and benchmark against `sgemm4` at 512–2048. Start with inference/prefill,
   where f16 inputs are already acceptable. Do not target the 8×8 f32 config: most
   AMD/NVIDIA parts do not expose it.
6. f16 storage in bandwidth-bound kernels, f32 accumulate: ~1.3–2× on memory-bound
   passes, near-zero on FLOP-bound ones **[I]**.

**Wait**
7. BF16 (needs #10596 plus a feature gate), FP8 (RDNA4-only, no wgpu type),
   `subgroup_matrix` (2027), descriptor heaps, pipeline binaries, cooperative vector.
   None is callable from FerrisRes today.

## Migration 29 → 31

Small here: no surfaces or textures.

- `Cargo.toml`: `wgpu = "31"`, `naga = "31"`. MSRV is 1.87 for 29 and 31 alike; the
  declared `rust-version = "1.75"` is already stale.
- 30: `RequestAdapterOptions` gains `apply_limit_buckets: false` (two sites).
- 31: `DeviceDescriptor` gains `default_queue` (two sites); `Queue::submit` returns
  `Option<SubmissionIndex>` (ignored today); `PollType::Wait.submission_index` is no
  longer optional (repo uses `wait_indefinitely()`, unaffected).
- 31: `get_mapped_range` enforces `MapMode`; repo already uses `_mut` for writes, so no-op.
- 31 removes the `parking_lot` cargo feature (unused).
- Fix `src/compute/adapter.rs`: requesting `EXPERIMENTAL_COOPERATIVE_MATRIX` with
  `ExperimentalFeatures::default()` (disabled) makes `request_device` fail whenever the
  adapter advertises it. The helper is unused today, but the main path would reproduce it
  without `unsafe { ExperimentalFeatures::enabled() }`.
- Cost: 1–2 days plus tests; only the new struct fields and the experimental token can bite.

## Risks / blockers

1. **Coop-matrix API is experimental and will be replaced** by `subgroup_matrix`. Keep the
   tiled SGEMM fallback and budget a rewrite.
2. **Ternary ≠ tensor core.** 2-bit weights must be dequantised to f16 before MMA, eating
   much of the gain. Dense f16 shadows or inference weights are the safer first target.
3. **Subgroup assumptions are unsafe.** wgpu does not set
   `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` (#10876, open) and the code
   hard-codes wave32. Prefer `subgroupAdd`/`subgroupBroadcast` over manual shuffle counts.
4. **No BF16 on the training target.** gfx1151 bf16 is perftest-gated; T4 has no bf16
   arithmetic. f16 coop matrix is the only low-precision tensor path on both.

## Sources

- crates.io `wgpu`, accessed 2026-12-07 — https://crates.io/crates/wgpu/versions
- wgpu v31 release/changelog, 2026-12-04 — https://github.com/gfx-rs/wgpu/releases/tag/v31.0.0 ; https://github.com/gfx-rs/wgpu/blob/trunk/CHANGELOG.md
- wgpu v30 release, 2026-07-01 — https://github.com/gfx-rs/wgpu/releases/tag/v30.0.0
- `wgpu-types` 31 `Features` — https://docs.rs/wgpu-types/31.0.1/wgpu_types/struct.Features.html
- Cooperative matrix docs, 31.0.1 — https://docs.rs/wgpu/31.0.1/wgpu/documentation/extensions/cooperative_matrices/index.html
- wgpu #10827 `subgroup_matrix`, 2026-11-03 — https://github.com/gfx-rs/wgpu/issues/10827
- wgpu #10596 BF16 PR, 2026-10-12 — https://github.com/gfx-rs/wgpu/pull/10596
- wgpu #10876 full subgroups, 2026-11-07 — https://github.com/gfx-rs/wgpu/issues/10876
- Vulkan 1.4 core revisions — https://docs.vulkan.org/spec/latest/appendices/versions.html
- RADV coop matrix (GFX11+), 2023-10-24 — https://www.phoronix.com/news/RADV-VK_KHR_cooperative_matrix
- NVIDIA 532.28 adds `VK_KHR_cooperative_matrix`, 2023-07-11 — https://developer.nvidia.com/vulkan-driver
- `VK_KHR_shader_bfloat16` — https://docs.vulkan.org/features/latest/features/proposals/VK_KHR_shader_bfloat16.html ; RADV GFX12-only, 2025-05-09 — https://www.phoronix.com/news/RADV-Shader-BFloat16
- RADV float8, RDNA4+, 2025-06-23 — https://www.phoronix.com/news/RADV-VK_EXT_shader_float8
- Descriptor heap, 2026-01-23 — https://www.khronos.org/blog/vulkan-introduces-roadmap-2026-and-new-descriptor-heap-extension
- Pipeline binary, 2024-08-27 — https://www.khronos.org/blog/bringing-explicit-pipeline-caching-control-to-vulkan
- Vulkan 1.4.370 / cooperative vector, 2026-12-04 — https://www.phoronix.com/news/Vulkan-1.4.370
