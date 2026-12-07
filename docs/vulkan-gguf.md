# Vulkan GGUF inference

Status: **implemented, measured 2026-12-07.** Branch
`feat/vulkan-prefix-cache` (base `origin/main` 427a0e5). This is the first
Vulkan path for quantised GGUF weights, the format MiniCPM5-1B ships in, and it
now carries the same prefix/tool-prefix KV cache as the CPU path.

The CPU path remains the reference and is unchanged. `--device cpu` still
executes `src/model/quant_gemv.rs` byte-for-byte as before; `--device gpu` is a
separate branch that falls back to CPU (naming the reason) when it cannot run.

## What runs where

| stage | CPU (`--device cpu`) | Vulkan (`--device gpu`) |
|---|---|---|
| GGUF load / block decode | mmap, fused GEMV per row | mmap, raw blocks uploaded once per tensor |
| Token embedding | CPU lookup | CPU lookup (unchanged) |
| Q/K/V/O, gate/up/down projections | fused CPU GEMV/GEMM | **GPU dequant-on-the-fly GEMV/GEMM** |
| RMSNorm, RoPE, causal attention, SwiGLU, residuals | CPU | CPU (same code, same bytes) |
| LM head | CPU fused GEMV | **GPU GEMV** (row-tiled at the binding limit) |
| KV cache | `DenseKvCache` | `DenseKvCache` (same struct) |
| Prefix / tool-prefix cache | supported | **supported** (same f32 snapshots, suffix-only GPU prefill) |
| MoE / Gemma sandwich / PLE | CPU full-recompute | not selected; Vulkan branch requires the dense-LLaMA KV stack |

The Vulkan path is deliberately hybrid. Attention stays on the audited CPU
decoder so a GPU error cannot masquerade as a new attention implementation.
The seven projection GEMMs per layer are 95%+ of the bytes read during decode,
so moving them (and the 130k-row LM head) is the material change.

## Kernel and quant coverage

`src/model/quant_gpu.rs` uploads the GGUF bytes verbatim and decodes inside the
shader. The shader mirrors `quant_gemv.rs` exactly:

| GGML type | block bytes | values/block | GPU | CPU |
|---|---|---:|---|---|
| Q4_K | 144 | 256 | ✅ | ✅ |
| Q6_K | 210 | 256 | ✅ | ✅ |
| Q8_0 | 34 | 32 | ✅ | ✅ |
| F16 | 2 | 1 | ✅ | ✅ |
| F32 | 4 | 1 | ✅ | ✅ |
| Q5_K | 176 | 256 | ❌ | ✅ |
| BF16 / Q4_0 / Q2_K / IQ* | — | — | ❌ (refused, never zero-filled) | partial |

MiniCPM5-1B uses Q4_K (145 tensors), Q6_K (25) and F32 norms; all are covered.

The kernel is a real GEMM: `workgroup_id.y` is the token axis, so prompt
prefill uses the same dispatch as decode. Output rows larger than
`max_storage_buffer_binding_size` are split into row tiles (the 164 MB LM head
is two tiles on the Intel HD 530, whose binding limit is 128 MB). Weights and
their bind groups are allocated once and reused for every token; only the
activation scratch and a 24-byte parameter block are rewritten per dispatch.

## Usage

```text
ferrisres infer \
  --model-path /tmp/minicpm5_full.gguf --model-format gguf \
  --config minicpm5-1b \
  --tokenizer /tmp/tok_openbmb_MiniCPM5-1B.json \
  --device gpu --prompt "The capital of France is" \
  --max-tokens 8 --temperature 0
```

Adapter selection:

- default: hardware Vulkan adapter (Intel HD 530 here);
- `FERRISRES_ALLOW_SOFTWARE=1` permits llvmpipe when no hardware adapter exists;
- `WGPU_ADAPTER_INDEX=<n>` picks one entry from `ferrisres devices --json`.
  On this host `0` is the Intel iGPU and `1` is llvmpipe (with
  `FERRISRES_ALLOW_SOFTWARE=1`).

`--device gpu` falls back to CPU with a warning (`gpu_gguf_unavailable`,
`gpu_gguf_unsupported`, or `gpu_gguf_fallback`) when: there is no adapter, the
upload fails, the model is safetensors, the architecture is not the dense-LLaMA
stack, or a tensor uses an unsupported quant type. It never prints CPU tokens
while claiming the GPU ran.

## Capability report

```text
ferrisres capabilities --json
```

The report is produced by
`model::quant_gpu::capabilities()` and has one object per backend with
`quant_types` and an explicit `features` map (`kv_cache`, `prefix_cache`,
`tool_prefix_cache`, `moe`, `gpu_weight_residency`, `embedding_on_device`,
`lm_head_on_device`, `batched_prefill`). Unsupported features are `false`, not
omitted, so cluster placement can filter on the data without loading a model.

Current Vulkan states: `kv_cache=true`, `batched_prefill=true`,
`gpu_weight_residency=true`, `lm_head_on_device=true`,
`embedding_on_device=false`, `prefix_cache=true`, `tool_prefix_cache=true`,
`moe=false`.

## Prefix and tool-prefix cache on Vulkan

`--prefix-cache <dir>` works on `infer --device gpu --model-format gguf` with
the same semantics as `--device cpu`:

```text
ferrisres infer \
  --model-path /tmp/minicpm5_full.gguf --model-format gguf \
  --config minicpm5-1b --tokenizer /tmp/tok_openbmb_MiniCPM5-1B.json \
  --device gpu --prefix-cache /tmp/prefix-kv \
  --prompt "The capital of France is" --max-tokens 8 --temperature 0
```

K/V on this hybrid path already lives on the CPU in the same f32
`DenseKvCache` the attention code reads; only the projection GEMMs and LM head
are on Vulkan. `ModelPrefixSession::prefill_with` and
`ToolPrefixSession::prefill_with` take the forward function as an argument, so
the Vulkan path restores the snapshot into that cache and runs only the suffix
through `forward_cached_gpu`. Snapshots are therefore interchangeable with the
CPU path: the key is still model fingerprint + tokenizer + template + principal
(plus the canonical leading tool digest for the tool tier), and the format is
unchanged. Without `--prefix-cache` the branch does a normal full GPU prefill.

The cache reports through the usual `prefix_cache`,
`prefix_cache_persisted` and `gpu_gguf_perf` events. The GPU perf event now
includes the actual `prefill_tokens` that ran and `cached_tokens` supplied by
the snapshot, next to `prefill_ms`.

Measured on this host (Intel HD 530, **debug** test profile, 256-token prompt,
exact repeat, other agents compiling on the same 4-core box so timings are
noisy):

| run | prefill | tokens run | speedup |
|---|---:|---:|---:|
| full GPU prefill (no cache) | 230,083 ms | 256 | 1.0× |
| cold cache, first prefill | 232,741 ms | 256 | — |
| exact repeat, warm cache | 1,653 ms | 0 | **139×** |

The warm number includes reading the snapshot from disk and restoring it into
`DenseKvCache`; the logits are bit-identical (`max-abs 0.0`) to the full GPU
prefill because the exact-hit path returns the stored next-token logits. The
release-profile end-to-end matrix below is unchanged.

## Conformance (measured on this host)

Reference: `tests/vulkan_gguf_conformance.rs`, run with
`FERRISRES_GGUF_CONFORMANCE=1 FERRISRES_ALLOW_SOFTWARE=1 cargo test --test
vulkan_gguf_conformance -- --nocapture`.

Prompt `Hello` → tokens `[0, 36417]`; MiniCPM5-1B Q4_K/Q6_K; Intel HD 530
(Vulkan, hardware):

| step | max-abs logit diff | mean-abs diff | greedy argmax equal |
|---|---:|---:|---|
| prefill | 3.9e-5 | 8e-6 | yes |
| decode step 2 | 3.2e-5 | 5e-6 | yes |

The shader performs the same dequant arithmetic as the CPU, but reduces across
64 lanes in a different order from the AVX2/scalar CPU kernel, so logits are
not bit-identical. The regression bound is **1e-2 max-abs**; the measured
difference is 250× smaller. Greedy tokens must match exactly, and do. A larger
drift fails the test rather than being accepted.

End-to-end greedy output (`temperature=0`, 4 tokens) is identical on all three
backends: `[8181, 33, 280, 4321]` → `" Paris, a city"`.

## Measured CPU vs Vulkan matrix

Host caveat: 4 vCPU, 15 GiB RAM, Intel HD 530 (Skylake GT2), Mesa 26,
llvmpipe LLVM 21.1.8. Several other agents were compiling on the same 4-core
host during these runs, so absolute numbers are noisy. All rows use the
**release** binary, the same prompt (6 tokens), `max_tokens=4`,
`temperature=0`, the same tokenizer and checkpoint. TTFT is the prefill wall
time for the 6-token prompt. Decode tok/s is over 4 generated tokens. `RSS` is
peak `VmHWM`; Vulkan VRAM is device buffer bytes reported after upload.

| backend | load to ready | prefill tok/s | TTFT | decode tok/s | peak RSS | resident weights |
|---|---:|---:|---:|---:|---:|---:|
| CPU (fused quant GEMV) | 1.0 s | 2.70 | 2.22 s | 1.50 | 645 MiB | 688 MB mmap |
| Vulkan — Intel HD 530 | 2.2 s | 1.63 | 3.67 s | 1.68 | 795 MiB | 543 MiB |
| Vulkan — llvmpipe | 2.5 s | 0.141 | 42.5 s | 0.144 | 1.56 GiB | 543 MiB |

Read honestly: on this 4-core box the iGPU is only **~12% faster than CPU on
decode and slower on prefill**. It is not the 20× win a discrete GPU with its
own memory would give. On an integrated GPU, CPU and GPU read the same 688 MB
of system RAM per token, and the hybrid path pays a submit + readback for each
projection (four synchronisations per layer). llvmpipe is ~10× slower than CPU,
as expected. The deliverable is capability plus a measured score; a discrete
Vulkan device should move the decode number substantially because the kernel
is bandwidth-bound, but that is a prediction, not a measurement from this host.

Load-to-ready includes tokenizer, model mmap and (for Vulkan) weight upload.
Model-only mmap load is ~0.35–1.0 s; the Intel upload of 543 MiB takes ~1.5 s,
llvmpipe ~1.5 s.

## Remaining parity gaps

1. **Embedding** lookup is still CPU. It is a gather, not a matmul, and the
   GGUF embedding is Q4_K (185 MB); uploading it would add VRAM without helping
   the bandwidth-bound decode. Reported as `embedding_on_device=false`.
2. **CPU attention**. Only the projection GEMMs are on Vulkan. A fully GPU
   transformer (existing `gpu_transformer` kernels adapted to quant weights)
   is the next performance step; it is not required for conformance.
3. **MoE** is not on the Vulkan GGUF path. MiniCPM5 is dense; Qwen4's
   `qwen4exp` MoE forward is not implemented here.
4. **Qwen4** remains unsupported (architecture, IQ-quants, SSM/QSA/MoE
   primitives), so the two implementations do not yet cover it.
5. **Quant types**: Q5_K, Q4_0, Q2_K and the IQ family run on CPU only; the
   Vulkan uploader refuses them rather than silently substituting zeros.
6. **No calibration**: the tolerance is measured, not chosen from a paper; any
   future kernel change must re-run the conformance test.
7. **Snapshot backend is not in the key**. A snapshot written by the Vulkan
   path can be restored by the CPU path (and vice versa). Both use the same f32
   `DenseKvCache`; the only difference is projection reduction order, already
   bounded by the 3.9e-5 conformance figure. The key deliberately matches the
   CPU identity so a warm cache survives a backend switch.
