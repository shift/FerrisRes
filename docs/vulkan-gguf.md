# Vulkan GGUF inference

Status: **fully GPU-resident layer pipeline, measured 2026-12-08.** Branch
`feat/vulkan-resident` (base `origin/main` b42414b). This is the Vulkan path for
quantised GGUF weights, the format MiniCPM5-1B ships in. It carries the same
prefix/tool-prefix KV cache as the CPU path.

The CPU path remains the reference and is unchanged. `--device cpu` still
executes `src/model/quant_gemv.rs` byte-for-byte as before; `--device gpu` is a
separate branch that falls back to CPU (naming the reason) when it cannot run.

## What runs where

| stage | CPU (`--device cpu`) | Vulkan (`--device gpu`) |
|---|---|---|
| GGUF load / block decode | mmap, fused GEMV per row | mmap, raw blocks uploaded once per tensor |
| Token embedding | CPU lookup | CPU lookup, uploaded once per forward |
| Q/K/V/O, gate/up/down projections | fused CPU GEMV/GEMM | **GPU dequant-on-the-fly GEMV/GEMM** |
| RMSNorm | CPU | **GPU (weighted, eps 1e-6)** |
| RoPE | CPU | **GPU (half-split and interleaved, GQA heads)** |
| Causal attention | CPU | **GPU GQA causal attention, decode and prefill** |
| SwiGLU / GeGLU + multiply | CPU | **GPU** |
| Residual adds | CPU | **GPU** |
| Final norm + LM head | CPU fused GEMV | **GPU norm + GPU GEMV, logits read back once** |
| KV cache | `DenseKvCache` | **GPU-resident mirror**, host `DenseKvCache` kept in sync for snapshots |
| Prefix / tool-prefix cache | supported | **supported** (same f32 snapshots, upload on restore, readback on persist) |
| MoE / Gemma sandwich / PLE | CPU full-recompute | not selected; Vulkan branch requires the dense-LLaMA KV stack |

The seven projection GEMMs plus the LM head are still the dominant bytes read
during decode. The difference from the earlier hybrid path is that the hidden
vector no longer leaves the GPU between projections: norm, RoPE, attention,
SwiGLU and residuals are compute passes on the same hidden buffer, and the KV
cache lives on the GPU.

## Resident pipeline and readbacks

`src/model/quant_gpu.rs` now builds one command encoder per layer against
per-layer uniform blocks. The hidden vector stays in device buffers; activation
scratch (`hidden`, `normed`, `q`, `attn`, `gate`, `up`, `combined`) is uploaded
or written once and reused across layers.

Readback counts:

| path | before (hybrid) | after (resident) |
|---|---:|---:|
| per layer | 7 blocking projection submits + readbacks (one per GEMM) | **0** |
| per forward | 1 LM-head readback | 1 LM-head readback + 1 KV-row readback |
| batched prefill | 7 per layer | 2 per 128-token chunk |

The KV-row readback is what keeps the host `DenseKvCache` (and therefore the
prefix snapshot format) authoritative. It copies only the newly appended rows
for all layers into one staging buffer and maps it once.

The Intel HD 530 driver does not reliably honour cross-command-buffer hazards
for the reused activation scratch: queueing several layers without draining
produces non-deterministic logits and, at larger batches, a GPU reset. The
resident path therefore drains the queue after each layer with a non-blocking
`Poll` loop (`wait_idle`), not a blocking wait. This is still zero *readbacks*
per layer; it is a submission barrier. The cost is a large part of why this
integrated GPU does not beat the CPU (see the measured matrix).

Long prefills are processed in 128-token causal chunks. Each chunk ends with a
readback/poll, bounding the driver's queue depth while keeping the KV mirror
resident. Decode is one token per forward.

## Kernel and quant coverage

The shader mirrors `quant_gemv.rs` exactly:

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
Output rows larger than `max_storage_buffer_binding_size` are split into row
tiles (the 164 MB LM head is two tiles on the Intel HD 530, whose binding limit
is 128 MB). Each tile owns its raw GGUF bytes and a 32-byte parameter block, so
a projection is one compute pass with one dispatch per tile and no intermediate
readback.

The new resident stages are unit-tested against the CPU helpers they mirror
(`resident_stages_match_cpu_reference`): weighted RMSNorm (`7e-7` max-abs),
RoPE half-split/interleaved (`5e-5`), SwiGLU/GeGLU (`6e-8`), residual add, and
GQA attention with a populated KV prefix (`6e-8`).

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
while claiming the GPU ran. A model with LoRA adapters, projection biases, MoE,
QK-norm or PLE uses the existing hybrid projection-only branch, which keeps the
old behaviour and CPU attention.

## Capability report

```text
ferrisres capabilities --json
```

The report is produced by `model::quant_gpu::capabilities()` and has one object
per backend with `quant_types` and an explicit `features` map. Unsupported
features are `false`, not omitted, so cluster placement can filter without
loading a model.

Current Vulkan states: `kv_cache=true`, `prefix_cache=true`,
`tool_prefix_cache=true`, `batched_prefill=true`, `gpu_weight_residency=true`,
`lm_head_on_device=true`, `norm_rope_attention_on_device=true`,
`residual_activation_on_device=true`, `kv_cache_on_device=true`,
`readbacks_per_layer=0`, `embedding_on_device=false`, `moe=false`.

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

The KV cache is resident on the GPU. `ModelPrefixSession::prefill_with` and
`ToolPrefixSession::prefill_with` still receive a `DenseKvCache`: the resident
path reads back the newly appended K/V rows once per forward and appends them,
so snapshots are interchangeable with the CPU path. On a cache hit the restored
host cache is uploaded to the GPU mirror once (validated by a first/last-row
fingerprint); decode then runs entirely against the GPU mirror.

Measured on this host (Intel HD 530, release, 256-token repeated prompt, exact
repeat):

| run | time | tokens run |
|---|---:|---:|
| full GPU prefill (no cache) | 148,513 ms | 256 |
| cold cache, first prefill | 148,882 ms | 256 |
| exact repeat, warm cache | **313 ms** | 0 |

Warm logits are bit-identical (`max-abs 0.0`) to the full GPU prefill; the hit
path returns the stored next-token logits and runs zero prefill. Tool-prefix
reuse is covered by the same mechanism and by the synthetic Vulkan tests.

## Conformance (measured on this host)

Reference: `tests/vulkan_gguf_conformance.rs`, run with
`FERRISRES_GGUF_CONFORMANCE=1 cargo test --release --test
vulkan_gguf_conformance -- --nocapture`.

Prompt `Hello` → tokens `[0, 36417]`; MiniCPM5-1B Q4_K/Q6_K; Intel HD 530
(Vulkan, hardware):

| step | max-abs logit diff | mean-abs diff | greedy argmax equal |
|---|---:|---:|---|
| prefill | 8.7e-4 | 1.6e-4 | yes |
| decode step 2 | 7.1e-4 | 1.2e-4 | yes |

The earlier hybrid path measured 3.9e-5 / 3.2e-5 because norm, RoPE and
attention were the CPU's own arithmetic. They now run as GPU compute passes with
a different reduction order, so the observed difference is larger but still
well inside the documented **1e-2 max-abs** bound (11× margin). Greedy tokens
must match exactly, and do. End-to-end greedy output (`temperature=0`, 4 tokens)
is `[8181, 33, 280, 4321]` → `" Paris, a city"`, identical to CPU and to the
previous hybrid Vulkan path.

The conformance suite also runs the real 256-token prefix-cache repeat above and
asserts `max |Δlogit| = 0`, `prefilled_tokens = 0`, and identical greedy output.
`FERRISRES_PREFIX_DETERMINISM=1` adds a second independent full prefill and
checks it is bit-identical.

## Measured CPU vs Vulkan matrix

Host caveat: 4 vCPU, 15 GiB RAM, Intel HD 530 (Skylake GT2), Mesa 26. Other
agents were compiling on the same host during these runs, so absolute numbers
are noisy. All rows use the **release** binary, the same checkpoint and
tokenizer, `temperature=0`. `RSS` is peak `VmHWM`; resident weights are device
buffer bytes after upload.

| run | prefill tok/s | TTFT | decode tok/s | peak RSS |
|---|---:|---:|---:|---:|
| CPU reference, 6-token prompt (old measurement) | 2.70 | 2.22 s | 1.50 | 645 MiB |
| **Resident Vulkan, 6-token prompt** | 1.63 | 3.68 s | 1.67 | 751 MiB |
| **Resident Vulkan, 128-token prefill** | 1.727 | 74.1 s | 1.264 | 752 MiB |
| **Resident Vulkan, 512-token prefill** | 1.709 | 299.7 s | 1.208 | 752 MiB |
| Old hybrid Vulkan, 6-token prompt | 1.63 | 3.67 s | 1.68 | 795 MiB |
| llvmpipe (old, 6-token) | 0.141 | 42.5 s | 0.144 | 1.56 GiB |

Load-to-ready: model mmap ~0.05–0.25 s, weight upload ~0.9–2.4 s, `resident_mb`
543. VRAM is not separately reported because the iGPU shares system RAM.

Read honestly: on this 4-core box with an integrated GPU, the resident pipeline
does **not** beat the CPU or the old hybrid path. Prefill is ~1.73 tok/s at both
128 and 512 (the earlier hybrid was 1.63), and decode is 1.2–1.67 tok/s versus
1.50 CPU / 1.68 hybrid. The per-layer submission barrier required by the Intel
driver removes the overlap that made the queued (and numerically wrong) version
look faster; without that barrier the same run produced non-deterministic
logits and GPU resets. The gain that is real and measured is architectural:
zero per-layer readbacks, a fully resident hidden state and KV cache, and a
prefix-cache hit that runs 0 prefill tokens with bit-identical logits. A
discrete GPU with its own memory is the case where this should pay off, but that
is a prediction; it remains unmeasured here (Kaggle queued).

## Remaining work / parity gaps

1. **Embedding gather is still CPU.** It is one mmap row read per token; a GPU
   gather would dequantise the 185 MB table instead. The hidden vector is
   uploaded once per forward. Reported as `embedding_on_device=false`.
2. **Per-layer submission barrier.** Required by the Intel driver for
   determinism. A driver/wgpu fix or a single-slice explicit-barrier design
   would restore CPU/GPU overlap; that is the main performance follow-up.
3. **LM-head and KV-row readbacks** are inherent to logits and host snapshots;
   they are once per forward (or per 128-token chunk), not per layer.
4. **MoE** is not on the Vulkan GGUF path. MiniCPM5-1B is dense; the 15B MoE
   path remains CPU.
5. **Qwen4** remains unsupported (architecture, IQ-quants, SSM/QSA/MoE
   primitives).
6. **Quant types**: Q5_K, Q4_0, Q2_K and the IQ family run on CPU only; the
   Vulkan uploader refuses them rather than silently substituting zeros.
7. **Fallback models**: LoRA adapters, Q/K/V biases, QK-norm, PLE and MoE use
   the old hybrid GPU-projection branch, so those models keep CPU attention.
8. **Snapshot backend is not in the key.** Snapshots written by the Vulkan path
   can be restored by the CPU path (and vice versa); both use the same f32
   `DenseKvCache`.

## When the resident path is selected

The resident path is the default **only on a discrete GPU**
(`wgpu::DeviceType::DiscreteGpu`). Integrated and software adapters default to
the hybrid projection path, because the only integrated GPU measured here
(Intel HD 530) is slightly slower with resident decode (1.26 vs 1.68 tok/s at
6 tokens) and the resident path has no per-layer CPU/GPU overlap.

Override for measurement with `FERRISRES_GPU_RESIDENT=1` (force resident) or
`FERRISRES_GPU_RESIDENT=0` (force hybrid). The T4 run should decide whether the
discrete default is correct; until then, the rule above never regresses the
measured integrated-GPU path.
