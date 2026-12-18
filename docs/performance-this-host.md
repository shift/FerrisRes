# Performance on this host

Status: **2026-12-08.** There are two different machines in this repository's
notes, and they must not be mixed:

- **`gw`** (`192.168.1.148`): i5-8400T, 6 cores, 31 GiB DDR4, Intel HD 530.
  This is the **model-inference measurement host** for the numbers below. Runs
  use the release binary, `temperature=0`, mmap-backed GGUF, 5 threads. The
  35 W package limit makes absolute throughput vary by ~10–15% between windows
  (cores swing from ~0.8 to ~3.2 GHz), so treat ratios as the signal.
- **Local dev host**: i5-6500, 4 cores, 6 MB L3, 32 GB RAM, Intel HD 530. It is
  used for Vulkan and training smoke tests. Other agents were compiling during
  those runs, so its numbers are **noisy and not final**.

Every number is labelled **measured**, **calculated** or **unknown**. A
calculated number is not a promise.

## MiniCPM5-1B context curve (measured, `gw`)

Checkpoint: `~/models/MiniCPM5-1B-Q4_K_M.gguf`, `--config minicpm5-1b`,
greedy, 5 threads. "Cold" is a normal prefill with no prefix cache. "Warm" is
the `--prefix-cache` hit path, reported as wall-clock prefill time.

| prompt tokens | cold prefill tok/s | warm prefill wall time | decode tok/s |
|---:|---:|---:|---:|
| 116 | **12.94** | **0.122 s** | **9.89** |
| 3,460 | **2.39** | **2.58 s** | **0.68** |

Cold prefill on this host follows a quadratic-plus-linear fit:

```
T(N) ≈ 65.6·N + 0.1019·N²        (milliseconds, N = prompt tokens)
```

That predicts ~9.0 s for 116 tokens (12.9 tok/s) and ~1,447 s for 3,460
tokens (2.39 tok/s), matching the measured points. The linear term is the
per-token work; the quadratic term is attention. Decode also slows with context
(9.89 → 0.68 tok/s) because every step reads a longer KV cache.

**Consequence:** the prefix cache is not an optimisation. At 3.5k tokens a cold
prefill is ~24 minutes on this host; a warm hit removes the repeated prefix
entirely. Long prompts should reuse a prefix or be compacted.

## Model throughput (measured, `gw`)

All rows are greedy, 5 threads, mmap. Peak RSS is the process `VmHWM`/`VmRSS`
reported by the run. llama.cpp is the same checkpoint on the same box.

| model | quant | prefill tok/s | decode tok/s | peak RSS | reference / correctness |
|---|---|---:|---:|---:|---|
| MiniCPM5-1B | Q4_K_M | 12.94 (116 tok) → 2.39 (3,460 tok) | 9.89 → 0.68 | ~648 MiB | readable output; see context curve above |
| MiniCPM5-2B | Q4_K_M | unknown | unknown | 1,478,464 KB | readable output; no throughput row recorded |
| Qwen2.5-Coder-7B-Instruct | Q6_K + Q/K/V bias | unknown | unknown | unknown | first token 12095 (` Paris`); loader/parity record only |
| **MiniCPM5-15B-A2.5B** | IQ2_S | **~2.0** | **2.25** | **~3.1 GiB** | llama.cpp **6.33 / 6.11**; **exact greedy match** |
| **Qwen4-35B-A3B** | IQ3_XXS | **2.9** | **2.8** | **3.7 GiB** | llama.cpp ~5.5 pp / 3.6 tg in a throttled window; **9/11** top-1 |

Notes:

- **MiniCPM5-15B MoE.** The first run, before IQ3_S/IQ4_XS fused GEMV, was
  0.87 prefill / 0.84 decode. The current fused path is ~2.0 / 2.25. The
  remaining gap is the sparse expert gather (16 of 160 experts per token) and
  the 35 W package ceiling, not row decoding. `FERRISRES_Q8=1` can reach
  2.43 / 3.07 in a high-clock window, but it is opt-in because the throttled
  window shows only ~3% over baseline.
- **Qwen4.** The 2.9 / 2.8 row is a high-clock window; the same binary runs
  1.2–1.4 tok/s under throttling. Qwen4 is **experimental** and only 9/11
  teacher-forced top-1 vs llama.cpp, not exact logits parity. `--threads 6`
  pushes the package into a power cliff; 5 threads is fastest here.
- MiniCPM5-1B and MiniCPM5-2B are the only dense GGUF rows with both a
  correctness record and a recorded throughput row. No Qwen2.5-7B throughput
  number is recorded, so none is quoted.
- **Sparse-delta overlay correction cost (measured, `gw`).** The runtime
  output-space correction `y[row] += delta·x[col]` over the unchanged fused
  quant GEMV adds **no measurable overhead up to nnz=4096**: best-of-7
  forwards of the P0 prompt at nnz = 1/8/64/512/4096 all sit within the
  host's ±2–3% run-to-run noise band (several deltas are negative, the
  signature of the 35 W clock swing, not signal). Base forward ≈ 455–458 ms.
  Expected: the correction is O(nnz) over an O(rows×cols)=O(3.1M) GEMV per
  layer. See `docs/research/diffset-p4-results.md`. This is a correction,
  not an optimisation — no decode tok/s gain is claimed.

## Vulkan vs CPU (measured, local dev host — noisy)

Intel HD 530, release binary, MiniCPM5-1B Q4_K_M, `temperature=0`. Other agents
were compiling on the same host during these runs, so absolute numbers are
indicative, not final. The **conformance** result is the durable part.

| run | prefill tok/s | TTFT | decode tok/s | peak RSS |
|---|---:|---:|---:|---:|
| CPU reference, 6-token prompt | **2.70** | 2.22 s | **1.50** | 645 MiB |
| **Resident Vulkan**, 6-token prompt | **1.63** | 3.68 s | **1.67** | 751 MiB |
| **Resident Vulkan**, 128-token prefill | 1.73 | 74.1 s | **1.26** | 752 MiB |
| **Resident Vulkan**, 512-token prefill | 1.71 | 299.7 s | 1.21 | 752 MiB |
| Old hybrid Vulkan, 6-token prompt | 1.63 | 3.67 s | **1.68** | 795 MiB |

Conformance (CPU vs resident Vulkan): max-abs logit diff **8.7e-4** prefill /
**7.1e-4** decode, inside the documented **1e-2** bound; greedy output
identical (`" Paris, a city"`). The earlier hybrid path measured 3.9e-5 / 3.2e-5
because norm/RoPE/attention were CPU arithmetic; the resident path runs them as
GPU compute passes with a different reduction order.

Prefix-cache parity on Vulkan (exact 256-token repeat): full prefill
**148,513 ms** vs warm hit **313 ms** (474×, 0 tokens prefilled, bit-identical
logits). CPU and Vulkan share the same f32 `DenseKvCache` snapshot format, so
entries are interchangeable.

**Why integrated defaults to hybrid.** The Intel driver needs a per-layer
submission barrier for deterministic results, which removes CPU/GPU overlap. On
this iGPU the resident path is slightly *slower* than hybrid (decode 1.26 vs
1.68 tok/s at 6 tokens). The resident path is therefore the default only on a
discrete GPU. `FERRISRES_GPU_RESIDENT=1|0` forces it for measurement. A T4 /
discrete-GPU run is unmeasured (Kaggle queue).

## Training (mostly local dev host)

- **111M gate run (T4):** 977 steps, loss 7.87→3.50, **460 tok/s**, GPU parity
  5/5, MTP + RiRoPE, FRTRAIN1 v6 resume. There is still no validated shipping
  checkpoint; the gate corpus was ~1.7M unique tokens.
- **GPU loop, Intel HD 530 (local dev host):** tiny config, 200 steps, loss
  3.557→0.0026 in **32.8 s** on the wgpu path (`73a6902`). This is a smoke
  test, not a model benchmark. No T4 training row exists for this shape.
- **CPU f32 reference (calculated):** a step is roughly `6·N` FLOPs per token;
  at an effective 20–40 GFLOP/s on four cores that is ~30–60 tok/s for a 111M
  model. A 2B-token run is therefore **hundreds of days**. This host is for
  correctness and smoke tests, not training.
- **Armor L1 (local, measured):** 2.2M params, 128 tokens, ~10k examples,
  **3,997 s** (~2.5 examples/s).
- `train` learns and resumes (loss 3.65 → 0.0009 on the overfit test), but no
  tokens/s at scale is recorded on this host.

## Calculated only (not measured tiers)

These used to be presented as this host's expectations. They are **layout
calculations** at 6.3 GB/s, 8k context, with a 2.5× load factor, not measured
tier rows:

| tier | bytes/token (layout) | calculated tok/s | realistic tok/s (est.) |
|---|---:|---:|---:|
| Nano 46M | 17 MB | ~420 | ~170 |
| Small 111M | 36 MB | ~163 | ~65 |
| Base 598M | 195 MB | ~49 | ~20 |
| Large 1B | 299 MB (top-1) | ~49 | ~20 |

Do not quote these as achieved throughput. The measured rows above are the
achieved ones.

## What to measure next

1. A T4 / discrete-GPU run of the Vulkan resident path (the case it is designed
   for).
2. Throughput for Qwen2.5-Coder-7B and MiniCPM5-2B, which have correctness
   records but no clean prefill/decode row.
3. Real Mixtral 8x7B and Qwen3-30B-A3B checkpoints (still
   implemented-unverified).
4. Qwen4 exact logits parity and `nextn`/MTP.
5. Prefix/tool-prefix reuse on longer agentic prompts, on both CPU and Vulkan.
6. A real 111M run with a larger, mixed corpus.
