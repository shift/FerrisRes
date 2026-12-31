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

## MiniCPM5-1B standalone + RAG (measured, `gw`, 2026-12-24)

Verification build: branch `fix/quant-matmul-tail-tile`, deployed as
`/home/shift/ferrisres-tailfix`; built with `cargo build --bin ferrisres`
(the workspace dev profile sets `opt-level = 3` for the binary package, but this
is not the release profile). Checkpoint
`/home/shift/models/MiniCPM5-1B-Q4_K_M.gguf`, `--config minicpm5-1b
--model-format gguf --no-default-persona`, greedy (`--temperature 0.0`), 32
generated tokens, serial runs, `--threads 5`.

Prompt: `"What is the FerrisRes validation codename?"`. RAG top-k uses
`--rag-file`: top-1 is `/home/shift/nemochonk_rag.txt` (1 doc); top-2 is
`/home/shift/nemochonk_calib_broad.txt` (4 docs).

| run | retrieved | prompt tokens | prefill ms (tok/s) | decode ms (tok/s) | wall ms | peak RSS | output |
|---|---|---:|---:|---:|---:|---:|---|
| no RAG | — | 9 | 767 (11.72) | 5,871 (5.45) | 7,084 | 645 MiB | degenerate multilingual text, no codename |
| RAG top-1 | `doc-0` 1.0524 (50 chars) | 52 | 3,973 (13.09) | 6,514 (4.91) | 10,993 | 645 MiB | ` BLUE-LANTERN` + correct explanation |
| RAG top-2 | `doc-1` 1.0230 (50 chars), `doc-0` 0.2914 (113 chars) | 96 | 7,755 (12.38) | 6,137 (5.21) | 14,285 | 646 MiB | ` BLUE-LANTERN`, then repetitive but correct |

Default `--threads 0` (all 6 cores) gave the same prefill/wall within ~1% and
decode 5.22–5.82 tok/s; the spread is the 35 W package window. These are
dev-profile numbers from the verification build; compare within this section,
not with the release-binary rows above.

RAG increases prompt length (9 → 52 → 96 tokens) and therefore prefill/wall
time, while decode stays ~5–6 tok/s and peak RSS is unchanged at ~645 MiB.
Top-1 was the best of these runs: exact codename and a non-repetitive answer.

### Release-profile comparison (measured, `gw`, 2026-12-24)

Same prompt, checkpoint, and flags, but built with
`cargo build --release --bin ferrisres` and deployed as
`/home/shift/ferrisres-release`. All benchmark numbers in this repository must
use release binaries; the dev-profile rows above are kept for comparison only.

| run | prompt tokens | prefill ms (tok/s) | decode ms (tok/s) | wall ms | peak RSS | dev→release speedup |
|---|---:|---:|---:|---:|---:|---|
| no RAG | 9 | 451 (19.93) | 3,505 (9.13) | 4,356 | 636 MiB | decode 1.7×, prefill 1.7× |
| RAG top-1 | 52 | 2,293 (22.67) | 3,660 (8.74) | 6,368 | 637 MiB | decode 1.8×, prefill 1.7× |
| RAG top-2 | 96 | 4,780 (20.08) | 2,789 (11.47) | 8,009 | 638 MiB | decode 2.2×, prefill 1.6× |

Budget enforcement on release (`--rag-max-context-tokens 50`, `long300` doc):
prompt_len 28, prefill 895 ms (31.3 tok/s), decode 1,631 ms (9.8 tok/s),
wall 2,867 ms, peak RSS ~4.8 MiB above baseline — matches the dev-profile
behavior (prompt_len 28) at ~2× the throughput. Release decode (~8.7–11.5
tok/s) matches the documented release-binary context-curve row (9.89 tok/s
at 116 tokens).

Budget enforcement on release with the 74,549-char single-paragraph file
(`/tmp/nemochonk_long_ctx.txt`, 120 paragraphs, top-1 retrieval): retrieved
doc-0 score=0.1078 (74,549 chars); with `--rag-max-context-tokens 50`
(≈200 chars) the prompt is capped to prompt_len 28 tokens, prefill 1,153 ms
(24.3 tok/s), decode 1,593 ms (10.0 tok/s), wall ~2.9 s — the full doc would
have added ~18k prompt tokens and dominated prefill.

### Document/context size effect (measured, `gw`, 2026-12-24)

Same binary and flags, 16 generated tokens, `--rag-top-k 1`, single prompt.
`corpus500` is a 49 KB file with 501 blank-line paragraphs (short relevant
`doc-0` + 500 unrelated notes); `long300`/`long1000` are one unbroken relevant
paragraph of 1,250 / 4,050 chars (the CLI splits only on blank lines and does
not enforce `RagConfig::max_context_tokens`).

| case | retrieved | prompt tokens | prefill ms (tok/s) | decode ms (tok/s) | wall ms | peak RSS |
|---|---|---:|---:|---:|---:|---:|
| corpus500 | `doc-0` 4.6610 (50 chars) | 52 | 4,099 (12.69) | 3,097 (5.16) | 7,698 | 645 MiB |
| long300 | `doc-0` 0.1271 (1,250 chars) | 268 | 23,438 (11.43) | 2,845 (5.62) | 26,695 | 663 MiB |
| long1000 | `doc-0` 0.1107 (4,050 chars) | 772 | 109,006 (7.08) | 8,973 (1.78) | 118,400 | 726 MiB |

Corpus file size alone (49 KB / 501 paragraphs) left the prompt at 52 tokens
and inference cost near the one-doc run; only an index-time/retrieval difference
was not separately isolated. Paragraph length drove the cost: 52 → 268 → 772
tokens raised prefill 4.1 → 23.4 → 109.0 s, increased peak RSS 645 → 663 →
726 MiB, and at 772 tokens cut decode from ~5.2 to 1.78 tok/s (the 16-token
output still began ` BLUE-LANTERN` but then began echoing context formatting).
The nested model sees the same prompt after re-tokenization; MiniCPM5-1B's
nested KV cache is calculated at ~48 KiB/token (24 layers × 2 KV heads × 128
head dim × K+V × 4 bytes), plus host cache, so long retrieved paragraphs grow
both memory and per-token attention cost. `long-document RAG inside the full
NemoChonk nested path` was not timed here (host load/prefill cost); these rows
measure the nested model itself standalone.

**Budget enforcement (new):** the CLI now exposes `--rag-max-context-tokens`
(default 2048 tokens ≈ 8192 chars). Retrieved context is capped at that
character budget: documents are added in score order until adding the next
block would overflow; blocks are never partially truncated. On gw, the
1,250-char `long300` doc with `--rag-max-context-tokens 50` (≈200 chars)
dropped the prompt from 268 to 28 tokens (prefill 23.4s → 1.9s, decode
~5.6 tok/s). Default (8192 chars) keeps the full prompt for these docs.

**Bug exposed and fixed:** the 9-token no-RAG prompt entered tiled matmul
(`m > 8`) and sent its 1-token tail tile into the 2..=8-token multi-row
kernels, panicking at `quant_gemv.rs:868`. `QuantTensor::matmul` now routes a
`t == 1` tile to `gemv_into`; regression test
`tiled_matmul_handles_single_token_tail_tile` covers `m=9`/`17` for Q4K/Q6K.

### NemoChonk sparse indexer long-context cost (measured, `gw`, 2026-12-24)

NemoChonk's `indexer.top_k=2048` (baked into the GGUF metadata) switches the
attention path from dense (keep all cached positions) to
`sparse select_indexer_top_k` only when the sequence length exceeds
`indexer_top_k`. Using the release binary on gw:

| run | prompt tokens | sparse region | observed prefill cost |
|---|---|---|---|
| dense ~2040-2049 | ≤2048 | none | completed quickly (a 2040-char prompt tokenized to 2049, so it was not a clean dense baseline; dense-scale runs complete in minutes) |
| sparse 2104 | 2104 (56 sparse tokens past 2048) | tokens 2049–2104 | run consumed >266 CPU minutes (~4.4 h CPU at ~5.2 cores) and had not completed step-0 prefill when killed |

The sparse region dominates: for a 2104-token prompt, the 56 tokens past the
2048 threshold alone required >266 CPU minutes, i.e. on the order of minutes
of CPU time per sparse token — roughly 1–2 orders of magnitude slower than
the dense region. Root cause (see
`docs/research/NEMOCHONK_GW_TEST_STATUS.md`): at seq_len ≈ top_k the sparse
path scores the query against *all* cached positions (O(seq_len × idx_dim)
per attention layer per token) and then still attends over top_k=2048 keys,
so it adds pure overhead with no attention savings; it only pays off at
much larger contexts.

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
- **111M final campaign checkpoint, Intel HD 530, release binary, seq 2048
  (2026-12-31):** same step-17523 checkpoint resumed for one lr-0 step; row
  attention **211.971 s/step** vs tiled attention **80.192 s/step** (2.64×),
  identical loss 11.775414. The companion same-checkpoint T4 run at production
  seq 4096 measured 21.024 s/step row vs 12.345 s/step tiled (1.70×) at
  identical loss 11.734490. Both are single-step checks, not steady-state
  averages; details are in
  [`frs-s-downstream-gates.md`](frs-s-downstream-gates.md).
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
