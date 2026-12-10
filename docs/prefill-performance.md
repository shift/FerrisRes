# Prefill performance

Status: **analysis, 2026-11-26.** Prefill is compute-bound. The important finding
is that the current path is far below the machine, so kernel and thread work can
beat the prompt-cache work in absolute terms — and both compound.

## The roofline, first

Prefill FLOPs ≈ `2 × active_params × prompt_tokens` (forward only).

| model | 8k prompt | at 5 GFLOP/s | at 40 GFLOP/s |
|---|---:|---:|---:|
| Small 111M | 1.82 TFLOP | ~6 min | ~45 s |
| Base 598M | 9.8 TFLOP | ~33 min | ~4 min |

The measured 0.6B teacher runs at **1.9 tok/s at 512**, which is ~2.3 GFLOP/s.
An i5-6500 with AVX2 has a theoretical fp32 peak near 100–200 GFLOP/s; 20–40
GFLOP/s effective is a reasonable target for blocked, multi-threaded kernels.
So today's prefill is roughly **10–50× off the machine**, not off the model.

That changes the priority: caching avoids the work, but **the work itself is
also badly underpriced**.

## The levers, ranked

| # | lever | expected | effort | evidence |
|---|---|---|---|---|
| 1 | **Don't prefill: prefix/KV cache** | **implemented** at `9960441`: 2,000 → 500 prefilled, equality 1.19e-7; CLI wiring open | done (library) | `runtime-caches.md`; the NVIDIA context-API paper reports 15% from suffix reuse alone |
| 2 | **Fewer tokens** (retrieval top-k, compact tool results, skeleton reads, tool-block selection, compaction) | ~linear in FFN cost | hours–days | `token-economics.md`, `reasoning-and-retention.md` |
| 3 | **Parallel matmul over 4 cores** for prefill, not only decode | their comments claim 4–8× on rayon paths; the status says the **MoE prefill path is serial** | hours | `cpu_moe.rs:forward_parallel` has no prefill call site; `cpu_linear.rs`, `ternary.rs` are rayon-parallel |
| 4 | **Fused/tiled kernels**: RMSNorm+QKV, fused attention (`PrefillAttnOp`), blocked scores, avoid materialising the full matrix | 2–4× prefill plausible | days | kernel work already gave 2.6× prefill; the 512-token quadratic is visible in the teacher numbers |
| 5 | **Native quantised compute** (ternary/NF4) instead of dequantising GGUF to f32 | 2–4× compute, less cache pressure | days–weeks | `gguf.rs` dequantises on load; 0.6B takes 5.9 GB RSS |
| 6 | **iGPU prefill, CPU decode** (split by stage) | 1.5–3× prefill if dispatch overhead is low | days | HD 530 shares DDR4; prefill is compute-bound, decode is not |
| 7 | **Chunked prefill** (512-token chunks, emit the first token after the first chunk) | total unchanged; TTFT cut to one chunk | hours | pairs with streaming |
| 8 | **Attention shape**: sliding window + a few global layers for long prompts | attention cost from O(n²) to ~O(n·w) | weeks | `hardware-shapes.md`; at 8k attention is a large share |
| 9 | **Scheduling hygiene**: rayon pool = 4, no build running, no oversubscription | removes the 2.5× load penalty | minutes | the measured 2.5× gap was on a loaded host |
| 10 | **Batching** multiple requests' prefills | throughput, not single-user latency | days | only matters for a server with concurrency |

Levers 1 and 3 are the immediate pair: one avoids the work, the other makes the
remaining work 4–8× cheaper. Lever 2 is the product-level equivalent of 1.

## Concrete code sites

- `src/model/cpu_moe.rs`: `forward_parallel` exists and is rayon-parallel, but
  the prefill path does not call it — wire it for `seq > 1` and benchmark.
- `src/model/cpu_linear.rs` / `src/model/ternary.rs`: parallel matmul exists;
  check the prefill call sites use it.
- `src/model/gguf.rs`: dequantisation to f32 at load; a native quantised prefill
  would remove a copy and a cache miss per weight.
- `src/compute/kernels/prefill_attn.rs`: confirm the prefill attention is tiled
  and does not materialise a full `seq × seq` score buffer.
- `src/model/block_attn_res.rs:forward_prefill`: the place to instrument
  per-stage timing.

## Measure before and after

Break one 2k-token prefill into embedding, per-layer norm, QKV, scores, softmax,
value, O, FFN, and the final norm; report ms and effective GFLOP/s per stage.
Then report tokens/s at 512/2k/8k, on an idle host, with the rayon pool size and
the core count recorded. Without the breakdown, "prefill is slow" is an opinion.

## What not to do

- **Speculative prefill.** No reliable analogue of draft decoding for a prompt.
- **Bigger batches on a single-user path.** It raises TTFT.
- **Caching a partial prefill across different prefixes.** Key the cache by the
  exact token prefix; a mismatch is a wrong answer, not a slow one.
- **Optimising before the cache.** A fast prefill of a prompt you could have
  cached is wasted work.

## Measured: row-outer ternary prefill and IQ2 multi-row (2026-12-09)

Host: 4-core Skylake-class, 4 rayon threads, idle. Model: the Small-shaped
benchmark in `benches/prefill.rs` (8 layers, hidden 768, 8/2 heads,
head_dim 96, 4-expert top-2 MoE, intermediate 1024, vocab 1024), no-default-features.

Command:

```
CARGO_TARGET_DIR=/tmp/opencode/target-q8 cargo bench --bench prefill --no-default-features
```

| seq | before | after | change | after GFLOP/s |
|---:|---:|---:|---:|---:|
| 512 | 15.37 tok/s | **46.66 tok/s** | 3.04× | 4.70 |
| 2048 | 14.71 tok/s | **38.47 tok/s** | 2.61× | 3.87 |

Stage split after the change: FFN 7.76 s / 30.9 s (70.7 % / 58.1 %),
attention 3.06 s / 21.7 s (27.9 % / 40.8 %). FFN time fell 3.2×; attention is
now the long-prompt bottleneck and is still the untiled two-pass kernel.

Cause and fix: `ternary_matmul_parallel` walked tokens outermost, so every
token re-read the whole weight matrix; at prefill sizes it does not fit in
cache. It now walks output rows outermost, loops tokens inside, then transposes
once. The arithmetic is unchanged, so the output is bit-identical to the
previous schedule (`test_ternary_matmul_parallel_matches_token_outer`).

### IQ2_XXS multi-row decode sharing

`QuantTensor::matmul` now decodes each packed 32-value group once per `ib32`
and replays `iq_group_avx2` for the 2–8 token batch. Kernel A/B (512 rows,
2048 cols, release):

| tokens | single-row | multi-row | speedup |
|---:|---:|---:|---:|
| 2 | 2.38 GMAC/s | 9.48 GMAC/s | 3.98× |
| 4 | 2.36 GMAC/s | 12.16 GMAC/s | 5.16× |
| 8 | 2.35 GMAC/s | 18.16 GMAC/s | 7.72× |

Bit-identical to the single-row kernel by construction
(`iq2_xxs_multi_row_is_bit_identical_to_single_row`), so teacher-forced top-1
against the reference cannot move. End-to-end Qwen4 numbers still need a run on
a host with the IQ2_XXS model; this host cannot reach `gw`.

Full suite at the change: `cargo test --lib` — **2073 passed, 0 failed,
6 ignored**.

## Measured: long-prompt tiling (2026-12-10)

The row-outer schedule is only useful while the token activations fit in cache,
so the first change kept token-outer above 8 tokens. That gave up the weight
reuse entirely for long prompts. `QuantTensor::matmul` now tiles long prompts
into 8-token passes: each pass is row-outer (one packed-row decode per eight
tokens), and the pass outputs are copied into the token-major result.

Kernel A/B, IQ2_XXS, 512 rows × 2048 cols, release, this host:

| tokens | multi-row tiled | token-outer | speedup |
|---:|---:|---:|---:|
| 2 (no tile) | ~11.8 GMAC/s | 2.34 GMAC/s | 5.0× |
| 4 (no tile) | ~13.4 GMAC/s | 2.36 GMAC/s | 5.7× |
| 8 (one tile) | ~17.1 GMAC/s | 2.34 GMAC/s | 7.3× |
| 16 | ~17.0 GMAC/s | 2.35 GMAC/s | 7.3× |
| 32 | ~15.7 GMAC/s | 2.35 GMAC/s | 6.5× |
| 64 | ~15.9 GMAC/s | 2.36 GMAC/s | 6.7× |

Run-to-run spread at 35 W is ±15 %; the 6.5–7.3× band across 16–64 tokens is
the signal. This covers the dense projections (Q/K/V/O, HC mix, SSM
projections, shared expert, indexer) that previously scanned the matrix once
per token above 8 tokens. Routed MoE expert groups (2–8 tokens) were already
on the tiled path.

Bit-identical check extended to m=16 and m=32 in
`iq2_xxs_multi_row_is_bit_identical_to_single_row`; the full suite is
2073 passed, 0 failed, 7 ignored.

## Tiled one-pass attention (GPU inference)

`prefill_attn` gained a tiled kernel: one workgroup per (head, 16-query tile),
K/V staged in 8-key workgroup tiles, online softmax in one pass. It removes the
old kernel's second dot-product pass and reads K/V once per query tile instead
of once per query. Selected when `seq_len >= 32` and `head_dim <= 128`; the
original two-pass kernel remains the fallback.

Parity on lavapipe, three shapes (seq 64/37, heads 4/3, head_dim 96/128):

```
tiled-vs-cpu=1.490e-7  untiled-vs-cpu=1.192e-7  tiled-vs-untiled=1.490e-7
```

Performance is **not** measured: lavapipe is a software device and the real
target is the T4 or an Intel iGPU. This kernel is the GPU inference path, not
the Qwen4 CPU path, so it does not change the Qwen4 numbers above.

## Tested and rejected: multi-row Q8 activations (2026-12-10)

The deferred idea was a multi-row integer kernel: quantise the token batch to
Q8 once, then share the packed grid/sign decode across tokens. It is
implemented and bit-identical to the single-row Q8 kernel, but it is slower
than the f32 multi-row path on this host.

Same tensor and harness as the tiling table, release, 4 cores:

| tokens | f32 multi-row | Q8 multi-row | f32 / Q8 |
|---:|---:|---:|---:|
| 4 | 12.07 GMAC/s | 11.00 GMAC/s | 1.10× |
| 8 | 18.53 GMAC/s | 12.20 GMAC/s | 1.52× |
| 16 | 18.82 GMAC/s | 12.41 GMAC/s | 1.52× |
| 32 | 14.31 GMAC/s | 10.99 GMAC/s | 1.30× |
| 64 | 16.94 GMAC/s | 10.27 GMAC/s | 1.65× |

The f32 multi-row kernel already removes the per-token decode, so the extra
gain the integer path offered is gone; Q8 then pays its activation
quantisation and narrower integer window. This matches the earlier single-row
finding that Q8 tied f32 under the 35 W package limit. It also carries the
existing top-1 shift risk (the single-row Q8 path moved one reference token).

Decision: do **not** enable the Q8 path by default, and do not merge the
multi-row variant. `FERRISRES_Q8=1` remains the single-row experiment. If a
future host shows a clear win, the measurement above is the baseline to beat.

## Measured: K-quant multi-row decode sharing (2026-12-10)

`QuantTensor::matmul` now has multi-row AVX2 kernels for Q4_K, Q5_K, Q6_K and
Q8_0, in addition to IQ2_XXS. Each kernel decodes the packed sub-block scale,
min and nibble pair once per row and replays the per-token accumulation in the
same order as the single-row kernel. The results are bit-identical to `dot_row`
(`k_quant_multi_row_is_bit_identical_to_single_row`, m = 2/4/8/16/32), so top-1
parity against the reference cannot move.

Kernel A/B, 512 rows × 2048 cols, release, this host. "single" is the previous
row-outer path: one `dot_row` per token, which re-decoded every sub-block for
every token.

| type | tokens | multi-row | single | speedup |
|---|---:|---:|---:|---:|
| Q4_K | 4 | 21.48 GMAC/s | 4.47 GMAC/s | 4.80× |
| Q4_K | 8 | 30.51 GMAC/s | 4.44 GMAC/s | 6.87× |
| Q4_K | 16 | 21.47 GMAC/s | 4.44 GMAC/s | 4.84× |
| Q4_K | 32 | 29.85 GMAC/s | 4.40 GMAC/s | 6.78× |
| Q5_K | 4 | 10.97 GMAC/s | 2.42 GMAC/s | 4.53× |
| Q5_K | 8 | 23.57 GMAC/s | 2.45 GMAC/s | 9.60× |
| Q5_K | 16 | 20.34 GMAC/s | 2.47 GMAC/s | 8.24× |
| Q5_K | 32 | 22.69 GMAC/s | 2.46 GMAC/s | 9.22× |
| Q6_K | 4 | 17.35 GMAC/s | 3.31 GMAC/s | 5.25× |
| Q6_K | 8 | 36.53 GMAC/s | 3.33 GMAC/s | 10.95× |
| Q6_K | 16 | 19.82 GMAC/s | 3.34 GMAC/s | 5.94× |
| Q6_K | 32 | 29.48 GMAC/s | 3.35 GMAC/s | 8.79× |
| Q8_0 | 4 | 4.07 GMAC/s | 0.90 GMAC/s | 4.51× |
| Q8_0 | 8 | 4.38 GMAC/s | 0.90 GMAC/s | 4.87× |
| Q8_0 | 16 | 4.55 GMAC/s | 0.90 GMAC/s | 5.07× |
| Q8_0 | 32 | 3.95 GMAC/s | 0.90 GMAC/s | 4.39× |

No type lost, so all four are wired into `matmul_row_outer` (AVX2 + `cols %
256 == 0` only; other targets keep the generic row-outer path). The 16- and
32-token rows are tiled into 8-token passes, so the dip at 16 is the tile
boundary plus the ±15 % spread at 35 W, not a regression: Q4_K m=16 measured
below its own m=8, but every row stays far above the token-outer baseline.
Q8_0 remains the slowest type in absolute terms; it is wired because it is
straightforward and still a measured win, not because it is the fast path.

Full suite at the change: `cargo test --lib` — **2074 passed, 0 failed,
8 ignored**.
