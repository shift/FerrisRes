# Qwen4 inference scorecard

Status: **living measurement record.** Every row is labelled **measured**,
**pending** or **calculated**. A calculated number is not a result. Do not
compare rows with different quants, thread counts or prompt lengths against each
other without saying so.

Host for all current rows: `gw` — i5-8400T, 6 cores, 31 GiB, UHD 630, 35 W
package limit. The package limit makes run-to-run spread ~10–15 %; ratios are
the signal.

Model: `Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS.gguf`, 21.54 GiB, 56.38 B params,
IQ2_XXS (2.0625 bpw), ~3 B active per token. Greedy, `--threads 5`.

## 1. End-to-end

Measured on `perf/qwen4-infer` and `feat/qwen4-batch-prefill` (see
`qwen4-perf-pass.md` for the full narrative and phase profiling).

| case | prompt tok | prefill tok/s | decode tok/s | peak RSS | source |
|---|---:|---:|---:|---:|---|
| perf pass, before | 5 | 0.44 (11.4 s) | 0.23 (34.2 s) | 3.65 GiB | `perf/qwen4-infer` |
| perf pass, after | 5 | **2.9** (1.75 s) | **2.7** (2.95 s) | 3.74 GiB | same |
| batch prefill, before | 5 | 2.34 | — | 3.2 GiB | `feat/qwen4-batch-prefill` |
| batch prefill, after | 5 | 3.10 | ~2.9 | 3.2 GiB | same |
| batch prefill, before | 61 | 2.61 | — | — | same |
| batch prefill, after | 61 | **3.27** | ~2.9 | — | same |
| batch prefill, before | 121 | 2.74 | — | 5.4 GiB | same |
| batch prefill, after | 121 | **3.39** | ~2.9 | 5.4 GiB | same |
| 81-token profile | 81 | 36.8 s → 27.7 s total | — | — | same |

Per-token decode split at 5 threads (~0.35 s/token): SSM 34 %, MoE 36 %,
HC mix 13 %, head 9 %, attention 7 %.

### Measured on gw: `perf/iq2-multrow-q8` is neutral end-to-end

One binary at `b719356`; the only difference between arms is `FERRISRES_MULTIROW`.
Prompts printed 5 / 56 / 126 tokens (the neutral sentence is 14 tokens), 8
generated, 5 threads, greedy. Means of 4–5 samples; per-cell spread 1–22 %, worst
at 5 tokens where one 2.59 outlier dominates. Generated text was byte-identical
across arms.

| prompt tok | on (tiled) | off (token-outer) | delta |
|---:|---:|---:|---:|
| 5 | 3.03 | 2.96 | +2.3 % |
| 56 | 3.38 | 3.37 | +0.5 % |
| 126 | 3.51 | 3.39 | +3.7 % |

Decode measured 2.22 / 2.27 / 1.99 (on) versus 2.55 / 2.46 / 2.59 (off), but the
flag cannot reach the `m == 1` path: `matmul` returns to `gemv_into` before the
`multirow_enabled()` check. Treat this as power/heap state, not a causal decode
regression.

Phase split at 126 tokens (2 reps): HC mix **6.21 s vs 5.05 s (+23 %)**,
MoE 13.66 vs 15.57 (−12 %), SSM 13.08 vs 13.64 (−4 %), attention 3.00 vs 3.09
(−3 %), total 36.2 vs 37.6 s (~0). The effect persists with the arm order
reversed.

**Conclusion: the kernel-level 6–8× does not translate.** The row-outer schedule
loses on HC-mix shapes and wins in MoE, and the two cancel. This is the measured
lesson that a kernel A/B is not an end-to-end result. The combined candidate
below is the next test, because its K-quant kernels target exactly the HC/SSM/
head types that regressed.

### Pending: combined `int/qwen4-perf`

`int/qwen4-perf` (`2774d77`) merges `perf/iq2-multrow-q8` and
`perf/kquant-multirow`: tiling + IQ2 multi-row, multi-row AVX2 kernels for
Q4_K/Q5_K/Q6_K/Q8_0, and the fused DeltaNet state update. Its end-to-end A/B is
running on gw at the same 5/56/126 prompts, default versus
`FERRISRES_MULTIROW=0`, with arm order reversed once. That run decides whether
the combined kernels beat the neutral single-branch result.

## 2. Kernel-level measurements

Measured on a 4-core Skylake-class host, release, 4 rayon threads. These are
kernel A/Bs, not end-to-end, and the 4-core/6-core difference means the absolute
numbers do not transfer to `gw`.

### Ternary prefill (BlockAttnRes Small benchmark, 8 layers, hidden 768)

| seq | before | after | change |
|---:|---:|---:|---:|
| 512 | 15.37 tok/s | **46.66 tok/s** | 3.04× |
| 2048 | 14.71 tok/s | **38.47 tok/s** | 2.61× |

Cause: `ternary_matmul_parallel` walked tokens outermost and re-read the weight
matrix per token. Row-outer now reads it once per batch. Attention became the
long-prompt bottleneck (40.8 % at 2,048) and is still the untiled two-pass
kernel for this path.

### IQ2_XXS multi-row + tiling

| tokens | f32 multi-row | token-outer | speedup |
|---:|---:|---:|---:|
| 2 | 11.8 GMAC/s | 2.34 | 5.0× |
| 4 | 12.1 | 2.37 | 5.1× |
| 8 | 18.5 | 2.36 | 7.9× |
| 16 | 18.8 | 2.35 | 8.0× |
| 32 | 14.3 | 2.35 | 6.1× |
| 64 | 16.9 | 2.36 | 7.2× |

### K-quant multi-row (measured, kernel A/B)

`perf/kquant-multirow` (`61fb0b8`): Q4_K/Q5_K/Q6_K/Q8_0 decode the packed
sub-block scale/min/nibble once per row and replay the per-token accumulation.
Bit-identical to `dot_row` at m = 2/4/8/16/32, so top-1 cannot move. All four
types measured faster, so all four are wired (AVX2 + `cols % 256 == 0`):

| type | speedup range, m=4..32 |
|---|---:|
| Q4_K | 4.8–6.9× |
| Q5_K | 4.5–9.6× |
| Q6_K | 5.3–11.0× |
| Q8_0 | 4.4–5.1× |

Absolute Q6_K at m=8 was 36.5 GMAC/s vs 3.33 for the per-token path.

### SSM DeltaNet state update (measured, synthetic)

`perf/kquant-multirow` (`4dafd9e`): the four per-`d_state` passes (decay store,
prediction dot, update store, read-out dot) are fused into two passes with four
independent accumulators.

| | ms/token |
|---|---:|
| old serial loop | 1.578–1.589 |
| fused `delta_net_head` | 1.257–1.276 (1.25×) |

State and output match the serial reference within 1e-5 relative at
`d_state` 2/6/128. This is the state-update kernel, not the whole SSM phase; the
real-model share depends on the projection/conv/norm mix.

### Rejected: multi-row Q8 activations

Bit-identical to the single-row Q8 kernel, but slower than f32 multi-row
(12.2 vs 18.5 GMAC/s at 8 tokens; 10.3 vs 16.9 at 64). Not merged; the negative
is recorded in `prefill-performance.md`. It also carries the single-row Q8
top-1 shift risk.

### GPU tiled attention

Parity only, on lavapipe: tiled vs untiled vs CPU ≤ 1.5e-7 at
`(seq, heads, head_dim)` of (64, 4, 96) and (37, 3, 128). Performance is **not**
measured; lavapipe is correctness-only. This is the GPU inference path, not the
Qwen4 CPU path.

## 3. Reference points, and why they are easy to misuse

From `~/models/bench-qwen4-35b-a3b.txt` on `gw`, llama.cpp b13016, 6 threads,
`llama-bench -p 128 -n 16 -r 1 -t 6`:

| model | pp128 | tg16 |
|---|---:|---:|
| Qwen4 IQ2_XS (22.56 GiB) | 14.24 | 4.45 |
| Qwen4 IQ2_XXS (21.54 GiB) | 7.22 | 0.92 |
| Qwen4 IQ3_XXS (34.73 GiB) | 9.50 | 2.63 |

The quant changes the reference by 5× on decode. Our 2.9 tok/s decode is on
IQ2_XXS, where llama.cpp measures 0.92 tok/s; **we are ahead there**. Our
prefill at 3.39 tok/s (121 tokens) is below llama.cpp's 7.22 pp at 128 tokens on
the same quant, so prefill still has roughly 2× to find. Never quote the IQ2_XS
4.45 tok/s against our IQ2_XXS decode.

## 4. Reproduce

End-to-end (binary built from the branch under test):

```bash
FERRISRES_QWEN4_PROFILE=1 ferrisres infer \
  --model-path /home/shift/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS.gguf \
  --config qwen4-35b-a3b --prompt 'The capital of France is' \
  --max-tokens 8 --sampling-preset greedy --threads 5
```

A/B: run the same command with `FERRISRES_MULTIROW=0`. Use one binary, the same
prompt text, a 15 s cooldown, and record the `prompt_tokens=` line the binary
prints. Teacher-forced top-1 against the reference must stay 9/11.

Kernel A/B (4-core host):

```bash
FERRISRES_MULTIROW=0 cargo test --release --lib iq2_xxs_multirow_throughput -- --ignored --nocapture
cargo test --release --lib iq2_xxs_multirow_throughput -- --ignored --nocapture
```

Boolean env flags parse `0/false/off/no/empty` as false; `=0` disables.

## 5. What is not measured

- The combined `int/qwen4-perf` A/B (running on gw at the time of writing).
- The tiled attention kernel's speed on a real GPU.
- Decode beyond 121-token contexts; the phase split changes with KV size.
- Any batch/concurrent-request path; all rows are single-user.
- Teacher-forced top-1 on the kernel-changed branch (must be re-run on `gw`).
