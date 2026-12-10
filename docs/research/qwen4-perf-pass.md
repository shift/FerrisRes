# Qwen4-35B-A3B inference performance pass

Branch `perf/qwen4-infer`, measured on `gw` (i5-8400T, 6 cores, 31 GiB,
IQ2_XXS 22 GB GGUF), greedy, prompt `The capital of France is`.

## What changed

1. **Fused IQ GEMV** (`src/model/quant_gemv.rs`). IQ2_XXS, IQ2_XS, IQ2_S and
   IQ3_XXS consume the packed 256-value super-block directly instead of
   dequantising each row into two fresh `Vec<f32>`s. Scalar kernels are the
   reference; AVX2 kernels expand eight grid bytes, apply the 7-bit sign mask
   and FMA against the activation span.
2. **AVX2 Q5_K** and one-reduction Q4_K/Q5_K/Q6_K kernels. The old Q6_K
   kernel performed a horizontal reduction per scale group (32 per block);
   the new one accumulates in vector lanes and reduces twice per block.
3. **Threading.** Rayon global pool created from `--threads` (default
   `available_parallelism`). GEMV parallelises over output-row chunks, not one
   task per row. MoE decode runs one task per active expert with nested
   stealing; prefill keeps row-parallel GEMV.
4. **Reused scratch.** `MoeScratch` removes eight `Vec`s per token/layer and
   holds per-expert down slots; the expert-parallel sum keeps route order.
5. **PLE hot-row cache.** A 4096-slot direct-mapped cache of dequantised PLE
   rows (Q4_0, 128 wide) turns repeated n-grams into RAM hits. RSS grows by
   ~2 MiB; the 20.5B-value table is still never materialised.
6. **Profiling.** `FERRISRES_QWEN4_PROFILE=1` prints embedding, PLE lookup,
   PLE layer, HC mix, attention, SSM, MoE, HC combine and head times per
   `forward_tokens` call.

An opt-in Q8-activation integer path for the IQ kernels (`FERRISRES_Q8=1`)
is included for comparison. It is not the default: under the 35 W package
power limit it measured the same speed as the f32 kernels and shifted one
reference top-1, so f32 activations are kept.

## Results (prompt 5 tokens, 8 generated)

Best observed (high-clock window), `--threads 5`:

| phase   | before | after  |
| ------- | -----: | -----: |
| prefill | 0.44 t/s (11.4 s) | 2.9 t/s (1.75 s) |
| decode  | 0.23 t/s (34.2 s) | 2.7 t/s (2.95 s) |
| RSS     | 3.65 GiB | 3.74 GiB |

`--threads 1`: 0.85 prefill / 0.79 decode t/s. `--threads 6` triggers a
package power cliff (cores drop to ~0.8-0.9 GHz); 5 threads is the fastest
setting on this box. Under a throttled window the same binary runs at
1.2-1.4 t/s, and `llama-bench -t 5 -p 5 -n 8` runs at 5.5 pp / 3.6 tg, so
roughly 2.5-3x remains vs llama.cpp in that state.

Per-token decode breakdown at 5 threads, high-clock window (~0.35 s):

| phase        | time | share |
| ------------ | ---: | ----: |
| SSM (30 lyr) | 0.119 s | 34% |
| MoE (40 lyr) | 0.126 s | 36% |
| HC mix       | 0.047 s | 13% |
| head (Q6_K)  | 0.030 s | 9% |
| attention    | 0.025 s | 7% |

SSM and the head are near the memory-bandwidth limit for Q6_K (7-14 GB/s
effective). MoE is the remaining compute-bound phase: the IQ kernels reach
~2.4 GB/s effective, while the Q6_K kernels reach 7+ GB/s.

## Correctness

- `cargo test -p ferrisres --lib model::` — 455 passed, 0 failed, 1 ignored
  (the ignored test is the MiniCPM5 teacher path and needs external model
  files; it was not touched).
- Teacher-forced top-1 vs llama.cpp on the reference 11-token continuation:
  9/11, unchanged from the pre-pass baseline. Generated text remains finite
  and readable.
- MiniCPM5/teacher code paths are untouched.

## Prefill batching pass

Branch `feat/qwen4-batch-prefill`, measured on the same `gw` box with the
IQ2_XXS model, greedy, `--threads 5`, one decoded token per run. Each run has a
15 s cooldown; the 35 W package limit still makes absolute numbers vary by
~10-15% between windows, so treat the ratios as the signal.

### What is batched now

- **Dense projections** (`qwen4_matrix::Qwen4Matrix::matmul` +
  `Qwen4ExpertMatrix::matmul_expert`). Q/K/V/O, the HC down/up/inject mixes,
  SSM `attn_qkv_gate` / `ssm_beta_alpha` / `ssm_out`, the QSA indexer K/Q and
  the shared expert run one matmul over the chunk instead of one GEMV per
  token. Decode (`n = 1`) still takes the existing GEMV, so one-step behaviour
  is unchanged.
- **Multi-row schedule** (`quant_gemv::QuantTensor::matmul`). For 2-8 tokens
  the weight row is walked outermost and its packed bytes stay hot in L1 while
  the fused dot runs once per token. Expanding the row to an f32 tile first was
  measured and removed: it is 2-4x slower on Q6_K/Q5_K/IQ2. Above 8 tokens the
  activation working set spills, so the token-outer schedule is used.
  `FERRISRES_MULTIROW=0` still forces the old per-token schedule.
- **MoE** (`qwen4_moe::forward_with_scratch`). For `n >= 4` tokens the router
  is one matmul, tokens are grouped by routed expert, and each active expert
  runs gate/up/down as batched matmuls; inactive experts are never touched.
  The shared expert is batched across the chunk. Below 4 tokens (and always
  for decode) the original per-token path is kept.
  `FERRISRES_MOE_BATCH_MIN` overrides the threshold for experiments; the
  default is deterministic (`4`).
- **SSM** (`qwen4_ssm::forward`). The chunk's qkv/beta-alpha projections run
  before the recurrence and the gated output projection runs once after it.
  The per-token state update stays sequential, so the state after a chunk is
  identical to stepping the same tokens (covered by the existing test).
- **Attention** (`qwen4_attention::forward`). Q+gate, K and V are one matmul
  and `attn_output` is one matmul over the chunk; masks, RoPE and KV append stay
  per-token.

### Before / after (prefill tok/s)

| prompt tokens | before | after | change |
| ------------: | -----: | ----: | -----: |
| 5             | 2.34   | 3.10  | +32%   |
| 11            | 2.81   | 2.67* | ~0     |
| 61            | 2.61   | 3.27  | +25%   |
| 121           | 2.74   | 3.39  | +24%   |

`*` one throttled window; a repeat of the 11-token pair measured 3.07-3.14
after the change vs 2.81 before. Batching starts to win clearly by ~16 tokens
and holds through 120+. Decode (one step, `n = 1`) is unchanged at ~2.9 tok/s
in the high-clock windows; the run-to-run 1.0-2.9 tok/s spread is the 35 W
power cliff, not the code. Peak RSS is unchanged (3.2 GiB at 5 tokens,
5.4 GiB at 121).

Profile at 81 tokens (before -> after): SSM 14.9 s -> 9.0 s, MoE 14.3 s ->
12.0 s, HC mix 4.4 s -> 4.0 s, attention 3.0 s -> 2.0 s; total 36.8 s ->
27.7 s for the same chunk.

### Correctness

- `cargo test -p ferrisres --lib model::` — 497 passed, 0 failed, 1 ignored.
- Full lib suite — 2065 passed, 0 failed, 5 ignored.
- Teacher-forced top-1 vs llama.cpp (`llama-batched`, raw completion) on the
  11-token reference continuation from `The capital of France is`:
  **9/11**, the same as `main`. Output stays finite and readable.
- MiniCPM5/dense paths are untouched; only `quant_gemv::matmul` changed and its
  K-quant/IQ tests now cover the 2-8 token row-reuse window.



- **Prefill.** The batching pass above lifts long-prompt prefill ~25% (2.7 ->
  3.4 tok/s) but the IQ2 MoE kernels are now the largest prefill phase (~43%)
  and remain compute-bound at ~2.4 GB/s effective. Q8 activations or a
  multi-row integer kernel (`vpmaddubsw`) is the next large prefill win. SSM
  (~33%) is next: its chunk projections are batched, but the sequential
  DeltaNet state update still dominates that phase.
- **MoE IQ kernels.** The per-8-value grid/sign table work leaves them at
  ~2.4 GB/s effective. llama.cpp uses Q8_K activations plus `vpmaddubsw`;
  our opt-in version did not win because the package is power-limited, but a
  multi-row q8 kernel could on a less constrained CPU.
- **Power/thermal.** The i5-8400T throttles varies 0.8-3.2 GHz between runs;
  benchmark comparisons need long cooldowns or a fixed governor.

## DeltaNet state update: fused passes, split reductions (2026-12-10)

The per-token state update in `qwen4_ssm::forward` was four separate passes over
each `d_state`-long state row (decay store, prediction dot, update store,
read-out dot), each with a serial dependent-add chain. `delta_net_head` fuses
the four passes into two and splits each reduction into four independent
accumulators; only the floating-point association order changes, not the
formula.

Synthetic profile (`ssm_recurrence_profile`, ignored) with the real Qwen4
shapes (`d_state` 128, 32 value heads) and `n_embd` 32 so the projections are
negligible. Same binary times the kernel and a transcription of the old serial
loop on identical inputs, release, this host, 5 runs:

| | ms/token | notes |
|---|---:|---|
| serial loop | 1.578–1.589 | pre-change inner loop |
| `delta_net_head` | 1.257–1.276 | **1.24–1.26×** |
| full `forward` (synthetic) | 1.990–2.032 | was ~2.35 before; rest is projection/conv/norm |

The gain is bounded by the state traffic: 32 heads × 128² f32 is 2 MiB per
(layer, token) touched twice, so the loop is near single-thread bandwidth once
the redundant passes are gone. Numerical check:
`delta_net_head_matches_serial_reference` (d = 2/6/128, state and output within
1e-5 relative) plus the existing golden-reference and prefill-equals-sequential
tests.

Full suite: `cargo test --lib` — **2075 passed, 0 failed, 9 ignored**. The
end-to-end prefill share was **not** re-measured: this host has no Qwen4 GGUF.
