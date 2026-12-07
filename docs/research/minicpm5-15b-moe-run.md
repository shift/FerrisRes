# MiniCPM5-15B-A2.5B MoE: first real end-to-end run

Status: **2026-12-07**, branch `feat/moe-real-verify` (base `origin/main`
`2e69a76`). Run on `gw` (`ssh 192.168.1.148`, x86_64, 6 cores, 31 GiB RAM).

This is the first real MoE checkpoint decoded by FerrisRes. It is **not** a
standard LLaMA-MoE file; the header architecture is `minicpm5_moe` and the
runtime needs three extra behaviours.

## Checkpoint

`/home/shift/models/MiniCPM5-15B-A2.5B-IQ2_S.gguf` — 5.0 GB, 418 tensors,
GGUF v3. A second file,
`/home/shift/models/MiniCPM5-15B-A2.5B-IQ3_XXS.gguf` (6.4 GB), has the same
header and is additionally supported but was not the run below.

## Header (read with `examples/gguf_inspect.rs`)

| Key | Value |
|---|---|
| `general.architecture` | `minicpm5_moe` |
| `block_count` | 28 |
| `embedding_length` | 2048 |
| `attention.head_count` / `head_count_kv` | 32 / 2 |
| `attention.key_length` / `value_length` | 128 / 128 |
| `feed_forward_length` | 8192 |
| `leading_dense_block_count` | 1 |
| `expert_count` / `expert_used_count` | 160 / 16 |
| `expert_feed_forward_length` | 512 |
| `expert_shared_count` | 1 |
| `expert_weights_norm` / `expert_weights_scale` | `true` / `3.66` |
| `vocab_size` | 130560 |
| `context_length` | 524288 |
| `rope.freq_base` | 5000000 |
| tokenizer | `gpt2`, pre `minicpm5`, 130560 tokens, 129794 merges, BOS 0, EOS 1 |

Tensor types in the IQ2_S file: F32 111, Q8_0 102, Q6K 38, Q5K 41, Q4K 20,
IQ2xs 69, IQ2s 2, IQ3s 7, IQ3xxxs 1, IQ4xs 27.

The IQ3_XXS file uses IQ3xxxs 68, IQ3s 3, IQ4xs 8, Q8_0 142, Q6K 54, Q5K 32.

## What was added

- Preset `minicpm5-15b-a2.5b`.
- `minicpm5_moe` tokenizer pre-tokenizer (`\p{N}{1,3}` first, then the
  Qwen-style word/number/punctuation regex, `ignore_merges=true`).
- GGUF quant loader:
  - `ffn_*_exps` stacked views and 1 shared expert (existing);
  - `exp_probs_b.bias` selection bias;
  - `attn_gate.weight` per layer;
  - sigmoid routing + selected-weight normalisation + `expert_weights_scale`;
  - optional per-layer dense lead (layer 0 has `ffn_{gate,up,down}`).
- IQ3_S and IQ4_XS dequantisation (`block_iq3_s` 110 B, `block_iq4_xs`
  136 B) with lookup tables copied from llama.cpp.
- `minicpm5_moe` intentionally keeps **half-split RoPE**: llama.cpp's
  converter splits the fused HF `q_proj` into query/gate rows but does not
  apply LLaMA's Q/K permutation.

## Command

```sh
ferrisres infer \
  --model-path ~/models/MiniCPM5-15B-A2.5B-IQ2_S.gguf \
  --model-format gguf \
  --config minicpm5-15b-a2.5b \
  --tokenizer gguf \
  --prompt "The capital of France is" \
  --max-tokens 8 \
  --threads 5 \
  --temperature 0
```

`--temperature 0` is needed for greedy; the CLI default is 0.7.

## Result

- Prompt ids: `[0, 608, 4894, 304, 6918, 357]` (identical to
  `llama-tokenize`).
- Generated ids: `8181, 33, 617, 357, 901, 285, ...`.
- Output: **` Paris, which is also the largest city`**.
- Prefill: 6 tokens in 6,906 ms (**0.87 tok/s**).
- Decode: 8 tokens in 9,524 ms (**0.84 tok/s**).
- Peak RSS: **3,220,400 KB** (~3.07 GiB), measured by polling
  `VmHWM`/`VmRSS` in `/proc/<pid>/status`.
- mmap path: `Using mmap'd quantised weights (no f32 materialisation)`,
  5,289,284,896 bytes mapped. Only the top-16 experts per layer are read.

## llama.cpp comparison

`llama.cpp` b13016 `result-cpu/bin/llama-server` with `--no-jinja`, raw
`/completion`:

```json
{"prompt":"The capital of France is","n_predict":8,"temperature":0,"top_k":1}
```

returns the same text ` Paris, which is also the largest city`. Its timings on
the same 5 threads: prompt 6.33 tok/s, generation 6.11 tok/s. FerrisRes is
slower because IQ3_S/IQ4_XS rows use the scalar dequantising GEMV fallback.

A sampled run with CLI defaults (temperature 0.7) produced
` Paris. It is the largest city and`; that is not used as the greedy comparison.

### IQ3_XXS file

The second checkpoint also loads with the same preset. Greedy 8-token output
was ` Paris. This is a well-known fact` (prefill 0.84 tok/s, decode 0.99 tok/s,
peak RSS 3,845,304 KB). llama.cpp b13016 on the same file emitted
` Paris. Paris is a city located in`; the first two tokens match, after which
the quantisation/numeric difference flips a near-tie. The IQ3_XXS run is
recorded as a second loadable quant, not as the exact-match reference run.

## IQ3_S / IQ4_XS fused GEMV follow-up

Status: **2026-12-07**, branch `feat/iq3-gemv` (base `origin/main` `b42414b`),
same `gw` host and checkpoint.

The IQ2_S file uses IQ3_S for `blk.{1..6}.ffn_up_exps.weight` and
`blk.27.ffn_gate_exps.weight` (7 tensors), and IQ4_XS for
`blk.{2..26}.attn_gate.weight` plus `blk.27.ffn_{up,down}_exps.weight`
(27 tensors). Both previously fell through `QuantTensor::dot_row`'s
dequantise-then-dot fallback, which allocates an f32 row per output row.

`quant_gemv` now has scalar and AVX2 fused row dots for both layouts, plus
`QuantTensor` dispatch through `dot_row` (so `gemv`, `gemv_rows_into`,
`gemv_rows_into_serial`, and the multi-token `matmul` all use them). The AVX2
IQ3_S kernel reuses the grid+sign-mask group expander; IQ4_XS uses a
`vpshufb` non-linear lookup. Tests cover fused-vs-dequant for each block type,
row-stride, expert row slices, activations longer than `cols`, and matmul at
1/2/3 tokens.

Exact same command as above (greedy, 8 tokens). Two runs after cooldown:

| build | prefill tok/s | decode tok/s | peak RSS |
|---|---|---|---|
| `origin/main` (scalar fallback) | 1.24 / 2.03 | 1.03 / 1.16 | 3,098,028 KB |
| `feat/iq3-gemv` (fused) | 2.04 / 2.09 | 2.25 / 2.25 | 3,097,060 KB |

The first baseline run was the already-throttled window; the second is the
best baseline window. Decode improves ~2x and prefill tracks the same
per-token cost. Peak RSS is unchanged (still mmap-backed, ~2.95 GiB). Greedy
output remains exactly **` Paris, which is also the largest city`** (token ids
`8181, 33, 617, 357, 901, 285, ...`), matching llama.cpp.

Remaining gap to llama.cpp (6.33 prefill / 6.11 decode): the row dots are no
longer the IQ3_S/IQ4_XS bottleneck. What remains is the rest of the per-token
MoE work — Q8_0/Q6_K/Q5_K dense projections, routing, and the 16 selected
experts' gate/up/down chains — plus the 35 W package cliff on this CPU.
`FERRISRES_Q8=1` (Q8_K-style activation kernels) was measured at
2.02 prefill / 2.10 decode, i.e. no win in this power window, so the f32
kernels stay the default.

## Tests

- `iq3_s_metadata_and_dequant_layout` / `iq4_xs_metadata_and_dequant_layout`.
- `test_quant_moe_iq2_s_expert_view_matches_dequant_reference`: one IQ2_S
  expert view vs its dequantised dense SwiGLU reference.
- `test_topk_sigmoid_uses_selection_bias_and_scales_weights`.
- `minicpm5_15b_moe_preset_matches_real_gguf_header` (opt-in:
  `FERRISRES_MINICPM5_MOE_GGUF=<file>`).

## Q8 activation reuse + multi-row prefill (branch `feat/batched-gemv`)

Status: **2026-12-08**, base `origin/main` `d96057d`. Same `gw` host,
IQ2_S checkpoint, `--threads 5 --temperature 0`, 6-token prompt.

### Kernels added (`src/model/quant_gemv.rs`)

- A single reusable Q8 activation vector (`Q8Activations`) now stores the
  signed i8 quants, per-32 scale, and per-32 integer sum. The sum lets the
  Q4_K/Q5_K min correction stay in integer form (`d·s`), matching the
  `Q8_K` bsums idea.
- New AVX2 integer row dots, all compared against the f32 dot on the same
  quantised activations:
  - `dot_q4_k_q8`, `dot_q5_k_q8` (nibbles + 5th bit, signed min correction),
  - `dot_q6_k_q8` (16-lane signed `vpmaddubsw` with abs/sign trick),
  - `dot_q8_0_q8`,
  - `dot_iq3_s_q8` (reuses the IQ grid/sign `iq32_q8` expander),
  - `dot_iq4_xs_q8` (`vpshufb` non-linear LUT + integer dot).
- `QuantTensor::gemv_into_q8` / `gemv_rows_into_q8_serial`: rows consume a
  caller-quantised activation, so the MoE path quantises one token once and
  reuses it across gate/up of all 16 selected experts (and the shared expert).
  The whole-tensor variant is parallelised over rows exactly like `gemv`.
- `QuantTensor::matmul` multi-row path: for `m >= 4` it dequantises each
  weight row once into a small f32 tile and dots all token activations against
  it, instead of re-reading/decoding the row per token. `m < 4` keeps the
  fused per-token dots (the scalar tile dequant does not amortise there).
  `FERRISRES_MULTIROW=0` restores the old per-token path for A/B.

A batched-MoE-by-expert prefill path was also implemented and measured. At
6-token prefill the top-16-of-160 routing produces mostly cnt=1/2 expert
groups; grouping overhead and the failed amortisation made it slower
(1.7 tok/s vs 2.3 tok/s), so it was removed rather than kept as dead code.

### Results (two runs each, 50 s cooldown between runs)

| build | prefill tok/s | decode tok/s | peak RSS |
|---|---|---|---|
| `origin/main` `d96057d` | 2.09 / 2.07 | 2.16 / 2.24 | 3,099,476 / 3,099,228 KB |
| this branch, default | **2.32 / 2.24** | 2.07 / 2.08 | 3,098,560 / 3,098,032 KB |
| this branch, `FERRISRES_Q8=1` | **2.43 / 2.34** | **3.07 / 2.31** | 3,094,124 / 3,094,460 KB |

Best-window prefill improves ~11% from multi-row row reuse; decode is
unchanged by multi-row. The Q8 integer path gives the best window (prefill
+16%, decode +37% against the baseline best window) but in the throttled
window it is only ~3% over baseline, so `FERRISRES_Q8=1` stays opt-in rather
than becoming the default on the 35 W part. All runs, including Q8, still
emit exactly **` Paris, which is also the largest city`** (token ids
`8181, 33, 617, 357, 901, 285`).

### Tests

- `q8_integer_kernels_match_exact_quantised_dot`: all six new kernels vs the
  dequantise-then-dot reference on the same activation; worst |err| 1.1e-3.
- `multi_row_matmul_matches_dequant_for_k_quants`: Q4_K/Q5_K/Q6_K/Q8_0,
  m=2..4, worst |err| 1.6e-3.
- Existing IQ tensor-route tests now also cover the multi-row `matmul` path.

### Next bottleneck

The remaining ~2.6x to llama.cpp is no longer row decoding or activation
re-quantisation. It is the sparse expert gather itself: per token the CPU
walks 16 different expert matrices with little chance to reuse weights across
the 6-token prefill tile, plus the 35 W package cliff. A true grouped GEMM
that tiles over tokens *and* experts (or llama.cpp-style grouped expert
batches for longer prefill) is the next step; 6-token prefill is too short for
the current grouping.
