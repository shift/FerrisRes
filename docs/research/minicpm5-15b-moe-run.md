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

## Tests

- `iq3_s_metadata_and_dequant_layout` / `iq4_xs_metadata_and_dequant_layout`.
- `test_quant_moe_iq2_s_expert_view_matches_dequant_reference`: one IQ2_S
  expert view vs its dequantised dense SwiGLU reference.
- `test_topk_sigmoid_uses_selection_bias_and_scales_weights`.
- `minicpm5_15b_moe_preset_matches_real_gguf_header` (opt-in:
  `FERRISRES_MINICPM5_MOE_GGUF=<file>`).
