# Qwen4-35B-A3B Integration Plan for FerrisRes

Status: **Scaffolding landed** on `feat/qwen4-ferrisres` (config preset, architecture
detection, GGUF name map, loader wiring). **Faithful inference not yet implemented.**

## Goal

Load Qwen4-35B-A3B GGUF (llama.cpp-converted, e.g. `Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS.gguf`)
in FerrisRes and generate text via the `infer --model-path <gguf> --config qwen4-35b-a3b` CLI path.

## Real architecture (from GGUF metadata)

Inspected with `gguf_ls.py` against the actual file (`general.architecture = "qwen4exp"`):

| Key | Value |
|---|---|
| embedding_length (hidden_dim) | 2048 |
| block_count (layers) | 41 |
| attention.head_count | 16 |
| attention.head_count_kv | 2 (8:1 GQA) |
| expert_count | 256 |
| expert_feed_forward_length | 512 |
| expert_shared_feed_forward_length | 512 |
| expert_used_count (top_k) | 8 |
| embedding_length_per_layer_input (PLE) | 128 |
| context_length | 1048576 |
| ssm.inner_size / state_size / conv_kernel / group_count / time_step_rank | 4096 / 128 / 4 / 16 / 32 |
| nextn_predict_layers (MTP) | 1 |
| rope.dimension_count / freq_base | 64 / 10000000.0 |
| vocab (token_embd shape) | ~248320 |

This is a **Qwen3-Next-style hybrid**, not a plain transformer:

- **41 blocks** arranged as *three linear-attention (SSM / Gated DeltaNet) layers
  followed by one full-attention layer*, repeating.  Full-attention blocks are
  3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40 (11 total); the other 30 are linear.
- **MoE**: 256 experts of FFN width 512, top-8 + 1 shared expert per layer.
- **PLE**: 128-dim per-layer embeddings with hashed vocab tables
  (`ple.head_vocab_sizes`).
- **Hyper-connections** (`hc_attn_*`, `hc_ffn_*`, `output_hc_*`).
- **MTP** (`nextn`) head with 1 predicted layer for speculative decoding.
- **Partial multi-section RoPE** (64 of 128 dims rotated; sections 11/11/10/0).

### Tensor names (observed)

| Tensor | Shape (GGUF, ne order) | Meaning |
|---|---|---|
| `token_embd.weight` | [2048, ~248320] | token embedding |
| `per_layer_token_embd.weight` | [128, 160003584] | PLE hashed table |
| `output.weight` | [2048, ~248320] | LM head (tied?) |
| `output_hc_norm.weight` | [8192] | final hyper-connection norm |
| `output_hc_up/down.weight` | [256, 8192] / [8192, 256] | LM hyper-connection up/down |
| `blk.N.attn_qkv_gate.weight` | [2048, 12288] | linear layer fused QKV gate |
| `blk.N.attn_q.weight` | [2048, 8192] | full-attention Q (heads*dim = 8192) |
| `blk.N.attn_k.weight` | [2048, 512] | full-attention K (2 kv heads) |
| `blk.N.attn_output.weight` | [4096, 2048] | full-attention output |
| `blk.N.ssm_out.weight` | [4096, 2048] | SSM output projection |
| `blk.N.ssm_conv1d.weight` | [4, 8192] | SSM depthwise conv |
| `blk.N.ssm_beta_alpha.weight` | [2048, 64] | SSM beta/alpha |
| `blk.N.ssm_norm.weight` | [128] | SSM state norm |
| `blk.N.ssm_a` | [32] | SSM time-step rank params |
| `blk.N.indexer.{q,k}_proj.weight` | [2048, 128]/[2048, 128] | indexer attention (full layers) |
| `blk.N.ffn_gate_exps.weight` | [2048, 512, 256] | expert gate (per expert) |
| `blk.N.ffn_up_exps.weight` | [2048, 512, 256] | expert up |
| `blk.N.ffn_down_exps.weight` | [512, 2048, 256] | expert down |
| `blk.N.ffn_gate_shexp.weight` | [2048, 512] | shared expert gate |
| `blk.N.ffn_up_shexp.weight` | [512, 2048] | shared expert up |
| `blk.N.ffn_down_shexp.weight` | [512, 2048] | shared expert down |
| `blk.N.ffn_gate_inp.weight` | [2048, 256] | MoE router |
| `blk.N.ffn_gate_inp_shexp.weight` | [2048] | shared-expert router bias |
| `blk.N.hc_*` | various | hyper-connection weights |
| `blk.N.ple_*` | various | per-layer-embedding conv/key/value/norm |

## What is landed

- `Gemma4Config::qwen4_35b_a3b()` updated with real dims (2048/41/16/2/256/8/128),
  41-entry `layer_types` (linear vs full), PLE dim 128, 1M context.
- `qwen4_name_map()` maps the dense/attention/MoE/PLE/SSM/HC names.
- `ArchitectureDetector` recognizes `qwen4exp` (→ Standard path).
- CLI `--config qwen4-35b-a3b` wired in infer/distill/serve.
- `load_gemma4_model_gguf` selects `qwen4_name_map()` when `architecture == "qwen4exp"`.

## Remaining work (big)

A faithful forward pass is a multi-phase project because of the hybrid design:

1. **Fused QKV split** — linear layers store `attn_qkv_gate` [2048, 12288];
   full layers store separate `attn_q` (2048, 8192), `attn_k` (2048, 512),
   `attn_output` (4096, 2048).  The loader must branch per `layer_types`.
2. **Gated DeltaNet SSM** — implement `ssm_out/conv1d/beta_alpha/a/norm` linear
   attention (the 30 linear layers).  This is the biggest missing piece.
3. **MoE routing** — 256 experts, top-8 + shared expert; expert weights are
   3-D tensors [hidden, inter, 256] that must be sliced per selected expert.
4. **PLE** — `per_layer_token_embd` hashed table + `ple_*` per-layer conv/key/value.
5. **Hyper-connections** — `hc_attn_up/down_inject/norm`, `hc_ffn_*`, `output_hc_*`.
6. **MTP / nextn** — speculative head (can be deferred; llama.cpp MTP is slower on CPU anyway).
7. **Multi-section partial RoPE** — 64 dims, sections 11/11/10/0.

## Verification

- `cargo check` on the worktree (background job in progress).
- Later: load the real GGUF via
  `infer --model-path <gguf> --config qwen4-35b-a3b --model-format gguf`.

## Notes

- Vision (`mmproj-Qwen4-35B-A3B-F16.gguf`) and MTP (`mtp-Qwen4-35B-A3B-...`) are
  separate features.
- On the i5-8400T CPU host the IQ2_XS/IQ2_XXS quant runs ~13.35 pp128 / 3.98 tg16 t/s.