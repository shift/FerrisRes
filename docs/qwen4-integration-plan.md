# Qwen4-35B-A3B Integration Plan for FerrisRes

Status: **In Progress** (config preset + architecture detection landed on `feat/qwen4-ferrisres`)

## Goal

Load Qwen4-35B-A3B GGUF (llama.cpp-converted, e.g. `Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS.gguf`)
in FerrisRes and generate text via the `infer --model-path <gguf> --config qwen4-35b-a3b` CLI path.

The model is a hybrid (Qwen4) architecture:
- Mixture of Experts (MoE): 256 experts, 8 active + 1 shared per token
- Fused QKV+gate projection: `blk.N.attn_qkv_gate.weight`
- Expert FFN weights: `blk.N.ffn_*_exps` (per-expert) and `blk.N.ffn_*_shexp` (shared)
- Router gate: `blk.N.ffn_gate_inp.weight`, `blk.N.ffn_gate_inp_shexp.weight`
- Hyper-connections: `blk.N.hc_*`
- State Space Model (SSM): `blk.N.ssm_*`
- Per-Layer Embeddings (PLE): `blk.N.ple_*`
- Embedding: `token_embd.weight`, `per_layer_token_embd.weight`
- Output head: `output.weight`, `output_hc_up/down`

## Architecture detection (done)

GGUF metadata `general.architecture = "qwen4exp"` is now recognized in
`src/model/dispatcher.rs` (mapped to the Standard architecture path, so the
existing `AnyModel`/`StandardTransformerModel` pipeline can drive the load).

## Current state in the worktree

- `Gemma4Config::qwen4_35b_a3b()` added (hidden_dim=5120, 60 layers, 40 heads,
  num_experts=256, top_k=8, vocab=151654, ctx=131072)
- CLI accepts `--config qwen4-35b-a3b`
- Test added for Qwen4 tensor name pattern detection

## Remaining work (phases)

### Phase 1: Qwen4 GGUF name mapping

Add `qwen4_name_map()` to `src/model/gguf.rs` (parallel to
`standard_name_map()`), mapping Qwen4 GGUF names to canonical
HuggingFace-style names expected by `MappedGemma4Model::from_raw_weights`.

Key mappings:

| GGUF tensor | Target | Notes |
|---|---|---|
| `token_embd.weight` | `embedding.weight` | |
| `per_layer_token_embd.weight` | PLE embed per layer | |
| `output.weight` | `lm_head.weight` | |
| `output_hc_norm.weight` | `final_norm.weight` | |
| `blk.N.attn_qkv_gate.weight` | split → `q_proj`/`k_proj`/`v_proj`/`gate` | fused QKV+gate; must split along output dims |
| `blk.N.ffn_gate_inp.weight` | `ff_gate` | router input gate |
| `blk.N.ffn_up_exps.weight` | expert up weights | MoE |
| `blk.N.ffn_down_exps.weight` | expert down weights | MoE |
| `blk.N.hc_attn_norm.weight` | `input_layernorm` / `post_attention_layernorm` | |
| `blk.N.ssm_*`, `blk.N.ple_*` | custom | not representable in current layer struct |

The fused QKV split cannot be done with a pure string map; the loader must
split the tensor data per layer.

### Phase 2: Qwen4 model layer

Implement `Qwen4Layer` (or extend `Gemma4Layer`) that consumes the mapped
weights and supports:
1. **Fused QKV gate** → three separate Q/K/V projections (with GQA: k/v heads = num_kv_heads)
2. **MoE** → 256 experts, top-8 routing + shared expert (see `CpuMoELayer`
   in `gemma_mapper.rs` as reference; also `src/model/cpu_moe.rs`)
3. **SSM state space model** per layer
4. **PLE per-layer embeddings**
5. **Hyper-connections** (`hc_*`: attn/ffn up/down/norm)

### Phase 3: Weight loading

Modify `load_gemma4_model_gguf` (in `src/model/gemma_mapper.rs`) to:
1. Detect Qwen4 (architecture == "qwen4exp")
2. Use `qwen4_name_map()` + Qwen4-specific tensor assembly (fused split,
   expert selection, SSM, PLE, hc)
3. Build the model with `qwen4_35b_a3b()` config

### Phase 4: Verification

- `cargo check -p ferrisres` (or `cargo check --bin ferrisres`)
- Unit tests for each mapping rule
- Load a real GGUF from `/home/shift/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS.gguf`
  (available on gw) and run `infer --prompt "Hello" --model-path <gguf> --config qwen4-35b-a3b --model-format gguf`

## Notes

- Qwen4 also has vision (mmproj-Qwen4-...-F16.gguf) and MTP; those are
  separate features (see `src/model/vision.rs`, speculative spec flags).
- For now the Standard path will load only the dense parts (embedding,
  output, norms) if the rest is unsupported; the plan above defines the
  full path.
