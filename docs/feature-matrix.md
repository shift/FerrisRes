# Dense and MoE model support matrix

Status: **2026-12-07.** This file separates three things that are easy to
confuse: a model we actually ran end-to-end, a preset that exists but has no
checkpoint in this environment, and an architecture that is not implemented.

**Honesty rule.** "Verified" means a real checkpoint was loaded, tokenised and
decoded by this build, and the output is recorded below. Published dimensions
alone do not make a row verified. Rows marked **implemented-unverified** are
presets/tests only; no checkpoint was available, so their runtime behaviour is
unproven.

## Verified

| Model | Path used | Checkpoint (exact file) | Evidence recorded |
|---|---|---|---|
| Ferris native 111M | native FRS checkpoint | project 111M gate checkpoint (verified in an earlier session; not re-run here) | earlier first-run/val record in `docs/research/111m-real-run.md` |
| MiniCPM5-1B | LLaMA-style dense + incremental KV | `/home/shift/models/MiniCPM5-1B-Q4_K_M.gguf` on gw (`192.168.1.148`) | prompt `The capital of France is`, greedy 12 tokens → ` Paris, a city that has been a significant center of culture`; peak RSS 662,620 KB |
| MiniCPM5-2B | LLaMA-style dense + incremental KV (new preset) | `/home/shift/models/MiniCPM5-2B-Q4_K_M.gguf` on gw | prompt `The capital of France is`, greedy 12 tokens → ` a well-known fact, but what about the capital of other`; peak RSS 1,478,464 KB |
| Qwen2.5-Coder-7B-Instruct | LLaMA/Qwen dense, GQA, **Q/K/V bias** (new) | `/home/shift/models/unsloth-Qwen2.5-Coder-7B-Instruct-Q6_K.gguf` | prompt `The capital of France is`, greedy → first generated token id **12095** (` Paris`), text ` Paris. The capital of Spain is Madrid. The capital of Italy is Rome.` (16 tokens) |
| Qwen4-35B-A3B | experimental MoE path | `/home/shift/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-0000{1,2}-of-00002.gguf` | **experimental**: verified in an earlier session, not re-run here |

### Qwen2.5 verification detail

The 7B GGUF header was inspected directly and matches the `qwen2_5_7b` preset:

- `qwen2.block_count=28`, `embedding_length=3584`, `head_count=28`,
  `head_count_kv=4`, `feed_forward_length=18944`, `context_length=32768`,
  `rope.freq_base=1e6`, vocab 152064.
- Tensor header contains `blk.*.attn_q.bias`, `attn_k.bias`, `attn_v.bias`
  as F32, which is what the new bias loader consumes.
- Tokenizer: no Qwen2.5 `tokenizer.json` was present locally or in the HF
  cache. It was derived from the GGUF tokenizer metadata (`tokens`, `merges`,
  token types) plus the Qwen2 pre-tokenizer from the cached Qwen3 tokenizer.
  `llama-tokenize` on the same GGUF returns text ids
  `[785, 6722, 315, 9625, 374]`; our tokenizer returns the same text ids plus
  a leading `<bos>` alias that `HfTokenizer` inserts.
- Greedy check: our first sampled token is **12095**, and `llama-tokenize`
  renders id 12095 as ` Paris`; `llama-completion` on the same checkpoint also
  emitted ` Paris.` as the continuation.
- The quant mmap path was used (`Using mmap'd quantised weights` in the log),
  and biases remain f32 while Q/K/V matrices stay Q6_K.

## Implemented-unverified (no checkpoint available)

These presets are wired into `ModelConfig`, the CLI and the LLaMA-style tensor
map. They are covered by synthetic/config tests only. **Do not call them
supported.**

| Model | Preset | Notes |
|---|---|---|
| Qwen2.5 0.5B / 1.5B / 3B / 14B / 32B | `qwen2-5-0.5b` … `qwen2-5-32b` | Same Qwen2.5 dense path and Q/K/V-bias handling as the verified 7B, but no checkpoint was run for these sizes. |
| MiniCPM5-4B | — | No GGUF header or checkpoint was available; preset omitted rather than guessed. |
| LLaMA 3.2 1B / 3B | `llama3-2-1b`, `llama3-2-3b` | GQA, rope theta 500000, no bias. |
| Mistral 7B v0.3 | `mistral-7b-v03` | GQA 32Q/8KV, sliding 4096, theta 1e6. (The older `mistral-7b` preset is left untouched for compatibility.) |
| Mistral Nemo 12B | `mistral-nemo-12b` | 40 layers, hidden 5120, GQA 32Q/8KV. |
| Ministral 8B | `ministral-8b` | 36 layers, hidden 4096, GQA 32Q/8KV. |
| SmolLM2 135M / 360M / 1.7B | `smollm2-135m`, `smollm2-360m`, `smollm2-1.7b` | Tied embeddings are handled by the existing LM-head fallback. |
| OLMo-2 1B / 7B | `olmo2-1b`, `olmo2-7b` | LLaMA tensor names; no bias. |

Existing LLaMA 3.1 8B / 70B and Phi-3-mini presets remain in the same
implemented-unverified bucket unless someone runs a checkpoint through them.

## MoE support

## MoE feature matrix

| Model family | GGUF tensor mapping | Quantised MoE forward | Preset | Status |
|---|---|---|---|---|
| Mixtral 8x7B | ✅ `ffn_gate_inp`, `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`, biases | ✅ top-2 routed, no shared expert | ✅ `mixtral_8x7b` | 🟡 implemented-unverified |
| Qwen3-30B-A3B | ✅ same names (+ optional biases) | ✅ top-8 routed, no shared expert | ✅ `qwen3_30b_a3b` | 🟡 implemented-unverified |
| Qwen2-MoE style shared expert | ✅ `ffn_gate_inp_shexp`, `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp` | ✅ shared FFN added, sigmoid-gated when the shared router is present | — (no preset) | 🟡 implemented-unverified |
| Ferris native MoE (`CpuMoELayer`) | N/A | ✅ f32 CPU path | existing presets | ✅ verified (native) |

### GGUF tensor names added

Per layer `N`:

| GGUF tensor | Standard name | Shape (GGML `ne[]`) |
|---|---|---|
| `blk.N.ffn_gate_inp.weight` | `layers.N.moe_router.weight` | `[hidden, num_experts]` |
| `blk.N.ffn_gate_exps.weight` | `layers.N.moe_expert_gate.weight` | `[hidden, intermediate, num_experts]` |
| `blk.N.ffn_up_exps.weight` | `layers.N.moe_expert_up.weight` | `[hidden, intermediate, num_experts]` |
| `blk.N.ffn_down_exps.weight` | `layers.N.moe_expert_down.weight` | `[intermediate, hidden, num_experts]` |
| `blk.N.ffn_gate_inp_shexp.weight` | `layers.N.moe_shared_router.weight` | `[hidden]` |
| `blk.N.ffn_gate_shexp.weight` | `layers.N.moe_shared_gate.weight` | `[hidden, shared_intermediate]` |
| `blk.N.ffn_up_shexp.weight` | `layers.N.moe_shared_up.weight` | `[hidden, shared_intermediate]` |
| `blk.N.ffn_down_shexp.weight` | `layers.N.moe_shared_down.weight` | `[shared_intermediate, hidden]` |

Every `*.bias` present in the file is mapped automatically by deriving its
target from the mapped `*.weight` tensor, e.g.
`ffn_gate_exps.bias → layers.N.moe_expert_gate.bias`.

Stacked expert tensors are kept as a single mmap view; each expert is a
`QuantTensor::slice_rows` view. Only the top-k experts selected by the router
are read from the mapping.


### MoE blockers


1. **IQ quant types (IQ2_S / IQ3_XXS)** — MiniCPM5-15B-A2.5B on `gw`
   (`ssh 192.168.1.148`, 31 GiB RAM, ~13 GB free) is a runnable-size MoE
   checkpoint, but it uses IQ2/IQ3 quantisation. The audited dequantisers on
   this branch cover F32/F16/BF16/Q4_0/Q5_K/Q6_K/Q8_0/Q2_K/Q4_K only; IQ
   support lives on the Qwen4 branch and is not merged here. Those weights
   therefore cannot be loaded yet.
2. **No runnable real MoE checkpoint** — the ~25 GB Qwen3.6 MoE present on the
   local host cannot be copied or fully loaded within available RAM/disk, so a
   real end-to-end run was not possible for Mixtral or Qwen3-MoE.
3. **Presets remain implemented-unverified** until either (1) IQ dequant is
   merged, or (2) a smaller runnable MoE GGUF (Q4_K/Q5_K/Q6_K/Q8_0) is made
   available on a host with enough headroom.
4. **Shared-expert f32 fallback** — the mmap-quantised path supports shared
   experts. The legacy full-f32 fallback also loads them from GGUF, but no real
   shared-expert checkpoint has been run.


## Vulkan GGUF (Intel HD 530, verified)

- **On GPU:** Q/K/V/O, gate/up/down and the 130k-row LM head, for
  **Q4_K/Q6_K/Q8_0/F16/F32**. Weights are uploaded verbatim once and decoded
  from the exact GGUF block layout. Unsupported types refuse and fall back to
  CPU rather than zero-filling.
- **On CPU:** token embedding gather, RMSNorm, RoPE, attention, SwiGLU,
  residuals. KV-cached decode and batched prefill both run.
- **Conformance:** max-abs logit diff vs CPU **3.9e-5** (prefill) / **3.2e-5**
  (decode); greedy output identical on CPU, Intel Vulkan and llvmpipe
  (`" Paris, a city"`).
- **Measured (6-token prompt, 4 generated):** CPU 2.70 prefill / 1.50 decode
  tok/s; Intel HD 530 Vulkan 1.63 / **1.68**; llvmpipe 0.141 / 0.144. On this
  integrated GPU Vulkan wins decode slightly and loses prefill; a discrete GPU
  is unmeasured (Kaggle queue).
- **Prefix / tool-prefix cache:** supported on Vulkan GGUF. K/V already lives
  in the CPU-visible f32 `DenseKvCache`; the snapshot is restored there and only
  the suffix runs through the GPU projection path. 256-token exact repeat on
  HD 530 (debug, noisy host): 230,083 ms full prefill vs **1,653 ms** warm
  (139×, 0 tokens prefilled, bit-identical logits). Reports
  `prefix_cache=true` / `tool_prefix_cache=true`.
- **Not on Vulkan GGUF yet:** MoE, Gemma sandwich/PLE/shared-KV, Qwen4, and
  Q5_K/Q4_0/Q2_K/IQ quant types.
- `ferrisres capabilities --json` reports per-backend quant types and feature
  booleans for cluster placement.


## Not supported

| Feature | Why |
|---|---|
| HuggingFace `config.json` auto-detection | There is none. Support = a preset + correct tensor/bias map + tokenizer + test. A new family needs code, not just a config file. |
| Architectures outside the LLaMA/Gemma-dense paths | No MLA (DeepSeek), Mamba/SSM, RWKV, or new attention variants. Mixtral/Qwen3-MoE mapping exists but is implemented-unverified until a real checkpoint is run. |
| Arbitrary projection biases | Only Q/K/V projection biases (Qwen2/2.5). No O-projection or FFN biases. |
| Quant types beyond the mmap path | F16 / Q3_K / Q4_K / Q5_K / Q6_K / Q8_0; other GGML types fall back to or require the f32 loader. |
| Qwen2.5 with untested tokenizers | A real HF `tokenizer.json` should work, but the only Qwen2.5 run here used the GGUF-derived tokenizer described above. |

## What changed for Qwen2.5 bias

- `AttnWeights` gained `q_bias` / `k_bias` / `v_bias: Option<Vec<f32>>`;
  `QuantLayerWeights` gained the same fields so the quantised mmap path keeps
  biases in f32 next to the quantised matrices.
- Loaders:
  - GGUF quant mmap: reads `blk.N.attn_{q,k,v}.bias`.
  - GGUF f32 fallback: `standard_name_map` maps those names to
    `layers.N.{q,k,v}_proj.bias`.
  - safetensors: reads `self_attn.{q,k,v}_proj.bias` (and the
    `model.language_model.` variant).
- Forward: `add_row_bias` is applied after the projection matmul and before
  RoPE in the full path, the cached/full `run_llama_tokens` path, the KV-shared
  path, and the quant GEMV path. `None` is a no-op, so existing LLaMA/Gemma/
  MiniCPM outputs are unchanged.
- Tests:
  - `test_add_row_bias_is_noop_without_bias_and_adds_per_column`
  - `test_qwen_qkv_bias_loads_and_changes_only_when_nonzero` (zero bias is
    bit-identical to no bias; non-zero bias changes logits; cached == full)
  - `test_quant_fused_gemv_matches_f32_forward` now also compares biased f32
    and quantised weights.
  - `qwen2_5_and_minicpm5_presets_match_verified_gguf_headers`
