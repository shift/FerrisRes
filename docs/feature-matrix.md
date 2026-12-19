# Dense and MoE model support matrix

Status: **2026-12-08.** This file separates three things that are easy to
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
| MiniCPM5-1B | LLaMA-style dense + incremental KV | `/home/shift/models/MiniCPM5-1B-Q4_K_M.gguf` on gw (`192.168.1.148`) | prompt `The capital of France is`, greedy 12 tokens → ` Paris, la capitale de la France, Paris, est` (matches `llama-completion -no-cnv`); peak RSS 662,620 KB; decode ~9.9–10.3 tok/s (see `performance-this-host.md`, `docs/research/gw-lora-baseline.md`) |
| MiniCPM5-2B | LLaMA-style dense + incremental KV (new preset) | `/home/shift/models/MiniCPM5-2B-Q4_K_M.gguf` on gw | prompt `The capital of France is`, greedy 12 tokens → ` a well-known fact, but what about the capital of other`; peak RSS 1,478,464 KB |
| Qwen2.5-Coder-7B-Instruct | LLaMA/Qwen dense, GQA, **Q/K/V bias** (new) | `/home/shift/models/unsloth-Qwen2.5-Coder-7B-Instruct-Q6_K.gguf` | prompt `The capital of France is`, greedy → first generated token id **12095** (` Paris`), text ` Paris. The capital of Spain is Madrid. The capital of Italy is Rome.` (16 tokens) |
| **MiniCPM5-15B-A2.5B MoE** | `minicpm5_moe`: 160 routed experts, top-16, 1 shared expert, sigmoid router + `exp_probs_b` + norm/scale, `attn_gate`, dense layer 0 | `/home/shift/models/MiniCPM5-15B-A2.5B-IQ2_S.gguf` on gw (`192.168.1.148`) | prompt `The capital of France is`, greedy 8 tokens → ` Paris, which is also the largest city`; **~2.0 prefill / 2.25 decode tok/s**, ~3.1 GiB RSS (llama.cpp b13016: 6.33 / 6.11); **exact greedy match** to llama.cpp |
| Qwen4-35B-A3B | experimental MoE path (`qwen4exp`) | `/home/shift/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-0000{1,2}-of-00002.gguf` | **experimental**: **9/11** teacher-forced top-1 vs llama.cpp, **2.9 prefill / 2.8 decode tok/s** at 3.7 GiB RSS on gw. Not exact logits parity. |
| MiniCPM5-1B Q4_K_M + **sparse-delta overlay** (edit lifecycle) | runtime output-space correction `y[row] += delta·x[col]` over the **unchanged** fused quant GEMV; base immutable, no on-disk merge; rollback = drop the correction | `/home/shift/models/MiniCPM5-1B-Q4_K_M.gguf` on gw (`192.168.1.148`) | identity gates (a)–(d) **pass** on the frozen 20-prompt corpus; correction parity (max abs Δlogit) **1.46e-4** vs the 1e-3 bound; empty overlay / apply→remove / A→B→A all **bit-identical** to base; decode 9.85–10.14 tok/s (nnz=1, within run-to-run noise); mid-session swap under the KV contract (flush + re-prefill) bit-identical to a fresh run, reprefill median 242.6 ms; `docs/research/diffset-p1-results.md`, `docs/research/diffset-p5-swap-reprefill.md` |

### Case-based repair reuse (Row B) — BLOCKED

The sibling capability row — *"a retrieved prior verified edit episode fixes a
held-out failure cluster (frozen repro red→green, control suite green,
rollback exact, recurrence recorded)"* — is **BLOCKED**, not verified and not
fabricated. The frozen acceptance criterion requires a **real** held-out
failure cluster with a deterministic repro; none exists on the repo, dev box,
`gw`, or research docs (searches recorded in `docs/research/diffset-p3-results.md`).
Episodes are never fabricated, so no Row B is claimed. The retrieval
infrastructure (`src/edit/retrieval.rs`: semantic Jaccard ranking, seeded
random control at chance, append-order time-split with no future leakage) is
delivered and unit-tested, but exercised only against **fixture** episodes,
which are excluded from verified counts. The red→green oracle step therefore
remains infrastructure-ready but unexercised against real data.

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

### MiniCPM5-15B-A2.5B MoE verification detail

The IQ2_S header was read with the repo's GGUF reader
(`cargo run --release --example gguf_inspect -- <file>`). This is **not** a
standard LLaMA-MoE file: `general.architecture = minicpm5_moe`, with three
extra behaviours the generic Mixtral/Qwen3 path does not have.

| Key | Value |
|---|---|
| `general.architecture` | `minicpm5_moe` |
| `block_count` | 28 |
| `embedding_length` | 2048 |
| `attention.head_count` / `head_count_kv` | 32 / 2 |
| `attention.key_length` / `value_length` | 128 / 128 |
| `feed_forward_length` | 8192 |
| `leading_dense_block_count` | 1 (layer 0 dense, layers 1–27 MoE) |
| `expert_count` / `expert_used_count` | 160 / 16 |
| `expert_feed_forward_length` | 512 |
| `expert_shared_count` | 1 |
| `expert_weights_norm` / `expert_weights_scale` | `true` / `3.66` |
| `vocab_size` | 130560 |
| `context_length` | 524288 |
| `rope.freq_base` | 5,000,000 |
| tokenizer | `gpt2`, pre `minicpm5`, 130560 tokens, 129794 merges, BOS 0, EOS 1 |

Non-standard tensors consumed by the new path:

- `blk.N.attn_gate.weight` `[2048, 4096]` — split out of the fused HF
  `q_proj`; multiplies the attention output by `sigmoid(W_gate · x)` **before**
  `o_proj`.
- `blk.N.exp_probs_b.bias` `[160]` — added to the routing probabilities for
  **selection only**; the weights stay the unbiased sigmoid probabilities.
- Shared expert `ffn_{gate,up,down}_shexp` (width 512) with no shared router;
  added with weight 1.0.
- Router uses **sigmoid** (not softmax), then normalises the selected weights
  and multiplies by 3.66.
- `minicpm5_moe` is deliberately **not** in the GGUF interleaved-RoPE branch:
  its converter splits Q/gate but does not apply LLaMA's Q/K permutation, so it
  keeps half-split RoPE.

The IQ2_S and IQ3_XXS files also contain `IQ3_S` and `IQ4_XS` blocks. Both
dequantisers were added (`dequantize_row_iq3_s` / `dequantize_row_iq4_xs`
ports) so the files load without a quant-type fallback.

Exact command (the CLI's default temperature is 0.7, so `--temperature 0`
is required for greedy):

```sh
ferrisres infer \
  --model-path ~/models/MiniCPM5-15B-A2.5B-IQ2_S.gguf \
  --model-format gguf --config minicpm5-15b-a2.5b \
  --tokenizer gguf --prompt "The capital of France is" \
  --max-tokens 8 --threads 5 --temperature 0
```

Measured on gw (6-core x86_64, 31 GiB, 5 threads, mmap):

- prompt ids `[0, 608, 4894, 304, 6918, 357]` — identical to
  `llama-tokenize` on the same file.
- output **` Paris, which is also the largest city`**.
- Current best window after the IQ3_S/IQ4_XS fused GEMV and Q8-activation work:
  **~2.0 prefill / 2.25 decode tok/s**, peak RSS **~3.1 GiB**.
- The first run, before those kernels, was 6 tokens in 6,906 ms
  (**0.87 tok/s**) and 8 decode tokens in 9,524 ms (**0.84 tok/s**), peak RSS
  3,220,400 KB (~3.07 GiB). Those numbers are historical, not current.
- Only the 16 selected experts per layer are read from the mmap; the 160-expert
  stacks are never materialised.
- Reference: llama.cpp b13016 `llama-server` raw `/completion` with the same
  prompt, `temperature=0`, `top_k=1` returns the **same** text
  ` Paris, which is also the largest city`; its timings were 6.33 prompt tok/s
  and 6.11 decode tok/s. The remaining gap is the sparse expert gather and the
  35 W package ceiling, not IQ3_S/IQ4_XS row decoding (those are fused now).
- A sampled run with the CLI defaults (`temperature 0.7`) produced
  ` Paris. It is the largest city and` (peak RSS 2,990,320 KB), which is not
  the greedy comparison.
- The IQ3_XXS file also loads with the same preset
  (` Paris. This is a well-known fact`, 0.84/0.99 tok/s, peak RSS 3,845,304 KB).
  It is a second loadable quant, not the exact-match reference run.
- Full run record: `docs/research/minicpm5-15b-moe-run.md`.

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
| **MiniCPM5-15B-A2.5B** | ✅ `ffn_gate_inp`, `ffn_*_exps`, `ffn_*_shexp`, `exp_probs_b`, `attn_gate`; dense layer 0 | ✅ top-16 sigmoid routing + selection bias + weight norm/scale, 1 shared expert | ✅ `minicpm5-15b-a2.5b` | ✅ **verified** (IQ2_S on gw) |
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
| `blk.N.exp_probs_b.bias` | `layers.N.moe_selection_bias` | `[num_experts]` (selection only) |
| `blk.N.attn_gate.weight` | `layers.N.attn_gate.weight` | `[hidden, q_dim]` (MiniCPM5) |

Every `*.bias` present in the file is mapped automatically by deriving its
target from the mapped `*.weight` tensor, e.g.
`ffn_gate_exps.bias → layers.N.moe_expert_gate.bias`.

Stacked expert tensors are kept as a single mmap view; each expert is a
`QuantTensor::slice_rows` view. Only the top-k experts selected by the router
are read from the mapping.


### Remaining MoE gaps

1. **Mixtral 8x7B and Qwen3-30B-A3B are still implemented-unverified.** No
   runnable checkpoint for either family was available; their shared mapping
   and softmax top-k path are covered by config/synthetic tests only.
2. **Qwen2-MoE shared-router gating is implemented-unverified.** MiniCPM5's
   shared expert was run, but it has no `ffn_gate_inp_shexp` router, so the
   sigmoid-gated shared-router branch still lacks a real checkpoint.
3. **Performance.** MiniCPM5 IQ2_S is now **~2.0 prefill / 2.25 decode tok/s**
   versus 6.33 / 6.11 for llama.cpp on the same 5 threads. The remaining gap is
   the sparse expert gather plus the 35 W package ceiling, not row decoding.
4. **Quant types in the fused kernels.** `IQ3_S` and `IQ4_XS` have scalar and
   AVX2 fused row dots. The Q8-activation integer path (`FERRISRES_Q8=1`) is
   opt-in and wins in a high-clock window but not reliably in a throttled one,
   so f32 activations stay the default.
5. **Vulkan does not cover MoE or these IQ types.** MoE runs on the CPU path.


## Engine backend classification (KV cache)

Measured on MiniCPM5-1B on gw; see [`engine-scorecard.md`](engine-scorecard.md) for the
row-per-backend table and [`adr-pluggable-engine.md`](adr-pluggable-engine.md) for the
contract. `--engine auto` never selects a lossy backend.

| backend | classification | evidence |
|---|---|---|
| `dense` | **exact, default** | reference f32 layout |
| `basic` | **exact, bit-identical to dense** | max-abs logit diff `0.0` |
| `turboquant` | **lossy, selectable** | **9.14× less KV** (49,152 → 5,376 B/token); max-abs logit divergence ~7–8, so it is not a default |
| `recurrent` | **not drop-in** | reuses the TurboQuant recent window; block summaries are not consumed by standard causal attention; refuses `--prefix-cache` |
| `hull` | **not usable as a KV store** | stores projected 2-D hull points, not per-position K/V |
| `two_phase` | **not usable as a KV store** | owns wgpu GPU buffers; no CPU K/V view |
| `paged` | **attention-layer building block** | `BlockAllocator` stores block metadata, not K/V values |

Prefix snapshots are stored as f32 and re-inserted through the selected backend.
`dense`, `basic` and `turboquant` support `--prefix-cache`; `recurrent`, `hull`,
`two_phase` and `paged` refuse it at startup.

## Vulkan GGUF (Intel HD 530, verified)

- **Resident on GPU:** Q/K/V/O, gate/up/down and the 130k-row LM head, plus
  weighted RMSNorm, RoPE, causal GQA attention, SwiGLU/GeGLU, residual adds and
  the KV mirror. Weights are uploaded verbatim once and decoded from the exact
  GGUF block layout for **Q4_K/Q6_K/Q8_0/F16/F32**. Unsupported types refuse and
  fall back to CPU rather than zero-filling.
- **On CPU:** token embedding gather (one row per token, uploaded once per
  forward), the final LM-head logits readback, and the once-per-forward KV-row
  readback that keeps the f32 `DenseKvCache` snapshots authoritative.
- **Readbacks:** **0 per layer** (was one blocking submit/readback per
  projection). One logits readback and one KV-row readback per forward, or per
  128-token prefill chunk.
- **Conformance:** max-abs logit diff vs CPU **8.7e-4** (prefill) / **7.1e-4**
  (decode), inside the documented 1e-2 bound; greedy output identical
  (`" Paris, a city"`).
- **Measured (release, noisy shared host):** resident Vulkan 6-token prompt
  **1.63 prefill / 1.67 decode** tok/s; 128 tokens **1.73 / 1.26**, TTFT 74.1 s;
  512 tokens **1.71 / 1.21**, TTFT 299.7 s. CPU reference **2.70 / 1.50**;
  old hybrid Vulkan **1.63 / 1.68**. The iGPU still does not beat CPU: the Intel
  driver needs a per-layer submission barrier for deterministic results, which
  removes CPU/GPU overlap. Because resident decode is *slower* than hybrid on
  this integrated GPU (1.26 vs 1.68), integrated and software adapters default
  to the hybrid path; only a discrete GPU defaults to resident. A discrete GPU
  is unmeasured (Kaggle queue).
- **Prefix / tool-prefix cache:** supported on Vulkan GGUF. K/V is GPU-resident;
  a hit uploads the restored host prefix once, a persist reads back only new
  rows once. 256-token exact repeat on HD 530 release: 148,513 ms full prefill
  vs **313 ms** warm (474×, 0 tokens prefilled, bit-identical logits).
  Reports `prefix_cache=true` / `tool_prefix_cache=true`.
- **Not on Vulkan GGUF yet:** MoE, Gemma sandwich/PLE/shared-KV, Qwen4, and
  Q5_K/Q4_0/Q2_K/IQ quant types; models with LoRA, biases, QK-norm or PLE use
  the old hybrid projection-only branch.
- `ferrisres capabilities --json` reports per-backend quant types and feature
  booleans for cluster placement.


## Blocked / not implemented

| Feature | Why |
|---|---|
| HuggingFace `config.json` auto-detection | There is none. Support = a preset + correct tensor/bias map + tokenizer + test. A new family needs code, not just a config file. |
| Architectures outside the implemented paths | No MLA (DeepSeek), Mamba/SSM, RWKV, or new attention variants. MiniCPM5 MoE has its own `attn_gate`/sigmoid-router handling; Mixtral/Qwen3-MoE mapping exists but is implemented-unverified until a real checkpoint is run. |
| Arbitrary projection biases | Only Q/K/V projection biases (Qwen2/2.5) and MiniCPM5's `attn_gate`/`exp_probs_b`. No O-projection or dense-FFN biases. |
| Quant types beyond the mmap path | F32 / F16 / BF16 / Q4_0 / Q8_0 / Q2_K / Q4_K / Q5_K / Q6_K / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS. Other GGML types (e.g. Q3_K, Q5_0) still need the f32 loader or are unsupported. |
| Qwen2.5 with untested tokenizers | A real HF `tokenizer.json` should work, but the only Qwen2.5 run here used the GGUF-derived tokenizer described above. |
| Vulkan MoE / Qwen4 / Gemma sandwich / PLE / shared-KV | The resident Vulkan GGUF branch requires the dense-LLaMA KV stack. MoE stays on CPU; Qwen4 (SSM/QSA/MoE) is unsupported on Vulkan. |
| Vulkan Q5_K / Q4_0 / Q2_K / IQ quant types | The Vulkan uploader refuses them rather than zero-filling; they run on CPU only. |
| MTP on the `serve` path | `serve` loads through `ModelTeacher`, which has no MTP head; `serve --mtp` refuses at startup. `infer --mtp` is the supported path. |
| Qwen4 `nextn` / exact Qwen4 logits parity | Qwen4 MTP tensors are mapped but not wired to the native MTP head; teacher-forced top-1 is 9/11, not exact. |
| Cluster TLS / mTLS | Phase 1 uses one shared Bearer token over a trusted network or a TLS reverse proxy; there is no node identity or transport encryption. |

## What is not done

- Real Mixtral 8x7B and Qwen3-30B-A3B runs (still implemented-unverified).
- MTP speculation on the server path (only `infer --mtp`).
- Qwen4 `nextn` and exact Qwen4 logits parity.
- A T4 / discrete-GPU measurement of the Vulkan resident pipeline.
- Cluster TLS/mTLS and per-node identity.
- Shipping a validated 111M checkpoint (the gate run is verified; the corpus is not).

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
