# Qwen4-Exp (`qwen4exp`) → FerrisRes port

Status: the model now runs end-to-end on the gw IQ2_XXS checkpoint through a
dedicated `ferrisres infer --config qwen4-35b-a3b` path. All primitives are
landed; `Qwen4ExpModel` loads mapped `QuantTensor`s, keeps the PLE table on disk
via `PreadRowSource`, and wires the 40 trunk blocks. Remaining gaps are the MTP
draft block, exact SIMD-parity performance, and the exact tokenizer branch.

Reference source: `/tmp/llama-b13016/` (llama.cpp b13016), primarily
`src/models/qwen4exp.cpp`, `src/models/delta-net-base.cpp`,
`src/llama-graph.cpp`, `src/llama-memory-hybrid-idx.{h,cpp}`,
`src/llama-vocab.cpp`, `gguf-py/gguf/{constants.py,tensor_mapping.py}` and
`conversion/qwen4exp.py`.

Header used to pin the constants below: `/tmp/qwen4_head.gguf` (GGUF v3,
`general.architecture = qwen4exp`). Full weights on the build host:
`~/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-{00001,00002}-of-00002.gguf`.

---

## 1. Model constants (verified from the GGUF header)

| field | value |
|---|---|
| `block_count` | 41 (40 trunk + 1 MTP) |
| `embedding_length` | 2048 |
| `attention.head_count` | 16 |
| `attention.head_count_kv` | 2 |
| `attention.key_length` / `value_length` | 256 / 256 |
| `rope.dimension_count` | 64 (partial rotary over 256-wide heads) |
| `rope.dimension_sections` | `[11, 11, 10, 0]` |
| `rope.freq_base` | `1e7` |
| `full_attention_interval` | 4 |
| `attention.recurrent_layers` | bool[41]: true for every layer with `(i+1)%4 != 0`; layer 40 (MTP) is full attention |
| recurrent layers | 30 (trunk) + 0 MTP |
| full-attention layers | 10 (trunk: 3,7,…,39) + 1 (MTP) |
| `ssm.inner_size` | 4096 |
| `ssm.state_size` | 128 |
| `ssm.group_count` | 16 |
| `ssm.time_step_rank` | 32 |
| `ssm.conv_kernel` | 4 |
| `hyper_connection.count` | 4 |
| `hyper_connection.low_rank` | 256 |
| `expert_count` / `expert_used_count` | 256 / 8 |
| `expert_feed_forward_length` | 512 |
| `expert_shared_feed_forward_length` | 512 |
| `attention.indexer.head_count` | 4 |
| `attention.indexer.key_length` | 128 |
| `attention.indexer.top_k` | 2048 |
| `attention.compress_ratios` | 0 on recurrent layers, 4 on full-attention layers and layer 40 |
| `ple.layers` | `[1]` |
| `ple.ngram_size` | 3 |
| `ple.heads_per_ngram` | 8 → `n_heads = (3-1)*8 = 16` |
| `ple.conv_kernel` | 4 |
| `ple.eos_token_id` | 248044 |
| `ple.image_token_id` | 248056 |
| `embedding_length_per_layer_input` | 128 (PLE row width) |
| `nextn_predict_layers` | 1 |

Derived widths:

- `hc_dim = 4 * 2048 = 8192`.
- SSM `key_dim = 128 * 16 = 2048`, `value_dim = 128 * 32 = 4096`,
  `conv_dim = 2*2048 + 4096 = 8192`.
- Full attention Q projection is `2 * 256 * 16 = 8192` (query + gate
  interleaved per head); output projection is `4096 → 2048` because head width
  256 × 16 heads = 4096.

---

## 2. Tensor map

GGUF names are the `LLM_TENSOR_*` names from `llama-arch.cpp`; HF source names
are in `gguf-py/gguf/tensor_mapping.py` (`MODEL_ARCH.QWEN4EXP`).

### 2.1 Trunk-wide

| GGUF | dims (`ne[0], ne[1], …`) | notes |
|---|---|---|
| `token_embd.weight` | 2048 × 248320 | also the tied output when `output.weight` is absent |
| `output.weight` | 2048 × 248320 | optional |
| `output_hc_norm.weight` | 8192 | `[n_embd, hc]`, serves as the final norm |
| `output_hc_down.weight` | 8192 × 256 | `[hc_dim, hc_low_rank]` |
| `output_hc_up.weight` | 256 × 8192 | `[hc_low_rank, hc_dim]` |
| `per_layer_token_embd.weight` | 128 × 160003584 | **Q4_0**, ~11.5 GB; must stay lazy |
| `per_layer_token_embd.scale` | 1 | optional FP8 per-tensor scale |

There is **no `output_norm`**. The final hyper-connection mixer is the output
norm.

### 2.2 Per trunk layer

Hyper-connections (two modules per layer: attention and FFN):

| GGUF | dims | notes |
|---|---|---|
| `blk.{i}.hc_attn_norm.weight` / `hc_ffn_norm.weight` | 8192 | `[n_embd, hc]`, gamma folded to `1 + w` by the converter |
| `blk.{i}.hc_attn_down_inject.weight` / `hc_ffn_*` | 8192 × 260 | merged `[down (256) | inject (4)]`; fall back to separate `hc_*_down` (8192×256) + `hc_*_inject` (8192×4) |
| `blk.{i}.hc_attn_up.weight` / `hc_ffn_*` | 256 × 8192 | `[hc_low_rank, hc_dim]` |

Full-attention layers (non-recurrent):

| GGUF | dims | notes |
|---|---|---|
| `blk.{i}.attn_q.weight` (`wq`) | 2048 × 8192 | `[q | gate]`, interleaved per head |
| `blk.{i}.attn_k.weight` | 2048 × 512 | 2 KV heads × 256 |
| `blk.{i}.attn_v.weight` | 2048 × 512 | 2 KV heads × 256 |
| `blk.{i}.attn_output.weight` | 4096 × 2048 | |
| `blk.{i}.attn_q_norm.weight` | 256 | RMS over each Q head |
| `blk.{i}.attn_k_norm.weight` | 256 | RMS over each K head |
| `blk.{i}.indexer.q_proj.weight` | 2048 × 512 | 4 indexer heads × 128 |
| `blk.{i}.indexer.k_proj.weight` | 2048 × 128 | one key per token |
| `blk.{i}.indexer.q_norm.weight` | 128 | |
| `blk.{i}.indexer.k_norm.weight` | 128 | |

Recurrent (SSM) layers:

| GGUF | dims | notes |
|---|---|---|
| `blk.{i}.attn_qkv_gate.weight` | 2048 × 12288 | merged `[qkv (8192) | gate z (4096)]`; fall back to `attn_qkv` 2048×8192 + `attn_gate` 2048×4096 |
| `blk.{i}.ssm_conv1d.weight` | 4 × 8192 | depthwise over `[q | k | v]` channels |
| `blk.{i}.ssm_dt.bias` | 32 | dt rank |
| `blk.{i}.ssm_a` | 32 | `-A_log.exp()` (stored as `SSM_A_NOSCAN`) |
| `blk.{i}.ssm_beta_alpha.weight` | 2048 × 64 | merged `[beta (32) | alpha (32)]`; fallback `ssm_beta` + `ssm_alpha` |
| `blk.{i}.ssm_norm.weight` | 128 | gated RMS norm over value-head width |
| `blk.{i}.ssm_out.weight` | 4096 × 2048 | |

PLE layer 1 only:

| GGUF | dims |
|---|---|
| `blk.1.ple_key.weight` | 2048 × 8192 |
| `blk.1.ple_value.weight` | 2048 × 2048 |
| `blk.1.ple_norm_key.weight` | 8192 (`[n_embd, hc]`) |
| `blk.1.ple_norm_query.weight` | 8192 |
| `blk.1.ple_norm_conv.weight` | 8192 |
| `blk.1.ple_conv1d.weight` | 4 × 1 × 8192 |

MoE/shared FFN (all trunk layers):

| GGUF | dims |
|---|---|
| `blk.{i}.ffn_gate_inp.weight` | 2048 × 256 |
| `blk.{i}.ffn_gate_exps.weight` | 2048 × 512 × 256 |
| `blk.{i}.ffn_up_exps.weight` | 2048 × 512 × 256 |
| `blk.{i}.ffn_down_exps.weight` | 512 × 2048 × 256 |
| `blk.{i}.ffn_gate_inp_shexp.weight` | 2048 (per-token scalar gate) |
| `blk.{i}.ffn_gate_shexp.weight` | 2048 × 512 |
| `blk.{i}.ffn_up_shexp.weight` | 2048 × 512 |
| `blk.{i}.ffn_down_shexp.weight` | 512 × 2048 |

### 2.3 MTP block (layer 40)

The MTP layer is a full-attention QSA block with the normal HC/attention/MoE
tensors plus:

| GGUF | dims |
|---|---|
| `blk.40.nextn.eh_proj.weight` | 4096 × 2048 |
| `blk.40.nextn.enorm.weight` | 2048 |
| `blk.40.nextn.hnorm.weight` | 8192 |
| `blk.40.nextn.hc_head_norm.weight` | 8192 |
| `blk.40.nextn.hc_head_down.weight` | 8192 × 256 |
| `blk.40.nextn.hc_head_up.weight` | 256 × 8192 |

---

## 3. Forward dataflow

`llama_model_qwen4exp::graph::graph` (trunk) and `graph_mtp` (draft) are the
authority. Names in `code` are the `cb(...)` debug labels, useful as golden
tensor names.

### 3.1 Inputs and embedding

1. `build_inp_embd(tok_embd)` → `inpL: [2048, T]` (`model.input_embed`).
2. If PLE is enabled (`n_heads > 0`):
   - host hashes tokens to `rows: I32 [16*T]` (see §7);
   - `ggml_get_rows(per_layer_token_embd, rows)` → `[128, 16*T]`,
     reshaped to `ple_embd: [128*16, T] = [2048, T]` (`ple_embd`).
     Head index is the slower axis, exactly the host loop order.
3. Hyper-connection residual starts as **four identical copies** of the
   embedding: `res_hc: [2048, 4, T]` (`hc_init`). `res_hc` is the only residual
   path; every layer reads and writes all four streams.

### 3.2 Per-layer flow

For `il = 0 .. 39`:

```
res_hc [2048,4,T]
  │
  ├─ (il == 1) build_ple(res_hc, ple_emb)          # §7
  │
  ├─ HC attention mixer  build_hc_mix(hc_attn_*)  → cur [2048,T], inject [4,T]
  │
  ├─ token mixer:
  │    recurrent  → build_layer_attn_linear        # §4
  │    full       → build_layer_attn (+ QSA)        # §5
  │
  ├─ res_hc = build_hc_combine(res_hc, cur, inject)
  │
  ├─ HC FFN mixer  build_hc_mix(hc_ffn_*)          # same math
  ├─ MoE + shared expert                            # §6
  └─ res_hc = build_hc_combine(res_hc, ffn_out, inject)
```

At the end of the trunk:

1. `h_nextn = reshape(res_hc, 8192, T)` — captured **before** the final mixer
   for MTP.
2. Final `build_hc_mix(output_hc_*, inject=None)` → `result_norm: [2048,T]`.
3. `logits = output.weight × result_norm` → `[248320, T]`.

### 3.3 Hyper-connections (`build_hc_mix` / `build_hc_combine`)

Let `x: [n_embd, hc, T]`, `hc = 4`, `hc_dim = 8192`.

**Mixer:**

1. Grouped RMSNorm: reduce over one stream (`n_embd`), then multiply by the
   `[n_embd, hc]` gamma (`hc_*_norm`). Flatten to `xn: [8192, T]`.
2. One low-rank matmul with the merged `[hc_dim, hc_lr + hc]` weight:
   `lo_inject = W_down_inject × xn` → `[260, T]`.
3. Scale by `1/hc = 1/4` before splitting (both parts use the same scale).
4. Split `lo = rows 0..256`, `inject = rows 256..260`.
5. `lo = silu(lo)`; `gate = W_up × lo` → `[8192, T]`.
6. `gated = xn * sigmoid(gate)`, reshape `[2048, 4, T]`.
7. `mixed = mean over the 4 streams` → `[2048, T]` (`hc_mixed`).
8. `inject` is returned as `[4, T]` (`hc_inject`).

If the merged tensor is absent, `hc_down` and `hc_inject` are separate
matmuls, each scaled by `1/hc`.

**Combine:**

```
w = 2 * sigmoid(inject)                 # [4,T], centred on 1
res_hc[s] += block_out * w[s]           # each stream gets the same block output
```

A zero injection therefore reduces to a plain residual add. (`cparams`
fused ops `DSV4_HC_PRE/POST` are optional CUDA/metal fast paths; the scalar
reference is the definition.)

### 3.4 Recurrent layer (Mamba-2 / GDN-style)

`build_layer_attn_linear`:

1. `qkvz = attn_qkv_gate × cur` → `[12288,T]`; split
   `qkv_mixed: [8192,T]` and `z: [4096,T]`.
2. `beta_alpha = ssm_beta_alpha × cur` → `[64,T]`;
   `beta = sigmoid(beta) [32,T]`, `alpha [32,T]`.
3. `alpha_softplus = softplus(alpha + ssm_dt.bias)`;
   `gate = alpha_softplus * ssm_a` (`ssm_a` stores `-A_log.exp()`; negative,
   so this is the decay log-rate). Reshape to one value per value head.
4. Conv state: prepend the cached `3 × 8192` history to `qkvᵀ`, giving
   `conv_input: [4, 8192, T]`. Depthwise `ggml_ssm_conv` with `ssm_conv1d`
   `[4, 8192]`, then SiLU. Split along channels:
   - `q: [128, 16, T]` (key heads)
   - `k: [128, 16, T]`
   - `v: [128, 32, T]` (value heads; 2 value heads share each key group)
5. L2-normalise `q` and `k` over the 128-wide head (`build_gdn_l2_norm`,
   epsilon `f_norm_rms_eps`).
6. `build_recurrent_attn` → `build_delta_net(q,k,v,g=gate,b=beta,state)`.
   State is `[128,128,32]` per sequence (one 128×128 matrix per value head),
   constant size. Output `[128,32,T]`.
7. Gated norm: `RMSNorm(output, ssm_norm[128]) * sigmoid(z)` (sigmoid, not
   SiLU — the one numerical difference from Qwen3.5 GDN).
8. Flatten `[4096,T]`, `ssm_out` → `[2048,T]` (`linear_attn_out`).

The conv history and the SSM state both live in the recurrent cache, one row
per convolution plus `n_embd_s = 128*128*32` floats for the matrix state.
`build_conv_state_at` exists because qwen4exp needs a second conv-history row
per layer (the PLE conv at layer 1) in addition to the SSM conv row.

### 3.5 Full attention + QSA indexer

`build_layer_attn`:

1. **QSA selection first** (`build_qsa_sel`), because it consumes the same
   block input as Q/K/V but its mask must exist before attention:
   - `indexer_k_raw = indexer.k_proj × cur` → `[128,T]`.
   - Append a zero pooled half and write `[raw | pooled]` (2×128) into the
     **indexer KV cache**, one cell per token (`indexer_k_raw`).
   - For each pool the ubatch completes/regroups (`kpool = compress_ratio = 4`
     consecutive cells in cache/sequence order):
     - gather the 4 raw keys, mean them, RMSNorm with `indexer.k_norm`;
       RoPE at the **first member's** position; scatter into the persistent
       pooled-key slot (`indexer_pool_k_new`).
   - Gather all pooled keys by cell → `indexer_k: [128, n_pool]`.
   - `q = indexer.q_proj × cur` → `[128,4,T]`, RMSNorm `indexer.q_norm`,
     same M-RoPE (`indexer_q`).
   - Score every pool with the lightning-indexer reduce: sum over 4 heads of
     `max(q·k,0)`, scaled by `1/sqrt(128)` (`indexer_score`). The reference
     uses unweighted heads.
   - `top_k` over pools, `floor(indexer_top_k / kpool) = 512` pools per token
     (`indexer_top_k`).
   - Build the attention mask over cache cells (`indexer_sel`): keep all 4
     member cells of each selected pool, plus the incomplete tail
     (`kpool - 1 = 3` cells), `-inf` elsewhere. `n_sel = 512*4 + 3 = 2051`
     retained cells. Padded/missing cells use row `n_kv` as a sentinel and are
     mapped to disjoint dump rows so the scatter has no write races.
2. `Qcur_full = attn_q × cur` → `[8192,T]`. View per head with stride
   `2*256`: first 256 values are Q, second 256 are the gate. RMSNorm Q with
   `attn_q_norm`.
3. `Kcur = attn_k × cur` → `[256,2,T]`, RMSNorm `attn_k_norm`.
   `Vcur = attn_v × cur` → `[256,2,T]`.
4. Apply M-RoPE to Q and K (partial, §5.1).
5. Attention score scale `1/sqrt(256)`. If QSA is active, run dense GQA over
   the selected mask; otherwise the ordinary causal dense path.
6. `cur = attn_out * sigmoid(gate)` (`attn_gated`), then `attn_output` → `[2048,T]`.

The indexer KV cache must track the main attention cache cell-for-cell, and
pooled keys persist across ubatches; an edit stales pools at/after the edited
position.

#### 5.1 RoPE / M-RoPE

- `rope.dimension_count = 64` of each 256-wide Q/K head: first 64 dimensions
  rotate, remaining 192 pass through.
- `rope.dimension_sections = [11, 11, 10, 0]` selects M-RoPE (4-D positions:
  temporal, height, width, unused). The sections partition the 32 rotary
  frequency pairs (11+11+10+0 = 32 pairs = 64 values).
- `freq_base = 1e7`, no scaling factors in this checkpoint.
- The same `build_rope` (not a separate indexer RoPE) is used for Q/K and the
  indexer Q/pooled K. SSM layers have no RoPE.

### 3.6 MoE and shared expert

`build_layer_ffn`:

1. Routed MoE (`build_moe_ffn`):
   - `logits = ffn_gate_inp × cur` → `[256,T]`; softmax over experts.
   - top-8 experts, no group routing and no expert bias in this model.
   - each expert: `up [2048×512]`, `gate [2048×512]` with SiLU, `down [512×2048]`;
     weighted sum with `expert_weights_scale`.
2. Shared expert (always present in this checkpoint):
   - `ffn_shexp = down_shexp( silu(gate_shexp×cur) * (up_shexp×cur) )`;
   - `shared_gate = sigmoid(ffn_gate_inp_shexp · cur)` (one scalar per token);
   - `ffn_out = moe_out + shared_gate * ffn_shexp`.

There is no dense FFN branch in the 35B-A3B checkpoint (`expert_count > 0`).

### 3.7 MTP head (`graph_mtp`)

One block, layer 40:

1. Inputs: current tokens (or embeddings) and `h` = target model
   `h_nextn [8192,T]`.
2. `h_norm = RMSNorm(h, nextn.hnorm[8192])`, reshaped `[2048,4,T]`.
3. `e_norm = RMSNorm(tok_embd, nextn.enorm[2048])`, repeated `[2048,4,T]`.
4. `eh_in = concat(e_norm, h_norm, axis 0)` → `[4096,4,T]`;
   `res_hc = nextn.eh_proj × eh_in` → `[2048,4,T]`.
5. Run one full-attention QSA block: HC attention mix → QSA full attention →
   HC combine → HC FFN mix → MoE/shared → HC combine.
6. The resulting `[2048,4,T]` is both the next draft input `h_nextn` and the
   input to the MTP head mixer (`nextn.hc_head_*`), followed by the shared
   `output.weight` for draft logits.

The trunk must run with `nextn` tensors loaded when speculative decoding is
enabled; an MTP-only GGUF carries no PLE.

---

## 4. PLE n-gram hash (implemented)

Reference: `llm_graph_input_qwen4exp_ple::set_input` in `qwen4exp.cpp`.
Rust: `src/model/qwen4_ple.rs`.

### 4.1 Algorithm

For token `i`, build `ctx[0..ngram_size]`:

```
ctx[0] = token[i]                       # current token (image token for embd rows)
cut = false
for s in 1 .. ngram_size-1:
    t = cut ? NULL : prev[i][ngram_size-1-s]   # prev laid out oldest-first
    cut = cut || t == NULL || t == eos
    ctx[s] = cut ? eos : t
```

An EOS in the current token does **not** cut its own context; an EOS among the
predecessors cuts everything at and before it. A missing predecessor (before
sequence start or not in the KV cache) reads as EOS.

Then:

```
for n in 2 ..= ngram_size:
    mixed = u64(ctx[0]) * layer_multipliers[0]
    for j in 1 .. n:
        mixed ^= u64(ctx[j]) * layer_multipliers[j]      # wrapping u64
    base = (n - 2) * heads_per_ngram
    for g in 0 .. heads_per_ngram:
        h = base + g
        row[h] = (mixed % head_vocab_sizes[h]) + head_offsets[h]
```

Constants in this checkpoint:

```
layer_multipliers = [23703573157769, 20109073645365, 8052911324071]
head_offsets      = [0, 10000019, 20000098, 30000201, 40000322, 50000461,
                     60000602, 70000771, 80000960, 90001183, 100001412,
                     110001659, 120001912, 130002173, 140002444, 150002747]
head_vocab_sizes  = [10000019, 10000079, 10000103, 10000121, 10000139,
                     10000141, 10000169, 10000189, 10000223, 10000229,
                     10000247, 10000253, 10000261, 10000271, 10000303,
                     10000339]
```

Row indices use `int32` in llama.cpp; the module enforces
`offset + vocab <= i32::MAX`. The 160,003,584-row table is larger than the
union of head ranges (last range ends at 160,003,086); the converter pads it.

`prev` comes from `llama_kv_cache::get_prev_tokens(ubatch, ngram_size-1)`,
which for token ubatches resolves the nearest cached cell at each earlier
position and for embd/mixed ubatches resolves predecessors by ubatch order.
Tokens shared by multiple sequences are rejected for n-gram models.

### 4.2 Disk-resident table

The table is 20.5B values (128 wide × 160M rows). In Q4_0 that is 72 bytes per
row, ~11.5 GB. It must never be materialised in RAM.

`qwen4_ple.rs` provides:

- `PleConfig::from_gguf(&GgufFile)` — reads the `ple.*`,
  `embedding_length_per_layer_input` keys; returns `None` when absent;
- `token_rows` / `batch_rows` — pure hashing, matching the reference vectors;
- `PleRowSource` — `MmapRowSource`, `PreadRowSource`, `OwnedRowSource`;
- `PleTable<S>` — validates that a row is an integral number of quant blocks
  (Q4_0 32-wide blocks: 128 = 4 blocks, 72 bytes), reads **one** row and calls
  `gguf::dequantize`;
- `PleLookup<S>` — config + table, `indices()` then `embed()`.

The generator should use `PreadRowSource` (or an mmap that it periodically
`madvise`s) for the PLE tensor, and ordinary mmap `QuantTensor`s for the rest of
the weights. `GgufFile::load_all_tensors` / `load_tensor` must not be called on
`per_layer_token_embd.weight`.

Tests in the module:

- 7 hash vectors generated by the Python reference, covering plain context,
  first token (NULL predecessors), missing two-back, EOS at one/two back, EOS
  as the current token, and vocabulary edge;
- token-major batch layout;
- config validation and metadata parsing;
- a counting `PleRowSource` proving `gather` reads exactly the requested rows
  (duplicates included) and nothing else;
- mmap + pread sources over a synthetic GGUF-like file produce identical rows;
- Q4_0 single-row dequantisation; rejection of Q4_K/128 (not row-addressable).

### 4.3 PLE layer math (not yet implemented)

Given `ple_emb [2048,T]`:

1. `key = ple_key [2048,8192] × emb` → `[8192,T]`;
   `value = ple_value [2048,2048] × emb` → `[2048,T]`.
2. Grouped RMSNorm key with `ple_norm_key [2048,4]` and the residual
   `hidden=res_hc` with `ple_norm_query [2048,4]` (same grouping as HC).
3. `s = sum_rows(key * query) * 1/sqrt(2048)` → `[1,4,T]`.
4. `gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`.
5. `value` broadcast to `[2048,4,T]`, multiplied by `gate`.
6. Grouped RMSNorm `ple_norm_conv [2048,4]`.
7. Depthwise causal conv over `hc_dim` channels, kernel 4, **dilation =
   ngram_size = 3** (history = 9 tokens), SiLU; history persists per sequence.
8. `res_hc += gated + conv_out`.

---

## 5. Tokenizer pre-tokenizer (`qwen4`)

`llama-vocab.cpp`: `tokenizer_pre == "qwen4"` maps to
`LLAMA_VOCAB_PRE_TYPE_QWEN35`, with:

- `ignore_merges = true`
- `clean_spaces = false`

`ignore_merges`: if a pre-tokenized piece exists verbatim in the vocabulary,
it is emitted as one token and BPE merges are skipped for that piece;
otherwise the normal BPE merge loop runs. `clean_spaces = false` preserves
whitespace tokens (do not use the Llama-style leading-space cleanup).

Pre-tokenizer regex (QWEN35, one expression):

```
(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
|\p{N}
| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
|\s*[\r\n]+
|\s+(?!\S)
|\s+
```

The tokenizer.json original is the case-insensitive equivalent:

```
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

Notes for the follow-up tokenizer task:

- `\p{M}` (combining marks) is part of the word class; unlike QWEN2, the first
  alternative allows a single non-letter/non-digit prefix before the run.
- Numbers are split per digit (`\p{N}`), not in groups of 1–3.
- Punctuation may absorb trailing `\r\n`; whitespace runs are kept together
  except before a non-space, where the last space attaches to the following
  word (`\s+(?!\S)`).
- `tolower`/NFD normalisation: none beyond what the tokenizer.json declares;
  check the actual `tokenizer.json` for Qwen4 when implementing.
- The chat template and special tokens are outside the pre-tokenizer and should
  be read from `tokenizer_config.json`.

**Implementation (done).** `src/model/gguf_tokenizer.rs` reads the tokenizer
straight from GGUF metadata (`tokens`, `token_type`, `merges`, bos/eos/unk/pad,
`add_bos_token`, `add_space_prefix`, `clean_spaces`, chat template), implements
the QWEN35 regex and byte-level BPE with `ignore_merges`, and exposes
`encode`/`encode_raw`/`decode`/`decode_raw`. It also writes an equivalent
HuggingFace `tokenizer.json` (`write_tokenizer_json`) for the existing
`HfTokenizer` path. `ferrisres infer` uses it with `--tokenizer gguf`,
`--tokenizer model.gguf`, or automatically when `--model-format gguf` supplies
the model and no `--tokenizer` is given. `examples/gguf_tokenize.rs` dumps ids.
Token ids for English, German, Russian, Arabic, CJK, Korean, emoji, Rust, JSON,
tool calls, special tokens and whitespace edge cases match llama.cpp b13016
`llama-tokenize` exactly.

---

## 6. FerrisRes implementation plan

Existing modules and what each contributes:

| module | role for qwen4exp |
|---|---|
| `src/model/gguf.rs` | metadata/tensor parsing, quant dequant; add arch detection and make sure IQ types from the other agent are usable. `PleConfig::from_gguf` lives in the new PLE module. |
| `src/model/qwen4_ple.rs` (new, **done**) | PLE hash + lazy row reads + per-row dequant. |
| `src/model/qwen4_ple_layer.rs` (new, **done**) | PLE layer math: key/query/value projections, grouped norms, signed-sqrt gate, dilated depthwise conv + persistent history. |
| `src/model/hyper_connection.rs` (new, **done**) | grouped RMSNorm, low-rank HC mix/combine, stream mean (scalar reference with tests). |
| `src/model/qwen4_hc_block.rs` (new, **done**) | embedding→streams broadcast, per-layer HC mix/combine around pluggable token-mixer/FFN closures, final head mixer. |
| `src/model/qwen4_exp.rs` (new, **done**) | full hparams parse/validation, architecture detection, GGUF tensor-name map. |
| `src/model/qwen4_rope.rs` (new, **done**) | partial multi-section M-RoPE (64 of 256 dims, sections 11/11/10/0, base 1e7). |
| `src/model/qwen4_ssm.rs` (new, **done**) | Mamba-2/GDN recurrent layer: conv state, beta/alpha gates, L2 q/k, transposed DeltaNet state, gated output norm, `ssm_out`; prefill = stepped decode. |
| `src/model/qwen4_qsa.rs` (new, **done**) | raw/pooled indexer cache, by-order pooling + k-norm + M-RoPE, persistent blocks, lightning-indexer scores, top-k, tail and dense cell mask. |
| `src/model/qwen4_moe.rs` (new, **done**) | softmax router, top-k normalisation, SwiGLU experts, shared expert and scalar gate, optional residual. |
| `src/model/qwen4_attention.rs` (new, **done**) | full-attention layer: interleaved Q+gate, Q/K RMS norms, partial M-RoPE, GQA over QSA masks, sigmoid output gate, `attn_output`; prefill/one-step KV cache. |
| `src/model/qwen4_matrix.rs` (new, **done**) | `Qwen4Matrix` / `Qwen4ExpertMatrix` abstractions shared by f32 tests and mmap `QuantTensor` model weights. |
| `src/model/qwen4_model.rs` (new, **done**) | GGUF loader, per-layer caches, end-to-end trunk forward, final HC head + logits. |
| `src/model/qwen4_tokenizer.rs` (new, interim) | GGUF byte-level BPE + Qwen4 pre-tokenizer; replaced by the dedicated tokenizer branch when available. |
| `src/model/quant_gemv.rs` | mmap `QuantTensor` GEMV for every trunk matrix; PLE should use its own row reader to avoid loading the table. |
| `src/model/linear_attention.rs` | GDN/DeltaNet kernel and `LinearAttentionCache`; extend shapes/optional conv/gating to the qwen4exp Mamba-2 variant. |
| `src/model/gemma_mapper.rs` | pattern reference for config structs and HF→internal weight mapping (not directly reusable). |
| `src/inference/cpu_generator.rs` | decode/prefill loop, KV cache; add a qwen4exp model path (new enum variant / dispatcher) rather than forcing it through `BlockAttnResModel`. |
| `src/model/tokenizer.rs` | add the `qwen4` pre-tokenizer + `ignore_merges` behaviour. |

Suggested order (each step gated by the golden tests in §7):

1. **Metadata + arch detection (done).** `src/model/qwen4_exp.rs` parses a
   `Qwen4ExpConfig` from GGUF (all constants in §1), validates the recurrent
   bitmask, QSA ratio uniformity, SSM/PLE/rope relationships and MTP count, and
   exposes the GGUF tensor-name map. `dispatcher.rs` now detects `qwen4exp`.
2. **PLE lookup + layer math (done).** `src/model/qwen4_ple.rs` hashes and
   lazily reads rows; `src/model/qwen4_ple_layer.rs` applies the two grouped
   key/query norms, signed-sqrt sigmoid gate, gated value, conv norm, dilated
   depthwise conv (kernel 4, dilation 3) and persistent 9-token history.
3. **HC mixing + block composition (done).** `hyper_connection.rs` implements
   grouped RMSNorm, low-rank down/inject/up, sigmoid, stream mean, combine and
   the final no-inject mixer. `qwen4_hc_block.rs` broadcasts the embedding into
   `[T, hc, n_embd]` and wraps a pluggable token mixer + FFN in the two HC
   mix/combine pairs.
4. **Partial M-RoPE (done).** `src/model/qwen4_rope.rs` implements the NeoX
   pair rotation over the first 64 dimensions with sections `[11,11,10,0]`,
   including the zero extra section and unchanged 64..255 tail.
5. **Recurrent SSM layer (done).** `src/model/qwen4_ssm.rs` implements the
   conv history, `ssm_a`/`ssm_dt` softplus decay, merged beta/alpha, L2 q/k
   norm, transposed DeltaNet state (`M[j][i] = S[i][j]`), value-head→key-group
   mapping (`h % n_group`), gated output RMS norm and `ssm_out`. One-step and
   prefill paths share the same function and state.
6. **QSA indexer + pooling (done).** `src/model/qwen4_qsa.rs` implements the
   `[raw | pooled]` cache, by-order blocks, one-shot pooling with `k_norm` and
   M-RoPE at the first member, persistent pooled rows, lightning-indexer scores
   (`Σ_h max(q_h·k,0)/sqrt(d)`), top-k blocks, tail retention and the dense cell
   mask. Prefill/one-step and multi-sequence tests included.
7. **Full attention layer (done).** `src/model/qwen4_attention.rs` implements
   the interleaved Q+gate projection, per-head Q/K RMS norms, partial M-RoPE,
   GQA (`head h → kv head h / group`), QSA mask consumption, sigmoid output
   gate and `attn_output`, with an append-only KV cache for prefill and decode.
8. **MoE + shared expert (done).** `src/model/qwen4_moe.rs` implements the
   softmax router, top-8 selection and normalisation, per-expert SwiGLU,
   `ffn_gate_inp_shexp` gate, shared SwiGLU branch and optional residual.
9. **Model assembly.** New `Qwen4ExpModel` that owns `PleLookup`, HC state,
   per-layer `QuantTensor`s and the lazy caches. Generator integration: prefill
   and decode must produce the same logits; `h_nextn` capture point before the
   final mixer.
10. **MTP / speculative decode.** Load `nextn.*`, build the one-block draft
    graph, reuse the main KV/indexer caches, compare greedy acceptance and
    logits with the reference.
11. **Tokenizer (done).** `GgufTokenizer` implements the QWEN35 pre-tokenizer,
    `ignore_merges`, `clean_spaces`, byte-level BPE and GGUF special tokens;
    golden token IDs for English, German, Russian, Arabic, JSON, Rust, CJK,
    Korean, emoji, whitespace and long digit runs match `llama-tokenize`.

---

## 7. Test and golden-vector strategy

Reference binary: build llama.cpp b13016 on `gw` and run the same GGUF
(inference only, no Kaggle). Use `--lazy-mode on` so the PLE table stays on
disk; this is also the RSS baseline (~6 GB for the 22 GB model).

### 7.1 Reference dumps

1. **Final logits (black-box gate).** Fixed prompts, greedy decode,
   `--logits-all`/the CLI's logit dump. Compare top-1/top-5 token IDs and
   logits for a 1-token and a ≥128-token prefill.
2. **Named graph tensors (component gate).** Add an env-gated dump to the
   reference clone (`/tmp/llama-b13016`, not this repo) in `qwen4exp.cpp`
   at the existing `cb(...)` points; after `ggml_backend_tensor_get`, write
   `[name].bin` + shape/dtype JSON. First targets:
   - `model.input_embed`, `hc_init`
   - layer 1: `ple_embd`, `ple_gate`, `ple_gated_value`, `ple_conv_out`
   - layer 0: `hc_norm`, `hc_inject`, `hc_gate`, `hc_mixed`,
     `linear_attn_qkv_mixed`, `beta_sigmoid`, `a_softplus`, `conv_output_silu`,
     `q_conv`, `k_conv`, `v_conv`, `attn_output`, `new_state`, `final_output`
   - layer 3: `indexer_k_raw`, `indexer_pool_k_new`, `indexer_k`, `indexer_q`,
     `indexer_score`, `indexer_top_k`, `indexer_sel`, `Qcur`, `Kcur`, `Vcur`,
     `kqv_out`, `attn_gated`, `attn_output`
   - MoE: `ffn_moe_logits`, `ffn_moe_topk`, `ffn_moe_weights`,
     `ffn_shexp`, `shared_expert_gate_sigmoid`, `ffn_out`
   - tail: `h_nextn`, `result_norm`, `result_output`
   - MTP: `mtp_hnorm`, `mtp_enorm`, `mtp_eh_proj`, `result_norm` (draft)

   Disable fused DSV4 HC ops and any CUDA-only top-k mask (use the scalar
   fallbacks) so the dump is the definition, not a backend variant.
3. **Determinism knobs:** one thread / fixed `--threads`, CPU backend,
   temperature 0, no repeat penalty, fixed KV type (F16 first; then the real
   quantized KV for a second pass).

### 7.2 Tolerances

- f32 reference vs Rust f32: `rtol=1e-4`, `atol=1e-5` for RMSNorm/HC/softmax
  outputs; `rtol=1e-3`, `atol=1e-4` for accumulated GEMV results.
- Quantized weights: compare against the reference's *same* quant type and
  dequant path. Do not compare a Q4_K reference dump to an F32 Rust copy.
- Token IDs must match exactly for greedy decode on the fixed prompts.

### 7.3 Rust test layers

1. Unit tests for each primitive (hash vectors already; add NumPy vectors for
   HC, partial RoPE, conv state, delta-net update, QSA pooling, router).
2. Layer-level tests loading only the tensors of one layer from the GGUF
   (`GgufFile::load_tensor` is fine for these small tensors; **never** for
   `per_layer_token_embd`).
3. End-to-end logits test with the full model, marked `#[ignore]` or gated by
   `FERRIS_QWEN4_GGUF`, so normal `cargo test` stays fast.
4. Cross-check chunked prefill vs single-shot prefill at the PLE layer, the
   conv-history boundary and QSA pool boundaries (sizes not divisible by 4).
5. Memory test: RSS after a long decode must stay near the sum of non-PLE
   weights, proving the PLE table is not faulted in wholesale. Compare with
   `--lazy-mode on` on the reference.

### 7.4 First golden prompts

Use short, deterministic text (no sampling):

- `"The capital of France is"` (basic embedding/attention/MoE)
- a prompt starting with an EOS-adjacent token and a two-token context
  (PLE window reset)
- a > 4096-token synthetic text (QSA top-k + pooling reuse across ubatches)
- a batch/chunk split at token counts 1, 3, 4, 5, 8, 2047, 2048, 2051.

The PLE hash vectors in `qwen4_ple.rs` are already generated by the Python
reference implementation of the exact C++ loop; the same Python file should be
kept alongside the reference dumper for future constants.

---

## 8. Current end-to-end status (gw, 2026-12-07)

Dedicated path:

```
ferrisres infer --config qwen4-35b-a3b --model-format gguf \
  --model-path ~/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS.gguf \
  --prompt "The capital of France is" --max-tokens 8 --temperature 0
```

Measured on gw (i5-8400T, 6 threads, 31 GiB RAM):

| metric | FerrisRes | llama.cpp reference |
|---|---|---|
| model load | 0.30 s (mmap; metadata only) | — |
| prefill | 0.56 tok/s | ~5.1 tok/s |
| decode | 0.35 tok/s | ~3.6 tok/s |
| peak RSS | ~3.7 GiB | — |

The PLE table is `PreadRowSource`-backed and never mapped: RSS stays near the
touched trunk weights instead of the 21.5 GB file. Remaining gaps:

1. MTP (`nextn.*` tensors are mapped but the draft block is not wired into
   generation; `Qwen4ExpModel::supports_mtp` only reports availability).
2. Performance: scalar f32 primitives plus per-row IQ2/IQ3 dequant fallback;
   no fused expert GEMV or 6-thread tuning yet.
3. Tokenizer: `qwen4_tokenizer.rs` reads GGUF byte-level BPE and is exact for
   the validation prompts; the dedicated `qwen4-tokenizer` branch should replace
   it for full regex/template parity.
4. Golden-vector parity: logits are close but not bit-identical (Q4_0 layout
   bug found and fixed during validation; residual differences come from
   quantised dot accumulation order and fused-vs-scalar operators).
