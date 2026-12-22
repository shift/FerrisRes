# NemoChonk-Nano-95B-A7B port notes

Reference: llama.cpp commit `80ca635e13fe0baadbb82861e5937b0400ce7ba2`
(`src/models/nemochonk.cpp`, `src/models/delta-net-base.cpp`,
`conversion/nemochonk.py`) and the AtomicChat IQ2_XXS GGUF header for
`NemoChonk-Nano-95B-A7B-Uncensored-GGUF` (sha256 prefix
`2d97c7fa3125be8cd9be881d815518bfcdbe8d71`).

## Status

- [x] GGUF metadata parser and validation (`src/model/nemochonk.rs`).
- [x] Tensor name map and header-only tensor-map validation.
- [x] Dispatcher detection (`general.architecture = nemochonk`).
- [x] Trunk forward (`src/model/nemochonk_model.rs`): 3-stream hyper-connections,
  GDP recurrent layers, dense MQA + lightning indexer masking, latent MoE, dense
  squared-ReLU FFNs, mmap-backed quantized weights (no f32 materialisation).
- [x] Incremental cached decode (`NemoChonkCache`/`LayerCache`) + nested model
  hook (`src/model/nested.rs`): swappable nested model blended into HC stream 0
  via host-owned projection/alpha (0 = host-only, 1 = nested-only).
- [x] Tokenizer pre-tokenizer `tekken-num3` (`src/model/gguf_tokenizer.rs`).
- [x] End-to-end host-only inference on real weights on gw (see
  `NEMOCHONK_GW_TEST_STATUS.md`), plus synthetic tiny-model tests covering the
  dense/sparse indexer boundary, cache equivalence and nested swap.
- [x] Nested host bridge can be calibrated (`calibrate_nested`): ridge-fit
  projection from nested hidden states to layer-averaged host HC stream-0
  targets, then alpha selection by host next-token NLL; adapters save/load.
  Nested text prefixes are re-encoded with the nested tokenizer (different
  vocab from host). The initial direct-to-host-hidden bridge was a verified
  negative on gw (every positive alpha worse, gate chose alpha=0.0); the
  stream-0 target variant gave a small positive on one 8-token set.
- [x] Foreign model is an attachable side expert under the host-owned bridge,
  not a native MoE expert slot; no unified MoE dispatch exists.
- [ ] Host-side distillation, measured-subsumption drop, and reversible
  removal are acceptance criteria, not implemented; calibration has only been
  measured on short gw runs.
- [ ] Real-context (>2048 token) sparse indexer behaviour has unit coverage only
  (synthetic `top_k=2`), not yet a real long-context comparison.
- [ ] Reference logits comparison against upstream llama.cpp is still blocked:
  installed `llama-cli` does not know the `nemochonk` architecture and the
  reference sources cannot be built/run on gw.

The released GGUF is about 28.95 GB (IQ2_XXS) and lives on gw
(`192.168.1.148`); locally only a truncated header copy is used for `gguf
inspect`. Synthetic tiny-model tests run locally with `cargo test --lib
tiny_synthetic`.

## Metadata facts (measured from the captured header)

- 40 blocks, no MTP head (`nextn_predict_layers` absent), 3072-wide embeddings,
  1,048,576 context, vocabulary 262,144.
- 16 attention heads of width 256/256. `attention.head_count_kv` is an array:
  0 at GDP layers and 1 at layers 3, 7, 12, 17, 22, 27, 32, 36 (dense MQA).
- GDP: 24 groups, state 128, `time_step_rank == group_count == 24`,
  `inner_size = 1536 = 64 * 24`, convolution kernel 4, three Householder
  updates per token, decay clamp `ssm.decay_min` optional.
- MoE: 512 experts, top-10, one shared expert, width 4096, latent size 768,
  `expert_weights_scale = 3.16`, `expert_weights_norm = true`, gating function
  2 (sigmoid), router bias space `score`.
- FFN layout: dense 12,288 at blocks 0, 1, 38, 39; latent MoE at blocks with a
  non-zero expert width; attention-only blocks where both FFN widths are zero
  (for example blocks 2, 6, 11, ...).
- Indexer: 4 heads x 128, `top_k = 2048`; only used when the cache exceeds
  `top_k`.
- Hyper-connections: 3 streams (stream `i` is updated by
  `mix[i,j] * stream_j` plus `write[i] * update`); read is the
  `hc_*_read` weighted stream sum followed by RMS norm eps 1e-5, LayerNorm eps
  1e-6. Squared-ReLU activations use
  `relu(16 * tanh(x / 16))` then square (soft clamp, not a hard clamp). No RoPE.

## Reference semantics to port

### Hyper-connection read/write

`build_trunk` keeps `streams` shaped `[3, n_embd, tokens]`. Read is
`RMSNorm(hc_*_read · streams)`; the MoE router shortcut is read from the
pre-attention streams with `hc_moe_read` and `ffn_pre_exp_norm`. Write is
`hc_*_mix · streams + outer(hc_*_write, update)`, where `hc_*_mix` is `[3, 3]`
and the write weight is `[3]`.

### GDP (`build_gdp`)

For each token: `q | k | v` projections produce `h*(d + r*(d + v)) = 16896`
channels, pass the causal conv1d kernel 4 + SiLU, then split into per-head
views. `q` is `[d]`, `k` is `[d, r]`, `v` is `[64, r]` padded to `d`.
`q` and `k` are L2-normalised over `d` with eps `1e-6`.
`beta = sigmoid(ssm_beta · x)` is `[h, r]`; `g = softplus(ssm_alpha · x +
ssm_dt.bias) * ssm_a` per head, clamped by `ssm_decay_min` when negative.
The delta-net state is `S[128, 128, h]`; decay applies on the first of three
updates per token and the read uses the last update. Output keeps the 64-wide
value head, gates by `silu(attn_gate · x)`, RMS-normalises each head over 64,
multiplies `ssm_norm` (1536 weights), and projects with `attn_output`
(`[1536, 3072]`).

### Sparse MQA + indexer (`build_mqa`, `build_indexer_mask`)

The indexer `attn_k` projection is LayerNormed (`indexer.k_norm`, weight and
bias) and written to the layer cache. While the cache has at most `top_k`
keys, attention is dense causal; beyond that:

- LayerNorm `x` with `indexer.q_norm` (weight and bias), project with
  `indexer.attn_q_b` `[n_embd, 128*4]` to 4 query heads of width 128;
- keys are the cached 128-wide LayerNormed indexer keys;
- per-head score `sum_h max(q_h · k, 0) * w_h`, where
  `w = (indexer.proj · x) / sqrt(128*4)`;
- apply the causal mask, take top-2048 keys, and mask the main attention to
  those keys.

Main attention uses `attn_q/k/v/output` with MQA (`head_count_kv = 1`), no
RoPE, no gate, and scale `1/sqrt(256)`.

### MoE (`build_moe`)

Router `routed` is the pre-attention stream read (`hc_moe_read` +
`ffn_pre_exp_norm`); post-attention `ffn_norm` + `hc_ffn_read` feeds the shared
expert. Router logits come from `ffn_gate_inp · routed`; latent input is
`ffn_latent_down · routed` (768). Sigmoid gating produces `probs`; the
`exp_probs_b.bias` is added to `probs` (`router_bias_space = score`, default)
or to logits (`logit`) only for top-k selection. Unbiased `probs` of the
selected experts are normalised (sum clamped min `6.103515625e-5`) and scaled
by 3.16. Experts are `ffn_down_exps(sqrelu(ffn_up_exps(latent)))` with
`sqrelu(x) = relu(16 * tanh(x / 16))^2`. The weighted sum is RMS-normalised
over the latent width by `ffn_routed_norm` and projected by `ffn_latent_up`.
The shared expert is `ffn_down_shexp(sqrelu(ffn_up_shexp(x)))` with no gate;
the layer output adds the up-projected routed latent to it.

### Dense FFN

`ffn_down(sqrelu(ffn_up(x)))` with the same soft-clamped squared ReLU at blocks
0, 1, 38, 39.

## Quantisation

The captured checkpoint uses F32 (norms, gates, biases), F16 (hyper-connection
mix matrices), Q8_0 (most projections), IQ2_XXS (`ffn_up_exps`), and Q2_K
(`ffn_down_exps`). FerrisRes' GGUF dequantiser already covers all of these;
the expert tensors are 3-D (`[width, latent, experts]`) and need the expert
matrix path rather than a single 2-D `QuantTensor`.

## Implementation notes

- `src/model/nemochonk_model.rs` mmaps the GGUF and keeps quantized
  `QuantTensor` views; expert weights are collapsed from the 4-D stacked layout
  and read per-expert via zero-copy `gemv_rows_into`.
- `forward_logits` (fresh) and `forward_logits_cached` (incremental) agree
  bit-for-bit in the synthetic tests; `NemoChonkCache::reset()` restores fresh
  behaviour.
- `mqa_forward_step` always stores the LayerNormed indexer key per token
  (`indexer.attn_k`, `indexer.k_norm`). While `seq_len <= indexer.top_k`
  attention is dense causal; beyond that it computes the lightning-indexer
  scores (`indexer.q_norm` LayerNorm -> `indexer.attn_q_b`, weights
  `indexer.proj / sqrt(idx_dim * idx_heads)`, `sum_h ReLU(q_h·k) * w_h`) and
  keeps the top-k keys in ascending cache order before the main MQA softmax.
- Nested blend occurs at every block after attention output and before
  `hc_attn_write` in stream 0; skipped when alpha == 0 or no nested model.
- `Cargo.toml` keeps `[profile.dev.package.ferrisres] opt-level = 3` so the
  debug binary is fast enough for gw inference; profiling is gated by
  `FERRISRES_PROFILE=1`.
