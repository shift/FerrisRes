# Causal conv Q/K mixer (CCA-lite)

Status: **experimental, default off, value unproven.** Added on
`feat/cca-kernel`. Owning code: `src/compute/kernels/causal_conv1d.rs`.
Related decision: FR-037 in `adr-index.md`.

## What this is

Compressed convolutional attention (CCA) replaces some attention work with a
short causal convolution over the sequence. Only the reusable first piece is
implemented here: a **causal depthwise/grouped conv1d with decode state**. It can
be applied to Q and/or K after the projection and before the per-head norm or
RoPE. There is no compressed attention, no diffusion decoding, and no draft
head in this change.

The mixer adds a local, learned channel/time interaction that attention and the
block summary do not have. Whether that helps Block AttnRes is **not
established**: no training run, no perplexity comparison, and no checkpoint
carries mixer weights yet.

## Kernel semantics

Input and output are `[seq, channels]` row-major. Kernel size is `K` (the tests
use `K = 2`). The output keeps the input length; the first `K-1` positions are
computed against zero history (no output padding):

```text
group(c)          = c / channels_per_group
in_base           = group(c) * channels_per_group

prefill:
out[t, c] = sum_{k=0..K-1} sum_j weight[c, j, k] * in[t-(K-1)+k, in_base+j]
            (in[...] is 0 when the row index is negative)

decode:
out[c]    = sum_j sum_{k<K-1} weight[c, j, k] * state[k, in_base+j]
          + sum_j            weight[c, j, K-1] * x[in_base+j]
```

* Weights are laid out `[out_channels, channels_per_group, K]`, flat index
  `c * channels_per_group * K + j * K + k`.
* `groups == 1` is a dense channel mix.
* `groups == channels` is depthwise (`channels_per_group == 1`).
* `groups` must divide both Q and K channel counts. The `K` projection is
  narrower under GQA, so a `groups` value that divides Q can still be invalid
  for K; construction fails loudly in that case.
* All bounds are checked on the host (`channels > 0`, `groups | channels`,
  `K >= 1`, weight/input/state lengths).

WGSL entry points (one pipeline each):

| pipeline | bindings | purpose |
|---|---|---|
| `conv1d_prefill_main` | input, weights, output, params | one invocation per `(t, c)` |
| `conv1d_decode_main` | state, input row, weights, output, params | one invocation per output channel |
| `conv1d_state_shift_main` | state, input row, params | shift history, append the decode row |
| `conv1d_state_tail_main` | state, input chunk, params | set history from a prefill tail |

## State / cache design

`CausalConv1d` owns exactly one state buffer of `(K-1) * channels` f32, plus its
weight buffer. Row 0 is the oldest of the `K-1` history rows.

* **Prefill**: run the full conv, then overwrite the state with the last `K-1`
  input rows. Rows before the chunk start are zero, matching the kernel's
  zero-padding rule.
* **Decode**: read the state to produce one row, then shift the state in place
  and append the new input row. The shift is a separate dispatch because a
  grouped conv reads several input channels per output channel; doing both in
  one pass would race between channels in a group.
* **Reset**: `reset_state()` / `BlockAttnResLayer::reset_conv_state()` zero the
  history. Call it whenever the KV cache is reset for a new sequence.

A `CausalConv1d` instance is single-stream, like a KV cache. Two concurrent
sequences must not share a layer instance, and state is not part of any cache
serialisation. The prefill path deliberately restarts history at the chunk
boundary (zero before it); chunked prefill that must continue history would need
a new entry point.

The host-side `CausalConv1dRef` mirrors this contract and is the oracle for the
tests. `causal_conv1d_ref`, `causal_conv1d_decode_ref`,
`causal_conv1d_state_tail_ref`, and `causal_conv1d_state_shift_ref` are the
standalone CPU functions.

## Integration flag

`BlockAttnResConfig::qk_conv_mixer: Option<Conv1dMixerConfig>` defaults to
`None` in `BlockAttnResConfig::new`, so **default model behaviour is
unchanged**. The flag is serialised with the rest of the config.

```rust
pub struct Conv1dMixerConfig {
    pub groups: usize,      // groups == channels is depthwise
    pub kernel_size: usize, // 2 in the tests
    pub apply_q: bool,
    pub apply_k: bool,
}
// Default: groups = 1, kernel_size = 2, apply_q = apply_k = true.
```

When set, a layer allocates one `CausalConv1d` per enabled projection (Q has
`attention_heads * head_dim` channels, K has `num_kv_heads * head_dim`). The conv
runs:

* prefill: after `q_proj`/`k_proj`, before the per-head Q/K RMSNorm and RoPE;
* direct decode: after `q_proj`/`k_proj`, before the per-head norm and KV write;
* legacy decode (`forward_decode_token_with_pos`): after projection, before
  RoPE.

The state advances in prefill (set tail) and in every decode path (shift). The
intra-block/batch `forward_intra_block` path used by model training is **not**
wired: the flag only affects autoregressive prefill/decode. There is no
backward pass for the mixer.

### Weights

The checkpoint loader does not know about mixer weights. A new `CausalConv1d`
starts with **identity** weights (`out[c] = in[c]` through the newest tap), so
turning the flag on without loading trained weights is numerically a no-op.
Tests use `set_weights` to install non-trivial taps. Shipping this as a quality
feature therefore requires new parameters, loader support, and training; this
change only provides the kernel, state, and structural hook.

## Ablation (proposed, not run)

Preregister before running, per FR-020:

1. Baseline: `qk_conv_mixer = None`.
2. Variant: `qk_conv_mixer = Some(Conv1dMixerConfig { groups, kernel_size: 2,
   apply_q: true, apply_k: true })`, with trained weights.
3. Also try Q-only and K-only (`apply_q`/`apply_k`) and depthwise vs grouped.
4. Compare held-out perplexity and long-context tasks with counts, not just
   percentages; retain failures.

Expected cost is small (`K * channels_per_group` MACs per channel per token),
but the benefit is unmeasured. Do not claim an improvement for Block AttnRes
until the ablation exists.

## Tests

`tests/causal_conv1d.rs`:

* CPU reference: kernel-2 causality/zero padding, grouped no-cross-group leak,
  prefill-then-decode parity, short-chunk state semantics.
* WGSL vs CPU for grouped and depthwise prefill (`K = 2`).
* Token-by-token decode vs full prefill, with the state compared after every
  step (`K = 2` grouped, and `K = 3` grouped across a short prefill chunk).
* Fresh-state decode at the sequence boundary (no out-of-bounds history).
* Identity weights are a no-op.
* Integration: flag defaults off; identity mixer with the same weights matches
  the flag-off layer; flag-on prefill leaves a non-zero history and decode
  advances it; invalid group counts are rejected.

Kernel-local CPU unit tests live in
`src/compute/kernels/causal_conv1d.rs` (`cargo test --lib causal_conv1d`).

Commands used on the GPU host:

```text
nix develop --command cargo test --test causal_conv1d          # 14 passed
nix develop --command cargo test --lib causal_conv1d          # 5 passed
nix develop --command cargo test --lib kv_cache               # 28 passed
nix develop --command cargo test --test kernel_tests \
  test_moe_block_attn_res_layer_construction                   # 1 passed
nix develop --command cargo test --test integration_test \
  test_block_attn_res_forward -- --ignored                    # 2 passed
```

## Deferred

* Trained mixer weights, checkpoint format, and loader support.
* Backward pass / training path (intra-block batch forward is not wired).
* Chunked-prefill history continuation.
* Serialisation/reset coupling of conv state to the KV cache lifecycle in the
  generator.
* The compressed-attention half of CCA, diffusion decoding, and any draft head.
