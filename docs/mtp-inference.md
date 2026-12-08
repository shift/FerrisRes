# Native MTP speculative decoding

FerrisRes trains a native multi-token-prediction (MTP) head with
`train --mtp-loss-weight <w>` (DMTP, FRTRAIN1 v6). This document describes how
that already-trained head is used at inference. No retraining or new weights
are required: `export` now carries `mtp.norm` / `mtp.proj` into the inference
safetensors checkpoint, and `infer --mtp` drafts with them.

## What the head is

At position `t` the head consumes `concat(h_t, emb(x_{t+1}))`, where `h_t` is
the **post-final-norm** hidden state, RMSNorms the `2h` vector, projects it to
`h`, and applies the same tied/detached LM head as the main model. It predicts
`x_{t+2}`. `CpuBlockAttnResModel::mtp_step()` implements exactly the training
function, and `propose_mtp_token()` in `F32Model` is the reference.

A single-module head is trained for one step. Chaining its projected hidden as
the next step's `h` (to draft K>1 tokens) is a cheap approximation: only the
first draft is the trained function. The main model still verifies every
draft, so correctness is unaffected; only acceptance falls off with K.

## Speculative loop

`infer --mtp --mtp-draft-tokens K` selects the MTP path in
`CpuTokenGenerator::generate_mtp`:

1. Prefill the prompt and sample `x0` from the last position.
2. Draft `d0..d_{K-1}` with MTP, starting from `(h_last, x0)`.
3. Run **one batched main-model forward** over `[x0, d0, .., d_{K-1}]`,
   appending K+1 positions to the KV cache. Each layer's attention sees the
   whole draft block in one causal pass; absolute RoPE offsets start at the
   current cache length.
4. Verify the longest matching prefix:
   * greedy (`temperature == 0`): `d_j` is accepted iff the main model's
     processed argmax at that position equals `d_j`;
   * sampling: standard speculative rejection. The draft token is accepted
     with probability `min(1, p(d)/q(d))`; on rejection the replacement is
     sampled from `normalise(max(0, p - q))`, and after a fully accepted block
     one bonus token is sampled from the main distribution `p`. This preserves
     the target distribution.
5. Roll the KV cache back to `base + 1 + accepted` positions
   (`CpuModelKVCache::truncate_all`), dropping every rejected draft. The
   replacement/bonus token was never forwarded, so it stays pending.
6. Commit the accepted drafts plus the main-model token and repeat.

For temperature 0 the output is exactly the standard greedy stream, including
penalties: verification runs the same `LogitProcessor` with the same history at
each position. Without `--mtp`, the decode loop is unchanged and byte-identical
to the previous release.

Sampling with `top_k`/`top_p`/repetition/frequency/presence penalties currently
falls back to the standard loop with a `mtp_sampling_fallback` warning.
Speculative rejection is only defined against the unfiltered temperature
distribution; falling back avoids verifying against a different rule.

## CLI and metrics

```
infer --model-path model.safetensors --mtp --mtp-draft-tokens 4 ...
serve --mtp ...    # accepted, refused at startup: see limitations
```

If the checkpoint has no MTP tensors, both `infer` and `serve` refuse by name
(`no MTP head`); they never silently decode without speculation.

On completion the generator logs `mtp_decode_complete` / `mtp_decode_stats`:

* `draft_tokens` — K;
* `rounds` — speculative rounds;
* `proposed` / `accepted` and `acceptance_rate`;
* `tokens_per_step` — committed tokens per main-model forward
  (`1.0` is the standard rate);
* `decode_tokens_per_sec` — committed tokens divided by decode wall time.

Library users can read `CpuTokenGenerator::mtp_stats()`.

## KV rollback

* `CpuLayerKVCache::truncate` / `CpuModelKVCache::truncate_all` drop the tail
  and keep the accepted prefix.
* `CachedKv::truncate` is implemented for exact `dense`/`basic` and lossy
  `turboquant` (tail truncation, not eviction); `recurrent` refuses because its
  summaries cannot be rewound exactly.

## Limitations / remaining gaps

* **Serve path.** `serve` loads HuggingFace/GGUF models through `ModelTeacher`,
  which has no MTP head. `serve --mtp` therefore fails loudly at startup rather
  than pretending. Wiring the native checkpoint/MTP path into the server is a
  follow-up.
* **Qwen4 `nextn`.** Qwen4 MTP tensors are mapped but not wired into this head;
  `--mtp` is for FerrisRes-native FRTRAIN1 exports only.
* **Checkpoint shapes.** The MTP path refuses checkpoints with block boundaries
  (inter-block summary rollback is not implemented) and shared-KV checkpoints.
  The f32 trainer export is a plain per-visit transformer, so the 111M gate
  checkpoint is in scope. Looped (`visits > 1`) plain checkpoints are supported.
* **Sampling knobs.** Only greedy and plain temperature sampling use
  speculation; other samplers fall back as described above.

## Validation on this host

The 111M Kaggle gate checkpoint was not present locally. A small 103k-parameter
overfit f32 checkpoint was trained locally with `--mtp-loss-weight 0.5`,
exported to safetensors, and decoded with both modes:

* Greedy output is byte-identical (`sha256` match) between standard decode and
  `--mtp --mtp-draft-tokens 4` on the same prompt.
* On the 2-layer synthetic model, K=4 accepted 20/176 drafts (11.4%), emitted
  1.43 tokens per main forward, and decoded **slower** than standard
  (roughly 145 vs 385 tok/s wall-clock for 256 tokens). This is expected: the
  model is tiny, the debug build is dominated by per-step overhead, and an
  overfit synthetic MTP head is not representative. A meaningful speedup
  requires the real 111M MTP checkpoint on a release build.
