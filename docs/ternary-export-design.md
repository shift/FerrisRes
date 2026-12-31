# M1.1 — Ternary Artefact Export (design)

Status: **Implemented** — PR #264 added `export_checkpoint_ternary` + `GgmlType::Ternary`;
PR #268 proved the artefact is loadable by the inference path (`load_gguf_model` emits
finite, correlated logits; test `ternary_export_round_trips_and_loads`). Target: `~36 MB`.

## Goal

Produce an inference-ready artefact from an `FRTRAIN1` checkpoint that:

- contains **ternary weights + per-group scales + embedding + LM head**,
- contains **no f32 latent master** (that is the whole point of the ~36 MB size),
- is **loadable by `infer`** (CPU path at minimum; GPU residency optional),
- round-trips through `infer` and answers the fixed prompt set coherently (M1.4 gate).

## Why it is impossible today

`export_gguf` refuses ternary checkpoints (`ternary_not_supported`) and `export.rs`
writes f32 safetensors. The only ternary-aware code is the *training* packed path
(`ternary::TernaryTensor`, `PackedTernary`), which is a training-time shipping
precision, not a serialisable artefact. There is no on-disk ternary format and no
loader for one.

## Size budget (111M Small, tied head)

| component | bytes |
|---|---|
| ternary weights (111M × 2 bits) | ~27.8 MB |
| group scales (111M / 128 × 4 B) | ~3.5 MB |
| embedding table (if not tied) / head (tied → 0) | 0 (tied) |
| config + tokenizer metadata | ~0.2 MB |
| **total** | **~31.5 MB** (target ~36 MB with margin) |

## Format choice

Reuse the existing **GGUF** container (already parsed by `model::gguf` and loaded
by `infer` via `load_gguf_model`). Add **one** new GGUF tensor type:

- `GgmlType::Ternary = 31` (canonical name `TQ1_0`) — a single tensor blob per
  linear holding, for each 128-element group, an f32 scale followed by 32 packed
  bytes (128 two-bit codes, 4 per byte, LSB-first). That is 36 bytes per 128
  elements, i.e. ~2.25 bits/weight including the scale.

This is a deliberate deviation from the earlier two-tensor sketch
(`.packed` + `.scales`): one tensor per linear is simpler, keeps the scale and
codes adjacent (better locality on load), and lands the same size budget. The
on-disk layout is `f32 scale | 32 code bytes` repeated per group; the trailing
partial group is zero-padded by the writer and truncated by the reader.

Scale rule: `α = mean(|w|) / sqrt(2/π)` per group — the **same AbsMean rule
`CpuLinear::from_weight` uses at training time** — so a model loaded from the
artefact reproduces the training-time ternary weights. (An earlier draft used
`mean(|w|)`, which desynchronised the codes from the training-time quantiser and
cost ~0.15 of logit cosine; fixed in PR #268.)

Embedding and (when not tied) LM head **are** ternary: under `--quant ternary`
every 2-D tensor is ternarised. f16 embeddings at vocab 32768 would cost ~50 MB
and blow the ~36 MB budget, so ternary (2-bit) is the only way to hit the target.
1-D tensors (norms, scalars) stay f32.

## Loader changes (`infer`)

1. `load_gguf_model` dequantises `GgmlType::Ternary` tensors to f32 (per-group
   scale × code) and feeds the existing `CpuLinear::from_weight` path — no new
   kernel needed for v1. `load_tensor` already derives the byte size from
   `block_size()`/`bytes_per_block()`, so no reader-side size logic changed.
2. Config metadata `ferrisres.ternary` (Bool) + `ferrisres.ternary_group_size`
   (U64) mark the file; `general.file_type = 31`.
3. `is_native_gguf` / `model_format` handling unchanged.

Known limitation: `CpuLinear` stores one scale per tensor while the format stores
one per 128-element group, so loading round-trips through f32 and re-quantises,
rescaling each tensor by its own non-zero-code fraction (`p / sqrt(2/π)`). On the
3-step tiny model this leaves loaded-vs-reference logit cosine at ~0.77. Closing
the gap needs the loader to consume the codes/scales directly
(`CpuLinear::from_ternary`); tracked separately. The `looped_not_supported` /
`moe_not_supported` / `eps_not_representable` guards in `load_gguf_model` still
refuse visits>1 / experts>1 artefacts, so the looped-MoE 111M model is not yet
loadable by `infer`.

## Export path (`export` module)

Add `export_checkpoint_ternary(checkpoint_path, output_prefix, tokenizer)`
(alongside, not replacing, `export_checkpoint_gguf`, whose f32/f16/q8_0 paths and
`ternary_not_supported` refusal are left intact):

1. Load the `FRTRAIN1` checkpoint and map tensors to GGUF names (same mapping as
   the f32 export: `embed_tokens`→`token_embd.weight`, `lm_head`→`output.weight`,
   `layers.N.<suffix>`→`blk.N.<gguf_suffix>`).
2. Quantise every 2-D tensor (q/k/v/o, gate/up/down, experts, embedding, head)
   with the AbsMean rule into the `GgmlType::Ternary` blob; 1-D tensors stay f32.
3. Transpose to loader layout (same as f32 export).
4. Write `ferrisres.ternary` + `ferrisres.ternary_group_size` metadata.

Note: `export_checkpoint_ternary` deliberately does **not** call
`validate_gguf_checkpoint` (which would refuse ternary/looped/MoE checkpoints);
the validation that remains is the per-tensor shape/unmapped checks in
`build_export_tensors`.

## Validation (M1.4 gate)

- `infer` loads the artefact and runs the fixed prompt set.
- Coherence check: answers beat random-init at the same config (perplexity on a
  held-out slice).
- Round-trip: re-export → re-load → identical logits (within f32 rounding from
  dequantisation).

### Result on the final step-17523 checkpoint (2026-12-31)

Ternary GGUF export, size, load, and held-out perplexity beat random-init; the
fixed prompts do **not** answer coherently. See
[`frs-s-downstream-gates.md`](frs-s-downstream-gates.md) for the measured
numbers, artefact hashes, and outputs. The M1.4 coherence sub-gate remains open.

## Out of scope for v1

- GPU residency of ternary weights (M2).
- Device-side dequant (M2.3).
- Master-free / adapter variants (M3).

## Resolved questions

1. **Scale dtype**: f32 (4 bytes per 128-element group). f16 would save ~1.7 MB
   but the f32 scale is cheap and avoids a second dequant path; kept f32.
2. **Group size**: `quantize_ternary` accepts 64 or 128; the on-disk GGUF format
   is fixed at 128 (`block_size() == 128`, 36 bytes/block). Group 64 is an
   in-memory-only alternative (pack size 20 bytes/64 elements), not a file format.
3. **`infer` flag**: none needed — the loader auto-detects ternary from
   `GgmlType::Ternary` tensors (and the `ferrisres.ternary` metadata is
   informational). `--quant ternary` is an *export*-side flag only.