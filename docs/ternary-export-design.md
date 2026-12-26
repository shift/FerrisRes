# M1.1 — Ternary Artefact Export (design)

Status: **Designed** (no code yet). Target: `~36 MB`, loadable by `infer`.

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
by `infer` via `load_gguf_model`). Add two new GGUF tensor types:

- `FRS_TERNARY` — packed 2-bit ternary words (4 weights per byte) plus a sidecar
  scale block, stored as a single tensor blob with a documented layout, **or**
- store weights as `Q8_0`-style but with a ternary codebook (simpler, but wastes
  bits and breaks the 36 MB target).

Decision: **packed 2-bit with per-group f32 (or f16) scales**, layout identical to
`PackedTernary` (`packed: &[u32]` words, `scales: &[f32]`, `rows`, `cols`,
`group_size`). Serialise `packed` and `scales` as two GGUF tensors per linear
(`blk.N.attn_q.weight.packed`, `blk.N.attn_q.weight.scales`), with `group_size`
in metadata.

Embedding and (when not tied) LM head are **not** ternary in v1: keep them f16
to avoid quality collapse on the first/last transform. This costs ~0.5 MB and is
the single biggest quality lever.

## Loader changes (`infer`)

1. `load_gguf_model` detects `*.packed` tensors and reconstructs a
   `CpuLinear`-compatible ternary linear that dequantises on demand into the
   existing f32 matmul path (no new kernel needed for v1).
2. Config gains `ternary: bool` + `ternary_group_size: usize` metadata.
3. `is_native_gguf` / `model_format` handling unchanged.

## Export path (`export` module)

Add `export_checkpoint_ternary(checkpoint, output, group_size)`:

1. Load `FRTRAIN1` checkpoint (reuse `TrainedCheckpoint`).
2. For every trained linear (q/k/v/o, gate/up/down, experts): quantise f32
   master → `TernaryTensor::quantise` → `PackedTernary`.
3. Transpose to loader layout (same as f32 export).
4. Write embedding + head as f16.
5. Write config JSON with `ternary=true`.
6. Refuse RiRoPE / non-Full-attention / block-boundary checkpoints by name
   (same rules as f32 export).

## Validation (M1.4 gate)

- `infer` loads the artefact and runs the fixed prompt set.
- Coherence check: answers beat random-init at the same config (perplexity on a
  held-out slice).
- Round-trip: re-export → re-load → identical logits (within f32 rounding from
  dequantisation).

## Out of scope for v1

- GPU residency of ternary weights (M2).
- Device-side dequant (M2.3).
- Master-free / adapter variants (M3).

## Open questions

1. Should scales be f16 or f32? f16 halves scale bytes (~1.7 MB) but may hurt
   the 0.25 zero-fraction target. Measure both in the first run.
2. Group size 128 (matches training default) vs 64. 128 keeps the budget; 64 may
   improve quality. Default 128, expose `--ternary-group-size`.
3. Does `infer` need a `--ternary` flag, or is it auto-detected from GGUF
   metadata? Auto-detect preferred.