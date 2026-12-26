# M1.2 — Training State Shrink (design)

Status: **Designed** (no code yet). Target: checkpoint ~250 MB instead of 1.51 GB.

## Goal

Shrink the `FRTRAIN1` checkpoint so a full training state fits in ~250 MB:

- latent master weights in **bf16** instead of f32,
- Adam moments (m, v) in **8-bit** (blockwise quantised),
- keep the existing f32 path as the reference / fallback.

## Why it matters

M1.3 trains 20 284 steps across the 9 h Kaggle session limit. At 1.51 GB per
checkpoint, resume + upload dominates wall clock and exceeds Kaggle output limits.
250 MB makes resume cheap and keeps the run inside the session.

## Size budget (111M Small)

| component | current (f32) | target |
|---|---|---|
| master weights (111M × 4 B) | 444 MB | 222 MB (bf16) |
| Adam m (111M × 4 B) | 444 MB | 111 MB (8-bit) |
| Adam v (111M × 4 B) | 444 MB | 111 MB (8-bit) |
| metadata + config | ~1 MB | ~1 MB |
| **total** | **~1.33 GB** (1.51 GB w/ moments buffers) | **~445 MB** |

Hmm — that is above 250 MB. To hit 250 MB, the latent must be bf16 (222 MB) and
Adam state must be dropped on checkpoint (resume re-initialises moments) OR
moments stored at 4-bit. Decision: **option A** — keep moments at 8-bit and
accept ~445 MB for v1; revisit 4-bit (option B) only if Kaggle output limits
bind. Update target to ~450 MB unless evidence says otherwise.

## Format changes

Bump `CHECKPOINT_VERSION` 8 → 9. New header fields:

- `latent_dtype: u8` — 0 = f32 (v8, default), 1 = bf16.
- `adam_dtype: u8` — 0 = f32 (v8), 1 = 8-bit blockwise.
- `block_size: u32` — for 8-bit Adam quantisation (default 256).

Tensor storage:

- master weights stored as bf16 bytes when `latent_dtype == 1`.
- Adam m/v stored as i8 with per-block f32 scale when `adam_dtype == 1`.

## Backward compat

- v8 (f32) checkpoints load into the f32 path unchanged.
- v9 bf16/8-bit load into f32 masters by up-casting on read; training continues
  in f32 (the shrink is a storage format, not a compute format).
- Resume detects dtype from header and converts.

## Training-loop changes

- `checkpoint::write` chooses storage dtype from `--checkpoint-precision` (new
  flag: `f32` default, `bf16`).
- `--adam-dtype` (new flag: `f32` default, `int8`).
- Resume converts on load; moment re-init if Adam state absent.

## Validation (M1.4 gate)

- Checkpoint resumes to the same loss (within f32 rounding from bf16 round-trip).
- Size measured on disk for the 111M Small checkpoint.

## Open questions

1. Does bf16 round-trip cost > 1e-3 on loss? Measure in the first run.
2. 8-bit Adam: blockwise vs per-tensor scale. Blockwise (256) is safer; measure.
3. Should moments be stored at all, or re-initialised on resume? Re-init loses
   Adam state but halves size again. Default: store 8-bit.