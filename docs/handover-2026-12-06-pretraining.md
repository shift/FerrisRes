# Handover: pre-training features added 2026-12-06

Status: **handover, 2026-12-06.** Two opt-in, pre-training-time features are
landed on `main` (`8126ccf`). Both are **default-off**: if you pass neither
flag, training is bit-identical to before. Both must be enabled on a **fresh
run** — neither can be added to a finished checkpoint.

This document is for whoever runs the training. For the general procedure see
`training-runbook.md`; for the reasoning behind each feature see
`paper-adoption.md` and `numerics.md`.

---

## What landed

| Feature | Paper | Flag(s) | Why it must be in at pre-training time |
|---|---|---|---|
| **RiRoPE** — native position reindexing | [2611.37952](https://arxiv.org/abs/2611.37952) | `--rirope-block-size`, `--rirope-anchor-stride` | The model must *learn* the reindexed phase geometry. Reindexing an absolutely-trained model at inference costs up to **21.2 RULER points at 256K**. |
| **MTP / DMTP** — native multi-token-prediction head | [2611.37561](https://arxiv.org/abs/2611.37561) | `--mtp-loss-weight` | The auxiliary head trains *alongside* the target model from step 1. Bolted onto a finished checkpoint it is untrained, and inference-time speculation over it degrades acceptance. |

Commits on `main`: `131e5d2` (RiRoPE core), `34ca60f` (RiRoPE CLI), `83632ac`
(RiRoPE GPU refusal), `eac4203` (MTP module), `9a78494` (MTP GPU refusal),
`dc1b4e4` (docs), `defc6ef` (merge), `8126ccf` (spelling fix `rorope` →
`rirope`).

---

## How to enable

Both are plain `train` subcommand flags; nothing else changes.

```
# RiRoPE: block-local position reindexing (block size 8, contiguous tiling)
ferrisres train --device cpu --precision f32 \
    --rirope-block-size 8 ...rest of your run config...

# MTP: auxiliary head at weight 0.5 (requires --precision f32)
ferrisres train --device cpu --precision f32 \
    --mtp-loss-weight 0.5 ...rest of your run config...
```

- `--rirope-block-size <N>` — block size for block-local reindexing. Each
  query's selected tokens get consecutive positions within their block.
- `--rirope-anchor-stride <N>` — optional; tiles blocks with a stride. When
  unset, blocks tile contiguously.
- `--mtp-loss-weight <W>` — weight of the auxiliary MTP cross-entropy relative
  to the main LM loss. Test runs use `0.5`; treat that as a sanity reference,
  not a recommendation.

---

## Hard constraints (the run will refuse, by name, before doing work)

| You ask for | Constraint | Refusal text (contains) |
|---|---|---|
| `--rirope-block-size` + `--resume` | Fresh runs only | `--rirope-block-size cannot be combined with --resume` |
| `--mtp-loss-weight` + `--resume` | Fresh runs only | `--mtp-loss-weight cannot be combined with --resume` |
| `--mtp-loss-weight` without `--precision f32` | F32 only | `--mtp-loss-weight currently requires --precision f32` |

The refusals are deliberate: they fire **before** a device is touched or a
checkpoint is written, so a mis-set flag can never silently drop the feature or
leave a half-written checkpoint.

**Both features run on the GPU** (`--device gpu`, the Kaggle T4 target):
RiRoPE landed with reindexed-position rope kernels and a block-local
attention mask (parity gate `rirope_model_matches_cpu_forward_backward_and_step`),
and MTP landed with `Concat`/scaled-`Loss` kernels in the wgpu graph
(parity gate `mtp_model_matches_cpu_forward_backward_and_step`). The earlier
"use `--device cpu` until the GPU kernels land" restriction is lifted.

---

## Verifying a run is healthy

- **Loss must fall.** Every end-to-end test asserts `final_loss < initial_loss`.
  If a run's loss does not decrease, stop and investigate — do not trust the
  checkpoint.
- **MTP parameter count.** With `--mtp-loss-weight`, the reported parameter
  count grows by `2h + 2h·h` (norm + projection). The test
  `train_loop_with_mtp_reduces_loss` asserts this; a count that did not grow
  means the head was not attached.
- **Bit-identity when off.** With neither flag, the model, gradients, and loss
  are exactly the pre-change path. If you see any difference, something is
  wrong — report it.

---

## After training: MTP gives you speculative decoding

The MTP head is not just a training auxiliary. At inference,
`F32Model::propose_mtp_token` uses the trained head to propose the next token,
enabling speculative decoding against the main head. This only pays off if the
head was **trained** (hence the fresh-run requirement). Acceptance over an
untrained head is poor — do not enable speculation on a checkpoint that never
ran with `--mtp-loss-weight`.

---

## What is *not* in this handover

- **GRPO / RLHF.** There is no reward-model, judge, or GRPO code in
  `src/training/`. A design sketch is in `asyncgrpo-design.md`; it is gated
  behind a clean SFT run, an eval command, and a reward interface. Not now.
- **GPU training path.** Both features are CPU-only until kernels land (see the
  refusal table). The GPU path refuses by name rather than silently ignoring.
- **Resume.** Neither feature survives `--resume`. If you must resume, you are
  resuming a run that did *not* use the feature.
- **Cross-Head Cyclic Rings, SToST, Prefix-LM.** Assessed, not implemented.
  See `paper-adoption.md` for the tiering.

---

## Test status at handover

All green on `main` (`8126ccf`):

| Suite | Result |
|---|---|
| `cargo test --lib` | **1838 passed, 0 failed** |
| `tests/train_learns.rs` | 10 passed (incl. RiRoPE + MTP end-to-end, resume refusals) |
| `tests/gpu_hybrid_refusal.rs` | 5 passed (incl. GPU refusal by name for both) |
| `tests/export_round_trip.rs` | 5 passed |

Gradient correctness for both features is covered by finite-difference checks
(`gradient_check_rirope_block_local`, `gradient_check_rirope_sliding_window`,
`gradient_check_mtp`) at abs/rel tol 1e-2.

---

## Questions / where to look

- `docs/paper-adoption.md` — why each paper was adopted, deferred, or dropped.
- `docs/numerics.md` — numerical conventions (RMSNorm eps, matmul layout,
  gradient scatters).
- `docs/asyncgrpo-design.md` — the deferred GRPO design.
- `docs/training-runbook.md` — the general run procedure.
- Research repo: `~/code/harness-and-model-research` (assessments + the
  `arxiv_papers.py` triage tool).