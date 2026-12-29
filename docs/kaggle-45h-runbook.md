# 45-hour Kaggle runbook

**Live status and dataset registry: `docs/45h-campaign-status.md`.** This page is
the contract; the status page records the current commit, numbers and jobs.

Status: **operating contract, updated 2026-12-29.** This document is the
contract for spending ~45 GPU-hours across ~4 sessions on two T4s, and it
separates what is **verified** from what is **prepared but unverified**. Live
numbers and session history are in `docs/45h-campaign-status.md`.

Do not start the campaign until the pre-flight in *§4* passes on the pinned
commit. A session that cannot resume is worse than no session.

## 1. What the run is

- Model: `frs-s`, 111M parameters, f32, `--visits 2 --experts 2`, tied
  embeddings, MTP loss 0.5, full causal attention (no RiRoPE), seq 4096,
  batch 1.
- Data: the prebuilt `sectionme/ferrisres-common-pile-packed` u16 shard plus the
  agentic-procedure slice (10% mix), assembled with `frs-tokenizer-32k` 0.2.0;
  the kernel falls back to re-tokenizing `sectionme/ferrisres-pile-60k` only if
  the packed shard is not attached.
- Kernel: `scripts/kaggle/frs_45h_campaign/train_frs_s_pretrain.py`
  (`sectionme/ferrisres-frs-s-45h-full-attention-campaign`). The legacy
  `scripts/kaggle/frs_s_45h` kernel is obsolete and lacks the credentials
  dataset, so it cannot upload or resume checkpoints.
- Checkpoint lineage: FRTRAIN1 **v6+** (v6 stores MTP/RiRoPE; the current
  full-attention run stores MTP and no RiRoPE; v7+ appends `world_size` for
  local-SGD resume). A checkpoint that does not carry the expected features is
  refused for resume rather than silently downgraded.

## 2. Prerequisites (must all be true before session 1)

0. **Create the kernel as a new version of an existing slug.** This account
   cannot create new kernel slugs from the CLI: a new id returns `409 Conflict`
   on `SaveKernel` and `403 Forbidden` on `GetKernelSessionStatus`. Pushing a
   new *version* of an existing, owned slug works (measured 2026-12-11:
   `sectionme/ferrisres-clean-ab-t4` accepted version 3). Keep the existing
   `id` and `title` in `kernel-metadata.json` and replace `code_file`.
1. A commit **on `main`** that contains the correctness fixes below and has been
   verified. Record its 40-hex hash; it is `FERRISRES_COMMIT` for every session.
2. The fixes that must be in that commit:
   - **RiRoPE export contract** (PR #135): export refuses an unrepresentable
     attention spec unless `--allow-attention-mismatch` is passed. This does not
     affect training, but it stops the export path from lying about samples.
   - **British English default persona**: inference-only, no training impact.
   - Anything else merged is allowed only after `frs/verify` records a pass on
     that exact hash.
3. The checkpoint dataset `sectionme/ferrisres-frs-s-pretrain-fullattn-ckpt`
   exists and is attached to the kernel. The kernel reads any
   `/kaggle/input/**/frs-s-pretrain*.ckpt` and uploads to its owned dataset.
4. The private credentials dataset `sectionme/ferrisres-kaggle-credentials` is
   attached to the kernel. Kaggle Secrets are unreachable from this account's
   kernels; the kernel reads `/kaggle/input/**/kaggle.json` and writes
   `~/.kaggle/kaggle.json` so periodic uploads and `datasets version` work.
   Without credentials the run still trains but logs that a later session
   cannot resume; that is a single session, not a campaign.
5. `TOTAL_BUDGET_SEC` stays at **11 h** (one session is 12 h).

## 3. Performance expectations (verified vs. not)

| quantity | value | evidence |
|---|---:|---|
| **full causal attention, seq 4096, 1 rank** | **27.42 s / 149.4 tok/s** (fixed #141) | measured on a T4, `19f3723` |
| **full causal attention, two ranks** | **27.60 s / 296.9 tok/s** (**1.99×**) | measured, `/dev/shm`, `19f3723` |
| activation-grad allocation fix (#141) | 1.863× on BlockLocal; ~10% on full attention | measured |
| forward wall / kernels (full attention) | 4.64 s / 5.0 s kernels | measured control |
| backward wall / kernels (full attention) | ~19.3 s / ~19.3 s kernels | `attention_bwd_a` 10.8 s dominates |
| **checkpoint write, 1.3 GB** | **~10.6 s** | measured (selftest2 log) |
| **validation, 32 windows seq 4096** | **~140–150 s** | measured (selftest2 log) |
| 2-rank, seq 2048 (BlockLocal, pre-fix) | 224 tok/s no-exchange, 86 tok/s exchange step | measured on two T4s |
| 2-rank, full attention seq 4096 | **296.9 tok/s, 1.99× single** | measured, `19f3723` |
| host-sync fix | **measured and rejected** — 18% slower and loss mismatch | `docs/research/host-sync-readback-ab-2026-12-11.md` |

**This run uses full causal attention at 4096, not RiRoPE BlockLocal 8.** The
model is the agentic-loop orchestrator and must read the whole window; the
earlier 12.6 s step was cheap only because each query saw its own 8-token
block. That cost a 2.35× step increase, and the 5M-token BlockLocal checkpoint
**cannot be resumed** into this run (the kernel refuses a RiRoPE checkpoint for
a full-attention run). Session 1 starts at step 0.

Two costs are easy to get wrong:

- `--checkpoint-every 1` writes 1.3 GB every step (~10.6 s); the campaign uses
  `CHECKPOINT_EVERY=33`.
- Validation every 50 steps is ~3 s/step amortised; the campaign uses
  `VAL_EVERY=90` with `VAL_WINDOWS=16`.

So the planning rate under full attention is **~130 tok/s**, not 324.

Consequences, stated plainly:

- **Two ranks work and scale 1.99×** at full attention seq 4096. Use them.
- At 296.9 tok/s for 45 h ≈ **48M tokens before overhead**; budget **~42M**
  after checkpoint/validation/upload. Single rank is ~21M.
- 45 h cannot reach the ~2B-token Chinchilla budget. This campaign produces a
  **~42M-token procedure-aware base**, not a finished orchestrator.
- The 99.6M-token Common Pile shard and the procedure data are more than enough
  for one epoch at this size.
- Two ranks must be measured at **full attention seq 4096** before the campaign;
  the 2048 BlockLocal gate does not cover this shape.
- 45 h cannot reach the ~2B-token Chinchilla budget. This campaign produces a
  **~20–40M-token procedure-aware base**, not a finished orchestrator.
- The 82M-token corpus is more than enough for one epoch at this size.

## 4. Pre-flight (must pass)

### 4.1 Local, CPU, no quota

Run inside the flake, with a private target dir to avoid the shared lock:

```bash
cd <worktree>
CARGO_TARGET_DIR=/tmp/opencode/target-45h nix develop --command bash -c '
  cargo fmt --all -- --check &&
  cargo test --lib &&
  cargo test --test export_round_trip --test export_rirope_contract &&
  cargo test --test multi_gpu_train -- --ignored --nocapture
'
```

- `multi_gpu_train` runs on software adapters with `FERRISRES_ALLOW_SOFTWARE=1`;
  it proves the launcher, the exchange and the world-size-1 refusal without a T4.
- Then, by hand, run the two-rank path with the exchange on `/dev/shm`:

```bash
FERRISRES_ALLOW_SOFTWARE=1 ferrisres workers --world-size 2 --allow-software \
  -- ferrisres train ... --average-every 5 --exchange-dir /dev/shm/frs-exchange
```

Require: both workers `success: true`, a rank-0 checkpoint, and
`local-SGD averaged weights` in the output.

### 4.2 Kaggle, one session, cheap

Run `scripts/kaggle/frs_45h_preflight/` once the account is free (one kernel at a
time). It must print a summary with:

| check | pass condition |
|---|---|
| build | release build succeeds |
| parity | `gpu_train_parity` 5/5 |
| single rank, seq 4096 | finite loss, step time recorded |
| two ranks, seq 4096, `/dev/shm` | both ranks succeed; tokens/s recorded |
| resume | second run reports `resumed at step N`; header still v6 with MTP+RiRoPE |
| world-size-1 refusal | resuming the two-rank checkpoint as one rank is refused |
| export | RiRoPE checkpoint is refused unless `--allow-attention-mismatch` |

If two-rank at 4096 fails or is slower, set `LOCAL_SGD_WORLD=1` and run one rank.

## 5. Session procedure

1. Kernel settings: `FERRISRES_COMMIT=<pinned hash>`, `LOCAL_SGD_WORLD=2|1`
   (leave unset to adopt a v7+ checkpoint's recorded world size),
   `TOTAL_BUDGET_SEC=39600`, `UPLOAD_EVERY_SEC=3600`, `CHECKPOINT_EVERY=33`,
   `EXCHANGE_TIMEOUT_SEC=1800`, `VAL_EVERY=90`, `VAL_WINDOWS=16`,
   `FIXED_BATCH_SIZE=1`, `AVERAGE_EVERY=100`, `MIN_RESUME_STEP=75`,
   `FERRISRES_ATTN_TILED=1`. 33 does not divide the 100-step exchange, so a
   checkpoint never shares the step that averages weights; 1800 s covers
   rank-0-only work (validation and any inline upload) and keeps the barrier
   bounded. Periodic uploads are staged and run in the background by default;
   `BACKGROUND_UPLOAD=0` restores inline uploads.
2. Attach `ferrisres-common-pile-packed`, `ferrisres-agentic-procedure`, the
   checkpoint dataset, and `ferrisres-kaggle-credentials`. The kernel discovers
   the newest `frs-s-pretrain*.ckpt` under `/kaggle/input`.
3. Start. The kernel stops itself at 11 h, waits for the next checkpoint, uploads,
   and writes `frs-s-pretrain-summary.json`.
4. Record from the summary: `resumed_from`, `stop_reason`, `tokens_per_s`,
   `checkpoint_header.step`, `checkpoint_upload.ok`, and the `wall_timers`
   split (setup, build, dataload, training, validation, checkpoint, exchange,
   upload, other) so the next session measures overhead instead of subtracting.
5. Do not start session N+1 until session N's dataset version is readable and its
   `checkpoint_header.step` is greater than the previous session's.

The periodic upload runs every `UPLOAD_EVERY_SEC` (default 1 h) at a
checkpoint boundary. A crashed session therefore loses at most about one upload
interval (plus unfinalized steps), not 11 h.

### 5.1 One checkpoint dataset per kernel

Each kernel publishes to a dataset it owns. A kernel must never publish to
another kernel's checkpoint dataset.

| kernel | `CKPT_DATASET_SLUG` default |
|---|---|
| campaign (`frs_45h_campaign`) | `sectionme/ferrisres-frs-s-pretrain-fullattn-ckpt` |
| validation (`frs_45h_campaign_validate`) | `sectionme/ferrisres-frs-s-pretrain-fullattn-validation-ckpt` |
| exchange smoke (`frs_45h_exchange_smoke`) | `sectionme/ferrisres-frs-s-pretrain-fullattn-smoke-ckpt` |

The reason is retention. Every publish passes `--delete-old-versions`, so it
keeps only the newest version of *that slug*. On 2026-12-13 the exchange smoke
inherited the campaign's slug, published a step-15 checkpoint there, and Kaggle
deleted the campaign's step-75 version; the campaign could not resume and had to
restart from step 0. One owner per slug makes `--delete-old-versions` delete
only that kernel's own previous version, which is the intended bounded
behaviour; the flag stays.

Each kernel prints its resolved owner before training:

```
ckpt dataset: sectionme/ferrisres-frs-s-pretrain-fullattn-smoke-ckpt (kernel=smoke)
```

The campaign refuses to start (exit 2) if `KAGGLE_CKPT_DATASET` resolves to a
slug ending in `-smoke-ckpt` or `-validation-ckpt`; the validation and smoke
kernels likewise refuse the campaign's slug. A copied environment variable is
therefore a startup failure, not a publish.

The campaign slug exists; if a validation or smoke slug is absent, the first
publish tries `datasets version` and on failure runs `datasets create`. Kaggle
rejects a create for an existing slug, so the fallback cannot overwrite another
dataset.

Before session N+1, download the newest version of the campaign's dataset and
check `checkpoint_header.step` is the step the session expected. A version that
is readable but from the wrong owner or step is not a resume point.

## 6. Resume contract

- `--resume` is passed with the discovered checkpoint, and the MTP/RiRoPE flags
  are **omitted** so the trainer inherits the stored spec.
- The kernel fails the session if a resumed run does not preserve the v6
  feature contract (`v6_features_preserved`); for this full-attention run that
  means MTP present and no RiRoPE.
- The kernel fails if the checkpoint is pre-v6, lacks a feature, or carries a
  RiRoPE spec for this full-attention run; it does not start fresh over a good
  lineage by accident.
- A world-size-2 checkpoint is refused by world-size 1 (measured behaviour).
  The kernel reads `world_size` from the checkpoint and, when
  `LOCAL_SGD_WORLD` is unset, resumes with the recorded world size so a
  two-rank session does not fail after the build/probe. An explicit
  `LOCAL_SGD_WORLD` that disagrees with the checkpoint is refused before the
  build with the required value in the message.

## 7. Hard stop rules

- **Quota**: 45 h total. Track `wall_clock_seconds` per session; stop when the
  sum reaches 45 h. Do not start a session that cannot finish its 11 h budget.
- **Divergence**: if `loss_last` is not below `train.loss_first`, or any loss is
  non-finite, stop the campaign and keep the last good checkpoint.
- **Upload failure for two consecutive sessions**: stop; a campaign that cannot
  persist is a single session in disguise.
- **Account contention**: if Kaggle returns 403/409 or the account is already
  running a kernel, stop; do not push a second kernel.
- **Disk**: `/kaggle/working` is ~20 GB. The checkpoint is ~1.3 GB; the packed
  shards and dataset copy must fit. If a session fails on space, stop and reduce
  retained files, do not delete a live checkpoint.

## 7.1 Training stability (known gaps, read before the run)

- **Gradient clipping is dead config on the GPU path.** `gradient_clip_norm`
  exists in `TrainingConfig` but the GPU step calls
  `step_accumulated(lr, batch)` without a norm or clip. The safety net in force
  is `ensure_step_finite`: a non-finite loss or layer statistic stops the step
  before the optimizer moves parameters and keeps the last good checkpoint.
  Do not claim clipping.
- **No weight decay** (plain Adam, not AdamW).
- **Local SGD resets Adam's moments after every average.** At
  `--average-every 25` that is a frequent wipe; the 45h kernel uses **100** to
  amortise it. This is unmeasured for convergence. If the two-rank loss curve
  is unstable, drop to 25; if it is stable, keep 100.
- A single rank avoids the Adam-reset question entirely. Pick two ranks only if
  the pre-flight shows a real tokens/s gain at seq 4096.

## 8. After the campaign

1. Export with the RiRoPE contract: `export` will refuse unless
   `--allow-attention-mismatch` is passed; pass it only for a diagnostic model.
   Block-local decode is still not implemented, so a RiRoPE-trained checkpoint
   cannot be faithfully served yet.
2. Record held-out CE/perplexity with the exact training forward; `eval-results`
   only stores a score and does not run a benchmark.
3. Do not fine-tune before the base is at least ~100M tokens and the RiRoPE
   serving contract exists.

## 9. What is *not* verified

The original open items — two-rank seq 4096 throughput, periodic upload,
session-to-session resume from a mid-run upload, and the v7 `world_size`
resume contract — are now measured by the campaign sessions (see
`docs/45h-campaign-status.md`). Still not verified:

- the f32 SGEMM branch's end-to-end effect;
- the GPU sparse ternary matmul dispatch (not implemented; see
  `src/model/gpu_forward.rs`);
- downstream M1.4/M2.5 evaluation on the campaign checkpoint.

The host-sync readback fix was measured and rejected (see §3). Keep §4 as the
pre-flight for any new kernel or commit; do not convert an unmeasured item into
a claim.
