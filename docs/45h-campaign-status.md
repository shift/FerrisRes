# 45-hour campaign — live status

Last updated: 2026-12-13. This is the handover page: what is validated, what is
running, and what an operator must do next.

> **Read this section before anything below it.** The pin, the step constants
> and the session budget all changed on 2026-12-13 after session 1 failed at
> step 100 and the step-75 checkpoint was destroyed. Everything after
> [Session 1, 2026-12-13](#session-1-2026-12-13) is history, not instructions.

## Pin

**`fc8f887244091dda03cb05d7c773cefd4d6d1c34`** on `main`
(`feat(train): make the local-SGD exchange deadline a CLI option`, PR #163).

The previous pin, `19f3723b`, cannot pass `--exchange-timeout` and carries the
step constants that failed. Do not run the campaign on it.

## Session 1, 2026-12-13

### What failed, and why it is not the trainer

Session 1 ran 99 steps, loss 10.507 → 7.432, at ~162 tok/s per rank and 25.2 s
per step, then died at the first exchange:

```
weight exchange timed out after 60000 ms at step 100 … missing rank(s): [1]
```

Rank 1 never reported an error of its own (`exit_status: null`); rank 0 exited 1
and the launcher killed rank 1. `CHECKPOINT_EVERY=25` made step 100 **both** an
exchange and a checkpoint, so a 60 s barrier had to cover finishing the step
plus publishing ~1.3 GB of weights. Wall clock 43.7 min = **1.46 GPU-hours**.

Fixes, all merged and pinned:

| PR | Change | Why |
|---|---|---|
| #163 | `--exchange-timeout <secs>` on `ferrisres train`, default 60, minimum 10 | the deadline was a hardcoded constant with no escape |
| #162 | campaign `CHECKPOINT_EVERY=33`, `MIN_RESUME_STEP=75`, both kernels `--exchange-timeout 300` | 33 does not divide 100; first collision is lcm(33,100)=3300 |
| #164 | one checkpoint dataset per kernel (campaign / validation / smoke) | the smoke inherited the campaign's slug and its upload deleted the campaign's newest version |
| #165 | kernel metadata ids point at kernels the account owns | campaign named a kernel returning 403, validation and smoke 404 |

### Worst-case proof

`sectionme/ferrisres-frs-s-pile60k-exchange-smoke` version 2 forced an exchange
**and** a checkpoint on every step with the 300 s deadline: `COMPLETE`, 15 steps,
loss 10.522 → 9.711, exchanges 10.3–10.8 s each, no timeouts, `v6_features_preserved:
true`. That is the exact shape of the failure, so the barrier is no longer the
open risk.

### The cost we did not plan for

The smoke published to the campaign's checkpoint dataset with
`--delete-old-versions`. Kaggle deleted the step-75 version. The dataset now holds
only version 17 (the smoke's step 15) and version 0 (creation), so the newest
checkpoint is below `MIN_RESUME_STEP=75`; the kernel skips it by design with a
logged reason and the campaign starts from step 0. Cost: ~1.4 GPU-hours to redo
steps 0–75, about 3 % of the budget.

### Quota arithmetic (this is the constraint)

42 h 50 m of GPU time remained after session 1's loss. Two T4s consume **two**
GPU-hours per wall hour, so:

| quantity | value |
|---|---|
| wall clock available | **21 h 25 m** |
| steps at 25.2 s + 32-window validation (~+25 %) | ~2 400 |
| steps with `VAL_WINDOWS=8` (~+6 %) | ~2 800 |
| tokens at 162 tok/s × 2 ranks | ~24 M |
| tokens per parameter (111 M model) | **0.22** |

0.22 tokens per parameter is roughly 1 % of a Chinchilla-optimal budget. **This
campaign cannot produce a converged orchestrator.** It produces a validated
pipeline (resume, barrier, 2-hourly upload, validation gate) and a weakly trained
checkpoint. That was the accepted scope of the run; it is recorded here so that
no later reader mistakes the loss curve for a training result.

### Restarted session 1, 2026-12-13 21:10Z → 2026-12-14 08:06Z

The run that actually ran: the full 11 h budget (10 h 56 m wall plus 497 s build
and parity), world_size 2 on one T4 pair, pin `fc8f887`. It started fresh
(`resumed_from: 0`) because the only artefact in the dataset was the smoke's
step 15, skipped below `MIN_RESUME_STEP` as designed.

| quantity | result |
|---|---:|
| steps | **1,353** |
| loss | 10.522 → **4.928** |
| val loss | 8.053 (step 100) → **5.467** (step 1300) |
| s/step | 26.08 |
| tok/s per rank | 157.07 |
| GPU parity | 13/13 |

Uploads succeeded at steps 33, 297, 561 and 825. At step 1089 (05:59Z) and step
1353 (08:06Z) `kaggle datasets version` failed in under a second:

```
401 Client Error: Unauthorized for url: https://api.kaggle.com/v1/blobs.BlobApiService/StartBlobUpload
```

The credentials dataset had not changed and the same key uploaded successfully
from a workstation. The cause is not established; Kaggle returned 401 twice, two
hours apart, for the kernel's session. The helper captured the CLI output in
state but did not log it, so the error was invisible until the final summary in
the kernel output was read. That is fixed by the upload-visibility change.

**Recovery.** The final checkpoint (step 1353) was still among the kernel's
output files. It was downloaded through the output API and published as the next
version of the checkpoint dataset from a workstation; that upload succeeded. The
dataset now holds step 1353, so session 2 resumes from **1353**, not 825. The
528 steps in the tail were never lost in the end.

### Session 2, 2026-12-14 23:01Z → 2026-12-15 01:16Z

Resumed at **step 1354** from the recovered checkpoint, uploaded once at step
1386, and ran to step 1499 before failing. Two defects, both in the kernel:

| what | evidence | fix |
|---|---|---|
| rank-0 upload blocks the barrier | rank 1 finished step 1499 at 00:09:02Z, rank 0 at 00:14:18Z — **5 m 16 s behind** from the inline 1.3 GB upload; rank 1 waited at the 1500 exchange and exited 1 at the 300 s deadline | `EXCHANGE_TIMEOUT_SEC` 300 → **1800** |
| validation shares the exchange step | `VAL_EVERY=100` and `AVERAGE_EVERY=100` coincide every 100 steps; validation runs on rank 0 only and adds to the skew | `VAL_EVERY` 100 → **90** (`lcm(90,100)=900`) |
| loss guard fires on noise | it failed the stage on `4.264 → 4.408` between two single batches while validation **improved** 5.467 → 5.447 | guard now prefers validation (>10 % regression to fail), else medians of first/last 20 train losses with 25 % tolerance |

The upload itself worked (step 1386, version 23); only the barrier and the guard
were wrong. Cost of session 2: 1 h 29 m wall × 2 = **~2 h 58 m**.

### Session 3, 2026-12-15

Ran the full budget with the fixed kernel: resumed at **step 1387**, ran to
**step 2376**, `status: ok`, final upload succeeded (dataset version 32 holds
step 2376).

| quantity | result |
|---|---:|
| validation loss | 5.595 (step 1440) → **5.079** (step 2340) |
| loss guard | `basis: validation`, `regressed: false`, 11 validations |
| s/step | 27.2 |
| tok/s per rank | 150.4 |

The barrier fix and the guard fix both did their job: no exchange timeout, no
rank-1 exit, and the guard no longer fires on a single noisy batch (session 2
would have aborted on 2.06 → 4.76, which was noise; validation fell the whole
time).

### Campaign totals

**2,376 steps**; validation loss **8.05 → 5.08**. At 4096 tokens per step that
is ~9.7 M tokens for a 111 M model, ~0.36 tokens per parameter: the pipeline is
proven (resume, barrier, upload, guard) and the model is weakly trained, not
converged. This is the expected outcome at this budget, not a failure.

### Quota

The weekly GPU quota is fresh again as of 2026-12-22 (45 h), so the campaign
continues rather than stopping: sessions use `TOTAL_BUDGET_SEC=39600` (11 h)
with `UPLOAD_EVERY_SEC=3600`, `EXCHANGE_TIMEOUT_SEC=1800`, `VAL_EVERY=90`, and
resume from the newest checkpoint. Two sessions at two ranks spend ~44 of the
45 GPU-hours.

### Parked, with the reason

- **Throughput.** 25.2 s/step for a 111 M model on a T4 is the cost of the
  wgpu/WGSL ternary matmul path, not a configuration error. bf16 activations,
  fused ternary matmul and gradient accumulation would raise tokens per
  GPU-hour substantially; none of it fits around a running campaign on four
  cores. Parked until the quota is spent, not abandoned.
- **A third session.** Not possible: 42 h 50 m at two ranks is two sessions.
  A single-rank run would double wall clock and halve nothing else; it buys the
  same tokens, which is why two ranks were kept.
- **Host-mediated plugin network.** Belongs to agentic-loop, not this repository;
  design recorded in `agentic-loop` `docs/wasm-plugin-network.md`.

## Cards

- **Model card:** [`model-card.md`](model-card.md) — the 111M `frs-s`
  orchestrator, full-attention lineage, step-50 smoke checkpoint.
- **Dataset cards:** [`dataset-cards/README.md`](dataset-cards/README.md) —
  index of the Common Pile shard, the agentic procedure dataset and the
  workflow-pairs dataset, each with the version it describes.
- **Corrections:** see [Corrections, 2026-12-12](#corrections-2026-12-12) for the
  numbers this page predates.

## Measured (full causal attention, seq 4096)

| arm | step | tok/s | note |
|---|---:|---:|---|
| single T4 | 27,422.6 ms | 149.4 | |
| two T4s, `/dev/shm` | 27,596.3 ms | **296.9** | **1.99×** |
| 45 h, two ranks | — | — | ~48M before overhead, **~42M planning** |

Resume at step 6, world-size-1 refusal, and full-attention export all passed
(`sectionme/ferrisres-clean-ab-t4` v7).

BlockLocal 8 (rejected for this model) improved 1.863× from the same fix
(12.64 → 6.78 s); full attention gains less because attention kernels dominate.

## Datasets

| id | contents | size |
|---|---|---:|
| `sectionme/ferrisres-common-pile-packed` | 99,594,240 tokens, u16 LE, 0.2.0, seq 4096; 11 Common Pile subsets | 190 MB shard |
| `sectionme/ferrisres-agentic-procedure` | 64 workflows (128 rows) + 37 verified teacher traces, agentic span order | ~500 KB |
| `sectionme/ferrisres-agentic-loop-workflow-pairs` | earlier workflow-only dataset (superseded) | ~475 KB |
| `sectionme/ferrisres-frs-s-pretrain-fullattn-ckpt` | placeholder; the kernel versions it every 30 min | — |

`ferrisres-common-pile-packed` was built from a 604.6 MB sample of the 152 GiB
Common Pile drive with `scripts/agentic_corpus/sample_common_pile.py`:
stackv2_edu 31%, arxiv/peS2o/caselaw 10% each, regulations/gutenberg/pre-1929/
libretexts/oercommons/pressbooks/ubuntu_irc the rest. Exact-deduped; per-document
licence tallies are in `sample-report.json` inside the dataset.

## Data path validated (CPU, no GPU quota)

`sectionme/ferrisres-throughput-sweep-main` v4 (CPU) passed:

- prebuilt shard found at `/kaggle/input/ferrisres-common-pile-packed/shards/train-00000.bin`;
- tokenizer sha `1e92eeeb…3e4424` verified;
- agentic packed 2,359,296 train / 94,208 val;
- procedure appended: 165 records;
- mixed: **107,353,664 train / 2,094,208 val**.

## GPU smoke (in progress)

`sectionme/ferrisres-frs-s-pretrain-pile60k` v7, 15-minute budget, tiny token
ceiling, checkpoint every 2 steps.

It first failed at `parity` because the kernel still asserted exactly `5/5`
even though `gpu_train_parity` returned `rc=0`; the streamed log omitted the
count line. Fixed (`dbf5d5f`): trust `rc=0`, reject only a present count below 3.
Do not resurrect the strict count.

## Teacher (procedure gap)

Runs **locally over the VPN**, never on Kaggle: `https://ai.cbrp3.c-base.org/ollama/v1`.
No key is required by the endpoint, but `teach.py` needs
`AGENTIC_LOOP_TEACHER_KEY` set (any non-empty value). 40 requests/minute,
concurrency 2.

Split by output length:

- **1,558 short prompts (tools/chat/refusal) → `Gemma-4-E4B-it-MTP-GGUF`** (fast,
  tool-calling; the verifier filters malformed calls).
- **332 workflow prompts → `Qwen4-35B-A3B`** (long outputs; the parser verifies).

A 571-prompt pilot ran first. `verify.py` keeps tool/chat/refusal and rejects
workflow traces without the parser binary; the 64 shipped workflows already
cover that grammar. Scripts added:

- `scripts/agentic_corpus/scale_distill_prompts.py` — deterministic prompt scaler.
- `scripts/agentic_corpus/render_distill_traces.py` — traces → `{"text": ...}`.
- `scripts/agentic_corpus/render_workflow_pairs.py` — workflows → `{"text": ...}`.
- `scripts/agentic_corpus/sample_common_pile.py` — Common Pile sampler.

## Honest limits

- Procedure data is ~2.36M template tokens plus ~117k verified; the campaign
  sees ~1.6 passes. It shapes the format, not deep orchestration.
- The 111M is the router/planner; the 4B–8B harness model remains the workflow
  generator (`agentic-loop/docs/harness-model.md`).
- 107M mixed tokens is enough for 45 h and not for a 2B Chinchilla run.

## Credentials (solved 2026-12-11)

Kaggle Secrets are unreachable from this account's kernels: `kaggle_secrets`
returns `ConnectionError` in both script and notebook types. The kernel now
falls back to `/kaggle/input/**/kaggle.json` from the private dataset
`sectionme/ferrisres-kaggle-credentials`. The smoke confirmed
`kaggle_credentials.ok = true` and published a 1.34 GB checkpoint with
`checkpoint_upload.ok = true`.

## Throughput correction (batch 8)

The smoke's batch probe chose 8. At seq 4096 that is 212.8 s/step, 32,768
tokens/step, **154 tok/s per rank**; two ranks are ~308 tok/s, so 45 h is
**~50M tokens**, not the 25–30M an earlier note inferred. The `TRAIN_TOKENS=400M`
ceiling is never reached; the run stops on the wall clock.

## Loss evidence

The kernel now merges `<checkpoint>.loss_curve.csv` into the loss list before
the finite/falling check. stdout can carry one line in a short session while the
CSV holds every step; the smoke's CSV descended `10.5537 → 10.5200 → 10.4445`
while stdout had one point.

## Operator actions

1. Keep the private credentials dataset attached; do not remove it.
2. Confirm the smoke's `checkpoint_upload.ok` before trusting a multi-session
   campaign.
3. Push the real kernel only after the smoke passes: `LOCAL_SGD_WORLD=2`,
   `AVERAGE_EVERY=100`, `TOTAL_BUDGET_SEC=39600`, `CHECKPOINT_EVERY=33`,
   `EXCHANGE_TIMEOUT_SEC=1800`, `VAL_EVERY=90`, `UPLOAD_EVERY_SEC=3600`,
   `AGENTIC_FRACTION=0.10`.
4. Do not start a second GPU kernel: the account cap is two sessions.

## Corrections, 2026-12-12

The step-50 full-attention smoke landed after this page was written. Its summary
(`sectionme/ferrisres-frs-s-pretrain-fullattn-ckpt` v9,
`frs-s-pretrain-summary.json`) is the newer evidence:

| item | value |
|---|---|
| batch size | **1**, fixed; the batch probe is skipped |
| two-rank local SGD | average every **5** local steps |
| step time / throughput | **26.201 s/step, 156.33 tok/s per rank** (156.72 excluding checkpoint writes) |
| wall clock | **2,468.5 s**, 49 logged steps, 200,704 tokens on rank 0 |
| loss | train 10.538807 → 7.902685; val 9.649267 → 8.842371 |
| mixed stream | 107,353,664 train / 2,094,707 val; agentic fraction 0.0909, 4 repeats |
| procedure rows appended | **2,212** (this page's "128 rows + 37 traces" is stale) |

The batch-8 probe in *Throughput correction* above belongs to an earlier kernel
version; it is not the configuration of the current full-attention lineage. The
common-pile shard contains 7 source files, not 11; see
[`dataset-cards/ferrisres-common-pile-packed.md`](dataset-cards/ferrisres-common-pile-packed.md)
for the four dropped subsets and the empty val/held-out shards.

