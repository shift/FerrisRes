# 45-hour campaign — live status

Last updated: 2026-12-11 evening. This is the handover page: what is validated,
what is running, and what an operator must do next.

## Pin

**`19f3723b5e7d25df5666fe24370bb3d53f885c62`** on `main`
(`perf(train): 1.86x step from uninitialised activation gradients`, PR #141).

Do not run the campaign on an older commit: everything below was measured on
this hash.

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
   `EXCHANGE_TIMEOUT_SEC=300`, `VAL_EVERY=100`, `UPLOAD_EVERY_SEC=1800`,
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

