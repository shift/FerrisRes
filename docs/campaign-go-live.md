# Campaign go-live

Status: **prepared, not executed.** No validation kernel has been pushed and no
campaign session has run against this document. The constants below are the
ones in the tree; the throughput numbers are the ones measured earlier on the
T4s and are labelled as such. What this page adds is the order of operations,
the go/no-go evidence to read before spending the 45 h quota, and who stops the
run for each failure mode.

Kernel sources:

- validation: `scripts/kaggle/frs_45h_campaign_validate/` (same code, short
  intervals; see §2);
- campaign: `scripts/kaggle/frs_45h_campaign/`;
- pin helper: `scripts/kaggle/stamp_pin.py`.

Background: `docs/kaggle-45h-runbook.md` (session and resume contract) and
`docs/45h-campaign-status.md` (dataset registry, measured numbers).

## 1. The sequence

Do the steps in this order. Each step names its pass condition, because a green
push is not a green run.

### 1.0 Merge this validation PR

The validation kernel, `scripts/kaggle/stamp_pin.py` and this page live on
`ops/campaign-validate` against `prep/45h-run`. Merge that PR first, so the
kernel that is pushed and the summary that is read are traceable to a merged
commit rather than to one worktree.

### 1.1 Merge #146 and #147, then take the **main** merge commit

```bash
git fetch origin
gh pr merge 147 --merge          # principal-identity v2 template -> main
gh pr merge 146 --merge          # kernel fixes -> prep/45h-run
# prep/45h-run must then reach main; open/merge that PR if it is not already
git fetch origin main
MERGE_SHA=$(git rev-parse origin/main)
```

`MERGE_SHA` must be the tip of `origin/main` after both changes. It is **not**
#146's head (`fdc08f8`): `stamp_pin.py` refuses any commit that
`git merge-base --is-ancestor <sha> origin/main` rejects, and that head is only
on `prep/45h-run`. This is deliberate — a pin to a branch commit disappears when
the branch is deleted.

Pass condition: `git log -1 --oneline "$MERGE_SHA"` shows the merge that
contains #147 and the kernel commits, and no later main commit has moved since.

### 1.2 Stamp the pin

```bash
git switch -c ops/campaign-go-live "$MERGE_SHA"   # or reuse the validation branch
scripts/kaggle/stamp_pin.py "$MERGE_SHA"
git diff --stat
```

The helper verifies the object (`git cat-file -e <sha>^{commit}`) and its
reachability from `origin/main`, then rewrites `DEFAULT_COMMIT` in every
`scripts/kaggle/*/train_frs_s_pretrain.py` that has that line. With the current
tree that is the campaign, the smoke and the validation kernels;
`scripts/kaggle/frs_s_pretrain/` is skipped with a warning because it pins
through `PINNED_COMMIT`, not `DEFAULT_COMMIT`. Re-run the helper to confirm it
reports "already pinned".

Commit and merge the stamped files back to `prep/45h-run` (and main, if the
campaign branch is cut from main). `kaggle kernels push` reads the working
tree, but a pin that exists only in a local worktree cannot be audited later.
Its own tests:

```bash
python3 scripts/kaggle/test_stamp_pin.py
```

Pass condition: the printed diff changes only the 40-hex literal in each
campaign kernel, and `grep -rn 'DEFAULT_COMMIT =' scripts/kaggle/*/train_frs_s_pretrain.py`
shows `$MERGE_SHA` everywhere the line exists.

### 1.3 Push and run the validation kernel

```bash
kaggle kernels push -p scripts/kaggle/frs_45h_campaign_validate
kaggle kernels status sectionme/ferrisres-frs-s-pretrain-pile60k
```

The kernel id is the existing smoke slug `sectionme/ferrisres-frs-s-pretrain-pile60k`;
new slugs are refused by this account (`409 Conflict` on `SaveKernel`). The
push is a new version of that slug, titled `… validation`. The metadata keeps
the same four dataset sources, including the checkpoint dataset
`sectionme/ferrisres-frs-s-pretrain-fullattn-ckpt`.

Expected wall clock: 45 min total budget, 5 min export reserve. Build, parity
and data packing take most of the first 15-20 min; the rest is training at
batch 1 on two ranks (~27.6 s/step measured, so roughly 40-50 steps, several
checkpoints, at least one periodic upload and several val points).

Pass condition: the kernel finishes with status `ok` and its output contains
`frs-s-pretrain-fullattn-summary.json`. A failed run writes the same file with
`status: "failed"` and `failed_stage`; that is a no-go, not a summary.

### 1.4 Read the summary and decide

```bash
kaggle kernels output sectionme/ferrisres-frs-s-pretrain-pile60k -p /tmp/opencode/validate-out
```

Read `frs-s-pretrain-fullattn-summary.json` plus `logs/train.log` from the same
output directory. Apply the table in §2 in full. **Any no-go row stops the
sequence**; do not push the campaign kernel "to save the session".

### 1.5 Push the campaign kernel

Only after §2 is all-go:

```bash
kaggle kernels push -p scripts/kaggle/frs_45h_campaign
```

Same slug, new version, campaign defaults (11 h budget). The validation run also
published its checkpoints to the same slug, so the newest artefact is below
`MIN_RESUME_STEP` and is refused; session 1 starts from step 0 with the reason
in `resume_skipped_reason`. Keep the validation summary before the campaign
overwrites that dataset version (`--delete-old-versions` keeps only the newest).

Do not push both kernels: both directories share one kernel id, so a second
push replaces the first version, and only one GPU kernel should run on the
account at a time (`docs/45h-campaign-status.md`).

## 2. Validation go/no-go

Read every row. "No-go" means stop and fix; a rerun costs 45 min, a bad 45 h
campaign costs the quota.

| # | Check | Where | Pass | Why it matters |
|---|---|---|---|---|
| 1 | `status` | summary | `"ok"` | The summary is written by the success path; `failed` means a stage failed after data/build work |
| 2 | ≥2 falling loss points | summary `loss_first`, `loss_last`; `logs/train.log` `loss=` lines | at least two finite points and `loss_last < loss_first` | The kernel fails on a single point or a non-falling pair; the table is the evidence, not the absence of a crash |
| 3 | One non-zero `exchange_ms` | `logs/train.log`: `local_sgd_sync … exchange_ms=`, or the step-timing line's trailing `exchange=` | one line with a value > 0 | Proves two ranks actually averaged weights; at `AVERAGE_EVERY=100` this never happens in a short run |
| 4 | One `val_loss` | summary `val_last`; `logs/train.log` `val_loss=` | non-null, finite | Proves the val shard, `--val-windows 1` and the parser work; the campaign will use 32 windows |
| 5 | `checkpoint_upload.ok` | summary `checkpoint_upload` | `true`, with `version_rc: 0` or `create_rc: 0` | The next session can only resume from a published dataset version |
| 6 | `resumed_from` | summary | `0`, or ≥ `MIN_RESUME_STEP` (100) | `0` is correct here: the smoke's step-2 checkpoint must be refused, and `resume_skipped_reason` must name `MIN_RESUME_STEP`. A value in 1..99 means the guard failed |
| 7 | Batch 1 recorded | summary `fixed_batch_size`, `train.batch_size`, `batch_probe` | `1`, `1`, `"skipped"` | The campaign pins batch 1; a probe that chose another batch changes the arithmetic and the memory shape |
| 8 | Summary file present | output directory | `frs-s-pretrain-fullattn-summary.json` exists and parses | The dataset version also carries it as `frs-s-pretrain-summary.json`; a missing file means the run died before the final write |

Secondary evidence, not go/no-go on its own: `parity_rc` 0,
`v6_features_preserved` true, `checkpoint_header.version` 6,
`checkpoint_header.step` greater than the last smoke step, and
`stop_reason` `wall_clock_budget` (a `completed` run before the clock is fine
only if the token ceiling was reached).

`exchange_ms` is not in the summary. The kernel's timing regex stops at
`ckpt=`, while the trainer appends `exchange=` after it, so the value is read
from `logs/train.log` (or from the `local_sgd_sync` line, which logs the
cumulative milliseconds). Do not invent a summary field for it.

## 3. Campaign constants and the 45 h arithmetic

Campaign defaults in `scripts/kaggle/frs_45h_campaign/train_frs_s_pretrain.py`:

| constant | value | effect |
|---|---:|---|
| `TOTAL_BUDGET_SEC` | 39,600 (11 h) | session budget: stops training at 38,700 s and leaves the 900 s export reserve for the final checkpoint, summary and upload |
| `EXPORT_RESERVE_SEC` | 900 | final checkpoint, summary and upload |
| `UPLOAD_EVERY_SEC` | 3,600 (1 h) | bounds the tail to ~1 h if the upload fails; periodic uploads run in the background from a staged snapshot and the final checkpoint upload is never skipped |
| `BACKGROUND_UPLOAD` | 1 | runs the periodic `kaggle datasets version` off the stdout loop; `0` restores the inline path |
| `UPLOAD_TIMEOUT_SEC` | 1,200 | kills a hung upload CLI command so background upload cannot stall the final upload/exit |
| `CHECKPOINT_EVERY` | 33 | ~1.3 GB write every 33 steps (~10.6 s measured); not a divisor of the 100-step exchange, so no step both checkpoints and averages |
| `VAL_EVERY` | 180 | validation runs on rank 0 only and stalls rank 1 at the next barrier; 180 halves the ~15 passes/session of 90 while keeping the first exchange collision at lcm(180, 100) = 900 |
| `VAL_WINDOWS` | 16 | ~70-75 s per pass by linear scaling from the measured 32-window 140-150 s; still ~65k held-out tokens per validation and the same 10 % guard tolerance |
| `FIXED_BATCH_SIZE` | 1 | skips the probe; the measured 27.6 s/step is batch 1 |
| `LOCAL_SGD_WORLD` | 2 | two T4s through `ferrisres workers`, exchange in `/dev/shm` |
| `AVERAGE_EVERY` | 100 | amortises the Adam-moment reset caused by averaging |
| `MIN_RESUME_STEP` | 75 | resumes the newest checkpoint at or above step 75 (session 3 resumes step 1386); still refuses the smoke's step-15 artefact |
| `EXCHANGE_TIMEOUT_SEC` | 1,800 | rank 0 alone uploads ~1.3 GB inline and was 5 m 16 s behind in session 2; rank 1 died at a 300 s barrier |
| `TRAIN_TOKENS` | 400,000,000 | ceiling only; the wall clock stops the session |
| `ATTENTION` | `full` | the orchestrator needs the 4096-token window |

Arithmetic, stated as a budget rather than a promise:

- Measured two-rank step at seq 4096: **27.596 s, 296.9 tok/s** (1.99× one
  rank, `19f3723`). One 11 h session minus the 15 min reserve is 38,700 s, so
  ≈ **11.5M tokens per session** before checkpoint/upload/validation overhead.
- Four sessions of 11 h = 44 h, ≈ **46M tokens before overhead** and **~42M
  planning**. The quota is ~45 GPU-hours and charges one hour per clock hour
  even with both cards, so 4 × 11 h + 1 h slack is the whole campaign.
- Upload every 2 h means at most five periodic versions per session plus the
  final one. The kernel passes `--delete-old-versions`, so the dataset keeps
  only the newest version; a crashed session loses at most ~2 h.
- The 400M `TRAIN_TOKENS` ceiling is never reached. Do not read it as a target
  and do not raise it to "use the quota".

Cross-check after each session: `tokens_trained_this_session` from the summary
should be consistent with `median s/step × batch × seq × seconds trained`; the
median excludes checkpoint writes, so that estimate runs slightly higher than
the reported count by the checkpoint, validation and upload overhead. The
local-SGD note in the summary explains that the reported token count multiplies
rank-0 steps only, so two ranks may have seen up to 2× different windows.

## 4. Stop rules and who enforces them

The loop has no campaign supervisor. Three of the four rules are the operator's
reading of the summary; only the first is automated in the kernel.

| Rule | Detector | Enforced by | Action |
|---|---|---|---|
| **Non-finite loss** | trainer `ensure_step_finite` refuses the step and keeps the last good checkpoint; the kernel then writes `status: failed`, `failed_stage: train`, "no finite loss lines" | trainer + kernel (automatic) | stop the campaign; keep the checkpoint; inspect the tail in `failure_log_tail` before any retry |
| **Two val regressions > 2%** | `val_last > 1.02 × best_val` on two consecutive sessions (campaign val uses 32 windows) | operator, reading each session's summary before starting the next | stop; keep the best checkpoint; do not spend another session on a diverging curve |
| **No loss improvement by (cumulative) step 200** | loss curve from `logs/train.log` / `<ckpt>.loss_curve.csv`, with the cumulative step from `checkpoint_header.step` | operator | stop; diagnose. The kernel only compares first and last inside one session, so a flat campaign-wide curve passes it |
| **Two upload failures** | `checkpoint_upload.ok: false` on two consecutive sessions, or a dataset version that cannot be downloaded/read back | operator | stop. A campaign that cannot persist is a single session in disguise; the kernel never fails a run on an upload error |

Also stop, as in the runbook: quota reached (sum `wall_clock_seconds` over
sessions ≥ 45 h), a 403/409 from Kaggle, or a second session already running on
the account. Those are resource refusals, not retryable model failures.

The first rule is the only one that produces a machine signal inside the run.
The other three need the operator to open the summary and say so in the session
record (§6). A campaign that runs on autopilot has no stop condition beyond the
wall clock; that is the failure this table exists to prevent.

## 5. Dataset version and hash check

Attach **procedure dataset v12** — `sectionme/ferrisres-agentic-procedure`,
version 12, 2,466 rows, published and re-downloaded in PR #158. v12 is the
deduped v11 set (104 duplicates removed) plus 269 verified workflow traces, and
its rows were checked for the identity-line shape.

Fallback: **v11** (2,301 rows) only if v12 is withdrawn or fails the hash check.
v11 has the pre-dedupe rows and no added traces; record that difference in the
session entity rather than silently training a different dataset.

The kernel does not verify this dataset's hash. It verifies the tokenizer
(`EXPECTED_TOKENIZER_SHA`) and counts the appended rows. Check both sides:

```bash
kaggle datasets status sectionme/ferrisres-agentic-procedure   # current_version_number: 12
mkdir -p /tmp/opencode/dataset-v12
kaggle datasets download -d sectionme/ferrisres-agentic-procedure -v 12 \
  -p /tmp/opencode/dataset-v12
unzip -o /tmp/opencode/dataset-v12/ferrisres-agentic-procedure.zip \
  -d /tmp/opencode/dataset-v12
sha256sum /tmp/opencode/dataset-v12/agentic_procedure.jsonl
wc -c /tmp/opencode/dataset-v12/agentic_procedure.jsonl
```

Expected for v12 (from PR #158, re-downloaded there):

| quantity | value |
|---|---|
| sha256 | `0c16a2a1102b784381c505ebf6d782b3cb2a6daa541fa0abf75bd3e3ea72e672` |
| bytes | 4,047,036 |
| rows | 2,466 |

The kernel-side check is the summary field `agentic_procedure_records_added`:
2,466 for v12, 2,301 for v11. A different number means a different dataset
version than the one you hashed; stop before session 1. Re-check after any
dataset update or before a session pushed days later, because the slug, not the
version number, is what the kernel metadata names.

Do this once before session 1 and again before any session after a dataset
change. Record the hash in the campaign entity (§6); the next session compares
against it instead of re-deriving it.

## 6. What is recorded in engram after each session

Facts are entities, not prose files. The operator (or the agent that read the
summary) writes these **before** starting the next session; a session with no
record is not allowed to be followed by another.

- **`frs45h-campaign`** — one entity for the whole campaign. Updated once per
  session with: pinned commit, dataset version attached and its sha256, quota
  hours spent so far, best `val_last` and the step that produced it, best
  checkpoint step, current dataset version of the checkpoint slug, and the next
  action (`continue`, `stop`, `fix`).
- **`frs45h-session-N`** — one `run` entity per session, linked to the campaign
  with `part_of`. Fields: session index, kernel id and version, pinned commit,
  `started_at`/`finished_at`, `wall_clock_seconds`, `stop_reason`,
  `resumed_from`, `checkpoint_header.step` and version, `v6_features_preserved`,
  `tokens_trained_this_session`, `loss_first`/`loss_last`, `val_first`/
  `val_last`, `checkpoint_upload.ok` and the resulting dataset version,
  `resume_skipped_reason` when non-null, and the local path of the downloaded
  summary plus its sha256.
- **`frs45h-validation`** — one entity for the validation run: the go/no-go table
  with each row's observed value, the `exchange_ms` line that was found, and
  the decision (`go`/`no-go`) with the reason.

Write through the engram memory tool (`memory_store` and `memory_link`), not
the CLI. Store typed fields from the summary; do not paste the full log, the
session transcript, dataset rows or any credential. `KAGGLE_USERNAME`,
`KAGGLE_KEY` and `kaggle.json` never enter an entity, a commit or a report.

## 7. Not verified by this page

- The validation kernel has not been run. Its 45-minute budget, the number of
  checkpoints it reaches, and whether one periodic upload fits are design
  choices derived from the measured 27.6 s/step, not observations.
- v12's `agentic_procedure_records_added` = 2,466 is inferred from the row count
  in PR #158; the kernel counts only records that contain `text`.
- The campaign has never run on this exact merge. The 42M-token planning figure
  is arithmetic on the measured step time, not a result.
- `exchange_ms` is read from `logs/train.log`; no summary field records it, so
  the validation's check depends on that log surviving in the kernel output.
