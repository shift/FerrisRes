#!/usr/bin/env python3
"""First real 111M (`frs-s`) run: mixed re-tokenized pile-60k + agentic text.

This kernel is the *real* run the gate was preparing for. It differs from
`frs_s_gate` in one decisive way: the training stream is general text
re-tokenized with the shipping 0.2.0 tokenizer plus a small agentic
control-token slice, so the shipping features (MTP + RiRoPE) and the agentic
control tokens are present from step 0.

The previous plan used `sectionme/ferrisres-corpus-208m-32k`, but that shard was
packed with a different 32k tokenizer (18 specials, sha `4a0e96ea…68bfcc`) and
its ids are **not** interchangeable with `frs-tokenizer-32k` 0.2.0 (33 specials,
sha `1e92eeeb…3e4424`). This kernel therefore attaches the raw
`sectionme/ferrisres-pile-60k` corpus (`corpus.txt`, 327,696,043 bytes) and
re-tokenizes it with 0.2.0 in-run.

This is the **45-hour, multi-session production variant** of the 5.5 h
pretrain kernel. The remaining Kaggle quota after session 1 is spent as
~10 h 20 m session(s) that stop, upload and resume. It adds, over the 5.5 h
kernel:

  - an 8 h 40 m session budget (`TOTAL_BUDGET_SEC` 31200, ~18 remaining
    GPU-hours / 2 ranks) with a clean stop and upload;
  - **periodic checkpoint upload** every `UPLOAD_EVERY_SEC` (default 1 h) at
    each checkpoint boundary, so a crashed session loses at most that interval,
    and a local-SGD barrier of `EXCHANGE_TIMEOUT_SEC` (1800 s) because rank 0
    alone performs that upload inline and can be 5+ minutes behind;
  - optional two-T4 local SGD (`LOCAL_SGD_WORLD=2`) through `ferrisres workers`,
    which already defaults the exchange directory to `/dev/shm`;
  - a resume that refuses a checkpoint lacking MTP/RiRoPE, and a hard failure if
    a resumed run does not re-persist both.

What it does, in order:

  1. Clones `shift/ferrisres` and checks out `FERRISRES_COMMIT` (must be a commit
     already on `main`; FRTRAIN1 v6 or newer).
  2. Pre-flight: refuses any `/kaggle/input` `tokenizer-32k/tokenizer.json` (or
     `tokenizer.json`) whose sha256 is not 0.2.0, so the incompatible 208M
     shard cannot be mixed in by mistake.
  3. Builds `ferrisres`, runs the 5/5 GPU parity gate and checks the flags.
  4. Looks for a prior checkpoint (env `FERRISRES_RESUME_CKPT`, else the first
     `/kaggle/input/**` `frs-s-pretrain*.ckpt`). If it is a v6 checkpoint that
     stores both MTP and RiRoPE, passes `--resume <path>` and omits the
     `--mtp-loss-weight/--rirope-block-size` flags so the trainer inherits the
     exact stored specs. Without a usable checkpoint it starts fresh with those
     flags. A pre-v6 or feature-less checkpoint is logged and ignored because
     resuming it would silently drop the shipping features.
  5. Regenerates the agentic corpus, keeps its `{"text": ...}` records, and
     tokenizes them with `frs-tokenizer-32k` 0.2.0 through `corpus build`.
  6. Tokenizes `pile-60k/corpus.txt` with 0.2.0 through `corpus build` at
     seq_len 4096, then invokes `scripts/agentic_corpus/mix_and_pack.py` to
     assemble the mixed u16 train/val shards. Val is agentic-first so the fixed
     val windows include both sources; the general val tokens are carved from
     the end of the general stream.
  7. Trains a 111M f32 GPU run with MTP + RiRoPE and `--chat-template agentic`,
     validating every 180 steps on 16 held-out windows and checkpointing every
     33 steps (so a checkpoint never shares a step with the 100-step weight
     exchange), stopping cleanly at the session budget. The post-run guard
     fails only on validation loss regression (or, with no validation, on a
     median train-loss regression), never on the noisy single-batch first and
     last loss.
  8. Uploads the checkpoint to a private Kaggle dataset every
     `UPLOAD_EVERY_SEC` (staged as a snapshot and uploaded in the background by
     default, with bounded retries/timeout) and once at the end, when
     `KAGGLE_USERNAME` / `KAGGLE_KEY` are present; otherwise it logs the exact
     upload/restore commands. The next session attaches that dataset so step 4
     can resume. `wall_timers` in the summary records where wall time went.

See docs/kaggle-45h-runbook.md for the session, quota and resume contract. This
script never fails the training run because an upload could not be attempted.
Do not launch it from CI.
"""

import array
import glob
import hashlib
import json
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/shift/ferrisres.git"
BRANCH = os.environ.get("FERRISRES_BRANCH", "main")
# A 45 h campaign must name an exact, already-verified commit on main. The
# operator edits DEFAULT_COMMIT in the pushed copy, or sets FERRISRES_COMMIT in
# the session environment. The sentinel fails closed rather than guessing.
DEFAULT_COMMIT = "7471f9d341b7c4d71ac2aa868b4258c052d0e981"
PINNED_COMMIT = os.environ.get("FERRISRES_COMMIT", "").strip() or DEFAULT_COMMIT
if not re.fullmatch(r"[0-9a-f]{40}", PINNED_COMMIT) or \
        PINNED_COMMIT == "0000000000000000000000000000000000000000":
    raise SystemExit(
        "set a verified 40-hex commit: edit DEFAULT_COMMIT in this file to the "
        "hash recorded by the pre-flight, or set FERRISRES_COMMIT. "
        f"got {PINNED_COMMIT!r}"
    )
TOKENIZER_REL = "artifacts/frs-tokenizer-32k/0.2.0/tokenizer.json"
EXPECTED_TOKENIZER_SHA = (
    "1e92eeeb5e9caf4234752a51386ea5ad8d472a0a74e7e40e447cc7a8353e4424"
)
# The rejected pre-packed shard: 18 specials, different merges.
REJECTED_TOKENIZER_SHA = (
    "4a0e96eae450df12d69892534089881fdce26d6bd45d6f9400f12e3a9768bfcc"
)
GENERAL_DATASET = "sectionme/ferrisres-pile-60k"
GENERAL_SOURCE_NAME = f"{GENERAL_DATASET}/corpus.txt"
GENERAL_REVISION = os.environ.get("GENERAL_REVISION", "2026-11-28")
# Never invent a licence; the dataset card is the authority. Pass a concrete
# string through GENERAL_LICENCE when the card names one.
GENERAL_LICENCE = os.environ.get("GENERAL_LICENCE", "SEE-DATASET-CARD")
# 327,696,043 bytes in the dataset; used only for the pre-tokenization estimate.
GENERAL_BYTES_ESTIMATE = 327_696_043
# 0.2.0 measured 0.2360 tok/byte on English prose, 0.2852 on Rust, 0.2964 on
# JSON (docs/tokenizer-0.2.0.md); a Pile mix is denser than prose, so ~0.25.
GENERAL_TOKENS_PER_BYTE_ESTIMATE = 0.25

WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
LOG_DIR = WORK / "logs"
# Attention is a training decision, not a detail. The shipping model is an
# orchestrator, so it needs the whole 4096-token window. RiRoPE BlockLocal with
# block 8 (the earlier runs) restricts each query to its own 8-token block and
# is therefore rejected for this campaign. `full` = causal full attention with
# absolute RoPE; `block_local` is kept only for reproducing the old runs.
ATTENTION = os.environ.get("ATTENTION", "full").strip().lower()
if ATTENTION not in ("full", "block_local"):
    raise SystemExit(f"ATTENTION must be 'full' or 'block_local', got {ATTENTION!r}")
RUN_TAG = "fullattn" if ATTENTION == "full" else "blocklocal"
SUMMARY = WORK / f"frs-s-pretrain-{RUN_TAG}-summary.json"
CKPT = WORK / f"frs-s-pretrain-{RUN_TAG}.ckpt"
# One checkpoint dataset per kernel: this is the campaign's own slug. No smoke
# or validation kernel may publish here. A smoke that inherits this default
# publishes its low-step checkpoint with `--delete-old-versions`, and Kaggle
# then deletes the campaign's newest version, which is the only version a
# resume can use. `RUN_TAG` keeps the BlockLocal reproduction separate.
KERNEL_NAME = "campaign"
CKPT_DATASET_DEFAULT = f"sectionme/ferrisres-frs-s-pretrain-{RUN_TAG}-ckpt"
# Datasets owned by the other kernels. A copied KAGGLE_CKPT_DATASET is refused
# instead of trusted: the environment is how the loss happened.
FOREIGN_CKPT_SLUGS = ()
FOREIGN_CKPT_SUFFIXES = ("-smoke-ckpt", "-validation-ckpt")


def resolve_ckpt_dataset(environ, kernel_name, default, foreign_slugs,
                         foreign_suffixes):
    """Return this kernel's checkpoint dataset slug, or refuse to start.

    `--delete-old-versions` keeps only the newest version of a slug, so a
    publish to another kernel's dataset destroys the progress it resumes from.
    The default alone cannot prevent that when an env var is copied, so the
    kernel refuses the startup instead.
    """
    slug = environ.get("KAGGLE_CKPT_DATASET", default).strip()
    if slug in foreign_slugs or slug.endswith(foreign_suffixes):
        print(
            f"refusing to start: KAGGLE_CKPT_DATASET={slug!r} is another "
            f"kernel's checkpoint dataset. kernel={kernel_name} owns {default} "
            "and must publish there. A publish uses --delete-old-versions, so "
            "writing to another kernel's slug deletes the version it resumes "
            "from. Unset KAGGLE_CKPT_DATASET, or set it to a dataset this "
            "kernel owns.",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(2)
    return slug


CKPT_DATASET_SLUG = resolve_ckpt_dataset(
    os.environ,
    KERNEL_NAME,
    CKPT_DATASET_DEFAULT,
    FOREIGN_CKPT_SLUGS,
    FOREIGN_CKPT_SUFFIXES,
)
# Startup assertion, not just a default: print the resolved owner before any
# training or upload, so a copied env var is visible in the session log.
print(f"ckpt dataset: {CKPT_DATASET_SLUG} (kernel={KERNEL_NAME})", flush=True)
MIXED = WORK / "frs-s-mixed"
AGENTIC = REPO / "runs" / "frs-s-agentic-32k"
GENERAL = REPO / "runs" / "frs-s-general-32k"

SEQ_LEN = int(os.environ.get("SEQ_LEN", "4096"))
# A 45 h campaign is ~4 x 11 h sessions; each session trains toward a large
# cumulative target and stops on the wall clock, so this is a ceiling, not a
# promise. It must be far above what one session can do.
TRAIN_TOKENS = int(os.environ.get("TRAIN_TOKENS", "400000000"))
AGENTIC_FRACTION = float(os.environ.get("AGENTIC_FRACTION", "0.10"))
# The template+repo agentic corpus is ~2M tokens at the default 8 MB. 16 MB
# doubles the procedure text without changing its shape. A 21M-token run then
# sees roughly one pass over the unique domain data (the sampler shuffles).
GENERATE_BYTES = int(os.environ.get("GENERATE_BYTES", "16000000"))
VAL_TOKENS = int(os.environ.get("VAL_TOKENS", "2000000"))
MTP_WEIGHT = os.environ.get("MTP_WEIGHT", "0.5")
# Opt-in Switch-style MoE load-balance auxiliary loss coefficient.
MOE_LOAD_BALANCE_WEIGHT = os.environ.get("MOE_LOAD_BALANCE_WEIGHT", "0.01")
RIROPE_BLOCK = os.environ.get("RIROPE_BLOCK", "8")
CHECKPOINT_EVERY = int(os.environ.get("CHECKPOINT_EVERY", "33"))
# Checkpoints and weight exchanges must not share a step. At 25, step 100 was
# both a checkpoint step and the AVERAGE_EVERY=100 exchange; rank 1 had not
# published when the 60 s barrier expired, produced no error before it was
# killed, and the exchange failed with "missing rank(s): [1]". 33 does not
# divide 100, so the first step that is both is lcm(33, 100) = 3300, beyond an
# 11 h session.
# Validation is the largest non-step cost: 32 windows at seq 4096 measured
# ~140-150 s on a T4, rank-0-only. Rank 1 waits at the next local-SGD barrier
# for that whole pass, so the cost is wall time, not just rank-0 time.
# At VAL_EVERY=50 that is ~3 s/step (~24 % of wall clock); 90 was ~1.7 s/step.
#
# 180, not 100: validation is rank-0-only work and 180 does not divide 100, so
# validation and exchange share only lcm(180, 100) = 900 steps (same first
# collision as 90). Halving the frequency cuts the ~140 s rank-0-only stall to
# ~7-8 passes in an 11 h session while the post-run guard still compares the
# first and last held-out val estimates. The live divergence check remains the
# trainer's per-step `ensure_step_finite` loss guard; validation is the
# post-run regression evidence, not a per-step safety stop.
VAL_EVERY = int(os.environ.get("VAL_EVERY", "90"))
# 16 windows (65,536 held-out tokens at seq 4096) halves each pass to roughly
# 70-75 s by linear window scaling (32 windows measured 140-150 s). The guard
# still uses the mean over fixed held-out windows with the same 10 % tolerance;
# 16 windows trades a slightly noisier mean (sqrt(2) standard error) for half
# the wall-time stall. Set VAL_WINDOWS=32 to restore the old estimate quality.
VAL_WINDOWS = int(os.environ.get("VAL_WINDOWS", "16"))
PROBE_SECONDS = float(os.environ.get("PROBE_SECONDS", "600"))
CHECKPOINT_WAIT_SEC = float(os.environ.get("CHECKPOINT_WAIT_SEC", "1800"))
# The weekly GPU quota is fresh again (45 h), so a session can go back to the
# 11 h that fits a 12 h session: stop at 39600 s (11 h) and leave the 900 s
# export reserve for the final checkpoint, its ~1.3 GB upload and the summary.
# Two such sessions at two ranks spend ~44 of the 45 GPU-hours.
TOTAL_BUDGET_SEC = float(os.environ.get("TOTAL_BUDGET_SEC", "39600"))
EXPORT_RESERVE_SEC = float(os.environ.get("EXPORT_RESERVE_SEC", "900"))
# Periodic checkpoint upload. A crashed session can lose at most this much.
# Session 1's 2 h default uploaded at 05:59Z and 08:06Z but those uploads
# failed silently, leaving a 3.8 h tail recoverable only from kernel output.
# One hour bounds the tail to ~1 h (2 GPU-hours at two ranks) while still
# amortising each multi-GB version upload across ~136 steps.
UPLOAD_EVERY_SEC = float(os.environ.get("UPLOAD_EVERY_SEC", "3600"))
# Run the periodic upload off the stdout/control loop so rank 0 does not have
# to finish copying/uploading 1.3 GB inline while rank 1 waits at the next
# local-SGD barrier. The checkpoint is staged (hardlink snapshot of the
# atomically-replaced checkpoint, copy fallback) before the upload starts, and
# at most one periodic upload runs at a time. 0 restores the old inline path.
BACKGROUND_UPLOAD = int(os.environ.get("BACKGROUND_UPLOAD", "1"))
# Bound a hung upload CLI call so a background upload cannot stall the final
# upload/exit past the export reserve. Matches the old per-command timeout.
UPLOAD_TIMEOUT_SEC = float(os.environ.get("UPLOAD_TIMEOUT_SEC", "1200"))
# At training end, wait at most this long for an in-flight periodic upload
# before killing it and running the mandatory final synchronous upload, so the
# background path cannot eat the 900 s export reserve.
FINAL_BACKGROUND_WAIT_SEC = float(
    os.environ.get("FINAL_BACKGROUND_WAIT_SEC", "300"))
# A fixed batch size skips the throughput probe entirely. The probe is only
# useful when the hardware or the model changed; a known-good campaign pins the
# batch so the first training step is real work. 0 restores the probe.
FIXED_BATCH_SIZE = int(os.environ.get("FIXED_BATCH_SIZE", "1"))
# A checkpoint below this step is a smoke artefact, not campaign progress. The
# smoke publishes a step-2 checkpoint to the campaign dataset; resuming it would
# wipe the run's history, so such a candidate is skipped with a named reason.
# 75 (not 100) lets the step-75 checkpoint from session 1 (loss 7.43) seed
# session 2, because session 1 stopped at step 100 after the exchange timeout.
MIN_RESUME_STEP = int(os.environ.get("MIN_RESUME_STEP", "75"))
# 1 = one GPU process; 2 = local SGD through `ferrisres workers`, which sets
# the exchange directory to /dev/shm by default. When unset, a resume adopts
# the world size recorded in the checkpoint (see resume handling below).
_LOCAL_SGD_ENV = os.environ.get("LOCAL_SGD_WORLD", "").strip()
LOCAL_SGD_WORLD = int(os.environ.get("LOCAL_SGD_WORLD", "2") or "2")
# Local SGD resets Adam's moments after every average (the moments describe a
# different shard). At 25 that wipe is frequent enough to slow convergence over
# a 45 h run; 100 amortises it. Unmeasured for convergence — revert to 25 if the
# loss curve is unstable.
AVERAGE_EVERY = int(os.environ.get("AVERAGE_EVERY", "100"))
# The local-SGD barrier deadline. 60 s (the trainer's default) is too short for
# a rank that is also writing a multi-GB checkpoint, and 300 s was too short for
# this campaign. Measured in session 2: rank 0 alone runs the periodic ~1.3 GB
# checkpoint upload inline (23:18-23:19Z), a step around it reported
# `total=235827.9ms`, and rank 0 finished step 1499 at 00:14:18Z against rank 1's
# 00:09:02Z — 5 min 16 s behind. Rank 1 reached the step-1500 barrier first, its
# 300 s deadline expired, and it exited 1 while rank 0 was still publishing.
# 1800 s is almost six times the measured skew and still bounded: a rank that is
# truly gone fails the exchange instead of stalling the session for the whole
# budget.
EXCHANGE_TIMEOUT_SEC = int(os.environ.get("EXCHANGE_TIMEOUT_SEC", "1800"))

# The post-run loss guard. Session 2's guard compared two single batch losses
# ~145 steps apart (`step 1354 loss 4.264 -> step 1499 loss 4.408`) and failed a
# session whose validation loss had improved (5.467 @1300 -> 5.447 @1400).
# A guard must not fire on one noisy batch, so it uses validation loss when at
# least two validations exist (a 32-window held-out average each) and fails only
# on a relative regression larger than these tolerances.
VAL_REGRESSION_TOLERANCE = float(
    os.environ.get("VAL_REGRESSION_TOLERANCE", "0.10"))
TRAIN_MEDIAN_TOLERANCE = float(
    os.environ.get("TRAIN_MEDIAN_TOLERANCE", "0.25"))
# With no usable validation the guard compares the median of the first N train
# losses against the median of the last N, which one spike cannot move.
LOSS_GUARD_WINDOW = int(os.environ.get("LOSS_GUARD_WINDOW", "20"))

ANSI = re.compile(r"\x1b\[[0-9;]*m")
T0 = time.time()
STATE = {
    "kernel": "ferrisres-frs-s-pretrain-45h",
    "branch": BRANCH,
    "pinned_commit": PINNED_COMMIT,
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "config": {
        "seq_len": SEQ_LEN,
        "train_tokens": TRAIN_TOKENS,
        "session_budget_sec": TOTAL_BUDGET_SEC,
        "export_reserve_sec": EXPORT_RESERVE_SEC,
        "upload_every_sec": UPLOAD_EVERY_SEC,
        "background_upload": BACKGROUND_UPLOAD,
        "upload_timeout_sec": UPLOAD_TIMEOUT_SEC,
        "final_background_wait_sec": FINAL_BACKGROUND_WAIT_SEC,
        "local_sgd_world": LOCAL_SGD_WORLD,
        "average_every": AVERAGE_EVERY,
        "exchange_timeout_sec": EXCHANGE_TIMEOUT_SEC,
        "checkpoint_every": CHECKPOINT_EVERY,
        "val_every": VAL_EVERY,
        "val_windows": VAL_WINDOWS,
        "fixed_batch_size": FIXED_BATCH_SIZE,
        "min_resume_step": MIN_RESUME_STEP,
        "agentic_fraction": AGENTIC_FRACTION,
        "mtp_loss_weight": MTP_WEIGHT,
        "moe_load_balance_weight": MOE_LOAD_BALANCE_WEIGHT,
        "rirope_block_size": RIROPE_BLOCK,
        "precision": "f32",
        "device": "gpu",
        "chat_template": "agentic",
        "vocab": 32768,
        "general_source": GENERAL_SOURCE_NAME,
        "retokenized_with_0_2_0": True,
        "general_tokens_per_byte_estimate": GENERAL_TOKENS_PER_BYTE_ESTIMATE,
        "estimated_general_tokens": int(
            round(GENERAL_BYTES_ESTIMATE * GENERAL_TOKENS_PER_BYTE_ESTIMATE)
        ),
    },
}


WALL_TIMER_COUNT_KEYS = (
    "validation_count",
    "checkpoint_count",
    "exchange_count",
    "upload_count",
    "upload_failure_count",
    "upload_skipped_count",
)


def initial_wall_timers():
    """Mutable wall-time accounting, persisted as `STATE['wall_timers']`."""
    timers = {
        "setup_seconds": 0.0,
        "clone_seconds": 0.0,
        "build_seconds": 0.0,
        "parity_seconds": 0.0,
        "dataload_seconds": 0.0,
        "training_seconds": 0.0,
        "validation_seconds": 0.0,
        "checkpoint_seconds": 0.0,
        "exchange_seconds": 0.0,
        "upload_seconds": 0.0,
        "upload_blocked_seconds": 0.0,
        "final_upload_seconds": 0.0,
        "step_seconds_total": 0.0,
        "step_baseline_ms": 0.0,
        "validation_seconds_source": "not yet derived",
    }
    timers.update({key: 0 for key in WALL_TIMER_COUNT_KEYS})
    return timers


WALL = initial_wall_timers()
STEP_WALL = []


def budget_deadline(start_time, total_budget_sec, export_reserve_sec):
    """Latest time training may run before the clean stop/export reserve."""
    return start_time + max(0.0, total_budget_sec - export_reserve_sec)


def derive_step_wall_timers(step_timings):
    """Attribute in-training wall time from rank-0 per-step timing lines.

    Checkpoint (`ckpt=`) and exchange (`exchange=`) milliseconds are logged by
    the trainer. Validation is not a separate field on the timing line; it is
    derived as the excess of a validation step's `total` over the median clean
    step, after subtracting that step's checkpoint/exchange time.
    """
    clean = [
        row["total_ms"] for row in step_timings
        if not row.get("has_val")
        and row.get("ckpt_ms", 0.0) < 500.0
        and row.get("exchange_ms", 0.0) < 500.0
    ]
    if not clean:
        clean = [row["total_ms"] for row in step_timings]
    baseline = statistics.median(clean) if clean else 0.0
    validation_ms = checkpoint_ms = exchange_ms = total_ms = 0.0
    validation_n = checkpoint_n = exchange_n = 0
    for row in step_timings:
        total = row["total_ms"]
        ckpt = row.get("ckpt_ms", 0.0)
        exchange = row.get("exchange_ms", 0.0)
        total_ms += total
        if ckpt > 0.0:
            checkpoint_ms += ckpt
            checkpoint_n += 1
        if exchange > 0.0:
            exchange_ms += exchange
            exchange_n += 1
        if row.get("has_val"):
            validation_n += 1
            validation_ms += max(0.0, total - baseline - ckpt - exchange)
    return {
        "validation_seconds": round(validation_ms / 1000.0, 1),
        "checkpoint_seconds": round(checkpoint_ms / 1000.0, 1),
        "exchange_seconds": round(exchange_ms / 1000.0, 1),
        "step_seconds_total": round(total_ms / 1000.0, 1),
        "validation_count": validation_n,
        "checkpoint_count": checkpoint_n,
        "exchange_count": exchange_n,
        "step_baseline_ms": round(baseline, 1),
        "validation_seconds_source": (
            "derived: validation step total minus median clean step, "
            "checkpoint and exchange ms"
        ),
    }


def finalize_step_wall_timers(validations_logged=0, checkpoints_logged=0):
    derived = derive_step_wall_timers(STEP_WALL)
    WALL["validation_seconds"] = derived["validation_seconds"]
    WALL["checkpoint_seconds"] = derived["checkpoint_seconds"]
    WALL["exchange_seconds"] = derived["exchange_seconds"]
    WALL["step_seconds_total"] = derived["step_seconds_total"]
    WALL["step_baseline_ms"] = derived["step_baseline_ms"]
    WALL["validation_seconds_source"] = derived["validation_seconds_source"]
    WALL["validation_count"] = max(derived["validation_count"], validations_logged)
    WALL["checkpoint_count"] = max(derived["checkpoint_count"], checkpoints_logged)
    WALL["exchange_count"] = derived["exchange_count"]
    return derived


def wall_timers_snapshot(now=None, t0=None):
    """JSON-ready timer snapshot; `other_seconds` is unattributed wall time."""
    current = time.time() if now is None else now
    start = T0 if t0 is None else t0
    out = {}
    for key, value in WALL.items():
        if isinstance(value, str):
            out[key] = value
        elif key in WALL_TIMER_COUNT_KEYS:
            out[key] = int(value)
        else:
            out[key] = round(float(value), 1)
    total = max(0.0, current - start)
    accounted = (
        WALL["setup_seconds"]
        + WALL["build_seconds"]
        + WALL["parity_seconds"]
        + WALL["dataload_seconds"]
        + WALL["training_seconds"]
        + WALL["final_upload_seconds"]
    )
    out["total_seconds"] = round(total, 1)
    out["other_seconds"] = round(max(0.0, total - accounted), 1)
    return out


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clean(text):
    return ANSI.sub("", text)


def write_state():
    STATE["wall_timers"] = wall_timers_snapshot()
    tmp = SUMMARY.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(STATE, indent=2, sort_keys=True))
    tmp.replace(SUMMARY)


def run(cmd, **kw):
    log("$ " + " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def fail(stage, message, log_text=""):
    STATE["status"] = "failed"
    STATE["failed_stage"] = stage
    STATE["failure"] = message
    if log_text:
        STATE["failure_log_tail"] = log_text[-8000:]
    write_state()
    log(f"FAILED at {stage}: {message}")
    if log_text:
        print(log_text[-8000:], flush=True)
    sys.exit(1)


def sha256_file(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def preflight_input_tokenizers():
    """Refuse any attached tokenizer that is not frs-tokenizer-32k 0.2.0.

    The 208M shard (`ferrisres-corpus-208m-32k`) carries an 18-special
    tokenizer whose ids are not interchangeable with 0.2.0's 33-special
    vocabulary. Kaggle mounts datasets read-only under /kaggle/input, so the
    only safe action is to fail before any data is used.
    """
    found = set()
    for pattern in (
        "/kaggle/input/**/tokenizer-32k/tokenizer.json",
        "/kaggle/input/**/tokenizer.json",
    ):
        found.update(glob.glob(pattern, recursive=True))
    checked, mismatched = [], []
    for path in sorted(found):
        digest = sha256_file(path)
        checked.append({"path": path, "sha256": digest})
        if digest != EXPECTED_TOKENIZER_SHA:
            mismatched.append((path, digest))
    STATE["input_tokenizers"] = checked
    if mismatched:
        detail = "; ".join(f"{path} sha256 {digest}" for path, digest in mismatched)
        message = (
            "an attached /kaggle/input dataset ships a tokenizer.json that is not "
            f"frs-tokenizer-32k 0.2.0 ({EXPECTED_TOKENIZER_SHA}); found {detail}. "
            "The 208M shard was built with the incompatible 18-special tokenizer "
            f"({REJECTED_TOKENIZER_SHA}); its ids cannot be mixed with 0.2.0. "
            "Detach that dataset or replace it with raw text."
        )
        fail("tokenizer", message, detail)
    if checked:
        log(f"pre-flight: {len(checked)} input tokenizer(s) all match 0.2.0")
    else:
        log("pre-flight: no tokenizer.json under /kaggle/input (expected: raw corpus)")


preflight_input_tokenizers()


def read_checkpoint_header(path):
    """Parse the FRTRAIN1 header through the trailing world_size field.

    This mirrors the writer in `src/training/train_loop.rs` up to v10. Tensor
    and Adam payloads are skipped by seeking, so inspecting a multi-GB
    checkpoint only reads names/counts and stays cheap. Any short/unknown file
    raises and is treated as unusable.
    """
    file_size = os.path.getsize(path)

    def take(handle, size):
        data = handle.read(size)
        if len(data) != size:
            raise ValueError(f"short checkpoint header in {path}")
        return data

    def skip(handle, size):
        pos = handle.tell()
        if pos + size > file_size:
            raise ValueError(f"short checkpoint header in {path}")
        handle.seek(size, os.SEEK_CUR)

    with open(path, "rb") as handle:
        if take(handle, 8) != b"FRTRAIN1":
            raise ValueError(f"{path} is not an FRTRAIN1 checkpoint")
        version = struct.unpack("<I", take(handle, 4))[0]
        if version < 1:
            raise ValueError(f"{path} has impossible checkpoint version {version}")
        step = struct.unpack("<Q", take(handle, 8))[0]
        precision_code = struct.unpack("<I", take(handle, 4))[0] if version >= 2 else 0
        if version >= 3:
            take(handle, 8 * 3)  # layers, visits, experts
            take(handle, 4)      # tie_embeddings
            if version >= 4:
                take(handle, 4)  # attention pattern
        take(handle, 8 * 8)      # config numbers
        take(handle, 4 * 2)      # rope_theta, eps
        if version >= 3:
            take(handle, 8 * 2)  # duplicated visits, experts
            take(handle, 4)      # duplicated tie_embeddings
            if version >= 4:
                take(handle, 4)  # duplicated attention pattern
        num_blocks, layers_per_block, boundaries = struct.unpack("<QQQ", take(handle, 24))
        take(handle, 8 * boundaries)
        mtp_weight = None
        rirope = None
        if version >= 6:
            mtp_present = struct.unpack("<I", take(handle, 4))[0]
            if mtp_present:
                mtp_weight = struct.unpack("<f", take(handle, 4))[0]
            rirope_present = struct.unpack("<I", take(handle, 4))[0]
            if rirope_present:
                kind = struct.unpack("<I", take(handle, 4))[0]
                block_size = struct.unpack("<Q", take(handle, 8))[0]
                anchor_present = struct.unpack("<I", take(handle, 4))[0]
                anchor_stride = struct.unpack("<Q", take(handle, 8))[0] if anchor_present else None
                rirope = {"kind": kind, "block_size": block_size,
                          "anchor_stride": anchor_stride}
        latent_bf16 = False
        adam_int8 = False
        if version >= 8:
            halting_present = struct.unpack("<I", take(handle, 4))[0]
            if halting_present:
                skip(handle, 8 + 4 + 4 + 8)  # max_visits, threshold, ponder, min_visits
        if version >= 9:
            latent_bf16 = bool(struct.unpack("<I", take(handle, 4))[0])
            adam_int8 = bool(struct.unpack("<I", take(handle, 4))[0])
        if version >= 10:
            groups = struct.unpack("<I", take(handle, 4))[0]
            skip(handle, groups * 32)  # 3 x u64 + 2 x u32 per group
        tensor_count = struct.unpack("<Q", take(handle, 8))[0]
        total_params = 0
        elem_bytes = 2 if latent_bf16 else 4
        for _ in range(tensor_count):
            name_len = struct.unpack("<Q", take(handle, 8))[0]
            skip(handle, name_len)
            count = struct.unpack("<Q", take(handle, 8))[0]
            total_params += count
            skip(handle, count * elem_bytes)
        skip(handle, 4)  # adam.t
        if adam_int8:
            for _ in range(2):  # m and v
                nblocks = struct.unpack("<Q", take(handle, 8))[0]
                block = struct.unpack("<Q", take(handle, 8))[0]
                remaining = total_params
                for _ in range(nblocks):
                    skip(handle, 4)  # block scale
                    n = min(block, remaining)
                    skip(handle, n)
                    remaining -= n
        else:
            for _ in range(2):  # m and v
                count = struct.unpack("<Q", take(handle, 8))[0]
                skip(handle, count * 4)
        skip(handle, 8)  # sampler_seed
        # Version 7 appends the world size after the Adam state. Older
        # checkpoints are single-rank by construction.
        world_size = struct.unpack("<Q", take(handle, 8))[0] if version >= 7 else 1
    return {
        "version": version,
        "step": step,
        "precision_code": precision_code,
        "num_blocks": num_blocks,
        "layers_per_block": layers_per_block,
        "mtp_loss_weight": mtp_weight,
        "rirope": rirope,
        "world_size": world_size,
    }


def find_resume_checkpoint():
    """Return (path, candidates, source) for a prior session checkpoint."""
    env_path = os.environ.get("FERRISRES_RESUME_CKPT") or os.environ.get("RESUME_CKPT")
    if env_path:
        candidate = Path(env_path).expanduser()
        return (candidate if candidate.is_file() else None, [str(candidate)],
                "env:" + ("FERRISRES_RESUME_CKPT" if os.environ.get("FERRISRES_RESUME_CKPT")
                          else "RESUME_CKPT"))
    candidates = sorted(
        p for p in glob.glob("/kaggle/input/**/frs-s-pretrain*.ckpt", recursive=True)
        if Path(p).is_file()
    )
    # Sorted names are deterministic; when a dataset is versioned only one
    # mount is visible, so this normally collapses to a single path.
    return (Path(candidates[-1]) if candidates else None, candidates, "kaggle_input")


RESUME_CANDIDATES = []
RESUME_SOURCE = None
RESUME = None
RESUME_HEADER = None
RESUME_SKIP_REASON = None
candidate, RESUME_CANDIDATES, resume_origin = find_resume_checkpoint()
if candidate is None:
    log(f"no prior checkpoint found ({resume_origin}); starting a fresh run")
else:
    log(f"resume candidate {candidate} (origin={resume_origin})")
    try:
        RESUME_HEADER = read_checkpoint_header(candidate)
    except Exception as exc:
        RESUME_SKIP_REASON = f"cannot read checkpoint header: {exc}"
    else:
        if RESUME_HEADER["step"] < MIN_RESUME_STEP:
            RESUME_SKIP_REASON = (
                f"below MIN_RESUME_STEP (step {RESUME_HEADER['step']} < "
                f"{MIN_RESUME_STEP}); a smoke artefact must not seed the campaign"
            )
        elif RESUME_HEADER["version"] < 6:
            RESUME_SKIP_REASON = (
                f"checkpoint version {RESUME_HEADER['version']} predates FRTRAIN1 v6, "
                "so it cannot carry MTP"
            )
        elif ATTENTION == "full":
            # A long-context run must not inherit the 8-token BlockLocal
            # attention of the earlier checkpoints, and a full-attention
            # checkpoint has no RiRoPE spec.
            if RESUME_HEADER["mtp_loss_weight"] is None:
                RESUME_SKIP_REASON = "checkpoint v6 has no stored MTP spec"
            elif RESUME_HEADER["rirope"] is not None:
                RESUME_SKIP_REASON = (
                    "checkpoint was trained with RiRoPE "
                    f"{RESUME_HEADER['rirope']}; this is a full-attention run and "
                    "must start fresh"
                )
            else:
                RESUME = candidate
                RESUME_SOURCE = str(candidate)
        elif RESUME_HEADER["mtp_loss_weight"] is None or RESUME_HEADER["rirope"] is None:
            RESUME_SKIP_REASON = (
                "checkpoint v6 has no stored MTP and/or RiRoPE spec; resuming it "
                "would silently train a different shipping architecture"
            )
        else:
            RESUME = candidate
            RESUME_SOURCE = str(candidate)
    if RESUME is not None:
        log(
            f"resuming from step {RESUME_HEADER['step']} with stored "
            f"mtp={RESUME_HEADER['mtp_loss_weight']} "
            f"rirope={RESUME_HEADER['rirope']}"
        )
    else:
        log(f"ignoring resume candidate: {RESUME_SKIP_REASON}; starting fresh")

if RESUME is not None and RESUME_HEADER is not None:
    # The trainer refuses to resume a checkpoint with a different world size
    # than the run requests. When LOCAL_SGD_WORLD was not set explicitly, adopt
    # the recorded world size instead of failing after the build/probe.
    checkpoint_world = int(RESUME_HEADER.get("world_size") or 1)
    if checkpoint_world not in (1, 2):
        fail(
            "resume_world_size",
            f"checkpoint records unsupported world_size={checkpoint_world}",
        )
    if checkpoint_world != LOCAL_SGD_WORLD:
        if _LOCAL_SGD_ENV:
            fail(
                "resume_world_size",
                f"checkpoint records world_size={checkpoint_world} but "
                f"LOCAL_SGD_WORLD={LOCAL_SGD_WORLD} was explicitly set; set "
                f"LOCAL_SGD_WORLD={checkpoint_world} to resume or start fresh",
            )
        log(
            f"checkpoint records world_size={checkpoint_world}; resuming with "
            f"LOCAL_SGD_WORLD={checkpoint_world} (was {LOCAL_SGD_WORLD})"
        )
        LOCAL_SGD_WORLD = checkpoint_world
        STATE["config"]["local_sgd_world"] = LOCAL_SGD_WORLD
        STATE["local_sgd_world_auto_matched"] = checkpoint_world

STATE["resume_lookup"] = {
    "origin": resume_origin,
    "candidates": RESUME_CANDIDATES,
    "selected": RESUME_SOURCE,
    "source_checkpoint_header": RESUME_HEADER,
    "skipped_reason": RESUME_SKIP_REASON,
    "min_resume_step": MIN_RESUME_STEP,
}


# --- host: NVIDIA Vulkan userspace + Rust + build --------------------------

smi = run(["bash", "-lc", "nvidia-smi -L"]).stdout
log(smi.strip())
if "T4" not in smi:
    fail("host", f"no T4 in this session: {smi!r}")
STATE["gpus"] = [line for line in smi.splitlines() if line.strip()]

r = run(
    [
        "bash",
        "-lc",
        "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
        '-o Dpkg::Options::="--force-overwrite" -o Dpkg::Options::="--force-confold" '
        "libnvidia-gl-580-server build-essential pkg-config libssl-dev cmake curl git zstd python3 2>&1 | tail -20",
    ],
    timeout=900,
)
log(f"apt rc={r.returncode}")
if not Path("/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0").exists():
    fail("host", "libGLX_nvidia.so.0 is missing after apt", r.stdout + r.stderr)

icds = sorted(glob.glob("/usr/share/vulkan/icd.d/*nvidia*.json")) or sorted(
    glob.glob("/usr/share/vulkan/icd.d/*.json")
)
if not icds:
    fail("host", "no Vulkan ICD JSON was installed")
ENV = os.environ.copy()
ENV["VK_DRIVER_FILES"] = icds[0]
ENV["VK_ICD_FILENAMES"] = icds[0]
ENV["RUST_LOG"] = "info"
ENV["WGPU_BACKEND"] = "vulkan"
ENV["FERRISRES_ATTN_TILED"] = "1"

if subprocess.run(["bash", "-lc", "command -v cargo"]).returncode != 0:
    r = run(
        ["bash", "-lc", "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"],
        timeout=900,
    )
    if r.returncode != 0:
        fail("rust", "rustup install failed", r.stdout + r.stderr)
ENV["PATH"] = str(Path.home() / ".cargo" / "bin") + ":" + ENV.get("PATH", "")
log(run(["bash", "-lc", "rustc --version && cargo --version"], env=ENV).stdout.strip())

clone_started = time.time()
if not REPO.exists():
    r = run(["git", "clone", "--branch", BRANCH, "--depth", "80", REPO_URL, str(REPO)], timeout=900)
    if r.returncode != 0:
        fail("clone", "git clone failed", r.stdout + r.stderr)
r = run(["git", "-C", str(REPO), "checkout", "--detach", PINNED_COMMIT], timeout=600)
if r.returncode != 0:
    fail("clone", f"cannot check out pinned commit {PINNED_COMMIT}", r.stdout + r.stderr)
head = run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).stdout.strip()
STATE["commit"] = head
STATE["commit_subject"] = run(["git", "-C", str(REPO), "log", "-1", "--format=%s"]).stdout.strip()
log(f"commit {head} {STATE['commit_subject']}")
if head != PINNED_COMMIT:
    fail("clone", f"checked out {head}, expected pinned {PINNED_COMMIT}")
WALL["clone_seconds"] = round(time.time() - clone_started, 1)

TOKENIZER = REPO / TOKENIZER_REL
if not TOKENIZER.exists():
    fail("tokenizer", f"missing tokenizer artefact {TOKENIZER}")
tokenizer_sha = sha256_file(TOKENIZER)
STATE["tokenizer"] = str(TOKENIZER.relative_to(REPO))
STATE["tokenizer_sha256"] = tokenizer_sha
if tokenizer_sha != EXPECTED_TOKENIZER_SHA:
    fail("tokenizer", f"tokenizer.json sha256 {tokenizer_sha} != {EXPECTED_TOKENIZER_SHA}")
WALL["setup_seconds"] = round(time.time() - T0, 1)

BIN = WORK / "ferrisres"
build_env = ENV.copy()
build_env.update({
    "CARGO_PROFILE_RELEASE_DEBUG": "false",
    "CARGO_PROFILE_RELEASE_LTO": "false",
    "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "16",
    "CARGO_PROFILE_RELEASE_INCREMENTAL": "false",
    "CARGO_TARGET_DIR": "/tmp/ferrisres-target",
})
LOG_DIR.mkdir(parents=True, exist_ok=True)
t = time.time()
r = subprocess.run(
    ["cargo", "build", "--release", "--bin", "ferrisres"],
    cwd=str(REPO), env=build_env, capture_output=True, text=True,
)
(LOG_DIR / "build.log").write_text(r.stdout + r.stderr)
log(f"build rc={r.returncode} in {time.time() - t:.0f}s")
if r.returncode != 0:
    fail("build", "cargo build failed", r.stdout + r.stderr)
built = Path("/tmp/ferrisres-target/release/ferrisres")
if not built.exists():
    fail("build", f"expected binary missing at {built}")
shutil.copy2(built, BIN)
BIN.chmod(0o755)
build_elapsed = round(time.time() - t, 1)
WALL["build_seconds"] = build_elapsed
STATE["build_seconds"] = build_elapsed

# --- parity gate: all five GPU/CPU parity cases ----------------------------

parity_env = {
    **build_env,
    **{k: ENV[k] for k in ("VK_ICD_FILENAMES", "VK_DRIVER_FILES", "WGPU_BACKEND", "RUST_LOG", "FERRISRES_ATTN_TILED")},
}
parity_started = time.time()
parity = run(
    ["cargo", "test", "--release", "--test", "gpu_train_parity", "--", "--ignored", "--nocapture"],
    cwd=str(REPO), env=parity_env, timeout=2400,
)
WALL["parity_seconds"] = round(time.time() - parity_started, 1)
parity_text = clean(parity.stdout + parity.stderr)
(LOG_DIR / "parity.log").write_text(parity_text)
log(f"parity rc={parity.returncode}")
print(parity_text[-4000:], flush=True)
STATE["parity_rc"] = parity.returncode
if parity.returncode != 0:
    fail("parity", "gpu_train_parity failed on the T4", parity_text)
passed_m = re.search(r"test result: ok\. (\d+) passed", parity_text)
STATE["parity_passed"] = int(passed_m.group(1)) if passed_m else None
# The exit code is the authority; the streamed log can omit the count line.
if passed_m and int(passed_m.group(1)) < 3:
    fail("parity", f"only {passed_m.group(1)} parity tests ran", parity_text)
log(f"parity passed (rc=0, count={STATE['parity_passed']})")

data_started = time.time()
help_text = run([str(BIN), "train", "--help"], env=ENV).stdout
for flag in ("--mtp-loss-weight", "--rirope-block-size", "--precision", "--device",
             "--chat-template", "--val-data", "--tokens", "--data-format", "--resume"):
    if flag not in help_text:
        fail("build", f"binary has no {flag} in `train --help`", help_text)

probe = run([str(BIN), "devices", "--json"], env=ENV)
try:
    text = clean(probe.stdout)
    devs = json.loads(text[text.find("["):])
except Exception as exc:
    fail("gpu", f"cannot parse `devices --json`: {exc}", probe.stdout + probe.stderr)
t4 = [d for d in devs if "T4" in d.get("name", "") and not d.get("software")]
vulkan_t4 = [d for d in t4 if str(d.get("backend", "")).lower() == "vulkan"]
if not vulkan_t4:
    fail("gpu", f"no Vulkan T4 adapter: {devs}")
usable = [d for d in devs if not d.get("software")]
ENV["WGPU_ADAPTER_INDEX"] = str(usable.index(vulkan_t4[0]))
STATE["adapter"] = vulkan_t4[0]
log(f"adapter WGPU_ADAPTER_INDEX={ENV['WGPU_ADAPTER_INDEX']}: {vulkan_t4[0]['name']}")
log(f"FERRISRES_ATTN_TILED={ENV['FERRISRES_ATTN_TILED']}")

# --- data: agentic text tokenized by the Rust builder ----------------------

r = run(
    [sys.executable, "scripts/agentic_corpus/generate.py", "--out", str(AGENTIC),
     "--target-bytes", str(GENERATE_BYTES)],
    cwd=str(REPO), env=ENV, timeout=1800,
)
(LOG_DIR / "corpus-generate.log").write_text(r.stdout + r.stderr)
log(f"corpus generate rc={r.returncode}")
if r.returncode != 0:
    fail("data", "agentic corpus generation failed", r.stdout + r.stderr)

# Verified agentic-loop task->workflow pairs, attached as a dataset. These are
# the only domain examples checked against the real harness (the shipped
# workflows already parse and validate in CI); the templates are synthetic.
procedure_files = (
    sorted(glob.glob("/kaggle/input/**/agentic_procedure.jsonl", recursive=True))
    or sorted(glob.glob("/kaggle/input/**/workflow_pairs.jsonl", recursive=True))
)
STATE["agentic_procedure"] = procedure_files
if procedure_files:
    added = 0
    with (AGENTIC / "train.jsonl").open("a") as out, \
            open(procedure_files[0], encoding="utf-8") as src:
        for line in src:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "text" not in record:
                continue
            out.write(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                 separators=(",", ":")) + "\n")
            added += 1
    STATE["agentic_procedure_records_added"] = added
    log(f"agentic procedure: {added} records appended to the agentic training text")
else:
    log("no agentic_procedure.jsonl/workflow_pairs.jsonl under /kaggle/input; templates only")



def text_only(src: Path, dst: Path) -> int:
    """Keep only `{"text": ...}` records; corpus build needs one shape/file."""
    kept = 0
    with src.open() as reader, dst.open("w") as writer:
        for line in reader:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "text" not in record:
                continue
            writer.write(json.dumps({"text": record["text"]}, ensure_ascii=False,
                                    sort_keys=True, separators=(",", ":")) + "\n")
            kept += 1
    return kept


train_text = AGENTIC / "train-text.jsonl"
train_records = text_only(AGENTIC / "train.jsonl", train_text)

# The validator splits by document hash. One val file with val=0.999999 could
# land in train by chance, so write each val record as its own .txt document:
# the builder then has ~N independent hashes and at least one lands in val.
val_docs = AGENTIC / "val-docs"
if val_docs.exists():
    shutil.rmtree(val_docs)
val_docs.mkdir(parents=True)
val_records = 0
with (AGENTIC / "val.jsonl").open() as reader:
    for line in reader:
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        if "text" not in record:
            continue
        (val_docs / f"{val_records:05d}.txt").write_text(record["text"], encoding="utf-8")
        val_records += 1
STATE["agentic_text_records"] = {"train": train_records, "val": val_records}
log(f"agentic text records: train={train_records} val={val_records}")
if train_records == 0 or val_records == 0:
    fail("data", "the agentic text slice is empty")


def write_plan(path: Path, name: str, source: Path, val_fraction: float, *,
               seq_len: int = 1, licence: str = "AGPL-3.0-or-later",
               revision: str = "0.2.0"):
    plan = {
        "name": name,
        "version": "0.1.0",
        "seq_len": seq_len,
        "seed": 20261207,
        "tokenizer": {"kind": "bpe", "path": str(TOKENIZER)},
        "sources": [{
            "id": name,
            "kind": "local",
            "path": str(source),
            "licence": licence,
            "revision": revision,
            "weight": 1.0,
        }],
        "split": {"val": val_fraction, "heldout": 0.0},
    }
    path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")


def corpus_build(plan_path: Path, out_dir: Path, timeout: int = 1800):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    r = run([str(BIN), "corpus", "build", "--plan", str(plan_path), "--out", str(out_dir)],
            cwd=str(REPO), env=ENV, timeout=timeout)
    (LOG_DIR / f"corpus-build-{out_dir.name}.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        fail("data", f"corpus build failed for {out_dir.name}", r.stdout + r.stderr)
    manifest = json.loads((out_dir / "manifest.json").read_text())
    if manifest["tokenizer"]["sha256"] != EXPECTED_TOKENIZER_SHA:
        fail("data", f"{out_dir} was not built with tokenizer 0.2.0", json.dumps(manifest["tokenizer"]))
    return manifest


train_plan = AGENTIC / "train-plan.json"
val_plan = AGENTIC / "val-plan.json"
write_plan(train_plan, "frs-s-agentic-train", train_text, 0.0)
write_plan(val_plan, "frs-s-agentic-val", val_docs, 0.999999)
train_manifest = corpus_build(train_plan, AGENTIC / "train-packed")
val_manifest = corpus_build(val_plan, AGENTIC / "val-packed")
agentic_train_path = AGENTIC / "train-packed" / "shards" / "train-00000.bin"
agentic_val_path = AGENTIC / "val-packed" / "shards" / "val-00000.bin"
STATE["agentic_tokens"] = {
    "train": train_manifest["counts"]["tokens_by_split"].get("train"),
    "val": val_manifest["counts"]["tokens_by_split"].get("val"),
}
log(f"agentic packed tokens: {STATE['agentic_tokens']}")
if not agentic_train_path.exists() or not agentic_val_path.exists():
    fail("data", "corpus build did not write the expected shard names")

def find_prebuilt_general():
    """Return an attached, already-packed general shard, or None.

    The Common Pile slice is packed once (CPU, no GPU quota) and uploaded as a
    dataset. Building it inside every training session costs 20-40 minutes and
    is pure waste over four sessions.
    """
    for pattern in (
        "/kaggle/input/ferrisres-common-pile-packed/shards/train-00000.bin",
        "/kaggle/input/**/common-pile-packed/shards/train-00000.bin",
        "/kaggle/input/**/shards/train-00000.bin",
    ):
        hits = sorted(glob.glob(pattern, recursive=True))
        if hits:
            return Path(hits[0])
    return None


PREBUILT_GENERAL = find_prebuilt_general()
# The summary is assembled after this branch, and the prebuilt path skips the
# tokenisation block that used to bind these two names. Bind them here so a
# prebuilt shard cannot crash the summary with a NameError (smoke v11 did).
estimated_general_tokens = None
measured_general_tokens = None
if PREBUILT_GENERAL is not None:
    general_train_path = PREBUILT_GENERAL
    # A packed shard is little-endian u16, so its size is exactly twice its
    # token count. This is a measurement of this file, not an estimate.
    measured_general_tokens = PREBUILT_GENERAL.stat().st_size // 2
    STATE["general"] = {
        "source": str(PREBUILT_GENERAL),
        "prebuilt": True,
        "dataset": "common-pile-packed",
        "train_tokens": measured_general_tokens,
    }
    log(f"general corpus: prebuilt shard {PREBUILT_GENERAL}; skipping tokenization")
else:
    # --- general text: re-tokenize pile-60k with 0.2.0, then mix ----------------

    # The 208M shard is deliberately not used: its 18-special tokenizer hash does
    # not match 0.2.0, so its ids are a different vocabulary. Use raw text.
    corpora = sorted(glob.glob("/kaggle/input/**/corpus.txt", recursive=True))
    if not corpora:
        fail(
            "data",
            "no /kaggle/input/**/corpus.txt; attach sectionme/ferrisres-pile-60k. "
            "Do not attach ferrisres-corpus-208m-32k (incompatible tokenizer).",
        )
    GENERAL_CORPUS = Path(corpora[0])
    general_bytes_raw = GENERAL_CORPUS.stat().st_size
    estimated_general_tokens = int(round(
        general_bytes_raw * GENERAL_TOKENS_PER_BYTE_ESTIMATE
    ))
    log(
        f"general corpus {GENERAL_CORPUS} ({general_bytes_raw} bytes); "
        f"estimating ~{estimated_general_tokens} tokens at "
        f"{GENERAL_TOKENS_PER_BYTE_ESTIMATE} tok/byte (estimate until tokenized)"
    )
    STATE["general"] = {
        "dataset": GENERAL_DATASET,
        "source": str(GENERAL_CORPUS),
        "bytes": general_bytes_raw,
        "retokenized_with_0_2_0": True,
        "tokens_per_byte_estimate": GENERAL_TOKENS_PER_BYTE_ESTIMATE,
        "estimated_tokens": estimated_general_tokens,
    }

    general_plan = GENERAL / "general-plan.json"
    write_plan(
        general_plan,
        "frs-s-general-pile60k",
        GENERAL_CORPUS,
        0.0,
        seq_len=SEQ_LEN,
        licence=GENERAL_LICENCE,
        revision=GENERAL_REVISION,
    )
    general_manifest = corpus_build(general_plan, GENERAL / "packed", timeout=3600)
    general_train_path = GENERAL / "packed" / "shards" / "train-00000.bin"
    if not general_train_path.exists():
        fail("data", "corpus build did not write the general train shard")
    measured_general_tokens = int(
        general_manifest["counts"]["tokens_by_split"].get("train") or 0
    )
    if measured_general_tokens <= 0:
        fail(
            "data",
            "the general corpus produced zero train tokens (the builder may have "
            "dropped the file as a secret/duplicate/invalid-utf8 document)",
            json.dumps(general_manifest.get("counts", {}), indent=2),
        )
    tokens_per_byte = (
        measured_general_tokens / general_bytes_raw if general_bytes_raw else None
    )
    STATE["general"].update({
        "train_tokens": measured_general_tokens,
        "tokens_per_byte": round(tokens_per_byte, 6) if tokens_per_byte else None,
        "plan_seq_len": SEQ_LEN,
        "licence": GENERAL_LICENCE,
        "revision": GENERAL_REVISION,
        "manifest": str(GENERAL / "packed" / "manifest.json"),
    })
    log(
        f"general tokenized: {measured_general_tokens} tokens, "
        f"{tokens_per_byte:.6f} tok/byte"
    )


# Mix through the shared, stdlib-only script; it re-checks the 0.2.0 hash,
# rejects ids outside the vocab, carves the general val shard from the stream
# tail, and writes the manifest. Agentic val is placed first so the fixed
# first-N val windows include both sources.
mix_cmd = [
    sys.executable, "scripts/agentic_corpus/mix_and_pack.py",
    "--general-train", str(general_train_path),
    "--agentic-train", str(agentic_train_path),
    "--agentic-val", str(agentic_val_path),
    "--tokenizer", str(TOKENIZER),
    "--vocab", "32768",
    "--agentic-fraction", str(AGENTIC_FRACTION),
    "--val-tokens", str(VAL_TOKENS),
    "--general-licence", GENERAL_LICENCE,
    "--agentic-licence", "AGPL-3.0-or-later",
    "--name", "frs-s-mixed-pile60k-agentic",
    "--version", "0.1.0",
    "--out", str(MIXED),
]
r = run(mix_cmd, cwd=str(REPO), env=ENV, timeout=1800)
(LOG_DIR / "mix.log").write_text(r.stdout + r.stderr)
log(f"mix rc={r.returncode}")
if r.returncode != 0:
    fail("data", "mix_and_pack.py failed", r.stdout + r.stderr)
mixed_manifest = json.loads((MIXED / "manifest.json").read_text())
if mixed_manifest["tokenizer"]["sha256"] != EXPECTED_TOKENIZER_SHA:
    fail("data", "the mixed shard was not built with tokenizer 0.2.0",
         json.dumps(mixed_manifest["tokenizer"]))


def read_shard(path):
    data = Path(path).read_bytes()
    if len(data) % 2 != 0 or not data:
        fail("data", f"{path}: invalid u16 shard (bytes={len(data)})")
    ids = array.array("H")
    ids.frombytes(data)
    if ids and max(ids) >= 32768:
        fail("data", f"{path}: id {max(ids)} >= vocab 32768")
    return data


train_path = MIXED / "shards" / "train-00000.bin"
val_path = MIXED / "shards" / "val-00000.bin"
train_bytes = read_shard(train_path)
val_bytes = read_shard(val_path)
if train_bytes == val_bytes:
    fail("data", "mixed train and val shards are byte-identical")
train_sha = hashlib.sha256(train_bytes).hexdigest()
val_sha = hashlib.sha256(val_bytes).hexdigest()
STATE["mix"] = mixed_manifest["mix"]
STATE["mixed"] = {
    "train": str(train_path),
    "val": str(val_path),
    "train_sha256": train_sha,
    "val_sha256": val_sha,
    "manifest": str(MIXED / "manifest.json"),
    "manifest_train_sha256": mixed_manifest["outputs"][0]["sha256"],
}
if mixed_manifest["outputs"][0]["sha256"] != train_sha:
    fail("data", "mixed train shard sha256 does not match its manifest")
log(
    f"mixed train {mixed_manifest['mix']['train_tokens']} tokens; "
    f"val {mixed_manifest['mix']['val_tokens']} tokens "
    f"(agentic {mixed_manifest['mix']['agentic_fraction_realised']:.4%})"
)
WALL["dataload_seconds"] = round(time.time() - data_started, 1)

# --- the run: fresh 111M f32 GPU training with MTP + RiRoPE ----------------

TIMING_RE = re.compile(
    r"step timing: total=([0-9.]+)ms fwd=([0-9.]+) bwd=([0-9.]+) acc=([0-9.]+) "
    r"adam=([0-9.]+) reset=([0-9.]+) refresh=([0-9.]+) \(.*?\) ckpt=([0-9.]+)"
)
EXCHANGE_RE = re.compile(r"\bexchange=([0-9.]+)")
LOSS_RE = re.compile(r"step (\d+)/(\d+) loss=([0-9.eE+-]+)")
VAL_RE = re.compile(r"step (\d+)/(\d+) val_loss=([0-9.eE+-]+)")
CKPT_RE = re.compile(r"Checkpoint saved: step=(\d+) path=(.+)$")
RESUMED_RE = re.compile(r"Training summary: resumed_from=(\d+)")
PARAMS_RE = re.compile(r"^parameters: (\d+) \(hidden")
FIELDS = ["total", "fwd", "bwd", "acc", "adam", "reset", "refresh", "ckpt"]


def train_cmd(batch_size, token_target, output, checkpoint_every, log_every,
              resume=None):
    cmd = [
        str(BIN), "train",
        "--data", str(train_path),
        "--data-format", "tokens",
        "--vocab", "32768",
        "--chat-template", "agentic",
        "--hidden-dim", "768",
        "--num-blocks", "8",
        "--block-size", "1",
        "--heads", "16",
        "--kv-heads", "1",
        "--head-dim", "48",
        "--intermediate", "2048",
        "--visits", "2",
        "--experts", "2",
        "--tie-embeddings",
        "--precision", "f32",
        "--seq-len", str(SEQ_LEN),
        "--batch-size", str(batch_size),
        "--learning-rate", "3e-4",
        "--tokens", str(token_target),
        "--seed", "42",
        "--checkpoint-every", str(checkpoint_every),
        # Keep the barrier longer than a checkpoint write; see EXCHANGE_TIMEOUT_SEC.
        "--exchange-timeout", str(EXCHANGE_TIMEOUT_SEC),
        "--output", str(output),
        "--log-every", str(log_every),
        "--device", "gpu",
        "--val-data", str(val_path),
        "--val-every", str(VAL_EVERY),
        "--val-windows", str(VAL_WINDOWS),
        "--target-params", "111000000",
        "--moe-load-balance-weight", str(MOE_LOAD_BALANCE_WEIGHT),
    ]
    if resume is None:
        # A fresh run creates the MTP module. RiRoPE is a training decision:
        # the orchestrator needs the full 4096-token window, so a full-attention
        # run does not pass --rirope-block-size at all.
        cmd += ["--mtp-loss-weight", str(MTP_WEIGHT)]
        if ATTENTION != "full":
            cmd += ["--rirope-block-size", str(RIROPE_BLOCK)]
    else:
        # v6 resume inherits MTP weight and the full RiRoPE spec (including
        # anchor_stride) from the checkpoint. Passing only --rirope-block-size
        # could mismatch a stored anchor stride, so omit both feature flags and
        # let `ensure_checkpoint_features` restore the exact training spec.
        cmd += ["--resume", str(resume)]
    if LOCAL_SGD_WORLD > 1:
        # `workers` spawns one child per adapter, sets WGPU_ADAPTER_INDEX and
        # appends `--rank i --world-size N` to the child command. The exchange
        # directory defaults to /dev/shm. Average whole f32 weights every
        # AVERAGE_EVERY local steps.
        cmd += ["--average-every", str(AVERAGE_EVERY)]
        # Everything after `--` is the child program and its argv. The program
        # must be the binary itself: `workers` does not resolve a bare `train`
        # subcommand, and passing one fails with "could not start train".
        cmd = [
            str(BIN), "workers",
            "--world-size", str(LOCAL_SGD_WORLD),
            "--evidence-dir", str(WORK / "evidence"),
            "--",
        ] + cmd
    return cmd


def summarise(losses, vals, timings, batch_size):
    steady = timings[1:] if len(timings) > 1 else timings
    med = {k: round(statistics.median([s[k] for s in steady]), 3) for k in FIELDS} if steady else {}
    no_ckpt = [s for s in steady if s.get("ckpt", 0.0) < 500.0] or steady
    med_no_ckpt = (
        {k: round(statistics.median([s[k] for s in no_ckpt]), 3) for k in FIELDS}
        if no_ckpt else {}
    )
    s_per_step = round(med["total"] / 1e3, 3) if med.get("total") else None
    s_per_step_excl = round(med_no_ckpt["total"] / 1e3, 3) if med_no_ckpt.get("total") else None
    tokens_per_step = batch_size * SEQ_LEN
    return {
        "batch_size": batch_size,
        "seq_len": SEQ_LEN,
        "tokens_per_step": tokens_per_step,
        "median_ms_steady": med,
        "s_per_step": s_per_step,
        "tokens_per_s": round(tokens_per_step / s_per_step, 2) if s_per_step else None,
        "median_ms_steady_excl_ckpt": med_no_ckpt,
        "s_per_step_excl_ckpt": s_per_step_excl,
        "tokens_per_s_excl_ckpt": (
            round(tokens_per_step / s_per_step_excl, 2) if s_per_step_excl else None
        ),
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "val_first": vals[0] if vals else None,
        "val_last": vals[-1] if vals else None,
        "losses": losses,
        "vals": vals,
        "timings": timings,
    }


def loss_guard_verdict(losses, vals):
    """Decide whether the run regressed; never decide from one noisy batch.

    Session 2 failed its post-run guard on `step 1354 loss 4.264 -> step 1499
    loss 4.408`, two single batch losses ~145 steps apart, while validation
    improved (5.467 @1300 -> 5.447 @1400). A batch loss moves with the window
    it happens to see, so it cannot answer "did the run learn".

    Prefer validation loss when at least two validations exist: each is a
    `VAL_WINDOWS`-window average on held-out data, and the guard fails only
    when the last is more than `VAL_REGRESSION_TOLERANCE` (10 %) above the
    first. Otherwise compare the median of the first and last
    `LOSS_GUARD_WINDOW` (20) train losses, which a spike cannot move, and fail
    only above `TRAIN_MEDIAN_TOLERANCE` (25 %).

    Returns `(ok, message, detail)`: the message is the log line and the detail
    is what `STATE["loss_guard"]` records.
    """
    if len(vals) >= 2:
        first = float(vals[0]["val_loss"])
        last = float(vals[-1]["val_loss"])
        change = (last - first) / first if first > 0 else 0.0
        ok = change <= VAL_REGRESSION_TOLERANCE
        detail = {
            "basis": "validation",
            "validations": len(vals),
            "val_first": first,
            "val_last": last,
            "val_first_step": int(vals[0]["step"]),
            "val_last_step": int(vals[-1]["step"]),
            "relative_change": round(change, 4),
            "tolerance": VAL_REGRESSION_TOLERANCE,
            "regressed": not ok,
        }
        verdict = (
            "no regression" if ok else
            f"regression {change:+.1%} exceeds the "
            f"{VAL_REGRESSION_TOLERANCE:.0%} tolerance"
        )
        return ok, f"val {first:.2f} -> {last:.2f}, {verdict}", detail
    if not losses:
        return True, "no losses to judge", {"basis": "none"}
    head = losses[:LOSS_GUARD_WINDOW]
    tail = losses[-LOSS_GUARD_WINDOW:]
    first = statistics.median([row["loss"] for row in head])
    last = statistics.median([row["loss"] for row in tail])
    change = (last - first) / first if first > 0 else 0.0
    ok = change <= TRAIN_MEDIAN_TOLERANCE
    detail = {
        "basis": "train_median",
        "validations": len(vals),
        "window": LOSS_GUARD_WINDOW,
        "train_first_median": round(first, 6),
        "train_last_median": round(last, 6),
        "train_first_step": int(head[0]["step"]),
        "train_last_step": int(tail[-1]["step"]),
        "relative_change": round(change, 4),
        "tolerance": TRAIN_MEDIAN_TOLERANCE,
        "regressed": not ok,
    }
    verdict = (
        "no regression" if ok else
        f"regression {change:+.1%} exceeds the "
        f"{TRAIN_MEDIAN_TOLERANCE:.0%} tolerance"
    )
    return ok, f"train median {first:.2f} -> {last:.2f}, {verdict}", detail


def probe_batch(batch_size):
    """Train for a couple of logged steps, then stop; keep no final checkpoint."""
    output = Path(f"/tmp/frs-s-pretrain-probe-b{batch_size}.ckpt")
    cmd = train_cmd(batch_size, batch_size * SEQ_LEN * 4, output, 0, 1)
    # A probe does not need validation; drop each flag and its value.
    cleaned, skip = [], 0
    for value in cmd:
        if skip:
            skip -= 1
            continue
        if value in ("--val-data", "--val-every", "--val-windows"):
            skip = 1
            continue
        cleaned.append(value)
    cmd = cleaned
    log("PROBE " + " ".join(cmd))
    losses, vals, timings = [], [], []
    started = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=ENV)
    with (LOG_DIR / f"probe-b{batch_size}.log").open("w") as lf:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = clean(raw.rstrip("\n"))
            lf.write(line + "\n")
            lf.flush()
            print(line, flush=True)
            lm = LOSS_RE.search(line)
            if lm:
                losses.append({"step": int(lm.group(1)), "total": int(lm.group(2)),
                               "loss": float(lm.group(3))})
            tm = TIMING_RE.search(line)
            if tm:
                timings.append({k: float(v) for k, v in zip(FIELDS, tm.groups())})
            if len(timings) >= 2 or time.time() - started > PROBE_SECONDS:
                proc.terminate()
                break
    try:
        proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
    finite = bool(losses) and all(
        row["loss"] == row["loss"] and abs(row["loss"]) != float("inf") for row in losses
    )
    ok = bool(timings) and bool(losses) and finite
    summary = summarise(losses, vals, timings, batch_size)
    log(f"probe batch={batch_size} ok={ok} s/step={summary['s_per_step']} "
        f"tokens/s={summary['tokens_per_s']}")
    return {**{k: v for k, v in summary.items() if k not in ("losses", "vals", "timings")},
            "ok": ok, "log": str(LOG_DIR / f"probe-b{batch_size}.log")}


probes, chosen = [], None
if FIXED_BATCH_SIZE > 0:
    chosen = FIXED_BATCH_SIZE
    STATE["batch_probe"] = "skipped"
    log(f"FIXED_BATCH_SIZE={chosen}; skipping the batch throughput probe")
else:
    for batch in (8, 4, 2, 1):
        result = probe_batch(batch)
        probes.append(result)
        STATE["batch_probes"] = probes
        write_state()
        if result["ok"]:
            chosen = batch
            break
    STATE["batch_probe"] = "ran"
if chosen is None:
    fail("probe", "no batch size trained; see probe logs", json.dumps(probes, indent=2))
STATE["chosen_batch_size"] = chosen
log(f"chosen batch size {chosen}")

def ensure_kaggle_credentials():
    """Make the Kaggle CLI usable inside the kernel.

    The 5.5 h run could not upload because the kernel had no credentials, so a
    multi-session run could not resume. Kaggle injects no API token into a
    script by default, but the notebook Secrets are reachable through
    `kaggle_secrets`. Read `KAGGLE_USERNAME`/`KAGGLE_KEY` from the environment
    first, then from Secrets, and write `~/.kaggle/kaggle.json` (0600).

    Returns (ok, source). Never raises.
    """
    user = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")
    source = "environment"
    if not (user and key):
        try:
            from kaggle_secrets import UserSecretsClient

            client = UserSecretsClient()
            user = client.get_secret("KAGGLE_USERNAME")
            key = client.get_secret("KAGGLE_KEY")
            source = "kaggle_secrets"
        except Exception as exc:  # not on Kaggle, no secret, or no permission
            STATE["kaggle_credentials_error"] = repr(exc)
    if not (user and key):
        # Kaggle Secrets are unreachable from this account's kernels (measured
        # 2026-12-11: ConnectionError in both script and notebook types). The
        # owner-only dataset `ferrisres-kaggle-credentials` carries kaggle.json;
        # read it, never log it.
        found = sorted(glob.glob("/kaggle/input/**/kaggle.json", recursive=True))
        STATE["kaggle_credentials_files"] = found
        for candidate in found:
            try:
                data = json.loads(Path(candidate).read_text())
            except Exception as exc:
                STATE.setdefault("kaggle_credentials_dataset_errors", []).append(repr(exc))
                continue
            if data.get("username") and data.get("key"):
                user = data["username"]
                key = data["key"]
                source = f"dataset:{candidate}"
                break
    if not (user and key):
        return False, "missing"
    path = Path.home() / ".kaggle" / "kaggle.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"username": user, "key": key}))
    os.chmod(path, 0o600)
    os.environ["KAGGLE_USERNAME"] = user
    os.environ["KAGGLE_KEY"] = key
    return True, source


MAX_CONSECUTIVE_UPLOAD_FAILURES = 3


def checkpoint_upload_due(now, last_upload, upload_every_sec, retry_pending):
    """True when a periodic upload is due at this checkpoint boundary.

    A failed upload sets retry_pending so the next checkpoint retries instead
    of waiting a full `UPLOAD_EVERY_SEC`.
    """
    return bool(retry_pending) or (now - last_upload >= upload_every_sec)


def note_upload_result(upload, now, consecutive_failures):
    """Update upload scheduling state after an attempt.

    Returns (last_upload, retry_pending, consecutive_failures). A successful
    upload clears the retry and resets the failure count. An attempted but
    failed upload retries at the next checkpoint. A skipped upload (missing
    credentials or CLI) waits for the normal interval and does not count.
    """
    if upload.get("ok"):
        return now, False, 0
    if not upload.get("attempted"):
        return now, False, consecutive_failures
    return now, True, consecutive_failures + 1


def upload_failure_escalation(consecutive_failures):
    """Return a loud line once consecutive upload attempts reach the limit."""
    if consecutive_failures < MAX_CONSECUTIVE_UPLOAD_FAILURES:
        return None
    return (
        f"PERSISTENT UPLOAD FAILURE: {consecutive_failures} consecutive "
        "checkpoint uploads failed; see the `upload failed:` lines above. "
        "Training continues and the final upload still runs, but prepare to "
        "download the checkpoint from kernel output."
    )


def maybe_publish_checkpoint():
    """Best-effort Kaggle dataset version so the next session can resume.

    Never fails the run: missing CLI/credentials, a private dataset that does
    not exist yet, or a network error all leave the checkpoint in
    /kaggle/working and log the exact commands a human can run.
    """
    dataset_dir = WORK / "frs-s-ckpt-dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    published_ckpt = dataset_dir / "frs-s-pretrain.ckpt"
    staging_ckpt = dataset_dir / ".frs-s-pretrain.ckpt.staging"
    if staging_ckpt.exists():
        staging_ckpt.unlink()
    # Copy to a separate staging path before replacing: a previous background
    # upload may have hardlinked published_ckpt to CKPT, and copying over that
    # path directly would truncate the live checkpoint inode.
    shutil.copy2(CKPT, staging_ckpt)
    staging_ckpt.replace(published_ckpt)
    shutil.copy2(SUMMARY, dataset_dir / "frs-s-pretrain-summary.json")
    (dataset_dir / "dataset-metadata.json").write_text(json.dumps({
        "title": "FerrisRes frs s pretrain checkpoint",
        "id": CKPT_DATASET_SLUG,
        "licenses": [{"name": "other"}],
    }, indent=2, sort_keys=True) + "\n")
    message = (
        f"frs-s pretrain step {STATE.get('checkpoint_header', {}).get('step', '?')} "
        f"resumed_from={STATE.get('resumed_from', 0)}"
    )
    # `--delete-old-versions` is deliberate retention: this kernel owns
    # CKPT_DATASET_SLUG, so the delete removes only this kernel's own previous
    # version. One owner per slug is what makes that bounded behaviour safe.
    version_cmd = (
        f"kaggle datasets version -p {dataset_dir} -m \"{message}\" "
        "--dir-mode zip --delete-old-versions"
    )
    create_cmd = f"kaggle datasets create -p {dataset_dir} --dir-mode zip"
    upload = {
        "dataset": CKPT_DATASET_SLUG,
        "directory": str(dataset_dir),
        "checkpoint": str(published_ckpt),
        "version_command": version_cmd,
        "create_command": create_cmd,
        "attempted": False,
        "ok": False,
    }
    has_credentials = bool(
        os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
    ) or (Path.home() / ".kaggle" / "kaggle.json").is_file()
    kaggle_cli = shutil.which("kaggle")
    if not has_credentials:
        upload["reason"] = "no KAGGLE_USERNAME/KAGGLE_KEY and no ~/.kaggle/kaggle.json"
    elif not kaggle_cli:
        upload["reason"] = "kaggle CLI is not installed in this image"
    else:
        upload["attempted"] = True
        r = run([kaggle_cli, "datasets", "version", "-p", str(dataset_dir),
                 "-m", message, "--dir-mode", "zip", "--delete-old-versions"],
                env=ENV, timeout=1200)
        upload["version_rc"] = r.returncode
        upload["version_tail"] = (r.stdout + r.stderr)[-2000:]
        if r.returncode == 0:
            upload["ok"] = True
        else:
            detail = (r.stdout + r.stderr)[-600:]
            detail = " | ".join(
                line.strip() for line in detail.splitlines() if line.strip()
            )
            log(f"upload failed: datasets version rc={r.returncode}: "
                f"{detail or '<no output>'}")
            # First run on a new slug: the dataset does not exist yet, so
            # `version` failed. Create it; a later session takes the version
            # path. `datasets create` never overwrites: Kaggle rejects a create
            # for an existing slug, so this fallback cannot replace another
            # kernel's dataset.
            log("dataset version failed; trying `datasets create` for the first upload")
            r = run([kaggle_cli, "datasets", "create", "-p", str(dataset_dir),
                     "--dir-mode", "zip"], env=ENV, timeout=1200)
            upload["create_rc"] = r.returncode
            upload["create_tail"] = (r.stdout + r.stderr)[-2000:]
            upload["ok"] = r.returncode == 0
            if r.returncode != 0:
                detail = (r.stdout + r.stderr)[-600:]
                detail = " | ".join(
                    line.strip() for line in detail.splitlines() if line.strip()
                )
                log(f"upload failed: datasets create rc={r.returncode}: "
                    f"{detail or '<no output>'}")
    if upload["ok"]:
        log(f"checkpoint published to Kaggle dataset {CKPT_DATASET_SLUG}")
    else:
        if upload.get("reason"):
            log(f"checkpoint not uploaded: {upload['reason']}")
        log("restore next session: attach the checkpoint dataset, or set "
            f"FERRISRES_RESUME_CKPT=/kaggle/input/<dataset>/frs-s-pretrain.ckpt")
        log(f"manual upload: {version_cmd}")
        log(f"first upload:  {create_cmd}")
    STATE["checkpoint_upload"] = upload
    write_state()


def timed_publish_checkpoint(final=False):
    """Synchronous publish wrapper; records the wall time it blocks the loop."""
    started = time.time()
    maybe_publish_checkpoint()
    elapsed = time.time() - started
    WALL["upload_seconds"] += elapsed
    WALL["upload_blocked_seconds"] += elapsed
    upload = STATE.get("checkpoint_upload") or {}
    if upload.get("attempted"):
        WALL["upload_count"] += 1
        if not upload.get("ok"):
            WALL["upload_failure_count"] += 1
    else:
        WALL["upload_skipped_count"] += 1
    if final:
        WALL["final_upload_seconds"] += elapsed
    write_state()
    return upload


_BG_UPLOAD = None


def stage_checkpoint_dataset():
    """Snapshot CKPT/SUMMARY into the dataset directory for a background upload.

    `os.link` is a zero-copy snapshot of the checkpoint inode: the trainer's
    next save writes a temp file and renames it over CKPT, so the staged link
    keeps the complete uploaded version when the next upload replaces it. A
    filesystem without hardlinks falls back to `shutil.copy2` via an atomic
    staging temp name.
    """
    dataset_dir = WORK / "frs-s-ckpt-dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    published_ckpt = dataset_dir / "frs-s-pretrain.ckpt"
    tmp_ckpt = dataset_dir / ".frs-s-pretrain.ckpt.staging"
    if tmp_ckpt.exists() or tmp_ckpt.is_symlink():
        tmp_ckpt.unlink()
    try:
        try:
            os.link(CKPT, tmp_ckpt)
        except OSError:
            shutil.copy2(CKPT, tmp_ckpt)
        tmp_ckpt.replace(published_ckpt)
    finally:
        if tmp_ckpt.exists():
            try:
                tmp_ckpt.unlink()
            except OSError:
                pass
    shutil.copy2(SUMMARY, dataset_dir / "frs-s-pretrain-summary.json")
    (dataset_dir / "dataset-metadata.json").write_text(json.dumps({
        "title": "FerrisRes frs s pretrain checkpoint",
        "id": CKPT_DATASET_SLUG,
        "licenses": [{"name": "other"}],
    }, indent=2, sort_keys=True) + "\n")
    message = (
        f"frs-s pretrain step {STATE.get('checkpoint_header', {}).get('step', '?')} "
        f"resumed_from={STATE.get('resumed_from', 0)}"
    )
    return dataset_dir, published_ckpt, message


def _spawn_background_phase(state, phase, cmd, now):
    log_path = LOG_DIR / f"upload-step-{state['started_step']}-{phase}.log"
    try:
        handle = log_path.open("w")
        try:
            proc = subprocess.Popen(
                cmd, stdout=handle, stderr=subprocess.STDOUT, text=True, env=ENV)
        finally:
            handle.close()
    except Exception as exc:
        log_path.write_text(f"failed to start upload command: {exc}\n")
        state.update({"phase": phase, "proc": None, "log_path": log_path,
                      "command_started": now})
        return False
    state.update({"phase": phase, "proc": proc, "log_path": log_path,
                  "command_started": now})
    return True


def _finish_background_upload(state, now):
    global _BG_UPLOAD
    upload = state["upload"]
    elapsed = max(0.0, now - state["started"])
    upload["elapsed_seconds"] = round(elapsed, 1)
    if upload.get("ok"):
        log(f"checkpoint published to Kaggle dataset {CKPT_DATASET_SLUG}")
    else:
        if upload.get("reason"):
            log(f"checkpoint not uploaded: {upload['reason']}")
        log("restore next session: attach the checkpoint dataset, or set "
            "FERRISRES_RESUME_CKPT=/kaggle/input/<dataset>/frs-s-pretrain.ckpt")
        log(f"manual upload: {state['version_cmd']}")
        log(f"first upload:  {state['create_cmd']}")
    WALL["upload_seconds"] += elapsed
    WALL["upload_blocked_seconds"] += state.get("blocked_wait_seconds", 0.0)
    WALL["upload_count"] += 1
    if not upload.get("ok"):
        WALL["upload_failure_count"] += 1
    STATE["checkpoint_upload"] = upload
    _BG_UPLOAD = None
    write_state()
    return upload


def start_background_upload(now):
    """Start a periodic upload off the control loop, or return a finished one.

    Missing credentials/CLI use the synchronous no-op path so the exact reason
    and restore commands are still logged. Otherwise the checkpoint is staged
    first, then `kaggle datasets version` runs as a child process; its output
    goes to a log file (no stdout pipe backpressure) and the main loop polls it.
    """
    global _BG_UPLOAD
    has_credentials = bool(
        os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
    ) or (Path.home() / ".kaggle" / "kaggle.json").is_file()
    kaggle_cli = shutil.which("kaggle")
    if not has_credentials or not kaggle_cli:
        return timed_publish_checkpoint()
    started = time.time()
    dataset_dir = WORK / "frs-s-ckpt-dataset"
    published_ckpt = dataset_dir / "frs-s-pretrain.ckpt"
    message = (
        f"frs-s pretrain step {STATE.get('checkpoint_header', {}).get('step', '?')} "
        f"resumed_from={STATE.get('resumed_from', 0)}"
    )
    version_cmd = (
        f"kaggle datasets version -p {dataset_dir} -m \"{message}\" "
        "--dir-mode zip --delete-old-versions"
    )
    create_cmd = f"kaggle datasets create -p {dataset_dir} --dir-mode zip"
    started_step = STATE.get("checkpoint_header", {}).get("step", "?")
    upload = {
        "dataset": CKPT_DATASET_SLUG,
        "directory": str(dataset_dir),
        "checkpoint": str(published_ckpt),
        "version_command": version_cmd,
        "create_command": create_cmd,
        "attempted": True,
        "ok": False,
        "mode": "background",
    }
    try:
        dataset_dir, published_ckpt, message = stage_checkpoint_dataset()
    except Exception as exc:
        upload["reason"] = f"staging failed: {exc}"
        upload["error"] = repr(exc)
        log(f"upload failed: staging checkpoint for upload: {exc}")
        state = {
            "started": started,
            "started_step": started_step,
            "upload": upload,
            "version_cmd": version_cmd,
            "create_cmd": create_cmd,
            "blocked_wait_seconds": 0.0,
        }
        return _finish_background_upload(state, time.time())
    staging_seconds = time.time() - started
    WALL["upload_blocked_seconds"] += staging_seconds
    upload["directory"] = str(dataset_dir)
    upload["checkpoint"] = str(published_ckpt)
    upload["version_command"] = version_cmd
    upload["create_command"] = create_cmd
    state = {
        "started": started,
        "started_step": started_step,
        "dataset_dir": dataset_dir,
        "published_ckpt": published_ckpt,
        "message": message,
        "kaggle_cli": kaggle_cli,
        "version_cmd": version_cmd,
        "create_cmd": create_cmd,
        "upload": upload,
        "phase": "version",
        "proc": None,
        "log_path": None,
        "command_started": time.time(),
        "staging_seconds": staging_seconds,
        "blocked_wait_seconds": 0.0,
    }
    _BG_UPLOAD = state
    version_args = [kaggle_cli, "datasets", "version", "-p", str(dataset_dir),
                    "-m", message, "--dir-mode", "zip", "--delete-old-versions"]
    if not _spawn_background_phase(state, "version", version_args, time.time()):
        log("upload failed: could not start kaggle CLI for datasets version; "
            "see upload log")
        upload["version_rc"] = None
        upload["version_tail"] = "failed to start kaggle CLI"
        return _finish_background_upload(state, time.time())
    log(f"periodic upload started in background at step {started_step} "
        f"(phase=version, staging={staging_seconds:.1f}s)")
    return None


def background_upload_poll(now):
    """Advance the active background upload; return the upload dict when done."""
    global _BG_UPLOAD
    state = _BG_UPLOAD
    if state is None:
        return None
    proc = state.get("proc")
    upload = state["upload"]
    if proc is None:
        return _finish_background_upload(state, now)
    rc = proc.poll()
    timed_out = False
    if rc is None:
        if now - state["command_started"] > UPLOAD_TIMEOUT_SEC:
            proc.kill()
            try:
                proc.wait(timeout=30)
            except Exception:
                pass
            rc = -9
            timed_out = True
        else:
            return None
    try:
        tail = state["log_path"].read_text()[-2000:]
    except Exception as exc:
        tail = f"<cannot read upload log: {exc}>"
    if state["phase"] == "version":
        upload["version_rc"] = rc
        upload["version_tail"] = tail
        if timed_out:
            detail = f"timed out after {UPLOAD_TIMEOUT_SEC:.0f}s"
            upload["version_tail"] = (tail + "\n" + detail)[-2000:]
            log(f"upload failed: datasets version {detail}: {tail[-300:] or '<no output>'}")
            upload["ok"] = False
            return _finish_background_upload(state, time.time())
        if rc == 0:
            upload["ok"] = True
            return _finish_background_upload(state, time.time())
        detail = " | ".join(
            line.strip() for line in tail[-600:].splitlines() if line.strip()
        )
        log(f"upload failed: datasets version rc={rc}: {detail or '<no output>'}")
        log("dataset version failed; trying `datasets create` for the first upload")
        create_args = [state["kaggle_cli"], "datasets", "create", "-p",
                       str(state["dataset_dir"]), "--dir-mode", "zip"]
        if not _spawn_background_phase(state, "create", create_args, time.time()):
            log("upload failed: could not start kaggle CLI for datasets create; "
                "see upload log")
            upload["ok"] = False
            return _finish_background_upload(state, time.time())
        return None
    if state["phase"] == "create":
        upload["create_rc"] = rc
        upload["create_tail"] = tail
        upload["ok"] = rc == 0 and not timed_out
        if timed_out:
            log(f"upload failed: datasets create timed out after {UPLOAD_TIMEOUT_SEC:.0f}s")
        elif rc != 0:
            detail = " | ".join(
                line.strip() for line in tail[-600:].splitlines() if line.strip()
            )
            log(f"upload failed: datasets create rc={rc}: {detail or '<no output>'}")
        return _finish_background_upload(state, time.time())
    return _finish_background_upload(state, time.time())


def finish_background_upload(timeout_sec=None):
    """Wait for an in-flight periodic upload before staging the final version.

    `timeout_sec` bounds the wait; if it expires the child is killed and the
    upload is finalized as failed so the mandatory final upload still runs.
    """
    global _BG_UPLOAD
    if _BG_UPLOAD is None:
        return None
    wait_started = time.time()
    wait_deadline = None if timeout_sec is None else wait_started + max(0.0, timeout_sec)
    while _BG_UPLOAD is not None:
        state = _BG_UPLOAD
        state["blocked_wait_seconds"] = time.time() - wait_started
        result = background_upload_poll(time.time())
        if result is not None:
            return result
        if wait_deadline is not None and time.time() >= wait_deadline:
            proc = state.get("proc")
            if proc is not None and proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=30)
                except Exception:
                    pass
            state["command_started"] = time.time() - UPLOAD_TIMEOUT_SEC - 1.0
            state["blocked_wait_seconds"] = time.time() - wait_started
            return background_upload_poll(time.time())
        time.sleep(0.2)
    return None


# Make the CLI usable before the first checkpoint; without this a multi-session
# run cannot persist and the next session starts from zero.
KAGGLE_OK, KAGGLE_SOURCE = ensure_kaggle_credentials()
STATE["kaggle_credentials"] = {"ok": KAGGLE_OK, "source": KAGGLE_SOURCE}
if KAGGLE_OK:
    log(f"kaggle credentials available (source={KAGGLE_SOURCE}); periodic upload enabled")
else:
    log("kaggle credentials missing; checkpoints will not upload and a later "
        "session cannot resume. Add KAGGLE_USERNAME/KAGGLE_KEY in the kernel Secrets.")

# --- long run -------------------------------------------------------------

deadline = budget_deadline(T0, TOTAL_BUDGET_SEC, EXPORT_RESERVE_SEC)
cmd = train_cmd(chosen, TRAIN_TOKENS, CKPT, CHECKPOINT_EVERY, 1, resume=RESUME)
STATE["train_command"] = cmd
log("TRAIN " + " ".join(cmd))

losses, vals, timings = [], [], []
checkpoints = []
params = None
last_step = 0
resumed_from = 0
stop_reason = None
stop_deadline = None
pending_val_step = None
STEP_WALL.clear()
train_started = time.time()
last_upload = 0.0
upload_retry_pending = False
consecutive_upload_failures = 0
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, bufsize=1, env=ENV)
with (LOG_DIR / "train.log").open("w") as lf:
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = clean(raw.rstrip("\n"))
        lf.write(line + "\n")
        lf.flush()
        print(line, flush=True)
        if BACKGROUND_UPLOAD and _BG_UPLOAD is not None:
            done_upload = background_upload_poll(time.time())
            if done_upload is not None:
                last_upload, upload_retry_pending, consecutive_upload_failures = (
                    note_upload_result(
                        done_upload, time.time(), consecutive_upload_failures))
                persistent = upload_failure_escalation(
                    consecutive_upload_failures)
                if persistent:
                    log(persistent)
        pm = PARAMS_RE.search(line)
        if pm:
            params = int(pm.group(1))
        rm = RESUMED_RE.search(line)
        if rm:
            resumed_from = int(rm.group(1))
            log(f"trainer resumed at step {resumed_from}")
        lm = LOSS_RE.search(line)
        if lm:
            last_step = int(lm.group(1))
            losses.append({"step": last_step, "total": int(lm.group(2)),
                           "loss": float(lm.group(3))})
        vm = VAL_RE.search(line)
        if vm:
            pending_val_step = int(vm.group(1))
            vals.append({"step": pending_val_step, "val_loss": float(vm.group(3))})
        tm = TIMING_RE.search(line)
        if tm:
            timings.append({k: float(v) for k, v in zip(FIELDS, tm.groups())})
            ex = EXCHANGE_RE.search(line)
            STEP_WALL.append({
                "step": last_step,
                "total_ms": float(tm.group(1)),
                "ckpt_ms": float(tm.group(8)),
                "exchange_ms": float(ex.group(1)) if ex else 0.0,
                "has_val": pending_val_step is not None
                and pending_val_step == last_step,
            })
            pending_val_step = None
        cm = CKPT_RE.search(line)
        if cm:
            checkpoints.append({"step": int(cm.group(1)), "path": cm.group(2).strip()})
            log(f"checkpoint at step {checkpoints[-1]['step']}")
            try:
                STATE["checkpoint_header"] = read_checkpoint_header(CKPT)
            except Exception as exc:
                STATE["checkpoint_header_error"] = str(exc)
            STATE["live"] = summarise(losses, vals, timings, chosen)
            STATE["live"].pop("losses", None)
            STATE["live"].pop("vals", None)
            STATE["live"].pop("timings", None)
            write_state()
            now_ck = time.time()
            if stop_reason is None and now_ck >= deadline:
                stop_reason = "wall_clock_budget"
                log("wall-clock budget reached; waiting for the next checkpoint")
            will_stop_at_ckpt = bool(
                stop_reason is not None
                and checkpoints[-1]["step"] >= last_step)
            if checkpoint_upload_due(now_ck, last_upload, UPLOAD_EVERY_SEC,
                                     upload_retry_pending):
                retry_note = " (retry after failure)" if upload_retry_pending else ""
                if will_stop_at_ckpt:
                    # The unconditional final upload after the summary will
                    # publish this exact checkpoint plus final status; a
                    # periodic upload here would duplicate a 1.3 GB version.
                    log(f"skipping periodic upload at final checkpoint "
                        f"{checkpoints[-1]['step']}; final upload covers it")
                elif BACKGROUND_UPLOAD and _BG_UPLOAD is not None:
                    log(f"periodic upload due at step {checkpoints[-1]['step']} "
                        "but the previous background upload is still running; "
                        "deferring to the next checkpoint")
                elif BACKGROUND_UPLOAD:
                    log(f"periodic upload at step {checkpoints[-1]['step']}"
                        f"{retry_note} (background)")
                    done_upload = start_background_upload(now_ck)
                    if done_upload is not None:
                        last_upload, upload_retry_pending, consecutive_upload_failures = (
                            note_upload_result(
                                done_upload, time.time(),
                                consecutive_upload_failures))
                        persistent = upload_failure_escalation(
                            consecutive_upload_failures)
                        if persistent:
                            log(persistent)
                else:
                    # The trainer writes the checkpoint atomically (tmp + rename),
                    # so a copy right after this line is a complete checkpoint.
                    log(f"periodic upload at step {checkpoints[-1]['step']}{retry_note}")
                    timed_publish_checkpoint(final=False)
                    last_upload, upload_retry_pending, consecutive_upload_failures = (
                        note_upload_result(
                            STATE.get("checkpoint_upload") or {},
                            now_ck,
                            consecutive_upload_failures,
                        )
                    )
                    persistent = upload_failure_escalation(
                        consecutive_upload_failures)
                    if persistent:
                        log(persistent)
        now = time.time()
        if stop_reason is None and now >= deadline:
            stop_reason = "wall_clock_budget"
            log("wall-clock budget reached; waiting for the next checkpoint")
        if stop_reason is not None and stop_deadline is None:
            stop_deadline = now + CHECKPOINT_WAIT_SEC
        if stop_reason and checkpoints and checkpoints[-1]["step"] >= last_step:
            log(f"stopping after checkpoint {checkpoints[-1]['step']} ({stop_reason})")
            proc.terminate()
            break
        if stop_deadline is not None and now >= stop_deadline:
            log("no checkpoint within the wait window; stopping on the last one")
            proc.terminate()
            break

if proc.poll() is None:
    try:
        proc.wait(timeout=600)
    except subprocess.TimeoutExpired:
        proc.kill()
WALL["training_seconds"] = round(time.time() - train_started, 1)
if _BG_UPLOAD is not None:
    done_upload = finish_background_upload(timeout_sec=FINAL_BACKGROUND_WAIT_SEC)
    if done_upload is not None:
        last_upload, upload_retry_pending, consecutive_upload_failures = (
            note_upload_result(done_upload, time.time(), consecutive_upload_failures))
        persistent = upload_failure_escalation(consecutive_upload_failures)
        if persistent:
            log(persistent)
finalize_step_wall_timers(len(vals), len(checkpoints))

summary_train = summarise(losses, vals, timings, chosen)
finite = bool(losses) and all(
    row["loss"] == row["loss"] and abs(row["loss"]) != float("inf") for row in losses
)
if not finite:
    fail("train", "no finite loss lines", json.dumps(summary_train, indent=2))
if len(losses) < 2:
    # Not a regression verdict: a session that logged fewer than two losses has
    # no trend to judge and no usable checkpoint lineage to report.
    fail("train", f"too few loss lines to judge progress: {len(losses)}",
         json.dumps(summary_train, indent=2))
guard_ok, guard_message, guard_detail = loss_guard_verdict(losses, vals)
STATE["loss_guard"] = guard_detail
log(f"loss guard: {guard_message}")
if not guard_ok:
    fail("train", f"loss regressed: {guard_message}",
         json.dumps(summary_train, indent=2))
checkpoint_ok = CKPT.exists()
if not checkpoint_ok:
    fail("checkpoint", f"no checkpoint at {CKPT}", json.dumps(summary_train, indent=2))
if not checkpoints:
    fail("checkpoint", "no `Checkpoint saved` line in the log")

header = {}
try:
    header = read_checkpoint_header(CKPT)
except Exception as exc:
    STATE["checkpoint_header_error"] = str(exc)

v6_features_preserved = bool(
    header.get("version", 0) >= 6
    and header.get("mtp_loss_weight") is not None
    and ((ATTENTION == "full" and header.get("rirope") is None)
         or (ATTENTION != "full" and header.get("rirope") is not None))
)
if RESUME is not None and not v6_features_preserved:
    # The trainer itself refuses this combination; make the failure explicit
    # rather than write a summary that claims a resumable v6 lineage.
    fail("checkpoint",
         "resumed run did not preserve the expected MTP + attention spec in the output header",
         json.dumps(header, indent=2))

if resumed_from == 0 and RESUME is not None and RESUME_HEADER:
    # The success line is the source of truth, but a parse miss must not make
    # the summary claim a resumed run trained all its steps from scratch.
    resumed_from = int(RESUME_HEADER["step"])

STATE.update({
    "status": "ok",
    "general_source": GENERAL_SOURCE_NAME,
    "retokenized_with_0_2_0": not STATE.get("general", {}).get("prebuilt", False),
    "estimated_general_tokens": estimated_general_tokens,
    "measured_general_tokens": measured_general_tokens,
    "general_tokens_per_byte": STATE.get("general", {}).get("tokens_per_byte"),
    "train": {k: v for k, v in summary_train.items() if k not in ("losses", "vals", "timings")},
    "parameters": params,
    "parameter_count_is_base_shape": params == 110_729_480,
    "mtp_expected_total_with_head": 111_910_664,
    "steps_measured": len(timings),
    "loss_first": losses[0],
    "loss_last": losses[-1],
    "loss_fell": guard_ok,
    "val_first": vals[0] if vals else None,
    "val_last": vals[-1] if vals else None,
    "checkpoint": str(CKPT),
    "checkpoint_path": str(CKPT),
    "checkpoint_bytes": CKPT.stat().st_size,
    "checkpoint_header": header,
    "checkpoints_this_session": checkpoints,
    "stop_reason": stop_reason or "completed",
    "tokens_trained_this_session": max(0, last_step - resumed_from) * chosen * SEQ_LEN,
    "target_tokens_this_session": TRAIN_TOKENS,
    "training_only": True,
    "resume_used": RESUME is not None,
    "resumed_from": resumed_from,
    "resume_source": RESUME_SOURCE,
    "source_checkpoint": RESUME_SOURCE,
    "batch_probe": STATE.get("batch_probe"),
    "fixed_batch_size": FIXED_BATCH_SIZE,
    "min_resume_step": MIN_RESUME_STEP,
    "resume_skipped_reason": RESUME_SKIP_REASON,
    "resume_lookup": {
        **(STATE.get("resume_lookup") or {}),
        "selected": RESUME_SOURCE,
        "skipped_reason": RESUME_SKIP_REASON,
    },
    "feature_flags_passed": RESUME is None,
    "effective_mtp_loss_weight": header.get("mtp_loss_weight"),
    "moe_load_balance_weight": MOE_LOAD_BALANCE_WEIGHT,
    "effective_rirope": header.get("rirope"),
    "v6_features_preserved": v6_features_preserved,
    "resume_note": (
        "Fresh run created MTP + RiRoPE at step 0."
        if RESUME is None else
        "Resumed from a FRTRAIN1 v6 checkpoint; MTP weight and RiRoPE spec "
        "were inherited from the header (feature flags intentionally omitted) "
        "and re-persisted in the output checkpoint."
    ),
    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "wall_clock_seconds": round(time.time() - T0, 1),
    "wall_timers": wall_timers_snapshot(),
})
if LOCAL_SGD_WORLD > 1:
    launch = WORK / "evidence" / "launch.json"
    try:
        STATE["launch_evidence"] = json.loads(launch.read_text())
    except Exception as exc:
        STATE["launch_evidence_error"] = str(exc)
    STATE["token_accounting_note"] = (
        "local-SGD: `--tokens` and the step count are shared across ranks; "
        "tokens_trained_this_session multiplies rank-0 steps by batch*seq only, "
        "so with two ranks the true token count is up to 2x the reported value "
        "when the ranks see different data windows."
    )
write_state()




timed_publish_checkpoint(final=True)
log("SUMMARY " + json.dumps({
    "chosen_batch_size": STATE.get("chosen_batch_size"),
    "batch_probe": STATE.get("batch_probe"),
    "tokens_per_s": STATE.get("train", {}).get("tokens_per_s"),
    "s_per_step": STATE.get("train", {}).get("s_per_step"),
    "loss_first": STATE.get("loss_first"),
    "loss_last": STATE.get("loss_last"),
    "val_last": STATE.get("val_last"),
    "checkpoint": STATE.get("checkpoint"),
    "resumed_from": STATE.get("resumed_from"),
    "v6_features_preserved": STATE.get("v6_features_preserved"),
}, indent=2))
log("done")
