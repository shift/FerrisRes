# Kaggle runbook

Status: **operational plan.** No run has been executed on Kaggle yet. This is
the procedure that keeps a 12-hour session from costing a week.

## Facts

| | Kaggle |
|---|---|
| GPU | 2× T4, 16 GB each |
| quota | ~30 GPU-hours/week, one shared pool; 1 hour of quota per clock hour even with both cards |
| session | 12 hours, runs with the tab closed |
| RAM / disk | 29 GB / 20 GB `/kaggle/working` |
| CPU sessions | no weekly quota — use them for data preparation |
| internet | requires phone verification |

## Readiness

The two-stage checklist — what the CPU smoke needs versus what a real run needs —
is `kaggle-readiness.md`.

## Prerequisites

1. The **`.deb` from `int/train-deb` @ `51b750a`** (version 0.2.3), which
   contains `train` and `devices`. Built in ubuntu:22.04, max GLIBC 2.34,
   sha256 `ff6a35ca…a9283d9`, 5.6 MiB; installs in a clean 22.04 container and
   exposes `--seq-len`, `--resume` and `devices`. It is **not in git**; upload it
   as a private Kaggle dataset at `/kaggle/input/ferrisres-deb/`. A tagged
   release asset replaces it later.
2. The corpus as a **private Kaggle dataset** (read-only at `/kaggle/input`),
   tokenised to uint16 where possible.
3. A Kaggle API token stored in **Kaggle secrets**, used to version the
   checkpoint dataset.
4. A **resumable** training command. `distill` has `--resume`; `train` has it
   since `feat/train-cli` (`d81becf`).

## Credentials

The Kaggle API token is an **operator credential** — a `kaggle.json` with
`username` and `key`. Use it for the run only, from the environment; never
commit it, copy it into a worktree, or paste it into a notebook. On Kaggle
itself, use the Secrets UI; locally, read the two values into
`KAGGLE_USERNAME` / `KAGGLE_KEY` for the command that needs them, and do not
echo them.

## Session procedure

1. **Verify the GPU before anything else.**
   ```
   !nvidia-smi
   !dpkg -i /kaggle/input/ferrisres-deb/ferrisres_<version>_amd64.deb  # from the release assets
   !ferrisres info
   ```
   If `info` does not show a T4, stop. Do not start a run on an unverified
   device.
2. **Smoke run**: 10 steps at `seq_len 64` on a slice of the corpus. A run that
   cannot do 10 steps will not do 10,000.
3. **Long run** with the checkpoint path on `/kaggle/working`, a small
   `--checkpoint-every`, and logs to a file:
   ```
   !ferrisres distill … --checkpoint-every 200 --resume <latest> | tee run.log
   ```
4. **Upload the checkpoint every ~20 minutes** to a private dataset:
   ```
   !kaggle datasets version -p /kaggle/working/ckpt -m "step $(date +%s)"
   ```
   `/kaggle/working` is only saved when the notebook commits; a crash at hour 11
   otherwise loses the session.
5. **Stop the session** when the run ends or the quota is close. An idle
   notebook burns quota.

## Resume

Use the same command with `--resume <checkpoint>`. The checkpoint must carry
optimizer state, step and data offset; a checkpoint that only carries weights
restarts the schedule and is not a resume.

## Quota arithmetic

| run | GPU-hours | weeks at 30 h |
|---|---:|---:|
| Small 111M × 2B tokens | 18 | 0.6 |
| Base 598M × 2B tokens | 100 | 3.3 |
| Large 1.0B × 2B tokens | 169 | 5.6 |

Add 20–30% for restarts, evaluation and failed sessions. A 12-hour session is
nine sessions for Base; assume one of them is lost.

## Two-GPU local-SGD

The process-per-GPU scheme is documented in `docs/multi-gpu-training.md`.
Short version, after `ferrisres devices --json` reports two Vulkan `Tesla T4`
entries with `software: false`:

```
ferrisres workers --world-size 2 \
  --evidence-dir /kaggle/working/evidence -- \
  ferrisres train --device gpu \
    --data-format tokens --data /kaggle/input/<dataset>/shards/train.bin \
    --vocab 32768 \
    --hidden-dim 768 --num-blocks 8 --block-size 1 \
    --visits 2 --experts 2 --tie-embeddings \
    --heads 16 --kv-heads 1 --head-dim 48 --intermediate 2048 \
    --seq-len 1024 --batch-size 1 --tokens 2000000000 \
    --average-every 100 \
    --exchange-dir /kaggle/working/exchange \
    --checkpoint-every 500 --output /kaggle/working/ckpt/frs-s.bin
```

Each rank gets its own `WGPU_ADAPTER_INDEX`, `--rank i` and `--world-size 2`.
Do not use `/dev/shm` for the exchange unless it has at least 1.4 GB free; use
`/kaggle/working/exchange`. Expect 1.6–1.9× tokens per quota-hour, not a clean
2×.

### Pre-flight order (do not skip)

1. **Two-rank smoke** at `--seq-len 1024`, 20 steps: both ranks start, both
   write, and a two-rank checkpoint resumes at rank 2.
2. **Seq-4096 pre-flight**: the same command with `--seq-len 4096` and a short
   budget (`--tokens 200000`). Two-rank is verified only to seq 2048, so this
   is the gate before any production run. Acceptance: both ranks complete,
   loss finite and falling, no OOM (visit checkpointing engages from seq 2048).
3. **The real shape** (`--hidden-dim 768 --num-blocks 8 --experts 2 --visits 2`)
   for the ≤20-minute falling-loss gate in `docs/roadmap.md` M0. Until that
   passes, the real-shape GPU gate stays open; a completed session is not a
   milestone by itself.

## Failure modes

- **Session dies at hour N** → resume from the last uploaded checkpoint; the
  loss of one upload interval, not the run.
- **Quota exhausted** → the run waits for the weekly reset; do not create a
  second account.
- **OOM** → reduce `seq_len` or batch; the checkpoint is unaffected.
- **DNS/proxy hang** → the engine loads from `/kaggle/input`; no network is
  needed during training.
- **Model does not load** → the `.deb` and the checkpoint must be from the same
  release; the loader refuses a format version it does not know.

## After the run

`evaluate` and `benchmark` on a quiet machine, with the checkpoint hash, config
and commit recorded. A Kaggle loss curve is not an evaluation.
