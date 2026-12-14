# Multi-GPU training (process-per-GPU local-SGD)

Status: **implemented and verified on the local Intel HD 530 + llvmpipe pair,
2026-12-07, and on two physical T4s at seq 2048 (two ranks start, both write,
a two-rank checkpoint resumes at rank 2, and a world-size-1 resume is refused).
The seq-4096 production run is measured by the pre-flight kernel, not assumed.**
This is the scheme the Kaggle
quota makes worthwhile: quota is per clock hour, so two cards doing disjoint
work nearly doubles tokens per quota-hour.

## Why process-per-GPU

wgpu exposes no NCCL, no CUDA IPC and no cross-adapter collectives. The only
portable topology is one process per adapter, each owning one `wgpu::Device`.
Ranks coordinate through small files in a shared directory, not through GPU
memory. This is **local-SGD**: every rank trains its own data shard for
`--average-every` optimizer steps, then the ranks publish whole f32 master
weights, rank 0 writes the arithmetic mean, and every rank loads those same
bytes back.

```
rank 0: shard 0 -> N local steps -> publish weights-<step>-0.bin ┐
rank 1: shard 1 -> N local steps -> publish weights-<step>-1.bin ├-> rank 0 averages
                                                                  └-> every rank loads avg
```

The pieces already live in `src/multi_gpu/` and are now wired into
`gpu_train_loop`:

| module | role |
|---|---|
| `shard.rs` | deterministic `(rank, global_step) -> window slice`; ranks are disjoint |
| `exchange.rs` | publish, barrier with timeout, rank-0 average, checksum, safe cleanup |
| `checkpoint.rs` | checkpoint records the world size; a different resume size is refused |
| `launcher.rs` | discovers adapters, spawns one child per adapter, records evidence |

## CLI

`ferrisres workers --world-size 2 -- <train command>` appends
`--rank i --world-size 2` to each child unless the command already has those
flags. The train flags are:

| flag | default | meaning |
|---|---|---|
| `--rank <u32>` | `0` | this process's rank |
| `--world-size <u32>` | `1` | number of training processes |
| `--average-every <steps>` | `25` | local steps between weight averages |
| `--exchange-dir <path>` | run-id directory under `/dev/shm` | shared weight-file directory |

`--world-size > 1` requires `--device gpu`; the CPU reference path is refused.
Single rank (`--world-size 1`) takes exactly the old code path: same sampler,
same windows, same updates. The checkpoint written by a single-rank run is still
version 6 and byte-for-byte the historic format. Only a world size above one
writes version 7, which appends the world size after the sampler seed.

`workers` also sets `FERRISRES_RUN_ID`, so two simultaneous runs with the same
seed cannot share a default exchange directory.

## Adam at the sync

We **reset Adam's first and second moments at every average**. Averaging weights
from shards is well defined; averaging moments is not needed for correctness and
doubles the exchange traffic (m and v are each as large as the weights). Moments
from different data shards no longer describe the averaged point, so carrying
them forward would apply stale curvature. `--average-adam` is deliberately not
exposed: on the tiny test it did not improve the loss enough to justify tripling
the bytes written. Use the same learning rate as a single-rank run first; local
averaging usually tolerates a modest increase, but that is an experiment, not a
promise.

## Exchange sizing and failure behaviour

One round needs `(world_size + 1) * parameter_count * 4` bytes: one file per
rank plus rank 0's average. For the 111M f32 shape that is
`3 * 110,729,480 * 4 ≈ 1.33 GB`. The default is `/dev/shm`, but the code checks
free space before training and falls back to a disk temp directory with a named
warning when the tmpfs is too small. Kaggle's `/dev/shm` can be small; pass
`--exchange-dir /kaggle/working/exchange` explicitly.

The barrier default is 60 s. A missing rank is named with its index and the step;
it never waits forever. Every publish is `write temp -> rename`, so a reader
never sees a half-written vector, and a checksum plus header check rejects a
corrupt file. Cleanup is ordered: each rank deletes its own file after reading
the average, and rank 0 deletes the average only after every rank file is gone.
SIGTERM/SIGINT set a flag that stops at the next step boundary; the checkpoint
writer is already atomic, so even SIGKILL cannot leave a truncated checkpoint.

## Convergence notes

* Ranks must start from identical weights. The launcher passes one seed and each
  rank builds the same model; resuming uses the same rank-0 checkpoint.
* Data is disjoint: each global step consumes `world_size * batch_size` windows,
  split into contiguous slices after the plan's deterministic rotation.
  `--tokens` and `--epochs` count the **global** run, not per rank.
* Averaging is exact arithmetic mean of the f32 masters. Quantised forward
  copies (bf16/ternary) are rebuilt after the load.
* Rank 0 alone writes checkpoints and the loss CSV, and validates. Other ranks
  log the step only, so one authoritative loss curve exists.
* A checkpoint records `world_size`. Resuming a two-rank checkpoint with
  `--world-size 1` (or the reverse) is refused before training, naming both
  sizes. Changing world size changes the effective batch and optimizer schedule,
  so a silent scale factor would be worse than a refusal.

## Measured on two T4s (2026-12-11)

Kaggle two-session run, `--device gpu --world-size 2`, exchange directory on
`/dev/shm`, seq 2048, 111M f32 model:

- both T4s enumerated and one worker per card succeeded;
- the 443 MB weight round took **14.8 s** when the exchange directory was on
  `/kaggle/working`; `/dev/shm` is the default and is the intended path;
- a two-rank checkpoint **resumed at rank 2**;
- a single-rank resume of that checkpoint was **refused**, naming both world
  sizes.

The seq-4096 production shape is measured by
`scripts/kaggle/frs_45h_preflight/`; this record does not claim it.

## Measured overhead (this host, 2026-12-07)

Small 5.8k-parameter model, 40 steps, `--average-every 4`, Intel HD 530 +
llvmpipe (`FERRISRES_ALLOW_SOFTWARE=1`, release build):

| run | step time (median) | training tokens/s | overall wall |
|---|---:|---:|---:|
| 1 rank (Intel) | 44 ms | 2,812 | 2.46 s |
| 2 ranks, non-sync steps | 54 ms | 4,805 combined | — |
| 2 ranks, sync steps | 54 + ~250 ms barrier | — | 5.85 s |

The `exchange_ms` in the log includes waiting for the slower rank's step, so it
is a local-SGD barrier cost, not pure file I/O. Pure exchange cost for the real
111M vector, two ranks, `/dev/shm`, release build: **~12.2 s per round**
(rank 0 12.24 s, rank 1 12.06 s; ~108 MB/s effective across write, checksum,
read and average). That is why a T4 run should use `--average-every 100`–`250`,
not the tiny-model default of 25. The ignored gate
`multi_gpu::exchange::tests::two_rank_111m_round_overhead` reproduces the number:

```text
nix develop --command cargo test --release --lib \
  multi_gpu::exchange::tests::two_rank_111m_round_overhead -- --ignored --nocapture
```

## Kaggle 2×T4

Do **not** run this from this repository's tests; it is the documented command
for the Kaggle notebook, after the graphics userspace is installed as in
`docs/kaggle-runbook.md`.

1. Verify two Vulkan T4s, not llvmpipe:

   ```bash
   ferrisres devices --json
   # expect two Tesla T4 entries, backend vulkan, software: false
   ```

2. Launch one process per T4:

   ```bash
   ferrisres workers --world-size 2 \
     --evidence-dir /kaggle/working/evidence -- \
     ferrisres train \
       --device gpu \
       --data-format tokens --data /kaggle/input/<dataset>/shards/train.bin \
       --vocab 32768 \
       --hidden-dim 768 --num-blocks 8 --block-size 1 \
       --visits 2 --experts 2 --tie-embeddings \
       --heads 16 --kv-heads 1 --head-dim 48 --intermediate 2048 \
       --seq-len 1024 --batch-size 1 \
       --tokens 2000000000 \
       --average-every 100 \
       --exchange-dir /kaggle/working/exchange \
       --checkpoint-every 500 \
       --output /kaggle/working/ckpt/frs-s.bin
   ```

   `workers` selects adapter 0 and 1 with `WGPU_ADAPTER_INDEX` and appends
   `--rank 0/1 --world-size 2`. Both ranks read the same token shard and take
   deterministic disjoint windows. `--average-every 100` keeps the ~12 s file
   round to roughly 1% of a multi-minute T4 step budget.

3. Exchange directory: try `/dev/shm` only if it has at least 1.4 GB free for
   the 111M shape. Kaggle's tmpfs is often much smaller, so
   `/kaggle/working/exchange` is the safe choice; the trainer also checks and
   falls back with a warning.

4. Expected tokens/quota: two T4s train two disjoint shards for the price of one
   clock-hour of quota, so tokens per quota-hour approaches 2× a one-T4 run. The
   exchange costs ~12 s every `--average-every` steps and the two cards do not
   share data loading for free, so plan for **1.6–1.9×**, not a clean 2×. If one
   card is slower, the barrier drags the faster rank down; the evidence JSON
   reports each rank's elapsed time.

## Known limits

* One host only; the exchange is files on a shared filesystem, not a network
  collective.
* No elastic world size. Resume must use the recorded world size; changing it
  requires starting from scratch or an explicit future conversion.
* The last exchange step's files are left if a process is killed between publish
  and cleanup; using a fresh `FERRISRES_RUN_ID` or `--exchange-dir` avoids any
  stale interaction.
* The exchange moves the f32 master even for bf16/ternary training. That is
  intentional: averaging the master preserves the optimizer's state and avoids
  averaging quantisation error.

## Verification gates

```text
nix develop --command cargo check --all-targets
nix develop --command cargo test -p ferrisres --lib
nix develop --command cargo test --test multi_gpu_train -- --ignored --nocapture
```

The ignored integration test uses the local Intel HD 530 and llvmpipe, runs 20
tiny steps with `--average-every 5`, requires both ranks to succeed, the
exchange to run, loss to fall, rank 0 to write the checkpoint and loss curve,
and a single-rank resume of the two-rank checkpoint to be refused.
