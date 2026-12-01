# Visit and expert scaling: why 2x2 is not 5.5x of "1x1"

Date: 2026-12-01.  Branch: `perf/visit-expert-scaling`, based on `da4c76f`.

## TL;DR

The 5.5x is not a scaling law and it is not a bug.  It is a comparison of two
different models, two different batch sizes and two different commits:

* `5.55 s`, `bwd 2.77 s` is a **dense 118.1M** model on commit `b249465`
  (`perf/backward-sgemm`), batch 1: `heads=12 kv_heads=12 head_dim=64
  intermediate=3072 vocab=27734 tied=false`, `visits=1 experts=1`.
* `30.5 s` (and `fwd 9.2`, `bwd 20`) is the **looped top-1 MoE 110.7M** model on
  commit `62b3f67` (`int/looped-perf`), batch 4: `heads=16 kv_heads=1
  head_dim=48 intermediate=2048 vocab=32768 tied=true`, `visits=2 experts=2`.

`62b3f67` does **not** contain `959756d` (#83, the `O(vocab^2)` loss-backward
fix) or its attention/layer-scalar changes.  `da4c76f` does.  So the 30.5 s
number is not a `da4c76f` number, and the dense 1x1 number is not the same
shape.

On `da4c76f`, measured on the local Intel adapter at the real widths:

* **experts 2 vs 1 at visits 1: 0.99x**.  Top-1 routing really does compute one
  expert per token; the router path is not dense-then-mask.  The "experts
  should be 2x" premise is false for this model.
* **visits 2 vs 1 at experts 1: 1.43x total**, because the tied LM head and the
  loss are visit-independent and are a large part of a small-seq step.  The
  incremental per-visit work itself is ~2x.
* **visits 4 vs 1 at experts 1: 4.04x total**.  Visit checkpointing engages at
  `visits >= 4` as documented and does not engage at 2.
* **combined (2,2)/(1,1) at seq 128: 1.90x**.  The expected combined ratio for
  top-1 MoE is ~2x (visits only), not 4x.

No superlinear term was found.  On the T4 archive, visits 2 -> 4 -> 10 at
experts 2 costs 36.6 -> 70.5 -> 148.7 s, i.e. 1.92x for 2x visits and 4.06x
for 5x visits: linear to sublinear.

## The two archived T4 numbers, exactly

| source | commit | model | batch | total | fwd | bwd | ce | readback | tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `/tmp/perfout10` (ternary-perf) | `b249465` | dense 118.1M, v1 e1, h12 kv12 hd64 inter3072 vocab27734 untied | 1 | 5552.5 ms | 2049.5 | 2772.1 | 345.7 | 242.1 | 184.4 |
| 5M run (looped-moe-111m) | `62b3f67` | looped MoE 110.7M, v2 e2, h16 kv1 hd48 inter2048 vocab32768 tied | 4 | 122150 ms | 36481.5 | 82379.1 | 1724.3 | 1156.1 | 33.5 |
| same, per window | `62b3f67` | same | 4 | 30537.5 ms | 9120.4 | 20594.8 | 431.1 | 289.0 | 33.5 |

The 30.5 s in the question is `122150 / 4`.  The `fwd 9.2` and `bwd 20` are the
same per-window numbers.  The 5.55 s and 2.77 s are literally the `b249465`
dense row.  Both values reproduce from the archived logs.

The same 62b3f67 model at batch 1 (per step, same per window):

| visits | experts | total | fwd | bwd | ce | readback |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 36650.2 ms | 13887.4 | 19827.1 | 435.3 | 290.4 |
| 4 | 2 | 70486.3 ms | 22799.2 | 44806.7 | 430.9 | 293.9 |
| 10 | 2 | 148717.7 ms | 49253.2 | 96575.8 | 439.6 | 296.4 |

Forward fits `fwd = 4.98 s + 4.44 s * visits`; the 4.98 s intercept is the
visit-independent part (tied LM head and step constant).  The per-visit part is
linear.  Batch 4 is 17 % faster per window than batch 1 (30.5 vs 36.7 s), so the
30.5 s is already the favourable per-window number.

## Local relative measurements (da4c76f)

Device: **Intel(R) HD Graphics 530 (SKL GT2)**, Mesa 26.0.4, Vulkan, wgpu 29,
release build.  Batch 1, seq 128/256/512, the real widths (`hidden 768`,
`intermediate 2048`, `heads 16`, `kv_heads 1`, `head_dim 48`, `vocab 32768`,
8 stored layers), ternary unless marked f32.  Values are the median of the
steady steps after step 1 (`ms`).  Absolute speed is not T4 speed; only ratios
are used.

Seq 256, visits/experts grid:

| v | e | params | total | fwd | bwd | ce | readback | acc | adam | reset | refresh |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 72.97M | 27443.5 | 11153.3 | 14624.8 | 210.8 | 37.8 | 102.6 | 530.3 | 454.9 | 298.9 |
| 1 | 2 | 110.73M | 27067.8 | 10943.8 | 14531.2 | 93.2 | 18.5 | 77.5 | 528.6 | 353.1 | 530.6 |
| 2 | 1 | 72.97M | 39296.4* | 17701.5 | 20345.4 | 95.8 | 13.6 | 64.9 | 553.0 | 501.1 | 0.0 |
| 2 | 2 | 110.73M | 41011.4* | 17842.3 | 20912.3 | 211.2 | 31.0 | 439.9 | 809.2 | 735.3 | 0.0 |
| 4 | 1 | 72.97M | 110903.4 | 29585.2 | 79592.0 | 158.7 | 75.8 | 97.1 | 570.9 | 172.5 | 308.9 |

`*` only one steady step was captured.  The seq-256 visits=2 runs produced a
NaN gradient by the next step in four independent attempts (ternary and f32,
seeds 42 and 7, lr 0 and 3e-4); visits=1 and checkpointed visits=4 did not.
See *Measurement limits*.

Seq series at 1x1 (f32, so one precision across the three points):

| seq | total | fwd | bwd | ce | readback | acc | adam | reset | refresh | ms/token |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 10094.8 | 4116.2 | 4661.7 | 195.3 | 18.8 | 60.8 | 494.5 | 401.0 | 0.0 | 78.9 |
| 256 | 27207.8 | 11135.2 | 14534.0 | 261.6 | 60.1 | 121.5 | 491.4 | 426.1 | 0.0 | 106.3 |
| 512 | 42178.6 | 20891.7 | 20321.9 | 195.3 | 85.6 | 55.6 | 400.0 | 228.1 | 0.0 | 82.4 |

The per-step optimizer/accumulator/reset/refresh block is ~0.7-1.0 s: 9.3 % of
the step at seq 128, 3.9 % at 256, 1.6 % at 512.  It is real but it is not the
reason for the 5.5x.  The larger visit-independent term is the LM head and loss;
the 256/1/1 vs 256/2/1 forward difference is 6.55 s for one visit, leaving
~4.6 s of visit-independent forward at 256.

Seq 128, the combined point that completed end to end (ternary):

| v | e | total | fwd | bwd | ce | readback | acc | adam | reset | refresh |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 9486.5 | 4006.7 | 4463.3 | 55.3 | 15.9 | 62.4 | 336.8 | 241.3 | 301.6 |
| 2 | 2 | 18050.7 | 6968.0 | 8738.5 | 60.2 | 22.5 | 89.3 | 622.1 | 448.3 | 539.3 |

## Expected vs measured, per axis

| axis | comparison | expected if the naive model held | measured |
|---|---|---|---|
| visits | 2 vs 1 @ e1, seq 256 | 2.0x | 1.43x total (1.58x fwd, 1.39x bwd), diluted by the visit-independent head/loss |
| visits | 4 vs 1 @ e1, seq 256 | 4.0x | 4.04x total; checkpointing is on at 4, as documented |
| visits | 4 vs 2 @ e2, T4 archive | 2.0x | 1.92x |
| visits | 10 vs 2 @ e2, T4 archive | 5.0x | 4.06x |
| experts | 2 vs 1 @ v1, seq 256 | 2.0x if both FFNs were computed | 0.99x total (0.98x fwd, 1.02x bwd) |
| experts | 2 vs 1 @ v2 (single-step T4-equivalent local) | same | ~1.02x |
| combined | (2,2) vs (1,1), seq 128 | ~2x for top-1 MoE | 1.90x |
| combined | the question's pair | claimed 4x, observed 5.5x | not a pair: different model, batch and commit |

The 4x "expected" ratio assumed experts doubles the FFN work.  For top-1
routing it does not: every token selects one expert and only that expert's rows
are gathered and multiplied.  The parameter count doubles, the FLOPs do not.

## Candidates and what rules them out

**Superlinear in visits.**  No.  T4 `v2 -> v4 -> v10` is 1.92x and 4.06x for
2x and 5x visits.  Locally `v4/v1 = 4.04x`.  The v4 path is the checkpointed
path (`checkpoint_visits = model.config.visits >= 4` in
`GpuModel::from_f32_model_with_precision`), and it does **not** engage at 2.
The v4 backward is larger because it recomputes each visit's forward
(`bwd 79.6 s` vs `14.6 s` at v1) but the total still scales linearly.

**Superlinear in experts.**  No.  `experts=2` at `visits=1` is 27067.8 ms vs
27443.5 ms, i.e. slightly *faster*.  The router reads back `seq * experts`
floats once per layer application, but on this device that stall is smaller
than the noise.  The forward code dispatches only the selected rows for each
expert and skips an expert with no rows; it is not dense-then-mask.  The
backward matmul call counts rise from 56 to 88 dA/dW calls (the router plus two
half-row expert FFNs), not to two full-token FFNs.

**Attention not sharing K/V across visits.**  True, but it is the correct
training path: each visit has a different hidden state, so each visit's K and V
are genuinely different.  The profiler shows attention backward calls 8 -> 16
and time 10.7 -> 21.4 s for v1 -> v2 at seq 256 on this adapter, i.e. exactly
2x, not superlinear.  `FirstVisitShared` is an inference approximation; in
training it would change numerics.  Attention is also a much larger share of
the step on this Intel adapter than on a T4, so this measurement does not
justify the shared-KV argument for training.

**Constant fixed overhead.**  Partly.  The optimizer/accumulator/reset/refresh
block is ~1 s per step and is 9 % of a seq-128 step but 1.6 % of a seq-512
step.  The bigger visit-independent cost is the tied LM head plus loss: the T4
forward intercept is 4.98 s from the three visit points, and locally the
256/1/1-vs-256/2/1 forward difference leaves ~4.6 s of constant.  This is why
the two-point visit ratio is 1.43 at seq 256 but 1.90 at seq 128, and why the
question's 5.5x cannot be read as a per-visit scaling factor.  It does not
produce 5.5x.

## Why the 7x backward ratio is not a backward scaling result

`2.77 s` is the dense 118.1M `b249465` backward with #83 already in it.  `20 s`
is the looped 2x2 per-window backward on `62b3f67`, which predates #83.  The
#83 commit measured a single Loss node at **5355 ms** on a T4 at seq 1024, and
that node is in every window of the 5M run.  Removing it alone takes the
per-window backward from ~20.6 s to ~15.3 s; the attention lane restore in the
same commit accounts for another ~1.2 s and the layer-scalar reduction for
~0.5 s (the last one is `b249465`, not `da4c76f`, so count ~6.5 s total for
main).  The rest of the 7x is the different model shape and the different
commit, not a superlinear backward.

## What the 5M-token run should expect

The 41 h figure is correct **for 62b3f67**:

* `1,310,720` tokens in `39,391 s` = 33.26 tok/s, so 5M tokens = 150,300 s = 41.8 h.
* At 30.5 s/window: `5,000,000 / 1024 * 30.5 = 148,900 s = 41.4 h`.

On `da4c76f`, the same 2x2 shape should be faster because #83 is in main and is
not in 62b3f67.  Subtracting the measured #83 loss node (5.3 s/window) and its
attention lane restore (~1.2 s/window) gives ~24 s/window:

* `5,000,000 / 1024 * 24.0 = 117,200 s = 32.6 h`.

So budget **~32-34 GPU-hours** for the 5M run on `da4c76f`, not 41, but do not
budget less than ~32 without a fresh T4 probe.  The exact `da4c76f` T4 number
for this shape was not measured (no T4 quota); this is the 62b3f67 measurement
minus the fixes that landed after it.  A 20-step batch-4 probe on `da4c76f`
should show ~24-25 s/window (or ~40-42 tok/s).  If it still shows 30.5 s/window,
the fixes did not transfer and 41 h is the right number for the old code.

The 34 tok/s itself is not a different shape: it was measured on the exact
110,729,480-parameter 2x2 model.  What was a different shape is the 5.55 s
baseline it was compared against.

## Measurement limits

* This is an Intel HD Graphics 530, ~10-20x slower than a T4.  Only relative
  numbers are used.  T4 absolute numbers above are from the archived logs.
* seq 512 at visits 2 lost the Vulkan device during the first forward (both
  ternary and f32).  seq 512 at visits 1 completed three stable f32 steps
  (42.2/41.8/42.6 s) and then the post-run parameter check found a NaN
  (`layer5.o`); the timings are still usable.  The ternary 512 1x1 run lost
  the device before step 1.  So the seq series has a 1x1 512 point only.
* At seq 256, every `visits=2` run produced a NaN gradient by step 2 or 3:
  ternary lr 3e-4 (seed 42), ternary lr 0 (seed 42), f32 lr 0 (seed 42),
  ternary lr 0 (seed 7).  `visits=1` and checkpointed `visits=4` completed.
  The same 2x2 config completed four steps at seq 128.  This was not chased
  because it is not the scaling question and the task records a pre-existing
  Intel 1-ULP ternary parity failure, but it is more serious than a cost
  question: if it reproduces on llvmpipe or a T4 it needs its own task.  It is
  why the seq-256 visits=2 rows have one steady step.
* No source change is made.  There is no superlinear behaviour to fix and no
  unambiguous bug in the scaling path.

## Reproduction

The commands are the documented 111M shape with `--visits`/`--experts` varied,
`--batch-size 1`, `--seq-len` 128/256/512, `--learning-rate 0`,
`--ternary-refresh-every 10`, `--checkpoint-every 0`, `--precision
ternary|f32`, and `FERRISRES_PROFILE_BWD_SPLIT=1` on one run per point for the
call counts.  Build and run with
`CARGO_TARGET_DIR=/tmp/opencode/target-frs-scale cargo build --release`; the
adapter is selected with `WGPU_ADAPTER_INDEX=0`.
