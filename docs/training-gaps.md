# What stands between here and a trained model

Status: **register, 2026-11-26.** Ordered by what blocks what. Each row names the
one thing that closes it, not a programme.

| # | gap | blocks | closes with | state |
|---|---|---|---|---|
| 1 | **batched step used the last window's gradient** | every GPU training run with `batch_size > 1` | `c5cd360`; kernel gradients were correct on the T4 all along | **closed, verified** |
| 2 | 32k corpus not rebuilt | the first student's tokenizer | `781f28f` + plain-library `/tmp/opencode/corpus-32k/release/plan.json`: **6,076,416 tokens**, 9/9 verify checks, pgrep-identical licence mix | **closed, verified** |
| 3 | corpus is 22.7M tokens, not 300–500M | quality | FineWeb-Edu / FineWeb-2 adapters (parquet converter) | missing |
| 4 | teacher distillation artefact | text-aligned KD | `docs/tasks/topk-teacher.md` | **closed**: `sectionme/qwen3-4b-topk-ferrisres-release`, 5,426,265 records at k=32, alignment 83.0%, manifest verified from the dataset |
| 5 | replay+KL term not in the trainer | non-collapse during SFT | `docs/tasks/replay-kl.md` | task only |
| 6 | no eval suite | any claim that training worked | harness integration + eval runner | missing |
| 7 | no persona/soul data | persona adherence | `soul-*` source rows | planned |
| 8 | **prefill uses one core** | prefill UX on every CPU host | `perf/parallel-prefill` `21e966f`: **2.84× at 512, 3.0× at 2048**, bit-identical logits, 1634 lib tests | **implemented, unmerged** |
| 9 | prefix KV cache not wired to `infer` | prefill UX | wiring task | library only |
| 10 | multi-GPU not wired | throughput | local-SGD coordination | CPU-only proof |

## The order that actually works

1. **Fix #1.** Nothing else produces a model. Two of the three failures so far
   were my own notebook bugs; the GPU defect itself is isolated to the backward
   pass or the optimiser update, because the forward pass agrees with CPU to
   1.1e-5 and the CPU learns on the same data.
2. **#2 while #1 is being fixed.** It needs no GPU, and it is the difference
   between training on 259 byte ids and training on the 32k vocabulary the
   student is specified with.
3. **#3 and #4** are the two inputs to a real run: more tokens, and a teacher
   signal. Neither needs the GPU defect fixed to be *built*.
4. **#5 and #6** before the first long run, not after. A run without an eval is
   a number, not a result.
5. **#7–#10** after the first checkpoint exists.

## What the first real sessions actually uncovered (2026-11-26)

Four defects, each hidden behind the one before it. None was a performance
problem; all four had to be fixed before a step of real training could run.

| # | defect | discovered by | status |
|---|---|---|---|
| a | `step_accumulated` used the last window's raw gradient | reading the loop after a CPU reference fell and the GPU rose | fixed `c5cd360` |
| b | 32k vocabulary exceeded 65,535 dispatch groups (98,304) | the first real session panicking in `gpu_train_backward` | fixed `fa74d2f`, verified on lavapipe |
| c | GPU diverges at `3e-3` where the CPU converges; falls at `1e-4` | LR sweep, same data and seed | **open** — not reproduced at `3e-3` in the 2026-12-10 record; parameter drift isolated to Adam's `±lr` on gradients below the f32 floor |
| d | 768 wide at 256 tokens loses the iGPU device | seq bisect: 160 runs, 192 dies, superlinear | **open** — a lavapipe 768×256 forward did not reproduce it; no iGPU watchdog test yet |

The configurations, the measured loss/parameter tables, the batch/2D-fold checks
and the bf16 embedding-gather question for (c) and (d) are in
[`research/gpu-divergence-2026-12-10.md`](research/gpu-divergence-2026-12-10.md).
Both rows stay open: a software Vulkan device has no watchdog, and the near-zero
gradient signs have no f64 oracle.

Two consequences worth keeping:

- **the cheap check that found (a) and (c) was a CPU reference run**, not more
  reasoning about kernels. Every GPU claim in this repository should have one;
- **the first real session was worth more than a week of inference**: it named
  (b) in fifteen seconds, and no amount of reading `gpu_ops.rs` had found it.

## The CPU ceiling the prefill work exposed

`perf/parallel-prefill` measured the parallel ternary kernel at **0.88–0.96
GFLOP/s on 4 threads**, against **36 GFLOP/s** for `matrixmultiply` fp32 GEMM on
the same shape. Threads are now exhausted: the remaining ~40× is the branchy
`if w > 0` inner loop, not the number of cores. Three branches overlap there and
must be reconciled once, not merged blind:

| branch | what it adds | file |
|---|---|---|
| `feat/cpu-bmi2-ternary` `42cf762` | BMI2 `pext` + AVX2 masked adds for the packed path | `src/model/ternary.rs` |
| `perf/ternary-kernels` `9fe334f` | branchless scalar kernels, same dispatch | `src/model/ternary.rs` |
| `perf/parallel-prefill` `21e966f` | MoE expert grouping, attention scratch, batched projections | `cpu_moe.rs`, `cpu_block_attn_res.rs`, `cpu_linear.rs` |

## What this register deliberately excludes

The harness (`agentic-loop`) merge and its release binary, the TPU path, the 9B
tier, multimodal, and the Armor gate. They matter, but none of them moves the
first student closer, and three of them have already cost runs without producing
a measurement.
