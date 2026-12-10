# Fitting seq 4096 GPU training on a 16 GiB T4 — record, 2026-12-10

Status: **measurement and implementation, 2026-12-10.** Branch
`fix/wgpu-seq4096-buffer`, rebased onto `main` at `18c9bb3`. `[M]` marks a
number measured in this work; `[I]` marks an inference that was not directly
measured.

The production 111M pretrain

```
ferrisres train --device gpu --precision f32 --seq-len 4096 --batch-size 1
  --vocab 32768 --tie-embeddings --visits 2 --experts 2
  --mtp-loss-weight 0.5 --rirope-block-size 8
```

failed **before step 1** with `wgpu error: Out of Memory`, while the same
model at seq 1024 passed. It now trains 3/3 steps at seq 4096 on a T4 with a
9.5 GiB peak.

## 1. Device limits: measured, and not the cause `[M]`

A 4096 × 32768 f32 logits block is **536,870,912 bytes (512 MiB)**. That
prompted the hypothesis that `wgpu::Limits::default()` was the cause. The T4
adapter and the granted device both report far more:

| limit | `Limits::default()` | T4 Vulkan adapter `[M]` | granted device `[M]` |
|---|---:|---:|---:|
| `max_buffer_size` | 268,435,456 (256 MiB) | 4,292,870,144 (4.29 GB) | 4,292,870,144 |
| `max_storage_buffer_binding_size` | 134,217,728 (128 MiB) | 2,147,483,644 (2.15 GB) | 2,147,483,644 |

The training path already requested `adapter.limits()` through
`WgpuCompute::new` (the fix from `9d2f835` / `7bfa0e8` is on `main`), so the
512 MiB buffer was admissible. A run on `main` still OOMed. **Device limits
were not the cause of the 4096 failure.** `[M]`

`GpuMatmulAccelerator::new`, the GGUF device and the transformer test device
still requested `Limits::default()`. Those are now fixed too, so no device
path carries the 256 MiB/128 MiB defaults.

## 2. The real allocations `[M]`

With `FERRISRES_ALLOC_TRACE=1`, the last allocation before the T4 OOM named
the real costs:

1. **Attention backward scratch.** `NodeKind::Attention` backward allocated
   `probs` and `ds` as full `[heads, seq, seq]` f32 blocks:
   `16 × 4096 × 4096 × 4 = 1,073,741,824` bytes **each**, once per layer
   application. One 1 GiB `attn_probs` was live when the next 1 GiB
   `attn_ds` allocation failed.
2. **Both visits held.** `visits=2` retained both visits' layer activations
   at once. The final 512 MiB `logits` allocation then failed at **~12.3 GiB
   GPU used** (12,304 MiB sampled), with 0 loss lines. `[M]`

The first fix attempt, head-chunked attention backward alone, lowered the peak
from 14,100 MiB to 12,304 MiB but still OOMed on the `logits` allocation. `[M]`

At seq 1024 the same configuration peaks at ~8.5 GiB and fits. `[M, from the
prior smoke]`

## 3. Fix `[M]`

- **Head-chunked attention backward.** `attention_bwd_a`/`attention_bwd_b`
  now carry a `head_offset` and index their scratch by a local head. The
  backward dispatches in chunks no larger than 64 MiB of scratch per buffer
  (at seq 4096 one head = 64 MiB, so two buffers = 128 MiB instead of 2 GiB).
  One scratch pair is allocated on `BackwardPass` and grown, then reused for
  every layer: the backward encoder is submitted once, so per-layer scratch
  could not be recycled by the allocator. Chunks write disjoint heads, so the
  result is identical; the GPU gate reports an exact 0 difference.
- **Visit checkpointing at long sequences.** When `seq_len >= 2048` and
  `visits > 1`, the trainer keeps one visit's activations and recomputes them
  in backward (`needs_visit_checkpointing`). `FERRISRES_CHECKPOINT_VISITS=0`
  or `=1` overrides for a measurement.
- **Preflight named OOM.** `WgpuCompute::ensure_logits_fit(seq_len, vocab)`
  fails before any allocation with a `FerrisResError::OOM` naming the required
  bytes, `max_buffer_size` and `max_storage_buffer_binding_size`, instead of an
  anonymous wgpu OOM after step 0.
- **Adapter limits in the remaining device paths.**
  `GpuMatmulAccelerator::new`, `quant_gpu::create_device` and the transformer
  test device request `device_limits(&adapter.limits(), ...)`; the GpuForward
  buffer probe uses the granted device limits.
- **`FERRISRES_ALLOC_TRACE=1`.** Env-gated `gpu_alloc label=… bytes=…` lines in
  `GpuBuffer`, which is how the 1 GiB blocks were found. Off by default.

Tests: non-GPU tests pin the 512 MiB production shape, the named
default-limit rejection, adapter-limit acceptance for 4096 and 8k, and the
visit-checkpointing threshold. GPU tests:
`gpu_train_parity` (rc=0) and a new
`attention_backward_head_chunks_match_full_dispatch` that compares
`head_chunk=1` with `head_chunk=heads` on dq/dk/dv.

## 4. T4 smoke `[M]`

Kernel `sectionme/ferrisres-oom-4096-smoke` **version 4, COMPLETE**, on branch
commit `7a2155d` (the pre-rebase commit; the rebased code is unchanged).
Adapter: **Tesla T4, Vulkan**. Generated 3.6 MB corpus, 729,088 tokens, batch
1, 3 steps, f32, MTP + RiRoPE.

| metric | value |
|---|---:|
| OOM | none |
| steps | 3 / 3 |
| loss | 10.568389 → 6.985837 |
| tokens/s | 350.25 |
| peak GPU | 9,488 MiB |
| training wall clock | 51 s |
| baseline (same code, visit checkpointing off) | OOM allocating `logits`, 12,304 MiB peak |

The kernel also passed `gpu_train_parity` (rc=0) and the head-chunk equality
gate (`dq=dk=dv=0.000e0`) on the T4.

## 5. Cost `[M]`

Visit checkpointing trades memory for recompute. At 4096/batch 1 on the T4:

- forward ~4.6–5.0 s per step;
- backward ~7.0–7.6 s per step;
- total ~11.7–12.7 s per step (~350 tok/s).

Head chunking does not change arithmetic; it adds dispatch count (16 head
chunks × 2 kernels per attention at seq 4096), which is small next to the
O(seq²) work.

## 6. What remains `[U]`

- The production `frs_s_pretrain` kernel still pins
  `integrate/agentic-vision-perf @ 7cce05b`; this branch must be merged there
  or the kernel retargeted before the 5.5 h run uses it.
- Not exercised: the real pile-60k + agentic corpus mix, validation windows,
  checkpoint export and resume, MTP/RiRoPE over a long run, and multi-GPU.
- The smoke is 3 steps on a tiny generated corpus; it is evidence that 4096
  fits, not a throughput or convergence result for the 5.5 h run.
