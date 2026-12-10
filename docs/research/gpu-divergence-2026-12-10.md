# GPU divergence at 768 wide — diagnostic record, 2026-12-10

Status: **measurement, 2026-12-10.** Branch `diag/gpu-divergence-768`, tests in
`tests/gpu_train_parity.rs` at `98175f2`. The section this record belongs to is
gap (c) and (d) in [`../training-gaps.md`](../training-gaps.md) ("GPU diverges at
`3e-3` where the CPU converges" and "768 wide at 256 tokens loses the iGPU").

Read the labels as [`../roadmap.md`](../roadmap.md) defines them: **Verified** =
a command was run and its output recorded; **Implemented** = code exists but no
run demonstrated it; **Designed** = written intention only. `[M]` marks a number
measured in this worktree; `[E]` marks an inference.

## 0. What was tested, and what was not reproduced

The field report said the GPU diverges at `lr = 3e-3` where the CPU converges,
and falls at `1e-4`. It also said 768 wide at 256 tokens loses the iGPU device.

**No loss blow-up was reproduced under any configuration below.** Every case was
a GPU-vs-CPU comparison of the same tokens, seed and learning rate, forward and
backward on the GPU graph and on the `F32Model` oracle. Both paths stayed in the
same loss basin. What did exceed the f32 noise floor was **parameter drift**
(§3), and its cause was isolated to the Adam update itself (§4), not to the
batch scaling, the 2D workgroup fold or a kernel.

All runs used the software Vulkan device on this host:

```text
VK_ICD_FILENAMES=/run/opengl-driver/share/vulkan/icd.d/lvp_icd.x86_64.json
```

lavapipe is corrective only: timings are not representative, numerics are f32.

## 1. Configurations actually run

Common: `hidden=768, num_layers=1, num_heads=8, num_kv_heads=2, head_dim=96,
intermediate=1024, rope_theta=10_000, eps=1e-6, visits=1, experts=1,
tie_embeddings=false, attention=Full`, seed `0x7680_5EED` (32k-vocab test uses
`0x32768_5EED`), `lr=3e-3`, Adam `(0.9, 0.999, 1e-8)`. CPU oracle is
`F32Model` + `Adam`; GPU is `GpuModel`.

| case | seq | batch | precision | vocab | steps | test (`tests/gpu_train_parity.rs`) |
|---|---|---|---|---|---|---|
| single window | 32 | 1 | f32 | 1024 | 25 | `diagnostic_768_wide_divergence_against_cpu_oracle` |
| batch | 32 | 4 | f32 | 1024 | 25 | `diagnostic_768_batch_gradient_accumulation` |
| batch | 32 | 8 | f32 | 1024 | 25 | same test, second loop |
| precision | 32 | 1 | bf16 | 1024 | 10 | `diagnostic_768_bf16_ternary_ste_against_cpu_oracle` |
| precision | 32 | 1 | ternary | 1024 | 10 | same test, second loop |
| Adam fold | 16 | 1 | f32 | 32768 | 3 | `diagnostic_vocab32768_adam_2d_workgroup_fold` |
| isolation | 32 | 4 | f32 | 1024 | 1 + a fresh step 2 | `diagnostic_768_batch_step1_sign_flip_isolation` |

Batch windows come from `WindowSampler` over 64 shuffled windows of a random-token
corpus (vocab 1024). The CPU oracle averages the same windows' gradients; the GPU
runs `forward → backward → accumulate_grads` per window and one
`step_accumulated(lr, batch)`. The batch test prints `grad_scale = 1/batch`
(0.25 and 0.125) and asserts the sampler returned exactly `batch` windows.

Run command, one test at a time:

```bash
flock -w 3600 /tmp/opencode/build.lock nix develop --command bash -c '
VK_ICD_FILENAMES=/run/opengl-driver/share/vulkan/icd.d/lvp_icd.x86_64.json \
CARGO_TARGET_DIR=/tmp/opencode/target-q8 CARGO_BUILD_JOBS=4 \
cargo test --release --test gpu_train_parity <filter> -- \
  --ignored --nocapture --test-threads=1'
```

Result: each of the four new tests **1 passed, 0 failed** (110.14 s, 12.12 s,
3.75 s, 12.21 s).

## 2. Loss and parameter results

Losses are means over the batch. `param_abs` is the largest absolute difference
between any post-step parameter, CPU vs GPU. `loss` columns are the last step
unless stated.

| case | step 1 loss CPU / GPU | max loss gap (step) | last loss CPU / GPU | step-1 `param_abs` | last `param_abs` |
|---|---|---|---|---|---|
| batch 1 | 7.332296 / 7.332294 | 4.9e-3 (18) | 0.046648 / 0.045954 | 5.99e-3 | 3.38e-2 |
| batch 4 | 7.047197 / 7.047201 | 0.2065 (19) [E] | 2.939004 / 3.089419 | 5.975e-3 | 5.924e-2 |
| batch 8 | 7.080831 / 7.080832 | 0.08273 (14) [E] | 0.053668 / 0.093168 | 5.960e-3 | 6.811e-2 |
| bf16 | 7.331195 / 7.331194 | 2.563e-3 (10) | 0.076051 / 0.073488 | 5.997e-3 | 2.406e-2 |
| ternary | 7.192692 / 7.192694 | 2.294e-3 (10) | 0.048649 / 0.046355 | 5.994e-3 | 3.145e-2 |
| vocab 32768 | 10.621277 / 10.621275 | 3.790e-4 (3) | 0.028517 / 0.028138 | 5.992e-3 | 7.928e-3 |

`[E]` for the batch max gaps: the loss on random-token windows fluctuates by
design (the batch-4 run sits between 1.8 and 3.1 in its last steps), so the gap
tracks trajectory divergence, not a rise of one path away from the other. Both
batch-8 paths end near 0.05–0.09. This is **not** the reported blow-up.

At step 1, `param_abs` is always ≈ `2 * lr` (6.0e-3), consistent with a small
number of entries taking a full `+lr` step on one side and `-lr` on the other.
Parameters then drift monotonically.

The 768×256 forward was also timed on lavapipe: **0.157 s**, 262,144 logits read
back, no device loss. A software device has no watchdog, so this neither
reproduces nor clears the iGPU defect (gap d).

## 3. The old `lr × windows` bug is gone — Verified

Gap 1 / defect (a) was `step_accumulated` reading the last window's raw gradient,
which made the effective learning rate `lr × windows`. At step 1, with identical
starting parameters, the GPU's **summed** parameter gradient matches the CPU
oracle's summed gradient to **2.026e-4** (embed) at both batch 4 and batch 8.
A last-window-only gradient differs from the sum at O(1) on this shape, so the
test would fail loudly if the defect returned. `grad_scale` is `1/windows`
(0.25 / 0.125) and is printed.

Per-tensor `param_abs` at step 1 is 5.96e-3, not `(windows-1) * lr` (9e-3 or
21e-3) spread across the tensors: of 5,411,521 parameter elements, 160 moved by
more than 2e-3 and 192 by more than 1e-3. A scale error would move millions.

## 4. The shared smallest cause — Verified measurement

The step-1 sign-flip isolation (batch 4) gives the mechanism directly:

- **163 gradient sign flips** across the 5.4M parameters;
- all flipped entries have `|g| < 4.3e-5`; the largest flipped gradient per
  tensor ranges from `1.3e-6` to `4.3e-5`; they are cancellation residues, not
  well-conditioned gradients;
- the worst element, `layer0.k[71007]`: pre `-1.230857e-2`, CPU post
  `-9.323589e-3`, GPU post `-1.529877e-2`; CPU gradient `-7.95e-6`, GPU
  `+1.22e-5`; CPU Adam `m=-1.99e-7, v=3.95e-15`, GPU `m=+3.05e-7, v=9.31e-15`;
- **step 2 rerun from the CPU's step-1 parameters on a fresh GPU model**:
  gradient difference **2.62e-4**, versus **2.55e-2** at step 2 of the diverged
  batch run.

So the first-step difference is the f32 summation-order difference between the
CPU row loops and the GPU tiled kernels (~1e-4 relative on a well-conditioned
gradient). At entries whose true gradient is a ~1e-6 cancellation residue, that
difference is larger than the value and flips its sign. Adam's update is

```text
p -= lr * m_hat / (sqrt(v_hat) + eps)  ≈  ±lr    regardless of |g|
```

so a sign flip becomes a full-size step the other way, and the resulting
parameter difference feeds the next step's gradients. The cascade — not a larger
effective step — explains the growing `param_abs` at batch 1/4/8 and at bf16 and
ternary. It is size-sensitive because the number of near-zero gradient entries
grows with tensor size.

This is a **Verified** observation of both paths; it is not yet established which
side's sign is numerically correct for those entries (no f64 oracle).

## 5. Adam's 2D workgroup fold is correct at 32k vocab — Verified

`huge_numel = 768 × 32768 = 25,165,824`, so Adam needs
`25,165,824 / 256 = 98,304` workgroups: the dispatch folds them as
**`gx = 65,535`, `gy = 2`** (the 65,535 per-dimension cap). Step 1:

| quantity | value |
|---|---|
| loss CPU / GPU | 10.621277 / 10.621275 (1.9e-6) |
| logits max abs | 2.836e-4 |
| gradient max abs (embed) | 2.367e-4 |
| Adam `embed` m / v relative | 1.510e-4 / 1.810e-4 |
| Adam `lm_head` m / v relative | 6.546e-5 / 7.604e-5 |
| post-step `param_abs` | 5.992e-3 |

Steps 2–3 move only through the §4 cascade: logits 1.165e-2 then 7.585e-2,
`param_abs` 6.007e-3 then 7.928e-3, loss gap 1.354e-4 then 3.790e-4. The fold
reads and writes every element exactly once; no split-grid defect.

## 6. bf16: the embedding gather bypasses the forward transform — open design question

`Precision::Bf16` is documented as rounding **every** tensor, including the
embedding and head (`ternary::forward_weight` returns a rounded copy for every
name). In the graph, `GpuModel::embedding_forward` gathers from
`self.weights["embed"]` — the f32 master — not from
`self.forward_weights["embed"]`. The rounded embedding buffer is created but is
not read by the forward pass.

A CPU STE oracle was built two ways, both with the same per-step refresh as
`--ternary-refresh-every 1`:

| oracle | step-1 logits max abs | step-1 gradient max abs | step-1 loss gap |
|---|---|---|---|
| rounds every tensor (documented transform) | 3.750e-2 | 1.711e-2 (embed) | 5.0e-4 |
| leaves the embedding gather unrounded (actual GPU path) | 2.835e-4 | 1.639e-4 (embed) | 9.5e-7 |

So the entire bf16 step-1 mismatch is the unrounded embedding table; once the
oracle matches the actual path, bf16 agrees to f32 noise and the later gap is the
same §4 cascade (step 10 loss gap 2.563e-3).

**Open design question, not a fix.** Either the doc should say bf16 leaves the
embedding table at f32, or the gather should read the forward buffer. Choosing
changes the numerics of every bf16 run, so it needs a decision, not a patch
inside a diagnostic branch. Ternary is unaffected: `should_quantise_tensor`
excludes the embedding deliberately, and ternary's step-1 agreement is
logits 2.280e-4 / gradients 1.924e-4.

## 7. Unverified

- **lavapipe only.** No iGPU was used; the 768×256 device-loss claim (gap d) is
  not tested and is not cleared by a 0.157 s software-device forward.
- **Sampled random tokens, not the real corpus.** Window contents are synthetic,
  so the batch loss levels and the link from parameter drift to a real-run
  blow-up are inference `[E]`, not a measured training run.
- **No bf16 or ternary with `batch > 1`.**
- **Vocab 32768 ran 3 steps only**, seq 16, one layer.
- **No f64 oracle** for the near-zero gradient entries, so neither the CPU nor
  the GPU sign is established as the correct one; the finding is that they
  disagree below the f32 floor and Adam amplifies the disagreement.
- Nothing here is an **Implemented** or **Designed** fix: no training code was
  changed. The committed artefacts are the ignored tests only.
