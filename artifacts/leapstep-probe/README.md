# LeapStep predictability probe — process check

A **process check**, not a final-loss gate (anti-benchmaxing protocol
requirement #4, `docs/research/experiment-robustness.md`). It asks whether the
looped model's residual updates are *structured* — whether visit 2's update is
predictable from visit 1's — rather than scoring the final token match.

## Measurement

`leapstep_probe_first_update_predicts_later_updates`
(`src/training/f32_trainer.rs`) trains a 4-layer / hidden-32 / visits-3 model for
300 steps on a deterministic token pattern, reads each visit's last-layer `x_out`
from the `ForwardCache`, and fits a per-dimension affine map of the second update
(`h2 − h1`) on the first (`h1 − h0`).

| quantity | value |
|---|---|
| per-dim affine R² of the 2nd update predicted from the 1st | **0.9403** |
| dims fitted | 32 |
| seed | `0x1EA` (deterministic given the fixed token pattern) |

## Reading

R² ≈ 0.94 means the first residual update predicts the second very well: the
looped visits perform **consistent, structured computation**, not drift. This is
the mechanistic support the loss number alone cannot give — a schedule could "win"
on loss while the updates were unstructured, and this probe would catch it. It is
a measurement, not a gate: the test only fails if the fit is degenerate (0 dims or
non-finite R²).

## Reproduce

```
nix develop --command cargo test --lib leapstep_probe -- --nocapture
# -> leapstep_probe: per-dim affine R² of the second update predicted from the first = 0.9403 over 32 dims
```

Run date: 2026-12-31. CPU, i5-6500T. The number is deterministic for the fixed
seed; cross-machine floating-point drift could move the last digit.