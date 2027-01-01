# Logit-lens reportable-content probe — process check

A **process check**, not a final-loss gate (anti-benchmaxing protocol
requirement #4, `docs/research/experiment-robustness.md`). Inspired by the
J-space line of work (Orhan et al.): it asks whether the looped model's
*reportable content* — what the tied head can already name at each layer and
each visit — shifts as the loop runs, rather than scoring the final token
match. It complements the LeapStep probe (`artifacts/leapstep-probe/`):
LeapStep asks whether the residual updates are structured; this asks whether
the reportable content moves.

## Measurement

`logit_lens_probe_reportable_content_profile`
(`src/training/f32_trainer.rs`) trains a 4-layer / hidden-32 / visits-3 /
vocab-32 model for 300 steps on the same deterministic token pattern as the
LeapStep probe, then reads out each layer's and each visit's last-layer
`x_out` through the tied head (`x_out @ embed^T`) and reports top-1 agreement
with the final prediction over all 32 positions.

| quantity | value |
|---|---|
| final loss | 0.0021 |
| per-layer top-1 agreement, final visit | L0=1.000 L1=1.000 L2=1.000 L3=1.000 |
| per-visit top-1 agreement, last layer | v0=0.969 v1=1.000 v2=1.000 |
| seed | `0x1EA` (deterministic given the fixed token pattern) |

## Reading — a null result, recorded as such

On this toy arithmetic pattern (`token t → (3t+1) mod 32`), the reportable
content is **fully formed by visit 0** (0.969) and decodable from **every
layer** (1.000). The extra visits shift nothing measurable. This is the
honest outcome for a task the model solves to loss 0.002 in one visit: there
is no mid-layer emergence and no per-visit drift to observe. The value of the
run is (a) it validates the readout machinery — visit-major cache indexing,
tied-head lens — and (b) it fixes a baseline: the per-visit question needs a
harder task where visit 0 *cannot* solve it, and this probe would then show
whether the loop changes what is reportable. It is a measurement, not a gate:
the test only fails if the readout is degenerate (non-finite agreement).

**Methodology note.** The first version of the probe left `tie_embeddings`
at its default (`false`), so the final logits came from an unrelated random
`lm_head` while the lens read out through `embed` — agreement sat at chance
(0.062) *by construction*. Tying the embeddings (`cfg.tie_embeddings = true`)
is what makes the lens meaningful. Recorded here so the next person does not
re-derive it.

## Reproduce

```
nix develop --command cargo test --lib logit_lens_probe -- --nocapture
# -> logit_lens_probe: final loss = 0.0021; per-layer top-1 agreement with the final prediction (final visit): [L0=1.000 L1=1.000 L2=1.000 L3=1.000]; per-visit agreement at the last layer: [v0=0.969 v1=1.000 v2=1.000]
```

Run date: 2026-12-31. CPU, i5-6500T. The number is deterministic for the fixed
seed; cross-machine floating-point drift could move the last digit.
