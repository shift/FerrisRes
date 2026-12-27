# M3.2 — Activation-Aware Group Scales (AWQ-lite) (design)

Status: **Designed** (no code yet).

## Goal

A fourth arm of the master-free experiment: replace the abs-mean ternary scale
with an *activation-aware* scale, so groups that carry large activations get
more precision budget. Decide whether this closes the 4.6 % gap the `adapter`
arm (master-free) leaves at hidden ≥ 256.

## Background

Current ternary quantisation (`ternary::TernaryTensor::quantise`) uses a
per-group abs-mean scale: `scale = mean(|w|)`, `q = clamp(round(w/scale), -1, 1)`.
Every group is treated equally regardless of how much the downstream activation
depends on it. AWQ (Lin et al.) observes that a small fraction of "salient"
channels dominate the output; protecting them with a larger scale reduces
quantisation error where it matters.

## Scheme (AWQ-lite)

For each linear `W ∈ R^{in × out}` with group size `g`:

1. Collect per-input-channel activation magnitudes `s_j = E[|x_j|]` over a
   small calibration set (N ≈ 128 sequences, no gradients).
2. For each output group, compute a saliency `S_g = sum_{j in group} s_j · |w_{j,g}|`.
3. Scale the group: `scale_g = mean(|w_g|) · (S_g / mean(S))^{α}` with
   `α ∈ [0, 1]` (grid-searched; AWQ default 0.5).
4. Quantise: `q_g = clamp(round(w_g / scale_g), -1, 1)`.

The latent master stays f32; only the *shipping* scale changes. This is a
post-hoc rescale of the ternary artefact, not a training change — which is
why it is a fourth arm of the master-free experiment rather than a new
training path.

## Where it lands

- `ternary::TernaryTensor::quantise_with_saliency(weights, scales_in, group_size, alpha)`
  — new entry point; the existing `quantise` delegates with uniform saliency.
- `export_checkpoint_ternary` gains `--awq-alpha` (default 0.0 = current behaviour).
- Calibration data flows through a new `--calibration-data` flag on `export`.
- `docs/numerics.md` §2 gains a fifth error-source row with measured delta.

## Validation (M3.4 gate)

- Perplexity on a held-out slice: AWQ-lite vs abs-mean vs adapter, at the
  same checkpoint and group size.
- If AWQ-lite closes the 4.6 % gap at hidden ≥ 256, adopt as the default
  export scale; otherwise keep abs-mean and record the null result.

## Out of scope for v1

- Training-time activation collection (use a frozen calibration set).
- Per-channel (not per-group) scales (breaks the 36 MB budget).
- Combining with master-free adapter (separate arm).

## Open questions

1. Calibration set size vs. noise in `s_j`. AWQ uses 128 sequences; measure.
2. Whether α=0.5 (AWQ default) transfers to our 111M shape. Grid {0, 0.25, 0.5, 0.75, 1.0}.
3. Interaction with bf16 latent (M1.2): AWQ rescales the shipping artefact, so
   the latent is untouched. No format change.