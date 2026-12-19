# Diffset P4 — rows, metrics, and negatives

**Phase:** P4 (rows + metrics + negatives). The frozen pre-registration
(`diffset-acceptance.md`) is untouched; this file records outcomes.
**Host:** `gw` (`shift@192.168.1.148`), Intel i5-8400T, CPU path, no GPU.
All runs under `systemd-run --scope -p MemoryMax=6G`, `nice -n 19`,
`ionice -c3`. Gateway showed no degradation during any run.

## Feature-matrix rows

- **Row A (numerics)** — added to the Verified table in
  `docs/feature-matrix.md`: *MiniCPM5-1B Q4_K_M + sparse-delta overlay
  (edit lifecycle)*. Evidence: identity gates (a)–(d) **pass** on the
  frozen 20-prompt corpus; correction parity max|Δlogit| **1.46e-4** vs the
  1e-3 bound; empty overlay / apply→remove / A→B→A all **bit-identical** to
  base; decode 9.85–10.14 tok/s (nnz=1, within run-to-run noise).
- **Row B (capability)** — recorded as **BLOCKED** in a dedicated
  subsection of `docs/feature-matrix.md` (determination and searches in
  `diffset-p3-results.md`). No real held-out failure cluster with a
  deterministic repro exists, so no capability row is claimed and no episode
  is fabricated. The retrieval infrastructure (`src/edit/retrieval.rs`) is
  delivered and unit-tested but exercised only against fixture episodes,
  which are excluded from verified counts.

## Multi-entry timing sweep (criterion #8) — recorded [M]

Deferred from P1. Run on `gw`, best-of-7 forwards of the P0 prompt per level.
Coordinates are derived from the loaded `blk.0.q_proj` shape (**2048×1536**),
so every entry is in range and actually applied (out-of-range entries would be
silently skipped and would measure nothing). Two independent runs:

| nnz | run 1 delta vs base | run 2 delta vs base |
|----:|--------------------:|--------------------:|
| 1 | +0.08% | −0.39% |
| 8 | +2.21% | −0.36% |
| 64 | +2.85% | −2.31% |
| 512 | +2.70% | −0.19% |
| 4096 | −0.57% | +0.18% |

Base (no overlay) forward ≈ 455–458 ms. Every delta is within the host's
±2–3% run-to-run noise band (the 35 W package limit swings core clocks), and
several are *negative* — physically impossible for added work — which is the
signature of noise, not signal.

**Conclusion:** the output-space correction adds no measurable overhead up to
nnz=4096 on this host. This is expected: the correction is O(nnz)
multiply-adds per forward over a fused quant GEMV that is O(rows×cols)
= O(3.1M) per layer. The P1 nnz=1 result ("within run-to-run noise") is
confirmed and extended to nnz=4096.

## Negatives recorded (not hidden)

- **Row B BLOCKED** (above). No capability row; retrieval is infrastructure
  only.
- Pre-existing test failures on a clean dev-box tree, unrelated to this work:
  `ternary_quantise_parity::device_and_host_quantise_agree_elementwise`
  (1-ULP float difference, host −0.9039138 vs device −0.90391386) and
  `multi_gpu::launcher::tests::one_failing_child_fails_the_run_and_kills_the_rest`
  (timing flake under CPU contention).

## Machine-readable summary

`artifacts/summary.json` carries the structured record (host facts, SHA-256
pins, identity gates, prefill/decode, retrieval/oracle counts, negatives).
`reprefill_ms` was initially a recorded gap (no mid-session swap path);
the follow-up in `docs/research/diffset-p5-swap-reprefill.md` implements
the KV-contract swap (`swap_sparse_overlay_and_reprefill`) and measures it
on gw: min 194.2 / median 242.6 / mean 252.8 / max 317.6 ms [M].

## What this does NOT claim

- No decode tok/s *improvement* from the overlay. There is none: the overlay
  is a runtime output-space correction, not an optimisation, and its cost is
  within noise.
- No capability row (Row B BLOCKED).
- No on-disk merge into the K-quant base; rollback is dropping the correction.