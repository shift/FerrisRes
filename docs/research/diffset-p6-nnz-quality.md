# Diffset P6 — nnz-quality curve (sleep-cycle evidence target 1)

**Phase:** sleep/dream-cycle evidence generation. Protocol pre-registered in
`docs/tasks/sleep-cycle-evidence.md` before this result existed; that file is
untouched.
**Host:** `gw` (`shift@192.168.1.148`), Intel i5-8400T, CPU path, no GPU.
Run under `systemd-run --user --scope -p MemoryMax=6G`, `nice -n 19`,
`ionice -c3`, `RAYON_NUM_THREADS=3`. Gateway showed no degradation.

## Setup [M]

- Model: MiniCPM5-1B Q4_K_M (`~/models/MiniCPM5-1B-Q4_K_M.gguf`, sha256 in
  `artifacts/summary.json`).
- Corpus: the frozen 20-prompt corpus
  (`docs/research/diffset-prompt-corpus.txt`).
- Tensor: `blk.0.q_proj` (2048×1536). Delta magnitude 0.25 (the identity-gate
  magnitude); signs from seeded splitmix64 (seed `0x9E3779B97F4A7C15`, frozen
  in the test); coordinates by prime strides (7919, 104729) so entries land
  on distinct (row, col) pairs.
- Control: at every level, the same overlay with the correction **disabled**
  reproduced the base bit-identically (asserted) — a wiring bug cannot
  masquerade as degradation.

## Result [M]

Run: `FERRISRES_MINICPM_GGUF=~/models/MiniCPM5-1B-Q4_K_M.gguf
FERRISRES_PROMPT_CORPUS=docs/research/diffset-prompt-corpus.txt
cargo test --release --ignored sparse_overlay_gw_nnz_quality_sweep -- --nocapture`
on gw (38.5 s).

| nnz | argmax flips | max\|Δlogit\| vs base | mean forward (ms) |
|----:|-------------:|----------------------:|------------------:|
| 1 | 0/20 | 0.0323 | 300.2 |
| 8 | 0/20 | 0.0856 | 299.8 |
| 64 | 0/20 | 0.1750 | 303.6 |
| 512 | 0/20 | 0.7759 | 299.7 |
| 4096 | 1/20 | 2.5955 | 306.7 |

## Reading of the curve

- **Behavioural neutrality holds to nnz=512** at delta 0.25: zero argmax
  flips over 20 prompts. The first flip appears at nnz=4096 (1/20) — the
  "makes worse" onset is far out, and it is gradual (max|Δlogit| grows
  roughly linearly: 0.03 → 2.6 over 4096×).
- **Cost is flat**: mean forward wall time is constant within the host's
  noise band (299.7–306.7 ms) across a 4096× nnz range, consistent with the
  P4 timing sweep.
- Caveats, stated plainly: one model, one tensor, one delta magnitude, one
  host, 20 prompts. This is a data point on the curve, not the curve's end;
  the sleep cycle can extend it (other deltas, other tensors, more prompts)
  but may not restate it as a general law.

## What this does NOT claim

- No capability claim. Random-coordinate edits are not edits *toward a
  goal*; the targeted arm stays gated on Row B (real failure logs).
- No threshold was tested against — this is a measurement per the
  pre-registration, not an acceptance gate.