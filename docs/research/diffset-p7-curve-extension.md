# Diffset P7 — nnz-quality curve extension (magnitude + tensor axes)

**Phase:** sleep-cycle evidence target 1, extension runs. Extension protocol
added to `docs/tasks/sleep-cycle-evidence.md` **before** these results
existed. Seed unchanged (`0x9E3779B97F4A7C15`); the disabled-correction
control was asserted bit-identical to base at every level of every run.
**Host:** `gw`, CPU path, `systemd-run --user --scope -p MemoryMax=6G`,
`nice -n 19`, `ionice -c3`, `RAYON_NUM_THREADS=3`; no gateway degradation.

## Runs [M]

Each run: `FERRISRES_MINICPM_GGUF=~/models/MiniCPM5-1B-Q4_K_M.gguf
FERRISRES_PROMPT_CORPUS=docs/research/diffset-prompt-corpus.txt` plus the
axis knob below, `cargo test --release --ignored
sparse_overlay_gw_nnz_quality_sweep -- --nocapture` (~39 s each).

### Magnitude axis (`blk.0.q_proj`, 2048×1536)

| nnz | Δ=0.05 flips | Δ=0.05 max\|Δlogit\| | Δ=0.25 flips (P6) | Δ=0.25 max\|Δlogit\| | Δ=1.0 flips | Δ=1.0 max\|Δlogit\| |
|----:|-------------:|---------------------:|------------------:|---------------------:|------------:|--------------------:|
| 1 | 0/20 | 0.0065 | 0/20 | 0.0323 | 0/20 | 0.1262 |
| 8 | 0/20 | 0.0172 | 0/20 | 0.0856 | 0/20 | 0.3400 |
| 64 | 0/20 | 0.0349 | 0/20 | 0.1750 | 0/20 | 0.7160 |
| 512 | 0/20 | 0.1579 | 0/20 | 0.7759 | 0/20 | 2.6889 |
| 4096 | **0/20** | 0.4783 | **1/20** | 2.5955 | **3/20** | 9.7073 |

Mean forward wall time stayed in the host noise band (297.3–313.1 ms) across
all three runs — cost is flat in nnz **and** in delta magnitude, as expected
for a sparse correction.

### Tensor axis (delta 0.25)

| tensor | shape | nnz=4096 flips | nnz=4096 max\|Δlogit\| |
|--------|-------|---------------:|-----------------------:|
| `blk.0.q_proj` | 2048×1536 | 1/20 | 2.5955 |
| `blk.1.k_proj` | 256×1536 | 1/20 | 2.8730 |

**Caveat, stated plainly:** `blk.1.k_proj` has only 256 rows, so nnz=4096
means coordinates repeat (~2.7× per coordinate) and deltas accumulate at
repeated coordinates. The k_proj point is therefore *not* comparable to the
q_proj point at equal nnz — it measures accumulated deltas on a small
tensor. A per-coordinate-normalised comparison would need a follow-up run.

## Reading of the extended curve

- **Onset of argmax flips tracks delta magnitude**, as expected: 0.05 stays
  neutral even at nnz=4096 (0/20); 0.25 flips 1/20 at 4096; 1.0 flips 3/20.
  The flip threshold sits between 0.05 and 1.0 per coordinate at this nnz.
- **Cost is flat in both axes** — the correction is free in wall time and
  the only cost axis is behavioural (logit perturbation), which is exactly
  what the curve quantifies.
- Still one model, one host, 20 prompts, random-coordinate edits. These are
  three more data points on the curve, not a law; the targeted arm remains
  gated on Row B.