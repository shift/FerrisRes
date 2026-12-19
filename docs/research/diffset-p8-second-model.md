# Diffset P8 — second model: MiniCPM5-2B on gw (sleep-cycle evidence target 3, first step)

**Phase:** sleep-cycle evidence generation. Protocol per
`docs/tasks/sleep-cycle-evidence.md` (extension protocol added before these
results). The gw tests are now env-parameterised via `FERRISRES_SWEEP_CONFIG`
(default `minicpm5-1b`, unchanged behaviour); no code change was needed to
target the second model.
**Host:** `gw`, CPU path, `systemd-run --user --scope -p MemoryMax=6G`,
`nice -n 19`, `ionice -c3`, `RAYON_NUM_THREADS=3`; no gateway degradation.

## Model [M]

- `~/models/MiniCPM5-2B-Q4_K_M.gguf`, sha256
  `ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd`
  (1,561,318,368 bytes), config `minicpm5-2b` (42 layers, hidden 2048).
- Corpus: the frozen 20-prompt corpus (same sha256 as P6/P7).

## Identity gates (a)–(d) [M]

All four gates pass on 20/20 prompts (124.1 s): empty overlay, apply→remove,
A→B→A bit-identical to base; worst parity `max|Δlogit| = 3.38e-4` ≤ 1e-3
bound. (Single-prompt run: 2.46e-5.)

## nnz-quality curve [M]

`blk.0.q_proj` (2048×2048), delta 0.25, seed unchanged:

| nnz | argmax flips | max\|Δlogit\| | mean forward (ms) |
|----:|-------------:|---------------:|------------------:|
| 1 | 0/20 | 0.0040 | 753.7 |
| 8 | 0/20 | 0.0100 | 770.3 |
| 64 | 0/20 | 0.0839 | 759.5 |
| 512 | 0/20 | 0.3843 | 764.3 |
| 4096 | 1/20 | 1.4682 | 757.3 |

Disabled-correction control asserted bit-identical at every level (96.7 s).

## Reading

- **The curve shape transfers to a second model size**: same qualitative
  behaviour as 1B — neutral to nnz=512, first flip 1/20 at nnz=4096, flat
  cost. Absolute logit deltas are slightly smaller at equal nnz (hidden 2048
  spreads the correction over more output rows).
- **Cost scales with model size, not nnz**: ~754–770 ms vs ~300 ms on 1B —
  the correction adds nothing measurable on either model.
- Caveats unchanged: one host (no GPU on gw or dev box), 20 prompts,
  random-coordinate edits. "All hardware" still not claimed — this is the
  second *model*, not the second *device class*.