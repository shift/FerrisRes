# R6 CPU-scale proxy: per-visit loop scope (U-Loop style)

**Proxy, not the recipe's acceptance number.** CPU-scale evidence for the
per-visit loop schedule implemented in PR #300 (`--loop-schedule`,
U-Loop style, arXiv 2612.41726). The 111M number waits on Kaggle GPU quota.

## Question

Our loop groups are static: the same layer ranges on every visit. U-Loop says
the recurrent span should contract/expand across iterations. Does a
contracting schedule — the tail of the looped range dropping out on the last
visit — hold loss against a static middle-only group at equal tokens?

## Setup

Identical across arms: seed 42, 25 000 tokens, seq 256, batch 1, lr 3e-4,
hidden 256, 8 stored layers (2 blocks × 4), 4 heads / 1 KV head, head_dim 64,
intermediate 1024, tied embeddings, `--visits 3`, CPU device, i5-6500T.

| arm | loop scope | command fragment |
|---|---|---|
| A whole-stack | every layer ×3 | `--visits 3` |
| B static middle | layers 2–5 ×3 | `--loop-range 2..6 --visits 3` |
| C contracting | layers 2–3 ×3, layers 4–5 ×2 | `--loop-schedule 2..4@3,4..6@2 --visits 3` |

## Result (final train loss at equal tokens)

| arm | final loss |
|---|---|
| A whole-stack | 7.123067 |
| B static middle-only | 7.016881 |
| **C contracting schedule** | **6.995218** |

**C ≤ B ≤ A.** The contracting schedule is the best arm: dropping the tail of
the looped range on the last visit costs nothing and slightly beats the static
middle-only group (−0.022) and whole-stack looping (−0.128). The per-visit
schedule machinery works end to end (train, checkpoint, resume) and the
hypothesis survives its first CPU-scale test.

Raw loss curves: `arm-*.csv` (step, train_loss).

## Caveats

**Under `docs/research/experiment-robustness.md` this run is preliminary, not
confirmatory.** It is single-seed, train-loss-only, with no held-out split — so
the 0.022 C-vs-B delta is within the range one seed can produce by noise, and no
val, budget, or shape counterfactual has been run. It is evidence the machinery
works and the effect is worth testing, not a settled win.

- 25k tokens at 16M params is a smoke scale; the effect size (0.02) is within
  the range where a 111M run could differ.
- One seed (42). The protocol requires ≥3 seeds with mean *and* spread before a
  delta is a result; the 111M R5/R6 comparison on Kaggle is the real acceptance
  test.
- No `--val-data`: the win has not been checked on a held-out split, the
  strongest anti-benchmaxing control. Re-running with val NLL is an open item.
- Visits=3 here (vs visits=2 in the R5 proxy), so these numbers are not
  directly comparable to `artifacts/r5-cpu-proxy/`.
- No equal-visit control, so schedule *shape* is not yet isolated from loop
  *budget* (arXiv 2612.28220 confound).
