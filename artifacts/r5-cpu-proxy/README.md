# R5 CPU-scale proxy: middle-only vs whole-stack looping at equal tokens

Records the CPU-scale proxy run for R5 (`docs/looped-model-recipes.md` §R5,
`docs/loop-scope-config.md`). This is **not** the definitive 111M smoke run; it is
the largest honest number this 4-core, no-GPU box could produce. The 111M run
remains the acceptance test.

## Question

Does looping a **middle subset** of layers hold loss at equal tokens versus
looping the **whole stack**? If it holds, the loop gate (R1) has a smaller
surface to learn.

## Setup

- Hardware: 4-core Intel i5-6500T, no GPU, ~16 GB RAM. Three arms run in
  parallel (one core each), single-threaded trainer.
- Model: 16,000,520 params — hidden 256, 8 stored layers (`--num-blocks 2
  --block-size 4`), 4 heads, 1 KV head, head_dim 64, intermediate 1024, tied
  embeddings, vocab 32768.
- Data: `training_data.txt` (children's text), tokenized with
  `artifacts/frs-tokenizer-32k/0.1.0/tokenizer.json`.
- Equal tokens: `--tokens 25000` per arm (98 steps of `--seq-len 256`).
- Seed 42, lr 3e-4, batch 1, f32, `--device cpu`.

Common flags:

```
--data training_data.txt --data-format text \
  --tokenizer artifacts/frs-tokenizer-32k/0.1.0/tokenizer.json \
  --hidden-dim 256 --num-blocks 2 --block-size 4 --heads 4 --kv-heads 1 \
  --head-dim 64 --intermediate 1024 --tie-embeddings --seq-len 256 \
  --batch-size 1 --learning-rate 3e-4 --seed 42 --device cpu \
  --log-every 10 --checkpoint-every 0 --tokens 25000
```

Per-arm loop config:

| arm | loop config | file |
|---|---|---|
| A | `--visits 2` (whole stack loops twice) | `arm-A-whole-stack-visits2.csv` |
| B | `--loop-range 2..6 --visits 2` (layers 2–5 loop twice, ends once) | `arm-B-middle-only-loop-range-2-6-visits2.csv` |
| C | `--visits 1` (no loop) | `arm-C-no-loop-visits1.csv` |

## Result (final training loss at 25k tokens)

| arm | config | final loss |
|---|---|---|
| C | no loop | **6.896** |
| B | middle-only, visits 2 | **6.976** |
| A | whole-stack, visits 2 | **7.031** |

All three started at ~10.49 (= ln 32768, random init) and fell to ~6.9–7.0.

## Reading

- **R5 holds at this scale:** middle-only (B, 6.976) is at or slightly better than
  whole-stack (A, 7.031) at equal tokens, despite B doing less looped compute.
  Looping a middle subset is not worse than looping everything.
- **Looping is not yet a win over no-loop here:** both looped arms sit ~0.08–0.14
  above no-loop (C, 6.896), and C had plateaued while A and B were **still
  descending** at the cut (A 7.47→7.03, B 7.05→6.98 over the last step). At 25k
  tokens the looped arms are undertrained, not broken — the gradient/parity tests
  (`gradient_check_with_loop_groups`,
  `uniform_loop_group_matches_rectangular_gradients`) confirm the backward is
  exact. More tokens/scale is expected to let looping pay off.
- **Caveats:** single seed, tiny model, training (not held-out validation) loss,
  98 steps. Directional evidence only; the 111M smoke run is the acceptance test.
  Under `docs/research/experiment-robustness.md` this run is **preliminary, not
  confirmatory**: no ≥3-seed spread, no held-out split, no budget/shape
  counterfactual.

## Reproduce

```
./target/release/ferrisres train <common flags> --visits 2 --tokens 25000 --output out/A.ckpt
./target/release/ferrisres train <common flags> --loop-range 2..6 --visits 2 --tokens 25000 --output out/B.ckpt
./target/release/ferrisres train <common flags> --visits 1 --tokens 25000 --output out/C.ckpt
```

Run date: 2026-12-28/29. Throughput ~20 tokens/s per arm.