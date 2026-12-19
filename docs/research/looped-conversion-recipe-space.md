# Loop conversion is model-dependent: the recipe is a search space

Status: research note, 2026-12-19. No runs yet. Every number here is a
hypothesis or an estimate, marked [E]; nothing is measured.

## Observation

Published looped models do not agree on how to loop, and an unlooped model
adapted into a looped one rarely prefers the same recipe as a natively looped
model. Examples in the literature notes (`docs/roadmap.md`, looped-depth
section): middle-layer repetition with shared weights, depth recurrence over a
whole stack, per-visit residual coefficients (Loo-P), loop transition blocks at
pass exits (HelixLoop), per-depth LoRA (MixLoop), recurrent-depth modulators
(RLD). Each of those was selected against its own model and benchmarks, not
ours.

So "loop the middle N layers k times" is a baseline, not a default. The
question is not *whether* to loop but *which loop* a given model prefers.

## The recipe space

| axis | choices | why it can change the winner |
|---|---|---|
| loop span | all layers, middle block, last block, alternating | which layers are saturated (idempotent) differs by model |
| visits | fixed k, sampled k, learned halting | compute/quality trade-off differs by task |
| weight sharing | fully shared, per-visit adapter/LoRA, partial (attention vs FFN) | inter-layer redundancy differs by model |
| per-visit residuals | none, fixed scale, learned coefficients | stabilises deep recurrence only where needed |
| pass transition | none, normalisation, transition block | controls the fixed point at pass boundaries |
| KV policy | first-visit shared, per-visit, windowed | memory and accuracy trade-off |
| trainable set | attention only, all, adapters only | the cheapest set that recovers quality |
| finetune budget | tokens, time | the cost side of the comparison |

## Why preferences should differ

- **Depth saturation** is a property of the trained model: some blocks are
  nearly idempotent, so looping them wastes compute; looping a non-saturated
  block changes the function much more and can destabilise it.
- **Inter-layer similarity** decides whether weights can be shared at all; a
  model whose layers are diverse needs per-visit adapters.
- **Scale and tokenizer** change what repetition buys: a 1B model has spare
  capacity, a 15B MoE has routing to disturb.
- Published recipes were tuned on benchmarks that explicitly exclude agentic
  software engineering, our primary use case.

## Experiment

Phase 0 (cheap, internal): one small checkpoint (111M), a fixed short finetune
budget per recipe, 6-8 recipes from the space, PPL plus the task suite.
Matched finetune tokens, seeded, median of runs.

Phase 1 (real model): MiniCPM5-1B on `gw` (CPU, `--threads <= 3`, `nice -n 19`,
`ionice -c3`), once the `convert` path exists. Fewer recipes, same protocol.

Phase 2 (selection rule): a cheap probe (short finetune or a few hundred steps)
predicts which recipe wins the full run. Test the rule on held-out models: it
must name the winner for at least 4 of 5.

Metrics: PPL recovery at matched finetune tokens, PPL at matched wall-clock,
downstream accuracy, seed variance, peak memory.

## Acceptance

- Baseline: the fixed middle-block shared-weight recipe with the same budget.
- Success: the per-model probe picks a recipe that improves PPL recovery by
  >= 0.05 nats [E] at equal tokens, or matches it at lower compute, and the
  probe predicts the winner in >= 4/5 models.
- A negative result is publishable: if no recipe transfers, "loop conversion
  is model-specific" is itself the finding, and the paper-candidate table in
  `docs/research/paper-candidates.md` gets it as a measured claim.

## Guardrails

- `gw` rules apply: no run there counts otherwise; CPU results are never
  reported as GPU results.
- Every number is [M] or [E]; a compile is not a result.
