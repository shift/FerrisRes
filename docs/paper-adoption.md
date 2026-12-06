# Paper adoption

What we take from the December 2026 paper reviews, and what we deliberately
leave. This is a plan only: no item below is implemented, and no model has
been evaluated.

Date: 2026-12-06.

Reviews complete: 2612.02335 ("HomePeace", a systems description plus a
single-seed study) and 2611.41723 (a harness-design Perspective; it contributes
no adopted item here).

**Not reviewed: 2612.02442.** The review failed with a usage limit and has no
conclusions. Nothing is adopted from it, and nothing should be inferred about
its content.

Current absences this plan assumes: no GRPO/PPO/reward-model/judge code in
`src/training/`, no checkpoint-selection logic, eval specified but unbuilt
(`docs/eval-runner.md`: no command), safety runtime-first in `src/security/`.

## Adopted items

| item | source (paper + section) | repo component | action | effort | why |
|---|---|---|---|---|---|
| Judge hygiene: order swap, re-judge, variance reporting | 2612.02335 | eval (`docs/eval-plan.md`) | adopt | S | A single-order judge score hides position bias; re-judging and reporting variance make the number auditable. |
| Smoothed dev score with top-2 checkpoints rescored in both orders | 2612.02335 | checkpoint selection (absent today) | adopt | S | One noisy dev point must not pick the checkpoint; rescoring the top two in both orders is cheap and removes the obvious artefact. |
| Pre-registered hypotheses and exact intervals (Clopper-Pearson) | 2612.02335 | `docs/eval-plan.md` | adopt | S | Becomes the required reporting format: hypothesis before the run, exact interval after it, counts included. |
| Safety-referral counting with a hard penalty in the eval | 2612.02335 | `src/security/` runtime, eval | adopt | S | The runtime already enforces safety; the eval must count referrals and penalise misses, or a regression is invisible. |
| Consent/opt-in wording for any real chat data | 2612.02335 | `docs/data-retention.md` | adopt | S | Aligns with the existing retention policy; no real chat data is used without explicit opt-in. |
| LLM-as-judge group ranking with hidden facts | 2612.02335 | eval | adapt | M | Useful for ranking candidate answers, but only with hidden reference facts and the judge hygiene above. |
| Teacher-chat SFT data path (distillation) | 2612.02335 | training data path (`docs/distillation.md`) | adapt | M | Fits the existing distillation plan; needs a clean SFT run first. |
| Simulated user with hidden need in the eval runner | 2612.02335 | eval runner (unbuilt) | adapt | M | Exercises multi-turn behaviour, but the runner does not exist yet. |
| Per-step cost and API budget line in `docs/token-economics.md` | 2612.02335 | `docs/token-economics.md` | adapt | S | The document models tokens but has no per-step cost or budget line; a run should state both. |
| GRPO | 2612.02335 | training | defer | L | Needs a working SFT base, a reward interface and a GPU. Not adopted now. |

## Gates

Before items 6–8 (judge group ranking, teacher-chat SFT data, simulated user)
apply, we need:

1. One clean SFT run.
2. A working eval command with a record format.
3. A reward/judge interface that stores per-group scores.

GRPO stays deferred behind the same gates plus a GPU.

## Ignored

4-bit LoRA on a pretrained 4B model (we train from scratch), and user-feedback
loops (there are no users yet).
