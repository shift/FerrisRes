# AsyncGRPO design sketch (not implemented)

Status: design only. `docs/paper-adoption.md` keeps GRPO deferred behind
gates; this sketch records what building it would take, so the gates can be
checked against a concrete plan. No code exists for any piece below.

Date: 2026-12-07.

## What already exists (reuse, don't rebuild)

| piece | where | role in AsyncGRPO |
|---|---|---|
| GPU generator | `src/inference/generator.rs` (`generate`, `generate_stream`) | rollout engine |
| token samplers | `src/inference/sampling.rs` (temp / top-k / top-p) | group sampling |
| trainer step | `src/training/f32_trainer.rs` (`forward` → `backward(d_logits)` → `Adam`) | the policy-gradient step fits this exact interface: GRPO only changes how `d_logits` is computed |
| master/shadow weights | `src/training/shadow_weights.rs` | weight publication to rollout workers |
| checkpointing | `src/training/checkpointing.rs` | reference policy + resume |

## What is missing (the actual work)

1. **Logprob capture during generation.** `sampling.rs` samples from logits
   and discards the distribution. GRPO needs `log π_old(token)` per generated
   token for the importance ratio. Change: samplers return `(token, logprob)`;
   the generator records a per-token logprob vector alongside the tokens.
   This is the smallest hard change and everything else depends on it.

2. **Reward interface.** `trait RewardFn { fn score(&self, prompt: &[u32],
   completion: &[u32]) -> Result<f32>; }` with two implementations:
   - *verifiable*: exact-match / unit-test pass (math, code) — cheap, no API;
   - *judge*: LLM-as-judge with the hygiene rules from `paper-adoption.md`
     (order swap, re-judge, variance).
   Per-group scores must be stored (gate 3 in the adoption doc), not just
   averaged, so checkpoint selection can rescore.

3. **Group-relative advantage.** Pure function: for each prompt's G samples,
   `A_i = (r_i − mean) / (std + ε)`. Trivial, but it defines the data shape
   the trainer consumes: `(prompt, completion, old_logprobs, advantages)`.

4. **GRPO loss → `d_logits`.** Per token:
   `ratio = exp(logπ_new − logπ_old)`,
   `L = −min(ratio·A, clip(ratio, 1−ε, 1+ε)·A) + β·KL(π‖π_ref)`.
   The existing `backward(d_logits)` contract means this is *only* a new
   function producing `d_logits` from (new logprobs, old logprobs, A, ref
   logprobs). No backward-pass surgery. KL needs a frozen reference copy of
   the SFT checkpoint held in memory (or re-forwarded per step).

5. **Rollout workers (the "async" part).** A pool of K workers, each holding
   a versioned weight snapshot, pulling prompts from a queue, emitting scored
   rollouts into a bounded buffer. The trainer consumes the buffer and never
   blocks on generation. Staleness policy: drop rollouts whose snapshot
   version is more than `max_staleness` versions behind; optionally
   importance-correct instead of dropping.

6. **Weight publication.** Trainer publishes a snapshot after each optimizer
   step (the master weights already exist; this is a clone + version bump).
   Workers poll for `version > their_version`. This is where
   `shadow_weights.rs` gets extended, not replaced.

## Data flow

```
prompt queue ──> rollout workers (G samples/prompt, old logprobs)
                      │
                      v
               reward scoring ──> advantage computation
                      │
                      v
        bounded rollout buffer ──> trainer step (GRPO d_logits)
                      │                    │
                      │                    v
                      └────── weight snapshot <── Adam step
```

## Ordering (matches the adoption-doc gates)

1. Clean SFT run (gate 1) — nothing below is meaningful without it.
2. Eval command with record format (gate 2) — also the harness GRPO will be
   judged with.
3. Reward interface + per-group score storage (gate 3).
4. Logprob capture (item 1 above) — then synchronous GRPO is possible:
   workers and trainer in one process, buffer depth 1.
5. Only then make it async (item 5): worker pool, versioned snapshots,
   staleness bound. Async is a throughput optimisation; getting it wrong
   silently corrupts the policy, so it lands last.

## Risks

- **Stale-weight bias**: async rollouts from old weights bias gradients;
  the staleness bound + importance correction is the mitigation, and both
  need eval evidence before trusting a run.
- **Reward hacking**: verifiable rewards are gameable (e.g. printing the
  answer without solving); judge rewards need the swap/re-judge hygiene.
- **Memory**: reference policy + master + optimizer + G× rollout KV. On
  32 GB systems the ternary base + BF16 shadows already use ~27 GB; GRPO
  likely needs the reference policy on CPU or quantised.

## Effort

L, as `paper-adoption.md` says. The trainer-side change is small (one
`d_logits` producer); the rollout/async infrastructure is the bulk.