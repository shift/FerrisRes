# Mid-session weight trials

Status: **implemented, 2026-12-07.** Replaces the simulated
`SelfModificationGuard::sandbox_trial` with a real, reversible A/B measurement.
A trial is evidence, never a commit.

## Why

The previous sandbox reported `quality_delta` from
`importance * learning_rate * 10` plus noise. That formula cannot distinguish an
improvement from a degradation; every plausible change "passed". The guard had
no way to reject a bad candidate, so the safety protocol was decorative.

A real trial needs two properties:

1. **Reversibility.** Turning the candidate on must not change any base weight,
   and turning it off must restore the base forward exactly.
2. **A measurable objective.** Teacher-forced cross-entropy (equivalently
   perplexity) on a fixed probe set, compared candidate-off vs candidate-on.

## Mechanism: a LoRA sidecar

The candidate is a LoRA adapter, not a weight edit:

```
y = W·x + scale · B·(A·x)
```

- `W` is the frozen, quantised base projection (GGUF Q4_K/Q6_K/… or f32).
- `A` is `[rank, in_features]`, `B` is `[out_features, rank]`.
- `scale` is the adapter's saved scaling (`alpha / rank`), restored from the
  `.lora.bin` file rather than recomputed from a default config.
- `B` starts at zero, so an untrained adapter is the identity.

`LoraSidecar` (`src/model/model_mapper.rs`) owns the adapter set and an
`AtomicBool` enable flag. `run_llama_tokens` adds the low-rank term after each
targeted projection: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`,
`up_proj`, `down_proj`, and `lm_head` (layer index 0 for the head). The f32
projection is never overwritten and the quantised bytes are never rewritten.

### Reversibility

Enabling/disabling flips the flag. There is no copy, no merge, no de-quantise,
no re-quantise during a trial. The CLI proves this at the end of every run:

```
base unchanged after trial: true (N logits compared bit-for-bit)
```

The test `test_lora_sidecar_identity_and_reversibility` asserts the stronger
properties directly:

- a zero-`B` adapter produces logits within `1e-6` of the base;
- a non-zero adapter changes the logits;
- after disabling, the base logits are **bit-identical** to the pre-trial
  forward.

## Evaluation

`src/inference/trial.rs` defines the abstraction:

| type | role |
|---|---|
| `ProbeSet` | token sequences, from JSONL `{"text": ...}` or `{"tokens": [...]}` |
| `TrialModel` | `logits(tokens)`, `vocab_size()`, `set_candidate_enabled(bool)` |
| `RealTrialEvaluator<M>` | runs both passes and produces a `TrialReport` |
| `TrialReport` | `baseline_loss`, `trial_loss`, `delta`, `samples`, `tokens_evaluated`, `passed`, `per_probe`, `verdict` |

For each probe, with the candidate off then on:

```
loss = mean over t of -log softmax(logits[t])[tokens[t+1]]
delta = trial_loss - baseline_loss        # negative is better
passed = delta < -min_improvement
```

The pass rule is deliberately strict: with `min_improvement = 0`, a zero delta
fails. Raise the margin to demand a material win. Positions with missing logits
or out-of-vocabulary targets are skipped, not scored as zero.

Probes are independent forwards with a fresh KV cache. Evaluation reads no live
session state, so an in-flight conversation is unaffected.

### Probe design

- Probes should represent the behaviour the candidate is supposed to improve:
  the recent session turns, a held-out slice of the same task, and a small
  general set to catch regressions outside the target.
- Keep them fixed across the A/B; the comparison is only meaningful when the
  target tokens are identical.
- Include at least a few dozen scored tokens. A one-token probe has a very noisy
  loss.
- Do not train on the evaluation probes unless the point is to demonstrate the
  evaluator with a synthetic case. A candidate that only wins on its training
  probes has not been evaluated.

## Guard integration

`SelfModificationGuard::sandbox_trial` now uses the evaluator when one is
attached:

```rust
let evaluator = RealTrialEvaluator::new(model, probes)
    .with_min_improvement(0.02);
guard.set_trial_evaluator(Box::new(evaluator));
let trial = guard.sandbox_trial(&request, baseline_quality);
// trial.baseline_loss / trial.trial_loss are measured values
```

`TrialResult` carries `baseline_loss` and `trial_loss` (both `Option`, `None`
only on the legacy simulated path). Quality is the monotone map
`1 / (1 + loss)` so the existing commit/drift gates keep their meaning. If the
evaluator errors, the trial **fails closed** with `passed = false`; it never
falls back to a passing simulation.

The simulated path remains for unit tests and for callers with no model loaded.
It is explicitly distinguishable by `baseline_loss == None`.

## CLI

```sh
ferrisres trial \
  --model-path /tmp/minicpm5_full.gguf \
  --model-format gguf \
  --config minicpm5-1b \
  --tokenizer /tmp/tok_openbmb_MiniCPM5-1B.json \
  --adapter candidate.lora.bin \
  --probes probes.jsonl
```

The command loads the frozen base, attaches the sidecar, prints baseline and
trial loss/perplexity, delta, verdict and per-probe values, then re-runs one
probe with the sidecar disabled and reports whether the base logits are
bit-identical. `--json` emits the same report as machine-readable JSON.
`--min-improvement` sets the loss reduction required to pass.

## Shipping rule

**A passing trial is permission to evaluate a merge, not permission to serve
the sidecar.**

The repo's self-editing rule still applies (`docs/self-editing.md`): a winner
must be

1. merged into the base weights,
2. re-quantised (ternary / GGUF as appropriate for the target),
3. evaluated again as the **merged artefact**,
4. approved, then activated atomically with rollback available.

Evaluating a sidecar and shipping a merge reports a number for a model nobody
runs; quantisation changes the arithmetic. The trial only answers "is this
candidate worth the merge/re-quantise/evaluate cycle?".

## Tests

- `inference::trial::zero_adapter_delta_is_zero_and_base_is_unchanged`
  — identity adapter: delta exactly zero, base logits unchanged after disable.
- `inference::trial::random_large_adapter_worsens_loss_and_fails`
  — non-zero adapter: loss rises, trial fails, no mutation.
- `inference::trial::trained_adapter_improves_and_passes`
  — synthetic frozen base plus a real `LoraLayer` trained with the existing
    backward/SGD: trial loss falls and passes.
- `inference::trial::guard_reports_real_numbers_not_simulation`
  — the guard returns the evaluator's losses/sample count, not the old formula.
- `model::model_mapper::tests::test_lora_sidecar_identity_and_reversibility`
  — sidecar wired into the actual quantised LLaMA forward.

### Limitation of the "improving" test

The improving case uses a synthetic frozen linear layer with a real LoRA layer,
not a full MiniCPM5 backward pass. The GGUF path is inference-only (no autograd
through quantised blocks), so training a genuinely improving adapter for the
1B model in CI is not practical here. The evaluator, the sidecar arithmetic and
the reversibility guarantee are the same code used on the real model; only the
optimisation loop is synthetic.

## Remaining work

- **Qwen4 path.** The sidecar is wired into the shared LLaMA/quantised decode
  path, which MiniCPM5 uses. Other architectures that take the f32 Gemma path do
  not yet apply adapters.
- **Server API.** No HTTP endpoint exposes a trial or the guard's evaluator yet.
  Today trials are CLI/library-only. A `POST /api/v1/learning/trials`-style
  endpoint, with the report stored as evidence, is the next step.
- **Session-turn probe capture.** The probe set is supplied by the caller; the
  server does not yet snapshot recent turns automatically.
- **Merged-artefact evaluation.** Merge + re-quantise + evaluate is documented
  as the shipping gate but is not automated in this change.
