# Anti-benchmaxing protocol for loop-scope experiments

Status: **protocol, 2026-12-12.** A loop-scope "win" must be demonstrated to be
transferable structure, not a fit to one grader row. This doc defines what has to
hold before R5/R6 (or any loop-scope experiment) may be reported as a result. It
operationalises the transfer-vs-overfitting distinction for the CPU/GPU training
proxies in `artifacts/`; the shipping-eval counterpart is `docs/eval-plan.md`.

A model that was *taught* the material encodes transferable structure —
relationships, constraints, edge cases, failure modes. A *benchmaxxed* result has
the measurement warped around the surface distribution of the test: one phrasing,
one seed, one budget, a verifier loophole. Both look identical on a single
leaderboard row right up until you change the wording, swap the numbers, or ask
for the same reasoning in a slightly different coat.

## The tests, and our analogs

| Test (general) | Loop-scope analog | Required before a "win" is reported |
|---|---|---|
| Paraphrase & perturbation | Change seed, token budget, data order | Win survives **≥3 seeds**; a delta smaller than the seed spread is not a result |
| Held-out / fresh distribution | Score a disjoint val split, not train tokens | Win holds on **val NLL** (`--val-data`), contamination hashes recorded |
| Counterfactual & template swaps | Change the loop *shape*, not just the count | Win survives budget (25k vs 50k) and shape (contracting vs static vs whole-stack) |
| Process checks | Mechanistic probe, not final-token matching | Mechanism confirmed by a probe that is **not** the loss (LeapStep R², shortcut diagnostic) |
| Abstention / calibration | Model flags ambiguity instead of the "expected" tone | Agentic data exercises `<withhold>`/`<quarantine>`; val includes injection turns |
| Real-world utility | Tracks task completion, not the benchmark | The 111M gate run's structural rates (`<done>` termination, valid tool JSON), not just loss |

## The six requirements

1. **Multi-seed replication (perturbation test).** Run ≥3 seeds (e.g. 42, 7, 123)
   and report mean *and* spread. A single-seed delta is a hypothesis, not a
   result. This is the direct analog of "tanks if you reword the prompt."
   Runner: `scripts/experiments/r6-multiseed.sh` (`SEEDS="42 7 123"`).

2. **Held-out validation (fresh distribution).** Every proxy run passes
   `--val-data` on a split disjoint from training, and the win must hold on val
   NLL — not train loss. Record contamination hashes per `docs/eval-plan.md`.
   The R5/R6 CPU proxies logged `val_loss=None`; that gap is the exposure.

3. **Budget and shape counterfactuals (template swaps).** The win must survive a
   change in token budget (25k vs 50k) *and* loop shape (contracting vs static vs
   whole-stack). A win that exists only at one budget or one shape is grader-shaped.
   Related: `2612.28220` (SelfLoop-RL) shows a loop *budget* confound — more
   visits can masquerade as a better schedule, so equal-token *and* equal-visit
   controls are required.

4. **Process checks (mechanism, not final tokens).** Confirm the mechanism with a
   probe that is not the loss:
   - **LeapStep predictability** (`leapstep_probe_first_update_predicts_later_updates`,
     `src/training/f32_trainer.rs`): are residual updates structured enough that
     visit 2 predicts visit 3? A schedule that "wins" with no mechanistic support
     is suspect.
   - **Logit-lens reportable content** (`logit_lens_probe_reportable_content_profile`,
     `src/training/f32_trainer.rs`): does the reportable content shift across
     visits and layers, read out through the tied head (J-space style)? First run
     is a **null result** on a toy task (content formed by visit 0); recorded in
     `artifacts/logit-lens-probe/README.md` as a baseline, not a confirmation.
   - **Shortcut-learning diagnostic** (arXiv `2612.44395`): does the looped model
     actually use depth, or does it learn a shallow shortcut across recurrent
     depths? Not yet built — an open item.

5. **Pre-registered acceptance.** Write the acceptance criterion and the abort
   conditions *before* running, and commit them with the experiment. No post-hoc
   rationalisation of a single row. The R5/R6 artifact READMEs carry their
   acceptance rows for this reason.

6. **Abstention / calibration in the data.** For the model (not the experiment):
   the agentic corpus must exercise `<withhold>` and `<quarantine>` so a
   benchmaxxed "expected benchmark tone" is not rewarded; val includes
   prompt-injection turns the model must quote but not obey.

## Honest status of the current proxies

The committed R5 (`artifacts/r5-cpu-proxy/`) and R6 (`artifacts/r6-cpu-proxy/`)
results are **single-seed (42), train-loss-only, no held-out split.** Under this
protocol they are **preliminary, not confirmatory**: the R6 contracting-schedule
delta (6.995 vs 7.017 static, 0.022) is within the range a single seed can produce
by noise, and no val, budget, or shape counterfactual has been run. They are
recorded as evidence that the machinery works and that the effect is *worth
testing*, not as a settled win. The definitive numbers come from the 111M gate
run (`docs/research/111m-first-run-plan.md`) executed under this protocol.

## Open items

- [ ] Build the shortcut-learning diagnostic (2612.44395) as a second process check.
- [ ] Re-run R5/R6 proxies with ≥3 seeds and `--val-data` once a build is allowed.
- [ ] Add equal-visit controls to isolate schedule shape from budget (2612.28220).
- [x] Wire the LeapStep probe's R² into a committed artifact — done:
  `artifacts/leapstep-probe/README.md` records R² = 0.9403 over 32 dims.
- [x] Wire the logit-lens probe into a committed artifact — done:
  `artifacts/logit-lens-probe/README.md` records the null result (content formed
  by visit 0 on a toy task) and the tied-embeddings methodology note.
- [ ] Re-run the logit-lens probe on a harder task where visit 0 cannot solve it,
  so the per-visit question (does the loop change what is reportable?) is answerable.