# Which layers can be looped: research survey

Status: **research, feeds `docs/loop-scope-config.md`.** Question: the loop
substrate today is a single global `visits: usize` applied to the *whole*
stored stack. Only some layers are good loop candidates. This document
collects the evidence for *which* layers, *how* they should be looped, and what
that implies for the config we need.

Verification convention (as elsewhere in this directory): an arXiv id marked
**verified** appears in a document this repo has already checked; ids marked
**unverified** are cited from memory and must be confirmed before being used as
load-bearing evidence.

## 1. The core finding: not all layers are equal

The literature converges on a consistent picture:

1. **Whole-stack looping works but pays for everything.** Universal
   Transformers (arXiv:1807.03819, verified) loop the entire stack with learned
   step embeddings and static/dynamic halting. It demonstrates that recurrence
   is enough for depth, but every layer — including layers whose job is
   embedding lookup and output-logit geometry — is re-run on every visit.

2. **Middle layers are the redundant ones.** The consistent empirical signal
   across depth-pruning and depth-insertion work is that *adjacent middle
   layers are the most similar* and the first and last blocks are functionally
   distinct:
   - **Shortened LLaMA** (arXiv:2402.02834, verified) prunes depth from the
     middle and recovers with knowledge-recovery training — i.e. the middle is
     where removable depth lives.
   - **LLaMA Pro** (arXiv:2401.02415, verified) *inserts* new blocks into the
     middle for depth up-training, leaving the first and last blocks intact —
     the mirror image of the same observation.
   - The public looped-MoE recipe already mined in `docs/looped-model-recipes.md`
     (R5) runs layers 1–5 and 18–24 once and loops the middle 6–17 three
     times. That is the same shape: **once at the ends, looped in the middle.**

3. **The first block does token-identity work; the last block does
   output-head work.** The embedding-adjacent layer must map token ids into
   residual space, and the head-adjacent layer must place the residual in the
   geometry the (often tied) LM head reads. Re-applying either per visit buys
   nothing and, with a tied head, the last visit's pre-head state is the one
   that must be right. Looping them is not just wasted compute, it distorts the
   two interfaces the rest of the network depends on.

4. **Loops want contiguous blocks, not scattered layers.** Block-Recurrent
   Transformers (BRT, arXiv:2203.07852, verified) — the recurrent-depth
   framing — define recurrence over a *contiguous block* of layers (a
   transformer block), repeated k times. This
   is also what keeps the KV cache and norm structure tractable.

## 2. What must differ per visit, or the loop collapses

A loop that applies the *identical* function with identical inputs converges to
a fixed point (the NeurIPS 2026 convergence analysis quoted in
`docs/loop-policy.md`). Every working looped design breaks the symmetry:

| mechanism | source | what it gives the loop |
|---|---|---|
| learned step embedding | Universal Transformers (1807.03819) | the model knows which visit it is on |
| per-visit residual coefficients | Loo-P (arXiv:2611.36567, verified in `docs/roadmap.md`) | visit-wise mixing of residual streams, hyperparameter transfer across recurrence |
| transition blocks at visit boundaries | HelixLoop (arXiv:2612.24497, verified in `docs/roadmap.md`) | a small trained block between passes instead of raw re-entry |
| spectral-norm-constrained injection | Parcae (arXiv:2604.12946, verified in `docs/looped-inference-memory.md`) | prevents residual explosion as visits rise |
| per-visit KV | today's default (`KvSharing::PerVisit`) | each visit attends over its own state |
| first-visit-shared KV + local window | shared-memory paper (arXiv:2610.02383, verified) | 76–79 % less context memory, acts as a gradient highway to visit 1 |

The config we design must be able to express **all** of these per loop group,
not just the visit count.

## 3. Which *submodule* to share is a separate axis

"Which layers" is not only about depth ranges:

- **SAV (Sharing Attention and Value)** shares attention and value projections
  across layers while keeping MLPs unique — showing the sharing axis can be
  *within* a layer, not just across visits.
- **Mixture-of-Depths** (arXiv:2404.02258, verified) routes tokens *past*
  layers, the complement of looping: per-token depth instead of per-model depth.
- **LayerSkip** (arXiv:2404.16710, verified) trains for early exit by dropping
  layers at random — the training-time analogue of a runtime loop gate (R1 in
  `docs/looped-model-recipes.md`).

For our checkpoint format the depth-range axis matters first; submodule sharing
is a later experiment and should not be designed into the first config
revision.

## 4. What the evidence says about *how many* visits on the looped group

- Fixed `visits` trained end-to-end is the safe default; our own evidence
  (`docs/looped-model-recipes.md` R1) says sampling R ∈ {2..4} costs nothing in
  quality, so the looped group should be *trainable* over a visit range even if
  inference fixes one value.
- Adaptive exits (halting, already in `HaltingConfig`) and per-token routing
  (Mixture-of-Recursions, arXiv:2507.10524, verified — needs a trained router)
  are strictly later layers of the same config surface. The group config should
  not preclude them, but they are out of scope for the first revision.

## 5. Implications for this repository

1. **The loop scope must be a list of layer ranges, not one integer.**
   `visits: usize` cannot express "ends once, middle thrice". Design:
   `docs/loop-scope-config.md`.
2. **Default must desugar to today's behaviour.** A checkpoint with no explicit
   groups means "whole stack, `visits`" and must be bit-identical to today.
3. **The looped group is where the per-visit machinery lives** (step
   embedding, KV mode, exit). Non-looped groups run once and need none of it.
4. **Conversion (`ferrisres convert`) gains a `--loop-range` option** so an
   imported model can be looped in the middle only, matching R5's experiment.
5. **Acceptance is a loss number at equal tokens**, per the repo's standing
   rule: middle-only looping must hold loss vs whole-stack looping, or R5 is
   not adopted.

## 6. The December 2026 wave: new papers to review

A live arXiv search on 2026-12-31 (`recurrent depth`, `weight-tied`, `looped
transformer`, `depth recurrent`, sorted by submission date) turned up a burst
of looped-transformer papers in the last two weeks. All ids below were
confirmed against the arXiv export API this session — **verified** per the
convention above. Ranked by relevance to this repo:

| paper | id | finding | implication for us |
|---|---|---|---|
| Post-Training Loops Do Work in Hybrid LLMs | 2612.36244 | On 9B/27B hybrids, post-training the *middle* layers to run twice with frozen surroundings and a small gate on the second pass improves math/science | Closest prior art to R5; the gate is a per-visit mechanism the group config should be able to express |
| U-Loop | 2612.41726 | Training-free; recurrent spans contract/expand across iterations with a common terminal layer | Directly generalises our static `loop_groups`: each visit could get its own range. Candidate recipe R6 |
| Does Looping Really Reduce CoT Length? | 2612.45939 | Ablation isolating parameter reuse from depth across six open-weight models | Keeps our claims honest: attribute gains to depth, not reuse, until measured |
| DLA: Decomposed Latent Attention | 2612.02990 | Stores the full-dimensional mean across loops, compresses per-visit variation into low-rank contrast codes | Attacks the per-loop KV memory blowup documented in `docs/looped-inference-memory.md` |
| Good Readers Can Be Poor Writers | 2612.41143 | On frozen Ouro/ARLoop, read and write roles separate across visits: strong readers can be poor writers | Read/write role separation is a per-visit axis we do not model yet |
| LeapStep | 2612.45988 | A linear map of the first residual update explains 23–83% of the variance in later updates (Huginn-3.5B) | Magnitude-based visit skipping is a new exit criterion alongside halting; measurable on our trained checkpoints |
| LoopServe | 2612.20507 | Serving at loop-step granularity with step-indexed 2D KV policies | Systems reference for when we serve looped models |
| From Weight Sharing to Circuit Reuse | 2612.46180 | Reversal blocking in serial composition traced to transfer failure between operators, across 37 models | Explains why looped models stall on serial tasks; relevant to R5 acceptance beyond loss |

**New thing to try:** per-visit loop scope (U-Loop style). Our groups are
static — the same ranges every visit. Per-visit ranges are a small extension
of the per-layer budget machinery already shipped, and no repo experiment has
tested a varying schedule. Acceptance: loss at equal tokens vs the R5
middle-only baseline (CPU proxy 6.98; 111M number pending).

**Update (this session):** implemented as `--loop-schedule` (PR #300) and run
as a CPU-scale proxy — a contracting schedule (`2..4@3,4..6@2`) reached **6.995**
vs static middle-only **7.017** and whole-stack **7.123** (`artifacts/r6-cpu-proxy/`).
The hypothesis survived its first test; the 111M number is still pending.

### 6.1 Second search pass: per-visit computation and loop dynamics

A second live search (2026-12-31, `looped transformer` / `recurrent depth` /
`early exit`+`loop`, sorted by submission date) surfaced a cluster that bears
directly on the per-visit question R6 opens and on the instrumentation just
added. All ids confirmed against the arXiv export API — **verified**.

| paper | id | finding | implication for us |
|---|---|---|---|
| How Much Can Loops Replace Parameters? | 2612.29078 | Sharp parameter-computation frontier for multi-stage looped nets: how much accuracy a `J`-module stack buys at `T` calls | Theoretical grounding for visit counts — check R5/R6 budgets against the frontier instead of picking `T` by taste |
| Shortcut Learning Across Recurrent Depths | 2612.44395 | Looped models with nearly identical accuracy can differ substantially in whether they follow answer labels or their definitions | Loss-at-equal-tokens (R5/R6) can mask shortcut reliance; add a diagnostic for *how* depth is used, not just final loss |
| SelfLoop-RL | 2612.28220 | Accuracy gains and token savings come from largely distinct problems; reusing a baseline response to both group and score can reverse the apparent sign | R6's loss gain must be checked as a real accuracy gain, not a budget-exhaustion artefact; watch the eval practice |
| TransLoopMPC | 2612.45637 | Model predictive control measures intermediate output distributions and hidden-representation changes, then predicts the effect of adjusting residual strength at inference, no retraining | Inference-time control of loop dynamics; a reference for adaptive halting and for the LeapStep probe's update prediction |
| LoopDAS | 2612.15005 | Delta-guided activation sparsity that exploits projections shared across adjacent visits to pick per-step channel subsets | Confirms deltas across visits are structured and exploitable — supports the LeapStep probe's premise and suggests a sparsity exit criterion |
| Loop Connections (LT-LC) | 2612.48093 | Links each layer's update in one visit separately rather than accumulating in a shared hidden state, curbing hidden-state norm growth | Directly relevant to the #296 NaN (norm growth across visits); a candidate architectural fix if norms keep growing |
| Late Entry in Looped LMs | 2611.24576 | New tokens skip initial passes and enter directly into the final `K<T` passes over a deep context cache, after a fine-tune resolves norm mismatch at the entry boundary | An inference-side loop-scope variant (which passes new tokens enter); complements our training-side groups |
| Looping Can Improve LLM Self-Assessment | 2612.36998 | Looped LLMs improve self-assessment by increasing recurrent depth without generating more intermediate tokens | Another looping benefit beyond loss; relevant if we ever target calibration / self-checking |

## 7. Adjacent December 2026 clusters: MoE load balancing and speculative decoding

Two more live arXiv searches (2026-12-31, sorted by submission date) surfaced
clusters that sit beside the loop-scope question but bear on runs we are about
to do. All ids below confirmed against the arXiv export API — **verified**.

### 7.1 MoE load balancing (bears on the 111M run we are about to redo)

| paper | id | finding | implication for us |
|---|---|---|---|
| When a Load-Balancing Loss Rewards Dead Experts | 2612.49105 | Sharp global geometry of Switch routing: the aux loss can *reward* dead experts | Warning shot for our aux-loss design (merged in `d89a471d`); check expert-usage entropy on the 111M run, not just the loss term |
| Starved by Attention | 2612.17604 | Silent expert death, mitigated with a transient language-modeling auxiliary loss | A concrete, cheap alternative/extension to our aux loss if the 111M run shows expert collapse |
| StaVER | 2612.31670 | Probabilistic formulation for stable routing | Reference if routing instability appears at scale |

### 7.2 Speculative decoding for looped LMs (our inference shape)

Looped models can self-speculate *across visits* — a whole December cluster:

| paper | id | finding | implication for us |
|---|---|---|---|
| CASS | 2612.46493 | Critical-path-aware scheduling for self-speculative decoding | Scheduling reference for visits-as-draft-steps |
| The Generalist Edge | 2612.41996 | Revisits speculative decoding for looped transformers | Baseline comparison for any visit-skipping work |
| Pipelining the Loop Lattice | 2612.33353 | Exact block-speculative decoding | Exactness reference — matches our bit-identical bar |
| Coherent Parallel Drafting | 2612.19421 | Parallel drafting for looped LMs | Drafting strategy if we parallelise visits |

### 7.3 Ternary training lead

- **Learning Layer-Specific Ternary Thresholds via Hypernetwork
  Meta-Optimization** (`2612.36638`, verified) — learns per-layer ternary
  thresholds instead of a global one; relevant to our ternary GPU training
  (group size 64, refresh every 10 steps). Read before the next ternary
  experiment.

## 8. Open questions to settle with experiments, not more reading

- Does middle-only looping recover the same PPL as whole-stack looping at
  equal visits on the 111M smoke run? (R5's acceptance test.)
- Does a step embedding trained *only* on the looped group beat one applied
  globally? (Expected: no quality difference, smaller parameter count.)
- Is `FirstVisitShared` KV better or worse when only the middle group is
  looped? (The gradient-highway argument predicts it matters most there.)
- Does a per-visit scope schedule (U-Loop style, §6) beat a static middle-only
  group at equal tokens? (Recipe R6 — implemented as `--loop-schedule`, PR
  #300; CPU proxy 6.995 vs 7.017, see `artifacts/r6-cpu-proxy/`. 111M pending.)
- Does our MoE aux loss collapse expert usage on the 111M run? (§7.1 predicts
  it can; measure expert-usage entropy, not just the loss term — instrumentation
  added this session, `expert_usage_entropy` in `gpu_trainer.rs`.)
- Is the looped model learning real depth or shortcuts? (2612.44395: identical
  accuracy can mask label-vs-definition reliance. Loss-at-equal-tokens is not
  enough; add a probe for *how* depth is used.)
- Do hidden-state norms grow across visits on the 111M run? (2612.48093 ties
  norm growth to a shared-hidden-state design; the #296 NaN was a norm symptom.
  If norms grow, LT-LC-style per-visit update links are a candidate fix.)
- Is R6's loss gain a real accuracy gain or a budget artefact? (2612.28220:
  accuracy gains and token savings come from distinct problems; verify the eval
  practice before claiming the win.)