# Does adaptive halting actually pay for a looped model?

Status: research note, 2026-12-20. Literature survey only. **No number in this
file is measured on FerrisRes hardware or checkpoints.** Numbers quoted from
papers are marked *reported*; anything about our own model is marked [E] and is
an estimate or a hypothesis. Sources were pulled from the arXiv API on
2026-12-20 (Semantic Scholar was rate-limiting); ids are given so the claims can
be re-checked.

This note exists because the halting head (`src/model/halting.rs`) was merged
with unit tests that prove the *mechanism* (weights sum to 1, gradients are
correct) but no evidence at all that the mechanism *earns its complexity* on our
models. That evidence is what this file collects, and the empty rows are what
the measurement protocol at the end is for.

## The claim under test

A looped model runs the same stored block stack `R` times ("visits"). Halting
lets each position stop early. The four reasons usually offered:

1. **Compute** — a converged token stops consuming visits.
2. **Bandwidth** — one fewer visit is one fewer read of the core weights.
   Decode on a small model is weight-bound, so this is a direct tok/s win.
3. **Quality per unit compute** — easy tokens exit cheap, hard tokens keep
   looping instead of everyone paying a fixed depth.
4. **A free confidence signal** — the halt probability is a per-token "how sure
   am I" number.

Reason 4 is the one with the cleanest support and the least to do with speed.
Reasons 1–3 are conditional, and the conditions are the interesting part.

## What the literature establishes

| claim | evidence | reported result |
|---|---|---|
| ACT learns per-input step counts | Graves 2016, `1603.08983` | Dramatic gains on parity, binary logic, integer addition, sorting. |
| ACT on language modelling is *not* a big win | same paper, Hutter-prize char LM | "does not yield large gains"; ACT allocates more steps to hard transitions (word gaps, sentence ends) — a segmentation signal, not a speed win. |
| Fixed repetition can match learned repetition | `1803.08165` | Repeat-RNN, a fixed repeat count, performs "as good as ACT" on the tasks tested. |
| A better exit objective beats ACT | PonderNet, `2107.05407` | Large gains over earlier adaptive methods on a synthetic task; extrapolation where fixed-depth nets fail; SOTA on a reasoning task at lower compute. |
| Sampling the exit layer hurts | PALBERT, `2204.03276` | PonderNet's stochastic exit adds variance and loses performance; a deterministic Q-exit fixes it and beats PABEE across GLUE. |
| Extra depth can *hurt* accuracy | PALBERT `2204.03276`, Patience `2006.04152` | "Evaluating all layers leads to overconfidence in wrong predictions" (overthinking); stopping when predictions stop changing improves accuracy *and* robustness, not just cost. |
| Sequence-level constraints → per-token exits is the real problem | CALM, `2207.07061` | Up to **×3** compute reduction "while provably maintaining high performance"; the paper's contribution is the confidence measure, the sequence constraint, and attending to missing early-exit representations. |
| Training for exits makes exits accurate | LayerSkip, `2404.16710` | Layer dropout + shared early-exit loss; **2.16×** on CNN/DM, **1.82×** coding, **2.0×** TOPv2. |
| Sparse + dynamic halting on a shared-layer transformer | SUT, `2310.07096` | Same quality at **half compute and half parameters** on WMT'14; stick-breaking halting gives **~50%** inference-compute reduction with little loss on formal-language tasks. |
| Looped depth substitutes for parameters | `2502.17416` | A `k`-layer transformer looped `L` times nearly matches a `kL`-layer model on addition, `p`-hop induction and math; can simulate `T` CoT steps with `T` loops; scaling tracks *effective* depth. |
| Fixed loop count is a defect, not a default | LoopFormer `2602.11451`, RecurTrace `2609.03379` | "A fixed loop count wastes depth on easy inputs while leaving hard ones with too little computation." Both propose depth-adaptive training to fix it. |
| Fixed points are a natural halt signal | FPRM, `2606.18206` | Fixed-point convergence as an end-to-end halt for looped models; works on sudoku, maze, state-tracking, ARC-AGI — but needs pre-norm + residual scaling because halting *postpones* the depth signal-propagation problem. |
| Prefill early exit with shared KV is a solid serving win | LoopExit, `2612.17080` | 144M–770M, eight-round dense: **1.92–1.98×** 128K TTFT, decode perplexity *improves* 1.1–1.4%, persistent KV nearly halved, retrofits pretrained checkpoints with 2–10% extra tokens. |

## What the literature says *against* the version we just built

This is the part worth reading twice.

### 1. On looped LMs, ACT and PonderNet collapse

RecurTrace (`2609.03379`) runs the comparison we would run, on a looped
backbone, with MathQA:

| method | accuracy | mean loops |
|---|---|---|
| best fixed loop depth (matched compute) | 54.7 *(derived: 56.9 − 2.2)* | fixed |
| **ACT** | — | **collapses to 1 loop** |
| **PonderNet** | — | **collapses to 1 loop** |
| CALM | 54.1 | 5.6 |
| LoopUS-Conf | 55.3 | 3.2 |
| TaH-Mismatch | 55.7 | 2.1 |
| RecurTrace (oracle-supervised halt head) | **56.9** | **2.0** |

A head trained only with a ponder penalty and end-task loss learns that the
cheapest policy is one visit, and takes it. Our `HaltingConfig::min_visits`
default is **1**, which is precisely the setting this result warns about. A
`min_visits` of 2–3 is a blunt but real mitigation; the paper's actual fix is
**supervision from an oracle that marks when an extra loop still reduces loss**,
not a pure ponder penalty. That matters because it changes what the trainer has
to produce: not only a gradient, but a target.

### 2. The apparent gain may be a readout artifact

"Where Cognition Lives" (`2608.22347`) builds a recurrent reasoner with
adaptive halting and equalises the readout:

- payoff at matched mean compute: uniform **0.467** → difficulty-based **0.546**
  → ex-ante value **0.698** → posterior self-observation **0.921**;
- but the 0.921 "does not survive audit", and
- when the forced-depth baseline is given the *same* halting-weighted mixture
  readout, the advantage of native halting is **+0.000 [0.000, 0.000]**.

Our `forward_with_halting` blends the visit hidden states and runs the LM head
on the blend, while the fixed-depth path runs the head on one state. Any
adaptive-vs-fixed comparison that does not equalise the readout is therefore
measuring the blend, not the halting. **Any experiment we run must compare
against a fixed-depth arm that also blends** (e.g. uniform weights over a fixed
visit count) — otherwise the result is not about halting.

### 3. Batched decode eats most of the win

DREX (`2512.15705`) states the problem plainly: in batched serving, "save almost
nothing when decoding is weight-bound, because any continuing token makes a step
read the deep weights." Measured: with synthetic exits (90% of tokens exit at a
quarter depth, 40% of guesses correct), per-row skipping — the naive design —
gains **at most 7.0%**, while cross-iteration batching reaches **2.22–2.24×** on
Llama-2-70B. On LayerSkip models, DREX gives **1.58–1.91×** decode within 1.4
ROUGE-2 of the non-early-exit model.

This is the same geometry as the KV-consistency constraint in the in-flight
cached-decode change: skipping a visit is only free if nothing downstream needs
what the skipped visit would have written. Our answer (require
`KvSharing::FirstVisitShared`, refuse `PerVisit` by name) is the conservative
correct one, but it also means **batch-1 latency is the case where halting pays;
batch-N throughput is not**, unless we later adopt cross-iteration batching.

### 4. Prefill is the easier half

LoopExit (`2612.17080`) is the closest prior art to our in-flight work and it
makes a different trade: **exit prefill midway, keep all `R` rounds in decode.**
Only the final `w` prompt tokens enter the remaining core rounds; layers share
midpoint KV; the Coda processes only the last prompt position with no cache. It
reports 1.92–1.98× TTFT at 128K with *better* decode perplexity. Since our
serving pain is time-to-first-token on long contexts and our decode is
one-request-at-a-time, this is arguably the ordering we should have chosen:
prefill early exit first, decode halting second.

## What this means for FerrisRes

Actions, in order of confidence:

1. **Fixed: default `min_visits` is 2.** `min_visits: 1` was the collapse
   setting for a looped LM. `HaltingConfig` now defaults to 2 (serde default
   included, so old checkpoints load as 2), and `normalized` clamps it into
   `1..=max_visits`, so single-visit models are unaffected.
2. **Done: the blended fixed-depth arm exists on both paths.**
   `CpuBlockAttnResModel::forward_uniform_blend(tokens, visits)` is the
   uncached arm; `forward_prefill_uniform_blend(tokens, cache, visits)`
   followed by `forward_decode` is the cached one, which reads the visit count
   from `cache.blend_visits` so prefill and decode agree. Both refuse to run
   under adaptive halting, clamp to the model's visits, and feed the LM head
   the equal mixture of visit outputs. Building the arm exposed a real bug:
   `begin_decode_block_state` validated `block_reps` against `self.visits`
   instead of the visits the step would actually run, so any decode running
   fewer visits than the model's `visits` (a capped halting config too, not
   just the arm) silently reset the prefill's block state to zeros. Fixed and
   pinned by `cached_halting_respects_effective_max_visits_for_block_state`.
   Prefix-cache snapshots now refuse adaptive-depth caches
   (`AdaptiveDepthNotSnapshotable`) rather than dropping their state.
3. **Open: supervise the halt, do not only penalise it.** `ponder_loss_and_head_grad`
   is the tested gradient unit, but the f32 trainer does not consume it yet
   (no halting head on `F32Model`, no per-visit ACT weights in its forward).
   Record the per-visit loss trajectory during training; derive the oracle
   label "visit `v+1` still reduced loss" and train the head on it. A pure
   ponder gradient is necessary but demonstrably insufficient on looped LMs.
4. **Report prefill and decode separately.** Expect a win on TTFT/long-prefill
   and a win on batch-1 decode; expect ~nothing on batched decode until
   cross-iteration batching exists. See `docs/research/prefill-early-exit.md`.
5. **Keep the confidence signal even if the speed story fails.** The halt
   probability is a calibrated "how hard is this token" number; it is useful for
   routing, retrieval decisions and uncertainty reporting regardless of tok/s.

## The measurement that settles it

One checkpoint, one prompt set (the diffset corpus is fine), four arms:

| arm | visits | readout |
|---|---|---|
| fixed `R` | `R` | single state |
| fixed `R`, blended | `R` | uniform blend (control for §2) |
| fixed 2/4/10 | 2, 4, 10 | single state |
| halting | learned, `min_visits` 2 | ACT blend |

Report, per arm: task metric, mean visits, prefill tokens/s, decode tok/s at
batch 1 and batch 8, and peak KV bytes. Halting wins only if it sits on the
fixed-depth quality curve at a lower mean visit count *and* the blended fixed
arm does not already explain the difference.

Falsifiers, stated up front:

- mean visits collapses to `min_visits` with quality below fixed-`min_visits` →
  the head has not learned difficulty; stop and add oracle supervision.
- halting ≈ blended-fixed at equal compute → the gain was the readout (§2).
- batch-8 throughput unchanged → expected; not a falsifier, but it must be
  reported rather than hidden.
- any arm where the head is untrained → the number is meaningless; an untrained
  head exits at random.

## Sources

- Graves, *Adaptive Computation Time for Recurrent Neural Networks*, `1603.08983`
- *Comparing Fixed and Adaptive Computation Time for RNNs*, `1803.08165`
- *Universal Transformers*, `1807.03819`; *Sparse Universal Transformer*, `2310.07096`
- *PonderNet: Learning to Ponder*, `2107.05407`
- *PALBERT: Teaching ALBERT to Ponder*, `2204.03276`
- *BERT Loses Patience*, `2006.04152`
- *DACT-BERT*, `2109.11745`
- *Confident Adaptive Language Modeling*, `2207.07061`
- *LayerSkip*, `2404.16710`
- *Batched Early-Exit LLM Inference Done Right with DREX*, `2512.15705`
- *Reasoning with Latent Thoughts: On the Power of Looped Transformers*, `2502.17416`
- *Fixed-Point Reasoners*, `2606.18206`
- *LoopFormer*, `2602.11451`
- *RecurTrace*, `2609.03379`
- *LoopExit: Prefill Early Exit with Cache Sharing for Looped Transformers*, `2612.17080`
- *Where Cognition Lives*, `2608.22347`
