# Research landscape

Status: **survey, 2026-11-29.** Every entry in sections A and B was found by search on that
date and carries an identifier. Anything not marked as verified is from memory and is
labelled **unverified** — treat it as a lead to check, never as a citation. The previous list
this replaces cited papers from memory and was partly out of date; the method rule below
exists so that does not recur.

**Method rule:** before citing a paper here, search for it and record the identifier and
date. A row without an identifier is either removed or marked unverified.

## A. Looped depth (the most important area, because our shape depends on it)

Verified 2026-11-29:

| work | id / date | finding | what it changes for us |
|---|---|---|---|
| Loop-Count Schedules in Looped Transformers | arXiv:2611.29704, 2026-11-22 | **46M–110M models on 2B tokens** — our parameters and token budget. Sampling the loop count `R` from a range that includes **R=1** collapses learned residual gates to 0.1–0.5; starting at `R≥2` keeps gates 0.6–0.9 and each pass keeps layer strength. `{2,3,4}` gives the best model (2.909 vs 2.951 nats for a parameter-matched plain model) and degrades only 0.038 nats at **2× trained depth**. Reusing first-pass K/V costs 0.01–0.03 nats but **halves the inference cache**. | `--visits 10` fixed is likely wrong: sample `R∈{2..10}` per sequence, never train at 1, add per-loop residual gates, monitor gate statistics, and evaluate K/V reuse as a KV-cache win. |
| Parcae: scaling laws for stable looped LMs | arXiv:2604.12946, 2026-04-14 | instability traced to large **spectral norms in the injection parameters**; constrained by discretising a negative diagonal parameterisation; per-sequence depth sampling; up to 6.3 % lower validation ppl than prior looped models at 1.3B. | our loop needs bounded injection parameters, and depth sampled per sequence rather than per step. |
| Fully Looped Transformer (FLT) | arXiv:2605.18797, 2026-11-22 | exposing the recurrent state to every layer, plus attention injection, trains stably through 12 loops where plain LT collapses at 9. | a concrete alternative if our gates alone do not stabilise `visits>6`. |
| Rectified Looped Transformer | arXiv:2611.16265, 2026-11-13 | per-loop interpolation between the current state and its prediction bounds state magnitude without extra parameters. | cheaper than gates for controlling residual growth. |
| Closing the Loop: practical training recipes | arXiv:2610.00673, 2026-11-23 | from-scratch looped LM on **310B tokens** instead of 7.7T; `T=4` beats `T=8`; **exit-gate collapse is invisible in the loss** and must be monitored directly. | 4 visits may be enough; add gate-distribution monitoring to every run. |
| Fixed-Point Reasoners | arXiv:2606.18206, 2026-06-16 | pre-norm plus residual scaling restores signal propagation in deep loops. | applies if we go past ~8 visits. |
| Stability and Generalization in Looped Transformers | arXiv:2604.15259, 2026-11-04 | recall with outer normalisation yields fixed points that are stable, input-smooth and backprop-friendly. | design constraint for the loop's normalisation placement. |

**Design consequence:** the documented `8 stored / 10 visited` is not refuted, but a fixed
10 is unsupported by the strongest 2026 evidence at our own scale. The card should record
the visit count as *trained-with-sampling, evaluable at 2× depth*, not as a constant.

## B. Ternary inference on CPU

Verified 2026-11-29:

| work | id / date | finding | what it changes |
|---|---|---|---|
| bitnet.cpp (Jan 2026 update) | github.com/microsoft/bitnet, 2026-01-15 | parallel kernels, 1.15–2.1× over its previous version; 2.37–6.17× vs full precision on x86; 100B ternary on one CPU. Reference implementation, not a paper. | the baseline our CPU kernel must beat, and a source of kernel structure. |
| T-MAC | arXiv:2407.00088, 2024-06-25 | LUT-based mpGEMM, no dequantisation, no multiplies; 11 tok/s BitNet-3B on a **Pi 5**, 30 tok/s single core on M2-Ultra. | the Pi 5 target is already demonstrated at 3B; our 111M should be far faster, which makes the L3 claim testable. |
| BITCOS | arXiv:2609.16338, 2026-09-14 | ternary models are up to **51.5 % zeros**; pack as bitmap + sign at `2−z` bits/weight; 1.28× kernel gain at real zero densities. | **rejected for us on arithmetic**: our measured zero fraction is 0.259–0.263, so `2−z ≈ 1.74` bits, worse than five-trit packing at 1.625. It would pay only above `z ≈ 0.375`. Read its AVX2 unpacking sequences anyway. |
| FairyFuse | arXiv:2604.20913, 2026-04-22 | fused multiplication-free ternary AVX-512 kernels; 29.6× kernel speedup on bandwidth-limited CPUs. | the proof that the win is in bandwidth, i.e. that an L3-resident body is the right target. |
| Litespark | arXiv:2605.06485, 2026-06-10 | SIMD ternary kernels, 18× throughput, up to 95× on Intel/AMD. | another implementable reference for the AVX2/AVX-512 path. |
| LUT accelerators for 1.58-bit inference | arXiv:2604.25183, 2026-04-28 | hardware design-space exploration of LUT-based ternary accelerators. | informs whether a lookup kernel is worth it on our CPU, before we write one. |

## C. Verified earlier, recorded elsewhere

| topic | document |
|---|---|
| conditional memory (Engram, 2-bit tables, collision study) | `docs/conditional-memory.md` |
| exact matmul via CRT / Ozaki II (arXiv:2609.37693) | `docs/numerics.md` §4 |

## D. Unverified — leads only, do not cite

These came from memory and have **not** been searched in this pass. Each needs an identifier
before it may appear as a citation:

- sparse attention / KV compression candidates (DeepSeek NSA, KIVI, PyramidKV);
- MoE with a shared expert (DeepSeekMoE);
- small-model data recipes (TinyStories, Cosmopedia, FineWeb-Edu, SmolLM2, Phi "textbooks");
- program-of-thought / tool-use training data (ToRA, PAL, ToolLLM, BFCL);
- on-policy and reverse-KL distillation (GKD, MiniLLM);
- draft-and-verify decoding (EAGLE, Medusa);
- depth-vs-width at small scale (MobileLLM).

The two areas where this matters most are **agentic tool-call data** and **small-model data
recipes**, because both feed the corpus directly and the corpus is being rebuilt now.

## E. What to do with this

1. **Loop design (M0/M1):** sampled `R∈{2..10}`, never 1; per-loop residual gates; gate
   statistics logged every step; K/V reuse across visits measured as a KV win.
2. **Kernel (M2/M5):** benchmark against bitnet.cpp and FairyFuse structure; do not implement
   BITCOS's layout at our zero density.
3. **Card and roadmap:** change "8 stored / 10 visited" to "8 stored, trained with sampled
   visits, evaluable at 2× depth", and cite 2611.29704 for the reason.
4. **Next search:** tool-call data and small-model data recipes, before the corpus is frozen.
