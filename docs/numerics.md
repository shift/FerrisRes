# Numerics

What precision FerrisRes actually computes in, where the error comes from, what is exact,
and what it would take to claim more than we can currently prove. Numbers marked
**measured** were observed in a run; everything else is derived from the layout.

## 1. Precision by stage

| stage | precision | note |
|---|---|---|
| latent weights (training state) | **f32** | the STE latent; the only thing Adam updates. **Never shipped** — see §2.5 |
| forward weights (ternary mode) | **{-1, 0, +1} with a per-group scale** | group 64, abs-mean scale (`scale = mean(\|w\|)`, `q = clamp(round(w/scale), -1, 1)`), forward weight `q·scale` |
| forward weights (bf16 mode) | bf16-rounded copies | arithmetic stays f32 kernels; this is not a bf16 compute path |
| embeddings / LM head | f32 (bf16 in bf16 mode) | **not** quantised in ternary mode; NF4 head is designed but **not implemented** |
| MoE router | f32 | excluded from quantisation so routing does not jitter with the expert quantiser |
| norms | f32 | RMSNorm |
| activations, gradients | f32 | |
| KV cache | 3-bit TurboQuant (designed); f32 today | see §4 |

## 2. Error sources, in order of size

1. **Weight quantisation (tertiary).** Per weight, error ≤ scale/2 = mean(|w|)/2 within a
   group. This is the dominant term and it is *deterministic*: the same checkpoint always
   computes the same function. Roughly a quarter of weights quantise to exactly zero at
   abs-mean scaling — **measured** 0.2593–0.2626 per layer over 8 layers on 2026-11-29,
   against the ~0.25 the scheme predicts. A zero-fraction of 0 or 1.0 means the layer has
   collapsed and the run is void.
2. **Straight-through gradient bias.** Backward passes the identity, not the derivative of
   `round()`. The optimizer therefore steps the f32 master along a direction the quantised
   function does not exactly follow. This is accepted by design (BitNet b1.58 does the same);
   it is a bias, not noise, and it does not shrink with more tokens.
3. **Accumulation order.** Matmul reductions are f32 and order-dependent, so results are not
   bit-reproducible across kernel schedules even at fixed inputs.
4. **Loop-visit accumulation.** With `--visits N` the same parameters are used N times, so
   gradients sum over visits; a loop that overwrites rather than accumulates silently trains
   a different model. This is guarded by `loop_visits_accumulate_gradients` (the oracle is an
   unrolled model with V identical copies).
5. **KV cache quantisation.** 3-bit TurboQuant (rotation + Lloyd–Max codebook) is designed,
   not yet exercised; it will add error to attention over long context, which is why the
   context-recall gate exists.
6. **NF4 head.** Designed in the tier table, **not implemented**. Today the head is f32, so
   the model is *more* accurate and larger on disk than the tier table claims.

## 2.5 Latent weights are training state, not a weight format

The shipped model is ternary: `{-1, 0, +1}` per weight plus one scale per group of 64, and
one f32 (or NF4) embedding/head. The **latent** f32 copy exists only because
`round(w/scale)` has zero derivative almost everywhere, so a gradient cannot land on the
quantised value; it lands on the latent and the optimiser updates that. BitNet b1.58 does the
same and calls the latent its "latent weights". It is an optimiser artefact with the same
status as Adam's moments, not a second set of model weights.

Consequence in practice, and it is a defect today:

| artefact | size | contents |
|---|---:|---|
| shipped model (target) | ~36 MB | ternary experts + scales + embeddings/head |
| **checkpoint on disk (measured 2026-11-29)** | **1.51 GB** | latent f32 ≈ 444 MB + Adam m,v ≈ 888 MB + ternary copy |
| checkpoint after latent bf16 + 8-bit Adam | ~250 MB (estimate) | same model, smaller training state |

So the checkpoint is ~97 % training state, and `export` currently **refuses** ternary
checkpoints — meaning the 36 MB artefact cannot be produced at all. That is the gap to close,
not the existence of the latent.

### If latent weights are refused outright

Two alternatives exist, and neither is free:

1. **Discrete updates** — update the ternary weight directly from signs/agreement statistics
   with no continuous copy. Removes the latent entirely; there is no published evidence it
   converges at 100M+ scale, and it is a research project, not a mode switch.
2. **Adapters on a frozen ternary base** — base stays ternary, a small f32 adapter carries
   the gradient. Trades one training artefact for another, smaller one, and caps how far the
   base can move from its initialisation.

Both are legitimate research directions. Choosing one before we have a working baseline is a
bet on an unproven optimiser; the measured fallback is this: keep the latent, never ship it,
store it in bf16 with 8-bit optimiser state, and make `export` emit the ternary artefact.

## 3. What is exact, and what is not

**Exact by construction:** integer arithmetic in the LLM-Computer's CALM VM
(`Add/Sub/Mul/Div/Mod`, bitwise, shifts, comparisons) — with two caveats that make
"exact" narrower than it sounds:

- `Add`/`Mul` are `wrapping_*`, so overflow **silently wraps** to the wrong value;
- `Div`/`Mod` by zero return **0** rather than an error.

Both turn an error into a plausible wrong answer. A checked-arithmetic error register is a
prerequisite for any exactness claim (see §6).

**Not exact:** every matmul, every activation, every quantised weight. Ternary multiplication
is exact *given* ternary weights and f32 activations, but the weights themselves are the
rounded approximation.

## 4. The exactness option: CRT / Ozaki residue decomposition

Ozaki scheme II emulates an FP64 matrix product with INT8 GEMMs by splitting each operand
into residues modulo pairwise-coprime moduli and reassembling the result exactly for bounded
integer inputs (arXiv:2609.37693; the paper's contribution is minimising the number of
low-precision GEMMs across FP4/FP6/FP8/INT8, up to 83× native FP64 on B300).

Why it matters here, and why it does not:

| claim | status |
|---|---|
| Extends **exact integer** matmul to INT8 tensor cores | true, and the natural route for CALM beyond scalar ops |
| Makes training faster today | **no** — our 28.2 s/step is dominated by the host-side ternary refresh (PCIe + CPU, O(params) per step), not by GEMM precision. **Measured** on 2026-11-29. |
| Gives FP64-equivalent accuracy for free | **no** — exactness applies to *bounded integer* operands after scaling. Quantising a real-valued operand is still an approximation outside the scheme, and each extra limb multiplies GEMM count (~3 limbs ⇒ ~9 GEMMs), so on a T4 (~130 TOPS INT8 vs ~8 TFLOPS FP32) the net gain is ~2–3×, not 80×. |
| Removes the need for latent weights | **no** — the scheme accelerates products; the optimiser state and accumulation must stay high precision. |

Decision: **documented option, not adopted.** It is the right mechanism if we ever need to
*prove* exactness (the "most accurate maths" claim); it is not a fix for our measured
bottleneck, and LLM training tolerates numerical error we would be paying to remove.

## 5. Measured evidence to date

| measurement | value | confidence |
|---|---|---|
| GPU vs CPU parity, tiny model, 841 steps | 6.471261 vs 6.477065 final loss | measured |
| ternary loss, 111M-class shape, 1,039 steps | 10.613686 → 7.458887 | measured (dense approximation: no visits, no experts) |
| per-layer zero-fraction, ternary | 0.2593–0.2626 | measured |
| GPU 20-step loss with `--visits 2 --experts 2` | 5.561835 → 0.680079 | measured (tiny config, CPU) |
| GPU/CPU gradient parity for visits/MoE | **not measured** | pending `feat/gpu-looped-moe` |

## 6. What a stronger claim would require

To say "exact arithmetic" without qualification:

1. checked arithmetic in CALM (error register on overflow and division by zero), so a failure
   cannot masquerade as a result;
2. a defined fixed-point type for non-integer quantities (money, ratios), instead of
   pretending f32 is exact;
3. exact matmul for bounded integer operands (CRT), with the scaling step and its error bound
   stated;
4. a replayable derivation: the program that produced the answer, re-executable and
   bit-identical.

Until 1–4 hold, the honest phrasing is: **exact integer scalar arithmetic; approximate
everything else, with the approximation bounded and recorded.**

## 7. Open items

- Implement the NF4 head or remove it from the tier table; today the card overstates disk
  savings and understates head accuracy.
- Measure GPU/CPU parity for looped + MoE + tied head before training at scale.
- Decide whether KV quantisation (3-bit) ships in the first checkpoint or later; it changes
  the long-context recall gate.
- Checked CALM arithmetic (§3) before any exactness claim is published.
