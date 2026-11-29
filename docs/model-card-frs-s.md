# Model card — FerrisRes Small (`frs-s`, 111M)

Status: **designed, not yet trained at this shape.** See *Provenance* at the bottom: the
only Small-class run so far was a dense 81.8M approximation with no loop visits and no
experts, and is not this model.

## Identity

| field | value |
|---|---|
| id | `frs-s` |
| family | Block AttnRes, looped middle, top-1 MoE |
| parameters | **111M** (target; see the budget below) |
| precision | ternary experts (1.58 bit), 2:4 sparse ternary optional, NF4 head, bf16 norms |
| vocabulary | **32,768** (BPE, byte fallback, no normalisation) |
| context | trained at **8,192**; 32k via short YaRN extension; hybrid sliding window 1,024 + 1–4 global visits |
| role | first shipping assistant: chat, tool calling, routing, retrieval-grounded answers |
| target hardware | i5-class x86 (6 MB L3) and Pi 5 for the Nano sibling |

## Architecture

| component | setting | note |
|---|---|---|
| attention | **MQA: 16 query heads, 1 KV head, head_dim 48** (16 × 48 = 768) | as implemented and pinned by `documented_small_parameter_count_is_111m` (110,729,480 params, −0.24 % from 111M). head_dim 96 with 8 heads leaves Q/O unchanged and doubles K/V, i.e. +0.59M params; it is the quality-preferred variant and is not what the test asserts |
| residuals | Block AttnRes — learned softmax over block summaries | replaces additive residuals; linear in sequence length |
| depth | **8 stored layers; visits sampled** `R∈{2..10}` during training, evaluable at 2× trained depth | the same weights applied per visit; this is the L3 mechanism. A fixed 10 is *not* supported by the 2026 evidence at our scale (arXiv:2611.29704: sampling that includes R=1 collapses learned gates; `{2,3,4}` is best and degrades only 0.038 nats at twice the trained depth) |
| loop core | the 768-wide stored layers, ~4.6 MB at shipping precision | must fit L3 or it re-reads RAM every visit |
| FFN | **2 experts per block, top-1 routing** | router trained, f32; experts ternary; unselected experts hold no gradient |
| KV cache | 3-bit TurboQuant (rotation + Lloyd–Max codebook) | 6× compression, training-free |
| embeddings / head | NF4, tied | at 151k vocab the head alone would be half the model — hence 32k |
| norms | RMSNorm (bf16) | |

### Layer specifics

The unit that repeats is a stored layer; a token traverses all eight, ten times.

```
token embedding  (32768 × 768, NF4, tied to the head)
  └─ for visit in 1..=10:
       for layer in 1..=8:             # the same 8 stored layers each visit
         x += AttnRes(x, layer)        # MQA attention, 1 KV head, RoPE
         x  = x + MoE_FFN(x)           # router → top-1 of 2 experts (ternary)
  └─ RMSNorm → lm_head (tied) → logits over 32,768
```

Not fixed by the design documents, and therefore to be settled when the looped trainer
lands: head_dim and head count for hidden 768, the expert inner width, whether per-layer
embeddings (PLE) are present in Small or only in the Gemma-derived variants, and the
placement of `layer_scalar`.

## Parameter budget

Documented dims: hidden 768, 8 stored layers, 2 experts, vocab 32,768. Fixed by this card:
tied embeddings, expert inner width **2,048**, head_dim **48** with 16 query / 1 KV head.
Change any of those and the total moves; the trainer must print the count it built.

Tying is not optional arithmetic: the same dimensions untied give **135,895,304** (+22.4 %),
and the legacy CLI-derived shape (4×hidden FFN, MHA, untied) gives **182,491,656** (+64.4 %).
Only the tied layout lands on 111M, which is why the trainer refuses a shape outside a
`--target-params` band rather than silently reporting a different model.

| block | shape | params |
|---|---|---:|
| embedding + head (tied) | 32,768 × 768 | 25.17 M |
| attention / stored layer | q 768², o 768², k/v 768 × 96 (1 KV head) | 1.33 M |
| one expert | 768×2048 gate + 768×2048 up + 2048×768 down | 4.72 M |
| experts / stored layer | 2 | 9.44 M |
| stored layer | attention + experts | 10.77 M |
| **8 stored layers** | | **86.16 M** |
| **total** | | **111.3 M** ✔ |

With one expert, or with copied (non-shared) experts per visit, the count and the byte
budget both change — that is why "8 stored / 10 visits / 2 experts" is a shape, not a
detail.

### Logical and physical parameters

**Logical = physical = 111.3M.** "Stored 8" means eight *distinct* layers; the ten visits
reuse those eight. Looping multiplies depth, not parameters, so there is no unrolled
111M-versus-36M split to reconcile. The ~36 MB figure in the memory table is the
**quantised artefact on disk** (ternary experts at ~1.58 bit, NF4 head), not a parameter
count — reading it as parameters undercounts by 3× because it counts one stored layer
instead of eight.

What looping *does* change is capacity: this model has **8 unique layers**, not 80, so its
depth is recurrent rather than deep, and tokens-per-parameter (14× at 1.56B) should be read
against 111M **unique** parameters, not against an unrolled layer count. A depth-recurrent
8-layer model is not expected to match an 80-layer model of the same stored count; the
claim this card makes is bytes-per-token, not capacity parity.

## Memory and speed

All figures below are **calculated from the layout**, not measured on the device, at
6.3 GB/s and ~40 GFLOP/s effective, 8k context (the tier document's own caveat).

| metric | value |
|---|---:|
| weights on disk | ~36 MB |
| loop core | ~4.6 MB (fits a 6 MB L3, not a Pi 5's 2 MB) |
| KV at 32k (3-bit, MQA) | 2.7 MB |
| decode, i5 at 8k — **peak, L3-resident** | ~163 tok/s |
| decode, i5 at 8k — **sustained estimate** | ~80–100 tok/s (L3 contention, OS, evictions; estimate, not measured) |
| training 2 B tokens | ~18 h on one T4 |

Active bytes per token are what set decode speed: one expert per block per visit, so
capacity grows with expert count while read bytes stay near a dense model of the same
active width.

## Training

| item | value |
|---|---|
| corpus | ~1.56 B tokens planned (language 49 %, code 19 %, SFT 9 %, tools/traces/math 15 %, harness-generated 1.7 %, long tail) |
| tokens per parameter | 14 at 1.56 B, 18 at 2 B — near Chinchilla for this tier |
| objective | next-token cross-entropy, distillation-compatible |
| precision | ternary from the start (STE with an f32 **latent**, never shipped, abs-mean group scales, group 64); embeddings/head excluded |
| loop stability | per-loop residual gates, gate statistics logged every step (exit-gate collapse is invisible in the loss, arXiv:2610.00673) |
| checkpoint | FRTRAIN1, records precision, stored layers, visits and experts; resume refuses a mismatch |

## Training risk mitigation

Three non-standard choices compound: ternary STE, looped depth, and Block AttnRes
(learned softmax over block summaries instead of additive residuals). Each is individually
tractable; together they can fail in ways that look like a data problem.

The order of work is therefore fixed:

1. **Architecture first, in bf16.** A short bf16 run of the looped + Block AttnRes model
   must show a falling loss and stable norms before any quantisation is enabled. This is a
   control, not a shipping tier — the shipped model is still trained ternary from the start.
2. **Loop gradients proven analytically.** Accumulating ten visits must equal ten separate
   backward passes on the same weights; that is a unit test, not an observation.
3. **Ternary after that,** with the f32 master holding optimizer state and group scales at
   64. Per-layer zero-fraction is logged every step: ~0.25 is expected for abs-mean
   scaling, 0 or 1.0 means the layer collapsed and the run is void.
4. **Fail loudly.** A resume whose precision, stored layers, visits or experts differ from
   the checkpoint is refused by name, and a run whose zero-fraction is degenerate is
   reported as broken rather than "trained".

## What this model is for

Chat, tool selection and argument filling, routing, observation parsing, retrieval-grounded
short answers. It is not a reasoning model and should not be used as one: at 111M the
capability is the interface, not the knowledge.

## Evaluation gates

A variant ships only if, on its target device: measured decode tok/s at 8k, measured
prefill at 8k, peak RSS, quality no worse than the model it replaces at equal compute,
long-context recall at 8k/32k by position, tool-call validity unchanged, training hours
measured once for 2 B tokens, and a perplexity delta at the chosen quantisation.

## Provenance

- Design documents: `docs/model-tiers.md`, `docs/hardware-shapes.md`,
  `docs/corpus-distribution.md` (branch `docs/status-2026-11`).
- Trained artefacts to date: **none at this shape.** The 2026-11-29 Kaggle run produced
  `hidden 768, 8 dense layers, no visits, no experts, 81.8M params`, trained 1,039 of
  20,284 planned steps (loss 10.61 → 7.46) before being stopped. It is a dense
  approximation and must not be labelled `frs-s`.
- **Distribution:** private, personal use. The model and its corpus are not published, so the
  AGPL-or-commercial question and output-attribution obligations do not attach yet. Provenance is
  still recorded per corpus record and share-alike text is excluded, so a release build would be a
  rebuild rather than a re-ingest if that changes.
- Loop visits and top-1 experts are implemented on CPU (`feat/looped-trainer`) but the GPU path
  refuses that shape; until it runs, no checkpoint can be called 111M Small.
- Visit count is a sampled range, not a constant; see `docs/research-landscape.md` §A.
