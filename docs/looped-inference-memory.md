# Looped inference: memory model and the decisions behind it

Status: **the decode half is implemented; the training half is not.** As of
`feat/kv-sharing` (`bf48fa2`) the mode exists on the cached prefill/decode path
with bit-identical per-visit default behaviour. The trainer still runs per-visit
attention, so a model cannot yet be *trained* shared — see §5a.

This document exists because two separate questions were being answered as one:
*how much memory does a looped model need at inference*, and *which looped-model
papers apply to this repository*. They have different answers.

## 1. The hardware envelope

Fixed by what is actually available, not chosen:

| role | machine | limit |
|---|---|---|
| training | Kaggle T4 | 16 GB VRAM, no local GPU (gw is an i5-8400T, no dGPU) |
| inference | consumer workstation / MacBook | 8 GB VRAM, WGPU over Vulkan/Metal, CPU fallback |
| context | `--yarn_scale` at decode | 32k tokens |

Everything below is sized against 16 GB for training and 8 GB for inference.

## 2. Weights, packed

| parameters | f32 | 2-bit | base-3 (1.58 bit) |
|---|---:|---:|---:|
| 111M | 423 MiB | **26.5 MiB** | 20.9 MiB |
| 700M | 2.6 GiB | 167 MiB | 132 MiB |
| 3B | 11.2 GiB | **715 MiB** | 565 MiB |

The export currently emits **f32** (445–483 MB for the 111M shape). Until it
emits packed 2-bit, none of the right-hand columns exist and no packed kernel can
be fed. Base-3 packing saves a further ~20 % over 2-bit and makes the matmul a
lookup table, but it is downstream of packing existing at all: it is deferred,
not rejected.

## 3. KV, which is the real constraint

Derived from this repository's shapes: 111M = 8 layers, 1 KV head, head_dim 48;
a 3B-class target = 32 layers, 4 KV heads, head_dim 64. Bytes are
`2 × kv_heads × head_dim × layers × context × visits × bytes_per_element`.

| model | context | f32, 1 visit | f32, 4 visits | 8-bit, 4 visits |
|---|---:|---:|---:|---:|
| 111M | 4k | 12 MiB | 48 MiB | 12 MiB |
| 111M | 32k | 96 MiB | 384 MiB | 96 MiB |
| 3B | 8k | 0.50 GiB | 2.00 GiB | 0.50 GiB |
| 3B | 32k | 2.00 GiB | **8.00 GiB** | 2.00 GiB |

At 3B and 32k, four visits consume the entire 8 GB inference budget in KV alone,
without weights and without the runtime. **KV across visits is the scaling
limit; weights are not.**

## 4. What the code does today

`src/model/cpu_block_attn_res.rs` allocates one KV slot per `(visit, layer)`:

```rust
/// A visit's attention must not see the previous visit's K/V, so the slots
/// are per `(visit, layer)` just as the loop is.
let need = self.layers.len() * self.visits;
```

That is a deliberate property of the architecture, not an oversight: each visit
is a full pass over the sequence with its own attention state. Its cost is the
×`visits` column above.

## 5. The one paper that maps directly, and the change it implies

*The Surprising Effectiveness of Shared Memory in Looped Transformers*
(arXiv:2610.02383, verified) pretrains looped models so that **only the first
recursion writes a KV cache**; later recursions read it and keep a short local
window of their own. At 150M–1B it reports lower validation perplexity than a
same-size standard Transformer with 5 recursions while using 76–79 % less
context memory, and argues the shared cache acts as a gradient highway to the
first recursion.

This is the only recommendation in the survey that changes a line we have
already written, and it changes *what the model is*, not how we execute it:
sharing KV is learnable behaviour, so a model trained per-visit will not
decode correctly with a shared cache. It is therefore a **training mode**, not
a decode switch.

Proposed shape (config, default off):

```toml
[model.loop]
kv_sharing = "per_visit"   # per_visit (today) | first_visit_shared
local_window = 0           # tokens each later visit keeps for itself
```

Acceptance criteria, in order:

1. `kv_sharing = "per_visit"` produces bit-identical logits to today on a fixed
   seed and checkpoint — the default changes nothing.
2. `kv_sharing = "first_visit_shared"` allocates `layers` slots, not
   `layers × visits`; asserted directly on the cache, not inferred from timing.
3. A training run at 5–20 M tokens with each mode records validation loss at the
   same visit count, and the delta is reported. Memory without a loss number is
   not a result.

## 5a. What `feat/kv-sharing` actually delivers

Implemented: `KvSharing::{PerVisit, FirstVisitShared}` with `local_window`,
persisted in the checkpoint, with a named `KvSharingMismatch` on a
mode that differs from the saved one. Slot count is
`layers × (1 + local_window)` in shared mode and `layers × visits` per-visit.
The per-visit default is bit-identical to the pre-change logits (SHA-256 of raw
f32, verified against the parent commit).

Two limitations, stated because they bound the claim:

1. **The window is per layer, not per visit.** The allocation contract gives one
   ring per layer, so with `visits > 2` later visits overwrite each other's ring
   rows within a step. A per-visit window needs
   `layers × (1 + (visits-1) × local_window)`. A window of 0 is unaffected.
2. **The trainer is not wired.** Only the cached prefill/decode path consumes a
   shared cache; `forward()` and `f32_trainer.rs` still run an attention pass per
   visit. So acceptance criterion 3 — a validation-loss delta at 5–20 M tokens —
   is **not delivered**, and nothing here is a loss number.

## 6. Rejected, with reasons

| source | verdict |
|---|---|
| **CAT-Q** (arXiv:2606.26650, verified) | **Not applicable.** It is post-training quantization from a pretrained model (512 calibration samples). It cannot replace STE in from-scratch ternary training, and this repository is distillation-free. It becomes relevant only if a dense checkpoint ever exists |
| **MELT** (arXiv:2605.07721, verified) | Idea applies, recipe does not: MELT is a post-training procedure that distills from a pretrained LoopLM. Shared-KV is adopted as an architecture (§5); the two-phase distillation is excluded by policy |
| **Mixture-of-Recursions** (arXiv:2507.10524, verified) | Per-token recursion depth needs a **trained router**; it is not an inference-time knob. `adaptive_blocks` predicts block boundaries, not recursion depth, so wiring it would not produce MoR. A candidate for a later training run |
| **`paged_attention`** | Multi-request KV paging. Our growth is per visit within one sequence; paging does not reduce it |
| **`compressed_kv`** | A trait with three tests, superseded by `turboquant_kv` and `recurrent_kv`. Delete rather than wire |

## 7. Deferred, with the trigger that un-defers each

| item | trigger |
|---|---|
| **Parcae** (arXiv:2604.12946, verified) | smoke run shows residual explosion or loss spikes as `visits` rises. Its fix constrains the spectral norm of *injection* parameters; this model has PLE injection, not per-loop injection, so a design decision comes first |
| **MoTE** (arXiv:2506.14435, verified) | after the smoke run, if routing is unstable. It keeps one shared expert in higher precision and the routed experts ternary — which contradicts "everything ships ternary" and must be measured as a size/quality trade, not adopted for free |
| **base-3 / LUT WGSL kernels** | after packed 2-bit export exists. The kernel cannot be written against an f32 artefact |
| **adaptive halting (`--visits auto`)** | after `adaptive_blocks` is wired and has an entropy threshold validated on generated tokens |

## 8. What the 5–20 M smoke run can and cannot prove

**Can:** that the looped MoE/ternary trainer learns, that checkpoint → export →
decode agrees with the training forward pass, and that visit count round-trips
through save and load.

**Cannot:** that `diff_llm_computer` trains. There is no gradient path through
it — the module has no references outside `src/inference/`, so it is exercised by
its own unit tests and by nothing else. The CALM bridge is **implemented, not
verified**, and it is a work item of its own.

**Cannot:** that the check-escalation behaviour works, because that corpus slice
does not exist yet.

## 9. Order

1. `--visits` in `CpuTokenGenerator`, decode matching the training forward pass
2. packed 2-bit ternary export
3. this document's §5 shared-KV mode, with the loss delta
4. WGPU kernels, tiled once against the packed layout
5. looped/CPU decode path removed as a fallback, kept as a deliberate mode

Each step's result is a command and a count, not a claim.
