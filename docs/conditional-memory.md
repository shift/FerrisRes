# Conditional memory (Engram / hashed N-grams)

Status: **designed, not implemented.** This records what the published work says, why it
matters for a model shaped like ours, and the smallest experiment that would tell us whether
it helps at 111M. It is not a plan to add it before the baseline exists.

> Kept as its own design: Engram is a *parameter* axis, not a context-window
> mechanism. `context-management.md` §7 lists it as deferred with its trigger;
> the paper detail stays here.

## The work

- *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models*
  (DeepSeek-AI, ACL 2026; arXiv:2601.07372) — the Engram module.
- *N-Gram Memories at Two Bits: Quantizing Lookup Tables in Large Language Models*
  (arXiv:2610.21810) — compressing the tables so they need not be resident.
- *A Collision-Free Hot-Tier Extension for Engram-Style Conditional Memory*
  (arXiv:2601.16531) — a negative-ish result: collision-free indexing did **not** reliably
  improve loss, and collisions appear to act as implicit regularisation.

## Mechanism

At selected layers only:

1. map token ids through a normalising projection `P: V → V'` (NFKC, lowercase; ~23 % fewer
   effective ids on a 128k vocabulary);
2. take suffix N-grams of canonical ids, orders 2…N;
3. hash each through K multiplicative-XOR heads into static embedding tables `E_{n,k}`;
4. concatenate the retrieved rows into `e_t`;
5. gate with the current hidden state,
   `α_t = σ(RMSNorm(h_t)ᵀ·RMSNorm(W_K e_t)/√d)` — if memory contradicts context, α → 0;
6. depthwise causal conv (kernel 4) + SiLU + residual add.

Addressing is deterministic, so tables can be prefetched from host memory with negligible
overhead. That is the property that makes it interesting for an L3-resident body.

## Evidence, as published

| claim | number |
|---|---|
| allocation law | U-shaped; ~20–25 % of the sparse budget to memory is optimal (ρ ≈ 0.80) |
| validation loss at 10 B regime | 1.7248 (pure MoE) → 1.7109 |
| reasoning | BBH +5.0, ARC-Challenge +3.7, DROP +3.3 |
| code / math | HumanEval +3.0, MBPP +1.6, GSM8K +2.2, MATH +2.4 |
| long context | Multi-Query NIAH 84.2 → 97.0 |
| knowledge | MMLU +3.0, CMMLU +4.0 |

Their explanation is structural: offloading static recall frees early layers from
reconstruction, effectively deepening the network, and frees attention for global context.

## Fit with FerrisRes

| our constraint | Engram property |
|---|---|
| body should be L3-resident; memory off the hot path | static, deterministically addressed, prefetchable |
| ternary body, NF4 head | 2-bit table quantisation is published |
| 8k training context, weak long-context recall | their largest reported gain is long-context recall |
| 111M cannot memorise | static recall moves from weights to lookup |

## Why it is not in the first 111M run

1. **It would be a third novel axis.** Loop visits and top-1 experts are still being made to
   work on the GPU. A third unmeasured change makes any result unattributable.
2. **The evidence is at 5.7–27 B.** The U-shaped law has not been shown at 111M, and n-gram
   tables over a 32k vocabulary and 1.56 B tokens have far thinner coverage than their
   training sets.
3. **Bytes per token is our binding constraint.** Per Engram layer per token:
   `orders × heads × d_mem × bytes/entry`. At N = 3 orders, K = 2 heads, d_mem = 128, 2-bit,
   that is ~128 B/layer/token — ~1 KB/token across eight layers, comparable to the whole KV
   cache. This is why they apply it at selected layers, and why we would have to as well.

## The experiment that would settle it

Ablation on the existing tiny config, one variable at a time:

| arm | change |
|---|---|
| baseline | current tiny/Nano config |
| engram-1L | one Engram layer, orders 2–3, K = 2 heads, d_mem = 128, tables **2-bit** |
| engram-2L | the same at two layers |

3 seeds each, same corpus and steps. Report:

- validation loss and the loss curve;
- bytes/token and table bytes on disk (the real cost, not a parameter count);
- long-context recall at 1k / 4k (the claim that matters most for us);
- interaction with ternary (zero-fraction must stay ~0.25).

Acceptance: only if it beats the baseline beyond seed noise on loss **and** the bytes/token
cost is affordable at 8k, does it earn a place in Small. Falsifier: it wins on loss but the
bytes/token cost exceeds the KV budget, in which case the architecture is already optimal at
this scale and Engram belongs in the next size up.

## What we take now, regardless

- The **structural argument** is ours already: separate static memory from dynamic compute,
  keep the hot path small, prefetch the rest.
- **2-bit tables** are the right storage answer for any lookup module we ship.
- **Collisions may be useful.** Do not spend effort on collision-free hashing before the
  gating credit-assignment problem (2601.16531) is solved; that paper suggests the gate, not
  the index, is the bottleneck.
