# Architecture adoption: what we take from a frontier sparse model, and why

A 35B-class sparse model was described to us (3:1 Gated DeltaNet to sparse
attention, 256 experts top-8 plus a shared expert, hyper-connections, a PLE
n-gram table, 1 M-token config, 262 k served). Nothing in it transfers whole:
that model is 316× our parameters and bets on sparse capacity and long context.
Three of its ideas are worth adopting at 111 M, one is conditional, and one is
rejected for now.

This file records the decision and the test that would reverse it. It is a
companion to [`looped-inference-memory.md`](looped-inference-memory.md), which
covers the KV side of the same problem.

## What we are, for comparison

110.7 M parameters, 2 blocks × 4 layers looped 2–4 times, 2 experts top-1,
hidden 768, 1 KV head at head_dim 48, ternary weights, 32 k context via YaRN.
Active parameters per token are roughly two thirds of the total; theirs are
8.6 %, because their sparsity is routing and ours is looping.

## Adopt

### A1. Hybrid 3:1 linear attention

**What:** replace three of every four attention layers with a linear-attention
layer carrying constant state (Gated-DeltaNet-class), keeping one full-attention
layer per group.

**Why:** with full attention in all eight layers, KV grows with layers × visits,
and our own budget shows 8 GiB at 3 B / 32 k / 4 visits. That is the wall
between 32 k and anything longer, and no quantisation closes it. Their model is
at 262 k because three quarters of its layers do not grow with context.

**Where it lands:** `recurrent_kv` and `circular_kv` are already written, tested
and **unreferenced** — the two natural homes. This is the first time a Tier 3
module has a stated architectural reason to exist.

**Cost:** new layer type in the CPU and GPU forward/backward, a new KV/state
abstraction (state, not cache), and a training run to prove it does not lose.

**Acceptance:**
1. state memory per sequence is constant in context length, asserted directly;
2. at equal tokens and parameters, validation loss is no worse than the
   all-attention baseline — a numeric comparison, not an opinion;
3. decode parity with the training forward pass, at the same tolerance the CPU
   generator already holds (~3e-7).

**Trigger to start:** after the 5 M-token baseline run exists, so "no worse"
has something to be no worse than.

### A2. PLE n-gram table

**What:** a table keyed on the last 3 tokens, returning a small number of rows
(e.g. 16 × 128 dims) that are injected through our existing PLE path.

**Why:** it adds capacity that costs **no FLOPs per token** — a lookup, not a
matmul — and it is a memorisation side-channel for exactly the kind of repeated
surface our target domain has (tool names, file paths, protocol shapes).

**Where it lands:** our PLE plumbing already exists (`ple_input_gate`,
`ple_projection`, `ple_post_norm`, `hidden_size_per_layer_input`); today it takes
a pre-computed slice. The table is a producer for that slice.

**Cost:** small. A table, a hasher, a bound on table size, and checkpoint
support. No change to the transformer block.

**Acceptance:**
1. identical FLOPs per token, measured, before and after;
2. loss improves at equal tokens — with the table size stated, because a table
   that is large enough to memorise the eval set is a leak, not a result;
3. table memory is bounded and reported in the checkpoint.

**Trigger:** now. It is the cheapest of the five and it does not disturb the
block.

## Conditional

### A3. Fine-grained ternary experts with one higher-precision shared anchor

**What:** many small ternary experts with top-k routing, plus one shared expert
kept in a higher precision — the MoTE pattern.

**Why:** specialisation at equal active FLOPs, and their expert dims
(hidden 2048, intermediate 512, 256 experts) show how fine the granularity can
go without exploding active cost.

**The conflict, stated plainly:** a higher-precision shared expert contradicts
"everything ships ternary". It is a size and bandwidth regression for a quality
gain that has to be measured, not assumed.

**Acceptance:** loss at equal active FLOPs improves by more than the artefact
size grows, and the exported checkpoint still fits the stated memory envelope.
Otherwise it is rejected and the doc says so.

**Trigger:** only if the 5 M-token run shows routing instability or weak
specialisation. Otherwise the coarse MoE stays.

## Deferred

### A4. Sparse top-k attention indexer

**Why deferred:** it buys long context, and we do not yet run long context. At
32 k with eight layers, attention is not our bottleneck — the loss kernel was
(5.4 s of a 10 s backward, now fixed). Building an indexer before A1 would be
optimising the wrong axis.

**Trigger:** A1 lands and a context target above 64 k appears.

## Rejected for now

### A5. Hyper-connections

Four residual connections with a low-rank mixing matrix. At eight layers there
is little residual depth to arbitrate, and our block-attention residual with
`boundary_layers` already summarises across layer groups. Revisit only if a
deeper model (16+ stored layers) shows residual interference.

## Also not adopted, with the reason

| their choice | why not |
|---|---|
| 256 experts, top-8 | at 111 M, 256 experts would be a few thousand parameters each — routing noise, not specialisation |
| head_dim 256 | our 48 is set by GQA 16:1 at hidden 768; matching their head_dim would change the parameter budget by an order of magnitude |
| 1 M-token context | a config value we cannot serve; see A1 |
| BF16 weights | ternary is the reason this model exists at this size |

## The rule this document follows

Each adoption names an acceptance test with a number in it. If a change cannot
be shown to move that number, it does not get adopted, however good the source
model's results are — those results were obtained at 316× the parameters with
data and compute we do not have.
