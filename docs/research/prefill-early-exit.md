# Prefill early exit before decode halting

Status: research note, 2026-12-20. Design only, nothing implemented. No number
here is measured on FerrisRes; estimates are [E]. Companion to
`docs/research/halting-benefits.md`, which surveys the halting literature.

## The ordering problem

We started with halting in **decode**: per-position state carried across
steps, a visit skipped once its position has halted. The literature says that is
the hard half:

- DREX (`2512.15705`) — batched decode with per-row skipping gains **at most
  7.0%**, because one continuing token forces the step to read the deep weights.
- LoopExit (`2612.17080`) — exiting **prefill** midway, keeping every round in
  decode, reports **1.92–1.98×** 128K TTFT with *better* decode perplexity
  (1.1–1.4% lower) and near-halved persistent KV.

Prefill is compute-bound (attention is `O(n²)` in the prompt); decode is
weight-bound. They fail for different reasons, so they should be measured
separately and, given the evidence, prefill-first is the safer order.

## Why this fits our model better than it might seem

LoopExit assumes a Prelude–Core–Coda looped backbone: the middle block repeats,
and the Coda is run in reverse Prelude order once. `CpuBlockAttnResModel` is
simpler — `visits` is a uniform repeat of the whole stored stack (`self.visits`,
`forward` loop at `cpu_block_attn_res.rs`). There is no separate prelude to pair
with, so the Coda half of LoopExit has no analogue and must not be copied.

The half that *does* transfer is the KV geometry, and we already have it:

| need | already present |
|---|---|
| later visits read one shared slot per layer | `KvSharing::FirstVisitShared` |
| later visits keep a short private window | `local_window` ring per layer |
| cache sizing accounts for the shared case | `kv_cache_layers()`: `layers × (1 + local_window)` |
| refusals for unsupported combinations | cached decode refuses hybrid attention by name |

That is the same structure LoopExit describes as "attending jointly to each
layer's shared midpoint KV and a local window of width `w`".

## The design

For a prefill of `n` tokens, a loop of `R` visits, and a window `w`:

1. Run **all** `n` positions through visit 0. Its KV is the shared slot.
2. Run positions `n - w .. n` through visits `1 .. R`, reading the shared slot
   plus their own ring.
3. Run positions `0 .. n - w` through visits `1 .. R` **only if** a per-position
   halt test says they still need it; otherwise they keep their visit-0 state.
4. Decode keeps the full `R` visits (this is the LoopExit trade, and it is what
   keeps the decode path unchanged).

Because `FirstVisitShared` means later visits never append to the shared slot,
truncating a position's visits cannot corrupt another position's cache. The
KV-consistency argument is short: the only writer of persistent KV is visit 0,
and it always runs for every position.

The halt test in step 3 is the same head as decode halting, which is why these
two changes should share `HaltingHead` and differ only in where the exit is
applied. Expect the head to need training for prefill: LoopExit reports 2–10%
extra tokens to retrofit a pretrained checkpoint [reported].

## What we would expect to see, and what would say it failed

[E] Our visits are 2, not LoopExit's 8, and our contexts are 1024–4096, not
128K. Cutting the tail of the prompt from 2 visits to 1 halves prefill FLOPs in
the loop body but not in attention over the full `n`; the TTFT gain should
therefore be smaller than 1.9× and shrink as context grows. If it does not
shrink with context, the measurement is wrong, not the model.

Falsifiers, stated before running:

- prefill tokens/s flat while visits drop for the tail → attention dominates,
  the loop body was never the cost;
- decode perplexity degrades materially → the tail positions lost information
  later positions attend to; reduce `n - w` or raise `w`;
- gain only appears when `w` is large enough that nothing exits → measure the
  mean visits actually skipped and report it, not just the speedup.

## Measurement

Same checkpoint, same prompt set, three arms with `w ∈ {0, 32, 128}`:

- visits actually skipped per prompt (mean and distribution),
- prefill tokens/s and TTFT at 1024 and 4096,
- decode perplexity and decode tok/s (should be **unchanged**; any change means
  KV was shared incorrectly),
- peak KV bytes, which must match `layers × (1 + local_window)`.

The decode-invariance check is the cheap test that catches the whole class of
bugs this design can introduce.

## Interaction with the in-flight decode work

They are independent and must not be merged into one change. Decode halting
needs per-position state carried across steps and refuses `PerVisit`. Prefill
exit needs nothing carried past the request and *requires* `FirstVisitShared`.
A shared `HaltingHead`, a shared threshold, and two separate exit sites is the
right factoring; one combined "adaptive loop" switch is not.

## Source

- *LoopExit: Prefill Early Exit with Cache Sharing for Looped Transformers*,
  `2612.17080`
- *Batched Early-Exit LLM Inference Done Right with DREX*, `2512.15705`
