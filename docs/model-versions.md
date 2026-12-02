# Model versions: snapshot isolation, not MVCC

Status: **design, 2026-12-02.** Answers one question: can a self-learning change
be tested and accepted or rejected "within that model at that version in time"?

Short answer: yes for the *evaluation*, no for the *decision*. Versioning makes a
candidate reproducible and reversible. It does not make an eval able to tell a
real improvement from noise. Those are different jobs and the second is the one
that is missing today.

## What the code does now

`src/training/lora.rs` has `LoraManager::{merge_into, unmerge_from}`. A merge adds
`B·A·scaling` into the base weight slice **in place**, a per-layer `merged` bool
is the only state, and there is no id, no save, no load and no record of what was
applied. Two consequences:

- A crash between merge and unmerge leaves the base weights dirty with nothing
  that says which adapter is in them.
- `unmerge_from` subtracts the same delta in a different floating-point order, so
  it does not restore the original bits. Rollback by unmerge is approximate.

So the current model has a *write* and no *version*. Accept/reject cannot be
recorded because there is nothing to point at.

## The mapping that works

| MVCC | here | what it buys |
|---|---|---|
| snapshot | base weights sha256 + tokenizer id + eval-suite sha256 + shard set | the eval means the same thing tomorrow |
| transaction | one adaptation run producing a candidate adapter | the candidate is isolated until promoted |
| read set | the data and eval items the candidate saw | a conflict is detectable |
| commit | promote candidate to version `n+1`; serve it | reversible |
| abort | discard the candidate; keep serving `n` | no dirty weights |
| rollback | serve `n` again, never `unmerge` | exact, because `n` was never changed |

The important one is the last row. Because a version is immutable, rollback is a
pointer move, not an arithmetic undo. That is what makes "accept or reject" safe:
the loser of a comparison is not damaged by having been tried.

## Where the metaphor breaks

1. **Deltas do not merge.** Two adapters trained from the same base are not two
   row versions that serialise into one history. There is no commutative merge;
   combining them means distilling, retraining, or picking one. So this is
   snapshot isolation over a version chain, not multi-version concurrency.
2. **Serialisability of weights is meaningless.** MVCC's guarantee is that some
   serial order explains the result. For weights, every commit is a new point in
   a non-monotonic space; version `n+1` being "later" does not make it a superset
   of `n`, and an eval that improves on `n+1` can regress on an item `n` passed.
   A version chain is a log, not a lattice.
3. **An old snapshot is evidence about old code.** The same rule as a verifier
   result naming its commit: a score is only valid for the exact base, tokenizer,
   data and suite it names. Serving a version whose corpus has since changed is
   serving untested weights.

## What acceptance actually needs

Snapshot isolation makes the comparison *fair*. It does not make it *powerful*.
At 111 M with a held-out perplexity of 57,495 and no validated checkpoint, a
0.3-point move on a 40-item suite is noise. Acceptance therefore needs, in
addition to the version record:

- an eval the candidate never saw, and a suite version pinned in the record;
- a minimum sample size and a stated interval, not a point estimate;
- the divergence gate from `context-management.md` §6: the candidate may not
  change an action on any item the incumbent passes;
- a shadow period: serve `n` to users, `n+1` to the eval, before promoting.

Without those four, "the eval improved" is a coin flip with a receipt.

## The record, and the two files

One entity per candidate, written before promotion:

```
ModelVersion {
  id, base_sha256, tokenizer_id, adapter_sha256,
  eval_suite_sha256, corpus_shards: [id],
  scores: {...}, checks: [...],      // from agentic-loop evidence, revision-bound
  accepted: bool, decided_by, reason
}
```

Two changes make it real:

1. `src/training/lora.rs`: adapter save/load with a content hash, so a candidate
   exists as a file before it is merged, and `merge_into` takes an adapter id
   rather than whatever is in the manager.
2. A promotion path that never mutates the serving weights: load `base + adapter`
   as a new model instance, keep the old one alive, and switch a pointer only
   after the record is accepted.

That is small. What it replaces is the current state, where the only question
"is this adapter applied?" is answered by a bool in memory.
