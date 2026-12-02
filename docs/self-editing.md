# Self-editing: adapters, diagnosis, and who decides

The model may propose a change to itself. It may never decide that the change is
acceptable. That sentence is the whole design; everything below implements it.

Applies to FerrisRes as the **mechanism** and agentic-loop as the **authority**.
Neither half is useful without the other, and the split is deliberate.

## What is in scope, and what is not

| | in scope | why |
|---|---|---|
| **LoRA overlay** on a frozen, hash-pinned base | yes | an adapter is a diff: nameable, versionable, evaluable, revertible |
| **diagnosis-driven targeting** (probes, patching) | yes | makes the edit auditable ("layers 3 and 6, FFN down-projections, rank 8, because patching showed…") |
| **asynchronous learning jobs** after sessions | yes | no session depends on a training step, and the data is complete before the edit is proposed |
| **in-session weight adaptation** | no | unrecoverable mid-conversation, and it cannot be reviewed |
| **edits accepted on the model's own claim** | no | acceptance is evidence, not intent |

The delta-rule state in the hybrid linear-attention layers stays the only thing
that adapts *within* a session. It is ephemeral by construction, so it needs no
rollback.

## The pipeline

```
POST /api/v1/learning/jobs        submit a proposal (window, base_sha, rank, targets, eval config)
  → ingest window        sessions filtered by retention/consent; kid mode refuses
  → build dataset        records base_sha, dataset_sha, counts
  → train LoRA           in-process, bounded (rank, steps, wall clock)
  → merge                write a NEW on-disk version directory
  → re-quantise          ternary, because that is what ships
  → evaluate the MERGED artefact   task set + general set
  → shadow replay        bounded sample of past sessions with the candidate active
  → human approval
  → atomic swap          fsync, rename, then flip the pointer
GET  /api/v1/learning/jobs/{id}   status + evidence (never prose)
POST /api/v1/learning/jobs/{id}/activate
POST /api/v1/adapters/rollback
GET  /api/v1/adapters           registry with provenance
```

State machine:

```
proposed → training → evaluated → shadow → awaiting_approval → active
                          ↓          ↓
                       discarded  discarded          (any) → rolled_back
```

## The rule that makes the numbers mean something

**Evaluate the merged, re-quantised artefact — not the adapter-on-f32.**

A LoRA trained against f32 masters and merged into ternary weights is a different
model from one served with the adapter as a sidecar. Evaluating the sidecar and
shipping the merge means the reported number describes a model nobody runs. Order:
merge → re-quantise → evaluate → activate.

## On-disk semantics

| requirement | mechanism |
|---|---|
| base never mutates | base directory read-only and hash-pinned; every version is `models/<name>/<n>/` |
| crash-safe | write `<n>.tmp/`, `fsync`, `rename`; a crash leaves the old pointer or the new complete directory |
| atomic activation | `models/<name>/active` is a pointer; flipping it is the commit |
| rollback | flip back to `n-1`; the directory is retained; an incident records why |
| reload | in-process handle swaps on the next request; in-flight sessions finish on the old handle |
| provenance | each version carries `manifest.json`: `base_sha`, `adapter_sha`, `dataset_sha`, rank, targets, both eval numbers, approver, timestamps |

**Cost of a version:** ~450 MB at f32 today, **~27 MB once packed export lands**.
That is a strong argument for finishing packed export before enabling this by
default — ten edits is 4.5 GB or 270 MB depending on which side of that lands.

## Diagnosis before injection

An adapter trained on a global "here are some corrections" dataset is a fine-tune.
An adapter trained on a **target spec** is an edit, and the difference is the
measurement:

```
ferrisres diagnose --model <bundle> --probe-set <jsonl> --errors <jsonl>
  → per-layer probe accuracy on the behaviour (held-out split)
  → activation patching: which layers change the outcome when ablated
  → error clusters with the layer whose state best separates right from wrong
  → ternary zero-fraction per layer (already logged every training step)
  → TARGET SPEC {layers, modules, rank budget}

ferrisres adapt --targets <spec> --data <corrections> --rank <r>
```

**The control that keeps this honest:** the same LoRA budget spent on **random
layers**. If targeting and random perform identically, the diagnosis is
decoration and the report must say so.

## Where this works at 111 M

| correction | viable | reason |
|---|---|---|
| behaviour — refuse instead of guess, formal register, tool format, `Kasus` agreement | **yes** | localisable, and there is real signal |
| a handful of facts (form names, a few deadlines) | **plausible** | tens, with ripple risk |
| statute knowledge (thousands of §§) | **no** | edits do not scale to that count; retrieval wins at every size and especially here |
| a new reasoning circuit | **no** | a rank-8 update on two layers cannot add one |

## Guardrails

- kid mode forbids self-edit by name; a household session is never training data
- an edit with no `evidence_query` record cannot activate
- idempotency key = `base_sha + dataset_sha + rank + targets + hyperparams`
- a live adapter cannot be deleted, only superseded
- every activation is attested over `base_sha, adapter_sha, eval record, approver, time`

## The experiment that justifies or kills it

One A100-hour, one task, three conditions:

| condition | measure |
|---|---|
| frozen base | task loss, general loss |
| accepted edit | does task loss drop **and** general loss stay inside tolerance? |
| applied without the gate | how far general loss moves — the control showing the gate matters |

If every accepted edit damages the general set, parameter-level adaptation is the
wrong mechanism at this size and the honest answer is the fast-weight state.
