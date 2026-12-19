# Sleep/dream-cycle evidence generation — pre-registration

**Status: pre-registered before any sweep result exists.** Per the honesty
rule this file's frozen numbers are never edited after results; a change
would be a new, separately-versioned pre-registration.

## Purpose

The diffset delivery (Row A + infrastructure) is complete but carries **no
capability claim**: Row B is BLOCKED for lack of real failure logs, and the
overlay has no measured *quality* behaviour — only correctness (identity
gates) and cost (timing). This document defines the evidence a sleep/dream
cycle may generate autonomously to move toward a publishable methodology
paper. The cycle generates **evidence**, never claims: it may not fabricate
episodes, self-certify, promote fixtures, or edit eval sets/thresholds.

## Honesty rules (inherited, non-negotiable)

- Fixture episodes carry `fixture: true` and are excluded from all verified
  counts.
- No on-disk merge into a K-quant base, ever. Rollback = drop the correction.
- Semantic keys only; per-entry preconditions; refuse by name on mismatch.
- Every number is tagged [M] (measured) or [E] (estimated) with host, commit
  and artefact hashes. Negatives are recorded, not hidden.
- gw runs: `--threads <= 3`, `nice -n 19`, `ionice -c3`,
  `systemd-run --user --scope -p MemoryMax=6G`, loopback binds only; abort
  and record on gateway degradation.

## Evidence target 1 — nnz-quality curve ("what it makes worse")

**Question.** At how many edited coordinates does random-coordinate editing
start degrading greedy behaviour, and does the degradation track nnz?

**Protocol (frozen).**

- Host: gw only for verified numbers. Model: MiniCPM5-1B Q4_K_M
  (`~/models/MiniCPM5-1B-Q4_K_M.gguf`, sha256 pinned in
  `artifacts/summary.json`).
- Corpus: the frozen 20-prompt corpus
  (`docs/research/diffset-prompt-corpus.txt`, sha256 in `summary.json`).
- Levels: nnz ∈ {1, 8, 64, 512, 4096} on `blk.0.q_proj` (2048×1536).
- Deltas: fixed magnitude 0.25 (the identity-gate magnitude), signs from a
  seeded splitmix64 RNG (seed frozen in the test), coordinates spread by
  prime strides so entries land on distinct (row, col) pairs.
- Metrics per level, over all 20 prompts:
  1. **argmax-flip rate** — fraction of prompts whose first generated token
     (argmax of last-position logits) differs from base;
  2. **max|Δlogit| vs base** — worst logit perturbation;
  3. **mean forward wall time** — cost side of the curve.
- Controls: the same levels with the correction **disabled** must reproduce
  the base exactly (guard against a wiring bug masquerading as degradation).
- Report: table + curve description in a results doc; no threshold gates
  (this is a measurement, not an acceptance test).

**Why this is the right first artifact.** It needs no new inputs, runs
unattended on gw, and produces the "makes worse" half of the paper from
random-coordinate edits alone. The targeted arm (edits *toward* a goal)
stays gated on Row B: without a real failure there is no target to aim at.

### Extension protocol (added before any extension result)

The frozen run above fixes delta magnitude 0.25 on `blk.0.q_proj`. The sweep
test is env-parameterised so the cycle can extend the curve without code
changes; each extension run must record, with its numbers:

- `FERRISRES_SWEEP_DELTA` (magnitude), `FERRISRES_SWEEP_TENSOR` (semantic
  name) and `FERRISRES_SWEEP_CONFIG` (model config name, default
  `minicpm5-1b`), plus the seed (unchanged: `0x9E3779B97F4A7C15`);
- host, commit, and the same disabled-control assertion at every level.

Extension results go in their own results doc; the frozen P6 record is never
restated. A magnitude/tensor axis with no measured result is not claimed.

## Evidence target 2 — Row B log accumulation

**Intake mechanism (implemented):** `ferrisres edit ingest --log <file>
--repro <script> [--runs N] [--timeout-secs S] --base-sha <sha256>
[--signature <sig>] [--ledger <dir>]` — hashes the log and repro into the
CAS, runs the repro N times (default 3, per-run timeout), and records the
episode **only if every run fails with identical output**; refuses by name
otherwise ("a passing or flaky repro is not a failure episode"). The repro
script executes with the user's privileges — only ingest scripts you trust.
Ingest records the *failure* (status accepted, candidate kind EditPlan);
the fix is a separate episode with lineage — ingest never claims red→green.

The cycle's real job for a capability claim: accumulate **real** failure
logs with deterministic repros until ≥1 held-out cluster exists. Rules:

- A log qualifies only with: error class + tool/stack + repo + commit, a
  frozen repro script with its sha256, and a red→green oracle definition.
- Episodes are recorded in the append-only ledger with `status: fixture`
  until a real cluster is confirmed; fixtures never count toward Row B.
- Time-split discipline (from P3): retrieval corpus = episodes before T,
  evaluation on clusters after T, no signature overlap.

## Evidence target 3 — cross-hardware gate runs

Every verified number so far is one CPU gateway. Before any "all hardware"
claim:

- Re-run identity gates (a)–(d) + the nnz-quality sweep on the GPU quant
  path (`quant_gpu`) and on ≥1 second model size/format.
- Record per-host facts (lscpu, free, driver, ferrisres info) with every
  number.
- Until then, the paper says "one CPU gateway", full stop.

## What the cycle may NOT do

- Fabricate or "simulate" failure episodes; promote fixtures.
- Edit eval sets, acceptance thresholds, gate scripts, or the honesty rule.
- Self-certify a row; rows are written only from measured artefacts.
- Train a learned editor (quarantined).